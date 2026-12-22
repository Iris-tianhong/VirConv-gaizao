"""Comprehensive local unit & integration test suite for Round-1 (T0 / A1 / A2p).

Runs on Windows or Linux with PyTorch + NumPy + PyYAML (uses CUDA automatically when
available, plus CPU checks) without requiring spconv or compiled OpenPCDet .so kernels.
"""

import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.experiments.virconv_graft.audit import (
    audit_trainable_and_optimizer_coverage,
    collect_gradient_norms,
    collect_parameter_update_deltas,
    snapshot_parameters,
    summarize_proposal_target_sampling,
    verify_fresh_output_dir,
)
from tools.experiments.virconv_graft.diagnostics import (
    aggregate_gt_records,
    build_frame_gt_records,
    pair_gt_records,
    parse_all_epochs_from_log_text,
    parse_kitti_eval_text,
    write_gt_records_csv,
)
from tools.experiments.virconv_graft.graft_modules import (
    CrossBlock,
    DONOR_PROVENANCE,
    DonorCrossBlock,
    RectGeoPriorGen,
    RoIGridGraft,
    build_roi_graft,
    normalized_roi_grid_centers,
)
from tools.experiments.virconv_graft.summarize_graft import summarize_runs
from tools.experiments.virconv_graft.train_graft import bind_dataset_protocol
from tools.train_utils.optimization import build_optimizer, build_scheduler


class _AttrDict(dict):
    """Lightweight EasyDict-compatible dict for environments without easydict installed."""

    def __init__(self, d=None, **kwargs):
        super().__init__()
        if d:
            for k, v in d.items():
                self[k] = self._wrap(v)
        for k, v in kwargs.items():
            self[k] = self._wrap(v)

    @classmethod
    def _wrap(cls, v):
        if isinstance(v, dict) and not isinstance(v, cls):
            return cls(v)
        if isinstance(v, list):
            return [cls._wrap(x) for x in v]
        return v

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key, value):
        self[key] = self._wrap(value)


def _load_merged_yaml(rel_path: str) -> _AttrDict:
    path = REPO_ROOT / rel_path
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "_BASE_CONFIG_" in raw:
        base = _load_merged_yaml(raw["_BASE_CONFIG_"])
    else:
        base = _AttrDict()

    def _merge(dst: dict, src: dict):
        for k, v in src.items():
            if k == "_BASE_CONFIG_":
                continue
            if isinstance(v, dict) and isinstance(dst.get(k), dict):
                _merge(dst[k], v)
            else:
                dst[k] = _AttrDict._wrap(copy.deepcopy(v))

    _merge(base, raw)
    return base


class _MiniTwoStreamDetector(nn.Module):
    """Self-contained 3-stage dual-stream RoI refinement harness matching TEDMHead topology."""

    def __init__(self, variant: str = "T0", init_seed: int = 666):
        super().__init__()
        self.rot_num = 3
        self.backbone_3d = nn.ModuleDict({
            "conv3": nn.Linear(16, 64, bias=False),
            "vir_conv3": nn.Linear(16, 64, bias=False),
        })
        self.backbone_2d = nn.Sequential(
            nn.Conv2d(8, 8, kernel_size=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(),
        )
        self.dense_head = nn.Linear(8, 7)

        self.roi_head = nn.Module()
        self.roi_head.shared_fc_r = nn.Sequential(
            nn.Linear(216 * 128, 64, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )
        self.roi_head.shared_fc_v = nn.Sequential(
            nn.Linear(64 * 128, 64, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )
        self.roi_head.cls_fusion = nn.Linear(128, 1)
        self.roi_head.reg_fusion = nn.Linear(128, 7)
        self.roi_head.cls_pi = nn.Linear(64, 1)
        self.roi_head.reg_pi = nn.Linear(64, 7)
        self.roi_head.cls_p = nn.Linear(64, 1)
        self.roi_head.reg_p = nn.Linear(64, 7)
        self.roi_head.roi_graft = None

        if variant in ("A1", "A2p"):
            devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(init_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(init_seed)
                self.roi_head.roi_graft = RoIGridGraft(variant=variant)

    def forward(self, R_stages, V_stages, valid_r, valid_v, bev):
        bev_out = self.backbone_2d(bev).mean(dim=(-1, -2))
        rpn_pred = self.dense_head(bev_out)
        b3_touch = (
            self.backbone_3d["conv3"].weight.sum() * 0.0
            + self.backbone_3d["vir_conv3"].weight.sum() * 0.0
        )

        preds_box = []
        preds_cls = []
        stage_losses = []
        for i in range(self.rot_num):
            R_i = R_stages[i]
            V_i = V_stages[i]
            if self.roi_head.roi_graft is not None and i == self.rot_num - 1:
                R_i, V_i = self.roi_head.roi_graft(R_i, V_i, valid_r, valid_v)
            fr = self.roi_head.shared_fc_r(R_i.reshape(R_i.shape[0], -1))
            fv = self.roi_head.shared_fc_v(V_i.reshape(V_i.shape[0], -1))
            ff = torch.cat([fv, fr], dim=-1)
            cls_f = self.roi_head.cls_fusion(ff)
            reg_f = self.roi_head.reg_fusion(ff)
            cls_pi = self.roi_head.cls_pi(fv)
            reg_pi = self.roi_head.reg_pi(fv)
            cls_p = self.roi_head.cls_p(fr)
            reg_p = self.roi_head.reg_p(fr)

            preds_cls.append(cls_f)
            preds_box.append(reg_f)
            l_f = cls_f.square().mean() + reg_f.square().mean()
            l_pi = cls_pi.square().mean() + reg_pi.square().mean()
            l_p = cls_p.square().mean() + reg_p.square().mean()
            stage_losses.append(l_f + 0.5 * l_pi + 0.5 * l_p)

        total_loss = rpn_pred.square().mean() + sum(stage_losses) + b3_touch
        return torch.stack(preds_box, 0).mean(0), torch.stack(preds_cls, 0).mean(0), total_loss


class VirConvGraftTests(unittest.TestCase):
    def setUp(self):
        self.devices = ["cpu"]
        if torch.cuda.is_available():
            self.devices.append("cuda")

    def test_01_donor_provenance_and_exact_flexglue_alignment(self):
        ref_dir = Path(r"E:\litianhong\code_txt\Virconv改造模块")
        if ref_dir.is_dir():
            for key in ("flexglue", "dformerv2"):
                meta = DONOR_PROVENANCE[key]
                f = ref_dir / meta["archive_file"]
                self.assertTrue(f.is_file(), f"Missing donor file {f}")
                sha = hashlib.sha256(f.read_bytes()).hexdigest().upper()
                self.assertEqual(sha, meta["archive_sha256"])
                self.assertFalse(meta["filename_suffix_is_commit"])

        for dev in self.devices:
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                torch.manual_seed(1234)
                donor = DonorCrossBlock(dim=64, num_heads=4).to(dev)
                adapted = CrossBlock(dim=64, num_heads=4).to(dev)
                adapted.load_state_dict(donor.state_dict(), strict=True)

                x0_a = torch.randn(6, 64, 64, device=dev, requires_grad=True)
                x1_a = torch.randn(6, 216, 64, device=dev, requires_grad=True)
                x0_b = x0_a.detach().clone().requires_grad_(True)
                x1_b = x1_a.detach().clone().requires_grad_(True)

                out_donor, _ = donor(x0_a, x1_a)
                all_valid = torch.ones(6, 216, dtype=torch.bool, device=dev)
                out_adapted, attn_w = adapted.forward_query(x0_b, x1_b, attn_bias=None, key_valid_mask=all_valid)

                self.assertEqual(tuple(attn_w.shape), (6, 4, 64, 216))
                self.assertTrue(torch.allclose(out_donor, out_adapted, atol=1e-5, rtol=1e-5))

                grad_seed = torch.randn_like(out_donor)
                (out_donor * grad_seed).sum().backward()
                (out_adapted * grad_seed).sum().backward()

                self.assertTrue(torch.allclose(x0_a.grad, x0_b.grad, atol=1e-5, rtol=1e-5))
                self.assertTrue(torch.allclose(x1_a.grad, x1_b.grad, atol=1e-5, rtol=1e-5))
                for name, p_d in donor.named_parameters():
                    p_a = dict(adapted.named_parameters())[name]
                    self.assertTrue(
                        torch.allclose(p_d.grad, p_a.grad, atol=1e-4, rtol=1e-5),
                        f"Grad mismatch on {name} ({dev})",
                    )
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    def test_02_zero_init_equivalence_and_rng_isolation(self):
        for dev in self.devices:
            torch.manual_seed(666)
            if dev == "cuda":
                torch.cuda.manual_seed_all(666)
            m_t0 = _MiniTwoStreamDetector("T0", init_seed=666).to(dev)
            draw_t0 = torch.randn(8, device=dev)

            torch.manual_seed(666)
            if dev == "cuda":
                torch.cuda.manual_seed_all(666)
            m_a1 = _MiniTwoStreamDetector("A1", init_seed=666).to(dev)
            draw_a1 = torch.randn(8, device=dev)

            torch.manual_seed(666)
            if dev == "cuda":
                torch.cuda.manual_seed_all(666)
            m_a2p = _MiniTwoStreamDetector("A2p", init_seed=666).to(dev)
            draw_a2p = torch.randn(8, device=dev)

            # Post-init RNG stream must be 100% identical across T0, A1, A2p
            self.assertTrue(torch.equal(draw_t0, draw_a1))
            self.assertTrue(torch.equal(draw_t0, draw_a2p))

            # Base shared parameters must be bit-for-bit identical across T0, A1, A2p
            sd_t0 = m_t0.state_dict()
            sd_a1 = m_a1.state_dict()
            sd_a2p = m_a2p.state_dict()
            for k, v in sd_t0.items():
                self.assertTrue(torch.equal(v, sd_a1[k]), f"Base init drift in A1 at {k}")
                self.assertTrue(torch.equal(v, sd_a2p[k]), f"Base init drift in A2p at {k}")

            # Shared graft weights (r_proj, v_proj, cross_block, w_out) must match between A1 and A2p
            for k, v in sd_a1.items():
                if "roi_graft" in k:
                    self.assertTrue(torch.equal(v, sd_a2p[k]), f"Graft shared init drift at {k}")

            # Zero-init output & loss equivalence in both eval and train modes
            R_s = [torch.randn(10, 216, 128, device=dev) for _ in range(3)]
            V_s = [torch.randn(10, 64, 128, device=dev) for _ in range(3)]
            vr = torch.randint(0, 2, (10, 216), device=dev).bool()
            vv = torch.randint(0, 2, (10, 64), device=dev).bool()
            bev = torch.randn(2, 8, 4, 4, device=dev)

            m_t0.eval(); m_a1.eval(); m_a2p.eval()
            b0, s0, l0 = m_t0(R_s, V_s, vr, vv, bev)
            b1, s1, l1 = m_a1(R_s, V_s, vr, vv, bev)
            b2, s2, l2 = m_a2p(R_s, V_s, vr, vv, bev)
            self.assertTrue(torch.equal(b0, b1))
            self.assertTrue(torch.equal(b0, b2))
            self.assertTrue(torch.equal(s0, s1))
            self.assertTrue(torch.equal(s0, s2))
            self.assertEqual(float(l0.item()), float(l1.item()))
            self.assertEqual(float(l0.item()), float(l2.item()))
            self.assertEqual(m_a1.roi_head.roi_graft.last_stats["residual_norm_ratio"], 0.0)
            self.assertEqual(m_a2p.roi_head.roi_graft.last_stats["residual_norm_ratio"], 0.0)

    def test_03_optimizer_flatten_coverage_and_two_step_gradients(self):
        optim_cfg = _AttrDict({
            "OPTIMIZER": "adam_onecycle",
            "LR": 0.01,
            "WEIGHT_DECAY": 0.01,
            "MOMENTUM": 0.9,
            "MOMS": [0.95, 0.85],
            "PCT_START": 0.4,
            "DIV_FACTOR": 10,
            "DECAY_STEP_LIST": [35, 45],
            "LR_DECAY": 0.1,
            "LR_CLIP": 1e-7,
            "LR_WARMUP": False,
            "WARMUP_EPOCH": 1,
            "GRAD_NORM_CLIP": 10,
        })

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        for variant in ("A1", "A2p"):
            torch.manual_seed(666)
            model = _MiniTwoStreamDetector(variant, init_seed=666).to(dev)
            model.train()
            optimizer = build_optimizer(model, optim_cfg)
            scheduler, _ = build_scheduler(optimizer, total_iters_each_epoch=10, total_epochs=6, last_epoch=-1, optim_cfg=optim_cfg)

            audit = audit_trainable_and_optimizer_coverage(model, optimizer, expected_variant=variant)
            self.assertEqual(audit["unexpected_missing_params"], [])
            self.assertEqual(audit["duplicate_optimizer_params"], [])
            self.assertTrue(audit["graft_audit"]["w_out_zero_initialized"])
            expected_graft_tensors = 22 if variant == "A1" else 23
            self.assertEqual(audit["graft_audit"]["graft_tensor_count"], expected_graft_tensors)

            R_s = [torch.randn(8, 216, 128, device=dev) for _ in range(3)]
            V_s = [torch.randn(8, 64, 128, device=dev) for _ in range(3)]
            vr = torch.ones(8, 216, dtype=torch.bool, device=dev)
            vv = torch.ones(8, 64, dtype=torch.bool, device=dev)
            bev = torch.randn(2, 8, 4, 4, device=dev)

            # Step 1: W_out is zero, so W_out receives non-zero gradient & updates to non-zero.
            scheduler.step(0)
            snap1 = snapshot_parameters(model)
            optimizer.zero_grad()
            _, _, loss1 = model(R_s, V_s, vr, vv, bev)
            loss1.backward()
            g1 = collect_gradient_norms(model)
            self.assertGreater(g1["roi_graft_w_out"]["grad_l2_norm"], 0.0)
            self.assertTrue(g1["roi_graft_w_out"]["all_finite"])
            optimizer.step()
            d1 = collect_parameter_update_deltas(model, snap1)
            self.assertGreater(d1["roi_graft_w_out"]["delta_l2_norm"], 0.0)

            # Step 2: Now W_out != 0, so CrossBlock (QK/V/out/norms/ffn), r_proj/v_proj, and w_pos MUST update!
            scheduler.step(1)
            snap2 = snapshot_parameters(model)
            optimizer.zero_grad()
            _, _, loss2 = model(R_s, V_s, vr, vv, bev)
            loss2.backward()
            g2 = collect_gradient_norms(model)
            self.assertGreater(g2["roi_graft_cross_block"]["grad_l2_norm"], 0.0)
            self.assertEqual(
                g2["roi_graft_cross_block"]["tensor_nonzero_grad"],
                g2["roi_graft_cross_block"]["tensor_total"],
            )
            self.assertGreater(g2["roi_graft_in_proj"]["grad_l2_norm"], 0.0)
            if variant == "A2p":
                self.assertGreater(g2["roi_graft_geo_prior"]["grad_l2_norm"], 0.0)

            optimizer.step()
            d2 = collect_parameter_update_deltas(model, snap2)
            self.assertGreater(d2["roi_graft_cross_block"]["delta_l2_norm"], 0.0)
            self.assertGreater(d2["roi_graft_in_proj"]["delta_l2_norm"], 0.0)
            if variant == "A2p":
                self.assertGreater(d2["roi_graft_geo_prior"]["delta_l2_norm"], 0.0)
                self.assertNotEqual(float(model.roi_head.roi_graft.geo_prior.w_pos.item()), 1.0)

        # Verify audit catches any non-leaf direct parameter mistake!
        bad_model = _MiniTwoStreamDetector("A1", init_seed=666).to(dev)
        bad_model.roi_head.roi_graft.leaked_parent_param = nn.Parameter(torch.ones(1, device=dev))
        bad_opt = build_optimizer(bad_model, optim_cfg)
        with self.assertRaises(RuntimeError):
            audit_trainable_and_optimizer_coverage(bad_model, bad_opt, expected_variant="A1")

    def test_04_masking_empty_key_and_real_token_perturbation(self):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        for variant in ("A1", "A2p"):
            torch.manual_seed(99)
            graft = RoIGridGraft(variant=variant, chunk_size=32).to(dev)
            # Set non-zero W_out weight AND non-zero W_out bias to stress-test post-W_out query masking & empty-key skip
            with torch.no_grad():
                nn.init.normal_(graft.w_out.weight, mean=0.0, std=0.2)
                nn.init.constant_(graft.w_out.bias, 0.75)

            M = 6
            R = torch.randn(M, 216, 128, device=dev, requires_grad=True)
            V = torch.randn(M, 64, 128, device=dev, requires_grad=True)

            valid_r = torch.ones(M, 216, dtype=torch.bool, device=dev)
            valid_v = torch.ones(M, 64, dtype=torch.bool, device=dev)

            # RoI 0: partial valid keys [0..99], partial valid queries [0..31]
            valid_r[0, 100:] = False
            valid_v[0, 32:] = False
            # RoI 1: ALL-EMPTY keys!
            valid_r[1, :] = False
            # RoI 2: ALL-EMPTY queries!
            valid_v[2, :] = False
            # RoI 3: single valid key [5]
            valid_r[3, :] = False
            valid_r[3, 5] = True

            R_out, V_out = graft(R, V, valid_r, valid_v)
            self.assertTrue(torch.equal(R_out, R))
            self.assertTrue(torch.isfinite(V_out).all())

            # All-empty key RoI 1 and all-empty query RoI 2 must be untouched bit-for-bit
            self.assertTrue(torch.equal(V_out[1], V[1]))
            self.assertTrue(torch.equal(V_out[2], V[2]))
            # Invalid queries [32:] in RoI 0 must be untouched despite W_out.bias = 0.75!
            self.assertTrue(torch.equal(V_out[0, 32:], V[0, 32:]))
            # Valid queries [0:32] in RoI 0 must have changed
            self.assertGreater(float((V_out[0, :32] - V[0, :32]).abs().max().item()), 1e-4)

            # Backward must produce zero NaNs and zero grad on invalid keys of RoI 0 and all keys of RoI 1
            loss = (V_out * torch.randn_like(V_out)).sum()
            loss.backward()
            self.assertTrue(torch.isfinite(R.grad).all())
            self.assertTrue(torch.isfinite(V.grad).all())
            self.assertEqual(float(R.grad[0, 100:].abs().max().item()), 0.0)
            self.assertEqual(float(R.grad[1].abs().max().item()), 0.0)
            self.assertEqual(float(R.grad[2].abs().max().item()), 0.0)

            # Perturbation 1: perturb INVALID real keys in RoI 0 -> ZERO output change anywhere
            R_inv_pert = R.detach().clone()
            R_inv_pert[0, 100:] += 500.0
            _, V_inv_pert = graft(R_inv_pert, V.detach(), valid_r, valid_v)
            self.assertTrue(torch.equal(V_out.detach(), V_inv_pert))

            # Perturbation 2: perturb VALID real keys in RoI 0 -> RoI 0 valid queries change,
            # RoI 0 invalid queries unchanged, and ALL other RoIs [1..5] unchanged!
            R_val_pert = R.detach().clone()
            R_val_pert[0, :50] += 3.0
            _, V_val_pert = graft(R_val_pert, V.detach(), valid_r, valid_v)
            self.assertGreater(float((V_val_pert[0, :32] - V_out[0, :32]).abs().max().item()), 1e-4)
            self.assertTrue(torch.equal(V_val_pert[0, 32:], V_out[0, 32:]))
            self.assertTrue(torch.equal(V_val_pert[1:], V_out[1:]))

            # All-empty batch check (every RoI has 0 valid keys)
            all_empty_r = torch.zeros(M, 216, dtype=torch.bool, device=dev)
            _, V_all_empty = graft(R.detach(), V.detach(), all_empty_r, valid_v)
            self.assertTrue(torch.equal(V_all_empty, V.detach()))

    def test_05_chunking_32_equivalence(self):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            torch.manual_seed(2026)
            g_chunk = RoIGridGraft(variant="A2p", chunk_size=32).to(dev)
            with torch.no_grad():
                nn.init.normal_(g_chunk.w_out.weight, std=0.1)
                nn.init.normal_(g_chunk.w_out.bias, std=0.1)
            g_full = copy.deepcopy(g_chunk)
            g_full.chunk_size = None

            M = 77
            R1 = torch.randn(M, 216, 128, device=dev, requires_grad=True)
            V1 = torch.randn(M, 64, 128, device=dev, requires_grad=True)
            R2 = R1.detach().clone().requires_grad_(True)
            V2 = V1.detach().clone().requires_grad_(True)

            vr = torch.rand(M, 216, device=dev) > 0.35
            vv = torch.rand(M, 64, device=dev) > 0.25
            vr[5] = False
            vr[40] = False
            vv[19] = False

            _, V_out1 = g_chunk(R1, V1, vr, vv)
            _, V_out2 = g_full(R2, V2, vr, vv)
            self.assertTrue(torch.allclose(V_out1, V_out2, atol=1e-5, rtol=1e-5))

            w = torch.randn_like(V_out1)
            (V_out1 * w).sum().backward()
            (V_out2 * w).sum().backward()
            self.assertTrue(torch.allclose(R1.grad, R2.grad, atol=1e-5, rtol=1e-5))
            self.assertTrue(torch.allclose(V1.grad, V2.grad, atol=1e-5, rtol=1e-5))
            for n, p1 in g_chunk.named_parameters():
                p2 = dict(g_full.named_parameters())[n]
                rel_err = float((p1.grad - p2.grad).norm() / p2.grad.norm().clamp_min(1e-12))
                self.assertLess(rel_err, 1e-5, f"{n} relative grad error {rel_err}")
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    def test_06_dformerv2_rect_geopriorgen_grid_order_and_decay(self):
        # Match TEDMHead.get_dense_grid_points formula bit-for-bit
        rois = torch.tensor([[12.0, -3.5, -0.8, 3.9, 1.6, 1.56, 0.4]], dtype=torch.float32)
        for gsize in (6, 4):
            faked = rois.new_ones((gsize, gsize, gsize))
            dense_idx = faked.nonzero().repeat(1, 1, 1).float()
            local_size = rois[:, 3:6]
            ted_pts = (dense_idx + 0.5) / gsize * local_size.unsqueeze(1) - (local_size.unsqueeze(1) / 2.0)
            norm_u = normalized_roi_grid_centers(gsize)
            self.assertTrue(torch.allclose(norm_u.unsqueeze(0) * local_size.unsqueeze(1), ted_pts, atol=1e-6))
            self.assertTrue((norm_u >= -0.5).all() and (norm_u <= 0.5).all())

        geo = RectGeoPriorGen(num_heads=4, grid_size_q=4, grid_size_k=6)
        self.assertEqual(tuple(geo.pos_decay_base.shape), (1, 4, 64, 216))
        self.assertEqual(float(geo.w_pos.item()), 1.0)
        expected_decay = torch.tensor([
            np.log(1.0 - 2.0 ** (-2.0 - 4.0 * h / 4.0)) for h in range(4)
        ], dtype=torch.float32)
        self.assertTrue(torch.allclose(geo.decay, expected_decay, atol=1e-6))

        bias_fwd = geo(reverse=False)
        bias_rev = geo(reverse=True)
        self.assertEqual(tuple(bias_fwd.shape), (1, 4, 64, 216))
        self.assertEqual(tuple(bias_rev.shape), (1, 4, 216, 64))
        self.assertTrue(torch.equal(bias_fwd.transpose(-2, -1), bias_rev))
        # Index 0 is (-,-,-) corner in both 4^3 and 6^3; index 215 is (+,+,+) opposite corner in 6^3.
        # Since decay_h < 0 and w_pos = 1 > 0, near corner (0,0) must have strictly larger (less negative) bias than (0,215).
        self.assertTrue((bias_fwd[0, :, 0, 0] > bias_fwd[0, :, 0, 215]).all())

    def test_07_config_inheritance_and_ted_head_stage_and_strict_mm_hooks(self):
        cfg_t0 = _load_merged_yaml("tools/cfgs/models/kitti/VirConv-T.yaml")
        cfg_a1 = _load_merged_yaml("tools/experiments/virconv_graft/cfgs/VirConv-T-A1.yaml")
        cfg_a2p = _load_merged_yaml("tools/experiments/virconv_graft/cfgs/VirConv-T-A2p.yaml")

        self.assertIn(cfg_t0.OPTIMIZATION.BATCH_SIZE_PER_GPU, (2, 4))
        self.assertEqual(cfg_a1.OPTIMIZATION.BATCH_SIZE_PER_GPU, 2)
        self.assertEqual(cfg_a2p.OPTIMIZATION.BATCH_SIZE_PER_GPU, 2)

        for c in (cfg_t0, cfg_a1, cfg_a2p):
            self.assertEqual(c.OPTIMIZATION.NUM_EPOCHS, 60)
            self.assertEqual(c.OPTIMIZATION.OPTIMIZER, "adam_onecycle")
            self.assertEqual(c.OPTIMIZATION.LR, 0.01)
            self.assertEqual(c.OPTIMIZATION.DIV_FACTOR, 10)
            self.assertEqual(c.OPTIMIZATION.PCT_START, 0.4)
            self.assertEqual(list(c.OPTIMIZATION.MOMS), [0.95, 0.85])
            self.assertEqual(c.OPTIMIZATION.WEIGHT_DECAY, 0.01)
            self.assertEqual(c.OPTIMIZATION.GRAD_NORM_CLIP, 10)
            self.assertFalse(c.OPTIMIZATION.LR_WARMUP)

        # Compare everything outside MODEL.ROI_HEAD.ROI_GRAFT and OPTIMIZATION.BATCH_SIZE_PER_GPU: must be 100% identical to T0!
        c0_strip = copy.deepcopy(cfg_t0)
        c1_strip = copy.deepcopy(cfg_a1)
        c2_strip = copy.deepcopy(cfg_a2p)
        c0_strip["OPTIMIZATION"].pop("BATCH_SIZE_PER_GPU")
        c1_strip["OPTIMIZATION"].pop("BATCH_SIZE_PER_GPU")
        c2_strip["OPTIMIZATION"].pop("BATCH_SIZE_PER_GPU")
        c1_strip["MODEL"]["ROI_HEAD"].pop("ROI_GRAFT")
        c2_strip["MODEL"]["ROI_HEAD"].pop("ROI_GRAFT")
        self.assertEqual(dict(c0_strip), dict(c1_strip))
        self.assertEqual(dict(c0_strip), dict(c2_strip))

        # Test NeighborVoxelSAModuleMSG & TEDMHead with mocked compiled CUDA extensions
        import importlib.util

        fake_pn2_cuda = types.ModuleType("pcdet.ops.pointnet2.pointnet2_stack.pointnet2_stack_cuda")
        fake_pn2_utils = types.ModuleType("pcdet.ops.pointnet2.pointnet2_stack.pointnet2_utils")
        fake_iou3d = types.ModuleType("pcdet.ops.iou3d_nms.iou3d_nms_utils")
        fake_roiaware = types.ModuleType("pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils")
        fake_spconv_utils = types.ModuleType("pcdet.utils.spconv_utils")

        def _fake_grouping(src, src_cnt, idx, new_cnt):
            M, nsample = idx.shape
            C = src.shape[1]
            return src.new_zeros((M, C, nsample)) + src[:1].T.unsqueeze(-1)

        fake_pn2_utils.grouping_operation = _fake_grouping
        fake_spconv_utils.generate_voxel2pinds = lambda sp: torch.zeros(
            (sp.batch_size, *sp.spatial_shape), dtype=torch.int32, device=sp.features.device
        )
        fake_spconv_utils.find_all_spconv_keys = lambda model: set()
        fake_spconv_utils.replace_feature = lambda sp, feat: sp
        fake_spconv_utils.spconv = types.SimpleNamespace(
            SparseModule=nn.Module,
            SparseSequential=nn.Sequential,
            SubMConv3d=nn.Identity,
            SparseConv3d=nn.Identity,
            SparseInverseConv3d=nn.Identity,
            SubMConv2d=nn.Identity,
            SparseConv2d=nn.Identity,
            SparseInverseConv2d=nn.Identity,
            SparseConvTensor=object,
        )

        def _fake_iou3d_gpu(boxes_a, boxes_b):
            out = boxes_a.new_full((boxes_a.shape[0], boxes_b.shape[0]), 0.05)
            out[: max(1, boxes_a.shape[0] // 2), :] = 0.78
            return out

        fake_iou3d.boxes_iou3d_gpu = _fake_iou3d_gpu
        fake_iou3d.nms_gpu = lambda boxes, scores, thresh, pre_maxsize=None: (
            torch.arange(min(boxes.shape[0], 8), device=boxes.device, dtype=torch.long),
            None,
        )
        fake_iou3d.nms_normal_gpu = fake_iou3d.nms_gpu

        patched_modules = {
            "pcdet.ops.pointnet2.pointnet2_stack.pointnet2_utils": fake_pn2_utils,
            "pcdet.ops.iou3d_nms.iou3d_nms_utils": fake_iou3d,
            "pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils": fake_roiaware,
            "pcdet.utils.spconv_utils": fake_spconv_utils,
        }
        def _noop_jit(*args, **kwargs):
            if len(args) == 1 and callable(args[0]) and not kwargs:
                return args[0]
            return lambda fn: fn

        fake_numba = types.ModuleType("numba")
        fake_numba.jit = _noop_jit
        fake_numba.njit = _noop_jit
        fake_numba.prange = range
        fake_numba.cuda = types.SimpleNamespace(jit=_noop_jit, is_available=lambda: False)

        fake_skimage = types.ModuleType("skimage")
        fake_skimage.io = types.ModuleType("skimage.io")
        fake_skimage.transform = types.ModuleType("skimage.transform")

        fake_prefetch = types.ModuleType("prefetch_generator")
        fake_prefetch.BackgroundGenerator = lambda it: it

        optional_stubs = {
            "easydict": types.SimpleNamespace(EasyDict=_AttrDict),
            "numba": fake_numba,
            "skimage": fake_skimage,
            "skimage.io": fake_skimage.io,
            "skimage.transform": fake_skimage.transform,
            "prefetch_generator": fake_prefetch,
            "pcdet.ops.pointnet2.pointnet2_stack.pointnet2_stack_cuda": fake_pn2_cuda,
            "pcdet.ops.pointnet2.pointnet2_batch.pointnet2_batch_cuda": types.ModuleType("pointnet2_batch_cuda"),
            "pcdet.ops.roipoint_pool3d.roipoint_pool3d_cuda": types.ModuleType("roipoint_pool3d_cuda"),
            "pcdet.ops.roiaware_pool3d.roiaware_pool3d_cuda": types.ModuleType("roiaware_pool3d_cuda"),
            "pcdet.ops.votr_ops.votr_ops_cuda": types.ModuleType("votr_ops_cuda"),
            "pcdet.ops.iou3d_nms.iou3d_nms_cuda": types.ModuleType("iou3d_nms_cuda"),
        }
        for mod_key, stub_obj in optional_stubs.items():
            top_pkg = mod_key.split(".")[0]
            try:
                spec = importlib.util.find_spec(mod_key)
            except (ModuleNotFoundError, ValueError):
                spec = None
            if spec is None and top_pkg not in sys.modules:
                patched_modules[mod_key] = stub_obj
            elif spec is None:
                patched_modules[mod_key] = stub_obj
        with mock.patch.dict(sys.modules, patched_modules):
            from pcdet.ops.pointnet2.pointnet2_stack import voxel_pool_modules, voxel_query_utils

            def _mock_vq_forward(self_vq, new_coords, xyz, xyz_cnt, new_xyz, new_cnt, features, v2p):
                M = new_coords.shape[0]
                C = features.shape[1]
                empty = torch.zeros(M, dtype=torch.bool, device=features.device)
                if self_vq.radius < 0.6:
                    empty[::2] = True  # half empty at small radius
                else:
                    empty[::4] = True  # quarter empty at larger radius -> OR across radii = ~empty[::4]
                gf = features[:1].T.unsqueeze(0).expand(M, C, self_vq.nsample).clone()
                gx = new_xyz.unsqueeze(-1).expand(M, 3, self_vq.nsample).clone()
                return gf, gx, empty

            with mock.patch.object(voxel_query_utils.VoxelQueryAndGrouping, "forward", _mock_vq_forward):
                msg = voxel_pool_modules.NeighborVoxelSAModuleMSG(
                    query_ranges=[[2, 2, 2], [4, 4, 4]],
                    radii=[0.4, 0.8],
                    nsamples=[4, 4],
                    mlps=[[16, 32, 32], [16, 32, 32]],
                )
                xyz = torch.randn(10, 3)
                cnt = torch.tensor([10], dtype=torch.int32)
                nxyz = torch.randn(8, 3)
                ncnt = torch.tensor([8], dtype=torch.int32)
                ncoords = torch.zeros(8, 4, dtype=torch.int32)
                feats = torch.randn(10, 16)
                v2p = torch.zeros(1, 4, 4, 4, dtype=torch.int32)

                # Legacy default call returns ONLY features
                only_feat = msg(xyz, cnt, nxyz, ncnt, ncoords, feats, v2p)
                self.assertIsInstance(only_feat, torch.Tensor)
                self.assertEqual(tuple(only_feat.shape), (8, 64))

                # New flag returns (features, valid_mask) OR-ed across radii
                feat2, vmask = msg(xyz, cnt, nxyz, ncnt, ncoords, feats, v2p, return_valid_mask=True)
                self.assertTrue(torch.equal(only_feat, feat2))
                expected_valid = torch.ones(8, dtype=torch.bool)
                expected_valid[::4] = False
                self.assertTrue(torch.equal(vmask, expected_valid))

                # Now instantiate TEDMHead with A2p config and verify:
                # 1) graft runs ONLY on stage i == self.rot_num - 1 (even in training when pool arg is 0!)
                # 2) strict MM check raises RuntimeError if multi_scale_3d_features_mm is missing!
                from pcdet.models.roi_heads.ted_head import TEDMHead

                head_cfg = copy.deepcopy(cfg_a2p.MODEL.ROI_HEAD)
                head_cfg.TARGET_CONFIG.STAGE0.ROI_PER_IMAGE = 8
                head_cfg.TARGET_CONFIG.STAGE1.ROI_PER_IMAGE = 8
                head_cfg.TARGET_CONFIG.STAGE2.ROI_PER_IMAGE = 8
                dev_ted = "cuda" if torch.cuda.is_available() else "cpu"
                ted = TEDMHead(
                    input_channels={"x_conv3": 64, "x_conv4": 64},
                    model_cfg=head_cfg,
                    point_cloud_range=np.array([0.0, -40.0, -3.0, 70.4, 40.0, 1.0], dtype=np.float32),
                    voxel_size=[0.05, 0.05, 0.05],
                    num_class=1,
                ).to(dev_ted)

                class _FakeSpTensor:
                    def __init__(self, n=12, c=64, bs=2):
                        self.features = torch.randn(n, c, device=dev_ted)
                        idx = torch.zeros(n, 4, dtype=torch.int32, device=dev_ted)
                        idx[n // 2 :, 0] = 1
                        self.indices = idx
                        self.spatial_shape = [10, 20, 20]
                        self.batch_size = bs

                def _make_batch(include_mm=True, with_trans=False, rot_n=3):
                    bd = {
                        "batch_size": 2,
                        "rois": torch.tensor([
                            [[15.0, 0.0, -1.0, 3.9, 1.6, 1.56, 0.0]] * 4,
                            [[25.0, 2.0, -1.0, 3.9, 1.6, 1.56, 0.2]] * 4,
                        ], dtype=torch.float32, device=dev_ted),
                        "roi_scores": torch.ones(2, 4, device=dev_ted),
                        "roi_labels": torch.ones(2, 4, dtype=torch.long, device=dev_ted),
                        "st_features_2d": torch.randn(2, 256, 20, 20, device=dev_ted),
                        "multi_scale_3d_strides": {"x_conv3": 4, "x_conv4": 8},
                        "gt_boxes": torch.tensor([
                            [[15.0, 0.0, -1.0, 3.9, 1.6, 1.56, 0.0, 1.0]],
                            [[25.0, 2.0, -1.0, 3.9, 1.6, 1.56, 0.2, 1.0]],
                        ], dtype=torch.float32, device=dev_ted),
                        "aug_param": torch.zeros(2, 3, device=dev_ted),
                        "image_shape": torch.tensor([[375, 1242], [375, 1242]], device=dev_ted),
                        "calib": [None, None],
                    }
                    suffixes = ["", "1", "2"][:rot_n] if with_trans else [""]
                    for s in suffixes:
                        bd["multi_scale_3d_features" + s] = {
                            "x_conv3": _FakeSpTensor(),
                            "x_conv4": _FakeSpTensor(),
                        }
                        if include_mm:
                            bd["multi_scale_3d_features_mm" + s] = {
                                "x_conv3": _FakeSpTensor(),
                                "x_conv4": _FakeSpTensor(),
                            }
                    if with_trans:
                        tp = torch.zeros(2, rot_n, 3, device=dev_ted)
                        tp[:, :, 2] = 1.0
                        bd["transform_param"] = tp
                    return bd

                call_counter = {"count": 0}
                orig_graft_fwd = ted.roi_graft.forward

                def _counted_fwd(*a, **kw):
                    call_counter["count"] += 1
                    return orig_graft_fwd(*a, **kw)

                # Training forward (no transform_param -> pool arg is always 0, 3 stages -> graft called EXACTLY once!)
                ted.train()
                for lyr in ted.proposal_target_layers:
                    lyr.record_sampling_stats = True
                with mock.patch.object(ted.roi_graft, "forward", side_effect=_counted_fwd):
                    ted(_make_batch(include_mm=True, with_trans=False))
                self.assertEqual(call_counter["count"], 1)
                samp_stats = summarize_proposal_target_sampling(ted)
                self.assertIn("stage_1", samp_stats["stages"])
                self.assertIn("stage_2", samp_stats["stages"])

                loss_rcnn, tb_dict = ted.get_loss({})
                self.assertTrue(torch.isfinite(loss_rcnn))
                self.assertIn("rcnn_s2_fusion_cls", tb_dict)
                self.assertIn("graft/active_roi_rate", tb_dict)

                # Eval forward with dynamic stage count rot_num=2 -> graft called EXACTLY once (at i=1)!
                call_counter["count"] = 0
                ted.eval()
                ted.graft_diag_export_enabled = True
                with mock.patch.object(ted.roi_graft, "forward", side_effect=_counted_fwd):
                    out_bd = ted(_make_batch(include_mm=True, with_trans=True, rot_n=2))
                self.assertEqual(ted.rot_num, 2)
                self.assertEqual(call_counter["count"], 1)
                self.assertIn("graft_diag_payload", out_bd)
                self.assertEqual(len(out_bd["graft_diag_payload"]["stage_boxes"]), 2)

                # Missing MM features MUST raise RuntimeError when graft is active!
                with self.assertRaises(RuntimeError):
                    ted(_make_batch(include_mm=False, with_trans=True, rot_n=2))

    def test_08_diagnostics_kitti_parser_split_audit_and_summary_tool(self):
        # 1. Verify KITTI R11 + R40 parser on real VirConv-T output log if available
        real_log = REPO_ROOT / "output" / "mini1200_baseline" / "train.log"
        if real_log.is_file():
            ep_map = parse_all_epochs_from_log_text(real_log.read_text(encoding="utf-8", errors="replace"))
            self.assertIn(60, ep_map)
            self.assertAlmostEqual(ep_map[60]["Car_3d/moderate_R40"], 87.9332, places=3)
            self.assertIn("Car_3d/moderate_R11", ep_map[60])
            self.assertIn("Car_bev/moderate_R11", ep_map[60])

        # 2. Verify real local KITTI-mini split binding & leakage rejection
        local_kitti = Path(r"E:\litianhong\kitti")
        local_mini = Path(r"E:\litianhong\kitti_mini_1200_seed1024")
        if local_kitti.is_dir() and local_mini.is_dir():
            cfg_test = _load_merged_yaml("tools/experiments/virconv_graft/cfgs/VirConv-T-A1.yaml")
            ds_audit = bind_dataset_protocol(cfg_test, local_kitti, local_mini, full_kitti=False)
            self.assertEqual(ds_audit["train_frames"], 1200)
            self.assertEqual(ds_audit["val_frames"], 3769)
            self.assertEqual(ds_audit["train_val_overlap"], 0)
            for db_item in ds_audit["db_audit"]:
                self.assertEqual(db_item["val_overlap_count"], 0)
                self.assertEqual(db_item["outside_train_count"], 0)

        # 3. Verify 3-category miss decomposition, same-ID 0.7 crossings, and summarize_graft.py
        gt_boxes = np.array([
            [10.0, 0.0, -1.0, 3.9, 1.6, 1.56, 0.0],   # 0-20m: init 0.75 -> same-ID refined 0.65 (down_07, miss_refine_lt07)
            [25.0, 0.0, -1.0, 3.9, 1.6, 1.56, 0.0],   # 20-40m: init 0.60 -> same-ID refined 0.80 -> final 0.80 (up_07, hit)
            [30.0, 5.0, -1.0, 3.9, 1.6, 1.56, 0.0],   # 20-40m: init 0.55 -> refined 0.74 -> final 0.0 (up_07, miss_postproc_drop)
            [45.0, 0.0, -1.0, 3.9, 1.6, 1.56, 0.0],   # 40m+: init 0.20 -> refined 0.30 -> final 0.0 (miss_init_lt05)
            [48.0, 2.0, -1.0, 3.9, 1.6, 1.56, 0.0],   # 40m+: init 0.40 -> refined 0.76 -> final 0.76 (up_07, rescued_from_lt05, hit)
        ], dtype=np.float32)
        iou_init = np.array([[0.75, 0.10, 0.10, 0.20, 0.10],
                             [0.10, 0.60, 0.55, 0.05, 0.40]])
        iou_ref = np.array([[0.65, 0.10, 0.10, 0.30, 0.10],
                            [0.20, 0.80, 0.74, 0.10, 0.76]])
        iou_fin = np.array([[0.20, 0.80, 0.00, 0.00, 0.76]])

        recs_t0 = build_frame_gt_records("000001", gt_boxes, iou_init, iou_ref, iou_fin)
        agg_t0 = aggregate_gt_records(recs_t0, processed_frame_ids=["000001"], expected_frame_count=1)
        b_all = agg_t0["buckets"]["All"]
        self.assertEqual(b_all["gt_count"], 5)
        self.assertEqual(b_all["final_hit_07"], 2)
        self.assertEqual(b_all["rescued_from_lt05"], 1)
        self.assertEqual(b_all["same_id_up_07"], 3)
        self.assertEqual(b_all["same_id_down_07"], 1)
        self.assertEqual(b_all["same_id_net_up_07"], 2)
        self.assertEqual(b_all["postproc_lost_any"], 1)
        self.assertEqual(b_all["miss_init_lt05"], 1)
        self.assertEqual(b_all["miss_refine_lt07"], 1)
        self.assertEqual(b_all["miss_postproc_drop"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            # Verify fresh output dir guard refuses pre-existing files without deleting them
            occupied = tmp_root / "occupied_out"
            occupied.mkdir()
            marker = occupied / "checkpoint_epoch_1.pth"
            marker.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                verify_fresh_output_dir(occupied)
            self.assertTrue(marker.is_file())

            # Test summarize_runs on paired T0 / A1 / A2p AND verify contamination detection on batch=4 T0
            def _make_mock_run(rdir: Path, variant: str, batch: int, updates: int, mod_ap: float, recs):
                rdir.mkdir(parents=True)
                (rdir / "protocol.json").write_text(json.dumps({
                    "variant": variant,
                    "seed": 666,
                    "pretrained_weights_loaded": False,
                    "effective_batch_size": batch,
                    "expected_total_updates": updates,
                    "dataset_audit": {"train_frames": 1200, "val_frames": 3769},
                    "optimization": {"optimizer": "adam_onecycle", "peak_lr": 0.01},
                }), encoding="utf-8")
                eval60 = rdir / "eval" / "epoch_60"
                eval60.mkdir(parents=True)
                metrics = {
                    "Car_3d/easy_R40": mod_ap + 4.5,
                    "Car_3d/moderate_R40": mod_ap,
                    "Car_3d/hard_R40": mod_ap - 1.2,
                    "Car_bev/moderate_R40": mod_ap + 5.1,
                    "Car_3d/moderate_R11": mod_ap - 0.8,
                    "Car_bev/moderate_R11": mod_ap + 1.0,
                    "ms_per_frame": 92.5,
                    "peak_gpu_mem_mb": 6400.0,
                    "unique_val_frames": 3769.0,
                }
                (eval60 / "diagnostic_summary.json").write_text(json.dumps({
                    "unique_frame_count": 3769,
                    "metrics": metrics,
                    "distance_diagnostics": aggregate_gt_records(recs),
                    "graft_inference_stats": {"active_roi_rate": 0.91, "residual_norm_ratio": 0.14},
                }), encoding="utf-8")
                write_gt_records_csv(eval60 / "gt_diagnostics.csv", recs)

            recs_a1 = copy.deepcopy(recs_t0)
            recs_a1[0]["same_id_refined_iou"] = 0.74
            recs_a1[0]["max_refined_iou"] = 0.74
            recs_a1[0]["max_final_iou"] = 0.74
            recs_a1[0]["down_07"] = 0
            recs_a1[0]["final_hit_07"] = 1
            recs_a1[0]["miss_category"] = "hit"

            _make_mock_run(tmp_root / "T0_bs2", "T0", 2, 36000, 88.00, recs_t0)
            _make_mock_run(tmp_root / "A1_bs2", "A1", 2, 36000, 88.35, recs_a1)
            _make_mock_run(tmp_root / "A2p_bs2", "A2p", 2, 36000, 88.33, recs_a1)
            _make_mock_run(tmp_root / "T0_legacy_bs4", "T0", 4, 18000, 87.9332, recs_t0)

            summary = summarize_runs(
                [
                    ("T0", tmp_root / "T0_bs2", None),
                    ("A1", tmp_root / "A1_bs2", None),
                    ("A2p", tmp_root / "A2p_bs2", None),
                    ("T0_bs4_ref", tmp_root / "T0_legacy_bs4", None),
                ],
                baseline_name="T0",
                target_epoch=60,
                output_dir=tmp_root / "summary_out",
            )
            self.assertEqual(summary["protocol_parity_issues"]["T0"], [])
            self.assertEqual(summary["protocol_parity_issues"]["A1"], [])
            self.assertEqual(summary["protocol_parity_issues"]["A2p"], [])
            self.assertTrue(len(summary["protocol_parity_issues"]["T0_bs4_ref"]) > 0)
            self.assertEqual(
                summary["gt_paired_comparisons"]["A1 vs T0"]["buckets"]["All"]["net_final_hit_07"],
                1,
            )
            self.assertTrue((tmp_root / "summary_out" / "summary.md").is_file())
            self.assertTrue((tmp_root / "summary_out" / "comparison.csv").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
