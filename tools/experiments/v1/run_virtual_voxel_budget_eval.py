"""Inference-only fixed-budget virtual-voxel evaluation for an existing VirConv checkpoint."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import random
import sys

import numpy as np

from .runtime_adapter import VirtualVoxelExperimentAdapter


DEFAULT_CFG = "tools/cfgs/models/kitti/VirConv-T.yaml"
DEFAULT_CKPT = "output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth"
DEFAULT_OUTPUT_ROOT = "output/20260824_虚拟体素证据选择验证_v01"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg_file", default=DEFAULT_CFG, help="VirConv model YAML; source file is read only")
    parser.add_argument("--ckpt", default=DEFAULT_CKPT, help="existing checkpoint; source file is read only")
    parser.add_argument("--strategy", choices=("stvd", "random", "complementary"), required=True)
    parser.add_argument("--budget_mode", choices=("stvd", "ratio"), default="stvd")
    parser.add_argument("--budget_ratio", type=float, default=0.20, help="only used with --budget_mode ratio")
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--output_root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--save_to_file", action="store_true", help="also write KITTI-format detections")
    parser.add_argument("--stats_only", action="store_true", help="run dataset sampling statistics without CUDA inference")
    parser.add_argument("--max_samples", type=int, default=0, help="required positive value with --stats_only")
    args = parser.parse_args()
    if args.workers != 0:
        parser.error("--workers must be 0: the sampling adapter keeps process-local per-frame state")
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")
    if not 0.0 <= args.budget_ratio <= 1.0:
        parser.error("--budget_ratio must be in [0, 1]")
    if args.stats_only and args.max_samples < 1:
        parser.error("--stats_only requires --max_samples >= 1")
    if not args.stats_only and args.max_samples != 0:
        parser.error("--max_samples is available only with --stats_only")
    for supplied_path, flag in ((args.cfg_file, "--cfg_file"), (args.ckpt, "--ckpt")):
        if not Path(supplied_path).is_file():
            parser.error(f"{flag} does not name an existing file: {supplied_path}")
    return args


def _run_dir(args: argparse.Namespace) -> Path:
    budget_label = "stvd_budget" if args.budget_mode == "stvd" else f"ratio_{args.budget_ratio:.2f}"
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path(args.output_root) / f"{args.strategy}_{budget_label}_seed{args.seed}_{stamp}"


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> int:
    args = parse_args()
    run_dir = _run_dir(args)
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "arguments.json").write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Deferred imports preserve a dependency-free --help path and make missing runtime packages explicit.
    try:
        import torch
        from pcdet.config import cfg, cfg_from_yaml_file, log_config_to_file
        from pcdet.datasets import build_dataloader
        from pcdet.models import build_network
        from pcdet.utils import common_utils
        from tools.eval_utils import eval_utils
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "VirConv dependencies are unavailable. Activate the same environment used for the existing checkpoint "
            "(PyTorch, numba, spconv and project extensions are required)."
        ) from error

    _seed_everything(args.seed)
    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.TAG = Path(args.cfg_file).stem
    cfg.EXP_GROUP_PATH = "experiments/virtual_voxel_budget"
    logger = common_utils.create_logger(run_dir / "evaluation.log", rank=0)
    logger.info("Fixed-budget virtual-voxel experiment")
    log_config_to_file(cfg, logger=logger)
    adapter = VirtualVoxelExperimentAdapter(
        args.strategy, args.budget_mode, args.budget_ratio, args.seed, run_dir
    )
    adapter.install()
    try:
        test_set, test_loader, _ = build_dataloader(
            dataset_cfg=cfg.DATA_CONFIG,
            class_names=cfg.CLASS_NAMES,
            batch_size=args.batch_size,
            dist=False,
            workers=0,
            logger=logger,
            training=False,
        )
        if args.stats_only:
            for index in range(min(args.max_samples, len(test_set))):
                test_set[index]
            logger.info("Dataset-only sampling statistics completed for %d frames", len(adapter.rows))
        else:
            model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=test_set)
            model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=False)
            model.cuda()
            with torch.no_grad():
                eval_utils.eval_one_epoch(
                    cfg, model, test_loader, "checkpoint", logger, dist_test=False,
                    result_dir=run_dir / "eval", save_to_file=args.save_to_file,
                )
    finally:
        adapter.uninstall()
        summary_path = adapter.write_summary()
        logger.info("Virtual-voxel statistics saved to %s", summary_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
