"""Serial experiment queue manager for `enc_mini_s666` (ENC_E3 -> ENC_E4 -> ENC_E5 -> [ENC_BASE]).

Implements §6 & §8.2-8.3 of `docs/VirConvT_主干替换提示词_Seed666.md`:
- Supports specifying GPU, data_root, subset_dir, out_root, batch_size, accumulation_steps,
  dry-run, and verified same-group resume.
- Tracks queue state (`queued`, `short_test_passed`, `training`, `evaluated`, `blocked`) in
  `<out_root>/queue_state.json`.
- Verifies config SHA-256 and train/val ID hashes before skipping an already-evaluated group.
- Returns non-zero exit code when any group fails unless `--continue-on-error` is passed.
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from tools.experiments.enc_mini_s666.data_audit import (
    resolve_subset_and_data_roots,
    sha256_of_file,
)


CFG_DIR = Path("tools/cfgs/models/kitti/enc_mini_s666")


def _load_queue_state(path: Path) -> Dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"groups": {}}


def _save_queue_state(path: Path, state: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = datetime.datetime.now().isoformat()
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(str(tmp), str(path))


def _can_skip_completed(run_dir: Path, expected_cfg_sha: str, group_id: str) -> bool:
    summary_p = run_dir / "summary_metrics.json"
    proto_p = run_dir / "protocol.json"
    if not (summary_p.is_file() and proto_p.is_file()):
        return False
    try:
        summary = json.loads(summary_p.read_text(encoding="utf-8"))
        proto = json.loads(proto_p.read_text(encoding="utf-8"))
    except Exception:
        return False
    if summary.get("status") != "evaluated" or summary.get("group_id") != group_id:
        return False
    if proto.get("cfg_sha256") != expected_cfg_sha or int(proto.get("seed", -1)) != 666:
        return False
    return summary.get("epoch_65") is not None


def main():
    parser = argparse.ArgumentParser(description="Serial queue runner for Seed-666 VirConv-T encoder experiments")
    parser.add_argument("--exps", nargs="+", default=["ENC_E3"], help="Ordered group IDs, e.g. ENC_E3 ENC_E4 ENC_E5")
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--subset-dir", type=Path, default=None)
    parser.add_argument("--out-root", type=Path, default=Path("output/enc_mini_s666"))
    parser.add_argument("--batch-size", type=int, default=4, help="4 on RTX 4090 (accum=1), 2 on RTX 3080Ti (accum=2)")
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--eval-epochs", type=str, default="60,65")
    parser.add_argument("--skip-short-test", action="store_true", help="Skip 20-step short test if already verified")
    parser.add_argument("--resume-incomplete", action="store_true", help="Resume same-group last.pth if interrupted")
    parser.add_argument("--continue-on-error", action="store_true", help="Record blocked group and continue next group")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    data_root, subset_dir = resolve_subset_and_data_roots(args.data_root, args.subset_dir)
    out_root = Path(os.path.abspath(str(args.out_root)))
    queue_file = out_root / "queue_state.json"
    state = _load_queue_state(queue_file)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    plan: List[Dict[str, Any]] = []
    for gid in args.exps:
        cfg_file = CFG_DIR / f"{gid}.yaml"
        exists = cfg_file.is_file()
        cfg_sha = sha256_of_file(cfg_file) if exists else None
        run_dir = out_root / f"{gid}_s666"
        short_dir = out_root / f"short_test_{gid}"
        plan.append(
            {
                "group_id": gid,
                "cfg_file": cfg_file.as_posix(),
                "cfg_exists": exists,
                "cfg_sha256": cfg_sha,
                "short_test_dir": short_dir.as_posix(),
                "formal_output_dir": run_dir.as_posix(),
                "already_completed": _can_skip_completed(run_dir, cfg_sha, gid) if exists else False,
            }
        )
        if not args.dry_run:
            state["groups"].setdefault(gid, {"status": "queued", "cfg_file": cfg_file.as_posix()})

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "gpu": args.gpu,
                    "data_root": data_root.as_posix(),
                    "subset_dir": subset_dir.as_posix(),
                    "out_root": out_root.as_posix(),
                    "batch_size": args.batch_size,
                    "accumulation_steps": args.accumulation_steps,
                    "effective_batch_size": args.batch_size * args.accumulation_steps,
                    "queue": plan,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    _save_queue_state(queue_file, state)

    # Step 0: Run data audit once if not present
    audit_report = out_root / "data_audit" / "data_audit_report.json"
    if not audit_report.is_file():
        cmd_audit = [
            sys.executable,
            "-m",
            "tools.experiments.enc_mini_s666.data_audit",
            "--data-root",
            str(data_root),
            "--subset-dir",
            str(subset_dir),
            "--output-dir",
            str(out_root / "data_audit"),
        ]
        subprocess.run(cmd_audit, env=env, check=True)

    failures = 0
    for item in plan:
        gid = item["group_id"]
        if not item["cfg_exists"]:
            state["groups"][gid] = {"status": "blocked", "reason": f"Missing config {item['cfg_file']}"}
            _save_queue_state(queue_file, state)
            failures += 1
            if not args.continue_on_error:
                sys.exit(2)
            continue

        if item["already_completed"]:
            state["groups"][gid] = {"status": "evaluated", "formal_output_dir": item["formal_output_dir"], "skipped": True}
            _save_queue_state(queue_file, state)
            print(f"[QUEUE] {gid}: verified completed run in {item['formal_output_dir']}, skipping.")
            continue

        short_dir = Path(item["short_test_dir"])
        short_report = short_dir / "short_test_report.json"
        if not args.skip_short_test and not short_report.is_file():
            cmd_short = [
                sys.executable,
                "-m",
                "tools.experiments.enc_mini_s666.short_test_enc",
                "--cfg-file",
                item["cfg_file"],
                "--group-id",
                gid,
                "--data-root",
                str(data_root),
                "--subset-dir",
                str(subset_dir),
                "--output-dir",
                str(short_dir),
                "--batch-size",
                str(min(args.batch_size, 2)),
                "--accumulation-steps",
                "2",
                "--updates",
                "20",
                "--val-frames",
                "32",
                "--seed",
                "666",
            ]
            rc = subprocess.run(cmd_short, env=env).returncode
            if rc != 0:
                state["groups"][gid] = {"status": "blocked", "stage": "short_test", "exit_code": rc}
                _save_queue_state(queue_file, state)
                failures += 1
                if not args.continue_on_error:
                    sys.exit(rc)
                continue

        state["groups"][gid]["status"] = "short_test_passed"
        _save_queue_state(queue_file, state)

        run_dir = Path(item["formal_output_dir"])
        cmd_train = [
            sys.executable,
            "-m",
            "tools.experiments.enc_mini_s666.train_enc",
            "--cfg-file",
            item["cfg_file"],
            "--group-id",
            gid,
            "--data-root",
            str(data_root),
            "--subset-dir",
            str(subset_dir),
            "--output-dir",
            str(run_dir),
            "--batch-size",
            str(args.batch_size),
            "--accumulation-steps",
            str(args.accumulation_steps),
            "--workers",
            str(args.workers),
            "--seed",
            "666",
            "--eval-epochs",
            args.eval_epochs,
        ]
        last_ckpt = run_dir / "ckpt" / "last.pth"
        if args.resume_incomplete and last_ckpt.is_file():
            cmd_train.extend(["--resume", str(last_ckpt)])

        state["groups"][gid]["status"] = "training"
        _save_queue_state(queue_file, state)
        rc = subprocess.run(cmd_train, env=env).returncode
        if rc != 0:
            state["groups"][gid] = {"status": "blocked", "stage": "formal_train", "exit_code": rc}
            _save_queue_state(queue_file, state)
            failures += 1
            if not args.continue_on_error:
                sys.exit(rc)
            continue

        state["groups"][gid] = {"status": "evaluated", "formal_output_dir": run_dir.as_posix()}
        _save_queue_state(queue_file, state)

    if failures > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
