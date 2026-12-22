"""Run V2 distance-stratified virtual-voxel evidence selection on VirConv-T."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import random
import sys

import numpy as np

from .runtime_adapter_v2 import DistanceStratifiedExperimentAdapter


DEFAULT_CFG = "tools/cfgs/models/kitti/VirConv-T.yaml"
DEFAULT_CKPT = "output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth"
DEFAULT_OUTPUT_ROOT = "output/20260826_距离分层互补证据验证_v02"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg_file", default=DEFAULT_CFG)
    parser.add_argument("--ckpt", default=DEFAULT_CKPT)
    parser.add_argument("--strategy", required=True, choices=("stvd", "random_stratified", "complementary_stratified"))
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--output_root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--save_to_file", action="store_true")
    parser.add_argument("--stats_only", action="store_true")
    parser.add_argument("--max_samples", type=int, default=0)
    args = parser.parse_args()
    if args.workers != 0:
        parser.error("--workers must be 0 for the process-local V2 adapter")
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")
    if args.stats_only and args.max_samples < 1:
        parser.error("--stats_only requires --max_samples >= 1")
    if not args.stats_only and args.max_samples != 0:
        parser.error("--max_samples is available only with --stats_only")
    for path, flag in ((args.cfg_file, "--cfg_file"), (args.ckpt, "--ckpt")):
        if not Path(path).is_file():
            parser.error(f"{flag} does not name an existing file: {path}")
    return args


def _run_dir(args: argparse.Namespace) -> Path:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path(args.output_root) / f"{args.strategy}_seed{args.seed}_{stamp}"


def main() -> int:
    args = parse_args()
    run_dir = _run_dir(args)
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "arguments.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        import torch
        from pcdet.config import cfg, cfg_from_yaml_file, log_config_to_file
        from pcdet.datasets import build_dataloader
        from pcdet.models import build_network
        from pcdet.utils import common_utils
        from tools.eval_utils import eval_utils
    except ModuleNotFoundError as error:
        raise RuntimeError("Activate the full VirConv runtime environment (PyTorch, numba, spconv, compiled extensions).") from error

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.TAG = Path(args.cfg_file).stem
    cfg.EXP_GROUP_PATH = "experiments/distance_stratified_v2"
    logger = common_utils.create_logger(run_dir / "evaluation.log", rank=0)
    log_config_to_file(cfg, logger=logger)
    adapter = DistanceStratifiedExperimentAdapter(args.strategy, args.seed, run_dir)
    adapter.install()
    try:
        test_set, test_loader, _ = build_dataloader(
            dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, batch_size=args.batch_size,
            dist=False, workers=0, logger=logger, training=False,
        )
        if args.stats_only:
            for index in range(min(args.max_samples, len(test_set))):
                test_set[index]
            logger.info("Dataset-only V2 statistics completed for %d selection calls", len(adapter.rows) // 4)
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
        logger.info("V2 voxel statistics saved to %s", adapter.write_summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
