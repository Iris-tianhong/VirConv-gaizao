"""Test 6: Overhead report comparing E0 vs E7 at batch_size=2 (peak GPU memory, train iter time, inference FPS).

Usage:
  Real benchmark (Linux spconv2 GPU server):
    python -m tools.fusion_tests.test_6_overhead_benchmark --data-root /mnt1/litianhong/kitti
  Control-flow smoke test (uncompiled dev environment):
    python -m tools.fusion_tests.test_6_overhead_benchmark --data-root E:/litianhong/kitti --mock-smoke --iters 2 --warmup 1
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch


def _clone_batch(batch):
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.clone()
        elif isinstance(v, np.ndarray):
            out[k] = v.copy()
        elif isinstance(v, list):
            out[k] = list(v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _prepare_batch(ds, batch_size=2, with_gt=True):
    from pcdet.models import load_data_to_gpu

    samples = []
    for idx in range(batch_size):
        s = ds[idx % len(ds)]
        img_h, img_w = int(s['ori_image_shape'][0]), int(s['ori_image_shape'][1])
        hf, wf = int(np.ceil(img_h / 14.0)), int(np.ceil(img_w / 14.0))
        if 'image_feat' not in s:
            s['image_feat'] = np.random.RandomState(idx).randn(384, hf, wf).astype(np.float16)
        if with_gt and ('gt_boxes' not in s or len(s['gt_boxes']) == 0):
            s['gt_boxes'] = np.array([[15.0, 0.0, -1.0, 3.9, 1.6, 1.56, 0.0, 1.0]], dtype=np.float32)
        samples.append(s)

    batch = ds.collate_batch(samples)
    load_data_to_gpu(batch)
    return batch


def _benchmark_one_variant(cfg_path, ds, train_batch, infer_batch, warmup=5, iters=20):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from pcdet.models import build_network
    from tools.train_utils.optimization import build_optimizer

    cfg_v = cfg_from_yaml_file(cfg_path, EasyDict())
    model = build_network(model_cfg=cfg_v.MODEL, num_class=len(cfg_v.CLASS_NAMES), dataset=ds).cuda()
    optimizer = build_optimizer(model, cfg_v.OPTIMIZATION)
    batch_size = train_batch['batch_size']

    # 1. Training iteration benchmark (forward + loss + backward + step)
    model.train()
    for _ in range(warmup):
        optimizer.zero_grad()
        ret_dict, _, _ = model(_clone_batch(train_batch))
        ret_dict['loss'].mean().backward()
        optimizer.step()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(iters):
        optimizer.zero_grad()
        ret_dict, _, _ = model(_clone_batch(train_batch))
        ret_dict['loss'].mean().backward()
        optimizer.step()
    torch.cuda.synchronize()
    train_ms_per_iter = (time.perf_counter() - t0) * 1000.0 / max(iters, 1)
    train_peak_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)

    # 2. Inference benchmark (eval + no_grad)
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(_clone_batch(infer_batch))

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t1 = time.perf_counter()
        for _ in range(iters):
            model(_clone_batch(infer_batch))
        torch.cuda.synchronize()
        infer_elapsed = time.perf_counter() - t1

    infer_ms_per_batch = infer_elapsed * 1000.0 / max(iters, 1)
    infer_fps = (iters * batch_size) / max(infer_elapsed, 1e-9)
    infer_peak_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)

    total_params = sum(p.numel() for p in model.parameters())
    del model, optimizer
    torch.cuda.empty_cache()

    return {
        'config': str(cfg_path),
        'batch_size': int(batch_size),
        'params_count': int(total_params),
        'train_peak_mem_mb': round(float(train_peak_mb), 2),
        'train_iter_ms': round(float(train_ms_per_iter), 2),
        'infer_peak_mem_mb': round(float(infer_peak_mb), 2),
        'infer_batch_ms': round(float(infer_ms_per_batch), 2),
        'infer_fps': round(float(infer_fps), 2),
    }


def run_overhead_benchmark(data_root, out_json, batch_size=2, warmup=5, iters=20, mock_smoke=False):
    if mock_smoke:
        from tools.fusion_tests._env_stubs import install_mock_compiled_ops_for_smoke
        install_mock_compiled_ops_for_smoke()
        print('[WARN] Running Test 6 in --mock-smoke mode (mocked spconv/ops, DO NOT cite numbers as real overhead).',
              flush=True)

    if not torch.cuda.is_available():
        raise RuntimeError('Test 6 requires a CUDA GPU to measure peak VRAM and latency')

    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets.kitti.kitti_dataset_fusion import KittiDatasetFusion
    from pcdet.utils import common_utils

    logger = common_utils.create_logger()
    cfg_e0 = cfg_from_yaml_file('tools/cfgs/models/kitti/fusion/E0_baseline.yaml', EasyDict())
    cfg_e0.DATA_CONFIG.IMAGE_FEATURE_DIR = ''
    ds_val = KittiDatasetFusion(cfg_e0.DATA_CONFIG, cfg_e0.CLASS_NAMES, training=False,
                                root_path=Path(data_root), logger=logger)

    # Populate synthetic/GT boxes for training loss measurement without needing gt_sampling DB in benchmark setup
    train_batch = _prepare_batch(ds_val, batch_size=batch_size, with_gt=True)
    infer_batch = _prepare_batch(ds_val, batch_size=batch_size, with_gt=False)

    res_e0 = _benchmark_one_variant('tools/cfgs/models/kitti/fusion/E0_baseline.yaml',
                                    ds_val, train_batch, infer_batch, warmup=warmup, iters=iters)
    res_e7 = _benchmark_one_variant('tools/cfgs/models/kitti/fusion/E7_L1_L2_L3.yaml',
                                    ds_val, train_batch, infer_batch, warmup=warmup, iters=iters)

    report = {
        'mode': 'mock_smoke_control_flow_only' if mock_smoke else 'real_gpu_benchmark',
        'gpu': torch.cuda.get_device_name(0),
        'batch_size': batch_size,
        'warmup': warmup,
        'iters': iters,
        'E0': res_e0,
        'E7': res_e7,
        'delta_E7_minus_E0': {
            'params_delta': res_e7['params_count'] - res_e0['params_count'],
            'train_peak_mem_mb_delta': round(res_e7['train_peak_mem_mb'] - res_e0['train_peak_mem_mb'], 2),
            'train_iter_ms_delta': round(res_e7['train_iter_ms'] - res_e0['train_iter_ms'], 2),
            'infer_peak_mem_mb_delta': round(res_e7['infer_peak_mem_mb'] - res_e0['infer_peak_mem_mb'], 2),
            'infer_fps_ratio': round(res_e7['infer_fps'] / max(res_e0['infer_fps'], 1e-6), 4),
        },
    }

    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')

    tag = 'MOCK-SMOKE' if mock_smoke else 'REAL-BENCHMARK'
    print(f'[Test 6 {tag}] saved={out_json}\n' + json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data/kitti'))
    parser.add_argument('--out-json', type=Path, default=Path('output/fusion_tests/test_6_overhead.json'))
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--iters', type=int, default=20)
    parser.add_argument('--mock-smoke', action='store_true',
                        help='Run control-flow smoke test with mocked spconv/ops')
    args = parser.parse_args()
    run_overhead_benchmark(
        data_root=args.data_root,
        out_json=args.out_json,
        batch_size=args.batch_size,
        warmup=args.warmup,
        iters=args.iters,
        mock_smoke=args.mock_smoke,
    )


if __name__ == '__main__':
    main()
