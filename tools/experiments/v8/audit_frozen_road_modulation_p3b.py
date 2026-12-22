"""Verify that a P3B checkpoint changed only its adapter and global_step."""

import argparse
import json
from pathlib import Path

import torch


ADAPTER_TOKEN = 'road_adapter_p3b'
ALLOWED_NON_ADAPTER_CHANGES = {'global_step'}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline_ckpt', type=Path, required=True)
    parser.add_argument('--p3b_ckpt', type=Path, required=True)
    parser.add_argument('--output_json', type=Path)
    return parser.parse_args()


def model_state(path):
    checkpoint = torch.load(str(path), map_location='cpu')
    if 'model_state' not in checkpoint:
        raise KeyError('%s has no model_state' % path)
    return checkpoint['model_state']


def tensor_difference(left, right):
    if left.shape != right.shape or left.dtype != right.dtype:
        return {'shape_or_dtype_mismatch': True}
    if torch.equal(left, right):
        return None
    result = {'shape_or_dtype_mismatch': False}
    if left.is_floating_point() or left.is_complex():
        result['max_abs_difference'] = float(
            (left - right).abs().max().item())
    else:
        result['different_element_count'] = int((left != right).sum().item())
    return result


def audit_states(baseline, p3b):
    baseline_keys, p3b_keys = set(baseline), set(p3b)
    adapter_keys = sorted(key for key in p3b_keys if ADAPTER_TOKEN in key)
    missing_baseline_keys = sorted(baseline_keys - p3b_keys)
    unexpected_non_adapter_keys = sorted(
        key for key in p3b_keys - baseline_keys if ADAPTER_TOKEN not in key)
    changed_non_adapter = {}
    for key in sorted(baseline_keys & p3b_keys):
        if ADAPTER_TOKEN in key or key in ALLOWED_NON_ADAPTER_CHANGES:
            continue
        difference = tensor_difference(baseline[key], p3b[key])
        if difference is not None:
            changed_non_adapter[key] = difference
    bn_buffer_suffixes = ('running_mean', 'running_var', 'num_batches_tracked')
    changed_bn_buffers = {
        key: value for key, value in changed_non_adapter.items()
        if key.endswith(bn_buffer_suffixes)
    }
    passed = not (
        missing_baseline_keys or unexpected_non_adapter_keys
        or changed_non_adapter or not adapter_keys)
    return {
        'passed': passed,
        'baseline_tensor_count': len(baseline_keys),
        'p3b_tensor_count': len(p3b_keys),
        'adapter_tensor_count': len(adapter_keys),
        'adapter_keys': adapter_keys,
        'allowed_changed_keys': sorted(
            key for key in ALLOWED_NON_ADAPTER_CHANGES
            if key in baseline_keys and key in p3b_keys
            and not torch.equal(baseline[key], p3b[key])),
        'missing_baseline_keys': missing_baseline_keys,
        'unexpected_non_adapter_keys': unexpected_non_adapter_keys,
        'changed_non_adapter_count': len(changed_non_adapter),
        'changed_non_adapter': changed_non_adapter,
        'changed_bn_buffer_count': len(changed_bn_buffers),
        'changed_bn_buffers': changed_bn_buffers,
    }


def main():
    args = parse_args()
    result = audit_states(
        model_state(args.baseline_ckpt), model_state(args.p3b_ckpt))
    payload = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(payload, encoding='utf-8')
    print(payload, end='')
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
