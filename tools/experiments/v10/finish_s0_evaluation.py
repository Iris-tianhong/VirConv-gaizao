"""Finish epoch-60 metrics from saved predictions without training or inference."""

import argparse
import json
import pickle
from pathlib import Path

from .export_g1a import digest, write_json


def finish(args):
    import torch
    from easydict import EasyDict
    from pcdet.datasets.kitti.kitti_dataset_mm import KittiDatasetMM
    from pcdet.utils.common_utils import create_logger
    from .evaluate_s0 import metrics
    protocol = json.loads((args.run_dir/'protocol.json').read_text(encoding='utf-8'))
    checkpoint = torch.load(str(args.run_dir/'checkpoints/epoch_60.pth'), map_location='cpu')
    steps = checkpoint['it']
    if checkpoint['epoch'] != 60 or steps != 60*protocol['train_frames']:
        raise ValueError('requires the completed fixed epoch-60 checkpoint')
    del checkpoint
    for relative, sha in protocol['validation_info_sha256'].items():
        if digest(args.data_root/relative) != sha:
            raise ValueError('validation infos differ from training protocol: '+relative)
    cfg = EasyDict(protocol['effective_config'])
    dataset = KittiDatasetMM(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=False,
                            root_path=args.data_root, logger=create_logger())
    output = args.run_dir/'eval/epoch_60'
    prediction_path = output/'predictions.pkl'
    with prediction_path.open('rb') as handle:
        predictions = pickle.load(handle)
    if len(predictions) != protocol['validation_frames']:
        raise ValueError('saved predictions are incomplete')
    curve = {}
    for epoch in range(10, 60, 10):
        previous = json.loads((args.run_dir/'eval'/('epoch_'+str(epoch))/'metrics.json').read_text(encoding='utf-8'))
        curve[str(epoch)] = previous['overall']
    result, report = metrics(dataset, predictions, detailed=True)
    curve['60'] = result['overall']
    write_json(output/'metrics.json', dict(epoch=60, **result))
    (output/'report.txt').write_text(report, encoding='utf-8')
    write_json(args.run_dir/'summary.json', dict(stage='S0 screening', status='COMPLETE',
        variant=protocol['variant'], epochs=60, total_optimizer_steps=steps,
        primary_checkpoint='checkpoints/epoch_60.pth',
        initial_model_sha256=protocol['initial_model_sha256'], final_metrics=result, overall_ap_curve=curve))
    write_json(output/'evaluation_repair.json', dict(predictions_sha256=digest(prediction_path),
        evaluator_sha256=result['evaluator_sha256'], repair_script_sha256=digest(Path(__file__)),
        original_protocol_sha256=digest(args.run_dir/'protocol.json'),
        training_and_inference_rerun=False))
    epoch_log = args.run_dir/'epochs.jsonl'
    entries = epoch_log.read_text(encoding='utf-8').splitlines() if epoch_log.exists() else []
    if not any(json.loads(line)['epoch'] == 60 for line in entries if line):
        with epoch_log.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(dict(epoch=60, total_optimizer_steps=steps,
                overall_ap=result['overall'], evaluation_recovered=True))+'\n')
    write_json(args.run_dir/'status.json', dict(status='COMPLETE', total_optimizer_steps=steps))
    print('{} COMPLETE: {}'.format(protocol['variant'], args.run_dir/'summary.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    finish(parser.parse_args())
