"""Evaluate one saved S0 prediction file in a fresh process, with crash tracing."""

import argparse
import faulthandler
import json
import pickle
from pathlib import Path


def phase(message):
    print('[eval] '+message, flush=True)


def run(args):
    phase('load protocol')
    protocol = json.loads((args.run_dir/'protocol.json').read_text(encoding='utf-8'))
    output = args.run_dir/'eval'/('epoch_'+str(args.epoch))
    prediction_file = output/'predictions.pkl'
    if not prediction_file.is_file():
        raise FileNotFoundError('saved predictions missing; inference did not finish: '+str(prediction_file))
    phase('load saved predictions: '+str(prediction_file))
    with prediction_file.open('rb') as handle:
        predictions = pickle.load(handle)
    if len(predictions) != protocol['validation_frames']:
        raise ValueError('incomplete prediction file: {} / {}'.format(len(predictions), protocol['validation_frames']))

    phase('import dataset dependencies')
    from easydict import EasyDict
    from pcdet.datasets.kitti.kitti_dataset_mm import KittiDatasetMM
    from pcdet.utils.common_utils import create_logger
    from .export_g1a import digest, write_json
    for relative, expected in protocol['validation_info_sha256'].items():
        if digest(args.data_root/relative) != expected:
            raise ValueError('validation infos differ from protocol: '+relative)
    cfg = EasyDict(protocol['effective_config'])
    phase('construct validation dataset')
    dataset = KittiDatasetMM(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=False,
                            root_path=args.data_root, logger=create_logger())
    if len(dataset) != protocol['validation_frames']:
        raise ValueError('validation dataset size differs from protocol')

    phase('import native evaluator (Numba CUDA initialization/compilation)')
    from pcdet.datasets.kitti.kitti_object_eval_python import eval as official
    from .evaluate_s0 import metrics
    # Explicit import above distinguishes import-time CUDA failure from metrics.
    if not callable(official.get_official_eval_result):
        raise RuntimeError('native evaluator unavailable')
    phase('compute native metrics (range annotation, JIT and CUDA IoU)')
    result, report = metrics(dataset, predictions, detailed=args.epoch == 60)
    phase('write metrics/report')
    write_json(output/'metrics.json', dict(epoch=args.epoch, **result))
    (output/'report.txt').write_text(report, encoding='utf-8')
    print(report, flush=True)
    phase('COMPLETE: '+str(output/'metrics.json'))


if __name__ == '__main__':
    faulthandler.enable(all_threads=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--epoch', type=int, required=True, choices=range(1, 61))
    run(parser.parse_args())
