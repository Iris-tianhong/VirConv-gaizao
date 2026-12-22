import importlib.util
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from tools.experiments.v14.g2.diagnose import batch_input_hash, validate_comparison
from tools.experiments.v14.g2.diagnostic_metrics import write_csv
from tools.experiments.v15.semclean_pair import far_summary, pair_configs
from tools.experiments.v15.semclean_pair_training import PairedTraining, check_batch


class SyntheticDataset:
    def __len__(self):
        return 16

    def __getitem__(self, index):
        import torch

        return index, (np.random.random(), random.random(), torch.rand(1).item())

    @staticmethod
    def collate_batch(rows):
        frames, values = zip(*rows)
        return dict(frame_id=np.array(frames), aug_param=np.array(values))


class SemcleanPairTest(unittest.TestCase):
    def test_config_changes_only_detach(self):
        source = dict(CLASS_NAMES=['Car'],
                      MODEL=dict(GROUND_WEIGHT=.05, BACKBONE_3D=dict(NAME='VirConv8x')),
                      DATA_CONFIG=dict(GROUND_LABEL_DIR='g1_labels_semclean_train'),
                      OPTIMIZATION=dict(NUM_EPOCHS=60, BATCH_SIZE_PER_GPU=4))
        a, b = pair_configs(source)
        self.assertNotIn('GROUND_DETACH_FEATURES', source['MODEL'])
        self.assertEqual(validate_comparison([SimpleNamespace(**a), SimpleNamespace(**b)],
                                             'semclean_detach', ['detection']), ('semclean', 'detach'))
        with self.assertRaises(ValueError):
            validate_comparison([SimpleNamespace(**b), SimpleNamespace(**a)], 'semclean_detach', ['detection'])
        self.assertIs(a['MODEL'].pop('GROUND_DETACH_FEATURES'), False)
        self.assertIs(b['MODEL'].pop('GROUND_DETACH_FEATURES'), True)
        self.assertEqual(a, b)
        self.assertEqual(a, source)

    def test_input_hash_checks_numeric_inputs_and_calibration(self):
        calib = SimpleNamespace(P2=np.zeros((3, 4)), R0=np.eye(3), V2C=np.zeros((3, 4)))
        data = dict(voxels=np.ones((3, 4))[::2], ground_points=np.empty((0, 5)), calib=[calib])
        initial = batch_input_hash(data)
        self.assertEqual(initial, batch_input_hash(dict(data, voxels=data['voxels'].copy())))
        data['voxels'][0, 0] = 3
        self.assertNotEqual(initial, batch_input_hash(data))
        data['voxels'][0, 0] = 1
        calib.P2[0, 0] = 1
        self.assertNotEqual(initial, batch_input_hash(data))

    def test_online_trace_rejects_different_augmentation_and_missing_steps(self):
        expected = dict(epoch=2, step=4, frames=['000001'], input_sha256='same')
        check_batch(expected, iter([json.dumps(expected)]))
        for lines in ([], [json.dumps(dict(expected, input_sha256='different'))]):
            with self.assertRaisesRegex(RuntimeError, 'epoch 2, step 4'):
                check_batch(expected, iter(lines))

    def test_far_summary_sign_is_attached_minus_detached(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'paired_detection.csv'
            group = dict(population='all_car', x_min=50, gt=100)
            write_csv(path, [dict(group, mode='3d_0.7', both=30, left_only=20, right_only=10),
                             dict(group, mode='bev_0.7', both=70, common_z_mae_delta=.0035)])
            result = far_summary(path)
            self.assertEqual(result['attached_hits'], 50)
            self.assertEqual(result['detached_hits'], 40)
            self.assertEqual(result['attached_minus_detached_recall_pp'], 10)
            self.assertEqual(result['attached_minus_detached_common_bev_z_mae_mm'], -3.5)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch required for multi-worker integration')
    def test_worker_and_sampler_streams_survive_model_rng_divergence(self):
        import torch

        def run(out, reference, burn):
            out.mkdir()
            pair = PairedTraining(SyntheticDataset(), 4, 2, 666, out, reference, smoke=True)
            incoming_rng = []

            def model_func(model, batch):
                incoming_rng.append((random.random(), np.random.rand(), torch.rand(1).item()))
                for _ in range(burn):
                    random.random()
                    np.random.rand()
                    torch.rand(1)
                return SimpleNamespace(tb_dict={'ground/detach_features': int(bool(reference))})

            def train(forward):
                for batch in pair.loader:
                    forward(None, batch)

            for epoch in (1, 2):
                pair.start_epoch(epoch)
                pair.train_epoch(train, model_func)
            pair.finish(2, 4)
            return incoming_rng

        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / 'a', Path(directory) / 'b'
            self.assertEqual(run(a, None, 0), run(b, a, 19))
            trace = (a / 'paired_batches.jsonl').read_text()
            self.assertEqual(trace, (b / 'paired_batches.jsonl').read_text())
            rows = [json.loads(line) for line in trace.splitlines()]
            self.assertNotEqual(rows[0]['input_sha256'], rows[2]['input_sha256'])


if __name__ == '__main__':
    unittest.main()
