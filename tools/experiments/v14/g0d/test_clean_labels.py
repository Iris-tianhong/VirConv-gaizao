"""Check projection safeguards and train/validation isolation without CUDA."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from tools.experiments.g0d.clean_labels import decide, main, sample


class CleanLabelsTest(unittest.TestCase):
    def test_projection_and_validation_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('training/velodyne', 'training/calib', 'training/image_2', 'prob', 'labels'):
                (root/name).mkdir(parents=True)
            xyz = np.array([[0, 0, 1], [0, 0, 2], [2, 1, 1], [5, 5, 1],
                            [-1, 0, 1]], np.float32)
            raw = np.column_stack((xyz, np.ones(len(xyz), np.float32)))
            raw.tofile(str(root/'training/velodyne/000001.bin'))
            (root/'training/calib/000001.txt').write_text(
                'P2: 1 0 0 0 0 1 0 0 0 0 1 0\n'
                'R0_rect: 1 0 0 0 1 0 0 0 1\n'
                'Tr_velo_to_cam: 1 0 0 0 0 1 0 0 0 0 1 0\n')
            Image.new('RGB', (8, 8)).save(str(root/'training/image_2/000001.png'))
            probabilities = np.zeros((8, 8, 19), np.float32)
            probabilities[:, :, 0] = 1
            probabilities[:3, :3, 0] = 0
            probabilities[:3, :3, 8] = 1
            np.save(str(root/'prob/000001.npy'), probabilities)
            rejected, _, _ = decide(*sample(root, root/'prob', '000001', xyz))
            # Keep occluded, boundary, road and out-of-image points.
            self.assertEqual(rejected.tolist(), [True, False, False, False, False])
            for fid in ('000001', '000002'):
                np.save(str(root/'labels'/(fid+'.npy')), xyz)
            (root/'train.txt').write_text('000001\n')
            arguments = ['clean_labels', '--data-root', str(root), '--probabilities', str(root/'prob'),
                         '--labels', str(root/'labels'), '--train-ids', str(root/'train.txt'),
                         '--out', str(root/'out')]
            with patch.object(sys, 'argv', arguments):
                main()
            np.testing.assert_array_equal(np.load(str(root/'out/000001.npy')), xyz[1:])
            self.assertEqual((root/'out/000002.npy').read_bytes(),
                             (root/'labels/000002.npy').read_bytes())
            with patch.object(sys, 'argv', arguments), self.assertRaises(SystemExit):
                main()  # Existing output must never be overwritten.

    def test_uncertainty_and_ground_categories(self):
        probability = np.zeros((6, 19), np.float32)
        probability[np.arange(6), [0, 1, 9, 8, 2, 8]] = [1, 1, 1, .89, .95, 1]
        probability[3, 0] = .11
        probability[4, 0] = .05
        probability[5] = np.nan
        rejected, _, _ = decide(probability, np.ones(6, bool), np.zeros(6, bool), np.zeros(6))
        self.assertEqual(rejected.tolist(), [False, False, False, False, True, False])


if __name__ == '__main__':
    unittest.main()
