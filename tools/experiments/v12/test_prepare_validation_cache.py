import logging
import tempfile
import unittest
from pathlib import Path
import numpy as np
from .density_cache import density_scores
from .prepare_validation_cache import prepare_cache


class PreparationTests(unittest.TestCase):
    def test_two_passes_cover_frames_and_hit_cache(self):
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).absolute().parent)) as folder:
            class Loader:
                dataset = [0, 1]
                def __iter__(self):
                    for i in self.dataset:
                        xyz = np.array([[float(i), 0, 0], [float(i)+.1, 0, 0]])
                        density_scores(xyz, np.ones(2, dtype=bool), .6, Path(folder)/'cache')
                        yield {'frame_id': [str(i)]}
            report = prepare_cache(Loader(), folder, logging.getLogger('test'))
            self.assertEqual(report['status'], 'complete')
            self.assertEqual(report['passes'][0]['misses'], 2)
            self.assertEqual(report['passes'][1]['hits'], 2)
            self.assertEqual(report['passes'][1]['misses'], 0)

    def test_changed_inputs_fail_verification(self):
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).absolute().parent)) as folder:
            class Loader:
                dataset = [0]
                calls = 0
                def __iter__(self):
                    self.calls += 1
                    xyz = np.array([[float(self.calls), 0, 0]])
                    density_scores(xyz, np.ones(1, dtype=bool), .6, Path(folder)/'cache')
                    yield {'frame_id': ['0']}
            with self.assertRaises(RuntimeError):
                prepare_cache(Loader(), folder, logging.getLogger('test'))


if __name__ == '__main__':
    unittest.main()
