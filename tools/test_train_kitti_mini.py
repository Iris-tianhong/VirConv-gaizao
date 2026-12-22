import copy
import pickle
import tempfile
import unittest
from pathlib import Path

from tools.train_kitti_mini import BEST_METRIC, attach_subset, metric_score, replace_best


class TrainMiniTests(unittest.TestCase):
    def test_best_atomic_replacement_and_failed_write(self):
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).absolute().parent)) as directory:
            path = Path(directory) / 'best.pth'
            replace_best(path, lambda temporary: temporary.write_bytes(b'epoch1'))

            def broken_writer(temporary):
                temporary.write_bytes(b'partial')
                raise OSError('Simulated interrupted write')

            with self.assertRaises(OSError):
                replace_best(path, broken_writer)
            self.assertEqual(path.read_bytes(), b'epoch1')
            replace_best(path, lambda temporary: temporary.write_bytes(b'epoch3'))
            self.assertEqual(path.read_bytes(), b'epoch3')
            self.assertEqual([p.name for p in Path(directory).iterdir()], ['best.pth'])

    def test_selection_metric(self):
        self.assertEqual(metric_score({BEST_METRIC: 87.3}, BEST_METRIC), 87.3)
        for value in (float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                metric_score({BEST_METRIC: value}, BEST_METRIC)
        with self.assertRaises(KeyError):
            metric_score({'Car_3d/easy_R40': 90}, BEST_METRIC)

    def test_subset_binding_preserves_recipe_and_rejects_leakage(self):
        with tempfile.TemporaryDirectory(dir=str(Path(__file__).absolute().parent)) as directory:
            root = Path(directory)
            (root / 'ImageSets').mkdir()
            for split, start, count in [('train', 0, 1200), ('val', 1200, 3769)]:
                ids = ['{:06d}'.format(i) for i in range(start, start + count)]
                with open(str(root / ('kitti_infos_' + split + '.pkl')), 'wb') as stream:
                    pickle.dump([{'point_cloud': {'lidar_idx': i}} for i in ids], stream)
                (root / 'ImageSets' / (split + '.txt')).write_text('\n'.join(ids) + '\n')
            db_path = root / 'kitti_dbinfos_train_mm.pkl'
            with open(str(db_path), 'wb') as stream:
                pickle.dump({'Car': [{'image_idx': '000003'}]}, stream)
            config = {'MODEL': {'NAME': 'VoxelRCNN'},
                      'OPTIMIZATION': {'LR': 0.01, 'OPTIMIZER': 'adam_onecycle', 'NUM_EPOCHS': 60},
                      'DATA_CONFIG': {'DATA_AUGMENTOR': {'AUG_CONFIG_LIST': [
                          {'NAME': name, 'DB_INFO_PATH': ['kitti_dbinfos_train_mm.pkl'], 'NUM_POINT_FEATURES': 8}
                          for name in ('gt_sampling', 'da_sampling')]}}}
            original = copy.deepcopy(config)
            self.assertEqual(attach_subset(config, root, root), {'train': 1200, 'val': 3769})
            for key in ('MODEL', 'OPTIMIZATION'):
                self.assertEqual(config[key], original[key])
            for aug in config['DATA_CONFIG']['DATA_AUGMENTOR']['AUG_CONFIG_LIST']:
                self.assertEqual(aug['DB_INFO_PATH'], [db_path.as_posix()])
                self.assertEqual(aug['NUM_POINT_FEATURES'], 8)
            with open(str(db_path), 'wb') as stream:
                pickle.dump({'Car': [{'image_idx': '001200'}]}, stream)
            with self.assertRaises(ValueError):
                attach_subset(config, root, root)


if __name__ == '__main__':
    unittest.main()
