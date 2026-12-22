import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from .ground_cache import cached_ground_mask, ground_cache_stats
from .ground_context import ground_mask
from .detector_sampling import sample_for_detector

class GroundCacheTests(unittest.TestCase):
    def setUp(self):
        x,y=np.meshgrid(np.linspace(.2,7.8,20),np.linspace(.2,7.8,20))
        self.real=np.column_stack((x.ravel(),y.ravel(),-1.7+.02*x.ravel()))
        self.virtual=self.real.copy()
        self.virtual[::3,2]+=.8

    def test_hit_and_invalidation(self):
        with tempfile.TemporaryDirectory(dir='tools/experiments/v12') as folder:
            ground_cache_stats(reset=True)
            expected=ground_mask(self.virtual,self.real)
            np.testing.assert_array_equal(cached_ground_mask(self.virtual,self.real,folder),expected)
            with patch('tools.experiments.v12.ground_cache.ground_mask',side_effect=AssertionError('cache missed')):
                np.testing.assert_array_equal(cached_ground_mask(self.virtual,self.real,folder),expected)
            cached_ground_mask(self.virtual[::-1],self.real,folder)
            cached_ground_mask(self.virtual,self.real+.01,folder)
            with patch('tools.experiments.v12.ground_cache.ALGORITHM','new algorithm'):
                cached_ground_mask(self.virtual,self.real,folder)
            self.assertEqual(ground_cache_stats()['hits'],1)
            self.assertEqual(ground_cache_stats()['misses'],4)

    def test_selected_points_and_rng_equal(self):
        with tempfile.TemporaryDirectory(dir='tools/experiments/v12') as folder:
            outputs=[];states=[]
            for cache in [None,folder,folder]:
                np.random.seed(666)
                outputs.append(sample_for_detector(self.virtual,[0,-40,-3,70.4,40,1],.8,'density_ground10',real_points=self.real,cache_dir=cache))
                states.append(np.random.rand(10))
            for i in [1,2]:
                np.testing.assert_array_equal(outputs[0],outputs[i])
                np.testing.assert_array_equal(states[0],states[i])

    def test_corrupt_cache_rejected(self):
        with tempfile.TemporaryDirectory(dir='tools/experiments/v12') as folder:
            cached_ground_mask(self.virtual,self.real,folder)
            path=next(Path(folder).rglob('*.npz'))
            np.savez(str(path),mask=np.zeros(len(self.virtual),dtype=bool),sha256=np.array('bad'))
            with self.assertRaises(ValueError):cached_ground_mask(self.virtual,self.real,folder)

if __name__=='__main__':unittest.main()
