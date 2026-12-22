import unittest
import tempfile
import numpy as np
from .ground_context import ground_mask, select_with_ground
from .detector_sampling import sample_for_detector

class GroundTests(unittest.TestCase):
    def test_plane_and_object_separation(self):
        x,y=np.meshgrid(np.linspace(.2,7.8,20),np.linspace(.2,7.8,20))
        real=np.column_stack((x.ravel(),y.ravel(),-1.7+.02*x.ravel()))
        v=np.array([[3,3,-1.64],[3,3,-.5],[20,3,-1.7]])
        np.testing.assert_array_equal(ground_mask(v,real),[True,False,False])
        self.assertFalse(ground_mask(v,real[:5]).any())

    def test_uniform_reservation_and_budget(self):
        xyz=np.column_stack((np.repeat([1.,2.,3.,4.],25),np.zeros(100),np.zeros(100)))
        bins=np.zeros(100,dtype=int);q=np.array([30])
        keep=select_with_ground(xyz,bins,q,np.arange(100),7,np.ones(100,dtype=bool))
        self.assertEqual(keep.sum(),30)
        self.assertGreaterEqual(len(np.unique(xyz[keep,0])),3)

    def test_no_ground_fallback_and_cache(self):
        rng=np.random.RandomState(8)
        p=rng.uniform(0,1,(300,4));p[:,0]*=65
        bounds=[0,-40,-3,70.4,40,1]
        expected=sample_for_detector(p,bounds,.8,'density_20_40_60',seed=5)
        with tempfile.TemporaryDirectory(dir='tools/experiments/v12') as cache:
            for d in [None,cache,cache]:
                actual=sample_for_detector(p,bounds,.8,'density_ground10',seed=5,cache_dir=d,real_points=np.empty((0,3)))
                np.testing.assert_array_equal(actual,expected)

if __name__=='__main__':unittest.main()
