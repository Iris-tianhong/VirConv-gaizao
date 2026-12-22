import unittest
import numpy as np
from .road_sampling import road_region,mixed_select
from .build_road_grids import build
from .detector_sampling import sample_for_detector
from .virtual_point_filter import original_bin_budget,capped_quotas

class RoadTests(unittest.TestCase):
    def test_transform_and_swap(self):
        grid=dict(road=np.zeros((160,320),bool),height=np.full((160,320),-1.7),origin=np.array([0.,-80]),cell=.5)
        grid['road'][20,164]=True
        raw=np.array([[10.2,2.2,-.7],[40.,-2.,-1.7],[12.,2.,2.]])
        angle=.3;scale=1.02;c,s=np.cos(angle),np.sin(angle)
        transformed=raw.copy();transformed[:,:2]=raw[:,:2].dot(np.array([[c,s],[-s,c]]));transformed[:,1]*=-1;transformed*=scale
        split=30.
        transformed[:,0]=np.where(transformed[:,0]<=split,transformed[:,0]+70.4-split,transformed[:,0]-split)
        np.testing.assert_array_equal(road_region(transformed,(grid,[angle,1,scale],split)),[True,False,False])

    def test_budget_and_region_ranking(self):
        bins=np.zeros(20,dtype=int);region=np.arange(20)<10;scores=np.arange(20)
        keep=mixed_select(bins,np.array([10]),scores,7,region)
        self.assertEqual(keep.sum(),10);self.assertEqual(keep[:10].sum(),5)
        np.testing.assert_array_equal(np.flatnonzero(keep[:10]),np.arange(5,10))

    def test_grid_negative_and_gap(self):
        xyz=np.array([[1.1,0.1,-1.7],[1.2,.2,-1.7],[2.1,.1,-1.7],[2.2,.2,-1.7]])
        g=build(xyz,np.ones(4))
        self.assertTrue(g['road'][3,160])
        g=build(np.vstack((xyz,[1.6,.1,-1.7])),np.array([1,1,1,1,0]))
        self.assertFalse(g['road'][3,160])

    def test_sampler_exact_old_budget(self):
        rng=np.random.RandomState(4);p=rng.uniform(0,1,(200,8));p[:,0]*=65
        grid=dict(road=np.zeros((160,320),bool),height=np.zeros((160,320)),origin=np.array([0.,-80]),cell=.5)
        old=p.copy();out=sample_for_detector(p,[0,-40,-3,70.4,40,1],.8,'density_road_mix',seed=7,road_context=(grid,[0,0,1],None))
        bins,q=original_bin_budget(p[:,0]);q=capped_quotas(bins,q,.5)
        np.testing.assert_array_equal(np.bincount(np.minimum((out[:,0]/6).astype(int),9),minlength=10),q)
        np.testing.assert_array_equal(p,old)

if __name__=='__main__':unittest.main()
