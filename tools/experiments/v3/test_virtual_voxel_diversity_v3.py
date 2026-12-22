import unittest, numpy as np
from tools.experiments.virtual_voxel_diversity_v3 import select_native_bin_voxels
class TestV3(unittest.TestCase):
 def test_exact_budget(self):
  p=np.array([[1.01,0,0,0,1],[1.11,0,0,0,1],[1.21,0,0,0,1]],np.float32); b={i:0 for i in range(10)}; b[0]=2
  r=select_native_bin_voxels(p,np.array([0,-1,-1,60,1,1],np.float32),np.array([.05,.05,.05]),b,'diversity',.2,1,'a',0)
  self.assertEqual(r['selected_by_native_bin'][0],2); self.assertEqual(r['shortfall_by_native_bin'][0],0)
if __name__=='__main__': unittest.main()
