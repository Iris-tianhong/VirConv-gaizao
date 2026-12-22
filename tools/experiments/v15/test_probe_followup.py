import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from .probe_followup_data import distance_bin, vehicle_weights, support_stats, wbf_members
from .oracle import areas


def overlap(a,b):
    inter=areas(a,b)
    return inter/np.maximum((a[:,3]*a[:,4])[:,None]+(b[:,3]*b[:,4])[None,:]-inter,1e-8)


class FollowupTests(unittest.TestCase):
    def test_distance_boundaries(self):
        np.testing.assert_array_equal(distance_bin([-1,0,29.99,30,49.99,50,70.399,70.4]),[-1,0,0,1,1,2,2,-1])

    def test_candidate_multiplicity_does_not_change_vehicle_weight(self):
        frames=['a','a','a','b','b','c','c','c']
        ids=[0,0,1,0,0,0,0,0]; bins=np.array([0,0,0,1,1,2,2,2])
        w=vehicle_weights(frames,ids,bins)
        self.assertAlmostEqual(w.sum(),1.)
        for b in range(3):self.assertAlmostEqual(w[bins==b].sum(),1/3)
        self.assertAlmostEqual(w[:2].sum(),w[2])
        for n in (1,5,20):
            x=vehicle_weights(['a']*n+['b','c'],[0]*n+[0,0],[0]*n+[1,2])
            self.assertAlmostEqual(x[:n].sum(),1/3)
        with self.assertRaises(ValueError):vehicle_weights(['a'],[0],[0])
        with self.assertRaises(ValueError):vehicle_weights(['a']*4,[0,0,1,2],[0,1,1,2])

    def test_weighted_candidate_loss_equals_gt_then_bin_means(self):
        errors=np.array([1.,3.,10.,5.,7.])
        w=vehicle_weights(['a']*3+['b','c'],[0,0,1,0,0],[0,0,0,1,2])
        self.assertAlmostEqual(np.dot(errors,w),(((1+3)/2+10)/2+5+7)/3)

    def test_support_padding_ignored(self):
        t=np.ones((64,4))*100; t[:3]=[[1,1,-.1,1],[-1,1,0,1],[-1,-1,.1,1]]
        mask=np.arange(64)<3
        s=support_stats(t,mask)
        self.assertEqual(s['points'],3);self.assertEqual(s['quadrants'],3)
        self.assertEqual(s['median_bottom_offset_m'],0)
        self.assertIsNone(support_stats(t,np.zeros(64,bool))['median_bottom_offset_m'])

    def test_wbf_members_match_actual_project_function(self):
        # Compile the actual NumPy WBF functions without importing CUDA/PyTorch.
        tree=ast.parse(Path('pcdet/models/model_utils/model_nms_utils.py').read_text(encoding='utf-8'))
        nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('limit','compute_WBF')]
        tree.body=nodes
        env=dict(np=np,iou3d_nms_utils=SimpleNamespace(boxes_bev_iou_cpu=overlap))
        exec(compile(tree,'project_wbf','exec'),env)
        rng=np.random.RandomState(666)
        for retain in (False,True):
            for trial in range(12):
                boxes=np.zeros((15,7),np.float32)
                boxes[:,:2]=rng.randn(15,2)*3
                boxes[:,2]=rng.randn(15);boxes[:,3:6]=[4,2,1.5]
                boxes[:,6]=rng.uniform(-np.pi,np.pi,15)
                boxes[1,:2]=boxes[0,:2];boxes[1,6]=boxes[0,6]
                score=rng.uniform(.4,1,15).astype(np.float32)
                if trial==0:score[:3]=.8  # preserve project argsort tie convention
                ids=wbf_members(boxes.copy(),score,overlap,retain_low=retain)
                keep=score>.4
                _,_,actual=env['compute_WBF'](np.ones(keep.sum()),score[keep].copy(),boxes[keep].copy(),retain_low=retain)
                expected=np.array([boxes[group,:6].mean(0) for group in ids])
                np.testing.assert_allclose(expected,actual[:,:6],atol=1e-6)


if __name__=='__main__':unittest.main()
