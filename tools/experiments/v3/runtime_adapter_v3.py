"""Process-local V3 adapter."""
import json
from pathlib import Path
import numpy as np
from .virtual_voxel_diversity_v3 import native_stvd_budgets, select_native_bin_voxels, NATIVE_BINS

class NativeBinDiversityAdapter:
 def __init__(self,strategy,coarse_size,seed,output_dir,dataset_template_cls=None):
  if strategy not in {'stvd','random_native_bin','diversity'}: raise ValueError('invalid strategy')
  self.strategy,self.coarse_size,self.seed,self.output_dir=strategy,float(coarse_size),int(seed),Path(output_dir); self.cls=dataset_template_cls; self.rows=[]; self.installed=False
 def install(self):
  if self.cls is None:
   from pcdet.datasets.dataset import DatasetTemplate
   self.cls=DatasetTemplate
  self.op,self.od=self.cls.prepare_data,self.cls.input_point_discard; a=self
  def prep(ds,data_dict):
   if ds.training: raise RuntimeError('V3 is evaluation-only')
   ds._v3_frame=str(data_dict.get('frame_id','unknown')); ds._v3_branch=0; ds._v3_lidar={}
   if ds.x_trans is None:
    p=data_dict['points']; ds._v3_lidar[0]=p[p[:,-1]==2].copy(); return a.op(ds,data_dict)
   orig=ds.x_trans.input_transform
   def capture(data_dict,trans_boxes=False):
    out=orig(data_dict,trans_boxes=trans_boxes)
    for i in range(ds.rot_num):
     s='' if i==0 else str(i); p=out['points'+s]; ds._v3_lidar[i]=p[p[:,-1]==2].copy()
    return out
   ds.x_trans.input_transform=capture
   try: return a.op(ds,data_dict)
   finally: ds.x_trans.input_transform=orig
  def discard(ds,p,bin_num=2,rate=.8): return a._discard(ds,p,bin_num,rate)
  self.cls.prepare_data,self.cls.input_point_discard=prep,discard; self.installed=True
 def uninstall(self):
  if self.installed: self.cls.prepare_data,self.cls.input_point_discard=self.op,self.od; self.installed=False
 def _discard(self,ds,virtual,bin_num,rate):
  branch=ds._v3_branch; lidar=ds._v3_lidar[branch]; rng,vs=np.asarray(ds.point_cloud_range),np.asarray(ds.data_processor.voxel_size)
  stvd=self.od(ds,virtual,bin_num=bin_num,rate=rate); budgets=native_stvd_budgets(stvd,rng,vs)
  if self.strategy=='stvd': selected=stvd; stat={'candidate_by_native_bin':{},'selected_by_native_bin':budgets,'shortfall_by_native_bin':{b:0 for b in NATIVE_BINS},'coverage':0.,'collision_rate':0.,'dnn':0.}
  else: stat=select_native_bin_voxels(virtual,rng,vs,budgets,self.strategy,self.coarse_size,self.seed,ds._v3_frame,branch); selected=stat['points']
  for b in NATIVE_BINS: self.rows.append({'frame_id':ds._v3_frame,'branch_id':branch,'native_bin':b,'strategy':self.strategy,'seed':self.seed,'coarse_size':self.coarse_size,'target_voxels':budgets[b],'selected_voxels':stat['selected_by_native_bin'].get(b,0),'shortfall':stat['shortfall_by_native_bin'].get(b,0),'coverage':stat['coverage'],'collision_rate':stat['collision_rate'],'dnn':stat['dnn']})
  ds._v3_branch+=1; return selected
 def write_summary(self):
  self.output_dir.mkdir(parents=True,exist_ok=True); p=self.output_dir/'voxel_statistics.jsonl'; p.write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in self.rows)+'\n',encoding='utf8')
  calls={(x['frame_id'],x['branch_id']) for x in self.rows}; frames={x['frame_id'] for x in self.rows}; total=sum(x['selected_voxels'] for x in self.rows)
  s={'strategy':self.strategy,'seed':self.seed,'coarse_size':self.coarse_size,'evaluation_scenes':len(frames),'selection_calls':len(calls),'selected_virtual_voxels_total':total,'mean_selected_voxels_per_branch':total/max(1,len(calls)),'selection_calls_with_shortfall':len({(x['frame_id'],x['branch_id']) for x in self.rows if x['shortfall']})}
  q=self.output_dir/'voxel_statistics_summary.json'; q.write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding='utf8'); return q
