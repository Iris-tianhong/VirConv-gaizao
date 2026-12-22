import argparse,datetime,json,random,sys
from pathlib import Path
import numpy as np
from .runtime_adapter_v3 import NativeBinDiversityAdapter
def main():
 p=argparse.ArgumentParser(); p.add_argument('--strategy',required=True,choices=['stvd','random_native_bin','diversity']); p.add_argument('--coarse_size',type=float,default=.2); p.add_argument('--seed',type=int,default=1024); p.add_argument('--cfg_file',default='tools/cfgs/models/kitti/VirConv-T.yaml'); p.add_argument('--ckpt',default='output/cfgs/models/kitti/VirConv-T/default/ckpt/checkpoint_epoch_60.pth'); p.add_argument('--batch_size',type=int,default=1); p.add_argument('--workers',type=int,default=0); p.add_argument('--stats_only',action='store_true'); p.add_argument('--max_samples',type=int,default=0); p.add_argument('--save_to_file',action='store_true'); a=p.parse_args()
 if a.workers or (a.stats_only and a.max_samples<1): p.error('workers=0; stats_only needs max_samples >= 1')
 from pcdet.config import cfg,cfg_from_yaml_file
 from pcdet.datasets import build_dataloader
 from pcdet.models import build_network
 from pcdet.utils import common_utils
 from tools.eval_utils import eval_utils
 import torch
 random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); cfg_from_yaml_file(a.cfg_file,cfg)
 out=Path('output/20260827_StVD分箱去相关证据验证_v03')/f'{a.strategy}_h{a.coarse_size}_seed{a.seed}_{datetime.datetime.now():%Y%m%d-%H%M%S}'; out.mkdir(parents=True); (out/'arguments.json').write_text(json.dumps(vars(a),ensure_ascii=False,indent=2))
 log=common_utils.create_logger(out/'evaluation.log',rank=0); ad=NativeBinDiversityAdapter(a.strategy,a.coarse_size,a.seed,out); ad.install()
 try:
  ds,dl,_=build_dataloader(cfg.DATA_CONFIG,cfg.CLASS_NAMES,a.batch_size,False,workers=0,logger=log,training=False)
  if a.stats_only:
   for i in range(min(a.max_samples,len(ds))): ds[i]
  else:
   m=build_network(cfg.MODEL,len(cfg.CLASS_NAMES),ds); m.load_params_from_file(a.ckpt,log,False); m.cuda(); eval_utils.eval_one_epoch(cfg,m,dl,'checkpoint',log,result_dir=out/'eval',save_to_file=a.save_to_file)
 finally: ad.uninstall(); log.info('statistics: %s',ad.write_summary())
if __name__=='__main__': main()
