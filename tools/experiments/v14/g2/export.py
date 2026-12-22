"""Export G1 point predictions without training. Run from the VirConv project root."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--checkpoint',choices=['best','last'],default='last')
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--subset-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=0)
    a=p.parse_args()
    if a.out.exists():
        p.error('Choose a new output directory')
    import torch
    from pcdet.config import cfg,cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network,load_data_to_gpu
    from pcdet.utils import common_utils
    from tools.train_kitti_mini2 import attach_subset
    from tools.experiments.g2.compare import fit_baselines,summarize
    cfg_from_yaml_file(str(a.run/'effective_config.yaml'),cfg)
    attach_subset(cfg,a.data_root,a.subset_dir)
    protocol=json.loads((a.run/'protocol.json').read_text())
    common_utils.set_random_seed(protocol['seed'])
    a.out.mkdir(parents=True)
    (a.out/'frames').mkdir()
    logger=common_utils.create_logger(str(a.out/'export.log'))
    label_root=a.data_root/cfg.DATA_CONFIG.GROUND_LABEL_DIR
    baseline=fit_baselines(label_root,a.subset_dir)
    (a.out/'baselines.json').write_text(json.dumps(baseline,indent=2))
    # Match validation batch size, branch zero and seed used by the mini runner.
    dataset,loader,_=build_dataloader(cfg.DATA_CONFIG,cfg.CLASS_NAMES,
        cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU,dist=False,workers=a.workers,logger=logger,training=False)
    model=build_network(cfg.MODEL,len(cfg.CLASS_NAMES),dataset)
    checkpoint=a.run/(a.checkpoint+'.pth')
    model.load_params_from_file(str(checkpoint),logger=logger,to_cpu=True)
    saved=torch.load(str(checkpoint),map_location='cpu')['model_state']
    for name,param in model.ground_head.state_dict().items():
        key='ground_head.'+name
        if key not in saved or not torch.equal(param.cpu(),saved[key].cpu()):
            raise ValueError('Ground head checkpoint was not fully restored: '+key)
    model.cuda().eval()
    model.ground_head.export_samples=True
    common_utils.set_random_seed(protocol['seed'])
    with torch.no_grad():
        for batch in loader:
            load_data_to_gpu(batch)
            model(batch)
            audit=model.ground_head.audit_samples
            labels=audit['labels']
            params=batch['transform_param'][:,0].cpu().numpy()
            for k,fid in enumerate(batch['frame_id']):
                sel=labels[:,0]==k
                xyz=labels[sel,1:4].copy()
                angle,flip,scale=params[k]
                xyz/=scale
                if flip:
                    xyz[:,1]*=-1
                c,s=np.cos(angle),np.sin(angle)
                xyz[:,:2]=xyz[:,:2]@np.array([[c,-s],[s,c]])
                np.testing.assert_allclose(xyz[:,0],labels[sel,4],atol=2e-4)
                np.savez_compressed(str(a.out/'frames'/(str(fid)+'.npz')),xyz=xyz,
                    prediction=audit['prediction'][sel]/scale,
                    reachable=audit['reachable'][sel],same=audit['same'][sel])
            logger.info('Exported through %s',batch['frame_id'][-1])
    (a.out/'protocol.json').write_text(json.dumps(dict(
        checkpoint=str(checkpoint),branch=0,seed=protocol['seed'],frames=len(dataset),
        matching='All three methods use exactly the same reachable points; raw LiDAR meters',
        baseline=baseline['plane_source']),indent=2))
    summarize(a.out)


if __name__=='__main__':
    main()
