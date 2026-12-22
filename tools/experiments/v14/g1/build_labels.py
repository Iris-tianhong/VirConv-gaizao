"""Build G0 real-LiDAR targets for every official train/val frame."""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'g0'))
from ground_audit import LOW, HIGH, fit_labels


def generate(job):
    root, viewer, out, split, fid = job
    sys.path.insert(0, str(viewer)) if str(viewer) not in sys.path else None
    from data_loader import calibration, labels
    base = root / 'training'
    target = out / (fid+'.npy')
    xyz = np.fromfile(base/'velodyne'/(fid+'.bin'), np.float32).reshape(-1,4)[:,:3]
    with np.load(base/'ground_patchworkpp'/(fid+'.npz')) as f:
        xyz = xyz[f['ground_mask']]
    cal = calibration(base/'calib'/(fid+'.txt'))
    uv, depth = cal.rect_to_img(cal.lidar_to_rect(xyz))
    with Image.open(base/'image_2'/(fid+'.png')) as im:
        keep = ((uv>=0)&(uv<im.size)).all(1)&(depth>0)
    label = base/'label_2'/(fid+'.txt')
    if not label.exists():
        raise FileNotFoundError(label)
    g = fit_labels(xyz[keep & ((xyz>=LOW)&(xyz<HIGH)).all(1)], labels(label,cal)[0])[0]
    tmp = target.with_suffix('.tmp.npy')
    np.save(str(tmp),g)
    os.replace(str(tmp),str(target))
    return split,fid,len(g),int((g[:,0]>=50).sum())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--viewer',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    jobs=[(a.root,a.viewer,a.out,s,f) for s in ('train','val')
          for f in (a.root/'ImageSets'/(s+'.txt')).read_text().split()]
    assert len(set(j[-1] for j in jobs))==len(jobs)
    with ProcessPoolExecutor(a.workers) as pool, (a.out/'counts.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['split','frame','count','far'])
        writer.writerows(pool.map(generate,jobs,chunksize=8))
