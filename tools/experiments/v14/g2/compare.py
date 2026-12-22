"""G2-A: fixed train-only baselines evaluated on exported G1 reachable points."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def fit_baselines(label_root, subset):
    ids = (subset/'ImageSets/train.txt').read_text().split()
    val_ids = set((subset/'ImageSets/val.txt').read_text().split())
    if len(ids) != len(set(ids)) or set(ids) & val_ids:
        raise ValueError('Invalid train/validation split')
    heights, normal, rhs = [], np.zeros((3,3)), np.zeros(3)
    for fid in ids:
        g = np.load(str(label_root/(fid+'.npy'))).astype(np.float64)
        a = np.column_stack((g[:,:2],np.ones(len(g))))
        normal += a.T @ a
        rhs += a.T @ g[:,2]
        heights.append(g[:,2])
    return dict(train_frames=len(ids), train_ids=ids,
                median_z=float(np.median(np.concatenate(heights))),
                plane=np.linalg.solve(normal,rhs).tolist(),
                plane_source='one global least-squares plane fitted only on training labels')


def metrics(error):
    return dict(n=len(error),mae=float(np.abs(error).mean()),
                rmse=float(np.sqrt(np.mean(error**2))),p90=float(np.percentile(abs(error),90)),
                signed_bias=float(error.mean()))


def summarize(root):
    baseline=json.loads((root/'baselines.json').read_text())
    pools={}
    frame_rows=[]
    for path in sorted((root/'frames').glob('*.npz')):
        with np.load(str(path)) as z:
            xyz, prediction, valid = z['xyz'],z['prediction'],z['reachable']
        distances=xyz[:,0]
        estimates=dict(ggah=prediction,constant=np.full(len(xyz),baseline['median_z']),
                       train_plane=np.column_stack((xyz[:,:2],np.ones(len(xyz))))@baseline['plane'])
        for lo,hi in [(0,30),(30,50),(50,70.4)]:
            keep=valid&(distances>=lo)&(distances<hi)
            if not keep.any():
                continue
            for name, estimate in estimates.items():
                error=estimate[keep]-xyz[keep,2]
                pools.setdefault((lo,name),[]).append(error)
                frame_rows.append(dict(frame=path.stem,distance=lo,method=name,**metrics(error)))
    if not frame_rows:
        raise ValueError('No exported reachable labels')
    summary=[dict(distance=lo,method=name,**metrics(np.concatenate(errors)))
             for (lo,name),errors in sorted(pools.items())]
    for filename,rows in [('summary.csv',summary),('frames.csv',frame_rows)]:
        with (root/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(summary,indent=2))
    return frame_rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exports',type=Path)
    p.add_argument('--labels',type=Path)
    p.add_argument('--subset',type=Path)
    p.add_argument('--save-baselines',type=Path)
    a=p.parse_args()
    if a.exports:
        summarize(a.exports)
    else:
        a.save_baselines.parent.mkdir(parents=True,exist_ok=True)
        a.save_baselines.write_text(json.dumps(fit_baselines(a.labels,a.subset),indent=2))
