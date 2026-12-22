"""View G0 labels against the original KITTI LiDAR in BEV and side view."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frame', default='000001')
    parser.add_argument('--results', type=Path, default=Path('E:/litianhong/VirConv/output/g0'))
    parser.add_argument('--training', type=Path, default=Path('E:/litianhong/kitti/training'))
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    from data_loader import calibration, labels
    fid = args.frame.zfill(6)
    p = np.fromfile(args.training/'velodyne'/f'{fid}.bin', np.float32).reshape(-1, 4)
    p = p[(p[:,0]>=0) & (p[:,0]<70.4) & (abs(p[:,1])<40)]
    with np.load(args.results/f'{fid}.npz') as z:
        g, hit = z['xyz'], z['conv3_supported']
    boxes = labels(args.training/'label_2'/f'{fid}.txt', calibration(args.training/'calib'/f'{fid}.txt'))[0]
    fig, (bev, side) = plt.subplots(2, figsize=(11,9), gridspec_kw={'height_ratios':[3,1]})
    for ax, dim in [(bev,1),(side,2)]:
        for pts, color, name in [(p,'#bbbbbb','LiDAR'),(g[hit],'#128668','ground + conv3 support'),(g[~hit],'#c95412','ground without support')]:
            ax.scatter(pts[:,0], pts[:,dim], s=1.5, color=color, label=name)
        ax.set(xlim=(0,70.4), xlabel='Forward X (m)', ylabel=('Left Y (m)' if dim==1 else 'Height Z (m)'))
    for x,y,_,l,w,_,a in boxes:
        corners = np.array([[-1,-1],[1,-1],[1,1],[-1,1]]) * [l/2,w/2]
        rot = [[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]]
        bev.add_patch(Polygon(corners @ rot + [x,y],fill=False,color='navy',lw=.9))
    bev.set_aspect('equal')
    bev.legend(loc='upper right',markerscale=4,fontsize=8)
    side.set_ylim(-3,1)
    fig.suptitle(f'G0 | KITTI {fid} | observed labels {len(g)} | eval support {hit.sum()}')
    fig.tight_layout()
    if args.save:
        fig.savefig(args.save,dpi=150)
    else:
        plt.show()


if __name__ == '__main__':
    main()
