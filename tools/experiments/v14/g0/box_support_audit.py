"""G0-B/C audit on the same identity-scale, Y-flipped eval records as G0."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from ground_audit import LOW, HIGH, conv3_grid


def shifted_union(grid, offsets):
    pad = max(offsets)
    padded = np.pad(grid, pad)
    w, h = grid.shape
    return np.logical_or.reduce([padded[pad+i:pad+i+w, pad+j:pad+j+h]
                                for i in offsets for j in offsets])


def lookup(grid, cells):
    inside = ((cells >= 0) & (cells < grid.shape)).all(1)
    result = np.zeros(len(cells), bool)
    result[inside] = grid[tuple(cells[inside].T)]
    return result


def coverage(grids, xyz):
    xy = (xyz[:, :2] * [1, -1] - LOW[:2]) / .2
    cell = np.floor(xy).astype(int)
    result = {key: lookup(grids[key], cell) for key in ('same','square5','square9')}
    # BEV cells are sampled at their centers. Zero-weight interpolation taps do not count.
    uv = xy - .5
    base = np.floor(uv).astype(int)
    frac = uv - base
    result['head'] = np.logical_or.reduce([
        lookup(grids['dilated'], base + [i,j]) &
        ((frac[:,0] if i else 1-frac[:,0]) * (frac[:,1] if j else 1-frac[:,1]) > 0)
        for i in (0,1) for j in (0,1)])
    inside = ((xy >= 0) & (xy < grids['same'].shape)).all(1)
    return {k: v & inside for k,v in result.items()}


def surrounded(xy, target):
    angles = np.sort(np.arctan2(xy[:,1]-target[1],xy[:,0]-target[0]))
    return bool(np.max(np.diff(np.r_[angles, angles[0]+2*np.pi])) < np.pi)


def box_audit(g, box):
    x,y,z,l,w,h,yaw = box
    rot = np.array([[np.cos(yaw),np.sin(yaw)],[-np.sin(yaw),np.cos(yaw)]])
    local = (g[:,:2]-[x,y]) @ rot.T
    outside = np.abs(local) - [l/2,w/2]
    ring = (outside.max(1) > .2) & (np.linalg.norm(np.maximum(outside,0),axis=1) <= 3)
    xy, heights = local[ring], g[ring,2]
    row = dict(ring_points=len(xy),verified=False,reason='few_points',center_dz_m=None,
               max_corner_abs_dz_m=None, corners_inside=None)
    if len(xy) < 8:
        return row
    a = np.column_stack((xy,np.ones(len(xy))))
    coef = np.linalg.lstsq(a,heights,rcond=None)[0]
    keep = abs(a @ coef-heights) <= .08
    if keep.sum()<8 or keep.mean()<.7:
        row['reason']='few_inliers'
        return row
    coef,_,rank,_=np.linalg.lstsq(a[keep],heights[keep],rcond=None)
    if rank<3 or np.linalg.norm(coef[:2])>np.tan(np.deg2rad(20)):
        row['reason']='unstable_plane'
        return row
    corners=np.array([[-1,-1],[-1,1],[1,-1],[1,1]])*[l/2,w/2]
    row['corners_inside']=sum(surrounded(xy[keep],c) for c in corners)
    if not surrounded(xy[keep],[0,0]):
        row['reason']='one_sided'
        return row
    row.update(verified=True,reason='center_bracketed',center_dz_m=z-h/2-coef[2])
    if row['corners_inside']==4:
        row['max_corner_abs_dz_m']=max(abs(row['center_dz_m']-corners@coef[:2]))
    return row


def samples(box):
    x,y,z,l,w,h,a=box
    nx,ny=np.maximum(1,np.ceil([l/.2,w/.2]).astype(int))
    u,v=np.meshgrid(((np.arange(nx)+.5)/nx-.5)*l,((np.arange(ny)+.5)/ny-.5)*w)
    uv=np.column_stack((u.ravel(),v.ravel()))
    if len(uv)>256:
        uv=uv[np.linspace(0,len(uv)-1,256,dtype=int)]
    xy=uv@[[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]]+[x,y]
    pts=np.column_stack((xy,np.full(len(xy),z-h/2)))
    return pts[((pts>=LOW)&(pts<HIGH)).all(1)]


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--viewer',type=Path,default=Path('E:/litianhong/Visualization'))
    ap.add_argument('--training',type=Path,default=Path('E:/litianhong/kitti/training'))
    ap.add_argument('--g0',type=Path,default=Path('output/v14/g0'))
    ap.add_argument('--out',type=Path,default=Path('output/v14/g0_bc'))
    args=ap.parse_args()
    sys.path.insert(0,str(args.viewer))
    from data_loader import calibration,labels
    args.out.mkdir(parents=True,exist_ok=True)
    boxes_report,stats=[],[]
    gallery=[]
    for path in sorted((args.viewer/'demo/traces/eval').glob('*/input_points.npz')):
        with np.load(path) as record:
            m=json.loads(str(record['metadata']))
            if m['branch']!='virtual/rotation_2' or m['training']:
                continue
            grid=conv3_grid(record['output_points'][:,:3])
        grids=dict(same=grid,dilated=shifted_union(grid,[-2,0,2]),
                   square5=shifted_union(grid,range(-2,3)),square9=shifted_union(grid,range(-4,5)))
        fid=m['frame_id']
        with np.load(args.g0/(fid+'.npz')) as saved:
            g=saved['xyz']
            flags=coverage(grids,g)
            np.testing.assert_array_equal(flags['same'],saved['conv3_supported'])
        def tally(source,pts,hits):
            for lo,hi in [(0,30),(30,50),(50,70.4)]:
                sel=(pts[:,0]>=lo)&(pts[:,0]<hi)
                stats.append(dict(frame=fid,source=source,x_min=lo,n=int(sel.sum()),
                                  **{k:int(v[sel].sum()) for k,v in hits.items()}))
        tally('lidar',g,flags)
        txt=fid+'.txt'
        boxes,names,ids,_=labels(args.training/'label_2'/txt,calibration(args.training/'calib'/txt))
        pseudo,owners=[],[]
        for b,name,oid in zip(boxes,names,ids):
            if name!='Car' or not 30<=b[0]<70.4:
                continue
            pts=samples(b) if b[0]>=50 else np.empty((0,3))
            hits=coverage(grids,pts)
            boxes_report.append(dict(frame=fid,object_id=oid,x_m=b[0],samples=len(pts),
                                     **{k:int(v.sum()) for k,v in hits.items()},**box_audit(g,b)))
            pseudo.extend(pts)
            owners.extend([oid]*len(pts))
        p=np.asarray(pseudo).reshape(-1,3)
        pf=coverage(grids,p)
        tally('box',p,pf)
        np.savez_compressed(args.out/(fid+'.npz'),lidar_xyz=g,box_xyz=p,box_id=np.asarray(owners,int),
                            **{'lidar_'+k:v for k,v in flags.items()},**{'box_'+k:v for k,v in pf.items()})
        if len(p):
            im=Image.new('RGB',(830,820),'white')
            draw=ImageDraw.Draw(im)
            for points,colors in [(g,np.where(flags['head'],'teal','lightgray')),
                                  (p,np.where(pf['head'],'darkorange','purple'))]:
                for (x,y,_),color in zip(points,colors):
                    draw.point((int(30+x*10),int(410-y*10)),fill=str(color))
            draw.line((530,30,530,810),fill='gray')
            draw.text((8,5),fid+' | lidar: teal/gray = supported/other; box: orange/purple; line: X=50 m',fill='black')
            im.save(args.out/(fid+'.png'))
            gallery.append('<figure><img src="'+fid+'.png"><figcaption>'+fid+'</figcaption></figure>')
    write_csv(args.out/'coverage.csv',stats)
    write_csv(args.out/'boxes.csv',boxes_report)
    (args.out/'index.html').write_text('<meta charset=utf-8><title>G0-B/C</title><h1>G0-B/C | evaluation</h1>'+''.join(gallery),encoding='utf8')


if __name__=='__main__':
    main()
