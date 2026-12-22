"""Export a small semantic audit bundle; no training labels are changed."""
import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

CLASSES = ['road','sidewalk','building','wall','fence','pole','traffic light',
           'traffic sign','vegetation','terrain','sky','person','rider','car',
           'truck','bus','train','motorcycle','bicycle']


def select_frames(root):
    with (root/'frames.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['method']=='ggah' and r['distance']=='50']
    rows.sort(key=lambda r: (-float(r['mae']),r['frame']))
    worst = rows[:20]
    pool = sorted(rows[20:],key=lambda r:(float(r['mae']),r['frame']))
    reference = [pool[i] for i in np.linspace(0,len(pool)//2,10,dtype=int)]
    return [dict(frame=r['frame'],group=group,far_mae=float(r['mae']),far_count=int(r['n']))
            for group,items in [('worst',worst),('reference',reference)] for r in items]


def project(xyz, path):
    values={}
    for line in path.read_text().splitlines():
        key, text=line.split(':',1)
        values[key]=np.fromstring(text,sep=' ')
    transform=values.get('Tr_velo_to_cam',values.get('Tr_velo_cam')).reshape(3,4)
    rect=values.get('R0_rect',values.get('R_rect')).reshape(3,3)
    camera=np.column_stack((xyz,np.ones(len(xyz))))@transform.T@rect.T
    projection=np.column_stack((camera,np.ones(len(camera))))@values['P2'].reshape(3,4).T
    with np.errstate(divide='ignore',invalid='ignore'):
        uv=projection[:,:2]/projection[:,2,None]
    return uv, camera[:,2]


def export_frame(args, item):
    fid=item['frame']
    base=args.data_root/'training'
    raw=np.fromfile(str(base/'velodyne'/(fid+'.bin')),np.float32).reshape(-1,4)
    labels=np.load(str(args.labels/(fid+'.npy')))
    distance, ids=cKDTree(raw[:,:3]).query(labels)
    if np.any(distance>1e-5):
        raise ValueError('Ground labels are not original measured LiDAR points: '+fid)
    uv,depth=project(raw[:,:3],base/'calib'/(fid+'.txt'))
    image_path=base/'image_2'/(fid+'.png')
    with Image.open(str(image_path)) as im:
        width,height=im.size
    probabilities=np.load(str(args.probabilities/(fid+'.npy')))
    if probabilities.shape!=(height,width,19):
        raise ValueError('Expected original image sized H x W x 19 Cityscapes trainId probabilities')
    for block in np.array_split(probabilities,min(height,16)):
        block=block.astype(np.float32)
        if not np.isfinite(block).all() or block.min()<0 or block.max()>1 or not np.allclose(block.sum(2),1,atol=.005):
            raise ValueError('Invalid normalized probability map: '+fid)
    valid=np.isfinite(uv).all(1)&(depth>0)&(uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)
    pixels=np.zeros((len(raw),2),int)
    pixels[valid]=np.floor(uv[valid]).astype(int)
    sampled=np.full((len(labels),19),np.nan,np.float32)
    visible=valid[ids]
    x,y=pixels[ids].T
    sampled[visible]=probabilities[y[visible],x[visible]]
    # Same-pixel real-LiDAR depth competition is an occlusion warning, not proof of visibility.
    zbuffer=np.full((height,width),np.inf)
    np.minimum.at(zbuffer,(pixels[valid,1],pixels[valid,0]),depth[valid])
    depth_gap=np.full(len(labels),np.nan)
    depth_gap[visible]=depth[ids[visible]]-zbuffer[y[visible],x[visible]]
    class_map=np.argmax(probabilities,axis=2).astype(np.uint8)
    boundary=np.zeros(len(labels),bool)
    for dx in (-1,0,1):
        for dy in (-1,0,1):
            boundary[visible] |= class_map[np.clip(y[visible]+dy,0,height-1),np.clip(x[visible]+dx,0,width-1)] != class_map[y[visible],x[visible]]
    prediction=np.full(len(labels),np.nan,np.float32)
    reachable=np.zeros(len(labels),bool)
    prediction_file=args.g2/'frames'/(fid+'.npz')
    if prediction_file.exists():
        with np.load(str(args.g2/'frames'/(fid+'.npz'))) as saved:
            dist,which=cKDTree(labels).query(saved['xyz'])
            if len(np.unique(which))!=len(which) or np.any(dist>2e-4):
                raise ValueError('G2 point correspondence is ambiguous: '+fid)
            prediction[which]=saved['prediction']
            reachable[which]=saved['reachable']
    else:
        print('Prediction file absent; semantic audit retained:',fid,flush=True)
    dest=args.out/'frames'/fid
    dest.mkdir(parents=True)
    shutil.copyfile(str(image_path),str(dest/'image.png'))
    shutil.copyfile(str(base/'calib'/(fid+'.txt')),str(dest/'calib.txt'))
    np.savez_compressed(str(dest/'audit.npz'),lidar=raw,xyz=labels,raw_index=ids,uv=uv[ids],
                        probabilities=sampled.astype(np.float16),projection_valid=visible,
                        same_pixel_depth_gap=depth_gap,semantic_boundary=boundary,
                        prediction=prediction,reachable=reachable,prediction_available=prediction_file.exists())
    np.savez_compressed(str(dest/'image_semantics.npz'),road=probabilities[:,:,0],classes=class_map)
    rows=[]
    for lo,hi in [(0,30),(30,50),(50,70.4)]:
        mask=(labels[:,0]>=lo)&(labels[:,0]<hi)
        road=sampled[mask&visible,0]
        rows.append(dict(frame=fid,group=item['group'],distance=lo,total=int(mask.sum()),
                         valid=len(road),road_median=float(np.median(road)) if len(road) else None,
                         road_below_01=int((road<.1).sum()),road_above_09=int((road>.9).sum()),
                         boundary=int((boundary&mask).sum()),depth_conflict=int(((np.nan_to_num(depth_gap)>.3)&mask).sum())))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data-root','probabilities','labels','g2','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():
        parser.error('Use a new output directory')
    selected=select_frames(args.g2)
    args.out.mkdir(parents=True)
    (args.out/'selection.json').write_text(json.dumps(selected,indent=2))
    rows=[]
    for item in selected:
        rows.extend(export_frame(args,item))
        print('Exported',item['frame'],item['group'],flush=True)
    with (args.out/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out/'metadata.json').write_text(json.dumps(dict(
        classes=CLASSES,coordinate_frame='raw_lidar',sampling='floor UV, no interpolation',
        probability_source=str(args.probabilities),frames=len(selected),
        warning='Confidence thresholds and same-pixel depth gap are audit flags, not deletion rules. Selected frames are not an unbiased error-rate sample.'
    ),indent=2))
    print('Total MiB:',sum(p.stat().st_size for p in args.out.rglob('*') if p.is_file())/1024**2)


if __name__=='__main__':
    main()

