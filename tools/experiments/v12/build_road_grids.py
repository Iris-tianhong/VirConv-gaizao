"""Offline semantic road BEV grids from original-size probabilities and Patchwork++ ground."""
import argparse,json
from pathlib import Path
import numpy as np


def project(xyz,path):
    calib={}
    for line in Path(path).read_text().splitlines():
        key,_,value=line.partition(':')
        calib[key]=np.fromstring(value,sep=' ')
    rect=np.column_stack((xyz,np.ones(len(xyz)))).dot(calib['Tr_velo_to_cam'].reshape(3,4).T).dot(calib['R0_rect'].reshape(3,3).T)
    image=np.column_stack((rect,np.ones(len(rect)))).dot(calib['P2'].reshape(3,4).T)
    return image[:,:2]/np.maximum(rect[:,2:3],1e-8),rect[:,2]


def build(xyz,prob):
    shape=(160,320);origin=np.array([0.,-80.]);cell=.5
    ids=np.floor((xyz[:,:2]-origin)/cell).astype(int)
    good=np.isfinite(xyz).all(1)&np.isfinite(prob)&((ids>=0)&(ids<shape)).all(1)
    ids=ids[good];xyz=xyz[good];prob=prob[good]
    road=np.zeros(shape,dtype=bool);blocked=np.zeros(shape,dtype=bool);height=np.full(shape,np.nan,dtype=np.float32)
    keys=ids[:,0]*shape[1]+ids[:,1]
    for k in np.unique(keys):
        mask=keys==k;i,j=divmod(int(k),shape[1]);p=prob[mask]
        blocked[i,j]=np.any(p<=.3)
        if len(p)>=2 and np.median(p)>=.7 and not blocked[i,j] and np.ptp(xyz[mask,2])<=.3:
            road[i,j]=True;height[i,j]=np.median(xyz[mask,2])
    observed=road.copy()
    # Fill only a single-cell hole bracketed by road on opposite sides; never overwrite negative evidence.
    for axis in [0,1]:
        before=np.roll(observed,1,axis);after=np.roll(observed,-1,axis)
        z1=np.roll(height,1,axis);z2=np.roll(height,-1,axis)
        compatible=np.isfinite(z1)&np.isfinite(z2)&(np.abs(np.nan_to_num(z1)-np.nan_to_num(z2))<=.2)
        fill=before&after&~blocked&~road&compatible
        fill[0,:]=fill[-1,:]=False;fill[:,0]=fill[:,-1]=False
        height[fill]=(z1[fill]+z2[fill])/2;road[fill]=True
    return dict(road=road,height=height,observed=observed,blocked=blocked,origin=origin,cell=np.array(cell),version=np.array(1))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training-root',type=Path,required=True)
    p.add_argument('--probabilities',type=Path,required=True)
    p.add_argument('--ground-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--frame-ids',type=Path)
    a=p.parse_args()
    ids=a.frame_ids.read_text().split() if a.frame_ids else [x.stem for x in sorted(a.probabilities.glob('*.npy'))]
    if not ids:raise ValueError('No frames')
    a.output.mkdir(parents=True,exist_ok=True)
    for fid in ids:
        target=a.output/(fid+'.npz')
        if target.exists():raise FileExistsError(str(target))
        xyz=np.fromfile(str(a.training_root/'velodyne'/(fid+'.bin')),dtype=np.float32).reshape(-1,4)[:,:3]
        with np.load(str(a.ground_dir/(fid+'.npz')),allow_pickle=False) as g:
            index=g['ground_idx'];assert index.ndim==1 and np.issubdtype(index.dtype,np.integer)
            if len(index) and (index.min()<0 or index.max()>=len(xyz)):raise ValueError('Ground index mismatch')
            xyz=xyz[index]
        probabilities=np.load(str(a.probabilities/(fid+'.npy')),mmap_mode='r')
        from PIL import Image
        w,h=Image.open(str(a.training_root/'image_2'/(fid+'.png'))).size
        if probabilities.shape!=(h,w,19):raise ValueError('Expected original-size HxWx19 probabilities')
        uv,depth=project(xyz,a.training_root/'calib'/(fid+'.txt'))
        valid=(depth>0)&np.isfinite(uv).all(1)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
        uv=np.floor(uv[valid]).astype(int);xyz=xyz[valid]
        prob=np.asarray(probabilities[uv[:,1],uv[:,0],0],dtype=float)
        if not np.isfinite(prob).all() or np.any((prob<0)|(prob>1)):raise ValueError('Invalid road probability')
        grid=build(xyz,prob)
        with target.open('xb') as f:np.savez_compressed(f,**grid)
        print(fid,'road cells',grid['road'].sum(),'observed',grid['observed'].sum(),flush=True)
    (a.output/'manifest.json').write_text(json.dumps(dict(version=1,road_threshold=.7,nonroad_threshold=.3,cell=.5,frames=ids,probabilities=str(a.probabilities),ground=str(a.ground_dir)),indent=2))

if __name__=='__main__':main()
