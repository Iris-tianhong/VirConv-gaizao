"""Road grid lookup in raw coordinates; unchanged network input features."""
import numpy as np
from .virtual_point_filter import select_points


def road_region(xyz, context):
    if context is None:
        raise ValueError('Road sampling requires a road grid')
    grid, params, swap = context
    points = xyz.copy()
    if swap is not None:
        boundary = 70.4 - swap
        points[:, 0] = np.where(points[:, 0] >= boundary, points[:, 0]-boundary, points[:, 0]+swap)
    angle, flip, scale = params
    points /= scale
    if flip: points[:, 1] *= -1
    c,s = np.cos(angle),np.sin(angle)
    points[:, :2] = points[:, :2].dot(np.array([[c,-s],[s,c]]))
    ids = np.floor((points[:, :2]-grid['origin'])/float(grid['cell'])).astype(np.int64)
    valid = ((ids >= 0) & (ids < np.array(grid['road'].shape))).all(1)
    result = np.zeros(len(points),dtype=bool)
    j = np.flatnonzero(valid); ij = ids[j]
    height = (points[j,2]-grid['height'][ij[:,0],ij[:,1]])*scale
    result[j] = grid['road'][ij[:,0],ij[:,1]] & (height > .2) & (height < 3.)
    return result


def mixed_select(bins, quotas, scores, seed, region):
    keep=np.zeros(len(bins),dtype=bool)
    for b,q in enumerate(quotas):
        n=int((bins==b).sum());nr=int(((bins==b)&region).sum())
        qr=int(q)*nr//max(n,1)
        for active,budget,ranking in [(region,qr,scores),(~region,int(q)-qr,None)]:
            ids=np.flatnonzero((bins==b)&active)
            if budget:
                keep[ids[select_points(np.zeros(len(ids),dtype=int),np.array([budget]),seed+b,ranking[ids] if ranking is not None else None)]]=True
    return keep


def validate_transforms(config, training):
    if training:
        a=config.DATA_AUGMENTOR
        active=[x for x in a.AUG_CONFIG_LIST if x.NAME not in a.DISABLE_AUG_LIST]
        names=[x.NAME for x in active if x.NAME.startswith('random_world')]
        if names != ['random_world_rotation','random_world_flip','random_world_scaling']:
            raise ValueError('Road lookup requires rotation/flip/scaling in this order')
        if next(x for x in active if x.NAME=='random_world_flip').ALONG_AXIS_LIST != ['x']:
            raise ValueError('Road lookup supports x-axis flip only')
    elif config.get('X_TRANS') is not None:
        a=config.X_TRANS
        items=a if isinstance(a,list) else a.AUG_CONFIG_LIST
        if [x.NAME for x in items] != ['world_rotation','world_flip','world_scaling']:
            raise ValueError('Unsupported road TTA transform order')
