"""Compare exported predictions on locally viewable frames; no detector dependencies."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path('E:/litianhong/Visualization/demo')
OUT = Path('output/v12/viewer_prediction_comparison')
METHODS = ['baseline2', 'density', 'run_4']

def corners(b):
    p = np.array([[-1,-1],[1,-1],[1,1],[-1,1]]) * b[3:5]/2
    c,s = np.cos(b[6]),np.sin(b[6])
    return p.dot(np.array([[c,s],[-s,c]]))+b[:2]

def area(p):
    if len(p)<3:return 0.
    p=np.asarray(p)
    return abs(np.dot(p[:,0],np.roll(p[:,1],-1))-np.dot(p[:,1],np.roll(p[:,0],-1)))/2

def iou(a,b):
    poly=list(corners(a));clip=corners(b)
    for u,v in zip(clip,np.roll(clip,-1,axis=0)):
        old=poly;poly=[]
        if not old:break
        prev=old[-1];dprev=np.cross(v-u,prev-u)
        for cur in old:
            dcur=np.cross(v-u,cur-u)
            if (dcur>=0)!=(dprev>=0):poly.append(prev+(cur-prev)*dprev/(dprev-dcur))
            if dcur>=0:poly.append(cur)
            prev,dprev=cur,dcur
    inter=area(poly)
    return inter/max(a[3]*a[4]+b[3]*b[4]-inter,1e-12)

def match(a,b,an,bn):
    if not len(a) or not len(b):return {}
    scores=np.array([[iou(x,y) if an[i]==bn[j] else 0 for j,y in enumerate(b)] for i,x in enumerate(a)])
    # Maximize number of accepted matches, then summed overlap.
    cost=np.where(scores>=.25,100+scores,0)
    rows,cols=linear_sum_assignment(-cost)
    return {int(i):(int(j),float(scores[i,j])) for i,j in zip(rows,cols) if scores[i,j]>=.25}

def run(primary_only=False):
    global OUT
    if primary_only: OUT = OUT.with_name(OUT.name + "_above_threshold")
    OUT.mkdir(parents=True,exist_ok=True)
    frames=[];missing=[]
    for folder in sorted((ROOT/'frames').iterdir()):
        if not (folder/'metadata.json').is_file():continue
        fid=folder.name
        if not all((ROOT/'paired_predictions'/m/(fid+'.npz')).is_file() for m in METHODS):missing.append(fid);continue
        meta=json.loads((folder/'metadata.json').read_text())
        gt=np.load(str(folder/'gt_boxes.npy'));data={}
        for m in METHODS:
            with np.load(str(ROOT/'paired_predictions'/m/(fid+'.npz')),allow_pickle=False) as z:
                assert str(z['coordinate_frame'])=='raw_lidar' and str(z['frame_id'])==fid
                ids=np.flatnonzero(z['scores']>.4 if primary_only else z['scores']>=.4)
                data[m]={k:z[k][ids] for k in ['boxes','scores','names']};data[m]['ids']=ids
        mappings={m:match(gt,data[m]['boxes'],meta['names'],data[m]['names']) for m in METHODS}
        objects=[]
        for g,(name,oid) in enumerate(zip(meta['names'],meta['object_ids'])):
            row=dict(gt_id=oid,name=name,x=float(gt[g,0]),y=float(gt[g,1]),scores={},prediction_ids={},bev_iou={})
            for m in METHODS:
                pair=mappings[m].get(g)
                row['scores'][m]=float(data[m]['scores'][pair[0]]) if pair else None
                row['prediction_ids'][m]=int(data[m]['ids'][pair[0]]) if pair else None
                row['bev_iou'][m]=pair[1] if pair else None
            objects.append(row)
        unmatched={m:[dict(prediction_id=int(data[m]['ids'][j]),score=float(data[m]['scores'][j]),box=data[m]['boxes'][j].tolist()) for j in range(len(data[m]['boxes'])) if j not in {v[0] for v in mappings[m].values()}] for m in METHODS}
        pairs={}
        for m in METHODS[1:]:
            mm=match(data['baseline2']['boxes'],data[m]['boxes'],data['baseline2']['names'],data[m]['names'])
            pairs[m]=[dict(baseline_id=int(data['baseline2']['ids'][i]),other_id=int(data[m]['ids'][j]),bev_iou=ov,delta=float(data[m]['scores'][j]-data['baseline2']['scores'][i])) for i,(j,ov) in mm.items()]
        frames.append(dict(frame=fid,counts={m:len(data[m]['scores']) for m in METHODS},objects=objects,unmatched=unmatched,pairs=pairs))
    (OUT/'details.json').write_text(json.dumps(dict(threshold=.4,strict_threshold=primary_only,matching_bev_iou=.25,missing=missing,frames=frames),ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 可视化帧预测对比','', '显示阈值 score >= 0.4；同类旋转 BEV IoU >= 0.25，按最多匹配数、再最大总 IoU 一对一匹配。此为定位可视化差异的宽松关联，不是 KITTI AP/漏检判定；未考虑难度、DontCare 等官方忽略规则。预测编号为 NPZ 原始零基编号。', '', '| 帧 | baseline2 | density | run_4 |','|---|---:|---:|---:|']
    for f in frames:lines.append('| '+f['frame']+' | '+' | '.join(str(f['counts'][m]) for m in METHODS)+' |')
    for f in frames:
        lines+=['','## '+f['frame'],'','| GT编号/类别 | x / y (m) | baseline2分数 | density分数 | run_4分数 |','|---|---|---:|---:|---:|']
        for o in f['objects']:
            lines.append('| {} {} | {:.1f} / {:.1f} | {} |'.format(o['gt_id'],o['name'],o['x'],o['y'],' | '.join('未匹配' if o['scores'][m] is None else '{:.6f} (预测#{}, IoU {:.3f})'.format(o['scores'][m],o['prediction_ids'][m],o['bev_iou'][m]) for m in METHODS)))
        for m in METHODS:
            lines+=['',m+' 未匹配GT的预测（不直接判为误检）：'+('; '.join('#{}: score={:.6f}, x={:.1f}, y={:.1f}'.format(o['prediction_id'],o['score'],o['box'][0],o['box'][1]) for o in f['unmatched'][m]) or '无')]
    lines.insert(2, '本报告仅统计 score > 0.4，排除后处理阈值分数附加框；这不是完整去重，也不是官方 AP。' if primary_only else '注意：包含后处理人为设为 0.4 的附加框，GT 最大重叠匹配可能选中附加框；不能将表中 0.4 直接解读为该目标主预测置信度低。')
    (OUT/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    print('frames',len(frames),'missing',missing)
    print('counts differ',[(f['frame'],f['counts']) for f in frames if len(set(f['counts'].values()))>1])
    for m in METHODS[1:]:
        d=[p['delta'] for f in frames for p in f['pairs'][m]]
        print(m,'paired',len(d),'mean delta',np.mean(d),'min/max',min(d),max(d))
    print('GT differences')
    for f in frames:
        for o in f['objects']:
            flags=[o['scores'][m] is not None for m in METHODS]
            if any(flags) and not all(flags): print(f['frame'],o['gt_id'],o['name'],round(o['x'],1),o['scores'])

if __name__=='__main__':
    import sys
    run('--above-threshold' in sys.argv)
