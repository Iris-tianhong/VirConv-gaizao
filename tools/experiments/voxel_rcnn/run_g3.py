"""KITTI-mini G3. Paired training followed by one shared KITTI validation pass."""
import argparse
import copy
import hashlib
import inspect
from pathlib import Path

import numpy as np
import torch

from .checkpoint import DEFAULT, SHA256, load_checked
from .diagnostics import capture_frame, gpu_iou, write_csv
from .evaluate import VAL_COUNT, check_split, infer, project, save_summary
from .g3_head import GROUPS, make_template, far_target
from .g3_train import correct, digest, examples, pair, train_epoch
from .mini_train import BATCH, EPOCHS, SEED, TRAIN_HASH, VAL_HASH, make_train, seed_all
from .run_mini import evaluate, save_pickle


def restore(path):
    # Only load our own trusted run directory. PyTorch 1.8 has no weights_only.
    kwargs = {'weights_only': True} if 'weights_only' in inspect.signature(torch.load).parameters else {}
    return torch.load(str(path), map_location='cpu', **kwargs)


def folder(root, key):
    return root/key[0]/f'epoch_{key[1]:02d}'


def fit(args, model, shared, train, prior):
    heads, opt, init = pair(prior, next(model.parameters()).device)
    frozen = digest(model.state_dict().values())
    base = dict(seed=SEED, train_hash=TRAIN_HASH, val_hash=VAL_HASH, pretrained=SHA256,
                init_hash=init, template_hash=digest([prior]), batch=BATCH,
                frames=16 if args.smoke else VAL_COUNT, smoke=args.smoke,
                parameters=sum(p.numel() for p in heads[GROUPS[0]].parameters()),
                code=hashlib.sha256(b''.join(Path(__file__).with_name(n).read_bytes()
                                    for n in ('g3_head.py','g3_train.py','run_g3.py'))).hexdigest())
    print('Shared controls', base, flush=True)
    runs = {('G0',0): dict(base, group='G0', epoch=0, batch=1)}
    snapshots, stats = {}, {}
    for ep in range(1, (1 if args.smoke else EPOCHS)+1):
        path = args.out/f'pair_{ep:02d}.pth'
        meta = dict(base, epoch=ep)
        if path.is_file():
            ck = restore(path)
            if ck['meta'] != meta:
                raise ValueError('Incompatible paired checkpoint, use a fresh OUT')
            summary = ck['stats']
            for g in GROUPS:
                heads[g].load_state_dict(ck['heads'][g], strict=True)
                opt[g].load_state_dict(ck['optim'][g])
            print('Restored', path, flush=True)
        else:
            summary = train_epoch(model, shared, train, heads, opt, ep, args.smoke)
            tmp = path.with_suffix('.tmp')
            torch.save(dict(meta=meta, stats=summary, heads={g:h.state_dict() for g,h in heads.items()},
                            optim={g:o.state_dict() for g,o in opt.items()}), tmp)
            tmp.replace(path)
        if digest(model.state_dict().values()) != frozen:
            raise RuntimeError('Frozen detector parameters or BN buffers changed')
        for k in ('steps','total_steps','batch_size','samples','order_hash','condition_hash'):
            if summary['G3-1'][k] != summary['G3-2'][k]:
                raise RuntimeError('Pair mismatch: '+k)
        for g in GROUPS:
            key = (g,ep)
            snapshots[key] = copy.deepcopy(heads[g]).eval().requires_grad_(False)
            runs[key] = dict(meta, group=g, weights_hash=digest(heads[g].state_dict().values()))
            stats[key] = dict(summary[g], init_hash=init, frozen_hash=frozen)
            dest = folder(args.out,key)
            dest.mkdir(parents=True,exist_ok=True)
            save_summary(dest/'train.json', stats[key])
            print(g, ep, stats[key], flush=True)
    return runs, snapshots, stats


@torch.no_grad()
def predict(root, ds, model, shared, runs, snapshots):
    missing = [k for k in runs if not (folder(root,k)/'predictions.pkl').exists()]
    if not missing:
        return
    # Replay only cheap heads and original post_processing on the same base features.
    results = {k:[] for k in missing}
    stages = {k:[] for k in missing}
    base = ('G0',0)
    def capture(fid, batch, result):
        i = len(stages[missing[0]])
        info = ds.kitti_infos[i]
        if fid != info['point_cloud']['lidar_idx'] or 'gt_boxes' in batch:
            raise ValueError('Invalid validation input')
        index, inputs = examples(batch, shared.pop())
        if base in missing:
            stages[base].append(capture_frame(fid,batch,result))
        calib = ds.get_calib(fid)
        for key in missing:
            if key == base:
                continue
            changed, delta, gate = correct(batch, snapshots[key], index, inputs)
            pred = model.post_processing(changed)[0][0]
            item = project(fid,pred,calib,info['image']['image_shape'])
            stage = capture_frame(fid,changed,item)
            stage.update(delta=delta[0].cpu().numpy(), gate=gate[0].cpu().numpy())
            stages[key].append(stage)
            results[key].append(item)
    n = runs[base]['frames']
    original = infer(ds,model,n,capture=capture)
    if base in missing:
        results[base] = original
    for key in missing:
        if len(stages[key]) != n or len(results[key]) != n:
            raise RuntimeError('Incomplete paired predictions')
        dest = folder(root,key)
        dest.mkdir(parents=True,exist_ok=True)
        save_pickle(dest/'predictions.pkl', (runs[key],results[key],stages[key]))
        print('Saved', dest, flush=True)


def boundary_rows(root, runs, ds):
    # Fix the GT and candidate index at G0 so NMS changes cannot bias endpoint MAE.
    import pickle
    def stages(key):
        with (folder(root,key)/'predictions.pkl').open('rb') as f:
            meta, _, records = pickle.load(f)
        if meta != runs[key]:
            raise RuntimeError('Incompatible cached predictions')
        return records
    base = stages(('G0',0))
    fixed, gt, rows = [], [], []
    for i, (s,info) in enumerate(zip(base,ds.kitti_infos)):
        ids = s['final_ids']
        a = info['annos']
        cars = np.flatnonzero((a['name']=='Car') & (a['difficulty']>=0) & (a['difficulty']<=2))
        if not len(ids) or not len(cars):
            continue
        truth = a['gt_boxes_lidar'][a['index'][cars],:7]
        overlap = gpu_iou(s['refined'][ids],truth)
        for j, col in enumerate(cars):
            k = int(overlap[:,j].argmax())
            val = float(overlap[k,j])
            if val < .5:
                continue
            fixed.append((i,int(ids[k])))
            gt.append(truth[j])
            rows.append(dict(frame_id=s['frame_id'], gt_index=int(col), difficulty=int(a['difficulty'][col]),
                             points=int(a['num_points_in_gt'][col]), g0_iou=val))
    if not rows:
        raise RuntimeError('Empty boundary diagnostic')
    truth = torch.tensor(np.asarray(gt), dtype=torch.float32)
    summary = {}
    for key in runs:
        seq = base if key[0]=='G0' else stages(key)
        if len(seq) != len(base) or any(x['frame_id'] != y['frame_id'] or
                not np.array_equal(x['scores'],y['scores']) or not np.array_equal(x['roi'],y['roi'])
                for x,y in zip(base,seq)):
            raise RuntimeError('Unpaired G0/G3 scores or proposals')
        box = torch.from_numpy(np.stack([seq[i]['refined'][j] for i,j in fixed]))
        if key[0] == 'G0':
            original = box
            target = far_target(original,truth)
        # Keep the original signed vehicle axis even for side-on proposals.
        err = (target-(box[:,3]-original[:,3])).abs().numpy()
        summary[key] = {}
        for label,select in [('hard',lambda r:True),('moderate',lambda r:r['difficulty']<=1),
                             ('critical',lambda r:r['g0_iou']<.7),('good',lambda r:r['g0_iou']>=.7),
                             ('sparse',lambda r:6<=r['points']<=15)]:
            subset = err[[select(r) for r in rows]]
            summary[key][label+'_far_end_mae_cm'] = float(subset.mean()*100) if len(subset) else ''
        if key[0] != 'G0':
            delta = np.asarray([seq[i]['delta'][j] for i,j in fixed])
            if not np.isfinite(err).all() or not np.isfinite(delta).all():
                raise FloatingPointError('Invalid geometry')
            if not runs[key]['smoke'] and not np.any(delta):
                raise RuntimeError('No changed validation boxes')
            summary[key]['mean_abs_delta_cm'] = float(np.abs(delta).mean()*100)
            summary[key]['mean_gate'] = float(np.mean([seq[i]['gate'][j] for i,j in fixed]))
        else:
            summary[key].update(mean_abs_delta_cm=0.,mean_gate=0.)
        for row, val in zip(rows, err):
            row['%s_ep%d_cm'%key] = float(val*100)
    write_csv(root/'boundaries.csv',rows)
    return summary


def reports(root, runs, ds, stats):
    bounds = boundary_rows(root,runs,ds)
    refs, rows = {}, []
    for key, run in runs.items():
        g, ep = key
        ref = {} if not ep else {'G0':refs['G0']}
        if g == 'G3-2':
            ref['G3-1'] = refs['G3-1']
        info, current = evaluate(folder(root,key),ds,None,run,ref,run['smoke'])
        if g != 'G3-2':
            refs[g] = current
        ap = info['car_3d_iou_070']
        row = dict(group=g, epoch=ep, batch=run['batch'] if ep else '', steps=stats[key]['total_steps'] if ep else 0,
                   condition_match=True if ep else '', diagnostic_fp=info['diagnostic_fp'])
        for level in ('easy','moderate','hard'):
            row['R40_'+level] = ap['R40'][level] if ap else ''
        for name in ('G0','G3-1'):
            for metric in ('rescued','lost','up70','down70','new_fp','removed_fp'):
                row[metric+'_vs_'+name] = info['paired'].get(name,{}).get(metric,'')
        for k in ('hits','refined_coverage_07','scored_coverage_07','localization','nms'):
            row[k] = info['diagnostic'][k]
        for label, select in [('far',lambda r:r['distance']=='50-70.4'),
                              ('sparse',lambda r:r['support']=='6-15'),
                              ('far_sparse',lambda r:r['support']=='6-15' and r['distance']=='50-70.4')]:
            sub = [r for r in current[0] if select(r)]
            row[label+'_gt'] = len(sub)
            row[label+'_refined70'] = sum(r['refined_iou']>=.7 for r in sub)
            row[label+'_hits'] = sum(r['hit'] for r in sub)
        row.update(bounds[key])
        rows.append(row)
        write_csv(root/'comparison.csv',rows)
    print('Finished',len(rows),'evaluations:',root/'comparison.csv',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data-root','mini','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('Use the existing spconv2 CUDA environment')
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from .model import read_config, CarVoxelRCNN
    args.out.mkdir(parents=True, exist_ok=True)
    seed_all(SEED)
    cfg = read_config()
    ds = KittiDataset(cfg.DATA_CONFIG, ['Car'], training=False, root_path=args.data_root)
    if (check_split(ds.sample_id_list,ds.kitti_infos) != VAL_HASH or
            (args.mini/'ImageSets/val.txt').read_text().splitlines() != ds.sample_id_list):
        raise ValueError('Unexpected KITTI val split')
    train = make_train(read_config().DATA_CONFIG,args.data_root,args.mini.resolve(),ds.sample_id_list)
    prior, cars = make_template(args.data_root,train.data_augmentor.data_augmentor_queue[0].db_infos['Car'],
                                train.sample_id_list)
    print('Template train cars',cars,'torch',torch.__version__, flush=True)
    model = CarVoxelRCNN(cfg.MODEL,1,ds)
    print('Strict load',load_checked(model,DEFAULT),flush=True)
    model.cuda().eval().requires_grad_(False)
    shared = []
    hook = model.roi_head.shared_fc_layer.register_forward_hook(lambda m, x, y: shared.append(y.detach()))
    try:
        runs, snapshots, stats = fit(args,model,shared,train,prior)
        predict(args.out,ds,model,shared,runs,snapshots)
    finally:
        hook.remove()
    del model, snapshots
    torch.cuda.empty_cache()
    reports(args.out,runs,ds,stats)


if __name__ == '__main__':
    main()

