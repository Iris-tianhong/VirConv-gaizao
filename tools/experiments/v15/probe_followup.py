"""Cached candidate diagnostics and controlled vehicle/distance-balanced probe fit."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from .ground_probe import complete, dump, sha, torch_load
from .ground_probe_data import partition
from .probe_followup_data import distance_bin, vehicle_weights, support_stats, wbf_members


def csv_write(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def candidate_gt(d):
    import torch
    from pcdet.ops.iou3d_nms import iou3d_nms_utils as ops
    n = len(d['boxes'])
    if not len(d['gt']):
        return np.full(n, -1, np.int64), np.zeros((n, 0), np.float32)
    with torch.no_grad():
        bev = ops.boxes_iou_bev(torch.from_numpy(d['boxes']).cuda(), torch.from_numpy(d['gt']).cuda()).cpu().numpy()
    ids = bev.argmax(1)
    # Reconstruct original candidate labels; no Z used for association.
    pos = d['positive']
    if pos.any():
        if np.any(bev.max(1)[pos] < .5):
            raise ValueError('Cached positive no longer meets BEV threshold')
        expected = d['gt'][ids[pos], 2]-d['boxes'][pos, 2]
        if not np.allclose(expected, d['target'][pos], atol=1e-6, rtol=0):
            raise ValueError('Reconstructed GT identity differs from cached target')
    return ids, bev


def selected(d, matched):
    bins = np.full(len(matched), -1, np.int64)
    valid = matched >= 0
    bins[valid] = distance_bin(d['gt'][matched[valid], 0])
    use = d['positive'] & (d['mask'].sum(1) >= 3) & (bins >= 0)
    return use, bins


def read(path):
    with np.load(str(path), allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def load_probes(folder, cache_hash):
    from .ground_probe_model import ZProbe
    p = json.loads((folder/'protocol.json').read_text())
    if p['status'] != 'complete' or p['cache_sha256'] != cache_hash:
        raise ValueError('Probe protocol/cache mismatch')
    nets = {}
    for mode in ('vehicle', 'ground'):
        c = torch_load(folder/(mode+'.pth'))
        if c['mode'] != mode or c['cache_sha256'] != cache_hash:
            raise ValueError('Checkpoint/cache mismatch')
        net = ZProbe(c['feature_dim']).cuda().eval()
        net.load_state_dict(c['state'], strict=True)
        nets[mode] = net
    return nets


def predict(net, d, ground):
    import torch
    with torch.no_grad():
        value = net(*[torch.from_numpy(d[k]).cuda() for k in ('features', 'boxes', 'tokens', 'mask')],
                    use_ground=ground).cpu().numpy()
    if not np.isfinite(value).all():
        raise ValueError('Nonfinite correction')
    return value


def protocol(args, cache, **extra):
    return dict(status='running', cache_sha256=cache['cache_sha256'],
                sources={p.name: sha(p) for p in [Path(__file__), Path(__file__).with_name('probe_followup_data.py'),
                                                Path(__file__).with_name('ground_probe_model.py'),
                                                Path(__file__).with_name('ground_probe.py')]}, **extra)


def diagnose(args):
    import pickle
    from pcdet.ops.iou3d_nms import iou3d_nms_utils as ops
    from .oracle import match
    cache = complete(args.cache)
    nets = load_probes(args.probes, cache['cache_sha256'])
    evaluation = json.loads((args.evaluation/'protocol.json').read_text())
    if evaluation['status'] != 'complete' or evaluation['cache_sha256'] != cache['cache_sha256'] or evaluation.get('smoke'):
        raise ValueError('Requires matching complete evaluation')
    args.out.mkdir(parents=True, exist_ok=False)
    p = protocol(args, cache, purpose='candidate correction readback; GT used only for scoring',
                 probes_sha256={m: sha(args.probes/(m+'.pth')) for m in nets})
    dump(args.out/'protocol.json', p)
    cases, summaries = [], {}
    reference = {}
    for mode in nets:
        with (args.evaluation/(mode+'_predictions.pkl')).open('rb') as f:
            reference[mode] = {str(a['frame_id']): a for a in pickle.load(f)}
    with (args.cache/'config.pkl').open('rb') as f:
        cfg = pickle.load(f)
    pp = cfg.MODEL.POST_PROCESSING
    if not pp.get('WBF', True) or pp.OUTPUT_RAW_SCORE:
        raise ValueError('Diagnostic trace currently requires normal-score WBF')
    candidate_path = args.out/'candidate_corrections.csv'
    with candidate_path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = None
        for split in ('train', 'val'):
            for index, path in enumerate(sorted((args.cache/split).glob('*.npz'))):
                d = read(path); matched, _ = candidate_gt(d)
                use, bins = selected(d, matched)
                deltas = {m: predict(net, d, m == 'ground') for m, net in nets.items()}
                part = partition(path.stem) if split == 'train' else 'val'
                for pi in np.flatnonzero(use):
                    row = dict(partition=part, frame=path.stem, candidate=int(pi), gt_index=int(matched[pi]),
                               bin=int(bins[pi]), target=float(d['target'][pi]),
                               vehicle_delta=float(deltas['vehicle'][pi]), ground_delta=float(deltas['ground'][pi]),
                               original_error=float(abs(d['target'][pi])),
                               vehicle_error=float(abs(deltas['vehicle'][pi]-d['target'][pi])),
                               ground_error=float(abs(deltas['ground'][pi]-d['target'][pi])),
                               **support_stats(d['tokens'][pi], d['mask'][pi]))
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row)); writer.writeheader()
                    writer.writerow(row)
                    summaries.setdefault((part, int(bins[pi])), []).append(row)
                if split == 'val':
                    cases.extend(trace_cases(path.stem, d, deltas, reference, pp, ops, match))
                if (index+1) % 200 == 0:
                    print('diagnose', split, index+1, flush=True)
    result = []
    for (part, bin_id), rows in sorted(summaries.items()):
        weights = vehicle_weights_for_bin(rows)
        row = dict(partition=part, bin=bin_id, candidates=len(rows),
                   vehicles=len(set((r['frame'], r['gt_index']) for r in rows)))
        for key in ('target','vehicle_delta','ground_delta','original_error','vehicle_error','ground_error'):
            row[key+'_vehicle_mean'] = float(np.dot(weights, [r[key] for r in rows]))
        row['ground_minus_vehicle_mae'] = row['ground_error_vehicle_mean']-row['vehicle_error_vehicle_mean']
        result.append(row)
    csv_write(args.out/'correction_summary.csv', result)
    with (args.evaluation/'vehicle_vs_ground_paired.csv').open(encoding='utf-8-sig', newline='') as f:
        expected = [r for r in csv.DictReader(f) if r['mode']=='3d_0.7' and
                    r['population']=='all_car' and float(r['x_min'])==50]
    if len(expected)!=1:
        raise ValueError('Missing original far paired summary')
    for outcome, key in (('vehicle_only','left_only'),('ground_only','right_only')):
        observed = len(set((r['frame'],r['gt_index']) for r in cases if r['outcome']==outcome))
        if observed != int(expected[0][key]):
            raise ValueError('Replayed discordant GT counts differ from original evaluation')
    # Empty discordance is a valid result: still emit a JSON list.
    dump(args.out/'discordant_cases.json', cases)
    p.update(status='complete', discordant_gt=len(set((r['frame'],r['gt_index']) for r in cases)))
    dump(args.out/'protocol.json', p)


def vehicle_weights_for_bin(rows):
    counts = {}
    for r in rows:
        k = (r['frame'], r['gt_index']); counts[k] = counts.get(k, 0)+1
    return np.array([1./(len(counts)*counts[(r['frame'],r['gt_index'])]) for r in rows])


def trace_cases(fid, d, deltas, reference, pp, ops, match):
    import torch
    outputs, traces, hits, bevs = {}, {}, {}, {}
    score = d['logits'][:, 0] if d['normalized'] else 1/(1+np.exp(-np.clip(d['logits'][:, 0], -80, 80)))
    for mode in ('vehicle', 'ground'):
        a = reference[mode][fid]
        boxes = d['boxes'].copy(); boxes[:, 2] += deltas[mode]
        trace = wbf_members(boxes, score, ops.boxes_bev_iou_cpu, pp.get('IoU', .85),
                            pp.get('RL', False), pp.SCORE_THRESH)
        if len(trace) != len(a['boxes_lidar']):
            raise ValueError('WBF trace output count differs: '+fid)
        reconstructed = np.array([boxes[ids, :6].mean(0) for ids in trace]).reshape(-1, 6)
        if not np.allclose(reconstructed, a['boxes_lidar'][:, :6], atol=1e-5, rtol=0):
            raise ValueError('WBF membership replay differs: '+fid+' '+mode)
        outputs[mode], traces[mode] = a, trace
        n, ng = len(a['boxes_lidar']), len(d['gt'])
        iou = np.zeros((n, ng)); bev = iou.copy()
        if n and ng:
            x, y = torch.from_numpy(a['boxes_lidar'].astype(np.float32)).cuda(), torch.from_numpy(d['gt']).cuda()
            iou = ops.boxes_iou3d_gpu(x, y).cpu().numpy()
            bev = ops.boxes_iou_bev(x, y).cpu().numpy()
        hits[mode] = match(iou, a['score'], .7)
        bevs[mode] = match(bev, a['score'], .5)
    cases = []
    for gi in range(len(d['gt'])):
        if not 50 <= d['gt'][gi, 0] < 70.4 or not -40 <= d['gt'][gi, 1] < 40:
            continue
        hv, hg = hits['vehicle'][gi] >= 0, hits['ground'][gi] >= 0
        if hv == hg:
            continue
        for mode in ('vehicle', 'ground'):
            pi = int(hits[mode][gi]); kind = '3d_match'
            if pi < 0:
                pi = int(bevs[mode][gi]); kind = 'bev_0.5_proxy' if pi >= 0 else 'no_association'
            members = traces[mode][pi] if pi >= 0 else []
            cases.append(dict(frame=fid, gt_index=gi, outcome='vehicle_only' if hv else 'ground_only',
                              mode=mode, final_prediction=pi, association_kind=kind,
                              final_z_error=float(outputs[mode]['boxes_lidar'][pi,2]-d['gt'][gi,2]) if pi>=0 else None,
                              members=[dict(candidate=int(ci), delta=float(deltas[mode][ci]),
                                            other_delta=float(deltas['ground' if mode=='vehicle' else 'vehicle'][ci]),
                                            **support_stats(d['tokens'][ci],d['mask'][ci])) for ci in members]))
    return cases


def balanced(args):
    import torch
    from .ground_probe_model import ZProbe
    cache = complete(args.cache)
    args.out.mkdir(parents=True, exist_ok=False)
    p = protocol(args, cache, purpose='new vehicle-normalized distance-balanced training protocol',
                 seed=args.seed, epochs=args.epochs, cache_only=True, validation_used_for_selection=False,
                 objective='mean of 3 distance-bin GT-averaged SmoothL1; each GT averages its supported candidates',
                 selection='same balanced objective on train-side tune; epoch0 identity included',
                 settings=dict(batch_size=256, lr=.001, limit_m=.3),
                 caveat='base detector has seen fit/tune; changes weighting AND model selection, not a single-factor ablation')
    dump(args.out/'protocol.json', p)
    chunks = {'fit': [], 'tune': []}
    for path in sorted((args.cache/'train').glob('*.npz')):
        d = read(path); matched, _ = candidate_gt(d); use, bins = selected(d, matched)
        if use.any():
            chunks[partition(path.stem)].append(dict(
                **{k:d[k][use] for k in ('features','boxes','tokens','mask','target')},
                bins=bins[use], gt_indices=matched[use], frames=np.repeat(path.stem, use.sum())))
    packed, populations = {}, []
    for part, rows in chunks.items():
        if not rows:
            raise ValueError('No supported training positives: '+part)
        arrays = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
        weights = vehicle_weights(arrays['frames'], arrays['gt_indices'], arrays['bins'])
        for b in range(3):
            use = arrays['bins'] == b
            populations.append(dict(partition=part, bin=b, candidates=int(use.sum()),
                                    vehicles=len(set(zip(arrays['frames'][use], arrays['gt_indices'][use]))),
                                    total_weight=float(weights[use].sum())))
        packed[part] = {k:torch.from_numpy(v) for k,v in arrays.items() if k not in ('frames','gt_indices')}
        packed[part]['weight'] = torch.from_numpy(weights.astype(np.float32))
    csv_write(args.out/'population.csv', populations)
    logs = []
    for mode in ('vehicle','ground'):
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        net = ZProbe(packed['fit']['features'].shape[1]).cuda()
        optimizer = torch.optim.Adam(net.parameters(), lr=.001)
        rng = np.random.RandomState(args.seed)
        best = float('inf')
        for epoch in range(args.epochs+1):
            if epoch:
                net.train(); order = rng.permutation(len(packed['fit']['target']))
                for offset in range(0,len(order),256):
                    ids = order[offset:offset+256]
                    b = {k:v[ids].cuda() for k,v in packed['fit'].items()}
                    delta = net(b['features'],b['boxes'],b['tokens'],b['mask'],mode=='ground')
                    error = torch.nn.functional.smooth_l1_loss(delta,b['target'],reduction='none')
                    # Fixed global weights; no batch-local weight renormalization bias.
                    loss = (error*b['weight']).mean()*len(order)
                    optimizer.zero_grad(); loss.backward()
                    if not torch.isfinite(loss) or any(not torch.isfinite(v.grad).all() for v in net.parameters() if v.grad is not None):
                        raise ValueError('Nonfinite balanced update')
                    optimizer.step()
            net.eval(); totals = np.zeros(3); maes = np.zeros(3)
            with torch.no_grad():
                for offset in range(0,len(packed['tune']['target']),256):
                    b = {k:v[offset:offset+256].cuda() for k,v in packed['tune'].items()}
                    delta = net(b['features'],b['boxes'],b['tokens'],b['mask'],mode=='ground')
                    error = torch.nn.functional.smooth_l1_loss(delta,b['target'],reduction='none')
                    for bin_id in range(3):
                        use = b['bins']==bin_id
                        totals[bin_id] += (error[use]*b['weight'][use]).sum().item()
                        maes[bin_id] += ((delta[use]-b['target'][use]).abs()*b['weight'][use]).sum().item()*3
            score = float(totals.sum())
            if not np.isfinite(score):
                raise ValueError('Nonfinite tune objective')
            logs.append(dict(mode=mode,epoch=epoch,tune_loss=score,
                             tune_bin_losses=(totals*3).tolist(),tune_bin_mae=maes.tolist()))
            if score < best:
                best = score
                torch.save(dict(state={k:v.detach().cpu() for k,v in net.state_dict().items()},
                                feature_dim=packed['fit']['features'].shape[1],epoch=epoch,tune_loss=score,
                                mode=mode,cache_sha256=cache['cache_sha256'],training_protocol='balanced_v1'),
                           str(args.out/(mode+'.pth')))
            print(mode,epoch,score,flush=True)
    dump(args.out/'losses.json',logs)
    p['status']='complete'; dump(args.out/'protocol.json',p)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command')
    dg=sub.add_parser('diagnose'); dg.add_argument('--probes',type=Path,required=True)
    dg.add_argument('--evaluation',type=Path,required=True)
    tr=sub.add_parser('balanced'); tr.add_argument('--seed',type=int,default=666)
    tr.add_argument('--epochs',type=int,default=20)
    for p in (dg,tr):
        p.add_argument('--cache',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if not args.command: parser.error('Choose diagnose or balanced')
    if getattr(args,'epochs',1)<1: parser.error('epochs must be positive')
    {'diagnose':diagnose,'balanced':balanced}[args.command](args)


if __name__=='__main__':
    main()
