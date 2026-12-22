"""KITTI-mini G2-1 vs G2-2. Run from the VirConv root."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .checkpoint import DEFAULT, load_checked, SHA256
from .diagnostics import write_csv
from .evaluate import check_split, save_summary, VAL_COUNT
from .g2_generator import GROUPS, Completion, fit_generator, UPDATES, PAIR_BATCH
from .g2_head import configure_detector
from .g2_pairs import build_pairs, bank_report
from .mini_train import make_train, train_epoch, seed_all, SEED, BATCH, EPOCHS, TRAIN_HASH, VAL_HASH
from .run_mini import evaluate


def atomic_save(path, data):
    tmp = path.with_suffix('.tmp')
    torch.save(data, tmp)
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def match(ref, current, keys):
    for k in keys:
        if ref[k] != current[k]:
            raise ValueError(f'G2 paired control mismatch: {k}')


def prepare_bank(args, train):
    path = args.out/'pairs.npz'
    summary = args.out/'pairs.json'
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            bank = dict(data)
    else:
        entries = train.data_augmentor.data_augmentor_queue[0].db_infos['Car']
        bank = build_pairs(args.data_root, train.sample_id_list, entries, args.smoke)
        tmp = args.out/'pairs.tmp.npz'
        np.savez(tmp, **bank)
        tmp.replace(path)
    report = dict(bank_report(bank), smoke=args.smoke, train_hash=TRAIN_HASH)
    if summary.exists() and read(summary) != report:
        raise ValueError('Incompatible paired samples, choose a new output directory')
    save_summary(summary, report)
    print('Shared train-only bank:', report, flush=True)
    return bank, report


def generators(args, bank, report):
    stats = {}
    for g in GROUPS:
        folder = args.out/g
        folder.mkdir(parents=True, exist_ok=True)
        path = folder/'generator.pth'
        if args.eval_only:
            data = read(folder/'generator.json')
        else:
            if path.exists():
                data = torch.load(path, map_location='cpu', weights_only=True)['stats']
            else:
                net, data = fit_generator(g, bank, torch.device('cuda'), args.smoke)
                data.update(group=g, bank_hash=report['sha256'])
                atomic_save(path, dict(stats=data, weights=net.state_dict()))
            save_summary(folder/'generator.json', data)
        match(data, dict(group=g, bank_hash=report['sha256'], batch=PAIR_BATCH,
                         updates=3 if args.smoke else UPDATES), ['group','bank_hash','batch','updates'])
        stats[g] = data
        print(g, 'completion:', data, flush=True)
    match(stats['G2-1'], stats['G2-2'], ['parameters','updates','batch','init_hash','order_hash','bank_hash'])
    return stats


def make_model(args, ds, group):
    from .model import CarVoxelRCNN, read_config

    generator = Completion(group)
    saved = torch.load(args.out/group/'generator.pth', map_location='cpu', weights_only=True)
    generator.load_state_dict(saved['weights'], strict=True)
    # Isolate detector RNG from the two generator training paths and resume paths.
    seed_all(SEED)
    model = CarVoxelRCNN(read_config().MODEL, 1, ds)
    audit = load_checked(model, DEFAULT)
    print(group, 'Strict load OK', audit, flush=True)
    model.cuda()
    optim = configure_detector(model, generator)
    h = hashlib.sha256()
    for p in model.roi_head.parameters():
        if p.requires_grad:
            h.update(p.detach().cpu().numpy().tobytes())
    return model, optim, h.hexdigest()


def run_epoch(args, folder, run, model, train, optim, init_hash):
    path = folder/'roi.pth'
    if args.eval_only:
        return read(folder/'train.json')
    if path.exists():
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['run'] != run or init_hash != saved['stats']['init_hash']:
            raise ValueError('Mismatched G2 checkpoint: ' + str(path))
        model.roi_head.load_state_dict(saved['roi'], strict=True)
        optim.load_state_dict(saved['optim'])
        stats = saved['stats']
        print('Restored', path, flush=True)
    else:
        if (folder/'predictions.pkl').exists():
            raise RuntimeError('Existing predictions without checkpoint, use --eval-only')
        branch = model.roi_head.surface
        branch.reset_stream(SEED+run['epoch'])
        stats = train_epoch(model, train, optim, run['epoch'], args.smoke)
        if not stats['means']['supported']:
            raise RuntimeError('No supported positive training RoI')
        stats.update(init_hash=init_hash, points_hash=branch.batches.hexdigest(),
                     condition_hash=branch.inputs.hexdigest())
        atomic_save(path, dict(run=run, roi=model.roi_head.state_dict(),
                               optim=optim.state_dict(), stats=stats))
    save_summary(folder/'train.json', stats)
    return stats


def experiment(args, ds, train, report, gen_stats):
    rows, refs, controls = [], {}, {}
    for group in GROUPS:
        model = optim = init_hash = None
        if not args.eval_only:
            model, optim, init_hash = make_model(args, ds, group)
        for ep in range(1, (1 if args.smoke else EPOCHS)+1):
            folder = args.out/group/f'epoch_{ep:02d}'
            folder.mkdir(parents=True, exist_ok=True)
            run = dict(group=group, epoch=ep, seed=SEED, batch=BATCH, train_hash=TRAIN_HASH,
                       val_hash=VAL_HASH, frames=16 if args.smoke else VAL_COUNT,
                       pretrained=SHA256, bank_hash=report['sha256'])
            stats = run_epoch(args, folder, run, model, train, optim, init_hash)
            keys = ['steps','total_steps','batch_size','samples','order_hash','init_hash','points_hash']
            match(controls.setdefault(ep, stats), stats, keys)
            exact = stats['condition_hash'] == controls[ep]['condition_hash']
            if not exact:
                print('WARNING: same input scans but different RoI/condition bytes, inspect before attribution', flush=True)
            print(group, 'epoch', ep, stats, flush=True)
            if model is not None:
                model.roi_head.surface.reset_stream(SEED+100)
            reference = {} if group=='G2-1' else {'G2-1': refs[ep]}
            info, current = evaluate(folder, ds, model, run, reference, args.smoke)
            if group == 'G2-1':
                refs[ep] = current
            ap = info['car_3d_iou_070']
            delta = info['paired'].get('G2-1', {})
            cars = current[0]
            row = dict(group=group, epoch=ep, steps=stats['total_steps'], batch=stats['batch_size'],
                       condition_match=exact, chamfer_m=gen_stats[group]['chamfer_m'],
                       hidden_m=gen_stats[group]['hidden_to_generated_m'],
                       R40_easy=ap['R40']['easy'] if ap else '',
                       R40_moderate=ap['R40']['moderate'] if ap else '',
                       R40_hard=ap['R40']['hard'] if ap else '',
                       diagnostic_fp=info['diagnostic_fp'])
            for key in ('rescued','lost','up70','down70','new_fp','removed_fp'):
                row[key+'_vs_G2-1'] = delta.get(key, '')
            for key in ('hits','roi_coverage_07','refined_coverage_07','scored_coverage_07','localization','nms'):
                row[key] = info['diagnostic'][key]
            for label, select in [('far', lambda x:x['distance']=='50-70.4'),
                                  ('sparse', lambda x:x['support']=='6-15'),
                                  ('far_sparse', lambda x:x['support']=='6-15' and x['distance']=='50-70.4')]:
                sub = [r for r in cars if select(r)]
                row[label+'_gt'] = len(sub)
                row[label+'_refined70'] = sum(r['refined_iou']>=.7 for r in sub)
                row[label+'_hits'] = sum(r['hit'] for r in sub)
            rows.append(row)
            write_csv(args.out/'comparison.csv', rows)
        del model, optim
        torch.cuda.empty_cache()
    print('Finished', len(rows), 'evaluations:', args.out/'comparison.csv', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--mini', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--eval-only', action='store_true')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('Use the VirConv CUDA environment for detector and KITTI IoU')
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from .model import read_config
    args.out.mkdir(parents=True, exist_ok=True)
    ds = KittiDataset(read_config().DATA_CONFIG, ['Car'], training=False, root_path=args.data_root)
    if check_split(ds.sample_id_list, ds.kitti_infos) != VAL_HASH:
        raise ValueError('Unexpected KITTI val split')
    if args.eval_only:
        train = bank = None
        report = read(args.out/'pairs.json')
    else:
        if (args.mini/'ImageSets/val.txt').read_text().splitlines() != ds.sample_id_list:
            raise ValueError('Mismatched val IDs')
        train = make_train(read_config().DATA_CONFIG, args.data_root, args.mini.resolve(), ds.sample_id_list)
        bank, report = prepare_bank(args, train)
    stats = generators(args, bank, report)
    experiment(args, ds, train, report, stats)


if __name__ == '__main__':
    main()
