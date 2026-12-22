"""Read back the annotated contact pilot and measure raw projection residuals."""
import argparse
import csv
import hashlib
import json
import math
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .oracle import areas, match


WHEEL_SIGN = {'front_left': (1, 1), 'front_right': (1, -1),
              'rear_left': (-1, 1), 'rear_right': (-1, -1)}


def camera_matrix(path):
    fields = {}
    for line in path.read_text().splitlines():
        key, _, value = line.partition(':')
        fields[key] = np.fromstring(value, sep=' ')
    rect = np.eye(4)
    rect[:3, :3] = fields['R0_rect'].reshape(3, 3)
    velo = np.eye(4)
    velo[:3] = fields['Tr_velo_to_cam'].reshape(3, 4)
    return fields['P2'].reshape(3, 4) @ rect @ velo


def project(matrix, point):
    pixel = matrix @ np.r_[point, 1.]
    return pixel[:2] / pixel[2]


def wheel_offset(box, wheel):
    # Audit template. Ratios are fixed before inspecting any pilot errors.
    sx, sy = WHEEL_SIGN[wheel]
    x, y = sx * .7 * box[3] / 2, sy * .9 * box[4] / 2
    c, s = np.cos(box[6]), np.sin(box[6])
    return np.array([c*x-s*y, s*x+c*y, -box[5]/2])


def lateral_center(matrix, center, offset, u):
    point = center + offset
    equation = matrix[0] - u * matrix[2]
    if abs(equation[1]) < 1e-8:
        raise ValueError('Cannot solve for lateral coordinate')
    y = -(equation[0]*point[0]+equation[2]*point[2]+equation[3]) / equation[1]
    return y - offset[1]


def ray(matrix, uv):
    linear = matrix[:, :3]
    origin = -np.linalg.solve(linear, matrix[:, 3])
    direction = np.linalg.solve(linear, np.r_[uv, 1.])
    return origin, direction / np.linalg.norm(direction)


def intersection(matrix, uv, plane):
    origin, direction = ray(matrix, uv)
    slope = np.dot(plane[:3], direction)
    if abs(slope) / np.linalg.norm(plane[:3]) < math.sin(math.radians(1)):
        return None
    t = -(np.dot(plane[:3], origin) + plane[3]) / slope
    return origin + t * direction if t > 0 else None


def fit_ground(path, mask_path, box):
    raw = np.fromfile(str(path), dtype=np.float32).reshape(-1, 4)
    with np.load(str(mask_path), allow_pickle=False) as cached:
        mask = cached['ground_mask']
        if mask.dtype != np.bool_ or mask.shape != (len(raw),):
            raise ValueError('Ground cache does not align with raw LiDAR')
        if not np.array_equal(np.flatnonzero(mask), np.sort(cached['ground_idx'])):
            raise ValueError('Ground mask and indices disagree')
    ground = raw[mask, :3].astype(float)
    xy = ground[:, :2] - box[:2]
    c, s = np.cos(box[6]), np.sin(box[6])
    along, across = xy[:, 0]*c+xy[:, 1]*s, -xy[:, 0]*s+xy[:, 1]*c
    extent = box[3:5]/2
    dist = np.abs(np.column_stack((along, across))) - extent
    inside = (dist.max(1) <= 4.) & (dist.max(1) > .2)
    points = ground[inside]
    a = np.column_stack((xy[inside], np.ones(len(points))))
    info = dict(ground_candidates=len(points), ground_inliers=0, ground_quadrants=0,
                ground_fit_mae_m=None, ground_status='insufficient_points')
    if len(points) < 6:
        return None, info
    weights = np.ones(len(points))
    for _ in range(6):
        w = np.sqrt(weights)
        fit, _, rank, _ = np.linalg.lstsq(a*w[:, None], points[:, 2]*w, rcond=None)
        if rank != 3:
            info['ground_status'] = 'degenerate_support'
            return None, info
        error = np.abs(a @ fit - points[:, 2])
        weights = np.minimum(1., .05/np.maximum(error, 1e-8))
    inlier = error <= .10
    quadrants = (along[inside][inlier] >= 0).astype(int) + 2*(across[inside][inlier] >= 0)
    info.update(ground_inliers=int(inlier.sum()), ground_quadrants=len(np.unique(quadrants)))
    if inlier.sum() < 6 or info['ground_quadrants'] < 3:
        info['ground_status'] = 'insufficient_spatial_support'
        return None, info
    fit, _, rank, _ = np.linalg.lstsq(a[inlier], points[inlier, 2], rcond=None)
    if rank != 3 or np.linalg.cond(a[inlier]) > 50 or np.linalg.norm(fit[:2]) > np.tan(np.deg2rad(20)):
        info['ground_status'] = 'unstable_plane'
        return None, info
    info.update(ground_fit_mae_m=float(np.mean(abs(a[inlier] @ fit - points[inlier, 2]))),
                ground_status='valid')
    return np.r_[fit[:2], -1., fit[2]-np.dot(fit[:2], box[:2])], info


def score_association(prediction, gt):
    boxes = np.asarray(prediction['boxes_lidar'], dtype=float)
    overlap = areas(boxes, gt)
    area_sum = np.prod(boxes[:, 3:5], 1)[:, None] + np.prod(gt[:, 3:5], 1)[None, :]
    bev = overlap/np.maximum(area_sum-overlap, 1e-12)
    indices = match(bev, prediction['score'], .5)
    return {int(pi): (int(gi), float(bev[pi, gi])) for gi, pi in enumerate(indices) if pi >= 0}, bev


def write_csv(path, records):
    if records:
        fields = list(dict.fromkeys(key for row in records for key in row))
        with path.open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)


def draw_sheet(path, tiles):
    canvas = Image.new('RGB', (960, math.ceil(len(tiles)/4)*145), '#171b22')
    draw = ImageDraw.Draw(canvas)
    for i, (frame, image, box, clicks, template) in enumerate(tiles):
        x0, y0 = max(0, int(box[0])-12), max(0, int(box[1])-10)
        x1, y1 = min(image.width, math.ceil(box[2])+12), min(image.height, math.ceil(box[3])+10)
        scale = min(224/(x1-x0), 114/(y1-y0))
        w, h = int((x1-x0)*scale), int((y1-y0)*scale)
        crop = image.crop((x0, y0, x1, y1)).resize((w, h), Image.NEAREST)
        left, top = (i % 4)*240+8, (i // 4)*145+18
        canvas.paste(crop, (left, top))
        draw.text((left, top-14), frame, fill='white')
        for points, color in [(clicks, '#38ffdc'), (template, '#ffae34')]:
            for u, v in points:
                x, y = left+(u-x0)*w/(x1-x0), top+(v-y0)*h/(y1-y0)
                if left+4 <= x < left+w-4 and top+4 <= y < top+h-4:
                    draw.line((x-4,y,x+4,y), fill=color, width=2)
                    draw.line((x,y-4,x,y+4), fill=color, width=2)
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--gt-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--association', choices=('score', 'target'), default='score')
    args = parser.parse_args()
    source = args.annotations.read_bytes()
    session = json.loads(source)
    pred = Path(session['prediction_path']).read_bytes()
    if hashlib.sha256(pred).hexdigest() != session['prediction_sha256']:
        raise ValueError('Prediction source changed after annotation')
    annos = {str(a['frame_id']): a for a in pickle.loads(pred)}
    rows, point_rows, tiles = [], [], []
    max_roundtrip = 0.
    if args.association == 'target' and len({s['frame'] for s in session['samples']}) != len(session['samples']):
        raise ValueError('Target association requires one preselected prediction per frame')
    for item in session['samples']:
        frame, pi = item['frame'], item['prediction_index']
        box = np.array(item['box_lidar'])
        if not np.array_equal(box, annos[frame]['boxes_lidar'][pi]):
            raise ValueError('Box identity mismatch: '+frame)
        with np.load(str(args.gt_dir/(frame+'.npz')), allow_pickle=False) as d:
            gt = d['gt'].astype(float)
        score_matches, bev = score_association(annos[frame], gt)
        association = score_matches.get(pi)
        best = int(np.argmax(bev[pi])) if len(gt) else None
        if args.association == 'target' and best is not None and bev[pi, best] >= .5:
            association = (best, float(bev[pi, best]))
        # Evaluation scope is fixed by GT X/Y as in v15; GT never enters the correction.
        target = gt[association[0]] if association is not None else None
        eligible = target is not None and 50 <= target[0] < 70.4 and abs(target[1]) < 40
        a = item['annotation'] or dict(status='unfinished', points=[])
        if bool(a['points']) != (a['status'] == 'visible'):
            raise ValueError('Inconsistent annotation status: '+frame)
        matrix = camera_matrix(args.training/'calib'/(frame+'.txt'))
        with Image.open(args.training/'image_2'/(frame+'.png')) as image:
            image = image.convert('RGB')
        known = [p for p in a['points'] if p['wheel'] in WHEEL_SIGN]
        row = dict(frame=frame, prediction_index=pi, status=a['status'], points=len(a['points']),
                   identified_points=len(known), pred_x=float(box[0]),
                   gt_index=association[0] if association else None,
                   gt_x=float(target[0]) if target is not None else None,
                   best_car_bev_iou=float(bev[pi, best]) if best is not None else None,
                   score_match=pi in score_matches,
                   bev_iou=association[1] if association else None, far_gt=bool(eligible))
        if known:
            plane, info = fit_ground(args.training/'velodyne'/(frame+'.bin'),
                                     args.training/'ground_patchworkpp'/(frame+'.npz'), box)
            row.update(info)
        else:
            plane = None
        ys, xys, projected = [], [], []
        for p in a['points']:
            u, v = p['u'], p['v']
            if not (0 <= u < image.width and 0 <= v < image.height):
                raise ValueError('Point outside original image: '+frame)
            if p['wheel'] not in WHEEL_SIGN:
                continue
            offset = wheel_offset(box, p['wheel'])
            uv = np.array([u, v])
            ray_o, ray_d = ray(matrix, uv)
            max_roundtrip = max(max_roundtrip, float(np.max(abs(project(matrix, ray_o+60*ray_d)-uv))))
            template_uv = project(matrix, box[:3]+offset)
            projected.append(template_uv)
            y = lateral_center(matrix, box[:3], offset, u)
            ys.append(y)
            pr = dict(frame=frame, prediction_index=pi, wheel=p['wheel'], u=u, v=v,
                      template_u_error_px=float(template_uv[0]-u), template_v_error_px=float(template_uv[1]-v),
                      y_change_m=float(y-box[1]))
            if target is not None:
                gt_uv = project(matrix, target[:3]+wheel_offset(target,p['wheel']))
                pr.update(gt_template_u_error_px=float(gt_uv[0]-u), gt_template_v_error_px=float(gt_uv[1]-v))
            hit = intersection(matrix, uv, plane) if plane is not None else None
            if hit is not None:
                xys.append((hit-offset)[:2])
                plus_pixel = intersection(matrix, uv+np.array([0., 1.]), plane)
                plus_ground = plane.copy(); plus_ground[3] += .01
                higher = intersection(matrix, uv, plus_ground)
                pr.update(plane_x_change_m=float(hit[0]-offset[0]-box[0]),
                          plane_y_change_m=float(hit[1]-offset[1]-box[1]),
                          x_sensitivity_plus_1px_m=float(plus_pixel[0]-hit[0]) if plus_pixel is not None else None,
                          x_sensitivity_plus_1cm_m=float(higher[0]-hit[0]) if higher is not None else None)
            point_rows.append(pr)
        row.update(direction_available=bool(ys), intersection_available=bool(xys))
        if ys:
            row['direction_y_m'] = float(np.median(ys))
        if xys:
            row['intersection_x_m'], row['intersection_y_m'] = map(float, np.median(xys, axis=0))
        if eligible:
            row.update(base_x_error_m=float(abs(box[0]-target[0])), base_y_error_m=float(abs(box[1]-target[1])))
            if ys:
                row['direction_y_error_m'] = float(abs(row['direction_y_m']-target[1]))
            if xys:
                row['intersection_x_error_m'] = float(abs(row['intersection_x_m']-target[0]))
                row['intersection_y_error_m'] = float(abs(row['intersection_y_m']-target[1]))
        rows.append(row)
        tiles.append((frame, image, item['bbox'], [(p['u'],p['v']) for p in a['points']], projected))
    if max_roundtrip > 1e-6:
        raise ValueError('Pixel-to-ray reprojection check failed')
    summaries = {}
    for name, axis in [('direction','y'),('intersection','x'),('intersection','y')]:
        key = name+'_'+axis+'_error_m'
        selected = [row for row in rows if key in row]
        if selected:
            a = np.array([[r['base_'+axis+'_error_m'],r[key]] for r in selected])
            summaries[name+'_'+axis] = dict(vehicles=len(a), base_mae_m=float(a[:,0].mean()),
                                           corrected_mae_m=float(a[:,1].mean()), improved=int(np.sum(a[:,1]<a[:,0])))
    args.out.mkdir(parents=True, exist_ok=False)
    summary = dict(status='complete', annotation_sha256=hashlib.sha256(source).hexdigest(),
                   sample_vehicles=len(rows), statuses=dict(Counter(r['status'] for r in rows)),
                   annotated_points=sum(r['points'] for r in rows), identified_points=len(point_rows),
                   identified_vehicles=sum(r['direction_available'] for r in rows),
                   intersection_vehicles=sum(r['intersection_available'] for r in rows),
                   matched_far_gt=sum(r['far_gt'] for r in rows), fixed_pair_errors=summaries,
                   projection_roundtrip_max_px=max_roundtrip,
                   association=({'score': 'original score-greedy BEV IoU >= 0.5',
                                 'target': 'preselected single prediction per frame, highest BEV IoU >= 0.5'}[args.association]
                                + '; report original LiDAR GT X [50,70.4)'),
                   wheel_template=dict(length_fraction=.7,width_fraction=.9),
                   plane='raw Patchwork++ ring 4m, min 6 inliers and 3 quadrants; raw intersections without clipping',
                   scope='manual contact pilot; conditional geometry, not detector AP or calibrated fusion')
    (args.out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    write_csv(args.out/'vehicles.csv', rows)
    write_csv(args.out/'points.csv', point_rows)
    draw_sheet(args.out/'contact_review.png', tiles)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
