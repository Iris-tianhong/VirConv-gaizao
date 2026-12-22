"""One frozen PENet pass per frame, plus explicit independent-GT/holdout export."""

import argparse
import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[3]
PENET = ROOT / "tools" / "PENet"
SHAPE = (352, 1216)


def validate_checkpoint_keys(missing, unexpected, learned):
    """Allow only known C2_train extras omitted by original accelerated C2 inference."""
    training_extras = {module + "." + suffix
                       for module in ("dimhalf_s2", "att_12")
                       for suffix in ("0.weight", "1.weight", "1.bias", "1.running_mean",
                                      "1.running_var", "1.num_batches_tracked")}
    # Accelerated inference constructs these fixed CSPN transform parameters.
    generated = {"encoder3", "encoder5", "encoder7"}
    bad_missing = set(missing) - generated
    bad_unexpected = set(unexpected) - training_extras
    if bad_missing or bad_unexpected:
        raise ValueError("checkpoint mismatch: missing learned={}, missing state={}, unexpected={}".format(
            sorted(set(missing).intersection(learned) - generated),
            sorted(bad_missing), sorted(bad_unexpected)))
    return {"model": "PENet_C2", "generated_missing_keys": sorted(set(missing)),
            "ignored_training_keys": sorted(set(unexpected)),
            "reason": "Original PENet_C2 accelerated inference omits C2_train dimhalf_s2/att_12"}


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(path.parent),
                                     delete=False, suffix=".tmp") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        temp = handle.name
    os.replace(temp, str(path))


def save_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="wb", dir=str(path.parent),
                                     delete=False, suffix=".tmp") as handle:
        np.savez_compressed(handle, **arrays)
        temp = handle.name
    os.replace(temp, str(path))


def digest(path):
    value = hashlib.sha256()
    with open(str(path), "rb") as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b""):
            value.update(chunk)
    return value.hexdigest()


def frame_seed(seed, frame):
    return int(hashlib.sha256((str(seed)+":"+frame).encode()).hexdigest()[:8], 16)


def input_hashes(args, frame, manifest):
    paths = [args.detpath / folder / (frame+suffix) for folder, suffix in
             (("image_2", ".png"), ("velodyne", ".bin"), ("calib", ".txt"), ("label_2", ".txt"))]
    if args.mode == "independent":
        paths.extend([Path(manifest[frame]["gt_path"]), args.detpath / args.mm_path / (frame+".npy")])
    if args.foreground_dir:
        paths.append(args.foreground_dir / (frame+".npy"))
    return {str(path): digest(path) for path in paths}


def load_sampling():
    """Execute only the two original pure NumPy methods, without detector imports."""
    path = ROOT / "pcdet" / "datasets" / "dataset.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == "DatasetTemplate")
    cls.bases, cls.decorator_list = [], []
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef)
                and node.name in ("partition", "input_point_discard")]
    # Parse a fresh module for Python 3.6 through modern Python AST compatibility.
    module = ast.parse("")
    module.body = [cls]
    namespace = {"np": np}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace["DatasetTemplate"]()


def select_detector(points, calib, image_shape, seed, discard_rate, limits):
    if not len(points):
        return np.zeros(0, dtype=bool)
    uv, depth = calib.lidar_to_img(points[:, :3])
    fov = ((depth >= 0) & (uv[:, 0] >= 0) & (uv[:, 0] < image_shape[1]) &
           (uv[:, 1] >= 0) & (uv[:, 1] < image_shape[0]))
    ids = np.flatnonzero(fov)
    # Original sampler partitions by LiDAR x, not Euclidean range.
    tagged = np.column_stack([points[ids, :3], ids])
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        kept = load_sampling().input_point_discard(tagged, bin_num=10, rate=discard_rate)
    finally:
        np.random.set_state(state)
    ids = kept[:, -1].astype(np.int64)
    xyz = points[ids, :3]
    lower, upper = np.asarray(limits[:3]), np.asarray(limits[3:])
    inside = ((xyz >= lower) & (xyz < upper)).all(axis=1)
    result = np.zeros(len(points), dtype=bool)
    result[ids[inside]] = True
    return result


def read_gt(path):
    from PIL import Image
    path = Path(path)
    if path.suffix == ".npy":
        depth = np.load(str(path), allow_pickle=False)
    elif path.suffix == ".png":
        with Image.open(str(path)) as image:
            raw = np.asarray(image)
        if raw.ndim != 2 or raw.dtype == np.uint8:
            raise ValueError("GT PNG must be single-channel KITTI uint16 camera-z /256")
        depth = raw.astype(np.float32) / 256.
    else:
        raise ValueError("GT must be a camera-z metres .npy or KITTI uint16 .png")
    if depth.ndim != 2 or depth.shape[0] < SHAPE[0] or depth.shape[1] < SHAPE[1]:
        raise ValueError("GT must align to original image coordinates or top-left 352x1216 crop")
    return np.asarray(depth[:SHAPE[0], :SHAPE[1]], dtype=np.float32)


def read_manifest(path, frames):
    path = Path(path).resolve()
    with open(str(path), encoding="utf-8-sig", newline="") as handle:
        entries = list(csv.DictReader(handle))
    result = {}
    for entry in entries:
        frame = entry["frame_id"]
        if frame in result:
            raise ValueError("duplicate GT manifest frame: "+frame)
        candidate = Path(entry["gt_path"])
        if not candidate.is_absolute():
            candidate = path.parent / candidate
        result[frame] = {"gt_path": str(candidate.resolve()),
                         "sequence": entry.get("sequence", "")}
    for frame in frames:
        if frame not in result or not Path(result[frame]["gt_path"]).is_file():
            raise ValueError("missing GT manifest/file for "+frame)
    return result


def object_regions(label_path, u, v):
    """GT 2D box ROIs, deliberately not claimed as semantic foreground masks."""
    names = np.full(len(u), "Background", dtype="U12")
    ids = np.full(len(u), -1, dtype=np.int32)
    boxes = []
    for number, line in enumerate(Path(label_path).read_text().splitlines()):
        fields = line.split()
        if fields and fields[0] in ("Car", "Pedestrian", "Cyclist"):
            box = np.asarray(fields[4:8], dtype=float)
            boxes.append((float((box[2]-box[0])*(box[3]-box[1])), number, fields[0], box))
    # Smaller overlapping box wins; overlap rule depends on labels, never errors.
    for _, number, name, box in sorted(boxes, reverse=True):
        inside = (u >= box[0]) & (u <= box[2]) & (v >= box[1]) & (v <= box[3])
        names[inside], ids[inside] = name, number
    return names, ids


def build_rows(frame, maps, gt, support, points, detector, calib, label_path, foreground=None):
    pred = maps["d_pred"]
    gt_valid = np.isfinite(gt) & (gt > 0)
    usable = gt_valid & np.isfinite(pred) & (pred > 0) & ~(support > 0)
    # All-pixel evaluation needs only labelled rows; source rows also retain invalid GT.
    v, u = np.nonzero(usable)
    rect = calib.img_to_rect(u, v, pred[v, u])
    pixel_xyz = calib.rect_to_lidar(rect)
    source_uv, source_depth = calib.lidar_to_img(points[:, :3])
    finite = np.isfinite(source_uv).all(axis=1)
    safe_uv = np.where(finite[:, None], source_uv, -100.)
    rounded = np.rint(safe_uv).astype(np.int64)
    su, sv = rounded[:, 0], rounded[:, 1]
    mapped = (finite & (source_depth > 0) & (su >= 0) & (su < SHAPE[1]) &
              (sv >= 0) & (sv < SHAPE[0]))
    cu, cv = np.clip(su, 0, SHAPE[1]-1), np.clip(sv, 0, SHAPE[0]-1)
    mapped &= np.isclose(source_depth, pred[cv, cu], atol=0.1, rtol=0.005)
    if len(points) and np.mean(mapped) < 0.99:
        raise ValueError(frame+": >1% source VP fail alignment with this PENet prediction; "
                         "check checkpoint, original frame mapping and crop")
    nu, ns = len(u), len(points)
    all_u, all_v = np.r_[u, su], np.r_[v, sv]
    sample_u, sample_v = np.r_[u, cu], np.r_[v, cv]
    xy = np.vstack([pixel_xyz, points[:, :3]])
    z = np.r_[pred[v, u], source_depth].astype(np.float32)
    valid = np.r_[np.ones(nu, dtype=bool), mapped & gt_valid[cv, cu] & ~(support[cv, cu] > 0)]
    dgt = gt[sample_v, sample_u].astype(np.float32)
    dgt[~valid] = np.nan
    if not np.any(support > 0):
        raise ValueError(frame+": PENet has no LiDAR support")
    nearest = distance_transform_edt(~(support > 0)).astype(np.float32)
    obj, objid = object_regions(label_path, all_u, all_v)
    result = {
        "frame_id": np.full(nu+ns, frame, dtype="U6"),
        "point_id": np.r_[v*SHAPE[1]+u, np.arange(ns)].astype(np.int32),
        "population": np.r_[np.zeros(nu, dtype=np.uint8), np.ones(ns, dtype=np.uint8)],
        "u": all_u.astype(np.int16), "v": all_v.astype(np.int16),
        "d_pred": z, "d_gt": dgt, "signed_error": z-dgt, "abs_error": np.abs(z-dgt),
        "x_pred": xy[:, 0].astype(np.float32), "y_pred": xy[:, 1].astype(np.float32),
        "z_pred": xy[:, 2].astype(np.float32), "distance": np.linalg.norm(xy, axis=1).astype(np.float32),
        "object_class": obj, "object_id": objid,
        "is_detector_vp": np.r_[np.zeros(nu, dtype=bool), detector],
        "valid_gt": valid, "source_pixel_aligned": np.r_[np.ones(nu, dtype=bool), mapped],
        "is_input_observed": support[sample_v, sample_u] > 0,
        "nearest_lidar_pixel_dist": nearest[sample_v, sample_u],
    }
    for key in ("d_rgb", "d_depth", "rgb_fusion_weight", "depth_fusion_weight", "fusion_entropy"):
        result[key] = maps[key][sample_v, sample_u].astype(np.float32)
    result["branch_disagreement"] = np.abs(result["d_rgb"]-result["d_depth"])
    result["is_foreground"] = (np.zeros(nu+ns, dtype=bool) if foreground is None
                                else foreground[sample_v, sample_u] > 0)
    return result, {"all_predicted_pixels": int(np.count_nonzero(np.isfinite(pred) & (pred > 0))),
                    "gt_pixels_raw": int(np.count_nonzero(gt_valid)),
                    "gt_pixels_input_excluded": int(np.count_nonzero(gt_valid & (support > 0))),
                    "all_evaluable_pixels": nu, "source_vp": ns,
                    "source_unaligned": int(np.count_nonzero(~mapped)),
                    "detector_vp": int(detector.sum()),
                    "detector_vp_with_gt": int(np.count_nonzero(valid[nu:] & detector))}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--detpath", type=Path, required=True)
    p.add_argument("--frame-list", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--mode", choices=("independent", "masked"), default="independent")
    p.add_argument("--gt-manifest", type=Path)
    p.add_argument("--gt-provenance", help="Describe GT source, alignment, and independence from model inputs")
    p.add_argument("--foreground-dir", type=Path, help="Optional original-coordinate binary foreground masks frame.npy")
    p.add_argument("--mm-path", default="velodyne_depth")
    p.add_argument("--discard-rate", type=float, default=0.8)
    p.add_argument("--point-cloud-range", nargs=6, type=float, default=[0, -40, -3, 70.4, 40, 1])
    p.add_argument("--holdout-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=1024)
    p.add_argument("--max-frames", type=int, default=0)
    return p


def run(args):
    if args.max_frames < 0 or not 0 <= args.discard_rate < 1 or not 0 < args.holdout_fraction < 1:
        raise ValueError("invalid frame limit, discard rate or holdout fraction")
    if np.any(np.asarray(args.point_cloud_range[3:]) <= args.point_cloud_range[:3]):
        raise ValueError("point cloud upper bounds must exceed lower bounds")
    args.detpath = args.detpath.resolve()
    args.output_dir = args.output_dir.resolve()
    if args.foreground_dir:
        args.foreground_dir = args.foreground_dir.resolve()
    # Keep original PENet cwd semantics (hardcoded calibration path) and loader.
    sys.path.insert(0, str(PENET))
    from export_dense_depth_v5 import read_frame_list, validate_inputs, build_model_args
    all_frames = read_frame_list(args.frame_list)
    frames = all_frames[:args.max_frames] if args.max_frames else all_frames
    validate_inputs(args.detpath, frames)
    for frame in frames:
        if not (args.detpath / "label_2" / (frame+".txt")).is_file():
            raise ValueError("label_2 is required for object-ROI evaluation")
        if args.mode == "independent" and not (args.detpath / args.mm_path / (frame+".npy")).is_file():
            raise ValueError("missing original source VP file for "+frame)
    manifest = {}
    if args.mode == "independent":
        if args.gt_manifest is None or not args.gt_provenance:
            raise ValueError("independent mode requires --gt-manifest and --gt-provenance; "
                             "do not use PENet input LiDAR as GT")
        manifest = read_manifest(args.gt_manifest, frames)
    args.checkpoint = args.checkpoint.resolve()
    if not args.checkpoint.is_file():
        raise ValueError("missing checkpoint")
    config = {"schema_version": 1, "mode": args.mode,
              "detpath": str(args.detpath), "checkpoint": str(args.checkpoint),
              "checkpoint_sha256": digest(args.checkpoint), "frame_ids": frames,
              "requested_frames": len(all_frames), "smoke_only": len(frames) != len(all_frames),
              "seed": args.seed, "discard_rate": args.discard_rate,
              "point_cloud_range": args.point_cloud_range, "mm_path": args.mm_path,
              "holdout_fraction": args.holdout_fraction, "gt_provenance": args.gt_provenance,
              "gt_manifest": manifest, "foreground_dir": str(args.foreground_dir.resolve()) if args.foreground_dir else None,
              "crop": "original image top-left [0:352,0:1216]; NOT bottom/center crop",
              "sampling_source_sha256": digest(ROOT / "pcdet" / "datasets" / "dataset.py"),
              "model_source_sha256": digest(PENET / "model.py"),
              "exporter_source_sha256": digest(Path(__file__)),
              "loader_source_sha256": digest(PENET / "dataloaders" / "my_loader.py"),
              "confidence_definition": "No calibrated PENet reliability output; fusion entropy proxy only",
              "population_definition": "source beta=1; detector=FOV, original x-bin discard, voxel-range mask; canonical unrotated view",
              "gt_input_pixels_excluded": True}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / "export_config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError("output config differs; use a separate output directory")
    write_json(config_path, config)
    pending = [f for f in frames if not (args.output_dir / "frames" / (f+".json")).exists()]
    if pending:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("PENet export requires the existing CUDA/spconv environment")
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        old_cwd = Path.cwd()
        os.chdir(str(PENET))
        try:
            from dataloaders.kitti_loader import KittiDepth
            from dataloaders.calibration_kitti import Calibration
            from dataloaders.my_loader import depth2pointsrgbp
            from model import PENet_C2
            from PIL import Image
            model_args = build_model_args(args.detpath)
            model = PENet_C2(model_args).cuda().eval()
            import inspect
            load_options = {"map_location": "cpu"}
            if "weights_only" in inspect.signature(torch.load).parameters:
                load_options["weights_only"] = False  # Original trusted PENet checkpoint contains args.
            checkpoint = torch.load(str(args.checkpoint), **load_options)
            # Encoder buffers may be generated by accelerated PENet, but learned
            # parameter mismatches must never silently use random initialization.
            incompatible = model.load_state_dict(checkpoint["model"], strict=False)
            load_audit = validate_checkpoint_keys(incompatible.missing_keys, incompatible.unexpected_keys,
                                                 set(dict(model.named_parameters())))
            write_json(args.output_dir / "checkpoint_load.json", load_audit)
            if load_audit["ignored_training_keys"]:
                print("PENet_C2: ignoring {} known C2_train state keys; see checkpoint_load.json".format(
                    len(load_audit["ignored_training_keys"])), flush=True)
            del checkpoint
            captured = {}
            def hook(name):
                def capture(module, inputs, output):
                    captured[name] = output.detach()
                return capture
            handles = [model.backbone.rgb_decoder_output.register_forward_hook(hook("rgb")),
                       model.backbone.decoder_layer6.register_forward_hook(hook("depth"))]
            dataset = KittiDepth("test_completion", model_args)
            dataset.my_loader.file_list = pending
            for index, frame in enumerate(pending):
                item = dataset[index]
                batch = {key: value.unsqueeze(0).cuda() for key, value in item.items()}
                sparse = batch["d"][0, 0].cpu().numpy().copy()
                gt = read_gt(manifest[frame]["gt_path"]) if args.mode == "independent" else np.zeros(SHAPE, np.float32)
                if args.mode == "masked":
                    positions = np.flatnonzero(sparse > 0)
                    rng = np.random.RandomState(frame_seed(args.seed, frame))
                    query = rng.permutation(positions)[:max(1, int(len(positions)*args.holdout_fraction))]
                    gt.flat[query] = sparse.flat[query]
                    sparse.flat[query] = 0
                    batch["d"] = torch.from_numpy(sparse[None, None]).cuda()
                captured.clear()
                with torch.no_grad():
                    prediction = model(batch)
                    rgb, dep = captured["rgb"], captured["depth"]
                    weights = torch.softmax(torch.cat([rgb[:, 1:2], dep[:, 1:2]], dim=1), dim=1)
                    entropy = -(weights * weights.clamp(min=1e-12).log()).sum(dim=1, keepdim=True)
                    tensors = {"d_pred": prediction, "d_rgb": rgb[:, :1], "d_depth": dep[:, :1],
                               "rgb_fusion_weight": weights[:, :1], "depth_fusion_weight": weights[:, 1:2],
                               "fusion_entropy": entropy}
                    maps = {key: value[0, 0].cpu().numpy().astype(np.float32) for key, value in tensors.items()}
                if any(value.shape != SHAPE or not np.isfinite(value).all() for value in maps.values()):
                    raise ValueError(frame+": invalid PENet maps")
                calib = Calibration(str(args.detpath / "calib" / (frame+".txt")))
                with Image.open(str(args.detpath / "image_2" / (frame+".png"))) as image_file:
                    image = np.asarray(image_file)
                if args.mode == "independent":
                    stored = np.load(str(args.detpath / args.mm_path / (frame+".npy")), allow_pickle=False).astype(np.float32)
                    if stored.ndim != 2 or stored.shape[1] != 8:
                        raise ValueError(frame+": expected Nx8 original VP array")
                    points = stored[stored[:, -1] == 1]
                else:
                    # Regenerate using original angular sampling on held-out-input prediction.
                    generated = depth2pointsrgbp(maps["d_pred"].copy()[:, :, None],
                                                 image[:352, :1216], calib, np.empty((0, 4)))
                    points = generated[generated[:, -1] == 1].astype(np.float16).astype(np.float32)
                detector = select_detector(points, calib, image.shape[:2], frame_seed(args.seed, frame),
                                           args.discard_rate, args.point_cloud_range)
                foreground = read_gt(args.foreground_dir / (frame+".npy")) if args.foreground_dir else None
                rows, counts = build_rows(frame, maps, gt, sparse, points, detector, calib,
                                          args.detpath / "label_2" / (frame+".txt"), foreground)
                save_npz(args.output_dir / "maps" / (frame+".npz"), dict(maps, input_sparse_depth=sparse, gt_depth=gt))
                save_npz(args.output_dir / "virtual_points" / (frame+".npz"), rows)
                source = rows["population"] == 1
                by_range = {}
                for name, lo, hi in (("0_20", 0, 20), ("20_40", 20, 40), ("40_60", 40, 60), ("60_plus", 60, np.inf)):
                    mask = source & rows["is_detector_vp"] & (rows["distance"] >= lo) & (rows["distance"] < hi)
                    by_range[name] = {"total": int(mask.sum()), "with_gt": int(np.count_nonzero(mask & rows["valid_gt"]))}
                counts.update({"frame_id": frame, "coverage_by_range": by_range,
                               "input_sha256": input_hashes(args, frame, manifest),
                               "source_sha256": digest(args.detpath / args.mm_path / (frame+".npy")) if args.mode == "independent" else None,
                               "rows_sha256": digest(args.output_dir / "virtual_points" / (frame+".npz"))})
                write_json(args.output_dir / "frames" / (frame+".json"), counts)
                print("[{}/{}] {} detector {}/{} GT".format(index+1, len(pending), frame,
                      counts["detector_vp_with_gt"], counts["detector_vp"]), flush=True)
                captured.clear()
            for handle in handles:
                handle.remove()
        finally:
            os.chdir(str(old_cwd))
    # Resume completion is checked against actual saved data, not just filenames.
    for frame in frames:
        record = json.loads((args.output_dir / "frames" / (frame+".json")).read_text(encoding="utf-8"))
        if digest(args.output_dir / "virtual_points" / (frame+".npz")) != record["rows_sha256"]:
            raise ValueError(frame+": corrupt cached virtual-point data")
        if input_hashes(args, frame, manifest) != record["input_sha256"]:
            raise ValueError(frame+": input/GT/labels changed; use a fresh export directory")
        if args.mode == "independent" and digest(args.detpath / args.mm_path / (frame+".npy")) != record["source_sha256"]:
            raise ValueError(frame+": source VP changed; use a fresh export directory")
    write_json(args.output_dir / "export_summary.json", {"status": "COMPLETE", "num_frames": len(frames),
               "mode": args.mode, "smoke_only": config["smoke_only"]})


if __name__ == "__main__":
    args = parser().parse_args()
    run(args)
