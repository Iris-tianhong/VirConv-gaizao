"""Match KITTI detection frames to official annotated depth using object devkit mapping."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

from PIL import Image


SEQUENCE_RE = re.compile(r"^(\d{4}_\d{2}_\d{2})_drive_\d{4}_sync$")


def sha256(path):
    result = hashlib.sha256()
    with open(str(path), "rb") as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b""):
            result.update(chunk)
    return result.hexdigest()


def locate_mapping(root, name):
    root = Path(root).resolve()
    paths = sorted(root.rglob(name)) if root.is_dir() else []
    if len(paths) != 1:
        raise ValueError("expected exactly one {} under {}; found {}".format(name, root, len(paths)))
    return paths[0]


def read_mapping(mapping_path, rand_path):
    entries = []
    for number, line in enumerate(Path(mapping_path).read_text(encoding="utf-8-sig").splitlines(), 1):
        parts = line.split()
        if len(parts) != 3:
            raise ValueError("invalid mapping row {}: {}".format(number, line))
        date, sequence, raw_frame = parts
        match = SEQUENCE_RE.fullmatch(sequence)
        if not match or match.group(1) != date or not re.fullmatch(r"\d{10}", raw_frame):
            raise ValueError("invalid date/sequence/raw frame at mapping row {}".format(number))
        entries.append((sequence, raw_frame))
    tokens = re.split(r"[,\s]+", Path(rand_path).read_text(encoding="utf-8-sig").strip())
    try:
        permutation = [int(token) for token in tokens if token]
    except ValueError:
        raise ValueError("train_rand.txt must contain comma/whitespace-separated integers")
    if not entries or len(permutation) != len(entries) or set(permutation) != set(range(1, len(entries)+1)):
        raise ValueError("train_rand must be a complete 1-based permutation of train_mapping rows")
    # detection 000000 -> rand[0] -> mapping[rand[0]-1]; NOT inverse permutation.
    return [entries[index-1] for index in permutation]


def read_frames(path):
    frames = [line.strip() for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not frames or any(not re.fullmatch(r"\d{6}", frame) for frame in frames):
        raise ValueError("frame list must contain nonempty six-digit detection IDs")
    if len(set(frames)) != len(frames):
        raise ValueError("duplicate IDs in frame list")
    return frames


def index_depth(root):
    """Search only official full-image groundtruth/image_02; exclude cropped/right/raw."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError("--depth-root must be the extracted annotated-depth directory")
    index = {}
    for path in root.rglob("*.png"):
        if (path.parent.name != "image_02" or path.parents[1].name != "groundtruth" or
            path.parents[2].name != "proj_depth" or not re.fullmatch(r"\d{10}", path.stem)):
            continue
        sequence = path.parents[3].name
        if not SEQUENCE_RE.fullmatch(sequence):
            continue
        key = (sequence, path.stem)
        if key in index:
            raise ValueError("duplicate GT for {}: {} and {}".format(key, index[key], path))
        index[key] = path.resolve()
    if not index:
        raise ValueError("no *_sync/proj_depth/groundtruth/image_02/*.png found; "
                         "extract data_depth_annotated.zip and point --depth-root to its parent directory")
    return index


def match_frames(frames, mapping, depth_index, detpath):
    matched, missing = [], []
    for frame in frames:
        number = int(frame)
        if number >= len(mapping):
            raise ValueError("detection ID outside object mapping: "+frame)
        sequence, raw_frame = mapping[number]
        gt = depth_index.get((sequence, raw_frame))
        if gt is None:
            missing.append({"frame_id": frame, "sequence": sequence, "raw_frame": raw_frame,
                            "reason": "no_official_depth_gt"})
            continue
        rgb = Path(detpath) / "image_2" / (frame+".png")
        if not rgb.is_file():
            raise ValueError("missing detection RGB: "+str(rgb))
        with Image.open(str(rgb)) as image:
            rgb_size = image.size
        with Image.open(str(gt)) as depth:
            if depth.size != rgb_size:
                raise ValueError("{}: RGB size {} != GT size {}; do not silently resize/crop".format(
                    frame, rgb_size, depth.size))
            if depth.mode not in ("I", "I;16", "I;16L", "I;16B"):
                raise ValueError("{}: expected KITTI 16-bit depth PNG, got {}".format(frame, depth.mode))
            if depth.size[0] < 1216 or depth.size[1] < 352:
                raise ValueError("{}: GT too small for existing PENet top-left crop".format(frame))
            depth.load()  # Detect truncated/corrupt PNGs, rather than trusting header alone.
        matched.append({"frame_id": frame, "gt_path": str(gt), "sequence": sequence, "raw_frame": raw_frame})
    return matched, missing


def run(args):
    mapping_file = locate_mapping(args.mapping_dir, "train_mapping.txt")
    rand_file = locate_mapping(args.mapping_dir, "train_rand.txt")
    mapping = read_mapping(mapping_file, rand_file)
    if len(mapping) != 7481:
        raise ValueError("expected official object training mapping with 7481 entries; found {}".format(len(mapping)))
    frames = read_frames(args.frame_list)
    depth_index = index_depth(args.depth_root)
    matched, missing = match_frames(frames, mapping, depth_index, args.detpath)
    output = args.output_dir.resolve()
    files = ["g1a_gt_manifest.csv", "g1a_frames_with_gt.txt", "missing_gt.csv", "manifest_summary.json"]
    if any((output / name).exists() for name in files):
        raise ValueError("output files already exist; choose a new --output-dir")
    output.mkdir(parents=True, exist_ok=True)
    # Extra raw_frame column is diagnostic; the existing exporter reads the first three fields.
    for name, records, fields in (
        ("g1a_gt_manifest.csv", matched, ["frame_id", "gt_path", "sequence", "raw_frame"]),
        ("missing_gt.csv", missing, ["frame_id", "sequence", "raw_frame", "reason"])):
        with open(str(output / name), "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    (output / "g1a_frames_with_gt.txt").write_text("".join(row["frame_id"]+"\n" for row in matched), encoding="utf-8")
    report = {
        "status": "MATCHED" if matched else "NO_MATCHES", "requested_frames": len(frames),
        "matched_frames": len(matched), "missing_frames": len(missing),
        "available_left_gt_maps": len(depth_index),
        "matched_fraction": len(matched)/len(frames),
        "matched_sequences": sorted({row["sequence"] for row in matched}),
        "mapping_rule": "detection_id -> train_rand[id] (1-based) -> train_mapping[index-1]",
        "train_mapping": str(mapping_file), "train_mapping_sha256": sha256(mapping_file),
        "train_rand": str(rand_file), "train_rand_sha256": sha256(rand_file),
        "frame_list": str(args.frame_list.resolve()), "frame_list_sha256": sha256(args.frame_list),
        "depth_root": str(args.depth_root.resolve()), "detpath": str(args.detpath.resolve()),
        "validation": "Official mapping; PNG readable/type and full RGB/GT size checked. No pixelwise RGB identity check.",
        "limitations": ["GT is accumulated depth, not fully independent single-frame ground truth.",
                        "Missing GT frames excluded explicitly; do not claim the full val split if only a subset matched.",
                        "PENet training-sequence overlap is not audited by this script."]}
    (output / "manifest_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "requested_frames", "matched_frames", "missing_frames", "matched_fraction")}, indent=2))
    print("manifest: "+str(output / "g1a_gt_manifest.csv"))
    print("frame list: "+str(output / "g1a_frames_with_gt.txt"))
    if not matched:
        raise ValueError("zero matched frames; inspect missing_gt.csv and input paths before exporting")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--depth-root", type=Path, required=True, help="Extracted annotated depth root, searches train AND val")
    p.add_argument("--mapping-dir", type=Path, required=True, help="Object devkit or its mapping directory")
    p.add_argument("--detpath", type=Path, required=True)
    p.add_argument("--frame-list", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    run(p.parse_args())
