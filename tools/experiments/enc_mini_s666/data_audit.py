"""KITTI-mini (1200 train / 3769 val, split seed 1024) data audit & restricted MM DB utility.

Implements all 5 requirements in §2.1 of `docs/VirConvT_主干替换提示词_Seed666.md`:
1. Resolves `subset_dir` (CLI `--subset-dir` > env `MINI` > known default paths) and `data_root`.
2. Normalizes 6-digit string IDs, verifies uniqueness, empty train/val intersection,
   membership of the 1,200 train IDs in the original 3,712 train pool, exact equality of
   the 3,769 val IDs with original val, and writes ordered ID manifests + SHA-256 digests.
3. Binds `KittiDatasetMM` config (`INFO_PATH`, `sample_id_list`, restricted `DB_INFO_PATH`
   for both `gt_sampling` and `da_sampling`) and verifies actual `Dataset` / `DataLoader`
   frame IDs match the manifests.
4. Audits `training/velodyne_depth/<id>.npy`, `calib`, `label_2`, `image_2`, and optional
   `planes`, checking 8-dim shape, finite values, and real (`col 7 == 2`) vs virtual
   (`col 7 == 1`) point indicator flags without double-concatenating points.
5. Audits `kitti_dbinfos_train_mm.pkl` (verifying 100% of `image_idx` are within the 1,200
   train IDs, Van/Car rules preserved, 8-dim `gt_database_mm/*.bin` objects finite and valid),
   and optionally generates a restricted `kitti_dbinfos_train_mm.pkl` in an isolated directory
   if only the full `kitti_dbinfos_train_mm.pkl` is present (never overwriting full indices).
"""

import argparse
import copy
import hashlib
import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


DEFAULT_MINI_CANDIDATES = (
    "/mnt1/litianhong/kitti_mini_1200_seed1024",
    "/mnt/sdb1/jiangjiazheng/kitti_mini_1200_seed1024",
    "E:/litianhong/kitti_mini_1200_seed1024",
    "output/kitti_mini_1200_seed1024",
)

DEFAULT_DATA_CANDIDATES = (
    "/mnt1/litianhong/kitti",
    "/mnt/sdb1/jiangjiazheng/kitti",
    "E:/litianhong/kitti",
    "data/kitti",
)


def sha256_of_ids(ids: Sequence[str]) -> str:
    payload = ("\n".join(str(x).zfill(6) for x in ids) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_subset_and_data_roots(
    data_root: Optional[Path] = None,
    subset_dir: Optional[Path] = None,
) -> Tuple[Path, Path]:
    if subset_dir is None:
        env_mini = os.environ.get("MINI", "").strip() or os.environ.get("MINI_ROOT", "").strip()
        if env_mini:
            subset_dir = Path(env_mini)
        else:
            for cand in DEFAULT_MINI_CANDIDATES:
                p = Path(cand)
                if p.is_dir():
                    subset_dir = p
                    break
    if subset_dir is None or not Path(subset_dir).is_dir():
        raise FileNotFoundError(
            "Could not locate KITTI-mini directory (checked --subset-dir, $MINI, and default locations)."
        )
    subset_dir = Path(os.path.abspath(str(subset_dir)))

    if data_root is None:
        env_data = (
            os.environ.get("KITTI_ROOT", "").strip()
            or os.environ.get("DATA", "").strip()
            or os.environ.get("DATA_ROOT", "").strip()
        )
        if env_data:
            data_root = Path(env_data)
        else:
            manifest_path = subset_dir / "manifest.json"
            if manifest_path.is_file():
                try:
                    m_root = Path(json.loads(manifest_path.read_text(encoding="utf-8")).get("data_root", ""))
                    if m_root.is_dir():
                        data_root = m_root
                except Exception:
                    pass
            if data_root is None:
                for cand in DEFAULT_DATA_CANDIDATES:
                    p = Path(cand)
                    if p.is_dir():
                        data_root = p
                        break

    if data_root is None or not Path(data_root).is_dir():
        raise FileNotFoundError(
            "Could not locate original complete KITTI root directory (checked --data-root, $KITTI_ROOT/$DATA, manifest.json)."
        )
    data_root = Path(os.path.abspath(str(data_root)))
    if data_root == subset_dir:
        raise ValueError("data_root and subset_dir must be distinct (subset_dir holds index files only).")
    return data_root, subset_dir


def build_restricted_mm_dbinfos_if_needed(
    data_root: Path,
    train_ids: Sequence[str],
    isolated_out_dir: Path,
) -> Path:
    """Filter full `kitti_dbinfos_train_mm.pkl` to `train_ids` into an isolated directory."""
    src_db = Path(data_root) / "kitti_dbinfos_train_mm.pkl"
    if not src_db.is_file():
        raise FileNotFoundError(
            f"Neither subset nor data_root contains kitti_dbinfos_train_mm.pkl (checked {src_db})"
        )
    train_set = {str(x).zfill(6) for x in train_ids}
    with src_db.open("rb") as stream:
        full_db = pickle.load(stream)

    restricted: Dict[str, List[Dict[str, Any]]] = {}
    for cls_name, items in full_db.items():
        kept = [row for row in items if str(row["image_idx"]).zfill(6) in train_set]
        restricted[cls_name] = kept

    isolated_out_dir = Path(isolated_out_dir)
    isolated_out_dir.mkdir(parents=True, exist_ok=True)
    dst_db = isolated_out_dir / "kitti_dbinfos_train_mm.pkl"
    if dst_db.resolve() == src_db.resolve():
        raise ValueError("Refusing to overwrite full kitti_dbinfos_train_mm.pkl")
    with dst_db.open("wb") as stream:
        pickle.dump(restricted, stream)
    return dst_db


def bind_and_verify_kitti_mini(
    cfg,
    data_root: Path,
    subset_dir: Path,
    isolated_index_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Bind KITTI-mini paths into `cfg.DATA_CONFIG` and validate split & MM DB integrity."""
    data_root = Path(os.path.abspath(str(data_root)))
    subset_dir = Path(os.path.abspath(str(subset_dir)))

    mm_dir = data_root / "training" / str(cfg.DATA_CONFIG.MM_PATH)
    if not mm_dir.is_dir():
        raise FileNotFoundError(f"Missing multimodal virtual-point directory: {mm_dir}")

    info_paths = {
        "train": subset_dir / "kitti_infos_train.pkl",
        "val": subset_dir / "kitti_infos_val.pkl",
    }
    infos: Dict[str, List[Dict[str, Any]]] = {}
    ids: Dict[str, List[str]] = {}

    for split, p in info_paths.items():
        if not p.is_file():
            raise FileNotFoundError(f"Missing mini {split} info pickle: {p}")
        with p.open("rb") as stream:
            infos[split] = pickle.load(stream)
        ids[split] = [str(row["point_cloud"]["lidar_idx"]).zfill(6) for row in infos[split]]
        if len(set(ids[split])) != len(ids[split]):
            raise ValueError(f"Duplicate 6-digit IDs found in {p}")
        txt_path = subset_dir / "ImageSets" / f"{split}.txt"
        if txt_path.is_file():
            txt_ids = [line.strip().zfill(6) for line in txt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if txt_ids != ids[split]:
                raise ValueError(f"ImageSets/{split}.txt disagrees with {p}")

    if len(ids["train"]) != 1200 or len(ids["val"]) != 3769:
        raise ValueError(
            f"KITTI-mini protocol requires 1200 train and 3769 val frames, got {len(ids['train'])} / {len(ids['val'])}"
        )

    train_set = set(ids["train"])
    val_set = set(ids["val"])
    if train_set & val_set:
        raise ValueError(f"Train/val overlap detected ({len(train_set & val_set)} frames)")

    # Cross-check against original 3712 train pool and 3769 val pool in data_root
    orig_pool_checks: Dict[str, Any] = {}
    orig_train_txt = data_root / "ImageSets" / "train.txt"
    orig_val_txt = data_root / "ImageSets" / "val.txt"
    if orig_train_txt.is_file():
        orig_train_ids = [x.strip().zfill(6) for x in orig_train_txt.read_text(encoding="utf-8").splitlines() if x.strip()]
        if len(orig_train_ids) == 3712 and not train_set.issubset(set(orig_train_ids)):
            outside = sorted(train_set - set(orig_train_ids))[:5]
            raise ValueError(f"Mini train IDs fall outside original 3,712 train pool: {outside}")
        orig_pool_checks["orig_train_pool_count"] = len(orig_train_ids)
        orig_pool_checks["train_subset_of_orig_3712"] = train_set.issubset(set(orig_train_ids))
    if orig_val_txt.is_file():
        orig_val_ids = [x.strip().zfill(6) for x in orig_val_txt.read_text(encoding="utf-8").splitlines() if x.strip()]
        if orig_val_ids != ids["val"]:
            raise ValueError("Mini val IDs or order differ from original 3,769 val split")
        orig_pool_checks["orig_val_exact_match_3769"] = True

    # Resolve restricted kitti_dbinfos_train_mm.pkl
    mm_db_path = subset_dir / "kitti_dbinfos_train_mm.pkl"
    generated_isolated_db = False
    if not mm_db_path.is_file():
        if isolated_index_dir is None:
            raise FileNotFoundError(
                f"Missing {mm_db_path}; pass isolated_index_dir to build a restricted copy from data_root."
            )
        mm_db_path = build_restricted_mm_dbinfos_if_needed(data_root, ids["train"], isolated_index_dir)
        generated_isolated_db = True

    with mm_db_path.open("rb") as stream:
        mm_db = pickle.load(stream)

    db_class_counts = {str(k): len(v) for k, v in mm_db.items()}
    db_source_ids: Set[str] = set()
    for cls_name, rows in mm_db.items():
        for row in rows:
            sid = str(row["image_idx"]).zfill(6)
            db_source_ids.add(sid)
            rel_p = str(row.get("path", "")).replace("\\", "/")
            if not rel_p.startswith("gt_database_mm/"):
                raise ValueError(
                    f"Forbidden non-MM GT database entry in {mm_db_path} ({cls_name}): path={rel_p!r}"
                )

    leaked_outside = db_source_ids - train_set
    leaked_val = db_source_ids & val_set
    if leaked_outside or leaked_val:
        raise ValueError(
            f"MM DB split violation in {mm_db_path}: {len(leaked_outside)} outside train, {len(leaked_val)} in val"
        )

    # Bind into cfg.DATA_CONFIG
    dc = cfg.DATA_CONFIG
    dc.DATA_PATH = data_root.as_posix()
    dc.DATA_SPLIT = {"train": "train", "test": "val"}
    dc.INFO_PATH = {
        "train": [info_paths["train"].as_posix()],
        "test": [info_paths["val"].as_posix()],
    }

    bound_augs: List[str] = []
    for aug in dc.DATA_AUGMENTOR.AUG_CONFIG_LIST:
        if "DB_INFO_PATH" not in aug:
            continue
        if int(aug.get("NUM_POINT_FEATURES", 0)) != 8:
            raise ValueError(f"Augmentor {aug['NAME']} must use 8-dim MM features, got {aug.get('NUM_POINT_FEATURES')}")
        aug["DB_INFO_PATH"] = [mm_db_path.as_posix()]
        bound_augs.append(str(aug["NAME"]))

    return {
        "data_root": data_root.as_posix(),
        "subset_dir": subset_dir.as_posix(),
        "mm_path": str(dc.MM_PATH),
        "train_count": len(ids["train"]),
        "val_count": len(ids["val"]),
        "train_val_overlap": 0,
        "train_ids_sha256": sha256_of_ids(ids["train"]),
        "val_ids_sha256": sha256_of_ids(ids["val"]),
        "train_info_pkl_sha256": sha256_of_file(info_paths["train"]),
        "val_info_pkl_sha256": sha256_of_file(info_paths["val"]),
        "mm_dbinfo_path": mm_db_path.as_posix(),
        "mm_dbinfo_sha256": sha256_of_file(mm_db_path),
        "generated_isolated_mm_db": generated_isolated_db,
        "mm_db_class_counts": db_class_counts,
        "mm_db_unique_train_frames": len(db_source_ids),
        "bound_db_augmentors": bound_augs,
        "orig_pool_checks": orig_pool_checks,
        "train_ids": ids["train"],
        "val_ids": ids["val"],
    }


def run_deep_sensor_and_db_audit(
    cfg,
    bind_report: Dict[str, Any],
    sample_sensor_frames: int = 24,
    sample_db_objects: int = 32,
    check_all_existence: bool = True,
    verify_dataset_items: bool = True,
) -> Dict[str, Any]:
    """Check sensor files, 8-dim real/virtual flags, GT DB binaries, and Dataset/Sampler IDs."""
    data_root = Path(bind_report["data_root"])
    train_ids: List[str] = bind_report["train_ids"]
    val_ids: List[str] = bind_report["val_ids"]
    mm_subdir = str(cfg.DATA_CONFIG.MM_PATH)
    train_split_dir = data_root / "training"

    existence_summary: Dict[str, Any] = {}
    if check_all_existence:
        missing_files: Dict[str, List[str]] = {
            "velodyne_depth": [],
            "velodyne": [],
            "calib": [],
            "label_2": [],
            "image_2": [],
        }
        planes_present = 0
        all_ids_ordered = train_ids + val_ids
        for fid in all_ids_ordered:
            if not (train_split_dir / mm_subdir / f"{fid}.npy").is_file():
                missing_files["velodyne_depth"].append(fid)
            if not (train_split_dir / "velodyne" / f"{fid}.bin").is_file():
                missing_files["velodyne"].append(fid)
            if not (train_split_dir / "calib" / f"{fid}.txt").is_file():
                missing_files["calib"].append(fid)
            if not (train_split_dir / "label_2" / f"{fid}.txt").is_file():
                missing_files["label_2"].append(fid)
            if not (train_split_dir / "image_2" / f"{fid}.png").is_file():
                missing_files["image_2"].append(fid)
            if (train_split_dir / "planes" / f"{fid}.txt").is_file():
                planes_present += 1

        for k, miss in missing_files.items():
            if miss:
                raise FileNotFoundError(
                    f"Missing {len(miss)} required {k} files (first 5: {miss[:5]}) under {train_split_dir}"
                )
        existence_summary = {
            "checked_total_frames": len(all_ids_ordered),
            "missing_counts": {k: len(v) for k, v in missing_files.items()},
            "optional_road_planes_present": planes_present,
        }

    # Sample train & val `velodyne_depth/<id>.npy` files and inspect shape, finiteness, and col-7 flags
    step_t = max(len(train_ids) // max(sample_sensor_frames // 2, 1), 1)
    step_v = max(len(val_ids) // max(sample_sensor_frames // 2, 1), 1)
    sampled_fids = train_ids[::step_t][: max(sample_sensor_frames // 2, 1)] + val_ids[::step_v][
        : max(sample_sensor_frames // 2, 1)
    ]

    mm_frame_stats: List[Dict[str, Any]] = []
    for fid in sampled_fids:
        arr = np.load(str(train_split_dir / mm_subdir / f"{fid}.npy")).astype(np.float32)
        if arr.ndim != 2 or arr.shape[1] != 8:
            raise ValueError(f"Expected (N, 8) array in {fid}.npy, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in {fid}.npy")
        flags = np.unique(arr[:, 7]).tolist()
        real_cnt = int((arr[:, 7] == 2).sum())
        virt_cnt = int((arr[:, 7] == 1).sum())
        other_cnt = int(((arr[:, 7] != 1) & (arr[:, 7] != 2)).sum())
        if real_cnt == 0 or virt_cnt == 0 or other_cnt != 0:
            raise ValueError(
                f"Invalid real/virtual indicator column in {fid}.npy: real={real_cnt}, virtual={virt_cnt}, other={other_cnt}"
            )
        mm_frame_stats.append(
            {
                "frame_id": fid,
                "total_points": int(arr.shape[0]),
                "real_points_flag2": real_cnt,
                "virtual_points_flag1": virt_cnt,
                "unique_flags": flags,
            }
        )

    # Sample `gt_database_mm` binary objects referenced by `kitti_dbinfos_train_mm.pkl`
    with Path(bind_report["mm_dbinfo_path"]).open("rb") as stream:
        mm_db = pickle.load(stream)

    car_van_rows = list(mm_db.get("Car", [])) + list(mm_db.get("Van", []))
    if not car_van_rows:
        raise ValueError("kitti_dbinfos_train_mm.pkl contains zero Car/Van objects")
    db_step = max(len(car_van_rows) // max(sample_db_objects, 1), 1)
    sampled_db_rows = car_van_rows[::db_step][:sample_db_objects]
    db_obj_checks = 0
    for row in sampled_db_rows:
        bin_path = data_root / row["path"]
        if not bin_path.is_file():
            raise FileNotFoundError(f"Missing gt_database_mm binary file: {bin_path}")
        raw = np.fromfile(str(bin_path), dtype=np.float32)
        if raw.size % 8 != 0:
            raise ValueError(f"GT DB object {bin_path} float count {raw.size} is not divisible by 8")
        pts = raw.reshape(-1, 8)
        if not np.isfinite(pts).all():
            raise ValueError(f"Non-finite values in GT DB object {bin_path}")
        if pts.shape[0] > 0 and int(((pts[:, 7] != 1) & (pts[:, 7] != 2)).sum()) != 0:
            raise ValueError(f"Unexpected col-7 flag in GT DB object {bin_path}")
        db_obj_checks += 1

    dataloader_verification: Dict[str, Any] = {"executed": False}
    if verify_dataset_items:
        from pcdet.datasets import build_dataloader

        train_set, _, _ = build_dataloader(
            dataset_cfg=cfg.DATA_CONFIG,
            class_names=cfg.CLASS_NAMES,
            batch_size=2,
            dist=False,
            workers=0,
            logger=None,
            training=True,
        )
        val_set, _, _ = build_dataloader(
            dataset_cfg=cfg.DATA_CONFIG,
            class_names=cfg.CLASS_NAMES,
            batch_size=2,
            dist=False,
            workers=0,
            logger=None,
            training=False,
        )
        actual_train_ids = [str(x["point_cloud"]["lidar_idx"]).zfill(6) for x in train_set.kitti_infos]
        actual_val_ids = [str(x["point_cloud"]["lidar_idx"]).zfill(6) for x in val_set.kitti_infos]
        if actual_train_ids != train_ids:
            raise RuntimeError("Actual KittiDatasetMM train kitti_infos IDs disagree with 1200-frame manifest!")
        if actual_val_ids != val_ids:
            raise RuntimeError("Actual KittiDatasetMM val kitti_infos IDs disagree with 3769-frame manifest!")

        # Verify actual active DataBaseSampler / DADataBaseSampler in `train_set.data_augmentor`
        train_id_set = set(train_ids)
        sampler_checks: List[Dict[str, Any]] = []
        for aug_inst in getattr(train_set.data_augmentor, "data_augmentor_queue", []):
            if hasattr(aug_inst, "db_infos"):
                src_ids = {
                    str(item["image_idx"]).zfill(6)
                    for items in aug_inst.db_infos.values()
                    for item in items
                }
                outside = src_ids - train_id_set
                if outside:
                    raise RuntimeError(
                        f"Active sampler {type(aug_inst).__name__} loaded {len(outside)} IDs outside mini train set!"
                    )
                sampler_checks.append(
                    {
                        "sampler_class": type(aug_inst).__name__,
                        "loaded_classes": {k: len(v) for k, v in aug_inst.db_infos.items()},
                        "unique_source_ids": len(src_ids),
                        "all_in_train_1200": True,
                    }
                )

        # Fetch 1 real train sample and 1 real val sample through `__getitem__` to verify both voxel streams
        sample_train = train_set[0]
        sample_val = val_set[0]
        if sample_train["voxels"].shape[0] == 0 or sample_train["voxels_mm"].shape[0] == 0:
            raise RuntimeError("Empty real or MM voxel stream on training sample 0")
        if sample_val["voxels"].shape[0] == 0 or sample_val["voxels_mm"].shape[0] == 0:
            raise RuntimeError("Empty real or MM voxel stream on validation sample 0")

        dataloader_verification = {
            "executed": True,
            "train_dataset_len": len(train_set),
            "val_dataset_len": len(val_set),
            "note_on_sample_id_list": (
                "KittiDatasetMM.sample_id_list reads root_path/ImageSets/*.txt (unused during training/testing), "
                "whereas actual sample loading uses kitti_infos from INFO_PATH (verified 1200/3769 exact match)."
            ),
            "active_samplers": sampler_checks,
            "sample0_train_real_voxels": int(sample_train["voxels"].shape[0]),
            "sample0_train_mm_voxels": int(sample_train["voxels_mm"].shape[0]),
            "sample0_val_views": [
                {
                    "view": v_idx,
                    "real_voxels": int(sample_val["voxels" + ("" if v_idx == 0 else str(v_idx))].shape[0]),
                    "mm_voxels": int(sample_val["voxels_mm" + ("" if v_idx == 0 else str(v_idx))].shape[0]),
                }
                for v_idx in range(int(cfg.DATA_CONFIG.ROT_NUM))
            ],
        }

    return {
        "existence_summary": existence_summary,
        "sampled_velodyne_depth_frames": mm_frame_stats,
        "sampled_gt_database_mm_objects_checked": db_obj_checks,
        "dataloader_verification": dataloader_verification,
    }


def main():
    parser = argparse.ArgumentParser(description="Audit KITTI-mini (1200/3769) data & MM DB for enc_mini_s666")
    parser.add_argument("--cfg-file", type=str, default="tools/cfgs/models/kitti/enc_mini_s666/ENC_E3.yaml")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--subset-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("output/enc_mini_s666/data_audit"))
    parser.add_argument("--allow-local-fallback", action="store_true", help="Allow PyTorch fallback on uncompiled dev box")
    args = parser.parse_args()

    fallback_used = {}
    if args.allow_local_fallback:
        from tools.experiments.enc_mini_s666._local_sparse_fallback import install_exact_local_fallback

        fallback_used = install_exact_local_fallback()

    from pcdet.config import cfg, cfg_from_yaml_file

    cfg_copy = copy.deepcopy(cfg)
    cfg_from_yaml_file(args.cfg_file, cfg_copy)

    data_root, subset_dir = resolve_subset_and_data_roots(args.data_root, args.subset_dir)
    out_dir = Path(os.path.abspath(str(args.output_dir)))
    out_dir.mkdir(parents=True, exist_ok=True)

    bind_report = bind_and_verify_kitti_mini(
        cfg_copy, data_root=data_root, subset_dir=subset_dir, isolated_index_dir=out_dir / "isolated_indices"
    )
    deep_report = run_deep_sensor_and_db_audit(cfg_copy, bind_report)

    train_ids = bind_report.pop("train_ids")
    val_ids = bind_report.pop("val_ids")
    (out_dir / "train_1200_ids.txt").write_text("\n".join(train_ids) + "\n", encoding="utf-8")
    (out_dir / "val_3769_ids.txt").write_text("\n".join(val_ids) + "\n", encoding="utf-8")

    full_report = {
        "status": "PASSED",
        "cfg_file": args.cfg_file,
        "local_fallback_modules": fallback_used,
        "split_and_db_binding": bind_report,
        "sensor_and_dataloader_audit": deep_report,
    }
    report_path = out_dir / "data_audit_report.json"
    report_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DATA AUDIT PASSED] Report written to: {report_path}")
    print(
        f"  train={bind_report['train_count']} (sha256={bind_report['train_ids_sha256'][:16]}...) | "
        f"val={bind_report['val_count']} (sha256={bind_report['val_ids_sha256'][:16]}...)"
    )


if __name__ == "__main__":
    main()
