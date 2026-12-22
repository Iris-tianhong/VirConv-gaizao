"""CPU checks for KITTI official permutation direction and GT matching."""

import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from .build_gt_manifest import read_mapping, index_depth, match_frames, run


class ManifestTests(unittest.TestCase):
    def test_one_based_permutation_direction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seq = "2011_09_26_drive_0005_sync"
            (root / "mapping.txt").write_text("".join("2011_09_26 {} {:010d}\n".format(seq, i) for i in (11, 22, 33)))
            (root / "rand.txt").write_text("2,3,1\n")
            result = read_mapping(root / "mapping.txt", root / "rand.txt")
            self.assertEqual([frame for _, frame in result], ["0000000022", "0000000033", "0000000011"])
            (root / "rand.txt").write_text("2,2,1")
            with self.assertRaises(ValueError):
                read_mapping(root / "mapping.txt", root / "rand.txt")

    def make_depth(self, root, split="train", camera="image_02", size=(1242, 375)):
        path = root / split / "2011_09_26_drive_0005_sync" / "proj_depth" / "groundtruth" / camera / "0000000022.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((size[1], size[0]), 2560, dtype=np.int32)).save(str(path))
        return path.resolve()

    def test_matching_missing_and_right_camera_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            left = self.make_depth(root / "depth")
            self.make_depth(root / "depth", camera="image_03")
            index = index_depth(root / "depth")
            self.assertEqual(len(index), 1)
            rgb = root / "det" / "image_2"
            rgb.mkdir(parents=True)
            Image.new("RGB", (1242, 375)).save(str(rgb / "000000.png"))
            seq = "2011_09_26_drive_0005_sync"
            matched, missing = match_frames(["000000", "000001"], [(seq, "0000000022"), (seq, "0000000099")], index, root / "det")
            self.assertEqual(matched[0]["gt_path"], str(left))
            self.assertEqual(missing[0]["frame_id"], "000001")

    def test_duplicate_gt_and_cropped_size_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_depth(root)
            self.make_depth(root, split="val")
            with self.assertRaises(ValueError):
                index_depth(root)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_depth(root / "depth", size=(1216, 352))
            rgb = root / "det" / "image_2"
            rgb.mkdir(parents=True)
            Image.new("RGB", (1242, 375)).save(str(rgb / "000000.png"))
            with self.assertRaises(ValueError):
                match_frames(["000000"], [("2011_09_26_drive_0005_sync", "0000000022")], index_depth(root / "depth"), root / "det")

    def test_full_cli_outputs_use_matched_subset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seq = "2011_09_26_drive_0005_sync"
            maps = root / "devkit" / "mapping"
            maps.mkdir(parents=True)
            (maps / "train_mapping.txt").write_text("".join("2011_09_26 {} {:010d}\n".format(seq, i) for i in range(7481)))
            perm = list(range(1, 7482))
            perm[0], perm[22] = perm[22], perm[0]
            (maps / "train_rand.txt").write_text(",".join(map(str, perm)))
            gt = self.make_depth(root / "depth")
            rgb = root / "det" / "image_2"
            rgb.mkdir(parents=True)
            Image.new("RGB", (1242, 375)).save(str(rgb / "000000.png"))
            frames = root / "val.txt"
            frames.write_text("000000\n000001\n")
            args = SimpleNamespace(mapping_dir=root / "devkit", depth_root=root / "depth", detpath=root / "det", frame_list=frames, output_dir=root / "out")
            run(args)
            report = json.loads((root / "out" / "manifest_summary.json").read_text())
            self.assertEqual(report["matched_frames"], 1)
            self.assertEqual(report["missing_frames"], 1)
            self.assertEqual((root / "out" / "g1a_frames_with_gt.txt").read_text(), "000000\n")
            with open(str(root / "out" / "g1a_gt_manifest.csv"), newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["gt_path"], str(gt))
            with self.assertRaises(ValueError):
                run(args)  # Never silently replace an earlier manifest.


if __name__ == "__main__":
    unittest.main()
