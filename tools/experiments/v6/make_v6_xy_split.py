"""Create the immutable frame-level V6-P1 split from KITTI val.txt."""

import argparse
from pathlib import Path

from .v6_quick_oracle import write_json
from .v6_xy_predictability import make_frame_split


def main():
    parser = argparse.ArgumentParser(description='Create frozen V6-P1 frame split')
    parser.add_argument('--val_file', default='data/kitti/ImageSets/val.txt')
    parser.add_argument('--output_file', required=True)
    args = parser.parse_args()
    output = Path(args.output_file)
    if output.exists():
        raise FileExistsError(f'split output already exists: {output}')
    frame_ids = [
        line.strip() for line in Path(args.val_file).read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, make_frame_split(frame_ids))


if __name__ == '__main__':
    main()
