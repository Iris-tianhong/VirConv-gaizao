"""Validate exact per-stratum V2 virtual-voxel budget invariants."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def validate_rows(rows):
    failures = []
    for row in rows:
        prefix = "{strategy} seed={seed} frame={frame_id} branch={branch_id} stratum={stratum}".format(**row)
        if row["shortfall"] != 0:
            failures.append(f"{prefix}: shortfall={row['shortfall']}")
        if row["selected_voxels"] != row["target_voxels"]:
            failures.append(f"{prefix}: selected={row['selected_voxels']} target={row['target_voxels']}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statistics", required=True)
    args = parser.parse_args()
    path = Path(args.statistics)
    if not path.is_file():
        parser.error(f"statistics file does not exist: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    failures = validate_rows(rows)
    if failures:
        print("V2 budget invariants failed:")
        print("\n".join(failures))
        return 1
    print(f"V2 budget invariants passed ({len(rows)} stratum rows).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
