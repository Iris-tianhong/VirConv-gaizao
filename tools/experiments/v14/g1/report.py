"""Summarize single-GPU G1 train coverage and checkpoint validation error."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    root=parser.parse_args().run
    with (root/'ground_frames_rank0.jsonl').open() as f:
        rows=[json.loads(line) for line in f if line.strip()]
    total=sum(r['total'] for r in rows)
    nearest=[r for r in rows if r['mean_nearest_active_bev_m'] is not None]
    denom=sum(r['total'] for r in nearest)
    print('far frame-visits:',len(rows),'labels:',total,
          'same:',sum(r['same'] for r in rows)/total if total else None,
          'reachable:',sum(r['reachable'] for r in rows)/total if total else None,
          'reachable/frame P10,50,90:',np.percentile([r['reachable'] for r in rows],[10,50,90]) if rows else [],
          'mean nearest active cell (m):',sum(r['total']*r['mean_nearest_active_bev_m'] for r in nearest)/denom if denom else None)
    for path in sorted(root.rglob('ground_validation.json')):
        print(path.relative_to(root),path.read_text())


if __name__=='__main__':
    main()
