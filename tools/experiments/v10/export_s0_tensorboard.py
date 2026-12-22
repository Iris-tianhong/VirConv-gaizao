"""Export completed epoch diagnostics and evaluation metrics to TensorBoard."""

import argparse
import json
from datetime import datetime
from pathlib import Path


def export(run_dir, writer):
    count = 0
    lines = (run_dir/'epochs.jsonl').read_text(encoding='utf-8').splitlines()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            if index == len(lines)-1:
                break  # Training may currently be writing this last row.
            raise
        epoch = int(row['epoch'])
        for key, value in row.items():
            if key in ('epoch', 'total_optimizer_steps'):
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                writer.add_scalar('train/'+key, value, epoch)
        for name, value in row.get('loss_components_mean', {}).items():
            writer.add_scalar('train/loss_components/'+name, value, epoch)
        count += 1
    for path in sorted((run_dir/'eval').glob('epoch_*/metrics.json')):
        try:
            result = json.loads(path.read_text(encoding='utf-8'))
        except ValueError:
            continue  # Evaluation may still be writing this file.
        epoch = int(path.parent.name.split('_')[-1])
        for key, value in result['overall'].items():
            writer.add_scalar('val/'+key, value, epoch)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    from tensorboardX import SummaryWriter
    output = args.run_dir/'tensorboard'/datetime.now().strftime('snapshot_%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    writer = SummaryWriter(str(output))
    try:
        count = export(args.run_dir, writer)
    finally:
        writer.close()
    print('Exported {} completed epochs: {}'.format(count, output))
    print('Snapshot only; rerun export to include newer completed epochs. Horizontal axis = epoch.')


if __name__ == '__main__':
    main()
