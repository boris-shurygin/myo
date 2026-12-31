"""Recompute meaningful progress of an earlier stage from saved evaluations."""
import argparse
import json
from pathlib import Path

from myo.calm_training_protocol import Progress
from myo.train_vertical_ppo import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--stage', type=int, default=0)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    source = json.loads(args.summary.read_text())
    key = str(args.stage)
    progress = Progress()
    progress.observe(source['initial_previous'][key], initial=True)
    rows = []
    for row in source['history']:
        if 'validation' in row:
            improved, ready = progress.observe(row['previous'][key])
            rows.append(dict(steps=row['steps'], improved=improved,
                             ready=ready, stale=progress.stale))
    report = dict(stage=args.stage, progress=progress.state(), evaluations=rows,
        saved_steps=source['trained_steps'],
        stop_recommended=progress.stale >= 4 and source['trained_steps']-source['initial_steps'] >= 32768,
        note='Read-only diagnostic of the remaining old-skill goal; does not terminate a process or change a checkpoint.')
    if args.output:
        write_json(args.output,report)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
