"""Read-only task coverage and CALM admission audit of finished q/v studies."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from myo import vertical_kinematic_servo as servo
from myo.vertical_kinematic_skills import load_lower


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=servo.ROOT/'runs/muscle_kinematic')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    dataset = servo.ROOT/'runs/muscle_length_ppo/dataset.pt'
    assert servo.sha256(dataset) == servo.DATA_SHA
    bank = servo.native.load_dataset(str(dataset))
    rows = []
    for family in ('hold', 'smooth_transfer', 'sine', 'asymmetric'):
        values = np.concatenate([clip['samples'][:, 5:7]
            for clip in bank['records']['train'] if clip['family'] == family])
        upper = values[:, 0] > .03
        rows.append(dict(family=family, frames=len(values),
            q_min_mm=float(values[:, 0].min()*1000),
            q_max_mm=float(values[:, 0].max()*1000),
            frames_above_30mm=int(upper.sum()),
            slow_frames_above_30mm=int((upper & (np.abs(values[:, 1]) < .002)).sum())))
    admissions = []
    for name in ('fresh5', 'error5'):
        run = args.root/name
        summary = json.loads((run/'summary.json').read_text())
        final = json.loads((run/'best_evaluation.json').read_text())
        gate = json.loads((run/'transfer_gate.json').read_text())
        expected = bool(summary.get('final_evaluation_complete') and
            summary['stop_reason'] == 'success' and gate['passed'] and
            all(final[s]['successes'] == final[s]['total'] and not final[s]['failures']
                for s in ('train', 'validation', 'test')))
        admitted, message = False, None
        try:
            load_lower(run/'best.zip')
            admitted = True
        except ValueError as error:
            message = str(error)
        assert admitted == expected, 'CALM admission disagrees with recorded lower results'
        admissions.append(dict(run=name, admitted=admitted, expected=expected, message=message))
    report = dict(data_sha256=servo.DATA_SHA, training_targets=rows,
        calm_admissions=admissions, admission_matches_results=True, read_only=True,
        script_sha256=servo.sha256(Path(__file__)))
    (args.root/'error5/coverage_audit.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
