"""Decode exact executed canonical codes from recorded native upper trajectories."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def usage(root):
    checkpoint = root/'best.zip'
    meta = json.loads(Path(str(checkpoint)+'.metadata.json').read_text())
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != meta['checkpoint_sha256']:
        raise ValueError('Upper checkpoint identity mismatch')
    chart = meta['contract']['chart']; knots = np.asarray(chart['knots'])
    repeat = meta['contract']['upper_repeat']
    evaluation = json.loads((root/'selected_evaluation.json').read_text())
    result = {}
    for split, panel in evaluation.items():
        total = np.zeros(len(knots), int); cases = []
        for case in panel['cases']:
            native = np.asarray(case['samples'])
            codes = native[::repeat, -8:]
            distances = np.linalg.norm(codes[:, None]-knots[None], axis=-1)
            indices = distances.argmin(-1)
            if np.max(distances[np.arange(len(indices)), indices]) > 1e-6:
                raise ValueError('Recorded motion code is outside the stored canonical bank')
            ordered = np.sort(distances, axis=-1)
            ambiguous = int(np.count_nonzero(ordered[:, 1]-ordered[:, 0] < 1e-8))
            counts = np.bincount(indices, minlength=len(knots)); total += counts
            task = case['task']; onset = task['onset_s'] if task['family'] == 'step' else 0.
            active = native[native[:, 0] >= onset-1e-9]
            good = (abs(active[:, 1]-task['end_m']) <= .002) & (abs(active[:, 2]) <= .01)
            dwell = np.flatnonzero(np.convolve(good.astype(int), np.ones(10, int), 'valid') == 10) if len(good) >= 10 else []
            sign = np.sign(task['end_m']-task['start_m'])
            cases.append(dict(task=case['task']['name'], passed=case['passed'], decisions=len(indices),
                code_counts=counts.tolist(), used_indices=np.flatnonzero(counts).tolist(),
                switches=int(np.count_nonzero(np.diff(indices))), ambiguous_decisions=ambiguous,
                q_at_command_m=float(active[0, 1]) if len(active) else None,
                peak_speed_after_command_m_s=float(abs(active[:, 2]).max()) if len(active) else None,
                overshoot_after_command_m=float(max(0., np.max(sign*(active[:, 1]-task['end_m'])))) if len(active) and sign else None,
                first_200ms_in_band_after_command_s=float(active[dwell[0], 0]-onset) if len(dwell) else None))
        result[split] = dict(used_codes=int(np.count_nonzero(total)), available_codes=len(knots),
                             code_counts=total.tolist(), cases=cases)
    return dict(checkpoint_sha256=meta['checkpoint_sha256'], usage=result,
                note='decoded recorded deterministic evaluation commands; ambiguity is reported, no retraining or code interpolation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('runs/calm_aggregate/upper_study'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = {name: usage(args.root/name) for name in ('expanded50', 'original9')}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
