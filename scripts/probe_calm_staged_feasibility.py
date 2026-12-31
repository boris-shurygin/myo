"""One untuned causal code-level regulator: a positive feasibility witness only."""
import argparse
from dataclasses import asdict
from pathlib import Path
import time

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm_compact import CompactEnv, compact_tasks
from myo.compact_velocity_reward import load_velocity_compact as load_compact
from myo.vertical_motion_ppo import parameter_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, default=Path('runs/calm_staged_upper/position_focused/best.zip'))
    p.add_argument('--chart-audit', type=Path, default=Path('runs/calm_staged_upper/chart/summary.json'))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    model, original, meta = load_compact(args.controller)
    import json
    chart = json.loads(args.chart_audit.read_text())
    if chart['parent_sha256'] != model.executor_bundle['parent_sha256']:
        raise ValueError('Physical calibration belongs to a different lower')
    entries = [c for c in chart['cases'] if c['start_m'] == 0.]
    positions = np.array([c['final_m'] for c in entries])
    coordinates = np.array([c['coordinate'] for c in entries])
    if not np.all(np.diff(positions) > 0):
        raise ValueError('Monotonic observed chart branch required')
    env = CompactEnv(model.executor_bundle, stage=1)
    before = parameter_hash(env.executor.policy)
    started = time.monotonic(); results = {}; traces = {}
    for split in ('train', 'validation'):
        cases = []
        for task in compact_tasks(split, 1):
            env.reset(options={'task': asdict(task)})
            rows = []
            while not env.done:
                target, velocity = env.motion.reference(env.physical.time)
                equivalent = target+.7*velocity+(target-env.physical.position)-.2*env.physical.velocity
                coordinate = np.interp(equivalent, positions, coordinates)
                _, _, failed, _, info = env.step([coordinate])
                rows.extend([row+[float(coordinate)] for row in info['lower_samples']])
            a = np.asarray(rows)
            valid = a[:, 0] >= (task.onset_s+1. if task.family == 'step' else .4)
            good = (abs(a[:, 1]-a[:, 3]) <= .002) & (abs(a[:, 2]-a[:, 4]) <= .01)
            cases.append(dict(task=asdict(task), failed=bool(failed), passed=bool(not failed and good[valid].mean() >= .9),
                              scored_rmse_m=float(np.sqrt(np.mean((a[valid, 1]-a[valid, 3])**2))),
                              in_tolerance=float(good[valid].mean())))
            traces[f'{split}_{task.name}'] = a
        results[split] = dict(passed=sum(c['passed'] for c in cases), total=len(cases), cases=cases,
                             scored_rmse_m=float(np.mean([c['scored_rmse_m'] for c in cases])))
    assert before == parameter_hash(env.executor.policy)
    write_json(args.output/'summary.json', dict(results=results, upper_type='algorithmic feasibility witness, not learned policy',
        coefficients=dict(velocity_feedforward_s=.7, position_error_gain=1., velocity_feedback_s=.2),
        calibration='inverse observed q at2s vs code; q0 train-chart audit only; monotonic full0..1 branch',
        causal=True, training_updates=0, lower_weights_unchanged=True, elapsed_s=time.monotonic()-started,
        episodes=28, native_commands=sum(map(len, traces.values())), parent_sha256=meta['checkpoint_sha256'],
        caveat='Single untuned regulator: success proves feasibility; failure does not prove impossibility. No final test used.'))
    np.savez_compressed(args.output/'traces.npz', **traces)
    print({s: (r['passed'], r['total'], r['scored_rmse_m']*1000) for s, r in results.items()}, flush=True)
    env.close(); original.close()


if __name__ == '__main__':
    main()
