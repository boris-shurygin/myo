"""Native development trajectories: separate phase lag, bias and amplitude."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from myo.compact_velocity_reward import SCHEMA, load_velocity_compact
from myo.train_vertical_ppo import write_json
from myo.vertical_calm_compact import compact_tasks, evaluate_compact, load_compact
from myo.vertical_hierarchy import Task
from myo.vertical_motion_ppo import parameter_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output/'controller.zip'
    shutil.copyfile(args.controller, path)
    shutil.copyfile(Path(str(args.controller)+'.metadata.json'), Path(str(path)+'.metadata.json'))
    meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    loader = load_velocity_compact if meta['contract']['schema'] == SCHEMA else load_compact
    model, env, meta = loader(path)
    before = parameter_hash(model.policy), parameter_hash(env.executor.policy)
    result = evaluate_compact(model, samples=True, task_list=compact_tasks('validation', 1)[8:])
    for case in result['cases']:
        a = np.asarray(case['samples']); task = Task(**case['task'])
        # Identical interior times for every delay, avoiding unequal-overlap bias.
        valid = (a[:, 0] >= 1.3) & (a[:, 0] <= 5.1)
        t, q = a[valid, 0], a[valid, 1]
        scores = []
        for lag in np.linspace(-.8, .8, 81):
            reference = np.array([task.reference(time-lag)[0] for time in t])
            error = q-reference
            scores.append((float(np.mean((error-error.mean())**2)), float(lag), float(error.mean())))
        mse, lag, bias = min(scores)
        active = a[:, 0] >= .4
        case['shape_lag_s'] = lag
        case['lag_aligned_demeaned_rmse_m'] = float(np.sqrt(mse))
        case['lag_aligned_bias_m'] = bias
        case['amplitude_ratio'] = float(np.ptp(a[active, 1])/np.ptp(a[active, 3]))
        print(task.name, 'lag', round(lag, 2), 'amplitude', round(case['amplitude_ratio'], 2),
              'rmse_mm', round(case['scored_rmse_m']*1000, 3), flush=True)
    assert before == (parameter_hash(model.policy), parameter_hash(env.executor.policy))
    write_json(args.output/'summary.json', dict(checkpoint_sha256=meta['checkpoint_sha256'],
        result=result, updates=0, weights_unchanged=True, split='validation',
        native_commands=sum(len(c['samples']) for c in result['cases']),
        method='Best demeaned shape alignment over -0.8..+0.8s, common interior1.3..5.1s.',
        caveat='Fitted tracking phase offset is not the motor transport delay; amplitude and bias remain separate.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    env.close()


if __name__ == '__main__':
    main()
