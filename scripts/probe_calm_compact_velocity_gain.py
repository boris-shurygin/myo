"""Train-only feasibility probes of manual goal-velocity gains; not PPO training."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from myo.compact_velocity_reward import load_velocity_compact
from myo.train_vertical_ppo import write_json
from myo.vertical_calm_compact import CompactEnv, compact_tasks
from myo.vertical_motion_ppo import parameter_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gains', type=float, nargs='+', default=(1., 1.25, 1.5, 2., 3.))
    args = p.parse_args(); torch.set_num_threads(1)
    if not all(np.isfinite(g) and g > 0 for g in args.gains):
        p.error('Positive finite gains required')
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output/'controller.zip'
    shutil.copyfile(args.controller, path)
    shutil.copyfile(Path(str(args.controller)+'.metadata.json'), Path(str(path)+'.metadata.json'))
    model, original, metadata = load_velocity_compact(path)
    env = CompactEnv(model.executor_bundle, stage=1)
    before = parameter_hash(model.policy), parameter_hash(env.executor.policy)
    results = []
    for gain in args.gains:
        cases = []
        for task in compact_tasks('train', 1)[8:]:
            obs, _ = env.reset(options={'task': asdict(task)})
            rows = []
            while not env.done:
                x = obs.copy(); x[-1] *= gain
                action, _ = model.predict(x, deterministic=True)
                obs, _, failed, _, info = env.step(action)
                rows.extend(info['lower_samples'])
            a = np.asarray(rows); valid = a[:, 0] >= .4
            good = (abs(a[:, 1]-a[:, 3]) <= .002) & (abs(a[:, 2]-a[:, 4]) <= .01)
            cases.append(dict(task=asdict(task), passed=bool(not failed and good[valid].mean() >= .9),
                in_tolerance=float(good[valid].mean()), failed=bool(failed), samples=a.tolist(),
                scored_rmse_m=float(np.sqrt(np.mean((a[valid, 1]-a[valid, 3])**2)))))
        result = dict(velocity_input_gain=gain, passed=sum(c['passed'] for c in cases), cases=cases)
        results.append(result)
        print('gain', gain, 'train motion', result['passed'], '/6',
              [(c['task']['family'], round(c['in_tolerance'], 3)) for c in cases[-2:]], flush=True)
    assert before == (parameter_hash(model.policy), parameter_hash(env.executor.policy))
    write_json(args.output/'summary.json', dict(checkpoint_sha256=metadata['checkpoint_sha256'],
        results=results, split='train only', training_updates=0, weights_unchanged=True,
        method='Manual causal input transform v_ref*=gain before deterministic upper prediction; original goal used for scoring.',
        caveat='This is a family of hand-modified controllers, not a newly learned PPO policy or proof of impossibility. '
               'The lower/code/physics are unchanged; positive full-task success witnesses feasibility.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    env.close(); original.close()


if __name__ == '__main__':
    main()
