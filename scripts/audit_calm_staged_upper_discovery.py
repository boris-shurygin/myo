"""Frozen sampled rollouts: discovery availability, not evidence of PPO retention."""
import argparse
from pathlib import Path
import random

import numpy as np
import torch

from myo.compact_velocity_reward import load_velocity_compact
from myo.train_vertical_ppo import write_json
from myo.vertical_calm_compact import compact_tasks, evaluate_compact
from myo.vertical_motion_ppo import parameter_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--constant', type=Path, required=True)
    p.add_argument('--conditional', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--repetitions', type=int, default=8)
    args = p.parse_args(); torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    tasks = (compact_tasks('train', 0)[-1], compact_tasks('validation', 0)[-1])
    results = {}; identity = None; traces = {}
    for name, path in (('constant', args.constant), ('conditional', args.conditional)):
        model, env, meta = load_velocity_compact(path)
        before = parameter_hash(model.policy), parameter_hash(env.executor.policy)
        if identity is not None and before != identity:
            raise ValueError('Discovery comparison requires identical learned parameters')
        identity = before
        original = model.predict
        def sampled(observation, **kwargs):
            return original(observation, deterministic=False)
        model.predict = sampled
        records = []
        for seed in range(9000, 9000+args.repetitions):
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            panel = evaluate_compact(model, task_list=tasks, samples=True)
            for c in panel['cases']:
                rows = c.pop('samples')
                key = f'{name}_{c["task"]["name"]}'
                if c['passed'] and key not in traces:
                    traces[key] = np.asarray(rows)
            records.append(dict(seed=seed, **panel))
        model.predict = original
        assert before == (parameter_hash(model.policy), parameter_hash(env.executor.policy))
        results[name] = dict(checkpoint_sha256=meta['checkpoint_sha256'], records=records,
            per_task={t.name: dict(passed=sum(c['passed'] for r in records for c in r['cases']
                                             if c['task']['name'] == t.name), total=args.repetitions)
                      for t in tasks})
        env.close()
    write_json(args.output/'summary.json', dict(results=results, weights_unchanged=True,
        training_updates=0, upper_weights_sha256=identity[0], lower_weights_sha256=identity[1],
        caveat='Frozen post-training probes with fixed evaluation seeds, not training-seed selection. '
               'Success here does not prove such trajectories occurred or were reinforced in training. '
               'No final test; same learned weights, different conditional exploration laws.'))
    np.savez_compressed(args.output/'first_successes.npz', **traces)
    print({name: r['per_task'] for name, r in results.items()}, flush=True)


if __name__ == '__main__':
    main()
