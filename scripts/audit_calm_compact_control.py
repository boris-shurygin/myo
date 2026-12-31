"""Common-state goal sensitivity and frozen upper exploration coverage."""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm_compact import CompactEnv, load_compact
from myo.vertical_hierarchy import Task
from myo.vertical_motion_ppo import parameter_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    model, original, meta = load_compact(args.controller)
    hashes = parameter_hash(model.policy), parameter_hash(original.executor.policy)
    env = CompactEnv(model.executor_bundle)
    sensitivity = []
    for position in (-.006, 0., .006):
        env.reset(options={'task': asdict(Task('common', 'hold', position, position))})
        for goal in (-.006, 0., .006):
            env.motion = Task('goal', 'hold', goal, goal)
            obs = torch.tensor(env.observation()[None])
            with torch.no_grad():
                d = model.policy.get_distribution(obs).distribution
            sensitivity.append(dict(position_m=position, goal_m=goal,
                                    mean=float(d.mean[0, 0]), std=float(d.stddev[0, 0])))
    cases = []
    traces = {}
    for target in (-.006, .006):
        for mean in (True, False):
            for seed in range(4 if not mean else 1):
                torch.manual_seed(130000+seed)
                env.reset(options={'task': asdict(Task('goal', 'step', 0., target))})
                rows = []
                while not env.done:
                    action, _ = model.predict(env.observation(), deterministic=mean)
                    _, _, failed, _, info = env.step(action)
                    rows.extend([row+[float(action[0])] for row in info['lower_samples']])
                a = np.array(rows)
                cases.append(dict(target_m=target, mean=mean, seed=seed, failed=bool(failed),
                                  min_m=float(a[:, 1].min()), max_m=float(a[:, 1].max()),
                                  final_m=float(a[-1, 1]), coordinate_std=float(a[::5, -1].std()),
                                  in_tolerance=float((abs(a[a[:, 0] >= 1.4, 1]-target) <= .002).mean())))
                traces[str(len(cases)-1)] = a
    assert hashes == (parameter_hash(model.policy), parameter_hash(original.executor.policy))
    write_json(args.output/'summary.json', dict(checkpoint_sha256=meta['checkpoint_sha256'], sensitivity=sensitivity,
                                               cases=cases, weights_unchanged=True, training_updates=0))
    np.savez_compressed(args.output/'traces.npz', **traces)
    env.close(); original.close()


if __name__ == '__main__':
    main()
