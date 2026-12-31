"""Measure strong-command probability on the learned mean policy's hard steps."""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.special import betainc
import torch

from myo.compact_velocity_reward import load_velocity_compact, VelocityCompactEnv
from myo.train_vertical_ppo import write_json
from myo.vertical_calm_compact import compact_tasks
from myo.vertical_motion_ppo import parameter_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    model, original, meta = load_velocity_compact(args.controller)
    before = parameter_hash(model.policy), parameter_hash(original.executor.policy)
    cases = []
    for split in ('train', 'validation'):
        task = compact_tasks(split, 0)[-1]
        env = VelocityCompactEnv(model.executor_bundle, 0, split,
            velocity_scale_m_s=original.velocity_scale_m_s)
        obs, _ = env.reset(options={'task': asdict(task)})
        rows = []
        while env.physical.time < 1.4-1e-9:
            tensor, _ = model.policy.obs_to_tensor(obs)
            with torch.no_grad():
                d = model.policy.get_distribution(tensor).distribution
                alpha, beta = float(d.concentration1.item()), float(d.concentration0.item())
                mean, std = float(d.mean.item()), float(d.stddev.item())
            rows.append(dict(time_s=env.physical.time, mean=mean, std=std,
                alpha=alpha, beta=beta,
                probability_below_0_1=float(betainc(alpha, beta, .1)),
                probability_below_0_2=float(betainc(alpha, beta, .2))))
            obs, _, failed, _, _ = env.step([mean])
            if failed:
                raise RuntimeError('Unexpected physical failure in mean-policy audit')
        active = [r for r in rows if r['time_s']+1e-9 >= task.onset_s]
        summary = {key: dict(min=min(r[key] for r in active),
                            mean=float(np.mean([r[key] for r in active])),
                            max=max(r[key] for r in active))
                   for key in ('mean', 'std', 'probability_below_0_1', 'probability_below_0_2')}
        cases.append(dict(task=asdict(task), interval_s=[task.onset_s, 1.4],
                          rows=rows, summary=summary))
        env.close()
    assert before == (parameter_hash(model.policy), parameter_hash(original.executor.policy))
    write_json(args.output/'summary.json', dict(checkpoint_sha256=meta['checkpoint_sha256'],
        cases=cases, weights_unchanged=True, training_updates=0,
        caveat='Conditional Beta CDF at states visited by deterministic mean execution. '
               'These are not probabilities of complete alternative trajectories. '
               'Witness edge commands are sufficient, not proven necessary. No final test.'))
    print([(c['task']['name'], c['summary']) for c in cases], flush=True)
    original.close()


if __name__ == '__main__':
    main()
