"""Final native checks of a selected compact hierarchy, without policy updates."""
import argparse
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.compact_velocity_reward import SCHEMA, load_velocity_compact
from myo.vertical_calm_compact import load_compact, evaluate_compact
from myo.vertical_hierarchy import Task
from myo.vertical_motion_ppo import parameter_hash


def add_metrics(result):
    for c in result['cases']:
        a = np.asarray(c['samples'])
        task = c['task']
        if task['family'] == 'step':
            good = (abs(a[:, 1]-a[:, 3]) <= .002) & (abs(a[:, 2]-a[:, 4]) <= .01)
            bad = a[(a[:, 0] >= task['onset_s']) & ~good, 0]
            c['settling_after_onset_s'] = float(max(0., bad[-1]+.02-task['onset_s'])) if len(bad) else 0.
            if not good[-1]:
                c['settling_after_onset_s'] = None
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = json.loads(Path(str(args.controller)+'.metadata.json').read_text())
    loader = load_velocity_compact if metadata['contract']['schema'] == SCHEMA else load_compact
    model, env, meta = loader(args.controller)
    before = parameter_hash(model.policy), parameter_hash(env.executor.policy)
    started = time.monotonic()
    results = {}
    # The selected identity is written before reading any final-test outcomes.
    write_json(args.output/'selection.json', dict(checkpoint_sha256=meta['checkpoint_sha256'],
        trained_steps=model.num_timesteps, selection='completed train/development selection; no further updates',
        tests=['train', 'validation', 'test', 'validation12s', 'pulse+0.25N', 'pulse-0.25N', 'cross_start']))
    for split in ('train', 'validation', 'test'):
        results[split] = add_metrics(evaluate_compact(model, split, samples=True))
        print(split, results[split]['passed'], '/', results[split]['total'], flush=True)
    duration = env.episode_seconds
    env.episode_seconds = 12.
    try:
        results['validation_12s'] = add_metrics(evaluate_compact(model, samples=True))
    finally:
        env.episode_seconds = duration
    for force in (-.25, .25):
        results[f'pulse_{force:+g}N'] = add_metrics(evaluate_compact(model, samples=True, pulse_N=force))
    cross = tuple(Task(f'cross_{start:g}_{goal:g}', 'step', start, goal, onset_s=0.)
                  for start in (-.006, 0., .006) for goal in (-.005, 0., .005))
    results['cross_start'] = add_metrics(evaluate_compact(model, samples=True, task_list=cross))
    assert before == (parameter_hash(model.policy), parameter_hash(env.executor.policy))
    report = dict(checkpoint_sha256=meta['checkpoint_sha256'], lower_sha256=model.executor_bundle['parent_sha256'],
                  lower_policy_sha256=before[1], upper_policy_sha256=before[0], trained_steps=model.num_timesteps,
                  stage=env.stage, evaluations=results, weights_unchanged=True, training_updates=0,
                  elapsed_s=time.monotonic()-started, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  episodes=sum(r['total'] for r in results.values()),
                  native_commands=sum(len(c['samples']) for r in results.values() for c in r['cases']))
    write_json(args.output/'summary.json', report)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        moving = [c for c in results['test']['cases'] if c['task']['family'] in
                  ('reach', 'sine', 'oscillate', 'fast_up', 'slow_up')]
        if not moving:
            moving = results['test']['cases'][-6:]
        if moving:
            fig, axes = plt.subplots(3, 2, figsize=(11, 9), sharex=True)
            for ax, c in zip(axes.flat, moving, strict=True):
                a = np.asarray(c['samples'])
                ax.fill_between(a[:, 0], a[:, 3]*1000-2, a[:, 3]*1000+2, alpha=.12)
                ax.plot(a[:, 0], a[:, 3]*1000, '--', label='Reference')
                ax.plot(a[:, 0], a[:, 1]*1000, label='Hierarchy')
                ax.set_title(c['task']['name']); ax.set_ylabel('Position (mm)'); ax.grid(alpha=.3)
            axes[0, 0].legend()
            for ax in axes[-1]:
                ax.set_xlabel('Time (s)')
            fig.tight_layout(); fig.savefig(args.output/'test_trajectories.png', dpi=150); plt.close(fig)
    except ModuleNotFoundError as exc:
        if exc.name != 'matplotlib':
            raise
        print('Optional plotting skipped: matplotlib is not installed; native results are saved.', flush=True)
    finally:
        env.close()
    print({k: (r['passed'], r['total'], round(r['scored_rmse_m']*1000, 3)) for k, r in results.items()}, flush=True)


if __name__ == '__main__':
    main()
