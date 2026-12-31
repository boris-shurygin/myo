"""Matched upper PPO: actual previous chart coordinate versus a zero channel."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from myo.calm_training_protocol import Progress
from myo.compact_code_history import migrate, evaluate_history, load_history
from myo.compact_temporal_exploration import score
from myo.train_vertical_hierarchy import backoff_rejected_rollout
from myo.train_vertical_ppo import write_json
from myo.vertical_calm_compact import save_compact, compact_tasks
from myo.vertical_motion_ppo import parameter_hash
from train_calm_compact_upper_velocity import panel, rank


def train(args, enabled):
    directory = args.output/('history' if enabled else 'control')
    directory.mkdir()
    model, env = migrate(args.controller, history_enabled=enabled)
    initial_weights = parameter_hash(model.policy)
    model.learning_rate = args.learning_rate
    model._setup_lr_schedule()
    frozen = parameter_hash(env.executor.policy)
    start_steps, accepted = model.num_timesteps, model.accepted_steps
    initial = {s: evaluate_history(model, s) for s in ('train', 'validation')}
    monitor = Progress(); monitor.observe(panel(initial['train'], initial['validation']), initial=True)
    progress = model.progress
    best = rank(initial['validation'])
    best_steps = start_steps
    summary = dict(status='running', history_enabled=enabled, parent=model.history_parent,
        initial_steps=start_steps, initial=initial, learning_rate=args.learning_rate,
        minimum_new_steps=args.minimum_steps, maximum_new_steps=args.max_steps,
        cpu_affinity=sorted(os.sched_getaffinity(0)), torch_threads=torch.get_num_threads(),
        initial_upper_sha256=initial_weights, initial_lower_sha256=frozen,
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        gamma=model.gamma, gae_lambda=model.gae_lambda, n_steps=model.n_steps,
        batch_size=model.batch_size, n_epochs=model.n_epochs, ent_coef=model.ent_coef,
        concentration=model.policy.concentration_multiplier,
        normalized_value=True, no_external_probe=True, periods_unchanged=True,
        reward_gate_unchanged=True, episodes=[], updates=[], history=[])
    save_compact(model, env, directory/'initial.zip')
    save_compact(model, env, directory/'best.zip')
    (directory/'rollouts').mkdir()

    class Audit(BaseCallback):
        def __init__(self):
            super().__init__()
            self.rows = []

        def _on_step(self):
            for done, info in zip(self.locals['dones'], self.locals['infos'], strict=True):
                self.rows.extend(info['lower_samples'])
                if done:
                    # DummyVecEnv has already reset env.motion at this point.
                    result = score(self.task, self.rows, bool(info.get('physical_failure', False)))
                    result['upper_step'] = model.num_timesteps
                    summary['episodes'].append(result)
                    with (directory/'episodes.jsonl').open('a') as f:
                        f.write(json.dumps(result, allow_nan=False)+'\n')
                    self.rows = []
                    self.task = env.motion
            return True

        def _on_rollout_start(self):
            if not self.rows:
                self.task = env.motion
            if model.last_audit:
                summary['updates'].append(dict(steps=model.num_timesteps, **model.last_audit))
                backoff_rejected_rollout(model, progress)

        def _on_rollout_end(self):
            b = model.rollout_buffer
            np.savez_compressed(directory/'rollouts'/f'{model.num_timesteps}.npz',
                observations=b.observations, actions=b.actions, advantages=b.advantages,
                returns=b.returns, values=b.values, log_probs=b.log_probs,
                rewards=b.rewards, episode_starts=b.episode_starts)

    started = time.monotonic(); stop = 'step_cap'; callback = Audit()
    print(directory.name, 'initial', panel(initial['train'], initial['validation']), flush=True)
    write_json(directory/'summary.json', summary)
    while model.num_timesteps-start_steps < args.max_steps:
        model.learn(2048, reset_num_timesteps=False, callback=callback)
        assert parameter_hash(env.executor.policy) == frozen
        results = {s: evaluate_history(model, s) for s in ('train', 'validation')}
        monitor.observe(panel(results['train'], results['validation']))
        progress.update(stale=monitor.stale, confirmations=monitor.ready_streak,
                        independent_monitor=monitor.state())
        row = dict(steps=model.num_timesteps, **results)
        progress['history'].append(row); summary['history'].append(row)
        if rank(results['validation']) < best:
            best = rank(results['validation']); best_steps = model.num_timesteps
            save_compact(model, env, directory/'best.zip')
        save_compact(model, env, directory/'last.zip')
        hard = [e for e in summary['episodes'] if e['task']['name'] == compact_tasks('train', 0)[-1].name]
        summary.update(trained_steps=model.num_timesteps, new_steps=model.num_timesteps-start_steps,
            best_steps=best_steps, elapsed_s=time.monotonic()-started,
            accepted_updates_added=model.accepted_steps-accepted, current_learning_rate=model.learning_rate,
            successful_large_down=sum(e['passed'] for e in hard), large_down_episodes=len(hard),
            stale=monitor.stale, ready_streak=monitor.ready_streak)
        write_json(directory/'summary.json', summary)
        print(directory.name, 'new', summary['new_steps'], 'train', results['train']['passed'],
              'dev', results['validation']['passed'], 'dev_mm', round(results['validation']['scored_rmse_m']*1000, 4),
              'down', summary['successful_large_down'], '/', len(hard),
              'stale', monitor.stale, 'elapsed', round(time.monotonic()-started, 1), flush=True)
        if monitor.ready_streak >= 2:
            stop = 'ready_twice'; save_compact(model, env, directory/'ready.zip'); break
        if summary['new_steps'] >= args.minimum_steps and monitor.stale >= 4:
            stop = 'train_development_plateau'; break
    summary.update(status='complete', stop_reason=stop,
        lower_weights_unchanged=parameter_hash(env.executor.policy) == frozen,
        elapsed_s=time.monotonic()-started)
    # Include the last update audit exactly once; next rollout callback never runs.
    if model.last_audit:
        summary['updates'].append(dict(steps=model.num_timesteps, **model.last_audit))
    model.get_env().close()
    return verify(directory, summary)


def write_verification_report(path, verification):
    # Native rows include float32 muscle commands. Only diagnostic numbers are
    # converted here; checkpoint serialization and PPO data stay unchanged.
    write_json(path, json.loads(json.dumps(verification, default=lambda x: x.item())))


def verify(directory, summary):
    """Re-export physical diagnostics without repeating any PPO update."""
    verification = {}
    for name in ('best', 'last'):
        restored, restored_env, metadata = load_history(directory/f'{name}.zip')
        before = parameter_hash(restored.policy)
        actual = {s: evaluate_history(restored, s, samples=True) for s in ('train', 'validation')}
        masked = {s: evaluate_history(restored, s, mask_history=True) for s in ('train', 'validation')}
        assert parameter_hash(restored.policy) == before
        expected = summary['initial'] if metadata['trained_steps'] == summary['initial_steps'] else next(
            r for r in summary['history'] if r['steps'] == metadata['trained_steps'])
        for split in actual:
            assert actual[split]['passed'] == expected[split]['passed']
            assert actual[split]['scored_rmse_m'] == expected[split]['scored_rmse_m']
        verification[name] = dict(steps=metadata['trained_steps'], actual=actual, masked=masked,
                                  weights_unchanged=True)
        restored.get_env().close()
    write_verification_report(directory/'verification.json', verification)
    summary['strict_reload_verified'] = True
    write_json(directory/'summary.json', summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mode', choices=('history', 'control', 'both'), default='both')
    p.add_argument('--verify-only', action='store_true', help='Re-export completed diagnostics, no learning')
    p.add_argument('--learning-rate', type=float, default=1e-5)
    p.add_argument('--max-steps', type=int, default=65536)
    p.add_argument('--minimum-steps', type=int, default=32768)
    args = p.parse_args()
    if args.max_steps <= 0 or args.max_steps % 2048 or args.minimum_steps < 0:
        p.error('Complete2048-decision blocks and nonnegative minimum required')
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in ('history', 'control'):
        path = args.output/name/'summary.json'
        if path.exists():
            results[name] = json.loads(path.read_text())
    if args.verify_only:
        for name, result in results.items():
            if result['new_steps'] < args.minimum_steps or result['stale'] < 4:
                raise ValueError('Report recovery requires a completed plateau, not an active run')
            result.update(status='complete', stop_reason='train_development_plateau',
                          report_recovery='NumPy scalar export; no PPO/checkpoint changes')
            last, _, _ = load_history(args.output/name/'last.zip')
            if not result['updates'] or result['updates'][-1]['steps'] != last.num_timesteps:
                result['updates'].append(dict(steps=last.num_timesteps, **last.last_audit))
            result['lower_weights_unchanged'] = parameter_hash(last.get_env().envs[0].unwrapped.executor.policy) == result['initial_lower_sha256']
            last.get_env().close()
            verify(args.output/name, result)
        write_json(args.output/'summary.json', results)
        return
    for enabled in ((True, False) if args.mode == 'both' else (args.mode == 'history',)):
        result = train(args, enabled)
        results['history' if enabled else 'control'] = result
        write_json(args.output/'summary.json', results)
    if len(results) == 2:
        assert results['history']['initial_upper_sha256'] == results['control']['initial_upper_sha256']
        for split in ('train', 'validation'):
            assert results['history']['initial'][split] == results['control']['initial'][split]


if __name__ == '__main__':
    main()
