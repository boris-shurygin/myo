"""Learn task-level selection of a small frozen adversarial code repertoire."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import torch
from stable_baselines3.common.callbacks import BaseCallback

from myo.calm_training_protocol import Progress, protocol_contract
from myo.compact_exploration import configure_exploration
from myo.compact_velocity_reward import adopt_velocity_reward, load_velocity_compact, VelocityCompactEnv, SCHEMA
from myo.train_vertical_hierarchy import backoff_rejected_rollout, configure_gae
from myo.train_vertical_ppo import write_json
from myo.vertical_calm_compact import (CompactEnv, bundle_from_value, make_compact,
    save_compact, load_compact, evaluate_compact)
from myo.vertical_motion_ppo import parameter_hash


def rank(result):
    return result['failures'], -result['passed'], result['scored_rmse_m']


def panel(training, validation):
    result = {}
    for split, r in (('train', training), ('validation', validation)):
        result[split] = dict(passed=r['passed'], total=r['total'], failures=r['failures'],
            moving_passed=sum(c['passed'] for c in r['cases'] if c['task']['family'] != 'hold'),
            mean_position_rmse_mm=r['scored_rmse_m']*1000)
    return result


def restore_monitor(progress, training, validation):
    if 'independent_monitor' in progress:
        monitor = Progress(**copy.deepcopy(progress['independent_monitor']))
    else:
        monitor = Progress()
        for i, row in enumerate(progress['history']):
            monitor.observe(panel(row['train'], row['validation']), initial=i == 0)
    monitor.observe(panel(training, validation), initial=True)
    return monitor


def configure_rollout(model, size):
    if size <= 0 or size % model.batch_size:
        raise ValueError('Complete minibatches required')
    if size == model.n_steps:
        return
    # Called only between complete rollouts, before collecting the next action.
    model.n_steps = size
    model.rollout_buffer = model.rollout_buffer_class(size, model.observation_space, model.action_space,
        device=model.device, gamma=model.gamma, gae_lambda=model.gae_lambda, n_envs=model.n_envs,
        **model.rollout_buffer_kwargs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lower', type=Path, default=Path('runs/calm_value_protocol/stage0/ready.zip'))
    p.add_argument('--resume', type=Path)
    p.add_argument('--stage', type=int, choices=(0, 1), default=0)
    p.add_argument('--learning-rate', type=float)
    p.add_argument('--entropy-coef', type=float)
    p.add_argument('--velocity-scale', type=float, default=.02)
    p.add_argument('--concentration', type=float, help='Optional mean-preserving Beta concentration multiplier')
    p.add_argument('--max-steps', type=int, default=32768, help='Upper decisions; reaching cap is not a plateau')
    p.add_argument('--block', type=int, default=2048)
    p.add_argument('--minimum-steps', type=int, default=32768, help='Minimum new upper decisions before plateau stopping')
    p.add_argument('--rollout-steps', type=int, default=1024)
    p.add_argument('--gae-lambda', type=float, default=.95)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if not 0 <= args.gae_lambda <= 1:
        p.error('GAE lambda must be in[0,1]')
    if args.minimum_steps < 0:
        p.error('Minimum steps must be nonnegative')
    if args.block <= 0 or args.rollout_steps <= 0 or args.block % args.rollout_steps or args.rollout_steps % 128 or args.max_steps <= 0 or args.max_steps % args.block:
        p.error('Use complete 256-decision rollout blocks')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    runner_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if args.resume:
        parent_meta = json.loads(Path(str(args.resume)+'.metadata.json').read_text())
        loader = load_velocity_compact if parent_meta['contract']['schema'] == SCHEMA else load_compact
        model, env, parent = loader(args.resume, resume=True)
        old_hash = hashlib.sha256(Path(__file__).with_name('train_calm_compact_upper_progress.py').read_bytes()).hexdigest()
        coverage_hash = hashlib.sha256(Path(__file__).with_name('train_calm_compact_upper_coverage.py').read_bytes()).hexdigest()
        horizon_hash = hashlib.sha256(Path(__file__).with_name('train_calm_compact_upper_horizon.py').read_bytes()).hexdigest()
        extended_hash = hashlib.sha256(Path(__file__).with_name('train_calm_compact_upper_extended.py').read_bytes()).hexdigest()
        focused_hash = hashlib.sha256(Path(__file__).with_name('train_calm_compact_upper_focused.py').read_bytes()).hexdigest()
        if getattr(model, 'compact_runner_sha256', None) not in (runner_hash, old_hash, coverage_hash, horizon_hash, extended_hash, focused_hash):
            raise ValueError('Explicit runner migration required')
        if getattr(model, 'compact_monitor_sha256', protocol_contract()['source_sha256']) != protocol_contract()['source_sha256']:
            raise ValueError('Progress monitor changed')
        adopted = getattr(model, 'compact_runner_sha256', None) == old_hash
        if env.stage != args.stage:
            if args.stage != env.stage+1 or model.progress.get('confirmations', 0) < 2:
                raise ValueError('Advance only after two full upper-stage gates')
            env.stage = args.stage
            model._last_obs = None
            model.progress = dict(history=[], stale=0, confirmations=0)
        if args.learning_rate is not None:
            model.learning_rate = args.learning_rate
            model._setup_lr_schedule()
    else:
        if args.stage != 0:
            raise ValueError('Fresh upper begins on stage0')
        env = CompactEnv(bundle_from_value(args.lower), stage=0)
        model = make_compact(env, learning_rate=args.learning_rate or 1e-4)
    if args.rollout_steps != model.n_steps:
        model.progress.setdefault('rollout_changes', []).append(dict(steps=model.num_timesteps,
            old=model.n_steps, new=args.rollout_steps, change='same physics/timing/reward; larger on-policy update population'))
        configure_rollout(model, args.rollout_steps)
    if args.gae_lambda != model.gae_lambda:
        model.progress.setdefault('gae_changes', []).append(dict(steps=model.num_timesteps,
            old=model.gae_lambda, new=args.gae_lambda, gamma_unchanged=model.gamma))
        configure_gae(model, args.gae_lambda)
    reward_migration = not isinstance(env, VelocityCompactEnv) or env.velocity_scale_m_s != args.velocity_scale
    adopt_velocity_reward(model, env, args.velocity_scale)
    if reward_migration:
        # Historical reward scores remain in parent reports, not in the new objective monitor.
        model.progress = dict(history=[], stale=0, confirmations=0)
    if args.entropy_coef is not None:
        model.ent_coef = args.entropy_coef
    if args.concentration is not None:
        configure_exploration(model, args.concentration)
    model.last_audit = {}
    initial_accepted_steps = model.accepted_steps
    model.compact_runner_sha256 = runner_hash
    model.compact_monitor_sha256 = protocol_contract()['source_sha256']
    progress = model.progress
    initial_steps = model.num_timesteps
    frozen = parameter_hash(env.executor.policy)
    training = evaluate_compact(model, 'train')
    validation = evaluate_compact(model)
    same_stage = bool(progress['history']) and not reward_migration
    monitor = restore_monitor(progress, training, validation)
    progress['independent_monitor'] = monitor.state()
    if args.resume and adopted:
        progress.setdefault('monitor_migrations', []).append(dict(steps=initial_steps,
            reason='explicit larger rollout; independent monitor preserved'))
    if 'best_key' not in progress:
        progress.update(best_key=list(rank(validation)), anchor=list(rank(validation)),
                        best_steps=model.num_timesteps, best_validation=validation)
    save_compact(model, env, args.output/'initial.zip')
    if same_stage:
        parent_best = args.resume if progress['best_steps'] == initial_steps else args.resume.parent/'best.zip'
        meta = json.loads(Path(str(parent_best)+'.metadata.json').read_text())
        if (meta['trained_steps'] != progress['best_steps'] or meta['contract'] != env.contract()
                or meta['checkpoint_sha256'] != hashlib.sha256(parent_best.read_bytes()).hexdigest()):
            raise ValueError('Previous best identity mismatch')
        shutil.copyfile(parent_best, args.output/'best.zip')
        shutil.copyfile(Path(str(parent_best)+'.metadata.json'), args.output/'best.zip.metadata.json')
    else:
        save_compact(model, env, args.output/'best.zip')
    summary = dict(status='running', stage=env.stage, initial_steps=initial_steps,
        initial_train=training, initial_validation=validation, learning_rate=model.learning_rate,
        lower_sha256=model.executor_bundle['parent_sha256'], lower_weights_sha256=frozen,
        runner_sha256=runner_hash, progress=progress, updates=[],
        upper_dt_s=env.upper_repeat*.02, lower_dt_s=.02, maximum_additional_upper_steps=args.max_steps,
        cpu_affinity=sorted(os.sched_getaffinity(0)), torch_threads=torch.get_num_threads(),
        objective='same task q/v reward; velocity scale explicitly changed; lower immutable; no D',
        velocity_scale_m_s=env.velocity_scale_m_s,
        gamma=model.gamma, gae_lambda=model.gae_lambda, normalized_value=True, n_steps=model.n_steps,
        initial_accepted_steps=initial_accepted_steps, minimum_new_steps=args.minimum_steps,
        concentration_multiplier=getattr(model.policy, 'concentration_multiplier', 1.),
        entropy_coefficient=model.ent_coef,
        chart=model.executor_bundle['chart'])
    started = time.monotonic()
    stop = 'step_cap'

    class Audit(BaseCallback):
        def _on_step(self):
            return True

        def _on_rollout_start(self):
            if model.last_audit:
                if not summary['updates'] or summary['updates'][-1]['steps'] != model.num_timesteps:
                    summary['updates'].append(dict(steps=model.num_timesteps, **model.last_audit))
                backoff_rejected_rollout(model, progress)

    print(f'initial train={training["passed"]}/{training["total"]} dev={validation["passed"]}/{validation["total"]}', flush=True)
    write_json(args.output/'summary.json', summary)
    for _ in range(args.max_steps//args.block):
        model.learn(args.block, reset_num_timesteps=False, callback=Audit())
        if not summary['updates'] or summary['updates'][-1]['steps'] != model.num_timesteps:
            summary['updates'].append(dict(steps=model.num_timesteps, **model.last_audit))
        assert parameter_hash(env.executor.policy) == frozen
        training = evaluate_compact(model, 'train')
        validation = evaluate_compact(model)
        key = rank(validation)
        improved = key < tuple(progress['best_key'])
        if improved:
            progress.update(best_key=list(key), best_steps=model.num_timesteps, best_validation=validation)
        monitor.observe(panel(training, validation))
        progress['stale'] = monitor.stale
        progress['confirmations'] = monitor.ready_streak
        progress['independent_monitor'] = monitor.state()
        progress['history'].append(dict(steps=model.num_timesteps, train=training, validation=validation))
        if improved:
            save_compact(model, env, args.output/'best.zip')
        save_compact(model, env, args.output/'last.zip')
        summary.update(trained_steps=model.num_timesteps, elapsed_s=time.monotonic()-started,
                       lower_control_steps_added=(model.num_timesteps-initial_steps)*env.upper_repeat,
                       current_learning_rate=model.learning_rate)
        write_json(args.output/'summary.json', summary)
        print(f'steps={model.num_timesteps} train={training["passed"]}/{training["total"]} '
              f'dev={validation["passed"]}/{validation["total"]} rmse={validation["scored_rmse_m"]*1000:.3f}mm '
              f'stale={progress["stale"]} lr={model.learning_rate:g} elapsed={time.monotonic()-started:.1f}s', flush=True)
        if progress['confirmations'] >= 2:
            stop = 'ready_twice'
            save_compact(model, env, args.output/'ready.zip')
            break
        if model.num_timesteps-initial_steps >= args.minimum_steps and progress['stale'] >= 4:
            stop = 'train_development_plateau'
            break
    summary.update(status='complete', stop_reason=stop, trained_steps=model.num_timesteps,
                   elapsed_s=time.monotonic()-started, accepted_steps_added=model.accepted_steps-initial_accepted_steps, lower_weights_unchanged=parameter_hash(env.executor.policy) == frozen)
    write_json(args.output/'summary.json', summary)
    model.get_env().close()


if __name__ == '__main__':
    main()
