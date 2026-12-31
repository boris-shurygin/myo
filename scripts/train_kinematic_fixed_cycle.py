"""KS-FIXED-CYCLE-01: one immutable motion code with phase-free imitation."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from myo import vertical_kinematic_fixed_cycle as c
from myo.vertical_acceleration_protocol import PHASES, verify_training_configuration


def write(path, data):
    path = Path(path); temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n'); temporary.replace(path)


def append(path, data):
    with Path(path).open('a') as f:
        f.write(json.dumps(data, allow_nan=False)+'\n')


def compact(panel):
    return {k:v for k,v in panel.items() if k != 'cases'}


class Callback(BaseCallback):
    columns = ('q', 'v', 'q_ref', 'v_ref', 'q_target', 'v_target', 'reward',
               'failed', 'mean_q_target', 'mean_v_target', 'std_q_target',
               'std_v_target', 'start_frame', 'episode_step', 'done')

    def _on_rollout_start(self):
        env = self.model.runtime_env
        self.rows = []
        self.burnin_rows = [[env.episode, env.start_frame, *r] for r in env.burnin_trace]
        self.start, self.step = env.start_frame, env.steps

    def _on_step(self):
        env = self.model.runtime_env
        if env.clip_index != env.reference_index:
            raise RuntimeError('Another reference entered the single-reference rollout')
        info = self.locals['infos'][0]
        # Reset now runs the policy, so its cached distribution can belong to the NEXT episode.
        # Recompute from the actual old observation, without sampling or gradients.
        with torch.no_grad():
            distribution = self.model.policy.get_distribution(self.locals['obs_tensor']).distribution
        mean = c.TARGET_CENTER+(2*distribution.mean.detach().numpy()[0]-1)*c.TARGET_SCALE
        std = 2*c.TARGET_SCALE*distribution.stddev.detach().numpy()[0]
        np.testing.assert_array_equal(self.locals['obs_tensor'][0, 18:].numpy(), env.fixed_raw)
        np.testing.assert_array_equal(info['reference'], env.fixed_raw)
        reward = info['style_reward']-10*info['physical_failure']
        done = bool(self.locals['dones'][0])
        self.rows.append([info['q_m'], info['v_m_s'], info['q_ref_m'], info['v_ref_m_s'],
            *info['target'], reward, info['physical_failure'], *mean, *std,
            self.start, self.step+1, done])
        if done:
            self.burnin_rows.extend([env.episode, env.start_frame, *r] for r in env.burnin_trace)
        self.start, self.step = env.start_frame, env.steps
        return True


def fresh(dataset, lower, identity):
    model, env = c.make_model(dataset, lower, identity)
    actual = verify_training_configuration(model)
    assert model.policy.value_net.settings.normalized
    assert model.policy.mlp_extractor.policy_net[0].in_features == 26
    assert model.policy.action_net.out_features == 4
    assert model.bank_r.shape == (140, 42)
    assert np.unique(model.bank_r, axis=0).shape == (1, 42)
    obs, _ = env.reset(seed=0)
    model._last_obs = obs[None]
    model._last_episode_starts = np.ones(1, dtype=bool)
    model.get_env().envs[0].needs_reset = False
    return model, env, actual


def preflight(output, lower, identity, dataset):
    model, env, actual = fresh(dataset, lower, identity)
    resolved = dict(kind='native_preflight', contract=c.contract(dataset, identity),
                    actual=actual, callback_columns=Callback.columns, reference_columns='nearest-state diagnostic only')
    write(output/'protocol.json', resolved)
    for name in resolved['contract']['sources']:
        target = output/'sources'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((c.ROOT/name).read_bytes())
    oracle = c.evaluate(model, dataset, lower, identity, starts=(140, 175, 210, 245), oracle=True)
    write(output/'oracle.json', oracle)
    if oracle['successes'] != oracle['total'] or oracle['failures']:
        raise RuntimeError('Unchanged frozen lower cannot follow the chosen single reference')
    original = c.parent.SkillEnv(dataset, lower, identity)
    env.reward_evaluator = None  # Physical bridge has no discriminator reward.
    # Compare physical execution under the same constant observation; old timing
    # labels are deliberately not part of this new task.
    original.observation = lambda: np.r_[original.world.state()[0].numpy(), env.fixed_raw].astype(np.float32)
    for start in (140, 175, 205):
        options = dict(clip_index=env.reference_index, start_frame=start)
        records_before = len(model.pending_h)
        env.burnin_predictor = lambda obs: np.array([.4, .6])
        a, _ = env.reset(seed=0, options=options)
        b, _ = original.reset(seed=0, options=options)
        for _ in range(c.BURNIN_STEPS):
            b, *_ = original.step(np.array([.4, .6]))
        assert len(model.pending_h) == records_before
        np.testing.assert_array_equal(env.world.targets, original.world.targets)
        np.testing.assert_array_equal(env.world.history, original.world.history)
        np.testing.assert_array_equal(a, b)
        for action in (np.array([.4, .6]), np.array([.6, .4])):
            a, ra, *_ = env.step(action); b, rb, *_ = original.step(action)
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(env.physical.state(), original.physical.state())
            assert ra == 0.  # No D attached during the bridge; q/v clock is not reward.
    original.close()
    env.close()
    model, env, _ = fresh(dataset, lower, identity)
    initial = c.evaluate(model, dataset, lower, identity)
    model.learn(1024, reset_num_timesteps=False, callback=Callback())  # Genuine D bootstrap.
    assert model.bootstrap_done
    model.learn(1024, reset_num_timesteps=False, callback=Callback())
    c.save(model, env, output/'checkpoint.zip')
    model.learn(1024, reset_num_timesteps=False, callback=Callback())
    expected = dict(policy=c.parameter_hash(model.policy), D=c.parameter_hash(model.discriminator),
                    accepted=model.accepted_steps, D_updates=model.disc_updates, audit=model.last_audit)
    arrays = {key:getattr(model.rollout_buffer, key).copy()
              for key in ('observations', 'actions', 'rewards', 'values', 'advantages', 'returns')}
    physical = env.physical.state().copy()
    snapshot = env.snapshot()
    restored, other, _ = c.load(output/'checkpoint.zip', lower, identity, resume=True)
    restored.learn(1024, reset_num_timesteps=False)  # Independent control without recording.
    assert c.parameter_hash(restored.policy) == expected['policy']
    assert c.parameter_hash(restored.discriminator) == expected['D']
    assert restored.last_audit == expected['audit']
    for key, value in arrays.items():
        np.testing.assert_array_equal(getattr(restored.rollout_buffer, key), value)
    np.testing.assert_array_equal(other.physical.state(), physical)
    assert other.burnin_transitions == snapshot['burnin_transitions']
    assert other.burnin_episodes == snapshot['burnin_episodes']
    assert other.steps == snapshot['steps']
    assert len(model.pending_h) == len(restored.pending_h) == 0
    result = dict(actual=actual, reference=c.REFERENCE, reference_index=env.reference_index,
        oracle=compact(oracle), initial=compact(initial), native_bridge_cases=3,
        exact_next_1024_PPO_D=True, pure_prefix_outside_PPO_D=True, fixed_reference_constant=True,
        burnin_transitions=env.burnin_transitions, burnin_episodes=env.burnin_episodes, recording_does_not_change_native_update=True,
        lower_unchanged=c.parameter_hash(lower.policy) == identity['policy_sha256'],
        **expected)
    write(output/'result.json', result)
    env.close(); other.close()
    print('PREFLIGHT '+json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=c.ROOT/'runs/kinematic_fixed_cycle/KF01/sine1')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1); torch.set_flush_denormal(True)
    args.output.mkdir(parents=True, exist_ok=True)
    lower, identity = c.load_lower(); lower_hash = c.parameter_hash(lower.policy)
    dataset = c.ServoDataset()
    if args.preflight:
        if (args.output/'protocol.json').exists():
            raise FileExistsError('Preserve the previous preflight')
        preflight(args.output, lower, identity, dataset)
        return
    if args.resume:
        model, env, _ = c.load(args.resume, lower, identity, resume=True)
        if model.study.get('stop_reason') not in (None, 'interrupted'):
            raise ValueError('Finished single-reference study requires a protocol revision')
        model.study.update(status='running', stop_reason=None)
    else:
        if (args.output/'protocol.json').exists():
            raise FileExistsError('Use --resume; preserve the run')
        model, env, actual = fresh(dataset, lower, identity)
        resolved = dict(study='KS-FIXED-CYCLE-01', version='1.0', base='PPO-MUSCLE-1.0',
            contract=c.contract(dataset, identity), actual=actual, phases=PHASES,
            reference=c.REFERENCE, reference_index=env.reference_index, fresh=True,
            seed=0, cap=c.CAP, evaluation_interval=8192, patience=4, minimum_phase=32768,
            lower_policy_sha256=lower_hash, python=platform.python_version(),
            callback_columns=Callback.columns, reference_columns='nearest-state diagnostic only, never reward or actor input',
            torch=torch.__version__, numpy=np.__version__, affinity=sorted(os.sched_getaffinity(0)),
            nice=os.nice(0), threads=torch.get_num_threads(), started_utc=datetime.now(timezone.utc).isoformat())
        write(args.output/'protocol.json', resolved)
        for name in resolved['contract']['sources']:
            target = args.output/'sources'/name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((c.ROOT/name).read_bytes())
        initial = c.evaluate(model, dataset, lower, identity)
        monitor = c.Monitor(anchor=initial['mean_profile_mse'])
        model.study = dict(status='running', stop_reason=None, best_rank=[initial['failures'], initial['mean_profile_mse']],
            best_steps=0, monitor=asdict(monitor), events=[], elapsed_s=0.)
        append(args.output/'evaluations.jsonl', initial)
        write(args.output/'best_monitor.json', initial)
        for name in ('initial', 'best', 'last'):
            c.save(model, env, args.output/f'{name}.zip')
        print('INITIAL '+json.dumps(compact(initial)), flush=True)
    monitor = c.Monitor(**model.study['monitor'])
    stop, began, prior = None, time.monotonic(), model.study['elapsed_s']
    try:
        if model.pending_h:
            model.fit_discriminator()
        while stop is None:
            tick = time.monotonic()
            callback = Callback()
            model.learn(1024, reset_num_timesteps=False, callback=callback)
            arrays = {key:getattr(model.rollout_buffer, key)
                      for key in ('observations', 'actions', 'rewards', 'values', 'advantages', 'returns', 'log_probs', 'episode_starts')}
            np.savez_compressed(args.output/f'rollout_{model.num_timesteps:07d}.npz',
                                rows=np.asarray(callback.rows), burnin_rows=np.asarray(callback.burnin_rows), **arrays)
            audit = dict(steps=model.num_timesteps, burnin_transitions=env.burnin_transitions,
                physical_transitions=model.num_timesteps+env.burnin_transitions,
                burnin_episodes=env.burnin_episodes, phase=monitor.phase, lr=float(model.learning_rate),
                concentration=model.concentration, elapsed_s=time.monotonic()-tick,
                raw_V_above100=int((model.rollout_buffer.values > 100).sum()),
                advantage_std=float(model.rollout_buffer.advantages.std()), **model.last_audit)
            append(args.output/'updates.jsonl', audit); print(json.dumps(audit), flush=True)
            if not audit.get('bootstrap_only') and audit['accepted_steps'] == 0:
                model.learning_rate = max(1e-7, float(model.learning_rate)/2)
                model._setup_lr_schedule()
                for group in model.policy.optimizer.param_groups:
                    group['lr'] = model.learning_rate
                model.study['events'].append(dict(kind='whole_rollout_KL_backoff', steps=model.num_timesteps, lr=model.learning_rate))
            if model.num_timesteps % 8192:
                continue
            panel = c.evaluate(model, dataset, lower, identity)
            append(args.output/'evaluations.jsonl', panel)
            previous = monitor.phase
            stop = monitor.observe(model.num_timesteps, panel)
            if previous != monitor.phase:
                c.configure_phase(model, monitor.phase)
                model.study['events'].append(dict(kind='phase', steps=model.num_timesteps,
                    phase=monitor.phase, lr=float(model.learning_rate), concentration=model.concentration))
            if stop is None and model.num_timesteps >= c.CAP:
                stop = 'motor_budget'
            model.study.update(monitor=asdict(monitor), elapsed_s=prior+time.monotonic()-began)
            rank = [panel['failures'], panel['mean_profile_mse']]
            if rank < model.study['best_rank']:
                model.study.update(best_rank=rank, best_steps=model.num_timesteps)
                write(args.output/'best_monitor.json', panel)
                c.save(model, env, args.output/'best.zip')
            write(args.output/'last_monitor.json', panel)
            c.save(model, env, args.output/'last.zip')
            print('EVALUATION '+json.dumps(compact(panel)), flush=True)
    except KeyboardInterrupt:
        stop = 'interrupted'
    except c.WarmupFailure as error:
        stop = 'warmup_failure'
        write(args.output/'failure.json', dict(error=str(error), steps=model.num_timesteps))
    except c.DiscriminatorFailure as error:
        stop = 'discriminator_plateau' if 'plateau' in str(error) else 'discriminator_budget'
        write(args.output/'failure.json', dict(error=str(error), steps=model.num_timesteps))
    except (FloatingPointError, c.RewardGateFailure) as error:
        stop = 'numerical_failure' if isinstance(error, FloatingPointError) else 'reward_gate_failed'
        write(args.output/'failure.json', dict(error=str(error), steps=model.num_timesteps))
    model.study.update(status='complete' if stop in ('success', 'motor_plateau') else 'stopped',
        stop_reason=stop, monitor=asdict(monitor), elapsed_s=prior+time.monotonic()-began)
    assert lower_hash == c.parameter_hash(lower.policy)
    c.save(model, env, args.output/'last.zip'); env.close()
    summary = dict(steps=model.num_timesteps, burnin_transitions=env.burnin_transitions,
        physical_transitions=model.num_timesteps+env.burnin_transitions, burnin_episodes=env.burnin_episodes, accepted=model.accepted_steps, rejected=model.rejected_steps,
        D_updates=model.disc_updates, study=model.study, lower_unchanged=True, final_evaluation_complete=False)
    write(args.output/'summary.json', summary)
    if stop not in ('interrupted', 'numerical_failure', 'warmup_failure'):
        for name in ('best', 'last'):
            selected, other, _ = c.load(args.output/f'{name}.zip', lower, identity)
            result = dict(mean=c.evaluate(selected, dataset, lower, identity),
                extra_start_mean=c.evaluate(selected, dataset, lower, identity, starts=(175, 245)),
                sampled=c.evaluate(selected, dataset, lower, identity, deterministic=False, seeds=range(801, 817)))
            write(args.output/f'{name}_evaluation.json', result)
            other.close()
        summary['final_evaluation_complete'] = True
        write(args.output/'summary.json', summary)
    print('FINAL '+json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
