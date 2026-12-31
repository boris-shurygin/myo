"""KS-FIXED-DIRECT-01: one constant motion code and direct q/v rewards."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch

from myo import vertical_kinematic_fixed_direct as c
from myo.vertical_acceleration_protocol import PHASES, verify_training_configuration
from stable_baselines3.common.callbacks import BaseCallback
from scripts.train_kinematic_fixed_cycle import write, append, compact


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
        reward = info['tracking_reward']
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
    assert all(not p.requires_grad for p in model.policy.mlp_extractor.encoder.parameters())
    quality = model.discriminator_quality()
    if not quality['ready']:
        raise c.RewardGateFailure('Imported D failed initial QA: '+json.dumps(quality))
    obs, _ = env.reset(seed=0)
    model._last_obs = obs[None]
    model._last_episode_starts = np.ones(1, dtype=bool)
    model.get_env().envs[0].needs_reset = False
    return model, env, actual


def snapshot(output, dataset, identity):
    resolved = dict(study='KS-FIXED-DIRECT-01', version='1.0', base='PPO-MUSCLE-1.0',
        contract=c.contract(dataset, identity), phases=PHASES, cap=c.CAP,
        seed=0, evaluation_interval=8192, patience=4, minimum_phase=32768,
        python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
        affinity=sorted(os.sched_getaffinity(0)), nice=os.nice(0), threads=torch.get_num_threads())
    write(output/'protocol.json', resolved)
    for name in resolved['contract']['sources']:
        path = output/'sources'/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((c.ROOT/name).read_bytes())


def preflight(output, dataset, lower, identity):
    model, env, actual = fresh(dataset, lower, identity)
    original_encoder = model.frozen_encoder_sha
    initial_D = model.disc_updates
    oracle = c.evaluate(model, dataset, lower, identity, starts=(140,175,210,245), oracle=True)
    write(output/'oracle.json', oracle)
    assert oracle['successes'] == 4 and oracle['failures'] == 0
    initial = c.evaluate(model, dataset, lower, identity)
    write(output/'initial.json', initial)
    write(output/'initial_D_QA.json', model.discriminator_quality())
    callback = Callback()
    model.learn(1024, reset_num_timesteps=False, callback=callback)
    assert model.accepted_steps > 0 and not model.pending_h
    # Before the first motor update the only change is the scored reward.
    control = c.ROOT/'runs/kinematic_ready_d/KRD01/sine1/rollout_0001024.npz'
    with np.load(control) as previous:
        for key in ('observations','actions','episode_starts'):
            np.testing.assert_array_equal(getattr(model.rollout_buffer,key),previous[key])
        rows = np.asarray(callback.rows)
        np.testing.assert_array_equal(rows[:,[0,1,4,5,7,8,9,10,11]],
                                      previous['rows'][:,[0,1,4,5,7,8,9,10,11]])
    for row in rows:
        target = env.cycle_pairs[(int(row[12]+row[13])-c.CYCLE_BEGIN)%len(env.cycle_pairs)]
        np.testing.assert_array_equal(row[2:4],target)
        cost = .5*((row[0]-target[0])/.005)**2+.5*((row[1]-target[1])/.05)**2
        assert row[6] == 1-min(cost,25)-10*row[7]
    assert c.parameter_hash(model.policy.mlp_extractor.encoder) == original_encoder
    c.save(model, env, output/'checkpoint.zip')
    model.learn(1024, reset_num_timesteps=False, callback=Callback())
    arrays = {k:getattr(model.rollout_buffer, k).copy() for k in
              ('observations','actions','rewards','values','advantages','returns','log_probs')}
    weights = c.parameter_hash(model.policy)
    D = c.parameter_hash(model.discriminator)
    physical = env.physical.state().copy()
    expected_D_fit = model.last_D_fit
    restored, other, _ = c.load(output/'checkpoint.zip', lower, identity, resume=True)
    restored.learn(1024, reset_num_timesteps=False)
    assert c.parameter_hash(restored.policy) == weights
    assert c.parameter_hash(restored.discriminator) == D
    assert restored.last_D_fit == expected_D_fit
    assert restored.disc_updates == model.disc_updates
    assert c.parameter_hash(restored.policy.mlp_extractor.encoder) == original_encoder
    assert all(not p.requires_grad for p in restored.policy.mlp_extractor.encoder.parameters())
    for key, value in arrays.items():
        np.testing.assert_array_equal(getattr(restored.rollout_buffer, key), value)
    np.testing.assert_array_equal(other.physical.state(), physical)
    assert other.burnin_transitions == env.burnin_transitions
    for opt_a,opt_b in ((model.policy.optimizer,restored.policy.optimizer),
                        (model.disc_optimizer,restored.disc_optimizer)):
        for sa,sb in zip(opt_a.state.values(), opt_b.state.values(), strict=True):
            for key in sa:
                torch.testing.assert_close(sa[key],sb[key],rtol=0,atol=0)
    result = dict(actual=actual, oracle=compact(oracle), initial=compact(initial),
        first_rollout_PPO=True, initial_rollout_physical_parity_KRD01=True,
        direct_reward_formula_exact=True, genuine_next_1024_PPO_D_exact=True,
        frozen_encoder=True, encoder_sha=original_encoder, lower_unchanged=c.parameter_hash(lower.policy)==identity['policy_sha256'],
        inherited_D_updates=initial_D, preflight_motor=2048, D_updates=model.disc_updates,
        accepted=model.accepted_steps, QA=model.last_D_fit)
    write(output/'result.json', result)
    env.close(); other.close()
    print('PREFLIGHT '+json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=c.ROOT/'runs/kinematic_fixed_direct/KFD01/sine1')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1); torch.set_flush_denormal(True)
    args.output.mkdir(parents=True, exist_ok=True)
    lower, identity = c.load_lower()
    dataset = c.ServoDataset()
    if not args.resume:
        if (args.output/'protocol.json').exists():
            raise FileExistsError('Preserve prior runs; use explicit resume')
        snapshot(args.output, dataset, identity)
    if args.preflight:
        preflight(args.output, dataset, lower, identity)
        return
    if args.resume:
        model, env, _ = c.load(args.resume, lower, identity, resume=True)
        if model.study.get('stop_reason') not in (None, 'interrupted'):
            raise ValueError('Finished line requires a protocol revision')
        model.study.update(status='running', stop_reason=None)
    else:
        model, env, actual = fresh(dataset, lower, identity)
        write(args.output/'actual_configuration.json', actual)
        write(args.output/'initial_D_QA.json', model.discriminator_quality())
        initial = c.evaluate(model, dataset, lower, identity)
        monitor = c.Monitor(anchor=initial['mean_profile_mse'])
        model.study = dict(status='running', stop_reason=None, best_rank=[initial['failures'], initial['mean_profile_mse']],
            best_steps=0, monitor=asdict(monitor), events=[], elapsed_s=0.)
        append(args.output/'evaluations.jsonl', initial)
        write(args.output/'best_monitor.json', initial)
        for name in ('initial','best','last'):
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
            arrays = {k:getattr(model.rollout_buffer,k) for k in
                      ('observations','actions','rewards','values','advantages','returns','log_probs','episode_starts')}
            np.savez_compressed(args.output/f'rollout_{model.num_timesteps:07d}.npz',
                rows=np.asarray(callback.rows), burnin_rows=np.asarray(callback.burnin_rows), **arrays)
            audit = dict(steps=model.num_timesteps, burnin_transitions=env.burnin_transitions,
                phase=monitor.phase, lr=float(model.learning_rate), concentration=model.concentration,
                elapsed_s=time.monotonic()-tick, raw_V_above100=int((model.rollout_buffer.values>100).sum()),
                **model.last_audit)
            append(args.output/'updates.jsonl', audit)
            print('UPDATE '+json.dumps(audit), flush=True)
            if audit['accepted_steps'] == 0:
                model.learning_rate = max(1e-7, float(model.learning_rate)/2)
                model._setup_lr_schedule()
                for group in model.policy.optimizer.param_groups:
                    group['lr'] = model.learning_rate
                model.study['events'].append(dict(kind='whole_rollout_KL_backoff',steps=model.num_timesteps,lr=model.learning_rate))
            if model.num_timesteps%8192:
                continue
            panel = c.evaluate(model, dataset, lower, identity)
            append(args.output/'evaluations.jsonl', panel)
            previous = monitor.phase
            stop = monitor.observe(model.num_timesteps, panel)
            if previous != monitor.phase:
                c.configure_phase(model, monitor.phase)
                model.study['events'].append(dict(kind='phase',steps=model.num_timesteps,phase=monitor.phase,
                                                  lr=float(model.learning_rate),concentration=model.concentration))
            if stop is None and model.num_timesteps >= c.CAP:
                stop = 'motor_budget'
            model.study.update(monitor=asdict(monitor),elapsed_s=prior+time.monotonic()-began)
            rank = [panel['failures'],panel['mean_profile_mse']]
            if rank < model.study['best_rank']:
                model.study.update(best_rank=rank,best_steps=model.num_timesteps)
                write(args.output/'best_monitor.json',panel)
                c.save(model,env,args.output/'best.zip')
            write(args.output/'last_monitor.json',panel)
            c.save(model,env,args.output/'last.zip')
            print('EVALUATION '+json.dumps(compact(panel)),flush=True)
    except KeyboardInterrupt:
        stop = 'interrupted'
    except c.WarmupFailure as error:
        stop = 'warmup_failure'
        write(args.output/'failure.json',dict(error=str(error),steps=model.num_timesteps))
    except c.DiscriminatorFailure as error:
        stop = 'discriminator_plateau' if 'plateau' in str(error) else 'discriminator_budget'
        write(args.output/'failure.json',dict(error=str(error),steps=model.num_timesteps))
    except (FloatingPointError,c.RewardGateFailure) as error:
        stop = 'numerical_failure' if isinstance(error,FloatingPointError) else 'reward_gate_failed'
        write(args.output/'failure.json',dict(error=str(error),steps=model.num_timesteps))
    model.study.update(status='complete' if stop in ('success','motor_plateau') else 'stopped',
        stop_reason=stop,monitor=asdict(monitor),elapsed_s=prior+time.monotonic()-began)
    assert c.parameter_hash(lower.policy)==identity['policy_sha256']
    c.save(model,env,args.output/'last.zip')
    summary = dict(steps=model.num_timesteps,burnin_transitions=env.burnin_transitions,
        physical_transitions=model.num_timesteps+env.burnin_transitions,accepted=model.accepted_steps,
        D_updates=model.disc_updates,new_D_updates=model.disc_updates-c.INHERITED_D,
        study=model.study,lower_unchanged=True,encoder_unchanged=True,final_evaluation_complete=False)
    write(args.output/'summary.json',summary)
    env.close()
    if stop not in ('interrupted','numerical_failure','warmup_failure'):
        for name in ('best','last'):
            selected,other,_ = c.load(args.output/f'{name}.zip',lower,identity)
            result = dict(mean=c.evaluate(selected,dataset,lower,identity),
                extra_start_mean=c.evaluate(selected,dataset,lower,identity,starts=(175,245)),
                sampled=c.evaluate(selected,dataset,lower,identity,deterministic=False,seeds=range(801,817)))
            write(args.output/f'{name}_evaluation.json',result)
            other.close()
        summary['final_evaluation_complete']=True
        write(args.output/'summary.json',summary)
    print('FINAL '+json.dumps(summary),flush=True)


if __name__ == '__main__':
    main()
