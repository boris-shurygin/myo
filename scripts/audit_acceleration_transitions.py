"""Frozen-checkpoint physical credit and one native PPO update audit (no D fit)."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.special import betaincinv
import torch
from stable_baselines3.common.callbacks import BaseCallback

from myo import vertical_acceleration_protocol as protocol
from myo import vertical_acceleration_native_single as native
from myo.train_vertical_ppo import write_json
from myo.vertical_motion_ppo import parameter_hash


def tensor(value):
    return torch.as_tensor(value, dtype=torch.float32)


@torch.no_grad()
def distribution(model, observation):
    d = model.policy.get_distribution(tensor(np.atleast_2d(observation))).distribution
    return tuple(x.cpu().numpy().copy() for x in
                 (d.mean, d.stddev, d.concentration1, d.concentration0))


@torch.no_grad()
def value(model, observation):
    return float(model.policy.predict_values(tensor(observation[None])).flatten()[0])


def advantages(rewards, values, gamma=.99, lam=.95):
    """Finite terminal value zero, or an explicitly supplied final bootstrap."""
    rewards, values = np.asarray(rewards, float), np.asarray(values, float)
    delta = rewards+gamma*values[1:]-values[:-1]
    result = np.zeros_like(delta)
    running = 0.
    for i in range(len(delta)-1, -1, -1):
        running = delta[i]+gamma*lam*running
        result[i] = running
    return result


def group(name):
    if 'encoder' in name:
        return 'encoder'
    if 'predictor' in name:
        return 'frozen_body'
    if 'critic_private' in name or 'mlp_extractor.value_net' in name or name.startswith('value_net.'):
        return 'critic'
    return 'actor'


def norms(named):
    result = {}
    for name, vector in named:
        if vector is not None:
            key = group(name)
            result[key] = result.get(key, 0.)+float(vector.detach().double().square().sum())
    return {key: v**.5 for key, v in result.items()}


def corr(a, b):
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


class Trace(BaseCallback):
    def __init__(self):
        super().__init__()
        self.rows, self.snapshots = [], []

    def _on_rollout_start(self):
        self.prior = self.training_env.envs[0].unwrapped.snapshot()

    def _on_step(self):
        env = self.training_env.envs[0].unwrapped
        info = self.locals['infos'][0]
        # VecEnv may already have reset after the terminal transition.
        state = env.physical.state().copy() if not self.locals['dones'][0] else None
        self.snapshots.append(self.prior)
        row = dict(index=len(self.rows), time_s=info['physical_time_s']-.02,
            action=np.array(self.locals['actions'][0]).tolist(),
            reward=float(self.locals['rewards'][0]), value=float(self.locals['values'][0]),
            log_prob=float(self.locals['log_probs'][0]), done=bool(self.locals['dones'][0]),
            acceleration=info['acceleration_m_s2'], goal=info['target_acceleration_m_s2'],
            history=info['amp_history'].tolist(), scored=info['reward_scored'],
            q=info['physical_q_m'], v=info['physical_v_m_s'],
            delivered=None if state is None else env.physical.delivered.tolist(),
            activation=None if state is None else env.physical.activation.tolist(),
            force=None if state is None else env.physical.applied_forces.tolist())
        self.rows.append(row)
        self.prior = env.snapshot()
        return True

    def _on_rollout_end(self):
        b = self.model.rollout_buffer
        self.arrays = {name: getattr(b, name).copy() for name in
            ('observations', 'actions', 'rewards', 'values', 'returns', 'advantages', 'log_probs', 'episode_starts')}
        self.last_observation = self.model._last_obs.copy()
        self.last_starts = self.model._last_episode_starts.copy()
        for i, row in enumerate(self.rows):
            row.update(advantage=float(b.advantages[i, 0]), returns=float(b.returns[i, 0]))


def inspect_update(model, trace):
    """Wrap the real guard: observe gradients/rollback; leave actual loss unchanged."""
    original = model.guarded_step
    records, first_components = [], {}

    def guard(loss, observations, old):
        before = {name: p.detach().clone() for name, p in model.policy.named_parameters() if p.requires_grad}
        if not records:
            params = [(name, p) for name, p in model.policy.named_parameters() if p.requires_grad]
            gradient = torch.autograd.grad(loss, [p for _, p in params], retain_graph=True, allow_unused=True)
            first_components['combined_unclipped_norm'] = norms(zip([n for n, _ in params], gradient))
        accepted, kl, norm, encoder_norm = original(loss, observations, old)
        delta = [(name, p.detach()-before[name]) for name, p in model.policy.named_parameters() if name in before]
        records.append(dict(accepted=bool(accepted), kl=float(kl), norm_before_clip=norm,
            encoder_norm_before_clip=encoder_norm,
            gradient_after_clip=norms((n, p.grad) for n, p in model.policy.named_parameters()),
            weight_delta=norms(delta)))
        return accepted, kl, norm, encoder_norm

    model.guarded_step = guard
    return records, first_components


def component_gradients(model, observations, actions, advantages_raw, returns):
    params = [(name, p) for name, p in model.policy.named_parameters() if p.requires_grad]
    obs, actions = tensor(observations[:128]), tensor(actions[:128])
    adv = tensor(advantages_raw[:128])
    adv = (adv-adv.mean())/(adv.std()+1e-8)
    values, logp, entropy = model.policy.evaluate_actions(obs, actions)
    # At ratio=1 the unclipped actor gradient is -A grad log pi.
    losses = dict(actor=-(adv*logp).mean(),
        critic=model.vf_coef*((values.flatten()-tensor(returns[:128]))/float(model.policy.value_net.scale)).square().mean(),
        entropy=-model.ent_coef*entropy.mean())
    result = {}
    for label, loss in losses.items():
        gradient = torch.autograd.grad(loss, [p for _, p in params], retain_graph=True, allow_unused=True)
        result[label] = norms(zip([n for n, _ in params], gradient))
    return result


def summarize_update(model, trace, before, weights_before, code_before, weight_norms):
    b = trace.arrays
    obs, actions = b['observations'][:, 0], b['actions'][:, 0]
    with torch.no_grad():
        new_logp = model.policy.get_distribution(tensor(obs)).log_prob(tensor(actions)).numpy()
        new_code = model.policy.mlp_extractor.encode(tensor(obs[:1])).numpy()
    mean, std, a, beta = distribution(model, obs)
    old_mean, old_std, old_a, old_b = before
    change = new_logp-b['log_probs'][:, 0]
    adv = b['advantages'][:, 0]
    adv_centered = adv-adv.mean()
    delta = norms((name, p.detach()-weights_before[name]) for name, p in model.policy.named_parameters()
                  if name in weights_before)
    for i, row in enumerate(trace.rows):
        row.update(mean_before=old_mean[i].tolist(), mean_after=mean[i].tolist(),
            std_before=old_std[i].tolist(), std_after=std[i].tolist(),
            log_probability_change=float(change[i]), centered_advantage=float(adv_centered[i]))
    return dict(mean_logp_change=float(change.mean()),
        advantage_logp_correlation=corr(adv, change),
        centered_advantage_weighted_logp_change=float(np.mean(adv_centered*change)),
        positive_centered_adv_fraction_probability_up=float(np.mean(change[adv_centered>0]>0)),
        negative_centered_adv_fraction_probability_down=float(np.mean(change[adv_centered<0]<0)),
        mean_before=old_mean.mean(0).tolist(), mean_after=mean.mean(0).tolist(),
        std_before=old_std.mean(0).tolist(), std_after=std.mean(0).tolist(),
        effective_concentration_before=(old_a+old_b).mean(0).tolist(),
        effective_concentration_after=(a+beta).mean(0).tolist(),
        code_shift_norm=float(np.linalg.norm(new_code-code_before)),
        weight_delta=delta, weight_relative_delta={k: delta[k]/max(v, 1e-30) for k, v in weight_norms.items()},
        last_audit=model.last_audit)


def rollout_audit(model, label, output):
    trace = Trace()
    # Capture true pre-update distribution after real rollout has been assembled.
    original_train = model.train
    result = {}
    records, first = inspect_update(model, trace)

    def train():
        obs = trace.arrays['observations'][:, 0]
        actions = trace.arrays['actions'][:, 0]
        before = distribution(model, obs)
        weights = {n: p.detach().clone() for n, p in model.policy.named_parameters()}
        weight_norms = norms(weights.items())
        with torch.no_grad():
            logp = model.policy.get_distribution(tensor(obs)).log_prob(tensor(actions)).numpy()
            old_values = model.policy.predict_values(tensor(obs)).flatten().numpy()
            code = model.policy.mlp_extractor.encode(tensor(obs[:1])).numpy().copy()
        result['log_prob_recompute_max_error'] = float(abs(logp-trace.arrays['log_probs'][:, 0]).max())
        result['value_recompute_max_error'] = float(abs(old_values-trace.arrays['values'][:, 0]).max())
        result['gradients_before_value_stat_update_first_chronological128'] = component_gradients(
            model, obs, actions, trace.arrays['advantages'][:, 0], trace.arrays['returns'][:, 0])
        original_train()
        result.update(summarize_update(model, trace, before, weights, code, weight_norms))

    model.train = train
    model.learn(1024, reset_num_timesteps=False, callback=trace)
    del model.train
    del model.guarded_step
    result.update(updates=records, first_minibatch=first)
    rewards, values = trace.arrays['rewards'][:, 0], trace.arrays['values'][:, 0]
    with torch.no_grad():
        bootstrap = float(model.policy.predict_values(tensor(trace.last_observation)).flatten()[0])
    # For completed episodes verify stored GAE exactly, independent of final bootstrap.
    ends = np.flatnonzero([row['done'] for row in trace.rows])
    start = int(np.flatnonzero(trace.arrays['episode_starts'][:, 0])[0])
    errors = []
    for end in ends:
        if end < start:
            continue
        reconstructed = advantages(rewards[start:end+1], np.r_[values[start:end+1], 0.])
        errors.append(float(abs(reconstructed-trace.arrays['advantages'][start:end+1, 0]).max()))
        start = end+1
    result['terminal_gae_recompute_max_error'] = max(errors, default=0.)
    result['complete_episodes_verified'] = len(errors)
    result['terminal_truncated_count'] = 0  # env returns terminated, never truncated
    result['unscored_reward_max_abs'] = max(abs(row['reward']) for row in trace.rows if not row['scored'])
    result['reward_mean'] = float(rewards.mean())
    result['advantage_mean_std'] = [float(trace.arrays['advantages'].mean()), float(trace.arrays['advantages'].std())]
    phase_rows = []
    for step in range(30):
        rows = [r for r in trace.rows if abs(r['time_s']-step*.02)<1e-8]
        if not rows:
            continue
        phase_rows.append(dict(time_s=step*.02, n=len(rows), reward=float(np.mean([r['reward'] for r in rows])),
            acceleration_mse=float(np.mean([((r['acceleration']-r['goal'])/.1)**2 for r in rows])),
            goal=rows[0]['goal'], mean_u=np.mean([r['action'] for r in rows], axis=0).tolist(),
            mean_shift=np.mean([np.array(r['mean_after'])-r['mean_before'] for r in rows], axis=0).tolist(),
            reward_a_error_correlation=corr([r['reward'] for r in rows],
                                            [-((r['acceleration']-r['goal'])/.1)**2 for r in rows])))
    result['by_time'] = phase_rows
    np.savez_compressed(output/f'{label}_rollout.npz', **trace.arrays)
    write_json(output/f'{label}_transitions.json', trace.rows)
    write_json(output/f'{label}_update.json', result)
    return result


def path(model):
    env = native.AccelerationEnv()
    model.bind(env)
    obs, _ = env.reset()
    result = []
    while not env.done:
        mean = distribution(model, obs)[0][0]
        result.append((env.snapshot(), obs.copy(), mean.copy()))
        obs, *_ = env.step(mean)
    return result


def branch(model, saved, observation, command, future_commands, uniforms):
    env = native.AccelerationEnv()
    env.restore(saved)
    model.bind(env)
    rewards, values, errors, rows = [], [value(model, observation)], [], []
    for index in range(30):
        if index:
            if uniforms is None:
                command = future_commands[index-1]
            else:
                _, _, a, b = distribution(model, observation)
                command = betaincinv(a[0], b[0], uniforms[index])
        observation, reward, terminated, truncated, info = env.step(command)
        assert not truncated
        values.append(0. if terminated else value(model, observation))
        rewards.append(reward)
        errors.append(((info['acceleration_m_s2']-info['target_acceleration_m_s2'])/.1)**2
                      if info['reward_scored'] else 0.)
        rows.append(dict(time_s=info['physical_time_s']-.02, command=np.asarray(command).tolist(),
            delivered=env.physical.delivered.tolist(), activation=env.physical.activation.tolist(),
            reward=reward, value=values[-2], next_value=values[-1],
            acceleration=info['acceleration_m_s2'], goal=info['target_acceleration_m_s2'],
            a_error=errors[-1]))
        if terminated:
            break
    gae = advantages(rewards, values)
    mc = advantages(rewards, values, lam=1.)
    discount = model.gamma**np.arange(len(rewards))
    assert abs(mc[0]-(discount@rewards-values[0])) < 1e-8
    return dict(discounted_return=float(discount@rewards), gae=float(gae[0]), mc_advantage=float(mc[0]),
        a_mse=float(np.mean(errors)), discounted_a_score=float(-discount@errors),
        rows=rows)


def paired_audit(model, label, output, seeds):
    basepath = path(model)
    records = []
    for index in (2, 6, 12, 18):
        saved, obs, mean = basepath[index]
        future = [row[2] for row in basepath[index+1:]]
        for muscle in (0, 1):
            direction = np.eye(2)[muscle]*.003
            for mode in ('identical_future', 'paired_policy'):
                for seed in range(1 if mode == 'identical_future' else seeds):
                    uniforms = (None if mode == 'identical_future' else
                                np.random.default_rng(1801+seed).uniform(1e-7, 1-1e-7, (30, 2)))
                    minus, plus = [branch(model, saved, obs, np.clip(mean+sign*direction, 1e-7, 1-1e-7),
                                          future, uniforms) for sign in (-1, 1)]
                    difference = {k: plus[k]-minus[k] for k in
                        ('discounted_return', 'gae', 'mc_advantage', 'a_mse', 'discounted_a_score')}
                    records.append(dict(time_s=index*.02, muscle=muscle, mode=mode, seed=1801+seed,
                                        delta= difference, minus=minus, plus=plus))
    summary = []
    for index in (2, 6, 12, 18):
        for muscle in (0, 1):
            for mode in ('identical_future', 'paired_policy'):
                matches = [r for r in records if r['time_s']==index*.02 and r['muscle']==muscle and r['mode']==mode]
                row = dict(time_s=index*.02, muscle=muscle, mode=mode, n=len(matches))
                for key in matches[0]['delta']:
                    d = np.array([r['delta'][key] for r in matches])
                    row[key] = dict(mean=float(d.mean()), se=float(d.std(ddof=1)/len(d)**.5) if len(d)>1 else None,
                                    positive_fraction=float((d>0).mean()))
                summary.append(row)
    write_json(output/f'{label}_pairs.json', dict(summary=summary, pairs=records))
    return summary


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    started = time.monotonic()
    report = dict(protocol='ACC-TRANSITION-AUDIT-01 v1.0', cpu=sorted(os.sched_getaffinity(0)),
        nice=os.getpriority(os.PRIO_PROCESS, 0), checkpoints={}, threads=torch.get_num_threads(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for label in ('ready', 'discovery_end', 'last'):
        file = args.source/(label+'.zip')
        model, env, meta = protocol.load(file, resume=True)
        before_hash = parameter_hash(model.policy)
        checkpoint = dict(steps=model.num_timesteps, sha256=meta['checkpoint_sha256'],
            policy_sha256=before_hash, lr=float(model.learning_rate), k=model.concentration)
        # Counterfactuals use frozen policy/D/value and preserve the rollout RNG.
        checkpoint['pairs'] = paired_audit(model, label, args.output, args.seeds)
        assert before_hash == parameter_hash(model.policy)
        model, env, _ = protocol.load(file, resume=True)
        checkpoint['update'] = rollout_audit(model, label, args.output)
        assert hashlib.sha256(file.read_bytes()).hexdigest() == meta['checkpoint_sha256']
        report['checkpoints'][label] = checkpoint
        report['elapsed_s'] = time.monotonic()-started
        write_json(args.output/'summary.json', report)
        print(label, 'done', 'elapsed', round(report['elapsed_s']),
              'updates', checkpoint['update']['last_audit']['accepted_steps'], flush=True)
    report['status'] = 'complete'
    write_json(args.output/'summary.json', report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('runs/acceleration_protocol_baseline/ACC-B01'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', type=int, default=12)
    run(p.parse_args())
