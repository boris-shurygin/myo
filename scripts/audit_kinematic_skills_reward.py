"""KS-REWARD-AUDIT-01: frozen physical forks and one disposable native PPO round."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from myo import vertical_kinematic_skills_full_bank as s
from myo.kinematic_reward_audit import finite_credit, rollout_gae
from myo.vertical_direct_acceleration import DirectPPO

OUT = s.ROOT/'runs/kinematic_skills_reward_audit/KSRA01'
SOURCE = s.ROOT/'runs/kinematic_skills/fullbank1'
MODES = ('mean', 'first_minus', 'first_plus', 'first_goal', 'prefix_minus',
         'prefix_plus', 'prefix_goal', 'proxy_q', 'proxy_both')
COLUMNS = ['q', 'v', 'q_ref', 'v_ref', 'q_target', 'v_target', 'reward',
           'q_cost', 'v_cost50', 'M10', 'failure', 'excitation0', 'excitation1',
           'activation0', 'activation1']


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


@torch.no_grad()
def value(model, obs):
    return float(model.policy.predict_values(torch.as_tensor(obs[None]))[0, 0])


@torch.no_grad()
def action_stats(model, observations, actions=None):
    obs = torch.as_tensor(np.asarray(observations))
    d = model.policy.get_distribution(obs).distribution
    result = dict(mean=d.mean.numpy(), std=d.stddev.numpy())
    if actions is not None:
        result['logp'] = d.log_prob(torch.as_tensor(np.asarray(actions))).sum(-1).numpy()
    return result


def step_record(info, reward):
    q, v = info['q_m']-info['q_ref_m'], info['v_m_s']-info['v_ref_m_s']
    cq, cv = .5*(q/.005)**2, .5*(v/.05)**2
    expected = 1-min(cq+cv, 25)-10*info['physical_failure']
    np.testing.assert_allclose(reward, expected, rtol=0, atol=1e-12)
    return [info['q_m'], info['v_m_s'], info['q_ref_m'], info['v_ref_m_s'],
            *info['target'], reward, cq, cv, cq+25*cv, int(info['physical_failure']),
            *info['excitation'], *info['activation']]


@torch.no_grad()
def run_fork(model, env, snapshot, mode='mean', seed=None):
    env.restore(copy.deepcopy(snapshot))
    obs = env.observation()
    values, rows, observations, actions = [value(model, obs)], [], [], []
    if seed is not None:
        torch.manual_seed(seed)
    for t in range(60):
        observations.append(obs.copy())
        action, _ = model.predict(obs, deterministic=(seed is None or t == 0))
        target = s.TARGET_CENTER+(2*np.asarray(action)-1)*s.TARGET_SCALE
        apply = ((mode.startswith('first_') and t == 0) or
                 (mode.startswith('prefix_') and t < 5) or mode.startswith('proxy'))
        if apply:
            if mode.endswith('minus'):
                target[0] -= .001
            elif mode.endswith('plus'):
                target[0] += .001
            else:
                target[0] = env.clip['pairs'][env.frame, 0]
            if mode == 'proxy_both':
                target[1] = env.clip['pairs'][env.frame, 1]
            action = .5*(1+(target-s.TARGET_CENTER)/s.TARGET_SCALE)
        assert np.all((action >= 0) & (action <= 1)), (mode, action)
        actions.append(action.copy())
        obs, reward, terminated, truncated, info = env.step(action)
        rows.append(step_record(info, reward))
        values.append(value(model, obs))
        if terminated:
            raise AssertionError('Physical failure; registered fixed-horizon audit must be revised')
        if truncated:
            assert t == 59
    trace = np.asarray(rows)
    c95 = finite_credit(trace[:, 6], values)
    c1 = finite_credit(trace[:, 6], values, lam=1.)
    np.testing.assert_allclose(c1['A'], c1['G']+c1['terminal_bootstrap']-c1['V0'], atol=1e-10)
    stats = action_stats(model, observations[:1], actions[:1])
    metrics = dict(**c95, A1=c1['A'], cost50=float(trace[:, 7:9].sum(1).mean()),
                   M10=float(trace[:, 9].mean()), q_rmse_mm=float(np.sqrt((trace[:, 7]*2).mean())*5),
                   v_rmse_mm_s=float(np.sqrt((trace[:, 8]*2).mean())*50),
                   clipped_steps=int((trace[:, 7:9].sum(1) >= 25).sum()),
                   first_action_logp=float(stats['logp'][0]),
                   first_mean_target=(s.TARGET_CENTER+(2*stats['mean'][0]-1)*s.TARGET_SCALE).tolist(),
                   first_std_SI=(2*s.TARGET_SCALE*stats['std'][0]).tolist())
    return metrics, trace, np.asarray(values), np.asarray(observations), np.asarray(actions)


@torch.no_grad()
def forks(model, env, saved):
    env.recorder = None
    result = []
    for index, clip in enumerate(env.dataset.records['train']):
        if clip['family'] != 'hold':
            continue
        for start in (0, 90):
            env.split = 'train'
            obs, _ = env.reset(seed=0, options=dict(clip_index=index, start_frame=start))
            recorded = next(c for c in saved['train']['cases'] if c['name'] == clip['name'] and c['start_frame'] == start)
            for offset in range(61):
                if offset in (0, 10, 60):
                    result.append(dict(name=clip['name'], start=start, offset=offset,
                                       snapshot=copy.deepcopy(env.snapshot()),
                                       expected=np.asarray(recorded['samples'])[offset:offset+60]))
                if offset < 60:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, *_ = env.step(action)
    assert len(result) == 18
    return result


def summarize_pairs(rows):
    pairs = []
    for row in rows:
        if row['mode'] == 'mean':
            continue
        base = next(r for r in rows if r['fork'] == row['fork'] and r['mode'] == 'mean')
        delta = {key: row[key]-base[key] for key in ('G', 'A', 'A1', 'reward_term', 'critic_term',
                                                      'terminal_bootstrap', 'cost50', 'M10')}
        pairs.append(dict(fork=row['fork'], mode=row['mode'], **delta))
    aggregate = {}
    for mode in MODES[1:]:
        selected = [r for r in pairs if r['mode'] == mode]
        significant = [r for r in selected if abs(r['G']) > 1e-6 and abs(r['A']) > 1e-6]
        aggregate[mode] = dict(n=len(selected), G_mean=float(np.mean([r['G'] for r in selected])),
            A_mean=float(np.mean([r['A'] for r in selected])),
            reward_adv_mean=float(np.mean([r['reward_term'] for r in selected])),
            critic_adv_mean=float(np.mean([r['critic_term'] for r in selected])),
            G_A_inversions=sum(r['G']*r['A'] < 0 for r in significant), comparable=len(significant),
            reward_M10_disagreements=sum(r['cost50']*r['M10'] < -1e-12 for r in selected))
    return dict(pairs=pairs, by_mode=aggregate)


class Record(BaseCallback):
    def __init__(self):
        super().__init__()
        self.rows = []

    def _on_step(self):
        data = self.locals
        info = data['infos'][0]
        raw = float(data['rewards'][0])
        # VecEnv rewards are float32, unlike the physical environment's Python float.
        expected = 1-min(info['tracking_reward_cost'], 25)-10*info['physical_failure']
        np.testing.assert_allclose(raw, expected, atol=2e-6, rtol=1e-7)
        timeout = float(info.get('TimeLimit.truncated', False))
        terminal_value = 0.
        if timeout:
            terminal_value = value(self.model, info['terminal_observation'])
        self.rows.append(dict(raw=raw, timeout=timeout, terminal_value=terminal_value,
                              q_ref=info['q_ref_m'], v_ref=info['v_ref_m_s'],
                              q=info['q_m'], v=info['v_m_s']))
        return True


def native_update(lower, identity, frozen_forks):
    model, env, _ = s.load(SOURCE/'best.zip', lower, identity, resume=True)
    callback = Record()
    _, callback = model._setup_learn(1024, callback=callback, reset_num_timesteps=False)
    assert model.collect_rollouts(model.get_env(), callback, model.rollout_buffer, 1024)
    b = model.rollout_buffer
    raw = np.array([r['raw'] for r in callback.rows], dtype=np.float32)
    expected = raw.copy()
    for t, row in enumerate(callback.rows):
        if row['timeout']:
            expected[t] = float(expected[t])+model.gamma*row['terminal_value']
    np.testing.assert_array_equal(expected, b.rewards[:, 0])
    last_v = value(model, model._last_obs[0])
    independent = rollout_gae(b.rewards, b.values, b.episode_starts, last_v,
                              bool(model._last_episode_starts[0]))
    gae_max_error = float(np.max(np.abs(independent-b.advantages[:, 0])))
    np.testing.assert_allclose(independent, b.advantages[:, 0], atol=2e-4, rtol=2e-5)
    np.testing.assert_allclose(b.returns[:, 0], b.advantages[:, 0]+b.values[:, 0], atol=0, rtol=0)
    arrays = {key: getattr(b, key).copy() for key in ('observations', 'actions', 'rewards', 'returns',
                                                    'advantages', 'log_probs', 'values', 'episode_starts')}
    obs, actions = b.observations[:, 0].copy(), b.actions[:, 0].copy()
    before = action_stats(model, obs, actions)
    # Native learn updates progress immediately before train. The phase LR is constant here.
    model._update_current_progress_remaining(model.num_timesteps, model._total_timesteps)
    DirectPPO.train(model)
    after = action_stats(model, obs, actions)
    policy_hash = s.parameter_hash(model.policy)
    delta_logp = after['logp']-before['logp']
    advantage = arrays['advantages'][:, 0]
    centered = (advantage-advantage.mean())/(advantage.std()+1e-8)
    update = dict(steps=model.num_timesteps, gae_max_error=gae_max_error,
        timeouts=int(sum(r['timeout'] for r in callback.rows)),
        raw_reward_mean=float(raw.mean()), buffer_reward_mean=float(b.rewards.mean()),
        advantage_mean=float(advantage.mean()), advantage_std=float(advantage.std()),
        logp_delta_mean=float(delta_logp.mean()),
        centered_adv_delta_logp_mean=float(np.mean(centered*delta_logp)),
        advantage_logp_correlation=float(np.corrcoef(advantage, delta_logp)[0, 1]),
        sign_alignment=float(np.mean(centered*delta_logp > 0)), native_audit=model.last_audit,
        before_mean_std_SI=(2*s.TARGET_SCALE*before['std'].mean(0)).tolist(),
        policy_hash=policy_hash)
    arrays.update(raw_rewards=raw, independent_advantages=independent,
                  before_logp=before['logp'], after_logp=after['logp'],
                  before_action_mean=before['mean'], after_action_mean=after['mean'])
    np.savez_compressed(OUT/'native_rollout.npz', **arrays)
    write(OUT/'native_rollout_steps.json', callback.rows)
    # Read-only physical evaluation after the genuine update. No corrected action enters PPO.
    env.recorder = None
    updated = []
    for i, fork in enumerate(frozen_forks):
        metrics, *_ = run_fork(model, env, fork['snapshot'])
        updated.append(dict(fork=i, name=fork['name'], start=fork['start'], offset=fork['offset'], **metrics))
    env.close()
    # Independent native runner control, preserving saved RNG/optimizers; D runs only here.
    control, native_env, _ = s.load(SOURCE/'best.zip', lower, identity, resume=True)
    control.learn(1024, reset_num_timesteps=False)
    assert s.parameter_hash(control.policy) == policy_hash
    for key, arr in arrays.items():
        if key in ('observations', 'actions', 'rewards', 'returns', 'advantages', 'log_probs', 'values', 'episode_starts'):
            np.testing.assert_array_equal(getattr(control.rollout_buffer, key), getattr(b, key))
    update['exact_native_update'] = True
    update['native_control_D_updates'] = control.last_audit['discriminator']
    native_env.close()
    return dict(update=update, physical_updated=updated)


def main():
    started = time.monotonic()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    OUT.mkdir(parents=True, exist_ok=False)
    files = [SOURCE/f'{name}.zip' for name in ('best', 'last')]
    before_hashes = {str(p): s.sha256(p) for p in files}
    sources = [Path(__file__), s.ROOT/'src/myo/kinematic_reward_audit.py',
               s.ROOT/'docs/kinematic-skills-reward-audit-protocol.md']
    write(OUT/'protocol.json', dict(id='KS-REWARD-AUDIT-01', version='1.0',
          checkpoints=before_hashes, sources={str(p.relative_to(s.ROOT)):s.sha256(p) for p in sources},
          columns=COLUMNS, gamma=.99, lam=.95, horizon=60, modes=MODES,
          stochastic_seeds=list(range(9301, 9309)), torch_threads=1))
    lower, identity = s.load_lower()
    all_results, baseline_forks, stochastic = {}, None, []
    for checkpoint in ('best', 'last'):
        model, env, _ = s.load(SOURCE/f'{checkpoint}.zip', lower, identity)
        policy_hash = s.parameter_hash(model.policy)
        saved = json.loads((SOURCE/f'{checkpoint}_evaluation.json').read_text())
        bank = forks(model, env, saved)
        if checkpoint == 'best':
            baseline_forks = bank
        rows, traces, values = [], [], []
        for i, fork in enumerate(bank):
            for mode in MODES:
                metrics, trace, v, obs, actions = run_fork(model, env, fork['snapshot'], mode)
                if mode == 'mean':
                    np.testing.assert_array_equal(trace[:, :4], fork['expected'][:, 1:5])
                    np.testing.assert_array_equal(trace[:, 4:6], fork['expected'][:, 5:7])
                rows.append(dict(fork=i, mode=mode, name=fork['name'], start=fork['start'],
                                 offset=fork['offset'], **metrics))
                traces.append(trace)
                values.append(v)
            print(f'{checkpoint} forks {i+1}/{len(bank)}', flush=True)
        all_results[checkpoint] = dict(rows=rows, **summarize_pairs(rows))
        np.savez_compressed(OUT/f'{checkpoint}_forks.npz', traces=traces, values=values)
        if checkpoint == 'best':
            for i, fork in enumerate(bank):
                if fork['start'] != 90 or fork['offset'] != 60:
                    continue
                for seed in range(9301, 9309):
                    for mode in ('mean', 'first_minus', 'first_plus'):
                        metrics, *_ = run_fork(model, env, fork['snapshot'], mode, seed)
                        stochastic.append(dict(fork=i, name=fork['name'], seed=seed, mode=mode, **metrics))
                print(f'stochastic {fork["name"]} complete', flush=True)
        assert s.parameter_hash(model.policy) == policy_hash
        env.close()
        write(OUT/'partial.json', dict(results=all_results, stochastic=stochastic))
    native = native_update(lower, identity, baseline_forks)
    assert {str(p):s.sha256(p) for p in files} == before_hashes
    assert s.parameter_hash(lower.policy) == identity['policy_sha256']
    write(OUT/'results.json', dict(results=all_results, stochastic=stochastic, **native,
          frozen_files_unchanged=True, frozen_lower_unchanged=True, exact_native_mean_replays=36,
          elapsed_s=time.monotonic()-started))
    print(json.dumps(native['update'], allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
