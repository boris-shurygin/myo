"""AWR01: reward plumbing and frozen-D geometry, without optimizer updates."""
import argparse
import copy
import json
import os
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import torch

from myo import vertical_acceleration_window_amp as e
from scripts.audit_acceleration_window_amp import (
    cost, describe, network_hashes, ranking,
)

PARENT = Path('runs/acceleration_window/ACC-WIN03')
DATA = Path('runs/acceleration_window_debug/AWA01')
PROTOCOL = Path('docs/acceleration-discriminator-geometry-audit.md')
SIGMAS = (0., .025, .1, .25, .5, 1.)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def forward(discriminator, history, code):
    """Independent forward also supporting double precision without input casts."""
    z = discriminator.code(code.expand(len(history), -1))
    return discriminator.logit(discriminator.motion(torch.cat((history, z), -1))).flatten()


@torch.no_grad()
def score(discriminator, code, histories, batch_size=1024):
    dtype = next(discriminator.parameters()).dtype
    result = []
    for start in range(0, len(histories), batch_size):
        h = torch.as_tensor(histories[start:start+batch_size], dtype=dtype)
        result.append(forward(discriminator, h, code.to(dtype)).numpy())
    return np.concatenate(result)


def pack(label):
    data = np.load(DATA/label/'rollout.npz')
    update = json.loads((DATA/label/'local_update.json').read_text())
    branches = update['branches']
    histories = []
    max_error = 0.
    for branch in branches:
        index = branch['index']
        h = data['observations'][index, 0, 12:27].astype(np.float64)
        rows = []
        for acceleration in branch['accelerations']:
            h = np.r_[h[1:], acceleration/e.ACC_SCALE]
            rows.append(h.copy())
        rows = np.asarray(rows)
        if branch['variant'] == 'sampled':
            difference = np.max(abs(rows-data['histories'][index:index+len(rows)]))
            max_error = max(max_error, float(difference))
            np.testing.assert_allclose(rows, data['histories'][index:index+len(rows)], rtol=2e-7, atol=2e-5)
        histories.append(rows)
    controls = json.loads((DATA/'physical_controls.json').read_text())
    gains = [r for r in controls if r['family'] == 'gain']
    control_h = np.stack([e.windows(np.asarray(r['acceleration'])[5:30]/e.ACC_SCALE) for r in gains])
    return dict(real=(e.windows(e.reference())/e.ACC_SCALE).astype(np.float64),
        rollout=data['histories'].astype(np.float64),
        forks=np.asarray(histories), gains=control_h,
        gain_values=np.array([r['gain'] for r in gains]),
        fork_indices=np.array([r['index'] for r in branches]),
        fork_variants=[r['variant'] for r in branches],
        causal_reconstruction_max_error=max_error,
        archived_rewards=data['raw_rewards'], archived_scores=data['scores'])


def physical_panels(packed, histories, rewards):
    result = {}
    weights = .99**np.arange(packed['forks'].shape[1])
    branch_error = cost(packed['forks'].reshape(-1, e.HISTORY)).reshape(packed['forks'].shape[:2])@weights
    branch_reward = rewards['forks']@weights
    all_pairs = []
    states = []
    for index in np.unique(packed['fork_indices']):
        mask = packed['fork_indices'] == index
        row = ranking(branch_error[mask], branch_reward[mask])
        states.append(dict(index=int(index), **row))
        all_pairs.append(row)
    total = {k:sum(r[k] for r in all_pairs) for k in ('pairs','correct','inverted','tied')}
    total['accuracy_with_half_ties'] = (total['correct']+.5*total['tied'])/total['pairs']
    result['forks'] = dict(**total, states=states,
        reward=describe(rewards['forks']), zero_fraction=float(np.mean(rewards['forks'] == 0)),
        branch_returns=branch_reward.tolist())
    gain_error = cost(packed['gains'].reshape(-1, e.HISTORY)).reshape(packed['gains'].shape[:2]).mean(1)
    gain_reward = rewards['gains'].mean(1)
    result['gains'] = dict(rank=ranking(gain_error, gain_reward),
        values=packed['gain_values'].tolist(), errors=gain_error.tolist(), rewards=gain_reward.tolist())
    result['real'] = describe(rewards['real'])
    result['rollout'] = dict(**describe(rewards['rollout']), zero_fraction=float(np.mean(rewards['rollout'] == 0)))
    return result


def reward_arrays(packed, discriminator, code):
    scores, rewards = {}, {}
    for key in ('real','rollout','forks','gains'):
        x = packed[key]
        scores[key] = score(discriminator, code, x.reshape(-1, e.HISTORY)).reshape(x.shape[:-1])
        rewards[key] = np.maximum(0., 1.-.25*(scores[key]-1.)**2)
    return scores, rewards


def derivatives(discriminator, code, histories, real):
    h = torch.tensor(histories, dtype=torch.float64, requires_grad=True)
    s = forward(discriminator, h, code.double())
    g = torch.autograd.grad(s.sum(), h)[0].numpy()
    delta = histories[:, None]-real[None]
    distances = np.mean(delta**2, axis=-1)
    nearest = np.argmin(distances, axis=1)
    toward = real[nearest]-histories
    denom = np.linalg.norm(g, axis=1)*np.linalg.norm(toward, axis=1)
    valid = denom > 1e-14
    cosine = np.sum(g[valid]*toward[valid], axis=-1)/denom[valid]
    raw = s.detach().numpy()
    # AMP derivative wrt D before clamping. Exact D boundary is nondifferentiable.
    factor = np.where((raw > -1.) & (raw < 3.), .5*(1.-raw), 0.)
    return dict(score=describe(raw), gradient_norm_normalized_input=describe(np.linalg.norm(g, axis=1)),
        reward_gradient_norm_normalized_input=describe(np.linalg.norm(g*factor[:, None], axis=1)),
        toward_nearest_cosine=describe(cosine) if valid.any() else None,
        toward_nearest_positive_fraction=float(np.mean(cosine > 0)) if valid.any() else None,
        nearest_squared_distance=describe(distances.min(1)), r1_mean=float(np.mean(np.sum(g*g, axis=1))))


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    (output/'sources').mkdir()
    torch.set_num_threads(1)
    started = time.monotonic()
    inputs = [DATA/'physical_controls.json']
    for label in ('best','last'):
        inputs.extend((DATA/label/'rollout.npz', DATA/label/'local_update.json',
                       PARENT/(label+'.zip'), PARENT/(label+'.zip.metadata.json')))
    manifest = dict(study='ACC-D-GEOMETRY-01', version='1.0', run='AWR01',
        base='PPO-MUSCLE-1.0', inputs={str(p):e.sha256(p) for p in inputs}, sources={},
        resources=dict(cpu=sorted(os.sched_getaffinity(0)), nice=os.getpriority(os.PRIO_PROCESS,0), threads=1),
        environment=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__),
        plan=dict(sigmas_relative_reference_rms=SIGMAS, antithetic_samples=64,
                  interpolation_points=41, interpolation_actual_states=16, ppo_updates=0, d_updates=0))
    for path in (Path(__file__), Path('scripts/audit_acceleration_window_amp.py'), PROTOCOL,
                 Path('docs/training-protocol.md')):
        manifest['sources'][str(path)] = e.sha256(path)
        shutil.copy2(path, output/'sources'/path.name)
    write(output/'protocol.json', manifest)
    results = dict(status='running', parents={})
    for label in ('best','last'):
        model, env, meta = e.load(PARENT/(label+'.zip'))
        original = network_hashes(model)
        packed = pack(label)
        code = model.reward_encoder(torch.tensor(e.native.skills()[0].features()[None])).detach()
        d64 = copy.deepcopy(model.reward_discriminator).double()
        d64.requires_grad_(False)
        s32, r32 = reward_arrays(packed, model.reward_discriminator, code)
        s64, r64 = reward_arrays(packed, d64, code)
        with torch.no_grad():
            literal = model.reward_discriminator(torch.tensor(packed['rollout'], dtype=torch.float32),
                                                code.expand(len(packed['rollout']), -1)).numpy()
        np.testing.assert_array_equal(literal, s32['rollout'])
        reward_error = float(np.max(abs(r32['rollout']-packed['archived_rewards'])))
        assert reward_error < 5e-7
        np.testing.assert_allclose(e.windows(np.diff(e.native.witness()['velocities'])[5:]/e.DT)/e.ACC_SCALE,
                                   packed['real'], rtol=0, atol=0)
        # A first-principles causal index: h[t] contains a[t-14:t+1], oldest first.
        rollout_data = np.load(DATA/label/'rollout.npz')
        fresh = e.windows(rollout_data['accelerations']/e.ACC_SCALE)
        np.testing.assert_allclose(fresh, packed['rollout'][14:], rtol=2e-7, atol=2e-5)
        np.testing.assert_array_equal(rollout_data['next_obs'][:, 12:27], packed['rollout'].astype(np.float32))
        live_code = model.policy.mlp_extractor.encoder(torch.tensor(e.native.skills()[0].features()[None])).detach()
        live_difference = float(torch.max(abs(code-live_code)))
        train_fake = np.asarray([row['h'] for row in model.replay], dtype=np.float64)
        groups, equilibrium = model.fake_groups()
        # Compare the same numerical loss components as the actual LS/R1/L2 fit.
        rg = derivatives(d64, code, packed['real'], packed['real'])
        fg = derivatives(d64, code, packed['rollout'][15:], packed['real'])
        train_score = score(d64, code, train_fake)
        equilibrium_score = score(d64, code, equilibrium)
        classification = .5*(np.mean((s64['real']-1.)**2)
            +.875*np.mean((train_score+1.)**2)+.125*np.mean((equilibrium_score+1.)**2))
        parameters = model.reward_discriminator.logit.weight.detach().numpy()
        row = dict(parent_steps=meta['trained_steps'], correctness=dict(
            causal_history_reconstruction_max_error=packed['causal_reconstruction_max_error'],
            reward_replay_max_error=reward_error,
            float32_float64_score_max_error={k:float(np.max(abs(s32[k]-s64[k]))) for k in s32},
            live_frozen_code_max_difference=live_difference,
            frozen_live_d_identical=original[1]==original[2],
            acceleration_units='m/s^2; D input divided once by0.1; oldest to newest',
            history_equals_next_observation=True),
            float32=physical_panels(packed, s32, r32), float64=physical_panels(packed, s64, r64),
            input_distribution=dict(reference_rms=float(np.sqrt(np.mean(packed['real']**2))),
                visited_rms=float(np.sqrt(np.mean(packed['rollout']**2))),
                replay_rms=float(np.sqrt(np.mean(train_fake**2))),
                replay_windows=len(train_fake), fake_episode_groups=len(groups)),
            gradients=dict(real=rg, visited_fake=fg),
            loss_components=dict(classification=float(classification),
                real_r1_5=5*rg['r1_mean'], logit_l2_001=.01*float(np.sum(parameters**2))))
        select = np.linspace(16, 1023, 16, dtype=int)
        origins = packed['rollout'][select]
        nearest = np.mean((origins[:, None]-packed['real'][None])**2, axis=-1).argmin(1)
        alpha = np.linspace(0, 1, 41)
        paths = origins[:, None]*(1-alpha[None, :, None])+packed['real'][nearest, None]*alpha[None, :, None]
        ps = score(d64, code, paths.reshape(-1, e.HISTORY)).reshape(paths.shape[:2])
        pr = np.maximum(0., 1.-.25*(ps-1.)**2)
        row['interpolation'] = dict(physical_execution=False,
            negative_score_steps=int(np.sum(np.diff(ps, axis=1) < -1e-8)),
            negative_reward_steps=int(np.sum(np.diff(pr, axis=1) < -1e-8)), total_steps=16*40,
            zero_origin_rewards=int(np.sum(pr[:, 0] == 0)),
            score_at_fractions={str(a):describe(ps[:, i]) for i,a in enumerate(alpha) if i in (0,10,20,30,40)},
            first_reward_above_001_fraction=[float(alpha[np.flatnonzero(p>.01)[0]]) if np.any(p>.01) else None for p in pr])
        row['smoothing'] = []
        noise_rng = np.random.RandomState(23001)
        eps = noise_rng.normal(size=(32, e.HISTORY))
        eps = np.r_[eps, -eps]
        reference_rms = float(np.sqrt(np.mean(e.reference()**2)))
        save = dict(interpolation_alpha=alpha, interpolation_score=ps, interpolation_reward=pr,
                    smoothing_noise=eps, **{k:packed[k] for k in ('real','rollout','forks','gains','gain_values','fork_indices')})
        for relative_sigma in SIGMAS:
            sigma = relative_sigma*reference_rms/e.ACC_SCALE
            rewards = {}
            for key in ('real','rollout','forks','gains'):
                x = packed[key]
                if sigma == 0:
                    rewards[key] = r64[key]
                else:
                    augmented = x.reshape(-1, e.HISTORY)[:, None]+sigma*eps[None]
                    sampled = score(d64, code, augmented.reshape(-1, e.HISTORY), batch_size=2048)
                    rewards[key] = np.maximum(0., 1.-.25*(sampled-1.)**2).reshape(-1, len(eps)).mean(1).reshape(x.shape[:-1])
                save[f'smooth_{relative_sigma:g}_{key}'] = rewards[key]
            panel = physical_panels(packed, {}, rewards)
            panel.update(relative_sigma=relative_sigma, sigma_m_s2=relative_sigma*reference_rms)
            row['smoothing'].append(panel)
            print('SMOOTH',label,relative_sigma,'forks',panel['forks']['accuracy_with_half_ties'],
                  'gain_rank',panel['gains']['rank']['accuracy_with_half_ties'],flush=True)
        np.savez_compressed(output/(label+'.npz'), **save)
        assert original == network_hashes(model)
        results['parents'][label] = row
        write(output/'summary.json', results)
        model.get_env().close()
        print('AUDIT',label,'correct',row['correctness'],'gradients',row['gradients'],flush=True)
    for field in ('inputs','sources'):
        assert all(e.sha256(Path(p))==digest for p,digest in manifest[field].items())
    results.update(status='complete',elapsed_s=time.monotonic()-started,ppo_updates=0,d_updates=0,
                   original_networks_sources_data_unchanged=True)
    write(output/'summary.json',results)
    print('COMPLETE',results['elapsed_s'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
