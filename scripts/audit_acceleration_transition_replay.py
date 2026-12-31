"""Reproduce frozen tangent controls, full rollout replay, and sampled-action forks."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from myo import vertical_acceleration_protocol as baseline
from myo import vertical_acceleration_native_preview as preview
from myo.train_vertical_ppo import write_json
import audit_acceleration_transitions as audit
from audit_acceleration_transition_precision import tangent


def preview_tangents(source):
    model, _, _ = baseline.load(source/'ready.zip')
    path = audit.path(model)
    control, _, _ = preview.load('runs/acceleration_native_single/preview_direct_seed0/start.zip')
    errors = []
    for key, value in model.policy.state_dict().items():
        other = control.policy.state_dict()[key]
        if other.shape != value.shape:
            other = other[:, :22]
        errors.append(float((value-other).abs().max()))
    obs = np.array([r[1] for r in path])
    mean_error = float(abs(audit.distribution(model, obs)[0]-audit.distribution(control, obs)[0]).max())
    assert max(errors) == 0. and mean_error < 1e-7
    result = dict(shared_weight_max_abs=max(errors), initial_mean_max_abs=mean_error,
        initial_baseline=tangent(model, path), initial_preview=tangent(control, path))
    control, _, meta = preview.load('runs/acceleration_native_single/preview_direct_seed0/best.zip')
    result['success_preview_same_states'] = tangent(control, path)
    result['preview_best_sha256'] = meta['checkpoint_sha256']
    return result


def replay(source, root):
    result = {}
    for label in ('ready', 'discovery_end', 'last'):
        model, env, meta = baseline.load(source/(label+'.zip'), resume=True)
        b = np.load(root/(label+'_rollout.npz'))
        obs = env.reset()[0] if model._last_obs is None or env.done else env.observation()
        max_obs, rewards, dones = 0., [], []
        for i, action in enumerate(b['actions'][:, 0]):
            max_obs = max(max_obs, float(abs(obs-b['observations'][i, 0]).max()))
            obs, reward, done, truncated, _ = env.step(action)
            assert not truncated
            rewards.append(reward)
            dones.append(done)
            if done:
                obs = env.reset()[0]
        values = np.r_[b['values'][:, 0], audit.value(model, obs)]
        actual = np.zeros(1024)
        running = 0.
        for i in range(1023, -1, -1):
            mask = not dones[i]
            delta = rewards[i]+model.gamma*values[i+1]*mask-values[i]
            running = delta+model.gamma*model.gae_lambda*mask*running
            actual[i] = running
        error = float(abs(actual-b['advantages'][:, 0]).max())
        assert max_obs == 0. and error < 1e-5
        result[label] = dict(observations_max_error=max_obs,
            rewards_max_error=float(abs(np.array(rewards)-b['rewards'][:, 0]).max()),
            all1024_gae_max_error=error, bootstrap_value=values[-1], last_done=dones[-1],
            checkpoint_sha256=meta['checkpoint_sha256'])
    return result


def actual_forks(source, root):
    rows = json.loads((root/'last_transitions.json').read_text())
    data = np.load(root/'last_rollout.npz')
    selected = {r['index']: r for r in rows if abs(r['time_s']-.24) < 1e-8
        and r['advantage'] > 0 and r['centered_advantage'] > 0
        and r['log_probability_change'] > .01 and r['action'][1] > r['mean_before'][1]}
    model, env, _ = baseline.load(source/'last.zip', resume=True)
    obs = env.reset()[0] if model._last_obs is None or env.done else env.observation()
    snapshots = {}
    for i in range(max(selected)+1):
        if i in selected:
            snapshots[i] = env.snapshot()
        obs, _, done, _, _ = env.step(data['actions'][i, 0])
        if done:
            obs = env.reset()[0]
    result = dict(selection='all matching raw/centered advantage>0, lower command>mean, logp change>.01 at t=.24', rows=[])
    for i, row in selected.items():
        end = next(j for j in range(i, len(rows)) if rows[j]['done'])
        future = data['actions'][i+1:end+1, 0]
        branches = {}
        for sign, key in ((-1, 'lower_minus'), (0, 'original'), (1, 'lower_plus')):
            command = np.array(row['action'])
            command[1] += sign*.003
            branches[key] = audit.branch(model, snapshots[i], data['observations'][i, 0], command, future, None)
        error = abs(branches['original']['gae']-row['advantage'])
        assert error < 1e-4
        result['rows'].append(dict(rollout_index=i, transition=row,
            original_gae_replay_error=error, branches=branches))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('runs/acceleration_protocol_baseline/ACC-B01'))
    parser.add_argument('--audit', type=Path, default=Path('runs/acceleration_transition_audit/ACC-T01'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    started = time.monotonic()
    for name, result in (('preview_tangents', preview_tangents(args.source)),
                         ('rollout_replay', replay(args.source, args.audit)),
                         ('actual_forks', actual_forks(args.source, args.audit))):
        write_json(args.output/(name+'.json'), result)
        print(name, 'passed', flush=True)
    print('elapsed', time.monotonic()-started, flush=True)
