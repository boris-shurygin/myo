"""AWA03: paired local PPO rounds, one actor-label factor per adjacent comparison."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from myo import vertical_acceleration_window_amp as e
from scripts.audit_acceleration_window_amp import FORK_INDICES, cost, describe, make_buffer, network_hashes

PARENT = Path('runs/acceleration_window/ACC-WIN03')
DATA = Path('runs/acceleration_window_debug/AWA01')
PROTOCOL = Path('docs/acceleration-window-amp-debug.md')
ARMS = ('native', 'mc_value', 'mc_constant', 'physical_mc')


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def panel(model, snapshots):
    env = e.WindowEnv()
    model.bind(env)
    cases = []
    for deterministic, seeds in ((True, (0,)), (False, tuple(range(9301, 9305)))):
        for index in FORK_INDICES:
            for seed in seeds:
                torch.manual_seed(seed)
                env.restore(snapshots[index])
                obs = env.observation()
                a, rewards, physical_cost = [], [], []
                failed = False
                for _ in range(60):
                    command, _ = model.predict(obs, deterministic=deterministic)
                    obs, reward, terminated, truncated, info = env.step(command)
                    assert not truncated
                    a.append(info['acceleration_m_s2'])
                    rewards.append(reward)
                    if info['reward_scored']:
                        physical_cost.append(cost(info['amp_history'][None])[0])
                    if terminated:
                        failed = True
                        break
                metric = e.window_metrics(a)
                cases.append(dict(index=index, seed=seed, mode='mean' if deterministic else 'sampled',
                    failed=failed, m=metric['m'], coverage=metric['coverage'],
                    nearest_cost=float(np.mean(physical_cost)) if physical_cost else None,
                    reward_sum=float(np.sum(rewards)), acceleration_rms=float(np.sqrt(np.mean(np.array(a)**2)))))
    summary = {}
    for mode in ('mean', 'sampled'):
        selected = [r for r in cases if r['mode'] == mode]
        summary[mode] = dict(failures=sum(r['failed'] for r in selected),
            m=describe([r['m'] for r in selected]), nearest_cost=describe([r['nearest_cost'] for r in selected]),
            reward_sum=describe([r['reward_sum'] for r in selected]),
            acceleration_rms=describe([r['acceleration_rms'] for r in selected]))
    return dict(summary=summary, cases=cases)


def policy_variation(model, data):
    with torch.no_grad():
        dist = model.policy.get_distribution(torch.tensor(data['observations'][:, 0])).distribution
        mean, sigma = dist.mean.numpy(), dist.stddev.numpy()
    command = data['actions'][:, 0]
    return dict(conditional_mean_std=mean.std(0).tolist(),
        conditional_noise_std_mean=sigma.mean(0).tolist(),
        sampled_residual_rms=np.sqrt(np.mean((command-mean)**2, axis=0)).tolist(),
        mean_command_increment_rms=np.sqrt(np.mean(np.diff(mean, axis=0)**2, axis=0)).tolist(),
        sampled_command_increment_rms=np.sqrt(np.mean(np.diff(command, axis=0)**2, axis=0)).tolist(),
        acceleration=describe(data['accelerations']),
        acceleration_rms=float(np.sqrt(np.mean(data['accelerations']**2))),
        reference_acceleration_rms=float(np.sqrt(np.mean(e.reference()**2))))


def improvement(before, after):
    rows = []
    for mode in ('mean', 'sampled'):
        for index in FORK_INDICES:
            base = [r for r in before['cases'] if r['mode'] == mode and r['index'] == index]
            now = [r for r in after['cases'] if r['mode'] == mode and r['index'] == index]
            old_cost, new_cost = [float(np.mean([r['nearest_cost'] for r in group])) for group in (base, now)]
            rows.append(dict(mode=mode, index=index, before_cost=old_cost, after_cost=new_cost,
                relative_cost_change=(new_cost-old_cost)/old_cost,
                before_m=float(np.mean([r['m'] for r in base])),
                after_m=float(np.mean([r['m'] for r in now])),
                before_failures=sum(r['failed'] for r in base), after_failures=sum(r['failed'] for r in now)))
    result = {}
    for mode in ('mean', 'sampled'):
        group = [r for r in rows if r['mode'] == mode]
        change = [r['relative_cost_change'] for r in group]
        result[mode] = dict(improved_states=sum(x < 0 for x in change),
            relative_cost_change=describe(change), median_relative_cost_change=float(np.median(change)),
            before_failures=sum(r['before_failures'] for r in group), after_failures=sum(r['after_failures'] for r in group))
    return dict(summary=result, states=rows)


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    source = output/'sources'
    source.mkdir()
    torch.set_num_threads(1)
    started = time.monotonic()
    manifest = dict(study='ACC-WIN03-DEBUG-01', version='1.2', run='AWA03', base='PPO-MUSCLE-1.0',
        parent='ACC-WINDOW-03 v1.0', sources={}, originals={}, data={},
        resources=dict(cpu=sorted(os.sched_getaffinity(0)), nice=os.getpriority(os.PRIO_PROCESS, 0), threads=1),
        plan=dict(arms=ARMS, critic_targets='same native returns in all arms', maximum_updates_per_arm=80,
            ppo_rounds=8, discriminator_updates=0, evaluation_seconds=1.2, sampled_seeds=list(range(9301,9305)),
            contexts=FORK_INDICES, minibatch_shuffle_seed=16000))
    for path in (Path(__file__), Path('scripts/audit_acceleration_window_amp.py'), PROTOCOL):
        manifest['sources'][str(path)] = e.sha256(path)
        shutil.copy2(path, source/path.name)
    result = dict(status='running', parents={})
    for label, filename in (('best', 'best.zip'), ('last', 'last.zip')):
        directory = output/label
        directory.mkdir()
        for path in (PARENT/filename, Path(str(PARENT/filename)+'.metadata.json')):
            manifest['originals'][str(path)] = e.sha256(path)
        for path in (DATA/label/'rollout.npz', DATA/label/'physical_snapshots.pt'):
            manifest['data'][str(path)] = e.sha256(path)
        write(output/'protocol.json', manifest)
        data = dict(np.load(DATA/label/'rollout.npz'))
        snapshots = torch.load(DATA/label/'physical_snapshots.pt', weights_only=False)
        model, _, _ = e.load(PARENT/filename, resume=True)
        before_hash = network_hashes(model)
        variation = policy_variation(model, data)
        before = panel(model, snapshots)
        assert before_hash == network_hashes(model)
        model.get_env().close()
        parent = dict(variation=variation, before=before, arms={})
        write(directory/'before.json', parent)
        for arm in ARMS:
            model, _, _ = e.load(PARENT/filename, resume=True)
            frozen = network_hashes(model)[1:]
            model._setup_learn(1024, reset_num_timesteps=False)
            model.rollout_buffer = make_buffer(model, data)
            if arm == 'mc_value':
                advantage = data['mc_targets']-data['raw_values']
            elif arm == 'mc_constant':
                advantage = data['mc_targets']-data['mc_targets'].mean()
            elif arm == 'physical_mc':
                advantage = data['physical_mc']-data['physical_mc'].mean()
            else:
                advantage = data['native_advantages']
            model.rollout_buffer.advantages = advantage.astype(np.float32)[:, None].copy()
            np.testing.assert_array_equal(model.rollout_buffer.returns[:, 0], data['native_returns'])
            model.collection_audit = dict(offline=True)
            np.random.seed(16000)
            model.train()
            audit = copy.deepcopy(model.last_audit)
            if arm == 'native':
                original = json.loads((DATA/label/'local_update.json').read_text())['native_audit']
                assert audit == original, 'Native control must exactly reproduce AWA01'
            after = panel(model, snapshots)
            assert frozen == network_hashes(model)[1:]
            row = dict(audit=audit, after=after, comparison=improvement(before, after),
                policy_sha256=e.parameter_hash(model.policy), frozen_reward_unchanged=True)
            parent['arms'][arm] = row
            write(directory/(arm+'.json'), row)
            print('ARM', label, arm, 'accepted', audit['accepted_steps'], row['comparison']['summary'], flush=True)
            result['parents'][label] = parent
            write(output/'summary.json', result)
            model.get_env().close()
    for mapping in ('sources', 'originals', 'data'):
        assert all(e.sha256(Path(path)) == digest for path, digest in manifest[mapping].items())
    result.update(status='complete', elapsed_s=time.monotonic()-started,
                  original_checkpoints_sources_data_unchanged=True, d_updates=0)
    write(output/'summary.json', result)
    print('COMPLETE', result['elapsed_s'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
