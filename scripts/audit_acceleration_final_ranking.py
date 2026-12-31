"""Frozen ACC-LS01 final D: physical samples, matched windows and local branches."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.stats import spearmanr
import torch
from torch.nn import functional as F

from myo import vertical_acceleration_least_squares as experiment
from myo.train_vertical_ppo import write_json
from myo.vertical_motion_ppo import parameter_hash

native = experiment.native


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(commands, name, family, source=None, saved=None):
    env = native.AccelerationEnv('direct')
    env.reset(seed=0)
    samples, histories, scored = [], [], []
    for action in commands:
        _, _, _, _, info = env.step(action)
        samples.append([env.physical.time, env.physical.position, env.physical.velocity,
                        info['acceleration_m_s2'], info['target_acceleration_m_s2'], *action, 0.])
        histories.append(info['amp_history'].tolist())
        scored.append(info['reward_scored'])
        if env.done:
            break
    assert env.done and not info['physical_failure'], name
    assert len(samples) == 30, name
    error = 0.
    if saved is not None:
        error = float(abs(np.array(saved)[:, :7]-np.array(samples)[:, :7]).max())
        assert error < 1e-9, (name, error)
    return dict(name=name, family=family, source=source, replay_max_error=error,
                samples=samples, histories=histories, scored=scored)


def archived_samples(root):
    paths = sorted(root.glob('evaluation_*.json')) + [root/'initial_evaluation.json',
        root/'selected_sampled_evaluation.json', root/'last_sampled_evaluation.json']
    records, hashes = [], {}
    for path in paths:
        hashes[str(path)] = sha256(path)
        for case in json.loads(path.read_text())['cases']:
            samples = np.asarray(case['samples'])
            records.append(collect(samples[:, 5:7], path.stem+f"_seed{case['seed']}",
                'sampled' if 'sampled' in path.name else 'mean', str(path), samples))
    path = root/'last_physical_controls.json'
    hashes[str(path)] = sha256(path)
    for name, case in json.loads(path.read_text())['controllers'].items():
        samples = np.asarray(case['samples'])
        records.append(collect(samples[:, 5:7], name, 'control', str(path), samples))
    return records, hashes


def witness_grid():
    witness = native.witness()
    base = witness['baseline']
    signal = witness['commands']-base
    records = []
    for gain in (-1., -.5, 0., .25, .5, .75, 1., 1.25, 1.5, 2.):
        for shift in (-3, -2, -1, 0, 1, 2, 3):
            index = np.arange(30)-shift
            offset = np.zeros_like(signal)
            valid = (index >= 0) & (index < len(signal))
            offset[valid] = signal[index[valid]]
            commands = base+gain*offset
            assert np.all((commands >= 0) & (commands <= 1))
            record = collect(commands, f'grid_gain{gain:g}_shift{shift*20:+d}ms', 'grid')
            record.update(command_gain=gain, command_shift_ms=shift*20)
            records.append(record)
    return records


def final_mean_branches(root):
    case = json.loads((root/'last_evaluation.json').read_text())['cases'][0]
    commands = np.array(case['samples'])[:, 5:7]
    records, pairs = [], []
    for index in (2, 6, 12, 18):
        for muscle in (0, 1):
            names = []
            for sign in (-1, 1):
                actions = commands.copy()
                actions[index, muscle] += sign*.003
                assert np.all((actions >= 0) & (actions <= 1))
                name = f'branch_t{index*20}ms_m{muscle}_{sign:+d}'
                names.append(name)
                record = collect(actions, name, 'branch')
                record.update(branch_index=index, branch_muscle=muscle)
                records.append(record)
            pairs.append(dict(time_ms=index*20, muscle=muscle, minus=names[0], plus=names[1]))
    return records, pairs


@torch.no_grad()
def grade(model, records):
    for record in records:
        h = torch.tensor(record['histories'], dtype=torch.float32)
        refs = torch.tensor(np.repeat(native.skills()[0].features()[None], len(h), axis=0))
        targets = native.expected_history(h, refs)
        mask = h[:, 3*native.HISTORY:] > 0
        error = ((h[:, :native.HISTORY]-targets[:, :native.HISTORY]).square()*mask).sum(-1)/mask.sum(-1)
        z = model.policy.mlp_extractor.encoder(refs)
        scores = model.discriminator(h, z)
        rewards = (2*F.softplus(scores/20)).clamp(max=20).numpy().astype(float)
        valid = np.array(record['scored'])
        rewards[~valid] = 0.
        samples = np.array(record['samples'])
        samples[:, -1] = rewards
        discount = .99**np.arange(len(samples))
        record.update(samples=samples.tolist(), window_mse=error.numpy().astype(float).tolist(),
            d_scores=scores.numpy().astype(float).tolist(), rewards=rewards.tolist(),
            discounted_return=float(discount@rewards), **native.metrics(samples))
        record['discounted_window_mse'] = float(discount[valid]@error.numpy()[valid]/discount[valid].sum())
        record['discounted_instant_mse'] = float(discount[valid]@((samples[valid, 3]-samples[valid, 4])/.1)**2/discount[valid].sum())


def ranking(error, reward):
    error, reward = np.asarray(error, float), np.asarray(reward, float)
    i, j = np.triu_indices(len(error), 1)
    de, dr = error[i]-error[j], reward[i]-reward[j]
    valid = abs(de) > 1e-10*np.maximum(1., np.maximum(abs(error[i]), abs(error[j])))
    tied = abs(dr) <= 1e-9
    near = valid & (np.minimum(error[i], error[j]) > 1e-10)
    near &= np.maximum(error[i], error[j]) <= 1.25*np.minimum(error[i], error[j])

    def counts(selected):
        total = int(selected.sum())
        correct = int(np.sum(selected & ~tied & (de*dr < 0)))
        return dict(total=total, correct=correct, ties=int(np.sum(selected & tied)),
                    fraction=correct/total if total else None)

    rho = None
    if len(error) > 1 and np.ptp(error) > 1e-10 and np.ptp(reward) > 1e-9:
        rho = float(spearmanr(error, reward).statistic)
    return dict(n=len(error), spearman_error_reward=rho, all=counts(valid), near=counts(near))


def distinct(records):
    unique, duplicates, seen = [], [], {}
    for record in records:
        digest = hashlib.sha256(np.round(np.array(record['samples'])[:, :5], 10).tobytes()).hexdigest()
        if digest in seen:
            duplicates.append(dict(name=record['name'], same_as=seen[digest]))
        else:
            seen[digest] = record['name']; unique.append(record)
    return unique, duplicates


def summarize(records):
    groups = {'all': distinct(records)[0]}
    groups.update({family: distinct([r for r in records if r['family'] == family])[0]
                   for family in ('mean', 'sampled', 'control', 'grid')})
    result = {}
    for label, rows in groups.items():
        result[label] = dict(profile=ranking([r['normalized_profile_mse'] for r in rows],
                                             [r['discounted_return'] for r in rows]),
                             matched_windows=ranking([r['discounted_window_mse'] for r in rows],
                                                     [r['discounted_return'] for r in rows]))
        phases = []
        for index in range(5, 30):
            error = [r['window_mse'][index] for r in rows]
            reward = [r['rewards'][index] for r in rows]
            phases.append(dict(time_ms=index*20, **ranking(error, reward)))
        result[label]['by_phase'] = phases
        result[label]['phase_pooled'] = {}
        for subset in ('all', 'near'):
            counts = {key: sum(phase[subset][key] for phase in phases) for key in ('total', 'correct', 'ties')}
            counts['fraction'] = counts['correct']/counts['total'] if counts['total'] else None
            result[label]['phase_pooled'][subset] = counts
    return result


def inverted_pairs(records):
    result = []
    for i, first in enumerate(records):
        for second in records[i+1:]:
            better, worse = sorted((first, second), key=lambda r: r['discounted_window_mse'])
            gap = worse['discounted_return']-better['discounted_return']
            if gap > 1e-9 and worse['discounted_window_mse'] > better['discounted_window_mse']+1e-10:
                result.append(dict(better=better['name'], worse=worse['name'], reward_gap=gap,
                    better_window_mse=better['discounted_window_mse'],
                    worse_window_mse=worse['discounted_window_mse'],
                    better_profile_mse=better['normalized_profile_mse'],
                    worse_profile_mse=worse['normalized_profile_mse']))
    return sorted(result, key=lambda row: (-row['reward_gap'], row['better'], row['worse']))


def grade_branches(records, pairs):
    lookup = {r['name']: r for r in records}
    for pair in pairs:
        minus, plus = lookup[pair['minus']], lookup[pair['plus']]
        start = minus['branch_index']
        discount = .99**np.arange(30-start)
        valid = np.array(minus['scored'][start:])
        de = np.array(plus['window_mse'][start:])-minus['window_mse'][start:]
        dr = np.array(plus['rewards'][start:])-minus['rewards'][start:]
        dprofile = plus['normalized_profile_mse']-minus['normalized_profile_mse']
        pair.update(delta_profile_mse=dprofile, delta_window_mse=float(discount[valid]@de[valid]),
                    delta_return=float(discount@dr),
                    profile_order_correct=bool(dprofile*(discount@dr) < 0),
                    matched_order_correct=bool((discount[valid]@de[valid])*(discount@dr) < 0),
                    changed_scored_windows=int(np.sum(valid & (abs(de) > 1e-10))),
                    correct_changed_windows=int(np.sum(valid & (abs(de) > 1e-10) & (de*dr < 0))))
    return pairs


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    started = time.monotonic()
    source = Path(__file__)
    shutil.copy2(source, args.output/source.name)
    shutil.copy2('docs/acceleration-final-discriminator-ranking.md', args.output/'protocol.md')
    model, env, metadata = experiment.load(args.run/'last.zip')
    model.policy.set_training_mode(False)
    model.discriminator.eval()
    before = dict(policy=parameter_hash(model.policy), discriminator=parameter_hash(model.discriminator))
    records, source_hashes = archived_samples(args.run)
    print('Archived physical replays', len(records), flush=True)
    records += witness_grid()
    print('With physical grid', len(records), flush=True)
    branches, pairs = final_mean_branches(args.run)
    grade(model, records+branches)
    pairs = grade_branches(branches, pairs)
    # Identical complete physical outcomes get one vote in each pooled panel.
    unique, duplicates = distinct(records)
    # Check that grading archived last executions reproduces their original D rewards.
    last_rewards = json.loads((args.run/'last_evaluation.json').read_text())['cases'][0]['samples']
    last = next(r for r in records if r['name'] == 'evaluation_0188416_seed0')
    reward_error = float(abs(np.array(last_rewards)[:, -1]-last['rewards']).max())
    assert reward_error < 1e-6, reward_error
    after = dict(policy=parameter_hash(model.policy), discriminator=parameter_hash(model.discriminator))
    assert before == after
    assert sha256(args.run/'last.zip') == metadata['checkpoint_sha256']
    for path, digest in source_hashes.items():
        assert sha256(Path(path)) == digest
    report = dict(study='ACC-LS-RANK-01 v1.0', status='complete',
        checkpoint=str(args.run/'last.zip'), checkpoint_sha256=metadata['checkpoint_sha256'],
        checkpoint_steps=model.num_timesteps, weights_before=before, weights_after=after,
        script_sha256=sha256(source), archive_sha256=source_hashes,
        cpu=sorted(os.sched_getaffinity(0)), nice=os.getpriority(os.PRIO_PROCESS, 0),
        torch_threads=torch.get_num_threads(), ppo_updates=0, discriminator_updates=0,
        raw_trajectories=len(records), unique_trajectories=len(unique), duplicates=duplicates,
        metrics=summarize(records), branches=pairs,
        strongest_matched_inversions=inverted_pairs(unique)[:50],
        last_reward_recompute_max_error=reward_error,
        replay_max_error=max(r['replay_max_error'] for r in records),
        elapsed_s=time.monotonic()-started)
    write_json(args.output/'summary.json', report)
    write_json(args.output/'trajectories.json', dict(trajectories=records, branches=branches))
    fields = ['name', 'family', 'normalized_profile_mse', 'profile_nrmse', 'active_nrmse',
              'waveform_gain', 'discounted_window_mse', 'discounted_instant_mse', 'discounted_return']
    with (args.output/'ranking.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows({k: r[k] for k in fields} for r in unique)
    env.close()
    print(json.dumps({k: v for k, v in report.items() if k in
        ('raw_trajectories', 'unique_trajectories', 'replay_max_error', 'elapsed_s')}, indent=2), flush=True)
    for name, entry in report['metrics'].items():
        print(name, 'profile', entry['profile']['all'], 'matched', entry['matched_windows']['all'],
              'phase', entry['phase_pooled'], flush=True)
    print('local branches', sum(p['matched_order_correct'] for p in pairs), '/', len(pairs), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('runs/acceleration_least_squares/ACC-LS01'))
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
