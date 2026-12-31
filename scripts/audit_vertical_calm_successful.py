"""Read-only D audit on the validated hierarchy and physical counterexamples."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from myo.train_vertical_hierarchy import load_training_high
from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CLIP_TIMES, HISTORY_TIMES, SCALES, catalog, features
from myo.vertical_calm_reward import load_reward
from myo.vertical_hierarchy import HierarchyEnv, Task
from myo.vertical_motion_ppo import parameter_hash
from train_vertical_calm_quality import load_quality


NATIVE_VARIANTS = ('good', 'offset_plus', 'offset_minus', 'opposite_goal', 'oscillating_goal', 'stuck_start')
ALIGNMENTS = ('runtime_preview_200ms', 'covered_history', 'held_clip_2s')


class AlteredTask:
    def __init__(self, task, variant):
        self.task, self.variant = task, variant

    def reference(self, t):
        q, v = self.task.reference(t)
        if self.variant == 'offset_plus': return q+.010, v
        if self.variant == 'offset_minus': return q-.010, v
        if self.variant == 'opposite_goal': return -q, -v
        if self.variant == 'stuck_start': return self.task.start_m, 0.
        if self.variant == 'oscillating_goal':
            w = 2*np.pi*2.
            return q+.006*np.sin(w*t), v+.006*w*np.cos(w*t)
        return q, v


def causal_histories(qv):
    """qv includes reset at index0; rewards start at index1, oldest frame first."""
    index = np.maximum(0, np.arange(1, len(qv))[:, None]+np.arange(-9, 1))
    return np.asarray(qv)[index]


def references(task, times, alignment):
    if alignment == 'runtime_preview_200ms':
        # The old code is scored after its last action; refresh happens AFTER
        # reward at .20s, so the .20s history is still paired with start=0.
        ticks = np.rint(times/.02).astype(int)
        anchor = ((ticks-1)//10)*.2
    elif alignment == 'covered_history':
        anchor = np.maximum(0., times-.18)
    elif alignment == 'held_clip_2s':
        ticks = np.rint(times/.02).astype(int)
        anchor = ((ticks-1)//100)*2.
    else:
        raise ValueError(alignment)
    return np.array([features(task, a+CLIP_TIMES) for a in anchor]), anchor


def phase_labels(task, times):
    desired = np.array([task.reference(t) for t in times])
    acceleration = np.array([(task.reference(t+.002)[1]-task.reference(max(0., t-.002))[1])/.004
                             for t in times])
    labels = np.full(len(times), 'holding', dtype='<U16')
    moving = abs(desired[:, 1]) > .0001
    labels[moving] = 'approach'
    labels[moving & (desired[:, 1]*acceleration < -1e-9)] = 'braking'
    return desired, labels


def collect(model, task, variant, seed):
    env = HierarchyEnv(model.executor_bundle, 0, 'validation', 6., upper_repeat=5)
    try:
        env.reset(seed=seed, options={'task': asdict(task)})
        initial = np.array([env.physical.position, env.physical.velocity])
        env.motion = AlteredTask(task, variant)
        obs = env.observation()
        rows = []; failed = False
        for _ in range(60):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, failed, done, info = env.step(action)
            rows.extend(info['lower_samples'])
            if failed or done: break
        rows = np.array(rows)
        return rows[:, 0], np.vstack((initial, rows[:, 1:3])), bool(failed)
    finally:
        env.close()


@torch.no_grad()
def distances(history, reference):
    h = torch.as_tensor(history, dtype=torch.float32)
    r = torch.as_tensor(reference, dtype=torch.float32)
    result = []
    scale = torch.tensor(SCALES/np.array([.005, .03]), dtype=torch.float32)
    for start in range(0, len(h), 256):
        hh, rr = h[start:start+256], r[start:start+256]
        native = F.interpolate(rr.reshape(-1, 21, 2).transpose(1, 2),
                               size=101, mode='linear', align_corners=True)
        windows = native.unfold(-1, 10, 1).permute(0, 2, 3, 1)
        error = ((windows-hh.reshape(-1, 1, 10, 2))*scale).square().mean((-1, -2))
        result.append(error.min(-1).values.sqrt().numpy())
    return np.concatenate(result)


@torch.no_grad()
def score(model, history, reference):
    result = []
    for start in range(0, len(history), 512):
        h = torch.tensor(history[start:start+512], dtype=torch.float32)
        r = torch.tensor(reference[start:start+512], dtype=torch.float32)
        # Working hierarchy PCA/tanh codes are NEVER fed into the CALM D.
        z = model.policy.mlp_extractor.encoder(r)
        result.append(model.discriminator(h, z).numpy())
    return np.concatenate(result)


def reward(logit, temperature):
    return np.minimum(20., 2*np.logaddexp(0., np.asarray(logit)/temperature))


def stats(logits, mask):
    x = logits[mask]
    if not len(x): return {'samples': 0}
    return {'samples': len(x), 'acceptance': float(np.mean(x > 0)),
            'logit_mean': float(x.mean()), 'logit_median': float(np.median(x)),
            'reward_T1_mean': float(reward(x, 1.).mean()),
            'reward_T5_mean': float(reward(x, 5.).mean())}


def rank_stats(good, bad, mask):
    if not mask.any(): return {'samples': 0}
    delta = good[mask]-bad[mask]
    return {'samples': len(delta), 'good_above_bad': float(np.mean(delta > 1e-6)),
            'ties': float(np.mean(abs(delta) <= 1e-6)), 'logit_margin_mean': float(delta.mean()),
            'reward_margin_T1_mean': float((reward(good[mask], 1)-reward(bad[mask], 1)).mean()),
            'reward_margin_T5_mean': float((reward(good[mask], 5)-reward(bad[mask], 5)).mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stand', type=Path, default=Path('runs/ase_vertical/stand.json'))
    parser.add_argument('--original', type=Path, default=Path('runs/calm_quality/joint_32k/last.zip'))
    parser.add_argument('--calibrated', type=Path, default=Path('runs/calm_reward/local_calibration/calibrated.zip'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    torch.set_num_threads(1)
    started = time.monotonic()
    stand = json.loads(args.stand.read_text())
    actor, env, meta = load_training_high(stand['controller'])
    if meta['checkpoint_sha256'] != stand['checkpoint_sha256']:
        raise ValueError('Selected hierarchy identity mismatch')
    original, eo, mo = load_quality(args.original)
    calibrated, ec, mc = load_reward(args.calibrated)
    if not env.physical.contract() == eo.physical.contract() == ec.physical.contract():
        raise ValueError('Working hierarchy and D physics differ')
    hashes = {'actor': parameter_hash(actor.policy), 'lower': parameter_hash(env.executor.policy),
              'original': parameter_hash(original.policy), 'original_D': parameter_hash(original.discriminator),
              'calibrated': parameter_hash(calibrated.policy), 'calibrated_D': parameter_hash(calibrated.discriminator)}
    args.output.mkdir(parents=True)
    raw = {}; episodes = []
    tasks = [(split, t) for split in ('train', 'validation') for t in catalog(split)]
    summary = {'status': 'running', 'hierarchy_sha256': meta['checkpoint_sha256'],
               'original_sha256': mo['checkpoint_sha256'], 'calibrated_sha256': mc['checkpoint_sha256'],
               'physical_contract': env.physical.contract(),
               'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'torch_threads': torch.get_num_threads(), 'nice': os.getpriority(os.PRIO_PROCESS, 0),
               'cpu_affinity': sorted(os.sched_getaffinity(0)), 'test_opened': False,
               'training_updates': 0, 'episodes': []}
    for i, (split, task) in enumerate(tasks):
        variants = {}
        times = None
        for variant in NATIVE_VARIANTS:
            tt, qv, failed = collect(actor, task, variant, 61000+i)
            if times is None: times = tt
            if failed or not np.allclose(tt, times, atol=1e-9, rtol=0):
                raise RuntimeError(f'Physical counterexample failed or duration differed: {task.name}/{variant}')
            variants[variant] = qv
        desired, phases = phase_labels(task, times)
        reset_and_times = np.r_[0., times]
        variants['ideal_reference'] = np.array([task.reference(t) for t in reset_and_times])
        variants['synthetic_shift_plus'] = variants['good']+np.array([.010, 0.])
        variants['synthetic_shift_minus'] = variants['good']-np.array([.010, 0.])
        variants['synthetic_mirror'] = -variants['good']
        w = 2*np.pi*2.
        variants['synthetic_tremor'] = variants['good']+np.stack((
            .005*np.sin(w*reset_and_times), .005*w*np.cos(w*reset_and_times)), axis=-1)
        error = variants['good'][1:]-desired
        valid = times >= 1.-1e-9
        good_phase = (abs(error[:, 0]) <= .005) & (abs(error[:, 1]) <= .03)
        episode = {'split': split, 'task': asdict(task), 'native_samples': len(times),
                   'good_rmse_mm': float(np.sqrt(np.mean(error[valid, 0]**2))*1000),
                   'good_velocity_rmse_mm_s': float(np.sqrt(np.mean(error[valid, 1]**2))*1000),
                   'good_in_tolerance': float(good_phase[valid].mean()),
                   'good_passed': bool(good_phase[valid].mean() >= .9), 'alignments': {}}
        raw[f'{i}_time'] = times; raw[f'{i}_desired'] = desired
        for variant, qv in variants.items(): raw[f'{i}_{variant}'] = qv
        for alignment in ALIGNMENTS:
            reference, anchors = references(task, times, alignment)
            histories = {name: (causal_histories(qv)/SCALES).reshape(-1, 20)
                         for name, qv in variants.items()}
            distance = {name: distances(h, reference) for name, h in histories.items()}
            result = {'good_style_compatible': float((distance['good'][valid] <= 1.).mean()), 'models': {}}
            for name, model in (('original', original), ('calibrated', calibrated)):
                logits = {variant: score(model, h, reference) for variant, h in histories.items()}
                result['models'][name] = {
                    'good': stats(logits['good'], valid),
                    'good_phase_accurate': stats(logits['good'], valid & good_phase),
                    'ideal_reference': stats(logits['ideal_reference'], valid),
                    'phases': {phase: stats(logits['good'], phases == phase)
                               for phase in ('approach', 'braking', 'holding')}, 'counterexamples': {}}
                for variant in variants:
                    raw[f'{i}_{alignment}_{name}_{variant}_logit'] = logits[variant]
                    if variant in ('good', 'ideal_reference'): continue
                    bad_error = variants[variant][1:]-desired
                    phase_wrong = (abs(bad_error[:, 0]) > .005) | (abs(bad_error[:, 1]) > .03)
                    clear = valid & (distance['good'] <= 1.) & (distance[variant] > 1.)
                    result['models'][name]['counterexamples'][variant] = {
                        'all': rank_stats(logits['good'], logits[variant], valid),
                        'clear_style_pairs': rank_stats(logits['good'], logits[variant], clear),
                        'phase_wrong_samples': int((valid & phase_wrong).sum()),
                        'phase_wrong_but_style_compatible': int((valid & phase_wrong & (distance[variant] <= 1.)).sum()),
                        'bad_scores': stats(logits[variant], valid & phase_wrong)}
                # Keep the identical pair inputs across both D models/maps.
            raw[f'{i}_{alignment}_anchor'] = anchors
            for variant in variants: raw[f'{i}_{alignment}_{variant}_distance'] = distance[variant]
            episode['alignments'][alignment] = result
        episodes.append(episode)
        summary['episodes'] = episodes
        summary['elapsed_s'] = time.monotonic()-started
        write_json(args.output/'summary.json', summary)
        print(f'{i+1}/{len(tasks)} {task.name}: physical tracking RMSE={episode["good_rmse_mm"]:.3f}mm pass={episode["good_passed"]}', flush=True)
    assert hashes == {'actor': parameter_hash(actor.policy), 'lower': parameter_hash(env.executor.policy),
                      'original': parameter_hash(original.policy), 'original_D': parameter_hash(original.discriminator),
                      'calibrated': parameter_hash(calibrated.policy), 'calibrated_D': parameter_hash(calibrated.discriminator)}
    np.savez_compressed(args.output/'traces.npz', **raw)
    summary.update(status='complete', elapsed_s=time.monotonic()-started, weights_unchanged=True,
                   good_passed=sum(e['good_passed'] for e in episodes), good_total=len(episodes),
                   physical_counterexample_episodes=len(tasks)*len(NATIVE_VARIANTS))
    summary['meaning'] = ('Frozen networks, deterministic validated hierarchy; original intended q/v defines D reference, '
        'not the deliberately altered command. Synthetic variants never affect physics. Final test unopened. '
        'Pair ranking excludes style-compatible counterexamples only in the explicitly labelled clear_style_pairs statistic.')
    write_json(args.output/'summary.json', summary)
    print(json.dumps({k: summary[k] for k in ('good_passed', 'good_total', 'elapsed_s', 'weights_unchanged')}), flush=True)
    for model in (actor, original, calibrated): model.get_env().close()


if __name__ == '__main__':
    main()
