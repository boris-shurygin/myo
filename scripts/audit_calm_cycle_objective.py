"""Frozen CALM objective on native full/partial cycles and stationary controls.

The validated non-adversarial hierarchy supplies muscle commands. Its latent
codes are never sent to CALM D. Every behavior is scored with exactly the same
CALM code sequence of the original desired motion in each alignment.
"""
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

from myo.train_vertical_hierarchy import load_training_high
from myo.train_vertical_ppo import write_json
from myo.vertical_calm import SCALES
from myo.vertical_calm_gate import load_gate
from myo.vertical_hierarchy import HierarchyEnv, Task
from myo.vertical_motion_ppo import parameter_hash
from audit_vertical_calm_successful import causal_histories, references, phase_labels, distances


VARIANTS = ('full', 'half', 'hold_start', 'hold_center', 'small_cycle')
ALIGNMENTS = ('runtime_preview_200ms', 'held_clip_2s', 'covered_history')


class BehaviorTask:
    def __init__(self, original, variant):
        self.original, self.variant = original, variant

    def reference(self, t):
        q, v = self.original.reference(t)
        start = self.original.start_m
        if self.variant == 'half':
            return start+.5*(q-start), .5*v
        if self.variant == 'hold_start':
            return start, 0.
        if self.variant == 'hold_center':
            return (start+self.original.end_m)/2, 0.
        if self.variant == 'small_cycle':
            # A smooth 2-Hz target within 2mm of the initial pose, starting
            # with q=start,v=0. Actual q/v still come ONLY from MuJoCo.
            omega = 4*np.pi
            return start+.001*(1-np.cos(omega*t)), .001*omega*np.sin(omega*t)
        if self.variant != 'full':
            raise ValueError(self.variant)
        return q, v


def collect_native(actor, task, seconds):
    env = HierarchyEnv(actor.executor_bundle, 0, 'validation', seconds, upper_repeat=5)
    trajectories = {}
    try:
        env.reset(seed=63000, options={'task': asdict(task)})
        saved = env.snapshot()
        for variant in VARIANTS:
            # Restore muscle/fiber/activation/FIFO state, not only position.
            env.restore(saved)
            initial = np.array([env.physical.position, env.physical.velocity])
            initial_state = env.state_observation().copy()
            env.motion = BehaviorTask(task, variant)
            obs = env.observation()
            rows = []
            for _ in range(round(seconds/.1)):
                action, _ = actor.predict(obs, deterministic=True)
                obs, _, failed, done, info = env.step(action)
                rows.extend(info['lower_samples'])
                if failed:
                    raise RuntimeError(f'Native physical failure: {task.name}/{variant}')
                if done:
                    break
            rows = np.array(rows)
            if len(rows) != round(seconds/.02):
                raise RuntimeError('Counterfactual episodes must have equal complete duration')
            trajectories[variant] = dict(times=rows[:, 0], qv=np.vstack((initial, rows[:, 1:3])),
                                         initial_state=initial_state, telemetry=rows[:, :11])
        first = trajectories['full']
        for trajectory in trajectories.values():
            np.testing.assert_array_equal(first['initial_state'], trajectory['initial_state'])
            np.testing.assert_allclose(first['times'], trajectory['times'], rtol=0, atol=1e-9)
        return trajectories
    finally:
        env.close()


@torch.no_grad()
def score_histories(model, history, codes):
    parts = []
    for start in range(0, len(history), 256):
        h = torch.tensor(history[start:start+256], dtype=torch.float32)
        z = torch.tensor(codes[start:start+256], dtype=torch.float32)
        parts.append(model.discriminator(h, z).numpy())
    logits = np.concatenate(parts)
    return logits, np.minimum(20., 2*np.logaddexp(0., logits))


def reward_stats(rewards, logits, mask):
    values = rewards[mask]
    if not len(values):
        return dict(samples=0)
    return dict(samples=int(mask.sum()), reward_mean=float(values.mean()), reward_sum=float(values.sum()),
                reward_integral_s=float(values.sum()*.02),
                reward_below_1e3_fraction=float(np.mean(values < .001)),
                logit_mean=float(logits[mask].mean()))


def masks_for(task, times):
    desired, phases = phase_labels(task, times)
    complete = (times >= task.onset_s-1e-9) & (times <= task.onset_s+2*task.duration_s+1e-9)
    # One mm/s is a fixed diagnostic threshold, not a new learning reward.
    active = complete & (abs(desired[:, 1]) > .001)
    return desired, dict(all=np.ones(len(times), dtype=bool), complete_cycles=complete, active=active,
        allowed_pause=complete & ~active,
        braking=active & (phases == 'braking'),
        first_cycle=complete & (times <= task.onset_s+task.duration_s+1e-9),
        second_cycle=complete & (times > task.onset_s+task.duration_s+1e-9))


def aggregate(episodes):
    rows = []
    for split in ('train', 'validation', 'all'):
        selected = [e for e in episodes if split == 'all' or e['split'] == split]
        for alignment in ALIGNMENTS:
            for region in ('all', 'complete_cycles', 'active', 'allowed_pause', 'braking'):
                for variant in VARIANTS[1:]:
                    good = np.array([e['scores'][alignment]['full']['regions'][region]['reward_mean'] for e in selected])
                    bad = np.array([e['scores'][alignment][variant]['regions'][region]['reward_mean'] for e in selected])
                    rows.append(dict(split=split, alignment=alignment, region=region, variant=variant,
                        tasks=len(selected), full_above_variant=int(np.sum(good > bad+1e-6)),
                        ties=int(np.sum(abs(good-bad) <= 1e-6)),
                        full_reward_mean=float(good.mean()), variant_reward_mean=float(bad.mean()),
                        paired_reward_margin_mean=float((good-bad).mean())))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, default=Path('runs/calm_exploration/calibrated_gate_32k/last.zip'))
    p.add_argument('--stand', type=Path, default=Path('runs/ase_vertical/stand.json'))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    started = time.monotonic()
    stand = json.loads(args.stand.read_text())
    actor, hierarchy, hm = load_training_high(stand['controller'])
    if hm['checkpoint_sha256'] != stand['checkpoint_sha256']:
        raise ValueError('Selected validated hierarchy identity mismatch')
    model, calm_env, cm = load_gate(args.controller)
    if hierarchy.physical.contract() != calm_env.physical.contract():
        raise ValueError('Reference producer and discriminator physics differ')
    hashes = dict(actor=parameter_hash(actor.policy), lower=parameter_hash(hierarchy.executor.policy),
                  calm_policy=parameter_hash(model.policy), discriminator=parameter_hash(model.discriminator))
    args.output.mkdir(parents=True)
    episodes = []; raw = {}
    summary = dict(status='running', controller_sha256=cm['checkpoint_sha256'],
        hierarchy_sha256=hm['checkpoint_sha256'], physical_contract=hierarchy.physical.contract(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        primary_alignment=ALIGNMENTS[0], alignments=list(ALIGNMENTS), variants=list(VARIANTS),
        history_frames=10, history_span_s=.18, timestep_s=.02, seconds=12., gamma=.99,
        active_velocity_threshold_m_s=.001, training_updates=0, final_test_opened=False,
        torch_threads=torch.get_num_threads(), nice=os.getpriority(os.PRIO_PROCESS, 0),
        cpu_affinity=sorted(os.sched_getaffinity(0)), episodes=[])
    tasks = [(split, Task(f'objective_{split}_{family}', family, -width, width, period, repeat=True))
             for split, width, period in (('train', .016, 4.8), ('validation', .0135, 5.2))
             for family in ('sine', 'oscillate', 'fast_up', 'slow_up')]
    for i, (split, task) in enumerate(tasks):
        native = collect_native(actor, task, 12.)
        times = native['full']['times']
        desired, masks = masks_for(task, times)
        active = masks['active']; complete = masks['complete_cycles']
        raw[f'{i}_times'] = times; raw[f'{i}_desired'] = desired
        for region, mask in masks.items():
            raw[f'{i}_mask_{region}'] = mask
        entry = dict(split=split, task=asdict(task), behaviors={}, scores={})
        histories = {}
        for variant, trajectory in native.items():
            qv = trajectory['qv']
            error = qv[1:]-desired
            excursion = float(np.ptp(qv[1:][complete, 0])*1000)
            intended = np.array([BehaviorTask(task, variant).reference(float(t)) for t in times])
            tracking = qv[1:]-intended
            good = (abs(error[:, 0]) <= .005) & (abs(error[:, 1]) <= .03)
            entry['behaviors'][variant] = dict(excursion_mm=excursion,
                desired_excursion_mm=float(np.ptp(desired[complete, 0])*1000),
                position_rmse_mm=float(np.sqrt(np.mean(error[complete, 0]**2))*1000),
                velocity_rmse_mm_s=float(np.sqrt(np.mean(error[complete, 1]**2))*1000),
                own_command_rmse_mm=float(np.sqrt(np.mean(tracking[complete, 0]**2))*1000),
                in_tolerance=float(good[complete].mean()), phase_passed=bool(good[complete].mean() >= .9))
            histories[variant] = (causal_histories(qv)/SCALES).reshape(-1, 20)
            raw[f'{i}_{variant}_qv'] = qv
            raw[f'{i}_{variant}_telemetry'] = trajectory['telemetry']
        for alignment in ALIGNMENTS:
            reference, anchor = references(task, times, alignment)
            with torch.no_grad():
                codes = model.policy.mlp_extractor.encoder(torch.tensor(reference)).numpy()
            raw[f'{i}_{alignment}_reference'] = reference
            raw[f'{i}_{alignment}_codes'] = codes
            raw[f'{i}_{alignment}_anchor'] = anchor
            entry['scores'][alignment] = {}
            for variant, h in histories.items():
                logits, rewards = score_histories(model, h, codes)
                compatibility = distances(h, reference)
                entry['scores'][alignment][variant] = dict(
                    regions={name: reward_stats(rewards, logits, mask) for name, mask in masks.items()},
                    discounted_return=float(np.sum(rewards*.99**np.arange(len(rewards)))),
                    compatibility=float(np.mean(compatibility[complete] <= 1.)))
                raw[f'{i}_{alignment}_{variant}_logits'] = logits
                raw[f'{i}_{alignment}_{variant}_rewards'] = rewards
                raw[f'{i}_{alignment}_{variant}_distance'] = compatibility
        # Conditioning control on the SAME native hold history; no new physics.
        hold = Task('legitimate_hold', 'hold', task.start_m, task.start_m)
        reference, _ = references(hold, times, ALIGNMENTS[0])
        with torch.no_grad():
            codes = model.policy.mlp_extractor.encoder(torch.tensor(reference)).numpy()
        logits, rewards = score_histories(model, histories['hold_start'], codes)
        entry['legitimate_hold_control'] = reward_stats(rewards, logits, complete)
        raw[f'{i}_legitimate_hold_rewards'] = rewards
        episodes.append(entry)
        summary.update(episodes=episodes, elapsed_s=time.monotonic()-started)
        write_json(args.output/'summary.json', summary)
        a = entry['scores'][ALIGNMENTS[0]]
        print(json.dumps(dict(task=task.name, full_passed=entry['behaviors']['full']['phase_passed'],
            full_rmse_mm=entry['behaviors']['full']['position_rmse_mm'],
            active_reward={v:a[v]['regions']['active']['reward_mean'] for v in VARIANTS})), flush=True)
    assert hashes == dict(actor=parameter_hash(actor.policy), lower=parameter_hash(hierarchy.executor.policy),
                          calm_policy=parameter_hash(model.policy), discriminator=parameter_hash(model.discriminator))
    np.savez_compressed(args.output/'traces.npz', **raw)
    summary.update(status='complete', elapsed_s=time.monotonic()-started, weights_unchanged=True,
        full_passed=sum(e['behaviors']['full']['phase_passed'] for e in episodes),
        full_total=len(episodes), physical_episodes=len(episodes)*len(VARIANTS),
        aggregate=aggregate(episodes),
        interpretation='Fixed E/D, native counterfactuals, identical original-reference code sequence per alignment. '
            'All variants count in reward comparison, including phase-free-compatible ones. '
            'Covered-history is an alignment diagnostic, not an implemented training change.')
    write_json(args.output/'summary.json', summary)
    print(json.dumps(dict(full_passed=summary['full_passed'], full_total=summary['full_total'],
        physical_episodes=summary['physical_episodes'], elapsed_s=summary['elapsed_s'], weights_unchanged=True)), flush=True)
    actor.get_env().close(); model.get_env().close()


if __name__ == '__main__':
    main()
