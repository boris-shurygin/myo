"""Check D-only coverage controls on fresh, muscle-driven near-goal histories."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np
import torch

from myo.train_vertical_hierarchy import load_training_high
from myo.train_vertical_ppo import write_json
from myo.vertical_calm import SCALES
from myo.vertical_hierarchy import HierarchyEnv, Task
from myo.vertical_motion_ppo import parameter_hash
from train_vertical_calm_quality import load_quality
from probe_calm_discriminator_methodology import codes, scaled_clone


def collect(actor, task, offset):
    env = HierarchyEnv(actor.executor_bundle, 0, 'validation', 6., upper_repeat=5)
    try:
        env.reset(seed=75100, options={'task': asdict(task)})
        initial = np.array([env.physical.position, env.physical.velocity])
        env.motion = replace(task, start_m=task.start_m+offset, end_m=task.end_m+offset)
        obs = env.observation()
        rows = []; failed = False
        for _ in range(60):
            action, _ = actor.predict(obs, deterministic=True)
            obs, _, failed, done, info = env.step(action)
            rows.extend(info['lower_samples'])
            if failed or done:
                break
        rows = np.asarray(rows)
        return rows[:, 0], np.vstack((initial, rows[:, 1:3])), bool(failed), env.physical.contract()
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stand', type=Path, default=Path('runs/ase_vertical/stand.json'))
    parser.add_argument('--parent', type=Path, default=Path('runs/calm_quality/joint_32k/last.zip'))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    experiment = json.loads((args.experiment/'summary.json').read_text())
    if experiment['status'] != 'complete':
        raise ValueError('Complete the controlled experiment before testing transfer')
    torch.set_num_threads(1)
    started = time.monotonic()
    manifest = json.loads(args.stand.read_text())
    actor, original_env, metadata = load_training_high(manifest['controller'])
    parent, ep, parent_meta = load_quality(args.parent)
    if metadata['checkpoint_sha256'] != manifest['checkpoint_sha256']:
        raise ValueError('Working hierarchy identity mismatch')
    if parent_meta['checkpoint_sha256'] != experiment['parent_sha256']:
        raise ValueError('Encoder identity mismatch')
    original = (parameter_hash(actor.policy), parameter_hash(original_env.executor.policy),
                parameter_hash(parent.policy), parameter_hash(parent.discriminator))
    tasks = [Task(f'methodology_hold_{q:g}', 'hold', q, q) for q in (-.0125, .0025, .0145)]
    offsets = np.array([0., -.001, .001, -.002, .002, -.005, .005, -.010, .010])
    data = []; raw = {}; cases = []
    args.output.mkdir(parents=True)
    for i, task in enumerate(tasks):
        variants = []
        for j, offset in enumerate(offsets):
            tt, qv, failed, physical = collect(actor, task, offset)
            if failed or len(tt) != 300 or physical != ep.physical.contract():
                raise RuntimeError(f'Failed physical counterexample: {task.name}/{offset}')
            index = np.maximum(0, np.arange(1, len(qv))[:, None]+np.arange(-9, 1))
            history = qv[index]
            error = (history-np.array([task.start_m, 0.]))/np.array([.005, .03])
            distance = np.sqrt(np.mean(error**2, axis=(1, 2)))
            variants.append(dict(history=(history/SCALES).reshape(-1, 20), distance=distance))
            raw[f'{i}_{j}_qv'] = qv
            tail = qv[1:][tt >= 1.-1e-9]
            cases.append(dict(target_m=task.start_m, offset_m=float(offset),
                position_rmse_mm=float(np.sqrt(np.mean((tail[:, 0]-task.start_m)**2))*1000),
                velocity_rmse_mm_s=float(np.sqrt(np.mean(tail[:, 1]**2))*1000)))
        raw[f'{i}_time'] = tt
        data.append(variants)
        print(json.dumps(dict(target_m=task.start_m, physical_episodes=9)), flush=True)
    result = dict(status='running', hierarchy_sha256=metadata['checkpoint_sha256'],
        parent_sha256=parent_meta['checkpoint_sha256'], source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        experiment_source_sha256=experiment['source_sha256'],
        cases=cases, native_episodes=27, native_steps=8100, physical_failures=0,
        new_training_updates=0, final_test_opened=False, models=[])
    encoder = parent.policy.mlp_extractor.encoder
    models = [('parent', None)]+[(f'{r["name"]}_seed{r["seed"]}', r) for r in experiment['trials']]
    with torch.no_grad():
        for name, trial in models:
            if trial is None:
                d, scale = parent.discriminator, 1.
            else:
                scale = trial['setting']['scale']
                snapshot = torch.load(args.experiment/f'{name}.pt', map_location='cpu', weights_only=True)
                if snapshot['parent_sha256'] != parent_meta['checkpoint_sha256']:
                    raise ValueError('D parent changed')
                d = scaled_clone(parent.discriminator, scale)
                d.load_state_dict(snapshot['discriminator'])
                if parameter_hash(d) != trial['final_D_sha256']:
                    raise ValueError('D weights changed')
            deltas, local_deltas, acceptance = [], [], []
            for task, variants in zip(tasks, data):
                z = codes(encoder, np.full(300, task.start_m))
                logits = [d(torch.tensor(v['history'], dtype=torch.float32)*scale, z).numpy()
                          for v in variants]
                valid = tt >= 1.-1e-9
                acceptance.extend((logits[0][valid] > 0).tolist())
                for a, b in itertools.combinations(range(len(variants)), 2):
                    da, db = variants[a]['distance'], variants[b]['distance']
                    mask = valid & (abs(da-db) > .05)
                    signed = (logits[a]-logits[b])*np.sign(db-da)
                    deltas.extend(signed[mask].tolist())
                    local = mask & (da < 1.) & (db < 1.)
                    local_deltas.extend(signed[local].tolist())
            def rank(values):
                v = np.asarray(values)
                return dict(pairs=len(v), smaller_error_above_larger=float(np.mean(v > 1e-6)),
                            ties=float(np.mean(abs(v) <= 1e-6)), logit_margin_mean=float(v.mean()))
            row = dict(name=name, all_pairs=rank(deltas), near_pairs=rank(local_deltas),
                       unmodified_motion_acceptance=float(np.mean(acceptance)))
            result['models'].append(row)
            print(json.dumps(row), flush=True)
    assert original == (parameter_hash(actor.policy), parameter_hash(original_env.executor.policy),
                        parameter_hash(parent.policy), parameter_hash(parent.discriminator))
    np.savez_compressed(args.output/'traces.npz', **raw)
    result.update(status='complete', elapsed_s=time.monotonic()-started, source_weights_unchanged=True)
    write_json(args.output/'summary.json', result)
    original_env.close(); ep.close()


if __name__ == '__main__':
    main()
