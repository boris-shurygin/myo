"""Read-only reference ambiguity and native fixed-code controllability audit."""
import argparse
from dataclasses import asdict
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CalmEnv, CLIP_TIMES, HISTORY_TIMES, SCALES, catalog, features
from myo.vertical_calm_gate import load_gate
from myo.vertical_hierarchy import Task
from myo.vertical_motion_ppo import parameter_hash


def reference_aliases():
    results = []
    for task in catalog('train', 0):
        groups = {}
        for t in np.arange(101)*.02:
            history = features(task, np.maximum(0., t-.18+HISTORY_TIMES))
            key = tuple(np.round(history, 10))
            groups.setdefault(key, []).append(float(t))
        examples = []
        for times in groups.values():
            if len(times) < 2:
                continue
            future = np.array([task.reference(t+.2) for t in times])
            if np.ptp(future[:, 0]) > 1e-5 or np.ptp(future[:, 1]) > .001:
                examples.append(dict(times_s=times, future_200ms_qv=future.tolist()))
        results.append(dict(task=asdict(task), ambiguous_history_groups=len(examples),
                            examples=examples[:2]))
    return dict(scope='reference q/v histories only, fixed code for initial 2s; NOT proof of identical full actor states',
                history_seconds=.18, future_seconds=.2, tasks=results)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, default=Path('runs/calm_exploration/calibrated_gate_32k/last.zip'))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    model, original, meta = load_gate(args.controller)
    before = parameter_hash(model.policy), parameter_hash(model.discriminator)
    args.output.mkdir(parents=True)
    result = dict(controller_sha256=meta['checkpoint_sha256'], aliases=reference_aliases(), cases=[],
                  protocol='fixed known E(reference) codes; common native equilibrium starts; 2s; mean and sampled k81; no training')
    traces = {}
    started = time.monotonic()
    env = CalmEnv()
    model.bind(env)
    index = 0
    for task in catalog('train', 0):
        for anchor in (0., .8, 1.6):
            reference = features(task, anchor+CLIP_TIMES)
            for start in (-.012, 0., .012):
                for mean in (True, False):
                    torch.manual_seed(78000+index//2)
                    env.reset(seed=79000+index//2)
                    env.physical.reset(start)
                    env.previous = env.physical.excitation.copy()
                    env.history[:] = np.array([env.physical.position, env.physical.velocity])/SCALES
                    env.condition = reference.copy()
                    env.next_switch = 100000
                    obs = env.observation()
                    rows = []
                    for _ in range(100):
                        action, _ = model.predict(obs, deterministic=mean)
                        obs, reward, failed, done, _ = env.step(action)
                        rows.append([env.physical.time, env.physical.position, env.physical.velocity,
                                     reward, *action])
                        if failed or done:
                            break
                    a = np.array(rows)
                    row = dict(task=task.name, family=task.family, anchor_s=anchor, start_mm=start*1000,
                               mean=mean, failed=bool(failed), final_mm=a[-1, 1]*1000,
                               displacement_mm=(a[-1, 1]-start)*1000, excursion_mm=np.ptp(a[:, 1])*1000,
                               mean_velocity_mm_s=a[:, 2].mean()*1000, reward_mean=a[:, 3].mean())
                    result['cases'].append(row)
                    traces[str(index)] = a
                    index += 1
        print(f"fixed code task={task.name} episodes={index} elapsed={time.monotonic()-started:.1f}s", flush=True)
    holds = [Task(f'hold_{q}', 'hold', q, q) for q in (-.016, 0., .016)]
    h = torch.tensor(np.stack([features(t, HISTORY_TIMES) for t in holds]))
    z = model.policy.mlp_extractor.encoder(torch.tensor(np.stack([features(t, CLIP_TIMES) for t in holds])))
    result['hold_reward_actual_rows_code_columns'] = torch.stack([
        (2*F.softplus(model.discriminator(h, c.expand(3, -1)))).clamp(max=20) for c in z], dim=1).tolist()
    result['hold_code_distances'] = torch.cdist(z, z).tolist()
    result['aggregate'] = []
    for mean in (True, False):
        for start in (-12., 0., 12.):
            cases = [c for c in result['cases'] if c['mean'] == mean and c['start_mm'] == start]
            result['aggregate'].append(dict(mean=mean, start_mm=start,
                displacement_min_mm=min(c['displacement_mm'] for c in cases),
                displacement_max_mm=max(c['displacement_mm'] for c in cases),
                upward_over_5mm=sum(bool(c['displacement_mm'] > 5) for c in cases),
                downward_over_5mm=sum(bool(c['displacement_mm'] < -5) for c in cases), total=len(cases)))
    assert before == (parameter_hash(model.policy), parameter_hash(model.discriminator))
    result.update(weights_unchanged=True, elapsed_s=time.monotonic()-started,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write_json(args.output/'summary.json', result)
    np.savez_compressed(args.output/'traces.npz', **traces)
    print(result['aggregate'], flush=True)
    env.close(); original.close()


if __name__ == '__main__':
    main()
