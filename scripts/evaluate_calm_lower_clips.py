"""Native lower-only repertoire evaluation: one known code for the full 2s clip."""
import argparse
from dataclasses import asdict
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CalmEnv, CLIP_TIMES, SCALES, catalog, features
from myo.vertical_calm_gate import load_gate
from myo.vertical_calm_stationary import load_stationary
from myo.vertical_motion_ppo import parameter_hash


@torch.no_grad()
def evaluate_clips(model, split='train', mean=True, seed=81000, *, bank=None):
    rng = torch.get_rng_state()
    mode = model.policy.training
    original_env = model.get_env().envs[0].unwrapped
    curriculum = hasattr(model, 'curriculum_stage')
    if curriculum:
        from myo.vertical_calm_curriculum import CurriculumEnv, curriculum_tasks
        env = CurriculumEnv(model.coverage_settings, model.exploration_settings, model.curriculum_stage)
        tasks = curriculum_tasks(model.curriculum_stage, split) if bank is None else bank['tasks']
        anchors = (0.,)
    elif hasattr(model, 'history_mode'):
        from myo.vertical_calm_history import HistoryEnv
        env = HistoryEnv(model.coverage_settings, model.exploration_settings, model.history_mode)
    else:
        env = CalmEnv(0, split)
    if env.physical.contract() != original_env.physical.contract():
        raise ValueError('Lower clip evaluation physics/timing mismatch')
    model.bind(env)
    cases = []; traces = {}
    try:
        if not curriculum:
            tasks = catalog(split, 0)
            anchors = (0., .8, 1.6)
        for i, task in enumerate(tasks):
            for j, anchor in enumerate(anchors):
                torch.manual_seed(seed+i*3+j)
                reference = features(task, anchor+CLIP_TIMES)
                desired = reference.reshape(21, 2)*SCALES
                env.reset(seed=seed+i*3+j)
                if curriculum:
                    env.motion = task
                # Only equilibrium reset. Nonzero reference initial velocity is
                # recorded, never imposed on the bone or elastic state.
                env.physical.reset(float(desired[0, 0]))
                env.previous = env.physical.excitation.copy()
                env.history[:] = np.array([env.physical.position, env.physical.velocity])/SCALES
                env.condition = reference.copy(); env.next_switch = 100000
                obs = env.observation()
                rows = []; histories = []
                failed = False
                duration = 2*task.duration_s if curriculum and task.repeat else 2.
                for _ in range(round(duration/.02)):
                    action, _ = model.predict(obs, deterministic=mean)
                    obs, reward, failure, done, info = env.step(action)
                    qref, vref = task.reference(anchor+env.physical.time)
                    rows.append([env.physical.time, env.physical.position, env.physical.velocity,
                                 qref, vref, reward, *action])
                    histories.append(info['amp_history'])
                    if failure or done:
                        failed = bool(failure); break
                a = np.array(rows)
                selected = a[:, 0] >= .4-1e-9
                if not selected.any():
                    selected = np.ones(len(a), dtype=bool)
                h = torch.tensor(np.asarray(histories)[selected])
                native = F.interpolate(torch.tensor(reference).reshape(1,21,2).transpose(1,2),
                                       size=101, mode='linear', align_corners=True)
                windows = native.unfold(-1,10,1).permute(0,2,3,1)
                delta = (windows-h.reshape(-1,1,10,2))*torch.tensor(SCALES/[.005,.03])
                compatible = delta.square().mean((-1,-2)).min(-1).values.sqrt() <= 1.
                actual_q = np.r_[desired[0, 0], a[:, 1]]
                desired_range = float(np.ptp(desired[:, 0]))
                actual_range = float(np.ptp(actual_q))
                # Coverage of the intended interval, rather than excessive
                # excursions alone, must reach both ends within engineering tolerance.
                span = (actual_range >= .75*desired_range and
                        actual_q.min() <= desired[:,0].min()+.005 and
                        actual_q.max() >= desired[:,0].max()-.005)
                reversals = None
                if curriculum and task.repeat:
                    signs = np.sign(a[:,2][abs(a[:,2])>.005])
                    reversals = int(np.sum(np.diff(signs)!=0))
                    span = span and 3 <= reversals <= 7
                    for period in range(2):
                        q = a[(a[:,0]>=period*task.duration_s-1e-9)&
                              (a[:,0]<=(period+1)*task.duration_s+1e-9),1]
                        span = span and len(q)>0 and np.ptp(q)>=.75*desired_range
                motion = desired_range >= .005
                match = float(compatible.float().mean())
                cases.append(dict(task=asdict(task), anchor_s=anchor, mean=mean, failed=failed,
                    moving_clip=motion, compatibility=match,
                    reversals=reversals,
                    phase_free_passed=bool(not failed and match >= .9 and (span or not motion)),
                    range_fraction=actual_range/max(desired_range,1e-9) if motion else None,
                    desired_range_mm=desired_range*1000, actual_range_mm=actual_range*1000,
                    initial_reference_velocity_mm_s=float(desired[0,1]*1000),
                    position_rmse_mm=float(np.sqrt(np.mean((a[selected,1]-a[selected,3])**2))*1000),
                    reward_mean=float(a[:,5].mean())))
                traces[f'{split}_{mean}_{i}_{j}'] = a
        moving = [c for c in cases if c['moving_clip']]
        return dict(split=split, mean=mean, passed=sum(c['phase_free_passed'] for c in cases), total=len(cases),
                    moving_passed=sum(c['phase_free_passed'] for c in moving), moving_total=len(moving),
                    failures=sum(c['failed'] for c in cases),
                    mean_range_fraction=float(np.mean([c['range_fraction'] for c in moving])),
                    mean_position_rmse_mm=float(np.mean([c['position_rmse_mm'] for c in cases])),
                    cases=cases), traces
    finally:
        env.close(); model.bind(original_env)
        torch.set_rng_state(rng); model.policy.set_training_mode(mode)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--sampled', action='store_true')
    p.add_argument('--split', choices=['train', 'validation'], default='train')
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    import json
    metadata = json.loads(Path(str(args.controller)+'.metadata.json').read_text())
    if metadata['contract'].get('schema') == 'myo.vertical_calm_vector.v1':
        from myo.vertical_calm_vector import load_vector
        model, metadata = load_vector(args.controller)
        env = model.get_env().envs[0].unwrapped
        loader = None
    elif 'curriculum_training' in metadata:
        from myo.vertical_calm_curriculum import load_curriculum
        loader = load_curriculum
    elif 'direction_training' in metadata:
        from myo.vertical_calm_direction import load_direction
        loader = load_direction
    elif 'history_training' in metadata:
        from myo.vertical_calm_history import load_history
        loader = load_history
    elif 'motion_sampling_training' in metadata:
        from myo.vertical_calm_motion_sampling import load_motion_sampling
        loader = load_motion_sampling
    else:
        loader = load_stationary if 'stationary_training' in metadata else load_gate
    if loader is not None:
        model, env, metadata = loader(args.controller)
    before = parameter_hash(model.policy), parameter_hash(model.discriminator)
    started = time.monotonic()
    result, traces = evaluate_clips(model, args.split, not args.sampled)
    assert before == (parameter_hash(model.policy), parameter_hash(model.discriminator))
    args.output.mkdir(parents=True)
    write_json(args.output/'summary.json', dict(result=result, elapsed_s=time.monotonic()-started,
        controller_sha256=metadata['checkpoint_sha256'], weights_unchanged=True,
        protocol='fixed 2s code, native balanced reset at reference initial position, actual v=0, score after400ms',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    np.savez_compressed(args.output/'traces.npz', **traces)
    print({k:v for k,v in result.items() if k!='cases'}, flush=True)
    model.get_env().close()


if __name__ == '__main__':
    main()
