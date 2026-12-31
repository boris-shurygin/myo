"""Frozen causal command probes: how much coherent downward action is sufficient?

Prescribed upper codes are diagnostic interventions, never PPO training data.
All native delays/activation/elasticity, rewards and pass criteria stay intact.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import betainc
import torch

from myo.compact_velocity_reward import load_velocity_compact, VelocityCompactEnv
from myo.train_vertical_ppo import write_json
from myo.vertical_calm_compact import compact_tasks
from myo.vertical_motion_ppo import parameter_hash


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controller', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--chart', type=Path, default=Path('runs/calm_staged_upper/chart/summary.json'))
    args = parser.parse_args(); torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    model, original, metadata = load_velocity_compact(args.controller)
    model.policy.set_training_mode(False)
    before = parameter_hash(model.policy), parameter_hash(original.executor.policy)
    chart = json.loads(args.chart.read_text())
    if chart['parent_sha256'] != model.executor_bundle['parent_sha256']:
        raise ValueError('Chart belongs to a different lower')
    calibration = [c for c in chart['cases'] if c['start_m'] == 0.]
    positions = np.array([c['final_m'] for c in calibration])
    coordinates = np.array([c['coordinate'] for c in calibration])
    if not np.all(np.diff(positions) > 0):
        raise ValueError('Measured monotonic chart required')
    interventions = [dict(mode='mean', coordinate=None, duration_s=0.)]
    interventions += [dict(mode='prefix', coordinate=u, duration_s=t)
                      for u in (0., .05, .1, .2) for t in (.1, .2, .4, .6, .8, 1.)]
    interventions += [dict(mode='witness', coordinate=floor, duration_s=None)
                      for floor in (0., .05, .1, .2, .3)]
    cases = []; traces = {}; upper_traces = {}; started = time.monotonic()
    for split in ('train', 'validation'):
        task = compact_tasks(split, 0)[-1]
        env = VelocityCompactEnv(model.executor_bundle, 0, split,
            velocity_scale_m_s=original.velocity_scale_m_s)
        for specification in interventions:
            obs, _ = env.reset(options={'task': asdict(task)})
            native = []; decisions = []; task_return = 0.; step = 0; failed = False
            while not env.done:
                now = env.physical.time
                tensor, _ = model.policy.obs_to_tensor(obs)
                d = model.policy.get_distribution(tensor).distribution
                mean, std = float(d.mean.item()), float(d.stddev.item())
                alpha, beta = float(d.concentration1.item()), float(d.concentration0.item())
                action = mean
                if (specification['mode'] == 'prefix' and now+1e-9 >= task.onset_s
                        and now < task.onset_s+specification['duration_s']-1e-9):
                    action = specification['coordinate']
                elif specification['mode'] == 'witness':
                    qref, vref = task.reference(now)
                    equivalent = qref+.7*vref+(qref-env.physical.position)-.2*env.physical.velocity
                    action = max(specification['coordinate'], float(np.interp(equivalent, positions, coordinates)))
                mass = float(betainc(alpha, beta, min(1., action+.05))-
                             betainc(alpha, beta, max(0., action-.05)))
                decisions.append([now, env.physical.position, env.physical.velocity,
                                  action, mean, std, alpha, beta, mass])
                obs, reward, failed, _, info = env.step([action])
                task_return += model.gamma**step*reward; step += 1
                native.extend(info['lower_samples'])
            a = np.asarray(native)
            valid = a[:, 0] >= task.onset_s+1.
            good = (abs(a[:, 1]-a[:, 3]) <= .002) & (abs(a[:, 2]-a[:, 4]) <= .01)
            bad = a[(a[:, 0] >= task.onset_s) & ~good, 0]
            case = dict(task=asdict(task), intervention=specification, failed=bool(failed),
                passed=bool(not failed and good[valid].mean() >= .9),
                in_tolerance=float(good[valid].mean()),
                position_rmse_m=float(np.sqrt(np.mean((a[valid, 1]-a[valid, 3])**2))),
                velocity_rmse_m_s=float(np.sqrt(np.mean((a[valid, 2]-a[valid, 4])**2))),
                discounted_return=float(task_return),
                settling_after_onset_s=(None if not good[-1] else
                    float(bad[-1]+.02-task.onset_s) if len(bad) else 0.))
            cases.append(case); key = str(len(cases)-1)
            traces[key] = a; upper_traces[key] = np.asarray(decisions)
        assert parameter_hash(env.executor.policy) == before[1]
        env.close()
        print(split, 'complete', len(cases), 'episodes', flush=True)
    assert before == (parameter_hash(model.policy), parameter_hash(original.executor.policy))
    summary = dict(checkpoint_sha256=metadata['checkpoint_sha256'], cases=cases,
        policy_weights_unchanged=True, lower_weights_unchanged=True, training_updates=0,
        episodes=len(cases), native_commands=sum(map(len, traces.values())),
        elapsed_s=time.monotonic()-started,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        upper_columns=['time_s','q_m','v_m_s','prescribed_coordinate','policy_mean','policy_std',
                       'policy_alpha','policy_beta','conditional_mass_in_action_plus_minus_0.05'],
        caveat='Read-only prescribed codes are off-policy interventions, not PPO rollouts. '
               'Probability bands are evaluated at prescribed visited states; their product '
               'is not a probability of the complete physical trajectory. No final test.')
    write_json(args.output/'summary.json', summary)
    np.savez_compressed(args.output/'native.npz', **traces)
    np.savez_compressed(args.output/'upper.npz', **upper_traces)
    for task in (compact_tasks('train', 0)[-1], compact_tasks('validation', 0)[-1]):
        subset = [c for c in cases if c['task'] == asdict(task)]
        print(task.name, [(c['intervention'], round(c['in_tolerance'], 3),
                           round(c['discounted_return'], 5)) for c in subset if c['passed']], flush=True)
    original.close()


if __name__ == '__main__':
    main()
