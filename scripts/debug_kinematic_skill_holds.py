"""Frozen KSC1 hold-command tracing and component-wise command interventions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from myo import vertical_kinematic_skills as s


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=s.ROOT/'runs/kinematic_skills/calm1')
    args = parser.parse_args()
    output = args.run/'hold_debug'
    output.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    protocol = json.loads((args.run/'protocol.json').read_text())
    lower, identity = s.load_lower(protocol['contract']['lower']['path'])
    model, env, _ = s.load(args.run/'best.zip', lower, identity)
    env.recorder = None
    before = [s.parameter_hash(net) for net in (lower.policy, model.policy, model.discriminator)]
    files = [args.run/'best.zip', Path(identity['path'])]
    before_files = [s.sha256(path) for path in files]
    holds = sorted([(split, i, clip) for split, clips in env.dataset.records.items()
                    for i, clip in enumerate(clips) if clip['family'] == 'hold'],
                   key=lambda row: row[2]['pairs'][0, 0])
    saved = json.loads((args.run/'best_evaluation.json').read_text())
    rows, states, initial = [], [], {}
    modes = ('learned', 'proxy_q', 'zero_v', 'proxy_both')
    columns = ['time_s', 'q_before_m', 'v_before_m_s', 'q_ref_m', 'v_ref_m_s',
               'proposed_q_m', 'proposed_v_m_s', 'applied_q_m', 'applied_v_m_s',
               'q_m', 'v_m_s', 'excitation0', 'excitation1', 'activation0', 'activation1',
               'force0_N', 'force1_N', 'style_reward']
    for mode in modes:
        for split, index, clip in holds:
            goal = float(clip['pairs'][0, 0])
            for start in (0, 90):
                env.split = split
                obs, _ = env.reset(seed=0, options=dict(clip_index=index, start_frame=start))
                key = (clip['name'], start)
                physical = env.physical.state().copy()
                if mode == 'learned':
                    initial[key] = (obs.copy(), physical)
                    if start == 0:
                        states.append(dict(name=clip['name']+'/initial', target_q_m=goal,
                                           actual_q_m=env.physical.position, state=obs[:18].tolist()))
                else:
                    np.testing.assert_array_equal(obs, initial[key][0])
                    np.testing.assert_array_equal(physical, initial[key][1])
                trace, original = [], []
                while not env.done:
                    q, v = env.physical.position, env.physical.velocity
                    action, _ = model.predict(obs, deterministic=True)
                    proposed = s.TARGET_CENTER+(2*np.asarray(action)-1)*s.TARGET_SCALE
                    target = proposed.copy()
                    if mode in ('proxy_q', 'proxy_both'):
                        target[0] = goal
                    if mode in ('zero_v', 'proxy_both'):
                        target[1] = 0.
                    applied = action if mode == 'learned' else .5*(1+(target-s.TARGET_CENTER)/s.TARGET_SCALE)
                    if np.any(applied < 0) or np.any(applied > 1):
                        raise AssertionError('Diagnostic target outside registered action bounds')
                    np.testing.assert_allclose(s.TARGET_CENTER+(2*applied-1)*s.TARGET_SCALE,
                                               target, rtol=0, atol=1e-17)
                    lower_obs = env.world.servos[0].observation(target)
                    np.testing.assert_array_equal(lower_obs[:2], np.asarray([(target[0]-q)/.05,
                                                                                            (target[1]-v)/.1], dtype=np.float32))
                    obs, _, _, _, info = env.step(applied)
                    p = env.physical
                    time = env.steps*.02
                    trace.append([time, q, v, info['q_ref_m'], info['v_ref_m_s'],
                                  *proposed, *target, p.position, p.velocity, *p.excitation,
                                  *p.activation, *p.forces(), info['style_reward']])
                    original.append([p.time, p.position, p.velocity, info['q_ref_m'], info['v_ref_m_s'],
                                     *info['target'], *info['excitation'], *info['activation'], info['style_reward']])
                if mode == 'learned':
                    recorded = next(c for c in saved[split]['cases'] if c['name'] == clip['name'] and c['start_frame'] == start)
                    np.testing.assert_array_equal(original, recorded['samples'])
                    if start == 0:
                        states.append(dict(name=clip['name']+'/settled', target_q_m=goal,
                                           actual_q_m=p.position, state=obs[:18].tolist()))
                a = np.asarray(trace)
                q_error, v_error = np.sqrt(np.mean((a[:, 9:11]-a[:, 3:5])**2, axis=0))
                steady = a[a[:, 0] >= 1.4]
                row = dict(mode=mode, name=clip['name'], split=split, start=start,
                           goal_q_m=goal, q_rmse_mm=float(1000*q_error), v_rmse_mm_s=float(1000*v_error),
                           passed=bool(not info['physical_failure'] and q_error <= .005 and v_error <= .01),
                           physical_failure=info['physical_failure'], end_q_m=float(p.position),
                           end_v_m_s=float(p.velocity), steady_proposed=steady[:, 5:7].mean(0).tolist(),
                           steady_applied=steady[:, 7:9].mean(0).tolist(),
                           steady_actual=steady[:, 9:11].mean(0).tolist(),
                           steady_reward=float(steady[:, -1].mean()), columns=columns, samples=trace)
                rows.append(row)
                print(json.dumps({k: v for k, v in row.items() if k not in ('columns', 'samples')}), flush=True)
    refs = np.stack([s.reference(clip, 90) for _, _, clip in holds])
    codes = model.policy.mlp_extractor.encoder(torch.as_tensor(refs))
    task_matrix = []
    for state in states:
        physical = np.repeat(np.array(state['state'])[None], len(holds), axis=0)
        tasks = s.task_from_code(model, physical, codes.numpy())
        task_matrix.append(dict(**state, tasks=tasks.tolist()))
    before_after = [s.parameter_hash(net) for net in (lower.policy, model.policy, model.discriminator)]
    if before_after != before or [s.sha256(path) for path in files] != before_files:
        raise AssertionError('Weights or source checkpoint changed')
    result = dict(read_only=True, weights_unchanged=True, original_hold_replays=10,
                  lower_error_observations_verified=True, action_roundtrip_verified=True,
                  script_sha256=s.sha256(__file__), source_contract=protocol['contract'],
                  modes=modes, rows=rows, code_names=[c['name'] for _, _, c in holds],
                  code_targets_q_m=[float(c['pairs'][0, 0]) for _, _, c in holds],
                  code_pair_distances=torch.cdist(codes, codes).tolist(), task_matrix=task_matrix)
    (output/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    fig, axes = plt.subplots(len(holds), 3, figsize=(15, 2.8*len(holds)), constrained_layout=True)
    for i, (_, _, clip) in enumerate(holds):
        for mode in modes:
            a = np.asarray(next(row for row in rows if row['mode'] == mode and row['name'] == clip['name'] and row['start'] == 0)['samples'])
            axes[i, 0].plot(a[:, 0], 1000*a[:, 9], label=mode)
        a = np.asarray(next(row for row in rows if row['mode'] == 'learned' and row['name'] == clip['name'] and row['start'] == 0)['samples'])
        axes[i, 0].plot(a[:, 0], a[:, 3]*1000, 'k--', label='reference')
        axes[i, 1].plot(a[:, 0], a[:, 5]*1000, label='middle q*')
        axes[i, 1].plot(a[:, 0], a[:, 3]*1000, 'k--', label='reference q')
        axes[i, 2].plot(a[:, 0], a[:, 6]*1000, label='middle v*')
        axes[i, 2].plot(a[:, 0], a[:, 4]*1000, 'k--', label='reference v')
        for j, label in enumerate(('Actual q, mm', 'Command q*, mm', 'Command v*, mm/s')):
            axes[i, j].set(xlabel='Time after reset, s', ylabel=label,
                           title=f"{clip['name']} | goal {clip['pairs'][0, 0]*1000:.0f} mm")
            axes[i, j].grid(alpha=.25)
    for ax in axes[0]:
        ax.legend(fontsize=8)
    for suffix in ('png', 'svg'):
        fig.savefig(output/f'hold_commands.{suffix}', dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), constrained_layout=True)
    matrix = np.asarray([row['tasks'] for row in task_matrix])*1000
    for j, name in enumerate(('q* (mm)', 'v* (mm/s)')):
        ax = axes[j]
        plot = ax.imshow(matrix[:, :, j], aspect='auto')
        ax.set_xticks(range(len(holds)), [f'{q*1000:.0f}' for q in result['code_targets_q_m']])
        ax.set_yticks(range(len(states)), [row['name'] for row in task_matrix], fontsize=7)
        ax.set(xlabel='Reference hold code, mm', title=name)
        for i in range(len(states)):
            for k in range(len(holds)):
                ax.text(k, i, f'{matrix[i, k, j]:.2f}', ha='center', va='center', fontsize=7)
        fig.colorbar(plot, ax=ax)
    fig.savefig(output/'code_swap.png', dpi=160)
    plt.close(fig)
    env.close()
    print(json.dumps(dict(output=str(output), weights_unchanged=True, cases=len(rows))), flush=True)


if __name__ == '__main__':
    main()
