"""Read-only audit of lower support and native-goal execution for CALM cases."""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from myo import vertical_servo_skills as s


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    data = s.ServoDataset()
    lower, _ = s.load_servo()
    before = s.parameter_hash(lower.policy)
    train = np.concatenate([c['samples'] for c in data.native['records']['train']])
    low, high = train[:, 1:5].min(0), train[:, 1:5].max(0)
    sum_low, sum_high = train[:, 1:3].sum(1).min(), train[:, 1:3].sum(1).max()
    cases = [(split, i, start, clip) for split, clips in data.native['records'].items()
             for i, clip in enumerate(clips) for start in (0, 90)]
    world = s.ServoWorld(data, replace(s.CONFIG, num_envs=len(cases), episode_steps=120), lower)
    traces = [[] for _ in cases]
    failed = np.zeros(len(cases), dtype=bool)
    try:
        for servo, (split, i, start, clip) in zip(world.servos, cases):
            servo.env.split = split
            servo.env.reset(seed=0, options=dict(clip_index=i, start_frame=start))
            np.testing.assert_allclose(servo.physical.position, clip['samples'][start, 5], atol=1e-12, rtol=0)
        for step in range(120):
            targets = np.stack([clip['samples'][start+step, 1:5] for _, _, start, clip in cases])
            _, terminal, _ = world.step_targets(targets)
            failed |= terminal.numpy()
            for trace, servo, (_, _, start, clip) in zip(traces, world.servos, cases):
                desired = clip['samples'][start+step+1]
                trace.append(np.r_[servo.physical.position, servo.physical.velocity,
                    desired[5:7], servo.physical.fiber_lengths()-desired[1:3],
                    servo.env.fiber_velocity-desired[3:5]])
        replay = []
        for (split, _, start, clip), trace, failure in zip(cases, traces, failed):
            a = np.asarray(trace)
            qr, vr = np.sqrt(np.mean((a[:, :2]-a[:, 2:4])**2, axis=0))
            lr, lvr = np.sqrt(np.mean(a[:, 4:6]**2, axis=0)), np.sqrt(np.mean(a[:, 6:8]**2, axis=0))
            span = np.ptp(a[:, 2]); moving = span >= .005
            gain = float(np.ptp(a[:, 0])/span) if moving else None
            corr = float(np.corrcoef(a[:, 0], a[:, 2])[0, 1]) if moving and a[:, 0].std() > 1e-12 else 0.
            replay.append(dict(split=split, name=clip['name'], start_frame=start,
                q_rmse_mm=float(qr*1000), v_rmse_mm_s=float(vr*1000),
                length_rmse_mm=(lr*1000).tolist(), fiber_velocity_rmse_mm_s=(lvr*1000).tolist(),
                failed=bool(failure), lower_pass=bool(not failure and (lr<=.002).all() and (lvr<=.02).all()),
                kinematic_pass=bool(not failure and qr<=.005 and vr<=.01 and
                    (not moving or (.5<=gain<=1.5 and corr>=.5))), gain=gain, correlation=corr))
    finally:
        world.close()
    assert before == s.parameter_hash(lower.policy)
    original = json.loads((s.ROOT/'runs/servo_skills/calm1/best_evaluation.json').read_text())
    support = {}
    for split in data.native['records']:
        native = np.concatenate([c['samples'] for c in data.native['records'][split]])
        tasks = np.concatenate([c['samples'] for c in original[split]['cases']])[:, 5:9]
        total = tasks[:, :2].sum(1)
        rows = [r for r in replay if r['split']==split]
        support[split] = dict(native_q_range_mm=(native[:, 5][[native[:, 5].argmin(),native[:, 5].argmax()]]*1000).tolist(),
            native_v_range_mm_s=[float(native[:, 6].min()*1000),float(native[:, 6].max()*1000)],
            independent_channel_outside_fraction=float(((tasks<low)|(tasks>high)).any(1).mean()),
            fiber_sum_outside_fraction=float(((total<sum_low)|(total>sum_high)).mean()),
            calm_fiber_sum_range_mm=[float(total.min()*1000),float(total.max()*1000)],
            native_goal_replay=dict(cases=len(rows),lower_pass=sum(r['lower_pass'] for r in rows),
                kinematic_pass=sum(r['kinematic_pass'] for r in rows),failures=sum(r['failed'] for r in rows),
                q_rmse_mm=float(np.mean([r['q_rmse_mm'] for r in rows])),
                v_rmse_mm_s=float(np.mean([r['v_rmse_mm_s'] for r in rows]))))
    result = dict(dataset_sha256=data.sha, lower_policy_sha256=before, lower_unchanged=True,
        script_sha256=s.sha256(Path(__file__)), native_train_target_min=low.tolist(),
        native_train_target_max=high.tolist(), native_train_fiber_sum_range_mm=[float(sum_low*1000),float(sum_high*1000)],
        splits=support, native_goal_replay_cases=replay)
    (s.ROOT/'runs/servo_skills/calm1/support_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='native_goal_replay_cases'}))


if __name__ == '__main__':
    main()
