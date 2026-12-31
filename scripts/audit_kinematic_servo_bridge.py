"""Replay native q/v goals through the actual frozen CALM muscle adapter."""
import json

import numpy as np
import torch

from myo import vertical_kinematic_skills as s


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    model, identity = s.load_lower()
    data = s.ServoDataset()
    runtime = s.lower_runtime(identity['contract']['schema'])
    direct = runtime.KinematicEnv(data.path)
    bridge = s.SkillEnv(data, model, identity)
    before = s.parameter_hash(model.policy)
    cases = []
    matched = 0
    try:
        for split, clips in data.native['records'].items():
            direct.split = bridge.split = split
            for index, clip in enumerate(clips):
                for start in (0, 90):
                    options = dict(clip_index=index, start_frame=start)
                    direct.reset(seed=0, options=options)
                    bridge.reset(seed=0, options=options)
                    trace = []
                    for step in range(120):
                        target = clip['samples'][start+step, 5:7]
                        for _ in range(4):
                            action, _ = model.predict(direct.observation(*target), deterministic=True)
                            direct.step(action)
                        bridge.world.step_targets(target[None])
                        servo = bridge.world.servos[0].env
                        np.testing.assert_array_equal(direct.physical.state(), servo.physical.state())
                        np.testing.assert_array_equal(direct.raw_history, servo.raw_history)
                        matched += 1
                        trace.append([servo.physical.position, servo.physical.velocity,
                            *clip['samples'][start+step+1, 5:7]])
                    a = np.asarray(trace)
                    qr, vr = np.sqrt(np.mean((a[:, :2]-a[:, 2:4])**2, axis=0))
                    span = np.ptp(a[:, 2])
                    shape = span < .005 or (.5 <= np.ptp(a[:, 0])/span <= 1.5 and
                        np.corrcoef(a[:, 0], a[:, 2])[0, 1] >= .5)
                    cases.append(dict(split=split, name=clip['name'], start=start,
                        q_rmse_mm=float(qr*1000), v_rmse_mm_s=float(vr*1000),
                        passed=bool(qr <= .005 and vr <= .01 and shape)))
    finally:
        direct.close()
        bridge.close()
    assert before == s.parameter_hash(model.policy)
    assert all(c['passed'] for c in cases)
    result = dict(lower_policy_sha256=before, lower_unchanged=True, read_only=True,
        source_sha256=s.sha256(__file__), physical_boundaries_matched=matched,
        successes=sum(c['passed'] for c in cases), total=len(cases), cases=cases)
    path = s.ROOT/'runs/muscle_kinematic/speed50/bridge_audit.json'
    path.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'cases'}))


if __name__ == '__main__':
    main()
