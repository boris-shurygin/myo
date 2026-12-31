"""Probe tempo encoding in the frozen lower; unseen codes are not trained skills."""
import argparse
from dataclasses import asdict, replace
import hashlib
from pathlib import Path

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CLIP_TIMES, features
from myo.vertical_calm_compact import CompactEnv, load_compact
from myo.vertical_hierarchy import Task
from myo.vertical_motion import VerticalMotionEnv
from myo.vertical_motion_ppo import parameter_hash


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, default=Path('runs/calm_primitives/upper_refine/ready.zip'))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    model, original, metadata = load_compact(args.controller)
    env = CompactEnv(model.executor_bundle, upper_repeat=1)
    before = parameter_hash(model.policy), parameter_hash(env.executor.policy)
    tasks = [Task(**t) for t in model.executor_bundle['chart']['references']]
    encoder = env.executor.policy.mlp_extractor.encoder
    cases = []
    for index, task in enumerate(tasks):
        for duration in (1., .7, .5):
            reference = replace(task, duration_s=duration)
            code = encoder(torch.tensor(features(reference, CLIP_TIMES)[None])).numpy()[0]
            if duration == 1.:
                np.testing.assert_allclose(code, env.executor.knots[index], rtol=1e-6, atol=1e-7)
            for offset in (-.002, 0., .002):
                start = task.start_m+offset
                env.reset(options={'task': asdict(reference)})
                env.physical.reset(start); env.previous = env.physical.excitation.copy()
                rows = []
                for _ in range(100):
                    excitation = env.executor.excitation(env.state_observation(), code)
                    # Same native20ms path and state update used inside the hierarchy.
                    _, _, failed, _, _ = VerticalMotionEnv.step(env, excitation)
                    qref, vref = reference.reference(env.physical.time)
                    rows.append([env.physical.time, env.physical.position, env.physical.velocity,
                                 qref, vref, *excitation, *env.physical.activation])
                    if failed:
                        break
                a = np.asarray(rows); sign = np.sign(task.end_m-task.start_m)
                entered = sign*(a[:, 1]-task.end_m) >= -.1*abs(task.end_m-start)
                good = (abs(a[:, 1]-task.end_m) <= .002) & (abs(a[:, 2]) <= .01)
                late = a[:, 0] >= 1.4
                case = dict(reference=asdict(reference), start_offset_m=offset, code=code.tolist(),
                    reference_seen_in_training=duration == 1., failed=bool(failed), samples=a.tolist(),
                    peak_directional_speed_m_s=float(np.max(sign*a[:, 2])),
                    first_90_percent_s=float(a[entered, 0][0]) if entered.any() else None,
                    overshoot_m=float(max(0., np.max(sign*(a[:, 1]-task.end_m)))),
                    final_position_m=float(a[-1, 1]), final_velocity_m_s=float(a[-1, 2]),
                    late_endpoint_fraction=float(good[late].mean()) if late.any() else 0.,
                    reference_rmse_m=float(np.sqrt(np.mean((a[:, 1]-a[:, 3])**2))))
                cases.append(case)
                if offset == 0.:
                    print(index, 'duration', duration, 'peak mm/s', round(case['peak_directional_speed_m_s']*1000, 2),
                          't90', case['first_90_percent_s'], 'endpoint mm', round(a[-1, 1]*1000, 2),
                          'late fraction', round(case['late_endpoint_fraction'], 3), flush=True)
    assert before == (parameter_hash(model.policy), parameter_hash(env.executor.policy))
    write_json(args.output/'summary.json', dict(checkpoint_sha256=metadata['checkpoint_sha256'],
        lower_sha256=before[1], cases=cases, training_updates=0, weights_unchanged=True,
        native_commands=sum(len(c['samples']) for c in cases),
        caveat='Duration0.7/0.5 references are unseen inputs to the existing encoder, not separately learned skills. '
               'A faster peak without the correct endpoint/braking does not establish a useful fast skill. No final test used.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    env.close(); original.close()


if __name__ == '__main__':
    main()
