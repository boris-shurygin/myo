"""Read-only physical mean-policy check under the audit's three code schedules."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import features, CLIP_TIMES
from myo.vertical_calm_gate import load_gate
from myo.vertical_calm_timing import TimedCalmEnv
from myo.vertical_hierarchy import Task
from myo.vertical_motion_ppo import parameter_hash
from audit_calm_cycle_objective import ALIGNMENTS


class ScheduleEnv(TimedCalmEnv):
    """Audit-only desired-code sampler; native dynamics/step/reward unchanged."""
    def __init__(self, alignment):
        super().__init__(0, 'validation')
        self.alignment = alignment

    def _condition(self):
        if not self.tracking:
            return super()._condition()
        time = self.physical.time
        anchor = max(0., time-.18) if self.alignment == 'covered_history' else time
        steps = {'runtime_preview_200ms': 10, 'held_clip_2s': 100, 'covered_history': 1}[self.alignment]
        self.condition = features(self.motion, anchor+CLIP_TIMES)
        self.next_switch = round(time/.02)+steps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, default=Path('runs/calm_exploration/calibrated_gate_32k/last.zip'))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    model, old, meta = load_gate(args.controller)
    hashes = parameter_hash(model.policy), parameter_hash(model.discriminator)
    cases = []; traces = {}
    tasks = [(split, Task(f'objective_{split}_{family}', family, -width, width, period, repeat=True))
             for split, width, period in (('train', .016, 4.8), ('validation', .0135, 5.2))
             for family in ('sine', 'oscillate', 'fast_up', 'slow_up')]
    args.output.mkdir(parents=True)
    for i, (split, task) in enumerate(tasks):
        initial = None
        for alignment in ALIGNMENTS:
            env = ScheduleEnv(alignment)
            if env.physical.contract() != old.physical.contract():
                raise ValueError('Policy probe physics differs from training')
            model.bind(env)
            obs, _ = env.reset(seed=64000+i, options={'task': asdict(task), 'tracking': True})
            if initial is None:
                initial = obs[:12].copy()
            np.testing.assert_array_equal(obs[:12], initial)
            rows = []
            for _ in range(300):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, failed, done, info = env.step(action)
                q, v = task.reference(env.physical.time)
                rows.append([env.physical.time, env.physical.position, env.physical.velocity, q, v, reward])
                if failed or done:
                    break
            a = np.array(rows)
            selected = a[:, 0] >= 1.-1e-9
            error = a[:, 1]-a[:, 3]; velocity_error = a[:, 2]-a[:, 4]
            good = (abs(error) <= .005) & (abs(velocity_error) <= .03)
            cases.append(dict(task=task.name, split=split, alignment=alignment, failed=bool(failed),
                passed=bool(not failed and good[selected].mean() >= .9),
                rmse_mm=float(np.sqrt(np.mean(error[selected]**2))*1000),
                excursion_mm=float(np.ptp(a[selected, 1])*1000),
                desired_excursion_mm=float(np.ptp(a[selected, 3])*1000),
                reward_mean=float(a[selected, 5].mean())))
            traces[f'{i}_{alignment}'] = a
            env.close()
    assert hashes == (parameter_hash(model.policy), parameter_hash(model.discriminator))
    aggregate = []
    for alignment in ALIGNMENTS:
        group = [c for c in cases if c['alignment'] == alignment]
        aggregate.append(dict(alignment=alignment, passed=sum(c['passed'] for c in group), total=len(group),
            failures=sum(c['failed'] for c in group), rmse_mm=float(np.mean([c['rmse_mm'] for c in group])),
            mean_range_fraction=float(np.mean([c['excursion_mm']/c['desired_excursion_mm'] for c in group]))))
    np.savez_compressed(args.output/'traces.npz', **traces)
    write_json(args.output/'summary.json', dict(controller_sha256=meta['checkpoint_sha256'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        execution='deterministic mean', weights_unchanged=True, training_updates=0, final_test_opened=False,
        native_episodes=len(cases), native_steps=sum(len(v) for v in traces.values()),
        seconds=6., cases=cases, aggregate=aggregate,
        note='Same native initial state/physical law; only desired code timing changes. This is not retraining.'))
    print(json.dumps(aggregate), flush=True)
    model.get_env().close()


if __name__ == '__main__':
    main()
