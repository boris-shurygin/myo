"""Paired small native probes of sampled and mean actions; not training-history recovery."""
import argparse
from dataclasses import asdict
import hashlib
from pathlib import Path

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CLIP_TIMES, SCALES, features
from myo.vertical_calm_tempo import TempoEnv, load_tempo, tempo_bank
from myo.vertical_motion_ppo import parameter_hash


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controllers', nargs='+', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for path in args.controllers:
        model, original, metadata = load_tempo(path)
        env = TempoEnv(model.coverage_settings, model.exploration_settings, 0, model.value_settings)
        model.bind(env)
        before = parameter_hash(model.policy), parameter_hash(model.discriminator)
        cases = []
        for task in tempo_bank(0)['tasks'][7:]:
            for seed in (None, 0, 1, 2):
                if seed is not None:
                    torch.manual_seed(seed)
                env.reset(seed=123); env.motion = task
                env.physical.reset(task.start_m); env.previous = env.physical.excitation.copy()
                env.history[:] = np.array([env.physical.position, env.physical.velocity])/SCALES
                env.condition = features(task, CLIP_TIMES); env.next_switch = 100000
                obs = env.observation(); rows = []
                while not env.done:
                    action, _ = model.predict(obs, deterministic=seed is None)
                    obs, _, failed, _, _ = env.step(action)
                    rows.append([env.physical.time, env.physical.position, env.physical.velocity,
                                 *action, *env.physical.activation])
                a = np.asarray(rows); sign = np.sign(task.end_m-task.start_m)
                reached = sign*(a[:, 1]-task.end_m) >= -.1*abs(task.end_m-task.start_m)
                t90 = float(a[reached, 0][0]) if reached.any() else None
                peak = float(np.max(sign*a[:, 2])); late = a[:, 0] >= 1.4
                overshoot = float(max(0., np.max(sign*(a[:, 1]-task.end_m))))
                good = (abs(a[:, 1]-task.end_m) <= .002) & (abs(a[:, 2]) <= .01)
                fraction = float(good[late].mean())
                passed = bool(not failed and t90 is not None and t90 <= 1.25*task.duration_s
                              and peak >= .7*1.875*abs(task.end_m-task.start_m)/task.duration_s
                              and overshoot <= .002 and fraction >= .9)
                case = dict(task=asdict(task), mean=seed is None, seed=seed, passed=passed,
                    failed=bool(failed), peak_directional_speed_m_s=peak, first90_s=t90,
                    overshoot_m=overshoot, late_endpoint_fraction=fraction,
                    mean_excitation=a[:, 3:5].mean(0).tolist(), mean_activation=a[:, 5:7].mean(0).tolist(),
                    samples=a.tolist())
                cases.append(case)
            print(path.parent.name, task.name, 'mean/sample peaks mm/s',
                  [round(c['peak_directional_speed_m_s']*1000, 2) for c in cases[-4:]], flush=True)
        assert before == (parameter_hash(model.policy), parameter_hash(model.discriminator))
        results.append(dict(controller=str(path), checkpoint_sha256=metadata['checkpoint_sha256'],
            trained_steps=model.num_timesteps, concentration=model.exploration_settings.concentration_multiplier,
            cases=cases, weights_unchanged=True))
        env.close(); original.close()
    write_json(args.output/'summary.json', dict(results=results, training_updates=0,
        episodes=sum(len(r['cases']) for r in results),
        caveat='Three fixed paired sampling seeds per fast reference are diagnostic examples, not a statistical bound. '
               'They do not reconstruct actions encountered during training. No final test used.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))


if __name__ == '__main__':
    main()
