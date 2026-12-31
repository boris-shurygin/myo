"""Read-only fast-motion evidence, including bounded code probes from real states."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from myo.compact_velocity_reward import SCHEMA, load_velocity_compact
from myo.train_vertical_ppo import write_json
from myo.vertical_calm_compact import CompactEnv, compact_tasks, load_compact
from myo.vertical_motion_ppo import parameter_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output/'controller.zip'
    shutil.copyfile(args.controller, path)
    shutil.copyfile(Path(str(args.controller)+'.metadata.json'), Path(str(path)+'.metadata.json'))
    meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    loader = load_velocity_compact if meta['contract']['schema'] == SCHEMA else load_compact
    model, original, meta = loader(path)
    env = CompactEnv(model.executor_bundle, stage=1)
    probe = CompactEnv(model.executor_bundle, stage=1)
    hashes = parameter_hash(model.policy), parameter_hash(env.executor.policy)
    cases = []
    for split in ('train', 'validation'):
        for task in compact_tasks(split, 1):
            if task.family not in ('fast_up', 'slow_up'):
                continue
            obs, _ = env.reset(options={'task': asdict(task)})
            rows, candidates = [], []
            # The rapid half is first for fast_up, second for slow_up.
            rapid_start = task.onset_s + (0. if task.family == 'fast_up' else .7*task.duration_s)
            rapid_end = rapid_start+.3*task.duration_s
            probe_time = rapid_start+.2*task.duration_s*.3
            probed = False
            while not env.done:
                if not probed and env.physical.time >= probe_time:
                    snapshot = env.snapshot()
                    for coordinate in np.linspace(0., 1., 9):
                        probe.restore(snapshot)
                        branch = []
                        for _ in range(5):
                            _, _, failed, _, info = probe.step([coordinate])
                            branch.extend(info['lower_samples'])
                            if failed:
                                break
                        a = np.asarray(branch)
                        candidates.append(dict(coordinate=float(coordinate), samples=a.tolist(), failed=bool(failed),
                            minimum_velocity_m_s=float(a[:, 2].min()), maximum_velocity_m_s=float(a[:, 2].max()),
                            max_position_error_m=float(abs(a[:, 1]-a[:, 3]).max())))
                    probed = True
                action, _ = model.predict(obs, deterministic=True)
                obs, _, failed, _, info = env.step(action)
                rows.extend([row+[float(action[0])] for row in info['lower_samples']])
            a = np.asarray(rows)
            rapid = (a[:, 0] >= rapid_start) & (a[:, 0] <= rapid_end)
            valid = a[:, 0] >= .4
            good = (abs(a[:, 1]-a[:, 3]) <= .002) & (abs(a[:, 2]-a[:, 4]) <= .01)
            cases.append(dict(task=asdict(task), samples=a.tolist(), passed=bool(not failed and good[valid].mean() >= .9),
                in_tolerance=float(good[valid].mean()), rapid_interval_s=[rapid_start, rapid_end],
                rapid_in_tolerance=float(good[rapid].mean()),
                required_peak_speed_m_s=float(abs(a[rapid, 4]).max()),
                actual_peak_speed_m_s=float(abs(a[rapid, 2]).max()),
                coordinate_range=[float(a[rapid, -1].min()), float(a[rapid, -1].max())],
                bounded_constant_code_probes=candidates))
            print(task.name, 'pass', cases[-1]['passed'], 'fraction', round(cases[-1]['in_tolerance'], 3),
                  'required/actual peak mm/s', round(cases[-1]['required_peak_speed_m_s']*1000, 2),
                  round(cases[-1]['actual_peak_speed_m_s']*1000, 2), flush=True)
    assert hashes == (parameter_hash(model.policy), parameter_hash(env.executor.policy))
    write_json(args.output/'summary.json', dict(checkpoint_sha256=meta['checkpoint_sha256'],
        trained_steps=model.num_timesteps, lower_sha256=hashes[1], training_updates=0, weights_unchanged=True,
        references=model.executor_bundle['chart']['references'], cases=cases,
        caveat='Constant-code branches are local achievable trajectories, not global speed or controllability bounds. '
               'No future simulated outcome is supplied to the learned controller; no final test used.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    env.close(); probe.close(); original.close()


if __name__ == '__main__':
    main()
