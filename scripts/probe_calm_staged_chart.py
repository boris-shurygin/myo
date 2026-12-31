"""Audit interpolated frozen codes without training or future-state inputs."""
import argparse
from dataclasses import asdict
from pathlib import Path
import time

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm_compact import CompactEnv
from prepare_calm_staged_upper import bundle_from_staged as bundle_from_value
from myo.vertical_hierarchy import Task
from myo.vertical_motion_ppo import parameter_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controller', type=Path, default=Path('runs/calm_staged_normalized_extended/seed0/controller/best.zip'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    bundle = bundle_from_value(args.controller)
    env = CompactEnv(bundle, episode_seconds=2., upper_repeat=1)
    frozen = parameter_hash(env.executor.policy)
    cases = []; traces = {}; started = time.monotonic()
    for start in (-.006, 0., .006):
        for coordinate in np.linspace(0., 1., 9):
            env.reset(options={'task': asdict(Task('audit', 'hold', start, start))})
            rows = []
            for _ in range(100):
                _, _, failed, done, info = env.step([coordinate])
                rows.extend(info['lower_samples'])
                if failed or done:
                    break
            a = np.array(rows)
            cases.append(dict(start_m=start, coordinate=coordinate, failed=bool(failed),
                              final_m=float(a[-1, 1]), final_v_m_s=float(a[-1, 2]),
                              q_200ms_m=float(a[9, 1]), v_200ms_m_s=float(a[9, 2])))
            traces[str(len(cases)-1)] = a
    assert parameter_hash(env.executor.policy) == frozen
    write_json(args.output/'summary.json', dict(parent_sha256=bundle['parent_sha256'], chart=bundle['chart'],
        cases=cases, transitions=sum(map(len, traces.values())), weights_unchanged=True,
        elapsed_s=time.monotonic()-started))
    np.savez_compressed(args.output/'traces.npz', **traces)
    print([(c['coordinate'], round(c['final_m']*1000, 2)) for c in cases if c['start_m'] == 0.], flush=True)
    env.close()


if __name__ == '__main__':
    main()
