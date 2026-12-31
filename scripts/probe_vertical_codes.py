"""Native rollouts of fixed train-code coordinates, without an upper policy."""
import argparse
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_hierarchy import Task, HierarchyEnv
from myo.vertical_repertoire import load_executor_bundle
from myo.vertical_code_chart import restrict_chart,hold_curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executor', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--corners', action='store_true', help='Also inspect all corners of the fixed chart')
    parser.add_argument('--seconds', type=float, default=3.)
    parser.add_argument('--scale', type=float, default=1., help='Explicit chart-coordinate scale multiplier')
    parser.add_argument('--code-components', type=int)
    parser.add_argument('--code-chart',choices=('pca','hold_curve'),default='pca')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    bundle = load_executor_bundle(args.executor)
    bundle = hold_curve(bundle) if args.code_chart=='hold_curve' else restrict_chart(bundle,args.code_components)
    if args.scale <= 0:
        parser.error('Positive chart scale required')
    bundle['chart']['scales']=(np.asarray(bundle['chart']['scales'])*args.scale).tolist()
    bundle['chart']['probe_scale_multiplier']=args.scale
    if args.seconds <= 0:
        parser.error('Positive probe duration required')
    env = HierarchyEnv(bundle, episode_seconds=args.seconds)
    center = np.full(env.action_space.shape, .5)
    coordinates = [('center', center)]
    for axis in range(len(center)):
        for value in (0., 1.):
            action = center.copy()
            action[axis] = value
            coordinates.append((f'axis{axis}_{value:g}', action))
    if args.corners:
        coordinates.extend((f'corner{i}', np.array(values))
                           for i, values in enumerate(product((0., 1.), repeat=len(center))))
    rows = []
    for name, action in coordinates:
        env.reset(options={'task': asdict(Task('probe', 'hold', 0., 0.))})
        samples = []
        for _ in range(round(args.seconds/.02)):
            _, _, failed, done, _ = env.step(action)
            samples.append([env.physical.time, env.physical.position, env.physical.velocity])
            if failed or done:
                break
        a = np.array(samples)
        rows.append({'name': name, 'coordinates': action.tolist(), 'code': env.last_code.tolist(),
                     'failed': bool(failed), 'last_m': float(a[-1, 1]),
                     'min_m': float(a[:, 1].min()), 'max_m': float(a[:, 1].max()),
                     'samples': a.tolist()})
    env.close()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.output, {'executor_sha256': bundle['parent_sha256'], 'chart': bundle['chart'],
                            'probe': f'fixed coordinates for{args.seconds:g}s from the same balanced native state',
                            'cases': rows})
    print({'components': len(center), 'explained_variance': bundle['chart'].get('explained_variance'),
           'positions_mm': {r['name']: round(r['last_m']*1000, 2) for r in rows},
           'failures': sum(r['failed'] for r in rows)})


if __name__ == '__main__':
    main()
