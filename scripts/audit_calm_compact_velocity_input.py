"""Read-only response to desired velocity at fixed native equilibrium states."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from myo.compact_velocity_reward import SCHEMA, load_velocity_compact
from myo.train_vertical_ppo import write_json
from myo.vertical_calm_compact import load_compact
from myo.vertical_hierarchy import Task
from myo.vertical_motion_ppo import parameter_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controllers', nargs='+', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for path in args.controllers:
        meta = json.loads(Path(str(path)+'.metadata.json').read_text())
        loader = load_velocity_compact if meta['contract']['schema'] == SCHEMA else load_compact
        model, env, meta = loader(path)
        before = parameter_hash(model.policy), parameter_hash(env.executor.policy)
        moments = {}
        extractor = model.policy.mlp_extractor
        for name, first in (('actor', extractor.encoder[0]), ('critic', extractor.value_net[0])):
            state = model.policy.optimizer.state.get(first.weight, {})
            if 'square_avg' not in state:
                continue
            group = next(g for g in model.policy.optimizer.param_groups
                         if any(p is first.weight for p in g['params']))
            rms = state['square_avg'].sqrt()
            for index, feature in ((12, 'target_position'), (13, 'target_velocity')):
                column = rms[:, index]
                moments[f'{name}_{feature}'] = dict(
                    gradient_rms_median=float(column.median()), epsilon=float(group['eps']),
                    rms_over_rms_plus_eps_median=float((column/(column+group['eps'])).median()))
        cases = []
        for q in (-.005, 0., .005):
            obs, _ = env.reset(options={'task': Task('audit', 'hold', q, q).__dict__})
            for vref in (-.015, 0., .015):
                x = torch.tensor(obs[None], requires_grad=True)
                with torch.no_grad():
                    x[0, -1] = vref/.1
                distribution = model.policy.get_distribution(x).distribution
                mean = distribution.mean[0, 0]
                gradient, = torch.autograd.grad(mean, x)
                cases.append(dict(position_m=q, desired_velocity_m_s=vref,
                    coordinate_mean=float(mean.detach()),
                    coordinate_std=float(distribution.stddev[0, 0].detach()),
                    d_coordinate_d_target_position_per_m=float(gradient[0, -2]/.05),
                    d_coordinate_d_target_velocity_per_m_s=float(gradient[0, -1]/.1)))
        assert before == (parameter_hash(model.policy), parameter_hash(env.executor.policy))
        results.append(dict(controller=str(path), checkpoint_sha256=meta['checkpoint_sha256'],
                            trained_steps=model.num_timesteps, cases=cases, weights_unchanged=True,
                            optimizer_input_moments=moments))
        env.close()
    write_json(args.output/'summary.json', dict(results=results, updates=0,
        method='Counterfactual desired velocity at unchanged native equilibria; no trajectory rollout.',
        caveat='Input sensitivity alone does not establish useful tracking or a correct physical feedforward.'))
    for result in results:
        center = [c['coordinate_mean'] for c in result['cases'] if c['position_m'] == 0.]
        print(result['controller'], np.round(center, 4).tolist(), flush=True)


if __name__ == '__main__':
    main()
