"""Read-only reward ranking on measured PPO and feasible code-level trajectories."""
import argparse
from pathlib import Path
import json

import numpy as np
import torch

from myo.compact_velocity_reward import load_velocity_compact
from myo.train_vertical_ppo import write_json
from myo.vertical_calm_compact import evaluate_compact
from myo.vertical_motion import REWARD
from myo.vertical_motion_ppo import parameter_hash
from myo.vertical_precision import position_reward


def task_scores(rows):
    a = np.asarray(rows)
    discount = .99**np.arange(len(a))
    position = position_reward(a[:, 1]-a[:, 3])
    excitation_cost = -REWARD['excitation_squared_weight']*np.mean(a[:, 5:7]**2, axis=1)
    # First command-change cost needs the pre-transition excitation; omit it
    # from both traces and bound the maximum possible ranking uncertainty.
    change_cost = np.r_[0., -REWARD['excitation_change_weight']*
                        np.mean(np.diff(a[:, 5:7], axis=0)**2, axis=1)]
    result = {}
    for scale in (.02, .4):
        velocity = REWARD['velocity_weight']*np.exp(-((a[:, 2]-a[:, 4])/scale)**2)
        parts = dict(position=position, velocity=velocity,
                     effort=excitation_cost, command_change=change_cost)
        scores = {name: float(REWARD['training_multiplier']*np.dot(discount, value))
                  for name, value in parts.items()}
        result[str(scale)] = dict(components=scores, total=sum(scores.values()))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, required=True)
    p.add_argument('--witness', type=Path, default=Path('runs/calm_staged_upper/feasibility'))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    model, env, meta = load_velocity_compact(args.controller)
    witness = json.loads((args.witness/'summary.json').read_text())
    if witness['parent_sha256'] != meta['checkpoint_sha256']:
        witness_meta_path = args.witness.parent/'position_focused/best.zip.metadata.json'
        witness_meta = json.loads(witness_meta_path.read_text())
        if (witness_meta['checkpoint_sha256'] != witness['parent_sha256'] or
                witness_meta['lower_weights_sha256'] != meta['lower_weights_sha256'] or
                witness_meta['contract']['action_mapping'] != meta['contract']['action_mapping']):
            raise ValueError('Feasibility witness uses different frozen lower/chart')
    before = parameter_hash(model.policy), parameter_hash(env.executor.policy)
    cases = []
    traces = {}
    with np.load(args.witness/'traces.npz') as reference:
        for split in ('train', 'validation'):
            panel = evaluate_compact(model, split, samples=True)
            for case in panel['cases']:
                task = case['task']
                counterpart = next(c for c in witness['results'][split]['cases'] if c['task'] == task)
                key = f'{split}_{task["name"]}'
                samples = case.pop('samples')
                traces[key] = np.asarray(samples)
                cases.append(dict(split=split, task=task, ppo=case,
                    witness=counterpart, ppo_scores=task_scores(samples),
                    witness_scores=task_scores(reference[key])))
    assert before == (parameter_hash(model.policy), parameter_hash(env.executor.policy))
    write_json(args.output/'summary.json', dict(checkpoint_sha256=meta['checkpoint_sha256'],
        lower_weights_sha256=before[1], cases=cases, weights_unchanged=True,
        training_updates=0, discount='0.99 per native20ms step, full episode',
        caveat='Read-only counterfactual reward scaling on fixed physical traces; not retraining. '
               'First command-change cost omitted; each total differs from exact return by at most0.0002. '
               'No entropy bonus in these physical task returns. No final test.',
        first_command_change_bound=REWARD['training_multiplier']*REWARD['excitation_change_weight']))
    np.savez_compressed(args.output/'ppo_traces.npz', **traces)
    print([(c['task']['name'], c['ppo']['passed'],
            {s: round(c['witness_scores'][s]['total']-c['ppo_scores'][s]['total'], 5)
             for s in ('0.02', '0.4')}) for c in cases if not c['ppo']['passed']], flush=True)
    env.close()


if __name__ == '__main__':
    main()
