"""Read-only conditional D field: classification need not peak at a hold target."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import HISTORY_TIMES, SCALES, catalog, features
from myo.vertical_calm_reward import load_reward
from myo.vertical_motion_ppo import parameter_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controller', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    model, env, meta = load_reward(args.controller)
    before = parameter_hash(model.policy), parameter_hash(model.discriminator)
    q = np.linspace(-.06, .06, 241)
    v = np.linspace(-.12, .12, 49)
    qq, vv = np.meshgrid(q, v, indexing='ij')
    # Consistent causal constant-velocity histories, not q constant with v!=0.
    pairs = np.stack((qq.ravel()[:, None]+vv.ravel()[:, None]*HISTORY_TIMES,
                      np.broadcast_to(vv.ravel()[:, None], (qq.size, 10))), axis=-1)
    histories = torch.tensor((pairs/SCALES).reshape(-1, 20), dtype=torch.float32)
    cases = []
    with torch.no_grad():
        for split in ('train', 'validation'):
            for task in (t for t in catalog(split) if t.family == 'hold'):
                reference = torch.tensor(features(task, np.arange(21)*.1)[None])
                z = model.policy.mlp_extractor.encoder(reference)
                score = torch.cat([model.discriminator(h, z.expand(len(h), -1))
                                   for h in histories.split(1024)]).reshape(len(q), len(v))
                at_rest = score[:, len(v)//2]
                qi = int(at_rest.argmax())
                index = int(score.flatten().argmax()); qi2, vi2 = np.unravel_index(index, score.shape)
                true_h = torch.tensor(features(task, HISTORY_TIMES)[None])
                matched = float(model.discriminator(true_h, z).item())
                cases.append({'split': split, 'target_mm': task.start_m*1000,
                    'target_logit': matched,
                    'stationary_peak_q_mm': float(q[qi]*1000),
                    'stationary_peak_logit': float(at_rest[qi]),
                    'field_peak_q_mm': float(q[qi2]*1000),
                    'field_peak_v_mm_s': float(v[vi2]*1000),
                    'field_peak_logit': float(score[qi2, vi2])})
    assert before == (parameter_hash(model.policy), parameter_hash(model.discriminator))
    result = {'checkpoint_sha256': meta['checkpoint_sha256'], 'cases': cases,
              'q_grid_mm': [-60., 60., .5], 'v_grid_mm_s': [-120., 120., 5.],
              'meaning': 'counterfactual D input field; no simulation, reachability or optimality claim; same argmax for all monotone temperatures'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(json.dumps(result), flush=True)
    model.get_env().close()


if __name__ == '__main__':
    main()
