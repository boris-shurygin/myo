"""Grade BCE and LS rewards on identical archived physical trajectories."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from myo import vertical_acceleration_protocol as baseline
from myo import vertical_acceleration_least_squares as experiment
from myo.train_vertical_ppo import write_json
from myo.vertical_motion_ppo import parameter_hash
from scripts import audit_acceleration_transitions as audit


@torch.no_grad()
def forward_panel(model, root, label):
    transitions = json.loads((root/(label+'_transitions.json')).read_text())
    rows = [row for row in transitions if row['scored']]
    h = torch.tensor([row['history'] for row in rows], dtype=torch.float32)
    refs = torch.tensor(np.repeat(experiment.native.skills()[0].features()[None], len(h), axis=0))
    target = experiment.native.expected_history(h, refs)
    valid = h[:, 9:] > 0
    error = (((h[:, :3]-target[:, :3]).square()*valid).sum(-1)/valid.sum(-1)).numpy()
    z = model.policy.mlp_extractor.encoder(refs)
    scores = model.discriminator(h, z)
    reward = (2*F.softplus(scores/20)).clamp(max=20).numpy()
    times = np.array([round(row['time_s'], 7) for row in rows])
    agrees = ties = count = 0
    for phase in np.unique(times):
        indices = np.flatnonzero(times == phase)
        first, second = np.triu_indices(len(indices), k=1)
        errors = error[indices[first]]-error[indices[second]]
        rewards = reward[indices[first]]-reward[indices[second]]
        meaningful = abs(errors) > 1e-10
        agrees += int(np.sum((errors*rewards < 0) & meaningful & (abs(rewards) > 1e-10)))
        ties += int(np.sum(meaningful & (abs(rewards) <= 1e-10)))
        count += int(np.sum(meaningful))
    return dict(n=len(h), compared_pairs=count, correctly_ranked=agrees, reward_ties=ties,
        rank_fraction=agrees/count if count else None,
        reward_mean=float(reward.mean()), reward_std=float(reward.std()),
        reward_under_001_fraction=float(np.mean(reward < .01)),
        score_min_max=[float(scores.min()), float(scores.max())])


def fixed_physical_panel(model, paths):
    pairs = []
    for name, trajectory in paths.items():
        for index in (2, 6, 12, 18):
            saved, obs, mean = trajectory[index]
            future = [row[2] for row in trajectory[index+1:]]
            for muscle in (0, 1):
                delta = np.eye(2)[muscle]*.003
                minus, plus = [audit.branch(model, saved, obs,
                    np.clip(mean+sign*delta, 1e-7, 1-1e-7), future, None) for sign in (-1, 1)]
                de = plus['a_mse']-minus['a_mse']
                dr = plus['discounted_return']-minus['discounted_return']
                da = plus['gae']-minus['gae']
                pairs.append(dict(source_path=name, time_s=index*.02, muscle=muscle,
                    delta_mse=de, delta_return=dr, delta_gae=da,
                    reward_order_correct=bool(de*dr < 0), gae_order_correct=bool(de*da < 0),
                    reward_tie=bool(abs(dr) <= 1e-10), minus=minus, plus=plus))
    return dict(total=len(pairs), correctly_ranked=sum(row['reward_order_correct'] for row in pairs),
        gae_correctly_ranked=sum(row['gae_order_correct'] for row in pairs),
        ties=sum(row['reward_tie'] for row in pairs), pairs=pairs)


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1); started = time.monotonic()
    paths = {}
    for name in ('ready', 'last'):
        control, _, _ = baseline.load(args.baseline/(name+'.zip'))
        paths[name] = audit.path(control)
        control.get_env().close()
    result = dict(protocol='ACC-D-LS-01 v1.0', models={},
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        panel='fixed ACC-B01 ready/last mean paths; four times x two muscles; identical future actions')
    flat = []
    for variant, module, root in (('BCE', baseline, args.baseline), ('LS', experiment, args.run)):
        for label in ('ready', 'last'):
            checkpoint = root/(label+'.zip')
            if not checkpoint.exists():
                continue
            model, _, metadata = module.load(checkpoint)
            before = parameter_hash(model.policy), parameter_hash(model.discriminator)
            physical = fixed_physical_panel(model, paths)
            panels = {name: forward_panel(model, args.archived, name) for name in ('ready', 'last')}
            entry = dict(steps=model.num_timesteps, checkpoint_sha256=metadata['checkpoint_sha256'],
                synthetic_qa=model.quality(), physical=physical, archived_forward=panels)
            assert before == (parameter_hash(model.policy), parameter_hash(model.discriminator))
            result['models'][variant+'_'+label] = entry
            flat.append(dict(variant=variant, checkpoint=label, trained_steps=model.num_timesteps,
                physical_correct=physical['correctly_ranked'], physical_total=physical['total'],
                sampled_ready_rank=panels['ready']['rank_fraction'],
                sampled_last_rank=panels['last']['rank_fraction'],
                sampled_ready_reward_std=panels['ready']['reward_std'],
                sampled_last_reward_std=panels['last']['reward_std']))
            write_json(args.output/'summary.json', result)
            print(variant, label, 'physical', physical['correctly_ranked'], '/', physical['total'],
                'sampled ranks', [round(panels[name]['rank_fraction'], 3) for name in ('ready', 'last')], flush=True)
            model.get_env().close()
    result.update(status='complete', elapsed_s=time.monotonic()-started)
    write_json(args.output/'summary.json', result)
    with (args.output/'comparison.csv').open('w') as file:
        writer = csv.DictWriter(file, fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=Path('runs/acceleration_protocol_baseline/ACC-B01'))
    parser.add_argument('--run', type=Path, default=Path('runs/acceleration_least_squares/ACC-LS01'))
    parser.add_argument('--archived', type=Path, default=Path('runs/acceleration_transition_audit/ACC-T01'))
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
