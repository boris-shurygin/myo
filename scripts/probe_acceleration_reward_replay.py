"""D-only paired ablation: does native negative replay distort phase weighting?

Original binary labels, reference bank, network, regularizers and optimizer
settings. Only inclusion of generated negative replay differs. E and all
motor weights stay fixed; physical teacher trajectories are evaluation only.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from myo import vertical_acceleration_single as experiment
from myo.train_vertical_ppo import write_json
from myo.vertical_motion_ppo import parameter_hash
from audit_acceleration_reward import histories, paired


def batch(rng):
    base = experiment.base
    skills = base.skills()
    ids = rng.integers(len(skills), size=128)
    seconds = rng.uniform(-.2, 1.8, 128)
    for j in range(64):
        seconds[j] = rng.uniform(0., skills[ids[j]].duration_s)
    tempos = rng.choice([.75, 1., 1.25], 128)
    lengths = rng.choice([1, 2, 3], 128, p=[.01, .01, .98])
    real = torch.tensor(np.stack([base.real_history(skills[i], p/skills[i].duration_s,
        t/skills[i].duration_s, int(n)) for i, p, t, n in zip(ids, seconds, tempos, lengths)]), requires_grad=True)
    refs = torch.tensor(np.stack([skills[i].features() for i in ids]))
    wrong = real.detach().clone()
    perturb = rng.choice([-1., 1.], (128, 1))*rng.uniform(.25, 4., (128, 1))+rng.normal(0., .1, (128, 3))
    wrong[:, :3] += torch.tensor(perturb, dtype=torch.float32)*(wrong[:, 9:] > 0)
    active = real[:, :3].detach().square().mean(-1).sqrt() >= .2
    wrong[active & (torch.arange(128) % 3 == 0), :3] = 0.
    rev = active & (torch.arange(128) % 3 == 1)
    wrong[rev, :3] = -real.detach()[rev, :3]
    return real, wrong, refs


@torch.no_grad()
def evaluate(model, discriminator, evaluation):
    results = {}
    for name, (h, z, count, length) in evaluation.items():
        logit = discriminator(h, z)
        result = {}
        for temperature in (5, 20):
            reward = (2*F.softplus(logit/temperature)).clamp(max=20).numpy().reshape(count, length)
            result[f'T{temperature}'] = dict(raw=reward.sum(-1).tolist(),
                discounted=(reward@(.99**np.arange(length))).tolist())
        results[name] = result
    original = model.discriminator
    try:
        model.discriminator = discriminator
        gate = model.quality()
    finally:
        model.discriminator = original
    return dict(synthetic_gate_passed=gate['passed'], synthetic_gate_score=gate['score'],
        comparisons={f'T{t}': {a: paired(results['teacher'][f'T{t}'][a], results['policy'][f'T{t}'][a])
                               for a in ('raw', 'discounted')} for t in (5, 20)})


def run(args):
    torch.set_num_threads(1); started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    model, _, metadata = experiment.load(args.checkpoint)
    source = json.loads(args.trajectories.read_text())
    if source['sha256'] != metadata['checkpoint_sha256']:
        raise ValueError('Frozen checkpoint differs from trajectory source')
    policy_hash = parameter_hash(model.policy)
    evaluation = {}
    for name in ('policy', 'teacher'):
        cases = source['stochastic_controller_comparison'][name]['cases']
        h = torch.cat([histories(case['samples']) for case in cases])
        with torch.no_grad():
            refs = torch.tensor(np.repeat(experiment.task().features()[None], len(h), 0))
            z = model.policy.mlp_extractor.encoder(refs)
        evaluation[name] = h, z, len(cases), 100
    # Precompute replay conditions/clean reference, with E frozen throughout.
    replay_h = torch.tensor(model.replay_h)
    replay_r = torch.tensor(model.replay_r)
    with torch.no_grad():
        replay_z = model.policy.mlp_extractor.encoder(replay_r)
        replay_target = experiment.base.expected_history(replay_h, replay_r)
    result = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=metadata['checkpoint_sha256'],
        policy_sha256=policy_hash, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        replay_size=len(replay_h), updates=args.updates, baseline=evaluate(model, model.discriminator, evaluation),
        runs=[], note='Fixed D-only update budget, no plateau claim; physical probes never provide training labels.')
    for seed in args.seeds:
        for use_replay in (True, False):
            discriminator = copy.deepcopy(model.discriminator)
            optimizer = torch.optim.Adam(discriminator.parameters(), lr=3e-4)
            rng, replay_rng = np.random.default_rng(seed), np.random.default_rng(seed+100000)
            trace = []
            for step in range(1, args.updates+1):
                real, wrong, refs = batch(rng)
                with torch.no_grad():
                    z = model.policy.mlp_extractor.encoder(refs)
                positive, negative = discriminator(real, z), discriminator(wrong, z)
                classification = .5*(F.softplus(-positive).mean()+F.softplus(negative).mean())
                if use_replay:
                    index = replay_rng.integers(len(replay_h), size=128)
                    classification = (2*classification+.5*(F.softplus(-discriminator(replay_target[index], replay_z[index])).mean()
                        +F.softplus(discriminator(replay_h[index], replay_z[index])).mean()))/3
                grad = torch.autograd.grad(positive.sum(), real, create_graph=True)[0][:, :3]
                loss = classification+5*grad.square().sum(-1).mean()+.01*discriminator.logit.weight.square().sum()
                optimizer.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(discriminator.parameters(), 5.); optimizer.step()
                if step % 1024 == 0 or step == args.updates:
                    metrics = evaluate(model, discriminator, evaluation)
                    trace.append(dict(step=step, loss=float(loss.detach()), **metrics))
                    print('D', seed, 'replay', use_replay, step,
                          metrics['comparisons']['T20']['discounted'], flush=True)
            assert policy_hash == parameter_hash(model.policy), 'D-only ablation changed a motor/encoder weight'
            weights = args.output/f'disc_seed{seed}_replay{int(use_replay)}.pt'
            torch.save(discriminator.state_dict(), weights)
            result['runs'].append(dict(seed=seed, replay=use_replay, trace=trace,
                weights=str(weights), sha256=hashlib.sha256(weights.read_bytes()).hexdigest()))
            result['elapsed_s'] = time.monotonic()-started
            write_json(args.output/'summary.json', result)
    print('END', result['elapsed_s'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--trajectories', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--updates', type=int, default=4096)
    p.add_argument('--seeds', type=int, nargs='+', default=[17, 29])
    run(p.parse_args())
