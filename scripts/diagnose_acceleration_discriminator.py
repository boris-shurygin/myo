"""Matched D-only ablations on nine fixed references, without motor training."""
import argparse
import copy
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from myo import vertical_acceleration_calm as core
from myo import vertical_acceleration_conditioned as conditioned
from myo.train_vertical_ppo import write_json
from myo.vertical_motion_ppo import parameter_hash


def histories(ids, phases, rates, lengths=None):
    """The same nine profiles in both splits; labels use exact interval averages."""
    phases = phases[:, None]+rates[:, None]*np.arange(-2, 1)[None]*core.DT
    acceleration = np.empty_like(phases)
    for i, skill in enumerate(core.skills()):
        selected = ids == i
        acceleration[selected] = skill.interval(phases[selected], rates[selected, None])/core.ACC_SCALE
    mask = np.ones_like(phases) if lengths is None else np.arange(3)[None] >= 3-lengths[:, None]
    return torch.tensor(np.c_[acceleration*mask, phases/2*mask,
        np.repeat((rates-1)[:, None], 3, 1)*mask, mask], dtype=torch.float32)


def sample(rng):
    ids = rng.integers(9, size=128)
    phases = rng.uniform(-.2, 1.8, 128)
    for j in range(64):
        phases[j] = rng.uniform(0., core.skills()[ids[j]].duration_s)
    rates = rng.choice([.75, 1., 1.25], 128)
    lengths = rng.choice([1, 2, 3], 128, p=[.01, .01, .98])
    real = histories(ids, phases, rates, lengths)
    wrong = real.clone()
    perturb = rng.choice([-1., 1.], (128, 1))*rng.uniform(.25, 4., (128, 1))
    perturb = perturb+rng.normal(0., .1, (128, 3))
    wrong[:, :3] += torch.tensor(perturb, dtype=torch.float32)*real[:, 9:]
    active = real[:, :3].square().mean(-1).sqrt() >= .2
    zero = active & (torch.arange(128) % 3 == 0)
    reverse = active & (torch.arange(128) % 3 == 1)
    wrong[zero, :3] = 0.
    wrong[reverse, :3] = -real[reverse, :3]
    return ids, real, wrong


def inputs(mode, h, real, ids, codes):
    code = codes[ids]
    if mode == 'target_context':
        # Diagnostic upper bound: reference acceleration, never future physics.
        code = torch.cat((real[:, :3], torch.zeros((len(real), 5))), -1)
    if mode == 'relative_phase':
        h = h.clone()
        duration = torch.tensor([s.duration_s for s in core.skills()])[ids]
        h[:, 3:6] *= 2/duration[:, None]
    elif mode == 'global_phase':
        h = h.clone()
        h[:, 3:6] *= 4.  # Pure unit scaling, no per-reference duration supplied.
    return h, code


@torch.no_grad()
def evaluate(discriminator, codes, mode, split):
    rows = []
    for i, skill in enumerate(core.skills()):
        rates = (.75, 1., 1.25) if split == 'train' else (.85, 1.15)
        phases = np.linspace(.02, skill.duration_s+.02, 65)
        if split != 'train':
            phases += .0017
        ids = np.full(len(phases)*len(rates), i)
        h = histories(ids, np.tile(phases, len(rates)), np.repeat(rates, len(phases)))
        if skill.family != 'coast':
            active = h[:, :3].square().mean(-1).sqrt() >= .2
            h = h[active]; ids = ids[active.numpy()]
        zero, reverse = h.clone(), h.clone()
        if skill.family == 'coast':
            zero[:, :3] += .5; reverse[:, :3] -= .5
        else:
            zero[:, :3] = 0.; reverse[:, :3] *= -1
        logits = [discriminator(*inputs(mode, item, h, ids, codes)) for item in (h, zero, reverse)]
        real, a, b = logits
        reward = lambda x: 2*F.softplus(x/20.)
        wrong = torch.cat((a, b))
        ranking = torch.cat((real > a, real > b)).float().mean()
        row = dict(skill=skill.name, real_accuracy=float((real > 0).float().mean()),
            negative_accuracy=float((wrong < 0).float().mean()), rank=float(ranking),
            zero_accuracy=float((a < 0).float().mean()), reverse_accuracy=float((b < 0).float().mean()),
            rank_zero=float((real > a).float().mean()), rank_reverse=float((real > b).float().mean()),
            margin=float(torch.minimum(reward(real)-reward(a), reward(real)-reward(b)).median()),
            bce=float(.5*(F.softplus(-real).mean()+F.softplus(wrong).mean())))
        row['score'] = min(row['real_accuracy']/.85, row['negative_accuracy']/.85,
                           row['rank']/.9, row['margin']/.02)
        near, far = h.clone(), h.clone()
        sign = torch.where(torch.arange(len(h)) % 2 == 0, 1., -1.)[:, None]
        near[:, :3] += .5*sign; far[:, :3] += 2*sign
        near = discriminator(*inputs(mode, near, h, ids, codes))
        far = discriminator(*inputs(mode, far, h, ids, codes))
        row['ordered_biases'] = float(((real > near) & (near > far)).float().mean())
        # Does the same physical window become less likely with a different code?
        if mode != 'target_context':
            swapped = discriminator(*inputs(mode, h, h, (ids+1) % 9, codes))
            row['correct_code_rank'] = float((real > swapped).float().mean())
        rows.append(row)
    return dict(cases=rows, mean_bce=float(np.mean([r['bce'] for r in rows])),
        mean_rank=float(np.mean([r['rank'] for r in rows])),
        worst_rank=min(r['rank'] for r in rows),
        worst_margin=min(r['margin'] for r in rows),
        score=min(r['score'] for r in rows),
        mean_score=float(np.mean([np.clip(r['score'], -1, 1.1) for r in rows])))


def run(args):
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'source.py').write_bytes(Path(__file__).read_bytes())
    model, _, meta = conditioned.load(args.checkpoint)
    before = parameter_hash(model.policy), parameter_hash(model.discriminator)
    with torch.no_grad():
        refs = torch.tensor(np.stack([s.features() for s in core.skills()]))
        raw_codes = model.policy.mlp_extractor.encoder(refs).clone()
    # Nine equidistant fixed identifiers in eight dimensions, same code dimension.
    centered = np.eye(9)-np.ones((9, 9))/9
    basis, _ = np.linalg.qr(centered[:, :8])
    simplex = torch.tensor(basis/np.sqrt(8/9), dtype=torch.float32)
    arms = [('original_r1_5', 'raw', 5.), ('r1_.05', 'raw', .05),
            ('r1_0', 'raw', 0.), ('simplex_r1_0', 'simplex', 0.),
            ('relative_phase_r1_0', 'relative_phase', 0.),
            ('target_context_r1_0', 'target_context', 0.),
            ('global_phase_r1_0', 'global_phase', 0.),
            ('relative_phase_r1_.05', 'relative_phase', .05),
            ('relative_phase_r1_5', 'relative_phase', 5.),
            ('target_context_r1_5', 'target_context', 5.)]
    if args.only:
        arms = [a for a in arms if a[0] in args.only]
        if len(arms) != len(args.only):
            raise ValueError('Unknown or repeated ablation name')
    results = []
    for name, mode, penalty in arms:
        torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
        discriminator = core.AccelerationDiscriminator()
        optimizer = torch.optim.Adam(discriminator.parameters(), lr=3e-4)
        codes = simplex if mode == 'simplex' else raw_codes
        history = []; started = time.monotonic(); best_key = -np.inf; best = None
        for update in range(1, args.updates+1):
            ids, real, wrong = sample(rng); real.requires_grad_(True)
            positive = discriminator(*inputs(mode, real, real.detach(), ids, codes))
            negative = discriminator(*inputs(mode, wrong, real.detach(), ids, codes))
            classification = .5*(F.softplus(-positive).mean()+F.softplus(negative).mean())
            grad = torch.autograd.grad(positive.sum(), real, create_graph=True)[0][:, :3]
            r1 = grad.square().sum(-1).mean()
            logit_l2 = .01*discriminator.logit.weight.square().sum()
            loss = classification+penalty*r1+logit_l2
            optimizer.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(discriminator.parameters(), 5.); optimizer.step()
            if update % 256 == 0 or update == args.updates:
                panel = {s: evaluate(discriminator, codes, mode, s) for s in ('train', 'validation')}
                history.append(dict(update=update, panel=panel, training_bce=float(classification.detach()),
                    r1=float(r1.detach()), weighted_r1=float(penalty*r1.detach()), logit_l2=float(logit_l2.detach())))
                # Select on all profiles, no unseen-reference requirement.
                key = panel['validation']['mean_score']
                if key > best_key:
                    best_key = key; best = copy.deepcopy(discriminator.state_dict()); best_update = update
                print(name, update, {k: round(panel['validation'][k], 4)
                    for k in ('mean_bce', 'worst_rank', 'worst_margin', 'score')}, flush=True)
        last = {s: evaluate(discriminator, codes, mode, s) for s in ('train', 'validation')}
        discriminator.load_state_dict(best)
        selected = {s: evaluate(discriminator, codes, mode, s) for s in ('train', 'validation')}
        args.output.mkdir(parents=True, exist_ok=True)
        torch.save(dict(discriminator=discriminator.state_dict(), codes=codes, mode=mode,
            optimizer_last=optimizer.state_dict(), seed=args.seed, selected_update=best_update), args.output/f'{name}.pt')
        # Selected weights and the final optimizer need not belong to the same step.
        # These diagnostic snapshots are for frozen audits, never PPO resume.
        results.append(dict(name=name, mode=mode, r1_coefficient=penalty, updates=args.updates,
            selected_update=best_update, elapsed_s=time.monotonic()-started, selected=selected, last=last, history=history))
        assert before == (parameter_hash(model.policy), parameter_hash(model.discriminator))
        write_json(args.output/'report.json', dict(checkpoint_sha256=meta['checkpoint_sha256'],
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), seed=args.seed,
            references='same nine canonical TRAIN references in train/development; no amplitude/duration split',
            design='fresh D per arm; same minibatches/initial weights; no E/PPO/physics updates; test unopened',
            source_policy_and_discriminator_unchanged=True, results=results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('runs/acceleration_calm/conditioned_seed0/last.zip'))
    parser.add_argument('--output', type=Path, default=Path('runs/acceleration_calm/d_fixed9_diagnosis'))
    parser.add_argument('--updates', type=int, default=4096)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--only', nargs='+')
    run(parser.parse_args())
