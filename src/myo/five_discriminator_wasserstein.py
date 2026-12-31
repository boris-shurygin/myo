"""Isolated D-only objective comparison; native motor contracts are unchanged."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import vertical_five_skills_reference_start as native


SCHEMA = 'myo.five_D_wasserstein_study.v1'
UPDATES = 32768
EVALUATIONS = (0, 256, 1024, 4096, 8192, 16384, UPDATES)
SAMPLING_SEED = 4103
R1, HEAD_PENALTY, WEIGHT_PENALTY, GRAD_CLIP = .005, .01, 1e-4, 5.


def objective_term(positive, wrong, generated, objective):
    if objective == 'ls':
        return .5*((positive-1).square().mean()+
                   .5*((wrong+1).square().mean()+(generated+1).square().mean()))
    if objective == 'w':
        return .5*(-positive.mean()+.5*(wrong.mean()+generated.mean()))
    raise ValueError(objective)


def affine_reward(scores, mean, std):
    return (np.asarray(scores)-mean)/max(float(std), 1e-6)


def clone(parent):
    discriminator = copy.deepcopy(parent.discriminator)
    optimizer = torch.optim.Adam(discriminator.parameters(), lr=3e-4)
    optimizer.load_state_dict(copy.deepcopy(parent.disc_optimizer.state_dict()))
    group = optimizer.param_groups[0]
    assert (group['lr'], group['betas'], group['eps'], group['weight_decay']) == (
        3e-4, (.9, .999), 1e-8, 0)
    generator = torch.Generator(device='cpu').manual_seed(SAMPLING_SEED)
    return discriminator, optimizer, generator


def batch(parent, generator):
    ix = torch.randint(len(parent.bank_h), (128,), generator=generator)
    real_ids = torch.as_tensor(parent.bank_ids)[ix]
    wrong_ids = (real_ids+torch.randint(1, 5, real_ids.shape, generator=generator))%5
    replay_ix = torch.randint(len(parent.replay_h), (64,), generator=generator)
    return ix, wrong_ids, replay_ix


def features(parent):
    with torch.no_grad():
        encoder = parent.policy.mlp_extractor.encoder
        codes = encoder(torch.as_tensor(native.canonical_references())).detach()
        replay_codes = encoder(torch.as_tensor(parent.replay_r)).detach()
    return dict(real_h=torch.as_tensor(parent.bank_h), real_ids=torch.as_tensor(parent.bank_ids),
                codes=codes, replay_h=torch.as_tensor(parent.replay_h), replay_codes=replay_codes)


def update(discriminator, optimizer, arrays, indices, objective):
    ix, wrong_ids, replay_ix = indices
    real = arrays['real_h'][ix].clone().requires_grad_(True)
    ids = arrays['real_ids'][ix]
    wrong = discriminator(real.detach(), arrays['codes'][wrong_ids])
    generated = discriminator(arrays['replay_h'][replay_ix], arrays['replay_codes'][replay_ix])
    positive = discriminator(real, arrays['codes'][ids])
    adversarial = objective_term(positive, wrong, generated, objective)
    gradient = torch.autograd.grad(positive.sum(), real, create_graph=True)[0]
    gradient_penalty = gradient.square().sum(-1).mean()
    decay = sum(p.square().sum() for p in discriminator.parameters() if p.ndim>1)
    # Preserve native graph construction/accumulation order, including additions.
    loss = adversarial+R1*gradient_penalty+HEAD_PENALTY*discriminator.head.weight.square().sum()+WEIGHT_PENALTY*decay
    regularizer = loss-adversarial
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite D objective')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(discriminator.parameters(), GRAD_CLIP)
    if not torch.isfinite(grad_norm):
        raise FloatingPointError('Nonfinite D parameter gradient')
    optimizer.step()
    if not all(torch.isfinite(p).all() for p in discriminator.parameters()):
        raise FloatingPointError('Nonfinite D parameters')
    return dict(loss=float(loss.detach()), adversarial=float(adversarial.detach()),
                regularizer=float(regularizer.detach()), R1_unweighted=float(gradient_penalty.detach()),
                parameter_grad_norm=float(grad_norm), real_mean=float(positive.detach().mean()),
                wrong_mean=float(wrong.detach().mean()), fake_mean=float(generated.detach().mean()))


def save(path, discriminator, optimizer, generator, updates, identity, calibration):
    path = Path(path)
    saved = dict(schema=SCHEMA, identity=identity, updates=updates, calibration=calibration,
                 discriminator=discriminator.state_dict(), optimizer=optimizer.state_dict(),
                 sampler_rng=generator.get_state())
    tmp = path.with_suffix('.writing.pt')
    torch.save(saved, tmp)
    meta = dict(schema=SCHEMA, identity=identity, updates=updates,
                checkpoint_sha=native.sha256(tmp), D_sha=native.parameter_hash(discriminator))
    native.write(Path(str(tmp)+'.metadata.json'), meta)
    os.replace(tmp, path)
    os.replace(Path(str(tmp)+'.metadata.json'), Path(str(path)+'.metadata.json'))


def load(path, parent, expected):
    path = Path(path)
    meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    if meta['schema']!=SCHEMA or meta['identity']!=expected or native.sha256(path)!=meta['checkpoint_sha']:
        raise ValueError('Different D-only study checkpoint')
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if saved['schema']!=SCHEMA or saved['identity']!=expected or saved['updates']!=meta['updates']:
        raise ValueError('D-only payload contract mismatch')
    discriminator, optimizer, generator = clone(parent)
    discriminator.load_state_dict(saved['discriminator'], strict=True)
    optimizer.load_state_dict(saved['optimizer'])
    generator.set_state(saved['sampler_rng'])
    if native.parameter_hash(discriminator)!=meta['D_sha']:
        raise ValueError('D-only parameter hash mismatch')
    return discriminator, optimizer, generator, saved
