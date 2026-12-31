"""Frozen code/phase decoding probe, independent of D classification and R1."""
import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from myo import vertical_acceleration_calm as core
from myo import vertical_acceleration_conditioned as conditioned
from myo.shared_vertical import mlp
from myo.train_vertical_ppo import write_json
from myo.vertical_motion_ppo import parameter_hash


def sample_histories(ids, phases, rates, split, available=None):
    phases = phases[:, None]+rates[:, None]*np.arange(-2, 1)[None]*.02
    target = np.empty_like(phases)
    for i, skill in enumerate(available if available is not None else core.skills(split)):
        mask = ids == i
        target[mask] = skill.interval(phases[mask], rates[mask, None])/.1
    context = np.c_[phases/2., np.repeat((rates-1)[:, None], 3, 1), np.ones_like(phases)]
    return torch.tensor(context, dtype=torch.float32), torch.tensor(target, dtype=torch.float32)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.code = mlp(8, (128, 32))
        self.tail = nn.Sequential(mlp(41, (128, 128)), nn.Linear(128, 3))

    def forward(self, code, context):
        return self.tail(torch.cat((self.code(code), context), -1))


def run(args):
    torch.set_num_threads(1); torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model, _, meta = conditioned.load(args.checkpoint)
    before = parameter_hash(model.policy), parameter_hash(model.discriminator)
    codes, panels = {}, {}
    available = list(core.skills())
    if args.expanded_reference_bank:
        available = [core.skills()[0]]+[core.AccelerationSkill(
            f'aux_{i}_{a}_{t}', s.family, s.magnitude*a, s.duration_s*t)
            for i, s in enumerate(core.skills()[1:]) for a in (.8, 1., 1.2) for t in (.85, 1., 1.15)]
    with torch.no_grad():
        for split in ('train', 'validation'):
            codes[split] = model.policy.mlp_extractor.encoder(torch.tensor(np.stack([s.features() for s in core.skills(split)])))
            ids = np.repeat(np.arange(9), 200)
            phases = np.tile(np.repeat(np.linspace(-.15, 1.6, 100), 2), 9)
            rates = np.tile([.85, 1.15], 900)
            context, target = sample_histories(ids, phases, rates, split)
            panels[split] = ids, context, target
        training_codes = model.policy.mlp_extractor.encoder(torch.tensor(np.stack([s.features() for s in available])))
    decoder = Decoder(); optimizer = torch.optim.Adam(decoder.parameters(), lr=3e-4)

    @torch.no_grad()
    def evaluate():
        result = {}
        for split, (ids, context, target) in panels.items():
            prediction = decoder(codes[split][ids], context)
            error = (prediction-target)*.1
            cases = []
            for i, skill in enumerate(core.skills(split)):
                mask = torch.tensor(ids == i)
                if skill.family != 'coast':
                    mask &= target.square().mean(-1).sqrt() >= .2
                cases.append(dict(skill=skill.name, rmse_m_s2=float(error[mask].square().mean().sqrt())))
            result[split] = dict(active_profile_rmse_mean=float(np.mean([c['rmse_m_s2'] for c in cases])), cases=cases)
        return result

    started = time.monotonic(); best_key = 1e9; best = None; stale = 0; history = []
    for update in range(1, 8193):
        ids = rng.integers(len(available), size=128)
        phases = rng.uniform(-.2, 1.8, 128)
        for j in range(64):
            phases[j] = rng.uniform(0., available[ids[j]].duration_s)
        rates = rng.choice([.75, 1., 1.25], 128)
        context, target = sample_histories(ids, phases, rates, 'train', available)
        prediction = decoder(training_codes[ids], context)
        loss = (prediction-target).square().mean()
        optimizer.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(decoder.parameters(), 5.); optimizer.step()
        if update % 256 == 0:
            panel = evaluate(); key = panel['validation']['active_profile_rmse_mean']
            history.append(dict(update=update, panel=panel))
            if key < best_key*.98:
                best_key = key; best = copy.deepcopy(decoder.state_dict()); stale = 0
            else:
                stale += 1
            print(update, {s: round(p['active_profile_rmse_mean'], 5) for s, p in panel.items()}, flush=True)
            if all(c['rmse_m_s2'] <= .01 for s in panel.values() for c in s['cases']):
                stop = 'all_train_development_profiles_below_.01'; break
            if update >= 2048 and stale >= 8:
                stop = 'development_plateau'; break
    else:
        stop = 'diagnostic_update_budget'
    decoder.load_state_dict(best)
    assert before == (parameter_hash(model.policy), parameter_hash(model.discriminator))
    write_json(args.output, dict(checkpoint_sha256=meta['checkpoint_sha256'], updates=update, stop_reason=stop,
        training_references=[asdict(s) for s in available], training_reference_count=len(available),
        frozen_policy_discriminator_verified=True, elapsed_s=time.monotonic()-started, panel=evaluate(), history=history,
        design='fixed existing E; code8->128->32; context9+32->2x128 SiLU->acceleration3; Adam3e-4 MSE; no D/R1/PPO/physics; test unopened'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expanded-reference-bank', action='store_true')
    run(parser.parse_args())
