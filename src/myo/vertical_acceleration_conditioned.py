"""Acceleration CALM with active-profile conditional discriminator checks.

Global easy zero-acceleration windows cannot certify the motion reward.
Real/fake key priors remain paired; hard conditional examples have matching keys.
"""
import copy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import vertical_acceleration_calm as core
from . import vertical_acceleration_tempered as tempered
from . import vertical_acceleration_equilibrium as equilibrium
from .train_vertical_ppo import write_json
from .vertical_motion_ppo import parameter_hash

AccelerationEnv = core.AccelerationEnv
evaluate = core.evaluate


def active_panel(split, skill):
    histories = []
    for rate in (.85, 1.15):
        for phase in np.linspace(.02, skill.duration_s+.02, 65):
            h = core.real_history(skill, phase, rate)
            if skill.family == 'coast' or np.sqrt(np.mean(h[:core.HISTORY]**2)) >= .2:
                histories.append(h)
    return torch.tensor(np.stack(histories)), torch.tensor(np.repeat(skill.features()[None], len(histories), 0))


class ConditionedPPO(tempered.TemperedPPO):
    @torch.no_grad()
    def quality(self):
        result = super().quality()
        scores = [result['score']]; diagnostics = {}
        for split in ('train', 'validation'):
            diagnostics[split] = {}
            for skill in core.skills(split):
                h, r = active_panel(split, skill)
                z = self.policy.mlp_extractor.encoder(r)
                zero, reverse = h.clone(), h.clone()
                if skill.family == 'coast':
                    zero[:, :core.HISTORY] += .5
                    reverse[:, :core.HISTORY] -= .5
                else:
                    zero[:, :core.HISTORY] = 0.
                    reverse[:, :core.HISTORY] *= -1.
                real = self.discriminator(h, z)
                a, b = self.discriminator(zero, z), self.discriminator(reverse, z)
                reward = lambda x: (2*F.softplus(x/tempered.TEMPERATURE)).clamp(max=20)
                q = dict(real=float((real > 0).float().mean()),
                    zero_negative=float((a < 0).float().mean()), reverse_negative=float((b < 0).float().mean()),
                    rank_zero=float((real > a).float().mean()), rank_reverse=float((real > b).float().mean()),
                    margin=float(torch.minimum(reward(real)-reward(a), reward(real)-reward(b)).median()))
                components = [q['real']/.85, q['zero_negative']/.85, q['reverse_negative']/.85,
                              q['rank_zero']/.9, q['rank_reverse']/.9, q['margin']/.02]
                q['score'] = min(components)
                diagnostics[split][skill.name] = q
                scores.extend(components)
        result.update(active_profiles=diagnostics, score=min(scores),
                      mean_score=float(np.minimum(scores, 1.1).mean()))
        result['passed'] = result['score'] >= 1.
        return result

    def fit_discriminator(self, maximum_updates=8192):
        before = parameter_hash(self.policy)
        self.replay_h = np.concatenate((self.replay_h, np.asarray(self.pending_h, np.float32).reshape(-1, 4*core.HISTORY)))[-8192:]
        self.replay_r = np.concatenate((self.replay_r, np.asarray(self.pending_r, np.float32).reshape(-1, core.REFERENCE_SIZE)))[-8192:]
        self.pending_h, self.pending_r = [], []
        best_score, best_mean, stale, best, trace = -np.inf, -np.inf, 0, None, []
        for update in range(1, maximum_updates+1):
            ids = np.random.randint(len(core.skills()), size=128)
            phases = np.random.uniform(-.2, 1.8, 128)
            for j in range(64):
                phases[j] = np.random.uniform(0., core.skills()[ids[j]].duration_s)
            rates = np.random.choice([.75, 1., 1.25], 128)
            lengths = np.random.choice([1, 2, 3], 128, p=[.01, .01, .98])
            real = torch.tensor(np.stack([core.real_history(core.skills()[i], p, r, int(n))
                for i, p, r, n in zip(ids, phases, rates, lengths)]), requires_grad=True)
            refs = torch.tensor(np.stack([core.skills()[i].features() for i in ids]))
            with torch.no_grad():
                z = self.policy.mlp_extractor.encoder(refs)
            wrong = real.detach().clone()
            # Both signs, coherent offsets and shape errors; masks match positives.
            bias = np.random.choice([-1., 1.], (128, 1))*np.random.uniform(.25, 4., (128, 1))
            perturb = bias+np.random.normal(0., .1, (128, core.HISTORY))
            wrong[:, :core.HISTORY] += torch.tensor(perturb, dtype=torch.float32)*wrong[:, 3*core.HISTORY:]
            active = real[:, :core.HISTORY].detach().square().mean(-1).sqrt() >= .2
            zero_ids = active & (torch.arange(128) % 3 == 0)
            reverse_ids = active & (torch.arange(128) % 3 == 1)
            wrong[zero_ids, :core.HISTORY] = 0.
            wrong[reverse_ids, :core.HISTORY] = -real.detach()[reverse_ids, :core.HISTORY]
            positive, negative = self.discriminator(real, z), self.discriminator(wrong, z)
            classification = .5*(F.softplus(-positive).mean()+F.softplus(negative).mean())
            if len(self.replay_h):
                index = np.random.randint(len(self.replay_h), size=128)
                fake = torch.tensor(self.replay_h[index]); fr = torch.tensor(self.replay_r[index])
                # Real and generated examples have identical code/phase/mask priors.
                with torch.no_grad():
                    fz = self.policy.mlp_extractor.encoder(fr)
                    # Reconstruct expected acceleration from the complete reference
                    # on the SAME actual phase history, rather than resampling phase.
                    target = core.expected_history(fake, fr)
                generated = self.discriminator(fake, fz)
                paired = self.discriminator(target, fz)
                classification = (2*classification+.5*(F.softplus(-paired).mean()+F.softplus(generated).mean()))/3
            grad = torch.autograd.grad(positive.sum(), real, create_graph=True)[0][:, :core.HISTORY]
            loss = classification+5*grad.square().sum(-1).mean()+.01*self.discriminator.logit.weight.square().sum()
            self.disc_optimizer.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(self.discriminator.parameters(), 5.)
            self.disc_optimizer.step()
            if update % 128 == 0:
                quality = self.quality(); trace.append(dict(update=update, **quality))
                if update % 512 == 0:
                    worst = sorted((q['score'], name) for panel in quality['active_profiles'].values()
                                   for name, q in panel.items())[:3]
                    print('D active', update, 'score', round(quality['score'], 3),
                          'worst', [(name, round(score, 3)) for score, name in worst], flush=True)
                score = quality['score']
                if score > best_score+.002 or (score >= best_score and quality['mean_score'] > best_mean+.002):
                    best_score, best_mean, stale = score, quality['mean_score'], 0
                    best = copy.deepcopy(self.discriminator.state_dict()), copy.deepcopy(self.disc_optimizer.state_dict())
                else:
                    stale += 1
                if quality['passed']:
                    reason = 'quality_reached'; break
                if stale >= 32:
                    reason = 'development_plateau'; break
        else:
            reason = 'maximum_updates'
        if reason != 'quality_reached' and best is not None:
            self.discriminator.load_state_dict(best[0]); self.disc_optimizer.load_state_dict(best[1])
        assert before == parameter_hash(self.policy), 'D fitting changed motor weights'
        return dict(updates=update, stop_reason=reason, quality=self.quality(), trace=trace)



def make_model(*args, **kwargs):
    model = equilibrium.make_model(*args, **kwargs)
    model.__class__ = ConditionedPPO
    model.bind(model.get_env().envs[0].unwrapped)
    return model


def contract(env, identity):
    return {**tempered.contract(env, identity), 'schema': 'myo.acceleration_calm_conditioned.v1',
        'conditional_reward_quality': dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            history='unchanged acceleration/phase/rate/mask; no added physical sensors',
            sampling='half uniform time, half active interval; paired keys in each positive/negative group',
            negatives='coherent offsets, zero acceleration and sign-reversed profiles; no false zero/zero negative',
            gate='every train/dev profile: real/wrong85%, target beats zero/reverse90%, actual T20 margin.02')}


def save(model, env, path):
    path = Path(path); vec = model.get_env(); wrapper = vec.envs[0]
    model.acceleration_contract = contract(env, model.predictor_identity)
    model.runtime_checkpoint = dict(environment=env.snapshot(), python_rng=random.getstate(),
        numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(), monitor_rewards=copy.deepcopy(wrapper.rewards),
        seeds=copy.deepcopy(vec._seeds), options=copy.deepcopy(vec._options))
    model.save(path)
    write_json(Path(str(path)+'.metadata.json'), dict(contract=model.acceleration_contract,
        initialization=model.initialization, trained_steps=model.num_timesteps,
        checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        policy_sha256=parameter_hash(model.policy), discriminator_sha256=parameter_hash(model.discriminator)))


def load(path, *, resume=False):
    path = Path(path); meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    env = AccelerationEnv()
    expected = json.loads(json.dumps(contract(env, meta['contract']['predictor_identity'])))
    if meta['contract'] != expected or hashlib.sha256(path.read_bytes()).hexdigest() != meta['checkpoint_sha256']:
        raise ValueError('Conditional acceleration checkpoint contract mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model = ConditionedPPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.num_timesteps != meta['trained_steps'] or parameter_hash(model.policy) != meta['policy_sha256']
            or parameter_hash(model.discriminator) != meta['discriminator_sha256']
            or json.loads(json.dumps(model.acceleration_contract)) != expected
            or model.initialization != meta['initialization']):
        raise ValueError('Conditional acceleration identity mismatch')
    saved = model.runtime_checkpoint; env.restore(saved['environment']); model.bind(env)
    vec = model.get_env(); vec._seeds, vec._options = saved['seeds'], saved['options']
    vec.envs[0].needs_reset, vec.envs[0].rewards = env.done, saved['monitor_rewards']
    model.install_exploration()
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta
