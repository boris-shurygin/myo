"""Keep all motion-code correspondences trained while E changes on partial rollouts.

Real/generated codes remain paired. An independent uniform conditional BCE
covers all fifty reference codes, with paired codes in both of its classes.
Historical sources are kept intact; migration is explicit and weight checked.
"""
import copy
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import vertical_calm_balanced as base
from .vertical_calm_balanced import (bank, skills, Skill, discriminator_batch, incompatible_pairs,
    RewardQuality, parameter_hash, contract)


class ExpandedEnv(base.ExpandedEnv):
    def contract(self):
        return {**super().contract(), 'schema': 'myo.vertical_calm_covered.v1',
                'coverage_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'D_reference_coverage': 'uniform fifty-code conditional BCE independent of paired generated-code BCE'}


class ExpandedPPO(base.ExpandedPPO):
    def fit_discriminator(self, maximum_updates=32768, minimum_updates=32):
        start = time.monotonic(); policy_before = parameter_hash(self.policy)
        current_h = np.asarray(self.pending_history, np.float32).reshape(-1, 20)
        current_r = np.asarray(self.pending_reference, np.float32).reshape(-1, 42)
        all_h = np.concatenate((self.replay_history, current_h))
        all_r = np.concatenate((self.replay_reference, current_r))
        h = torch.tensor(all_h); references = torch.tensor(all_r)
        before = self.quality(); metrics = before; trace = []
        best_key = (before['score'], -before['splits']['validation']['loss'])
        best = copy.deepcopy(self.discriminator.state_dict()), copy.deepcopy(self.disc_optimizer.state_dict())
        best_update = stale = updates = 0; stop = 'maximum_updates'
        data = bank(phase=self.get_env().envs[0].unwrapped.phase)
        quality = RewardQuality(position_tolerance_m=.002, velocity_tolerance_m_s=.005)
        empty_h, empty_r = torch.empty((0,20)), torch.empty((0,42))
        for updates in range(1, maximum_updates+1):
            real, clips, fake = discriminator_batch(data, h, references, len(current_h))
            if fake is not None:
                conditional_real, conditional_clips, _ = discriminator_batch(data, empty_h, empty_r, 0)
            else:
                conditional_real, conditional_clips = real, clips
            with torch.no_grad():
                z = self.policy.mlp_extractor.encoder(clips)
                conditional_z = self.policy.mlp_extractor.encoder(conditional_clips)
                wrong_h = conditional_real.roll(int(torch.randint(1, 128, ()).item()), 0)
                mask = incompatible_pairs(wrong_h, conditional_clips, quality)
            normalized = self.discriminator.normalized(torch.cat((real, conditional_real))).detach().requires_grad_(True)
            both_positive = self.discriminator.forward_normalized(normalized, torch.cat((z, conditional_z)))
            positive, conditional_positive = both_positive.chunk(2)
            conditional = (.5*(F.softplus(-conditional_positive[mask]).mean()+
                           F.softplus(self.discriminator(wrong_h[mask], conditional_z[mask])).mean()) if mask.any() else None)
            if fake is not None:
                generated = self.discriminator(fake, z)
                classification = .5*(F.softplus(-positive).mean()+F.softplus(generated).mean())
                if conditional is not None:
                    classification = (2*classification+conditional)/3
            elif conditional is not None:
                classification = conditional
            else:
                continue
            gradient = torch.autograd.grad(both_positive.sum(), normalized, create_graph=True)[0]
            l2 = sum(p.square().sum() for p in self.discriminator.parameters() if p.ndim > 1)
            loss = classification+5.*gradient.square().sum(-1).mean()+.01*self.discriminator.logit.weight.square().sum()+1e-4*l2
            self.disc_optimizer.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(self.discriminator.parameters(), 5.); self.disc_optimizer.step()
            if updates % 128 == 0:
                metrics = self.quality()
                trace.append(dict(updates=updates, quality=metrics))
                key = (metrics['score'], -metrics['splits']['validation']['loss'])
                if key[0] > best_key[0]+.002 or (key[0] >= best_key[0] and key[1] > best_key[1]+.001):
                    best_key = key; best_update = updates; stale = 0
                    best = copy.deepcopy(self.discriminator.state_dict()), copy.deepcopy(self.disc_optimizer.state_dict())
                else:
                    stale += 1
                if updates % 1024 == 0:
                    print('D', updates, 'score', round(metrics['score'], 4), metrics['passed'], flush=True)
                if metrics['passed'] and updates >= minimum_updates:
                    stop = 'quality_reached'; break
                if stale >= 64:
                    stop = 'development_plateau'; break
        if stop != 'quality_reached':
            self.discriminator.load_state_dict(best[0]); self.disc_optimizer.load_state_dict(best[1])
            metrics = self.quality()
        self.replay_history = all_h[-8192:].copy(); self.replay_reference = all_r[-8192:].copy()
        self.pending_history = []; self.pending_reference = []
        if parameter_hash(self.policy) != policy_before:
            raise RuntimeError('D fitting changed the policy')
        return dict(passed=bool(metrics['passed']), stop_reason=stop, updates=updates, selected_updates=best_update,
                    before=before, after=metrics, trace=trace, elapsed_s=time.monotonic()-start)


def fresh(predictor, identity, seed=0, n_steps=1024, n_epochs=10):
    model, env = base.fresh(predictor, identity, seed, n_steps, n_epochs)
    model.__class__ = ExpandedPPO; env.__class__ = ExpandedEnv
    return model, env


save = base.save
evaluate = base.evaluate


def load(path, *, resume=False):
    path = Path(path); meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    env = ExpandedEnv(meta['contract']['environment']['phase'])
    expected = contract(env, meta['contract']['predictor_identity'])
    if expected != meta['contract'] or hashlib.sha256(path.read_bytes()).hexdigest() != meta['checkpoint_sha256']:
        raise ValueError('Expanded repertoire checkpoint mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model = ExpandedPPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.calm_contract != expected or model.num_timesteps != meta['trained_steps'] or
        parameter_hash(model.policy) != meta['policy_weights_sha256'] or
        parameter_hash(model.discriminator) != meta['discriminator_weights_sha256']):
        raise ValueError('Expanded runtime identity mismatch')
    saved = model.runtime_checkpoint; env.restore(saved['environment']); model.bind(env)
    vector = model.get_env(); vector._seeds = model.vector_reset_queue['seeds']; vector._options = model.vector_reset_queue['options']
    vector.envs[0].needs_reset = env.done; vector.envs[0].rewards = saved['monitor_rewards']
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta

