"""Fraction-clock lower PPO admitted by useful reward, with classification diagnostics."""
import copy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from . import vertical_acceleration_fraction as base
from .train_vertical_ppo import write_json
from .vertical_motion_ppo import parameter_hash

AccelerationEnv = base.AccelerationEnv
evaluate = base.evaluate


class RewardReadyPPO(base.FractionPPO):
    @torch.no_grad()
    def quality(self):
        classification = super().quality()
        components, diagnostics, whole = [], {}, {}
        reward = lambda x: (2*F.softplus(x/base.TEMPERATURE)).clamp(max=20)
        for split in ('train', 'validation'):
            diagnostics[split], whole[split] = {}, {}
            for skill in base.skills(split):
                h, refs = base._panel(skill, split, active=True)
                z = self.policy.mlp_extractor.encoder(refs)
                real = reward(self.discriminator(h, z))
                zero, reverse = h.clone(), h.clone()
                if skill.family == 'coast':
                    zero[:, :3] += .5; reverse[:, :3] -= .5
                else:
                    zero[:, :3] = 0.; reverse[:, :3] *= -1.
                a = reward(self.discriminator(zero, z))
                b = reward(self.discriminator(reverse, z))
                fine = []
                for sign in (-1., 1.):
                    near, far = h.clone(), h.clone()
                    near[:, :3] += sign*.5; far[:, :3] += sign*2.
                    n = reward(self.discriminator(near, z)); f = reward(self.discriminator(far, z))
                    fine.append(((real > n) & (n > f)).float())
                q = dict(rank_zero=float((real > a).float().mean()),
                    rank_reverse=float((real > b).float().mean()),
                    fine_rank=float(torch.cat(fine).mean()),
                    margin=float(torch.minimum(real-a, real-b).median()))
                c = [q['rank_zero']/.9, q['rank_reverse']/.9, q['fine_rank']/.85, q['margin']/.02]
                q['score'] = min(c); diagnostics[split][skill.name] = q; components.extend(c)
                all_h, all_refs = base._panel(skill, split)
                all_z = self.policy.mlp_extractor.encoder(all_refs)
                r = reward(self.discriminator(all_h, all_z)); ordering = []
                for sign in (-1., 1.):
                    near, far = all_h.clone(), all_h.clone()
                    near[:, :3] += sign*.5; far[:, :3] += sign*2.
                    n = reward(self.discriminator(near, all_z)); f = reward(self.discriminator(far, all_z))
                    fraction = float(((r > n) & (n > f)).float().mean())
                    ordering.append(fraction); components.append(fraction/.85)
                whole[split][skill.name] = ordering
        score = min(components)
        return dict(passed=score >= 1., score=score,
            mean_score=float(np.minimum(components, 1.1).mean()),
            balanced_bce=classification['balanced_bce'], active_profiles=diagnostics,
            whole_episode_fine=whole, classification=classification)


def make_model(*args, **kwargs):
    model = base.make_model(*args, **kwargs)
    model.__class__ = RewardReadyPPO
    return model


def contract(env, identity):
    result = base.contract(env, identity)
    result.update(schema='myo.acceleration_fraction_reward_ready.v1',
        discriminator_readiness='actual clipped T20 reward: reference>zero/reverse >=90%, '
            'reference>near>far >=85% active and whole episode, median margin>=.02; '
            'absolute classification is diagnostic only')
    for path in (Path(__file__), Path(__file__).parents[2]/'scripts/train_acceleration_reward_ready.py'):
        result['source_hashes'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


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
    if meta['contract'].get('schema') != 'myo.acceleration_fraction_reward_ready.v1':
        raise ValueError('Reward-readiness checkpoint requires explicit migration')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = AccelerationEnv(split=meta['contract']['environment_split'])
    expected = json.loads(json.dumps(contract(env, meta['contract']['predictor_identity'])))
    if meta['contract'] != expected or hashlib.sha256(path.read_bytes()).hexdigest() != meta['checkpoint_sha256']:
        raise ValueError('Reward-readiness checkpoint contract mismatch')
    model = RewardReadyPPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.num_timesteps != meta['trained_steps'] or parameter_hash(model.policy) != meta['policy_sha256']
            or parameter_hash(model.discriminator) != meta['discriminator_sha256']
            or json.loads(json.dumps(model.acceleration_contract)) != expected
            or model.initialization != meta['initialization']):
        raise ValueError('Reward-readiness checkpoint identity mismatch')
    saved = model.runtime_checkpoint; env.restore(saved['environment']); model.bind(env)
    vec = model.get_env(); vec._seeds, vec._options = saved['seeds'], saved['options']
    vec.envs[0].needs_reset, vec.envs[0].rewards = env.done, saved['monitor_rewards']
    model.install_exploration()
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta


def migrate(parent, output):
    model, env, metadata = base.load(parent, resume=True)
    model.__class__ = RewardReadyPPO
    model.readiness_migration = dict(parent=str(parent), parent_sha256=metadata['checkpoint_sha256'],
        changed='D readiness and checkpoint identity only; original networks, optimizers, clock and plant')
    if hasattr(model, 'study'):
        model.study.update(status='running', stop_reason=None)
    save(model, env, output)
    return model, env
