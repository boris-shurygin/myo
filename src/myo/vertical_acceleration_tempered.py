"""Opt-in reward-temperature ablation, preserving the first acceleration run."""
import copy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from . import vertical_acceleration_calm as base
from .vertical_motion_ppo import parameter_hash
from .train_vertical_ppo import write_json

AccelerationEnv = base.AccelerationEnv
evaluate = base.evaluate
TEMPERATURE = 20.


class TemperedPPO(base.AccelerationPPO):
    @torch.no_grad()
    def style_reward(self, h, r):
        z = self.policy.mlp_extractor.encoder(torch.as_tensor(r[None]))
        logit = self.discriminator(torch.as_tensor(h[None]), z)
        return float((2*F.softplus(logit/TEMPERATURE)).clamp(max=20))

    @torch.no_grad()
    def quality(self):
        result = super().quality()
        for split in ('train', 'validation'):
            h, r = [], []
            for s in base.skills(split):
                for rate in (.85, 1.15):
                    for phase in np.linspace(-.15, 1.6, 32):
                        h.append(base.real_history(s, phase, rate)); r.append(s.features())
            h, r = torch.tensor(np.stack(h)), torch.tensor(np.stack(r))
            z = self.policy.mlp_extractor.encoder(r)
            far = h.clone()
            far[:, :base.HISTORY] += torch.where(torch.arange(len(h)) % 2 == 0, 1., -1.)[:, None]*2.
            real, wrong = self.discriminator(h, z), self.discriminator(far, z)
            q = result['splits'][split]
            q['tempered_margin'] = float(((2*F.softplus(real/TEMPERATURE)).clamp(max=20)-
                                          (2*F.softplus(wrong/TEMPERATURE)).clamp(max=20)).median())
        # Keep D stopping identical between branches; otherwise the reward
        # ablation would silently change the amount of D training as well.
        return result


def make_model(*args, **kwargs):
    model = base.make_model(*args, **kwargs)
    model.__class__ = TemperedPPO
    model.bind(model.get_env().envs[0].unwrapped)
    return model


def contract(env, identity):
    return {**base.contract(env, identity), 'schema': 'myo.acceleration_calm_tempered.v1',
            'reward': 'min(20,2*softplus(D/20)); failure -10; no direct tracking or effort',
            'reward_mapping': dict(temperature=TEMPERATURE, formula='min(20,2*softplus(D/T))',
                quality='same baseline D gate; actual tempered margin reported separately, not a stricter fitting target',
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())}


def save(model, env, path):
    path = Path(path); vec = model.get_env(); wrapper = vec.envs[0]
    model.acceleration_contract = contract(env, model.predictor_identity)
    model.runtime_checkpoint = dict(environment=env.snapshot(), python_rng=random.getstate(),
        numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(), monitor_rewards=copy.deepcopy(wrapper.rewards),
        seeds=copy.deepcopy(vec._seeds), options=copy.deepcopy(vec._options))
    model.save(path)
    write_json(Path(str(path)+'.metadata.json'), dict(contract=model.acceleration_contract,
        trained_steps=model.num_timesteps, checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        policy_sha256=parameter_hash(model.policy), discriminator_sha256=parameter_hash(model.discriminator)))


def load(path, *, resume=False):
    path = Path(path); meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    env = AccelerationEnv()
    expected = json.loads(json.dumps(contract(env, meta['contract']['predictor_identity'])))
    if meta['contract'] != expected or hashlib.sha256(path.read_bytes()).hexdigest() != meta['checkpoint_sha256']:
        raise ValueError('Tempered acceleration checkpoint contract mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model = TemperedPPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.num_timesteps != meta['trained_steps'] or parameter_hash(model.policy) != meta['policy_sha256']
            or parameter_hash(model.discriminator) != meta['discriminator_sha256']
            or json.loads(json.dumps(model.acceleration_contract)) != expected):
        raise ValueError('Tempered acceleration identity mismatch')
    saved = model.runtime_checkpoint; env.restore(saved['environment']); model.bind(env)
    vec = model.get_env(); vec._seeds, vec._options = saved['seeds'], saved['options']
    vec.envs[0].needs_reset, vec.envs[0].rewards = env.done, saved['monitor_rewards']
    model.install_exploration()
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta
