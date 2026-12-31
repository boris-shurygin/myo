"""Finite short skills: task completion is terminal, never a hidden future tail."""
import copy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from . import vertical_acceleration_short as short
from .train_vertical_ppo import write_json
from .vertical_motion_ppo import parameter_hash

SCHEMA = 'myo.acceleration_short_profiles.finite.v1'
skills, contexts, metrics = short.skills, short.contexts, short.metrics
DT, HISTORY, ACC_SCALE = short.DT, short.HISTORY, short.ACC_SCALE
expected_history = short.expected_history


class AccelerationEnv(short.AccelerationEnv):
    def step(self, action):
        obs, reward, failed, completed, info = super().step(action)
        info['skill_completed'] = completed
        return obs, reward, failed or completed, False, info

    def snapshot(self):
        return dict(super().snapshot(), termination='finite_skill.v1')

    def restore(self, saved):
        if saved.get('termination') != 'finite_skill.v1':
            raise ValueError('Finite-skill snapshot termination mismatch')
        super().restore(saved)


class FinitePPO(short.ShortPPO):
    pass


def make_model(*args, **kwargs):
    model = short.make_model(*args, **kwargs)
    model.__class__ = FinitePPO
    return model


# Manual inference/evaluation does not bootstrap values. The physical episode,
# samples, acceleration labels and end time are identical in the two envs.
evaluate = short.evaluate


def contract(env, identity):
    result = short.contract(env, identity)
    result.update(schema=SCHEMA,
        termination='physical failure OR completed finite acceleration fragment => terminated=True; '
                    'truncated=False; terminal V=0; no imagined continuation beyond skill',
        evaluation='same manual physical executions/acceleration-only metrics as short.v1; no value bootstrap')
    for path in (Path(__file__), Path(__file__).parents[2]/'scripts/train_acceleration_short_finite.py'):
        result['source_hashes'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def save(model, env, path):
    path = Path(path); vec = model.get_env(); wrapper = vec.envs[0]
    model.acceleration_contract = contract(env, model.predictor_identity)
    model.runtime_checkpoint = dict(environment=env.snapshot(), python_rng=random.getstate(),
        numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(), monitor_rewards=copy.deepcopy(wrapper.rewards),
        seeds=copy.deepcopy(vec._seeds), options=copy.deepcopy(vec._options),
        pending_h=copy.deepcopy(model.pending_h), pending_r=copy.deepcopy(model.pending_r))
    model.save(path)
    write_json(Path(str(path)+'.metadata.json'), dict(contract=model.acceleration_contract,
        initialization=model.initialization, trained_steps=model.num_timesteps,
        checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        policy_sha256=parameter_hash(model.policy), discriminator_sha256=parameter_hash(model.discriminator)))


def load(path, *, resume=False):
    path = Path(path); meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    if meta['contract'].get('schema') != SCHEMA:
        raise ValueError('Finite-skill checkpoint requires a new training run')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = AccelerationEnv(split=meta['contract']['environment_split'])
    expected = json.loads(json.dumps(contract(env, meta['contract']['predictor_identity'])))
    if meta['contract'] != expected or hashlib.sha256(path.read_bytes()).hexdigest() != meta['checkpoint_sha256']:
        raise ValueError('Finite-skill checkpoint contract mismatch')
    model = FinitePPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.num_timesteps != meta['trained_steps'] or parameter_hash(model.policy) != meta['policy_sha256']
            or parameter_hash(model.discriminator) != meta['discriminator_sha256']
            or json.loads(json.dumps(model.acceleration_contract)) != expected
            or model.initialization != meta['initialization']):
        raise ValueError('Finite-skill checkpoint identity mismatch')
    saved = model.runtime_checkpoint; env.restore(saved['environment']); model.bind(env)
    model.pending_h, model.pending_r = saved['pending_h'], saved['pending_r']
    vec = model.get_env(); vec._seeds, vec._options = saved['seeds'], saved['options']
    vec.envs[0].needs_reset, vec.envs[0].rewards = env.done, saved['monitor_rewards']
    model.install_exploration()
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta
