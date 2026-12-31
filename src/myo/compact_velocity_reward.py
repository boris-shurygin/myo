"""Explicit task-velocity scaling, without changing the compact native plant."""
import copy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from .vertical_calm_compact import CompactEnv, CompactPPO
from .vertical_motion import REWARD
from .vertical_motion_ppo import parameter_hash


SCHEMA = 'myo.vertical_calm_compact_velocity.v1'


class VelocityCompactEnv(CompactEnv):
    def __init__(self, *args, velocity_scale_m_s=.02, **kwargs):
        super().__init__(*args, **kwargs)
        self.velocity_scale_m_s = float(velocity_scale_m_s)
        if not np.isfinite(self.velocity_scale_m_s) or self.velocity_scale_m_s <= 0:
            raise ValueError('Positive finite velocity scale required')

    def step(self, action, *, pulse_N=None):
        obs, reward, failed, truncated, info = super().step(action, pulse_N=pulse_N)
        a = np.asarray(info['lower_samples'])
        error = a[:, 2]-a[:, 4]
        old = REWARD['velocity_weight']*np.exp(-(error/REWARD['velocity_scale_m_s'])**2)
        new = REWARD['velocity_weight']*np.exp(-(error/self.velocity_scale_m_s)**2)
        # Same endpoint samples and native discount as HierarchyEnv.step.
        reward += REWARD['training_multiplier']*float(np.dot(.99**np.arange(len(a)), new-old))
        info['reward_components']['velocity'] = float(new[-1])
        info['raw_reward'] += float(new[-1]-old[-1])
        return obs, reward, failed, truncated, info

    def contract(self):
        base = super().contract()
        return {**base, 'schema': SCHEMA,
                'reward': {**base['reward'], 'velocity_scale_m_s': self.velocity_scale_m_s},
                'velocity_reward_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def adopt_velocity_reward(model, env, scale):
    """Explicit between-rollout migration: physical state/optimizer stay intact."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Positive finite velocity scale required')
    env.__class__ = VelocityCompactEnv
    env.velocity_scale_m_s = float(scale)
    return env


def load_velocity_compact(path, *, resume=False):
    """Strict native and optimizer resume under the stored reward definition."""
    path = Path(path)
    metadata = json.loads(Path(str(path)+'.metadata.json').read_text())
    if (metadata['contract']['schema'] != SCHEMA
            or metadata['checkpoint_sha256'] != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise ValueError('Compact velocity checkpoint identity mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model = CompactPPO.load(path, device='cpu', force_reset=False)
    env = VelocityCompactEnv(model.executor_bundle, metadata['stage'],
        episode_seconds=metadata['contract']['episode_seconds'],
        upper_repeat=metadata['contract']['upper_repeat'],
        velocity_scale_m_s=metadata['contract']['reward']['velocity_scale_m_s'])
    if (env.contract() != metadata['contract'] or model.hierarchy_contract != env.contract()
            or parameter_hash(env.executor.policy) != metadata['lower_weights_sha256']
            or parameter_hash(model.policy) != metadata['upper_weights_sha256']
            or model.num_timesteps != metadata['trained_steps']):
        raise ValueError('Compact velocity runtime contract mismatch')
    model.set_env(env, force_reset=False)
    saved = model.runtime_checkpoint
    env.restore(saved['environment'])
    vector = model.get_env()
    vector._seeds = copy.deepcopy(saved['reset_seeds'])
    vector._options = copy.deepcopy(saved['reset_options'])
    vector.envs[0].needs_reset = env.done
    vector.envs[0].rewards = saved['monitor_rewards']
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, metadata
