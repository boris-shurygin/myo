"""Normalized value loss throughout historical motion-code preparation."""
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from .vertical_calm import contract, save_calm, make_calm
from .vertical_calm_timing import TimedCalmEnv
from .vertical_calm_quality import (QualityCalmPPO, RewardQuality, RewardQualityFailure,
                                    enable_quality, quality_bank, quality_contract, reward_metrics)
from .vertical_calm_gate import CalibratedGateEnv, CalibratedGatePPO, transfer_gate, calibrated_metrics
from .vertical_calm_coverage import CoverageSettings, transfer_coverage
from .vertical_calm_exploration import ExplorationSettings, transfer_exploration, exploration_contract
from .vertical_calm_curriculum import transfer_curriculum
from .vertical_calm_value import (ValuePolicy, ValuePPO, ValueEnv, ValueSettings,
                                  ValueHead, value_contract)
from .vertical_motion_ppo import parameter_hash


SETTINGS = ValueSettings(True)


def preparation_contract(phase):
    return dict(schema='myo.calm_preparation_value.v1', phase=phase,
                value=value_contract(SETTINGS),
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


class WarmValueEnv(TimedCalmEnv):
    def contract(self):
        return {**super().contract(), 'schema':'myo.calm_warm_value.v1',
                'preparation':preparation_contract('warm')}


class ShapeValueEnv(CalibratedGateEnv):
    def contract(self):
        return {**super().contract(), 'schema':'myo.calm_shape_value.v1',
                'preparation':preparation_contract('shape')}


class NormalizedPreparation:
    __slots__ = ()
    _value_update = ValuePPO._value_update

    def train(self):
        panel = (quality_bank(0, 'validation', self.reward_quality)
                 if self.preparation_phase == 'warm' else self._development_panel)
        before = reward_metrics(self, panel, self.reward_quality)
        indices = np.linspace(0, len(self.train_clips)-1, 128, dtype=int)
        clips = torch.tensor(self.train_clips[indices])
        with torch.no_grad():
            codes = self.policy.mlp_extractor.encoder(clips).clone()
        self._value_update()
        with torch.no_grad():
            drift = (self.policy.mlp_extractor.encoder(clips)-codes).norm(dim=-1).mean()
        self.last_audit.update(encoder_code_drift_mean=float(drift), quality_before_ppo=before,
                              quality_after_ppo_before_d=reward_metrics(self, panel, self.reward_quality))
        self.last_quality = self.fit_discriminator()
        self.last_audit['discriminator'] = self.last_quality
        if not self.last_quality['passed']:
            raise RewardQualityFailure('preparation_quality_failure')


class WarmValuePPO(QualityCalmPPO):
    _value_update = ValuePPO._value_update
    train = NormalizedPreparation.train


class ShapeValuePPO(CalibratedGatePPO):
    _value_update = ValuePPO._value_update
    train = NormalizedPreparation.train


def quality(model):
    if model.preparation_phase == 'warm':
        return reward_metrics(model, quality_bank(0,'validation',model.reward_quality),model.reward_quality)
    return calibrated_metrics(model)


def fresh(predictor, identity, seed=0, **ppo):
    env = WarmValueEnv(hold_steps=(50,150))
    model = make_calm(env, predictor, identity, seed=seed, learning_rate=3e-4, **ppo)
    enable_quality(model, RewardQuality(maximum_updates=8192, plateau_checks=256, consecutive_passes=1))
    model.value_settings = SETTINGS
    model.policy.__class__ = ValuePolicy; model.policy.value_settings = SETTINGS
    model.policy.value_net = ValueHead(model.policy.value_net, SETTINGS)
    model.policy_class = ValuePolicy; model.policy_kwargs['value_settings'] = asdict(SETTINGS)
    model.__class__ = WarmValuePPO; model.preparation_phase = 'warm'
    assert model.num_timesteps == 0 and float(model.policy.value_net.count) == 0
    assert not model.policy.optimizer.state and not model.disc_optimizer.state
    return model, env


def replace_env(model, old, new):
    vector = model.get_env()
    queue = copy.deepcopy((vector._seeds, vector._options))
    rewards = copy.deepcopy(vector.envs[0].rewards)
    new.restore(old.snapshot()); model.set_env(new, force_reset=False); model.bind(new)
    vector = model.get_env(); vector._seeds, vector._options = queue
    vector.envs[0].needs_reset = new.done; vector.envs[0].rewards = rewards
    old.close()
    return new


def shape(model, env):
    env = transfer_coverage(model, env, CoverageSettings(maximum_d_updates=8192))
    env = transfer_exploration(model, env, ExplorationSettings(True,81.))
    env = transfer_gate(model, env)
    env = replace_env(model, env, ShapeValueEnv(model.coverage_settings, model.exploration_settings))
    model.__class__ = ShapeValuePPO; model.preparation_phase = 'shape'
    return env


def canonical(model, env):
    env = transfer_curriculum(model, env, 0)
    env = replace_env(model, env, ValueEnv(model.coverage_settings, model.exploration_settings, 0, SETTINGS))
    model.__class__ = ValuePPO
    # Head, RMSprop and train-return statistics are deliberately NOT rewrapped.
    return env


def save(model, env, path):
    from .vertical_motion import Motion
    from .vertical_hierarchy import Task
    if model.num_timesteps == 0 and env.done and isinstance(env.motion, Motion):
        placeholder = asdict(env.motion); placeholder.pop('stage'); env.motion = Task(**placeholder)
    vector = model.get_env()
    model.vector_reset_queue = dict(seeds=copy.deepcopy(vector._seeds), options=copy.deepcopy(vector._options))
    save_calm(model, env, path)
    p = Path(str(path)+'.metadata.json'); meta = json.loads(p.read_text())
    head = model.policy.value_net
    meta.update(preparation=preparation_contract(model.preparation_phase),
                quality=quality_contract(model.reward_quality),
                value_statistics=dict(mean=float(head.mean), std=float(head.scale), count=int(head.count)),
                exploration=exploration_contract(model) if model.preparation_phase == 'shape' else None)
    p.write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')


def load(path, *, resume=False):
    path = Path(path); meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    phase = meta['preparation']['phase']
    if phase == 'warm':
        env = WarmValueEnv(hold_steps=(50,150)); cls = WarmValuePPO
    elif phase == 'shape':
        cfg = meta['exploration']
        env = ShapeValueEnv(CoverageSettings(**cfg['coverage']['settings']), ExplorationSettings(**cfg['settings']))
        cls = ShapeValuePPO
    else:
        raise ValueError('Unknown preparation phase')
    expected = contract(env, meta['contract']['predictor_identity'])
    if (meta['preparation'] != preparation_contract(phase) or meta['contract'] != expected or
            hashlib.sha256(path.read_bytes()).hexdigest() != meta['checkpoint_sha256']):
        raise ValueError('Normalized preparation checkpoint contract mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model = cls.load(path, env=env, device='cpu', force_reset=False)
    head = model.policy.value_net
    if (model.calm_contract != expected or model.preparation_phase != phase or model.value_settings != SETTINGS or
            model.num_timesteps != meta['trained_steps'] or quality_contract(model.reward_quality) != meta['quality'] or
            parameter_hash(model.policy) != meta['policy_weights_sha256'] or
            parameter_hash(model.discriminator) != meta['discriminator_weights_sha256'] or
            dict(mean=float(head.mean), std=float(head.scale), count=int(head.count)) != meta['value_statistics'] or
            (phase == 'shape' and exploration_contract(model) != meta['exploration'])):
        raise ValueError('Normalized preparation runtime identity mismatch')
    saved = model.runtime_checkpoint; env.restore(saved['environment']); model.bind(env)
    vector = model.get_env(); vector._seeds = copy.deepcopy(model.vector_reset_queue['seeds'])
    vector._options = copy.deepcopy(model.vector_reset_queue['options'])
    vector.envs[0].needs_reset = env.done; vector.envs[0].rewards = saved['monitor_rewards']
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta
