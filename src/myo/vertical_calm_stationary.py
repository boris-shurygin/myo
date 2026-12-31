"""Opt-in stationary E/D objective diagnostic; unchanged native plant and reward."""
from dataclasses import dataclass, asdict
import copy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from .vertical_calm import contract
from .vertical_calm_coverage import CoverageSettings
from .vertical_calm_exploration import ExplorationSettings, exploration_contract
from .vertical_calm_gate import (CalibratedGateEnv, CalibratedGatePPO, gate_contract,
                                  calibrated_metrics, save_gate)
from .vertical_motion_ppo import MotionPPO, parameter_hash


@dataclass(frozen=True)
class StationarySettings:
    freeze_encoder_discriminator: bool = False


class StationaryEnv(CalibratedGateEnv):
    def __init__(self, coverage, exploration, stationary=StationarySettings()):
        super().__init__(coverage, exploration)
        self.stationary = stationary

    def contract(self):
        return {**super().contract(), 'schema': 'myo.vertical_calm_stationary.v1',
                'stationary': stationary_contract(self.stationary)}


def stationary_contract(settings):
    return dict(settings=asdict(settings),
                frozen_path='E and D fixed; MotionPPO actor/critic update; no encoder regularizer',
                joint_path='unchanged CalibratedGatePPO updates',
                reward='unchanged min(20,2*softplus(raw D logit)); failure -10',
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


class StationaryPPO(CalibratedGatePPO):
    def _setup_model(self):
        super()._setup_model()
        self.policy.mlp_extractor.encoder.requires_grad_(
            not self.stationary_settings.freeze_encoder_discriminator)

    def train(self):
        if not self.stationary_settings.freeze_encoder_discriminator:
            return super().train()
        encoder = parameter_hash(self.policy.mlp_extractor.encoder)
        discriminator = parameter_hash(self.discriminator)
        MotionPPO.train(self)
        assert parameter_hash(self.policy.mlp_extractor.encoder) == encoder
        assert parameter_hash(self.discriminator) == discriminator
        # No generated data fitting; clear the collection queue just as joint D does.
        count = len(self.pending_history)
        self.pending_history = []; self.pending_reference = []
        metrics = calibrated_metrics(self)
        self.last_quality = dict(passed=metrics['passed'], updates=0, after=metrics,
                                 generated_samples=count, stop_reason='frozen_objective')
        self.last_audit.update(encoder_code_drift_mean=0., discriminator=self.last_quality)


def transfer_stationary(model, old, settings):
    before = parameter_hash(model.policy), parameter_hash(model.discriminator)
    saved = old.snapshot()
    vector = model.get_env()
    monitor = copy.deepcopy(vector.envs[0].rewards)
    seeds, options = copy.deepcopy(vector._seeds), copy.deepcopy(vector._options)
    env = StationaryEnv(model.coverage_settings, model.exploration_settings, settings)
    env.restore(saved)
    model.__class__ = StationaryPPO
    model.stationary_settings = settings
    model.policy.mlp_extractor.encoder.requires_grad_(not settings.freeze_encoder_discriminator)
    model.set_env(env, force_reset=False); model.bind(env)
    vector = model.get_env()
    vector._seeds = seeds; vector._options = options
    vector.envs[0].needs_reset = env.done; vector.envs[0].rewards = monitor
    np.testing.assert_array_equal(old.observation(), env.observation())
    assert before == (parameter_hash(model.policy), parameter_hash(model.discriminator))
    old.close()
    return env


def save_stationary(model, env, path):
    save_gate(model, env, path)
    meta_path = Path(str(path)+'.metadata.json')
    meta = json.loads(meta_path.read_text())
    meta['stationary_training'] = stationary_contract(model.stationary_settings)
    meta_path.write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')


def load_stationary(path, *, resume=False):
    path = Path(path)
    meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    cfg = meta['exploration_training']
    settings = StationarySettings(**meta['stationary_training']['settings'])
    env = StationaryEnv(CoverageSettings(**cfg['coverage']['settings']),
                        ExplorationSettings(**cfg['settings']), settings)
    expected = contract(env, meta['contract']['predictor_identity'])
    if (expected != meta['contract'] or meta['stationary_training'] != stationary_contract(settings)
            or meta['gate_training'] != gate_contract()
            or hashlib.sha256(path.read_bytes()).hexdigest() != meta['checkpoint_sha256']):
        raise ValueError('Stationary-objective checkpoint contract mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model = StationaryPPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.calm_contract != expected or exploration_contract(model) != cfg
            or model.stationary_settings != settings or model.num_timesteps != meta['trained_steps']
            or parameter_hash(model.policy) != meta['policy_weights_sha256']
            or parameter_hash(model.discriminator) != meta['discriminator_weights_sha256']):
        raise ValueError('Stationary-objective runtime identity mismatch')
    saved = model.runtime_checkpoint
    env.restore(saved['environment']); model.bind(env)
    vector = model.get_env()
    vector._seeds = copy.deepcopy(model.vector_reset_queue['seeds'])
    vector._options = copy.deepcopy(model.vector_reset_queue['options'])
    vector.envs[0].needs_reset = env.done; vector.envs[0].rewards = saved['monitor_rewards']
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta
