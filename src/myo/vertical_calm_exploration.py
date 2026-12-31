"""Reference-start initialization and mean-preserving Beta exploration ablations.

Opt-in experiment: all arms use the same initial reference sampler. No changes
to native transitions, adversarial reward, encoder learning or D fitting.
"""
from dataclasses import asdict, dataclass
import copy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from .policy_beta import BetaExcitationDistribution
from .vertical_calm import SCALES, contract
from .vertical_calm_coverage import (CoverageCalmEnv, CoverageCalmPPO, CoverageSettings,
                                     coverage_contract, save_coverage)
from .vertical_motion_ppo import parameter_hash


@dataclass(frozen=True)
class ExplorationSettings:
    aligned_reset: bool = False
    concentration_multiplier: float = 1.

    def __post_init__(self):
        if not np.isfinite(self.concentration_multiplier) or self.concentration_multiplier < 1.:
            raise ValueError('Concentration multiplier must be finite and at least one')


class ConcentratedBeta(BetaExcitationDistribution):
    def __init__(self, action_dim, multiplier):
        super().__init__(action_dim)
        self.multiplier = multiplier

    def proba_distribution(self, parameters):
        super().proba_distribution(parameters)
        self.distribution = torch.distributions.Beta(
            self.distribution.concentration1*self.multiplier,
            self.distribution.concentration0*self.multiplier)
        return self


class ExplorationCalmEnv(CoverageCalmEnv):
    def __init__(self, settings=CoverageSettings(), exploration=ExplorationSettings()):
        super().__init__(settings)
        self.exploration = exploration
        self._initializing = False

    def reset(self, *, seed=None, options=None):
        self._initializing = True
        try:
            return super().reset(seed=seed, options=options)
        finally:
            self._initializing = False

    def _condition(self):
        if self.tracking or not self._initializing:
            return super()._condition()
        # The same sampler in both arms isolates the physical reset change.
        # At t=0 every training motion is at rest. A moving reference snapshot
        # cannot be initialized by writing q/v and ignoring the elastic state.
        weights = self.bank['weights'].reshape(-1, 21).sum(-1)
        i = int(self.np_random.choice(len(weights), p=weights))
        self.motion = self.bank['tasks'][i]
        self.condition = self.bank['clips'][i*21].copy()
        q, v = self.condition[:2]*SCALES
        if abs(v) > 1e-8:
            raise RuntimeError('Native equilibrium reset requires a resting reference start')
        if self.exploration.aligned_reset:
            self.physical.reset(float(q))
            self.previous = self.physical.excitation.copy()
            self.history[:] = np.array([self.physical.position, self.physical.velocity])/SCALES
        self.next_switch = int(self.np_random.integers(50, 151))

    def contract(self):
        return {**super().contract(), 'schema': 'myo.vertical_calm_exploration.v1',
                'exploration': asdict(self.exploration),
                'initial_reference': 'weighted train task at t=0 in both arms; subsequent clips unchanged',
                'reset': ('native balanced equilibrium at first reference q, zero velocity; '
                          'muscle, activation, FIFO and history initialized together'
                          if self.exploration.aligned_reset else
                          'native balanced equilibrium at old independent catalog position'),
                'exploration_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


class ExplorationCalmPPO(CoverageCalmPPO):
    def _setup_model(self):
        super()._setup_model()
        self.install_exploration()

    def install_exploration(self):
        self.policy.action_dist = ConcentratedBeta(
            self.action_space.shape[0], self.exploration_settings.concentration_multiplier)


def exploration_contract(model):
    return dict(schema='myo.calm_exploration_training.v1', settings=asdict(model.exploration_settings),
                coverage=coverage_contract(model),
                action_mapping='Beta(k*(softplus(raw_alpha)+.05), k*(softplus(raw_beta)+.05)); '
                               'same mean; sampled action itself used in log_prob, entropy and exact KL',
                beta_source_sha256=hashlib.sha256(Path(__file__).with_name('policy_beta.py').read_bytes()).hexdigest(),
                vector_reset_queue='pending VecEnv seeds and options saved/restored explicitly',
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def transfer_exploration(model, old, settings):
    """Start a fresh episode in every arm; keep weights, optimizers and D replay."""
    saved = old.snapshot()
    env = ExplorationCalmEnv(model.coverage_settings, settings)
    env.restore(saved)
    env.done = True
    model.__class__ = ExplorationCalmPPO
    model.exploration_settings = settings
    model.install_exploration()
    model.set_env(env, force_reset=True)
    model.bind(env)
    old.close()
    return env


def save_exploration(model, env, path):
    vector = model.get_env()
    model.vector_reset_queue = dict(seeds=copy.deepcopy(vector._seeds), options=copy.deepcopy(vector._options))
    save_coverage(model, env, path)
    meta_path = Path(str(path)+'.metadata.json')
    meta = json.loads(meta_path.read_text())
    meta['exploration_training'] = exploration_contract(model)
    meta_path.write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')


def load_exploration(path, *, resume=False):
    path = Path(path)
    meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    config = meta['exploration_training']
    env = ExplorationCalmEnv(CoverageSettings(**config['coverage']['settings']),
                             ExplorationSettings(**config['settings']))
    expected = contract(env, meta['contract']['predictor_identity'])
    if expected != meta['contract'] or hashlib.sha256(path.read_bytes()).hexdigest() != meta['checkpoint_sha256']:
        raise ValueError('Exploration checkpoint contract/identity mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model = ExplorationCalmPPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.calm_contract != expected or exploration_contract(model) != config or
        model.num_timesteps != meta['trained_steps'] or
        parameter_hash(model.policy) != meta['policy_weights_sha256'] or
        parameter_hash(model.discriminator) != meta['discriminator_weights_sha256']):
        raise ValueError('Exploration runtime identity mismatch')
    saved = model.runtime_checkpoint
    env.restore(saved['environment']); model.bind(env)
    # SB3 _setup_model() queues model.seed for the next reset. That queue is
    # separate from both global RNG and the restored native environment RNG.
    vector = model.get_env()
    vector._seeds = copy.deepcopy(model.vector_reset_queue['seeds'])
    vector._options = copy.deepcopy(model.vector_reset_queue['options'])
    wrapper = model.get_env().envs[0]
    wrapper.needs_reset = env.done; wrapper.rewards = saved['monitor_rewards']
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta
