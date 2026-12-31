"""Stable Beta likelihood/prior for very concentrated motor exploration."""
import copy
import hashlib
import json
from pathlib import Path

import torch

from .vertical_adaptation_study import StudyPolicy, StudyPPO, attach, sources as study_sources
from .vertical_calm_compact import CompactPPO
from .vertical_calm_exploration import ConcentratedBeta
from .vertical_motion_ppo import parameter_hash


class PreciseBeta(ConcentratedBeta):
    def proba_distribution(self, parameters):
        return super().proba_distribution(parameters.double())

    def sample(self):
        # Log likelihood is evaluated at exactly the represented command that
        # PPO stores and the plant receives, including the float32 rounding.
        return self.distribution.sample().float()

    def mode(self):
        return self.distribution.mean.float()


class PrecisePolicy(StudyPolicy):
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_dist = PreciseBeta(2, self.concentration)


def sources():
    return {**study_sources(), Path(__file__).name: hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def adopt_precision(model):
    policy = PrecisePolicy(model.observation_space, model.action_space,
                           model.lr_schedule, **model.policy_kwargs)
    policy.load_state_dict(model.policy.state_dict())
    policy.optimizer.load_state_dict(copy.deepcopy(model.policy.optimizer.state_dict()))
    model.policy = policy
    model.policy_class = PrecisePolicy
    model.anchor_policy.action_dist = PreciseBeta(2, model.anchor_policy.action_dist.multiplier)
    model.task_contract.update(schema='myo.vertical_adaptation_precise.v1', sources=sources(),
                               likelihood_dtype='float64; represented actions float32')


def load_precise_pair(directory):
    directory = Path(directory)
    meta = json.loads((directory/'metadata.json').read_text())
    if meta['contract']['schema'] != 'myo.vertical_adaptation_precise.v1' or meta['contract']['sources'] != sources():
        raise ValueError('Precise adaptation source/contract mismatch')
    for name, digest in meta['files'].items():
        if hashlib.sha256((directory/name).read_bytes()).hexdigest() != digest:
            raise ValueError('Precise adaptation checkpoint identity mismatch')
    upper = CompactPPO.load(directory/'upper.zip', device='cpu')
    lower = StudyPPO.load(directory/'lower.zip', device='cpu')
    env = attach(upper, lower)
    if (env.physical.contract() != meta['contract']['physical']
            or env.executor.bundle['chart'] != meta['contract']['chart']
            or parameter_hash(upper.policy) != meta['upper_policy_sha256']
            or parameter_hash(lower.policy) != meta['lower_policy_sha256']):
        raise ValueError('Precise adaptation runtime mismatch')
    return upper, lower, env
