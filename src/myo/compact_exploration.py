"""Opt-in, mean-preserving exploration for the compact task-level PPO."""
import hashlib
from pathlib import Path

import numpy as np

from .vertical_calm_compact import CompactHighPolicy
from .vertical_calm_exploration import ConcentratedBeta


def source_identity():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class FocusedCompactPolicy(CompactHighPolicy):
    def __init__(self, *args, concentration_multiplier=1.,
                 concentration_source_sha256=None, **kwargs):
        if not np.isfinite(concentration_multiplier) or concentration_multiplier < 1.:
            raise ValueError('Finite concentration >=1 required')
        if concentration_source_sha256 != source_identity():
            raise ValueError('Compact exploration source identity mismatch')
        self.concentration_multiplier = float(concentration_multiplier)
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_dist = ConcentratedBeta(self.action_space.shape[0], self.concentration_multiplier)


def configure_exploration(model, multiplier):
    """Between full rollouts only: preserve weights, means, optimizer and state.

    SB3 serializes the policy class and these constructor arguments. Rebuilding
    the distribution on load therefore affects sampling, log_prob, entropy and
    exact KL together. No sampled command is subsequently altered.
    """
    if not np.isfinite(multiplier) or multiplier < 1.:
        raise ValueError('Finite concentration >=1 required')
    model.policy_class = FocusedCompactPolicy
    model.policy_kwargs = {**model.policy_kwargs,
        'concentration_multiplier': float(multiplier),
        'concentration_source_sha256': source_identity()}
    model.policy.__class__ = FocusedCompactPolicy
    model.policy.concentration_multiplier = float(multiplier)
    model.policy.action_dist = ConcentratedBeta(model.action_space.shape[0], multiplier)
