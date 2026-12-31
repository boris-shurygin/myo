"""Causal error-dependent Beta temperature for the compact upper PPO.

Only exploration changes: means, learned parameters and native physics stay
intact. The same conditional density supplies rollout/PPO/entropy/exact KL.
"""
import hashlib
from pathlib import Path

import numpy as np
import torch

from .compact_exploration import FocusedCompactPolicy
from .vertical_calm_exploration import ConcentratedBeta


def source_identity():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class StateFocusedCompactPolicy(FocusedCompactPolicy):
    def __init__(self, *args, near_error_m=.002, far_error_m=.004,
                 far_concentration=1., state_exploration_source_sha256=None, **kwargs):
        if (not np.isfinite([near_error_m, far_error_m, far_concentration]).all()
                or not 0 < near_error_m < far_error_m or far_concentration < 1):
            raise ValueError('Finite ordered error thresholds and concentration>=1 required')
        if state_exploration_source_sha256 != source_identity():
            raise ValueError('Conditional exploration source identity mismatch')
        self.near_error_m, self.far_error_m = float(near_error_m), float(far_error_m)
        self.far_concentration = float(far_concentration)
        super().__init__(*args, **kwargs)
        if not self.share_features_extractor or self.far_concentration > self.concentration_multiplier:
            raise ValueError('Compact shared feature adapter and far<=near concentration required')

    def concentration(self, obs):
        # CompactEnv's stored observation order/scales. No outcome or future ref.
        error = (obs[:, 0]*.1-obs[:, 12]*.05).abs().unsqueeze(-1)
        near = ((self.far_error_m-error)/(self.far_error_m-self.near_error_m)).clamp(0., 1.)
        return self.far_concentration+(self.concentration_multiplier-self.far_concentration)*near

    def _conditional_distribution(self, latent, obs):
        return ConcentratedBeta(self.action_space.shape[0], self.concentration(obs)).proba_distribution(
            self.action_net(latent))

    def forward(self, obs, deterministic=False):
        pi, vf = self.mlp_extractor(self.extract_features(obs))
        d = self._conditional_distribution(pi, obs)
        actions = d.get_actions(deterministic=deterministic)
        return actions.reshape((-1, *self.action_space.shape)), self.value_net(vf), d.log_prob(actions)

    def get_distribution(self, obs):
        features = self.extract_features(obs)
        return self._conditional_distribution(self.mlp_extractor.forward_actor(features), obs)

    def evaluate_actions(self, obs, actions):
        pi, vf = self.mlp_extractor(self.extract_features(obs))
        d = self._conditional_distribution(pi, obs)
        return self.value_net(vf), d.log_prob(actions), d.entropy()


def configure_state_exploration(model, *, near_error_m=.002, far_error_m=.004,
                                far_concentration=1.):
    """Between rollouts: retain means/weights/optimizer/native state and RNG."""
    settings = dict(near_error_m=near_error_m, far_error_m=far_error_m,
                    far_concentration=far_concentration,
                    state_exploration_source_sha256=source_identity())
    # Constructor validation without replacing any parameter/optimizer objects.
    if (not np.isfinite([near_error_m, far_error_m, far_concentration]).all()
            or not 0 < near_error_m < far_error_m
            or not 1 <= far_concentration <= model.policy.concentration_multiplier
            or not model.policy.share_features_extractor):
        raise ValueError('Compatible compact policy and ordered temperature thresholds required')
    model.policy_class = StateFocusedCompactPolicy
    model.policy_kwargs = {**model.policy_kwargs, **settings}
    model.policy.__class__ = StateFocusedCompactPolicy
    for key, value in settings.items():
        if key != 'state_exploration_source_sha256':
            setattr(model.policy, key, float(value))
    model.progress.setdefault('state_exploration_changes', []).append(dict(
        steps=model.num_timesteps, near_concentration=model.policy.concentration_multiplier,
        observation='q=state[0]*0.1, goal=state[12]*0.05; current values only', **settings))
