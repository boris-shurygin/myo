"""Stationary discriminator reward ablation; no changes to native CALM physics."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .train_vertical_calm import load_training_calm, save_training_calm
from .train_vertical_ppo import write_json
from .vertical_calm import SCALES
from .vertical_calm_quality import QualityCalmPPO, enable_quality, quality_contract
from .vertical_motion_ppo import MotionPPO, parameter_hash


@dataclass(frozen=True)
class RewardMapping:
    temperature: float = 20.
    ceiling: float = 20.

    def __post_init__(self):
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError('Reward temperature must be finite and positive')
        if self.ceiling != 20.:
            raise ValueError('This ablation preserves the historical reward ceiling')

    def __call__(self, logit):
        # T=1 reproduces the old map exactly. T>1 preserves contrast among
        # negative logits without unbounded negative per-step living costs.
        return (2 * F.softplus(logit / self.temperature)).clamp(max=self.ceiling)


class FrozenRewardCalmPPO(QualityCalmPPO):
    @torch.no_grad()
    def style_reward(self, history, reference):
        h = torch.as_tensor(np.asarray(history)[None], dtype=torch.float32, device=self.device)
        r = torch.as_tensor(np.asarray(reference)[None], dtype=torch.float32, device=self.device)
        z = self.policy.mlp_extractor.encoder(r)
        return float(self.reward_mapping(self.discriminator(h, z)).item())

    def guarded_step(self, loss, observations, old):
        # E is frozen: omit its now-constant regularizer in BOTH ablation arms.
        return MotionPPO.guarded_step(self, loss, observations, old)

    def train(self):
        before = frozen_hashes(self)
        MotionPPO.train(self)
        if frozen_hashes(self) != before:
            raise RuntimeError('Stationary reward networks changed during PPO')
        self.pending_history = []; self.pending_reference = []


def frozen_hashes(model):
    extractor = model.policy.mlp_extractor
    return {'encoder': parameter_hash(extractor.encoder),
            'discriminator': parameter_hash(model.discriminator),
            'physical_predictor': parameter_hash(extractor.predictor)}


def enable_reward_mapping(model, mapping):
    enable_quality(model)
    model.__class__ = FrozenRewardCalmPPO
    model.reward_mapping = mapping
    model.encoder_frozen = True
    model.policy.mlp_extractor.encoder.requires_grad_(False)
    model.discriminator.requires_grad_(False)
    model.bind(model.get_env().envs[0].unwrapped)
    return model


def reward_contract(model):
    return {'schema': 'myo.calm_stationary_reward.v1',
            'mapping': asdict(model.reward_mapping),
            'formula': 'min(20, 2*softplus(logit/temperature))',
            'failure_penalty': -10., 'frozen': frozen_hashes(model),
            'training': 'actor/critic PPO only; E,D fixed; no encoder regularizer',
            'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def save_reward(model, env, path):
    save_training_calm(model, env, path)
    meta_path = Path(str(path)+'.metadata.json')
    meta = json.loads(meta_path.read_text())
    meta['reward_quality_contract'] = quality_contract(model.reward_quality)
    meta['stationary_reward_contract'] = reward_contract(model)
    write_json(meta_path, meta)


def load_reward(path, *, resume=False):
    model, env, meta = load_training_calm(path, resume=resume,
                                        allow_quality_resume=True, allow_reward_mapping=True)
    stored = meta.get('stationary_reward_contract')
    if stored is None:
        raise ValueError('Not a stationary reward checkpoint')
    mapping = model.reward_mapping
    if isinstance(mapping, dict):
        mapping = RewardMapping(**mapping)
    enable_reward_mapping(model, mapping)
    if (stored != reward_contract(model) or
            meta.get('reward_quality_contract') != quality_contract(model.reward_quality)):
        raise ValueError('Stationary reward contract changed')
    return model, env, meta


@torch.no_grad()
def signal_metrics(model, histories, references):
    """Posthoc nearest-window diagnostics; never used as a tracking reward."""
    h = torch.as_tensor(np.asarray(histories), dtype=torch.float32)
    r = torch.as_tensor(np.asarray(references), dtype=torch.float32)
    scores, distances = [], []
    q = model.reward_quality
    scale = torch.tensor(SCALES / np.array([q.position_tolerance_m, q.velocity_tolerance_m_s]),
                         dtype=torch.float32)
    for start in range(0, len(h), 256):
        hh, rr = h[start:start+256], r[start:start+256]
        native = F.interpolate(rr.reshape(-1, 21, 2).transpose(1, 2),
                               size=101, mode='linear', align_corners=True)
        windows = native.unfold(-1, 10, 1).permute(0, 2, 3, 1)
        error = ((windows-hh.reshape(-1, 1, 10, 2))*scale).square().mean((-1, -2))
        distances.append(error.min(-1).values.sqrt())
        scores.append(model.discriminator(hh, model.policy.mlp_extractor.encoder(rr)))
    score = torch.cat(scores); distance = torch.cat(distances)
    reward = model.reward_mapping(score)
    bins = []
    for lower, upper in ((0., .5), (.5, 1.), (1., 2.), (2., 4.), (4., 8.), (8., float('inf'))):
        selected = (distance >= lower) & (distance < upper)
        bins.append({'lower': lower, 'upper': upper if np.isfinite(upper) else None,
                     'samples': int(selected.sum()),
                     'reward_mean': float(reward[selected].mean()) if selected.any() else None,
                     'logit_mean': float(score[selected].mean()) if selected.any() else None})
    return {'samples': len(h), 'mean_distance': float(distance.mean()),
            'within_tolerance_fraction': float((distance <= 1).float().mean()),
            'reward_quantiles': torch.quantile(reward, torch.tensor([0., .25, .5, .75, 1.])).tolist(),
            'logit_quantiles': torch.quantile(score, torch.tensor([0., .25, .5, .75, 1.])).tolist(),
            'reward_by_distance': bins}
