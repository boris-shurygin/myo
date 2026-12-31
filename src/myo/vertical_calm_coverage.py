"""Joint adversarial PPO with explicit reference coverage and train-only D units.

Historical CALM modules/checkpoints are unchanged. This schema has its own
environment, discriminator, adaptive fitting, and strict resume loader.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .vertical_calm import (CalmPPO, Discriminator, CLIP_TIMES, HISTORY_TIMES,
                            SCALES, catalog, features, contract, save_calm)
from .vertical_calm_timing import TimedCalmEnv
from .vertical_calm_quality import (RewardQuality, RewardQualityFailure, incompatible_pairs,
                                    quality_bank, reward_metrics, quality_score)
from .vertical_hierarchy import Task
from .vertical_motion import Motion
from .vertical_motion_ppo import MotionPPO, parameter_hash


@dataclass(frozen=True)
class CoverageSettings:
    expanded: bool = True
    normalize_discriminator: bool = True
    r1: float = 5.
    minimum_d_updates: int = 32
    maximum_d_updates: int = 4096
    check_updates: int = 32
    bootstrap_updates: int = 512


def training_tasks(expanded):
    if not expanded:
        return catalog('train', 0)
    tasks = [Task(f'coverage_hold_{q}', 'hold', q*.001, q*.001) for q in range(-16, 17)]
    endpoints = np.array([-16., -8., 0., 8., 16.])*.001
    for duration in (1.6, 2., 2.4):
        for a in endpoints:
            for b in endpoints:
                if a != b:
                    tasks.append(Task(f'coverage_reach_{a}_{b}_{duration}', 'reach', float(a), float(b), duration))
    for family in ('sine', 'oscillate', 'fast_up', 'slow_up'):
        for width in (.008, .012, .016):
            for center in (-.004, 0., .004):
                if abs(center)+width > .016+1e-9:
                    continue
                for duration in (3.6, 4.8, 6.):
                    tasks.append(Task(f'coverage_{family}_{center}_{width}_{duration}', family,
                                      center-width, center+width, duration, repeat=True))
    return tuple(tasks)


def validation_tasks():
    result = [Task(f'new_hold_{q}', 'hold', q*.001, q*.001)
              for q in (-15.5, -12.5, -6.5, 2.5, 11.5, 14.5)]
    for a, b in ((0., .0135), (0., -.0135), (.0135, 0.), (-.0135, 0.),
                 (-.0135, .0135), (.0135, -.0135)):
        result.append(Task(f'new_reach_{a}_{b}', 'reach', a, b, 2.2))
    for family in ('sine', 'oscillate', 'fast_up', 'slow_up'):
        result.append(Task(f'new_{family}', family, -.0135, .0135, 5.2, repeat=True))
    return tuple(result)


@lru_cache(maxsize=2)
def reference_cache(expanded):
    tasks = training_tasks(expanded)
    native_times = np.arange(302)*.02
    samples = np.array([[t.reference(float(s)) for s in native_times] for t in tasks], dtype=np.float32)/SCALES
    starts = np.arange(21)*10
    refs = samples[:, starts[:, None]+np.arange(21)[None, :]*5].reshape(-1, 42).astype(np.float32)
    overlap = samples[:, starts[:, None]+np.arange(21)[None, :]*5+1].reshape(-1, 42).astype(np.float32)
    index = starts[:, None, None]+np.arange(91)[None, :, None]+np.arange(10)[None, None, :]
    histories = samples[:, index].reshape(len(refs), 91, 20).astype(np.float32)
    # Preserve the old 3/13 holds, 6/13 reaches and 1/13 per cycle family.
    original = catalog('train', 0)
    families = [t.family for t in tasks]
    family_mass = {f: sum(t.family == f for t in original)/len(original) for f in set(families)}
    weights = np.array([family_mass[f]/families.count(f)/21 for f in families for _ in starts], dtype=np.float64)
    weights /= weights.sum()
    mean = np.einsum('i,ijk->k', weights, histories)/91
    variance = np.einsum('i,ijk->k', weights, (histories-mean)**2)/91
    std = np.maximum(np.sqrt(variance), .05)
    digest = hashlib.sha256(refs.tobytes()+overlap.tobytes()+histories.tobytes()+weights.tobytes()).hexdigest()
    return dict(tasks=tasks, clips=refs, overlap=overlap, histories=histories, weights=weights,
                mean=mean.astype(np.float32), std=std.astype(np.float32), sha256=digest,
                families=family_mass)


class CoverageCalmEnv(TimedCalmEnv):
    def __init__(self, settings=CoverageSettings()):
        super().__init__(0, 'train', (50, 150))
        self.coverage_settings = settings
        self.bank = reference_cache(settings.expanded)

    def _condition(self):
        if self.tracking:
            return super()._condition()
        i = int(self.np_random.choice(len(self.bank['clips']), p=self.bank['weights']))
        self.condition = self.bank['clips'][i].copy()
        self.next_switch = round(self.physical.time/.02)+int(self.np_random.integers(50, 151))

    def contract(self):
        return {**super().contract(), 'schema': 'myo.vertical_calm_coverage.v1',
                'coverage': asdict(self.coverage_settings), 'training_bank_sha256': self.bank['sha256'],
                'coverage_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'reset': 'unchanged native catalog initial positions, equilibrated muscle/FIFO state'}


class NormalizedDiscriminator(Discriminator):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer('input_mean', torch.as_tensor(mean, dtype=torch.float32).clone())
        self.register_buffer('input_std', torch.as_tensor(std, dtype=torch.float32).clone())

    def normalized(self, history):
        return (history-self.input_mean)/self.input_std

    def forward_normalized(self, history, z):
        return super().forward(history, z)

    def forward(self, history, z):
        return self.forward_normalized(self.normalized(history), z)


class CoverageCalmPPO(CalmPPO):
    def _setup_model(self):
        super()._setup_model()
        self.discriminator = NormalizedDiscriminator(self.disc_mean, self.disc_std).to(self.device)
        self.disc_optimizer = torch.optim.Adam(self.discriminator.parameters(), lr=3e-4)
        self._reference_cache = reference_cache(self.coverage_settings.expanded)
        self._development_panel = quality_bank(0, 'validation', self.reward_quality)

    def _excluded_save_params(self):
        return super()._excluded_save_params()+['_reference_cache', '_development_panel']

    def encoder_regularization(self):
        index = torch.multinomial(torch.tensor(self._reference_cache['weights']), 64, replacement=True)
        x = torch.tensor(self.train_clips[index.numpy()])
        near = torch.tensor(self.overlap_clips[index.numpy()])
        z = self.policy.mlp_extractor.encoder(x)
        align = (z-self.policy.mlp_extractor.encoder(near)).square().sum(-1).mean()
        uniform = torch.logsumexp(-2*torch.pdist(z).square(), dim=0)-np.log(64*63/2)
        return align+.5*uniform

    def fit_discriminator(self, *, minimum_updates=None):
        settings = self.coverage_settings
        minimum = settings.minimum_d_updates if minimum_updates is None else minimum_updates
        before_policy = parameter_hash(self.policy)
        start = time.monotonic()
        current_h = np.asarray(self.pending_history, dtype=np.float32).reshape(-1, 20)
        current_r = np.asarray(self.pending_reference, dtype=np.float32).reshape(-1, 42)
        all_h = np.concatenate((self.replay_history, current_h))
        all_r = np.concatenate((self.replay_reference, current_r))
        h = torch.tensor(all_h)
        with torch.no_grad():
            fake_z = self.policy.mlp_extractor.encoder(torch.tensor(all_r)) if len(all_r) else None
        before = reward_metrics(self, self._development_panel, self.reward_quality)
        best = copy.deepcopy(self.discriminator.state_dict()), copy.deepcopy(self.disc_optimizer.state_dict())
        key = (quality_score(before, self.reward_quality), -before['classification_loss'])
        best_update = 0; trace = []; metrics = before; passed = False
        bank = self._reference_cache
        weights = torch.tensor(bank['weights'])
        for update in range(1, settings.maximum_d_updates+1):
            indices = torch.multinomial(weights, 128, replacement=True).numpy()
            offsets = torch.randint(91, (128,)).numpy()
            real = torch.tensor(bank['histories'][indices, offsets])
            clips = torch.tensor(bank['clips'][indices])
            with torch.no_grad():
                z = self.policy.mlp_extractor.encoder(clips)
                wrong = clips.roll(int(torch.randint(1, 128, ()).item()), 0)
                mask = incompatible_pairs(real, wrong, self.reward_quality)
                wrong_z = self.policy.mlp_extractor.encoder(wrong)
            normalized = self.discriminator.normalized(real).detach().requires_grad_(True)
            positive = self.discriminator.forward_normalized(normalized, z)
            conditional = None
            if mask.any():
                negative_code = self.discriminator(real[mask], wrong_z[mask])
                conditional = .5*(F.softplus(-positive[mask]).mean()+F.softplus(negative_code).mean())
            if len(h):
                index = torch.randint(len(h), (128,))
                if len(current_h):
                    index[:64] = torch.randint(len(self.replay_history), len(h), (64,))
                generated = self.discriminator(h[index], fake_z[index])
                classification = .5*(F.softplus(-positive).mean()+F.softplus(generated).mean())
                if conditional is not None:
                    classification = (2*classification+conditional)/3
            elif conditional is not None:
                generated = None; classification = conditional
            else:
                continue
            gradient = torch.autograd.grad(positive.sum(), normalized, create_graph=True)[0]
            penalty = gradient.square().sum(-1).mean()
            l2 = sum(p.square().sum() for p in self.discriminator.parameters() if p.ndim > 1)
            loss = classification+settings.r1*penalty+.01*self.discriminator.logit.weight.square().sum()+1e-4*l2
            self.disc_optimizer.zero_grad(set_to_none=True)
            loss.backward(); nn.utils.clip_grad_norm_(self.discriminator.parameters(), 5.)
            self.disc_optimizer.step()
            if update % settings.check_updates == 0 or update == settings.maximum_d_updates:
                metrics = reward_metrics(self, self._development_panel, self.reward_quality)
                trace.append(dict(updates=update, real=metrics['real_accuracy'], wrong=metrics['wrong_accuracy'],
                                  ranking=metrics['ranking_accuracy'], margin=metrics['reward_margin_median']))
                if update % 256 == 0:
                    print(f"D updates={update} real={metrics['real_accuracy']:.3f} "
                          f"wrong={metrics['wrong_accuracy']:.3f} rank={metrics['ranking_accuracy']:.3f}", flush=True)
                candidate = (quality_score(metrics, self.reward_quality), -metrics['classification_loss'])
                if candidate > key:
                    key = candidate; best_update = update
                    best = copy.deepcopy(self.discriminator.state_dict()), copy.deepcopy(self.disc_optimizer.state_dict())
                if metrics['passed'] and update >= minimum:
                    passed = True
                    break
        if not passed:
            self.discriminator.load_state_dict(best[0]); self.disc_optimizer.load_state_dict(best[1])
            metrics = reward_metrics(self, self._development_panel, self.reward_quality)
        self.replay_history = all_h[-8192:].copy(); self.replay_reference = all_r[-8192:].copy()
        self.pending_history = []; self.pending_reference = []
        if parameter_hash(self.policy) != before_policy:
            raise RuntimeError('Discriminator changed policy/encoder')
        return dict(passed=passed, stop_reason='quality_reached' if passed else 'maximum_updates',
                    updates=update, selected_updates=update if passed else best_update,
                    before=before, after=metrics, trace=trace, generated_samples=len(all_h),
                    elapsed_s=time.monotonic()-start)

    def train(self):
        before = reward_metrics(self, self._development_panel, self.reward_quality)
        indices = np.linspace(0, len(self.train_clips)-1, 128, dtype=int)
        clips = torch.tensor(self.train_clips[indices])
        with torch.no_grad():
            z_before = self.policy.mlp_extractor.encoder(clips).clone()
        MotionPPO.train(self)
        with torch.no_grad():
            z_after = self.policy.mlp_extractor.encoder(clips)
        self.last_audit['encoder_code_drift_mean'] = float((z_after-z_before).norm(dim=-1).mean())
        self.last_audit['quality_before_ppo'] = before
        self.last_audit['quality_after_ppo_before_d'] = reward_metrics(self, self._development_panel, self.reward_quality)
        self.last_quality = self.fit_discriminator()
        self.last_audit['discriminator'] = self.last_quality
        if not self.last_quality['passed']:
            raise RewardQualityFailure('coverage_D_maximum_updates')


def transfer_coverage(model, old_env, settings):
    """Same physical state, observation, actor/E/critic/RMSprop, new D coordinates/data."""
    random_state = torch.get_rng_state()
    snapshot = old_env.snapshot()
    monitor = copy.deepcopy(model.get_env().envs[0].rewards)
    env = CoverageCalmEnv(settings)
    env.restore(snapshot)
    bank = env.bank
    mean = bank['mean'] if settings.normalize_discriminator else np.zeros(20, dtype=np.float32)
    std = bank['std'] if settings.normalize_discriminator else np.ones(20, dtype=np.float32)
    old_d = model.discriminator
    discriminator = NormalizedDiscriminator(mean, std)
    discriminator.load_state_dict(old_d.state_dict(), strict=False)
    first = next(m for m in discriminator.motion.modules() if isinstance(m, nn.Linear))
    with torch.no_grad():
        original = first.weight[:, :20].clone()
        first.weight[:, :20].mul_(torch.tensor(std))
        first.bias.add_(original@torch.tensor(mean))
    model.__class__ = CoverageCalmPPO
    model.discriminator = discriminator
    model.disc_optimizer = torch.optim.Adam(discriminator.parameters(), lr=3e-4)
    model.coverage_settings = settings
    model.disc_mean = mean; model.disc_std = std
    model._reference_cache = bank
    model._development_panel = quality_bank(0, 'validation', model.reward_quality)
    model.train_clips = bank['clips']; model.overlap_clips = bank['overlap']
    if not np.array_equal(old_env.observation(), env.observation()):
        raise RuntimeError('Coverage transfer changed current observation')
    model.set_env(env, force_reset=False); model.bind(env)
    wrapper = model.get_env().envs[0]
    wrapper.needs_reset = env.done; wrapper.rewards = monitor
    old_env.close()
    torch.set_rng_state(random_state)
    return env


def coverage_contract(model):
    return dict(schema='myo.calm_coverage_training.v1', settings=asdict(model.coverage_settings),
                mean=model.disc_mean.tolist(), std=model.disc_std.tolist(),
                reward='min(20,2*softplus(logit)); failure -10; no tracking/effort loss',
                normalization='frozen train-reference history statistics; R1 in normalized coordinates',
                reward_quality=asdict(model.reward_quality),
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def save_coverage(model, env, path):
    if env.done and isinstance(env.motion, Motion):
        fields = asdict(env.motion); fields.pop('stage')
        env.motion = Task(**fields)
    save_calm(model, env, path)
    metadata_path = Path(str(path)+'.metadata.json')
    metadata = json.loads(metadata_path.read_text())
    metadata['coverage_training'] = coverage_contract(model)
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n')


def load_coverage(path, *, resume=False):
    path = Path(path)
    metadata = json.loads(Path(str(path)+'.metadata.json').read_text())
    config = metadata['coverage_training']
    env = CoverageCalmEnv(CoverageSettings(**config['settings']))
    expected = contract(env, metadata['contract']['predictor_identity'])
    if expected != metadata['contract'] or hashlib.sha256(path.read_bytes()).hexdigest() != metadata['checkpoint_sha256']:
        raise ValueError('Coverage checkpoint contract/identity mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model = CoverageCalmPPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.calm_contract != expected or coverage_contract(model) != config or
        model.num_timesteps != metadata['trained_steps'] or
        parameter_hash(model.policy) != metadata['policy_weights_sha256'] or
        parameter_hash(model.discriminator) != metadata['discriminator_weights_sha256']):
        raise ValueError('Coverage runtime identity mismatch')
    saved = model.runtime_checkpoint
    env.restore(saved['environment']); model.bind(env)
    wrapper = model.get_env().envs[0]
    wrapper.needs_reset = env.done; wrapper.rewards = saved['monitor_rewards']
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, metadata
