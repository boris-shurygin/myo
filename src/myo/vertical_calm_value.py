"""Opt-in output-preserving value normalization; raw GAE and native physics."""
import copy
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from stable_baselines3.common.utils import explained_variance

from .vertical_calm import CalmPolicy, contract
from .vertical_calm_coverage import CoverageSettings
from .vertical_calm_curriculum import CurriculumEnv, CurriculumPPO, curriculum_contract, save_curriculum
from .vertical_calm_direction import direction_contract
from .vertical_calm_exploration import ExplorationSettings, exploration_contract
from .vertical_calm_gate import gate_contract
from .vertical_calm_quality import reward_metrics, RewardQualityFailure
from .vertical_motion_ppo import beta64, parameter_hash


@dataclass(frozen=True)
class ValueSettings:
    normalized: bool = False
    variance_floor: float = 1e-8


def value_contract(settings):
    return dict(schema='myo.calm_value_training.v1', settings=asdict(settings),
        statistics='population mean/variance of all training rollout returns; once per rollout',
        normalization='output-preserving affine head; normalized target MSE; raw V for GAE/bootstrap',
        optimizer='rescale RMSprop square_avg/grad_avg in changed critic loss coordinates',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def critic_parameter(name):
    return ('critic_private' in name or 'mlp_extractor.value_net' in name or name.startswith('value_net.'))


class ValueHead(nn.Module):
    """Always expose raw values, including evaluate_actions and timeout bootstrap."""
    def __init__(self, linear, settings):
        super().__init__()
        self.linear = linear
        self.settings = settings
        self.register_buffer('mean', torch.tensor(0., dtype=torch.float64))
        self.register_buffer('variance', torch.tensor(1., dtype=torch.float64))
        self.register_buffer('count', torch.tensor(0., dtype=torch.float64))

    @property
    def scale(self):
        return self.variance.clamp_min(self.settings.variance_floor).sqrt()

    def forward(self, features):
        value = self.linear(features)
        if self.settings.normalized:
            value = value*self.scale.to(value)+self.mean.to(value)
        return value

    @torch.no_grad()
    def update(self, returns, policy):
        sample = torch.as_tensor(returns, device=self.mean.device, dtype=torch.float64).flatten()
        if not torch.isfinite(sample).all():
            raise ValueError('Nonfinite value targets')
        n = sample.numel()
        total = self.count+n
        delta = sample.mean()-self.mean
        mean = self.mean+delta*n/total
        variance = (self.count*self.variance+n*sample.var(unbiased=False)
                    +delta.square()*self.count*n/total)/total
        scale = variance.clamp_min(self.settings.variance_floor).sqrt()
        if self.settings.normalized:
            ratio = float(self.scale/scale)
            self.linear.weight.mul_(ratio)
            self.linear.bias.mul_(self.scale.to(self.linear.bias)).add_(
                (self.mean-mean).to(self.linear.bias)).div_(scale.to(self.linear.bias))
            # The same raw value function now has a smaller normalized loss.
            # Head gradients scale by ratio, trunk gradients by ratio squared.
            for name, parameter in policy.named_parameters():
                if not critic_parameter(name):
                    continue
                factor = ratio if name.startswith('value_net.') else ratio**2
                state = policy.optimizer.state.get(parameter, {})
                if 'square_avg' in state:
                    state['square_avg'].mul_(factor**2)
                if 'grad_avg' in state:
                    state['grad_avg'].mul_(factor)
                if 'momentum_buffer' in state:
                    raise ValueError('Value experiment requires RMSprop momentum=0')
        self.mean.copy_(mean); self.variance.copy_(variance); self.count.copy_(total)


class ValuePolicy(CalmPolicy):
    def __init__(self, *args, value_settings=None, **kwargs):
        self.value_settings = ValueSettings(**(value_settings or {}))
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.value_net = ValueHead(self.value_net, self.value_settings)


class ValueEnv(CurriculumEnv):
    def __init__(self, coverage, exploration, stage, value_settings):
        super().__init__(coverage, exploration, stage)
        self.value_settings = value_settings

    def contract(self):
        return {**super().contract(), 'schema': 'myo.vertical_calm_value.v1',
                'value_training': value_contract(self.value_settings)}


class ValuePPO(CurriculumPPO):
    def train(self):
        self.gradient_telemetry = []
        before = reward_metrics(self, self._development_panel, self.reward_quality)
        indices = np.linspace(0, len(self.train_clips)-1, 128, dtype=int)
        clips = torch.tensor(self.train_clips[indices])
        with torch.no_grad():
            z_before = self.policy.mlp_extractor.encoder(clips).clone()
        self._value_update()
        with torch.no_grad():
            z_after = self.policy.mlp_extractor.encoder(clips)
        self.last_audit['encoder_code_drift_mean'] = float((z_after-z_before).norm(dim=-1).mean())
        self.last_audit['quality_before_ppo'] = before
        self.last_audit['quality_after_ppo_before_d'] = reward_metrics(self, self._development_panel, self.reward_quality)
        for group in ('actor', 'critic'):
            self.last_audit['gradient_'+group+'_norm_mean'] = float(np.mean(
                [row[group+'_norm'] for row in self.gradient_telemetry]))
            self.last_audit['gradient_'+group+'_after_clip_norm_mean'] = float(np.mean([
                row[group+'_norm']*min(1., self.max_grad_norm/(row['global_norm']+1e-6))
                for row in self.gradient_telemetry]))
        self.last_audit['gradient_clip_scale_mean'] = float(np.mean([
            min(1., self.max_grad_norm/(row['global_norm']+1e-6)) for row in self.gradient_telemetry]))
        self.last_quality = self.fit_discriminator()
        self.last_audit['discriminator'] = self.last_quality
        if not self.last_quality['passed']:
            raise RewardQualityFailure('coverage_D_maximum_updates')

    # _value_update is the historical MotionPPO loop with only target scaling
    # and extra diagnostics. The encoder regularizer and KL rollback are inherited.

    def _value_update(self):
        if self.target_kl is None or self.clip_range_vf is not None or self.use_sde:
            raise ValueError("Motion PPO requires exact KL guard, no value clip or gSDE")
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        buffer = self.rollout_buffer
        observations = torch.as_tensor(buffer.observations.reshape(-1, 54), device=self.device)
        with torch.no_grad():
            old = beta64(self.policy.get_distribution(observations).distribution)
        head = self.policy.value_net
        rollout_digest = hashlib.sha256()
        for array in (buffer.observations, buffer.actions, buffer.rewards, buffer.values,
                      buffer.returns, buffer.advantages, buffer.log_probs):
            rollout_digest.update(array.tobytes())
        head.update(buffer.returns, self.policy)
        scale = float(head.scale) if self.value_settings.normalized else 1.
        raw_losses = []
        clip = self.clip_range(self._current_progress_remaining)
        before = self.accepted_steps
        norms, divergences, rejected = [], [], []
        metrics = {k: [] for k in ("policy_loss", "value_loss", "entropy", "clip_fraction")}
        proceed = True
        for _ in range(self.n_epochs):
            for batch in buffer.get(self.batch_size):
                values, log_prob, entropy = self.policy.evaluate_actions(batch.observations, batch.actions)
                advantage = batch.advantages
                if self.normalize_advantage and len(advantage) > 1:
                    advantage = (advantage-advantage.mean())/(advantage.std()+1e-8)
                ratio = (log_prob-batch.old_log_prob).exp()
                actor_loss = -torch.minimum(advantage*ratio, advantage*ratio.clamp(1-clip, 1+clip)).mean()
                raw_value_loss = (values.flatten()-batch.returns).square().mean()
                value_loss = raw_value_loss/scale**2
                loss = actor_loss+self.vf_coef*value_loss-self.ent_coef*entropy.mean()
                accepted, divergence, norm, encoder_norm = self.guarded_step(loss, observations, old)
                if not accepted:
                    rejected.append(divergence if np.isfinite(divergence) else None)
                    proceed = False
                    break
                raw_losses.append(float(raw_value_loss.detach()))
                norms.append(encoder_norm)
                divergences.append(divergence)
                for key, value in (("policy_loss", actor_loss), ("value_loss", value_loss),
                                   ("entropy", entropy.mean()),
                                   ("clip_fraction", (abs(ratio-1)>clip).float().mean())):
                    metrics[key].append(float(value.detach()))
            self._n_updates += 1
            if not proceed:
                break
        with torch.no_grad():
            z = self.policy.mlp_extractor.encode(observations)
            distribution = self.policy.get_distribution(observations).distribution
        ev = float(explained_variance(buffer.values.flatten(), buffer.returns.flatten()))
        self.last_audit = {"accepted_steps": self.accepted_steps-before, "rejected_kl": rejected,
            "max_accepted_kl": max(divergences, default=0.),
            "encoder_gradient_norm": float(np.mean(norms)) if norms else 0.,
            "code_std": z.std(0, unbiased=False).cpu().tolist(),
            "code_saturation": float((abs(z)>.98).float().mean()),
            "action_mean": distribution.mean.mean(0).cpu().tolist(),
            "action_std": distribution.stddev.mean(0).cpu().tolist(),
            "critic_explained_variance": ev if np.isfinite(ev) else None,
            "reward_mean": float(buffer.rewards.mean()),
            **{k: float(np.mean(v)) if v else 0. for k, v in metrics.items()}}
        with torch.no_grad():
            post_values = self.policy.predict_values(observations).flatten().cpu().numpy()
        returns = buffer.returns.flatten()
        post_ev = float(explained_variance(post_values, returns))
        self.last_audit.update(value_normalized=self.value_settings.normalized,
            rollout_sha256=rollout_digest.hexdigest(),
            value_raw_mse=float(np.mean(raw_losses)) if raw_losses else None,
            value_post_raw_mse=float(np.mean((post_values-returns)**2)),
            critic_post_explained_variance=post_ev if np.isfinite(post_ev) else None,
            target_mean=float(returns.mean()), target_std=float(returns.std()),
            value_running_mean=float(head.mean), value_running_std=float(head.scale),
            value_running_count=int(head.count))
        for key, values in metrics.items():
            self.logger.record("train/"+key, float(np.mean(values)) if values else 0.)
        self.logger.record("train/exact_kl", self.last_audit["max_accepted_kl"])


def transfer_value(model, old, settings):
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    vector = model.get_env()
    queue = copy.deepcopy((vector._seeds, vector._options))
    rewards = copy.deepcopy(vector.envs[0].rewards)
    env = ValueEnv(model.coverage_settings, model.exploration_settings, model.curriculum_stage, settings)
    env.restore(old.snapshot())
    model.__class__ = ValuePPO
    model.value_settings = settings
    model.policy.__class__ = ValuePolicy
    model.policy.value_settings = settings
    model.policy.value_net = ValueHead(model.policy.value_net, settings)
    model.policy_class = ValuePolicy
    model.policy_kwargs['value_settings'] = asdict(settings)
    model.set_env(env, force_reset=False); model.bind(env)
    vector = model.get_env(); vector._seeds, vector._options = queue
    vector.envs[0].needs_reset = env.done; vector.envs[0].rewards = rewards
    old.close()
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return env


def save_value(model, env, path):
    save_curriculum(model, env, path)
    p = Path(str(path)+'.metadata.json'); meta = json.loads(p.read_text())
    head = model.policy.value_net
    meta['value_training'] = value_contract(model.value_settings)
    meta['value_statistics'] = dict(mean=float(head.mean), std=float(head.scale), count=int(head.count))
    p.write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')


def load_value(path, *, resume=False):
    path = Path(path); meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    cfg = meta['exploration_training']; stage = meta['curriculum_training']['stage']
    settings = ValueSettings(**meta['value_training']['settings'])
    env = ValueEnv(CoverageSettings(**cfg['coverage']['settings']), ExplorationSettings(**cfg['settings']), stage, settings)
    expected = contract(env, meta['contract']['predictor_identity'])
    if (meta['contract'] != expected or meta['value_training'] != value_contract(settings)
            or meta['curriculum_training'] != curriculum_contract(stage)
            or meta['gate_training'] != gate_contract()
            or meta['direction_training'] != {**direction_contract(), 'panels': 'current curriculum canonical inverse reaches'}
            or hashlib.sha256(path.read_bytes()).hexdigest() != meta['checkpoint_sha256']):
        raise ValueError('Value checkpoint contract mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model = ValuePPO.load(path, env=env, device='cpu', force_reset=False)
    head = model.policy.value_net
    if (model.calm_contract != expected or exploration_contract(model) != cfg
            or model.curriculum_stage != stage or model.value_settings != settings
            or model.num_timesteps != meta['trained_steps']
            or parameter_hash(model.policy) != meta['policy_weights_sha256']
            or parameter_hash(model.discriminator) != meta['discriminator_weights_sha256']
            or dict(mean=float(head.mean), std=float(head.scale), count=int(head.count)) != meta['value_statistics']):
        raise ValueError('Value runtime identity mismatch')
    saved = model.runtime_checkpoint; env.restore(saved['environment']); model.bind(env)
    vector = model.get_env(); vector._seeds = copy.deepcopy(model.vector_reset_queue['seeds'])
    vector._options = copy.deepcopy(model.vector_reset_queue['options'])
    vector.envs[0].needs_reset = env.done; vector.envs[0].rewards = saved['monitor_rewards']
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta
