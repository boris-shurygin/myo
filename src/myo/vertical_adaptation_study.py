"""Controlled adaptations of the fixed-code hierarchical task PPO experiment."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import kl_divergence

from .vertical_alternating import (TaskExtractor, TaskLowerPolicy, TaskLowerPPO,
    make_lower, lower_observation, source_identity as base_sources)
from .vertical_calm_compact import CompactExecutor, CompactPPO
from .compact_velocity_reward import VelocityCompactEnv
from .vertical_calm_exploration import ConcentratedBeta
from .vertical_calm_value import critic_parameter
from .vertical_motion_ppo import beta64, parameter_hash


@dataclass(frozen=True)
class StudySettings:
    calibration: str = 'cold'
    actor_lr: float = 2.5e-6
    critic_ratio: float = 1.
    prior_weight: float = .1
    rehearsal_fraction: float = 0.
    concentration_ratio: float = 1.
    goal_actor: bool = False
    inherit_actor_optimizer: bool = False


def sources():
    return {**base_sources(), Path(__file__).name: hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


class GoalExtractor(TaskExtractor):
    def __init__(self):
        super().__init__()
        self.actor_private[0] = nn.Linear(22, 128)

    def forward_actor(self, x):
        with torch.no_grad():
            physical = self.predictor(x[:, :8])
        return self.policy_net(torch.cat((self.actor_private(x[:, :22]), physical), -1))


class StudyPolicy(TaskLowerPolicy):
    def __init__(self, *args, critic_ratio=1., **kwargs):
        self.critic_ratio = critic_ratio
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        groups = [dict(params=[p for n, p in self.named_parameters()
                               if p.requires_grad and critic_parameter(n)], lr_multiplier=self.critic_ratio),
                  dict(params=[p for n, p in self.named_parameters()
                               if p.requires_grad and not critic_parameter(n)], lr_multiplier=1.)]
        self.optimizer = torch.optim.RMSprop(groups, lr=lr_schedule(1), alpha=.99, eps=1e-8)


class GoalPolicy(StudyPolicy):
    def _build_mlp_extractor(self):
        self.mlp_extractor = GoalExtractor().to(self.device)


class StudyPPO(TaskLowerPPO):
    def _update_learning_rate(self, optimizer):
        base = float(self.lr_schedule(self._current_progress_remaining))
        for group in optimizer.param_groups:
            group['lr'] = base*group.get('lr_multiplier', 1.)

    def train(self):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        b = self.rollout_buffer
        x = torch.as_tensor(b.observations.reshape(-1, 23))
        with torch.no_grad():
            old = beta64(self.policy.get_distribution(x).distribution)
        self.policy.value_net.update(b.returns, self.policy)
        scale = float(self.policy.value_net.scale)
        clip = self.clip_range(self._current_progress_remaining)
        before = self.accepted_steps
        losses, priors, kls, rejected, grad_actor, grad_critic = [], [], [], [], [], []
        proceed = True
        for _ in range(self.n_epochs):
            for batch in b.get(self.batch_size):
                values, log_prob, entropy = self.policy.evaluate_actions(batch.observations, batch.actions)
                adv = batch.advantages
                adv = (adv-adv.mean())/(adv.std()+1e-8)
                ratio = (log_prob-batch.old_log_prob).exp()
                actor = -torch.minimum(adv*ratio, adv*ratio.clamp(1-clip, 1+clip)).mean()
                value = ((values.flatten()-batch.returns)/scale).square().mean()
                prior_x = batch.observations
                fraction = self.study_settings['rehearsal_fraction']
                if fraction:
                    count = round(len(prior_x)*fraction)
                    index = torch.randint(len(self.rehearsal_data), (count,))
                    prior_x = torch.cat((prior_x[count:], self.rehearsal_data[index]), 0)
                with torch.no_grad():
                    anchor = self.anchor_policy.get_distribution(prior_x).distribution
                current = self.policy.get_distribution(prior_x).distribution
                prior = kl_divergence(anchor, current).sum(-1).mean()
                loss = actor+self.vf_coef*value-self.ent_coef*entropy.mean()+self.prior_weight*prior
                accepted, kl, norm, _ = self.guarded_step(loss, x, old)
                if not accepted:
                    rejected.append(kl); proceed = False; break
                grouped = {'actor': 0., 'critic': 0.}
                for name, p in self.policy.named_parameters():
                    if p.grad is not None:
                        grouped['critic' if critic_parameter(name) else 'actor'] += float(p.grad.square().sum())
                grad_actor.append(grouped['actor']**.5); grad_critic.append(grouped['critic']**.5)
                kls.append(kl); losses.append(float(loss.detach())); priors.append(float(prior.detach()))
            self._n_updates += 1
            if not proceed:
                break
        with torch.no_grad():
            predicted = self.policy.predict_values(x).flatten().numpy()
        actual = b.returns.flatten()
        variance = float(np.var(actual))
        self.last_audit = dict(accepted_steps=self.accepted_steps-before,
            max_accepted_kl=max(kls, default=0.), rejected_kl=rejected,
            loss=float(np.mean(losses)) if losses else None,
            anchor_kl=float(np.mean(priors)) if priors else None,
            value_mean=float(predicted.mean()), return_mean=float(actual.mean()),
            critic_rmse=float(np.sqrt(np.mean((predicted-actual)**2))),
            critic_explained_variance=float(1-np.var(predicted-actual)/variance) if variance else None,
            actor_gradient_norm=float(np.mean(grad_actor)) if grad_actor else None,
            critic_gradient_norm=float(np.mean(grad_critic)) if grad_critic else None,
            value_std=scale)


def value_metrics(policy, x, y):
    with torch.no_grad():
        predicted = torch.cat([policy.predict_values(chunk).flatten()
                               for chunk in torch.split(x, 512)]).numpy()
    error = predicted-y
    variance = float(np.var(y))
    return dict(rmse=float(np.sqrt(np.mean(error**2))), bias=float(error.mean()),
        explained_variance=float(1-np.var(error)/variance),
        r2=float(1-np.mean(error**2)/variance), prediction_mean=float(predicted.mean()),
        target_mean=float(y.mean()), target_std=float(y.std()))


def calibrate(model, data, mode, max_updates=1500):
    masks = {s: data['split'] == s for s in ('train', 'validation')}
    xs = {s: torch.tensor(data['observations'][mask]) for s, mask in masks.items()}
    ys = {s: np.asarray(data['targets'][mask], dtype=np.float32) for s, mask in masks.items()}
    def metrics():
        return {s: value_metrics(model.policy, xs[s], ys[s]) for s in xs}
    result = dict(mode=mode, before=metrics(), history=[])
    if mode == 'cold':
        result['after'] = result['before']; return result
    # Calibrate a continuing-return baseline from independently collected
    # physical outcomes. No actor weights or muscle action labels are fitted.
    head = model.policy.value_net
    with torch.no_grad():
        head.mean.fill_(float(ys['train'].mean()))
        head.variance.fill_(max(float(ys['train'].var()), 1e-8))
        head.count.fill_(len(ys['train']))
        head.linear.weight.zero_(); head.linear.bias.zero_()
    result['constant'] = metrics()
    if mode == 'constant':
        result['after'] = result['constant']; return result
    if mode != 'warm':
        raise ValueError('Unknown calibration mode')
    requires = {name: p.requires_grad for name, p in model.policy.named_parameters()}
    actor_before = {name: p.detach().clone() for name, p in model.policy.named_parameters()
                    if not critic_parameter(name)}
    for name, p in model.policy.named_parameters():
        p.requires_grad_(critic_parameter(name))
    parameters = [p for p in model.policy.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=1e-3)
    target = torch.tensor(ys['train'])
    best = result['constant']['validation']['rmse']
    weights = copy.deepcopy(model.policy.state_dict()); best_step = 0; stale = 0
    for step in range(1, max_updates+1):
        index = torch.randint(len(target), (256,))
        output = model.policy.predict_values(xs['train'][index]).flatten()
        loss = ((output-target[index])/float(head.scale)).square().mean()
        optimizer.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(parameters, 1.)
        optimizer.step()
        if step % 50 == 0:
            row = dict(updates=step, **metrics()); result['history'].append(row)
            current = row['validation']['rmse']
            if current < best*.999:
                best = current; best_step = step; stale = 0
                weights = copy.deepcopy(model.policy.state_dict())
            else:
                stale += 1
            if stale >= 8 or (row['validation']['explained_variance'] > .98 and current < .02):
                break
    model.policy.load_state_dict(weights)
    for name, p in model.policy.named_parameters():
        if name in actor_before:
            torch.testing.assert_close(p, actor_before[name], rtol=0, atol=0)
        p.requires_grad_(requires[name]); p.grad = None
    result.update(after=metrics(), completed_updates=step, best_updates=best_step,
                  stopped='validation_plateau_or_quality' if step < max_updates else 'update_cap')
    return result


def make_study(bundle, upper_policy, settings, data, *, actor_optimizer=None, n_steps=1024, n_epochs=10):
    model, env = make_lower(bundle, upper_policy, learning_rate=settings.actor_lr,
        prior_weight=settings.prior_weight, n_steps=n_steps, n_epochs=n_epochs)
    model.__class__ = StudyPPO
    model.study_settings = asdict(settings)
    model.rehearsal_data = torch.tensor(data['rehearsal'])
    model.policy_kwargs['critic_ratio'] = settings.critic_ratio
    policy_class = GoalPolicy if settings.goal_actor else StudyPolicy
    policy = policy_class(model.observation_space, model.action_space, model.lr_schedule, **model.policy_kwargs)
    weights = copy.deepcopy(model.policy.state_dict())
    if settings.goal_actor:
        key = 'mlp_extractor.actor_private.0.weight'
        weights[key] = torch.cat((weights[key], torch.zeros(128, 2)), -1)
    policy.load_state_dict(weights)
    model.policy = policy; model.policy_class = policy_class
    if settings.concentration_ratio != 1.:
        concentration = bundle['concentration']*settings.concentration_ratio
        model.policy.concentration = concentration
        model.policy.action_dist = ConcentratedBeta(2, concentration)
        model.policy_kwargs['concentration'] = concentration
    if settings.inherit_actor_optimizer:
        if actor_optimizer is None:
            raise ValueError('Actor RMSprop state required')
        for name, p in model.policy.named_parameters():
            if p.requires_grad and not critic_parameter(name) and name in actor_optimizer:
                model.policy.optimizer.state[p] = copy.deepcopy(actor_optimizer[name])
    model.task_contract.update(schema='myo.vertical_adaptation_study.v1', sources=sources(),
        study=asdict(settings), actor='state12+code8'+('+current goal2 (diagnostic only)' if settings.goal_actor else ''),
        calibration='Independent12s real rollouts; first6s labels; train/held-out episode split')
    return model, env


class StudyExecutor(CompactExecutor):
    def __init__(self, bundle, lower, rig):
        super().__init__(bundle); self.lower = lower; self.rig = rig

    @torch.no_grad()
    def excitation(self, state, code):
        remaining = 5-round(self.rig.physical.time/.02) % 5
        observation = lower_observation(self.rig, code, remaining)
        return self.lower.predict(observation, deterministic=True)[0]


def attach(upper, lower):
    env = VelocityCompactEnv(upper.executor_bundle)
    env.executor = StudyExecutor(upper.executor_bundle, lower, env)
    upper.set_env(env, force_reset=True)
    return env


def load_study_pair(directory):
    directory = Path(directory)
    meta = json.loads((directory/'metadata.json').read_text())
    if meta['contract']['schema'] != 'myo.vertical_adaptation_study.v1' or meta['contract']['sources'] != sources():
        raise ValueError('Study contract/source mismatch')
    for name, digest in meta['files'].items():
        if hashlib.sha256((directory/name).read_bytes()).hexdigest() != digest:
            raise ValueError('Study checkpoint identity mismatch')
    upper = CompactPPO.load(directory/'upper.zip', device='cpu')
    lower = StudyPPO.load(directory/'lower.zip', device='cpu')
    env = attach(upper, lower)
    if (env.physical.contract() != meta['contract']['physical']
            or env.executor.bundle['chart'] != meta['contract']['chart']
            or parameter_hash(upper.policy) != meta['upper_policy_sha256']
            or parameter_hash(lower.policy) != meta['lower_policy_sha256']):
        raise ValueError('Study pair runtime mismatch')
    return upper, lower, env
