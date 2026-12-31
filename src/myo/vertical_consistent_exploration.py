"""Matched motor sampling across hierarchical PPO phases and noise annealing.

The fixed-policy prior uses a fixed concentration. Annealing exploration must
not silently strengthen that prior or compare old log probabilities with a
new distribution inside a PPO update. Historical runtimes stay unchanged.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from dataclasses import asdict

import numpy as np
import torch
from torch.distributions import Beta, kl_divergence

from .compact_temporal_exploration import score
from .compact_velocity_reward import VelocityCompactEnv
from .vertical_adaptation_precision import PreciseBeta, sources as precise_sources
from .vertical_adaptation_study import StudyExecutor, StudyPPO
from .vertical_alternating import lower_observation
from .vertical_calm_compact import CompactPPO, compact_tasks
from .vertical_calm_value import critic_parameter
from .vertical_motion_ppo import beta64, parameter_hash


SCHEMA = 'myo.vertical_consistent_exploration.v1'


def sources():
    return {**precise_sources(), Path(__file__).name: hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def prior_distribution(model, observations):
    """Current parameters expressed at the reference, not exploration, width."""
    current = model.policy.get_distribution(observations).distribution
    ratio = model.reference_concentration/model.policy.concentration
    return Beta(current.concentration1*ratio, current.concentration0*ratio)


class ConsistentPPO(StudyPPO):
    def train(self):
        # Kept separate from the source-pinned StudyPPO. Only the prior's width
        # differs: score likelihood and the step guard use the active Beta.
        if self.study_settings['rehearsal_fraction']:
            raise ValueError('This matched experiment does not use rehearsal')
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
                with torch.no_grad():
                    anchor = self.anchor_policy.get_distribution(batch.observations).distribution
                current = prior_distribution(self, batch.observations)
                prior = kl_divergence(anchor, current).sum(-1).mean()
                loss = actor+self.vf_coef*value-self.ent_coef*entropy.mean()+self.prior_weight*prior
                accepted, kl, _, _ = self.guarded_step(loss, x, old)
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
            value_std=scale, concentration=self.policy.concentration,
            reference_concentration=self.reference_concentration)


def adopt_consistent(model, *, sampled_upper_environment):
    model.__class__ = ConsistentPPO
    model.reference_concentration = model.policy.concentration
    model.task_contract.update(schema=SCHEMA, sources=sources(),
        motor_execution=dict(lower_phase='sample',
            upper_phase='sample' if sampled_upper_environment else 'mean',
            frozen_upper='mean; unchanged control',
            evaluation='explicit mean or sample lower; mean upper'),
        prior_concentration=model.reference_concentration,
        prior='KL(initial || current) at fixed reference concentration; independent of exploration width')


def set_exploration(model, concentration_ratio, actor_lr, critic_lr):
    """Call only BETWEEN completed PPO blocks, then collect a fresh rollout."""
    if not np.isfinite(concentration_ratio) or concentration_ratio < 1:
        raise ValueError('Finite concentration ratio >=1 required')
    concentration = model.reference_concentration*concentration_ratio
    model.policy.concentration = concentration
    model.policy.action_dist = PreciseBeta(2, concentration)
    model.policy_kwargs['concentration'] = concentration
    ratio = critic_lr/actor_lr
    model.policy.critic_ratio = ratio
    model.policy_kwargs['critic_ratio'] = ratio
    for group in model.policy.optimizer.param_groups:
        # The constructor explicitly orders critic first, actor second.
        group['lr_multiplier'] = ratio if group is model.policy.optimizer.param_groups[0] else 1.
    model.learning_rate = actor_lr
    model._setup_lr_schedule()
    model._update_learning_rate(model.policy.optimizer)
    model.task_contract['exploration'] = dict(concentration=concentration,
        reference_concentration=model.reference_concentration,
        ratio=concentration_ratio, actor_lr=actor_lr, critic_lr=critic_lr,
        change_boundary='between completed PPO blocks; never reuse old likelihoods after a width change')


class MotorExecutor(StudyExecutor):
    def __init__(self, bundle, lower, rig, *, sampled):
        super().__init__(bundle, lower, rig)
        self.sampled = sampled

    @torch.no_grad()
    def excitation(self, state, code):
        remaining = 5-round(self.rig.physical.time/.02) % 5
        x = lower_observation(self.rig, code, remaining)
        return self.lower.predict(x, deterministic=not self.sampled)[0]


def attach(upper, lower, *, sampled, case_index=0):
    env = VelocityCompactEnv(upper.executor_bundle)
    env.case_index = case_index
    env.executor = MotorExecutor(upper.executor_bundle, lower, env, sampled=sampled)
    upper.set_env(env, force_reset=True)
    return env


def evaluate(upper, lower, split='validation', *, sampled=False, seeds=(33000,)):
    """Preserve training RNG and record the actual deployed motor law."""
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = VelocityCompactEnv(upper.executor_bundle, split=split)
    env.executor = MotorExecutor(upper.executor_bundle, lower, env, sampled=sampled)
    cases = []
    try:
        for seed in seeds:
            for index, task in enumerate(compact_tasks(split)):
                torch.manual_seed(seed+100*index)
                obs, _ = env.reset(options={'task': asdict(task)})
                rows, total, discount = [], 0., 1.
                while not env.done:
                    action, _ = upper.predict(obs, deterministic=True)
                    obs, reward, failed, _, info = env.step(action)
                    rows.extend(info['lower_samples'])
                    total += discount*reward; discount *= .99**5
                a = np.asarray(rows)
                valid = a[:, 0] >= (task.onset_s+1 if task.family == 'step' else .4)
                stationary = a[:, 0] >= 4.
                r = (score(task, rows, failed) if valid.any() else
                     dict(task=asdict(task), failed=bool(failed), passed=False,
                          in_tolerance=0., scored_rmse_m=None, velocity_rmse_m_s=None))
                acceleration = np.diff(np.r_[0., a[:, 2]])/.02
                jerk = np.diff(acceleration)/.02
                r.update(seed=seed, return_=float(total),
                    signed_error_m=float((a[valid, 1]-a[valid, 3]).mean()) if valid.any() else None,
                    jerk_rms_m_s3=float(np.sqrt(np.mean(jerk**2))) if len(jerk) else None,
                    tail_activation_minus_excitation=(a[stationary, 7:9]-a[stationary, 5:7]).mean(0).tolist()
                        if stationary.any() else None,
                    samples=a.tolist())
                cases.append(r)
    finally:
        env.close()
        random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    def average(name):
        values = [c[name] for c in cases]
        return np.mean(values, axis=0).tolist() if all(v is not None for v in values) else None
    return dict(sampled_lower=sampled, seeds=list(seeds),
        concentration=lower.policy.concentration,
        passed=sum(c['passed'] for c in cases), total=len(cases),
        failures=sum(c['failed'] for c in cases),
        scored_rmse_m=average('scored_rmse_m'), signed_error_m=average('signed_error_m'),
        jerk_rms_m_s3=average('jerk_rms_m_s3'), mean_return=average('return_'),
        tail_activation_minus_excitation=average('tail_activation_minus_excitation'),
        cases=cases)


def load_pair(directory, *, sampled=False):
    directory = Path(directory)
    meta = json.loads((directory/'metadata.json').read_text())
    if meta['contract']['schema'] != SCHEMA or meta['contract']['sources'] != sources():
        raise ValueError('Consistent exploration source/contract mismatch')
    for name, digest in meta['files'].items():
        if hashlib.sha256((directory/name).read_bytes()).hexdigest() != digest:
            raise ValueError('Consistent exploration checkpoint identity mismatch')
    upper = CompactPPO.load(directory/'upper.zip', device='cpu')
    lower = ConsistentPPO.load(directory/'lower.zip', device='cpu')
    expected = meta['contract']['exploration']
    if (lower.policy.concentration != expected['concentration']
            or lower.reference_concentration != expected['reference_concentration']):
        raise ValueError('Consistent exploration distribution mismatch')
    env = attach(upper, lower, sampled=sampled)
    if (env.physical.contract() != meta['contract']['physical']
            or env.executor.bundle['chart'] != meta['contract']['chart']
            or parameter_hash(upper.policy) != meta['upper_policy_sha256']
            or parameter_hash(lower.policy) != meta['lower_policy_sha256']):
        raise ValueError('Consistent exploration runtime mismatch')
    return upper, lower, env
