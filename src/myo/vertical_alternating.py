"""Alternating task PPO with fixed code coordinates and a muscle-policy prior.

The lower actor never sees the task. Its independent critic also sees the
current desired q/v and the number of native steps remaining under this code.
No gradient crosses MuJoCo or the discrete upper decision.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import random

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from torch import nn
from torch.distributions import kl_divergence
from stable_baselines3.common.utils import explained_variance

from .compact_velocity_reward import VelocityCompactEnv, load_velocity_compact
from .vertical_calm import CalmExtractor
from .vertical_calm_compact import CompactExecutor, compact_tasks
from .vertical_calm_exploration import ConcentratedBeta
from .vertical_calm_value import ValueHead, ValuePolicy
from .vertical_motion import REWARD, VerticalMotionEnv
from .vertical_motion_ppo import MotionPPO, beta64, parameter_hash


SCHEMA = 'myo.vertical_alternating.v1'


def source_identity():
    names = ('vertical_alternating.py', 'vertical_calm_compact.py', 'vertical_hierarchy.py',
             'compact_velocity_reward.py', 'vertical_motion.py', 'vertical_muscles.py',
             'vertical_calm.py', 'vertical_calm_value.py', 'vertical_motion_ppo.py',
             'policy_beta.py', 'vertical_calm_exploration.py', 'shared_vertical.py')
    return {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in names}


class TaskExtractor(CalmExtractor):
    def __init__(self):
        super().__init__()
        self.critic_private[0] = nn.Linear(23, 128)
        self.encoder.requires_grad_(False)

    def encode(self, observations):
        return observations[:, 12:20]

    def forward_critic(self, observations):
        with torch.no_grad():
            physical = self.predictor(observations[:, :8])
        return self.value_net(torch.cat((self.critic_private(observations), physical), -1))


class TaskLowerPolicy(ValuePolicy):
    def __init__(self, *args, concentration=1., **kwargs):
        self.concentration = concentration
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self):
        if self.features_dim != 23:
            raise ValueError('state12, code8, critic-only goal2 and remaining-code interval required')
        self.mlp_extractor = TaskExtractor().to(self.device)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_dist = ConcentratedBeta(2, self.concentration)


def lower_observation(rig, code, remaining):
    q, v = rig.motion.reference(rig.physical.time)
    return np.r_[rig.state_observation(), code, q/.05, v/.1, remaining/5].astype(np.float32)


class TaskLowerEnv(gym.Env):
    def __init__(self, bundle, upper_policy, *, velocity_scale=.02):
        super().__init__()
        self.rig = VelocityCompactEnv(bundle, velocity_scale_m_s=velocity_scale)
        self.upper_policy = upper_policy
        self.observation_space = spaces.Box(-np.inf, np.inf, (23,), dtype=np.float32)
        self.action_space = spaces.Box(0., 1., (2,), dtype=np.float32)
        self.remaining = 0
        self.code = self.rig.executor.center.copy()

    def choose_code(self):
        with torch.no_grad():
            action, _ = self.upper_policy.predict(self.rig.observation(), deterministic=True)
        self.code = self.rig.executor.code(action)
        self.remaining = self.rig.upper_repeat

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.rig.reset(seed=seed, options=options)
        self.choose_code()
        return lower_observation(self.rig, self.code, self.remaining), {}

    def step(self, action):
        executed = self.code.copy()
        _, reward, failed, _, info = VerticalMotionEnv.step(self.rig, action)
        error = info['velocity_error_m_s']
        old = info['reward_components']['velocity']
        new = float(REWARD['velocity_weight']*np.exp(-(error/self.rig.velocity_scale_m_s)**2))
        reward += REWARD['training_multiplier']*(new-old)
        info['reward_components']['velocity'] = new
        info['raw_reward'] += new-old
        truncated = not failed and self.rig.physical.time+1e-9 >= self.rig.episode_seconds
        self.rig.done = failed or truncated
        self.remaining -= 1
        # The returned observation contains the code that will actually be
        # used by the NEXT action, including at upper decision boundaries.
        if not self.rig.done and self.remaining == 0:
            self.choose_code()
        info.update(executed_code=executed, next_code=self.code.copy(),
                    remaining=self.remaining, time_s=self.rig.physical.time)
        return lower_observation(self.rig, self.code, self.remaining), float(reward), failed, truncated, info

    def close(self):
        self.rig.close()


class TaskLowerPPO(MotionPPO):
    def train(self):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        b = self.rollout_buffer
        observations = torch.as_tensor(b.observations.reshape(-1, 23), device=self.device)
        with torch.no_grad():
            old = beta64(self.policy.get_distribution(observations).distribution)
        self.policy.value_net.update(b.returns, self.policy)
        scale = float(self.policy.value_net.scale)
        clip = self.clip_range(self._current_progress_remaining)
        before = self.accepted_steps
        losses, priors, kls = [], [], []
        rejected = []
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
                current = self.policy.get_distribution(batch.observations).distribution
                prior = kl_divergence(anchor, current).sum(-1).mean()
                loss = actor+self.vf_coef*value-self.ent_coef*entropy.mean()+self.prior_weight*prior
                accepted, kl, _, _ = self.guarded_step(loss, observations, old)
                if not accepted:
                    rejected.append(kl); proceed = False; break
                kls.append(kl); losses.append(float(loss.detach())); priors.append(float(prior.detach()))
            self._n_updates += 1
            if not proceed:
                break
        ev = float(explained_variance(b.values.flatten(), b.returns.flatten()))
        self.last_audit = dict(accepted_steps=self.accepted_steps-before,
            max_accepted_kl=max(kls, default=0.), rejected_kl=rejected,
            loss=float(np.mean(losses)) if losses else None,
            anchor_kl=float(np.mean(priors)) if priors else None,
            critic_explained_variance=ev if np.isfinite(ev) else None,
            value_std=scale)


def make_lower(bundle, upper_policy, *, learning_rate=1e-5, prior_weight=.1,
               n_steps=1024, n_epochs=10, seed=0):
    env = TaskLowerEnv(bundle, upper_policy)
    model = TaskLowerPPO(TaskLowerPolicy, env, device='cpu', seed=seed,
        learning_rate=learning_rate, n_steps=n_steps, batch_size=min(128, n_steps),
        n_epochs=n_epochs, gamma=.99, gae_lambda=.95, ent_coef=.001,
        target_kl=.03, policy_kwargs=dict(value_settings={'normalized': True},
            concentration=bundle['concentration'], optimizer_class=torch.optim.RMSprop,
            optimizer_kwargs={'alpha': .99, 'eps': 1e-8}))
    weights = copy.deepcopy(bundle['weights'])
    key = 'mlp_extractor.critic_private.0.weight'
    weights[key] = torch.cat((weights[key], torch.zeros(128, 3)), dim=1)
    model.policy.load_state_dict(weights)
    model.anchor_policy = copy.deepcopy(model.policy).requires_grad_(False).eval()
    # The old critic predicts discriminator returns. Task returns have a
    # different meaning and scale: initialize a NEW task value head explicitly.
    head = model.policy.value_net
    with torch.no_grad():
        head.linear.weight.zero_(); head.linear.bias.zero_()
        head.mean.zero_(); head.variance.fill_(1.); head.count.zero_()
    model.prior_weight = float(prior_weight)
    model.task_contract = dict(schema=SCHEMA, sources=source_identity(),
        physical=env.rig.physical.contract(), chart=copy.deepcopy(bundle['chart']),
        parent_lower_sha256=bundle['parent_policy_sha256'],
        inputs='state12, fixed code8, critic-only desired q/.05,v/.1,remaining/5',
        actor='state12+code8 only; frozen E and physical predictor',
        reward={**REWARD, 'velocity_scale_m_s': .02}, prior_weight=prior_weight,
        prior='KL(initial lower || current lower) on on-policy states; not a smoothness guarantee',
        periods_s={'physics': .001, 'lower': .02, 'upper': .1},
        training='fresh episodes at phase boundaries; fixed mean upper during lower PPO',
        code_learning='fixed chart/E; no new codes in this experiment',
        critic='new task head and optimizer; old actor weights, fresh lower RMSprop')
    return model, env


class AdaptiveExecutor(CompactExecutor):
    def __init__(self, bundle, lower):
        super().__init__(bundle)
        self.lower = lower

    @torch.no_grad()
    def excitation(self, state, code):
        # Critic-only inputs do not affect the actor; no goal or phase leak.
        obs = np.r_[state, code, np.zeros(3)].astype(np.float32)
        action, _ = self.lower.policy.predict(obs, deterministic=True)
        return action


def attach_lower(upper, lower, *, split='train'):
    env = VelocityCompactEnv(upper.executor_bundle, split=split)
    env.executor = AdaptiveExecutor(upper.executor_bundle, lower)
    upper.set_env(env, force_reset=True)
    return env


def evaluate(upper, lower, split='validation'):
    from .compact_temporal_exploration import score
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = VelocityCompactEnv(upper.executor_bundle, split=split)
    env.executor = AdaptiveExecutor(upper.executor_bundle, lower)
    cases = []
    try:
        for task in compact_tasks(split):
            obs, _ = env.reset(options={'task': task.__dict__})
            rows = []
            while not env.done:
                action, _ = upper.predict(obs, deterministic=True)
                obs, _, failed, _, info = env.step(action)
                rows.extend(info['lower_samples'])
            result = score(task, rows, failed)
            a = np.asarray(rows)
            velocity = np.r_[0., a[:, 2]]
            acceleration = np.diff(velocity)/.02
            jerk = np.diff(acceleration)/.02
            result.update(acceleration_rms_m_s2=float(np.sqrt(np.mean(acceleration**2))),
                jerk_rms_m_s3=float(np.sqrt(np.mean(jerk**2))),
                peak_velocity_m_s=float(np.max(abs(a[:, 2]))),
                activation_mean=float(a[:, 7:9].mean()),
                maximum_excitation=float(a[:, 5:7].max()),
                samples=a.tolist())
            cases.append(result)
    finally:
        env.close()
        random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return dict(passed=sum(c['passed'] for c in cases), total=len(cases),
        failures=sum(c['failed'] for c in cases),
        scored_rmse_m=float(np.mean([c['scored_rmse_m'] for c in cases])),
        jerk_rms_m_s3=float(np.mean([c['jerk_rms_m_s3'] for c in cases])), cases=cases)


def save_pair(upper, lower, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    upper.save(directory/'upper.zip')
    lower.save(directory/'lower.zip', exclude=['anchor_policy'])
    # No resume claim: these checkpoints load for paired deterministic evaluation.
    # Training restarts are deliberately not implemented by this small pilot.
    contract = lower.task_contract
    meta = dict(contract=contract, upper_steps=upper.num_timesteps, lower_steps=lower.num_timesteps,
        upper_policy_sha256=parameter_hash(upper.policy), lower_policy_sha256=parameter_hash(lower.policy),
        files={name: hashlib.sha256((directory/name).read_bytes()).hexdigest()
               for name in ('upper.zip', 'lower.zip')}, purpose='evaluation; no training resume')
    (directory/'metadata.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')


def load_pair(directory):
    from .vertical_calm_compact import CompactPPO
    directory = Path(directory)
    meta = json.loads((directory/'metadata.json').read_text())
    if meta['contract']['schema'] != SCHEMA or meta['contract']['sources'] != source_identity():
        raise ValueError('Alternating source/contract mismatch')
    for name, digest in meta['files'].items():
        if hashlib.sha256((directory/name).read_bytes()).hexdigest() != digest:
            raise ValueError('Alternating checkpoint identity mismatch')
    upper = CompactPPO.load(directory/'upper.zip', device='cpu')
    lower = TaskLowerPPO.load(directory/'lower.zip', device='cpu')
    env = attach_lower(upper, lower)
    if (env.physical.contract() != meta['contract']['physical']
            or env.executor.bundle['chart'] != meta['contract']['chart']
            or parameter_hash(upper.policy) != meta['upper_policy_sha256']
            or parameter_hash(lower.policy) != meta['lower_policy_sha256']):
        raise ValueError('Alternating runtime mismatch')
    return upper, lower, env
