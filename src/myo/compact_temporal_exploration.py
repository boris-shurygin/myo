"""Observed exogenous probes with matched marginals and optional time correlation.

The probe changes the conditional Beta density BEFORE sampling. Its Markov
state is observed by the critic and saved with the native environment; PPO
uses exactly that density. No sampled action is smoothed or relabelled.
"""
import copy
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random

from gymnasium import spaces
import numpy as np
import torch
from torch import nn
from stable_baselines3.common.utils import explained_variance

from .compact_exploration import FocusedCompactPolicy
from .compact_velocity_reward import VelocityCompactEnv, load_velocity_compact
from .vertical_calm_compact import CompactPPO, save_compact, compact_tasks
from .vertical_calm_exploration import ConcentratedBeta
from .vertical_hierarchy import HighExtractor
from .vertical_motion_ppo import MotionPPO, beta64, parameter_hash


SCHEMA = 'myo.vertical_compact_temporal_probe.v1'


def source_identity():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@dataclass(frozen=True)
class ProbeSettings:
    correlation_s: float = 1.
    log_odds_strength: float = 1.8
    near_error_m: float = .002
    far_error_m: float = .004

    def __post_init__(self):
        if (not np.isfinite(list(asdict(self).values())).all()
                or self.correlation_s < 0 or self.log_odds_strength < 0
                or not 0 < self.near_error_m < self.far_error_m):
            raise ValueError('Finite nonnegative probe settings and ordered error gates required')


def score(task, rows, failed):
    a = np.asarray(rows)
    valid = a[:, 0] >= (task.onset_s+1. if task.family == 'step' else .4)
    error, velocity_error = a[:, 1]-a[:, 3], a[:, 2]-a[:, 4]
    good = (abs(error) <= .002) & (abs(velocity_error) <= .01)
    return dict(task=asdict(task), failed=bool(failed),
        passed=bool(not failed and good[valid].mean() >= .9),
        in_tolerance=float(good[valid].mean()),
        scored_rmse_m=float(np.sqrt(np.mean(error[valid]**2))),
        velocity_rmse_m_s=float(np.sqrt(np.mean(velocity_error[valid]**2))))


class ProbeEnv(VelocityCompactEnv):
    def __init__(self, *args, probe_settings=None, probe_enabled=True, **kwargs):
        self.probe_settings = ProbeSettings(**(probe_settings or {}))
        self.probe_enabled = probe_enabled
        self.probe = 0.
        self.probe_rng = np.random.default_rng(0)
        self.episode_rows = []
        super().__init__(*args, **kwargs)
        self.observation_space = spaces.Box(-np.inf, np.inf, (15,), dtype=np.float32)

    def observation(self):
        return np.r_[super().observation(), self.probe].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.probe_rng = np.random.default_rng(seed)
        self.probe = float(self.probe_rng.normal()) if self.probe_enabled else 0.
        self.episode_rows = []
        return super().reset(seed=seed, options=options)

    def step(self, action, *, pulse_N=None):
        _, reward, failed, truncated, info = super().step(action, pulse_N=pulse_N)
        self.episode_rows.extend(info['lower_samples'])
        if self.done:
            info['probe_episode'] = score(self.motion, self.episode_rows, failed)
        tau = self.probe_settings.correlation_s
        rho = np.exp(-self.upper_repeat*.02/tau) if tau else 0.
        self.probe = (float(rho*self.probe+np.sqrt(1-rho*rho)*self.probe_rng.normal())
                      if self.probe_enabled else 0.)
        return self.observation(), reward, failed, truncated, info

    def snapshot(self):
        return {**super().snapshot(), 'probe': self.probe,
                'probe_rng': copy.deepcopy(self.probe_rng.bit_generator.state),
                'probe_enabled': self.probe_enabled, 'episode_rows': copy.deepcopy(self.episode_rows)}

    def restore(self, saved):
        super().restore(saved)
        self.probe = saved['probe']
        self.probe_rng.bit_generator.state = copy.deepcopy(saved['probe_rng'])
        self.probe_enabled = saved['probe_enabled']
        self.episode_rows = copy.deepcopy(saved['episode_rows'])

    def contract(self):
        return {**super().contract(), 'schema': SCHEMA,
                'probe_settings': asdict(self.probe_settings),
                'probe_source_sha256': source_identity(),
                'inputs': 'original compact state14, observed current exogenous Gaussian probe',
                'probe_transition': 'stationary N(0,1); rho=exp(-upper_dt/tau), tau0 gives iid; independent of policy/outcomes',
                'probe_policy': 'same actor14; Beta log-odds shift=strength*tanh(probe)*current-error gate; same total concentration',
                'probe_critic': 'original critic plus zero-initialized input column for observed probe',
                'probe_evaluation': 'probe0, mean action; original physical timing/reward/gate'}


class ProbeExtractor(HighExtractor):
    def __init__(self):
        super().__init__()
        self.value_net[0] = nn.Linear(15, 128)

    def forward_actor(self, x):
        return self.encoder(x[:, :14])


class ProbePolicy(FocusedCompactPolicy):
    def __init__(self, *args, probe_settings=None, probe_source_sha256=None, **kwargs):
        if probe_source_sha256 != source_identity():
            raise ValueError('Temporal probe source identity mismatch')
        self.probe_settings = ProbeSettings(**(probe_settings or {}))
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self):
        self.mlp_extractor = ProbeExtractor().to(self.device)

    def _conditional_distribution(self, latent, obs):
        result = ConcentratedBeta(1, self.concentration_multiplier).proba_distribution(self.action_net(latent))
        base = result.distribution
        settings = self.probe_settings
        error = (obs[:, 0]*.1-obs[:, 12]*.05).abs().unsqueeze(-1)
        gate = ((error-settings.near_error_m)/(settings.far_error_m-settings.near_error_m)).clamp(0., 1.)
        shift = settings.log_odds_strength*obs[:, 14:15].tanh()*gate
        factor = shift.exp()
        a, b = base.concentration1, base.concentration0
        normalizer = (a+b)/(a*factor+b)
        result.distribution = torch.distributions.Beta(a*factor*normalizer, b*normalizer)
        return result

    def forward(self, obs, deterministic=False):
        pi, vf = self.mlp_extractor(self.extract_features(obs))
        d = self._conditional_distribution(pi, obs)
        actions = d.get_actions(deterministic=deterministic)
        return actions, self.value_net(vf), d.log_prob(actions)

    def get_distribution(self, obs):
        features = self.extract_features(obs)
        return self._conditional_distribution(self.mlp_extractor.forward_actor(features), obs)

    def evaluate_actions(self, obs, actions):
        pi, vf = self.mlp_extractor(self.extract_features(obs))
        d = self._conditional_distribution(pi, obs)
        return self.value_net(vf), d.log_prob(actions), d.entropy()


class ProbePPO(CompactPPO):
    def train(self):
        # Same CompactPPO update, with its explicit observation dimension changed.
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        observations = torch.as_tensor(self.rollout_buffer.observations.reshape(-1, 15), device=self.device)
        with torch.no_grad():
            old = beta64(self.policy.get_distribution(observations).distribution)
        head = self.policy.value_net
        head.update(self.rollout_buffer.returns, self.policy)
        scale = float(head.scale)
        clip = self.clip_range(self._current_progress_remaining)
        before = self.accepted_steps
        accepted_kl, rejected, losses = [], [], []
        proceed = True
        for _ in range(self.n_epochs):
            for batch in self.rollout_buffer.get(self.batch_size):
                values, log_prob, entropy = self.policy.evaluate_actions(batch.observations, batch.actions)
                advantage = batch.advantages
                if self.normalize_advantage and len(advantage) > 1:
                    advantage = (advantage-advantage.mean())/(advantage.std()+1e-8)
                ratio = (log_prob-batch.old_log_prob).exp()
                actor_loss = -torch.minimum(advantage*ratio, advantage*ratio.clamp(1-clip, 1+clip)).mean()
                value_loss = ((values.flatten()-batch.returns)/scale).square().mean()
                loss = actor_loss+self.vf_coef*value_loss-self.ent_coef*entropy.mean()
                accepted, divergence, _, _ = MotionPPO.guarded_step(self, loss, observations, old)
                if not accepted:
                    rejected.append(divergence if np.isfinite(divergence) else None)
                    proceed = False
                    break
                accepted_kl.append(divergence); losses.append(float(loss.detach()))
            self._n_updates += 1
            if not proceed:
                break
        with torch.no_grad():
            d = self.policy.get_distribution(observations).distribution
        ev = float(explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten()))
        self.last_audit = dict(accepted_steps=self.accepted_steps-before, rejected_kl=rejected,
            max_accepted_kl=max(accepted_kl, default=0.), loss=float(np.mean(losses)) if losses else None,
            coordinate_mean=d.mean.mean(0).tolist(), coordinate_std=d.stddev.mean(0).tolist(),
            critic_explained_variance=ev if np.isfinite(ev) else None, value_std=scale)


def migrate(parent, settings=ProbeSettings()):
    """Explicit between-rollout expansion; preserve old weights and RMSprop slots."""
    old, original, metadata = load_velocity_compact(parent, resume=True)
    if old.policy.__class__ is not FocusedCompactPolicy:
        raise ValueError('Use the original constant-concentration parent for a matched comparison')
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = ProbeEnv(old.executor_bundle, original.stage, original.split,
        episode_seconds=original.episode_seconds, upper_repeat=original.upper_repeat,
        velocity_scale_m_s=original.velocity_scale_m_s, probe_settings=asdict(settings))
    policy_kwargs = {**old.policy_kwargs, 'probe_settings': asdict(settings), 'probe_source_sha256': source_identity()}
    model = ProbePPO(ProbePolicy, env, device='cpu', learning_rate=old.learning_rate,
        n_steps=old.n_steps, batch_size=old.batch_size, n_epochs=old.n_epochs,
        gamma=old.gamma, gae_lambda=old.gae_lambda, clip_range=old.clip_range,
        ent_coef=old.ent_coef, vf_coef=old.vf_coef, max_grad_norm=old.max_grad_norm,
        target_kl=old.target_kl, policy_kwargs=policy_kwargs)
    weights = copy.deepcopy(old.policy.state_dict())
    key = 'mlp_extractor.value_net.0.weight'
    weights[key] = torch.cat((weights[key], torch.zeros(128, 1)), dim=1)
    model.policy.load_state_dict(weights)
    optimizer = copy.deepcopy(old.policy.optimizer.state_dict())
    names = [name for name, _ in old.policy.named_parameters()]
    flat = [idx for group in optimizer['param_groups'] for idx in group['params']]
    index = flat[names.index(key)]
    for name, slot in list(optimizer['state'].get(index, {}).items()):
        if torch.is_tensor(slot) and slot.shape == (128, 14):
            optimizer['state'][index][name] = torch.cat((slot, torch.zeros(128, 1)), dim=1)
    model.policy.optimizer.load_state_dict(optimizer)
    for name in ('num_timesteps', '_n_updates', 'accepted_steps', 'rejected_steps'):
        setattr(model, name, getattr(old, name))
    model.executor_bundle = old.executor_bundle
    model.progress = dict(history=[], stale=0, confirmations=0)
    model.probe_parent = dict(checkpoint_sha256=metadata['checkpoint_sha256'], path=str(parent),
                             source_steps=old.num_timesteps, actor_weights_unchanged=True)
    # Begin a new, explicitly declared episode, without carrying partial episode rewards.
    env.case_index = 0
    model._last_obs = None
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    old.get_env().close()
    return model, env


def load_probe(path, *, resume=False):
    path = Path(path)
    metadata = json.loads(Path(str(path)+'.metadata.json').read_text())
    if (metadata['contract']['schema'] != SCHEMA
            or metadata['checkpoint_sha256'] != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise ValueError('Probe checkpoint identity mismatch')
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model = ProbePPO.load(path, device='cpu', force_reset=False)
    contract = metadata['contract']
    env = ProbeEnv(model.executor_bundle, metadata['stage'], episode_seconds=contract['episode_seconds'],
        upper_repeat=contract['upper_repeat'], velocity_scale_m_s=contract['reward']['velocity_scale_m_s'],
        probe_settings=contract['probe_settings'])
    if (env.contract() != contract or model.hierarchy_contract != contract
            or parameter_hash(env.executor.policy) != metadata['lower_weights_sha256']
            or parameter_hash(model.policy) != metadata['upper_weights_sha256']
            or model.num_timesteps != metadata['trained_steps']):
        raise ValueError('Probe runtime contract mismatch')
    model.set_env(env, force_reset=False)
    saved = model.runtime_checkpoint
    env.restore(saved['environment'])
    vector = model.get_env()
    vector._seeds = copy.deepcopy(saved['reset_seeds']); vector._options = copy.deepcopy(saved['reset_options'])
    vector.envs[0].needs_reset = env.done; vector.envs[0].rewards = saved['monitor_rewards']
    if resume:
        rng = saved['python_rng'], saved['numpy_rng'], saved['torch_rng']
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, metadata


@torch.no_grad()
def evaluate_probe(model, split='validation', *, sampled=False, seed=9000, task_list=None, samples=False):
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    mode = model.policy.training
    original = model.get_env().envs[0].unwrapped
    env = ProbeEnv(model.executor_bundle, original.stage, split,
        episode_seconds=original.episode_seconds, upper_repeat=original.upper_repeat,
        velocity_scale_m_s=original.velocity_scale_m_s,
        probe_settings=asdict(original.probe_settings), probe_enabled=sampled)
    cases = []
    try:
        model.policy.set_training_mode(False)
        torch.manual_seed(seed)
        for i, task in enumerate(task_list or compact_tasks(split, original.stage)):
            obs, _ = env.reset(seed=seed+i, options={'task': asdict(task)})
            rows = []
            while not env.done:
                action, _ = model.predict(obs, deterministic=not sampled)
                obs, _, failed, _, info = env.step(action)
                rows.extend(info['lower_samples'])
            case = score(task, rows, failed)
            if samples:
                case['samples'] = rows
            cases.append(case)
    finally:
        env.close(); model.policy.set_training_mode(mode)
        random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return dict(passed=sum(c['passed'] for c in cases), total=len(cases),
        failures=sum(c['failed'] for c in cases),
        scored_rmse_m=float(np.mean([c['scored_rmse_m'] for c in cases])), cases=cases)
