"""Matched task PPO with access to all canonical codes of either repertoire."""
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random

from gymnasium import spaces
import numpy as np
import torch
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.utils import explained_variance
from torch import nn

from .compact_velocity_reward import VelocityCompactEnv
from .vertical_calm_compact import CompactExecutor, CompactPPO, compact_tasks
from .vertical_calm_expanded import load as load_expanded, bank
from .vertical_calm_value import ValueHead, ValueSettings
from .vertical_hierarchy import HighExtractor
from .vertical_motion_ppo import parameter_hash


def bundle(path, *, old=False):
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    if old:
        # Historical loader is kept source-pinned and is imported only when
        # preparing the control. No old runtime sources are modified.
        from .vertical_calm_value import load_value
        from .vertical_calm_tempo import load_tempo, tempo_bank
        from .vertical_calm_curriculum import curriculum_bank
        metadata = json.loads(Path(str(path)+'.metadata.json').read_text())
        if 'tempo_training' in metadata:
            model, env, meta = load_tempo(path)
            clips = tempo_bank(0, 'train')['clips']
        else:
            model, env, meta = load_value(path)
            clips = curriculum_bank(0)['clips']
    else:
        metadata = json.loads(Path(str(path)+'.metadata.json').read_text())
        if metadata['contract']['environment']['schema'] == 'myo.vertical_calm_covered.v1':
            from .vertical_calm_covered import load as load_covered, bank as covered_bank
            model, env, meta = load_covered(path)
            clips = covered_bank()['clips']
        elif metadata['contract']['environment']['schema'] == 'myo.vertical_calm_balanced.v1':
            from .vertical_calm_balanced import load as load_balanced, bank as balanced_bank
            model, env, meta = load_balanced(path)
            clips = balanced_bank()['clips']
        elif metadata['contract']['environment']['schema'] == 'myo.vertical_calm_uniform.v1':
            from .vertical_calm_uniform import load as load_uniform, bank as uniform_bank
            model, env, meta = load_uniform(path)
            clips = uniform_bank()['clips']
        else:
            model, env, meta = load_expanded(path)
            clips = bank()['clips']
    try:
        with torch.no_grad():
            codes = model.policy.mlp_extractor.encoder(torch.tensor(clips)).numpy()
        center = codes.mean(0); _, singular, bt = np.linalg.svd(codes-center, full_matrices=False)
        basis = bt.T
        scales = np.maximum(np.max(abs((codes-center)@basis), axis=0), .01)
        # Keep the PCA spectrum as a code-geometry diagnostic. The upper action
        # selects existing points and never executes arbitrary PCA coordinates.
        if basis.shape != (8, 8):
            raise ValueError('At least eight canonical reference codes required')
        return dict(parent_contract=meta['contract'], parent_sha256=meta['checkpoint_sha256'],
                    parent_policy_sha256=parameter_hash(model.policy),
                    parent_discriminator_sha256=parameter_hash(model.discriminator),
                    weights=copy.deepcopy(model.policy.state_dict()), value_settings=asdict(model.value_settings),
                    concentration=(model.exploration_settings.concentration_multiplier if old else model.concentration),
                    execution_mode='mean',
                    chart=dict(kind='canonical_code_selection', components=1, knots=codes.tolist(),
                               center=center.tolist(), basis=basis.tolist(), scales=scales.tolist(),
                               singular_values=singular.tolist(), references=clips.tolist(),
                               fit='canonical TRAIN codes only; no task outcome or downstream test',
                               mapping='categorical index selects exactly one existing code; no interpolation or extrapolation'))
    finally:
        model.get_env().close()
        random.setstate(outer[0]); np.random.set_state(outer[1]); torch.set_rng_state(outer[2])


class RepertoireExecutor(CompactExecutor):
    def __init__(self, data):
        super().__init__(data)
        chart = data['chart']
        self.center = np.asarray(chart['center'])
        self.basis = np.asarray(chart['basis'])
        self.scales = np.asarray(chart['scales'])

    def code(self, action):
        a = np.asarray(action)
        if a.size != 1 or not np.isfinite(a).all():
            raise ValueError('One canonical code index required')
        index = int(a.item())
        if index != a.item() or not 0 <= index < len(self.knots):
            raise ValueError('Unknown canonical code index')
        return self.knots[index].copy()


class RepertoireEnv(VelocityCompactEnv):
    def __init__(self, data, split='train'):
        super().__init__(data, stage=0, split=split, velocity_scale_m_s=.02)
        self.executor = RepertoireExecutor(data)
        self.last_code = self.executor.center.copy()
        self.action_space = spaces.Discrete(len(data['chart']['knots']))

    def contract(self):
        base = super().contract()
        return {**base, 'schema': 'myo.vertical_repertoire_upper.v1',
                'chart': self.executor.bundle['chart'],
                'action': 'categorical selection among all existing canonical TRAIN codes; every100ms',
                'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


class RepertoirePolicy(ActorCriticPolicy):
    def _build_mlp_extractor(self):
        self.mlp_extractor = HighExtractor().to(self.device)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.value_net = ValueHead(self.value_net, ValueSettings(True))


def categorical64(distribution):
    return torch.distributions.Categorical(logits=distribution.logits.detach().double())


class RepertoirePPO(CompactPPO):
    def guarded_step(self, loss, observations, old):
        weights = copy.deepcopy(self.policy.state_dict())
        optimizer = copy.deepcopy(self.policy.optimizer.state_dict())
        self.policy.optimizer.zero_grad(set_to_none=True); loss.backward()
        norm = float(nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm))
        divergence = float('inf')
        if np.isfinite(norm):
            self.policy.optimizer.step()
            with torch.no_grad():
                current = categorical64(self.policy.get_distribution(observations).distribution)
                # A categorical KL already sums over categories. Only average
                # over observations; summing again would multiply by rollout.
                divergence = float(torch.distributions.kl_divergence(old, current).mean().clamp_min(0))
        accepted = bool(np.isfinite(divergence) and divergence <= self.target_kl)
        if accepted:
            self.accepted_steps += 1
        else:
            self.policy.load_state_dict(weights); self.policy.optimizer.load_state_dict(optimizer)
            self.rejected_steps += 1
        return accepted, divergence

    def train(self):
        self.policy.set_training_mode(True); self._update_learning_rate(self.policy.optimizer)
        buffer = self.rollout_buffer
        observations = torch.as_tensor(buffer.observations.reshape(-1, 14), device=self.device)
        with torch.no_grad():
            old = categorical64(self.policy.get_distribution(observations).distribution)
        head = self.policy.value_net; head.update(buffer.returns, self.policy); scale = float(head.scale)
        clip = self.clip_range(self._current_progress_remaining)
        before = self.accepted_steps; divergences = []; rejected = []; losses = []
        proceed = True
        for _ in range(self.n_epochs):
            for batch in buffer.get(self.batch_size):
                actions = batch.actions.long().flatten()
                values, log_prob, entropy = self.policy.evaluate_actions(batch.observations, actions)
                advantage = batch.advantages
                if self.normalize_advantage and len(advantage) > 1:
                    advantage = (advantage-advantage.mean())/(advantage.std()+1e-8)
                ratio = (log_prob-batch.old_log_prob).exp()
                actor = -torch.minimum(advantage*ratio, advantage*ratio.clamp(1-clip, 1+clip)).mean()
                value = ((values.flatten()-batch.returns)/scale).square().mean()
                loss = actor+self.vf_coef*value-self.ent_coef*entropy.mean()
                accepted, divergence = self.guarded_step(loss, observations, old)
                if not accepted:
                    rejected.append(divergence if np.isfinite(divergence) else None); proceed = False; break
                divergences.append(divergence); losses.append(float(loss.detach()))
            self._n_updates += 1
            if not proceed:
                break
        ev = float(explained_variance(buffer.values.flatten(), buffer.returns.flatten()))
        with torch.no_grad():
            distribution = self.policy.get_distribution(observations).distribution
        self.last_audit = dict(accepted_steps=self.accepted_steps-before, rejected_kl=rejected,
                              max_accepted_kl=max(divergences, default=0.),
                              loss=float(np.mean(losses)) if losses else None,
                              code_entropy=float(distribution.entropy().mean()),
                              mean_max_probability=float(distribution.probs.max(-1).values.mean()),
                              critic_explained_variance=ev if np.isfinite(ev) else None, value_std=scale)


def make_upper(env, *, seed=0, learning_rate=3e-4, n_steps=1024, batch_size=128, n_epochs=10):
    model = RepertoirePPO(RepertoirePolicy, env, seed=seed, device='cpu', learning_rate=learning_rate,
                          n_steps=n_steps, batch_size=batch_size, n_epochs=n_epochs,
                          gamma=.99**env.upper_repeat, gae_lambda=.95, clip_range=.2,
                          ent_coef=.001, vf_coef=.5, max_grad_norm=.5, target_kl=.03,
                          policy_kwargs=dict(activation_fn=nn.SiLU, optimizer_class=torch.optim.RMSprop,
                                             optimizer_kwargs=dict(alpha=.99, eps=1e-5)))
    model.executor_bundle = env.executor.bundle
    model.progress = dict(history=[], stale=0, confirmations=0)
    return model


def load(path, *, resume=False):
    path = Path(path); meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta['checkpoint_sha256']:
        raise ValueError('Repertoire upper file identity mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model = RepertoirePPO.load(path, device='cpu', force_reset=False)
    env = RepertoireEnv(model.executor_bundle)
    if (env.contract() != meta['contract'] or model.hierarchy_contract != env.contract() or
            parameter_hash(env.executor.policy) != meta['lower_weights_sha256'] or
            parameter_hash(model.policy) != meta['upper_weights_sha256'] or
            model.num_timesteps != meta['trained_steps']):
        raise ValueError('Repertoire upper runtime contract mismatch')
    model.set_env(env, force_reset=False); saved = model.runtime_checkpoint
    env.restore(saved['environment']); vector = model.get_env()
    vector._seeds = copy.deepcopy(saved['reset_seeds']); vector._options = copy.deepcopy(saved['reset_options'])
    vector.envs[0].needs_reset = env.done; vector.envs[0].rewards = saved['monitor_rewards']
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta


@torch.no_grad()
def evaluate(model, split='validation', samples=False):
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    mode = model.policy.training; env = RepertoireEnv(model.executor_bundle, split); cases = []
    try:
        for task in compact_tasks(split):
            obs, _ = env.reset(options={'task': asdict(task)}); rows = []
            while not env.done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, failed, _, info = env.step(action)
                rows.extend(info['lower_samples'])
            a = np.asarray(rows); error = a[:, 1]-a[:, 3]; ve = a[:, 2]-a[:, 4]
            valid = a[:, 0] >= (task.onset_s+1. if task.family == 'step' else .4)
            # An unready repertoire can fail before the acquisition window.
            # Keep that a finite, explicit failure instead of emitting NaN and
            # aborting checkpoint selection. 0.3m is a ranking penalty, not a
            # measured scored RMSE when there are no scored frames.
            fraction = float(((abs(error) <= .002) & (abs(ve) <= .01))[valid].mean()) if valid.any() else 0.
            case = dict(task=asdict(task), failed=bool(failed), passed=bool(not failed and fraction >= .9),
                        in_tolerance=fraction, scored_frames=int(valid.sum()),
                        scored_rmse_is_penalty=bool(not valid.any()),
                        scored_rmse_m=float(np.sqrt(np.mean(error[valid]**2))) if valid.any() else .3,
                        velocity_rmse_m_s=float(np.sqrt(np.mean(ve[valid]**2))) if valid.any() else .5)
            if samples:
                case['samples'] = rows
            cases.append(case)
    finally:
        env.close(); random.setstate(outer[0]); np.random.set_state(outer[1]); torch.set_rng_state(outer[2])
        model.policy.set_training_mode(mode)
    return dict(passed=sum(c['passed'] for c in cases), total=len(cases), failures=sum(c['failed'] for c in cases),
                scored_rmse_m=float(np.mean([c['scored_rmse_m'] for c in cases])), cases=cases)
