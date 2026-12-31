"""Task PPO over three immutable, adversarially acquired native muscle codes."""
from __future__ import annotations

import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random

from gymnasium import spaces
import numpy as np
import torch
from stable_baselines3.common.utils import explained_variance

from .vertical_calm import CLIP_TIMES, features
from .vertical_calm_curriculum import curriculum_tasks
from .vertical_calm_exploration import ConcentratedBeta
from .vertical_calm_value import ValueHead, ValuePolicy, ValueSettings, load_value
from .vertical_hierarchy import HierarchyEnv, HighPolicy, HighPPO, Task
from .vertical_motion import VerticalMotionEnv
from .vertical_motion_ppo import beta64, parameter_hash, MotionPPO


SCHEMA = 'myo.vertical_calm_compact.v1'


def compact_tasks(split='train', stage=0):
    if split not in ('train', 'validation', 'test') or stage not in (0, 1):
        raise ValueError('Unknown compact task split/stage')
    width = dict(train=.006, validation=.005, test=.0055)[split]
    inner = dict(train=.002, validation=.003, test=.0025)[split]
    result = [Task(f'{split}_hold_{q:g}', 'hold', q, q)
              for q in (-width, -inner, inner, width)]
    result += [Task(f'{split}_step_{a:g}_{b:g}', 'step', a, b)
               for a, b in ((0., width), (0., -width), (-width, width), (width, -width))]
    if stage:
        duration = dict(train=4.8, validation=5.2, test=5.6)[split]
        result += [Task(f'{split}_reach_{sign}', 'reach', -sign*width, sign*width, 2.4)
                   for sign in (-1, 1)]
        result += [Task(f'{split}_{family}', family, -width, width, duration, repeat=True)
                   for family in ('sine', 'oscillate', 'fast_up', 'slow_up')]
    return tuple(result)


def bundle_from_value(path, indices=(5, 6, 3)):
    """Select only existing canonical TRAIN codes; never use downstream targets."""
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model, env, meta = load_value(path)
    try:
        bank = curriculum_tasks(0)
        if model.curriculum_stage != 0:
            raise ValueError('Small stage0 lower required')
        references = np.stack([features(bank[i], CLIP_TIMES) for i in indices])
        with torch.no_grad():
            codes = model.policy.mlp_extractor.encoder(torch.tensor(references)).numpy()
        return dict(parent_contract=meta['contract'], parent_sha256=meta['checkpoint_sha256'],
                    parent_policy_sha256=parameter_hash(model.policy),
                    parent_discriminator_sha256=parameter_hash(model.discriminator),
                    weights=copy.deepcopy(model.policy.state_dict()), value_settings=asdict(model.value_settings),
                    concentration=model.exploration_settings.concentration_multiplier,
                    chart=dict(kind='normalized_train_code_polyline', components=1,
                               indices=list(indices), references=[asdict(bank[i]) for i in indices],
                               knots=codes.tolist(), knot_coordinates=[0., .5, 1.],
                               fit='canonical stage0 TRAIN codes only; indices selected by read-only native coverage',
                               mapping='piecewise linear adjacent code blend, then L2 normalize; no extrapolation'),
                    execution_mode='mean')
    finally:
        model.get_env().close()
        random.setstate(outer[0]); np.random.set_state(outer[1]); torch.set_rng_state(outer[2])


class CompactExecutor:
    def __init__(self, bundle):
        rng = torch.get_rng_state()
        self.policy = ValuePolicy(spaces.Box(-np.inf, np.inf, (54,), dtype=np.float32),
                                  spaces.Box(0., 1., (2,), dtype=np.float32), lambda _: 0.,
                                  value_settings=bundle['value_settings'])
        self.policy.load_state_dict(bundle['weights'])
        self.policy.action_dist = ConcentratedBeta(2, bundle['concentration'])
        self.policy.requires_grad_(False).eval()
        torch.set_rng_state(rng)
        if parameter_hash(self.policy) != bundle['parent_policy_sha256']:
            raise ValueError('Compact lower weights mismatch')
        self.bundle = bundle
        self.knots = np.array(bundle['chart']['knots'])
        self.center = self.knots[1].copy()
        self.scales = np.ones(1)

    def code(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (1,) or not np.isfinite(action).all() or not 0 <= action[0] <= 1:
            raise ValueError('One bounded compact code coordinate required')
        z = np.array([np.interp(action[0], self.bundle['chart']['knot_coordinates'], self.knots[:, i])
                      for i in range(8)])
        norm = np.linalg.norm(z)
        if norm < 1e-6:
            raise ValueError('Antipodal compact code anchors')
        return z/norm

    @torch.no_grad()
    def excitation(self, state, code):
        x = torch.as_tensor(np.asarray(state, dtype=np.float32)[None])
        z = torch.as_tensor(np.asarray(code, dtype=np.float32)[None])
        ex = self.policy.mlp_extractor
        latent = ex.policy_net(torch.cat((ex.actor_private(torch.cat((x, z), -1)), ex.predictor(x[:, :8])), -1))
        return self.policy._get_action_dist_from_latent(latent).mode().numpy()[0]


class CompactEnv(HierarchyEnv):
    def __init__(self, bundle, stage=0, split='train', episode_seconds=6., upper_repeat=5):
        VerticalMotionEnv.__init__(self, 0, split)
        if bundle['parent_contract']['environment']['physical'] != self.physical.contract():
            raise ValueError('Compact lower physics mismatch')
        if upper_repeat not in (1, 2, 3, 4, 5):
            raise ValueError('Native upper repeat must be1..5')
        self.executor = CompactExecutor(bundle)
        self.stage, self.episode_seconds, self.upper_repeat = stage, episode_seconds, upper_repeat
        self.motion = compact_tasks(split, stage)[0]
        self.last_code = self.executor.center.copy()
        self.action_space = spaces.Box(0., 1., (1,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (14,), dtype=np.float32)

    def observation(self):
        q, v = self.motion.reference(self.physical.time)
        return np.r_[self.state_observation(), q/.05, v/.1].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        # HierarchyEnv's native reset, with the compact train/task catalog.
        import gymnasium as gym
        gym.Env.reset(self, seed=seed)
        if seed is not None:
            self.case_index = 0
        bank = compact_tasks(self.split, self.stage)
        self.motion = Task(**options['task']) if options and 'task' in options else bank[self.case_index % len(bank)]
        self.case_index += 1
        self.physical.reset(self.motion.start_m)
        self.previous = self.physical.excitation.copy()
        self.last_code = self.executor.center.copy()
        self.done = False
        return self.observation(), {}

    def contract(self):
        return {**super().contract(), 'schema': SCHEMA,
                'inputs': 'state12,current desired q/.05,v/.1; no reference clip/phase/teacher action',
                'tasks': {s: [asdict(t) for t in compact_tasks(s, self.stage)]
                          for s in ('train', 'validation', 'test')},
                'compact_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'runtime_dependency_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                    for name in ('vertical_calm.py', 'vertical_calm_value.py', 'vertical_calm_exploration.py',
                                 'policy_beta.py', 'shared_vertical.py')},
                'lower_execution': 'deterministic mean; frozen E/actor/predictor; D not used in upper reward',
                'upper_value': 'output-preserving running return normalization; raw GAE/bootstrap',
                'evaluation_gate': {'position_m': .002, 'velocity_m_s': .01, 'fraction': .9,
                                    'acquisition_s': 1., 'initial_ignore_s': .4}}


class CompactHighPolicy(HighPolicy):
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.value_net = ValueHead(self.value_net, ValueSettings(True))


class CompactPPO(HighPPO):
    def train(self):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        observations = torch.as_tensor(self.rollout_buffer.observations.reshape(-1, 14), device=self.device)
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
                              max_accepted_kl=max(accepted_kl, default=0.),
                              loss=float(np.mean(losses)) if losses else None,
                              coordinate_mean=d.mean.mean(0).tolist(), coordinate_std=d.stddev.mean(0).tolist(),
                              critic_explained_variance=ev if np.isfinite(ev) else None,
                              value_std=scale)


def make_compact(env, *, seed=0, learning_rate=1e-4, n_steps=256, batch_size=128, n_epochs=10):
    model = CompactPPO(CompactHighPolicy, env, seed=seed, device='cpu', learning_rate=learning_rate,
        n_steps=n_steps, batch_size=batch_size, n_epochs=n_epochs,
        gamma=.99**env.upper_repeat, gae_lambda=.95**env.upper_repeat,
        clip_range=.2, ent_coef=.001, vf_coef=.5, max_grad_norm=.5, target_kl=.03,
        policy_kwargs={'optimizer_class': torch.optim.RMSprop,
                       'optimizer_kwargs': {'alpha': .99, 'eps': 1e-5}})
    model.executor_bundle = env.executor.bundle
    model.progress = {'history': [], 'stale': 0, 'confirmations': 0}
    return model


def save_compact(model, env, path):
    path = Path(path)
    vector = model.get_env()
    wrapper = vector.envs[0]
    model.runtime_checkpoint = dict(environment=env.snapshot(), python_rng=random.getstate(),
        numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
        monitor_rewards=copy.deepcopy(wrapper.rewards),
        reset_seeds=copy.deepcopy(vector._seeds), reset_options=copy.deepcopy(vector._options))
    model.hierarchy_contract = env.contract()
    model.save(path)
    metadata = dict(contract=env.contract(), stage=env.stage, trained_steps=model.num_timesteps,
                    checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    lower_weights_sha256=parameter_hash(env.executor.policy),
                    upper_weights_sha256=parameter_hash(model.policy))
    Path(str(path)+'.metadata.json').write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n')


def load_compact(path, *, resume=False):
    path = Path(path)
    metadata = json.loads(Path(str(path)+'.metadata.json').read_text())
    if metadata['contract']['schema'] != SCHEMA or metadata['checkpoint_sha256'] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError('Compact checkpoint identity mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model = CompactPPO.load(path, device='cpu', force_reset=False)
    env = CompactEnv(model.executor_bundle, metadata['stage'],
                     episode_seconds=metadata['contract']['episode_seconds'],
                     upper_repeat=metadata['contract']['upper_repeat'])
    if (env.contract() != metadata['contract'] or model.hierarchy_contract != env.contract()
            or parameter_hash(env.executor.policy) != metadata['lower_weights_sha256']
            or parameter_hash(model.policy) != metadata['upper_weights_sha256']
            or model.num_timesteps != metadata['trained_steps']):
        raise ValueError('Compact runtime contract mismatch')
    model.set_env(env, force_reset=False)
    saved = model.runtime_checkpoint
    env.restore(saved['environment'])
    vector = model.get_env()
    vector._seeds = copy.deepcopy(saved['reset_seeds']); vector._options = copy.deepcopy(saved['reset_options'])
    vector.envs[0].needs_reset = env.done; vector.envs[0].rewards = saved['monitor_rewards']
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, metadata


@torch.no_grad()
def evaluate_compact(model, split='validation', *, samples=False, task_list=None, pulse_N=0.):
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    mode = model.policy.training
    original = model.get_env().envs[0].unwrapped
    env = CompactEnv(model.executor_bundle, original.stage, split, original.episode_seconds, original.upper_repeat)
    cases = []
    try:
        for task in task_list or compact_tasks(split, env.stage):
            obs, _ = env.reset(options={'task': asdict(task)})
            rows = []
            while not env.done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, failed, _, info = env.step(action, pulse_N=pulse_N)
                rows.extend(info['lower_samples'])
            a = np.asarray(rows); error = a[:, 1]-a[:, 3]; ve = a[:, 2]-a[:, 4]
            valid = a[:, 0] >= (task.onset_s+1. if task.family == 'step' else .4)
            good = (abs(error) <= .002) & (abs(ve) <= .01)
            sign = np.sign(task.end_m-task.start_m)
            overshoot = float(max(0., np.max(sign*(a[:, 1]-task.end_m)))) if task.family in ('step', 'reach') else None
            case = dict(task=asdict(task), failed=bool(failed), passed=bool(not failed and good[valid].mean() >= .9),
                        scored_rmse_m=float(np.sqrt(np.mean(error[valid]**2))),
                        velocity_rmse_m_s=float(np.sqrt(np.mean(ve[valid]**2))),
                        in_tolerance=float(good[valid].mean()), overshoot_m=overshoot,
                        final_position_m=float(a[-1, 1]), max_error_m=float(abs(error).max()))
            if samples:
                case['samples'] = a.tolist()
            cases.append(case)
    finally:
        env.close()
        random.setstate(outer[0]); np.random.set_state(outer[1]); torch.set_rng_state(outer[2])
        model.policy.set_training_mode(mode)
    return dict(passed=sum(c['passed'] for c in cases), total=len(cases), failures=sum(c['failed'] for c in cases),
                scored_rmse_m=float(np.mean([c['scored_rmse_m'] for c in cases])), cases=cases)
