"""One causal previous upper action, with a matched zero-input control.

No commitment, smoothing, external probe or change to lower execution. Both
actor and critic receive the new channel. The ordinary Beta policy still
chooses a full new chart coordinate every upper interval.
"""
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random

from gymnasium import spaces
import numpy as np
import torch
from torch import nn

from .compact_exploration import FocusedCompactPolicy
from .compact_temporal_exploration import ProbePPO, score
from .compact_velocity_reward import VelocityCompactEnv, load_velocity_compact
from .vertical_calm_compact import compact_tasks
from .vertical_hierarchy import HighExtractor
from .vertical_motion_ppo import parameter_hash


SCHEMA = 'myo.vertical_compact_code_history.v1'


def source_identity():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class CodeHistoryEnv(VelocityCompactEnv):
    def __init__(self, *args, history_enabled=True, **kwargs):
        self.history_enabled = bool(history_enabled)
        self.previous_coordinate = .5
        super().__init__(*args, **kwargs)
        self.observation_space = spaces.Box(-np.inf, np.inf, (15,), dtype=np.float32)

    def observation(self):
        channel = 2*self.previous_coordinate-1 if self.history_enabled else 0.
        return np.r_[super().observation(), channel].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        # No earlier upper decision exists at reset: use a declared neutral 0.
        self.previous_coordinate = .5
        return super().reset(seed=seed, options=options)

    def step(self, action, *, pulse_N=None):
        _, reward, failed, truncated, info = super().step(action, pulse_N=pulse_N)
        self.previous_coordinate = float(np.asarray(action)[0])
        # Only the NEXT decision observes the command just executed.
        return self.observation(), reward, failed, truncated, info

    def snapshot(self):
        return {**super().snapshot(), 'previous_coordinate': self.previous_coordinate}

    def restore(self, saved):
        super().restore(saved)
        self.previous_coordinate = saved['previous_coordinate']

    def contract(self):
        return {**super().contract(), 'schema': SCHEMA,
            'inputs': 'unchanged normalized state12,current desired q/.05,v/.1,previous upper chart coordinate',
            'previous_upper_action': dict(enabled=self.history_enabled, index=14,
                normalization='2*coordinate-1; reset0; disabled0',
                timing='last executed upper decision, available before sampling next action',
                semantics='information only; new full action every upper interval; no hold/termination decision'),
            'history_source_sha256': source_identity(),
            'history_update_source_sha256': hashlib.sha256(
                Path(__file__).with_name('compact_temporal_exploration.py').read_bytes()).hexdigest()}


class CodeHistoryExtractor(HighExtractor):
    def __init__(self):
        super().__init__()
        self.encoder[0] = nn.Linear(15, 128)
        self.value_net[0] = nn.Linear(15, 128)


class CodeHistoryPolicy(FocusedCompactPolicy):
    def __init__(self, *args, history_source_sha256=None, **kwargs):
        if history_source_sha256 != source_identity():
            raise ValueError('Code history policy source mismatch')
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self):
        self.mlp_extractor = CodeHistoryExtractor().to(self.device)


class CodeHistoryPPO(ProbePPO):
    """Reuse only the normalized 15-input PPO update, not the probe policy/env."""


def migrate(parent, *, history_enabled=True):
    """Zero new input columns and RMSprop slots; preserve the full old behavior."""
    old, original, metadata = load_velocity_compact(parent, resume=True)
    if old.policy.__class__ is not FocusedCompactPolicy:
        raise ValueError('Matched experiment requires a constant-concentration parent')
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = CodeHistoryEnv(old.executor_bundle, original.stage, original.split,
        episode_seconds=original.episode_seconds, upper_repeat=original.upper_repeat,
        velocity_scale_m_s=original.velocity_scale_m_s, history_enabled=history_enabled)
    model = CodeHistoryPPO(CodeHistoryPolicy, env, device='cpu', learning_rate=old.learning_rate,
        n_steps=old.n_steps, batch_size=old.batch_size, n_epochs=old.n_epochs,
        gamma=old.gamma, gae_lambda=old.gae_lambda, clip_range=old.clip_range,
        ent_coef=old.ent_coef, vf_coef=old.vf_coef, max_grad_norm=old.max_grad_norm,
        target_kl=old.target_kl, policy_kwargs={**old.policy_kwargs,
            'history_source_sha256': source_identity()})
    weights = copy.deepcopy(old.policy.state_dict())
    expanded = ('mlp_extractor.encoder.0.weight', 'mlp_extractor.value_net.0.weight')
    for key in expanded:
        weights[key] = torch.cat((weights[key], torch.zeros(128, 1)), dim=1)
    model.policy.load_state_dict(weights)
    optimizer = copy.deepcopy(old.policy.optimizer.state_dict())
    names = [name for name, _ in old.policy.named_parameters()]
    flat = [idx for group in optimizer['param_groups'] for idx in group['params']]
    for key in expanded:
        index = flat[names.index(key)]
        for name, slot in list(optimizer['state'].get(index, {}).items()):
            if torch.is_tensor(slot) and slot.shape == (128, 14):
                optimizer['state'][index][name] = torch.cat((slot, torch.zeros(128, 1)), dim=1)
    model.policy.optimizer.load_state_dict(optimizer)
    for name in ('num_timesteps', '_n_updates', 'accepted_steps', 'rejected_steps'):
        setattr(model, name, getattr(old, name))
    model.executor_bundle = old.executor_bundle
    model.progress = dict(history=[], stale=0, confirmations=0)
    model.history_parent = dict(path=str(parent), checkpoint_sha256=metadata['checkpoint_sha256'],
        source_steps=old.num_timesteps, migration='zero extra columns and optimizer slots; fresh episode')
    env.case_index = 0
    model._last_obs = None
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    old.get_env().close()
    return model, env


def load_history(path, *, resume=False):
    path = Path(path)
    metadata = json.loads(Path(str(path)+'.metadata.json').read_text())
    if (metadata['contract']['schema'] != SCHEMA
            or metadata['checkpoint_sha256'] != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise ValueError('Code history checkpoint identity mismatch')
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model = CodeHistoryPPO.load(path, device='cpu', force_reset=False)
    contract = metadata['contract']
    env = CodeHistoryEnv(model.executor_bundle, metadata['stage'],
        episode_seconds=contract['episode_seconds'], upper_repeat=contract['upper_repeat'],
        velocity_scale_m_s=contract['reward']['velocity_scale_m_s'],
        history_enabled=contract['previous_upper_action']['enabled'])
    if (env.contract() != contract or model.hierarchy_contract != contract
            or parameter_hash(env.executor.policy) != metadata['lower_weights_sha256']
            or parameter_hash(model.policy) != metadata['upper_weights_sha256']
            or model.num_timesteps != metadata['trained_steps']):
        raise ValueError('Code history runtime contract mismatch')
    model.set_env(env, force_reset=False)
    saved = model.runtime_checkpoint
    env.restore(saved['environment'])
    vector = model.get_env()
    vector._seeds = copy.deepcopy(saved['reset_seeds'])
    vector._options = copy.deepcopy(saved['reset_options'])
    vector.envs[0].needs_reset = env.done
    vector.envs[0].rewards = saved['monitor_rewards']
    if resume:
        rng = saved['python_rng'], saved['numpy_rng'], saved['torch_rng']
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, metadata


@torch.no_grad()
def evaluate_history(model, split='validation', *, mask_history=False, samples=False):
    """Deterministic physical evaluation, preserving all training RNG/state."""
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    mode = model.policy.training
    original = model.get_env().envs[0].unwrapped
    env = CodeHistoryEnv(model.executor_bundle, original.stage, split,
        episode_seconds=original.episode_seconds, upper_repeat=original.upper_repeat,
        velocity_scale_m_s=original.velocity_scale_m_s,
        history_enabled=original.history_enabled and not mask_history)
    cases = []
    try:
        model.policy.set_training_mode(False)
        for task in compact_tasks(split, original.stage):
            obs, _ = env.reset(options={'task': asdict(task)})
            rows, decisions = [], []
            failed = False
            while not env.done:
                action, _ = model.predict(obs, deterministic=True)
                masked = obs.copy(); masked[14] = 0.
                alternative, _ = model.predict(masked, deterministic=True)
                decisions.append([env.physical.time, float(action[0]), env.previous_coordinate,
                    float(abs(action[0]-alternative[0]))])
                obs, _, failed, _, info = env.step(action)
                rows.extend(info['lower_samples'])
            case = score(task, rows, failed)
            a = np.asarray(rows); d = np.asarray(decisions)
            case.update(final_position_m=float(a[-1, 1]),
                mean_code_change=float(np.mean(abs(np.diff(d[:, 1])))),
                mean_history_effect=float(d[:, 3].mean()))
            if samples:
                case.update(samples=rows, decisions=decisions)
            cases.append(case)
    finally:
        env.close(); model.policy.set_training_mode(mode)
        random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return dict(passed=sum(c['passed'] for c in cases), total=len(cases),
        failures=sum(c['failed'] for c in cases),
        scored_rmse_m=float(np.mean([c['scored_rmse_m'] for c in cases])), cases=cases)
