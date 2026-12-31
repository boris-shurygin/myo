"""Two task policies updated from the same causal physical rollout.

This is independent PPO at two time scales, with separate likelihood ratios,
critics and KL guards. It is not a joint-likelihood clipping guarantee. Both
GAEs are completed before either policy changes; no gradient crosses MuJoCo.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.logger import configure

from .vertical_alternating import TaskLowerEnv, lower_observation
from .vertical_calm_compact import CompactPPO
from .vertical_consistent_exploration import (ConsistentPPO, attach,
    sources as consistent_sources)
from .vertical_motion_ppo import parameter_hash


SCHEMA = 'myo.vertical_joint_task_ppo.v1'


def sources():
    return {**consistent_sources(), Path(__file__).name:
            hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def adopt_joint(upper, lower):
    lower.task_contract.update(schema=SCHEMA, sources=sources(),
        training='shared physical rollout; separate PPO losses and critics; both GAEs before updates',
        motor_execution={'lower': 'sample', 'upper': 'sample',
                         'evaluation': 'explicit mean/sample lower; mean upper'},
        joint_guard='independent per-level KL <= .03, not a bound on combined trajectory KL',
        timeout='per-level terminal V bootstrap; true physical failure has no bootstrap')
    for model in (upper, lower):
        model.set_logger(configure(format_strings=[]))


@torch.no_grad()
def decision(policy, observation):
    x = torch.as_tensor(observation[None], device=policy.device)
    action, value, log_prob = policy(x, deterministic=False)
    return action.cpu().numpy()[0], value, log_prob


class SharedEnv(TaskLowerEnv):
    """Same native reward/plant, but record the sampled upper decision too."""
    def choose_code(self):
        observation = self.rig.observation()
        action, value, log_prob = decision(self.upper_policy, observation)
        self.upper_decision = observation.copy(), action.copy(), value, log_prob
        self.code = self.rig.executor.code(action)
        self.remaining = self.rig.upper_repeat


class SharedCollector:
    def __init__(self, upper, lower):
        self.upper, self.lower = upper, lower
        self.env = SharedEnv(upper.executor_bundle, upper.policy)
        self.observation = None
        self.episode_start = True
        self.native_total = 0

    @torch.no_grad()
    def collect(self, native_steps):
        if native_steps <= 0 or native_steps % 5:
            raise ValueError('A positive whole number of five-step upper intervals is required')
        models = {'lower': self.lower, 'upper': self.upper}
        before = {name: parameter_hash(m.policy) for name, m in models.items()}
        buffers = {}
        for name, model in models.items():
            model.policy.set_training_mode(False)
            buffers[name] = RolloutBuffer(native_steps if name == 'lower' else native_steps//5,
                model.observation_space, model.action_space, device=model.device,
                gamma=model.gamma, gae_lambda=model.gae_lambda, n_envs=1)
        if self.observation is None:
            self.observation, _ = self.env.reset()
        else:
            # The old rollout's bootstrap sampled a code at this boundary.
            # It has issued no muscle action. Resample with the current upper.
            self.env.choose_code()
            self.observation = lower_observation(self.env.rig, self.env.code, 5)
        traces, exposure = [], {}
        terminal_bootstraps = []
        for interval in range(native_steps//5):
            upper_obs, upper_action, upper_value, upper_log = self.env.upper_decision
            start = self.episode_start
            code = self.env.code.copy()
            total = 0.
            task = self.env.rig.motion.name
            for substep in range(5):
                obs = self.observation.copy()
                action, value, log_prob = decision(self.lower.policy, obs)
                following, reward, failed, truncated, info = self.env.step(action)
                done = failed or truncated
                raw_reward = float(reward)
                total += self.lower.gamma**substep*raw_reward
                low_boot = 0.
                if truncated:
                    low_boot = self.lower.gamma*float(self.lower.policy.predict_values(
                        torch.as_tensor(following[None])).item())
                    reward += low_boot
                buffers['lower'].add(obs, action, reward, self.episode_start, value, log_prob)
                physical = self.env.rig.physical
                qref, vref = self.env.rig.motion.reference(physical.time)
                traces.append([interval, substep, float(physical.time), float(physical.position),
                    float(physical.velocity), float(qref), float(vref), *map(float, action),
                    raw_reward, low_boot, bool(failed), bool(truncated)])
                exposure[task] = exposure.get(task, 0)+1
                self.observation, self.episode_start = following, done
                if done:
                    if substep != 4:
                        # This experiment keeps fixed 100-ms discount periods.
                        # Do not silently reset/rescue a failed partial interval.
                        raise RuntimeError('Physical episode ended inside an upper interval')
                    break
            upper_boot = 0.
            if truncated:
                upper_boot = self.upper.gamma*float(self.upper.policy.predict_values(
                    torch.as_tensor(self.env.rig.observation()[None])).item())
            buffers['upper'].add(upper_obs, upper_action, total+upper_boot, start, upper_value, upper_log)
            if done:
                terminal_bootstraps.append(dict(interval=interval, failed=bool(failed),
                    truncated=bool(truncated), lower=low_boot, upper=upper_boot))
                self.observation, _ = self.env.reset()
            np.testing.assert_array_equal(code.astype(np.float32), obs[12:20])
        for name, model in models.items():
            obs = self.observation if name == 'lower' else self.env.rig.observation()
            values = model.policy.predict_values(torch.as_tensor(obs[None]))
            buffers[name].compute_returns_and_advantage(values, np.array([self.episode_start]))
            model.rollout_buffer = buffers[name]
            model.n_steps = buffers[name].buffer_size
            model.num_timesteps += buffers[name].buffer_size
            if parameter_hash(model.policy) != before[name]:
                raise RuntimeError('Policy changed during rollout collection')
        self.native_total += native_steps
        return dict(native_steps=native_steps, upper_decisions=native_steps//5,
            hashes=before, exposure=exposure, terminal_bootstraps=terminal_bootstraps,
            traces=np.asarray(traces))

    def close(self):
        self.env.close()


@torch.no_grad()
def likelihood_audit(model):
    """Check at collection time, before either update or value normalization."""
    b = model.rollout_buffer
    obs = torch.as_tensor(b.observations[:, 0])
    actions = torch.as_tensor(b.actions[:, 0])
    values, logs, _ = model.policy.evaluate_actions(obs, actions)
    return dict(max_log_error=float(np.max(np.abs(logs.numpy()-b.log_probs[:, 0]))),
                max_value_error=float(np.max(np.abs(values.numpy().ravel()-b.values[:, 0]))))


def load_pair(directory, *, sampled=False):
    """Strict deployment reload, deliberately not a training-resume API."""
    directory = Path(directory)
    meta = json.loads((directory/'metadata.json').read_text())
    contract = meta['contract']
    if contract['schema'] != SCHEMA or contract['sources'] != sources():
        raise ValueError('Joint PPO source/contract mismatch')
    for name, digest in meta['files'].items():
        if hashlib.sha256((directory/name).read_bytes()).hexdigest() != digest:
            raise ValueError('Joint PPO checkpoint identity mismatch')
    upper = CompactPPO.load(directory/'upper.zip', device='cpu')
    lower = ConsistentPPO.load(directory/'lower.zip', device='cpu')
    expected = contract['exploration']
    if (lower.policy.concentration != expected['concentration']
            or lower.reference_concentration != expected['reference_concentration']):
        raise ValueError('Joint PPO distribution mismatch')
    env = attach(upper, lower, sampled=sampled)
    if (env.physical.contract() != contract['physical']
            or env.executor.bundle['chart'] != contract['chart']
            or parameter_hash(upper.policy) != meta['upper_policy_sha256']
            or parameter_hash(lower.policy) != meta['lower_policy_sha256']):
        raise ValueError('Joint PPO runtime mismatch')
    return upper, lower, env
