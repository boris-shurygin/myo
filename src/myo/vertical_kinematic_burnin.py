"""One-reference PPO with a pure, unscored 100 ms policy burn-in."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import random

import gymnasium as gym
import numpy as np
import torch

from . import vertical_kinematic_single as previous

parent = previous.parent

ROOT, sha256, parameter_hash = parent.ROOT, parent.sha256, parent.parameter_hash
ServoDataset, load_lower = parent.ServoDataset, parent.load_lower
Policy = parent.Policy
Monitor, configure_phase = parent.Monitor, parent.configure_phase
DiscriminatorFailure, RewardGateFailure = parent.DiscriminatorFailure, parent.RewardGateFailure
TARGET_CENTER, TARGET_SCALE = parent.TARGET_CENTER, parent.TARGET_SCALE
SCHEMA = 'myo.kinematic_burnin.v1.0'
BURNIN_STEPS, SCORED_STEPS = 5, 120
REFERENCE = 'train_sine_1'
CAP = 1048576


class WarmupFailure(RuntimeError):
    """Never silently discard a physically failed preparation episode."""


class SkillPPO(previous.SkillPPO):
    def bind(self, env):
        super().bind(env)
        env.burnin_predictor = lambda obs: self.predict(obs, deterministic=False)[0]


class SkillEnv(previous.SkillEnv):
    def __init__(self, dataset, lower_model, identity, reference=REFERENCE):
        super().__init__(dataset, lower_model, identity, reference)
        self.burnin_predictor = None
        self.burnin_transitions = 0
        self.burnin_episodes = 0
        self.burnin_trace = []

    def reset(self, *, seed=None, options=None):
        if self.burnin_predictor is None:
            raise RuntimeError('Bind the preparation policy before reset')
        obs, info = super().reset(seed=seed, options=options)
        recorder, evaluator = self.recorder, self.reward_evaluator
        self.recorder = self.reward_evaluator = None
        self.burnin_trace = []
        self.burnin_episodes += 1
        try:
            for _ in range(BURNIN_STEPS):
                action = self.burnin_predictor(obs)
                obs, reward, failed, _, details = self.step(action)
                self.burnin_transitions += 1
                self.burnin_trace.append(trace_row(self, details, reward))
                if failed:
                    raise WarmupFailure(f'Physical failure during burn-in: clip={self.clip_index}, start={self.start_frame}, step={self.steps}')
        finally:
            self.recorder, self.reward_evaluator = recorder, evaluator
        return obs, info

    def step(self, action):
        obs, reward, failed, _, info = super().step(action)
        self.done = failed or self.steps >= BURNIN_STEPS+SCORED_STEPS
        return obs, reward, failed, self.done and not failed, info

    def snapshot(self):
        result = super().snapshot()
        result.update(burnin_transitions=self.burnin_transitions,
                      burnin_episodes=self.burnin_episodes, burnin_trace=copy.deepcopy(self.burnin_trace))
        return result

    def restore(self, saved):
        super().restore(saved)
        for key in ('burnin_transitions', 'burnin_episodes', 'burnin_trace'):
            setattr(self, key, copy.deepcopy(saved[key]))


def trace_row(env, info, reward):
    return [env.physical.time, info['q_m'], info['v_m_s'],
            info['q_ref_m'], info['v_ref_m_s'], *info['target'],
            *info['excitation'], *info['activation'], info['style_reward'], reward]


def make_model(dataset, lower_model, identity, *, reference=REFERENCE, n_steps=1024, n_epochs=10):
    env = SkillEnv(dataset, lower_model, identity, reference)
    model = SkillPPO(Policy, env, device='cpu', seed=0, learning_rate=3e-4,
        n_steps=n_steps, batch_size=min(128, n_steps), n_epochs=n_epochs,
        gamma=.99, gae_lambda=.95, clip_range=.2, ent_coef=.001, vf_coef=.5,
        max_grad_norm=.5, target_kl=.03, rollout_buffer_class=parent.baseline.PreciseBuffer,
        policy_kwargs=dict(optimizer_class=torch.optim.RMSprop,
            optimizer_kwargs=dict(alpha=.99, eps=1e-5, momentum=0., weight_decay=0.)))
    clip = dataset.records['train'][env.reference_index]
    model.bank_h = np.asarray([parent.real_history(clip, t) for t in range(1, 216)])
    model.bank_r = np.asarray([parent.reference(clip, t-1) for t in range(1, 216)])
    model.bank_near = np.asarray([parent.reference(clip, t) for t in range(1, 216)])
    model.single_reference = reference
    model.bind(env)
    return model, env


def contract(dataset, identity, reference=REFERENCE):
    result = parent.contract(dataset, identity)
    result.update(schema=SCHEMA, study='KS-SINGLE-BURNIN-01', version='1.0',
        single_reference=reference, motor_sampler='one native train clip, integer starts0..90',
        auxiliary_bank='frames1..215 of the same single clip',
        burnin=dict(steps=BURNIN_STEPS, period_s=.02, scored_steps=SCORED_STEPS,
                    training='sampled current policy, no PPO/GAE/D data',
                    evaluation='same mode as scored policy', reference='continuous',
                    failure='stop, never discard', budget='scored steps; physical burnin counted separately'),
        monitor='memorization: same clip starts0/90', motor_budget=CAP,
        initialization='fresh seed0, PPO-MUSCLE-1.0 phases')
    for path in (Path(previous.__file__), Path(__file__), ROOT/'scripts/train_kinematic_burnin.py',
                 ROOT/'docs/kinematic-skills-single-protocol.md',
                 ROOT/'docs/kinematic-skills-single-protocol-v1.1.md',
                 ROOT/'docs/kinematic-skills-burnin-protocol.md'):
        result['sources'][str(path.relative_to(ROOT))] = sha256(path)
    return json.loads(json.dumps(result))


def save(model, env, path):
    if model.single_reference != env.reference_name:
        raise ValueError('Single-reference checkpoint identity mismatch')
    path = Path(path)
    model.skill_contract = contract(env.dataset, env.lower_identity, env.reference_name)
    model.dataset_path = env.dataset.path
    vec = model.get_env()
    model.runtime_checkpoint = dict(environment=env.snapshot(), python_rng=random.getstate(),
        numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
        monitor_rewards=copy.deepcopy(vec.envs[0].rewards), seeds=vec._seeds, options=vec._options)
    temporary = path.with_name('.'+path.stem+'.writing.zip')
    model.save(temporary)
    metadata = dict(contract=model.skill_contract, dataset_path=env.dataset.path,
        steps=model.num_timesteps, checkpoint_sha256=sha256(temporary),
        policy_sha256=parameter_hash(model.policy), discriminator_sha256=parameter_hash(model.discriminator))
    sidecar = Path(str(temporary)+'.metadata.json')
    sidecar.write_text(json.dumps(metadata, indent=2)+'\n')
    os.replace(temporary, path)
    os.replace(sidecar, Path(str(path)+'.metadata.json'))


def load(path, lower_model, identity, *, resume=False):
    path = Path(path)
    meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    dataset = ServoDataset(meta['dataset_path'])
    reference = meta['contract']['single_reference']
    expected = contract(dataset, identity, reference)
    if meta['contract'] != expected or sha256(path) != meta['checkpoint_sha256']:
        raise ValueError('Single-reference checkpoint contract mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = SkillEnv(dataset, lower_model, identity, reference)
    model = SkillPPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.skill_contract != expected or model.single_reference != reference
            or model.num_timesteps != meta['steps']
            or parameter_hash(model.policy) != meta['policy_sha256']
            or parameter_hash(model.discriminator) != meta['discriminator_sha256']):
        raise ValueError('Single-reference checkpoint identity mismatch')
    saved = model.runtime_checkpoint
    env.restore(saved['environment'])
    if env.clip_index != env.reference_index:
        raise ValueError('Saved runtime points to another reference')
    vec = model.get_env()
    vec._seeds, vec._options = saved['seeds'], saved['options']
    vec.envs[0].needs_reset, vec.envs[0].rewards = env.done, saved['monitor_rewards']
    model.bind(env)
    model.install_exploration()
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta


@torch.no_grad()
def evaluate(model, dataset, lower_model, identity, *, starts=(0, 90), deterministic=True,
             seeds=(0,), samples=True, oracle=False):
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = SkillEnv(dataset, lower_model, identity, model.single_reference)
    env.reward_evaluator = model.style_reward
    def choose(obs):
        if not oracle:
            return model.predict(obs, deterministic=deterministic)[0]
        target = env.clip['pairs'][env.frame]
        action = .5+.5*(target-TARGET_CENTER)/TARGET_SCALE
        if np.any((action < 0) | (action > 1)):
            raise ValueError('Reference task outside unchanged action bounds')
        return action
    env.burnin_predictor = choose
    rows = []
    try:
        for seed in seeds:
            torch.manual_seed(seed)
            for start in starts:
                obs, _ = env.reset(seed=seed, options=dict(clip_index=env.reference_index, start_frame=start))
                trace = []
                while not env.done:
                    action = choose(obs)
                    obs, reward, _, _, info = env.step(action)
                    trace.append(trace_row(env, info, reward))
                a = np.asarray(trace)
                qr, vr = np.sqrt(np.mean((a[:, 1:3]-a[:, 3:5])**2, axis=0))
                span = float(np.ptp(a[:, 3])); moving = span >= .005
                gain = float(np.ptp(a[:, 1])/span) if moving else None
                corr = float(np.corrcoef(a[:, 1], a[:, 3])[0, 1]) if moving and a[:, 1].std() > 1e-12 else 0.
                failed = info['physical_failure']
                m = .5*(qr/.005)**2+.5*(vr/.01)**2+(100*(120-len(a))/120 if failed else 0)
                passed = not failed and qr <= .005 and vr <= .01 and (not moving or (.5 <= gain <= 1.5 and corr >= .5))
                rows.append(dict(name=env.clip['name'], start_frame=start, seed=seed,
                    failed=failed, passed=bool(passed), q_rmse_mm=float(1000*qr),
                    v_rmse_mm_s=float(1000*vr), M=float(m),
                    C50=float(.5*(qr/.005)**2+.5*(vr/.05)**2),
                    gain=gain, correlation=corr, burnin_samples=env.burnin_trace if samples else [],
                    scored_start_frame=start+BURNIN_STEPS, samples=trace if samples else []))
    finally:
        env.close()
        random.setstate(outer[0]); np.random.set_state(outer[1]); torch.set_rng_state(outer[2])
    return dict(split='single_reference_memorization_after_100ms_burnin', steps=model.num_timesteps,
        deterministic=deterministic, seeds=list(seeds), starts=list(starts), oracle=oracle,
        mean_profile_mse=float(np.mean([r['M'] for r in rows])),
        successes=sum(r['passed'] for r in rows), total=len(rows), failures=sum(r['failed'] for r in rows),
        q_rmse_mm=float(np.mean([r['q_rmse_mm'] for r in rows])),
        v_rmse_mm_s=float(np.mean([r['v_rmse_mm_s'] for r in rows])), cases=rows)
