"""One-reference PPO over the unchanged frozen generalized muscle servo."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import random

import gymnasium as gym
import numpy as np
import torch

from . import vertical_kinematic_skills_direct as parent

ROOT, sha256, parameter_hash = parent.ROOT, parent.sha256, parent.parameter_hash
ServoDataset, load_lower = parent.ServoDataset, parent.load_lower
Policy = parent.Policy
Monitor, configure_phase = parent.Monitor, parent.configure_phase
DiscriminatorFailure, RewardGateFailure = parent.DiscriminatorFailure, parent.RewardGateFailure
TARGET_CENTER, TARGET_SCALE = parent.TARGET_CENTER, parent.TARGET_SCALE
SCHEMA = 'myo.kinematic_single.v1.1'
REFERENCE = 'train_sine_1'
CAP = 1048576


class SkillPPO(parent.SkillPPO):
    @torch.no_grad()
    def discriminator_quality(self):
        ids = torch.arange(4, len(self.bank_r), 5)
        h, r = torch.as_tensor(self.bank_h[ids]), torch.as_tensor(self.bank_r[ids])
        count = int(((h-h.roll(53, 0)).square().mean(-1) > .05).sum())
        if count:
            return dict(super().discriminator_quality(), wrong_pairs=count, wrong_qa='applicable')
        z = self.policy.mlp_extractor.encoder(r)
        positive = self.discriminator(h, z)
        accuracy = float((positive > 0).double().mean())
        reward = float((1-.25*(positive-1).square()).clamp_min(0).mean())
        ready = accuracy >= .7 and reward >= .65
        ratios = [accuracy/.7, reward/.65]
        result = dict(real_accuracy=accuracy, real_reward=reward, wrong_pairs=0,
            wrong_qa='not_applicable', wrong_accuracy=None, margin=None)
        if not self.bootstrap_done and self.pending_h:
            audit = self.physical_bootstrap_audit(np.asarray(self.pending_h), np.asarray(self.pending_r))
            result['physical_reward_audit'] = audit
            ready = ready and audit['passed']
            ratios += [audit['native_ranked_better_fraction']/.6, audit['reward_margin']/.02, audit['pairs']/32]
        result.update(ready=bool(ready), score=float(np.clip(min(ratios), 0, 1)))
        return result


class SkillEnv(parent.SkillEnv):
    def __init__(self, dataset, lower_model, identity, reference=REFERENCE):
        super().__init__(dataset, lower_model, identity)
        self.reference_name = reference
        self.reference_index = next(i for i, c in enumerate(dataset.records['train']) if c['name'] == reference)

    def reset(self, *, seed=None, options=None):
        if options is None:
            gym.Env.reset(self, seed=seed)
            options = dict(clip_index=self.reference_index, start_frame=int(self.np_random.integers(0, 91)))
            seed = None  # The RNG was already seeded before drawing the start.
        if options['clip_index'] != self.reference_index:
            raise ValueError('Single-reference study cannot select another clip')
        return super().reset(seed=seed, options=options)


def make_model(dataset, lower_model, identity, *, reference=REFERENCE, n_steps=1024, n_epochs=10):
    env = SkillEnv(dataset, lower_model, identity, reference)
    model = SkillPPO(Policy, env, device='cpu', seed=0, learning_rate=3e-4,
        n_steps=n_steps, batch_size=min(128, n_steps), n_epochs=n_epochs,
        gamma=.99, gae_lambda=.95, clip_range=.2, ent_coef=.001, vf_coef=.5,
        max_grad_norm=.5, target_kl=.03, rollout_buffer_class=parent.baseline.PreciseBuffer,
        policy_kwargs=dict(optimizer_class=torch.optim.RMSprop,
            optimizer_kwargs=dict(alpha=.99, eps=1e-5, momentum=0., weight_decay=0.)))
    clip = dataset.records['train'][env.reference_index]
    model.bank_h = np.asarray([parent.real_history(clip, t) for t in range(1, 211)])
    model.bank_r = np.asarray([parent.reference(clip, t-1) for t in range(1, 211)])
    model.bank_near = np.asarray([parent.reference(clip, t) for t in range(1, 211)])
    model.single_reference = reference
    model.bind(env)
    return model, env


def contract(dataset, identity, reference=REFERENCE):
    result = parent.contract(dataset, identity)
    result.update(schema=SCHEMA, study='KS-SINGLE-01', version='1.1',
        single_reference=reference, motor_sampler='one native train clip, integer starts0..90',
        auxiliary_bank='frames1..210 of the same single clip',
        monitor='memorization: same clip starts0/90', motor_budget=CAP,
        initialization='fresh seed0, PPO-MUSCLE-1.0 phases')
    for path in (Path(__file__), ROOT/'scripts/train_kinematic_single.py',
                 ROOT/'docs/kinematic-skills-single-protocol.md',
                 ROOT/'docs/kinematic-skills-single-protocol-v1.1.md'):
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
    rows = []
    try:
        for seed in seeds:
            torch.manual_seed(seed)
            for start in starts:
                obs, _ = env.reset(seed=seed, options=dict(clip_index=env.reference_index, start_frame=start))
                trace = []
                while not env.done:
                    if oracle:
                        target = env.clip['pairs'][env.frame]
                        action = .5+.5*(target-TARGET_CENTER)/TARGET_SCALE
                        if np.any((action < 0) | (action > 1)):
                            raise ValueError('Reference task outside unchanged action bounds')
                    else:
                        action, _ = model.predict(obs, deterministic=deterministic)
                    obs, reward, _, _, info = env.step(action)
                    trace.append([env.physical.time, info['q_m'], info['v_m_s'],
                        info['q_ref_m'], info['v_ref_m_s'], *info['target'],
                        *info['excitation'], *info['activation'], info['style_reward'], reward])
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
                    gain=gain, correlation=corr, samples=trace if samples else []))
    finally:
        env.close()
        random.setstate(outer[0]); np.random.set_state(outer[1]); torch.set_rng_state(outer[2])
    return dict(split='single_reference_memorization', steps=model.num_timesteps,
        deterministic=deterministic, seeds=list(seeds), starts=list(starts), oracle=oracle,
        mean_profile_mse=float(np.mean([r['M'] for r in rows])),
        successes=sum(r['passed'] for r in rows), total=len(rows), failures=sum(r['failed'] for r in rows),
        q_rmse_mm=float(np.mean([r['q_rmse_mm'] for r in rows])),
        v_rmse_mm_s=float(np.mean([r['v_rmse_mm_s'] for r in rows])), cases=rows)
