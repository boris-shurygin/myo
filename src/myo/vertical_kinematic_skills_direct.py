"""Matched KSC1 control: direct q/v reward, conditional D remains an observer."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from . import vertical_kinematic_skills as baseline

ROOT, sha256, parameter_hash = baseline.ROOT, baseline.sha256, baseline.parameter_hash
SCHEMA = 'myo.kinematic_skills_direct.v1'
ServoDataset, load_lower = baseline.ServoDataset, baseline.load_lower
Monitor, configure_phase = baseline.Monitor, baseline.configure_phase
DiscriminatorFailure, RewardGateFailure = baseline.DiscriminatorFailure, baseline.RewardGateFailure
SkillPPO, Policy = baseline.SkillPPO, baseline.Policy
reference, real_history = baseline.reference, baseline.real_history
task_from_code = baseline.task_from_code
TARGET_CENTER, TARGET_SCALE = baseline.TARGET_CENTER, baseline.TARGET_SCALE
REWARD = dict(q_scale_m=.005, v_scale_m_s=.05, cost_clip=25., failure_penalty=10.)


class SkillEnv(baseline.SkillEnv):
    def step(self, action):
        obs, _, terminated, truncated, info = super().step(action)
        q_error = info['q_m']-info['q_ref_m']
        v_error = info['v_m_s']-info['v_ref_m_s']
        cost = float(.5*(q_error/REWARD['q_scale_m'])**2+.5*(v_error/REWARD['v_scale_m_s'])**2)
        reward = 1-min(cost, REWARD['cost_clip'])-REWARD['failure_penalty']*info['physical_failure']
        info.update(tracking_reward_cost=cost, tracking_reward=float(reward))
        return obs, float(reward), terminated, truncated, info


def make_model(dataset, lower_model, identity, *, n_steps=1024, n_epochs=10):
    env = SkillEnv(dataset, lower_model, identity)
    model = SkillPPO(Policy, env, device='cpu', seed=0, learning_rate=3e-4, n_steps=n_steps,
        batch_size=min(128, n_steps), n_epochs=n_epochs, gamma=.99, gae_lambda=.95, clip_range=.2,
        ent_coef=.001, vf_coef=.5, max_grad_norm=.5, target_kl=.03,
        rollout_buffer_class=baseline.PreciseBuffer,
        policy_kwargs=dict(optimizer_class=torch.optim.RMSprop,
            optimizer_kwargs=dict(alpha=.99, eps=1e-5, momentum=0., weight_decay=0.)))
    h, r, near = [], [], []
    for clip in dataset.records['train']:
        for frame in range(1, 211):
            h.append(real_history(clip, frame))
            r.append(reference(clip, frame-1))
            near.append(reference(clip, frame))
    model.bank_h, model.bank_r, model.bank_near = np.asarray(h), np.asarray(r), np.asarray(near)
    model.bind(env)
    return model, env


# Physical evaluation intentionally remains identical to KSC1, including its
# fixed 5 mm / 10 mm_s metric and diagnostic raw D reward in stored traces.
evaluate = baseline.evaluate


def contract(dataset, identity):
    result = baseline.contract(dataset, identity)
    result.update(schema=SCHEMA, motor_reward=dict(source='direct_tracking', **REWARD),
                  observer_discriminator=True, study='SKILL-KINEMATIC-DIRECT-01', version='1.0')
    for path in (Path(__file__), ROOT/'scripts/train_vertical_kinematic_skills_direct.py',
                 ROOT/'docs/kinematic-skills-direct-protocol.md'):
        result['sources'][str(path.relative_to(ROOT))] = sha256(path)
    return json.loads(json.dumps(result))


def save(model, env, path):
    path = Path(path)
    vec = model.get_env()
    model.skill_contract = contract(env.dataset, env.lower_identity)
    model.dataset_path = env.dataset.path
    model.runtime_checkpoint = dict(environment=env.snapshot(), python_rng=random.getstate(),
        numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
        monitor_rewards=copy.deepcopy(vec.envs[0].rewards), seeds=vec._seeds, options=vec._options)
    temporary = path.with_name('.'+path.stem+'.writing.zip')
    model.save(temporary)
    sidecar = Path(str(temporary)+'.metadata.json')
    sidecar.write_text(json.dumps(dict(contract=model.skill_contract, dataset_path=env.dataset.path,
        steps=model.num_timesteps, checkpoint_sha256=sha256(temporary),
        policy_sha256=parameter_hash(model.policy), discriminator_sha256=parameter_hash(model.discriminator)),
        indent=2)+'\n')
    os.replace(temporary, path)
    os.replace(sidecar, Path(str(path)+'.metadata.json'))


def load(path, lower_model, identity, *, resume=False):
    path = Path(path)
    meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    dataset = ServoDataset(meta['dataset_path'])
    expected = contract(dataset, identity)
    if meta['contract'] != expected or sha256(path) != meta['checkpoint_sha256']:
        raise ValueError('Direct kinematic skills checkpoint contract mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = SkillEnv(dataset, lower_model, identity)
    model = SkillPPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.skill_contract != expected or parameter_hash(model.policy) != meta['policy_sha256']
            or parameter_hash(model.discriminator) != meta['discriminator_sha256']):
        raise ValueError('Direct kinematic skills checkpoint identity mismatch')
    saved = model.runtime_checkpoint
    env.restore(saved['environment'])
    vec = model.get_env()
    vec._seeds, vec._options = saved['seeds'], saved['options']
    vec.envs[0].needs_reset, vec.envs[0].rewards = env.done, saved['monitor_rewards']
    model.bind(env)
    model.install_exploration()
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0])
    np.random.set_state(rng[1])
    torch.set_rng_state(rng[2])
    return model, env, meta
