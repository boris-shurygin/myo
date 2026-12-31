"""Matched GAE-lambda continuations with preserved native optimizer/runtime state."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from . import vertical_kinematic_skills_full_bank as parent

ROOT, sha256, parameter_hash = parent.ROOT, parent.sha256, parent.parameter_hash
ServoDataset, load_lower, SkillEnv, SkillPPO = parent.ServoDataset, parent.load_lower, parent.SkillEnv, parent.SkillPPO
Monitor, evaluate, evaluate_monitor = parent.Monitor, parent.evaluate, parent.evaluate_monitor
DiscriminatorFailure, RewardGateFailure = parent.DiscriminatorFailure, parent.RewardGateFailure
TARGET_CENTER, TARGET_SCALE = parent.TARGET_CENTER, parent.TARGET_SCALE
task_from_code = parent.task_from_code
SCHEMA = 'myo.kinematic_lambda.v1'
PARENT = ROOT/'runs/kinematic_skills/fullbank1/best.zip'
PARENT_SHA = 'daa43b46fe243818e7d80246582df12ba0dd41983942368836a2b21bf861327e'
PARENT_STEPS = 204800
CAP = 1048576
VARIANTS = {'lambda095': .95, 'lambda1': 1.}


def configure_lambda(model, variant):
    value = VARIANTS[variant]
    model.gae_lambda = value
    model.rollout_buffer.gae_lambda = value
    model.lambda_study = dict(variant=variant, gae_lambda=value, gamma=float(model.gamma),
                             parent_sha256=PARENT_SHA, parent_steps=PARENT_STEPS)


def validate_lambda(model):
    settings = model.lambda_study
    value = VARIANTS[settings['variant']]
    if not (settings['gae_lambda'] == model.gae_lambda == model.rollout_buffer.gae_lambda == value
            and settings['gamma'] == model.gamma == model.rollout_buffer.gamma == .99):
        raise ValueError('GAE lambda/gamma differs between metadata, model and rollout buffer')


def contract(dataset, identity, settings):
    result = parent.contract(dataset, identity)
    result.update(schema=SCHEMA, version='1.0', study='KS-LAMBDA-01',
                  parent_checkpoint_sha256=PARENT_SHA, gae=settings, budget_total=CAP)
    for path in (Path(__file__), ROOT/'scripts/train_kinematic_lambda.py',
                 ROOT/'docs/kinematic-skills-lambda-protocol.md'):
        result['sources'][str(path.relative_to(ROOT))] = sha256(path)
    return json.loads(json.dumps(result))


def save(model, env, path):
    validate_lambda(model)
    path = Path(path)
    vec = model.get_env()
    model.skill_contract = contract(env.dataset, env.lower_identity, model.lambda_study)
    model.dataset_path = env.dataset.path
    model.runtime_checkpoint = dict(environment=env.snapshot(), python_rng=random.getstate(),
        numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
        monitor_rewards=copy.deepcopy(vec.envs[0].rewards), seeds=vec._seeds, options=vec._options)
    temporary = path.with_name('.'+path.stem+'.writing.zip')
    model.save(temporary)
    sidecar = Path(str(temporary)+'.metadata.json')
    sidecar.write_text(json.dumps(dict(contract=model.skill_contract, gae=model.lambda_study,
        dataset_path=env.dataset.path, steps=model.num_timesteps, checkpoint_sha256=sha256(temporary),
        policy_sha256=parameter_hash(model.policy), discriminator_sha256=parameter_hash(model.discriminator)), indent=2)+'\n')
    os.replace(temporary, path)
    os.replace(sidecar, Path(str(path)+'.metadata.json'))


def load(path, lower_model, identity, *, resume=False):
    path = Path(path)
    meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    dataset = ServoDataset(meta['dataset_path'])
    expected = contract(dataset, identity, meta['gae'])
    if meta['contract'] != expected or sha256(path) != meta['checkpoint_sha256']:
        raise ValueError('Lambda study checkpoint contract mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = SkillEnv(dataset, lower_model, identity)
    model = SkillPPO.load(path, env=env, device='cpu', force_reset=False)
    validate_lambda(model)
    if (model.skill_contract != expected or model.lambda_study != meta['gae']
            or parameter_hash(model.policy) != meta['policy_sha256']
            or parameter_hash(model.discriminator) != meta['discriminator_sha256']):
        raise ValueError('Lambda study checkpoint identity mismatch')
    saved = model.runtime_checkpoint
    env.restore(saved['environment'])
    vec = model.get_env()
    vec._seeds, vec._options = saved['seeds'], saved['options']
    vec.envs[0].needs_reset, vec.envs[0].rewards = env.done, saved['monitor_rewards']
    model.bind(env)
    model.install_exploration()
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta
