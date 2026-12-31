"""Continue direct skills with train+validation monitoring; motor PPO unchanged."""
from __future__ import annotations

import copy
from dataclasses import asdict
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from . import vertical_kinematic_skills_direct as parent

ROOT, sha256, parameter_hash = parent.ROOT, parent.sha256, parent.parameter_hash
SCHEMA = 'myo.kinematic_skills_full_bank.v1'
PARENT_SHA = '201d43c4aed56880c2a51298098becc7d49a030e0afe478ecb7689a9f1596ac2'
PARENT_STEPS = 204800
ServoDataset, load_lower = parent.ServoDataset, parent.load_lower
Monitor, configure_phase = parent.Monitor, parent.configure_phase
DiscriminatorFailure, RewardGateFailure = parent.DiscriminatorFailure, parent.RewardGateFailure
SkillPPO, Policy, SkillEnv = parent.SkillPPO, parent.Policy, parent.SkillEnv
make_model, evaluate = parent.make_model, parent.evaluate
TARGET_CENTER, TARGET_SCALE = parent.TARGET_CENTER, parent.TARGET_SCALE
reference, real_history, task_from_code = parent.reference, parent.real_history, parent.task_from_code


def combine_panels(train, validation):
    if (train['split'], validation['split']) != ('train', 'validation'):
        raise ValueError('Monitor must combine train and validation only')
    for key in ('steps', 'deterministic', 'seeds'):
        if train[key] != validation[key]:
            raise ValueError(f'Incompatible monitor panels: {key}')
    total = train['total']+validation['total']
    result = dict(split='train_validation', steps=train['steps'],
                  deterministic=train['deterministic'], seeds=train['seeds'], total=total,
                  successes=train['successes']+validation['successes'],
                  failures=train['failures']+validation['failures'])
    for metric in ('mean_profile_mse', 'q_rmse_mm', 'v_rmse_mm_s'):
        result[metric] = (train[metric]*train['total']+validation[metric]*validation['total'])/total
    result['components'] = {panel['split']: {k: v for k, v in panel.items() if k != 'cases'}
                            for panel in (train, validation)}
    result['cases'] = [dict(row, split=panel['split']) for panel in (train, validation)
                       for row in panel['cases']]
    return result


def evaluate_monitor(model, dataset, lower_model, identity):
    return combine_panels(evaluate(model, dataset, lower_model, identity, 'train'),
                          evaluate(model, dataset, lower_model, identity, 'validation'))


def promote_study(model, panel, metadata):
    if metadata['checkpoint_sha256'] != PARENT_SHA or model.num_timesteps != PARENT_STEPS:
        raise ValueError('Continuation requires registered last204800 parent')
    if panel['steps'] != PARENT_STEPS or panel['split'] != 'train_validation' or panel['total'] != 32:
        raise ValueError('Full initial panel required before metric migration')
    ancestor = copy.deepcopy(model.study)
    if ancestor['stop_reason'] != 'success' or ancestor['monitor']['phase'] != 'post_probe':
        raise ValueError('Unexpected parent study state')
    model.ancestor_study = ancestor
    monitor = Monitor(**ancestor['monitor'])
    monitor.anchor, monitor.stale, monitor.confirmations = panel['mean_profile_mse'], 0, 0
    model.study = copy.deepcopy(ancestor)
    model.study.update(status='running', stop_reason=None,
        start_steps=PARENT_STEPS, best_rank=[panel['failures'], panel['mean_profile_mse']],
        best_steps=PARENT_STEPS, monitor=asdict(monitor),
        parent_checkpoint_sha256=PARENT_SHA, parent_elapsed_s=ancestor['elapsed_s'])
    model.study['events'].append(dict(kind='monitor_scope_revision', steps=PARENT_STEPS,
        from_scope='validation8', to_scope='train24_validation8',
        old_monitor=ancestor['monitor'], new_monitor=asdict(monitor)))


def contract(dataset, identity):
    result = parent.contract(dataset, identity)
    result.update(schema=SCHEMA, version='1.1', monitor_scope='macro train24+validation8',
                  parent_checkpoint_sha256=PARENT_SHA, continuation_start_steps=PARENT_STEPS)
    for path in (Path(__file__), ROOT/'scripts/train_vertical_kinematic_skills_full_bank.py',
                 ROOT/'docs/kinematic-skills-full-bank-protocol.md'):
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
        raise ValueError('Full-bank kinematic skills checkpoint contract mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = SkillEnv(dataset, lower_model, identity)
    model = SkillPPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.skill_contract != expected or parameter_hash(model.policy) != meta['policy_sha256']
            or parameter_hash(model.discriminator) != meta['discriminator_sha256']):
        raise ValueError('Full-bank kinematic skills checkpoint identity mismatch')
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
