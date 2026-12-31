"""ADS03: the same pointwise acceleration residual in PPO reward and QA."""
from __future__ import annotations

import copy
from contextlib import contextmanager
import hashlib
from pathlib import Path

import numpy as np

from . import vertical_direct_acceleration as parent
from . import direct_acceleration_manifest as manifest

SCHEMA = 'myo.acceleration_pointwise.v1'
FLOOR = .03
LIMIT = .3
METRIC = dict(kind='pointwise_relative_acceleration',floor_m_s2=FLOOR,limit=LIMIT)
PROTOCOL = copy.deepcopy(parent.PROTOCOL)
PROTOCOL.update(study='ACC-POINTWISE-03',version='1.0',run_id='ADS03',
    reward='-((actual-reference)/max(abs(reference),.03))^2; prep0; failure-10',
    selection='physical failures then macro mean pointwise squared residual; earliest tie',
    success='all mean cases sqrt(mean(pointwise squared residual))<=.3; no failures',
    normalization=METRIC,
    changed_factor='aligned pointwise normalization of reward, metric, selection and acceptance')
baseline = parent.baseline
_parent_contract = parent.contract
_parent_env = parent.DirectEnv
DT, PREP = parent.DT, parent.PREP


def residual(actual, reference):
    return (np.asarray(actual)-np.asarray(reference))/np.maximum(np.abs(reference),FLOOR)


class DirectEnv(_parent_env):
    def step(self, action):
        obs,_,done,truncated,info = super().step(action)
        value = float(residual(info['acceleration_m_s2'],info['target_acceleration_m_s2']))
        info['normalized_acceleration_error'] = value
        reward = -value**2 if info['scored'] else 0.
        return obs,float(reward-10*info['physical_failure']),done,truncated,info

    def snapshot(self):
        return dict(super().snapshot(),acceleration_normalization=copy.deepcopy(METRIC))

    def restore(self, saved):
        if saved.get('acceleration_normalization')!=METRIC:
            raise ValueError('Pointwise acceleration normalization mismatch')
        super().restore(saved)


def rescore(panel):
    """Score recorded physical intervals; never use return, terminal q or v."""
    result = copy.deepcopy(panel)
    for row in result['cases']:
        samples = np.asarray(row['samples'],dtype=float)
        scored = samples[:,0]>=PREP-1e-9
        actual,reference = samples[scored,1],samples[scored,2]
        values = residual(actual,reference)
        row['legacy_profile_mse'] = row['mse']
        row['legacy_profile_nrmse'] = row['nrmse']
        row['mse'] = float(np.mean(values**2)) if len(values) else 1e12
        row['nrmse'] = float(np.sqrt(row['mse']))
        row['passed'] = bool(not row['failed'] and row['nrmse']<=LIMIT)
        row['zero_acceleration_nrmse'] = float(np.sqrt(np.mean(residual(np.zeros_like(reference),reference)**2)))
    result.update(mean_profile_mse=float(np.mean([r['mse'] for r in result['cases']])),
        successes=sum(r['passed'] for r in result['cases']),normalization=copy.deepcopy(METRIC))
    return result


@contextmanager
def _runtime():
    # The historical factory is synchronous. Restore it even on a failed load.
    old_contract,old_env = parent.contract,parent.DirectEnv
    parent.contract,parent.DirectEnv = contract,DirectEnv
    try:
        yield
    finally:
        parent.contract,parent.DirectEnv = old_contract,old_env


def evaluate(model, stage, split='validation', *, deterministic=True, seeds=(0,)):
    with _runtime():
        panel = parent.evaluate(model,stage,split,deterministic=deterministic,seeds=seeds)
    return rescore(panel)


def make_model(predictor, identity, **kwargs):
    with _runtime():
        return parent.make_model(predictor,identity,**kwargs)


def contract(identity):
    result = _parent_contract(identity)
    result.update(schema=SCHEMA,protocol=PROTOCOL,normalization=METRIC,versions=manifest.versions())
    root = Path(__file__).parents[2]
    paths = [Path(__file__),root/'scripts/train_acceleration_pointwise.py',
        root/'scripts/train_direct_acceleration_bank.py',root/'src/myo/direct_acceleration_manifest.py']
    paths += [root/'src/myo'/f'{name}.py' for name in (
        'vertical_acceleration_calm','vertical_acceleration_protocol','shared_vertical',
        'train_vertical_hierarchy','train_vertical_ppo','body_predictor','fatigue')]
    result['sources'].update({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    plant = parent.VerticalMuscles(parent.VerticalConfig(variant=4))
    result['observation_names'] = plant.contract()['state_names']+[
        'previous_excitation/upper','previous_excitation/lower',
        'reference_mean_acceleration_0_20ms/.1','reference_mean_acceleration_40_60ms/.1',
        'reference_mean_acceleration_80_100ms/.1']
    result['observation_offsets'] = [0.,0.,.48,.48,*([.5]*8),0.,0.,0.]
    result['observation_scales'] = [.1,.5,.1,.1,*([.5]*8),.1,.1,.1]
    result['observation_arithmetic'] = 'state[0:10] float32 before normalization; previous/goals float64; final float32'
    return result


def save(model, env, path):
    with _runtime():
        parent.save(model,env,path)


def load(path, *, resume=False):
    with _runtime():
        return parent.load(path,resume=resume)
