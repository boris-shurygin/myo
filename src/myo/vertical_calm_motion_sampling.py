"""Keep task mass but concentrate reference clips on the moving part of each task."""
import copy
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from .vertical_calm import SCALES, contract
from .vertical_calm_coverage import CoverageSettings, reference_cache
from .vertical_calm_exploration import ExplorationSettings, exploration_contract
from .vertical_calm_gate import gate_contract
from .vertical_calm_stationary import (StationaryEnv, StationaryPPO, StationarySettings,
    stationary_contract, transfer_stationary, save_stationary)
from .vertical_motion_ppo import parameter_hash


@lru_cache(maxsize=2)
def motion_bank(expanded):
    original = reference_cache(expanded)
    bank = dict(original)
    activity = (abs(original['clips'].reshape(-1,21,2)[:,:,1]*SCALES[1]) > .001).mean(-1)
    activity = activity.reshape(-1,21)
    weights = original['weights'].reshape(-1,21).copy()
    for i, row in enumerate(activity):
        keep = row >= .9*row.max() if row.max() else np.ones(21,dtype=bool)
        mass = weights[i].sum()
        weights[i] *= keep
        weights[i] *= mass/weights[i].sum()
    bank['weights'] = weights.ravel()
    bank['sampling_sha256'] = hashlib.sha256(bank['weights'].tobytes()).hexdigest()
    return bank


def sampling_contract(expanded):
    bank = motion_bank(expanded)
    return dict(schema='myo.calm_motion_sampling.v1',
        clip_selection='within each task: fraction |v|>1mm/s >= .9*task maximum; task/family mass preserved',
        matching_priors='same weights for generator, D real and E regularizer',
        normalization='parent frozen train normalization; unchanged R1 coordinates',
        initial_state='new episode; native equilibrium at selected clip initial q, actual v=0',
        replay='cleared at curriculum transfer; weights and both optimizer states preserved',
        prior_sha256=bank['sampling_sha256'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


class MotionSamplingEnv(StationaryEnv):
    def __init__(self, coverage, exploration):
        super().__init__(coverage, exploration, StationarySettings(False))
        self.bank = motion_bank(coverage.expanded)

    def _condition(self):
        if self.tracking:
            return super()._condition()
        index = int(self.np_random.choice(len(self.bank['clips']),p=self.bank['weights']))
        self.condition = self.bank['clips'][index].copy()
        if self._initializing:
            self.motion = self.bank['tasks'][index//21]
            self.physical.reset(float(self.condition[0]*SCALES[0]))
            self.previous = self.physical.excitation.copy()
            self.history[:] = np.array([self.physical.position,self.physical.velocity])/SCALES
        self.next_switch = round(self.physical.time/.02)+int(self.np_random.integers(50,151))

    def contract(self):
        return {**super().contract(), 'schema':'myo.vertical_calm_motion_sampling.v1',
                'motion_sampling':sampling_contract(self.coverage_settings.expanded),
                'initial_reference':'weighted selected train clip, may have nonzero desired v; actual native v=0',
                'reset':'native equilibrium at selected first reference q; muscle/activation/FIFO/history consistent'}


class MotionSamplingPPO(StationaryPPO):
    def _setup_model(self):
        super()._setup_model()
        self._reference_cache = motion_bank(self.coverage_settings.expanded)


def transfer_motion_sampling(model, old):
    env = transfer_stationary(model, old, StationarySettings(False))
    saved = env.snapshot()
    new = MotionSamplingEnv(model.coverage_settings,model.exploration_settings)
    new.restore(saved)
    new.done = True
    model.__class__ = MotionSamplingPPO
    model._reference_cache = motion_bank(model.coverage_settings.expanded)
    model.replay_history = np.empty((0,20),dtype=np.float32)
    model.replay_reference = np.empty((0,42),dtype=np.float32)
    model.pending_history=[];model.pending_reference=[]
    model.set_env(new,force_reset=True);model.bind(new)
    env.close()
    return new


def save_motion_sampling(model,env,path):
    save_stationary(model,env,path)
    p=Path(str(path)+'.metadata.json')
    meta=json.loads(p.read_text())
    meta['motion_sampling_training']=sampling_contract(model.coverage_settings.expanded)
    p.write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')


def load_motion_sampling(path,*,resume=False):
    path=Path(path);meta=json.loads(Path(str(path)+'.metadata.json').read_text())
    cfg=meta['exploration_training']
    coverage=CoverageSettings(**cfg['coverage']['settings'])
    env=MotionSamplingEnv(coverage,ExplorationSettings(**cfg['settings']))
    expected=contract(env,meta['contract']['predictor_identity'])
    if (meta['contract']!=expected or meta['motion_sampling_training']!=sampling_contract(coverage.expanded)
            or meta['stationary_training']!=stationary_contract(StationarySettings(False))
            or meta['gate_training']!=gate_contract()
            or hashlib.sha256(path.read_bytes()).hexdigest()!=meta['checkpoint_sha256']):
        raise ValueError('Motion-sampling checkpoint contract mismatch')
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    model=MotionSamplingPPO.load(path,env=env,device='cpu',force_reset=False)
    if (model.calm_contract!=expected or exploration_contract(model)!=cfg
            or model.stationary_settings!=StationarySettings(False)
            or model.num_timesteps!=meta['trained_steps']
            or parameter_hash(model.policy)!=meta['policy_weights_sha256']
            or parameter_hash(model.discriminator)!=meta['discriminator_weights_sha256']):
        raise ValueError('Motion-sampling runtime identity mismatch')
    saved=model.runtime_checkpoint;env.restore(saved['environment']);model.bind(env)
    vector=model.get_env()
    vector._seeds=copy.deepcopy(model.vector_reset_queue['seeds'])
    vector._options=copy.deepcopy(model.vector_reset_queue['options'])
    vector.envs[0].needs_reset=env.done;vector.envs[0].rewards=saved['monitor_rewards']
    rng=(saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model,env,meta
