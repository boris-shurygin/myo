"""Sequential DummyVecEnv CALM collection with complete per-environment resume."""
import copy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from .vertical_calm import CalmCallback,contract
from .vertical_calm_coverage import CoverageSettings
from .vertical_calm_exploration import ExplorationSettings,exploration_contract
from .vertical_calm_gate import CalibratedGateEnv,CalibratedGatePPO,gate_contract
from .vertical_motion_ppo import parameter_hash


def make_vector(coverage,exploration,n_envs):
    wrappers=[]
    for rank in range(n_envs):
        env=CalibratedGateEnv(coverage,exploration)
        env.reset(seed=rank)  # Valid Task/muscle state even before the first VecEnv reset.
        wrappers.append(Monitor(env))
    return DummyVecEnv([lambda w=w:w for w in wrappers])


def bind_vector(model):
    for wrapper in model.get_env().envs:model.bind(wrapper.unwrapped)


class VectorCallback(CalmCallback):
    def _on_step(self):
        # Include terminal histories from every environment before auto-reset.
        for info in self.locals['infos']:
            self.model.pending_history.append(info['amp_history'].copy())
            self.model.pending_reference.append(info['amp_reference'].copy())
        return True


def vector_contract(model):
    env=model.get_env().envs[0].unwrapped
    return dict(schema='myo.vertical_calm_vector.v1',native=contract(env,model.predictor_identity),
        predictor_identity=model.predictor_identity,
        n_envs=model.n_envs,n_steps=model.n_steps,transitions_per_rollout=model.n_envs*model.n_steps,
        batch_size=model.batch_size,n_epochs=model.n_epochs,gamma=model.gamma,gae_lambda=model.gae_lambda,
        execution='sequential DummyVecEnv in one process/thread; native motor20ms,delay40ms',
        reset='fresh native episodes, VecEnv seed queue base model.seed + rank; both1/16 arms fresh',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def transfer_vector(model,old,n_envs,total_rollout=1024):
    if n_envs<1 or total_rollout%n_envs:raise ValueError('Vector count must divide rollout')
    before=parameter_hash(model.policy),parameter_hash(model.discriminator)
    vector=make_vector(model.coverage_settings,model.exploration_settings,n_envs)
    model.__class__=CalibratedGatePPO
    model.n_envs=n_envs;model.n_steps=total_rollout//n_envs
    model.set_env(vector,force_reset=True)
    model._last_episode_starts=np.ones(n_envs,dtype=bool)
    model.rollout_buffer=RolloutBuffer(model.n_steps,model.observation_space,model.action_space,
        device=model.device,gae_lambda=model.gae_lambda,gamma=model.gamma,n_envs=n_envs)
    model.ep_info_buffer=None
    vector.seed(int(model.seed or 0))
    bind_vector(model)
    assert before==(parameter_hash(model.policy),parameter_hash(model.discriminator))
    old.close()


def save_vector(model,path):
    path=Path(path);vector=model.get_env()
    model.calm_contract=vector_contract(model)
    model.runtime_checkpoint=dict(environments=[w.unwrapped.snapshot() for w in vector.envs],
        monitor_rewards=[copy.deepcopy(w.rewards) for w in vector.envs],
        monitor_needs_reset=[w.needs_reset for w in vector.envs],
        seeds=copy.deepcopy(vector._seeds),options=copy.deepcopy(vector._options),
        python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state())
    model.save(path)
    metadata=dict(contract=model.calm_contract,trained_steps=model.num_timesteps,
        exploration_training=exploration_contract(model),gate_training=gate_contract(),
        checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        policy_weights_sha256=parameter_hash(model.policy),discriminator_weights_sha256=parameter_hash(model.discriminator))
    Path(str(path)+'.metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')


def load_vector(path,*,resume=False):
    path=Path(path);meta=json.loads(Path(str(path)+'.metadata.json').read_text())
    cfg=meta['exploration_training'];saved_contract=meta['contract']
    if (saved_contract['schema']!='myo.vertical_calm_vector.v1'
            or saved_contract['source_sha256']!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            or meta['gate_training']!=gate_contract()
            or hashlib.sha256(path.read_bytes()).hexdigest()!=meta['checkpoint_sha256']):
        raise ValueError('Vector checkpoint contract mismatch')
    vector=make_vector(CoverageSettings(**cfg['coverage']['settings']),
        ExplorationSettings(**cfg['settings']),saved_contract['n_envs'])
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    model=CalibratedGatePPO.load(path,env=vector,device='cpu',force_reset=False)
    if (model.calm_contract!=vector_contract(model) or model.calm_contract!=saved_contract
            or exploration_contract(model)!=cfg or model.num_timesteps!=meta['trained_steps']
            or parameter_hash(model.policy)!=meta['policy_weights_sha256']
            or parameter_hash(model.discriminator)!=meta['discriminator_weights_sha256']):
        raise ValueError('Vector runtime identity mismatch')
    saved=model.runtime_checkpoint
    if len(saved['environments'])!=model.n_envs:raise ValueError('Missing vector runtime states')
    for i,wrapper in enumerate(vector.envs):
        wrapper.unwrapped.restore(saved['environments'][i])
        wrapper.rewards=copy.deepcopy(saved['monitor_rewards'][i])
        wrapper.needs_reset=saved['monitor_needs_reset'][i]
    vector._seeds=copy.deepcopy(saved['seeds']);vector._options=copy.deepcopy(saved['options'])
    bind_vector(model)
    rng=(saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model,meta
