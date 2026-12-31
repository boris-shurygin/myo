"""Sanity ablation: expose known acceleration-goal previews without new information."""
import copy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from . import vertical_acceleration_native_single as base
from . import vertical_acceleration_calm as core
from .shared_vertical import mlp
from .train_vertical_ppo import write_json
from .vertical_motion_ppo import parameter_hash

SCHEMA='myo.acceleration_native_preview.v1'
OFFSETS_S=(0.,.04,.08)
AccelerationEnv=base.AccelerationEnv
NativePPO=base.NativePPO
skills,witness,metrics,evaluate=base.skills,base.witness,base.metrics,base.evaluate


def preview(observations):
    """Use ONLY the commanded reference and clock, never a future plant state."""
    phase=observations[:,12:13]+observations[:,13:14]*observations.new_tensor(OFFSETS_S)
    x=(phase*100).clamp(0,100);lo=x.floor().long();hi=(lo+1).clamp(max=100)
    ref=observations[:,14:]
    result=ref.gather(1,lo)+(ref.gather(1,hi)-ref.gather(1,lo))*(x-lo)
    return result*((phase>=0)&(phase<1))


class PreviewExtractor(core.AccelerationExtractor):
    def __init__(self):
        super().__init__()
        self.actor_private=mlp(25,(128,128))
        self.critic_private=mlp(25,(128,128))

    def actor_from_code(self,state_and_phase,code,command_preview=None):
        if command_preview is None:
            raise ValueError('This sanity interface requires explicit known goal previews')
        with torch.no_grad():physical=self.predictor(state_and_phase[:,:8])
        private=self.actor_private(torch.cat((state_and_phase,code,command_preview),-1))
        return self.policy_net(torch.cat((private,physical),-1))

    def forward_actor(self,x):
        return self.actor_from_code(x[:,:14],self.encode(x),preview(x))

    def forward_critic(self,x):
        with torch.no_grad():physical=self.predictor(x[:,:8]);z=self.encode(x)
        private=self.critic_private(torch.cat((x[:,:14],z,preview(x)),-1))
        return self.value_net(torch.cat((private,physical),-1))


class PreviewPolicy(core.AccelerationPolicy):
    def _build_mlp_extractor(self):
        if self.features_dim!=base.OBS_SIZE:raise ValueError('Raw observation contract mismatch')
        self.mlp_extractor=PreviewExtractor().to(self.device)


def make_model(env,predictor,identity,seed=0,n_steps=1024,n_epochs=10):
    original=base.make_model(env,predictor,identity,seed,n_steps,n_epochs)
    rng=random.getstate(),np.random.get_state(),torch.get_rng_state()
    model=NativePPO(PreviewPolicy,env,seed=seed,device='cpu',learning_rate=3e-5,
        n_steps=n_steps,batch_size=128,n_epochs=n_epochs,gamma=.99,gae_lambda=.95,
        clip_range=.2,ent_coef=.001,vf_coef=.5,max_grad_norm=.5,target_kl=.03,
        policy_kwargs=dict(optimizer_class=torch.optim.RMSprop,optimizer_kwargs=dict(alpha=.99,eps=1e-5)))
    old=original.policy.state_dict();new=model.policy.state_dict();expanded=[]
    for key,value in old.items():
        if new[key].shape==value.shape:new[key].copy_(value)
        else:
            assert key in ('mlp_extractor.actor_private.0.weight','mlp_extractor.critic_private.0.weight')
            assert new[key].shape==(128,25) and value.shape==(128,22)
            new[key].zero_();new[key][:,:22].copy_(value);expanded.append(key)
    assert len(expanded)==2
    model.policy.load_state_dict(new)
    model.discriminator.load_state_dict(original.discriminator.state_dict())
    model.disc_optimizer.load_state_dict(original.disc_optimizer.state_dict())
    model.initialization=copy.deepcopy(original.initialization)
    model.initialization['goal_preview']=dict(offsets_s=list(OFFSETS_S),added_features=3,
        added_columns='zero initialized; all existing weights copied from matched fresh baseline',
        baseline_policy_sha256=parameter_hash(original.policy))
    model.predictor_identity=identity;model.concentration=original.concentration
    model.discriminator_rng=copy.deepcopy(original.discriminator_rng)
    model.install_exploration();model.bind(env)
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model


def contract(env,identity):
    result=base.contract(env,identity)
    result.update(schema=SCHEMA,derived_goal_features=dict(offsets_s=OFFSETS_S,scale_m_s2=.1,
        source='linear interpolation of commanded 101 acceleration samples at phase+rate*offset; zero outside profile',
        causality='known goals only; no future physical observations, no teacher commands'),
        architecture='unchanged raw observation115, E/body/width/depth/output; actor+critic private inputs22+3; all other weights matched',
        interface='sanity only: explicit goal preview derived from full reference; not the old latent-code-only upper interface')
    for path in (Path(__file__),Path(__file__).parents[2]/'scripts/train_acceleration_native_preview.py'):
        result['source_hashes'][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    return result

def save(model,env,path):
    path=Path(path);vec=model.get_env();wrapper=vec.envs[0]
    model.acceleration_contract=contract(env,model.predictor_identity)
    model.runtime_checkpoint=dict(environment=env.snapshot(),python_rng=random.getstate(),
        numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),monitor_rewards=copy.deepcopy(wrapper.rewards),
        seeds=copy.deepcopy(vec._seeds),options=copy.deepcopy(vec._options),
        pending_h=copy.deepcopy(model.pending_h),pending_r=copy.deepcopy(model.pending_r))
    model.save(path)
    write_json(Path(str(path)+'.metadata.json'),dict(contract=model.acceleration_contract,initialization=model.initialization,
        trained_steps=model.num_timesteps,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        policy_sha256=parameter_hash(model.policy),discriminator_sha256=parameter_hash(model.discriminator)))


def load(path,*,resume=False):
    path=Path(path);meta=json.loads(Path(str(path)+'.metadata.json').read_text())
    if meta['contract'].get('schema')!=SCHEMA: raise ValueError('Native single checkpoint schema mismatch')
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    env=AccelerationEnv(meta['contract']['reward_kind'])
    expected=json.loads(json.dumps(contract(env,meta['contract']['predictor_identity'])))
    if expected!=meta['contract'] or hashlib.sha256(path.read_bytes()).hexdigest()!=meta['checkpoint_sha256']:
        raise ValueError('Native single checkpoint contract mismatch')
    model=NativePPO.load(path,env=env,device='cpu',force_reset=False)
    if (model.num_timesteps!=meta['trained_steps'] or parameter_hash(model.policy)!=meta['policy_sha256']
        or parameter_hash(model.discriminator)!=meta['discriminator_sha256']
        or json.loads(json.dumps(model.acceleration_contract))!=expected or model.initialization!=meta['initialization']):
        raise ValueError('Native single checkpoint identity mismatch')
    saved=model.runtime_checkpoint;env.restore(saved['environment']);model.bind(env)
    model.pending_h,model.pending_r=saved['pending_h'],saved['pending_r']
    vec=model.get_env();vec._seeds,vec._options=saved['seeds'],saved['options']
    vec.envs[0].needs_reset,vec.envs[0].rewards=env.done,saved['monitor_rewards']
    model.install_exploration()
    rng=(saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model,env,meta

