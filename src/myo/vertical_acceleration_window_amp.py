"""ACC-WINDOW-03: quadratic AMP policy reward on the unchanged continuing plant."""
import copy
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from . import vertical_acceleration_window_continuous as parent
from .vertical_acceleration_window_continuous import (
    ACC_SCALE, BOOTSTRAP, DT, HISTORY, OBS_SIZE, MotorMonitor, PreciseBuffer,
    WindowEnv, WindowPolicy, baseline, evaluate, native, parameter_hash,
    reference, sha256, window_metrics, windows, write_json,
)

SCHEMA = 'myo.acceleration_window_amp.v1'
PROTOCOL = copy.deepcopy(parent.PROTOCOL)
PROTOCOL.update(study='ACC-WINDOW-03', version='1.0', run_id='ACC-WIN03',
    parent_study='ACC-WINDOW-02 v1.0', changed_factor='PPO style reward only: softplus to AMP quadratic',
    reward='max(0,1-.25*(D-1)^2); warmup0; failure subtract10',
    reward_range=[0.,1.], raw_value_upper_bound=100.,
    discriminator_readiness='unchanged parent legacy contrast; not environment/PPO reward')


def amp_reward(score):
    return (1.-.25*(score-1.).square()).clamp_min(0.)


class WindowPPO(parent.WindowPPO):
    @torch.no_grad()
    def style_reward(self, history):
        ref = torch.tensor(native.skills()[0].features()[None])
        score = self.reward_discriminator(torch.tensor(history[None]), self.reward_encoder(ref))
        return float(amp_reward(score))

    # quality()/fit_discriminator() deliberately retain the pinned D readiness.
    # Its legacy contrast is an internal QA statistic, never the policy reward.


class Capture(parent.Capture):
    def _on_rollout_start(self):
        super()._on_rollout_start()
        self.model.collection_audit.update(scored_reward_sum=0.,scored_reward_square_sum=0.,
            zero_reward_steps=0,scored_reward_min=None,scored_reward_max=None)

    def _on_step(self):
        super()._on_step()
        info = self.locals['infos'][0]
        if info['reward_scored']:
            audit = self.model.collection_audit
            reward = float(info['style_reward'])
            assert 0. <= reward <= 1.
            audit['scored_reward_sum'] += reward
            audit['scored_reward_square_sum'] += reward*reward
            audit['zero_reward_steps'] += int(reward==0.)
            audit['scored_reward_min'] = reward if audit['scored_reward_min'] is None else min(audit['scored_reward_min'],reward)
            audit['scored_reward_max'] = reward if audit['scored_reward_max'] is None else max(audit['scored_reward_max'],reward)
        return True


def make_model(predictor, identity, *, n_steps=1024,n_epochs=10):
    env = WindowEnv()
    model = WindowPPO(WindowPolicy,env,device='cpu',seed=0,learning_rate=3e-4,
        n_steps=n_steps,batch_size=128,n_epochs=n_epochs,gamma=.99,gae_lambda=.95,
        clip_range=.2,ent_coef=.001,vf_coef=.5,max_grad_norm=.5,target_kl=.03,
        rollout_buffer_class=PreciseBuffer,policy_kwargs=dict(optimizer_class=torch.optim.RMSprop,
            optimizer_kwargs=dict(alpha=.99,eps=1e-5,momentum=0.,weight_decay=0.)))
    model.policy.mlp_extractor.predictor.load_state_dict(predictor.encoder.state_dict())
    with torch.no_grad():
        mean = env.physical.activation.copy()
        model.policy.action_net.bias.copy_(torch.tensor(np.log(np.expm1(np.r_[10*mean,10*(1-mean)]-.05)),dtype=torch.float32))
    model.predictor_identity = identity
    model.initialization = dict(mean=mean.tolist(),base_concentration=10.,seed=0)
    model.freeze_reward(); model.bind(env)
    return model,env


def contract(env, identity):
    result = parent.contract(env, identity)
    result.update(schema=SCHEMA,training_protocol=PROTOCOL,
        reward='valid15: max(0,1-.25*(D-1)^2); otherwise0; failure subtract10',
        discriminator_readiness=PROTOCOL['discriminator_readiness'])
    for path in (Path(__file__),Path(__file__).parents[2]/'scripts/train_acceleration_window_amp.py'):
        result['source_hashes'][path.name] = sha256(path)
    return result


def save(model,env,path):
    path=Path(path);vec=model.get_env();wrapper=vec.envs[0]
    model.window_contract=contract(env,model.predictor_identity)
    model.runtime_checkpoint=dict(environment=env.snapshot(),python_rng=random.getstate(),
        numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
        monitor_rewards=copy.deepcopy(wrapper.rewards),seeds=vec._seeds,options=vec._options)
    temporary=path.with_name('.'+path.stem+'.writing.zip')
    model.save(temporary)
    meta=dict(contract=model.window_contract,trained_steps=model.num_timesteps,
        checkpoint_sha256=sha256(temporary),policy_sha256=parameter_hash(model.policy),
        discriminator_sha256=parameter_hash(model.discriminator),
        reward_discriminator_sha256=parameter_hash(model.reward_discriminator),
        reward_encoder_sha256=parameter_hash(model.reward_encoder))
    temp_sidecar=Path(str(temporary)+'.metadata.json')
    write_json(temp_sidecar,meta)
    os.replace(temporary,path);os.replace(temp_sidecar,Path(str(path)+'.metadata.json'))


def load(path, *, resume=False):
    path=Path(path);meta=json.loads(Path(str(path)+'.metadata.json').read_text())
    if meta['contract']['schema']!=SCHEMA or sha256(path)!=meta['checkpoint_sha256']:
        raise ValueError('AMP window checkpoint schema/hash mismatch')
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    env=WindowEnv();expected=json.loads(json.dumps(contract(env,meta['contract']['predictor_identity'])))
    if expected!=meta['contract']:
        raise ValueError('AMP window physical/source/observation contract mismatch')
    model=WindowPPO.load(path,env=env,device='cpu',force_reset=False)
    for name in ('policy','discriminator','reward_discriminator','reward_encoder'):
        if parameter_hash(getattr(model,name))!=meta[name+'_sha256']:
            raise ValueError('AMP window network identity mismatch')
    if model.num_timesteps!=meta['trained_steps'] or json.loads(json.dumps(model.window_contract))!=expected:
        raise ValueError('AMP window counters/contract mismatch')
    saved=model.runtime_checkpoint;env.restore(saved['environment']);model.bind(env)
    vec=model.get_env();vec._seeds,vec._options=saved['seeds'],saved['options']
    vec.envs[0].needs_reset,vec.envs[0].rewards=env.done,saved['monitor_rewards']
    model.install_exploration()
    rng=(saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model,env,meta
