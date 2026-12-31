"""ACC-WINDOW-02: actual physical continuation across PPO rollout boundaries."""
import copy
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from . import vertical_acceleration_window as original
from .vertical_acceleration_window import (
    ACC_SCALE, BOOTSTRAP, DT, HISTORY, OBS_SIZE, MotorMonitor, PreciseBuffer,
    WindowPolicy, baseline, evaluate, native, parameter_hash, reference, sha256,
    window_metrics, windows, write_json,
)

SCHEMA = 'myo.acceleration_window_continuous.v1'
PROTOCOL = copy.deepcopy(original.PROTOCOL)
PROTOCOL.update(study='ACC-WINDOW-02', version='1.0', run_id='ACC-WIN02',
    parent_study='ACC-WINDOW-01 v1.0', episode_seconds=None,
    evaluation_seconds=1.2,
    collection='continue physical state/history/FIFO across1024-command rollout cuts; reset on physical failure only',
    changed_factor='remove training1.2s administrative reset; evaluation unchanged')


class WindowEnv(original.WindowEnv):
    """The plant resets only on a real failure; evaluation uses the original env."""
    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if truncated:
            self.done = False
        return obs, reward, terminated, False, info


class WindowPPO(original.WindowPPO):
    def train(self):
        # Diagnostics only. The inherited optimizer, reward, GAE and losses stay intact.
        super().train()
        buffer = self.rollout_buffer
        with torch.no_grad():
            obs = torch.as_tensor(buffer.observations.reshape(-1, OBS_SIZE))
            values = self.policy.predict_values(obs).flatten().numpy()
        self.last_audit.update(
            raw_value_min=float(values.min()), raw_value_max=float(values.max()),
            target_min=float(buffer.returns.min()), target_max=float(buffer.returns.max()),
            collection=copy.deepcopy(self.collection_audit))


class Capture(original.Capture):
    def _on_rollout_start(self):
        super()._on_rollout_start()
        self.model.collection_audit = dict(physical_failures=0, timeouts=0, scored=0,
            steps=0, reward_sum=0., episode_ids=[], first_time_s=None, last_time_s=None)

    def _on_step(self):
        super()._on_step()
        info = self.locals['infos'][0]
        if info['TimeLimit.truncated']:
            raise AssertionError('Continuous training cannot have a time-limit boundary')
        audit = self.model.collection_audit
        audit['steps'] += 1
        audit['physical_failures'] += int(info['physical_failure'])
        audit['scored'] += int(info['reward_scored'])
        audit['reward_sum'] += float(self.locals['rewards'][0])
        episode = info['physical_episode_id']
        if not audit['episode_ids'] or audit['episode_ids'][-1] != episode:
            audit['episode_ids'].append(episode)
        if audit['first_time_s'] is None:
            audit['first_time_s'] = info['physical_time_s']
        audit['last_time_s'] = info['physical_time_s']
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
    result = original.contract(env, identity)
    result.update(schema=SCHEMA, training_protocol=PROTOCOL, episode_seconds=None,
        evaluation_seconds=1.2,
        termination='physical failure terminal/reset only; ordinary1024 rollout cut bootstraps real continuation',
        evaluation_termination='1.2s diagnostic probe; never used as a training reset')
    for path in (Path(__file__), Path(__file__).parents[2]/'scripts/train_acceleration_window_continuous.py'):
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
        raise ValueError('Continuous window checkpoint schema/hash mismatch')
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    env=WindowEnv();expected=json.loads(json.dumps(contract(env,meta['contract']['predictor_identity'])))
    if expected!=meta['contract']:
        raise ValueError('Continuous window physical/source/observation contract mismatch')
    model=WindowPPO.load(path,env=env,device='cpu',force_reset=False)
    for name in ('policy','discriminator','reward_discriminator','reward_encoder'):
        if parameter_hash(getattr(model,name))!=meta[name+'_sha256']:
            raise ValueError('Continuous window network identity mismatch')
    if model.num_timesteps!=meta['trained_steps'] or json.loads(json.dumps(model.window_contract))!=expected:
        raise ValueError('Continuous window counters/contract mismatch')
    saved=model.runtime_checkpoint;env.restore(saved['environment']);model.bind(env)
    vec=model.get_env();vec._seeds,vec._options=saved['seeds'],saved['options']
    vec.envs[0].needs_reset,vec.envs[0].rewards=env.done,saved['monitor_rewards']
    model.install_exploration()
    rng=(saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model,env,meta
