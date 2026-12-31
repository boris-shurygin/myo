"""Causal D-history inputs for actor/critic, with a repeated-current-state control.

Historical training code is source-pinned. The PPO loop below retains its
loss, normalization and exact KL rollback, changing only the input dimension.
"""
import copy
import hashlib
import json
from pathlib import Path
import random

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.utils import explained_variance

from .shared_vertical import mlp
from .vertical_calm import CalmExtractor, CalmPolicy, contract
from .vertical_calm_coverage import CoverageSettings
from .vertical_calm_exploration import ExplorationSettings, exploration_contract
from .vertical_calm_gate import CalibratedGateEnv, CalibratedGatePPO, gate_contract, save_gate
from .vertical_calm_quality import reward_metrics, RewardQualityFailure
from .vertical_motion_ppo import beta64, parameter_hash


class HistoryEnv(CalibratedGateEnv):
    def __init__(self, coverage, exploration, mode='causal'):
        if mode not in ('causal','current'):
            raise ValueError('Choose causal history or repeated-current control')
        super().__init__(coverage, exploration)
        self.history_mode=mode
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,(74,),dtype=np.float32)

    def observation(self):
        history=(self.history if self.history_mode=='causal' else np.tile(self.history[-1],(10,1)))
        return np.r_[super().observation(),history.ravel()].astype(np.float32)

    def contract(self):
        return {**super().contract(),'schema':'myo.vertical_calm_history.v1',
                'observation_order':'state12; desired reference42; causal q/v history20 or repeated current q/v',
                'history_training':history_contract(self.history_mode)}


def history_contract(mode):
    return dict(mode=mode,actor_critic='private(state12,code8,history20)->2x128 + fixed predictor128 ->2x128',
        history='10 normalized q/v frames,20ms,180ms span; same history as D; initial padding=current state',
        current_control='repeat latest q/v ten times, same size/scales/parameter count',
        transfer='old first20 private columns preserved; new20 history columns zero; old RMSprop moments preserved',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


class HistoryExtractor(CalmExtractor):
    def __init__(self):
        super().__init__()
        self.actor_private=mlp(40,(128,128))
        self.critic_private=mlp(40,(128,128))

    def encode(self,x):
        return self.encoder(x[:,12:54])

    def forward_actor(self,x):
        with torch.no_grad():physical=self.predictor(x[:,:8])
        private=self.actor_private(torch.cat((x[:,:12],self.encode(x),x[:,54:]),-1))
        return self.policy_net(torch.cat((private,physical),-1))

    def forward_critic(self,x):
        with torch.no_grad():physical=self.predictor(x[:,:8]);z=self.encode(x)
        private=self.critic_private(torch.cat((x[:,:12],z,x[:,54:]),-1))
        return self.value_net(torch.cat((private,physical),-1))


class HistoryPolicy(CalmPolicy):
    def _build_mlp_extractor(self):
        if self.features_dim!=74:raise ValueError('History policy needs state12+reference42+history20')
        self.mlp_extractor=HistoryExtractor().to(self.device)


class HistoryPPO(CalibratedGatePPO):
    def train(self):
        if self.target_kl is None or self.clip_range_vf is not None or self.use_sde:
            raise ValueError('History PPO requires exact KL guard, no value clip or gSDE')
        quality_before=reward_metrics(self,self._development_panel,self.reward_quality)
        clips=torch.tensor(self.train_clips[np.linspace(0,len(self.train_clips)-1,128,dtype=int)])
        with torch.no_grad():z_before=self.policy.mlp_extractor.encoder(clips).clone()
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        buffer=self.rollout_buffer
        observations=torch.as_tensor(buffer.observations.reshape(-1,74),device=self.device)
        with torch.no_grad():old=beta64(self.policy.get_distribution(observations).distribution)
        clip=self.clip_range(self._current_progress_remaining)
        before=self.accepted_steps
        norms=[];divergences=[];rejected=[]
        metrics={k:[] for k in ('policy_loss','value_loss','entropy','clip_fraction')}
        proceed=True
        for _ in range(self.n_epochs):
            for batch in buffer.get(self.batch_size):
                values,log_prob,entropy=self.policy.evaluate_actions(batch.observations,batch.actions)
                advantage=batch.advantages
                if self.normalize_advantage and len(advantage)>1:
                    advantage=(advantage-advantage.mean())/(advantage.std()+1e-8)
                ratio=(log_prob-batch.old_log_prob).exp()
                actor_loss=-torch.minimum(advantage*ratio,advantage*ratio.clamp(1-clip,1+clip)).mean()
                value_loss=(values.flatten()-batch.returns).square().mean()
                loss=actor_loss+self.vf_coef*value_loss-self.ent_coef*entropy.mean()
                accepted,divergence,_,encoder_norm=self.guarded_step(loss,observations,old)
                if not accepted:
                    rejected.append(divergence if np.isfinite(divergence) else None)
                    proceed=False;break
                norms.append(encoder_norm);divergences.append(divergence)
                for key,value in (('policy_loss',actor_loss),('value_loss',value_loss),('entropy',entropy.mean()),
                                  ('clip_fraction',(abs(ratio-1)>clip).float().mean())):
                    metrics[key].append(float(value.detach()))
            self._n_updates+=1
            if not proceed:break
        with torch.no_grad():
            z=self.policy.mlp_extractor.encode(observations)
            distribution=self.policy.get_distribution(observations).distribution
            z_after=self.policy.mlp_extractor.encoder(clips)
        ev=float(explained_variance(buffer.values.flatten(),buffer.returns.flatten()))
        self.last_audit=dict(accepted_steps=self.accepted_steps-before,rejected_kl=rejected,
            max_accepted_kl=max(divergences,default=0.),encoder_gradient_norm=float(np.mean(norms)) if norms else 0.,
            code_std=z.std(0,unbiased=False).cpu().tolist(),code_saturation=float((abs(z)>.98).float().mean()),
            action_mean=distribution.mean.mean(0).cpu().tolist(),action_std=distribution.stddev.mean(0).cpu().tolist(),
            critic_explained_variance=ev if np.isfinite(ev) else None,reward_mean=float(buffer.rewards.mean()),
            encoder_code_drift_mean=float((z_after-z_before).norm(dim=-1).mean()),
            quality_before_ppo=quality_before,
            quality_after_ppo_before_d=reward_metrics(self,self._development_panel,self.reward_quality),
            **{k:float(np.mean(v)) if v else 0. for k,v in metrics.items()})
        for key,values in metrics.items():self.logger.record('train/'+key,float(np.mean(values)) if values else 0.)
        self.logger.record('train/exact_kl',self.last_audit['max_accepted_kl'])
        self.last_quality=self.fit_discriminator()
        self.last_audit['discriminator']=self.last_quality
        if not self.last_quality['passed']:raise RewardQualityFailure('history_D_maximum_updates')


def transfer_history(model,old,mode):
    rng=torch.get_rng_state()
    env=HistoryEnv(model.coverage_settings,model.exploration_settings,mode)
    env.restore(old.snapshot())
    np.testing.assert_array_equal(env.observation()[:54],old.observation())
    old_policy=model.policy
    policy=HistoryPolicy(env.observation_space,env.action_space,lambda _:float(model.learning_rate),
        optimizer_class=old_policy.optimizer_class,optimizer_kwargs=old_policy.optimizer_kwargs).to(model.device)
    weights=policy.state_dict()
    for name,value in old_policy.state_dict().items():
        if weights[name].shape==value.shape:weights[name]=value.clone()
        else:
            if name not in ('mlp_extractor.actor_private.0.weight','mlp_extractor.critic_private.0.weight'):
                raise ValueError('Unexpected history transfer shape')
            weights[name].zero_();weights[name][:,:20]=value
    policy.load_state_dict(weights)
    names={id(p):n for n,p in old_policy.named_parameters()}
    new_parameters=dict(policy.named_parameters())
    for param,state in old_policy.optimizer.state.items():
        target=new_parameters[names[id(param)]]
        copied=copy.deepcopy(state)
        for key,value in copied.items():
            if isinstance(value,torch.Tensor) and value.shape==param.shape and target.shape!=param.shape:
                expanded=torch.zeros_like(target);expanded[:,:20]=value;copied[key]=expanded
        policy.optimizer.state[target]=copied
    for new_group,old_group in zip(policy.optimizer.param_groups,old_policy.optimizer.param_groups):
        new_group.update({k:copy.deepcopy(v) for k,v in old_group.items() if k!='params'})
    vector=model.get_env()
    seeds,options=copy.deepcopy(vector._seeds),copy.deepcopy(vector._options)
    monitor=copy.deepcopy(vector.envs[0].rewards)
    had_observation=model._last_obs is not None
    model.__class__=HistoryPPO;model.policy=policy;model.policy_class=HistoryPolicy;model.history_mode=mode
    model.observation_space=env.observation_space
    model.rollout_buffer=RolloutBuffer(model.n_steps,env.observation_space,env.action_space,
        device=model.device,gae_lambda=model.gae_lambda,gamma=model.gamma,n_envs=model.n_envs)
    model.set_env(env,force_reset=False);model.bind(env);model.install_exploration()
    model._last_obs=env.observation()[None] if had_observation else None
    vector=model.get_env();vector._seeds=seeds;vector._options=options
    vector.envs[0].needs_reset=env.done;vector.envs[0].rewards=monitor
    torch.set_rng_state(rng)
    old.close()
    return env


def save_history(model,env,path):
    save_gate(model,env,path)
    p=Path(str(path)+'.metadata.json');meta=json.loads(p.read_text())
    meta['history_training']=history_contract(model.history_mode)
    p.write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')


def load_history(path,*,resume=False):
    path=Path(path);meta=json.loads(Path(str(path)+'.metadata.json').read_text())
    cfg=meta['exploration_training'];mode=meta['history_training']['mode']
    env=HistoryEnv(CoverageSettings(**cfg['coverage']['settings']),ExplorationSettings(**cfg['settings']),mode)
    expected=contract(env,meta['contract']['predictor_identity'])
    if (meta['contract']!=expected or meta['history_training']!=history_contract(mode)
            or meta['gate_training']!=gate_contract()
            or hashlib.sha256(path.read_bytes()).hexdigest()!=meta['checkpoint_sha256']):
        raise ValueError('History checkpoint contract mismatch')
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    model=HistoryPPO.load(path,env=env,device='cpu',force_reset=False)
    if (model.calm_contract!=expected or exploration_contract(model)!=cfg or model.history_mode!=mode
            or model.num_timesteps!=meta['trained_steps']
            or parameter_hash(model.policy)!=meta['policy_weights_sha256']
            or parameter_hash(model.discriminator)!=meta['discriminator_weights_sha256']):
        raise ValueError('History runtime identity mismatch')
    saved=model.runtime_checkpoint;env.restore(saved['environment']);model.bind(env)
    vector=model.get_env();vector._seeds=copy.deepcopy(model.vector_reset_queue['seeds'])
    vector._options=copy.deepcopy(model.vector_reset_queue['options'])
    vector.envs[0].needs_reset=env.done;vector.envs[0].rewards=saved['monitor_rewards']
    rng=(saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model,env,meta
