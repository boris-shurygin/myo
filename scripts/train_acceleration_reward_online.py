"""APF02: APF01 with small online discriminator refreshes; frozen reward encoder."""
import argparse
import copy
import json
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import FloatSchedule

from myo import vertical_acceleration_window_amp as e
from myo import vertical_acceleration_window as original
from scripts.audit_acceleration_window_amp import discounted,network_hashes
from scripts.audit_acceleration_window_bootstrap import actor_hash
from scripts.study_acceleration_reward_updates import ROOT,load_reward

SCHEMA='myo.acceleration_reward_online.v1'
PROTOCOL=Path('docs/acceleration-reward-online-protocol.md')
CONFIG=dict(study='ACC-REWARD-ONLINE-01',version='1.0',run='APF02',base='PPO-MUSCLE-1.0',
    rollout=1024,lookahead=2048,motor_budget=1048576,evaluation_interval=8192,
    gamma=.99,gae_lambda=.95,batch=128,epochs=10,clip=.2,entropy=.001,vf_coef=.5,
    grad_clip=.5,kl=.03,minimum_stage=32768,probe_steps=8192,patience=4,progress=.02,
    success_m=.5,success_coverage=.7,confirmations=2,
    reward_training='D refresh after PPO: one D batch per accepted PPO batch; frozen reward E',
    value_target='observed MC from same old-policy future',
    phases={'acquisition':(1.5e-5,729.),'refinement':(7.5e-6,729.),
            'probe':(7.5e-6,81.),'recovery':(7.5e-6,81.)})


def write(path,value):
    def clean(x):
        if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
        if isinstance(x,(tuple,list)):return [clean(v) for v in x]
        if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
        return x
    path.write_text(json.dumps(clean(value),indent=2,allow_nan=False))


def source_paths(base_sources):
    paths={}
    for name in base_sources:
        matches=[p for d in ('src/myo','scripts') if (p:=Path(d)/name).is_file()]
        assert len(matches)==1,name
        paths[str(matches[0])]=e.sha256(matches[0])
    paths[str(Path(__file__).relative_to(Path.cwd()))]=e.sha256(__file__)
    for path in ('scripts/audit_acceleration_window_amp.py',
                 'scripts/audit_acceleration_window_bootstrap.py',
                 'scripts/study_acceleration_reward_updates.py',
                 'scripts/audit_acceleration_discriminator_vdb.py',
                 'scripts/train_acceleration_reward_recipe.py'):
        paths[path]=e.sha256(path)
    return paths


def set_phase(model,phase):
    cap,k=CONFIG['phases'][phase]
    lr=min(float(model.learning_rate),cap)
    model.learning_rate=lr;model.lr_schedule=FloatSchedule(lr)
    for group in model.policy.optimizer.param_groups:group['lr']=lr
    model.concentration=k;model.install_exploration()
    study=model.study
    study.update(phase=phase,phase_start=study['new_commands'],anchor=study['best_key'][1],stale=0)
    study['events'].append(dict(kind='phase',phase=phase,commands=study['new_commands'],lr=lr,k=k))


class Capture(BaseCallback):
    def _on_rollout_start(self):
        audit=getattr(self.model,'last_audit',None)
        if self.model.study['blocks'] and audit is not None and audit['accepted_steps']==0:
            lr=max(1e-7,float(self.model.learning_rate)/2.)
            self.model.learning_rate=lr;self.model.lr_schedule=FloatSchedule(lr)
            self.model.study['events'].append(dict(kind='lr_backoff',commands=self.model.study['new_commands'],lr=lr))
        self.rewards=[];self.dones=[]
        self.model.collection_audit=dict(physical_failures=0,timeouts=0,steps=0,reward_sum=0.)

    def _on_step(self):
        info=self.locals['infos'][0]
        assert np.array_equal(self.locals['actions'],self.locals['clipped_actions'])
        assert not info.get('TimeLimit.truncated',False)
        self.model.record(info)
        reward=float(self.locals['rewards'][0]);done=bool(self.locals['dones'][0])
        self.rewards.append(reward);self.dones.append(done)
        self.model.collection_audit['physical_failures']+=int(done)
        self.model.collection_audit['steps']+=1
        self.model.collection_audit['reward_sum']+=reward
        return True


def block(model,callback,lookahead=2048):
    """The actor's GAE is computed before future labels; only VF targets change."""
    frozen=network_hashes(model)[1:]
    start=model.num_timesteps
    assert model.collect_rollouts(model.get_env(),callback,model.rollout_buffer,model.n_steps)
    advantages=model.rollout_buffer.advantages.copy()
    rewards=list(callback.rewards);dones=list(callback.dones)
    obs=model._last_obs.copy()
    for _ in range(lookahead):
        action,_=model.predict(obs,deterministic=False)
        obs,reward,done,info=model.get_env().step(action)
        assert not info[0].get('TimeLimit.truncated',False)
        rewards.append(float(reward[0]));dones.append(bool(done[0]))
        model.record(info[0]);model._update_info_buffer(info,done)
        model.num_timesteps+=1;model._last_obs=obs.copy();model._last_episode_starts=done.copy()
    target=discounted(np.asarray(rewards),np.asarray(dones),model.gamma)[:model.n_steps]
    model.rollout_buffer.returns=target.astype(np.float32)[:,None].copy()
    np.testing.assert_array_equal(model.rollout_buffer.advantages,advantages)
    model._update_current_progress_remaining(model.num_timesteps,model._total_timesteps)
    model.train()
    assert frozen==network_hashes(model)[1:],'Frozen reward/predictor identity changed'
    audit=copy.deepcopy(model.last_audit)
    audit.update(commands=model.num_timesteps-start,actor_samples=model.n_steps,lookahead_commands=lookahead,
        reward_mean=float(np.mean(rewards[:model.n_steps])),reward_std=float(np.std(rewards[:model.n_steps])),
        zero_fraction=float(np.mean(np.asarray(rewards[:model.n_steps])==0)),failures=int(np.sum(dones)),
        mc_mean=float(target.mean()),mc_std=float(target.std()))
    return audit


def evaluate(model,env, *, deterministic=True,seeds=(0,)):
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    saved=env.snapshot();cases=[]
    try:
        for context in ('equilibrium','actual'):
            for seed in seeds:
                torch.manual_seed(seed);probe=e.WindowEnv();model.bind(probe)
                if context=='actual':probe.restore(saved);obs=probe.observation()
                else:obs,_=probe.reset()
                a=[];failed=False;reward=[]
                for _ in range(60):
                    action,_=model.predict(obs,deterministic=deterministic)
                    obs,r,terminated,truncated,info=probe.step(action);assert not truncated
                    a.append(info['acceleration_m_s2']);reward.append(r)
                    if terminated:failed=True;break
                metric=e.window_metrics(a)
                cases.append(dict(context=context,seed=seed,failed=failed,reward_mean=float(np.mean(reward)),**metric))
    finally:
        random.setstate(outer[0]);np.random.set_state(outer[1]);torch.set_rng_state(outer[2])
    valid=[c['m'] for c in cases]
    worst=max(valid) if all(x is not None for x in valid) else float('inf')
    return dict(m=worst,coverage=min(c['coverage'] for c in cases),failures=sum(c['failed'] for c in cases),
        success=all(c['success'] and not c['failed'] for c in cases),cases=cases)


def refresh_discriminator(model,updates):
    """Only D changes; one reward version is used throughout the preceding block."""
    before_policy=e.parameter_hash(model.policy)
    before_encoder=e.parameter_hash(model.reward_encoder)
    before_global=random.getstate(),np.random.get_state(),torch.get_rng_state()
    groups,equilibrium=model.fake_groups()
    target=(e.windows(e.reference())/e.ACC_SCALE).astype(np.float32)
    with torch.no_grad():
        code=model.reward_encoder(torch.tensor(e.native.skills()[0].features()[None])).detach()
    terms=[]
    for _ in range(updates):
        rng=model.discriminator_rng
        real=torch.tensor(target[rng.randint(len(target),size=128)]).requires_grad_(True)
        fake=torch.tensor(np.r_[equilibrium[rng.randint(len(equilibrium),size=16)],
                               original.draw_episodes(groups,rng,112)])
        positive=model.discriminator(real,code.expand(len(real),-1))
        negative=model.discriminator(fake,code.expand(len(fake),-1))
        classification=.5*((positive-1).square().mean()+(negative+1).square().mean())
        derivative=torch.autograd.grad(positive.sum(),real,create_graph=True)[0]
        r1=5*derivative.square().sum(-1).mean()
        l2=.01*model.discriminator.logit.weight.square().sum()
        loss=classification+r1+l2
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite online D objective')
        model.disc_optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.discriminator.parameters(),5.)
        model.disc_optimizer.step();model.total_d_updates+=1
        terms.append(dict(classification=float(classification.detach()),r1=float(r1.detach()),l2=float(l2.detach())))
    model.reward_discriminator.load_state_dict(model.discriminator.state_dict())
    assert e.parameter_hash(model.policy)==before_policy
    assert e.parameter_hash(model.reward_encoder)==before_encoder
    assert random.getstate()==before_global[0]
    after_numpy=np.random.get_state()
    assert all(np.array_equal(a,b) for a,b in zip(before_global[1],after_numpy))
    assert torch.equal(torch.get_rng_state(),before_global[2])
    return dict(d_updates=updates,d_last_batch=terms[-1] if terms else None,
                reward_discriminator_sha256=e.parameter_hash(model.reward_discriminator))


def contract(model,env):
    result=json.loads(json.dumps(e.contract(env,model.predictor_identity)))
    result.update(schema=SCHEMA,training_protocol=CONFIG,source_paths=source_paths(result['source_hashes']),
        reward_identity=model.recipe_identity,value_target=CONFIG['value_target'],
        contexts=dict(training='actual saved parent state, then continuous physics',
                      evaluation=['equilibrium','current actual training state']),
        evaluation='max M/min coverage of q0 and current actual state; old acceleration metric')
    return json.loads(json.dumps(result))


def save(model,env,path):
    path=Path(path);wrapper=model.get_env().envs[0]
    assert contract(model,env)==model.recipe_contract
    model.runtime_checkpoint=dict(environment=env.snapshot(),python_rng=random.getstate(),
        numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
        monitor_rewards=copy.deepcopy(wrapper.rewards),seeds=model.get_env()._seeds,options=model.get_env()._options)
    temporary=path.with_name('.'+path.stem+'.writing.zip');model.save(temporary)
    meta=dict(schema=SCHEMA,contract=model.recipe_contract,sha256=e.sha256(temporary),
        networks=network_hashes(model),num_timesteps=model.num_timesteps,new_commands=model.study['new_commands'])
    temp_meta=Path(str(temporary)+'.metadata.json');write(temp_meta,meta)
    os.replace(temporary,path);os.replace(temp_meta,Path(str(path)+'.metadata.json'))


def load(path, *, resume=False):
    path=Path(path);meta=json.loads(Path(str(path)+'.metadata.json').read_text())
    if meta['schema']!=SCHEMA or meta['sha256']!=e.sha256(path):raise ValueError('Recipe checkpoint mismatch')
    for p,h in meta['contract']['source_paths'].items():
        if e.sha256(p)!=h:raise ValueError(f'Recipe source mismatch: {p}')
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    env=e.WindowEnv();model=e.WindowPPO.load(path,env=env,device='cpu',force_reset=False)
    if contract(model,env)!=meta['contract'] or network_hashes(model)!=meta['networks']:
        raise ValueError('Recipe physics/observation/config/network mismatch')
    if model.num_timesteps!=meta['num_timesteps'] or model.study['new_commands']!=meta['new_commands']:
        raise ValueError('Recipe counter mismatch')
    saved=model.runtime_checkpoint;env.restore(saved['environment']);model.bind(env)
    vec=model.get_env();vec._seeds,vec._options=saved['seeds'],saved['options']
    vec.envs[0].needs_reset,vec.envs[0].rewards=env.done,saved['monitor_rewards']
    model.install_exploration()
    rng=(saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model,env


def initialize():
    value=json.loads((ROOT/'ARV01/summary.json').read_text())
    if not value['full_ppo_gate']['passed']:raise ValueError('VALUE gate was not passed')
    identity=value['reward'];source=Path(identity['path']);d,code,state=load_reward(source)
    if d.bottleneck:raise ValueError('This pinned recipe supports the selected native architecture only')
    model,env,meta=e.load('runs/acceleration_window/ACC-WIN03/last.zip',resume=True)
    before=actor_hash(model)
    critic_path=ROOT/'ARV01/last_critic.pt';critic=torch.load(critic_path,weights_only=False)
    model.policy.load_state_dict(critic['policy']);model.policy.optimizer.load_state_dict(critic['optimizer'])
    assert actor_hash(model)==before
    model.discriminator.load_state_dict(d.base.state_dict());model.reward_discriminator.load_state_dict(d.base.state_dict())
    model.disc_optimizer.load_state_dict(state['optimizer'])
    with torch.no_grad():actual=model.reward_encoder(torch.tensor(e.native.skills()[0].features()[None])).float()
    torch.testing.assert_close(actual,code,rtol=0,atol=1e-7)
    model.recipe_identity=dict(reward_path=str(source),reward_sha256=e.sha256(source),
        reward_pretraining_updates=state['updates'],frozen_encoder_sha256=e.parameter_hash(model.reward_encoder),
        critic_path=str(critic_path),critic_sha256=e.sha256(critic_path),
        parent='runs/acceleration_window/ACC-WIN03/last.zip',parent_sha256=meta['checkpoint_sha256'])
    initial=evaluate(model,env)
    model.study=dict(status='running',stop_reason=None,parent_steps=model.num_timesteps,
        parent_d_updates=model.total_d_updates,new_commands=0,actor_samples=0,lookahead_commands=0,
        new_d_updates=0,new_policy_updates=0,blocks=0,phase='acquisition',phase_start=0,
        best_key=[initial['failures'],initial['m']],best_steps=0,anchor=initial['m'],stale=0,
        confirmations=0,probe_used=False,next_eval=8192,history=[],events=[],elapsed_s=0.)
    set_phase(model,'acquisition');model.recipe_contract=contract(model,env)
    return model,env,initial


def run(args):
    args.output.mkdir(parents=True,exist_ok=False);(args.output/'sources').mkdir()
    torch.set_num_threads(1);started=time.monotonic()
    if args.resume:
        model,env=load(args.resume,resume=True)
        if model.study['stop_reason'] is not None:raise ValueError('Finished recipe cannot silently resume')
        previous=Path(model.study['best_checkpoint'])
        shutil.copy2(previous,args.output/'best.zip');shutil.copy2(Path(str(previous)+'.metadata.json'),args.output/'best.zip.metadata.json')
        started-=model.study['elapsed_s'];initial=evaluate(model,env)
    else:model,env,initial=initialize()
    study=model.study;study['best_checkpoint']=str((args.output/'best.zip').resolve())
    for p in model.recipe_contract['source_paths']:
        shutil.copy2(p,args.output/'sources'/Path(p).name)
    shutil.copy2(PROTOCOL,args.output/'sources'/PROTOCOL.name)
    write(args.output/'protocol.json',dict(contract=model.recipe_contract,documents={str(PROTOCOL):e.sha256(PROTOCOL)},
        resources=dict(cpu=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),threads=1)))
    def persist(name='last.zip'):
        study['elapsed_s']=time.monotonic()-started;save(model,env,args.output/name);write(args.output/'summary.json',study)
    if not args.resume:write(args.output/'initial.json',initial);persist('best.zip');persist('start.zip')
    persist()
    _,callback=model._setup_learn(CONFIG['motor_budget']-study['new_commands'],callback=Capture(),reset_num_timesteps=False)
    callback.on_training_start({},{})
    while study['stop_reason'] is None:
        if study['new_commands']+3072>CONFIG['motor_budget']:study['stop_reason']='motor_budget';break
        audit=block(model,callback,CONFIG['lookahead'])
        if not study['blocks']:write(args.output/'first_block_before_refresh.json',audit)
        d_audit=refresh_discriminator(model,audit['accepted_steps'])
        study['new_d_updates']+=d_audit['d_updates'];audit.update(d_audit)
        study['new_commands']+=audit['commands'];study['actor_samples']+=audit['actor_samples']
        study['lookahead_commands']+=audit['lookahead_commands'];study['blocks']+=1
        study['new_policy_updates']+=audit['accepted_steps']
        row=dict(audit,commands=study['new_commands'],phase=study['phase'])
        with (args.output/'updates.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        regular=study['new_commands']>=study['next_eval']
        probe_end=study['phase']=='probe' and study['new_commands']-study['phase_start']>=CONFIG['probe_steps']
        save_best=False
        if regular or probe_end:
            panel=evaluate(model,env);key=[panel['failures'],panel['m']]
            if tuple(key)<tuple(study['best_key']):
                study['best_key']=key;study['best_steps']=study['new_commands'];save_best=True
            record=dict(commands=study['new_commands'],phase=study['phase'],regular=regular,**panel)
            study['history'].append(record)
            print('EVAL',study['new_commands'],study['phase'],'M',panel['m'],'coverage',panel['coverage'],
                'reward',audit['reward_mean'],'failures',panel['failures'],flush=True)
            if regular:
                while study['next_eval']<=study['new_commands']:study['next_eval']+=CONFIG['evaluation_interval']
                study['confirmations']=study['confirmations']+1 if panel['success'] else 0
                progress=panel['failures']==0 and panel['m']<=study['anchor']*(1-CONFIG['progress'])
                if progress:study['anchor']=panel['m'];study['stale']=0
                else:study['stale']+=1
                if study['confirmations']>=2:study['stop_reason']='success'
            if study['stop_reason'] is None:
                age=study['new_commands']-study['phase_start']
                if probe_end:
                    if study['best_key'][1]<=study['probe_anchor']*(1-CONFIG['progress']):set_phase(model,'recovery')
                    else:study['stop_reason']='motor_plateau'
                elif regular and age>=CONFIG['minimum_stage'] and study['stale']>=CONFIG['patience']:
                    if study['phase']=='acquisition':set_phase(model,'refinement')
                    elif study['phase']=='refinement':
                        study['probe_used']=True;study['probe_anchor']=study['best_key'][1];set_phase(model,'probe')
                    else:study['stop_reason']='motor_plateau'
        if save_best:persist('best.zip')
        if args.preflight:study['stop_reason']='preflight_complete'
        persist()
    callback.on_training_end();study['status']='complete';persist()
    final={}
    for label in ('best','last'):
        checked,physical=load(args.output/(label+'.zip'))
        final[label]=dict(mean=evaluate(checked,physical),sampled=None if args.preflight else
            evaluate(checked,physical,deterministic=False,seeds=tuple(range(801,817))))
        checked.get_env().close()
    write(args.output/'final_evaluation.json',final)
    print('COMPLETE',study['stop_reason'],study['new_commands'],study['best_key'],study['elapsed_s'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--preflight',action='store_true',help='Plumbing only: stop after one full3072-command block')
    run(parser.parse_args())
