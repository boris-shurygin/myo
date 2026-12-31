"""Local, sequential CALM-style skill and task training on the vertical rig."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from .body_predictor import load_predictor
from .pretrained_vertical import predictor_identity
from .train_vertical_ppo import write_json
from .train_vertical_hierarchy import backoff_rejected_rollout, MotionSamplingCallback, configure_motion_sampling
from .vertical_motion_ppo import parameter_hash
from .vertical_calm import (CalmEnv,CalmCallback,make_calm,save_calm,load_calm,
                            evaluate_calm,reference_bank,features,HISTORY_TIMES,incompatible_history)
from .vertical_calm_hierarchy import (CalmHierarchyEnv,calm_bundle,make_high,save_high,load_high,evaluate_high)
from .vertical_calm_timing import TimedCalmEnv,transfer_duration,load_calm_runtime


def discriminator_audit(model,stage,split='validation'):
    entries,clips,_=reference_bank(stage,split)
    # Deterministic whole clips; audit never advances any training RNG.
    index=np.linspace(0,len(entries)-1,128,dtype=int)
    histories=np.stack([features(entries[i][0],entries[i][1]+.8+HISTORY_TIMES) for i in index])
    with torch.no_grad():
        r=torch.as_tensor(clips[index]);h=torch.as_tensor(histories)
        z=model.policy.mlp_extractor.encoder(r)
        wrong=r.roll(37,0);mask=((r-wrong).square().mean(-1)>.1)&incompatible_history(h,wrong)
        positive=model.discriminator(h,z)
        negative=model.discriminator(h,model.policy.mlp_extractor.encoder(wrong))
        centered=z-z.mean(0)
        return {'real_samples':len(positive),'wrong_samples':int(mask.sum()),
                'real_accuracy':float((positive>0).float().mean()),
                'wrong_reference_accuracy':float((negative[mask]<0).float().mean()) if mask.any() else None,
                'matched_minus_wrong_logit':float((positive[mask]-negative[mask]).mean()) if mask.any() else None,
                'code_std':z.std(0,unbiased=False).tolist(),
                'code_pair_distance':float(torch.pdist(z).mean()),
                'code_norm_mean':float(z.norm(dim=-1).mean()),
                'code_effective_rank':float(torch.linalg.svdvals(centered).square().sum().square()/
                                           torch.linalg.svdvals(centered).pow(4).sum().clamp_min(1e-12))}


def rank(result,upper):
    return result['failures'],-result['passed'],result['scored_rmse_m' if upper else 'position_rmse_m']


class ScheduledCalmCallback(CalmCallback):
    def _on_rollout_start(self):
        # Extra D updates concern the preceding rollout and finish BEFORE any
        # new reward is collected. E/actor are fixed throughout these rounds.
        if self.model.pending_history:
            for _ in range(getattr(self.model,'disc_extra_rounds',0)):
                update_discriminator_only(self.model)
        super()._on_rollout_start()


class ScheduledHighCallback(MotionSamplingCallback):
    def _on_rollout_start(self):
        backoff_rejected_rollout(self.model,self.model.progress)
        super()._on_rollout_start()


def update_discriminator_only(model):
    """A repeated optimizer pass must not insert the same rollout into replay."""
    history,reference=model.replay_history,model.replay_reference
    try:
        return model.train_discriminator()
    finally:
        model.replay_history,model.replay_reference=history,reference


def save_training_calm(model,env,path):
    save_calm(model,env,path)
    meta_path=Path(str(path)+'.metadata.json')
    data=json.loads(meta_path.read_text())
    data['adversarial_schedule']={'rounds_per_rollout':1+getattr(model,'disc_extra_rounds',0),
                                  'warmup_groups':getattr(model,'disc_warmup_groups',0),
                                  'encoder_frozen':getattr(model,'encoder_frozen',False)}
    write_json(meta_path,data)


def load_training_calm(path,*,resume=False,allow_quality_resume=False,allow_reward_mapping=False):
    # Inference uses the unchanged actor contract; training must restore the
    # adaptive discriminator schedule rather than silently falling back to D8.
    metadata=json.loads(Path(str(path)+'.metadata.json').read_text())
    if 'stationary_reward_contract' in metadata and not allow_reward_mapping:
        raise ValueError('Stationary reward checkpoint requires the reward mapping loader')
    if resume and not allow_quality_resume:
        if 'reward_quality_contract' in metadata:
            raise ValueError('Quality-gated checkpoint requires the quality training loader')
    model,env,metadata=load_calm_runtime(path,resume=resume)
    schedule={'rounds_per_rollout':1+getattr(model,'disc_extra_rounds',0),
              'warmup_groups':getattr(model,'disc_warmup_groups',0),
              'encoder_frozen':getattr(model,'encoder_frozen',False)}
    stored=metadata.get('adversarial_schedule',schedule)
    if any(stored.get(k,False if k=='encoder_frozen' else None)!=v for k,v in schedule.items()):
        raise ValueError('CALM discriminator update schedule mismatch')
    model.policy.mlp_extractor.encoder.requires_grad_(not schedule['encoder_frozen'])
    return model,env,metadata


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('lower','upper','evaluate'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',type=Path)
    p.add_argument('--executor',type=Path)
    p.add_argument('--controller',type=Path)
    p.add_argument('--predictor',type=Path,default=Path('runs/body_predictor/best.pt'))
    p.add_argument('--stage',type=int,choices=(0,1),default=0)
    p.add_argument('--steps',type=int,default=65536)
    p.add_argument('--block',type=int,default=8192)
    p.add_argument('--learning-rate',type=float)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--code-components',type=int,choices=range(1,9),default=8)
    p.add_argument('--lower-mode',choices=('sample','mean'),default='sample',help='Frozen lower policy execution for a fresh upper learner')
    p.add_argument('--disc-rounds',type=int,help='Groups of8 D updates per PPO rollout; default1, resume preserves')
    p.add_argument('--disc-warmup',type=int,default=0,help='Additional groups of8 updates with fixed E/policy before resume')
    p.add_argument('--hold-ms',type=int,nargs=2,help='Explicit conditioning duration bounds; multiples of20ms')
    p.add_argument('--freeze-encoder',action='store_true',help='Explicit fixed-code diagnostic/fine-tuning after joint pretraining')
    p.add_argument('--split',choices=('train','validation','test'),default='validation')
    p.add_argument('--upper',action='store_true',help='Evaluate a high-level checkpoint')
    args=p.parse_args();torch.set_num_threads(1)
    if args.output.exists():raise FileExistsError(args.output)
    if args.mode=='evaluate':
        if args.controller is None:p.error('--controller required for evaluation')
        load=load_high if args.upper else load_training_calm
        evaluate=evaluate_high if args.upper else evaluate_calm
        model,env,meta=load(args.controller)
        result={'controller_sha256':meta['checkpoint_sha256'],'result':evaluate(model,env.stage,args.split,samples=True)}
        for case in result['result']['cases']:
            if 'samples' in case:case['samples']=np.asarray(case['samples']).tolist()
        if not args.upper:result['discriminator']=discriminator_audit(model,env.stage,args.split)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        write_json(args.output,result);model.get_env().close();return
    upper=args.mode=='upper'
    unit=256 if upper else 1024
    if args.steps<=0 or args.block<=0 or args.block%unit or args.steps%args.block:
        p.error('Positive complete rollouts and blocks required')
    if (args.disc_rounds is not None and not 1<=args.disc_rounds<=20) or not 0<=args.disc_warmup<=1000:
        p.error('D rounds1..20;warmup0..1000 groups')
    if args.disc_warmup and (upper or not args.resume):p.error('D warmup requires a lower resume with replay')
    if args.hold_ms and (upper or any(v%20 for v in args.hold_ms) or not 200<=args.hold_ms[0]<=args.hold_ms[1]<=5000):
        p.error('--hold-ms requires lower policy and ordered200..5000ms bounds in20ms units')
    if upper and not args.resume and not args.executor:p.error('--executor required for a fresh upper policy')
    args.output.mkdir(parents=True)
    if args.resume:
        model,env,parent=(load_high if upper else load_training_calm)(args.resume,resume=True)
        if args.hold_ms:
            env=transfer_duration(model,env,[v//20 for v in args.hold_ms],parent['checkpoint_sha256'])
        if env.stage!=args.stage:
            env.stage=args.stage;model.progress={'history':[]}
            if not upper:
                model.calm_stage=args.stage
                _,model.train_clips,model.overlap_clips=reference_bank(args.stage)
        if args.learning_rate is not None:
            model.learning_rate=args.learning_rate;model.lr_schedule=lambda _:args.learning_rate
            for group in model.policy.optimizer.param_groups:group['lr']=args.learning_rate
    elif upper:
        env=CalmHierarchyEnv(calm_bundle(args.executor,args.code_components,args.lower_mode),args.stage)
        model=make_high(env,seed=args.seed,learning_rate=args.learning_rate or 1e-4)
    else:
        body,_,metadata=load_predictor(args.predictor)
        env=TimedCalmEnv(args.stage,hold_steps=[v//20 for v in args.hold_ms]) if args.hold_ms else CalmEnv(args.stage)
        model=make_calm(env,body,predictor_identity(metadata),seed=args.seed,learning_rate=args.learning_rate or 3e-4)
    evaluate=evaluate_high if upper else evaluate_calm
    save=save_high if upper else save_training_calm
    warmup=None
    if not upper:
        if args.freeze_encoder:model.encoder_frozen=True
        model.policy.mlp_extractor.encoder.requires_grad_(not getattr(model,'encoder_frozen',False))
        if args.disc_rounds is not None:model.disc_extra_rounds=args.disc_rounds-1
        if args.disc_warmup:
            warmup_started=time.monotonic()
            warmup={'before':discriminator_audit(model,args.stage),'groups':args.disc_warmup}
            unchanged=parameter_hash(model.policy)
            for _ in range(args.disc_warmup):update_discriminator_only(model)
            if parameter_hash(model.policy)!=unchanged:raise RuntimeError('D warmup changed policy/E')
            model.disc_warmup_groups=getattr(model,'disc_warmup_groups',0)+args.disc_warmup
            warmup['after']=discriminator_audit(model,args.stage)
            warmup['elapsed_s']=time.monotonic()-warmup_started
    if upper and (not args.resume or getattr(model,'task_sampling_stage',-1)!=args.stage):
        configure_motion_sampling(model,env)
    fixed=parameter_hash(env.executor.policy if upper else model.policy.mlp_extractor.predictor)
    initial=model.num_timesteps;started=time.monotonic()
    summary={'status':'running','mode':args.mode,'initial_steps':initial,'maximum_additional_steps':args.steps,
        'stage':args.stage,'seed':model.seed,'learning_rate':model.learning_rate,'block':args.block,
        'cpu_affinity':sorted(os.sched_getaffinity(0)),'torch_threads':torch.get_num_threads(),
        'step_unit':'upper100ms decisions' if upper else 'muscle20ms intervals',
        'selection':'validation native failures,tracking diagnostic pass,RMSE; never test',
        'method':'upper task PPO over frozen CALM executor' if upper else 'pure conditional adversarial PPO; no task tracking reward',
        'history':[],'discriminator_warmup':warmup,
        'discriminator_rounds':None if upper else 1+getattr(model,'disc_extra_rounds',0),
        'encoder_frozen':False if upper else getattr(model,'encoder_frozen',False)}
    if not upper:summary['code_hold_steps']=list(getattr(env,'hold_steps',(10,50)))
    else:summary['lower_execution']=env.executor.execution_mode
    val=evaluate(model,args.stage);train=evaluate(model,args.stage,'train')
    summary['initial_validation']=val;summary['initial_train']=train
    best_key=rank(val,upper);summary['best_steps']=initial
    save(model,env,args.output/'initial.zip');save(model,env,args.output/'best.zip')
    write_json(args.output/'summary.json',summary)
    stale=0;stop='fixed_step_budget'
    for _ in range(args.steps//args.block):
        model.learn(args.block,reset_num_timesteps=False,callback=ScheduledHighCallback() if upper else ScheduledCalmCallback())
        if parameter_hash(env.executor.policy if upper else model.policy.mlp_extractor.predictor)!=fixed:
            raise RuntimeError('Frozen executor/physical encoder changed')
        backoff_rejected_rollout(model,model.progress)
        val=evaluate(model,args.stage);train=evaluate(model,args.stage,'train');key=rank(val,upper)
        improved=key<best_key
        if improved:
            best_key=key;summary['best_steps']=model.num_timesteps;save(model,env,args.output/'best.zip');stale=0
        else:stale+=1
        row={'steps':model.num_timesteps,'train':train,'validation':val,'ppo':model.last_audit,
             'learning_rate':model.learning_rate}
        if not upper:
            row['discriminator_validation']=discriminator_audit(model,args.stage)
            causal=np.asarray(model.pending_history).reshape(-1,10,2)[:,-1]
            row['sampled_rollout_q_mm_percentiles']=np.percentile(causal[:,0]*50,[5,50,95]).tolist()
            row['sampled_rollout_speed_mm_s_rms']=float(np.sqrt(np.mean((causal[:,1]*100)**2)))
        summary['history'].append(row)
        save(model,env,args.output/'last.zip')
        summary.update(trained_steps=model.num_timesteps,elapsed_s=time.monotonic()-started)
        write_json(args.output/'summary.json',summary)
        print(f"{args.mode} {model.num_timesteps} train={train['passed']}/{train['total']} "
              f"val={val['passed']}/{val['total']} q={val['position_rmse_m']*1000:.2f}mm "
              f"fail={val['failures']} SGD={model.last_audit['accepted_steps']} LR={model.learning_rate:g}",flush=True)
        if stale>=4:
            stop='no_validation_improvement_four_blocks';break
    summary.update(status='complete',stop_reason=stop,elapsed_s=time.monotonic()-started,trained_steps=model.num_timesteps)
    write_json(args.output/'summary.json',summary);model.get_env().close()


if __name__=='__main__':main()
