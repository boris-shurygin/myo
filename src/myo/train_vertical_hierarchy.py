"""PPO task learning over frozen muscle skills; no trajectory teacher at runtime."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

import torch
from stable_baselines3.common.callbacks import BaseCallback

from .train_vertical_ppo import write_json
from .vertical_motion_ppo import parameter_hash
from .vertical_hierarchy import (HierarchyEnv, executor_bundle, make_high,
                                 save_high, load_high, evaluate_high, tasks)
from .vertical_repertoire import load_executor_bundle
from .vertical_code_chart import restrict_chart,hold_curve


def rank(result):
    return result["failures"], -result["passed"], result["scored_rmse_m"]


def configure_gae(model, value):
    model.gae_lambda=value
    model.rollout_buffer.gae_lambda=value


def velocity_reward_delta(model, info):
    """Replace only the velocity term, on actual native20ms outcomes."""
    config=getattr(model,'training_reward_config',None)
    if config is None:return 0.
    native=config['native_reward']
    scale=config['velocity_scale_m_s']
    old=native['velocity_scale_m_s']
    weight=native['velocity_weight']*native['training_multiplier']
    return sum(.99**i*weight*(math.exp(-((row[2]-row[4])/scale)**2)-
                             math.exp(-((row[2]-row[4])/old)**2))
               for i,row in enumerate(info['lower_samples']))


def save_training_high(model, env, path):
    save_high(model,env,path)
    metadata_path=Path(str(path)+'.metadata.json')
    metadata=json.loads(metadata_path.read_text())
    metadata['training_reward_config']=getattr(model,'training_reward_config',None)
    metadata['task_sampling_sequence']=getattr(model,'task_sampling_sequence',[])
    metadata['ppo_hyperparameters']={k:getattr(model,k) for k in
        ('gamma','gae_lambda','n_steps','batch_size','n_epochs','learning_rate')}
    metadata['actor_velocity_calibration']=getattr(model,'actor_velocity_calibration',None)
    write_json(metadata_path,metadata)


def load_training_high(path, *, resume=False):
    model,env,metadata=load_high(path,resume=resume)
    if metadata.get('training_reward_config')!=getattr(model,'training_reward_config',None):
        raise ValueError('Upper training reward identity mismatch')
    if ('task_sampling_sequence' in metadata and
            metadata['task_sampling_sequence']!=getattr(model,'task_sampling_sequence',[])):
        raise ValueError('Upper sampling identity mismatch')
    if 'ppo_hyperparameters' in metadata and any(getattr(model,k)!=v for k,v in metadata['ppo_hyperparameters'].items()):
        raise ValueError('Upper PPO hyperparameter identity mismatch')
    if metadata.get('actor_velocity_calibration')!=getattr(model,'actor_velocity_calibration',None):
        raise ValueError('Upper actor calibration identity mismatch')
    return model,env,metadata


def backoff_rejected_rollout(model, progress):
    """A fully rejected rollout is not learning; preserve the guard, lower LR."""
    audit=model.last_audit
    if (not audit or audit['accepted_steps']!=0 or not audit['rejected_kl']
            or progress.get('last_lr_backoff_step')==model.num_timesteps):
        return False
    old=float(model.learning_rate)
    new=max(1e-7,old/2)
    if new>=old:return False
    model.learning_rate=new
    model.lr_schedule=lambda _, value=new:value
    for group in model.policy.optimizer.param_groups:group['lr']=new
    progress['last_lr_backoff_step']=model.num_timesteps
    progress.setdefault('lr_backoffs',[]).append({'steps':model.num_timesteps,'old':old,'new':new,
                                                'rejected_kl':audit['rejected_kl']})
    return True


def configure_motion_sampling(model, env):
    """Interleave three smooth-motion episodes with one acquisition/hold episode."""
    catalog=tasks('train',env.stage)
    moving=[i for i,t in enumerate(catalog) if t.family in ('reach','sine','oscillate','fast_up','slow_up')]
    static=[i for i in range(len(catalog)) if i not in moving]
    if not moving:return False
    sequence=[]
    for i,case in enumerate(static):
        sequence.extend(moving[(3*i+j)%len(moving)] for j in range(3))
        sequence.append(case)
    model.task_sampling_sequence=sequence
    model.task_sampling_cursor=0
    model.task_sampling_stage=env.stage
    return True


class MotionSamplingCallback(BaseCallback):
    def _queue(self, advance=False):
        sequence=getattr(self.model,'task_sampling_sequence',[])
        if not sequence:return
        if advance:self.model.task_sampling_cursor=(self.model.task_sampling_cursor+1)%len(sequence)
        # VecEnv already returned the current/reset observation. Only select the
        # NEXT episode; never replace its goal underneath a recorded observation.
        env=self.training_env.envs[0].unwrapped
        env.case_index=sequence[self.model.task_sampling_cursor]

    def _on_rollout_start(self):self._queue()

    def _on_step(self):
        self.locals['rewards'][0]+=velocity_reward_delta(self.model,self.locals['infos'][0])
        if self.locals['dones'][0]:self._queue(advance=True)
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executor", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", type=int, choices=(0,1,2), default=0)
    parser.add_argument("--steps", type=int, default=32768)
    parser.add_argument("--block", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--code-components", type=int, help="Explicit leading train-code dimensions for a fresh upper policy")
    parser.add_argument('--code-chart',choices=('pca','hold_curve'),default='pca')
    parser.add_argument('--upper-repeat',type=int,choices=(1,2,3,4,5),default=5)
    parser.add_argument('--focus-moving',action='store_true',help='75% smooth-motion episodes,25% acquisition/hold replay')
    parser.add_argument('--velocity-scale',type=float,help='Explicit PPO velocity reward scale in m/s; native reward remains separately defined')
    parser.add_argument('--gae-lambda',type=float,help='Explicit upper-decision GAE lambda; defaults preserve physical trace time')
    args = parser.parse_args()
    if args.block<=0 or args.steps<=0 or args.block%1024 or args.steps%args.block:
        parser.error("Positive complete rollouts/blocks required")
    if not args.executor and not args.resume:
        parser.error("Choose a frozen executor or resume")
    if args.resume and args.code_components is not None:
        parser.error("Resume preserves the saved code chart")
    if args.code_chart=='hold_curve' and args.code_components is not None:
        parser.error('Hold-curve chart has one coordinate')
    if args.velocity_scale is not None and (not math.isfinite(args.velocity_scale) or args.velocity_scale<=0):
        parser.error('Positive finite velocity reward scale required')
    if args.gae_lambda is not None and not 0<=args.gae_lambda<=1:
        parser.error('GAE lambda must be in[0,1]')
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    same_stage = False
    if args.resume:
        model, env, _ = load_training_high(args.resume, resume=True)
        same_stage = env.stage == args.stage
        if not same_stage:
            env.stage = args.stage
            model.progress = {"history":[],"stale":0,"confirmations":0}
        if args.learning_rate is not None:
            model.learning_rate=args.learning_rate
            model.lr_schedule=lambda _:args.learning_rate
            for group in model.policy.optimizer.param_groups:group["lr"]=args.learning_rate
    else:
        bundle=load_executor_bundle(args.executor)
        bundle=hold_curve(bundle) if args.code_chart=='hold_curve' else restrict_chart(bundle,args.code_components)
        env=HierarchyEnv(bundle,args.stage,upper_repeat=args.upper_repeat)
        model=make_high(env,seed=args.seed,learning_rate=args.learning_rate or 3e-4)
    frozen=parameter_hash(env.executor.policy)
    progress=model.progress
    if args.gae_lambda is not None and args.gae_lambda!=model.gae_lambda:
        progress.setdefault('gae_changes',[]).append({'steps':model.num_timesteps,'old':model.gae_lambda,'new':args.gae_lambda})
        configure_gae(model,args.gae_lambda)
        progress['stale']=0;progress.pop('motion_anchor',None)
    if args.velocity_scale is not None:
        previous=getattr(model,'training_reward_config',None)
        config={'schema':'myo.vertical_upper_reward.v1','native_reward':env.contract()['reward'],
                'velocity_scale_m_s':args.velocity_scale,'change':'only velocity-error scale; q/effort/failure unchanged',
                'native_discount_per_interval':.99}
        if config!=previous:
            progress.setdefault('reward_changes',[]).append({'steps':model.num_timesteps,'previous':previous,'new':config})
            progress['stale']=0;progress.pop('motion_anchor',None)
        model.training_reward_config=config
    if args.focus_moving or getattr(model,'task_sampling_sequence',[]):
        if not getattr(model,'task_sampling_sequence',[]) or getattr(model,'task_sampling_stage',None)!=env.stage:
            if configure_motion_sampling(model,env):
                progress['stale']=0
                progress.pop('motion_anchor',None)
    initial_steps=model.num_timesteps
    summary={"status":"running","initial_steps":initial_steps,"maximum_additional_steps":args.steps,
        "seed":model.seed,"stage":args.stage,"learning_rate":model.learning_rate,
        'step_unit':'upper policy decisions','maximum_additional_muscle_steps':args.steps*env.upper_repeat,
        'upper_repeat':env.upper_repeat,'muscle_dt_s':.02,'upper_dt_s':env.upper_repeat*.02,
        'gamma':model.gamma,'gae_lambda':model.gae_lambda,'n_steps':model.n_steps,
        'task_sampling_sequence':getattr(model,'task_sampling_sequence',[]),
        'sampling':'3 smooth motions,1 acquisition/hold' if getattr(model,'task_sampling_sequence',[]) else 'uniform catalog',
        'training_reward_config':getattr(model,'training_reward_config',None),
        'native_episode_reward':'Monitor reports original environment reward; PPO velocity replacement is serialized separately',
        "executor_sha256":model.executor_bundle["parent_sha256"],"chart":model.executor_bundle["chart"],
        "cpu_affinity":sorted(os.sched_getaffinity(0)),"torch_threads":torch.get_num_threads(),
        "network":"independent actor/critic4x128 SiLU; bounded Beta over fixed train-code coordinates",
        "objective":"task q/v tracking reward only; no reference-window input, no teacher codes",
        "gate":"5mm and30mm/s for90% scored time; steps allow1s acquisition; no physical failure",
        "selection":"validation failures, pass count, scored position RMSE; never test",
        "progress":progress}
    validation=evaluate_high(model,args.stage)
    training=evaluate_high(model,args.stage,"train")
    summary.update(initial_validation=validation,initial_train=training)
    if "best_key" not in progress:
        progress.update(best_key=list(rank(validation)),anchor=list(rank(validation)),
                        best_steps=model.num_timesteps,best_validation=validation)
    save_training_high(model,env,args.output/"initial.zip")
    if same_stage:
        parent=args.resume if model.num_timesteps==progress["best_steps"] else args.resume.parent/"best.zip"
        metadata=json.loads(Path(str(parent)+".metadata.json").read_text())
        if (metadata["trained_steps"]!=progress["best_steps"] or metadata["contract"]!=env.contract()
                or metadata["checkpoint_sha256"]!=hashlib.sha256(parent.read_bytes()).hexdigest()):
            raise ValueError("Parent best hierarchy mismatch")
        shutil.copyfile(parent,args.output/"best.zip")
        shutil.copyfile(Path(str(parent)+".metadata.json"),args.output/"best.zip.metadata.json")
    else:save_training_high(model,env,args.output/"best.zip")
    started=time.monotonic()
    audit=[]

    class Audit(MotionSamplingCallback):
        def _on_rollout_start(self):
            super()._on_rollout_start()
            if model.last_audit and (not audit or audit[-1]["steps"]!=model.num_timesteps):
                audit.append({"steps":model.num_timesteps,**model.last_audit})
            if backoff_rejected_rollout(model,progress):
                print(f'Fully rejected rollout: LR reduced to{model.learning_rate:g}; KL guard unchanged',flush=True)

    summary["updates"]=audit
    write_json(args.output/"summary.json",summary)
    stop="fixed_step_budget"
    for _ in range(args.steps//args.block):
        model.learn(args.block,reset_num_timesteps=False,callback=Audit())
        if not audit or audit[-1]["steps"]!=model.num_timesteps:
            audit.append({"steps":model.num_timesteps,**model.last_audit})
        if parameter_hash(env.executor.policy)!=frozen:raise RuntimeError("Frozen executor changed")
        validation=evaluate_high(model,args.stage)
        training=evaluate_high(model,args.stage,"train")
        key=rank(validation);improved=key<tuple(progress["best_key"])
        if improved:progress.update(best_key=list(key),best_steps=model.num_timesteps,best_validation=validation)
        anchor=progress["anchor"]
        meaningful=key[:2]<tuple(anchor[:2]) or (key[:2]==tuple(anchor[:2]) and anchor[2]-key[2]>=max(.00025,.02*anchor[2]))
        if meaningful:progress["anchor"],progress["stale"]=list(key),0
        else:progress["stale"]+=1
        moving=[c['scored_rmse_m'] for c in validation['cases']
                if c['task']['family'] in ('reach','sine','oscillate','fast_up','slow_up')]
        if moving:
            error=sum(moving)/len(moving)
            motion_anchor=progress.setdefault('motion_anchor',error)
            if motion_anchor-error>=max(.00025,.02*motion_anchor):
                progress['motion_anchor']=error
                progress['stale']=0
        ready=validation["passed"]==validation["total"] and training["passed"]==training["total"]
        progress["confirmations"]=progress["confirmations"]+1 if ready else 0
        progress["history"].append({"steps":model.num_timesteps,"validation":validation,"train":training})
        if improved:save_training_high(model,env,args.output/"best.zip")
        save_training_high(model,env,args.output/"last.zip")
        summary.update(trained_steps=model.num_timesteps,elapsed_s=time.monotonic()-started,
                       current_learning_rate=model.learning_rate)
        write_json(args.output/"summary.json",summary)
        print(f"steps={model.num_timesteps} train={training['passed']}/{training['total']} "
              f"val={validation['passed']}/{validation['total']} q={validation['scored_rmse_m']*1000:.3f}mm "
              f"fail={validation['failures']} stale={progress['stale']}",flush=True)
        if progress["confirmations"]>=2:stop="ready_twice";break
        recent=progress["history"][-5:]
        train_improving=len(recent)<5 or any(rank(r["train"])<rank(recent[0]["train"]) for r in recent[1:])
        if progress["stale"]>=4 and not train_improving:stop="validation_and_train_plateau";break
    summary.update(status="complete",stop_reason=stop,trained_steps=model.num_timesteps,
                   muscle_control_steps=model.num_timesteps*env.upper_repeat,
                   elapsed_s=time.monotonic()-started,selection_frozen_before_test=progress["best_steps"])
    write_json(args.output/"summary.json",summary)
    model.get_env().close()


if __name__=="__main__":main()
