"""Direct v1.1: continue last204800 with full train+validation monitoring."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from myo import vertical_kinematic_skills_full_bank as c
from myo.vertical_acceleration_protocol import PHASES


def write(path,data):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');temp.replace(path)


def append(path,data):
    with Path(path).open('a') as f:f.write(json.dumps(data,allow_nan=False)+'\n')


class Callback(BaseCallback):
    def _on_step(self):return True


def compact(panel):return {k:v for k,v in panel.items() if k!='cases'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=c.ROOT/'runs/kinematic_skills/fullbank1')
    p.add_argument('--resume',type=Path)
    p.add_argument('--parent',type=Path,default=c.ROOT/'runs/kinematic_skills/direct1/last.zip')
    p.add_argument('--lower',type=Path,default=c.ROOT/'runs/muscle_kinematic/speed50/best.zip')
    args=p.parse_args()
    torch.set_num_threads(1);torch.set_flush_denormal(True)
    args.output.mkdir(parents=True,exist_ok=True)
    dataset=c.ServoDataset()
    lower_model,lower_meta=c.load_lower(args.lower)
    lower_hash=c.parameter_hash(lower_model.policy)
    if args.resume:
        model,env,_=c.load(args.resume,lower_model,lower_meta,resume=True)
        if model.study.get('stop_reason') not in (None,'interrupted'):
            raise ValueError('Finished skill study requires a versioned continuation')
        model.study.update(status='running',stop_reason=None)
    else:
        if (args.output/'protocol.json').exists():raise FileExistsError('Use --resume; preserve the study')
        model,env,metadata=c.parent.load(args.parent,lower_model,lower_meta,resume=True)
        dataset=env.dataset
        initial=c.evaluate_monitor(model,dataset,lower_model,lower_meta)
        parent_panels=json.loads((args.parent.parent/'last_evaluation.json').read_text())
        expected=c.combine_panels(parent_panels['train'],parent_panels['validation'])
        if initial!=expected:raise AssertionError('Initial native train/dev replay differs from parent')
        c.promote_study(model,initial,metadata)
        actual=dict(observation=env.observation_space.shape[0],actions=env.action_space.shape[0],
            encoder_output=model.policy.mlp_extractor.encoder[-1].out_features,
            actor_inputs=model.policy.mlp_extractor.policy_net[0].in_features,
            discriminator_inputs=model.discriminator.body[0].in_features)
        if actual!=dict(observation=60,actions=2,encoder_output=8,actor_inputs=26,discriminator_inputs=40):
            raise ValueError(f'Actual CALM network differs: {actual}')
        resolved=dict(study='SKILL-KINEMATIC-DIRECT-01',version='1.1',contract=c.contract(dataset,lower_meta),
            actual_shapes=actual,protocol_sha256=c.sha256(c.ROOT/'docs/kinematic-skills-full-bank-protocol.md'),
            parent=dict(path=str(args.parent),sha256=c.PARENT_SHA,steps=c.PARENT_STEPS,
                initial_native_replay=True,initial_monitor=model.study['monitor'],
                original_monitor=model.ancestor_study['monitor']),
            lower_policy_sha256=lower_hash,phases=PHASES,rollout=1024,batch=128,epochs=10,
            python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
            affinity=sorted(os.sched_getaffinity(0)),threads=torch.get_num_threads(),
            started_utc=datetime.now(timezone.utc).isoformat())
        write(args.output/'protocol.json',resolved)
        (args.output/'protocol.snapshot.md').write_bytes((c.ROOT/'docs/kinematic-skills-full-bank-protocol.md').read_bytes())
        sources=args.output/'sources';sources.mkdir()
        for name in resolved['contract']['sources']:
            target=sources/name;target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes((c.ROOT/name).read_bytes())
        append(args.output/'evaluations.jsonl',initial)
        write(args.output/'best_monitor.json',initial)
        c.save(model,env,args.output/'initial.zip')
        c.save(model,env,args.output/'best.zip');c.save(model,env,args.output/'last.zip')
        print('INITIAL '+json.dumps(compact(initial)),flush=True)
    monitor=c.Monitor(**model.study['monitor'])
    stop=None;started=time.monotonic();prior=model.study['elapsed_s']
    try:
        # A failed D fit can be recovered without silently advancing another motor rollout.
        if model.pending_h:
            bootstrap=not model.bootstrap_done
            h,r=np.asarray(model.pending_h),np.asarray(model.pending_r)
            model.fit_discriminator();model.bootstrap_done=True
            if bootstrap:
                model.bootstrap_reward_audit=model.physical_bootstrap_audit(h,r)
                if not model.bootstrap_reward_audit['passed']:
                    raise c.RewardGateFailure(str(model.bootstrap_reward_audit))
        while stop is None:
            began=time.monotonic()
            model.learn(1024,reset_num_timesteps=False,callback=Callback())
            audit=dict(steps=model.num_timesteps,phase=monitor.phase,lr=float(model.learning_rate),
                concentration=model.concentration,lower_decisions=4*model.num_timesteps,
                elapsed_s=time.monotonic()-began,**model.last_audit)
            append(args.output/'updates.jsonl',audit);print(json.dumps(audit),flush=True)
            if not audit.get('bootstrap_only') and audit['accepted_steps']==0:
                model.learning_rate=max(1e-7,float(model.learning_rate)/2);model._setup_lr_schedule()
                for g in model.policy.optimizer.param_groups:g['lr']=model.learning_rate
                model.study['events'].append(dict(steps=model.num_timesteps,kind='whole_rollout_KL_backoff',lr=model.learning_rate))
            if model.num_timesteps%8192:continue
            panel=c.evaluate_monitor(model,dataset,lower_model,lower_meta)
            append(args.output/'evaluations.jsonl',panel)
            previous=monitor.phase;stop=monitor.observe(model.num_timesteps,panel)
            if previous!=monitor.phase:
                c.configure_phase(model,monitor.phase)
                model.study['events'].append(dict(steps=model.num_timesteps,kind='phase',phase=monitor.phase))
            model.study['monitor']=asdict(monitor)
            model.study['elapsed_s']=prior+time.monotonic()-started
            rank=[panel['failures'],panel['mean_profile_mse']]
            if rank<model.study['best_rank']:
                model.study['best_rank'],model.study['best_steps']=rank,model.num_timesteps
                write(args.output/'best_monitor.json',panel);c.save(model,env,args.output/'best.zip')
            write(args.output/'last_monitor.json',panel);c.save(model,env,args.output/'last.zip')
            print('EVALUATION '+json.dumps(compact(panel)),flush=True)
    except KeyboardInterrupt:stop='interrupted'
    except c.DiscriminatorFailure as error:
        stop='discriminator_plateau' if 'plateau' in str(error) else 'discriminator_budget'
        write(args.output/'failure.json',dict(steps=model.num_timesteps,error=str(error),qa=model.discriminator_quality()))
    except c.RewardGateFailure as error:
        stop='reward_gate_failed';write(args.output/'failure.json',dict(steps=model.num_timesteps,error=str(error),physical_reward_audit=model.bootstrap_reward_audit))
    except FloatingPointError as error:
        stop='numerical_failure';write(args.output/'failure.json',dict(steps=model.num_timesteps,error=str(error)))
    model.study.update(status='complete' if stop in ('success','motor_plateau') else 'stopped',
        stop_reason=stop,monitor=asdict(monitor),elapsed_s=prior+time.monotonic()-started)
    if lower_hash!=c.parameter_hash(lower_model.policy):raise RuntimeError('Frozen muscle policy changed')
    c.save(model,env,args.output/'last.zip')
    summary=dict(steps=model.num_timesteps,new_steps=model.num_timesteps-c.PARENT_STEPS,
        lower_decisions=4*model.num_timesteps,
        discriminator_updates=model.disc_updates,accepted_PPO_updates=model.accepted_steps,
        rejected_PPO_updates=model.rejected_steps,study=model.study,lower_unchanged=True,final_evaluation_complete=False)
    write(args.output/'summary.json',summary)
    if stop in ('success','motor_plateau','discriminator_plateau','discriminator_budget'):
        env.close()
        for name in ('best','last'):
            selected,other,_=c.load(args.output/f'{name}.zip',lower_model,lower_meta)
            result={split:c.evaluate(selected,dataset,lower_model,lower_meta,split) for split in ('train','validation','test')}
            for split in ('validation','test'):
                result['sampled_'+split]=c.evaluate(selected,dataset,lower_model,lower_meta,split,
                    deterministic=False,seeds=range(801,817),samples=False)
            write(args.output/f'{name}_evaluation.json',result)
            other.close()
        summary['final_evaluation_complete']=True;write(args.output/'summary.json',summary)
    else:env.close()
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
