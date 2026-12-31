"""Pinned reward-only study: weaker velocity cost, fixed q/v acceptance."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import torch
from stable_baselines3.common.callbacks import BaseCallback

from myo import vertical_kinematic_reward as e
from myo.train_vertical_hierarchy import backoff_rejected_rollout


def write(path,value):
    p=Path(path);temp=p.with_suffix(p.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(p)


class Capture(BaseCallback):
    def _on_rollout_start(self):backoff_rejected_rollout(self.model,self.model.study)
    def _on_step(self):return True


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=e.ROOT/'runs/muscle_length_ppo/dataset.pt')
    p.add_argument('--output',type=Path,default=e.ROOT/'runs/muscle_kinematic/speed50')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume',type=Path)
    args=p.parse_args();torch.set_num_threads(1);torch.set_flush_denormal(True)
    if e.sha256(args.dataset)!=e.DATA_SHA:raise ValueError('Use the pinned native bank')
    args.output.mkdir(parents=True,exist_ok=bool(args.resume))
    started=time.monotonic()
    if args.resume:
        model,env,_=e.load(args.resume,resume=True)
        if model.study['stop_reason'] is not None:raise ValueError('Finished run needs a protocol revision')
        started-=model.study['elapsed_s']
        if args.resume.parent.resolve()!=args.output.resolve():raise ValueError('Resume in the original run directory')
    else:
        model,env=e.make_model(args.dataset,n_steps=128 if args.smoke else 4096,n_epochs=1 if args.smoke else 10)
        model.study=dict(run_id='MKR0-smoke' if args.smoke else 'MKR1-speed50',status='running',
            stop_reason=None,best_steps=0,best_key=None,monitor=asdict(e.Monitor()),events=[],history=[],elapsed_s=0.)
    if not args.smoke:e.verify_training_configuration(model)
    assert env.observation_space.shape==(29,) and model.policy.mlp_extractor.policy_net[0].in_features==28
    resolved=e.contract(args.dataset);write(args.output/'protocol.json',resolved)
    for path in resolved['sources']:
        dest=args.output/'sources'/path;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():dest.write_bytes((e.ROOT/path).read_bytes())
    monitor=e.Monitor(**model.study['monitor']);study=model.study

    def persist(name='last.zip'):
        study.update(monitor=asdict(monitor),elapsed_s=time.monotonic()-started,trained_steps=model.num_timesteps)
        e.save(model,env,args.output/name);write(args.output/'summary.json',study)

    def panel():
        train=e.evaluate(model,args.dataset,'train');dev=e.evaluate(model,args.dataset,'validation')
        return dict(train=train,validation=dev,combined=e.combined(train,dev))

    if not args.resume:
        initial=panel();monitor.anchor=initial['combined']['mean_profile_mse']
        study['best_key']=[initial['combined']['failures'],monitor.anchor]
        write(args.output/'initial_evaluation.json',initial);persist('best.zip');persist('start.zip')
        print('INITIAL '+json.dumps(initial['combined']),flush=True)
    persist()
    if args.smoke:
        model.learn(128,reset_num_timesteps=False,callback=Capture())
        study.update(status='complete',stop_reason='smoke_only')
        write(args.output/'smoke_audit.json',model.last_audit);persist()
        print('SMOKE '+json.dumps(model.last_audit),flush=True);env.close();return
    try:
        while study['stop_reason'] is None:
            began=time.monotonic();model.learn(4096,reset_num_timesteps=False,callback=Capture())
            row=dict(steps=model.num_timesteps,phase=monitor.phase,lr=float(model.learning_rate),
                k=model.concentration,elapsed_s=time.monotonic()-began,**model.last_audit)
            with (args.output/'updates.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
            print('UPDATE '+json.dumps(row),flush=True)
            if model.num_timesteps%32768:continue
            measured=panel();key=[measured['combined']['failures'],measured['combined']['mean_profile_mse']]
            old_phase,old_start=monitor.phase,monitor.phase_start
            reason=monitor.observe(model.num_timesteps,measured['combined'])
            if old_phase=='probe' and model.num_timesteps-old_start>=32768 and reason!='success':
                improved=key[1]<=study['probe_anchor']*(1-e.PROTOCOL['significant_fraction'])
                reason=None if improved else 'motor_plateau'
                if improved:monitor.phase,monitor.phase_start,monitor.stale='post_probe',model.num_timesteps,0
            compact=dict(steps=model.num_timesteps,phase=old_phase,combined=measured['combined'],
                train_pass=measured['train']['successes'],dev_pass=measured['validation']['successes'])
            study['history'].append(compact);write(args.output/f'evaluation_{model.num_timesteps:07d}.json',measured)
            if old_phase!=monitor.phase:
                if monitor.phase=='probe':study['probe_anchor']=monitor.anchor
                e.configure_phase(model,monitor.phase)
                study['events'].append(dict(steps=model.num_timesteps,phase=monitor.phase))
                persist(old_phase+'_end.zip')
            if key<study['best_key']:
                study['best_key'],study['best_steps']=key,model.num_timesteps;persist('best.zip')
            study['stop_reason']=reason;persist();print('EVAL '+json.dumps(compact),flush=True)
    except KeyboardInterrupt:study['stop_reason']='interrupted'
    except FloatingPointError as error:
        study['stop_reason']='numerical_failure';write(args.output/'failure.json',dict(error=str(error)))
    study.update(status='evaluating',final_evaluation_complete=False);persist();env.close()
    if study['stop_reason'] not in ('success','motor_plateau'):return
    for label in ('best','last'):
        candidate,other,_=e.load(args.output/f'{label}.zip')
        result={split:e.evaluate(candidate,args.dataset,split) for split in ('train','validation','test')}
        result['sampled_test']=e.evaluate(candidate,args.dataset,'test',deterministic=False,
            seeds=e.PROTOCOL['sampled_seeds'],samples=False)
        write(args.output/f'{label}_evaluation.json',result)
        if label=='best':
            transfer={split:e.evaluate(candidate,args.dataset,split,starts=(0,90)) for split in ('train','validation','test')}
            passed=all(x['successes']==x['total'] and not x['failures'] for x in transfer.values())
            write(args.output/'transfer_gate.json',dict(passed=passed,panels=transfer))
            study['transfer_gate_passed']=passed
        other.close()
    study.update(status='complete',final_evaluation_complete=True,elapsed_s=time.monotonic()-started)
    write(args.output/'summary.json',study)
    print('STOP '+json.dumps(study),flush=True)


if __name__=='__main__':main()
