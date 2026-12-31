"""Continue joint PPO until measured train/dev plateau or a tenfold cap."""
import argparse
import copy
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from experiment_vertical_alternating import retention
from myo.vertical_consistent_exploration import evaluate, set_exploration
from myo.vertical_joint_ppo import likelihood_audit
from myo.vertical_joint_training import (PlateauMonitor, load_training, migrate,
    save_training, sha, sources)
from myo.vertical_motion_ppo import parameter_hash


def write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def brief(result):
    return {k:v for k,v in result.items() if k != 'cases'}


def metrics(result):
    return {**brief(result),'cases':[{k:v for k,v in c.items() if k != 'samples'}
                                   for c in result['cases']]}


def assessment(upper,lower):
    return dict(train_mean=metrics(evaluate(upper,lower,'train')),
        validation_mean=metrics(evaluate(upper,lower)),
        validation_sample=metrics(evaluate(upper,lower,sampled=True)))


def rank(result):
    return (result['passed'],min(c['in_tolerance'] for c in result['cases']),-result['scored_rmse_m'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,default=Path('runs/vertical_joint_ppo/joint_full/last'))
    p.add_argument('--initial',type=Path,default=Path('runs/vertical_joint_ppo/joint_full/initial'))
    p.add_argument('--output',type=Path,default=Path('runs/vertical_joint_extended'))
    p.add_argument('--resume',type=Path)
    p.add_argument('--cap',type=int,default=307200)
    p.add_argument('--minimum-new',type=int,default=122880)
    p.add_argument('--patience',type=int,default=6)
    p.add_argument('--check-every',type=int,default=15360)
    args=p.parse_args()
    torch.set_num_threads(1)
    if args.resume:
        upper,lower,collector,monitor,state=load_training(args.resume)
        plan=state['plan']
        if plan['runner_sha256'] != sha(__file__):
            raise ValueError('Extended runner source mismatch')
        if state['status'] != 'running':
            raise ValueError('Completed run needs an explicit new plan, not an implicit resume')
        # Resume uses stored cap/minimum/patience; CLI defaults do not reset it.
        args.output=Path(plan['output'])
    else:
        if (args.cap <= 30720 or (args.cap-30720)%1280
                or args.check_every <= 0 or args.check_every%1280
                or args.minimum_new < 0 or args.patience < 1):
            p.error('Positive aligned cap/check period and valid plateau protocol required')
        args.output.mkdir(exist_ok=False)
        plan=dict(output=str(args.output),parent=str(args.parent),initial=str(args.initial),
            parent_metadata_sha256=sha(args.parent/'metadata.json'),initial_metadata_sha256=sha(args.initial/'metadata.json'),
            pilot_native_steps=30720,total_cap=args.cap,new_cap=args.cap-30720,
            minimum_new_steps=args.minimum_new,patience=args.patience,check_every=args.check_every,
            rollout_native=1280,epochs=10,seed=91000,runner_sha256=sha(__file__),sources=sources(),
            plateau='No new pass record, no >=2% RMSE record, no >=1pp per-case tolerance record in ANY train/dev monitor',
            monitors=['train_mean','validation_mean','validation_sample_one_fixed_noise_seed'],
            schedule='Continue last LR/noise, no annealing restart; zero-accepted-update actor LR backoff only',
            selection='Development mean lexicographic pass count, worst-case fraction, negative RMSE; never test',
            migration='Weights/optimizers/value preserved; explicit new physical episode/RNG phase')
        write(args.output/'plan.json',plan)
        (args.output/'runner.py').write_text(Path(__file__).read_text())
        upper,lower,collector=migrate(args.parent,args.initial)
        # Keep the reached last-stage distribution and all optimizer slots.
        e=copy.deepcopy(lower.task_contract['exploration'])
        set_exploration(lower,e['ratio'],lower.learning_rate,e['critic_lr'])
        monitor=PlateauMonitor(args.minimum_new,args.patience)
        results=assessment(upper,lower)
        monitor.observe(0,results)
        state=dict(plan=plan,status='running',history=[],baseline=results,
            best_steps=0,best_rank=rank(results['validation_mean']),
            initial_accepted=dict(lower=lower.accepted_steps,upper=upper.accepted_steps),
            initial_hashes=dict(lower=parameter_hash(lower.policy),upper=parameter_hash(upper.policy)),
            frozen=dict(encoder=parameter_hash(lower.policy.mlp_extractor.encoder),predictor=parameter_hash(lower.policy.mlp_extractor.predictor)),
            accepted_updates=dict(lower=0,upper=0),elapsed_s=0.,
            cpu_affinity=sorted(os.sched_getaffinity(0)),torch_threads=torch.get_num_threads())
        save_training(upper,lower,collector,monitor,state,args.output/'initial')
        save_training(upper,lower,collector,monitor,state,args.output/'best')
        write(args.output/'summary.json',state)
    start=time.monotonic(); previous_elapsed=state['elapsed_s']
    while collector.native_total < plan['new_cap']:
        rollout=collector.collect(plan['rollout_native'])
        audits={name:likelihood_audit(model) for name,model in (('lower',lower),('upper',upper))}
        for audit in audits.values():
            assert audit['max_log_error'] < .002 and audit['max_value_error'] < 2e-5,audits
        arrays={'traces':rollout.pop('traces')}
        for name,model in (('lower',lower),('upper',upper)):
            b=model.rollout_buffer
            for field in ('observations','actions','rewards','values','log_probs','episode_starts','advantages','returns'):
                arrays[f'{name}_{field}']=getattr(b,field).copy()
        np.savez_compressed(args.output/f'rollout_{collector.native_total}.npz',**arrays)
        updates={}
        for name,model in (('lower',lower),('upper',upper)):
            model.n_epochs=plan['epochs']; model._current_progress_remaining=1.
            model.train(); updates[name]=copy.deepcopy(model.last_audit)
            if model.last_audit['accepted_steps'] == 0:
                if name == 'lower':
                    e=lower.task_contract['exploration']
                    set_exploration(lower,e['ratio'],model.learning_rate/2,e['critic_lr'])
                else:
                    model.learning_rate/=2; model._setup_lr_schedule()
                updates[name]['backoff_to']=float(model.learning_rate)
        row=dict(new_steps=collector.native_total,**rollout,likelihood=audits,updates=updates)
        with (args.output/'updates.jsonl').open('a') as stream:
            stream.write(json.dumps(row,allow_nan=False)+'\n')
        state['accepted_updates']={name:model.accepted_steps-state['initial_accepted'][name]
            for name,model in (('lower',lower),('upper',upper))}
        if collector.native_total%plan['check_every'] == 0 or collector.native_total == plan['new_cap']:
            results=assessment(upper,lower)
            plateau=monitor.observe(collector.native_total,results)
            state['history'].append(dict(new_steps=collector.native_total,
                total_steps=collector.native_total+plan['pilot_native_steps'],results=results,
                monitor=copy.deepcopy(monitor.history[-1])))
            state['new_native_steps']=collector.native_total
            state['total_native_steps']=collector.native_total+plan['pilot_native_steps']
            current=rank(results['validation_mean'])
            if current > tuple(state['best_rank']):
                state['best_rank'],state['best_steps']=current,collector.native_total
                state['elapsed_s']=previous_elapsed+time.monotonic()-start
                save_training(upper,lower,collector,monitor,state,args.output/'best')
            if plateau:
                state['status']='train_development_plateau'
            elif collector.native_total == plan['new_cap']:
                state['status']='total_budget_cap'
            state['elapsed_s']=previous_elapsed+time.monotonic()-start
            state['new_native_steps']=collector.native_total
            state['total_native_steps']=collector.native_total+plan['pilot_native_steps']
            save_training(upper,lower,collector,monitor,state,args.output/'last')
            write(args.output/'summary.json',state)
            print('check',state['total_native_steps'],{k:brief(v) for k,v in results.items()},
                  'monitor',monitor.history[-1],flush=True)
            if plateau:
                break
    assert parameter_hash(lower.policy.mlp_extractor.encoder)==state['frozen']['encoder']
    assert parameter_hash(lower.policy.mlp_extractor.predictor)==state['frozen']['predictor']
    # End training FIRST. Test is read-only and never participates in stopping.
    state['elapsed_s']=previous_elapsed+time.monotonic()-start
    a,b,c,_,best_state=load_training(args.output/'best')
    state['best_final']=dict(selected_new_steps=best_state['best_steps'],
        train_mean=evaluate(a,b,'train'),validation_mean=evaluate(a,b),
        validation_sample=evaluate(a,b,sampled=True,seeds=(33000,33001,33002)),
        test_mean=evaluate(a,b,'test'),test_sample=evaluate(a,b,'test',sampled=True,seeds=(33000,33001,33002)),
        old9_mean=retention(a,b,'validation'))
    state['last_test']=dict(mean=evaluate(upper,lower,'test'),
        sample=evaluate(upper,lower,'test',sampled=True,seeds=(33000,33001,33002)))
    state['monitor']=copy.deepcopy(monitor.__dict__)
    # Loading best restored a training RNG. Restore LAST's saved RNG and state
    # before the final resume checkpoint; test evaluation itself preserves RNG.
    c.close()
    u2,l2,c2,m2,s2=load_training(args.output/'last')
    # Model/collector identities are the saved final training boundary.
    assert parameter_hash(u2.policy)==parameter_hash(upper.policy)
    assert parameter_hash(l2.policy)==parameter_hash(lower.policy)
    save_training(u2,l2,c2,m2,state,args.output/'last')
    write(args.output/'summary.json',state)
    print('complete',state['status'],'total',state['total_native_steps'],'best',state['best_steps'],
          {k:brief(v) for k,v in state['best_final'].items() if isinstance(v,dict) and 'passed' in v},flush=True)
    collector.close(); c2.close()


if __name__=='__main__':
    main()
