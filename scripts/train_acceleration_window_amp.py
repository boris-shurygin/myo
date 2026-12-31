"""Run the pinned ACC-WINDOW-03 study, with preflight and strict resume."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import torch

from myo import vertical_acceleration_window_amp as experiment
from myo.body_predictor import load_predictor
from myo.train_vertical_ppo import write_json
from myo.vertical_motion_ppo import parameter_hash


def clean(value):
    if isinstance(value, dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)):
        return [clean(v) for v in value]
    if isinstance(value,(float,np.floating)) and not np.isfinite(value):
        return None
    return value


def key(panel):
    return panel['failures'], panel['mean_m'] if panel['mean_m'] is not None else float('inf')


def compact(panel):
    return {k:v for k,v in panel.items() if k!='cases'}


def preflight(model,output):
    scores=torch.tensor([-2.,-1.,0.,1.,2.,3.,4.])
    mapped=experiment.amp_reward(scores)
    torch.testing.assert_close(mapped,torch.tensor([0.,0.,.75,1.,.75,0.,0.]),rtol=0,atol=0)
    # Cross both the former1.2s reset and a full1024-command rollout boundary.
    env=experiment.WindowEnv();env.reward_evaluator=lambda h: 0.
    env.reset();command=env.physical.excitation.copy()
    for _ in range(1025):
        _,_,terminated,truncated,info=env.step(command)
        assert not terminated and not truncated
    assert env.valid.all() and env.episode==1
    assert abs(env.physical.time-20.5)<1e-8
    continuous=dict(commands=1025,physical_time_s=env.physical.time,
        history_valid=bool(env.valid.all()),administrative_resets=0)
    records=json.loads(experiment.BOOTSTRAP.read_text())
    observations=[];replay_error=0.;control_rows=[]
    for record in records:
        env=experiment.WindowEnv();env.reward_evaluator=lambda h: 0.
        obs,_=env.reset();actual=[];rows=[]
        # Replay the same first1.2s of archived trajectories; collection itself is continuous.
        for sample in record['samples'][:60]:
            observations.append(obs.copy())
            obs,_,_,_,info=env.step(sample['command'])
            actual.append(env.physical.velocity)
            rows.append([env.physical.time,env.physical.position,env.physical.velocity,
                         info['acceleration_m_s2'],*sample['command']])
        replay_error=max(replay_error,float(np.max(abs(np.array(actual)-record['velocities_m_s'][1:61]))))
        h=experiment.windows(np.array(rows)[:,3])/experiment.ACC_SCALE
        rewards=[model.style_reward(a.astype(np.float32)) for a in h]
        control_rows.append(dict(name=record['name'],**experiment.window_metrics(np.array(rows)[:,3]),
                                 reward_mean=float(np.mean(rewards)),samples=rows))
    assert replay_error < 1e-9
    # Actual sensor observations, scalar collection and batched recomputation.
    obs=torch.tensor(np.array(observations[::4]))
    rng=torch.get_rng_state()
    errors={}
    multiplier=model.concentration
    for k in (1.,81.,729.):
        model.concentration=k;model.install_exploration()
        commands=[];log_probs=[]
        with torch.no_grad():
            for item in obs:
                action,_,log_prob=model.policy(item[None])
                commands.append(action);log_probs.append(log_prob)
            actions=torch.cat(commands);old=torch.cat(log_probs)
            recompute=model.policy.evaluate_actions(obs,actions)[1]
        error=float(((recompute-old).exp()-1).abs().max())
        assert error<=1e-8,(k,error)
        assert actions.dtype==torch.float64
        peripheral=torch.tensor([[1e-8,1-1e-8]],dtype=torch.float64).expand(len(obs),-1)
        likelihood=model.policy.evaluate_actions(obs,peripheral)[1]
        grads=torch.autograd.grad(likelihood.mean(),[p for p in model.policy.parameters() if p.requires_grad],allow_unused=True)
        assert all(g is None or torch.isfinite(g).all() for g in grads)
        errors[str(k)]=error
    model.concentration=multiplier;model.install_exploration();torch.set_rng_state(rng)
    result=dict(ratio_recompute_max_errors=errors,physical_replay_velocity_max_error=replay_error,
                reference_windows=len(experiment.windows(experiment.reference())),new_motor_updates=0,
                continuous_collection=continuous,evaluation_seconds=1.2)
    result['reward_formula_points']=dict(scores=scores.tolist(),rewards=mapped.tolist())
    result['readiness']='unchanged parent contrast; separate from AMP environment reward'
    write_json(output/'preflight.json',result)
    write_json(output/'preflight_controls.json',control_rows)
    print('PREFLIGHT',result,flush=True)
    return result


def run(args):
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    started=time.monotonic()
    protocol=experiment.PROTOCOL
    if args.resume:
        model,env,_=experiment.load(args.resume,resume=True)
        study=model.study
        if study['stop_reason'] is not None:
            raise ValueError('Completed study requires an explicit new protocol to continue')
        monitor=experiment.MotorMonitor(**study['motor_monitor'])
        started-=study['elapsed_s']
        previous=Path(study['best_checkpoint'])
        shutil.copy2(previous,args.output/'best.zip')
        shutil.copy2(Path(str(previous)+'.metadata.json'),args.output/'best.zip.metadata.json')
        study['events'].append(dict(kind='resume',parent=str(args.resume),steps=model.num_timesteps))
        experiment.baseline.finish_pending_phase(model)
    else:
        predictor,_,identity=load_predictor(args.predictor)
        model,env=experiment.make_model(predictor,identity)
        initial=experiment.evaluate(model)
        monitor=experiment.MotorMonitor(anchor=key(initial)[1])
        study=dict(status='preflight',stop_reason=None,next='fit',trained_steps=0,elapsed_s=0.,
            best_key=key(initial),best_steps=0,history=[],events=[],last_motor_d_updates=0,
            recovery_stale=0,recovery_score=None,recovery_mean=None,recovery_j=None,
            controls_completed=False,pending_phase=None,
            initialization=dict(policy_sha256=parameter_hash(model.policy),
                discriminator_sha256=parameter_hash(model.discriminator),predictor_identity=identity),
            protocol=protocol,bootstrap_identity=experiment.sha256(experiment.BOOTSTRAP))
        model.study=study
        write_json(args.output/'initial_evaluation.json',clean(initial))
    study['best_checkpoint']=str((args.output/'best.zip').resolve())
    contract=experiment.contract(env,model.predictor_identity)
    contract_fingerprint=json.dumps(contract,sort_keys=True)
    sources=args.output/'sources';sources.mkdir()
    for name in contract['source_hashes']:
        path=Path(experiment.__file__).parent/name
        if not path.exists():path=Path(__file__).parent/name
        shutil.copy2(path,sources/name)
    docs={}
    for name in ('training-protocol.md','acceleration-window-protocol.md','acceleration-window-continuous-protocol.md','acceleration-window-amp-protocol.md'):
        path=Path('docs')/name
        shutil.copy2(path,sources/name);docs[name]=experiment.sha256(path)
    verified=experiment.baseline.verify_training_configuration(model)
    write_json(args.output/'protocol.json',dict(training=protocol,contract=contract,documents=docs,verified_trainer=verified))
    write_json(args.output/'environment.json',dict(python=platform.python_version(),torch=torch.__version__,
        numpy=np.__version__,cpu=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),threads=1))

    def persist(name='last.zip'):
        if json.dumps(experiment.contract(env,model.predictor_identity),sort_keys=True)!=contract_fingerprint:
            raise ValueError('Pinned runtime/reference/dataset changed during this run')
        study.update(motor_monitor=asdict(monitor),total_d_updates=model.total_d_updates,
            trained_steps=model.num_timesteps,elapsed_s=time.monotonic()-started,
            valid_windows_seen=model.valid_windows_seen)
        experiment.save(model,env,args.output/name)
        write_json(args.output/'summary.json',clean(study))

    if not args.resume:
        preflight(model,args.output)
        persist('best.zip');persist('start.zip')
    persist()
    if args.preflight:
        study.update(status='preflight_complete',stop_reason='preflight_complete')
        persist();return
    study['status']='running'
    while study['stop_reason'] is None:
        if study['next']=='fit':
            since=model.total_d_updates-study['last_motor_d_updates']
            budget=min(protocol['discriminator_budget']-model.total_d_updates,
                       protocol['recovery_budget']-since)
            if budget<=0:
                study['stop_reason']='discriminator_budget';break
            fit=model.fit_discriminator(budget,checkpoint=persist)
            with (args.output/'discriminator.jsonl').open('a') as f:
                f.write(json.dumps(clean(dict(steps=model.num_timesteps,**fit)))+'\n')
            q=fit['quality']
            progress=False
            for field,current,tolerance in [('score',q['score'],.002),('mean',q['mean_score'],.0005)]:
                name='recovery_'+field
                if study[name] is None or current>study[name]+tolerance:
                    study[name]=current;progress=True
            if study['recovery_j'] is None or q['objective']<study['recovery_j']*.995:
                study['recovery_j']=q['objective'];progress=True
            study['recovery_stale']=0 if progress else study['recovery_stale']+1
            if fit['stop_reason']!='ready':
                if model.total_d_updates-study['last_motor_d_updates']>=32768 and study['recovery_stale']>=6:
                    study['stop_reason']='discriminator_plateau'
                persist();continue
            model.freeze_reward()
            study['next']='rollout'
            if not study['controls_completed']:
                preflight(model,args.output)
                study['controls_completed']=True;persist('ready.zip')
            persist()
        model.bind(env)
        model.learn(protocol['rollout'],reset_num_timesteps=False,callback=experiment.Capture())
        study.update(next='fit',last_motor_d_updates=model.total_d_updates,
            recovery_stale=0,recovery_score=None,recovery_mean=None,recovery_j=None)
        with (args.output/'updates.jsonl').open('a') as f:
            f.write(json.dumps(clean(dict(steps=model.num_timesteps,phase=monitor.phase,
                learning_rate=float(model.learning_rate),concentration=model.concentration,**model.last_audit)))+'\n')
        if model.num_timesteps%protocol['evaluation_interval']==0:
            panel=experiment.evaluate(model)
            old_phase=monitor.phase
            reason=monitor.observe(model.num_timesteps,panel)
            row=dict(steps=model.num_timesteps,evaluated_phase=old_phase,phase=monitor.phase,
                learning_rate=float(model.learning_rate),concentration=model.concentration,
                stale=monitor.stale,**compact(panel))
            study['history'].append(row)
            write_json(args.output/f'evaluation_{model.num_timesteps:07d}.json',clean(panel))
            study['pending_phase']=monitor.phase if old_phase!=monitor.phase else None
            if key(panel)<tuple(study['best_key']):
                study.update(best_key=key(panel),best_steps=model.num_timesteps);persist('best.zip')
            print('EVAL',model.num_timesteps,old_phase,'M',panel['mean_m'],'coverage',panel['mean_coverage'],
                'failures',panel['failures'],'stale',monitor.stale,'D',model.total_d_updates,flush=True)
            if old_phase!=monitor.phase:
                persist(old_phase+'_end.zip')
                experiment.baseline.finish_pending_phase(model)
                print('PHASE',monitor.phase,'LR',model.learning_rate,'K',model.concentration,flush=True)
            study['stop_reason']=reason
        if model.num_timesteps>=8192 and model.valid_windows_seen<128:
            study['stop_reason']='insufficient_valid_windows'
        if study['stop_reason'] is None and model.num_timesteps>=protocol['motor_budget']:
            study['stop_reason']='motor_budget'
        persist()
    study['status']='evaluating';persist()
    for label,filename in (('selected','best.zip'),('last','last.zip')):
        candidate,_,_=experiment.load(args.output/filename)
        panel=experiment.evaluate(candidate)
        repeat=experiment.evaluate(candidate)
        assert panel==repeat
        write_json(args.output/f'{label}_evaluation.json',clean(panel))
        write_json(args.output/f'{label}_sampled_evaluation.json',clean(experiment.evaluate(candidate,
            deterministic=False,seeds=tuple(protocol['sampled_seeds']))))
        candidate.get_env().close()
    study['status']='complete';persist()
    print('COMPLETE',study['stop_reason'],'steps',model.num_timesteps,'D',model.total_d_updates,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--predictor',type=Path,default=Path('runs/body_predictor/best.pt'))
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--preflight',action='store_true')
    run(parser.parse_args())
