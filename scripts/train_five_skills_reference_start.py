"""KS-FIVE-REFERENCE-START-01: physical corpus, preflight, then five-skill PPO."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import pickle
import random
import time

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from myo import vertical_five_skills_reference_start as c
from myo.vertical_acceleration_protocol import PHASES, verify_training_configuration


def append(path,data):
    with Path(path).open('a') as f:f.write(json.dumps(data,allow_nan=False)+'\n')


def compact(panel):return {k:v for k,v in panel.items() if k!='cases'}


class Callback(BaseCallback):
    def _on_rollout_start(self):self.rows=[]
    def _on_step(self):
        info=self.locals['infos'][0]
        # The environment may already have reset; use the transition's info.
        self.rows.append([info['q_m'],info['v_m_s'],*info['target'],info['style_reward'],
                          info['physical_failure'],info['skill'],info['context'],info['episode_step'],info['q_target_clipped'],info['reference_start'],info['start_q']])
        expected=c.canonical_references()[info['skill']]
        np.testing.assert_array_equal(info['reference'],expected)
        np.testing.assert_array_equal(self.locals['obs_tensor'][0,18:].numpy(),expected)
        return True


def fresh(dataset,lower,identity,data):
    model,env=c.make_model(dataset,lower,identity,data)
    verify_training_configuration(model)
    assert model.policy.value_net.settings.normalized
    # D is fitted before any motor PPO update, using only physical train/dev windows.
    quality=model.fit_discriminator()
    model.initial_D=quality
    obs,_=env.reset(seed=0);model._last_obs=obs[None]
    model._last_episode_starts=np.ones(1,dtype=bool);model.get_env().envs[0].needs_reset=False
    return model,env


def preflight(out,dataset,lower,identity,data):
    a,ae=c.absolute.make_model(dataset,lower,identity,data)
    original=(c.parameter_hash(a.policy),c.parameter_hash(a.discriminator),torch.get_rng_state().clone(),
              pickle.dumps(random.getstate()),pickle.dumps(np.random.get_state()))
    b,be=c.make_model(dataset,lower,identity,data)
    assert c.parameter_hash(b.policy)==original[0] and c.parameter_hash(b.discriminator)==original[1]
    np.testing.assert_array_equal(torch.get_rng_state().numpy(),original[2].numpy())
    assert a.policy.optimizer.state_dict()==b.policy.optimizer.state_dict()
    assert pickle.dumps(random.getstate())==original[3]
    assert pickle.dumps(np.random.get_state())==original[4]
    assert float(a.policy.value_net.mean)==float(b.policy.value_net.mean)==0.
    assert float(a.policy.value_net.count)==float(b.policy.value_net.count)==0.
    ae.close();be.close()
    model,env=fresh(dataset,lower,identity,data)
    oracle={s:c.evaluate(model,dataset,lower,identity,data,s,oracle=True) for s in ('train','dev')}
    c.write(out/'oracle.json',oracle)
    assert all(p['successes']==p['total'] and not p['failures'] for p in oracle.values())
    for skill in range(5):
        observations=[]
        for context in range(3):
            obs,_=env.reset(seed=0,options=dict(skill=skill,context=context));observations.append(obs)
        for obs in observations:
            np.testing.assert_array_equal(obs[18:],c.canonical_references()[skill])
        assert max(o[0] for o in observations)-min(o[0] for o in observations)>.1
    original=c.parameter_hash(lower.policy)
    env.reset(seed=0);model._last_obs=env.observation()[None]
    model._last_episode_starts=np.ones(1,dtype=bool);model.get_env().envs[0].needs_reset=False
    model.learn(1024,reset_num_timesteps=False,callback=Callback())
    assert model.last_audit['accepted_steps']>0
    c.save(model,env,out/'checkpoint.zip')
    for loader,path in ((c.load,c.ROOT/'runs/five_skills/K5R01/main/last.zip'),
                        (c.absolute.load,out/'checkpoint.zip')):
        try:loader(path,lower,identity)
        except ValueError:pass
        else:raise AssertionError('An incompatible reference-start contract was silently accepted')
    model.learn(1024,reset_num_timesteps=False,callback=Callback())
    expected={key:getattr(model.rollout_buffer,key).copy() for key in (
        'observations','actions','rewards','values','advantages','returns','log_probs','episode_starts')}
    policy,D,physical=c.parameter_hash(model.policy),c.parameter_hash(model.discriminator),env.physical.state().copy()
    other,oe,_=c.load(out/'checkpoint.zip',lower,identity,resume=True)
    other.learn(1024,reset_num_timesteps=False)
    assert c.parameter_hash(other.policy)==policy and c.parameter_hash(other.discriminator)==D
    assert other.last_audit==model.last_audit
    for key,array in expected.items():np.testing.assert_array_equal(getattr(other.rollout_buffer,key),array)
    np.testing.assert_array_equal(oe.physical.state(),physical)
    assert c.parameter_hash(lower.policy)==original
    c.write(out/'result.json',dict(oracle={k:compact(v) for k,v in oracle.items()},initial_D=model.initial_D,
        exact_initial_weights_RNG_optimizer=True,exact_next_1024_PPO_D=True,lower_unchanged=True,constant_five_codes=True,mixed_reference_episodes=env.reference_episodes,
        accepted=model.accepted_steps,D_updates=model.disc_updates,burnin=env.burnin_transitions))
    env.close();oe.close();print('PREFLIGHT COMPLETE',flush=True)


def finish(out,model,env,dataset,lower,identity,data):
    result={}
    for tag in ('best','last'):
        m,e,_=c.load(out/f'{tag}.zip',lower,identity)
        result[tag]={s:c.evaluate(m,dataset,lower,identity,data,s) for s in ('train','dev','test')}
        result[tag]['sampled_test']=c.evaluate(m,dataset,lower,identity,data,'test',
                                              deterministic=False,seeds=tuple(range(801,817)))
        e.close()
    result['oracle_test']=c.evaluate(model,dataset,lower,identity,data,'test',oracle=True)
    result['lower_unchanged']=c.parameter_hash(lower.policy)==identity['policy_sha256']
    c.write(out/'final.json',result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',action='store_true');p.add_argument('--preflight',action='store_true')
    p.add_argument('--output',type=Path,default=c.ROOT/'runs/five_skills/K5S01/main')
    p.add_argument('--resume',type=Path);p.add_argument('--finalize',action='store_true')
    args=p.parse_args();torch.set_num_threads(1);torch.set_flush_denormal(True)
    if args.data:
        result=c.prepare_motion_starts()
        print(json.dumps({k:v for k,v in result.items() if k!='states'}),flush=True)
        return
    baseline_path=c.ROOT/'runs/five_skills/K5R01/main/summary.json'
    if not baseline_path.exists():raise RuntimeError('Wait for the registered absolute baseline to finish')
    baseline=json.loads(baseline_path.read_text())
    if baseline['stop_reason'] not in ('motor_plateau','motor_budget','discriminator_plateau','discriminator_budget'):
        raise RuntimeError('Relative mapping follows a completed unsuccessful baseline')
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    dataset=c.ServoDataset();lower,identity=c.load_lower();data=c.read_data()
    if any(not r['passed'] for s in ('train','dev') for r in data['oracle'][s]):
        raise RuntimeError('Frozen lower oracle gate failed; do not train middle on these references')
    if not args.resume:
        if (out/'protocol.json').exists():raise FileExistsError('Preserve prior run; use exact resume')
        config=dict(study='KS-FIVE-REFERENCE-START-01',version='1.1',base='PPO-MUSCLE-1.0',
                    contract=c.contract(dataset,identity),phases=PHASES,cap=c.CAP,
                    python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
                    CPU=sorted(os.sched_getaffinity(0)),nice=os.nice(0),threads=torch.get_num_threads())
        c.write(out/'protocol.json',config)
        for name in config['contract']['sources']:
            dest=out/'sources'/name;dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes((c.ROOT/name).read_bytes())
        if args.preflight:return preflight(out,dataset,lower,identity,data)
        model,env=fresh(dataset,lower,identity,data)
        initial=c.monitor_panel(model,dataset,lower,identity,data)
        monitor=c.Monitor(anchor=initial['mean_profile_mse'])
        model.study=dict(status='running',stop_reason=None,best_rank=[initial['failures'],initial['mean_profile_mse']],
                         best_steps=0,monitor=asdict(monitor),events=[],elapsed_s=0.)
        append(out/'evaluations.jsonl',initial);c.write(out/'best_monitor.json',initial)
        for tag in ('initial','best','last'):c.save(model,env,out/f'{tag}.zip')
        print('INITIAL '+json.dumps(compact(initial)),flush=True)
    else:
        model,env,_=c.load(args.resume,lower,identity,resume=True)
        if args.finalize:return finish(out,model,env,dataset,lower,identity,data)
        if model.study['stop_reason'] not in (None,'interrupted'):raise ValueError('Completed study requires protocol revision')
    monitor=c.Monitor(**model.study['monitor']);began=time.monotonic();prior=model.study['elapsed_s'];stop=None
    try:
        while stop is None:
            if model.pending_h:model.fit_discriminator()
            cb=Callback();tick=time.monotonic()
            model.learn(1024,reset_num_timesteps=False,callback=cb)
            arrays={key:getattr(model.rollout_buffer,key) for key in (
                'observations','actions','rewards','values','advantages','returns','log_probs','episode_starts')}
            np.savez_compressed(out/f'rollout_{model.num_timesteps:07d}.npz',rows=np.array(cb.rows),**arrays)
            audit=dict(steps=model.num_timesteps,phase=monitor.phase,lr=float(model.learning_rate),
                       concentration=model.concentration,elapsed_s=time.monotonic()-tick,
                       burnin=env.burnin_transitions,clipped_commands=int(np.array(cb.rows)[:,9].sum()),
                       reference_transitions=int(np.array(cb.rows)[:,10].sum()),reference_episodes=env.reference_episodes,**model.last_audit)
            append(out/'updates.jsonl',audit);print('UPDATE '+json.dumps(audit),flush=True)
            if audit['accepted_steps']==0:
                model.learning_rate=max(1e-7,float(model.learning_rate)/2);model._setup_lr_schedule()
                for group in model.policy.optimizer.param_groups:group['lr']=model.learning_rate
                model.study['events'].append(dict(kind='KL_backoff',steps=model.num_timesteps,lr=float(model.learning_rate)))
            if model.num_timesteps%8192:continue
            panel=c.monitor_panel(model,dataset,lower,identity,data);append(out/'evaluations.jsonl',panel)
            print('EVAL '+json.dumps(compact(panel)),flush=True)
            rank=[panel['failures'],panel['mean_profile_mse']]
            if rank<model.study['best_rank']:
                model.study.update(best_rank=rank,best_steps=model.num_timesteps)
                c.write(out/'best_monitor.json',panel);c.save(model,env,out/'best.zip')
            phase=monitor.phase;stop=monitor.observe(model.num_timesteps,panel)
            if monitor.phase!=phase:
                c.configure_phase(model,monitor.phase)
                model.study['events'].append(dict(kind='phase',steps=model.num_timesteps,phase=monitor.phase,
                                                  lr=float(model.learning_rate),concentration=model.concentration))
            if model.num_timesteps>=c.CAP and stop is None:stop='motor_budget'
            model.study.update(monitor=asdict(monitor),elapsed_s=prior+time.monotonic()-began,
                               status='complete' if stop else 'running',stop_reason=stop)
            c.save(model,env,out/'last.zip');c.write(out/'progress.json',model.study)
    except KeyboardInterrupt:
        stop='interrupted'
    except c.base.DiscriminatorFailure as error:
        stop='discriminator_plateau' if 'plateau' in str(error) else 'discriminator_budget'
        model.study['error']=str(error)
    finally:
        model.study.update(monitor=asdict(monitor),elapsed_s=prior+time.monotonic()-began,
                           status='interrupted' if stop=='interrupted' else 'complete',stop_reason=stop)
        c.save(model,env,out/'last.zip');c.write(out/'summary.json',model.study)
    if stop!='interrupted':finish(out,model,env,dataset,lower,identity,data)
    print('STOP '+str(stop),flush=True);env.close()


if __name__=='__main__':main()
