"""Frozen-policy Monte Carlo continuations for KFD01 value calibration."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from myo import vertical_kinematic_fixed_direct as c

PARENT = c.ROOT/'runs/kinematic_fixed_direct/KFD01/sine1/last.zip'
OUT = c.ROOT/'runs/kinematic_fixed_direct/KFD01/critic_mc'
PROTOCOL = c.ROOT/'docs/fixed-code-critic-mc-protocol.md'
GAMMA,HORIZON,SEEDS = .99,1000,tuple(range(9801,9809))
TAIL = 34*GAMMA**HORIZON/(1-GAMMA)
T_CRITICAL = 2.3646242515927844
COLUMNS = ['time','q','v','q_ref','v_ref','reward','failed','step','frame',
           'action_q','action_v','target_q','target_v','excitation0','excitation1','activation0','activation1']


def write(path,data):
    p=Path(path);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(p)


@torch.no_grad()
def value(model,obs):
    return float(model.policy.predict_values(torch.as_tensor(obs[None]))[0,0])


@torch.no_grad()
def continuation(model,env,snapshot,seed,horizon):
    env.restore(copy.deepcopy(snapshot))
    # The critic's timeout bootstrap assumes continuation of this same task.
    env.scored_steps=env.steps+horizon-5;env.done=False
    torch.manual_seed(seed)
    obs=env.observation();v0=value(model,obs);first_obs=obs.copy()
    rows=[];digest=hashlib.sha256();max_reward_error=0.
    for _ in range(horizon):
        action=model.predict(obs,deterministic=False)[0]
        digest.update(obs.tobytes());digest.update(env.physical.state().tobytes());digest.update(action.tobytes())
        obs,r,failed,_,info=env.step(action)
        goal=env.cycle_pairs[(env.frame-140)%140].astype(float)
        cost=.5*((info['q_m']-goal[0])/.005)**2+.5*((info['v_m_s']-goal[1])/.05)**2
        expected=1-min(cost,25)-10*bool(failed)
        max_reward_error=max(max_reward_error,abs(r-expected))
        rows.append([env.physical.time,info['q_m'],info['v_m_s'],*goal,r,bool(failed),env.steps,env.frame,
                     *action,*info['target'],*info['excitation'],*info['activation']])
        if failed:break
    trace=np.asarray(rows)
    assert max_reward_error<1e-12,max_reward_error
    returned=float(trace[:,5] @ GAMMA**np.arange(len(trace)))
    # A separate reverse sum guards the discount/index convention.
    backward=0.
    for r in trace[::-1,5]:backward=float(r)+GAMMA*backward
    np.testing.assert_allclose(returned,backward,rtol=0,atol=2e-12)
    return trace,dict(seed=seed,V=v0,G=returned,steps=len(trace),failed=bool(trace[-1,6]),
                      trajectory_SHA=digest.hexdigest(),max_reward_error=max_reward_error,
                      observation_SHA=hashlib.sha256(first_obs.tobytes()).hexdigest())


def make_states(model,env):
    states={};rng140=None
    for start in (140,175,210,245):
        torch.manual_seed(6700+start)
        env.burnin_predictor=lambda obs:model.predict(obs,deterministic=False)[0]
        env.reset(seed=0,options=dict(clip_index=env.reference_index,start_frame=start))
        states[f'native{start}']=copy.deepcopy(env.snapshot())
        if start==140:rng140=torch.get_rng_state().clone()
    env.restore(copy.deepcopy(states['native140']));torch.set_rng_state(rng140)
    while env.steps<115:
        _,_,failed,_,_=env.step(model.predict(env.observation(),deterministic=False)[0])
        assert not failed
        if env.steps in (65,115):states[f'sampled_step{env.steps}']=copy.deepcopy(env.snapshot())
    env.burnin_predictor=lambda obs:model.predict(obs,deterministic=True)[0]
    env.reset(seed=0,options=dict(clip_index=env.reference_index,start_frame=140))
    for _ in range(280):
        _,_,failed,_,_=env.step(model.predict(env.observation(),deterministic=True)[0]);assert not failed
    settled=env.snapshot()
    for phase in (35,105):
        state=copy.deepcopy(settled);state['frame']=140+phase
        states[f'alias_phase{phase}']=state
    return states


def summarize(model,env,states,results):
    panels=[]
    for name,state in states.items():
        env.restore(copy.deepcopy(state));obs=env.observation()
        rows=results[name];g=np.array([v['G'] for v in rows])
        mean,std=float(g.mean()),float(g.std(ddof=1));half=T_CRITICAL*std/np.sqrt(len(g))
        vv=value(model,obs)
        for row in rows:assert row['V']==vv
        panels.append(dict(state=name,q_mm=env.physical.position*1000,v_mm_s=env.physical.velocity*1000,
            reference_phase=(env.frame-140)%140,V=vv,MC_mean=mean,MC_std=std,CI95=[mean-half,mean+half],
            CI95_with_tail=[mean-half-TAIL,mean+half+TAIL],bias=vv-mean,
            V_outside_expanded_CI=bool(vv<mean-half-TAIL or vv>mean+half+TAIL),
            failures=sum(v['failed'] for v in rows),n=len(rows)))
    paired=[]
    for a,b in zip(results['alias_phase35'],results['alias_phase105'],strict=True):
        assert a['seed']==b['seed'] and a['trajectory_SHA']==b['trajectory_SHA']
        assert a['observation_SHA']==b['observation_SHA'] and a['V']==b['V']
        paired.append(b['G']-a['G'])
    pair=np.array(paired);h=T_CRITICAL*pair.std(ddof=1)/np.sqrt(len(pair))
    write(OUT/'result.json',dict(panels=panels,alias_pair=dict(delta_G_mean=float(pair.mean()),
        delta_G_CI95=[float(pair.mean()-h),float(pair.mean()+h)],identical_physics_each_seed=True),
        H=HORIZON,gamma=GAMMA,tail_bound=TAIL,seeds=SEEDS,columns=COLUMNS,
        no_bootstrap=True,optimizer_updates=0))
    fig,ax=plt.subplots(figsize=(12,6),constrained_layout=True)
    x=np.arange(len(panels));means=np.array([v['MC_mean'] for v in panels]);half=np.array([v['MC_mean']-v['CI95'][0] for v in panels])
    ax.errorbar(x,means,yerr=half+TAIL,fmt='o',capsize=5,label='MC mean ±95% CI и tail bound')
    ax.scatter(x,[v['V'] for v in panels],marker='x',s=75,color='tab:red',label='Прогноз V')
    ax.set_xticks(x,[v['state'] for v in panels],rotation=20,ha='right')
    ax.set(ylabel='Discounted reward',title='Frozen stochastic policy k81: реальные продолжения без V bootstrap')
    ax.grid(alpha=.2);ax.legend();fig.savefig(OUT/'calibration.png',dpi=150);plt.close(fig)


def main():
    torch.set_num_threads(1);torch.set_flush_denormal(True)
    OUT.mkdir(parents=True,exist_ok=True)
    lower,identity=c.load_lower();model,old_env,_=c.load(PARENT,lower,identity)
    model.policy.set_training_mode(False)
    original=c.parameter_hash(model.policy),c.parameter_hash(model.discriminator),c.parameter_hash(lower.policy)
    contract=dict(study='KFD-CRITIC-MC-01',version='1.0',parent=str(PARENT),parent_SHA=c.sha256(PARENT),
        script_SHA=c.sha256(Path(__file__)),protocol_SHA=c.sha256(PROTOCOL),
        training_contract=model.skill_contract,seeds=SEEDS,H=HORIZON,gamma=GAMMA,tail_bound=TAIL,
        concentration=model.concentration,CPU=sorted(os.sched_getaffinity(0)),nice=os.nice(0),threads=torch.get_num_threads())
    assert model.concentration==81.
    env=c.SkillEnv(old_env.dataset,lower,identity,scored_steps=420)
    env.reward_evaluator=env.recorder=None
    if (OUT/'contract.json').exists():
        assert json.loads((OUT/'contract.json').read_text())==json.loads(json.dumps(contract))
        states=torch.load(OUT/'states.pt',map_location='cpu',weights_only=False)
    else:
        write(OUT/'contract.json',contract)
        (OUT/'sources').mkdir(exist_ok=True)
        (OUT/'sources'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
        (OUT/'sources'/PROTOCOL.name).write_bytes(PROTOCOL.read_bytes())
        states=make_states(model,env);torch.save(states,OUT/'states.pt')
    # Replay and hidden-phase parity before long evaluation.
    ta,ra=continuation(model,env,states['native140'],9801,16)
    tb,rb=continuation(model,env,states['native140'],9801,16)
    np.testing.assert_array_equal(ta,tb);assert ra==rb
    ta,ra=continuation(model,env,states['alias_phase35'],9801,16)
    tb,rb=continuation(model,env,states['alias_phase105'],9801,16)
    assert ra['observation_SHA']==rb['observation_SHA'] and ra['trajectory_SHA']==rb['trajectory_SHA']
    assert ra['V']==rb['V'] and np.max(np.abs(ta[:,5]-tb[:,5]))>.01
    write(OUT/'preflight.json',dict(exact_restore_replay=True,alias_physics_exact=True,direct_reward_exact=True))
    print('PREFLIGHT OK',flush=True)
    results={name:[] for name in states};began=time.monotonic()
    for name,state in states.items():
        for seed in SEEDS:
            stem=OUT/f'{name}_seed{seed}'
            if stem.with_suffix('.json').exists():
                row=json.loads(stem.with_suffix('.json').read_text())
                assert stem.with_suffix('.npz').exists()
                assert row['trace_SHA']==c.sha256(stem.with_suffix('.npz'))
            else:
                trace,row=continuation(model,env,state,seed,HORIZON)
                np.savez_compressed(stem.with_suffix('.npz'),trace=trace)
                row['trace_SHA']=c.sha256(stem.with_suffix('.npz'))
                write(stem.with_suffix('.json'),row)
            results[name].append(row)
            print('PATH '+json.dumps(dict(state=name,**row)),flush=True)
        write(OUT/'progress.json',dict(states_complete=sum(len(v)==len(SEEDS) for v in results.values()),
            paths_complete=sum(map(len,results.values())),elapsed_this_call_s=time.monotonic()-began))
    summarize(model,env,states,results)
    assert original==(c.parameter_hash(model.policy),c.parameter_hash(model.discriminator),c.parameter_hash(lower.policy))
    assert c.sha256(PARENT)==contract['parent_SHA']
    write(OUT/'completion.json',dict(paths=64,motor_steps=sum(v['steps'] for rows in results.values() for v in rows),
        original_parameter_hashes=original,frozen=True,optimizer_updates=0,elapsed_this_call_s=time.monotonic()-began))
    integrity={str(p.relative_to(OUT)):c.sha256(p) for p in OUT.rglob('*') if p.is_file() and p.name!='integrity.json'}
    write(OUT/'integrity.json',integrity)
    env.close();old_env.close()
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
