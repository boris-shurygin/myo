"""Train the causal temporal-memory study using the unchanged MHP01 schedule."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from myo import temporal_memory as c
from myo.motion_similarity import write
from scripts import train_motion_similarity_window as runner

# Process-local study bindings; historical modules on disk remain immutable.
runner.c=c
driver=runner.driver
driver.c=SimpleNamespace(**{**vars(c),'native':SimpleNamespace(**{
    **vars(c.native),'evaluate':c.evaluate,'monitor_panel':c.monitor_panel})})


def monitor_checks(out):
    def panel(errors=(1.,)*5,passed=(False,)*5):
        cases=[dict(split='train',skill=k,context=0,name=str(k),M=m,passed=p,failed=False)
               for k,(m,p) in enumerate(zip(errors,passed))]
        return dict(cases=cases,mean_profile_mse=sum(errors)/5,failures=0,successes=sum(passed),total=5)
    # Continuing improvements must not trigger the old timed exit.
    m=c.Monitor.start(panel());history=[]
    for i,step in enumerate(range(8192,40961,8192),1):
        assert m.observe(step,panel((.9**i,)*5)) is None
        assert m.phase=='discovery'
        history.append(dict(steps=step,phase=m.phase,stale=m.stale))
        m=c.Monitor(**m.state())
    held=panel((.9**5,)*5)
    for step in (49152,57344,65536):
        m.observe(step,held);assert m.phase=='discovery'
    m=c.Monitor(**m.state());m.observe(73728,held)
    assert m.phase=='consolidation' and m.phase_start==73728
    # Already-stagnant discovery still ends at its original minimum.
    constant=c.Monitor.start(panel())
    for step in (8192,16384,24576,32768):constant.observe(step,panel())
    assert constant.phase=='consolidation' and constant.phase_start==32768
    # A family-only improvement at the old boundary defers exit.
    family=c.Monitor.start(panel())
    for step in (8192,16384,24576):family.observe(step,panel())
    family.observe(32768,panel((1,1,1,1,.97)))
    assert family.phase=='discovery' and family.last_progress==['4'] and family.stale==0
    novel=c.Monitor.start(panel())
    for step in (8192,16384,24576):novel.observe(step,panel())
    novel.observe(32768,panel(passed=(True,False,False,False,False)))
    assert novel.phase=='discovery' and novel.last_progress==['train:0:0']
    # All later stages, anchors, probes and stopping are exactly inherited.
    old=c.control.Monitor(**m.state());new=c.Monitor(**m.state());late=[]
    for step in range(81920,400000,8192):
        a=old.observe(step,held);b=new.observe(step,held)
        assert a==b and old.state()==new.state()
        late.append(dict(steps=step,phase=new.phase,stop=b))
        if b:break
    assert late[-1]['stop']=='motor_plateau'
    write(out/'monitor_verification.json',dict(status='passed',continuing_progress=history,
        delayed_exit=73728,constant_exit=32768,family_and_novel_pass_defer=True,
        resume_preserves_counters=True,later_stages_exact=late))


def initial_features(env):
    present=env.world.snapshot()
    try:
        env.world.restore(copy.deepcopy(env.original_starts['train'][env.context_id]))
        return env.sensed_features()
    finally:env.world.restore(present)


def expected_memory(initial,rows):
    decay=np.exp(-c.native.DT/c.TAUS)
    result=initial[None]*decay[:,None]**len(rows)
    for i,row in enumerate(rows):
        result+=(1-decay[:,None])*decay[:,None]**(len(rows)-1-i)*np.asarray(row)[None]
    return result


def memory_checks(out,dataset,lower,lower_id,data):
    from scripts.train_motion_similarity_ppo import identical
    z=np.zeros((3,4));x=np.array([.01,.02,.03,.04])
    np.testing.assert_array_equal(c.smooth(np.repeat(x[None],3,axis=0),x),np.repeat(x[None],3,axis=0))
    np.testing.assert_allclose(c.smooth(c.smooth(z,x),x),c.smooth(z,x,dt=.04),atol=2e-17,rtol=0)
    a,b=c.smooth(c.smooth(z,x),np.zeros(4)),c.smooth(c.smooth(z,-x),np.zeros(4))
    assert np.max(abs(a-b))>1e-3
    model,env=c.fresh(dataset,lower,lower_id,data)
    old,oe=c.baseline.fresh(dataset,lower,lower_id,data)
    common={k:v for k,v in model.policy.state_dict().items() if '_memory.' not in k}
    identical(common,old.policy.state_dict())
    assert sum(p.numel() for p in model.policy.parameters())-sum(p.numel() for p in old.policy.parameters())==3072
    env.reset(seed=0,options=dict(skill=3,context=1,reference_start=False))
    assert env.memory_updates==5
    expected=expected_memory(initial_features(env),np.asarray(env.burnin_trace)[:,1:5])
    np.testing.assert_allclose(env.memory,expected,atol=2e-16,rtol=0)
    snapshot=env.snapshot()
    for _ in range(10):env.observation()
    identical(snapshot,env.snapshot())
    rsi=[]
    for skill in range(5):
        env.reset(seed=0,options=dict(skill=skill,context=1,reference_start=True))
        demo=next(d for d in data['demonstrations']['train'] if d['skill']==skill and d['context']==1)
        expected=expected_memory(initial_features(env),np.asarray(demo['trace'])[:20,1:5])
        np.testing.assert_allclose(env.memory,expected,atol=2e-16,rtol=0)
        identical(env.world.snapshot(),env.motion_starts[skill][1])
        assert env.memory_updates==20
        rsi.append(dict(skill=skill,memory_si=env.memory.tolist()))
    demo=next(d for d in data['demonstrations']['train'] if d['skill']==4 and d['context']==1)
    saved_trace=demo['trace'];expected=env.memory.copy();physical=env.world.snapshot()
    try:
        demo['trace']=np.array(saved_trace,copy=True);demo['trace'][20:,1:5]+=123.
        env.reset(seed=0,options=dict(skill=4,context=1,reference_start=True))
        np.testing.assert_array_equal(env.memory,expected);identical(env.world.snapshot(),physical)
    finally:demo['trace']=saved_trace
    obs=torch.as_tensor(np.repeat(env.observation()[None],3,axis=0))
    obs[1,60:72]+=.5;obs[2,-1]=.02
    short=torch.cat((obs[:,:60],obs[:,-1:]),-1)
    with torch.no_grad():
        np.testing.assert_array_equal(model.policy.get_distribution(obs).distribution.mean.numpy(),old.policy.get_distribution(short).distribution.mean.numpy())
        np.testing.assert_array_equal(model.policy.predict_values(obs).numpy(),old.policy.predict_values(short).numpy())
    assert not model.policy.optimizer.state and float(model.policy.value_net.count)==0
    write(out/'memory_verification.json',dict(status='passed',EMA_analytic=True,observation_idempotent=True,
        warmup_updates=5,RSI=rsi,RSI_physics_unchanged=True,future_prefix_ignored=True,
        common_weights_and_initial_outputs_exact=True,extra_weights=3072,fresh_optimizer=True))
    env.close();oe.close()


def preflight(out,dataset,lower,lower_id,data):
    from scripts.train_motion_similarity_ppo import identical
    monitor_checks(out)
    memory_checks(out,dataset,lower,lower_id,data)
    runner.preflight(out,dataset,lower,lower_id,data)
    with np.load(out/'rollout_0001024.npz') as actual,np.load(c.baseline.OUT/'rollout_0001024.npz') as expected:
        short=np.c_[actual['observations'][:,:60],actual['observations'][:,-1]]
        np.testing.assert_array_equal(short,expected['observations'])
        for key in ('actions','rewards','values','returns','advantages','log_probs','episode_starts','rows'):
            np.testing.assert_array_equal(actual[key],expected[key])
        obs=actual['observations'];rows=actual['rows'];starts=actual['episode_starts'].ravel()
        checked=0
        for i in range(len(rows)-1):
            if starts[i+1]:continue
            prior=obs[i,60:72].reshape(3,4)*c.SCALES
            future=obs[i+1,60:72].reshape(3,4)*c.SCALES
            np.testing.assert_allclose(future,c.smooth(prior,rows[i,:4]),atol=2e-8,rtol=0)
            checked+=1
    model,env,_=c.load(out/'checkpoint.zip',lower,lower_id)
    for layer in (model.policy.mlp_extractor.actor_memory,model.policy.mlp_extractor.value_memory):
        assert layer.weight.norm()>0 and layer.weight in model.policy.optimizer.state
    env.close()
    for path in (c.baseline.OUT/'best.zip',c.control.OUT/'best.zip'):
        try:c.load(path,lower,lower_id)
        except ValueError:pass
        else:raise AssertionError('Accepted prior observation schema')
    write(out/'control_verification.json',dict(status='passed',MHP01_first_rollout_exact=True,
        causal_memory_pairs_checked=checked,new_weights_learn=True,old_schema_rejected=True))
    print('TEMPORAL MEMORY PREFLIGHT COMPLETE',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('preflight','main','finalize'),required=True)
    parser.add_argument('--output',type=Path);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();torch.set_num_threads(1);torch.set_flush_denormal(True)
    out=args.output or (c.ROOT/'runs/temporal_memory/preflight' if args.mode=='preflight' else c.OUT)
    out.mkdir(parents=True,exist_ok=True)
    lower,lower_id=c.native.load_lower();dataset,data=c.native.ServoDataset(),c.native.read_data()
    if args.mode=='finalize':return driver.finalize(out,lower,lower_id,data)
    if (out/'protocol.json').exists():
        if not args.resume:raise FileExistsError('Preserve run; exact resume required')
        if json.loads((out/'protocol.json').read_text())['contract']!=c.contract(dataset,lower_id):
            raise ValueError('Run source contract changed')
    if args.mode=='preflight':return preflight(out,dataset,lower,lower_id,data)
    if args.resume:model,env,_=c.load(out/'last.zip',lower,lower_id,resume=True)
    else:model,env=driver.initialize(out,dataset,lower,lower_id,data)
    try:
        while model.study['stop_reason'] is None:driver.take_step(model,env,out,lower,lower_id,data)
    except KeyboardInterrupt:
        print('INTERRUPTED; resume from last completed rollout',flush=True);return
    finally:env.close()
    driver.finalize(out,lower,lower_id,data)


if __name__=='__main__':main()
