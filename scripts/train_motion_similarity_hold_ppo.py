"""Train fresh middle PPO on the gated ordered-hold similarity reward."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from myo import motion_similarity_hold_ppo as c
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


def preflight(out,dataset,lower,lower_id,data):
    monitor_checks(out)
    runner.preflight(out,dataset,lower,lower_id,data)
    initial=json.loads((out/'initial.zip.metadata.json').read_text())
    control=json.loads((c.baseline.OUT/'initial.zip.metadata.json').read_text())
    assert initial['policy_sha']==control['policy_sha']
    model, temporary=c.fresh(dataset,lower,lower_id,data)
    assert not model.policy.optimizer.state and float(model.policy.value_net.count)==0
    optimized={id(p) for g in model.policy.optimizer.param_groups for p in g['params']}
    critic=[p for name,p in model.policy.named_parameters()
            if c.previous.previous.critic_parameter(name)]
    assert critic and all(p.requires_grad and id(p) in optimized for p in critic)
    temporary.close()
    for old in (c.baseline.OUT,c.control.OUT):
        try:c.load(old/'best.zip',lower,lower_id)
        except ValueError:pass
        else:raise AssertionError('Accepted prior study schema')
    with np.load(out/'rollout_0001024.npz') as actual, np.load(c.baseline.OUT/'rollout_0001024.npz') as expected:
        for key in ('observations','actions','episode_starts','log_probs'):
            np.testing.assert_array_equal(actual[key],expected[key])
        # Sampled plant paths match before the first update; S/reward columns differ.
        for index in (0,1,2,3,5,6,7,8,9,10,11,13,14,15):
            np.testing.assert_array_equal(actual['rows'][:,index],expected['rows'][:,index])
        assert not np.array_equal(actual['rewards'],expected['rewards'])
    write(out/'control_verification.json',dict(status='passed',MD01_initial_policy_exact=True,
        first_rollout_plant_and_actions_exact=True,reward_changed=True,old_schemas_rejected=True,
        no_middle_parent=True,initial_optimizer_empty=True,initial_value_count_zero=True))
    print('HOLD PPO PREFLIGHT COMPLETE',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('preflight','main','finalize'),required=True)
    parser.add_argument('--output',type=Path);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();torch.set_num_threads(1);torch.set_flush_denormal(True)
    out=args.output or (c.ROOT/'runs/motion_similarity_hold_ppo/preflight' if args.mode=='preflight' else c.OUT)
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
