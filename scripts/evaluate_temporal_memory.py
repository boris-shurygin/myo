"""Frozen matched long-hold and external-force evaluation after TM01 selection."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import random

import mujoco
import numpy as np
import torch

from myo import temporal_memory as c
from myo import motion_similarity as s


@torch.no_grad()
def case_report(runtime, model, lower, lower_id, data, skill, context, *, end_s=.9, force_N=0.):
    windows={name:runtime.ScoreWindow(.4,end_s) for name in c.native.NAMES}
    env=runtime.WindowEnv(c.native.ServoDataset(),lower,lower_id,data,'test',windows=windows)
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    env.reward_evaluator=model.style_reward
    env.burnin_predictor=lambda obs:model.predict(obs,deterministic=True)[0]
    try:
        torch.manual_seed(0)
        obs,_=env.reset(seed=0,options=dict(skill=skill,context=context,reference_start=False))
        start_q=env.start_q
        joint=mujoco.mj_name2id(env.physical.model,mujoco.mjtObj.mjOBJ_JOINT,'height')
        body=int(env.physical.model.jnt_bodyid[joint]);trace=[];forces=[]
        while not env.done:
            pulse=force_N if force_N and 20<=env.reference_step<22 else 0.
            env.physical.data.xfrc_applied[body,2]=pulse
            action=model.predict(obs,deterministic=True)[0]
            obs,reward,terminated,truncated,info=env.step(action)
            assert not truncated
            trace.append(c.native.row(env,info['target'],reward,info['physical_failure']))
            forces.append(pulse)
        a=np.asarray(trace,float);part=a[a[:,13]>20]
        if not len(part):part=a[-1:]
        failed=bool(a[:,10].any());target=c.native.SPEEDS[skill]
        tolerance=.004 if skill>=3 else .003
        error=part[:,2]-target
        rmse=float(np.sqrt(np.mean(error**2)))
        boundary=a[a[:,13]==20,1];q0=float(boundary[0]) if len(boundary) else start_q
        drift=float(part[-1,1]-q0);span=float(np.ptp(np.r_[q0,part[:,1]]))
        M=float(np.mean((error/.005)**2))+100*failed
        if skill==0:M+=(drift/.003)**2
        gain=float(part[:,2].mean()/target) if target else None
        passed=not failed and rmse<=tolerance
        passed=bool(passed and (.5<=gain<=1.5 if target else abs(drift)<=.003 and span<=.003))
        recovery=a[a[:,13]>22];recovery_error=recovery[:,2]-target
        recovered_after_s=None
        if len(recovery) and not failed:
            good=np.abs(recovery_error)<=tolerance
            suffix_good=np.logical_and.accumulate(good[::-1])[::-1]
            if suffix_good.any():recovered_after_s=float(recovery[np.flatnonzero(suffix_good)[0],13]*.02-.44)
        expected_force=np.where((a[:,13]>20)&(a[:,13]<=22),force_N,0.)
        np.testing.assert_array_equal(forces,expected_force)
        return dict(skill=c.native.NAMES[skill],skill_id=skill,context=context,end_s=end_s,
            force_N=force_N,q0_mm=start_q*1000,scoring_q0_mm=q0*1000,failed=failed,passed=passed,M=M,
            v_rmse_mm_s=rmse*1000,max_v_error_mm_s=float(np.max(abs(error))*1000),gain=gain,
            recovery_v_rmse_mm_s=float(np.sqrt(np.mean(recovery_error**2))*1000) if len(recovery) else None,
            recovered_after_s=recovered_after_s if force_N else None,
            drift_mm=drift*1000,span_mm=span*1000,reward_sum=float(a[:,9].sum()),
            physical_samples=trace,force_by_step_N=forces,burnin=copy.deepcopy(env.burnin_trace))
    finally:
        env.physical.data.xfrc_applied[:]=0
        env.close();random.setstate(outer[0]);np.random.set_state(outer[1]);torch.set_rng_state(outer[2])


def compact(rows):
    return dict(successes=sum(r['passed'] for r in rows),total=len(rows),failures=sum(r['failed'] for r in rows),
        M=float(np.mean([r['M'] for r in rows])),v_rmse_mm_s=float(np.mean([r['v_rmse_mm_s'] for r in rows])),
        maximum_abs_hold_drift_mm=max((abs(r['drift_mm']) for r in rows if r['skill_id']==0),default=None))


def main():
    torch.set_num_threads(1);torch.set_flush_denormal(True)
    if not (c.OUT/'final.json').exists():raise RuntimeError('Complete main and final selection first')
    lower,lower_id=c.native.load_lower();data=c.native.read_data()
    result=dict(protocol='TEMPORAL-MEMORY-01 v1.0',stage='post_selection_stress',
        sources={str(p.relative_to(c.ROOT)):s.sha(p) for p in (c.PROTOCOL,Path(__file__),Path(c.__file__))},
        reward_sha=s.sha(c.baseline.REWARD),policies={})
    for name,runtime in (('MHP01',c.baseline),('TM01',c)):
        for tag in ('best','last'):
            model,env,meta=runtime.load(runtime.OUT/f'{tag}.zip',lower,lower_id);env.close()
            hold=[case_report(runtime,model,lower,lower_id,data,0,context,end_s=3.) for context in range(2)]
            pulse=[case_report(runtime,model,lower,lower_id,data,skill,context,force_N=force)
                   for skill in range(5) for context in range(2) for force in (-.2,.2)]
            key=f'{name}/{tag}'
            result['policies'][key]=dict(steps=model.num_timesteps,k=model.concentration,
                checkpoint_sha=meta['sha'],hold_long=dict(summary=compact(hold),cases=hold),
                pulse=dict(summary=compact(pulse),cases=pulse))
            s.write(c.OUT/'stress_progress.json',result)
            print('STRESS '+key+' '+json.dumps(dict(hold=compact(hold),pulse=compact(pulse))),flush=True)
    assert c.native.parameter_hash(lower.policy)==lower_id['policy_sha256']
    result.update(status='complete',lower_unchanged=True)
    s.write(c.OUT/'stress.json',result)
    print('TEMPORAL STRESS COMPLETE',flush=True)


if __name__=='__main__':main()
