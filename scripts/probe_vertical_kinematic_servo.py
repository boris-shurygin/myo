"""Frozen-policy local transfer probe; never changes weights or selects a model."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from myo import vertical_kinematic_servo as baseline
from myo import vertical_kinematic_error as error_view
from myo import vertical_kinematic_reward as reward_view


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller',type=Path,default=baseline.ROOT/'runs/muscle_kinematic/fresh5/best.zip')
    args=p.parse_args();torch.set_num_threads(1);torch.set_flush_denormal(True)
    metadata=json.loads(Path(str(args.controller)+'.metadata.json').read_text())
    e=(reward_view if metadata['contract']['schema']==reward_view.SCHEMA else
        error_view if metadata['contract'].get('goal_view')=='target_minus_actual' else baseline)
    model,saved,meta=e.load(args.controller);saved.close()
    before=e.parameter_hash(model.policy);env=e.KinematicEnv(model.dataset_path,'validation');rows=[]
    try:
        for i,clip in enumerate(env.bundle['records']['validation']):
            for start in (0,90):
                for shift in (-.005,.005):
                    env.reset(seed=0,options=dict(clip_index=i,start_frame=start));trace=[]
                    while not env.done:
                        target=clip['samples'][env.frame,5:7]
                        obs=env.observation(target[0]+shift,target[1])
                        action,_=model.predict(obs,deterministic=True)
                        _,_,_,_,info=env.step(action)
                        if not info['reward_boundary'] and not env.done:continue
                        trace.append([info['time_s'],info['q_m'],info['v_m_s'],
                            info['target_q_m']+shift,info['target_v_m_s']])
                    a=np.asarray(trace);qr,vr=np.sqrt(np.mean((a[:,1:3]-a[:,3:5])**2,axis=0))
                    span=float(np.ptp(a[:,3]));moving=span>=.005
                    gain=float(np.ptp(a[:,1])/span) if moving else None
                    corr=float(np.corrcoef(a[:,1],a[:,3])[0,1]) if moving and a[:,1].std()>1e-12 else 0.
                    passed=not info['physical_failure'] and qr<=.005 and vr<=.01 and (
                        not moving or (.5<=gain<=1.5 and corr>=.5))
                    rows.append(dict(name=clip['name'],start_frame=start,shift_mm=shift*1000,
                        passed=bool(passed),failed=info['physical_failure'],q_rmse_mm=float(qr*1000),
                        v_rmse_mm_s=float(vr*1000),gain=gain,correlation=corr,samples=trace))
    finally:env.close()
    assert before==e.parameter_hash(model.policy)
    result=dict(checkpoint_sha256=meta['checkpoint_sha256'],policy_sha256=before,lower_unchanged=True,
        description='dev native physical starts0/90; reference q shifted +/-5mm, v unchanged; no reward use',
        script_sha256=e.sha256(Path(__file__)),successes=sum(r['passed'] for r in rows),total=len(rows),
        failures=sum(r['failed'] for r in rows),q_rmse_mm=float(np.mean([r['q_rmse_mm'] for r in rows])),
        v_rmse_mm_s=float(np.mean([r['v_rmse_mm_s'] for r in rows])),cases=rows)
    path=args.controller.parent/'local_transfer_probe.json';path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='cases'}))


if __name__=='__main__':main()
