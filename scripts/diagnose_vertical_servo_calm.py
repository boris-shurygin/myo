"""Post-hoc code use and physical oracle-reward comparison; no model updates."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from myo import vertical_servo_calm as c


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=c.ROOT/'runs/servo_skills/calm1')
    args=p.parse_args();torch.set_num_threads(1);torch.set_flush_denormal(True)
    dataset,(lower,_)=c.ServoDataset(),c.load_servo()
    native=np.concatenate([x['samples'][:,1:5] for x in dataset.native['records']['train']])
    lower_bound,upper_bound=native.min(0),native.max(0)
    sum_bounds=[float(native[:,:2].sum(1).min()),float(native[:,:2].sum(1).max())]
    result={}
    for name in ('best','last'):
        model,saved,_=c.load(args.run/f'{name}.zip',lower);saved.close()
        env=c.SkillEnv(dataset,lower,'validation');env.reward_evaluator=model.style_reward
        obs,_=env.reset(seed=0,options=dict(clip_index=0,start_frame=0))
        inputs=np.stack([np.r_[obs[:24],c.reference(clip,0)] for clip in dataset.records['validation']]).astype(np.float32)
        with torch.no_grad():
            code=model.policy.mlp_extractor.encode(torch.tensor(inputs))
            action=model.policy.get_distribution(torch.tensor(inputs)).distribution.mean.numpy()
        rows=[]
        for i,clip in enumerate(dataset.records['validation']):
            for start in (0,90):
                obs,_=env.reset(seed=0,options=dict(clip_index=i,start_frame=start))
                rewards,oracle,oracle_pre,errors=[] ,[],[],[]
                tasks,gaps=[],[]
                while not env.done:
                    a,_=model.predict(obs,deterministic=True)
                    obs,_,_,_,info=env.step(a)
                    rewards.append(info['style_reward'])
                    tasks.append(info['target'])
                    gaps.append(env.physical.fiber_lengths()-np.asarray(info['target'])[:2])
                    oracle.append(model.style_reward(c.real_history(clip,env.frame),info['reference']))
                    # Registered bank and online reward both pair r(t) with
                    # h(t+20ms). This extra control deliberately shifts h early.
                    oracle_pre.append(model.style_reward(c.real_history(clip,env.frame-1),info['reference']))
                    errors.append(.5*((info['q_m']-info['q_ref_m'])/.005)**2+
                                  .5*((info['v_m_s']-info['v_ref_m_s'])/.01)**2)
                r,o,e=np.asarray(rewards),np.asarray(oracle),np.asarray(errors)
                task=np.asarray(tasks)
                corr=float(np.corrcoef(r,e)[0,1]) if min(r.std(),e.std())>1e-12 else None
                rows.append(dict(name=clip['name'],start_frame=start,physical_M=float(e.mean()),
                    policy_reward_mean=float(r.mean()),native_oracle_reward_mean=float(o.mean()),
                    native_oracle_ranked_lower_fraction=float((o<r).mean()),
                    one_step_early_oracle_reward_mean=float(np.mean(oracle_pre)),
                    one_step_early_oracle_ranked_lower_fraction=float((np.asarray(oracle_pre)<r).mean()),
                    reward_error_correlation=corr,
                    setpoint_outside_native_channel_support_fraction=float(((task<lower_bound)|(task>upper_bound)).any(1).mean()),
                    fiber_sum_outside_native_support_fraction=float(((task[:,:2].sum(1)<sum_bounds[0])|
                        (task[:,:2].sum(1)>sum_bounds[1])).mean()),
                    instantaneous_fiber_setpoint_gap_rmse_mm=(np.sqrt(np.mean(np.asarray(gaps)**2,axis=0))*1000).tolist()))
        result[name]=dict(reference_codes=code.tolist(),actions_at_same_state=action.tolist(),
            code_pairwise_distances=torch.cdist(code,code).tolist(),
            target_length_code_sd_mm=(action.std(0)[:2]*100).tolist(),
            target_velocity_code_sd_mm_s=(action.std(0)[2:]*60).tolist(),
            native_target_channel_bounds=[lower_bound.tolist(),upper_bound.tolist()],
            native_fiber_sum_bounds=sum_bounds,cases=rows)
        env.close()
    (args.run/'diagnosis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:{'target_length_code_sd_mm':v['target_length_code_sd_mm'],
        'oracle_lower_fraction_mean':float(np.mean([x['native_oracle_ranked_lower_fraction'] for x in v['cases']]))}
        for k,v in result.items()}))


if __name__=='__main__':main()
