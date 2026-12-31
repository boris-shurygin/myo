"""Check whether wrong-code filtering preserves opposite-direction negatives."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CLIP_TIMES,HISTORY_TIMES,features
from myo.vertical_calm_gate import load_gate
from myo.vertical_calm_quality import incompatible_pairs
from myo.vertical_hierarchy import Task
from myo.vertical_motion_ppo import parameter_hash


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    model,env,meta=load_gate('runs/calm_exploration/calibrated_gate_32k/last.zip')
    before=parameter_hash(model.policy),parameter_hash(model.discriminator)
    rows=[]
    for a,b in ((0.,.016),(-.016,0.),(-.016,.016)):
        for reverse in (False,True):
            start,end=(b,a) if reverse else (a,b)
            good=Task('good','reach',start,end,2.,onset_s=0.)
            wrong=Task('wrong','reach',end,start,2.,onset_s=0.)
            reference=torch.tensor(features(good,CLIP_TIMES)[None])
            other=torch.tensor(features(wrong,CLIP_TIMES)[None])
            zg=model.policy.mlp_extractor.encoder(reference)
            zw=model.policy.mlp_extractor.encoder(other)
            for time in (.2,.4,.6,.8,.9,1.,1.1,1.2,1.4,1.6,1.8):
                h=torch.tensor(features(good,time-.18+HISTORY_TIMES)[None])
                old=bool(incompatible_pairs(h,other,model.reward_quality).item())
                new=bool(incompatible_pairs(h,other,replace(model.reward_quality,velocity_tolerance_m_s=.005)).item())
                score=float(model.discriminator(h,zg).item()-model.discriminator(h,zw).item())
                rows.append(dict(start_m=start,end_m=end,time_s=time,
                    velocity_mm_s=float(good.reference(time)[1]*1000),old_is_negative=old,
                    stricter_velocity_is_negative=new,matched_minus_wrong_logit=score,
                    code_distance=float((zg-zw).norm().item())))
    assert before==(parameter_hash(model.policy),parameter_hash(model.discriminator))
    result=dict(controller_sha256=meta['checkpoint_sha256'],rows=rows,weights_unchanged=True,
        old_negative_count=sum(r['old_is_negative'] for r in rows),
        new_negative_count=sum(r['stricter_velocity_is_negative'] for r in rows),
        matched_above_wrong_count=sum(r['matched_minus_wrong_logit']>0 for r in rows),total=len(rows),
        note='Analytic D-positive windows; reversed reach code; same position ranges, opposite velocities; no physical rollout or learning')
    write_json('runs/calm_direction_labels.json',result)
    print({k:v for k,v in result.items() if k!='rows'},flush=True)
    env.close()


if __name__=='__main__':main()
