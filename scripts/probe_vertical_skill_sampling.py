"""Frozen old-code retention under mean and sampled motor execution."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from myo.vertical_adaptation_study import load_study_pair, StudyPPO
from myo.vertical_alternating import lower_observation
from myo.vertical_calm import features, CLIP_TIMES
from myo.vertical_calm_tempo import tempo_bank
from myo.vertical_motion_ppo import parameter_hash


def main():
    torch.set_num_threads(1)
    root=Path('runs/vertical_adaptation_study')
    results={}
    for name, directory in [('initial','warm/initial'),('warm','warm/last')]:
        upper,lower,env=load_study_pair(root/'screen'/directory)
        frozen=parameter_hash(lower.policy)
        results[name]={}
        for split in ('train','validation'):
            results[name][split]={}
            for sampled in (False,True):
                cases=[]
                for seed in ([34000,34001,34002] if sampled else [34000]):
                    for i,task in enumerate(tempo_bank(0,split)['tasks']):
                        torch.manual_seed(seed+100*i)
                        env.motion=task
                        env.physical.reset(task.start_m);env.previous=env.physical.excitation.copy()
                        with torch.no_grad():
                            code=lower.policy.mlp_extractor.encoder(torch.tensor(features(task,CLIP_TIMES)[None])).numpy()[0]
                        errors=[]
                        for step in range(100):
                            x=lower_observation(env,code,5-step%5)
                            action,_=lower.predict(x,deterministic=not sampled)
                            env.physical.step(action);env.previous=action.copy()
                            q,v=task.reference(env.physical.time)
                            errors.append([env.physical.position-q,env.physical.velocity-v])
                        a=np.array(errors)
                        cases.append(dict(task=asdict(task),seed=seed,
                            rmse_m=float(np.sqrt(np.mean(a[:,0]**2))),
                            velocity_rmse_m_s=float(np.sqrt(np.mean(a[:,1]**2)))))
                results[name][split]['sample' if sampled else 'mean']=dict(
                    rmse_m=float(np.mean([c['rmse_m'] for c in cases])),cases=cases)
        assert parameter_hash(lower.policy)==frozen
        env.close()
        print(name,{s:{m:r['rmse_m']*1000 for m,r in result.items()} for s,result in results[name].items()},flush=True)
    data=np.load(root/'dataset.npz')
    x=torch.tensor(data['observations'][::7])
    p=StudyPPO.load(root/'screen/narrow_noise/initial/lower.zip',device='cpu')
    q=StudyPPO.load(root/'screen/narrow_noise/last/lower.zip',device='cpu')
    with torch.no_grad():
        a=p.policy.get_distribution(x).distribution
        b=q.policy.get_distribution(x).distribution
        kl32=torch.distributions.kl_divergence(a,b).sum(-1)
        aa=torch.distributions.Beta(a.concentration1.double(),a.concentration0.double())
        bb=torch.distributions.Beta(b.concentration1.double(),b.concentration0.double())
        kl64=torch.distributions.kl_divergence(aa,bb).sum(-1)
    results['precision_probe']=dict(float32_mean=float(kl32.mean()),float64_mean=float(kl64.mean()),
        negative_fraction32=float((kl32<0).float().mean()),minimum64=float(kl64.min()))
    (root/'skill_sampling.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
