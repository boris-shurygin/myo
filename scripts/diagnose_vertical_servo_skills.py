"""Post-hoc diagnosis: training-bank support and fixed-code duration, no reselection."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch
from myo.vertical_ase import ASEConfig

from myo.vertical_servo_skills import (ROOT, ServoDataset, SkillTrainer, ServoWorld,
    load_servo, evaluation_panel, sphere, excitation, parameter_hash)
from train_vertical_servo_skills import write


@torch.no_grad()
def probe(t, panel):
    c, n = t.config, 16
    w = ServoWorld(t.dataset,replace(c,num_envs=3*n),t.world.model)
    z = sphere(n,c.latent_dim,torch.Generator().manual_seed(6001)).repeat(3,1)
    starts = np.repeat([-.018,0.,.018],n)
    for i,q in enumerate(starts): w.reset_one(i,np.random.default_rng(6000),q=q)
    train = t.dataset.windows('train',1024,np.random.default_rng(6004))
    train_real = t.network.motion_predictions(t.motion_moments.normalize(train))[0].sigmoid()
    ref_real = t.network.motion_predictions(t.motion_moments.normalize(panel['reference']))[0].sigmoid()
    history, traces, alive = [], [], np.ones(3*n,dtype=bool)
    rows = []
    try:
        for step in range(150):
            a = t.network.action_mean(t.observation_moments.normalize(w.state()),z)
            _, failed, _ = w.step(excitation(a).numpy())
            alive &= ~failed.numpy()
            traces.append(w.history[:,0].copy())
            if step>=c.history_frames-1:
                history.append(torch.as_tensor(w.history.reshape(3*n,-1).copy()))
            if step not in (49,149): continue
            generated = torch.cat(history)
            logits, predicted = t.network.motion_predictions(t.motion_moments.normalize(generated))
            score = logits.sigmoid()
            similarities = predicted @ z[:n].T
            labels = (torch.arange(3*n)%n).repeat(len(history))
            matched = similarities.gather(1,labels[:,None]).squeeze(1)
            other_mean = (similarities.sum(1)-matched)/(n-1)
            subsets = {}
            for name,reference in (('train',train),('validation',panel['reference'])):
                distance = torch.cdist(generated/panel['scale'],reference/panel['scale'])/np.sqrt(2*c.history_frames)
                f,b = distance.min(1).values,distance.min(0).values
                subsets[name] = dict(M=float(.5*(f.mean()+b.mean())),
                    precision=float((f<=panel['threshold']).float().mean()),
                    coverage=float((b<=panel['threshold']).float().mean()))
            center = np.array([p.position for p in w.plants[n:2*n]])
            rows.append(dict(seconds=(step+1)*.02,metrics=subsets,failures=int((~alive).sum()),
                center_endpoints_mm=(1000*center).tolist(),center_std_mm=1000*float(center.std()),
                discriminator_real_train_probability_mean=float(train_real.mean()),
                discriminator_real_dev_probability_mean=float(ref_real.mean()),
                discriminator_generated_probability_mean=float(score.mean()),
                matched_code_cosine=float(matched.mean()),
                code_cosine_lift_over_other_codes=float((matched-other_mean).mean()),
                code_retrieval_accuracy=float((similarities.argmax(1)==labels).float().mean()),
                code_retrieval_chance=1/n))
        return dict(checks=rows,traces_qv=np.stack(traces,axis=1).tolist(),starts_m=starts.tolist())
    finally:
        w.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=ROOT/'runs/servo_skills/ase1')
    args = p.parse_args()
    torch.set_num_threads(1); torch.set_flush_denormal(True)
    resolved = json.loads((args.run/'protocol.json').read_text())
    dataset,(model,_) = ServoDataset(),load_servo()
    raw = resolved['config']
    config = ASEConfig(**dict(raw,units=tuple(raw['units']),style_units=tuple(raw['style_units'])))
    t = SkillTrainer(dataset,model,config)
    panel = evaluation_panel(dataset)
    before = parameter_hash(model.policy)
    results = {}
    for name in ('best','last'):
        t.load(args.run/f'{name}.pt',resolved['protocol_sha256'])
        results[name] = probe(t,panel)
        print(json.dumps({name:results[name]['checks']}),flush=True)
    assert before == parameter_hash(model.policy)
    write(args.run/'posthoc_diagnosis.json',results)
    t.world.close()


if __name__=='__main__':
    main()
