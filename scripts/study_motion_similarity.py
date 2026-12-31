"""Matched identity/family motion-metric study; no new motor transitions."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch

from myo import motion_similarity as s
from myo import vertical_five_skills_reference_start as native
from scripts.study_five_discriminator_wasserstein import rank_records, identical

ROOT = native.ROOT
PROTOCOL = ROOT/'docs/motion-similarity-ranking-protocol.md'
PANEL = ROOT/'runs/five_D_degradation/FD02'
OUT = ROOT/'runs/motion_similarity/MS01'
MAXIMUM, MINIMUM, INTERVAL, PATIENCE = 32768, 8192, 1024, 6


def identity():
    paths = [PROTOCOL, Path(__file__), Path(s.__file__), native.DATA,
             PANEL/'records.json', PANEL/'windows_scores.npz', PANEL/'complete_integrity.json',
             ROOT/'scripts/study_five_discriminator_wasserstein.py',
             ROOT/'src/myo/vertical_five_skills.py', Path(native.__file__)]
    return dict(schema=s.SCHEMA, study='MOTION-SIMILARITY-RANKING-01', version='1.0',
        sources={str(p):s.sha(p) for p in paths}, batch=128, lr=3e-4,
        margin=s.MARGIN, reconstruction_weight=.1, encoder=[32,128,128,16], decoder=[16,64,32],
        activation='SiLU', embedding='L2 normalized', input='16 newest-first q/v; q centered per window',
        native_scales=[.05,.1], scales=[.005,.01], dt_s=.02, horizon_s=.3,
        score='1-squared_unit_embedding_distance/4', seeds=[0,1],
        maximum=MAXIMUM, minimum=MINIMUM, interval=INTERVAL, patience=PATIENCE,
        PPO_updates=0, physical_transitions=0)


def append(path, row):
    with path.open('a') as f:
        f.write(json.dumps(row, allow_nan=False)+'\n')


def initial(seed):
    torch.manual_seed(seed)
    model = s.MotionSimilarity()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    generator = torch.Generator().manual_seed(4103+seed)
    return model, optimizer, generator


def monitor(metrics):
    return dict(best_M=metrics['M'], best_step=0, significant_M=metrics['M'], stale=0,
                last_metrics=metrics)


def preflight(out, config, train, dev, data):
    assert train.shape==(5,3,26,32) and dev.shape==(5,2,26,32)
    assert set(data['contexts']['train']).isdisjoint(data['contexts']['dev'])
    model, _, gen = initial(0)
    assert sum(p.numel() for p in model.parameters())>0
    b = s.sample(train, gen)
    gen2 = torch.Generator().set_state(initial(0)[2].get_state())
    # initial(0) deliberately recreates the same local sampler, independent of global RNG.
    b2 = s.sample(train, gen2)
    identical(b, b2)
    results = {}
    for objective in ('identity','family'):
        m, opt, g = initial(0)
        first = s.update(m, opt, s.sample(train,g), objective)
        mon = monitor(s.dev_metrics(m,dev))
        arm_id = dict(config, seed=0, objective=objective)
        path = out/(objective+'.pt')
        s.save(path,m,opt,g,1,arm_id,mon)
        restored, ropt, rg, state = s.load(path,arm_id)
        identical(state['monitor'],mon)
        next_batch = s.sample(train,g); other_batch = s.sample(train,rg)
        identical(next_batch,other_batch)
        a = s.update(m,opt,next_batch,objective)
        b = s.update(restored,ropt,other_batch,objective)
        identical(a,b); identical(m.state_dict(),restored.state_dict())
        identical(opt.state_dict(),ropt.state_dict()); identical(g.get_state(),rg.get_state())
        results[objective] = dict(exact_resume=True,first=first,second=a)
    s.write(out/'verification.json',dict(status='passed', results=results,
        optimizer_calls=6, PPO_updates=0, physical_transitions=0,
        train_shape=list(train.shape),dev_shape=list(dev.shape),
        parameters=sum(p.numel() for p in model.parameters())))


def fit_pair(out, config, train, dev, seed):
    base, _, generator = initial(seed)
    models = {k:copy.deepcopy(base) for k in ('identity','family')}
    opts = {k:torch.optim.Adam(m.parameters(),lr=3e-4) for k,m in models.items()}
    mons, dirs, identities = {}, {}, {}
    for name,m in models.items():
        directory = out/f'seed{seed}_{name}'; directory.mkdir()
        dirs[name] = directory
        identities[name] = dict(config,seed=seed,objective=name)
        metrics = s.dev_metrics(m,dev); mons[name] = monitor(metrics)
        append(directory/'evaluations.jsonl',dict(step=0,**metrics))
        s.save(directory/'initial.pt',m,opts[name],generator,0,identities[name],mons[name])
        s.save(directory/'best.pt',m,opts[name],generator,0,identities[name],mons[name])
    identical(models['identity'].state_dict(),models['family'].state_dict())
    identical(opts['identity'].state_dict(),opts['family'].state_dict())
    started = time.monotonic(); stats = {k:[] for k in models}
    stop = 'comparison_budget'
    for step in range(1,MAXIMUM+1):
        batch = s.sample(train,generator)
        for name,m in models.items():
            stats[name].append(s.update(m,opts[name],batch,name))
        if step%INTERVAL:
            continue
        for name,m in models.items():
            met = s.dev_metrics(m,dev); mon = mons[name]
            improved = met['M']<mon['best_M']
            if improved:
                mon['best_M'],mon['best_step'] = met['M'],step
            significant = mon['significant_M']-met['M']>=max(.005*mon['significant_M'],1e-4)
            if significant:
                mon['significant_M'],mon['stale'] = met['M'],0
            else:
                mon['stale'] += 1
            mon['last_metrics'] = met
            if improved:
                s.save(dirs[name]/'best.pt',m,opts[name],generator,step,identities[name],mon)
            row = dict(step=step,elapsed_s=time.monotonic()-started,**met,
                train={k:float(np.mean([r[k] for r in stats[name]])) for k in stats[name][0]},
                best_step=mon['best_step'],stale=mon['stale'])
            append(dirs[name]/'evaluations.jsonl',row);stats[name]=[]
            s.save(dirs[name]/'last.pt',m,opts[name],generator,step,identities[name],mon)
            print('FIT '+f'seed{seed}_{name} '+json.dumps(row),flush=True)
        if step>=MINIMUM and all(mon['stale']>=PATIENCE for mon in mons.values()):
            stop='paired_dev_plateau';break
    return dict(seed=seed,updates_per_arm=step,stop_reason=stop,elapsed_s=time.monotonic()-started,
                arms={k:dict(best_step=v['best_step'],best_M=v['best_M'],last=v['last_metrics'])
                      for k,v in mons.items()})


@torch.no_grad()
def scores(model, windows, batch_size=1024):
    reference = model.encode(torch.as_tensor(s.canonical()))
    values = []
    for i in range(0,len(windows['histories']),batch_size):
        h = torch.as_tensor(windows['histories'][i:i+batch_size],dtype=torch.float32)
        z = model.encode(h)
        r = reference[torch.as_tensor(windows['ids'][i:i+batch_size])]
        values.append((1-(z-r).square().sum(-1)/4).numpy())
    return np.concatenate(values)


def physical_report(values, rows, offsets):
    merged = [dict(r, score=dict(reward_mean=float(values[a:b].mean())))
              for r,a,b in zip(rows,offsets[:-1],offsets[1:])]
    return {str(tol):dict(
        fast_up=rank_records(merged,'physical','score',kind='slow',skill=3,tolerance=tol),
        physical={name:rank_records(merged,'physical','score',skill=k,tolerance=tol)
                  for k,name in enumerate(s.NAMES)},
        synthetic={name:rank_records(merged,'synthetic','score',skill=k,tolerance=tol)
                   for k,name in enumerate(s.NAMES)}) for tol in (1e-4,1e-8)}


def evaluate_final(out, config, dev):
    windows = np.load(PANEL/'windows_scores.npz')
    rows = json.loads((PANEL/'records.json').read_text())
    result = {}
    for seed in (0,1):
        for objective in ('identity','family'):
            arm = f'seed{seed}_{objective}';directory=out/arm
            result[arm] = {}
            for tag in ('initial','best','last'):
                m,_,_,state=s.load(directory/(tag+'.pt'),dict(config,seed=seed,objective=objective))
                values=scores(m,windows)
                assert np.isfinite(values).all() and values.min()>=-1e-6 and values.max()<=1+1e-6
                np.savez_compressed(directory/(tag+'_scores.npz'),score=values)
                metrics=dict(step=state['step'],dev=s.dev_metrics(m,dev),
                    rankings=physical_report(values,rows,windows['offsets']),
                    score_min=float(values.min()),score_max=float(values.max()))
                s.write(directory/(tag+'_evaluation.json'),metrics)
                result[arm][tag]=metrics
    for tag in ('best','last'):
        values=windows['D_'+tag]
        result['historical_D_'+tag]=physical_report(values,rows,windows['offsets'])
    return result


def verify(out, config):
    windows=np.load(PANEL/'windows_scores.npz');data=native.read_data()
    train=s.bank(data,'train');errors={}
    for seed in (0,1):
        first=[]
        for objective in ('identity','family'):
            directory=out/f'seed{seed}_{objective}'
            expected=dict(config,seed=seed,objective=objective)
            for tag in ('initial','best','last'):
                m,opt,g,state=s.load(directory/(tag+'.pt'),expected)
                values=scores(m,windows,257)
                saved=np.load(directory/(tag+'_scores.npz'))['score']
                np.testing.assert_allclose(values,saved,rtol=0,atol=1e-6)
                errors[f'{seed}_{objective}_{tag}']=float(np.max(abs(values-saved)))
                if tag=='initial':first.append((copy.deepcopy(m.state_dict()),g.get_state()))
                if tag=='last':
                    m2,o2,g2,st2=s.load(directory/(tag+'.pt'),expected)
                    a=s.sample(train,g);b=s.sample(train,g2);identical(a,b)
                    aa=s.update(m,opt,a,objective);bb=s.update(m2,o2,b,objective)
                    identical(aa,bb);identical(m.state_dict(),m2.state_dict())
                    identical(opt.state_dict(),o2.state_dict());identical(g.get_state(),g2.get_state())
            # Verification updates are temporary copies; original checkpoints stay unchanged.
        identical(first[0],first[1])
    s.write(out/'verification.json',dict(status='passed',max_errors=errors,
        exact_next_updates=True,verification_optimizer_calls_on_copies=8,
        windows_recomputed=len(errors)*len(windows['histories']),PPO_updates=0))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('preflight','main','verify'),required=True)
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args();out=args.output
    torch.set_num_threads(1);torch.set_flush_denormal(True)
    config=identity()
    if args.mode=='verify':
        assert json.loads((out/'protocol.json').read_text())['identity']==config
        verify(out,config);print('VERIFY_COMPLETE',flush=True);return
    out.mkdir(parents=True,exist_ok=True)
    if (out/'protocol.json').exists():raise FileExistsError('Preserve the previous run')
    s.write(out/'protocol.json',dict(identity=config,mode=args.mode,
        python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
        CPU=sorted(os.sched_getaffinity(0)),nice=os.nice(0),threads=torch.get_num_threads()))
    for path in (PROTOCOL,Path(__file__),Path(s.__file__)):
        dest=out/'sources'/path.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(path.read_bytes())
    data=native.read_data();train=s.bank(data,'train');dev=s.bank(data,'dev')
    started=time.monotonic()
    if args.mode=='preflight':
        preflight(out,config,train,dev,data)
    else:
        prior=out.parent/'preflight'
        assert json.loads((prior/'protocol.json').read_text())['identity']==config
        assert json.loads((prior/'verification.json').read_text())['status']=='passed'
        pairs=[]
        for seed in (0,1):
            pairs.append(fit_pair(out,config,train,dev,seed))
            s.write(out/'progress.json',pairs)
        evaluations=evaluate_final(out,config,dev)
        s.write(out/'summary.json',dict(status='complete',pairs=pairs,evaluations=evaluations,
            elapsed_s=time.monotonic()-started,PPO_updates=0,physical_transitions=0))
    assert config==identity()
    s.write(out/'integrity.json',{str(p.relative_to(out)):s.sha(p)
        for p in out.rglob('*') if p.is_file() and p.name!='integrity.json'})
    print('STUDY_COMPLETE',flush=True)


if __name__=='__main__':
    main()
