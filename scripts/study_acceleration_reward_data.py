"""ARD01: isolate positive data while keeping LS/AMP and fake batches fixed."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import torch
from torch import nn

from myo import vertical_acceleration_window as original
from myo import vertical_acceleration_window_amp as e
from scripts.audit_acceleration_discriminator_geometry import DATA, PARENT, pack, write
from scripts.audit_acceleration_discriminator_vdb import ProbeDiscriminator, evaluate, objective
from scripts.audit_acceleration_window_amp import describe, network_hashes, ranking

PROTOCOL=Path('docs/acceleration-reward-data-protocol.md')
SLICES=(128,512,1024,2048,4096,8192)


def continuous_corpus():
    native=e.native.witness()
    commands=np.r_[native['commands'][:5],np.tile(native['commands'][5:],(50,1))]
    env=e.WindowEnv();env.reward_evaluator=lambda h:0.
    env.reset()
    history,acceleration=[],[]
    for action in commands:
        _,_,terminated,truncated,info=env.step(action)
        assert not terminated and not truncated
        history.append(info['amp_history'].copy())
        acceleration.append(info['acceleration_m_s2'])
    history=np.asarray(history)
    np.testing.assert_allclose(history[14:],e.windows(np.asarray(acceleration)/e.ACC_SCALE),rtol=2e-7,atol=2e-6)
    return history[-25:].copy(),dict(commands=commands,histories=history,accelerations=acceleration)


def nearest_cost(histories,target):
    distance=np.mean((np.asarray(histories)[:,None]-np.asarray(target)[None])**2,axis=-1)
    return distance.min(1)/np.mean((e.reference()/e.ACC_SCALE)**2)


def evaluate_candidate(discriminator,code,packs,target):
    result={}
    with torch.no_grad():
        for label,packed in packs.items():
            own=dict(packed,real=np.asarray(target))
            panel,scores,rewards=evaluate(discriminator,code,own)
            errors=nearest_cost(packed['forks'].reshape(-1,e.HISTORY),target).reshape(packed['forks'].shape[:2])@(.99**np.arange(40))
            returns=rewards['forks']@(.99**np.arange(40))
            states=[]
            for index in np.unique(packed['fork_indices']):
                mask=packed['fork_indices']==index
                states.append(ranking(errors[mask],returns[mask]))
            panel['corpus_fork_rank']=sum(r['correct']+.5*r['tied'] for r in states)/sum(r['pairs'] for r in states)
            result[label]=panel
        real_score,_=discriminator(torch.tensor(target,dtype=torch.float32),code)
        zero_score,_=discriminator(torch.zeros((len(target),e.HISTORY)),code)
        legacy=lambda x:2*torch.nn.functional.softplus(x/20.)
        result['quality']=dict(rank_zero=float((real_score>zero_score).float().mean()),
            legacy_margin=float((legacy(real_score)-legacy(zero_score)).median()),
            real_score=describe(real_score.numpy()),zero_score=describe(zero_score.numpy()))
    result['macro_fork_rank']=float(np.mean([result[x]['forks']['accuracy_with_half_ties'] for x in packs]))
    result['macro_corpus_fork_rank']=float(np.mean([result[x]['corpus_fork_rank'] for x in packs]))
    result['macro_gain_rank']=float(np.mean([result[x]['gains']['rank']['accuracy_with_half_ties'] for x in packs]))
    return result


def train_arm(base,code,groups,equilibrium,target,packs,output,arm):
    discriminator=ProbeDiscriminator(base,bottleneck=False)
    optimizer=torch.optim.Adam(discriminator.parameters(),lr=3e-4)
    real_rng=np.random.RandomState(18001);fake_rng=np.random.RandomState(19001)
    fake_hash=hashlib.sha256();trace=[];panels=[]
    for update in range(1,8193):
        real=target[(real_rng.random_sample(128)*len(target)).astype(int)]
        fake=np.r_[equilibrium[fake_rng.randint(len(equilibrium),size=16)],
                   original.draw_episodes(groups,fake_rng,112)]
        fake_hash.update(fake.tobytes())
        loss,terms=objective(discriminator,code,torch.tensor(real),torch.tensor(fake),0.,None)
        if not torch.isfinite(loss):raise FloatingPointError(f'{arm} nonfinite at{update}')
        optimizer.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(discriminator.parameters(),5.)
        optimizer.step()
        if update%128==0:
            trace.append(dict(updates=update,**{k:float(v.detach()) for k,v in terms.items()}))
        if update in SLICES:
            panel=evaluate_candidate(discriminator,code,packs,target)
            panel.update(updates=update,last_batch_terms=trace[-1])
            panels.append(panel)
            torch.save(dict(model=discriminator.state_dict(),optimizer=optimizer.state_dict(),updates=update,
                real_rng=real_rng.get_state(),fake_rng=fake_rng.get_state(),target=target,
                code=code,initial_base_hash=e.parameter_hash(base)),output/f'{arm}_{update}.pt')
            write(output/f'{arm}_panels.json',panels)
            print('DATA',arm,update,'fork',panel['macro_fork_rank'],'corpus_fork',panel['macro_corpus_fork_rank'],
                  'gain',panel['macro_gain_rank'],'QA',panel['quality']['rank_zero'],
                  'margin',panel['quality']['legacy_margin'],flush=True)
    write(output/f'{arm}_trace.json',trace)
    return dict(panels=panels,fake_batch_hash=fake_hash.hexdigest(),last_hash=e.parameter_hash(discriminator))


def run(output):
    output.mkdir(parents=True,exist_ok=False);(output/'sources').mkdir()
    started=time.monotonic();torch.set_num_threads(1)
    model,_,meta=e.load(PARENT/'last.zip');before=network_hashes(model)
    target,physical=continuous_corpus()
    np.savez_compressed(output/'corpus.npz',finite=e.windows(e.reference())/e.ACC_SCALE,
                        continuous=target,**physical)
    paths=[PARENT/'last.zip',Path(str(PARENT/'last.zip')+'.metadata.json'),output/'corpus.npz',
           DATA/'physical_controls.json']
    for label in ('best','last'):paths.extend((DATA/label/'rollout.npz',DATA/label/'local_update.json'))
    manifest=dict(study='ACC-REWARD-DATA-01',version='1.0',run='ARD01',base='PPO-MUSCLE-1.0',
        inputs={str(p):e.sha256(p) for p in paths},sources={},
        resources=dict(cpu=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),threads=1),
        environment=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__),
        plan=dict(slices=SLICES,updates_per_arm=8192,lr=3e-4,batch_real=128,batch_fake=128,
            initialization_seed=17001,real_rng=18001,fake_rng=19001,ppo_updates=0,
            changed_factor='positive data only; finite11 versus physically continuous25 windows'))
    for path in (Path(__file__),Path('scripts/audit_acceleration_discriminator_vdb.py'),
                 Path('scripts/audit_acceleration_discriminator_geometry.py'),
                 Path('scripts/audit_acceleration_window_amp.py'),PROTOCOL,Path('docs/training-protocol.md')):
        manifest['sources'][str(path)]=e.sha256(path);shutil.copy2(path,output/'sources'/path.name)
    write(output/'protocol.json',manifest)
    code=model.reward_encoder(torch.tensor(e.native.skills()[0].features()[None])).detach().float()
    groups,equilibrium=model.fake_groups();packs={label:pack(label) for label in ('best','last')}
    torch.manual_seed(17001);base=original.WindowDiscriminator()
    result=dict(status='running',initial_base_hash=e.parameter_hash(base),arms={},
        corpus=dict(finite_windows=11,continuous_windows=len(target),
            finite_mean_a=float(e.windows(e.reference()).mean()),continuous_mean_a=float(target.mean()*e.ACC_SCALE)))
    for arm,real in (('finite',(e.windows(e.reference())/e.ACC_SCALE).astype(np.float32)),('continuous',target)):
        result['arms'][arm]=train_arm(base,code,groups,equilibrium,real,packs,output,arm)
        write(output/'summary.json',result)
    assert result['arms']['finite']['fake_batch_hash']==result['arms']['continuous']['fake_batch_hash']
    assert before==network_hashes(model)
    for field in ('inputs','sources'):
        assert all(e.sha256(Path(p))==digest for p,digest in manifest[field].items())
    model.get_env().close()
    result.update(status='complete',elapsed_s=time.monotonic()-started,ppo_updates=0,d_updates=16384,
                  source_parent_data_unchanged=True)
    write(output/'summary.json',result)
    print('COMPLETE',result['elapsed_s'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
