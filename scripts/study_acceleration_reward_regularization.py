"""ARR01: native LS/R1 versus instance noise and an active VDB constraint."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch import nn

from myo import vertical_acceleration_window as original
from myo import vertical_acceleration_window_amp as e
from scripts.audit_acceleration_discriminator_geometry import PARENT,pack,write
from scripts.audit_acceleration_discriminator_vdb import ProbeDiscriminator,objective
from scripts.audit_acceleration_window_amp import network_hashes
from scripts.study_acceleration_reward_data import evaluate_candidate
from scripts.study_acceleration_reward_fit import eligible,dev_score,choose

PROTOCOL=Path('docs/acceleration-reward-regularization-protocol.md')
DATA=Path('runs/acceleration_reward_studies/ARD01')
SLICES=(128,512,1024,2048,4096,8192,16384,32768)


def run(output):
    output.mkdir(parents=True,exist_ok=False);(output/'sources').mkdir()
    started=time.monotonic();torch.set_num_threads(1)
    parent,_,_=e.load(PARENT/'last.zip');before=network_hashes(parent)
    code=parent.reward_encoder(torch.tensor(e.native.skills()[0].features()[None])).detach().float()
    groups,equilibrium=parent.fake_groups()
    target=np.load(DATA/'corpus.npz')['continuous']
    packs={label:pack(label) for label in ('best','last')}
    data_result=json.loads((DATA/'summary.json').read_text());assert data_result['status']=='complete'
    paths=[PARENT/'last.zip',Path(str(PARENT/'last.zip')+'.metadata.json'),
           DATA/'corpus.npz',DATA/'continuous_8192.pt',DATA/'summary.json']
    manifest=dict(study='ACC-REWARD-REG-01',version='1.0',run='ARR01',base='PPO-MUSCLE-1.0',
        inputs={str(p):e.sha256(p) for p in paths},sources={},
        plan=dict(slices=SLICES,total_updates_per_arm=32768,ppo_updates=0,new_d_updates=90112,
            sigma_relative_reference_rms=.25,dual_step=.001,kl_target=.5,kl_eligibility=.55,
            lr=3e-4,batch=128,r1=5.,l2=.01,grad_clip=5.,initial_seed=17001,
            real_seed=18001,fake_seed=19001,noise_seed=23001),
        resources=dict(cpu=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),threads=1))
    for path in (Path(__file__),Path('scripts/study_acceleration_reward_data.py'),
                 Path('scripts/study_acceleration_reward_fit.py'),
                 Path('scripts/audit_acceleration_discriminator_vdb.py'),PROTOCOL):
        manifest['sources'][str(path)]=e.sha256(path);shutil.copy2(path,output/'sources'/path.name)
    write(output/'protocol.json',manifest)
    torch.manual_seed(17001);base=original.WindowDiscriminator()
    result=dict(status='running',arms={},selected={},initial_base_hash=e.parameter_hash(base))
    for arm in ('native','instance_noise','vdb'):
        discriminator=ProbeDiscriminator(base,bottleneck=arm=='vdb')
        optimizer=torch.optim.Adam(discriminator.parameters(),lr=3e-4)
        real_rng=np.random.RandomState(18001);fake_rng=np.random.RandomState(19001)
        noise_rng=torch.Generator().manual_seed(23001)
        beta=0.;trace=[];panels=[];start=0
        if arm=='native':
            state=torch.load(DATA/'continuous_8192.pt',weights_only=False)
            assert state['initial_base_hash']==e.parameter_hash(base)
            discriminator.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
            real_rng.set_state(state['real_rng']);fake_rng.set_state(state['fake_rng'])
            start=state['updates'];panels=copy.deepcopy(data_result['arms']['continuous']['panels'])
            for p in panels:p['train_mixture_kl']=0.;p['beta']=0.;p['kl_gate']=True
        fake_hash=hashlib.sha256()
        for update in range(start+1,32769):
            real=target[(real_rng.random_sample(128)*len(target)).astype(int)]
            fake=np.r_[equilibrium[fake_rng.randint(len(equilibrium),size=16)],
                       original.draw_episodes(groups,fake_rng,112)]
            if update>8192:fake_hash.update(fake.tobytes())
            x,y=torch.tensor(real),torch.tensor(fake)
            latent_noise=None
            if arm=='instance_noise':
                sigma=.25*float(np.sqrt(np.mean(e.reference()**2)))/e.ACC_SCALE
                x=x+sigma*torch.randn(x.shape,generator=noise_rng)
                y=y+sigma*torch.randn(y.shape,generator=noise_rng)
            elif arm=='vdb':
                latent_noise=torch.randn((256,128),generator=noise_rng)
            loss,terms=objective(discriminator,code,x,y,beta,latent_noise)
            if not torch.isfinite(loss):raise FloatingPointError(f'{arm} at{update}')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(discriminator.parameters(),5.);optimizer.step()
            if arm=='vdb':beta=max(0.,beta+.001*(float(terms['kl'].detach())-.5))
            if update%128==0:trace.append(dict(updates=update,beta=beta,**{k:float(v.detach()) for k,v in terms.items()}))
            if update in SLICES:
                panel=evaluate_candidate(discriminator,code,packs,target)
                with torch.no_grad():
                    monitor_rng=np.random.RandomState(29001)
                    f=np.r_[equilibrium[monitor_rng.randint(len(equilibrium),size=128)],
                        original.draw_episodes(groups,monitor_rng,896)]
                    _,fk=discriminator(torch.tensor(f),code);_,rk=discriminator(torch.tensor(target),code)
                kl=.5*float(fk.mean()+rk.mean())
                panel.update(updates=update,beta=beta,train_mixture_kl=kl,last_batch_terms=trace[-1])
                previous=panels[-1]['train_mixture_kl'] if panels else float('inf')
                panel['kl_gate']=arm!='vdb' or (kl<=.55 and previous<=.55)
                panels.append(panel)
                torch.save(dict(model=discriminator.state_dict(),optimizer=optimizer.state_dict(),updates=update,
                    real_rng=real_rng.get_state(),fake_rng=fake_rng.get_state(),noise_rng=noise_rng.get_state(),
                    beta=beta,target=target,code=code,initial_base_hash=e.parameter_hash(base)),output/f'{arm}_{update}.pt')
                write(output/f'{arm}_panels.json',panels)
                result['arms'][arm]=dict(panels=panels);write(output/'summary.json',result)
                print('REG',arm,update,'fork',panel['macro_fork_rank'],'corpus',panel['macro_corpus_fork_rank'],
                      'gain',panel['macro_gain_rank'],'KL',kl,'beta',beta,flush=True)
        candidates=[p for p in panels if p.get('kl_gate',True)]
        chosen=choose(candidates)
        if chosen is not None:
            path=(DATA/f"continuous_{chosen['updates']}.pt") if arm=='native' and chosen['updates']<=8192 else output/f"{arm}_{chosen['updates']}.pt"
            result['selected'][arm]=dict(path=str(path),sha256=e.sha256(path),updates=chosen['updates'],
                dev_score=dev_score(chosen),macro_gain_rank=chosen['macro_gain_rank'],kl=chosen['train_mixture_kl'])
        else:result['selected'][arm]=None
        result['arms'][arm]=dict(panels=panels,shared_suffix_fake_hash=fake_hash.hexdigest())
        write(output/f'{arm}_trace.json',trace);write(output/'summary.json',result)
    assert len({x['shared_suffix_fake_hash'] for x in result['arms'].values()})==1
    assert before==network_hashes(parent)
    for field in ('inputs','sources'):
        assert all(e.sha256(Path(p))==h for p,h in manifest[field].items())
    parent.get_env().close()
    result.update(status='complete',elapsed_s=time.monotonic()-started,ppo_updates=0,new_d_updates=90112,
        source_parent_data_unchanged=True)
    write(output/'summary.json',result);print('COMPLETE',result['elapsed_s'],result['selected'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
