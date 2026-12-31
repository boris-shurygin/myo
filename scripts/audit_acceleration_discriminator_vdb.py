"""AWR02: matched D-only LS/AMP versus LS/AMP with a VDB posterior."""
import argparse
import copy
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
from scripts.audit_acceleration_discriminator_geometry import (
    DATA, PARENT, PROTOCOL, forward, pack, physical_panels, write,
)
from scripts.audit_acceleration_window_amp import describe, network_hashes

SLICES = (512, 2048, 4096, 8192)


class ProbeDiscriminator(nn.Module):
    def __init__(self, base, *, bottleneck):
        super().__init__()
        self.base = copy.deepcopy(base)
        self.bottleneck = bottleneck
        if bottleneck:
            self.log_variance = nn.Linear(128, 128)
            nn.init.zeros_(self.log_variance.weight)
            nn.init.zeros_(self.log_variance.bias)

    def forward(self, history, code, noise=None):
        encoded_code = self.base.code(code.expand(len(history), -1))
        mean = self.base.motion(torch.cat((history, encoded_code), -1))
        kl = torch.zeros(len(history), dtype=mean.dtype)
        latent = mean
        if self.bottleneck:
            log_variance = self.log_variance(mean)
            variance = torch.exp(log_variance)
            kl = .5*(mean.square()+variance-1.-log_variance).sum(-1)
            if noise is not None:
                latent = mean+torch.exp(.5*log_variance)*noise
        return self.base.logit(latent).flatten(), kl


@torch.no_grad()
def evaluate(discriminator, code, packed):
    rewards, scores, kls = {}, {}, {}
    for key in ('real','rollout','forks','gains'):
        x = packed[key]
        s, kl = discriminator(torch.tensor(x.reshape(-1, e.HISTORY), dtype=torch.float32), code)
        scores[key] = s.numpy().reshape(x.shape[:-1])
        rewards[key] = np.maximum(0., 1.-.25*(scores[key]-1.)**2)
        kls[key] = kl.numpy()
    panel = physical_panels(packed, scores, rewards)
    panel['heldout_continuation'] = dict(score=describe(scores['rollout'][15:]),
        reward=describe(rewards['rollout'][15:]), posterior_kl=describe(kls['rollout'][15:]))
    panel['real_score'] = describe(scores['real'])
    return panel, scores, rewards


def objective(discriminator, code, real, fake, beta, noise):
    real = real.detach().requires_grad_(True)
    pos_noise, neg_noise = (noise[:len(real)], noise[len(real):]) if noise is not None else (None,None)
    positive, positive_kl = discriminator(real, code, pos_noise)
    negative, negative_kl = discriminator(fake, code, neg_noise)
    classification = .5*((positive-1).square().mean()+(negative+1).square().mean())
    derivative = torch.autograd.grad(positive.sum(), real, create_graph=True)[0]
    r1 = 5*derivative.square().sum(-1).mean()
    l2 = .01*discriminator.base.logit.weight.square().sum()
    kl = .5*(positive_kl.mean()+negative_kl.mean())
    total = classification+r1+l2+beta*(kl-.5)
    return total, dict(classification=classification, r1=r1, l2=l2, kl=kl)


def run(output):
    audit = json.loads(Path('runs/acceleration_discriminator_geometry/AWR01/summary.json').read_text())
    assert audit['status']=='complete' and audit['original_networks_sources_data_unchanged']
    output.mkdir(parents=True, exist_ok=False)
    (output/'sources').mkdir()
    torch.set_num_threads(1)
    started = time.monotonic()
    parent, _, meta = e.load(PARENT/'last.zip')
    original_hashes = network_hashes(parent)
    packed = pack('last')
    code = parent.reward_encoder(torch.tensor(e.native.skills()[0].features()[None])).detach().float()
    groups, equilibrium = parent.fake_groups()
    target = packed['real'].astype(np.float32)
    paths = [PARENT/'last.zip', PARENT/'last.zip.metadata.json', DATA/'last'/'rollout.npz',
             DATA/'last'/'local_update.json', DATA/'physical_controls.json',
             Path('runs/acceleration_discriminator_geometry/AWR01/summary.json')]
    manifest = dict(study='ACC-D-GEOMETRY-01', version='1.0', run='AWR02',
        inputs={str(p):e.sha256(p) for p in paths}, sources={},
        resources=dict(cpu=sorted(os.sched_getaffinity(0)), nice=os.getpriority(os.PRIO_PROCESS,0), threads=1),
        plan=dict(shared_initialization_seed=17001,batch_seed=19001,noise_seed=23001,
                  slices=SLICES,updates_per_arm=8192,lr=3e-4,batch=128,r1=5.,l2=.01,
                  kl_target=.5,dual_step=1e-5,initial_beta=0.,ppo_updates=0,
                  fake_sampler='pinned last replay7/8 plus equilibrium1/8; identical batches'),
        parent_steps=meta['trained_steps'])
    for path in (Path(__file__), Path('scripts/audit_acceleration_discriminator_geometry.py'),
                 Path('scripts/audit_acceleration_window_amp.py'),PROTOCOL,Path('docs/training-protocol.md')):
        manifest['sources'][str(path)] = e.sha256(path)
        shutil.copy2(path, output/'sources'/path.name)
    write(output/'protocol.json', manifest)
    torch.manual_seed(17001)
    base = original.WindowDiscriminator()
    shared_initial_hash = e.parameter_hash(base)
    results = dict(status='running',shared_initial_hash=shared_initial_hash,arms={})
    for arm, bottleneck in (('native',False),('vdb',True)):
        discriminator = ProbeDiscriminator(base,bottleneck=bottleneck)
        assert e.parameter_hash(discriminator.base)==shared_initial_hash
        optimizer = torch.optim.Adam(discriminator.parameters(),lr=3e-4)
        rng = np.random.RandomState(19001)
        noise_generator = torch.Generator().manual_seed(23001)
        beta = 0.
        trace = []
        batch_digest = __import__('hashlib').sha256()
        for update in range(1,8193):
            real = target[rng.randint(len(target),size=128)]
            fake = np.concatenate((equilibrium[rng.randint(len(equilibrium),size=16)],
                                   original.draw_episodes(groups,rng,112)))
            batch_digest.update(real.tobytes());batch_digest.update(fake.tobytes())
            noise = torch.randn((256,128),generator=noise_generator) if bottleneck else None
            loss, terms = objective(discriminator,code,torch.tensor(real),torch.tensor(fake),beta,noise)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite {arm} objective at{update}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(discriminator.parameters(),5.)
            optimizer.step()
            if bottleneck:
                beta = max(0.,beta+1e-5*(float(terms['kl'].detach())-.5))
            if update%128==0:
                trace.append(dict(updates=update,beta=beta,**{k:float(v.detach()) for k,v in terms.items()}))
            if update in SLICES:
                panel,scores,rewards = evaluate(discriminator,code,packed)
                with torch.no_grad():
                    monitor_rng = np.random.RandomState(29001)
                    monitor_fake = np.concatenate((equilibrium[monitor_rng.randint(len(equilibrium),size=128)],
                        original.draw_episodes(groups,monitor_rng,896)))
                    fake_score, fake_kl = discriminator(torch.tensor(monitor_fake),code)
                    real_score, real_kl = discriminator(torch.tensor(target),code)
                panel.update(updates=update,beta=beta,train_mixture_kl=.5*float(fake_kl.mean()+real_kl.mean()),
                    fake_score=describe(fake_score.numpy()),
                    classification_accuracy=.5*(float((real_score>0).float().mean())+float((fake_score<0).float().mean())),
                    last_batch_terms=trace[-1])
                results['arms'].setdefault(arm,[]).append(panel)
                write(output/'summary.json',results)
                np.savez_compressed(output/f'{arm}_{update}.npz',
                    **{f'score_{k}':v for k,v in scores.items()},**{f'reward_{k}':v for k,v in rewards.items()})
                torch.save(dict(model=discriminator.state_dict(),optimizer=optimizer.state_dict(),
                    beta=beta,updates=update,shared_initial_hash=shared_initial_hash),output/f'{arm}_{update}.pt')
                print('D_ONLY',arm,update,'KL',panel['train_mixture_kl'],'beta',beta,
                      'accuracy',panel['classification_accuracy'],
                      'fork_rank',panel['forks']['accuracy_with_half_ties'],
                      'gain_rank',panel['gains']['rank']['accuracy_with_half_ties'],
                      'real_reward',panel['real']['mean'],
                      'fake_reward',panel['heldout_continuation']['reward']['mean'],flush=True)
        results[arm+'_batch_hash'] = batch_digest.hexdigest()
        write(output/(arm+'_trace.json'),trace)
    assert results['native_batch_hash']==results['vdb_batch_hash']
    assert original_hashes==network_hashes(parent)
    for field in ('inputs','sources'):
        assert all(e.sha256(Path(p))==digest for p,digest in manifest[field].items())
    parent.get_env().close()
    results.update(status='complete',elapsed_s=time.monotonic()-started,ppo_updates=0,d_updates=16384,
                   original_networks_sources_data_unchanged=True)
    write(output/'summary.json',results)
    print('COMPLETE',results['elapsed_s'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
