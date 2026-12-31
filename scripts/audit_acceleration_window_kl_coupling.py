"""AWC02: finish critic fitting after a shared PPO KL stop, on fixed offline data."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from myo import vertical_acceleration_window_continuous as e
from scripts.audit_acceleration_window_bootstrap import actor_hash, values
from scripts.audit_acceleration_window_continuous import make_buffer

PARENT=Path('runs/acceleration_window/ACC-WIN02')
DATA=Path('runs/acceleration_window_debug/AWC01')


def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False))


def run(output):
    output.mkdir(parents=True,exist_ok=False);source=output/'sources';source.mkdir();torch.set_num_threads(1);started=time.monotonic()
    manifest=dict(study='ACC-WIN02-DEBUG-01',version='1.1',base='PPO-MUSCLE-1.0',
        factor='finish critic-only minibatches after actor KL stop on fixed data',sources={},parents={},
        resources=dict(cpu=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),threads=1))
    for path in (Path(__file__),Path('scripts/audit_acceleration_window_bootstrap.py'),Path('scripts/audit_acceleration_window_continuous.py'),Path('docs/acceleration-window-continuous-debug.md')):
        shutil.copy2(path,source/path.name);manifest['sources'][path.name]=e.sha256(path)
    results={}
    for label,filename in (('best','best.zip'),('last','last.zip')):
        model,_,meta=e.load(PARENT/filename,resume=True)
        manifest['parents'][label]=dict(checkpoint_sha=e.sha256(PARENT/filename),data_sha=e.sha256(DATA/label/'rollout.npz'),learning_rate=model.learning_rate)
        write(output/'protocol.json',manifest)
        data=dict(np.load(DATA/label/'rollout.npz'))
        b=make_buffer(model,data,'fixed_gae')
        # Critic-only buffers omit advantages; a PPO replay must restore them.
        b.advantages=data['native_advantages'].astype(np.float32)[:,None].copy()
        b.values=data['raw_values'].astype(np.float32)[:,None].copy()
        np.testing.assert_array_equal(b.advantages[:,0],data['native_advantages'])
        assert b.advantages.std()>0.
        obs=torch.tensor(data['observations'][:,0]);targets=data['native_returns'];mc=data['mc_targets']
        def metrics():
            v=values(model,data['observations'][:,0]);return dict(mean=float(v.mean()),maximum=float(v.max()),
                target_rmse=float(np.sqrt(np.mean((v-targets)**2))),mc_rmse=float(np.sqrt(np.mean((v-mc)**2))))
        before=metrics();np.random.seed(16000)
        batches=[]
        for _ in range(10):batches.extend(list(b.get(128)))
        calls=[0]
        def replay_get(batch_size):
            assert batch_size==128
            epoch=calls[0];calls[0]+=1
            return iter(batches[epoch*8:(epoch+1)*8])
        b.get=replay_get
        model.rollout_buffer=b;model.collection_audit={'offline':True}
        model._setup_learn(1024,reset_num_timesteps=False)
        dh=e.parameter_hash(model.discriminator)
        model.train();audit=copy.deepcopy(model.last_audit);native=metrics();ah=actor_hash(model)
        with torch.no_grad():old_distribution=model.policy.get_distribution(obs).distribution
        accepted=audit['accepted_steps'];scale=float(model.policy.value_net.scale)
        for batch in batches[accepted:]:
            v=model.policy.predict_values(batch.observations).flatten()
            loss=model.vf_coef*(v-batch.returns).square().mean()/scale**2
            model.policy.optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(),.5);model.policy.optimizer.step()
        assert ah==actor_hash(model) and dh==e.parameter_hash(model.discriminator)
        with torch.no_grad():
            now=model.policy.get_distribution(obs).distribution
            kl=float(torch.distributions.kl_divergence(old_distribution,now).sum(-1).mean())
        assert kl==0.
        results[label]=dict(before=before,native=native,continued=metrics(),native_accepted=accepted,
            native_rejections=audit['rejected_kl'],extra_critic_steps=80-accepted,actor_unchanged_after_native=True,actor_kl=kl)
        write(output/'results.json',results)
        torch.save(dict(schema='myo.critic_kl_coupling_debug.v1',policy=model.policy.state_dict(),optimizer=model.policy.optimizer.state_dict()),output/(label+'_offline.pt'))
        print(label,results[label],flush=True);model.get_env().close()
    write(output/'summary.json',dict(status='complete',elapsed_s=time.monotonic()-started,results=results))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);run(parser.parse_args().output)
