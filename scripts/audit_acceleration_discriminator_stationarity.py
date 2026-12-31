"""AWR03: finite reference support versus physically continuous repetition."""
import argparse
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from myo import vertical_acceleration_window_amp as e
from scripts.audit_acceleration_discriminator_geometry import DATA, PARENT, write
from scripts.audit_acceleration_window_amp import cost, describe, network_hashes, scores

PROTOCOL = Path('docs/acceleration-discriminator-stationarity-audit.md')


def repeat(model, tape, preroll):
    env = e.WindowEnv()
    env.reward_evaluator = lambda h: 0.
    env.reset()
    histories, acceleration, q, v = [], [], [], []
    failed = False
    commands = np.r_[preroll, np.tile(tape, (50,1))]
    for action in commands:
        _, _, terminated, truncated, info = env.step(action)
        assert not truncated
        acceleration.append(info['acceleration_m_s2'])
        histories.append(info['amp_history'])
        q.append(env.physical.position);v.append(env.physical.velocity)
        if terminated:
            failed = True
            break
    histories = np.asarray(histories)
    ds = scores(model, histories)
    reward = e.amp_reward(torch.tensor(ds)).numpy()
    errors = cost(histories)
    cases = []
    for cycle in (0,1,2,9,24,49):
        first = len(preroll)+cycle*len(tape)
        ids = np.arange(max(first,14), min(first+len(tape),len(histories)))
        if not len(ids):
            continue
        cases.append(dict(cycle=cycle+1,scored_intervals=len(ids),reward=describe(reward[ids]),
            zero_fraction=float(np.mean(reward[ids]==0)),score=describe(ds[ids]),
            acceleration_rms=float(np.sqrt(np.mean(np.asarray(acceleration)[ids]**2))),
            mean_acceleration=float(np.mean(np.asarray(acceleration)[ids])),
            mean_window_acceleration=float(np.mean(histories[ids])*e.ACC_SCALE),
            nearest_cost=float(np.mean(errors[ids])),
            end_q_m=float(q[ids[-1]]),end_v_m_s=float(v[ids[-1]])))
    return dict(failure=failed,commands=len(histories),preroll=len(preroll),period=len(tape),
        q_m=describe(q),v_m_s=describe(v),cases=cases),dict(
        histories=histories,acceleration=acceleration,q=q,v=v,scores=ds,reward=reward,cost=errors)


def run(output):
    output.mkdir(parents=True,exist_ok=False)
    (output/'sources').mkdir()
    started=time.monotonic()
    torch.set_num_threads(1)
    inputs=[PARENT/'last.zip',PARENT/'last.zip.metadata.json',
            DATA/'best'/'rollout.npz',DATA/'last'/'rollout.npz']
    manifest=dict(study='ACC-D-STATIONARITY-01',version='1.0',run='AWR03',
        inputs={str(p):e.sha256(p) for p in inputs},sources={},
        resources=dict(cpu=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),threads=1),
        plan=dict(repetitions=50,periods=[30,25],ppo_updates=0,d_updates=0))
    for path in (Path(__file__),Path('scripts/audit_acceleration_discriminator_geometry.py'),
                 Path('scripts/audit_acceleration_window_amp.py'),PROTOCOL):
        manifest['sources'][str(path)]=e.sha256(path)
        shutil.copy2(path,output/'sources'/path.name)
    write(output/'protocol.json',manifest)
    model,_,_=e.load(PARENT/'last.zip')
    original=network_hashes(model)
    reference=e.reference()
    real=e.windows(reference)
    multiplicity=np.zeros(len(reference),int)
    for i in range(len(real)):
        multiplicity[i:i+e.HISTORY]+=1
    np.testing.assert_allclose(np.dot(multiplicity,reference)/multiplicity.sum(),real.mean(),rtol=0,atol=1e-14)
    compatible=np.max(abs(real[:,None,1:]-real[None,:,:-1]),axis=-1)<1e-8
    reach=compatible.copy()
    for k in range(len(real)):
        reach |= reach[:,k,None]&reach[None,k,:]
    result=dict(status='running',reference=dict(acceleration=reference.tolist(),
        window_means=real.mean(1).tolist(),window_frame_multiplicity=multiplicity.tolist(),
        clip_mean_acceleration=float(reference.mean()),positive_distribution_mean_acceleration=float(real.mean()),
        clip_impulse=float(reference.sum()*e.DT),positive_max_window_mean=float(real.mean(1).max()),
        exact_overlap_edges=np.argwhere(compatible).tolist(),exact_cycle_exists=bool(np.diag(reach).any()),
        implied_velocity_change_per_10_s=float(real.mean()*10)),shortcut={},physical={})
    threshold=real.mean(1).max()
    for label in ('best','last'):
        data=np.load(DATA/label/'rollout.npz')
        means=data['histories'][15:].mean(1)*e.ACC_SCALE
        result['shortcut'][label]=dict(threshold_m_s2=float(threshold),
            real_positive_fraction=1.,fake_negative_fraction=float(np.mean(means>threshold)),
            balanced_accuracy=.5*(1+float(np.mean(means>threshold))),
            actual_window_mean=describe(means))
    native=e.native.witness()
    for name,tape,preroll in (
        ('repeat_600ms',native['commands'],np.empty((0,2))),
        ('repeat_500ms',native['commands'][5:],native['commands'][:5])):
        summary,arrays=repeat(model,tape,preroll)
        result['physical'][name]=summary
        np.savez_compressed(output/(name+'.npz'),**arrays)
        write(output/'summary.json',result)
        print('REPEAT',name,summary,flush=True)
    assert original==network_hashes(model)
    for field in ('inputs','sources'):
        assert all(e.sha256(Path(p))==digest for p,digest in manifest[field].items())
    model.get_env().close()
    result.update(status='complete',elapsed_s=time.monotonic()-started,ppo_updates=0,d_updates=0,
                  original_networks_sources_data_unchanged=True)
    write(output/'summary.json',result)
    print('COMPLETE',result['elapsed_s'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
