"""Critic trainability, target provenance and matched local value-only fits."""
from __future__ import annotations

import copy
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from myo import motion_similarity_ppo as c
from myo.motion_similarity import sha, write
from myo.vertical_calm_value import critic_parameter

ROOT=c.ROOT
BASE=ROOT/'runs/motion_similarity_ppo/MP02'
OUT=ROOT/'runs/motion_similarity_critic/C01'
PROTOCOL=ROOT/'docs/motion-similarity-critic-protocol.md'
PARENT=BASE/'signal_audit_last/family_best.zip'


def weights(path):
    with zipfile.ZipFile(path) as z:
        return torch.load(io.BytesIO(z.read('policy.pth')),map_location='cpu',weights_only=True)


def selected_hash(state, predicate):
    h=hashlib.sha256()
    for name,value in sorted(state.items()):
        if predicate(name):h.update(name.encode());h.update(value.cpu().numpy().tobytes())
    return h.hexdigest()


def delta(a,b):
    keys=[k for k in a if critic_parameter(k) and ('weight' in k or 'bias' in k)]
    return dict(changed_tensors=sum(not torch.equal(a[k],b[k]) for k in keys),total_tensors=len(keys),
        l2=float(sum((a[k].double()-b[k].double()).square().sum() for k in keys).sqrt()),
        max_abs=max(float((a[k]-b[k]).abs().max()) for k in keys))


def structural(model):
    old=weights(c.PARENT);report={};initial_hashes=[]
    for arm in c.ARMS:
        states={t:weights(BASE/arm/f'{t}.zip') for t in ('initial','best','last')}
        p=json.loads((BASE/arm/'progress.json').read_text())
        initial_hashes.append(selected_hash(states['initial'],critic_parameter))
        report[arm]=dict(parent_to_initial=delta(old,states['initial']),
            initial_to_best=delta(states['initial'],states['best']),initial_to_last=delta(states['initial'],states['last']),
            value_count_initial=float(states['initial']['value_net.count']),
            value_count_last=float(states['last']['value_net.count']),accepted=p['accepted_PPO'])
    assert len(set(initial_hashes))==1
    p=model.policy;params=[(n,v) for n,v in p.named_parameters() if critic_parameter(n)]
    opt_ids={id(v) for group in p.optimizer.param_groups for v in group['params']}
    runtime=[dict(name=n,requires_grad=v.requires_grad,in_optimizer=id(v) in opt_ids,
        optimizer_steps=float(p.optimizer.state[v].get('step',0)),
        square_avg_l2=float(p.optimizer.state[v]['square_avg'].double().norm())) for n,v in params]
    assert all(r['requires_grad'] and r['in_optimizer'] and r['optimizer_steps']>0 for r in runtime)
    probe=copy.deepcopy(p);before=copy.deepcopy(probe.state_dict())
    data=np.load(BASE/'family/rollout_0139264.npz')
    obs=torch.as_tensor(data['observations'].reshape(-1,60)[:128])
    targets=torch.as_tensor(data['returns'].reshape(-1)[:128])
    probe.optimizer.zero_grad(set_to_none=True)
    loss=.5*((probe.predict_values(obs).flatten()-targets)/probe.value_net.scale).square().mean()
    loss.backward()
    gradients={n:float(v.grad.double().norm()) if v.grad is not None else None for n,v in probe.named_parameters()}
    assert all(gradients[n] is not None and gradients[n]>0 for n,_ in params)
    assert all(v is None for n,v in gradients.items() if not critic_parameter(n))
    torch.nn.utils.clip_grad_norm_(probe.parameters(),.5);probe.optimizer.step()
    change=delta(before,probe.state_dict());assert change['changed_tensors']==len(params)
    assert selected_hash(before,lambda n:not critic_parameter(n))==selected_hash(probe.state_dict(),lambda n:not critic_parameter(n))
    return dict(arms=report,identical_fresh_critic=True,runtime=runtime,critic_parameters=sum(v.numel() for _,v in params),
        one_value_step=change,gradients=gradients,actor_encoder_unchanged=True)


def drift():
    results={}
    for arm in c.ARMS:
        series=[]
        logs={r['steps']:r for r in (json.loads(t) for t in (BASE/arm/'updates.jsonl').read_text().splitlines())}
        for path in sorted((BASE/arm).glob('rollout_*.npz')):
            step=int(path.stem.split('_')[1]);d=np.load(path);v=d['values'].flatten();target=d['returns'].flatten()
            row=d['rows'];raw=row[:,4]
            # rows[4] is style reward; physical failures do not occur in MP02.
            aug=d['rewards'].flatten()-raw
            series.append(dict(steps=step,V_mean=float(v.mean()),V_max=float(v.max()),target_mean=float(target.mean()),
                target_max=float(target.max()),style_mean=float(raw.mean()),bootstrap_sum=float(aug.sum()),
                V_above100=int((v>100.001).sum()),target_above100=int((target>100.001).sum()),
                td_target_shift=float((target-v).mean()),EV=logs[step]['critic_explained_variance']))
        results[arm]=dict(first_V_bound_violation=next((x for x in series if x['V_above100']),None),
            first_target_bound_violation=next((x for x in series if x['target_above100']),None),series=series)
    write(OUT/'rollout_drift.json',results)
    return {a:{k:v for k,v in r.items() if k!='series'} for a,r in results.items()}


def replay(model,env):
    long=json.loads((BASE/'long_return_audit/results.json').read_text())
    short=json.loads((BASE/'signal_audit_last/results.json').read_text())
    env.burnin_predictor=lambda obs:model.predict(obs,deterministic=True)[0]
    obs,_=env.reset(seed=0,options=dict(skill=3,context=1,reference_start=False))
    for _ in range(10):obs,_,failed,_,_=env.step(model.predict(obs,deterministic=True)[0]);assert not failed
    initial=copy.deepcopy(env.snapshot());rows=[];checked=0
    for branch in long['cases']:
        env.restore(copy.deepcopy(initial));observations=[env.observation().copy()]
        ref=next(r for r in short['cases'] if r['context']==1 and r['prefix']==1 and r['seed']==branch['seed'] and r['multiple']==branch['multiple'])
        for t in range(30):
            old=branch['trace'][t];obs,r,failed,_,info=env.step(np.asarray(old[3:5]));checked+=1
            np.testing.assert_array_equal([r,info['q_m'],info['v_m_s']],old[:3]);assert not failed
            observations.append(obs.copy())
        with torch.no_grad():v=model.policy.predict_values(torch.as_tensor(np.asarray(observations))).flatten().numpy()
        np.testing.assert_allclose(v,[ref['trace'][0]['V']]+[r['next_V'] for r in ref['trace']],rtol=0,atol=2e-5)
        rew=np.asarray(branch['trace'])[:,0];mc=np.zeros(len(rew)+1)
        for i in range(len(rew)-1,-1,-1):mc[i]=rew[i]+.99*mc[i+1]
        td=np.zeros(31);td[30]=v[30]
        for i in range(29,-1,-1):td[i]=rew[i]+.99*((1-.95)*v[i+1]+.95*td[i+1])
        for i in range(1,30):rows.append(dict(seed=branch['seed'],multiple=branch['multiple'],t=i,
            obs=observations[i].tolist(),MC24=mc[i],TDlambda30=td[i],V=float(v[i]),tail_bound=110*.99**(1200-i)))
    write(OUT/'fixed_labels.json',dict(rows=rows,replayed_steps=checked,preparation_steps=15,
        max_MC_tail_bound=max(r['tail_bound'] for r in rows),new_long_rollouts=0))
    return rows


def fit(model,rows,kind):
    torch.manual_seed(7100);rng=np.random.default_rng(7100)
    p=copy.deepcopy(model.policy);p.set_training_mode(True)
    original=copy.deepcopy(p.state_dict());fixed_hash=selected_hash(original,lambda n:not critic_parameter(n))
    params=[]
    for n,v in p.named_parameters():
        v.requires_grad_(critic_parameter(n))
        if v.requires_grad:params.append(v)
    for group in p.optimizer.param_groups:group['lr']=7.5e-6
    x=torch.tensor([r['obs'] for r in rows],dtype=torch.float32)
    y=torch.tensor([r[kind] for r in rows],dtype=torch.float64)
    mc=np.asarray([r['MC24'] for r in rows]);train=np.array([i for i,r in enumerate(rows) if r['seed']!=9003]);dev=np.array([i for i,r in enumerate(rows) if r['seed']==9003])
    history=[];best_state=None;best=float('inf');anchor=float('inf');stale=0
    def evaluate(step):
        nonlocal best_state,best,anchor,stale
        with torch.no_grad():pred=p.predict_values(x).flatten().numpy()
        gap={str(s):{str(m):float(pred[next(i for i,r in enumerate(rows) if r['seed']==s and r['multiple']==m and r['t']==1)]-
            pred[next(i for i,r in enumerate(rows) if r['seed']==s and r['multiple']==0 and r['t']==1)]) for m in (-2,2)} for s in (9001,9002,9003)}
        mse=float(np.mean((pred[dev]-y.numpy()[dev])**2))
        rec=dict(step=step,dev_label_mse=mse,train_MC_RMSE=float(np.sqrt(np.mean((pred[train]-mc[train])**2))),
            dev_MC_RMSE=float(np.sqrt(np.mean((pred[dev]-mc[dev])**2))),dev_bias=float(np.mean(pred[dev]-mc[dev])),next_state_gaps=gap)
        history.append(rec)
        if mse<best:best=mse;best_state=copy.deepcopy(p.state_dict())
        if mse<=anchor*.99:anchor=mse;stale=0
        else:stale+=1
        return rec
    evaluate(0);started=time.monotonic();stop='critic_budget';order=[]
    for step in range(1,2049):
        if len(order)<64:order.extend(rng.permutation(train).tolist())
        ix=order[:64];del order[:64]
        p.optimizer.zero_grad(set_to_none=True)
        loss=.5*((p.predict_values(x[ix]).flatten()-y[ix])/p.value_net.scale).square().mean()
        loss.backward();torch.nn.utils.clip_grad_norm_(params,.5);p.optimizer.step()
        if step%128==0:
            rec=evaluate(step);print('FIT',kind,json.dumps({k:v for k,v in rec.items() if k!='next_state_gaps'}),flush=True)
            if step>=512 and stale>=4:stop='critic_plateau';break
    last_state=copy.deepcopy(p.state_dict());last=history[-1]
    assert selected_hash(last_state,lambda n:not critic_parameter(n))==fixed_hash
    for n in ('mean','variance','count'):assert torch.equal(original['value_net.'+n],last_state['value_net.'+n])
    p.load_state_dict(best_state);best_result=min(history,key=lambda r:r['dev_label_mse'])
    torch.save(dict(initial=original,best=best_state,last=last_state,last_optimizer=p.optimizer.state_dict()),OUT/f'{kind}.pt')
    result=dict(kind=kind,history=history,best=best_result,last=last,stop=stop,updates=step,
        change=delta(original,last_state),actor_encoder_unchanged=True,value_stats_unchanged=True,elapsed_s=time.monotonic()-started)
    write(OUT/f'{kind}.json',result);return result


def plot(drifts,fits):
    fig,ax=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    data=json.loads((OUT/'rollout_drift.json').read_text())
    for a in c.ARMS:
        s=data[a]['series'];ax[0].plot([r['steps']/1000 for r in s],[r['V_max'] for r in s],label=a)
    ax[0].axhline(100,color='black',linestyle='--');ax[0].set(xlabel='Original MP02 decisions (thousands)',ylabel='Max raw V',title='Recorded critic predictions');ax[0].legend()
    for name,r in fits.items():ax[1].plot([v['step'] for v in r['history']],[v['dev_MC_RMSE'] for v in r['history']],label=name)
    ax[1].set(xlabel='Critic-only minibatch updates',ylabel='Dev MC return RMSE',yscale='log',title='Same critic, different fixed targets');ax[1].legend()
    for a in ax:a.grid(alpha=.2)
    for ext in ('png','svg'):fig.savefig(OUT/f'critic_audit.{ext}',dpi=150)
    plt.close(fig)


def main():
    torch.set_num_threads(1);torch.set_flush_denormal(True);OUT.mkdir(parents=True,exist_ok=False)
    lower,ident=c.native.load_lower();model,env,_=c.load(PARENT,lower,ident)
    frozen=c.reward_hashes(model),c.native.parameter_hash(model.policy),c.native.parameter_hash(lower.policy)
    write(OUT/'protocol.json',dict(study='MOTION-SIMILARITY-CRITIC-01',version='1.0',
        sources={str(p.relative_to(ROOT)):sha(p) for p in (PROTOCOL,Path(__file__))},parent_sha=sha(PARENT),
        long_data_sha=sha(BASE/'long_return_audit/results.json'),PPO_updates=0,CPU=sorted(__import__('os').sched_getaffinity(0)),
        LR=7.5e-6,max_critic_updates=2048,minibatch=64,value_stats='frozen'))
    started=time.monotonic();st=structural(model);write(OUT/'trainability.json',st);print('TRAINABILITY',json.dumps(st['arms']),flush=True)
    dr=drift();write(OUT/'drift_summary.json',dr);rows=replay(model,env)
    fits={kind:fit(model,rows,kind) for kind in ('TDlambda30','MC24')}
    assert frozen==(c.reward_hashes(model),c.native.parameter_hash(model.policy),c.native.parameter_hash(lower.policy))
    write(OUT/'results.json',dict(trainability=st,drift=dr,fits={k:{a:b for a,b in v.items() if a!='history'} for k,v in fits.items()},
        frozen_originals_unchanged=True,PPO_updates=0,physical_replay_steps=285,elapsed_s=time.monotonic()-started))
    plot(dr,fits);env.close();print('COMPLETE',flush=True)


if __name__=='__main__':main()
