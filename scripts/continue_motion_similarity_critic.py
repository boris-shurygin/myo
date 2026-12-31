"""Exact critic-only continuation of C01 with a larger update cap."""
from __future__ import annotations
import copy,json,time
from pathlib import Path
import numpy as np
import torch
from myo import motion_similarity_ppo as c
from myo.motion_similarity import sha,write
from myo.vertical_calm_value import critic_parameter
from scripts.audit_motion_similarity_critic import selected_hash,delta

ROOT=c.ROOT;SOURCE=ROOT/'runs/motion_similarity_critic/C01';OUT=SOURCE.parent/'C02'
PROTOCOL=ROOT/'docs/motion-similarity-critic-continuation-protocol.md'


def run(model,rows,kind):
    previous=json.loads((SOURCE/f'{kind}.json').read_text());saved=torch.load(SOURCE/f'{kind}.pt',map_location='cpu',weights_only=False)
    assert previous['updates']==2048
    p=copy.deepcopy(model.policy);p.load_state_dict(saved['last']);p.optimizer.load_state_dict(saved['last_optimizer']);p.set_training_mode(True)
    params=[]
    for n,v in p.named_parameters():
        v.requires_grad_(critic_parameter(n))
        if v.requires_grad:params.append(v)
    original=copy.deepcopy(p.state_dict());fixed=selected_hash(original,lambda n:not critic_parameter(n))
    x=torch.tensor([r['obs'] for r in rows],dtype=torch.float32);y=torch.tensor([r[kind] for r in rows],dtype=torch.float64)
    mc=np.asarray([r['MC24'] for r in rows]);train=np.array([i for i,r in enumerate(rows) if r['seed']!=9003]);dev=np.array([i for i,r in enumerate(rows) if r['seed']==9003])
    rng=np.random.default_rng(7100);order=[]
    def batch():
        if len(order)<64:order.extend(rng.permutation(train).tolist())
        ix=order[:64];del order[:64];return ix
    for _ in range(2048):batch()
    anchor=float('inf');stale=0
    history=copy.deepcopy(previous['history']);best=previous['best']['dev_label_mse'];best_state=copy.deepcopy(saved['best'])
    for row in history:
        if row['dev_label_mse']<=anchor*.99:anchor=row['dev_label_mse'];stale=0
        else:stale+=1
    def step_update(policy,ix):
        policy.optimizer.zero_grad(set_to_none=True)
        loss=.5*((policy.predict_values(x[ix]).flatten()-y[ix])/policy.value_net.scale).square().mean()
        loss.backward();torch.nn.utils.clip_grad_norm_([v for v in policy.parameters() if v.requires_grad],.5);policy.optimizer.step()
    # Same next update after two independent copies: no mutation of the actual continuation.
    state=copy.deepcopy(rng.bit_generator.state);remaining=order.copy();ix=batch();rng.bit_generator.state=state;order[:]=remaining
    probes=[copy.deepcopy(p) for _ in range(2)]
    for probe in probes:step_update(probe,ix)
    for key,v in probes[0].state_dict().items():assert torch.equal(v,probes[1].state_dict()[key]),key
    assert selected_hash(p.state_dict(),lambda n:True)==selected_hash(original,lambda n:True)
    started=time.monotonic();stop='critic_budget'
    for step in range(2049,32769):
        step_update(p,batch())
        if step%128:continue
        with torch.no_grad():pred=p.predict_values(x).flatten().numpy()
        mse=float(np.mean((pred[dev]-y.numpy()[dev])**2))
        gaps={str(s):{str(m):float(pred[next(i for i,r in enumerate(rows) if r['seed']==s and r['multiple']==m and r['t']==1)]-
            pred[next(i for i,r in enumerate(rows) if r['seed']==s and r['multiple']==0 and r['t']==1)]) for m in (-2,2)} for s in (9001,9002,9003)}
        record=dict(step=step,dev_label_mse=mse,train_MC_RMSE=float(np.sqrt(np.mean((pred[train]-mc[train])**2))),
            dev_MC_RMSE=float(np.sqrt(np.mean((pred[dev]-mc[dev])**2))),dev_bias=float(np.mean(pred[dev]-mc[dev])),next_state_gaps=gaps)
        history.append(record)
        if mse<best:best=mse;best_state=copy.deepcopy(p.state_dict())
        if mse<=anchor*.99:anchor=mse;stale=0
        else:stale+=1
        if step%1024==0:print(kind,json.dumps({k:v for k,v in record.items() if k!='next_state_gaps'}),flush=True)
        if stale>=4:stop='critic_plateau';break
    assert selected_hash(p.state_dict(),lambda n:not critic_parameter(n))==fixed
    for k in ('mean','variance','count'):assert torch.equal(p.state_dict()['value_net.'+k],original['value_net.'+k])
    torch.save(dict(best=best_state,last=p.state_dict(),last_optimizer=p.optimizer.state_dict(),rng=rng.bit_generator.state,remaining=order),OUT/f'{kind}.pt')
    result=dict(kind=kind,history=history,best=min(history,key=lambda r:r['dev_label_mse']),last=history[-1],stop=stop,
        updates=step,new_updates=step-2048,change=delta(original,p.state_dict()),elapsed_s=time.monotonic()-started,
        exact_next_copy_check=True,temporary_check_updates=2,actor_encoder_unchanged=True)
    write(OUT/f'{kind}.json',result);print('STOP',kind,stop,step,flush=True);return result


def main():
    torch.set_num_threads(1);torch.set_flush_denormal(True);OUT.mkdir(exist_ok=False)
    write(OUT/'protocol.json',dict(study='MOTION-SIMILARITY-CRITIC-CONTINUE-01',version='1.0',start_updates=2048,cap=32768,
        sources={str(p.relative_to(ROOT)):sha(p) for p in (PROTOCOL,Path(__file__),ROOT/'scripts/audit_motion_similarity_critic.py')},
        inputs={str(p.relative_to(ROOT)):sha(p) for p in (SOURCE/'fixed_labels.json',SOURCE/'TDlambda30.pt',SOURCE/'MC24.pt',SOURCE/'TDlambda30.json',SOURCE/'MC24.json')},
        PPO_updates=0,physical_steps=0))
    lower,ident=c.native.load_lower();model,env,_=c.load(ROOT/'runs/motion_similarity_ppo/MP02/signal_audit_last/family_best.zip',lower,ident)
    frozen=c.native.parameter_hash(model.policy),c.native.parameter_hash(lower.policy),c.reward_hashes(model)
    rows=json.loads((SOURCE/'fixed_labels.json').read_text())['rows'];results={k:run(model,rows,k) for k in ('TDlambda30','MC24')}
    assert frozen==(c.native.parameter_hash(model.policy),c.native.parameter_hash(lower.policy),c.reward_hashes(model))
    write(OUT/'results.json',{k:{a:b for a,b in v.items() if a!='history'} for k,v in results.items()});env.close()
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
