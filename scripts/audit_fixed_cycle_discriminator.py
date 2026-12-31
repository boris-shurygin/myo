"""Frozen-policy 2x2 audit of KF01 discriminator fitting, R1 and negative data."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from myo import vertical_kinematic_fixed_cycle as c

ROOT=c.ROOT
PARENT=ROOT/'runs/kinematic_fixed_cycle/KF01/sine1'
OUTPUT=ROOT/'runs/kinematic_fixed_cycle/KD01'
SEED=20261217
ARMS=(('A_more_fit',5.,False),('B_no_R1',0.,False),('C_hold_data',5.,True),('D_no_R1_hold',0.,True))


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def append(path,value):
    with Path(path).open('a') as f:f.write(json.dumps(value,allow_nan=False)+'\n')


def optimizer_for(d,parent):
    opt=torch.optim.Adam(d.parameters(),lr=3e-4)
    opt.load_state_dict(copy.deepcopy(parent.disc_optimizer.state_dict()))
    return opt


def objective(d,z,real,fake,r1):
    real=real.detach().clone().requires_grad_(True)
    p,n=d(real,z.expand(len(real),-1)),d(fake,z.expand(len(fake),-1))
    ls=.5*((p-1).square().mean()+(n+1).square().mean())
    gradient=torch.autograd.grad(p.sum(),real,create_graph=True)[0]
    gp=gradient.square().sum(-1).mean()
    head=.01*d.head.weight.square().sum()
    decay=1e-4*sum(x.square().sum() for x in d.parameters() if x.ndim>1)
    loss=ls+r1*gp+head+decay
    return loss,dict(ls=float(ls.detach()),gradient_squared_norm=float(gp.detach()),
        weighted_R1=float((r1*gp).detach()),head_L2=float(head.detach()),trunk_L2_including_head=float(decay.detach()),total=float(loss.detach()))


def component_gradients(d,z,bank,replay,holds,augmented,r1):
    rng=torch.get_rng_state();torch.manual_seed(24681357)
    real,fake=sampler(bank,replay,holds,augmented)
    torch.set_rng_state(rng)
    real=real.clone().requires_grad_(True)
    p,n=d(real,z.expand(len(real),-1)),d(fake,z.expand(len(fake),-1))
    ls=.5*((p-1).square().mean()+(n+1).square().mean())
    gradient=torch.autograd.grad(p.sum(),real,create_graph=True)[0]
    gp=r1*gradient.square().sum(-1).mean()
    params=list(d.parameters())
    def vector(term):
        parts=torch.autograd.grad(term,params,retain_graph=True,allow_unused=True)
        return torch.cat([(torch.zeros_like(p) if g is None else g).flatten().double() for p,g in zip(params,parts,strict=True)])
    a,b=vector(ls),vector(gp)
    denom=float(a.norm()*b.norm())
    return dict(LS_parameter_gradient_norm=float(a.norm()),R1_parameter_gradient_norm=float(b.norm()),
        LS_R1_gradient_cosine=float(torch.dot(a,b))/denom if denom>0 else None)


@torch.no_grad()
def raw_scores(d,z,h):
    parts=[]
    for i in range(0,len(h),1024):
        x=torch.as_tensor(h[i:i+1024]);parts.append(d(x,z.expand(len(x),-1)).numpy())
    return np.concatenate(parts)


def reward(d):return np.maximum(0,1-.25*(np.asarray(d)-1)**2)


def auc(real,fake):
    order=np.sort(fake)
    return float((np.searchsorted(order,real,'left')+np.searchsorted(order,real,'right')).mean()/(2*len(fake)))


def score_report(scores):
    result={}
    for name,d in scores.items():
        result[name]=dict(count=len(d),D_mean=float(d.mean()),D_std=float(d.std()),
            D_q05=float(np.quantile(d,.05)),D_median=float(np.median(d)),D_q95=float(np.quantile(d,.95)),
            positive_fraction=float((d>0).mean()),negative_fraction=float((d<0).mean()),reward_mean=float(reward(d).mean()))
        if not name.startswith('real') and name!='oracle':
            result[name].update(auc_real_vs_fake=auc(scores['real_dev'],d),
                balanced_sign_accuracy=float(.5*((scores['real_dev']>0).mean()+(d<0).mean())),
                real_minus_fake_reward=float(reward(scores['real_dev']).mean()-reward(d).mean()))
    real=result['real_dev'];holds=[result[f'hold_dev_{name}'] for name in ('center','minimum','maximum')]
    result['diagnostic_QA']=bool(real['positive_fraction']>=.9 and result['oracle']['reward_mean']>=.65
        and all(row['real_minus_fake_reward']>=.1 and row['balanced_sign_accuracy']>=.9 for row in holds))
    result['old_readiness']=bool(real['positive_fraction']>=.7 and real['reward_mean']>=.65)
    return result


def panel_histories(panel):
    result=[]
    for row in panel['cases']:
        full=np.asarray(row['burnin_samples']+row['samples'])[:,1:3].astype(np.float32)
        for j in range(15,len(row['samples'])):
            result.append((full[5+j-np.arange(16)]/[.05,.1]).astype(np.float32).ravel())
    return np.asarray(result)


def physical_holds(model,env,cycle):
    result={}
    env.recorder=env.reward_evaluator=None;env.scored_steps=420
    for start,label in ((140,'train'),(210,'dev')):
        for name,q in (('center',cycle[:,0].mean()),('minimum',cycle[:,0].min()),('maximum',cycle[:,0].max())):
            unit=.5+.5*(np.array([q,0.])-c.TARGET_CENTER)/c.TARGET_SCALE
            assert np.all((unit>=0)&(unit<=1))
            env.burnin_predictor=lambda obs:unit
            env.reset(seed=0,options=dict(clip_index=env.reference_index,start_frame=start))
            h=[]
            for i in range(420):
                _,_,failed,_,info=env.step(unit)
                if failed:raise RuntimeError('Physical hold failed; never discard an episode')
                if i>=50:h.append(info['history'].copy())
            result[f'hold_{label}_{name}']=np.asarray(h)
    return result


def sampler(bank,replay,holds,augmented):
    train=np.flatnonzero(np.arange(len(bank))%5!=4)
    real=torch.as_tensor(bank[train[torch.randint(len(train),(128,)).numpy()]])
    count=32 if augmented else 64
    latest=replay[-1024:]
    ci=torch.randint(len(latest),(count,)).numpy();ri=torch.randint(len(replay),(count,)).numpy()
    parts=[latest[ci],replay[ri]]
    if augmented:
        hi=torch.randint(len(holds),(64,)).numpy();parts.append(holds[hi])
    return real,torch.as_tensor(np.concatenate(parts))


def parity(model,z,bank,replay):
    torch.manual_seed(SEED)
    real,fake=sampler(bank,replay,np.empty((0,32)),False)
    a,b=copy.deepcopy(model.discriminator),copy.deepcopy(model.discriminator)
    oa,ob=optimizer_for(a,model),optimizer_for(b,model)
    loss,terms=objective(a,z,real,fake,5.)
    oa.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(a.parameters(),5.);oa.step()
    # Literal inherited fitting formula, independently of objective().
    r=real.detach().clone().requires_grad_(True)
    p,n=b(r,z.expand(len(r),-1)),b(fake,z.expand(len(fake),-1))
    ls=.5*((p-1).square().mean()+(n+1).square().mean())
    gradient=torch.autograd.grad(p.sum(),r,create_graph=True)[0]
    decay=sum(x.square().sum() for x in b.parameters() if x.ndim>1)
    expected=ls+5*gradient.square().sum(-1).mean()+.01*b.head.weight.square().sum()+1e-4*decay
    np.testing.assert_array_equal(float(loss.detach()),float(expected.detach()))
    ob.zero_grad(set_to_none=True);expected.backward();torch.nn.utils.clip_grad_norm_(b.parameters(),5.);ob.step()
    assert c.parameter_hash(a)==c.parameter_hash(b)
    for sa,sb in zip(oa.state.values(),ob.state.values(),strict=True):
        for key in sa:torch.testing.assert_close(sa[key],sb[key],rtol=0,atol=0)
    return dict(loss_and_Adam_update_exact=True,terms=terms)


def dev_loss(scores,augmented):
    fake=(scores['replay']+1)**2
    negative=float(fake.mean())
    if augmented:
        holds=np.concatenate([scores[f'hold_dev_{k}'] for k in ('center','minimum','maximum')])
        negative=.5*negative+.5*float(((holds+1)**2).mean())
    return float(.5*(((scores['real_dev']-1)**2).mean()+negative))


def run_arm(name,r1,augmented,model,z,groups,holds):
    directory=OUTPUT/name;directory.mkdir()
    torch.manual_seed(SEED)
    d=copy.deepcopy(model.discriminator);opt=optimizer_for(d,model)
    started=time.monotonic();anchor=None;stale=0;best=None;best_update=0;common=None
    updates=0;clipped=0;grad_max=0.;last_terms=None
    bank=model.bank_h;replay=model.replay_h
    for update in range(4097):
        if update%128==0:
            scores={key:raw_scores(d,z,h) for key,h in groups.items()}
            report=score_report(scores);value=dev_loss(scores,augmented)
            row=dict(updates=update,parent_D_updates=model.disc_updates,cumulative_D_updates=model.disc_updates+update,
                dev_LS=value,report=report,elapsed_s=time.monotonic()-started,
                grad_norm_max=grad_max,gradient_clipping_count=clipped,last_batch_terms=last_terms)
            append(directory/'curve.jsonl',row)
            if best is None or value<best['dev_LS']:
                best=row;best_update=update
                torch.save(dict(D=d.state_dict(),optimizer=opt.state_dict(),updates=update,parent=c.sha256(PARENT/'last.zip'),audit_only=True),directory/'best.pt')
                np.savez_compressed(directory/'best_scores.npz',**scores)
            if update==1024:common=row
            if update%512==0:print(name+' '+json.dumps(dict(updates=update,dev_LS=value,QA=report['diagnostic_QA'],
                real_reward=report['real_dev']['reward_mean'],hold_reward=report['hold_dev_center']['reward_mean'])),flush=True)
            improved=anchor is None or value<=anchor*.995
            if improved:anchor=value
            stale=0 if improved else stale+1
            if update>=1024 and stale>=8:
                stop='D_fixed_data_plateau';break
            if update==4096:
                stop='D_diagnostic_budget';break
        real,fake=sampler(bank,replay,holds,augmented)
        loss,last_terms=objective(d,z,real,fake,r1)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite diagnostic D loss')
        opt.zero_grad(set_to_none=True);loss.backward()
        norm=float(torch.nn.utils.clip_grad_norm_(d.parameters(),5.));grad_max=max(grad_max,norm);clipped+=norm>5.
        opt.step();updates+=1
    assert updates==update
    np.savez_compressed(directory/'last_scores.npz',**scores)
    torch.save(dict(D=d.state_dict(),optimizer=opt.state_dict(),updates=update,parent=c.sha256(PARENT/'last.zip'),audit_only=True),directory/'last.pt')
    gradient_diagnostic=component_gradients(d,z,bank,replay,holds,augmented,r1)
    summary=dict(gradient_diagnostic=gradient_diagnostic,name=name,r1=r1,augmented=augmented,stop_reason=stop,updates=update,best_updates=best_update,
        initial_D_hash=c.parameter_hash(model.discriminator),last_D_hash=c.parameter_hash(d),best=best,last=row,common1024=common)
    write(directory/'summary.json',summary)
    return summary


def figures(summaries,initial):
    colors=('tab:blue','tab:orange','tab:green','tab:red')
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),constrained_layout=True)
    for item,color in zip(summaries,colors):
        curve=[json.loads(line) for line in (OUTPUT/item['name']/'curve.jsonl').read_text().splitlines()]
        steps=[r['updates'] for r in curve]
        axes[0].plot(steps,[r['dev_LS'] for r in curve],label=item['name'],color=color)
        axes[1].plot(steps,[r['report']['hold_dev_center']['real_minus_fake_reward'] for r in curve],label=item['name'],color=color)
        axes[2].plot(steps,[r['report']['hold_dev_center']['balanced_sign_accuracy'] for r in curve],label=item['name'],color=color)
    for ax,y in zip(axes,('Balanced dev LS (own data mixture)','Reward(real) − reward(center hold)','Balanced sign accuracy: real vs hold')):
        ax.set(xlabel='Additional D-only updates',ylabel=y);ax.grid(alpha=.2);ax.legend(fontsize=7)
    axes[1].axhline(.1,color='.5',ls='--');axes[2].axhline(.9,color='.5',ls='--')
    fig.savefig(OUTPUT/'learning.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14,8),constrained_layout=True)
    choices=[('initial',OUTPUT/'initial_scores.npz')]+[(s['name'],OUTPUT/s['name']/'last_scores.npz') for s in summaries]
    for ax,(name,path) in zip(axes.ravel(),choices):
        with np.load(path) as a:
            for key,label in (('real_dev','native cycle'),('replay','retained policy replay'),('hold_dev_center','physical center hold')):
                ax.hist(a[key],bins=35,density=True,histtype='step',linewidth=1.5,label=label)
        ax.axvline(0,color='.5',ls='--');ax.set(title=name,xlabel='Raw D output (not probability)',ylabel='Density');ax.legend(fontsize=7)
    axes.ravel()[-1].axis('off')
    fig.savefig(OUTPUT/'score_distributions.png',dpi=150);plt.close(fig)


def main():
    torch.set_num_threads(1);torch.set_flush_denormal(True)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    if (OUTPUT/'protocol.json').exists():raise FileExistsError('Preserve the previous audit')
    lower,identity=c.load_lower();model,env,meta=c.load(PARENT/'last.zip',lower,identity)
    hashes=dict(policy=c.parameter_hash(model.policy),lower=c.parameter_hash(lower.policy),D=c.parameter_hash(model.discriminator),ZIP=c.sha256(PARENT/'last.zip'))
    sources=[Path(__file__),ROOT/'docs/fixed-cycle-discriminator-audit-protocol.md']
    resolved=dict(study='KF-D-AUDIT-01',version='1.0',parent=meta,parent_hashes=hashes,arms=ARMS,seed=SEED,
        max_updates=4096,minimum=1024,patience=8,check_interval=128,progress_relative=.005,
        optimizer=copy.deepcopy(model.disc_optimizer.param_groups[0]),sources={str(p.relative_to(ROOT)):c.sha256(p) for p in sources})
    resolved['optimizer'].pop('params')
    write(OUTPUT/'protocol.json',resolved)
    for p in sources:
        target=OUTPUT/'sources'/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(p.read_bytes())
    model.policy.requires_grad_(False)
    with torch.no_grad():z=model.policy.mlp_extractor.encoder(torch.as_tensor(model.bank_r[:1])).detach()
    _,cycle=c.reference_data(env.dataset)
    groups=dict(real_train=model.bank_h[np.arange(140)%5!=4],real_dev=model.bank_h[np.arange(140)%5==4],replay=model.replay_h.copy())
    rows=np.concatenate([np.load(p)['rows'] for p in sorted(PARENT.glob('rollout_*.npz'))[-8:]])
    assert len(rows)==len(model.replay_h)==8192
    checked=0
    for i in range(15,len(rows)):
        if rows[i,13]>=21:
            h=(rows[i-np.arange(16),:2].astype(np.float32)/[.05,.1]).astype(np.float32).ravel()
            np.testing.assert_array_equal(h,model.replay_h[i]);checked+=1
    groups.update(physical_holds(model,env,cycle))
    groups['policy_external']=panel_histories(json.loads((PARENT/'last_evaluation.json').read_text())['mean'])
    groups['oracle']=panel_histories(json.loads((ROOT/'runs/kinematic_fixed_cycle/KF01/preflight/oracle.json').read_text()))
    holds=np.concatenate([groups[f'hold_train_{k}'] for k in ('center','minimum','maximum')])
    np.savez_compressed(OUTPUT/'data.npz',**groups,z=z.numpy())
    check=parity(model,z,model.bank_h,model.replay_h)
    scores={key:raw_scores(model.discriminator,z,h) for key,h in groups.items()}
    np.savez_compressed(OUTPUT/'initial_scores.npz',**scores)
    initial=score_report(scores)
    check.update(gradient_diagnostic=component_gradients(model.discriminator,z,model.bank_h,model.replay_h,holds,False,5.),
        replay_reconstruction_exact_rows=checked,
        positive_constant_D_0_01_old_readiness=bool(.01>0 and reward(.01)>=.65),initial=initial)
    write(OUTPUT/'initial.json',check);print('INITIAL '+json.dumps(check),flush=True)
    summaries=[run_arm(name,r1,augmented,model,z,groups,holds) for name,r1,augmented in ARMS]
    assert c.parameter_hash(model.policy)==hashes['policy'] and c.parameter_hash(lower.policy)==hashes['lower']
    assert c.parameter_hash(model.discriminator)==hashes['D'] and c.sha256(PARENT/'last.zip')==hashes['ZIP']
    for filename,digest in meta['contract']['sources'].items():assert c.sha256(ROOT/filename)==digest
    for filename,digest in resolved['sources'].items():assert c.sha256(ROOT/filename)==digest
    # Independent saved-score verification, not the online helper's report.
    checked_scores=0
    for item in summaries:
        with np.load(OUTPUT/item['name']/'last_scores.npz') as data:
            for key in data.files:
                d=data[key];r=np.clip(1-((d-1)/2)**2,0,None)
                np.testing.assert_allclose(r.mean(),item['last']['report'][key]['reward_mean'],atol=1e-12,rtol=0)
                checked_scores+=1
    figures(summaries,initial)
    write(OUTPUT/'summary.json',dict(parent_hashes=hashes,initial=check,runs=summaries,
        weights_and_sources_unchanged=True,independent_score_checks=checked_scores))
    env.close();print('COMPLETE',flush=True)


if __name__=='__main__':main()
