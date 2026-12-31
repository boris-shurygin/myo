"""Physical exploration coverage and probability-update accounting for KEA01."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import betainc
import torch

from myo import vertical_kinematic_lambda as n

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'runs/kinematic_exploration_audit/KEA01'


def read(p):return json.loads(Path(p).read_text())

def corr(a,b):
    if np.std(a)==0 or np.std(b)==0:return None
    return float(np.corrcoef(a,b)[0,1])


def beta_interval(alpha,beta,lo,hi):
    lo,hi=np.clip(lo,0,1),np.clip(hi,0,1)
    left=betainc(alpha,beta,lo)
    return np.maximum(0,np.where(left>.5,
        betainc(beta,alpha,1-lo)-betainc(beta,alpha,1-hi),betainc(alpha,beta,hi)-left))


def main():
    torch.set_num_threads(1);torch.set_flush_denormal(True)
    lower,identity=n.load_lower()
    report={};checked=0;contexts={}
    for variant in ('lambda095','lambda1'):
        run=BASE/variant;config=read(run/'protocol.json')
        ix={k:i for i,k in enumerate(config['columns'])}
        chunks=[np.load(p) for p in sorted(run.glob('rollout_*.npz'))]
        assert len(chunks)==32
        rows=np.concatenate([d['rows'] for d in chunks])
        observations=np.concatenate([d['observations'].reshape(-1,60) for d in chunks])
        A=np.concatenate([d['advantages'].ravel() for d in chunks])
        centered=np.concatenate([(d['advantages'].ravel()-d['advantages'].mean())/(d['advantages'].std()+1e-8) for d in chunks])
        V=np.concatenate([d['values'].ravel() for d in chunks])
        dl=np.concatenate([d['logp_after']-d['logp_before'] for d in chunks])
        dq=np.concatenate([(d['mean_after'][:,0]-d['mean_before'][:,0])*.0632 for d in chunks])
        model,env,_=n.load(ROOT/'runs/kinematic_lambda/KL01'/variant/'last.zip',lower,identity)
        final_logp=[]
        with torch.no_grad():
            for d in chunks:
                obs=d['observations'].reshape(-1,60);actions=d['actions'].reshape(-1,2)
                for start in range(0,len(obs),128):
                    distribution=model.policy.get_distribution(torch.as_tensor(obs[start:start+128])).distribution
                    final_logp.append(distribution.log_prob(torch.as_tensor(actions[start:start+128])).sum(-1).numpy())
        final_dl=np.concatenate(final_logp)-np.concatenate([d['logp_before'] for d in chunks])
        env.close()
        episodes=read(run/'episodes.json');full=[e for e in episodes if e['full']]
        contexts[variant]=[(e['id'],e['name'],e['start'],observations[np.flatnonzero(rows[:,ix['episode']]==e['id'])[0]].copy()) for e in full]
        for e in episodes:
            a=rows[rows[:,ix['episode']]==e['id']]
            for label,qkey,vkey in (('actual','q','v'),('shadow','mean_q','mean_v')):
                qr=np.sqrt(np.mean((a[:,ix[qkey]]-a[:,ix['q_ref']])**2))
                vr=np.sqrt(np.mean((a[:,ix[vkey]]-a[:,ix['v_ref']])**2))
                m=.5*(qr/.005)**2+.5*(vr/.01)**2
                cost=.5*(qr/.005)**2+.5*(vr/.05)**2
                np.testing.assert_allclose([qr*1000,vr*1000,m,cost],
                    [e[label]['q_rmse_mm'],e[label]['v_rmse_mm_s'],e[label]['M'],e[label]['C50']],atol=1e-10)
                checked+=1
        families={}
        for family in sorted({e['family'] for e in full}):
            selected=[e for e in full if e['family']==family]
            families[family]=dict(episodes=len(selected),sampled_pass=sum(e['actual']['passed'] for e in selected),
                mean_pass=sum(e['shadow']['passed'] for e in selected),
                sampled_pass_mean_fail=sum(e['actual']['passed'] and not e['shadow']['passed'] for e in selected),
                improved10=sum(e['relative_C50_gain']>=.1 for e in selected),
                best_sampled_M=min(e['actual']['M'] for e in selected),
                best_paired_gain=max(e['relative_C50_gain'] for e in selected))
        holds={}
        for clip,target in enumerate((-.018,0.,.018)):
            mask=rows[:,ix['clip']]==clip;a=rows[mask]
            goal=a[:,ix['q_ref']]
            direction=np.sign(goal-a[:,ix['q_mu']])
            toward=(a[:,ix['q_target']]-a[:,ix['q_mu']])*direction>0
            actual_closer=np.abs(a[:,ix['q_target']]-goal)<np.abs(a[:,ix['q_mu']]-goal)
            lo=(goal-.001+.0181)/.0632;hi=(goal+.001+.0181)/.0632
            p=beta_interval(a[:,ix['alpha_q']],a[:,ix['beta_q']],lo,hi)
            expected=float(p.sum());observed=int((np.abs(a[:,ix['q_target']]-goal)<=.001).sum())
            runs=[];current=0;last_episode=None
            for row,ok in zip(a,toward):
                ep=int(row[ix['episode']])
                if ep!=last_episode:
                    if current:runs.append(current)
                    current=0;last_episode=ep
                if ok:current+=1
                elif current:runs.append(current);current=0
            if current:runs.append(current)
            u=dl[mask]
            holds[str(round(target*1000))]=dict(steps=len(a),q_mu_median_mm=float(np.median(a[:,ix['q_mu']])*1000),
                sigma_median_mm=float(np.median(a[:,ix['q_sigma']])*1000),
                target_gap_sigma_median=float(np.median(np.abs(a[:,ix['q_mu']]-goal)/a[:,ix['q_sigma']])),
                raw_A_mean=float(A[mask].mean()),raw_V_mean=float(V[mask].mean()),
                direction_toward_fraction=float(toward.mean()),command_closer_fraction=float(actual_closer.mean()),
                toward_delta_logp_mean=float(u[toward].mean()),away_delta_logp_mean=float(u[~toward].mean()),
                centered_A_toward_mean=float(centered[mask][toward].mean()),
                centered_A_away_mean=float(centered[mask][~toward].mean()),
                mean_update_toward_fraction=float((dq[mask]*direction>0).mean()),
                mean_signed_q_update_mm=float(np.mean(dq[mask]*direction)*1000),
                max_toward_run_steps=max(runs,default=0),runs_at_least5=sum(r>=5 for r in runs),
                target_band_probability_median=float(np.median(p)),target_band_probability_max=float(p.max()),
                target_band_expected_steps=expected,target_band_observed_steps=observed)
        gains=np.array([e['relative_C50_gain'] for e in full]);prob=np.array([e['delta_logp_mean'] for e in full])
        groups={}
        for label,selected in (('better_than_mean',[e for e in full if e['relative_C50_gain']>0]),
                               ('worse_than_mean',[e for e in full if e['relative_C50_gain']<=0]),
                               ('better10pct',[e for e in full if e['relative_C50_gain']>=.1]),
                               ('sample_pass_mean_fail',[e for e in full if e['actual']['passed'] and not e['shadow']['passed']]),
                               ('sample_pass_mean_fail_reward_better',[e for e in full if e['actual']['passed'] and not e['shadow']['passed'] and e['relative_C50_gain']>0])):
            single=[]
            for e in selected:
                indices=np.flatnonzero(rows[:,ix['episode']]==e['id'])
                if len(np.unique(indices//1024))==1:single.append(e)
            groups[label]=dict(episodes=len(selected),
                mean_delta_logp=float(np.mean([e['delta_logp_mean'] for e in selected])) if selected else None,
                probability_increased=sum(e['delta_logp_sum']>0 for e in selected),
                single_rollout_episodes=len(single),single_rollout_probability_increased=sum(e['delta_logp_sum']>0 for e in single),
                single_rollout_mean_delta_logp=float(np.mean([e['delta_logp_mean'] for e in single])) if single else None,
                final_density_increased=int(sum(final_dl[rows[:,ix['episode']]==e['id']].sum()>0 for e in selected)),
                final_mean_delta_logp=float(np.mean([final_dl[rows[:,ix['episode']]==e['id']].mean() for e in selected])) if selected else None)
        examples=read(run/'examples.json')
        for e in examples:
            m=rows[:,ix['episode']]==e['id']
            e['final_delta_logp_mean']=float(final_dl[m].mean())
            e['final_delta_logp_sum']=float(final_dl[m].sum())
        report[variant]=dict(summary=read(run/'summary.json'),families=families,holds=holds,groups=groups,
            sampled_C50_mean=float(np.mean([e['actual']['C50'] for e in full])),
            shadow_C50_mean=float(np.mean([e['shadow']['C50'] for e in full])),
            C50_better_M_worse=sum(e['relative_C50_gain']>0 and e['actual']['M']>=e['shadow']['M'] for e in full),
            reward_G_better=sum(e['actual']['G']>e['shadow']['G'] for e in full),
            sampled_q_rmse_mean=float(np.mean([e['actual']['q_rmse_mm'] for e in full])),
            shadow_q_rmse_mean=float(np.mean([e['shadow']['q_rmse_mm'] for e in full])),
            sampled_v_rmse_mean=float(np.mean([e['actual']['v_rmse_mm_s'] for e in full])),
            shadow_v_rmse_mean=float(np.mean([e['shadow']['v_rmse_mm_s'] for e in full])),
            pass_q_rmse_quantiles=np.quantile([e['actual']['q_rmse_mm'] for e in full if e['actual']['passed']],[0,.5,1]).tolist(),
            paired_gain_update_corr=corr(gains,prob),
            step_advantage_update_corr=corr(A,dl),centered_adv_times_delta_logp=float(np.mean(centered*dl)),
            examples=examples)
    for a,b in zip(contexts['lambda095'],contexts['lambda1'],strict=True):
        assert a[:3]==b[:3]
        np.testing.assert_array_equal(a[3],b[3])
    result=dict(variants=report,physical_metrics_checked=checked,exact_shared_native_episode_starts=len(contexts['lambda095']))
    (BASE/'analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    for variant,d in report.items():
        e=[e for e in read(BASE/variant/'episodes.json') if e['full']]
        gain=np.array([x['relative_C50_gain'] for x in e])*100
        axes[0].hist(gain,bins=30,alpha=.5,label=variant)
        axes[1].scatter([x['shadow']['M'] for x in e],[x['actual']['M'] for x in e],s=9,alpha=.6,label=variant)
        axes[2].scatter(gain,[x['delta_logp_mean'] for x in e],s=9,alpha=.6,label=variant)
    lim=max(axes[1].get_xlim()[1],axes[1].get_ylim()[1]);axes[1].plot([0,lim],[0,lim],'k--',lw=1)
    for ax,xlabel,ylabel in zip(axes,('Sampled improvement in physical C50, %','Mean-shadow M10','Sampled C50 improvement, %'),('Episodes','Sampled M10','Mean update of sampled log density')):
        ax.set(xlabel=xlabel,ylabel=ylabel);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(BASE/'exploration.png',dpi=150);plt.close(fig)
    for variant,d in report.items():
        fig,axes=plt.subplots(len(d['examples']),2,figsize=(11,3*len(d['examples'])),constrained_layout=True,squeeze=False)
        for axs,e in zip(axes,d['examples']):
            trace=np.load(BASE/variant/f"example_{e['id']}.npz");a=trace['during'];f=trace['final'];t=np.arange(len(a))*.02
            axs[0].plot(t,a[:,ix['q_ref']]*1000,'k--',label='reference')
            axs[0].plot(t,a[:,ix['q']]*1000,label='sampled')
            axs[0].plot(t,a[:,ix['mean_q']]*1000,label='paired mean')
            axs[0].plot(np.arange(len(f))*.02,f[:,ix['q']]*1000,label='final mean')
            axs[1].plot(t,a[:,ix['q_target']]*1000,label='sampled q*',alpha=.6)
            axs[1].plot(t,a[:,ix['q_mu']]*1000,label='sampling mean q*')
            axs[1].plot(t,a[:,ix['q_ref']]*1000,'k--',label='reference')
            for ax in axs:
                ax.set(xlabel='Time, s',ylabel='mm',title=f"{e['name']} start{e['start']} episode{e['id']}");ax.grid(alpha=.2);ax.legend(fontsize=7)
        fig.savefig(BASE/f'examples_{variant}.png',dpi=140);plt.close(fig)
    print(json.dumps({v:{k:x for k,x in d.items() if k!='examples'} for v,d in report.items()},indent=2))
    assert n.parameter_hash(lower.policy)==identity['policy_sha256']


if __name__=='__main__':main()
