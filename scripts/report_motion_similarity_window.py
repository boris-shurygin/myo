"""Posthoc physical and finite-return diagnostics for MW01."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from myo import motion_similarity_window as c
from myo.motion_similarity import write


def read_lines(path):return [json.loads(x) for x in Path(path).read_text().splitlines()]


def rescore(case):
    a=np.asarray(case['samples']);k=case['skill'];part=a[a[:,13]>20]
    q0=float(a[a[:,13]==20,1][0]);speed=c.native.SPEEDS[k]
    rmse=float(np.sqrt(np.mean((part[:,2]-speed)**2)))
    gain=float(part[:,2].mean()/speed) if speed else None
    drift=float(part[-1,1]-q0);span=float(np.ptp(np.r_[q0,part[:,1]]))
    failed=bool(a[:,10].any());M=(rmse/.005)**2+100*failed
    if not speed:M+=(drift/.003)**2
    passed=not failed and rmse<=(.004 if k>=3 else .003)
    passed=bool(passed and (.5<=gain<=1.5 if speed else abs(drift)<=.003 and span<=.003))
    return dict(M=M,passed=passed,failed=failed,v_rmse_mm_s=rmse*1000,
                v_mean_mm_s=float(part[:,2].mean()*1000),S=float(part[:,9].mean()))


def main():
    out=c.OUT;panels=read_lines(out/'evaluations.jsonl');updates=read_lines(out/'updates.jsonl')
    final=json.loads((out/'final.json').read_text()) if (out/'final.json').exists() else None
    history=json.loads((c.previous.OUT/'final.json').read_text())
    comparison={}
    for tag in ('best','last'):
        comparison[f'MF01/{tag}']={}
        for split in ('train','dev','test'):
            rows=[rescore(r) for r in history[tag][split]['cases']]
            comparison[f'MF01/{tag}'][split]=dict(successes=sum(r['passed'] for r in rows),total=len(rows),
                M=float(np.mean([r['M'] for r in rows])),meanS=float(np.mean([r['S'] for r in rows])))
    audits=[];counts=dict(terminals=0,steps=0,cuts=0,max_reward_error=0.,max_terminal_target_error=0.,max_cut_target_error=0.)
    for path in sorted(out.glob('rollout_*.npz')):
        with np.load(path) as b:
            row=b['rows'];reward=b['rewards'].ravel();value=b['values'].ravel()
            terminal=row[:,15].astype(bool)|row[:,5].astype(bool)
            expected=np.where(row[:,13],row[:,4]/25,0)-10*row[:,5]
            reward_error=float(abs(reward-expected).max());terminal_error=float(abs(b['returns'].ravel()[terminal]-reward[terminal]).max())
            assert reward_error<2e-8 and terminal_error<2e-6
            cut=json.loads(path.with_suffix('.json').read_text())
            tail=reward[-1]+(0. if cut['cut_done'] else cut['cut_value'])
            cut_error=float(abs(b['returns'].ravel()[-1]-tail))
            assert cut_error<2e-6
            counts['cuts']+=1;counts['max_cut_target_error']=max(counts['max_cut_target_error'],cut_error)
            counts['steps']+=len(row);counts['terminals']+=int(terminal.sum())
            counts['max_reward_error']=max(counts['max_reward_error'],reward_error)
            counts['max_terminal_target_error']=max(counts['max_terminal_target_error'],terminal_error)
            errors=[];ideal_errors=[];mc_returns=[];starts=np.flatnonzero(b['episode_starts'].ravel())
            upper=np.minimum(25,np.rint(b['observations'][:,-1]/c.native.DT))/25
            ends=np.flatnonzero(terminal)
            for start in starts:
                later=ends[ends>=start]
                if not len(later):continue
                end=later[0]
                # Every state/return pair is collected by one fixed rollout policy.
                ret=np.cumsum(reward[start:end+1][::-1],dtype=np.float64)[::-1]
                errors.extend(value[start:end+1]-ret)
                ideal_errors.extend(upper[start:end+1]-ret);mc_returns.extend(ret)
            audits.append(dict(steps=int(path.stem.split('_')[1]),Vmax=float(value.max()),
                target_max=float(b['returns'].max()),MC_samples=len(errors),
                MC_RMSE=float(np.sqrt(np.mean(np.square(errors)))),MC_bias=float(np.mean(errors)),
                MC_explained_variance=float(1-np.var(errors)/max(np.var(mc_returns),1e-12)),
                perfect_S_clock_RMSE=float(np.sqrt(np.mean(np.square(ideal_errors)))),
                V_above_remaining_bound=int((value>upper+.001).sum()),
                max_V_bound_excess=float(np.maximum(value-upper,0).max()),
                rawS=float(row[row[:,13].astype(bool),4].mean()),failures=int(row[:,5].sum())))
    write(out/'return_diagnostics.json',dict(checks=counts,rollouts=audits))
    write(out/'analysis.json',dict(comparison_same_400_900_window=comparison,
        return_checks=counts,latest={k:v for k,v in panels[-1].items() if k!='cases'},
        accepted=sum(u['accepted_steps'] for u in updates),rejected=sum(len(u['rejected_kl']) for u in updates),
        limitations='New joint finite objective, not reward-only or gamma-only matched A/B',
        final=None if final is None else {tag:{split:{k:v for k,v in final[tag][split].items() if k!='cases'}
            for split in ('train','dev','test','sampled_test')} for tag in ('best','last')}))
    fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    x=np.array([p['steps'] for p in panels])/1000
    axes[0].plot(x,[p['successes'] for p in panels]);axes[0].set(ylim=(0,25.5),ylabel='Passed /25')
    axes[1].plot(x,[p['mean_profile_mse'] for p in panels]);axes[1].set(ylabel='Physical M (lower is better)')
    axes[2].plot(x,[p['mean_window_score'] for p in panels]);axes[2].set(ylabel='Mean S, 400-900ms',ylim=(0,1.02))
    old_panels=read_lines(c.previous.OUT/'evaluations.jsonl')
    old_x=np.array([p['steps'] for p in old_panels])/1000
    old_rows=[[rescore(r) for r in p['cases']] for p in old_panels]
    for ax,values in zip(axes,([sum(r['passed'] for r in rows) for rows in old_rows],
            [np.mean([r['M'] for r in rows]) for rows in old_rows],
            [np.mean([r['S'] for r in rows]) for rows in old_rows])):
        ax.lines[0].set_label('MW01 finite mean S')
        ax.plot(old_x,values,'--',color='grey',label='MF01, rescored same window')
        ax.legend(fontsize=7)
    for ax in axes:ax.set(xlabel='Middle decisions, thousands');ax.grid(alpha=.2)
    for ext in ('png','svg'):fig.savefig(out/f'learning.{ext}',dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    x=np.array([a['steps'] for a in audits])/1000
    axes[0].plot(x,[a['Vmax'] for a in audits],label='Raw V max');axes[0].plot(x,[a['target_max'] for a in audits],label='GAE target max')
    axes[0].axhline(1,color='k',linestyle=':');axes[0].legend();axes[0].set(ylabel='Value/target')
    axes[1].plot(x,[a['MC_RMSE'] for a in audits]);axes[1].set(ylabel='V vs sampled finite MC, RMSE')
    axes[2].plot(x,[a['MC_bias'] for a in audits]);axes[2].axhline(0,color='k',linestyle=':');axes[2].set(ylabel='V minus sampled finite MC, bias')
    for ax in axes:ax.set(xlabel='Middle decisions, thousands');ax.grid(alpha=.2)
    for ext in ('png','svg'):fig.savefig(out/f'critic.{ext}',dpi=150)
    plt.close(fig)
    if final:
        fig,axes=plt.subplots(5,5,figsize=(17,12),constrained_layout=True)
        for k,name in enumerate(c.native.NAMES):
            cases=[r for split in ('train','dev') for r in final['best'][split]['cases'] if r['skill']==k]
            for col,case in enumerate(cases):
                ax=axes[k,col]
                for tag,style in (('best','-'),('last',':')):
                    row=next(r for r in final[tag][case['split']]['cases'] if r['skill']==k and r['context']==case['context'])
                    trace=np.asarray(row['burnin']+row['samples'])
                    ax.plot(trace[:,13]*20,trace[:,2]*1000,style,label=tag)
                ax.axhline(c.native.SPEEDS[k]*1000,color='k',linestyle='--',linewidth=.8)
                ax.axvspan(400,900,color='green',alpha=.06)
                ax.set(title=f"{name}, q0={case['q0_mm']:.2f}mm",xlabel='Time, ms',ylabel='v, mm/s');ax.grid(alpha=.2)
        axes[0,0].legend()
        for ext in ('png','svg'):fig.savefig(out/f'velocities.{ext}',dpi=150)
        plt.close(fig)
    print(json.dumps(dict(steps=counts['steps'],checks=counts,last=panels[-1]['successes'],final=final is not None)),flush=True)


if __name__=='__main__':main()
