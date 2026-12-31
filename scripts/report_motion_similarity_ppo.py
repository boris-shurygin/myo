"""Summarize physical outcomes of the matched frozen-reward PPO study."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from myo import motion_similarity_ppo as c
from myo.motion_similarity import write

COLORS = dict(ls='#777777', identity='#2878b5', family='#e07b2d')


def read_rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x]


def combined(panels):
    cases = [row for split in ('train','dev') for row in panels[split]['cases']]
    return dict(M=float(np.mean([x['M'] for x in cases])),
        passes=sum(x['passed'] for x in cases), failures=sum(x['failed'] for x in cases),
        families={name:dict(M=float(np.mean([x['M'] for x in cases if x['name']==name])),
            passes=sum(x['passed'] for x in cases if x['name']==name),
            velocity_mm_s=float(np.mean([x['v_mean_mm_s'] for x in cases if x['name']==name])))
            for name in c.native.NAMES})


def report(out):
    history = {a:read_rows(out/a/'evaluations.jsonl') for a in c.ARMS}
    common = set.intersection(*(set(p['steps'] for p in rows) for rows in history.values()))
    common_step = max(common)
    results = {}
    for arm in c.ARMS:
        final = json.loads((out/arm/'final.json').read_text())
        updates = read_rows(out/arm/'updates.jsonl')
        last = final['last']['study']
        common_panel = next(p for p in history[arm] if p['steps']==common_step)
        protected = c.StudyMonitor.start(history[arm][0]).cycle.protected
        common_best = min((p for p in history[arm] if p['steps']<=common_step), key=lambda p:c.rank(p,protected))
        results[arm] = dict(initial=combined_panel(history[arm][0]),
            common=combined_panel(common_panel), common_best=combined_panel(common_best),
            common_best_steps=common_best['steps'], best=combined(final['best']), last=combined(final['last']),
            best_steps=final['best']['steps'], last_steps=final['last']['steps'],
            stop=last['stop_reason'], elapsed_s=last['elapsed_s'],
            accepted=last['accepted_PPO'], rejected=last['rejected_PPO'],
            cycles=last['monitor']['cycle']['cycle'],failed_cycles=last['monitor']['cycle']['failed_cycles'],
            final_lr=updates[-1]['lr'],final_k=updates[-1]['k'],
            zero_update_rollouts=sum(u['accepted_steps']==0 for u in updates),
            backoffs=sum(e['kind']=='KL_backoff' for e in last['events']),
            best_test=final['best']['test']['successes'], last_test=final['last']['test']['successes'],
            best_noisy=final['best']['sampled_test']['successes'],
            last_noisy=final['last']['sampled_test']['successes'],
            best_noisy_k=final['best']['k'], last_noisy_k=final['last']['k'])
    write(out/'analysis.json', dict(common_steps=common_step, arms=results))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for arm, rows in history.items():
        x = [r['steps']/1000 for r in rows]
        axes[0,0].plot(x, [r['mean_profile_mse'] for r in rows], label=arm, color=COLORS[arm])
        axes[0,1].plot(x, [r['successes'] for r in rows], label=arm, color=COLORS[arm])
        axes[1,0].plot(x, [np.mean([p['v_rmse_mm_s'] for p in r['cases'] if p['name']=='fast_up']) for r in rows], color=COLORS[arm])
        axes[1,1].plot(x, [np.mean([abs(p['drift_mm']) for p in r['cases'] if p['name']=='hold']) for r in rows], color=COLORS[arm])
    titles = [('Physical M (lower is better)', 'M'), ('Passed rest cases', 'Cases / 25'),
              ('Fast up: velocity RMSE', 'mm/s'), ('Hold: absolute drift', 'mm')]
    for ax, (title, ylabel) in zip(axes.flat, titles):
        ax.set(title=title, xlabel='New middle decisions (thousands)', ylabel=ylabel)
        ax.grid(alpha=.25)
    axes[0,0].set_yscale('log')
    axes[0,0].legend(); axes[0,1].set_ylim(0,26)
    for suffix in ('png','svg'):
        fig.savefig(out/f'learning.{suffix}', dpi=160)
    plt.close(fig)
    # Full best physical trajectories at all five main starting positions.
    fig, axes = plt.subplots(5, 5, figsize=(18, 12), sharex=True, constrained_layout=True)
    for skill in range(5):
        for column, (split, context) in enumerate((('train',0),('dev',0),('train',1),('dev',1),('train',2))):
            ax = axes[skill,column]
            for arm in c.ARMS:
                final = json.loads((out/arm/'final.json').read_text())
                case = next(r for r in final['best'][split]['cases'] if r['skill']==skill and r['context']==context)
                a = np.array(case['burnin']+case['samples'])
                t = np.arange(1,len(a)+1)*.02
                ax.plot(t,a[:,2]*1000,color=COLORS[arm],label=arm)
                ax.set_title(f"{c.native.NAMES[skill]} @ {case['q0_mm']:.2f} mm",fontsize=9)
            ax.axhline(c.native.SPEEDS[skill]*1000,color='black',linestyle='--',linewidth=1)
            ax.axvspan(0,.1,color='gray',alpha=.15); ax.axvline(.3,color='gray',linestyle=':',linewidth=.8); ax.grid(alpha=.2)
            if column==0: ax.set_ylabel('v, mm/s')
            if skill==4: ax.set_xlabel('Episode time, s')
    axes[0,0].legend(fontsize=8)
    for suffix in ('png','svg'):
        fig.savefig(out/f'best_velocities.{suffix}',dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(5, 5, figsize=(18, 12), sharex=True, constrained_layout=True)
    for skill in range(5):
        for column, (split, context) in enumerate((('train',0),('dev',0),('train',1),('dev',1),('train',2))):
            ax = axes[skill,column]
            for arm in c.ARMS:
                final = json.loads((out/arm/'final.json').read_text())
                case = next(r for r in final['best'][split]['cases'] if r['skill']==skill and r['context']==context)
                a = np.array(case['burnin']+case['samples'])
                t = np.arange(1,len(a)+1)*.02
                ax.plot(t,a[:,1]*1000-case['q0_mm'],color=COLORS[arm],label=arm)
                ax.set_title(f"{c.native.NAMES[skill]} @ {case['q0_mm']:.2f} mm",fontsize=9)
            if skill==0:
                ax.axhline(0,color='black',linestyle='--',linewidth=1)
            ax.axvspan(0,.1,color='gray',alpha=.15); ax.grid(alpha=.2)
            if column==0: ax.set_ylabel('q minus start, mm')
            if skill==4: ax.set_xlabel('Episode time, s')
    axes[0,0].legend(fontsize=8)
    for suffix in ('png','svg'):
        fig.savefig(out/f'best_positions.{suffix}',dpi=150)
    plt.close(fig)
    plot_counterfactual(out)
    print(json.dumps(dict(common_steps=common_step,arms=results),indent=2))


def plot_counterfactual(out):
    long_path = out/'long_return_audit/results.json'
    if long_path.exists():
        data = json.loads(long_path.read_text())
        fig, axes = plt.subplots(1,3,figsize=(14,4),sharey=True,constrained_layout=True)
        for ax,seed in zip(axes,range(9001,9004)):
            base = next(r for r in data['cases'] if r['seed']==seed and r['multiple']==0)
            b = np.asarray(base['trace'])[:,0]
            for multiple,color in ((-2,'#2878b5'),(2,'#e07b2d')):
                row = next(r for r in data['cases'] if r['seed']==seed and r['multiple']==multiple)
                rewards = np.asarray(row['trace'])[:,0]
                delta = np.cumsum((.99**np.arange(len(b)))*(rewards-b))
                ax.plot((np.arange(len(b))+1)*.02,delta,color=color,label=f'q {multiple:+d} std: reward return')
                pair = next(r for r in data['pairs'] if r['seed']==seed and r['multiple']==multiple)
                ax.axhline(pair['GAE_gap'],color=color,linestyle='--',linewidth=1,label=f'q {multiple:+d} std: GAE')
            bound = data['pairs'][0]['pair_tail_bound']
            ax.axhspan(-bound,bound,color='gray',alpha=.15)
            ax.axvline(.6,color='gray',linestyle=':',linewidth=1)
            ax.axhline(0,color='black',linewidth=.6)
            ax.set(xscale='log',xlabel='Continuation horizon, seconds',title=f'Coupled seed {seed}')
            ax.grid(alpha=.2)
        axes[0].set_ylabel('Difference from zero intervention')
        axes[0].legend(fontsize=7)
        for suffix in ('png','svg'):
            fig.savefig(out/f'critic_counterfactual.{suffix}',dpi=160)
        plt.close(fig)


def combined_panel(panel):
    cases = panel['cases']
    return dict(M=panel['mean_profile_mse'], passes=panel['successes'], failures=panel['failures'],
        families={name:dict(M=float(np.mean([x['M'] for x in cases if x['name']==name])),
            passes=sum(x['passed'] for x in cases if x['name']==name),
            velocity_mm_s=float(np.mean([x['v_mean_mm_s'] for x in cases if x['name']==name])))
            for name in c.native.NAMES})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=c.ROOT/'runs/motion_similarity_ppo/MP02')
    parser.add_argument('--signal-only', action='store_true')
    args = parser.parse_args()
    plot_counterfactual(args.output) if args.signal_only else report(args.output)
