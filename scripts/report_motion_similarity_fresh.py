"""Read-only summaries and physical plots for fresh family-S PPO."""
from __future__ import annotations

import json
import hashlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from myo import motion_similarity_fresh as c
from myo.motion_similarity import write


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def panel_summary(panel):
    return dict(steps=panel['steps'], passes=panel['successes'], total=panel['total'],
        failures=panel['failures'], M=panel['mean_profile_mse'], families=panel['families'])


def main():
    out = c.OUT
    history = rows(out/'evaluations.jsonl')
    updates = rows(out/'updates.jsonl')
    final = json.loads((out/'final.json').read_text())
    historical = json.loads((c.ROOT/'runs/motion_similarity_ppo/MP02/ls/final.json').read_text())
    old_fresh = c.ROOT/'runs/five_skills/K5S01/main'
    historical_manifest = {}
    for label, path in (('fresh_LS',old_fresh),
        ('warm_LS',c.ROOT/'runs/motion_similarity_ppo/MP02/ls'),
        ('warm_S',c.ROOT/'runs/motion_similarity_ppo/MP02/family')):
        for name in ('evaluations.jsonl','final.json'):
            source = path/name
            dest = out/'historical'/label/name
            dest.parent.mkdir(parents=True,exist_ok=True); dest.write_bytes(source.read_bytes())
            historical_manifest[str(source.relative_to(c.ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
    write(out/'historical/manifest.json', historical_manifest)
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for path, label, color in ((out, 'Fresh family S', '#b55c16'),
        (c.ROOT/'runs/motion_similarity_ppo/MP02/family', 'Warm family S (historical)', '#dfb581'),
        (c.ROOT/'runs/motion_similarity_ppo/MP02/ls', 'Warm LS (historical)', '#777777'),
        (old_fresh, 'Fresh adaptive LS (historical)', '#2878b5')):
        panels = rows(path/'evaluations.jsonl')
        x = [p['steps']/1000 for p in panels]
        axes[0,0].plot(x, [p['mean_profile_mse'] for p in panels], label=label, color=color)
        axes[0,1].plot(x, [p['successes'] for p in panels], color=color)
        axes[1,0].plot(x, [np.mean([r['v_rmse_mm_s'] for r in p['cases']
                         if r['name']=='fast_up']) for p in panels], color=color)
        axes[1,1].plot(x, [np.mean([abs(r['drift_mm']) for r in p['cases']
                         if r['name']=='hold']) for p in panels], color=color)
    for ax, title, ylabel in zip(axes.flat,
        ('Physical error', 'Passed rest cases', 'Fast up: velocity RMSE', 'Hold: absolute drift'),
        ('M', 'Cases / 25', 'mm/s', 'mm'), strict=True):
        ax.set(title=title, xlabel='New middle decisions (thousands)', ylabel=ylabel)
        ax.grid(alpha=.25)
    axes[0,0].set_yscale('log'); axes[0,0].legend(fontsize=8); axes[0,1].set_ylim(0,26)
    figure.suptitle('Historical comparisons: initialization and schedule differ')
    for ext in ('png','svg'):figure.savefig(out/f'learning.{ext}', dpi=160)
    plt.close(figure)

    raw = []
    for update in updates:
        path = out/f"rollout_{update['steps']:07d}.npz"
        with np.load(path) as buffer:
            raw.append(dict(steps=update['steps'], value_max=float(buffer['values'].max()),
                target_max=float(buffer['returns'].max()),
                physical_failures=int(buffer['rows'][:,5].sum()),
                sampled_velocity_min_mm_s=float(buffer['rows'][:,1].min()*1000),
                sampled_velocity_max_mm_s=float(buffer['rows'][:,1].max()*1000)))
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    x = np.array([u['steps'] for u in updates])/1000
    axes[0,0].plot(x, [u['physical_style_mean'] for u in updates])
    axes[0,0].set(title='Training physical S', ylabel='S (not probability)')
    axes[0,1].plot(x, [u['critic_explained_variance'] for u in updates])
    axes[0,1].set(title='Critic fit to bootstrap targets', ylabel='Explained variance')
    axes[1,0].plot(x, [u['action_std'][0]*20 for u in updates], label='q* std, mm')
    axes[1,0].plot(x, [u['action_std'][1]*37 for u in updates], label='v* std, mm/s')
    axes[1,0].set(title='Mean conditional output std (different units)', ylabel='Std'); axes[1,0].legend()
    axes[1,1].plot(x, [u['value_max'] for u in raw], label='Raw V max')
    axes[1,1].plot(x, [u['target_max'] for u in raw], label='Bootstrap target max', alpha=.7)
    axes[1,1].axhline(100,color='black',linestyle='--',label='True return upper bound')
    axes[1,1].set(title='Raw critic/target range', ylabel='Discounted return'); axes[1,1].legend()
    for ax in axes.flat:
        ax.set_xlabel('New middle decisions (thousands)'); ax.grid(alpha=.25)
    for ext in ('png','svg'):figure.savefig(out/f'training_diagnostics.{ext}', dpi=160)
    plt.close(figure)
    write(out/'rollout_diagnostics.json', raw)

    contexts = (('train',0),('dev',0),('train',1),('dev',1),('train',2))
    for variable, column, ylabel in (('velocities',2,'v, mm/s'),('positions',1,'q - start, mm'),
                                    ('targets',3,'q* - q, mm'),('activations',7,'Activation')):
        figure, axes = plt.subplots(5, 5, figsize=(18, 12), sharex=True, constrained_layout=True)
        for skill in range(5):
            for col, (split, context) in enumerate(contexts):
                ax = axes[skill,col]
                for tag, style in (('best','-'),('last',':')):
                    case = next(r for r in final[tag][split]['cases']
                                if r['skill']==skill and r['context']==context)
                    a = np.array(case['burnin']+case['samples'])
                    t = np.arange(1,len(a)+1)*.02
                    value = a[:,column]
                    if variable == 'positions':value = value-case['q0_mm']/1000
                    if variable == 'targets':value = value-a[:,1]
                    scale = 1 if variable=='activations' else 1000
                    ax.plot(t, value*scale, linestyle=style, color='#b55c16', label=tag)
                    if variable == 'activations':
                        ax.plot(t, a[:,8], linestyle=style, color='#2878b5', label=tag+' lower muscle')
                if variable == 'velocities':
                    reference = [c.native.profile(case['q0_mm']/1000,skill,x)[1]*1000 for x in t]
                    ax.plot(t, reference, color='black', linestyle='--', linewidth=1)
                if variable == 'positions':
                    reference = [(c.native.profile(case['q0_mm']/1000,skill,x)[0]*1000-case['q0_mm']) for x in t]
                    ax.plot(t, reference, color='black', linestyle='--', linewidth=1)
                ax.set_title(f"{c.native.NAMES[skill]} @ {case['q0_mm']:.2f} mm", fontsize=9)
                ax.axvspan(0,.1,color='gray',alpha=.15); ax.axvline(.3,color='gray',linestyle=':',linewidth=.8)
                ax.grid(alpha=.2)
                if col==0:ax.set_ylabel(ylabel)
                if skill==4:ax.set_xlabel('Episode time, s')
        axes[0,0].legend(fontsize=7)
        for ext in ('png','svg'):figure.savefig(out/f'{variable}.{ext}', dpi=145)
        plt.close(figure)

    for tag in ('best','last'):
        panels = final[tag]
        cases = panels['train']['cases']+panels['dev']['cases']
        result = dict(steps=panels['steps'], k=panels['k'],
            M=float(np.mean([r['M'] for r in cases])),
            passes=sum(r['passed'] for r in cases), failures=sum(r['failed'] for r in cases),
            test=panel_summary(panels['test']), sampled_test=panel_summary(panels['sampled_test']),
            families={name:dict(passes=sum(r['passed'] for r in cases if r['name']==name),
                M=float(np.mean([r['M'] for r in cases if r['name']==name])),
                v_mean_mm_s=float(np.mean([r['v_mean_mm_s'] for r in cases if r['name']==name])),
                v_rmse_mm_s=float(np.mean([r['v_rmse_mm_s'] for r in cases if r['name']==name])),
                hold_drift_mm=[r['drift_mm'] for r in cases if r['name']=='hold'] if name=='hold' else [])
                for name in c.native.NAMES})
        write(out/f'{tag}_analysis.json', result)
    write(out/'analysis.json', dict(initial=panel_summary(history[0]),
        best=json.loads((out/'best_analysis.json').read_text()),
        last=json.loads((out/'last_analysis.json').read_text()),
        stop=final['last']['study']['stop_reason'], elapsed_s=final['last']['study']['elapsed_s'],
        accepted=final['last']['study']['accepted_PPO'], rejected=final['last']['study']['rejected_PPO'],
        backoffs=[e for e in final['last']['study']['events'] if e['kind']=='KL_backoff'],
        zero_update_rollouts=sum(u['accepted_steps']==0 for u in updates),
        final_lr=updates[-1]['lr'], final_k=updates[-1]['k'],
        first_value_above_bound=next((r['steps'] for r in raw if r['value_max']>100.001),None),
        first_target_above_bound=next((r['steps'] for r in raw if r['target_max']>100.001),None),
        max_raw_value=max(r['value_max'] for r in raw), max_target=max(r['target_max'] for r in raw),
        physical_failures=sum(r['physical_failures'] for r in raw),
        clipped_commands=sum(r['clipped'] for r in updates),
        historical_fresh_LS_best={split:panel_summary(json.loads((old_fresh/'final.json').read_text())['best'][split])
                                 for split in ('train','dev','test')},
        warm_LS_best={split:panel_summary(historical['best'][split]) for split in ('train','dev','test')},
        comparison='historical, not matched; actor/E initialization and schedule differ'))
    print(json.dumps(json.loads((out/'analysis.json').read_text()), indent=2))


if __name__ == '__main__':main()
