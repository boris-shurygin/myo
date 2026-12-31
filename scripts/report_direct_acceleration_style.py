"""Read-only plots and independent checks of the direct acceleration study."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def audit(root):
    import torch
    from myo import vertical_direct_acceleration as e
    metadata = json.loads((root/'best.zip.metadata.json').read_text())
    if metadata['contract']['schema'].endswith('narrow.v1'):
        from myo import vertical_direct_acceleration_narrow as e
    from myo.direct_acceleration_manifest import load_checked
    torch.set_num_threads(1)
    checks = []
    summary = json.loads((root/'summary.json').read_text())
    for label,filename in (('selected','best.zip'),('last','last.zip')):
        model,_,meta = load_checked(root/filename)
        panel = e.evaluate(model,summary['dataset'])
        recorded = json.loads((root/f'{label}_validation.json').read_text())
        assert panel==recorded
        for case in panel['cases']:
            a = np.asarray(case['samples'])
            previous_v = np.r_[case['context'][1],a[:-1,4]]
            dt = np.diff(np.r_[a[:,0],a[-1,0]+e.DT])
            # Physical failure can end a shortened interval; do not infer its dt.
            if not case['failed']:
                np.testing.assert_allclose((a[:,4]-previous_v)/dt,a[:,1],rtol=1e-8,atol=1e-10)
            skill_id = next(i for i,s in enumerate(e.skills(summary['dataset'])) if s.name==case['skill'])
            labels = e.target(summary['dataset'],skill_id,a[:,0],case['context'][2])
            if not case['failed']:
                np.testing.assert_allclose(labels,a[:,2],rtol=1e-10,atol=1e-10)
            checks.append(dict(checkpoint=label,skill=case['skill'],context=case['context'],
                exact_mean_replay=True,labels_checked=not case['failed'],
                checkpoint_sha256=meta['checkpoint_sha256']))
        if summary['dataset']=='bank':
            retained = e.evaluate(model,'native')
            (root/f'{label}_native_retention.json').write_text(json.dumps(retained,indent=2)+'\n')
        model.get_env().close()
    (root/'audit.json').write_text(json.dumps(checks,indent=2)+'\n')
    rows = []
    for label in ('selected','last'):
        for split in ('train','validation','test'):
            panel = json.loads((root/f'{label}_{split}.json').read_text())
            for case in panel['cases']:
                rows.append(dict(checkpoint=label,split=split,skill=case['skill'],context=str(case['context']),
                    passed=case['passed'],failed=case['failed'],rmse_m_s2=case['rmse_m_s2'],
                    nrmse=case['nrmse'],active_nrmse=case['active_nrmse'],gain=case['gain']))
    with (root/'comparison.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    if summary['dataset']=='bank':
        decomposition = []
        for label in ('selected','last'):
            panel = json.loads((root/f'{label}_validation.json').read_text())
            for case in panel['cases']:
                a = np.asarray(case['samples']);error = (a[:,1]-a[:,2])**2
                scored = a[:,0]>=.1-1e-9
                startup = scored & (a[:,0]<.2-1e-9);later = scored & ~startup
                scale = case['rmse_m_s2']/case['nrmse'] if case['nrmse'] else .1
                decomposition.append(dict(checkpoint=label,skill=case['skill'],context=case['context'],
                    startup_steps=int(startup.sum()),later_steps=int(later.sum()),
                    startup_sse_fraction=float(error[startup].sum()/max(error[scored].sum(),1e-30)),
                    later_nrmse=float(np.sqrt(error[later].mean())/scale) if later.any() else None))
        (root/'startup_error_decomposition.json').write_text(json.dumps(decomposition,indent=2)+'\n')
    print(json.dumps(dict(exact_replays=len(checks),rows=len(rows),stage=summary['dataset'],
        stop=summary['stop_reason'],steps=summary['trained_steps'],best=summary['best_steps'])))


def plot(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summary = json.loads((root/'summary.json').read_text())
    initial = json.loads((root/'initial_evaluation.json').read_text())
    history = summary['history']
    fig,axes = plt.subplots(2,2,figsize=(12,7),layout='constrained')
    steps = [summary['dataset_start_steps']]+[r['steps'] for r in history]
    metric = [initial['mean_profile_mse']]+[r['m'] for r in history]
    axes[0,0].plot(steps,metric,marker='.',label='Validation M')
    axes[0,0].axhline(.09,color='gray',linestyle='--',label='NRMSE .3 squared')
    axes[0,0].set_yscale('log');axes[0,0].set(xlabel='Cumulative PPO transitions',ylabel='Normalized acceleration MSE')
    axes[0,0].legend()
    for label in ('selected','last'):
        panel = json.loads((root/f'{label}_validation.json').read_text())
        a = np.asarray(panel['cases'][0]['samples'])
        axes[0,1].plot(a[:,0]*1000,a[:,1],label=label)
        axes[1,0].plot(a[:,0]*1000,a[:,3]*1000,label=label)
        axes[1,1].plot(a[:,0]*1000,a[:,4]*1000,label=label)
    axes[0,1].plot(a[:,0]*1000,a[:,2],color='black',linestyle='--',label='Reference a')
    axes[0,1].set(xlabel='Interval start (ms)',ylabel='Mean acceleration (m/s²)')
    axes[1,0].set(xlabel='Interval start (ms)',ylabel='Position at interval end (mm)')
    axes[1,1].set(xlabel='Interval start (ms)',ylabel='Velocity at interval end (mm/s)')
    for ax in axes.flat:
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle(f"ADS01 {summary['dataset']}: {summary['stop_reason']}; first validation case")
    fig.savefig(root/'training.png',dpi=160);fig.savefig(root/'training.svg');plt.close(fig)
    if summary['dataset']=='bank':
        panels = {label:json.loads((root/f'{label}_validation.json').read_text())
                  for label in ('selected','last')}
        # Show every requested waveform from one shared context. A macro error
        # alone can conceal a missing direction or a weak-amplitude skill.
        cases = [c for c in panels['selected']['cases'] if c['context']==[0.,0.,1.]]
        fig,axes = plt.subplots(3,3,figsize=(13,9),layout='constrained')
        for ax,case in zip(axes.flat,cases):
            a = np.asarray(case['samples'])
            ax.plot(a[:,0]*1000,a[:,2],'k--',label='Reference')
            for label,panel in panels.items():
                row = next(c for c in panel['cases'] if c['skill']==case['skill'] and c['context']==case['context'])
                a = np.asarray(row['samples'])
                ax.plot(a[:,0]*1000,a[:,1],label=f"{label}, NRMSE={row['nrmse']:.2f}")
            ax.axvspan(0,100,color='gray',alpha=.1)
            ax.set(title=case['skill'].removeprefix('train_'),xlabel='Interval start (ms)',ylabel='a (m/s²)')
            ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle('All nine profiles: q=v=0, tempo=1; shaded preparation is unscored')
        fig.savefig(root/'profiles.png',dpi=160);fig.savefig(root/'profiles.svg');plt.close(fig)


def check_next_update(root):
    import copy
    import hashlib
    import torch
    from myo.direct_acceleration_manifest import load_checked
    from myo.vertical_motion_ppo import parameter_hash
    from scripts.train_direct_acceleration_style import Capture
    torch.set_num_threads(1)
    path = root/'last.zip'
    original = hashlib.sha256(path.read_bytes()).hexdigest()
    first,env,_ = load_checked(path,resume=True)
    steps = first.n_steps
    first.learn(steps,reset_num_timesteps=False,callback=Capture())
    expected = parameter_hash(first.policy)
    optimizer = copy.deepcopy(first.policy.optimizer.state_dict())
    buffer = {name:getattr(first.rollout_buffer,name).copy() for name in (
        'observations','actions','rewards','advantages','returns')}
    physical = env.physical.state().copy()
    sampler = copy.deepcopy((env.remaining,env.np_random.bit_generator.state))
    first.get_env().close()
    second,other,_ = load_checked(path,resume=True)
    second.learn(steps,reset_num_timesteps=False,callback=Capture())
    assert parameter_hash(second.policy)==expected
    for name,value in buffer.items():
        np.testing.assert_array_equal(getattr(second.rollout_buffer,name),value)
    actual_optimizer = second.policy.optimizer.state_dict()
    assert optimizer['param_groups']==actual_optimizer['param_groups']
    for key,state in optimizer['state'].items():
        for name,value in state.items():
            assert torch.equal(value,actual_optimizer['state'][key][name])
    np.testing.assert_array_equal(other.physical.state(),physical)
    assert (other.remaining,other.np_random.bit_generator.state)==sampler
    second.get_env().close()
    assert hashlib.sha256(path.read_bytes()).hexdigest()==original
    result = dict(checkpoint=str(path),checkpoint_sha256=original,steps_per_copy=steps,
        unchanged_original=True,exact_policy_sha256=expected,exact_buffers=list(buffer),
        exact_optimizer=True,exact_physical_state=True,exact_sampler=True)
    (root/'next_update_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--plot-only',action='store_true')
    parser.add_argument('--check-next-update',action='store_true')
    args = parser.parse_args()
    if args.check_next_update:
        check_next_update(args.root)
    else:
        plot(args.root) if args.plot_only else audit(args.root)
