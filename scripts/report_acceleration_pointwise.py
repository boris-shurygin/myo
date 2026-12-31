"""Read-only common scoring and plots for ADS01 versus ADS03."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from myo import vertical_acceleration_pointwise as e
from myo.train_vertical_ppo import write_json


def metrics(panel):
    return dict(m=panel['mean_profile_mse'],successes=panel['successes'],total=panel['total'],
        failures=panel['failures'],mean_absolute_rmse_m_s2=float(np.mean([c['rmse_m_s2'] for c in panel['cases']])),
        legacy_macro_mse=float(np.mean([c['legacy_profile_mse'] for c in panel['cases']])))


def audit(root):
    import torch
    torch.set_num_threads(1)
    checks = []
    for label,filename in (('selected','best.zip'),('last','last.zip')):
        model,_,meta = e.load(root/filename)
        for split in ('validation','train','test'):
            recorded = json.loads((root/f'{label}_{split}.json').read_text())
            actual = e.evaluate(model,'bank',split)
            assert actual==recorded
            for case in actual['cases']:
                samples = np.asarray(case['samples'])
                scored = samples[:,0]>=.1-1e-9
                squared = ((samples[scored,1]-samples[scored,2])/
                           np.maximum(abs(samples[scored,2]),.03))**2
                assert np.isclose(case['mse'],squared.mean(),rtol=0,atol=1e-12)
                if not case['failed']:
                    previous_velocity = np.r_[case['context'][1],samples[:-1,4]]
                    np.testing.assert_allclose((samples[:,4]-previous_velocity)/.02,samples[:,1],rtol=1e-8,atol=1e-10)
                checks.append(dict(checkpoint=label,split=split,skill=case['skill'],context=case['context'],
                    exact_replay=True,checkpoint_sha256=meta['checkpoint_sha256']))
        model.get_env().close()
    write_json(root/'independent_audit.json',checks)
    return len(checks)


def audit_next_update(root):
    import copy
    import torch
    from scripts.train_direct_acceleration_style import Capture
    from myo.vertical_motion_ppo import parameter_hash
    torch.set_num_threads(1)
    path = root/'last.zip'
    first,env,_ = e.load(path,resume=True)
    frozen = parameter_hash(first.policy.mlp_extractor.predictor)
    first.learn(1024,reset_num_timesteps=False,callback=Capture())
    expected = parameter_hash(first.policy)
    physical = env.physical.state().copy()
    sampler = copy.deepcopy((env.remaining,env.np_random.bit_generator.state))
    optimizer = copy.deepcopy(first.policy.optimizer.state_dict())
    buffer = {name:getattr(first.rollout_buffer,name).copy() for name in (
        'observations','actions','rewards','returns','advantages','log_probs','values')}
    actual_audit = first.last_audit
    first.get_env().close()
    second,other,_ = e.load(path,resume=True)
    second.learn(1024,reset_num_timesteps=False,callback=Capture())
    assert parameter_hash(second.policy)==expected
    assert parameter_hash(second.policy.mlp_extractor.predictor)==frozen
    np.testing.assert_array_equal(other.physical.state(),physical)
    assert (other.remaining,other.np_random.bit_generator.state)==sampler
    assert second.last_audit==actual_audit
    for name,value in buffer.items():
        np.testing.assert_array_equal(getattr(second.rollout_buffer,name),value)
    actual = second.policy.optimizer.state_dict()
    assert actual['param_groups']==optimizer['param_groups']
    for key,state in optimizer['state'].items():
        for name,value in state.items():
            torch.testing.assert_close(actual['state'][key][name],value,rtol=0,atol=0)
    second.get_env().close()
    result = dict(rollout_steps=1024,independent_copies=2,temporary_motor_transitions=2048,
        original_checkpoint_unchanged=True,exact_next_update=True,policy_sha256=expected,
        frozen_predictor_sha256=frozen,audit=actual_audit)
    write_json(root/'next_update_audit.json',result)
    return result


def report(historical, current, output):
    output.mkdir(parents=True,exist_ok=True)
    curves = {}
    for name,root in (('ADS01',historical),('ADS03',current)):
        if root is None:
            continue
        points = []
        for path in sorted(root.glob('evaluation_*.json')):
            panel = json.loads(path.read_text())
            if name=='ADS01':
                panel = e.rescore(panel)
            points.append(dict(steps=int(path.stem.split('_')[-1]),**metrics(panel)))
        curves[name] = points
    write_json(output/'curves.json',curves)
    rows,summary,profile_panels = [],{},{}
    for name,root in (('ADS01',historical),('ADS03',current)):
        if root is None:
            continue
        summary[name] = {}
        for label in ('selected','last'):
            for split in ('validation','train','test','sampled'):
                path = root/f'{label}_{split}.json'
                if not path.exists():
                    continue
                panel = json.loads(path.read_text())
                if name=='ADS01':
                    panel = e.rescore(panel)
                write_json(output/f'{name}_{label}_{split}.json',panel)
                summary[name][f'{label}_{split}'] = metrics(panel)
                if label=='selected' and split=='validation':
                    profile_panels[name] = panel
                for case in panel['cases']:
                    rows.append(dict(run=name,checkpoint=label,split=split,skill=case['skill'],
                        context=str(case['context']),nrmse=case['nrmse'],
                        rmse_m_s2=case['rmse_m_s2'],legacy_nrmse=case['legacy_profile_nrmse'],
                        gain=case['gain'],passed=case['passed'],failed=case['failed'],
                        zero_acceleration_nrmse=case['zero_acceleration_nrmse']))
    write_json(output/'summary.json',summary)
    if rows:
        with (output/'cases.csv').open('w') as file:
            writer = csv.DictWriter(file,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    common = set(p['steps'] for p in curves.get('ADS01',[])) & set(p['steps'] for p in curves.get('ADS03',[]))
    paired = [dict(steps=step,**{name:next(p for p in curves[name] if p['steps']==step)
                               for name in ('ADS01','ADS03')}) for step in sorted(common)]
    write_json(output/'common_budgets.json',paired)
    grouped = []
    for name,panel in profile_panels.items():
        for skill in dict.fromkeys(c['skill'] for c in panel['cases']):
            cases = [c for c in panel['cases'] if c['skill']==skill]
            grouped.append(dict(run=name,skill=skill,successes=sum(c['passed'] for c in cases),
                total=len(cases),nrmse=float(np.sqrt(np.mean([c['mse'] for c in cases]))),
                mean_absolute_rmse_m_s2=float(np.mean([c['rmse_m_s2'] for c in cases])),
                gain_at_zero=next(c['gain'] for c in cases if c['context']==[0.,0.,1.]),
                zero_acceleration_nrmse=float(np.mean([c['zero_acceleration_nrmse'] for c in cases]))))
    write_json(output/'profile_summary.json',grouped)
    plot(curves,output)
    plot_profiles(profile_panels,output)
    print(json.dumps(summary,indent=2))


def plot(curves, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure,axes = plt.subplots(1,3,figsize=(14,4))
    for name,points in curves.items():
        steps = [(p['steps']-622592)/1000 for p in points]
        for axis,key in zip(axes,('m','successes','mean_absolute_rmse_m_s2')):
            axis.plot(steps,[p[key] for p in points],label=name)
            axis.set_xlabel('New motor transitions, thousands')
            axis.grid(alpha=.25)
    for axis,title in zip(axes,('Pointwise macro M (lower is better)','Passed validation cases / 27','Mean absolute acceleration RMSE, m/s²')):
        axis.set_title(title)
        axis.legend()
    axes[1].set_ylim(0,27)
    axes[1].set_yticks([0,9,18,27])
    figure.tight_layout()
    figure.savefig(output/'training.png',dpi=150)
    figure.savefig(output/'training.svg')
    plt.close(figure)


def plot_profiles(panels, output):
    import matplotlib.pyplot as plt
    if not panels:
        return
    names = list(dict.fromkeys(c['skill'] for panel in panels.values() for c in panel['cases']))
    figure,axes = plt.subplots(3,3,figsize=(14,10),squeeze=False)
    for axis,skill in zip(axes.flat,names):
        for index,(name,panel) in enumerate(panels.items()):
            case = next(c for c in panel['cases'] if c['skill']==skill and c['context']==[0.,0.,1.])
            samples = np.asarray(case['samples'])
            samples = samples[samples[:,0]>=.1-1e-9]
            if index==0:
                axis.plot(samples[:,0]-.1,samples[:,2],color='black',linestyle='--',label='Reference')
            axis.plot(samples[:,0]-.1,samples[:,1],label=f"{name}, E={case['nrmse']:.2f}")
        axis.set_title(skill)
        axis.set_xlabel('Profile time, s')
        axis.set_ylabel('Acceleration, m/s²')
        axis.grid(alpha=.25)
        axis.legend(fontsize=8)
    figure.suptitle('Selected policies, q=v=0, tempo=1; common pointwise metric')
    figure.tight_layout()
    figure.savefig(output/'profiles.png',dpi=150)
    figure.savefig(output/'profiles.svg')
    plt.close(figure)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--historical',type=Path,default=Path('runs/direct_acceleration_style/ADS01-L1'))
    parser.add_argument('--run',type=Path)
    parser.add_argument('--output',type=Path,default=Path('runs/acceleration_pointwise/comparison'))
    parser.add_argument('--audit',action='store_true')
    args = parser.parse_args()
    if args.audit:
        if args.run is None:
            parser.error('--audit requires --run')
        print('exact physical replays',audit(args.run))
        print('exact next PPO update',audit_next_update(args.run)['exact_next_update'])
    report(args.historical,args.run,args.output)
