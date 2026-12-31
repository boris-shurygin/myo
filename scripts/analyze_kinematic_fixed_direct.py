"""Independent metrics, C50 rewards and native replay for KFD01."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from myo import vertical_kinematic_fixed_direct as c

RUN = c.ROOT/'runs/kinematic_fixed_direct/KFD01/sine1'


def read(path):
    return json.loads(Path(path).read_text())


def compact(panel):
    return {k:v for k,v in panel.items() if k != 'cases'}


def histories(row, clip):
    h = clip['pairs'][row['start_frame']-np.arange(16)].astype(np.float32).copy()
    result = []
    for i, sample in enumerate(row['burnin_samples']+row['samples']):
        h[1:] = h[:-1].copy()
        h[0] = sample[1:3]
        if i >= 5:
            result.append((h/[.05,.1]).astype(np.float32).ravel())
    return np.asarray(result)


def plots(panels, controls, cycle):
    fig,axes = plt.subplots(4,2,figsize=(15,12),constrained_layout=True)
    colors = ('tab:blue','tab:orange')
    for col,name in enumerate(('best','last')):
        velocity_axis = axes[2,col].twinx()
        velocity_axis.set_ylabel('v*, мм/с')
        for color,row in zip(colors,panels[name]['mean']['cases'],strict=True):
            a = np.asarray(row['samples']); prefix = np.asarray(row['burnin_samples'])
            t = a[:,0]-a[0,0]; tp = prefix[:,0]-a[0,0]
            aligned = np.asarray(row['aligned_reference'])
            label = f"Старт {row['start_frame']}"
            for ax,k in ((axes[0,col],1),(axes[1,col],2)):
                ax.plot(t,a[:,k]*1000,color=color,label=label)
                ax.plot(tp,prefix[:,k]*1000,color=color,alpha=.5)
                ax.plot(t,aligned[:,k-1]*1000,color=color,ls='--',alpha=.7)
            axes[2,col].plot(t,a[:,5]*1000,color=color,label=label+' q*')
            axes[2,col].plot(tp,prefix[:,5]*1000,color=color,alpha=.5)
            velocity_axis.plot(t,a[:,6]*1000,color=color,ls='--',label=label+' v*')
            velocity_axis.plot(tp,prefix[:,6]*1000,color=color,ls='--',alpha=.5)
            axes[3,col].plot(a[:,1]*1000,a[:,2]*1000,color=color,label=label)
        for j,(ylabel,title) in enumerate((('q, мм','Положение'),('v, мм/с','Скорость'),
                                           ('q*, мм','Команды нижней сети'))):
            ax = axes[j,col]
            ax.axvspan(-.1,0,color='.8',alpha=.4)
            ax.set(title=f'{name}: {title}',xlabel='Время после прогрева, с',ylabel=ylabel)
            ax.grid(alpha=.2); ax.legend(fontsize=8)
        handles,labels = axes[2,col].get_legend_handles_labels()
        other_handles,other_labels = velocity_axis.get_legend_handles_labels()
        axes[2,col].legend(handles+other_handles,labels+other_labels,fontsize=7)
        axes[3,col].plot(cycle[:,0]*1000,cycle[:,1]*1000,'k--',label='Эталон')
        axes[3,col].set(title=f'{name}: фазовый портрет',xlabel='q, мм',ylabel='v, мм/с')
        axes[3,col].grid(alpha=.2); axes[3,col].legend(fontsize=8)
    fig.suptitle(f"Один постоянный код; best: шаг {panels['best']['mean']['steps']}, last: шаг {panels['last']['mean']['steps']}\n"
                 'Пунктир — один глобальный сдвиг эталона для каждого исполнения')
    fig.savefig(RUN/'trajectories.png',dpi=150); plt.close(fig)
    fig,axes = plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    x = [r['steps'] for r in controls]
    axes[0,0].plot(x,[r['mean_profile_mse'] for r in controls],marker='.')
    control = [json.loads(v) for v in (c.ROOT/'runs/kinematic_ready_d/KRD01/sine1/evaluations.jsonl').read_text().splitlines()]
    axes[0,0].plot([v['steps'] for v in control],[v['mean_profile_mse'] for v in control],
                   ls='--',label='KRD01: D reward')
    axes[0,0].lines[0].set_label('KFD01: прямая C50 reward')
    axes[0,0].legend()
    axes[0,0].set(ylabel='M10, меньше лучше')
    axes[0,1].plot(x,[r['successes'] for r in controls],marker='.')
    axes[0,1].set(ylabel='Успешных стартов из 2',ylim=(-.1,2.1))
    for index,color in enumerate(colors):
        axes[1,0].plot(x,[r['cases'][index]['gain'] for r in controls],color=color,label=f'Старт {140+70*index}')
        axes[1,1].plot(x,[r['cases'][index]['period_ratio'] for r in controls],color=color,label=f'Старт {140+70*index}')
    axes[1,0].axhspan(.5,1.5,color='green',alpha=.1); axes[1,0].set(ylabel='Отношение амплитуд')
    axes[1,1].axhspan(.8,1.2,color='green',alpha=.1); axes[1,1].set(ylabel='Отношение периодов')
    for ax in axes.ravel():
        ax.set(xlabel='PPO scored transitions'); ax.grid(alpha=.2)
    axes[1,0].legend(); axes[1,1].legend()
    fig.savefig(RUN/'learning.png',dpi=150); plt.close(fig)


def independent_metrics(row, cycle):
    a = np.asarray(row['samples']); prefix = np.asarray(row['burnin_samples'])
    assert prefix.shape == (5, 13)
    np.testing.assert_allclose(a[0, 0]-prefix[-1, 0], .02, rtol=0, atol=1e-12)
    scores = []
    for shift in range(140):
        target = cycle[(np.arange(len(a))+shift) % 140]
        qr, vr = np.sqrt(np.mean((a[:, 1:3]-target)**2, axis=0))
        scores.append((.5*(qr/.005)**2+.5*(vr/.01)**2, qr, vr, shift))
    m, qr, vr, shift = min(scores)
    aligned = cycle[(np.arange(len(a))+shift) % 140]
    np.testing.assert_array_equal(aligned, row['aligned_reference'])
    assert shift == row['phase_shift_steps']
    gain = np.ptp(a[:, 1])/np.ptp(cycle[:, 0])
    correlation = np.corrcoef(a[:, 1], aligned[:, 0])[0, 1] if a[:, 1].std() > 1e-12 else 0.
    amplitude = float(np.ptp(cycle[:, 0]))/2
    center = (cycle[:, 0].max()+cycle[:, 0].min())/2
    phase = np.unwrap(np.arctan2((a[:, 1]-center)/amplitude,
                                a[:, 2]/(amplitude*2*np.pi/2.8)))
    slope = np.polyfit(np.arange(len(a))*.02, phase, 1)[0] if len(a)>1 else 0.
    ratio = 2*np.pi/(slope*2.8) if slope > 1e-9 else None
    if row['failed']:
        m += 100*(420-len(a))/420
    np.testing.assert_allclose([m, qr*1000, vr*1000, gain, correlation],
        [row['M'], row['q_rmse_mm'], row['v_rmse_mm_s'], row['gain'], row['correlation']], atol=1e-10, rtol=0)
    if ratio is None:
        assert row['period_ratio'] is None
    else:
        # Match the specified float64 amplitude; float32 rounding is magnified
        # by a near-zero phase slope for standing trajectories.
        np.testing.assert_allclose(ratio, row['period_ratio'], atol=1e-8, rtol=1e-12)
    passed = (not row['failed'] and qr <= .005 and vr <= .01 and .5 <= gain <= 1.5
              and correlation >= .5 and ratio is not None and .8 <= ratio <= 1.2)
    assert bool(passed) == row['passed']
    clock_target = cycle[(row['start_frame']+5+np.arange(1,len(a)+1)-140)%140]
    np.testing.assert_array_equal(a[:,3:5],clock_target)
    cost = .5*((a[:,1]-clock_target[:,0])/.005)**2+.5*((a[:,2]-clock_target[:,1])/.05)**2
    motor = 1-np.minimum(cost,25)
    if row['failed']: motor[-1] -= 10
    np.testing.assert_allclose(motor,a[:,12],rtol=0,atol=2e-12)
    assert not np.any(prefix[:, 11:13])


def main():
    torch.set_num_threads(1); torch.set_flush_denormal(True)
    lower,identity = c.load_lower(); dataset = c.ServoDataset()
    raw,cycle = c.reference_data(dataset)
    summary = read(RUN/'summary.json')
    panels = {k:read(RUN/f'{k}_evaluation.json') for k in ('best','last')}
    controls = [json.loads(s) for s in (RUN/'evaluations.jsonl').read_text().splitlines()]
    external_path = c.ROOT/'runs/kinematic_fixed_cycle/KR01/test_data.npz'
    external = np.load(external_path)
    D_external = {}
    metrics = replays = rewards = 0
    for panel in controls:
        for row in panel['cases']:
            independent_metrics(row,cycle); metrics += 1
    for name in ('best','last'):
        model,env,_ = c.load(RUN/f'{name}.zip',lower,identity)
        assert c.parameter_hash(model.policy.mlp_extractor.encoder) == model.frozen_encoder_sha
        assert all(not p.requires_grad for p in model.policy.mlp_extractor.encoder.parameters())
        D_external[name] = {}
        for key in external.files:
            if key.startswith('noisy_'):
                continue
            d = model.scores(external[key])
            positive = key in ('real_dev','oracle')
            D_external[name][key] = dict(count=len(d), mean_D=float(d.mean()),
                reward=float(np.maximum(0,1-.25*(d-1)**2).mean()),
                correct_sign=float(((d>0) if positive else (d<0)).mean()))
        for kind,panel in panels[name].items():
            for row in panel['cases']:
                independent_metrics(row,cycle); metrics += 1
                h = histories(row,env.clip)
                values = np.maximum(0,1-.25*(model.scores(h)-1)**2)
                np.testing.assert_allclose(values,np.asarray(row['samples'])[:,11],rtol=0,atol=2e-12)
                rewards += len(values)
        for kind,starts in (('mean',(140,210)),('extra_start_mean',(175,245))):
            replay = c.evaluate(model,dataset,lower,identity,starts=starts)
            for a,b in zip(replay['cases'],panels[name][kind]['cases'],strict=True):
                np.testing.assert_array_equal(a['samples'],b['samples'])
                np.testing.assert_array_equal(a['burnin_samples'],b['burnin_samples'])
                replays += 1
        assert c.parameter_hash(lower.policy) == identity['policy_sha256']
        env.close()
    covered = 0
    training_rows = []
    for path in RUN.glob('rollout_*.npz'):
        with np.load(path) as a:
            obs = a['observations'].reshape(-1,60)
            np.testing.assert_array_equal(obs[:,18:],np.broadcast_to(raw,(len(obs),42)))
            assert a['rows'][:,13].min() >= 6 and a['rows'][:,13].max() <= 125
            rr = a['rows']
            target = cycle[(rr[:,12].astype(int)+rr[:,13].astype(int)-140)%140]
            np.testing.assert_array_equal(rr[:,2:4],target)
            cost = .5*((rr[:,0]-target[:,0])/.005)**2+.5*((rr[:,1]-target[:,1])/.05)**2
            np.testing.assert_allclose(rr[:,6],1-np.minimum(cost,25)-10*rr[:,7],rtol=0,atol=2e-12)
            covered += len(obs)
            training_rows.append(a['rows'].copy())
    if summary['study']['stop_reason'] in ('success','motor_plateau','motor_budget'):
        assert covered == summary['steps']
    contract = read(RUN/'protocol.json')['contract']
    for name,digest in contract['sources'].items():
        assert c.sha256(c.ROOT/name) == c.sha256(RUN/'sources'/name) == digest
    plots(panels,controls,cycle)
    rows = np.concatenate(training_rows) if training_rows else np.empty((0,15))
    reward_profile = {}
    for label,mask in (('all',np.ones(len(rows),bool)),
                       ('first_300ms',rows[:,13] <= 20),
                       ('last_second',rows[:,13] >= 76)):
        value = rows[mask,6]+10*rows[mask,7]
        cost = .5*((rows[mask,0]-rows[mask,2])/.005)**2+.5*((rows[mask,1]-rows[mask,3])/.05)**2
        reward_profile[label] = dict(count=len(value), mean_motor_reward=float(value.mean()),
            mean_C50=float(cost.mean()), clipped_cost_fraction=float((cost>=25).mean()))
    updates = [json.loads(s) for s in (RUN/'updates.jsonl').read_text().splitlines()]
    optimization = dict(rollouts=len(updates),
        accepted=sum(x['accepted_steps'] for x in updates),
        partial_KL_stops=sum(bool(x['rejected_kl']) and x['accepted_steps']>0 for x in updates),
        whole_rollout_rejections=sum(x['accepted_steps']==0 for x in updates),
        raw_V_above100=sum(x['raw_V_above100'] for x in updates),
        D_ready_after_each_rollout=all(x['discriminator']['ready'] for x in updates))
    control = [json.loads(v) for v in (c.ROOT/'runs/kinematic_ready_d/KRD01/sine1/evaluations.jsonl').read_text().splitlines()]
    control_by_step = {v['steps']:v for v in control}
    common = [dict(steps=v['steps'], direct_M10=v['mean_profile_mse'],
                   D_M10=control_by_step[v['steps']]['mean_profile_mse'],
                   direct_successes=v['successes'],D_successes=control_by_step[v['steps']]['successes'])
              for v in controls if v['steps'] in control_by_step]
    result = dict(summary=summary,panels={k:{s:compact(p) for s,p in v.items()} for k,v in panels.items()},
        independent_metric_cases=metrics,exact_native_replays=replays,independent_rewards=rewards,
        constant_M_rollout_rows=covered,encoder_and_lower_unchanged=True,source_hashes_exact=True,
        training_motor_reward_profile=reward_profile,optimization=optimization,common_budget_comparison=common,
        D_external=D_external,D_external_data_SHA=c.sha256(external_path),
        direct_time_aligned_C50={name:{kind:float(np.mean([
            np.mean(.5*((np.array(row['samples'])[:,1]-np.array(row['samples'])[:,3])/.005)**2
                       +.5*((np.array(row['samples'])[:,2]-np.array(row['samples'])[:,4])/.05)**2)
            for row in panel['cases']])) for kind,panel in data.items()}
            for name,data in panels.items()})
    (RUN/'analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    integrity = {str(p.relative_to(RUN)):c.sha256(p) for p in RUN.rglob('*') if p.is_file() and p.name!='integrity.json'}
    (RUN/'integrity.json').write_text(json.dumps(dict(files=integrity,analysis_source_sha=c.sha256(Path(__file__))),indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__ == '__main__':
    main()
