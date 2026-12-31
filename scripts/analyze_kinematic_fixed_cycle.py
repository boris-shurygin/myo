"""Independent fixed-cycle metric checks, native replay and scientific plots."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from myo import vertical_kinematic_fixed_cycle as c

BASE = c.ROOT/'runs/kinematic_fixed_cycle/KF01'
RUN = BASE/'sine1'


def read(path):
    return json.loads(Path(path).read_text())


def compact(panel):
    return {k:v for k,v in panel.items() if k != 'cases'}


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
    amplitude = np.ptp(cycle[:, 0])/2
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
        # Native reference constants are float32. Near standing, a tiny phase
        # slope magnifies their rounding in this independent computation.
        np.testing.assert_allclose(ratio, row['period_ratio'], atol=1e-8, rtol=5e-7)
    passed = (not row['failed'] and qr <= .005 and vr <= .01 and .5 <= gain <= 1.5
              and correlation >= .5 and ratio is not None and .8 <= ratio <= 1.2)
    assert bool(passed) == row['passed']
    reward = a[:, 11].copy()
    if row['failed']: reward[-1] -= 10
    np.testing.assert_allclose(reward, a[:, 12], rtol=0, atol=1e-12)
    assert not np.any(prefix[:, 11:13])


def main():
    torch.set_num_threads(1); torch.set_flush_denormal(True)
    lower, identity = c.load_lower(); dataset = c.ServoDataset()
    raw, cycle = c.reference_data(dataset)
    panels = {name:read(RUN/f'{name}_evaluation.json') for name in ('best', 'last')}
    controls = [json.loads(line) for line in (RUN/'evaluations.jsonl').read_text().splitlines()]
    checks = replays = 0
    for result in panels.values():
        for panel in result.values():
            for row in panel['cases']:
                independent_metrics(row, cycle); checks += 1
    for name in ('best', 'last'):
        model, env, _ = c.load(RUN/f'{name}.zip', lower, identity)
        panel = c.evaluate(model, dataset, lower, identity)
        for a,b in zip(panel['cases'], panels[name]['mean']['cases'], strict=True):
            np.testing.assert_array_equal(a['samples'], b['samples'])
            np.testing.assert_array_equal(a['burnin_samples'], b['burnin_samples'])
            replays += 1
        obs = torch.tensor(np.c_[np.zeros((4, 18), np.float32), np.tile(raw, (4, 1))])
        obs[:, :18] = torch.randn((4,18))
        with torch.no_grad(): z = model.policy.mlp_extractor.encode(obs)
        np.testing.assert_array_equal(z.numpy(), np.broadcast_to(z[0].numpy(), z.shape))
        env.close()
    selected, probe, _ = c.load(RUN/'last.zip', lower, identity)
    probe_policy_hash = c.parameter_hash(selected.policy)
    probe_D_hash = c.parameter_hash(selected.discriminator)
    hold_rewards = []
    for label, target in (('center', cycle[:,0].mean()), ('minimum', cycle[:,0].min()), ('maximum', cycle[:,0].max())):
        action = .5+.5*(np.array([target, 0.])-c.TARGET_CENTER)/c.TARGET_SCALE
        probe.scored_steps = c.EVAL_STEPS
        probe.recorder = None
        probe.burnin_predictor = lambda obs: action
        probe.reset(seed=0, options=dict(clip_index=probe.reference_index, start_frame=140))
        trace = []
        while not probe.done:
            _,reward,_,_,info = probe.step(action)
            trace.append(c.previous.trace_row(probe, info, reward))
        metrics, aligned = c.cycle_metrics(trace, cycle, failed=info['physical_failure'])
        a = np.asarray(trace)
        hold_rewards.append(dict(name=label, target_m=float(target), mean_D_reward=float(a[:,11].mean()),
            settled_D_reward=float(a[50:,11].mean()) if len(a)>50 else None, **metrics, samples=trace))
    with torch.no_grad():
        z = selected.policy.mlp_extractor.encoder(torch.as_tensor(selected.bank_r))
        d = selected.discriminator(torch.as_tensor(selected.bank_h),z)
        real_reward = float((1-.25*(d-1).square()).clamp_min(0).mean())
    (RUN/'reward_probe.json').write_text(json.dumps(dict(real_cycle_D_reward=real_reward, holds=hold_rewards),indent=2,allow_nan=False)+'\n')
    assert c.parameter_hash(selected.policy) == probe_policy_hash
    assert c.parameter_hash(selected.discriminator) == probe_D_hash
    probe.close()
    scored = 0; warmup = {}; artifacts = {}
    for path in sorted(RUN.glob('rollout_*.npz')):
        with np.load(path) as a:
            rows = a['rows']; observations = a['observations'].reshape(-1,60)
            assert len(rows) == 1024
            np.testing.assert_array_equal(observations[:,18:], np.broadcast_to(raw, (1024,42)))
            assert rows[:,13].min() >= 6 and rows[:,13].max() <= 125
            ordinary = (rows[:,14] == 0) | (rows[:,7] != 0)
            np.testing.assert_allclose(rows[ordinary,6], a['rewards'].ravel()[ordinary], rtol=0, atol=2e-6)
            for prefix in a['burnin_rows']:
                key = (int(prefix[0]), float(prefix[2]))
                if key in warmup: np.testing.assert_array_equal(warmup[key],prefix)
                warmup[key] = prefix
            scored += len(rows)
        artifacts[str(path.relative_to(c.ROOT))] = c.sha256(path)
    summary = read(RUN/'summary.json')
    assert scored == summary['steps']
    assert len(warmup) == summary['burnin_transitions']
    assert c.parameter_hash(lower.policy) == identity['policy_sha256']
    source_checks = 0
    for filename,digest in read(RUN/'protocol.json')['contract']['sources'].items():
        assert c.sha256(c.ROOT/filename) == digest
        assert c.sha256(RUN/'sources'/filename) == digest
        source_checks += 2
    historical_checks = 0
    for directory in ('runs/kinematic_single/KS01/sine1','runs/kinematic_burnin/KB01/sine1'):
        p = c.ROOT/directory
        for name in ('initial','best','last'):
            meta = read(p/f'{name}.zip.metadata.json')
            assert c.sha256(p/f'{name}.zip') == meta['checkpoint_sha256']
            for filename,digest in meta['contract']['sources'].items():
                assert c.sha256(c.ROOT/filename) == digest
            historical_checks += 1
    fig,axes = plt.subplots(4,2,figsize=(15,11),constrained_layout=True)
    colors = dict(initial='.7', best='tab:blue', last='tab:orange')
    for col,start in enumerate((140,210)):
        for name,result in [('initial',dict(mean=controls[0])), *panels.items()]:
            row = next(r for r in result['mean']['cases'] if r['start_frame']==start)
            full = np.asarray(row['burnin_samples']+row['samples'])
            t = full[:,0]-.02*start
            aligned = np.asarray(row['aligned_reference'])
            for i,index in enumerate((1,2,5,6)):
                axes[i,col].plot(t,full[:,index]*1000,color=colors[name],label=name)
                if i < 2 and name=='best':
                    axes[i,col].plot(t[5:],aligned[:,i]*1000,'k--',label='single global phase alignment (best)')
        for i,unit in enumerate(('Position, mm','Velocity, mm/s','Lower q target, mm','Lower v target, mm/s')):
            ax=axes[i,col];ax.axvspan(0,.1,color='.8',alpha=.5)
            ax.set(xlabel='Time since native reset, s',ylabel=unit,title=f'Constant code, start {start}')
            ax.grid(alpha=.25);ax.legend(fontsize=7)
    fig.savefig(RUN/'trajectories.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for col,start in enumerate((140,210)):
        ax=axes[col];ax.plot(cycle[:,0]*1000,cycle[:,1]*1000,'k--',label='native cycle')
        for name,result in panels.items():
            row=next(r for r in result['mean']['cases'] if r['start_frame']==start)
            a=np.asarray(row['samples']);ax.plot(a[:,1]*1000,a[:,2]*1000,label=name,alpha=.8)
        ax.set(xlabel='Position, mm',ylabel='Velocity, mm/s',title=f'Autonomous phase portrait, start {start}')
        ax.grid(alpha=.25);ax.legend()
    fig.savefig(RUN/'phase_portrait.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
    steps=[p['steps'] for p in controls]
    for ax,key,label in zip(axes,('mean_profile_mse','successes','v_rmse_mm_s'),('Globally aligned M10','Passed / 2','Velocity RMSE, mm/s')):
        ax.plot(steps,[p[key] for p in controls],marker='.');ax.grid(alpha=.25)
        ax.set(xlabel='Scored middle decisions',ylabel=label)
    fig.savefig(RUN/'learning.png',dpi=150);plt.close(fig)
    result=dict(metric_reward_cases=checks,exact_native_replays=replays,scored_rows=scored,
        warmup_rows=len(warmup),constant_M_in_every_scored_input=True,constant_z_at_fixed_weights=True,
        lower_unchanged=True,source_hash_checks=source_checks,historical_checkpoint_checks=historical_checks,
        reward_probe=dict(real_cycle_D_reward=real_reward, holds=[{k:v for k,v in row.items() if k != 'samples'} for row in hold_rewards],
            actual_last_mean_D_reward=float(np.mean([np.asarray(row['samples'])[:,11].mean() for row in panels['last']['mean']['cases']]))),
        initial=compact(controls[0]),oracle=compact(read(BASE/'preflight/oracle.json')),
        best={k:compact(v) for k,v in panels['best'].items()},last={k:compact(v) for k,v in panels['last'].items()})
    (RUN/'analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    artifacts.update({str(p.relative_to(c.ROOT)):c.sha256(p) for p in RUN.glob('*.png')})
    (RUN/'analysis_artifacts.json').write_text(json.dumps(artifacts,indent=2)+'\n')
    print(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    main()
