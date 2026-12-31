"""Compare saved checkpoints from one fixed-pose biceps duration experiment."""
import hashlib
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np

from rlmuscle_stream import atomic_json

ROOT=Path(__file__).resolve().parents[1]


def run(args):
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/rlmuscle/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from rlmuscle_bicep_volume import review
    from analyze_rlmuscle_bicep_balance import run as balance_audit

    root=args.input.resolve();out=args.output
    report=json.loads((root/'result.json').read_text())
    steps=(10,100,400)
    assert report['steps_per_condition']==400
    trace=[json.loads(line) for line in (root/'trajectory.jsonl').read_text().splitlines()]
    by_step={(r['activation'],r['step']):r for r in trace}
    native=out/'native-input';native.mkdir()
    rows=[];provenance=[]
    for step in steps:
        case=f'aniso-step{step:03d}'
        for a in (0,1):
            path=root/f'checkpoint-a{a}-step{step:05d}.npz'
            s=np.load(path)
            assert s['macro_step']==step and s['activation']==a
            copied=native/f'{case}-a{a}.npz'
            shutil.copyfile(path,copied)
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            assert hashlib.sha256(copied.read_bytes()).hexdigest()==digest
            provenance.append(dict(file=copied.name,source=str(path),sha256=digest,step=step,activation=a))
            state=by_step[a,step]
            rows.append(dict(case=case,activation=a,regions=state['regions']))
    atomic_json(native/'result.json',dict(rows=rows,steps_per_condition=400,
        checkpoint_steps=list(steps),source_state_sha256=report['source_state_sha256']))
    atomic_json(out/'provenance.json',dict(states=provenance,solver_rerun=False,
        source_particles_changed=False,common_run=str(root)))
    review(SimpleNamespace(input=native,output=out,
        review_title_override='Fixed 90deg | anisoARAP + V0 | same run at 10 / 100 / 400 steps'))

    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
    for a,color in ((0,'#67798b'),(1,'#d45142')):
        data=[r for r in trace if r['activation']==a]
        x=[r['step'] for r in data]
        for ax,region,field,label in (
            (axes[0,0],'pure_red','mean_fiber_stretch','Red: mean local fiber stretch / rest'),
            (axes[0,1],'pure_red','signed_volume_ratio','Red: signed volume / rest'),
            (axes[1,0],'pure_blue','mean_fiber_stretch','Blue: mean local fiber stretch / rest')):
            ax.plot(x,[r['regions'][region][field] for r in data],color=color,label=f'a={a}')
            ax.set_ylabel(label)
        axes[1,1].semilogy(x,[max(r['report_window_max_step_motion_mm'],1e-12) for r in data],
            color=color,label=f'a={a}')
    axes[1,1].set_ylabel('Max point motion per macrostep, last 5 steps (mm)')
    for ax in axes.ravel():ax.grid(alpha=.25);ax.legend();ax.set_xlabel('Macrosteps')
    fig.suptitle('Fixed 90deg | prescribed activation | velocity reset does not prove equilibrium')
    fig.tight_layout();fig.savefig(out/'trajectory.png',dpi=150);plt.close(fig)
    balance_audit(SimpleNamespace(input=native,output=out/'shape-audit',
        seed=ROOT/'.cache/rlmuscle/bicep90-mask8050-02/a0.npz',source=args.source))
    shape=json.loads((out/'shape-audit/audit.json').read_text())['geometry']
    last={a:by_step[a,400] for a in (0,1)}
    compare=[]
    for step in steps:
        passive=by_step[0,step]['regions'];active=by_step[1,step]['regions']
        compare.append(dict(step=step,
            red_fiber_change_pct=100*(active['pure_red']['mean_fiber_stretch']/passive['pure_red']['mean_fiber_stretch']-1),
            blue_fiber_change_pct=100*(active['pure_blue']['mean_fiber_stretch']/passive['pure_blue']['mean_fiber_stretch']-1),
            red_volume_change_pct=100*(active['pure_red']['signed_volume_ratio']/passive['pure_red']['signed_volume_ratio']-1),
            passive_shape=shape[f'aniso-step{step:03d}-a0'],active_shape=shape[f'aniso-step{step:03d}-a1']))
    atomic_json(out/'duration-comparison.json',dict(ok=True,solver_rerun=False,
        rows=compare,final_reports=last,convergence_test_requested=False,
        force_equilibrium_verified=False,geometry_accepted=False,
        note='Step budget comparison; reaching 400 is not a convergence PASS'))
