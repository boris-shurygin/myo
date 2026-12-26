"""CPU-only same-camera comparison of actual Millard step10/step100 snapshots."""
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np

from rlmuscle_stream import atomic_json


def run(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from rlmuscle_bicep_volume import review

    root=args.input.resolve();out=args.output
    final=json.loads((root/'result.json').read_text())
    plan=json.loads((root/'sweep-plan.json').read_text())
    previous=Path(plan['resumed_from'])
    earlier=json.loads((previous/'result.json').read_text())
    assert earlier['steps_per_condition']==10 and final['steps_per_condition']==100
    assert earlier['source_state_sha256']==final['source_state_sha256']
    assert earlier['millard_coefficients']==final['millard_coefficients']
    native=out/'native-input';native.mkdir()
    rows=[];provenance=[];comparisons=[];reference=None
    for k in final['millard_coefficients']:
        source_case=f'Millard-k{k:g}'
        paired={}
        for step,folder,report in ((10,previous,earlier),(100,root,final)):
            case=f'k{k:g}-step{step}'
            for row in (r for r in report['rows'] if r['case']==source_case):
                a=int(row['activation']);path=folder/f'{source_case}-a{a}.npz'
                with np.load(path) as s:
                    assert int(s['macro_step'])==step and float(s['activation'])==a
                    if a:assert float(s['millard_stiffness'])==k
                    static={key:s[key].copy() for key in ('rest','tets','bones','tendonmask',
                        'hard_ids','targets','fibers','soft_ids')}
                    if reference is None:reference=static
                    for key in static:np.testing.assert_array_equal(static[key],reference[key])
                    if a and step==10:
                        resumed=np.load(root/f'checkpoint-{source_case}-a1-step00010.npz')
                        for key in s.files:np.testing.assert_array_equal(s[key],resumed[key])
                dest=native/f'{case}-a{a}.npz';shutil.copyfile(path,dest)
                digest=hashlib.sha256(path.read_bytes()).hexdigest()
                assert digest==hashlib.sha256(dest.read_bytes()).hexdigest()
                provenance.append(dict(file=dest.name,source=str(path),sha256=digest,
                                       step=step,activation=a,millard_k=k))
                rows.append(dict(row,case=case,actual_macro_step=step))
                paired[step,a]=row
        for step in (10,100):
            p=paired[step,0]['regions'];a=paired[step,1]['regions']
            comparisons.append(dict(millard_k=k,step=step,
                red_fiber_change_pct=100*(a['pure_red']['mean_fiber_stretch']/p['pure_red']['mean_fiber_stretch']-1),
                red_volume_change_pct=100*(a['pure_red']['signed_volume_ratio']/p['pure_red']['signed_volume_ratio']-1),
                blue_fiber_change_pct=100*(a['pure_blue']['mean_fiber_stretch']/p['pure_blue']['mean_fiber_stretch']-1)))
    assert len(provenance)==12
    atomic_json(native/'result.json',dict(rows=rows,steps_per_condition=None,
        per_column_actual_steps=[10,100],source_state_sha256=final['source_state_sha256']))
    atomic_json(out/'provenance.json',dict(ok=True,states=provenance,solver_rerun=False,
        source_particles_changed=False,step10_equals_actual_resume_input=True,
        same_camera_scale_light=True,alignment_or_smoothing=False))
    review(SimpleNamespace(input=native,output=out,show_soft_links=False,
        review_title_override='Fixed 90deg | Millard k32 / 64 / 128 | actual step10 vs resumed TOTAL100 | a0 top / a1 bottom'))

    trace=[]
    for name in ('historical-trajectory.jsonl','trajectory.jsonl'):
        trace += [json.loads(line) for line in (root/name).read_text().splitlines() if line.strip()]
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
    last=[]
    for k in final['millard_coefficients']:
        data=sorted((r for r in trace if r['activation']==1 and r['millard_k']==k),key=lambda r:r['step'])
        x=[r['step'] for r in data]
        assert x==list(range(5,101,5))
        for ax,region,field,label in (
            (axes[0,0],'pure_red','mean_fiber_stretch','Red: mean local fiber stretch / rest'),
            (axes[0,1],'pure_red','signed_volume_ratio','Red: signed volume / rest'),
            (axes[1,0],'pure_blue','mean_fiber_stretch','Blue: mean local fiber stretch / rest')):
            ax.plot(x,[r['regions'][region][field] for r in data],label=f'k={k:g}')
            ax.set_ylabel(label)
        axes[1,1].semilogy(x,[max(r['report_window_max_step_motion_mm'],1e-12) for r in data],label=f'k={k:g}')
        last.append(data[-1])
    axes[1,1].set_ylabel('Max point motion per macrostep, last 5 steps (mm)')
    for ax in axes.ravel():
        ax.axvline(10,color='gray',linestyle=':',alpha=.7)
        ax.grid(alpha=.25);ax.legend();ax.set_xlabel('TOTAL macrosteps; continuation starts after10')
    fig.suptitle('Fixed 90deg | a1 | same material/BC | reaching100 does not establish equilibrium')
    fig.tight_layout();fig.savefig(out/'trajectory.png',dpi=150);plt.close(fig)
    atomic_json(out/'duration-comparison.json',dict(ok=True,rows=comparisons,final_reports=last,
        actual_total_steps=100,new_steps_per_active_case=90,passive_states_reused=True,
        solver_rerun=False,force_equilibrium_verified=False,geometry_accepted=False))
