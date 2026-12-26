"""Bounded geometry stabilization of the original author biceps benchmark.

This is deliberately not labelled force equilibrium: the native FEM force
residual is not yet available. Source material and proximal pin are unchanged.
"""
from collections import deque
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np


class GeometryStop:
    def __init__(self, window=100, consecutive=3, minimum_steps=500,
                 step_mm=.01, window_mm=.02, scalar_span=1e-4, speed_m_s=1e-4):
        self.window=window;self.consecutive=consecutive;self.minimum_steps=minimum_steps
        self.step_mm=step_mm;self.window_mm=window_mm;self.scalar_span=scalar_span
        self.speed_m_s=speed_m_s;self.passed_windows=0
        self.history=deque(maxlen=window+1)

    def settings(self):
        return dict(kind='geometry_stabilization_not_force_equilibrium',window_steps=self.window,
            consecutive_windows=self.consecutive,minimum_steps=self.minimum_steps,
            max_step_mm=self.step_mm,max_window_excursion_mm=self.window_mm,
            max_volume_ratio_span=self.scalar_span,max_fiber_stretch_span=self.scalar_span,
            max_speed_m_s=self.speed_m_s,force_equilibrium_verified=False)

    def observe(self,step,positions,volume,fiber,speed,hard_error_mm):
        p=np.array(positions,dtype=float,copy=True)
        if not np.isfinite(p).all() or not np.isfinite([volume,fiber,speed,hard_error_mm]).all():
            raise ValueError('Nonfinite convergence observation')
        if self.history and step!=self.history[-1][0]+1:
            self.history.clear();self.passed_windows=0
        delta=0. if not self.history else float(np.linalg.norm(p-self.history[-1][1],axis=1).max()*1000)
        self.history.append((step,p,float(volume),float(fiber),float(speed),float(hard_error_mm),delta))
        if len(self.history)!=self.window+1 or step%self.window:return None
        h=list(self.history);origin=h[0][1]
        metrics=dict(step=step,max_step_mm=max(r[6] for r in h[1:]),
            max_window_excursion_mm=max(float(np.linalg.norm(r[1]-origin,axis=1).max()*1000) for r in h),
            volume_ratio_span=max(r[2] for r in h)-min(r[2] for r in h),
            fiber_stretch_span=max(r[3] for r in h)-min(r[3] for r in h),
            max_speed_m_s=max(r[4] for r in h),max_hard_error_mm=max(r[5] for r in h))
        passed=(step>=self.minimum_steps and metrics['max_step_mm']<=self.step_mm
            and metrics['max_window_excursion_mm']<=self.window_mm
            and metrics['volume_ratio_span']<=self.scalar_span
            and metrics['fiber_stretch_span']<=self.scalar_span
            and metrics['max_speed_m_s']<=self.speed_m_s and metrics['max_hard_error_mm']<=1e-4)
        self.passed_windows=self.passed_windows+1 if passed else 0
        metrics.update(window_passed=passed,passed_windows=self.passed_windows,
                       converged=self.passed_windows>=self.consecutive)
        return metrics


def run(args):
    import warp as wp
    from muscle.musclesim import MuscleSim
    from muscle.engine import fill_float_kernel
    from rlmuscle_stream import atomic_json
    root=Path(__file__).resolve().parents[1]
    asset=root/'data/rlmuscle-experiment/author-usd/bicep.usd'
    expected='88655838aa122afddd867961d02c9e9f3aa14f32da4c94967618acc6e21508da'
    assert hashlib.sha256(asset.read_bytes()).hexdigest()==expected
    code=args.source/'tools/bicep_fl/fiber4.py'
    spec=importlib.util.spec_from_file_location('upstream_equilibrium_fiber4',code)
    author=importlib.util.module_from_spec(spec);sys.modules[spec.name]=author;spec.loader.exec_module(author)
    original=json.loads((args.source/'data/muscle/config/bicep.json').read_text())
    original.update(geo_path=str(asset),bone_geo_path=str(asset))
    atomic_json(args.output/'paths-config.json',original)
    author.CFG=str(args.output/'paths-config.json');author.OUT=str(args.output)
    cfg=author.make_cfg(args.frames,'millard');qs='quasi' in args.variant;cfg.quasi_static=qs
    wp.set_device('cuda:0');sim=MuscleSim(cfg);pinned=author.freeze_tendon(sim)
    rest=sim.pos0_np.copy();cells=sim.tet_np.copy();hard=sim.stopped.numpy().astype(bool)
    assert pinned==86 and sim.n_verts==1251 and len(cells)==3938
    t=rest[cells].astype(float);dm=np.transpose(t[:,:3]-t[:,3:4],(0,2,1))
    det0=np.linalg.det(dm);inverse=np.linalg.inv(dm)
    directions=sim.v_fiber_np[cells].sum(1).astype(float)
    directions/=np.maximum(np.linalg.norm(directions,axis=1,keepdims=True),1e-12)
    belly=sim.v_tendonmask_np<.5;axis=sim.v_fiber_np[belly].mean(0).astype(float)
    axis/=np.linalg.norm(axis)
    def geometry(p):
        t=p[cells].astype(float);ds=np.transpose(t[:,:3]-t[:,3:4],(0,2,1));f=ds@inverse
        jac=np.linalg.det(f);stretch=np.linalg.norm(np.einsum('tij,tj->ti',f,directions),axis=1)
        centered=p[belly].astype(float);centered-=centered.mean(0);longitudinal=centered@axis
        return dict(volume_ratio=float(np.average(jac,weights=abs(det0))),
            mean_fiber_stretch=float(np.average(stretch,weights=abs(det0))),
            axial_extent_m=float(np.ptp(longitudinal)),
            mean_radius_m=float(np.linalg.norm(centered-longitudinal[:,None]*axis,axis=1).mean()),
            inverted=int((jac<=0).sum()),min_j=float(jac.min()))
    reference=geometry(rest);start_step=0;resume=None
    if args.input:
        resume=args.input.resolve()
        previous=json.loads((resume/'result.json').read_text())
        state=previous['states'][-1];start_step=state['active_state']['step']
        if not qs or not previous['quasistatic']:raise RuntimeError('Only exact QS checkpoints supported')
        if state['requested_activation']!=1.:raise RuntimeError('Checkpoint must have actual a1')
        old=np.load(resume/'topology.npz')
        np.testing.assert_array_equal(old['rest'],rest);np.testing.assert_array_equal(old['tets'],cells)
        np.testing.assert_array_equal(old['hard_mask'],hard)
        oldcfg=json.loads((resume/'config-a2.json').read_text())
        assert oldcfg['effective_constraints']==sim.constraint_configs
        for key in ('dt','num_substeps','density','veldamping','gravity','fiber_stiffness_scale','contraction_ratio'):
            assert oldcfg['config'][key]==getattr(cfg,key)
        assert oldcfg['source_script_sha256']==hashlib.sha256(code.read_bytes()).hexdigest()
        p=np.load(resume/f'state-a2-step{start_step:04d}.npz')['positions']
        sim.pos.assign(p);sim.pprev.assign(p);sim.vel.zero_()
    if not start_step<args.frames<=40000:raise ValueError('Total step limit must exceed resume and be <=40000')
    stop=GeometryStop();settings=stop.settings()
    atomic_json(args.output/'settings.json',dict(criteria=settings,step_limit=args.frames,
        activation=1.,quasistatic=qs,multigrid=False,start_step=start_step,
        resume=str(resume) if resume else None,substeps=cfg.num_substeps,
        effective_constraints=sim.constraint_configs,source_script_sha256=hashlib.sha256(code.read_bytes()).hexdigest(),
        asset_sha256=expected,geometry_accepted=False))
    np.savez(args.output/'topology.npz',rest=rest,tets=cells,hard_mask=hard,
             surface=np.asarray(sim.surface_tris),tendonmask=sim.v_tendonmask_np)
    p=sim.pos.numpy();previous=p.copy();metrics=None;reason='step_limit';begin=time.perf_counter()
    final_step=start_step;geo=geometry(p)
    stop.observe(start_step,p,geo['volume_ratio'],geo['mean_fiber_stretch'],0.,0.)
    with (args.output/'trajectory.jsonl').open('w',encoding='utf-8') as log:
        for step in range(start_step+1,args.frames+1):
            wp.launch(fill_float_kernel,dim=sim.activation.shape[0],inputs=[sim.activation,1.])
            sim.step();wp.synchronize();p=sim.pos.numpy();final_step=step
            if not np.isfinite(p).all() or np.linalg.norm(p-rest,axis=1).max()>2*np.linalg.norm(np.ptp(rest,axis=0)):
                reason='nonfinite_or_runaway';break
            geo=geometry(p);speed=float(np.linalg.norm(sim.vel.numpy(),axis=1).max())
            error=float(np.linalg.norm(p[hard]-rest[hard],axis=1).max()*1000)
            row=dict(step=step,activation=float(sim.activation.numpy().max()),
                max_speed_m_s=speed,hard_error_mm=error,
                drift_mm=float(np.linalg.norm(p-previous,axis=1).max()*1000),**geo)
            previous=p.copy();log.write(json.dumps(row)+'\n')
            assert row['activation']==1. and error<=1e-4
            checked=stop.observe(step,p,geo['volume_ratio'],geo['mean_fiber_stretch'],speed,error)
            if checked is not None:metrics=checked
            if step%100==0:
                log.flush();atomic_json(args.output/'progress.json',dict(**row,criteria=metrics,
                    axial_ratio=geo['axial_extent_m']/reference['axial_extent_m'],elapsed_s=time.perf_counter()-begin))
                print(json.dumps(dict(step=step,criteria=metrics,axial_ratio=geo['axial_extent_m']/reference['axial_extent_m'])),flush=True)
            if step%1000==0:
                np.savez(args.output/f'state-step{step:05d}.npz',positions=p,velocities=sim.vel.numpy(),previous=sim.pprev.numpy())
            if checked and checked['converged']:
                reason='geometry_stabilized';break
            if (args.output/'STOP').exists():reason='requested_stop';break
    np.savez(args.output/'final-state.npz',positions=p,velocities=sim.vel.numpy(),previous=sim.pprev.numpy())
    report=dict(ok=reason in ('geometry_stabilized','step_limit'),stop_reason=reason,steps=final_step,
        computed_steps=final_step-start_step,reused_steps=start_step,limit=args.frames,
        criteria=settings,last_check=metrics,reference=reference,final=geo,
        axial_ratio=geo['axial_extent_m']/reference['axial_extent_m'],
        geometry_stabilized=reason=='geometry_stabilized',force_equilibrium_verified=False,
        geometry_accepted=False,quasistatic=qs,multigrid=False,hard_pins=pinned,
        elapsed_s=time.perf_counter()-begin,activation=1.)
    atomic_json(args.output/'result.json',report)
    if reason=='nonfinite_or_runaway':raise RuntimeError('Nonfinite or runaway benchmark')
    print(json.dumps(report),flush=True)


def review(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output);checks=[]
    for line in (output/'worker.log').read_text(errors='replace').splitlines():
        if not line.startswith('{'):continue
        try:row=json.loads(line)
        except json.JSONDecodeError:continue
        if 'step' in row and isinstance(row.get('criteria'),dict):checks.append(row)
    if not checks:raise RuntimeError('No completed check windows')
    x=[r['step'] for r in checks];cfg=json.loads((output/'settings.json').read_text())
    c=cfg['criteria'];rows=2 if cfg['quasistatic'] else 3
    fig,axes=plt.subplots(rows,2,figsize=(11,4*rows),layout='constrained')
    axes[0,0].plot(x,[(1-r['axial_ratio'])*100 for r in checks])
    axes[0,0].set_ylabel('Belly axial shortening (%)')
    axes[0,1].semilogy(x,[r['criteria']['max_window_excursion_mm'] for r in checks])
    axes[0,1].axhline(c['max_window_excursion_mm'],color='red',linestyle='--')
    axes[0,1].set_ylabel('Largest vertex excursion / 100 steps (mm)')
    axes[1,0].semilogy(x,[r['criteria']['max_step_mm'] for r in checks])
    axes[1,0].axhline(c['max_step_mm'],color='red',linestyle='--')
    axes[1,0].set_ylabel('Largest single-step vertex motion (mm)')
    for name in ('volume_ratio_span','fiber_stretch_span'):
        axes[1,1].semilogy(x,[max(1e-16,r['criteria'][name]) for r in checks],label=name)
    axes[1,1].axhline(c['max_volume_ratio_span'],color='red',linestyle='--')
    axes[1,1].set_ylabel('Scalar span over 100 steps');axes[1,1].legend()
    if not cfg['quasistatic']:
        axes[2,0].semilogy(x,[max(1e-16,r['criteria']['max_speed_m_s']*1000) for r in checks])
        axes[2,0].axhline(c['max_speed_m_s']*1000,color='red',linestyle='--')
        axes[2,0].set_ylabel('Maximum sampled speed (mm/s)')
        axes[2,1].step(x,[r['criteria']['passed_windows'] for r in checks])
        axes[2,1].axhline(c['consecutive_windows'],color='red',linestyle='--')
        axes[2,1].set_ylabel('Consecutive passing windows')
    for ax in axes.flat:ax.set_xlabel('Total native steps');ax.grid(alpha=.25)
    fig.suptitle('Geometry stabilization only; red dashed = stopping tolerance; cap 40000')
    fig.savefig(output/'convergence.png',dpi=150);plt.close(fig)


def review_pair(first,second):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    first,second=Path(first),Path(second)
    topo=np.load(first/'topology.npz');other=np.load(second/'topology.npz')
    rest=topo['rest'];tets=topo['tets']
    np.testing.assert_array_equal(rest,other['rest']);np.testing.assert_array_equal(tets,other['tets'])
    np.testing.assert_array_equal(topo['hard_mask'],other['hard_mask'])
    reports=[json.loads((p/'result.json').read_text()) for p in (first,second)]
    snapshots=[rest]+[np.load(p/'final-state.npz')['positions'] for p in (first,second)]
    faces=np.concatenate([tets[:,order] for order in ((1,2,3),(0,3,2),(0,1,3),(0,2,1))])
    owners=np.tile(np.arange(len(tets)),4)
    opposite=np.concatenate([tets[:,i] for i in range(4)])
    _,inv,counts=np.unique(np.sort(faces,axis=1),axis=0,return_inverse=True,return_counts=True)
    keep=counts[inv]==1;faces,owners,opposite=faces[keep],owners[keep],opposite[keep]
    inward=np.einsum('ij,ij->i',np.cross(rest[faces[:,1]]-rest[faces[:,0]],rest[faces[:,2]]-rest[faces[:,0]]),rest[opposite]-rest[faces[:,0]])>0
    faces[inward]=faces[inward][:,[0,2,1]]
    r=rest[tets].astype(float);det0=np.linalg.det(np.transpose(r[:,:3]-r[:,3:4],(0,2,1)))
    _,_,vt=np.linalg.svd(rest-rest.mean(0),full_matrices=False);basis=vt[[1,2,0]].T
    if np.linalg.det(basis)<0:basis[:,0]*=-1
    center=rest.mean(0);framed=np.concatenate([(p-center)@basis for p in snapshots])
    lo,hi=framed.min(0),framed.max(0);mid=(lo+hi)/2;extent=(hi-lo)*1.15
    for angle in (0,180):
        fig=plt.figure(figsize=(14,7),facecolor='#11151b')
        for i,p in enumerate(snapshots):
            ax=fig.add_subplot(1,3,i+1,projection='3d',facecolor='#11151b')
            x=p[tets].astype(float);j=np.linalg.det(np.transpose(x[:,:3]-x[:,3:4],(0,2,1)))/det0
            colors=np.tile(np.array([.65,.18,.16,1.]),(len(faces),1));colors[j[owners]<=0]=[1,.74,.1,1]
            xyz=(p-center)@basis
            ax.add_collection3d(Poly3DCollection(xyz[faces],facecolors=colors,linewidth=0,shade=True,
                lightsource=LightSource(azdeg=30,altdeg=45)))
            ax.set(xlim=(mid[0]-extent[0]/2,mid[0]+extent[0]/2),ylim=(mid[1]-extent[1]/2,mid[1]+extent[1]/2),
                zlim=(mid[2]-extent[2]/2,mid[2]+extent[2]/2))
            ax.set_box_aspect(extent.copy(),zoom=1.1);ax.set_proj_type('ortho');ax.view_init(elev=5,azim=angle)
            ax.set_axis_off()
            label='Source rest / a0'
            if i:
                report=reports[i-1];label=('QS' if report['quasistatic'] else 'Dynamic')+f" / step {report['steps']}\n{report['stop_reason']} / shortening {(1-report['axial_ratio'])*100:.2f}%"
            ax.set_title(label,color='white',fontsize=11)
        fig.text(.03,.94,'Same author material and proximal pin; final actual a1 particles',color='white',fontsize=13)
        fig.text(.03,.035,'No mesh corrections. Amber: inverted boundary cells. Force equilibrium unverified.',color='white',fontsize=10)
        fig.savefig(first/f'paired-final-{angle}.png',dpi=130,facecolor=fig.get_facecolor());plt.close(fig)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Review saved stabilization trajectory, no new solve')
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--review')
    group.add_argument('--pair',nargs=2,metavar=('FIRST','SECOND'))
    parsed=parser.parse_args()
    if parsed.review:review(parsed.review)
    else:review_pair(*parsed.pair)
