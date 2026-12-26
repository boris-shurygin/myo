"""Instrument the authors' actual fiber4 benchmark, preserving its material/BC.

Source functions and asset stay unchanged. GUI/output paths and native
telemetry are isolated. A separate quasistatic variant is explicitly labelled.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import warp as wp

from rlmuscle_stream import atomic_json
from rlmuscle_worker import tet_jacobians


class BenchmarkGeometryRejected(RuntimeError):
    pass


def run(args):
    root=Path(__file__).resolve().parents[1]
    asset=root/'data/rlmuscle-experiment/author-usd/bicep.usd'
    expected='88655838aa122afddd867961d02c9e9f3aa14f32da4c94967618acc6e21508da'
    assert hashlib.sha256(asset.read_bytes()).hexdigest()==expected
    code=args.source/'tools/bicep_fl/fiber4.py'
    spec=importlib.util.spec_from_file_location('upstream_fiber4',code)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    original=json.loads((args.source/'data/muscle/config/bicep.json').read_text())
    original.update(geo_path=str(asset),bone_geo_path=str(asset))
    cfg_path=args.output/'paths-config.json';atomic_json(cfg_path,original)
    module.CFG=str(cfg_path);module.OUT=str(args.output)
    wp.set_device('cuda:0')
    from muscle.musclesim import MuscleSim
    qs='quasi' in args.variant
    complete=args.variant.endswith('-complete') or args.variant=='author-bicep-quasi-long'
    reports=[]
    npz_rest=None
    levels=((2,1.),) if args.variant=='author-bicep-quasi-long' else enumerate((0.,.5,1.))
    for level,activation in levels:
        cfg=module.make_cfg(args.frames,'millard')
        if qs:cfg.quasi_static=True
        sim=MuscleSim(cfg)
        pinned=module.freeze_tendon(sim)
        rest=sim.pos0_np.copy();tets=sim.tet_np.copy()
        pins=sim.stopped.numpy().astype(bool)
        v=rest[tets].astype(float)
        det0=np.linalg.det(np.transpose(v[:,:3]-v[:,3:4],(0,2,1)))
        directions=sim.v_fiber_np[tets].sum(1).astype(float)
        directions/=np.maximum(np.linalg.norm(directions,axis=1,keepdims=True),1e-12)
        inverse=np.linalg.inv(np.transpose(v[:,:3]-v[:,3:4],(0,2,1)))
        belly=sim.v_tendonmask_np<.5
        axis=sim.v_fiber_np[belly].mean(0).astype(float);axis/=np.linalg.norm(axis)
        def geometry(p):
            points=p[belly].astype(float)
            centered=points-points.mean(0)
            longitudinal=centered@axis
            width=np.linalg.norm(centered-longitudinal[:,None]*axis,axis=1).mean()
            cells=p[tets].astype(float)
            f=np.matmul(np.transpose(cells[:,:3]-cells[:,3:4],(0,2,1)),inverse)
            stretch=np.linalg.norm(np.einsum('tij,tj->ti',f,directions),axis=1)
            jac=np.linalg.det(f)
            return dict(axial_extent_m=float(np.ptp(longitudinal)),centered_mean_radius_m=float(width),
                mean_fiber_stretch=float(np.average(stretch,weights=np.abs(det0))),
                volume_ratio=float(np.average(jac,weights=np.abs(det0))))
        reference=geometry(rest)
        serial_cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(cfg).items()}
        atomic_json(args.output/f'config-a{level}.json',dict(config=serial_cfg,
            effective_constraints=sim.constraint_configs,quasistatic=sim.quasi_static,
            device=str(sim.pos.device),use_jacobi=sim.use_jacobi,hard_points=pinned,
            source_script_sha256=hashlib.sha256(code.read_bytes()).hexdigest(),asset_sha256=expected))
        if npz_rest is None:
            np.savez(args.output/'topology.npz',rest=rest,tets=tets,surface=np.asarray(sim.surface_tris),
                tendonmask=sim.v_tendonmask_np,hard_mask=pins)
            npz_rest=rest
        previous=rest.copy();rows=[];rejected=False;terminal=False;first_bad=None
        original_step=sim.step
        count=0
        def observed_step():
            nonlocal count,previous,rejected,terminal,first_bad
            start=time.perf_counter();original_step();wp.synchronize()
            elapsed=time.perf_counter()-start
            count+=1;p=sim.pos.numpy()
            quality=tet_jacobians(rest,p,tets)
            row=dict(step=count,activation=float(sim.activation.numpy().max()),solve_ms=elapsed*1000,
                drift_mm=float(np.linalg.norm(p-previous,axis=1).max()*1000),
                hard_error_mm=float(np.linalg.norm(p[pins]-rest[pins],axis=1).max()*1000),
                max_speed_m_s=float(np.linalg.norm(sim.vel.numpy(),axis=1).max()),**quality,**geometry(p))
            rows.append(row);previous=p.copy()
            if count%20==0 or count==1 or count==args.frames or quality['inverted']:
                print(json.dumps(dict(level=level,**row)),flush=True)
                atomic_json(args.output/'progress.json',dict(level=level,**row))
            if count==args.frames or count==args.frames+module.SMOOTH_RELAX_STEPS or quality['inverted']:
                if count in (args.frames,args.frames+module.SMOOTH_RELAX_STEPS) or first_bad is None:
                    np.savez(args.output/f'state-a{level}-step{count:04d}.npz',positions=p)
            if quality['inverted']:
                rejected=True
                if first_bad is None:first_bad=row
            terminal=bool(not quality['finite'] or np.linalg.norm(p-rest,axis=1).max()>2*np.linalg.norm(np.ptp(rest,axis=0)))
            if terminal or (rejected and not complete):
                raise BenchmarkGeometryRejected('Native geometry gate failed in author benchmark')
        sim.step=observed_step
        try:
            # Exact author protocol, including the final 10 steps at a=0.
            # Snapshot at args.frames preserves the actual activated state.
            module.settle(sim,args.frames,activation)
        except BenchmarkGeometryRejected:
            pass
        with (args.output/f'frames-a{level}.jsonl').open('w') as stream:
            for row in rows:stream.write(json.dumps(row)+'\n')
        active=next((r for r in rows if r['step']==args.frames),None)
        report=dict(requested_activation=activation,reference=reference,active_state=active,last=rows[-1],
            geometry_gate_passed=not rejected and not terminal,steps=len(rows),hard_points=pinned,
            first_inverted=first_bad,max_inverted=max(r['inverted'] for r in rows),terminal=terminal)
        reports.append(report)
        atomic_json(args.output/'result.json',dict(variant=args.variant,states=reports,
            original_fiber4_material=True,original_proximal_pin_function=True,
            quasistatic=qs,accepted_arm_teacher=False,
            source_unchanged=True,scope='Single author bicep, free distal end, not a moving full-arm rig',
            completes_original_protocol_despite_transient_inversions=complete,
            author_final_relax_steps=module.SMOOTH_RELAX_STEPS))
        if terminal or (rejected and not complete):break


def review(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    root=Path(__file__).resolve().parents[1]
    rows=[]
    for folder in ('author-bicep-complete-02','author-bicep-quasi-complete-01'):
        source=root/'.cache/rlmuscle'/folder
        data=np.load(source/'topology.npz');rest=data['rest'];tets=data['tets']
        report=json.loads((source/'result.json').read_text())
        points=rest[tets].astype(float)
        det0=np.linalg.det(np.transpose(points[:,:3]-points[:,3:4],(0,2,1)))
        faces=np.concatenate([tets[:,order] for order in ((1,2,3),(0,3,2),(0,1,3),(0,2,1))])
        owners=np.tile(np.arange(len(tets)),4)
        opposite=np.concatenate([tets[:,i] for i in range(4)])
        _,inv,counts=np.unique(np.sort(faces,axis=1),axis=0,return_inverse=True,return_counts=True)
        selected=counts[inv]==1
        faces,owners,opposite=faces[selected],owners[selected],opposite[selected]
        orient=np.einsum('ij,ij->i',np.cross(rest[faces[:,1]]-rest[faces[:,0]],rest[faces[:,2]]-rest[faces[:,0]]),rest[opposite]-rest[faces[:,0]])>0
        faces[orient]=faces[orient][:,[0,2,1]]
        _,_,vt=np.linalg.svd(rest-rest.mean(0),full_matrices=False)
        basis=vt[[1,2,0]].T
        if np.linalg.det(basis)<0:basis[:,0]*=-1
        snapshots=[np.load(source/f'state-a{i}-step0400.npz')['positions'] for i in range(3)]
        center=rest.mean(0)
        framed=np.concatenate([(p-center)@basis for p in snapshots])
        low,high=framed.min(0),framed.max(0)
        midpoint=(low+high)/2;extent=(high-low)*1.15
        for azimuth in (0,180):
            fig=plt.figure(figsize=(14,7),facecolor='#11151b')
            for i,(p,state) in enumerate(zip(snapshots,report['states'])):
                ax=fig.add_subplot(1,3,i+1,projection='3d',facecolor='#11151b')
                x=p[tets].astype(float)
                j=np.linalg.det(np.transpose(x[:,:3]-x[:,3:4],(0,2,1)))/det0
                colors=np.tile(np.array([.65,.18,.16,1]),(len(faces),1))
                colors[j[owners]<=0]=[1,.74,.1,1]
                xyz=(p-center)@basis
                ax.add_collection3d(Poly3DCollection(xyz[faces],facecolors=colors,linewidth=0,
                    shade=True,lightsource=LightSource(azdeg=30,altdeg=45)))
                ax.set(xlim=(midpoint[0]-extent[0]/2,midpoint[0]+extent[0]/2),
                    ylim=(midpoint[1]-extent[1]/2,midpoint[1]+extent[1]/2),
                    zlim=(midpoint[2]-extent[2]/2,midpoint[2]+extent[2]/2))
                ax.set_box_aspect(extent.copy(),zoom=1.15);ax.set_proj_type('ortho')
                ax.view_init(elev=5,azim=azimuth);ax.set_axis_off()
                a=state['active_state']
                ax.set_title(f"a={a['activation']:.1f} | inverted={a['inverted']}\nVolume={a['volume_ratio']:.3f}",color='white',fontsize=12)
            title='QS control' if report['quasistatic'] else 'Original dynamic protocol'
            fig.text(.03,.94,f'Author fiber4 material + proximal pin | {title} | actual step 400',color='white',fontsize=13)
            fig.text(.03,.035,'Saved native particles; amber = boundary faces of inverted tets. No mesh correction. Not accepted.',color='white',fontsize=10)
            path=args.output/f'{folder}-{azimuth}.png'
            fig.savefig(path,dpi=130,facecolor=fig.get_facecolor());plt.close(fig)
            rows.append(str(path))
    atomic_json(args.output/'result.json',dict(images=rows,renderer='matplotlib/Agg, not UE',
        saved_native_particles=True,geometry_modified=False,FEM_rerun=False))


def audit(args):
    from scipy.spatial import cKDTree
    root=Path(__file__).resolve().parents[1]
    rows=[]
    for folder,step in (('author-bicep-complete-02',400),('author-bicep-quasi-complete-01',400),
                         ('author-bicep-quasi-long-01',4000)):
        source=root/'.cache/rlmuscle'/folder
        data=np.load(source/'topology.npz');rest=data['rest'];tets=data['tets']
        hard=data['hard_mask'];tm=data['tendonmask']
        report=json.loads((source/'result.json').read_text())
        r=rest[tets].astype(float)
        det0=np.linalg.det(np.transpose(r[:,:3]-r[:,3:4],(0,2,1)))
        edge_sum=sum(np.sum((r[:,i]-r[:,j])**2,axis=1) for i in range(4) for j in range(i))
        quality=12*(abs(det0)/2)**(2/3)/edge_sum
        distances=cKDTree(rest[hard]).query(rest)[0]
        for state in report['states']:
            a=state['requested_activation'];level=int(round(a*2))
            path=source/f'state-a{level}-step{step:04d}.npz'
            pos=np.load(path)['positions'];p=pos[tets].astype(float)
            jac=np.linalg.det(np.transpose(p[:,:3]-p[:,3:4],(0,2,1)))/det0
            bad=np.flatnonzero(jac<=0)
            rows.append(dict(folder=folder,actual_activation=a,step=step,
                rest_quality_min=float(quality.min()),
                bad_cells=[dict(tet=int(i),j=float(jac[i]),hard_corners=int(hard[tets[i]].sum()),
                    rest_quality=float(quality[i]),tendonmask_mean=float(tm[tets[i]].mean()),
                    nearest_hard_rest_mm=float(distances[tets[i]].min()*1000)) for i in bad],
                min_j=float(jac.min()),scope='Source native snapshots; cell IDs are diagnostics, no re-pinning'))
    atomic_json(args.output/'result.json',dict(cases=rows,source_geometry_modified=False,FEM_rerun=False))
