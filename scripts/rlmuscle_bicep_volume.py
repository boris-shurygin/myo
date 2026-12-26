"""Matched current-biceps volume controls; source active law and pins unchanged."""
import hashlib
import json
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import numpy as np

from rlmuscle_stream import atomic_json

ROOT=Path(__file__).resolve().parents[1]


def run(args):
    if args.variant.endswith('-review'):
        return review(args)
    from rlmuscle_live import export,worker
    output=args.output.resolve()
    split=args.variant=='bicep90-volume-split'
    reference=(args.input or ROOT/'.cache/rlmuscle/bicep90-volume-01').resolve() if split else None
    seed=Path(json.loads((reference/'result.json').read_text())['source']) if split else (
        args.input or ROOT/'.cache/rlmuscle/bicep90-mask89-01').resolve()
    export(SimpleNamespace(source=args.source,input=ROOT/'.cache/rlmuscle/fiber-02',
                           output=output,bone_motion=True,muscle_names=['R_bicepsBrachialis']))
    worker(SimpleNamespace(source=args.source,input=ROOT/'.cache/rlmuscle/fiber-02',output=output,
        arm_only=True,quasistatic=True,contacts='bone',multigrid=False,bone_motion=True,
        soft_bindings=True,inter_muscle_links=False,source_motion=False,mujoco=True,
        closed_bones=True,bicep_volume=True,volume_seed=seed,max_steps=args.frames,
        bulk_modulus=1e6,volume_stiffness=0,volume_damping=0.,
        volume_split=4 if split else 0,volume_reference=reference))


def volume_geometry(rest,positions,cells,mass,stopped):
    """CPU reconstruction of native V-V0 gradients, with the same tet convention."""
    r=rest[cells].astype(float);p=positions[cells].astype(float)
    dm=np.transpose(r[:,:3]-r[:,3:4],(0,2,1))
    ds=np.transpose(p[:,:3]-p[:,3:4],(0,2,1))
    v0=np.linalg.det(dm)/6.;v=np.linalg.det(ds)/6.
    d0,d1,d2=(p[:,i]-p[:,3] for i in range(3))
    g=np.stack((np.cross(d1,d2),np.cross(d2,d0),np.cross(d0,d1)),axis=1)/6.
    g=np.concatenate((g,-g.sum(1,keepdims=True)),axis=1)
    inv=np.zeros(len(mass));free=(mass>0)&(stopped==0);inv[free]=1/mass[free]
    w=(inv[cells]*np.sum(g*g,axis=2)).sum(1)
    return v0,v,g,w


def solve(sim,driver,physics,args):
    import mujoco
    import warp as wp
    from muscle.defs import ConstraintType
    from rlmuscle_bicep_mask_trial import apply_mask,core_from_plan
    from rlmuscle_bicep_stand import bone_angle

    root=args.volume_seed;output=args.output
    source=np.load(root/'a0.npz');old=json.loads((root/'result.json').read_text())
    rest=sim.pos0_np.copy();cells=sim.tet_np.copy()
    for key,value in [('rest',rest),('tets',cells)]:
        np.testing.assert_array_equal(source[key],value)
    hard=sim._pin_pts_np[sim.pin_active.numpy().astype(bool)]
    np.testing.assert_array_equal(source['hard_ids'],hard)
    original_mask=sim.v_tendonmask_np.copy();mask=source['tendonmask'].copy()
    apply_mask(sim,mask)
    physics.data.qpos[0]=np.radians(old['angle']['joint_q_deg']);physics.data.qvel[:]=0
    mujoco.mj_forward(physics.model,physics.data)
    sim._bone_pos_stack={};driver.collider._bone_stack={}
    frame=1;sim._kinematic_step(frame);driver.collider.set_frame(frame)
    targets=sim.target_pos.numpy()+sim.rest_offset.numpy()
    np.testing.assert_allclose(targets[hard],source['targets'][hard],atol=2e-7,rtol=0)
    np.testing.assert_allclose(physics.bones(),source['bones'],atol=2e-7,rtol=0)
    angle=bone_angle(physics)
    assert abs(angle['shaft_flexion_deg']-90)<1e-4
    seed=source['positions'].copy()
    vol_type=ConstraintType.TETVOLUME
    rows=np.flatnonzero(sim.c_type.numpy()==vol_type)
    np.testing.assert_array_equal(sim.c_tetid.numpy()[rows],np.arange(sim.NT))
    base_stiffness=sim.c_stiffness.numpy().copy()
    v0=sim.c_restlength.numpy()[rows].astype(float)
    dirs=sim.v_fiber_np[cells].mean(1).astype(float)
    dirs/=np.linalg.norm(dirs,axis=1,keepdims=True)
    rm=rest[cells].astype(float);inverse=np.linalg.inv(np.transpose(rm[:,:3]-rm[:,3:4],(0,2,1)))
    weights=abs(v0)
    core=core_from_plan(root,cells)
    hard_set=np.zeros(sim.NV,bool);hard_set[hard]=True
    all_hard=hard_set[cells].all(1)
    mass=sim.mass.numpy();stopped=sim.stopped.numpy()
    native_rest=volume_geometry(rest,rest,cells,mass,stopped)[0]
    np.testing.assert_allclose(v0,native_rest,atol=1e-14,rtol=1e-5)
    np.savez(output/'native-volume-fields.npz',mass=mass,stopped=stopped,rest_volume=v0,
        rest=rest,tets=cells,dt=sim.dt,core=core,fully_hard=all_hard,
        pin_ids=hard,base_stiffness=base_stiffness)

    def metrics(p):
        rv,v,g,w=volume_geometry(rest,p,cells,mass,stopped)
        j=v/rv;pc=p[cells].astype(float)
        f=np.transpose(pc[:,:3]-pc[:,3:4],(0,2,1))@inverse
        stretch=np.linalg.norm(np.einsum('tij,tj->ti',f,dirs),axis=1)
        regions={}
        for label,selected in [('all',np.ones(sim.NT,bool)),('central_core',core),
                               ('has_free_vertices',~all_hard),('fully_hard',all_hard)]:
            regions[label]=dict(tets=int(selected.sum()),
                signed_volume_ratio=float(np.average(j[selected],weights=weights[selected])),
                absolute_volume_ratio=float(np.average(abs(j[selected]),weights=weights[selected])),
                mean_abs_local_J_error=float(np.average(abs(j[selected]-1),weights=weights[selected])),
                local_J_percentiles=np.percentile(j[selected],[0,5,50,95,100]).tolist(),
                mean_fiber_stretch=float(np.average(stretch[selected],weights=weights[selected])),
                inverted=int((j[selected]<=0).sum()),
                native_volume_gradient_skipped=int((w[selected]<=1e-9).sum()))
            enabled=selected&(w>1e-9)
            regions[label]['volume_compliance_over_gradient_percentiles']=(
                np.percentile(abs(v0[enabled])/(bulk*sim.dt**2*w[enabled]),[0,50,100]).tolist()
                if bulk and enabled.any() else None)
        return dict(regions=regions,finite=bool(np.isfinite(p).all()),
            hard_error_mm=float(np.linalg.norm(p[hard]-targets[hard],axis=1).max()*1000))

    begin=time.perf_counter();results=[];reused=[]
    split=int(getattr(args,'volume_split',0))
    if split:
        reference=args.volume_reference;previous=json.loads((reference/'result.json').read_text())
        assert previous['steps_per_condition']==args.max_steps
        assert previous['source_state_sha256']==hashlib.sha256((root/'a0.npz').read_bytes()).hexdigest()
        for row in previous['rows']:
            if row['case'] not in ('off','bulk1MPa'):continue
            filename=f"{row['case']}-a{row['activation']:g}.npz"
            state=np.load(reference/filename)
            for key,expected in [('rest',rest),('tets',cells),('tendonmask',mask),('hard_ids',hard)]:
                np.testing.assert_array_equal(state[key],expected)
            np.testing.assert_allclose(state['targets'],targets,atol=2e-7,rtol=0)
            shutil.copyfile(reference/filename,output/filename)
            results.append(row);reused.append(dict(file=filename,source=str(reference/filename),
                sha256=hashlib.sha256((reference/filename).read_bytes()).hexdigest()))
    original_iter_contacts=list(getattr(sim,'collision_solvers_iter',None) or [])
    def volume_sweeps(iteration):
        # Native V-V0 Jacobi projection in its own accumulation/apply passes.
        # The unchanged native post-substep bone collider still follows these.
        for _ in range(split):
            sim.clear();sim._dispatch_constraints({vol_type:sim.cons_ranges[vol_type]})
            sim.apply_dP();sim.apply_pintotarget()
    if split:sim.collision_solvers_iter=original_iter_contacts+[volume_sweeps]
    cases=[(f'split{split}',1e6)] if split else [('off',0.),('bulk1MPa',1e6),('bulk100MPa',1e8)]
    for name,bulk in cases:
        stiffness=base_stiffness.copy();stiffness[rows]=bulk/abs(v0) if bulk else 0.
        sim.c_stiffness.assign(stiffness)
        for activation in (0.,1.):
            # Saved source omitted pprev; reset to p for ALL branches. QS vel0.
            sim.pos.assign(seed);sim.pprev.assign(seed);sim.vel.zero_();sim.clear()
            sim.set_fiber_activation(np.full(sim.NT,activation,np.float32))
            assert np.max(abs(sim.activation.numpy()-activation))<1e-6
            sim.build_program()
            for step in range(1,args.max_steps+1):
                if driver.pre_step is not None:driver.pre_step(frame)
                for _ in range(sim.nsubsteps):sim.substep()
                wp.synchronize()
                if (output/'STOP').exists():raise RuntimeError('Requested stop')
                if step%20==0 or step==args.max_steps:
                    state=metrics(sim.positions_np())
                    if not state['finite']:raise RuntimeError('Nonfinite tissue')
                    progress=dict(case=name,activation=activation,step=step,
                        core_volume=state['regions']['central_core']['signed_volume_ratio'],
                        elapsed_s=time.perf_counter()-begin)
                    atomic_json(output/'progress.json',progress);print(json.dumps(progress),flush=True)
            p=sim.positions_np().copy();label=f'{name}-a{activation:g}'
            np.savez(output/(label+'.npz'),positions=p,rest=rest,tets=cells,bones=physics.bones(),
                tendonmask=mask,hard_ids=hard,targets=targets,activation=activation,core=core,
                fully_hard=all_hard,fibers=dirs)
            results.append(dict(case=name,bulk_pa=bulk,activation=activation,
                extra_volume_sweeps_per_fine_iteration=split,**metrics(p)))
    sim.collision_solvers_iter=original_iter_contacts
    atomic_json(output/'result.json',dict(ok=True,kind='matched_biceps_volume',rows=results,
        source=str(root),source_state_sha256=hashlib.sha256((root/'a0.npz').read_bytes()).hexdigest(),
        angle=angle,steps_per_condition=args.max_steps,common_seed_exact=True,
        seed_pprev='Reset to seed positions in EVERY case; old file did not store pprev',
        mask_unchanged=True,activation_law_unchanged=True,hard_pins_unchanged=True,
        source_geometry_unchanged=True,source_checkout_unchanged=True,
        volume_constraint='Preserve each signed rest V0, C=V-V0, K=bulk/abs(V0), damping0',
        volume_solver='Native Jacobi dispatch alongside unchanged ARAP-SVD/anisoARAP/attach',
        extra_volume_sweeps_per_fine_iteration=split,reused_states=reused,
        multigrid=False,convergence_requested=False,geometry_accepted=False,
        elapsed_s=time.perf_counter()-begin))


def review(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from analyze_rlmuscle_bicep_regions import boundary,dimensions

    root=args.input.resolve();output=args.output
    result=json.loads((root/'result.json').read_text());cases=list(dict.fromkeys(r['case'] for r in result['rows']))
    states={f'{c}-a{a}':np.load(root/f'{c}-a{a}.npz') for c in cases for a in (0,1)}
    first=states[f'{cases[0]}-a0'];rest=first['rest'];cells=first['tets']
    for s in states.values():
        for key in ('rest','tets','bones','tendonmask','hard_ids','targets','core'):
            np.testing.assert_array_equal(s[key],first[key])
    _,raw,center=dimensions(first['positions'].astype(float));up=raw[0]
    if up[1]<0:up=-up
    reg=np.load(ROOT/'.cache/rlmuscle/mujoco-arm-v3/registration.npz')
    normal=np.array(reg['axis'],float);normal/=np.linalg.norm(normal)
    up-=normal*(up@normal);up/=np.linalg.norm(up)
    basis=np.stack((np.cross(normal,up),normal,up),axis=1)
    from rlmuscle_bone_display import (right_arm_faces,add_bones_3d,soft_ties,add_soft_3d,
        tendon_mask_colors,tendon_mask_colormap,BONE_OPACITY)
    from matplotlib.patches import Patch
    bonefaces,bone_names=right_arm_faces(reg)
    bone_xyz=(first['bones']-center)@basis
    soft_ids,targets=soft_ties(first);target_xyz=(targets-center)@basis
    soft_sets={key:soft_ties(s)[0] for key,s in states.items()}
    show_soft_links=getattr(args,'show_soft_links',True)
    theme=getattr(args,'review_theme','light')
    if theme not in ('light','dark'):raise ValueError(theme)
    background,foreground=('#f3f5f7','#25313c') if theme=='light' else ('#11151b','white')
    side_by_side=len(cases)==1
    labels=getattr(args,'state_labels',{})
    cloud=np.concatenate([(s['positions']-center)@basis for s in states.values()])
    faces,owner=boundary(cells,rest);tm=first['tendonmask'][cells].mean(1)
    tet_colors=tendon_mask_colors(first['tendonmask'],cells,first['hard_ids'])
    colors=tet_colors[owner]
    np.savez(output/'surface-mask-colors.npz',faces=faces,owner=owner,point_mask=first['tendonmask'],
        tet_mask=tm,tet_rgba=tet_colors,face_rgba=colors,hard_ids=first['hard_ids'])
    for full in (False,True):
        extent_cloud=np.concatenate((cloud,bone_xyz[np.unique(bonefaces)],target_xyz[soft_ids])) if full else cloud
        lo=extent_cloud.min(0)-.008;hi=extent_cloud.max(0)+.008
        for angle in (90,270):
            fig=plt.figure(figsize=(10,9) if side_by_side else (max(10,5*len(cases)),10),facecolor=background)
            for col,c in enumerate(cases):
                for row,a in enumerate((0,1)):
                    ax=fig.add_subplot(1,2,row+1,projection='3d',facecolor=background) if side_by_side else (
                        fig.add_subplot(2,len(cases),row*len(cases)+col+1,projection='3d',facecolor=background))
                    xyz=(states[f'{c}-a{a}']['positions']-center)@basis
                    add_bones_3d(ax,bone_xyz,bonefaces,clip=not full)
                    ax.add_collection3d(Poly3DCollection(xyz[faces],facecolors=colors,linewidth=0,shade=True,
                        lightsource=LightSource(azdeg=30,altdeg=45)))
                    if show_soft_links:add_soft_3d(ax,xyz,target_xyz,soft_sets[f'{c}-a{a}'])
                    ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),zlim=(lo[2],hi[2]))
                    ax.set_box_aspect((hi-lo).copy(),zoom=1.1);ax.set_proj_type('ortho');ax.view_init(elev=0,azim=angle)
                    title=labels.get(str(a),f'a={a}') if side_by_side else f'{c} | a={a}'
                    ax.set_axis_off();ax.set_title(title,color=foreground,fontsize=14)
            title=getattr(args,'review_title_override',None) or f"Same mask/active law/BC | {result['steps_per_condition']} steps | volume only"
            fig.text(.03,.975,title,color=foreground,fontsize=13,va='top')
            cmap=tendon_mask_colormap()
            handles=[Patch(color=cmap(v),label=label) for v,label in
                ((0.,'Брюшко m=0'),(.445,'Переход'),(.89,'Концевая зона m=0.89'))]
            handles.append(Patch(color=[.27,.44,.75,1.],label='Жёстко закреплено'))
            fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.035),ncol=4,
                frameon=False,labelcolor=foreground)
            fig.text(.03,.015,'Кости: непрозрачность 40%. Сохранённая геометрия; без нового расчёта.',color=foreground,fontsize=10)
            fig.savefig(output/f"{'arm' if full else 'volume'}-{angle}.png",dpi=150);plt.close(fig)
    comparison=[]
    for c in cases:
        pair={r['activation']:r for r in result['rows'] if r['case']==c}
        values={}
        for region in pair[0.]['regions']:
            p,a=pair[0.]['regions'][region],pair[1.]['regions'][region]
            values[region]=dict(passive=p,active=a,
                active_passive_volume=a['signed_volume_ratio']/p['signed_volume_ratio'],
                active_passive_fiber=a['mean_fiber_stretch']/p['mean_fiber_stretch'])
        comparison.append(dict(case=c,regions=values))
    atomic_json(output/'comparison.json',dict(ok=True,cases=comparison,solver_rerun=False,
        same_geometry_mask_pins_bones=True,geometry_accepted=False,bone_opacity=BONE_OPACITY,
        bone_names=bone_names,soft_links={key:len(ids) for key,ids in soft_sets.items()},
        soft_targets_from_saved_state=True,mask_palette='shared continuous red/orange/teal; fully hard cells blue',
        soft_links_visible=show_soft_links,
        review_theme=theme,background=background,foreground=foreground,
        side_by_side_activation=side_by_side,
        rendering=dict(orthographic=True,view_angles_deg=[90,270],elevation_deg=0,
            center=center.tolist(),basis=basis.tolist(),geometry_changed=False,
            alignment_or_smoothing=False),
        mask_color_uses='mean of four original point-mask values per tet; never reclassified by deformation'))
