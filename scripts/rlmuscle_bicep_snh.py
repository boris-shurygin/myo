"""Biceps passive/active material controls with colored GS and accumulated XPBD."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
from rlmuscle_stream import atomic_json

ROOT=Path(__file__).resolve().parents[1]


def derive(source,output):
    path=source/'src/muscle/constraint/solve_kernels.py';text=path.read_text(encoding='utf-8')
    start=text.index('@wp.func\ndef tet_snh_update_xpbd_fn(')
    end=text.index('# ---------------------------------------------------------------------------\n# MassSpring constraint solvers',start)
    old='dC = r_s - 1.7320508075688772  # sqrt(3)'
    snippet=text[start:end];assert snippet.count(old)==1
    snippet=snippet.replace(old,'dC = r_s  # Balanced with J-(1+mu/lam)')
    target=output/'snh_rest_balanced.py'
    target.write_text('import warp as wp\nfrom muscle.constraint.solve_kernels import get_inv_mass_fn, update_dP\n'+snippet,encoding='utf-8')
    spec=importlib.util.spec_from_file_location('bicep_snh_'+output.name.replace('-','_'),target)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    atomic_json(output/'derived-provenance.json',dict(source=str(path),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        derived_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),replacement=dict(before=old,after='dC = r_s'),
        original_checkout_edited=False))
    return module


def run(args):
    if args.variant.endswith('-review'):return review(args)
    from rlmuscle_live import export,worker
    seed=(args.input or ROOT/'.cache/rlmuscle/bicep90-mask8050-02').resolve()
    soft_stiffness={'bicep90-arap-volume-aniso-soft1e4':1e4,
                    'bicep90-arap-volume-aniso-soft1e2':1e2,
                    'bicep90-arap-volume-millard-soft1e2':1e2,
                    'bicep90-millard-sweep':1e2,'bicep90-millard-small-sweep':1e2,
                    'bicep90-millard-mid-sweep':1e2,'bicep90-millard-mid-continue':1e2}.get(args.variant)
    millard_sweep=({'bicep90-millard-sweep':[1e4,1e5,1e6,3.5e6,1e7],
                    'bicep90-millard-small-sweep':[2.,4.,8.,16.],
                    'bicep90-millard-mid-sweep':[32.,64.,128.],
                    'bicep90-millard-mid-continue':[32.,64.,128.]}.get(args.variant))
    resume_root=(ROOT/'.cache/rlmuscle/bicep90-millard-mid10-01'
                 if args.variant=='bicep90-millard-mid-continue' else None)
    reuse_passive=(ROOT/'.cache/rlmuscle/bicep90-millard-sweep10-02'
                   if args.variant in ('bicep90-millard-small-sweep','bicep90-millard-mid-sweep') else None)
    if resume_root:
        assert args.frames==100,'Continuation targets TOTAL100 steps'
        reuse_passive=ROOT/'.cache/rlmuscle/bicep90-arap-volume-millard-soft1e2-01'
    arap_volume_aniso=args.variant=='bicep90-arap-volume-aniso-no-soft' or (
        args.variant.startswith('bicep90-arap-volume-aniso-') and soft_stiffness is not None)
    no_soft=args.variant.endswith('-no-soft')
    arap_volume_millard=args.variant in ('bicep90-arap-volume-millard','bicep90-arap-volume-millard-no-soft',
                                        'bicep90-arap-volume-millard-soft1e2','bicep90-millard-sweep',
                                        'bicep90-millard-small-sweep','bicep90-millard-mid-sweep',
                                        'bicep90-millard-mid-continue')
    arap_volume=arap_volume_millard or arap_volume_aniso
    export(SimpleNamespace(source=args.source,input=ROOT/'.cache/rlmuscle/fiber-02',output=args.output,
        bone_motion=True,muscle_names=['R_bicepsBrachialis']))
    worker(SimpleNamespace(source=args.source,input=ROOT/'.cache/rlmuscle/fiber-02',output=args.output,
        arm_only=True,quasistatic=True,contacts='bone',multigrid=False,bone_motion=True,
        soft_bindings=not no_soft,inter_muscle_links=False,source_motion=False,mujoco=True,closed_bones=True,
        soft_bone_stiffness=soft_stiffness,
        snh_stand=True,snh_mu=1e4,snh_lam=1e7,snh_millard=arap_volume_millard or args.variant=='bicep90-snh-millard',
        snh_arap_control=arap_volume or args.variant=='bicep90-arap-accumulated',
        arap_volume_bulk=1e7 if arap_volume else 0.,
        snh_millard_sweep=millard_sweep,
        snh_reuse_passive=reuse_passive,
        snh_passive_filename='ARAP-Volume-Millard-soft100-a0.npz' if resume_root else 'common-passive-a0.npz',
        snh_resume_root=resume_root,
        snh_seed=seed,max_steps=args.frames))


def millard_audit(output):
    from muscle.fiber.millard import MillardCurves
    curve=MillardCurves().fl;lengths=np.array([.5,.75,1.,1.25,1.5])
    fl=np.asarray(curve.eval(lengths),float)
    rows=[dict(mask=m,activation=a,effective_activation=a*(1-m),
        normalized_lengths=lengths.tolist(),active_stress_pa=(300000*a*(1-m)*fl).tolist())
        for m in (0.,.89,1.) for a in (0.,.5,1.)]
    atomic_json(output/'millard-law.json',dict(length='lambda=norm(F*f0), reference geometry is lambda1; local stretch, not whole tendon length',
        activation='a_eff=a*(1-tendonmask)',active_stress='sigma0*a_eff*f_L(lambda)',sigma0_pa=300000,
        target_length_prescribed=False,contraction_factor_read_by_FE_kernel=False,
        passive_fpe_used_by_FE_kernel=False,force_velocity_used_by_FE_kernel=False,rows=rows))


def fixture(module,sim,output):
    import warp as wp
    # One tet, positive rest orientation, exactly the corrected production kernel.
    # A minimal holder avoids any change to the actual stand arrays.
    results=[]
    for side in (.01,.1):
        rest=np.array([[side,0,0],[0,side,0],[0,0,side],[0,0,0]],np.float32)
        inv=np.linalg.inv((rest[:3]-rest[3]).T).astype(np.float32)
        vol=side**3/6
        fields=dict(c_stiffness=wp.array([sim.snh_mu],dtype=wp.float32),
            c_pts=wp.array(np.array([[0,1,2,3]],np.int32),dtype=wp.vec4i),c_tetid=wp.array([0],dtype=wp.int32),
            c_restdir=wp.array([[sim.snh_lam,0,0]],dtype=wp.vec3),c_restlength=wp.array([vol],dtype=wp.float32),
            c_dampingratio=wp.array([0.],dtype=wp.float32),c_L=wp.zeros(1,dtype=wp.vec3),
            pos=wp.array(rest,dtype=wp.vec3),pprev=wp.array(rest,dtype=wp.vec3),dP=wp.zeros(4,dtype=wp.vec3),
            dPw=wp.zeros(4,dtype=wp.float32),mass=wp.array(np.full(4,1000*vol/4,np.float32)),
            stopped=wp.zeros(4,dtype=wp.int32),rest_matrix=wp.array(inv[None],dtype=wp.mat33))
        order=('c_stiffness','c_pts','c_tetid','c_restdir','c_restlength','c_dampingratio','c_L',
            'pos','pprev','dP','dPw','mass','stopped','rest_matrix')
        for _ in range(100):
            wp.launch(module.solve_tetsnh_kernel,dim=1,inputs=[*[fields[k] for k in order],sim.dt,0,0])
        p=fields['pos'].numpy().astype(float)
        j=np.linalg.det((p[:3]-p[3]).T)/side**3
        delta=float(np.linalg.norm(p-rest,axis=1).max()*1000)
        results.append(dict(side_m=side,J=j,max_displacement_mm=delta))
        assert abs(j-1)<1e-4 and delta<1e-4
    atomic_json(output/'rest-fixture.json',dict(ok=True,states=results,iterations=100,lambda_reset='once at start'))


def colored_accumulation(sim):
    import warp as wp
    from muscle.defs import ConstraintType
    from muscle.engine import clear_dP_kernel
    sim.use_jacobi=False;sim.use_colored_gs=True
    sim._build_colored_gs(list(sim.raw_constraints))
    ctype=sim.c_type.numpy();ids=np.flatnonzero(ctype==ConstraintType.ATTACH)
    vertices=sim.c_pts.numpy()[ids,0]
    mapping=np.empty(sim.NV,np.int32);mapping[sim._pin_pts_np]=np.arange(len(sim._pin_pts_np))
    target_rows=mapping[vertices]
    def targets():
        before=sim.c_restvector.numpy();after=before.copy()
        after[ids,:3]=(sim.target_pos.numpy()+sim.rest_offset.numpy())[target_rows]
        sim.c_restvector.assign(after)
        np.testing.assert_array_equal(before[ctype!=ConstraintType.ATTACH],after[ctype!=ConstraintType.ATTACH])
    sim._update_belly_attach_targets=targets;targets()
    def clear_only():
        wp.launch(clear_dP_kernel,dim=sim.NV,inputs=[sim.dP,sim.dPw],device=sim._device)
    sim.clear=clear_only
    sim.build_program();original_pre=sim.program[0]
    def pre():original_pre();sim.c_L.zero_()
    sim.program[0]=pre
    return dict(colors=len(sim.color_type_ranges),attach_rows=len(ids),scattered_targets_verified=True,
        lambda_reset='per_substep',use_jacobi=False)


def captured_fine(sim,seed,output,group_sweeps=1,initial_fields=None,check_post=True):
    """Capture ONLY fixed-pose fine sweep; validate actual whole substeps a0/a1."""
    import warp as wp
    count=sim.fine_iters;sim.fine_iters=1
    # A coefficient sweep validates repeatedly. Never capture the replay wrapper
    # installed by a previous call: nested capture_launch is unsupported in Warp.
    fine=getattr(sim,'_bicep_uncaptured_fine',sim.program[1])
    sim._bicep_uncaptured_fine=fine
    assert group_sweeps>0 and count%group_sweeps==0
    # Warm all kernels BEFORE capture, then restore for actual-pose comparisons.
    fine();wp.synchronize()
    with wp.ScopedCapture(device=sim._device) as capture:
        for _ in range(group_sweeps):fine()
    graph=capture.graph
    fields=('pos','pprev','vel','c_L','dP','dPw','c_restvector')
    if getattr(sim,'n_m2m',0):fields+=('m2m_L',)
    saved={k:getattr(sim,k).numpy().copy() for k in fields}
    if initial_fields is None:
        saved['pos']=seed.copy();saved['pprev']=seed.copy();saved['vel'][:]=0;saved['c_L'][:]=0
    else:
        for key in fields:
            assert initial_fields[key].shape==saved[key].shape
            assert np.isfinite(initial_fields[key]).all()
            saved[key]=initial_fields[key].copy()
    def restore():
        for k,v in saved.items():getattr(sim,k).assign(v)
    reports=[]
    for a in (0.,1.):
        sim.set_fiber_activation(np.full(sim.NT,a,np.float32))
        restore();sim.program[0]()
        for _ in range(count):fine()
        if check_post:sim.program[2]()
        wp.synchronize();direct={k:getattr(sim,k).numpy().copy() for k in fields}
        restore();sim.program[0]()
        for _ in range(count//group_sweeps):wp.capture_launch(graph)
        if check_post:sim.program[2]()
        wp.synchronize()
        errors={k:float(np.max(abs(getattr(sim,k).numpy()-v))) for k,v in direct.items()}
        assert errors['pos']<1e-7 and errors['pprev']<1e-7
        for k,v in direct.items():np.testing.assert_allclose(getattr(sim,k).numpy(),v,atol=1e-7,rtol=1e-5)
        reports.append(dict(activation=a,max_errors=errors))
    restore();sim.set_fiber_activation(np.zeros(sim.NT,np.float32));sim.fine_iters=count
    def replay():
        for _ in range(count//group_sweeps):wp.capture_launch(graph)
    sim.program[1]=replay
    atomic_json(output/'graph-check.json',dict(ok=True,whole_substep_actual_pose=check_post,
        pre_and_fine_only=not check_post,fine_only_capture=True,
        initial_fields_from_checkpoint=initial_fields is not None,
        fine_sweeps_per_graph=group_sweeps,total_fine_sweeps=count,states=reports))


def solve(sim,driver,physics,args):
    import mujoco
    import warp as wp
    import muscle.engine as engine
    from muscle.defs import ConstraintType
    from rlmuscle_bicep_mask_trial import apply_mask,core_from_plan
    from rlmuscle_bicep_stand import bone_angle
    root=args.snh_seed;out=args.output;source=np.load(root/'a0.npz')
    old=json.loads((root/'result.json').read_text());rest=sim.pos0_np.copy();cells=sim.tet_np.copy()
    for k,v in [('rest',rest),('tets',cells)]:np.testing.assert_array_equal(source[k],v)
    hard=sim._pin_pts_np[sim.pin_active.numpy().astype(bool)]
    np.testing.assert_array_equal(source['hard_ids'],hard);apply_mask(sim,source['tendonmask'])
    physics.data.qpos[0]=np.radians(old['angle']['joint_q_deg']);physics.data.qvel[:]=0
    mujoco.mj_forward(physics.model,physics.data);sim._bone_pos_stack={};driver.collider._bone_stack={}
    sim._kinematic_step(1);driver.collider.set_frame(1)
    targets=sim.target_pos.numpy()+sim.rest_offset.numpy()
    np.testing.assert_allclose(targets[hard],source['targets'][hard],atol=2e-7,rtol=0)
    module=derive(args.source,out);fixture(module,sim,out);millard_audit(out)
    control=bool(getattr(args,'snh_arap_control',False))
    volume_bulk=float(getattr(args,'arap_volume_bulk',0.))
    if args.snh_millard or control:
        if args.snh_millard:
            sim.constraint_configs=[c for c in sim.constraint_configs if c['name']!='fiber']
            sim.constraint_configs.append(dict(type='fibermillard',name='fiber',stiffness=1.,sigma0=300000.,dampingratio=0.))
        if control:
            sim.constraint_configs=[c for c in sim.constraint_configs if c['type']!='snh']
            sim.constraint_configs.append(dict(type='tetarapsvd',name='arap',stiffness=1e6,dampingratio=.1))
        if volume_bulk:
            sim.constraint_configs.append(dict(type='volume',name='volume',stiffness=1.,dampingratio=0.))
        sim.build_constraints();sim._build_fine_belly_attach();sim._update_belly_attach_targets()
        if volume_bulk:
            # Update the raw records too: graph coloring re-uploads these records.
            for c in sim.raw_constraints:
                if c['type']==ConstraintType.TETVOLUME:
                    c['stiffness']=volume_bulk/abs(c['restlength'])
            sim._finalize_constraints(list(sim.raw_constraints));sim.use_volume=True
    old_kernel=engine.solve_tetsnh_kernel;engine.solve_tetsnh_kernel=module.solve_tetsnh_kernel
    setup=colored_accumulation(sim)
    # True kinematic DOFs in constraint denominators, in addition to original snaps.
    stopped=sim.stopped.numpy();stopped[hard]=1;sim.stopped.assign(stopped)
    setup['hard_inverse_mass_zero']=True;setup['pin_coordinates_or_membership_changed']=False
    seed=source['positions'].copy()
    captured_fine(sim,seed,out)
    types=sim.c_type.numpy();expected=ConstraintType.TETFIBERMILLARD if args.snh_millard else ConstraintType.TETARAPANISO
    soft_rows=np.flatnonzero(types==ConstraintType.ATTACH)
    soft_stiffness=sim.c_stiffness.numpy()[soft_rows]
    soft_ids=sim.c_pts.numpy()[soft_rows[soft_stiffness>0],0].astype(np.int32)
    assert not np.intersect1d(soft_ids,hard).size
    if not args.soft_bindings:
        assert not len(soft_rows), 'Disabled soft bindings must create no ATTACH constraints'
    else:
        assert len(soft_ids)==sim.NV-len(hard)
        expected_soft=getattr(args,'soft_bone_stiffness',None) or 1e6
        np.testing.assert_array_equal(soft_stiffness,np.full(len(soft_rows),expected_soft,np.float32))
    passive=ConstraintType.TETARAPSVD if control else ConstraintType.TETSNH
    assert (types==passive).sum()==sim.NT and (types==expected).sum()==sim.NT
    active_ids=np.flatnonzero(types==expected)
    sweep=getattr(args,'snh_millard_sweep',None)
    reuse_passive=getattr(args,'snh_reuse_passive',None)
    resume_root=getattr(args,'snh_resume_root',None)
    if sweep:
        assert args.snh_millard and len(sweep)>1
        assert args.max_steps==(100 if resume_root else 10)
        assert len(set(sweep))==len(sweep) and all(np.isfinite(k) and k>0 for k in sweep)
        atomic_json(out/'sweep-plan.json',dict(coefficients=sweep,steps_per_condition=args.max_steps,
            passive_computed_once=not bool(reuse_passive),
            passive_reused_from=str(reuse_passive) if reuse_passive else None,
            all_active_start_same_seed=not bool(resume_root),all_active_share_original_seed=True,
            resumed_from=str(resume_root) if resume_root else None,activation=1.,
            arap_k=1e6,bulk_pa=volume_bulk,soft_k=args.soft_bone_stiffness,
            sigma0_pa=300000.,millard_scale=sim.millard_stiffness_scale,
            source_seed_sha256=hashlib.sha256((root/'a0.npz').read_bytes()).hexdigest()))
        assert sim.millard_stiffness_scale==1.
    if not args.snh_millard:
        np.testing.assert_array_equal(sim.c_stiffness.numpy()[active_ids],np.full(sim.NT,1e8,np.float32))
        # anisoARAP receives the ratio as a kernel scalar, not c_restdir metadata.
        assert abs(sim.contraction_ratio-.6)<1e-7
        assert sim.fiber_stiffness_scale==1.
    if volume_bulk:
        vid=np.flatnonzero(types==ConstraintType.TETVOLUME)
        assert len(vid)==sim.NT
        np.testing.assert_allclose(sim.c_stiffness.numpy()[vid]*abs(sim.c_restlength.numpy()[vid]),
            volume_bulk,rtol=1e-6)
    atomic_json(out/'material-settings.json',dict(**setup,mu_pa=None if control else sim.snh_mu,
        lambda_pa=None if control else sim.snh_lam,volume_bulk_pa=volume_bulk,
        native_constraint_counts={str(int(t)):int((types==t).sum()) for t in np.unique(types)},
        active=('Millard k sweep; actual coefficients in sweep-coefficient-checks.json' if sweep
                else 'Millard k1 sigma0=300000Pa') if args.snh_millard else 'Unchanged anisoARAP k1e8 ratio0.6',
        millard_coefficients=sweep,
        active_constraint_stiffness_range=[float(sim.c_stiffness.numpy()[active_ids].min()),
                                           float(sim.c_stiffness.numpy()[active_ids].max())],
        contraction_ratio_used_by_active_kernel=None if args.snh_millard else sim.contraction_ratio,
        fiber_stiffness_scale_used_by_active_kernel=None if args.snh_millard else sim.fiber_stiffness_scale,
        passive=('ARAP-SVD k1e6 + signed V0 preservation' if volume_bulk else 'ARAP-SVD k1e6') if control else 'Corrected SNH',
        source_unchanged=True,mask_unchanged=True,hard_pins=len(hard),soft_ties=len(soft_ids),
        soft_bindings_enabled=bool(args.soft_bindings),
        soft_bone_stiffness=float(sim.pin_attach_stiffness) if len(soft_ids) else 0.,
        graph_validated_at_actual90deg=True,mesh_rest_sha256=hashlib.sha256(rest.tobytes()).hexdigest()))
    rm=rest[cells].astype(float);dm=np.transpose(rm[:,:3]-rm[:,3:4],(0,2,1));inv=np.linalg.inv(dm)
    weight=abs(np.linalg.det(dm));direction=sim.v_fiber_np[cells].mean(1).astype(float)
    direction/=np.linalg.norm(direction,axis=1,keepdims=True)
    core=core_from_plan(root,cells)
    hard_mask=np.zeros(sim.NV,bool);hard_mask[hard]=True;allhard=hard_mask[cells].all(1)
    def metrics(p):
        pc=p[cells].astype(float);f=np.transpose(pc[:,:3]-pc[:,3:4],(0,2,1))@inv
        j=np.linalg.det(f);stretch=np.linalg.norm(np.einsum('tij,tj->ti',f,direction),axis=1)
        regions={}
        for name,selected in [('all',np.ones(sim.NT,bool)),('central_core',core),('has_free_vertices',~allhard),
                              ('pure_red',(source['tendonmask'][cells]==0).all(1)),
                              ('pure_blue',np.isclose(source['tendonmask'][cells],.89,atol=1e-7,rtol=0).all(1))]:
            if not selected.any():continue
            regions[name]=dict(tets=int(selected.sum()),signed_volume_ratio=float(np.average(j[selected],weights=weight[selected])),
                mean_abs_local_J_error=float(np.average(abs(j[selected]-1),weights=weight[selected])),
                mean_fiber_stretch=float(np.average(stretch[selected],weights=weight[selected])),
                inverted=int((j[selected]<=0).sum()),local_J_percentiles=np.percentile(j[selected],[0,5,50,95,100]).tolist())
        return dict(regions=regions,finite=bool(np.isfinite(p).all()),
            hard_error_mm=float(np.linalg.norm(p[hard]-targets[hard],axis=1).max()*1000))
    begin=time.perf_counter();results=[]
    case=('ARAP-Volume-Millard' if args.snh_millard else 'ARAP-Volume-aniso') if volume_bulk else ('ARAP-aniso-accumulated' if control else ('SNH-Millard' if args.snh_millard else 'SNH-aniso'))
    if not args.soft_bindings:case+='-noSoft'
    elif getattr(args,'soft_bone_stiffness',None) is not None:case+=f'-soft{args.soft_bone_stiffness:g}'
    checkpoint_steps={10,25,50,100,200,400,args.max_steps}
    short_control=ROOT/'.cache/rlmuscle/bicep90-arap-volume-aniso-no-soft-02'
    verify_short=(case=='ARAP-Volume-aniso-noSoft' and args.max_steps>=400)
    short_checks=[]
    def save_state(path,p,a,step):
        temporary=path.with_suffix('.npz.tmp')
        with temporary.open('wb') as stream:
            np.savez(stream,positions=p,rest=rest,tets=cells,bones=physics.bones(),
                tendonmask=source['tendonmask'],hard_ids=hard,targets=targets,activation=a,core=core,
                fully_hard=allhard,fibers=direction,soft_ids=soft_ids,macro_step=step,
                **({'millard_stiffness':millard_k} if sweep else {}),
                pprev=sim.pprev.numpy(),vel=sim.vel.numpy(),c_L=sim.c_L.numpy(),
                dP=sim.dP.numpy(),dPw=sim.dPw.numpy(),c_restvector=sim.c_restvector.numpy())
        temporary.replace(path)
    schedule=(([] if reuse_passive else [(1.,0.)])+[(k,1.) for k in sweep]) if sweep else [(1.,a) for a in (0.,1.)]
    baseline_stiffness=sim.c_stiffness.numpy().copy()
    passive_metrics=None;reused_passive=[];coefficient_checks=[]
    passive_origin=None;resume_checks=[]
    if reuse_passive:
        import shutil
        prior=json.loads((reuse_passive/'result.json').read_text())
        old_settings=json.loads((reuse_passive/'material-settings.json').read_text())
        current_settings=json.loads((out/'material-settings.json').read_text())
        guard=json.loads((reuse_passive/'summary.json').read_text())
        assert guard['status']=='passed' and guard['last_job']['root_exit_code']==0
        assert prior['steps_per_condition']==args.max_steps
        assert prior['source_state_sha256']==hashlib.sha256((root/'a0.npz').read_bytes()).hexdigest()
        for key in ('passive','volume_bulk_pa','soft_ties','soft_bone_stiffness','hard_pins',
                    'colors','lambda_reset','use_jacobi','native_constraint_counts'):
            assert old_settings[key]==current_settings[key],key
        old_cfg=json.loads((reuse_passive/'effective-config.json').read_text())
        new_cfg=json.loads((out/'effective-config.json').read_text())
        for key in ('delta_t','nsubsteps','fine_iterations','quasi_static','use_multigrid'):
            assert old_cfg[key]==new_cfg[key],key
        src=reuse_passive/getattr(args,'snh_passive_filename','common-passive-a0.npz')
        with np.load(src) as old_state:
            for key,value in (('rest',rest),('tets',cells),('tendonmask',source['tendonmask']),
                ('bones',physics.bones()),('hard_ids',hard),('targets',targets),('fibers',direction),
                ('soft_ids',soft_ids),('core',core),('fully_hard',allhard)):
                np.testing.assert_array_equal(old_state[key],value)
            assert float(old_state['activation'])==0 and int(old_state['macro_step'])==args.max_steps
            passive_metrics=metrics(old_state['positions'])
            assert passive_metrics['finite'] and passive_metrics['hard_error_mm']==0
        dst=out/'common-passive-a0.npz';shutil.copyfile(src,dst)
        digest=hashlib.sha256(src.read_bytes()).hexdigest()
        assert digest==hashlib.sha256(dst.read_bytes()).hexdigest()
        passive_origin=dict(source=str(src),sha256=digest,computed_in_this_run=False,
            previous_guard=str(reuse_passive/'summary.json'),settings_and_static_fields_verified=True)
        atomic_json(out/'passive-reuse-check.json',dict(ok=True,**passive_origin))
    if resume_root:
        prior=json.loads((resume_root/'result.json').read_text())
        prior_guard=json.loads((resume_root/'summary.json').read_text())
        old_settings=json.loads((resume_root/'material-settings.json').read_text())
        current_settings=json.loads((out/'material-settings.json').read_text())
        assert prior_guard['status']=='passed' and prior_guard['last_job']['root_exit_code']==0
        assert prior['source_state_sha256']==hashlib.sha256((root/'a0.npz').read_bytes()).hexdigest()
        assert prior['millard_coefficients']==sweep and prior['steps_per_condition']==10
        for key in ('passive','volume_bulk_pa','soft_ties','soft_bone_stiffness','hard_pins',
                    'colors','lambda_reset','use_jacobi','native_constraint_counts'):
            assert old_settings[key]==current_settings[key],key
        old_cfg=json.loads((resume_root/'effective-config.json').read_text())
        new_cfg=json.loads((out/'effective-config.json').read_text())
        for key in ('delta_t','nsubsteps','fine_iterations','quasi_static','use_multigrid'):
            assert old_cfg[key]==new_cfg[key],key
        shutil.copyfile(resume_root/'trajectory.jsonl',out/'historical-trajectory.jsonl')
    for millard_k,a in schedule:
        initial_fields=None;start_step=0
        if sweep:
            case='common-passive' if a==0 else f'Millard-k{millard_k:g}'
            stiffness=baseline_stiffness.copy();stiffness[active_ids]=millard_k
            sim.c_stiffness.assign(stiffness)
            np.testing.assert_array_equal(sim.c_stiffness.numpy()[active_ids],
                np.full(len(active_ids),millard_k,np.float32))
            np.testing.assert_array_equal(sim.c_stiffness.numpy()[types!=expected],
                baseline_stiffness[types!=expected])
            # Validate actual graph replay at EACH new coefficient, same actual pose.
            # Checks run on scratch-restored seed; never advance the measured case.
            graph_dir=out/f'graph-k{millard_k:g}';graph_dir.mkdir()
            if resume_root:
                path=resume_root/f'checkpoint-{case}-a1-step00010.npz'
                with np.load(path) as old_state:
                    for key,value in (('rest',rest),('tets',cells),('tendonmask',source['tendonmask']),
                        ('bones',physics.bones()),('hard_ids',hard),('targets',targets),('fibers',direction),
                        ('soft_ids',soft_ids),('core',core),('fully_hard',allhard)):
                        np.testing.assert_array_equal(old_state[key],value)
                    assert float(old_state['activation'])==a==1
                    assert float(old_state['millard_stiffness'])==millard_k
                    start_step=int(old_state['macro_step']);assert start_step==10
                    initial_fields={key:old_state['positions' if key=='pos' else key].copy()
                        for key in ('pos','pprev','vel','c_L','dP','dPw','c_restvector')}
                # Color order is reconstructed by unchanged builder/config; its
                # full restvector table must agree with the historical checkpoint.
                np.testing.assert_array_equal(initial_fields['c_restvector'],sim.c_restvector.numpy())
                digest=hashlib.sha256(path.read_bytes()).hexdigest()
                copied=out/path.name;shutil.copyfile(path,copied)
                assert digest==hashlib.sha256(copied.read_bytes()).hexdigest()
                captured_fine(sim,initial_fields['pos'],graph_dir,initial_fields=initial_fields)
                for key,value in initial_fields.items():
                    np.testing.assert_array_equal(getattr(sim,key).numpy(),value)
                resume_checks.append(dict(case=case,k=millard_k,source=str(path),sha256=digest,
                    start_step=start_step,total_step_limit=args.max_steps,
                    computed_steps=args.max_steps-start_step,fields=list(initial_fields),
                    static_fields_and_settings_verified=True,restore_bit_exact=True,
                    color_order_basis='unchanged source/config/color counts plus exact full restvector table; old checkpoints did not store a separate constraint-topology signature'))
                atomic_json(out/'resume-check.json',dict(ok=True,states=resume_checks,
                    physical_time_advance=False,reset_to_seed=False))
            else:captured_fine(sim,seed,graph_dir)
            coefficient_checks.append(dict(k=millard_k,activation=a,
                active_rows=len(active_ids),native_stiffness_min=float(stiffness[active_ids].min()),
                native_stiffness_max=float(stiffness[active_ids].max()),
                passive_rows_unchanged=True,graph_check=str(graph_dir/'graph-check.json')))
            atomic_json(out/'sweep-coefficient-checks.json',dict(ok=True,checks=coefficient_checks))
            if a==1:
                import shutil
                src=out/'common-passive-a0.npz';dst=out/f'{case}-a0.npz'
                shutil.copyfile(src,dst)
                digest=hashlib.sha256(src.read_bytes()).hexdigest()
                assert digest==hashlib.sha256(dst.read_bytes()).hexdigest()
                reused_passive.append(dict(case=case,source=str(src),sha256=digest))
                results.append(dict(case=case,activation=0.,millard_k=millard_k,
                    passive_reused=True,**passive_metrics))
        if initial_fields is None:
            sim.pos.assign(seed);sim.pprev.assign(seed);sim.vel.zero_();sim.c_L.zero_()
        else:
            for key,value in initial_fields.items():getattr(sim,key).assign(value)
        sim.set_fiber_activation(np.full(sim.NT,a,np.float32))
        previous=sim.positions_np().copy();previous_report=previous.copy();window_step_motion=[]
        for step in range(start_step+1,args.max_steps+1):
            if driver.pre_step is not None:driver.pre_step(1)
            for _ in range(sim.nsubsteps):sim.substep()
            wp.synchronize()
            if (out/'STOP').exists():raise RuntimeError('Requested stop')
            p=sim.positions_np().copy()
            step_motion=float(np.linalg.norm(p-previous,axis=1).max()*1000)
            window_step_motion.append(step_motion);previous=p
            if step%5==0 or step==args.max_steps:
                state=metrics(p)
                if not state['finite']:raise RuntimeError('Nonfinite tissue')
                progress=dict(case=case,activation=a,**({'millard_k':millard_k} if args.snh_millard else {}),
                    start_step=start_step,computed_steps=step-start_step,
                    step=step,core=state['regions']['central_core'],
                    regions=state['regions'],max_macro_step_motion_mm=step_motion,
                    report_window_max_step_motion_mm=max(window_step_motion),
                    net_motion_since_previous_report_mm=float(np.linalg.norm(p-previous_report,axis=1).max()*1000),
                    hard_error_mm=state['hard_error_mm'],elapsed_s=time.perf_counter()-begin)
                previous_report=p.copy();window_step_motion=[]
                atomic_json(out/'progress.json',progress);print(json.dumps(progress),flush=True)
                with (out/'trajectory.jsonl').open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(progress)+'\n')
                if state['hard_error_mm']>1e-3:raise RuntimeError('Hard pin escaped')
            if step in checkpoint_steps:
                prefix=f'checkpoint-{case}' if sweep else 'checkpoint'
                save_state(out/f'{prefix}-a{a:g}-step{step:05d}.npz',p,a,step)
            if verify_short and step==10:
                old_path=short_control/f'{case}-a{a:g}.npz';old_state=np.load(old_path)
                for key,value in [('rest',rest),('tets',cells),('tendonmask',source['tendonmask']),
                                  ('hard_ids',hard),('targets',targets),('fibers',direction)]:
                    np.testing.assert_array_equal(old_state[key],value)
                delta=np.linalg.norm(p-old_state['positions'],axis=1)*1000
                red_vertices=source['tendonmask']==0
                short_checks.append(dict(activation=a,max_position_error_mm=float(delta.max()),
                    rms_position_error_mm=float(np.sqrt(np.mean(delta*delta))),
                    red_max_position_error_mm=float(delta[red_vertices].max()),
                    bit_exact=bool(np.array_equal(p,old_state['positions'])),source=str(old_path),
                    sha256=hashlib.sha256(old_path.read_bytes()).hexdigest()))
                atomic_json(out/'short-control-check.json',dict(ok=True,states=short_checks,
                    comparison='same setup; repeated-run differences reported, not assumed bit-exact',
                    interpretation='Duration comparison uses step10 and step400 of THIS run'))
        save_state(out/f'{case}-a{a:g}.npz',p,a,args.max_steps)
        if sweep and a==0:passive_metrics=metrics(p)
        else:results.append(dict(case=case,activation=a,**({'millard_k':millard_k} if sweep else {}),**metrics(p)))
    engine.solve_tetsnh_kernel=old_kernel
    atomic_json(out/'result.json',dict(ok=True,rows=results,angle=bone_angle(physics),steps_per_condition=args.max_steps,
        source=str(root),source_state_sha256=hashlib.sha256((root/'a0.npz').read_bytes()).hexdigest(),
        common_seed_exact=True,seed_pprev=('Resume full saved fields at10' if resume_root else 'Reset to seed positions for BOTH conditions'),
        changes=([] if control else ['SNH balanced formula'])+['native colored GS','lambda retained within substep',
                 'hard pins stopped in constraint inverse masses']+(['Millard k sweep, see sweep-plan.json'] if sweep else ['Millard k1 active law'] if args.snh_millard else ['original anisoARAP k1e8 ratio0.6'])+
                 ([f'signed V0 preservation, bulk={volume_bulk:g}Pa'] if volume_bulk else []),
        one_factor_ablation=bool(sweep),convergence_requested=False,geometry_accepted=False,
        millard_coefficients=sweep,common_passive_reuse=reused_passive,
        passive_origin=passive_origin,
        resumed_states=resume_checks,
        soft_bindings_enabled=bool(args.soft_bindings),soft_ties=len(soft_ids),
        multigrid=False,elapsed_s=time.perf_counter()-begin))


def review(args):
    import shutil
    from rlmuscle_bicep_volume import review as volume_review
    root=args.input.resolve()
    render_links=False
    sweep_review=(root/'sweep-plan.json').exists()
    if sweep_review:
        plan=json.loads((root/'sweep-plan.json').read_text())
        data=json.loads((root/'result.json').read_text())
        checks=json.loads((root/'sweep-coefficient-checks.json').read_text())
        total_steps=data['steps_per_condition']
        assert total_steps==plan['steps_per_condition'] and data['one_factor_ablation']
        assert data['millard_coefficients']==plan['coefficients']
        expected=([1.] if plan.get('passive_computed_once',True) else [])+plan['coefficients']
        assert [c['k'] for c in checks['checks']]==expected
        if plan.get('passive_reused_from'):
            reuse=json.loads((root/'passive-reuse-check.json').read_text())
            assert reuse['ok'] and reuse['settings_and_static_fields_verified']
            assert hashlib.sha256(Path(reuse['source']).read_bytes()).hexdigest()==reuse['sha256']
        common=root/'common-passive-a0.npz';common_sha=hashlib.sha256(common.read_bytes()).hexdigest()
        reference=np.load(common)
        rest=reference['rest'].astype(float);cells=reference['tets'];red=(reference['tendonmask'][cells]==0).all(1)
        rm=rest[cells];dm=np.transpose(rm[:,:3]-rm[:,3:4],(0,2,1))
        inv=np.linalg.inv(dm);weights=abs(np.linalg.det(dm))
        provenance=[];shape_checks=[]
        for row in data['rows']:
            path=root/f"{row['case']}-a{row['activation']:g}.npz"
            with np.load(path) as s:
                assert int(s['macro_step'])==total_steps
                if row['activation']==1:assert float(s['millard_stiffness'])==row['millard_k']
                else:assert hashlib.sha256(path.read_bytes()).hexdigest()==common_sha
                for key in ('rest','tets','bones','tendonmask','hard_ids','targets','fibers','soft_ids'):
                    np.testing.assert_array_equal(s[key],reference[key])
                q=s['positions'][cells].astype(float)
                F=np.transpose(q[:,:3]-q[:,3:4],(0,2,1))@inv
                J=np.linalg.det(F)
                fiber=np.linalg.norm(np.einsum('tij,tj->ti',F,s['fibers']),axis=1)
                mean_fiber=float(np.average(fiber[red],weights=weights[red]))
                mean_J=float(np.average(J[red],weights=weights[red]))
                np.testing.assert_allclose(mean_fiber,row['regions']['pure_red']['mean_fiber_stretch'],rtol=1e-7)
                np.testing.assert_allclose(mean_J,row['regions']['pure_red']['signed_volume_ratio'],rtol=1e-7,atol=1e-12)
                delta=np.linalg.norm(s['positions'].astype(float)-reference['positions'],axis=1)*1000
                shape_checks.append(dict(case=row['case'],activation=row['activation'],
                    red_signed_volume_ratio=mean_J,
                    red_absolute_volume_ratio=float(np.average(abs(J[red]),weights=weights[red])),
                    red_fiber_stretch=mean_fiber,red_inverted=int((J[red]<=0).sum()),
                    displacement_from_common_passive_mm=dict(rms=float(np.sqrt(np.mean(delta**2))),max=float(delta.max()))))
            provenance.append(dict(file=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                activation=row['activation'],millard_k=row['millard_k'],
                reused_common_passive=row['activation']==0))
        for c in checks['checks']:
            assert c['passive_rows_unchanged'] and c['native_stiffness_min']==c['native_stiffness_max']==c['k']
            graph=json.loads(Path(c['graph_check']).read_text())
            assert graph['ok'] and graph['whole_substep_actual_pose']
        if plan.get('resumed_from'):
            resumed=json.loads((root/'resume-check.json').read_text())
            assert resumed['ok'] and len(resumed['states'])==len(plan['coefficients'])
            for state in resumed['states']:
                assert state['restore_bit_exact'] and state['computed_steps']==total_steps-state['start_step']
                assert hashlib.sha256(Path(state['source']).read_bytes()).hexdigest()==state['sha256']
        atomic_json(args.output/'paired-native-check.json',dict(ok=True,states=provenance,
            actual_steps_per_condition=total_steps,actual_native_coefficients_verified=True,
            each_coefficient_graph_verified=True,common_passive_sha256=common_sha,
            passive_origin=data.get('passive_origin'),
            resumed_states=data.get('resumed_states'),
            shape_checks=shape_checks,
            signed_volume_note='If cells invert, signed volumes can cancel; absolute volume also recorded. Neither accepts geometry.',
            solver_rerun=False,geometry_accepted=False))
        args.show_soft_links=False
    if (root/'index.json').exists():
        index=json.loads((root/'index.json').read_text())
        roots=[Path(p) for p in index['roots']]
        args.show_soft_links=index.get('show_soft_links',True)
        args.review_theme=index.get('review_theme','light')
        args.state_labels=index.get('state_labels',{})
        render_links=index.get('also_render_soft_links',False)
        case_filter=set(index.get('cases',[]))
        combined=args.output/'native-input';combined.mkdir()
        rows=[];provenance=[];seed_sha=None;steps=None;passive_signatures=[];fiber_laws=[];bindings=[]
        for folder in roots:
            data=json.loads((folder/'result.json').read_text())
            settings=json.loads((folder/'material-settings.json').read_text())
            passive_signatures.append({key:settings[key] for key in ('passive','mu_pa','lambda_pa','volume_bulk_pa')})
            fiber_laws.append(settings['active'])
            bindings.append(dict(count=settings['soft_ties'],
                stiffness=settings.get('soft_bone_stiffness',0. if settings['soft_ties']==0 else None)))
            if seed_sha is None:seed_sha=data['source_state_sha256'];steps=data['steps_per_condition']
            assert seed_sha==data['source_state_sha256'] and steps==data['steps_per_condition']
            selected_rows=[r for r in data['rows'] if not case_filter or r['case'] in case_filter]
            assert selected_rows,'No requested cases in '+str(folder)
            for row in selected_rows:
                filename=f"{row['case']}-a{row['activation']:g}.npz"
                shutil.copyfile(folder/filename,combined/filename)
                provenance.append(dict(file=filename,source=str(folder/filename),
                    sha256=hashlib.sha256((folder/filename).read_bytes()).hexdigest()))
            rows+=selected_rows
        if case_filter:assert set(r['case'] for r in rows)==case_filter
        atomic_json(combined/'result.json',dict(rows=rows,steps_per_condition=steps,source_state_sha256=seed_sha))
        atomic_json(args.output/'provenance.json',dict(states=provenance,solver_rerun=False,
            source_particles_changed=False,passive_material_settings=passive_signatures,
            isotropic_and_volume_settings_equal=all(s==passive_signatures[0] for s in passive_signatures[1:]),
            fiber_laws=fiber_laws,
            soft_binding_settings=bindings,
            passive_stiffness_not_calibrated_equal=(any(s!=passive_signatures[0] for s in passive_signatures[1:])
                or any(s!=fiber_laws[0] for s in fiber_laws[1:]))))
        args.input=combined
    args.review_title_override=(f'Fixed 90deg | {total_steps} total steps per state | Millard k sweep; ARAP/Volume/BC unchanged'
        if sweep_review else 'Fixed 90deg | saved attachment sets | colored GS + accumulated multipliers')
    if (root/'index.json').exists():
        args.review_title_override=index.get('review_title',args.review_title_override)
    volume_review(args)
    if render_links:
        links=args.output/'with-soft-links';links.mkdir()
        volume_review(SimpleNamespace(input=args.input,output=links,show_soft_links=True,
            review_theme=getattr(args,'review_theme','light'),state_labels=getattr(args,'state_labels',{}),
            review_title_override=args.review_title_override+' | attachment overlay'))
    import matplotlib.pyplot as plt
    from muscle.fiber.millard import MillardCurves
    curve=MillardCurves().fl;x=np.linspace(.4,1.6,241);fl=np.asarray(curve.eval(x))
    numerical=(curve.eval_integral(x+1e-6)-curve.eval_integral(x-1e-6))/2e-6
    np.testing.assert_allclose(numerical,fl,atol=1e-5,rtol=1e-4)
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
    for ax,m in zip(axes,(0.,.89)):
        for a in (0.,.5,1.):ax.plot(x,300*a*(1-m)*fl,label=f'a={a:g}')
        ax.set(xlabel='Local fiber stretch / rest',ylabel='Active stress, kPa',title=f'tendonmask={m:g}',ylim=(-5,310))
        ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Millard FE: unit gain k=1; sweep gain multiplies active stress' if sweep_review
                 else 'Millard FE: activation scales stress; no prescribed target length')
    fig.tight_layout();fig.savefig(args.output/'millard-force-length.png',dpi=150);plt.close(fig)
    atomic_json(args.output/'curve-check.json',dict(ok=True,energy_derivative_matches_force=True,
        force_velocity_enabled=False,passive_fpe_enabled=False,solver_rerun=False))
