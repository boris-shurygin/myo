"""Transfer the measured isolated biceps profile by original mesh IDs, without fitting."""
import hashlib
import json
from pathlib import Path

import numpy as np

from rlmuscle_stream import atomic_json

ROOT=Path(__file__).resolve().parents[1]
REFERENCE=ROOT/'.cache/rlmuscle/bicep90-arap-volume-aniso-soft1e2-01'


def decorate_scene(scene,output):
    ids=np.load(output/'vertex-ids.npy')
    source_ids=np.load(REFERENCE/'arm-vertex-ids.npy')
    ref=np.load(REFERENCE/'ARAP-Volume-aniso-soft100-a0.npz')
    for section in scene['sections']:
        if not section['biceps']:continue
        selected=ids[section['offset']:section['offset']+section['count']]
        local=np.searchsorted(source_ids,selected)
        np.testing.assert_array_equal(source_ids[local],selected)
        m=ref['tendonmask'][local]
        knots=np.array([0.,.445,.89,1.])
        rgb=np.array([[.788,.306,.282],[.933,.635,.227],[.133,.686,.620],[.133,.686,.620]])
        color=np.stack([np.interp(m,knots,rgb[:,i]) for i in range(3)],axis=1)
        color[m>.9]=[.27,.44,.75]
        color=np.where(color<=.04045,color/12.92,((color+.055)/1.055)**2.4)
        section['vertex_colors']=np.column_stack((color,np.ones(len(color)))).tolist()
        section['material_role']='BicepsMask'
    scene['biceps_palette']='Exact transferred point mask; vertex-color interpolation, not per-tet flat colors'
    scene['camera_prefer_biceps_front']=True
    return scene


def component_mapping(full_vertex_ids,full_tet_ids,full_rest,full_tets,vertex_ids,tet_ids,rest,tets):
    """Strict original-ID transport; reject missing, reordered or altered topology."""
    v=np.searchsorted(full_vertex_ids,vertex_ids)
    t=np.searchsorted(full_tet_ids,tet_ids)
    if np.any(v>=len(full_vertex_ids)) or np.any(t>=len(full_tet_ids)):
        raise ValueError('Biceps original IDs missing from full arm')
    np.testing.assert_array_equal(full_vertex_ids[v],vertex_ids)
    np.testing.assert_array_equal(full_tet_ids[t],tet_ids)
    np.testing.assert_array_equal(full_rest[v],rest)
    np.testing.assert_array_equal(full_tets[t],v[tets])
    return v,t


def install(sim,driver,physics,args):
    import warp as wp
    from muscle.defs import ConstraintType
    from rlmuscle_bicep_mask_trial import apply_mask
    from rlmuscle_bicep_snh import colored_accumulation,captured_fine

    if not args.arm_only or not args.quasistatic or args.multigrid or physics is None:
        raise ValueError('Biceps profile requires the full right arm, quasistatic, MG off')
    if not args.soft_bindings or sim.pin_attach_stiffness!=100.:
        raise ValueError('Transferred biceps profile requires enabled soft ties K100')
    state_path=REFERENCE/'ARAP-Volume-aniso-soft100-a0.npz'
    ref=np.load(state_path)
    v,t=component_mapping(np.load(args.output/'arm-vertex-ids.npy'),
        np.load(args.output/'arm-tet-ids.npy'),sim.pos0_np,sim.tet_np,
        np.load(REFERENCE/'arm-vertex-ids.npy'),np.load(REFERENCE/'arm-tet-ids.npy'),
        ref['rest'],ref['tets'])
    assert len(v)==1251 and len(t)==3938
    expected=sim.tet_mask_for_muscles('R_bicepsBrachialis').astype(bool)
    np.testing.assert_array_equal(np.flatnonzero(expected),t)
    hard=sim._pin_pts_np[sim.pin_active.numpy().astype(bool)]
    np.testing.assert_array_equal(np.intersect1d(v,hard),np.sort(v[ref['hard_ids']]))
    fibers=sim.v_fiber_np[sim.tet_np[t]].mean(1).astype(float)
    fibers/=np.linalg.norm(fibers,axis=1,keepdims=True)
    np.testing.assert_array_equal(fibers,ref['fibers'])
    rest=sim.pos0_np.copy();initial=sim.positions_np().copy()
    old_mask=sim.v_tendonmask_np.copy();new_mask=old_mask.copy();new_mask[v]=ref['tendonmask']
    untouched=np.ones(sim.NV,bool);untouched[v]=False
    np.testing.assert_array_equal(new_mask[untouched],old_mask[untouched])
    np.testing.assert_array_equal(new_mask>.9,old_mask>.9)
    apply_mask(sim,new_mask)

    # Native volume kernel; add rows ONLY for this biceps, not other muscles.
    assert not np.any(sim.c_type.numpy()==ConstraintType.TETVOLUME)
    volumes=sim.create_tet_volume_constraint(dict(stiffness=1.,dampingratio=0.))
    rows=[c for c in volumes if expected[c['tetid']]]
    assert len(rows)==len(t)
    for c in rows:c['stiffness']=1e7/abs(c['restlength'])
    sim._finalize_constraints(list(sim.raw_constraints)+rows)
    sim.use_volume=True
    setup=colored_accumulation(sim)
    stopped=sim.stopped.numpy();stopped[hard]=1;sim.stopped.assign(stopped)
    ctype=sim.c_type.numpy();tetid=sim.c_tetid.numpy();stiffness=sim.c_stiffness.numpy()
    for kind,k in ((ConstraintType.TETARAPSVD,1e6),(ConstraintType.TETARAPANISO,1e8)):
        active=(ctype==kind)&np.isin(tetid,t)
        assert active.sum()==len(t)
        np.testing.assert_array_equal(stiffness[active],np.full(len(t),k,np.float32))
    selected=ctype==ConstraintType.TETVOLUME
    np.testing.assert_array_equal(np.sort(tetid[selected]),t)
    np.testing.assert_allclose(stiffness[selected]*abs(sim.c_restlength.numpy()[selected]),1e7,rtol=1e-6)
    assert sim.contraction_ratio==.6 and sim.fiber_stiffness_scale==1.
    np.testing.assert_array_equal(sim.positions_np(),initial)
    np.testing.assert_array_equal(sim.pos0_np,rest)
    # Contact postpasses stay ordinary. Check pre+fine replay including m2m_L;
    # do not label this an independent verification of contact postpasses.
    graph_dir=args.output/'profile-graph';graph_dir.mkdir()
    captured_fine(sim,initial,graph_dir,check_post=False)
    np.testing.assert_array_equal(sim.positions_np(),initial)
    np.savez(args.output/'biceps-profile-map.npz',vertex_ids=v,tet_ids=t,
        original_mask=old_mask,modified_mask=new_mask,hard_ids=hard,
        biceps_hard_ids=v[ref['hard_ids']],original_vertex_ids=np.load(REFERENCE/'arm-vertex-ids.npy'))
    report=dict(ok=True,name='aniso-volume',reference=str(state_path),
        reference_sha256=hashlib.sha256(state_path.read_bytes()).hexdigest(),
        biceps_vertices=len(v),biceps_tets=len(t),biceps_hard_pins=len(ref['hard_ids']),
        hard_pins_total=len(hard),soft_bone_stiffness=100.,arap_k=1e6,aniso_k=1e8,
        contraction_ratio=.6,bulk_pa=1e7,volume_tets=len(t),volume_on_other_muscles=False,
        rest_topology_fibers_exact=True,other_point_masks_unchanged=True,hard_membership_unchanged=True,
        initial_particles_unchanged=True,deformed_isolated_particles_transplanted=False,
        solver='full-arm colored GS; multipliers retained within substep; hard inverse masses zero',
        numerical_scheme_changed_for_all_muscles=True,graph='fine only; contact postpasses uncaptured',
        settings=setup,accepted_teacher=False)
    atomic_json(args.output/'biceps-profile.json',report)
    sim._myo_biceps_profile=dict(vertices=v,tets=t,reference=report)
    rm=sim.pos0_np[sim.tet_np[t]].astype(float)
    sim._myo_biceps_profile.update(inverse=np.linalg.inv(np.transpose(rm[:,:3]-rm[:,3:4],(0,2,1))),
        weight=abs(np.linalg.det(np.transpose(rm[:,:3]-rm[:,3:4],(0,2,1)))),fibers=fibers,
        red=(ref['tendonmask'][ref['tets']]==0).all(1),hard=hard)
    return report


def metrics(sim,positions):
    x=sim._myo_biceps_profile
    cells=sim.tet_np[x['tets']];p=positions[cells].astype(float)
    F=np.transpose(p[:,:3]-p[:,3:4],(0,2,1))@x['inverse']
    J=np.linalg.det(F);fiber=np.linalg.norm(np.einsum('tij,tj->ti',F,x['fibers']),axis=1)
    r=x['red'];w=x['weight']
    goals=np.empty_like(positions);goals[sim._pin_pts_np]=sim.target_pos.numpy()+sim.rest_offset.numpy()
    return dict(red_fiber_stretch=float(np.average(fiber[r],weights=w[r])),
        red_signed_volume_ratio=float(np.average(J[r],weights=w[r])),red_inverted=int((J[r]<=0).sum()),
        hard_error_mm=float(np.linalg.norm(positions[x['hard']]-goals[x['hard']],axis=1).max()*1000))


def snapshot(sim,physics,output,step):
    x=sim._myo_biceps_profile
    np.savez(output/f'profile-state-{step:05d}.npz',positions=sim.positions_np(),rest=sim.pos0_np,
        tets=sim.tet_np,bones=physics.bones(),tendonmask=sim.v_tendonmask_np,
        biceps_vertices=x['vertices'],biceps_tets=x['tets'],hard_ids=x['hard'],
        activation=sim.activation.numpy(),macro_step=step)


def smoke(args):
    from types import SimpleNamespace
    from rlmuscle_live import export,worker
    from rlmuscle_stream import StateStream,read_json
    export(SimpleNamespace(source=args.source,input=ROOT/'.cache/rlmuscle/fiber-02',
        output=args.output,bone_motion=True))
    scene=read_json(args.output/'scene.json')
    atomic_json(args.output/'command.json',dict(sequence=1,activation=0.,paused=False,stop=False,
        target_deg=90.,effort=1.,coactivation=0.,bone_frame=1,animate=False))
    stream=StateStream(args.output/'state.bin',scene['stream_vertices'],create=True);stream.close()
    worker(SimpleNamespace(source=args.source,input=ROOT/'.cache/rlmuscle/fiber-02',output=args.output,
        arm_only=True,quasistatic=True,contacts='both',multigrid=False,bone_motion=True,
        soft_bindings=True,soft_bone_stiffness=100.,inter_muscle_links=True,source_motion=False,
        mujoco=True,closed_bones=True,biceps_profile='aniso-volume',max_steps=args.frames))
    last=read_json(args.output/'solver-live.json');packet=read_json(args.output/'physics-live.json')
    assert last['step']==args.frames and packet['tissue_step']==args.frames
    assert last['biceps_profile']['hard_error_mm']<1e-3
    assert max(packet['activation_transfer_max_error'],packet['bone_collider_max_error_m'],
               packet['bone_guide_max_error_m'])<1e-6
    atomic_json(args.output/'smoke-check.json',dict(ok=True,step=last['step'],profile=last['biceps_profile'],
        physics=packet,source_geometry_unchanged=True,geometry_accepted=False))


def viewer_test_tick(args,game,stage,stage_step):
    """Finite real viewer check: actual MuJoCo isometric a0/a1 + owned keys."""
    import subprocess
    import sys
    from rlmuscle_stream import StateStream,read_json
    out=args.output;live=read_json(out/'viewer-live.json');state=live.get('last_state');p=live.get('physics')
    if not state or not p:return stage,stage_step
    if stage==0 and state['step']>=3:
        atomic_json(out/'test-control.json',dict(isometric=True,activation=0.,paused=False))
        return 1,state['step']
    if stage in (1,3):
        target=0. if stage==1 else 1.
        ready=(p['activation_by_group']['R_bicepsBrachialis']<.005 if target==0
               else p['activation_by_group']['R_bicepsBrachialis']>.99)
        if p.get('isometric') and ready and state['step']>=stage_step+(6 if target==0 else 10):
            atomic_json(out/'test-control.json',dict(paused=True));return stage+1,state['step']
    elif stage in (2,4):
        ack=out/'solver-pause.json'
        if not live.get('paused') or not ack.exists():return stage,stage_step
        if read_json(ack)['command_sequence']!=live['command_sequence']:return stage,stage_step
        packet=read_json(out/'physics-live.json')
        if packet['tissue_step']!=state['step']:return stage,stage_step
        scene=read_json(out/'scene.json');stream=StateStream(out/'state.bin',scene['stream_vertices'])
        try:sample=stream.read()
        finally:stream.close()
        if sample['step']!=state['step']:return stage,stage_step
        label='relaxed' if stage==2 else 'active'
        np.save(out/f'profile-{label}.npy',np.frombuffer(sample['payload'],dtype='<f4').reshape(-1,3))
        atomic_json(out/f'profile-{label}-physics.json',packet)
        subprocess.run([sys.executable,str(ROOT/'scripts/capture_emil_process_window.py'),
            '--pid',str(game.pid),'--output',str(out/f'profile-{label}.png')],check=True)
        if stage==2:
            atomic_json(out/'test-control.json',dict(paused=False,activation=1.));return 3,state['step']
        before=read_json(out/'profile-relaxed-physics.json')
        b=next(s for s in scene['sections'] if s['biceps']);start=b['offset'];end=start+b['count']
        delta=(np.load(out/'profile-active.npy')-np.load(out/'profile-relaxed.npy'))[start:end]*10
        drift=abs(packet['angle_deg']-before['angle_deg'])
        assert drift<.05 and packet['activation_transfer_max_error']<1e-6
        atomic_json(out/'profile-visible-check.json',dict(ok=True,actual_angle_deg=packet['angle_deg'],
            joint_drift_deg=drift,passive_activation=before['activation_by_group']['R_bicepsBrachialis'],
            active_activation=packet['activation_by_group']['R_bicepsBrachialis'],
            biceps_surface_rms_mm=float(np.sqrt(np.mean(np.sum(delta*delta,axis=1)))),
            biceps_surface_max_mm=float(np.linalg.norm(delta,axis=1).max()),geometry_accepted=False))
        atomic_json(out/'test-control.json',dict(paused=False,isometric=False));return 5,state['step']
    elif stage==5 and not live.get('paused') and state['step']>=stage_step+1:
        subprocess.run([sys.executable,str(ROOT/'scripts/check_rlmuscle_controls.py'),
            '--output',str(out),'--schedule'],check=True)
        atomic_json(out/'test-result.json',dict(ok=True,biceps_profile=read_json(out/'profile-visible-check.json'),
            keyboard=read_json(out/'keyboard-validation.json'),captures=['profile-relaxed.png','profile-active.png'],
            geometry_accepted=False))
        (out/'STOP').touch();return 6,state['step']
    return stage,stage_step


def prepare_replay(dataset,output):
    """Replay the two actual complete-arm payloads, with no new FEM/physics."""
    from rlmuscle_stream import read_json
    dataset=Path(dataset);output=Path(output)
    scene=read_json(dataset/'scene.json')
    vcheck=read_json(dataset/'profile-visible-check.json');assert vcheck['ok']
    trace={r['step']:r for r in map(json.loads,(dataset/'solver-frames.jsonl').read_text().splitlines())}
    frames={};rows=[];provenance={}
    for i,label in enumerate(('relaxed','active')):
        path=dataset/f'profile-{label}.npy';points=np.load(path)
        packet=read_json(dataset/f'profile-{label}-physics.json')
        row=trace[packet['tissue_step']]
        assert points.shape==(scene['stream_vertices'],3) and np.isfinite(points).all()
        frames[f'state_{i}']=points.copy()
        rows.append(dict(label=label,activation=packet['activation_by_group']['R_bicepsBrachialis'],
            min_j=row['min_j'],inverted=row['inverted'],step=packet['tissue_step']))
        provenance[label]=hashlib.sha256(path.read_bytes()).hexdigest()
    count=len(scene['vertices'])
    scene['vertices']=frames['state_0'][:count].tolist()
    scene['bones']['vertices']=frames['state_0'][count:].tolist()
    normal=np.array(scene['physics_model']['axis'])[[0,2,1]]
    if normal@np.array(scene['front'])<0:normal=-normal
    scene['front']=normal.tolist();scene['camera_pitch']=float(np.arcsin(normal[2]))
    scene.pop('physical_bones',None)
    scene['replay']=dict(kind='full_arm_profile',dataset=str(dataset.resolve()),steps=0,
        physical_angle_deg=vcheck['actual_angle_deg'],angle=dict(internal_angle_deg=180-vcheck['actual_angle_deg']),
        soft_bindings=True,hard_pins=2117,source_state_sha256=provenance,no_interpolation=True)
    np.savez(output/'replay-frames.npz',**frames)
    atomic_json(output/'replay-data.json',dict(rows=rows))
    atomic_json(output/'scene.json',scene)
    atomic_json(output/'replay-provenance.json',dict(ok=True,sources=provenance,
        source_scene=str(dataset/'scene.json'),solver_rerun=False,geometry_changed=False))
