"""Export named right-arm display surfaces, then stream an unchanged Warp solver."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from rlmuscle_stream import StateStream, atomic_json, read_json
from rlmuscle_worker import tet_jacobians


def ue_points(points, center):
    return np.ascontiguousarray((points[:, [0, 2, 1]] - center) * 100, dtype='<f4')


def crop_rest(source, output, tet_ids, vertex_ids):
    """Retain whole named volumes and every authored point field; no remeshing."""
    from muscle.util.geo_io import GeoFile
    path = source / 'data/humanV2/model/muscle/restpos.geo'
    raw = json.loads(path.read_text())
    def pairs(value): return dict(zip(value[::2], value[1::2]))
    def put(value, key, item): value[value.index(key)+1] = item
    root = pairs(raw)
    original = GeoFile(str(path))
    original_tets = original.tet_indices
    remap = np.full(len(original.positions), -1, np.int32)
    remap[vertex_ids] = np.arange(len(vertex_ids))
    cropped = remap[original_tets[tet_ids]]
    for key, value in (('pointcount', len(vertex_ids)), ('vertexcount', cropped.size), ('primitivecount', len(cropped))):
        put(raw, key, value)
    put(pairs(root['topology'])['pointref'], 'indices', cropped.ravel().tolist())
    attrs = pairs(root['attributes'])
    for entry in attrs['pointattributes']:
        data = pairs(entry[1]); values = data['values']; key = values[4]
        array = np.asarray(values[5])
        put(values, key, array[:, vertex_ids].tolist() if array.shape[0] == 1 else array[vertex_ids].tolist())
    for entry in attrs['primitiveattributes']:
        data = pairs(entry[1])
        if 'indices' in data:
            array = np.asarray(pairs(data['indices'])['arrays']).ravel()[tet_ids]
            put(data['indices'], 'arrays', [array.tolist()])
        else:
            raise RuntimeError('Unexpected primitive attribute layout')
    put(root['primitives'][0][1], 'nprimitives', len(cropped))
    for entry in root.get('pointgroups', []):
        name = pairs(entry[0])['name']
        selected = remap[original.point_group(name)]
        put(entry[1], 'selection', ['ordered', selected[selected >= 0].tolist()])
    derived = output / 'right-arm-rest.geo'
    derived.write_text(json.dumps(raw))
    check = GeoFile(str(derived))
    np.testing.assert_array_equal(check.positions, original.positions[vertex_ids])
    np.testing.assert_array_equal(check.tet_indices, cropped)
    for name in original._attrs:
        np.testing.assert_array_equal(check.point_attr(name), original.point_attr(name)[vertex_ids])
    def volume(tets):
        p = original.positions[tets].astype(float)
        return np.abs(np.linalg.det(np.stack([p[:, i]-p[:, 3] for i in range(3)], axis=-1))).sum()/6
    ratio = volume(original_tets[tet_ids])/volume(original_tets)
    report = dict(vertices=len(vertex_ids), tets=len(cropped), mass_fraction=ratio,
                  no_cut_tets=True, point_attributes_exact=list(original._attrs), materials_changed=False,
                  whole_components=True, new_attachment_brushes=False)
    atomic_json(output / 'arm-crop.json', report)
    return report


def export(args):
    from muscle.util.geo_io import GeoFile
    args.output.mkdir(parents=True, exist_ok=True)
    data = np.load(args.input / 'topology.npz')
    names = data['muscle_names'].tolist()
    explicit = {'R_anconeus', 'R_bicepsBrachialis', 'R_brachialis', 'R_brachioradialis',
                'R_coracobrachialis', 'R_extensorDigitorum', 'R_flexorDigitorumPollicisLongus',
                'R_palmarisLongus', 'R_pronatorTeres', 'R_supinator'}
    selected = [i for i, name in enumerate(names) if name in explicit or
                (name.startswith('R_') and any(w in name.lower() for w in
                 ('triceps', 'deltoid', 'carpi', 'pollicis')))]
    if getattr(args,'muscle_names',None):
        selected=[names.index(name) for name in args.muscle_names]
    tets = data['tets']
    sections, ids = [], []
    # Keep whole components; orient each boundary against its owning opposite tet vertex.
    for mid in selected:
        cells = tets[data['muscle_ids'] == mid]
        faces = np.concatenate([cells[:, order] for order in ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))])
        opposite = np.concatenate([cells[:, i] for i in range(4)])
        _, inverse, counts = np.unique(np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True)
        boundary = counts[inverse] == 1
        faces, opposite = faces[boundary], opposite[boundary]
        p = data['rest'][:, [0, 2, 1]]
        inside = np.einsum('ij,ij->i', np.cross(p[faces[:, 1]]-p[faces[:, 0]],
                           p[faces[:, 2]]-p[faces[:, 0]]), p[opposite]-p[faces[:, 0]]) > 0
        faces[inside] = faces[inside][:, [0, 2, 1]]
        used, local = np.unique(faces, return_inverse=True)
        sections.append(dict(name=names[mid], offset=sum(map(len, ids)), count=len(used),
                             triangles=local.reshape(-1, 3).ravel().tolist(),
                             biceps=names[mid] == 'R_bicepsBrachialis'))
        ids.append(used)
    vertex_ids = np.concatenate(ids)
    arm_tet_ids = np.flatnonzero(np.isin(data['muscle_ids'], selected))
    arm_vertex_ids = np.unique(tets[arm_tet_ids])
    other_tets = tets[~np.isin(data['muscle_ids'], selected)]
    if np.intersect1d(arm_vertex_ids, np.unique(other_tets)).size:
        raise RuntimeError('Selected volumes share particles with removed tissue')
    crop_rest(args.source, args.output, arm_tet_ids, arm_vertex_ids)
    np.save(args.output / 'arm-tet-ids.npy', arm_tet_ids)
    np.save(args.output / 'arm-vertex-ids.npy', arm_vertex_ids)
    bones = GeoFile(str(args.source / 'data/humanV2/model/bone/bone_1.geo'))
    bone_names, bone_ids = bones.prim_attr_strings('muscle_id'), bones.prim_attr('muscle_id')
    bone_faces = np.load(args.input / 'bone-triangles.npy')
    selected_bones = [i for i, name in enumerate(bone_names) if name.startswith('R_') and
                      any(w in name for w in ('humerus', 'ulna', 'radius', 'scapula', 'clavicle',
                                             'wrist', 'metacarpal', 'finger'))]
    bp = bones.positions[:, [0, 2, 1]]
    oriented = []
    for bid in selected_bones:
        faces = bone_faces[bone_ids == bid].copy()
        c = bp[np.unique(faces)].mean(0)
        q = bp[faces] - c
        volume = np.einsum('ij,ij->i', q[:, 0], np.cross(q[:, 1], q[:, 2])).sum()
        if volume < 0:
            faces = faces[:, [0, 2, 1]]
        oriented.append(faces)
    bone_used, bone_local = np.unique(np.concatenate(oriented), return_inverse=True)
    framing = np.concatenate((data['rest'][vertex_ids][:, [0, 2, 1]], bp[bone_used]))
    center = (framing.min(0) + framing.max(0)) / 2
    biceps_center = data['rest'][ids[[names[i] for i in selected].index('R_bicepsBrachialis')]].mean(0)[[0, 2, 1]]
    humerus_center = bp[np.unique(bone_faces[bone_ids == bone_names.index('R_humerus')])].mean(0)
    front = biceps_center - humerus_center
    scene = dict(version=1, sections=sections, vertices=ue_points(data['rest'][vertex_ids], center).tolist(),
                 bones=dict(vertices=ue_points(bones.positions[bone_used], center).tolist(),
                            triangles=bone_local.ravel().tolist(), names=[bone_names[i] for i in selected_bones]),
                 muscles=[names[i] for i in selected], center_m=center.tolist(),
                 solver_mesh_modified=False, display_only_crop=True,
                 front=front.tolist(), source_commit='4958a494a2b04337a5fcc89bb2602091169cc227')
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / 'vertex-ids.npy', vertex_ids)
    np.save(args.output / 'bone-vertex-ids.npy', bone_used)
    scene['moving_bones'] = args.bone_motion
    scene['stream_vertices'] = len(vertex_ids)+(len(bone_used) if args.bone_motion else 0)
    atomic_json(args.output / 'scene.json', scene)
    print(json.dumps(dict(vertices=len(vertex_ids), triangles=sum(len(s['triangles'])//3 for s in sections),
                          muscles=len(sections), bone_vertices=len(bone_used))), flush=True)


def worker(args):
    import warp as wp
    from example.humanV2_fiber import build_fiber_config
    from example.humanV2 import build_humanV2_sim
    args.inter_muscle_links=getattr(args,'inter_muscle_links',False)
    args.source_motion=getattr(args,'source_motion',False)
    args.mujoco=getattr(args,'mujoco',False)
    wp.config.kernel_cache_dir = str(Path(__file__).resolve().parents[1] / '.cache/rlmuscle/warp-kernels')
    cfg = build_fiber_config('data/humanV2/config/humanV2.json', 'R_bicepsBrachialis')
    if getattr(args,'snh_stand',False):
        cfg['constraints'].append(dict(type='snh',name='snh',mu=args.snh_mu,lam=args.snh_lam,dampingratio=0.))
    if getattr(args,'volume_stiffness',0) or getattr(args,'bulk_modulus',0):
        cfg['constraints'].append(dict(type='volume',name='volume',stiffness=float(getattr(args,'volume_stiffness',0) or 1),
            dampingratio=float(getattr(args,'volume_damping',.1))))
        cfg['myo_volume_trial']=float(getattr(args,'volume_stiffness',0))
        cfg['myo_bulk_trial']=float(getattr(args,'bulk_modulus',0))
    if args.soft_bindings:
        # The static contraction example disables belly ties. Restore the
        # original moving-body baseline without changing tendon pins/fibers.
        baseline=json.loads((args.source/'data/humanV2/config/humanV2.json').read_text())
        original=next(c for c in baseline['constraints'] if c.get('name')=='belly_attach')
        belly=next(c for c in cfg['constraints'] if c.get('name')=='belly_attach')
        stiffness=getattr(args,'soft_bone_stiffness',None)
        if stiffness is None:stiffness=original['stiffness']
        if not 0<float(stiffness)<float('inf'):raise ValueError('Soft bone stiffness must be finite and positive')
        belly.update(enable=True,stiffness=float(stiffness),dampingratio=original.get('dampingratio',0.))
    elif getattr(args,'snh_stand',False):
        # Explicit study control: omit ATTACH rows rather than retaining K=0 rows.
        belly=next(c for c in cfg['constraints'] if c.get('name')=='belly_attach')
        belly.update(enable=False,stiffness=0.)
    cfg['myo_soft_bone_bindings']=bool(args.soft_bindings)
    cfg['myo_inter_muscle_links']=bool(args.inter_muscle_links)
    cfg['myo_isolated_elbow_motion']=bool(args.bone_motion and not args.source_motion and not args.mujoco)
    cfg['myo_live_mujoco']=bool(args.mujoco)
    cfg['quasi_static'] = args.quasistatic
    cfg['demo']['no_export'] = True
    cfg['demo']['collision']['enabled'] = args.contacts in ('bone','both')
    cfg['demo']['collision']['static_bone'] = not args.bone_motion
    cfg['demo']['self_collision'] = dict(method='intermuscle' if args.contacts in ('inter','both') else 'none',
        iters=1,stride=1,refit_stride=1,offset=.0001,push_cap=.0005)
    if args.multigrid:
        cage = Path(__file__).resolve().parents[1]/'.cache/rlmuscle/right-arm-cage.npz'
        if not cage.exists(): raise RuntimeError('Prepare and validate the arm Multigrid cage first')
        cfg.update(use_multigrid=True,coarse_npz_path=str(cage),mg_mode='hpbd',mg_coarse_sync_state=True)
    arm_ids = np.load(args.output / 'arm-vertex-ids.npy') if args.arm_only else None
    arm_tets = np.load(args.output / 'arm-tet-ids.npy') if args.arm_only else None
    if args.arm_only:
        crop = json.loads((args.output / 'arm-crop.json').read_text())
        cfg['rest_path'] = str(args.output / 'right-arm-rest.geo')
        cfg['total_mass'] *= crop['mass_fraction']  # Preserve original density and vertex masses.
    if args.multigrid:
        from rlmuscle_study import validate_cage
        validate_cage(cfg['rest_path'])
    atomic_json(args.output / 'effective-config.json', cfg)
    sim = build_humanV2_sim(cfg)
    if args.multigrid:
        # The frozen inflated cage has unsupported/rank-deficient columns.
        # Use the rigid-invariance-tested affine completion, not R(rest)=0
        # on invisible corners. Upstream files and fine physics stay unchanged.
        from rlmuscle_mg_study import affine_transfer
        affine_transfer(sim,args)
    if getattr(args,'bulk_modulus',0):
        from muscle.defs import ConstraintType
        rows=sim.c_type.numpy()==ConstraintType.TETVOLUME
        values=sim.c_stiffness.numpy();volumes=np.abs(sim.c_restlength.numpy()[rows])
        values[rows]=args.bulk_modulus/volumes
        sim.c_stiffness.assign(values)
        atomic_json(args.output/'volume-calibration.json',dict(bulk_pa=args.bulk_modulus,
            constraints=int(rows.sum()),minimum_K=float(values[rows].min()),maximum_K=float(values[rows].max()),
            energy='0.5 * bulk / abs(rest volume) * (V - V0)^2',source_kernel_unchanged=True))
    stand_source=None
    physics=None
    if args.mujoco:
        from rlmuscle_mujoco import PhysicalArm,PhysicalBoneSource
        physics=PhysicalArm()
        np.testing.assert_array_equal(sim._bone_source.positions(1),physics.registration['rest'])
        from dataclasses import asdict
        atomic_json(args.output/'physics-calibration.json',dict(mujoco_version=__import__('mujoco').mj_versionString(),
            timestep_s=physics.dt,model=physics.config,muscle_parameters=[asdict(m.params) for m in physics.muscles],
            force_provenance='Existing MyoArm six muscle parameters; fiber/slack lengths follow transferred/source native path ratio at reference',
            activation_mapping='BIClong/BICshort force-weighted into one source biceps volume; other four named groups direct'))
        stand_source=PhysicalBoneSource(physics)
        sim._bone_source=stand_source
        sim._bone_pos_stack={}
    elif args.bone_motion and not args.source_motion:
        from muscle.util.geo_io import GeoFile
        from rlmuscle_arm_stand import ElbowStandSource
        stand_source=ElbowStandSource(sim._bone_source,GeoFile(str(args.source/'data/humanV2/model/bone/bone_1.geo')))
        sim._bone_source=stand_source
        sim._bone_pos_stack={1:stand_source.positions(1)}
    from muscle.defs import ConstraintType
    soft_rows=sim.c_type.numpy()==ConstraintType.ATTACH
    soft_values=sim.c_stiffness.numpy()[soft_rows]
    soft_count=int((soft_values>0).sum())
    if args.soft_bindings and (soft_count==0 or sim.pin_attach_stiffness<=0):
        raise RuntimeError('Soft bone bindings requested but native constraints are inactive')
    if args.soft_bindings:
        np.testing.assert_array_equal(soft_values,np.full(len(soft_values),sim.pin_attach_stiffness,np.float32))
    driver = None
    if args.contacts!='none' or args.bone_motion:
        from example.humanV2 import HumanV2
        original_inv_mass = sim.inv_mass
        contact_mass = original_inv_mass.numpy()
        contact_mass[sim._pin_pts_np[sim.pin_active.numpy().astype(bool)]] = 0
        sim.inv_mass = wp.array(contact_mass,dtype=wp.float32,device=sim._device)
        try: driver = HumanV2(sim,cfg)
        finally: sim.inv_mass = original_inv_mass
        if stand_source is not None:
            driver.collider.source=stand_source
            driver.collider._bone_stack={1:stand_source.positions(1)}
    closed_contact=None
    if getattr(args,'closed_bones',False):
        from rlmuscle_closed_bones import install
        closed_contact=install(sim,driver,args.source)
    link_report=dict(count=0)
    if args.inter_muscle_links:
        from rlmuscle_muscle_links import install_links
        if driver is not None:
            link_mesh=driver.collider.mesh
        else:
            source=sim._bone_source
            triangles=source.tris.reshape(-1,3)[:,[0,2,1]]
            link_mesh=wp.Mesh(points=wp.array(source.positions(1),dtype=wp.vec3,device=sim._device),
                indices=wp.array(triangles.ravel(),dtype=int,device=sim._device))
        link_report=install_links(sim,link_mesh,args.output)
    native_contacts = getattr(sim,'collision_solvers',[]) or []
    pin_ids = sim._pin_pts_np[sim.pin_active.numpy().astype(bool)]
    contact_masks = []
    for collider in native_contacts:
        inverse_mass = getattr(collider,'coll_inv_mass',getattr(collider,'inv_mass',None))
        if inverse_mass is not None:
            contact_masks.append(float(np.max(inverse_mass.numpy()[pin_ids])))
    if any(v!=0 for v in contact_masks): raise RuntimeError('Contact would move hard tendon pins')
    atomic_json(args.output/'solver-settings.json',dict(quasistatic=sim.quasi_static,multigrid=sim.use_multigrid,
        multigrid_operator='our affine nullspace completion + saved cage rest' if args.multigrid else None,
        contacts=[type(c).__name__ for c in native_contacts],contact_pin_inv_mass_max=contact_masks,
        moving_bones=args.bone_motion,soft_bone_bindings=bool(args.soft_bindings),
        soft_bone_constraints=soft_count,soft_bone_stiffness=float(sim.pin_attach_stiffness),
        soft_bone_stiffness_min=float(soft_values.min()) if len(soft_values) else None,
        soft_bone_stiffness_max=float(soft_values.max()) if len(soft_values) else None,
        inter_muscle_links=link_report['count'],source_motion=bool(args.source_motion),
        shoulder_and_fingers_locked=bool(stand_source is not None),live_mujoco=bool(physics is not None),
        closed_bone_contact=bool(closed_contact is not None),
        hard_tendon_pins=int(sim.pin_active.numpy().sum()),accepted_teacher=False))
    rest, tets = sim.positions_np().copy(), sim.tet_idx.numpy()
    expected = np.load(args.input / 'topology.npz')
    expected_rest, expected_tets = expected['rest'], expected['tets']
    if args.arm_only:
        inverse = np.full(len(expected_rest), -1, np.int32); inverse[arm_ids] = np.arange(len(arm_ids))
        expected_rest, expected_tets = expected_rest[arm_ids], inverse[expected_tets[arm_tets]]
    if not np.array_equal(tets, expected_tets) or not np.array_equal(rest, expected_rest):
        raise RuntimeError('Source solver topology/rest changed since display export')
    if args.arm_only:
        from muscle.util.geo_io import GeoFile
        original = GeoFile(str(args.source / 'data/humanV2/model/muscle/restpos.geo'))
        np.testing.assert_array_equal(sim.materialW_np, original.point_attr('materialW')[arm_ids].astype(np.float32))
        np.testing.assert_array_equal(sim.pin_active.numpy().astype(bool), original.point_attr('tendonmask')[arm_ids].astype(np.float32) > .9)
        atomic_json(args.output / 'arm-native-check.json', dict(ok=True, vertices=sim.NV, tets=sim.NT,
            hard_pins=int(sim.pin_active.numpy().sum()), original_fibers_exact=True, original_tendon_pins_exact=True,
            original_tet_vertex_positions_exact=True, density=sim._rest_density(), total_mass=cfg['total_mass'],
            collision_and_fascia_disabled_as_in_source_fiber_example=args.contacts=='none',
            contact_hard_pin_mask_applied=driver is not None))
    ids = np.load(args.output / 'vertex-ids.npy')
    if args.arm_only:
        ids = inverse[ids]
        if (ids < 0).any(): raise RuntimeError('Display boundary escaped the arm solver')
    scene = json.loads((args.output / 'scene.json').read_text())
    profile=getattr(args,'biceps_profile','original')
    if profile!='original':
        from rlmuscle_biceps_profile import install
        report=install(sim,driver,physics,args)
        settings=read_json(args.output/'solver-settings.json')
        settings['biceps_profile']=report
        atomic_json(args.output/'solver-settings.json',settings)
    if getattr(args,'snh_stand',False):
        from rlmuscle_bicep_snh import solve
        return solve(sim,driver,physics,args)
    if getattr(args,'bicep_volume',False):
        from rlmuscle_bicep_volume import solve
        return solve(sim,driver,physics,args)
    if getattr(args,'bicep_stand',False):
        from rlmuscle_bicep_stand import solve
        return solve(sim,driver,physics,args)
    if getattr(args,'offline_equilibrium',False):
        from rlmuscle_held_equilibrium import run
        return run(sim,driver,physics,args)
    if getattr(args,'activation_regression',False):
        from rlmuscle_activation_regression import run
        run(sim,driver,physics,args.output,args.source,args.max_steps)
        return
    if getattr(args,'held_elbow',False):
        from rlmuscle_elbow_audit import held_solve
        held_solve(sim,driver,physics,args.output,args.max_steps)
        return
    if getattr(args,'elbow_audit',False):
        from rlmuscle_elbow_audit import run
        run(sim,driver,physics,args.output,args.source)
        return
    if getattr(args,'activation_probe',False):
        from rlmuscle_activation_probe import run
        run(sim,driver,physics,args.output,args.max_steps)
        return
    mask = sim.tet_mask_for_muscles('R_bicepsBrachialis').astype(np.float32)
    physical_masks={group:sim.tet_mask_for_muscles(group).astype(np.float32)
        for group in physics.activation_by_group()} if physics is not None else {}
    stream = StateStream(args.output / 'state.bin', scene.get('stream_vertices',len(ids)))
    bone_ids = np.load(args.output/'bone-vertex-ids.npy')
    bone_frame, direction = 1, 1
    activation, step, sequence = 0., 0, -1
    from rlmuscle_live_schedule import LiveSchedule
    schedule=LiveSchedule();pause_sequence=None
    history = args.output / 'solver-frames.jsonl'
    try:
        with history.open('w') as log:
            while not (args.output / 'STOP').exists():
                command = read_json(args.output/'command.json')
                if command['sequence'] != sequence:
                    sequence = command['sequence']
                    previous_activation=activation
                    activation = float(command['activation'])
                    if not 0 <= activation <= 1:
                        raise ValueError('Invalid activation')
                    if physics is None:
                        if activation!=previous_activation:schedule.tissue_steps_at_pose=0
                        sim.set_fiber_activation(mask * activation)
                    else:physics.command(command)
                if command.get('stop'):
                    break
                if not schedule.should_step(command,step):
                    if pause_sequence!=sequence:
                        atomic_json(args.output/'solver-pause.json',dict(paused=True,step=step,command_sequence=sequence))
                        pause_sequence=sequence
                    time.sleep(.02)
                    continue
                pause_sequence=None
                started = time.perf_counter()
                physical_packet=None
                if physics is not None:
                    physical_packet,new_bone_frame=schedule.physical_packet(physics,float(cfg['delta_t']),command)
                    fiber=np.zeros(sim.NT,np.float32)
                    for group,value in physical_packet['activation_by_group'].items():fiber+=physical_masks[group]*value
                    sim.set_fiber_activation(fiber)
                    activation=physical_packet['activation_by_group']['R_bicepsBrachialis']
                    bone_frame=new_bone_frame
                    if schedule.physics_advanced:
                        sim._bone_pos_stack={};driver.collider._bone_stack={}
                elif args.bone_motion:
                    previous_frame=bone_frame
                    if command.get('motion_paused',False):
                        pass
                    elif command.get('animate',False):
                        bone_frame += direction
                        if bone_frame in (1,200): direction *= -1
                    else:
                        target = max(1,min(200,int(command.get('bone_frame',1))))
                        bone_frame += int(np.sign(target-bone_frame))
                    schedule.source_frame(previous_frame,bone_frame)
                (driver.step_frame if driver else sim.step_frame)(bone_frame)
                wp.synchronize()
                solve_ms = (time.perf_counter()-started)*1000
                current = sim.positions_np()
                quality = tet_jacobians(rest, current, tets)
                if not quality['finite']:
                    raise RuntimeError('Non-finite solver positions')
                step += 1
                schedule_state=schedule.tissue_completed(command)
                if step == 4:
                    np.save(args.output / 'solver-step-4.npy', current)
                display = ue_points(current[ids],np.array(scene['center_m']))
                if args.bone_motion:
                    display = np.concatenate((display,ue_points(driver.collider._cur_verts[bone_ids],np.array(scene['center_m']))))
                payload = display.tobytes()
                if physical_packet is not None:
                    if closed_contact is not None and (step==1 or step%20==0):
                        contact_stats=closed_contact.penetration_stats()
                    if closed_contact is not None:physical_packet['tissue_bone_contact']=dict(contact_stats,measured_step=step if step==1 or step%20==0 else (step//20)*20 or 1)
                    if scene.get('physical_bones'):
                        physical_packet['overlay_transform']=physics.overlay_transform(scene['center_m'])
                        native=physics.physical_bones()
                        physical_packet['physical_probes_cm']=[ue_points(native[group['probe_native_indices']],np.array(scene['center_m'])).tolist()
                            for group in scene['physical_bones']['groups']]
                    physical_packet.update(tissue_step=step,**schedule_state,
                        activation_transfer_max_error=float(np.max(np.abs(sim.activation.numpy()-fiber))),
                        bone_collider_max_error_m=float(np.max(np.abs(driver.collider.mesh.points.numpy()-physics.bones()))),
                        bone_guide_max_error_m=float(np.max(np.abs(sim._bone_mesh.points.numpy()-physics.bones()))))
                    if max(physical_packet['activation_transfer_max_error'],physical_packet['bone_collider_max_error_m'],physical_packet['bone_guide_max_error_m'])>1e-6:
                        raise RuntimeError('MuJoCo pose/activation transfer mismatch')
                    atomic_json(args.output/'physics-live.json',physical_packet)
                stream.publish(payload, step=step, activation=activation, solve_ms=solve_ms,
                               min_j=quality['min_j'], inverted=quality['inverted'],bone_frame=bone_frame)
                row = dict(step=step, activation=activation, solve_ms=solve_ms,
                           command_sequence=sequence,bone_frame=bone_frame, **quality,**schedule_state)
                if profile!='original':
                    from rlmuscle_biceps_profile import metrics,snapshot
                    row['biceps_profile']=metrics(sim,current)
                    if row['biceps_profile']['hard_error_mm']>1e-3:raise RuntimeError('Profile hard pin escaped')
                    if step in (1,10,20,50,100) or step==args.max_steps:
                        snapshot(sim,physics,args.output,step)
                log.write(json.dumps(row)+'\n'); log.flush()
                atomic_json(args.output / 'solver-live.json', row)
                if step % 10 == 0:
                    print(json.dumps(row), flush=True)
                if args.max_steps and step>=args.max_steps:
                    if stand_source is not None and physics is None:
                        from rlmuscle_arm_stand import rigid_fit
                        native=driver.collider.mesh.points.numpy()
                        fixed_error=float(np.max(np.abs(native[stand_source.fixed]-stand_source.rest[stand_source.fixed])))
                        rh,th=rigid_fit(stand_source.rest[stand_source.hand],native[stand_source.hand])
                        hand_error=float(np.linalg.norm(stand_source.rest[stand_source.hand].astype(float)@rh+th-native[stand_source.hand],axis=1).max())
                        atomic_json(args.output/'stand-native-readback.json',dict(bone_frame=bone_frame,
                            fixed_max_m=fixed_error,hand_rigid_max_m=hand_error,
                            collider_source_max_m=float(np.max(np.abs(native-stand_source.positions(bone_frame))))))
                    break
    finally:
        stream.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('export', 'worker'), required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arm-only', action='store_true')
    parser.add_argument('--quasistatic', action='store_true')
    parser.add_argument('--contacts', choices=('none','bone','inter','both'), default='none')
    parser.add_argument('--multigrid', action='store_true')
    parser.add_argument('--bone-motion', action='store_true')
    parser.add_argument('--mujoco',action='store_true')
    parser.add_argument('--closed-bones',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--soft-bindings', action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--soft-bone-stiffness',type=float,default=None,
                        help='Override enabled soft ties; omitted keeps the original author stiffness')
    parser.add_argument('--biceps-profile',choices=('original','aniso-volume'),default='original')
    parser.add_argument('--inter-muscle-links', action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--source-motion', action='store_true')
    parser.add_argument('--max-steps', type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.soft_bindings is None:args.soft_bindings=args.bone_motion
    if args.closed_bones is None:args.closed_bones=args.mujoco
    if args.inter_muscle_links is None:args.inter_muscle_links=args.arm_only
    args.source, args.input, args.output = [p.resolve() for p in (args.source, args.input, args.output)]
    sys.path.insert(0, str(args.source / 'src'))
    os.chdir(args.source)
    try:
        (export if args.mode == 'export' else worker)(args)
    except Exception:
        atomic_json(args.output / 'solver-error.json', dict(error=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
