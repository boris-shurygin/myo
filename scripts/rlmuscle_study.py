"""Guarded independent controls for RLMuscle contact, quasistatics, bones and MG."""

import importlib.util
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import warp as wp

from rlmuscle_stream import atomic_json
from rlmuscle_worker import tet_jacobians

ROOT = Path(__file__).resolve().parents[1]
RIG = ROOT/'.cache/unreal/rlmuscle-arm-final-01'
CAGE = ROOT/'.cache/rlmuscle/right-arm-cage.npz'


def validate_cage(rest_path, cage_path=CAGE):
    metadata=json.loads(cage_path.with_suffix('.json').read_text())
    if hashlib.sha256(Path(rest_path).read_bytes()).hexdigest()!=metadata['rest_sha256']:
        raise RuntimeError('Multigrid cage belongs to a different rest mesh')
    if hashlib.sha256(cage_path.read_bytes()).hexdigest()!=metadata['cage_sha256']:
        raise RuntimeError('Multigrid cage changed after transfer validation')
    return metadata


def tiny_geo(path, positions, tets, ids):
    point = [['name','P'], ['values',['size',3,'storage','fpreal32','tuples',positions.tolist()]]]
    muscle = [['name','muscle_id'], ['strings',['A','B'],'indices',['arrays',[ids.tolist()]]]]
    raw = ['pointcount',len(positions),'primitivecount',len(tets),'vertexcount',tets.size,
           'topology',['pointref',['indices',tets.ravel().tolist()]],
           'attributes',['pointattributes',[point],'primitiveattributes',[muscle]],
           'primitives',[[['type','Tetrahedron_run'],['startvertex',0,'nprimitives',len(tets)]]]]
    path.write_text(json.dumps(raw))


def contact_fixture(args):
    from muscle.collision.closest_point.intermuscle import InterMuscleCollider
    from example.humanV2 import AnimatedBoneMeshCollider
    a = np.array([[0,0,0],[.1,0,0],[0,.1,0],[0,0,.1]],np.float32)
    b = a + [.06,.01,.01]
    positions = np.concatenate((a,b)).astype(np.float32)
    tets = np.array([[0,1,2,3],[4,5,6,7]],np.int32)
    tiny_geo(args.output/'two-tets.geo',positions,tets,np.array([0,1]))
    sim = SimpleNamespace(_device='cuda:0', pos=wp.array(positions,dtype=wp.vec3),
        inv_mass=wp.array(np.array([0]*4+[1]*4,np.float32)),nsubsteps=1)
    inter = InterMuscleCollider(sim,str(args.output/'two-tets.geo'),contact_offset=.001,substep_stride=1)
    before = inter.inside_count()
    inter(); wp.synchronize()
    current = sim.pos.numpy()
    after = inter.inside_count()
    quality = tet_jacobians(positions,current,tets)
    fixed_error = float(np.max(np.abs(current[:4]-a)))
    assert before > 0 and after == 0 and fixed_error == 0 and quality['inverted']==0
    # Native bone surface path, same closed volume, one hard muscle particle.
    faces = np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]],np.int32)
    bone_source = SimpleNamespace(n_verts=4,tris=faces.ravel(),positions=lambda frame:a)
    bs = SimpleNamespace(_device='cuda:0',pos=wp.array(b.astype(np.float32),dtype=wp.vec3),
        inv_mass=wp.array(np.array([1,0,1,1],np.float32)),NV=4,nvm=4,start_frame=1)
    bone = AnimatedBoneMeshCollider(bs,bone_source,flip_winding=False,contact_offset=.001)
    bone_before = bone.inside_depth().copy()
    bone(); wp.synchronize()
    bone_after = bone.inside_depth().copy()
    assert bone_before[0]>0 and bone_after.max()<1e-7
    assert np.array_equal(bs.pos.numpy()[1],b.astype(np.float32)[1])
    atomic_json(args.output/'result.json',dict(ok=True,inter_before=before,inter_after=after,
        inter_quality=quality,hard_error_m=fixed_error,bone_depth_before_m=bone_before.tolist(),
        bone_depth_after_m=bone_after.tolist(),scope='One free closed-tet overlap against rigid closed tet; not full-arm acceptance'))


def cage(args):
    import pytetwild
    import types
    path = args.source/'tools/gen_coarse_cage.py'
    text = path.read_text()
    obsolete = 'from muscle.coupleOneWayGmg.solver import compute_barycentric_kernel'
    if text.count(obsolete)!=1: raise RuntimeError('Unexpected cage generator revision')
    module = types.ModuleType('upstream_cage'); module.__file__=str(path)
    # Original checkout lacks the imported legacy module. Execute an in-memory
    # derivative and replace that embedding operation; source files stay intact.
    exec(compile(text.replace(obsolete,''),str(path),'exec'),module.__dict__)
    def barycentric(query, vertices, tets):
        cells = vertices[tets].astype(float)
        inverse = np.linalg.inv(np.stack([cells[:,i]-cells[:,0] for i in (1,2,3)],axis=-1))
        ids, weights = [],[]
        for start in range(0,len(query),128):
            delta=query[start:start+128,None,:]-cells[None,:,0,:]
            bary=np.einsum('tij,ptj->pti',inverse,delta)
            w=np.concatenate((1-bary.sum(2,keepdims=True),bary),axis=2)
            chosen=w.min(2).argmax(1)
            ids.extend(chosen.tolist()); weights.extend(bary[np.arange(len(chosen)),chosen].tolist())
        return np.array(ids,np.int32),np.array(weights,np.float32)
    module._barycentric = barycentric
    # Same author surface-normal inflation and fTetWild parameters, Windows binding.
    def inflate(p,tets,amount,edge,epsilon):
        vertices,faces = module._oriented_surface(p,tets)
        normals = np.cross(vertices[faces[:,1]]-vertices[faces[:,0]], vertices[faces[:,2]]-vertices[faces[:,0]])
        vn = np.zeros_like(vertices)
        for i in range(3): np.add.at(vn,faces[:,i],normals)
        vn /= np.maximum(np.linalg.norm(vn,axis=1,keepdims=True),1e-12)
        inflated = vertices+vn*amount*np.linalg.norm(np.ptp(vertices,axis=0))
        out = pytetwild.tetrahedralize(inflated,faces,edge_length_fac=edge,epsilon=epsilon,
            coarsen=True,num_threads=6,quiet=True)
        print(json.dumps(dict(fine=len(p),coarse=len(out[0]),tets=len(out[1]))),flush=True)
        return np.asarray(out[0]),np.asarray(out[1],np.int32)
    module._muscle_cage_inflate = inflate
    candidate = CAGE.with_name('right-arm-cage.candidate.npz')
    sys.argv = ['gen_coarse_cage.py','--rest',str(RIG/'right-arm-rest.geo'),'--out',str(candidate)]
    module.main()
    from muscle.util.geo_io import GeoFile
    fine = GeoFile(str(RIG/'right-arm-rest.geo'))
    d = np.load(candidate)
    w = np.column_stack((1-d['uvw'].sum(1),d['uvw']))
    reconstructed = np.einsum('ni,nij->nj',w,d['coarse_pos'][d['coarse_tet'][d['cage_idx']]])
    maximum = float(np.linalg.norm(reconstructed-fine.positions,axis=1).max())
    good = ((w>=-1e-4)&(w<=1+1e-4)).all(1)
    vm = np.full(len(fine.positions),-1)
    for i in range(4): vm[fine.tet_indices[:,i]]=fine.prim_attr('muscle_id')
    wrong = int((d['coarse_muscle'][d['cage_idx']]!=vm).sum())
    report = dict(ok=bool(good.all() and maximum<1e-5 and wrong==0),coarse_vertices=len(d['coarse_pos']),
        coarse_tets=len(d['coarse_tet']),fine_vertices=len(w),contained=int(good.sum()),wrong_muscle=wrong,
        max_reconstruction_error_m=maximum,min_weight=float(w.min()),max_weight=float(w.max()),
        backend='pytetwild0.4.2/fTetWild; upstream inflate and Galerkin algorithm; our CPU containing-tet embedding replaces missing legacy import',fine_geometry_changed=False)
    atomic_json(args.output/'result.json',report)
    if not report['ok']: raise RuntimeError('Coarse transfer failed containment/identity checks')
    d.close(); candidate.replace(CAGE)
    atomic_json(CAGE.with_suffix('.json'),dict(**report,
        rest_sha256=hashlib.sha256((RIG/'right-arm-rest.geo').read_bytes()).hexdigest(),
        cage_sha256=hashlib.sha256(CAGE.read_bytes()).hexdigest()))


def config(variant):
    from example.humanV2_fiber import build_fiber_config
    cfg = build_fiber_config('data/humanV2/config/humanV2.json','R_bicepsBrachialis')
    cfg['rest_path'] = str(RIG/'right-arm-rest.geo')
    cfg['total_mass'] *= json.loads((RIG/'arm-crop.json').read_text())['mass_fraction']
    cfg['quasi_static'] = variant!='dynamic'
    cfg['demo']['no_export'] = True
    cfg['demo']['collision']['enabled'] = variant in ('bone','both','motion','motion-bone','motion-held')
    cfg['demo']['collision']['static_bone'] = not variant.startswith('motion')
    cfg['demo']['self_collision'] = dict(method='intermuscle' if variant in ('inter','both','motion') else 'none',
        iters=1,stride=1,refit_stride=1,offset=.0001,push_cap=.0005)
    if variant in ('mg','mg-sync'):
        if not CAGE.exists(): raise RuntimeError('Build and validate the arm cage first')
        validate_cage(cfg['rest_path'])
        cfg.update(use_multigrid=True,coarse_npz_path=str(CAGE),mg_mode='hpbd',
                   mg_coarse_sync_state=variant=='mg-sync')
    return cfg


def bone_audit(args):
    from muscle.util.geo_io import GeoFile
    from muscle.util.bone_source import GeoBoneSource
    source = GeoBoneSource(str(args.source/'data/humanV2/model/bone'))
    geo = GeoFile(str(args.source/'data/humanV2/model/bone/bone_1.geo'))
    names, mid = geo.prim_attr_strings('muscle_id'),geo.prim_attr('muscle_id')
    faces = source.tris.reshape(-1,3)
    selected = {name:np.unique(faces[mid==names.index(name)]) for name in ('R_humerus','R_ulna','R_radius')}
    rest = source.positions(1)
    rows=[]
    for frame in (1,20,40,60,80,100,120,140,160,180,200):
        pos = source.positions(frame)
        rotations, residuals = {},{}
        for name,ids in selected.items():
            a,b = rest[ids].astype(float),pos[ids].astype(float)
            ac,bc = a.mean(0),b.mean(0)
            u,_,vt=np.linalg.svd((a-ac).T@(b-bc)); r=u@vt
            if np.linalg.det(r)<0: u[:,-1]*=-1; r=u@vt
            rotations[name]=r
            residuals[name]=float(np.linalg.norm((a-ac)@r+bc-b,axis=1).max()*1000)
        relative=rotations['R_humerus']@rotations['R_ulna'].T
        angle=float(np.degrees(np.arccos(np.clip((np.trace(relative)-1)/2,-1,1))))
        ids=np.unique(np.concatenate(list(selected.values())))
        rows.append(dict(frame=frame,relative_forearm_rotation_deg=angle,
            bone_rigid_fit_max_mm=residuals,world_displacement_max_m=float(np.linalg.norm(pos[ids]-rest[ids],axis=1).max())))
    atomic_json(args.output/'result.json',dict(states=rows,
        note='Relative shaft rotation from per-bone Kabsch; not a calibrated anatomical elbow coordinate'))


def binding_audit(args):
    from example.humanV2 import build_humanV2_sim
    from muscle.util.geo_io import GeoFile
    cfg=config('quasi')
    sim=build_humanV2_sim(cfg)  # Build only: no FEM steps, no collider resolution.
    ids=np.load(RIG/'arm-vertex-ids.npy')
    base=args.source/'data/humanV2/model'
    cons=GeoFile(str(base/'cons/cons_1.geo'))
    bones=GeoFile(str(base/'bone/bone_1.geo'))
    source_faces=cons.point_attr('target_prim').astype(np.int32).ravel()[ids]
    actual_faces=sim._anchor_face.numpy()
    uv=sim._anchor_uv.numpy()
    tri=bones.positions[bones.tet_indices[actual_faces]]
    cp=(tri*np.column_stack((uv,1-uv.sum(1)))[:,:,None]).sum(1)
    difference=np.linalg.norm(cp-cons.target_pos[ids],axis=1)*1000
    hard=sim.pin_active.numpy().astype(bool)
    bone_names=bones.prim_attr('muscle_id')
    different_bone=bone_names[actual_faces]!=bone_names[source_faces]
    atomic_json(args.output/'result.json',dict(mode=sim.target_mode,vertices=len(ids),hard_pins=int(hard.sum()),
        face_ids_equal=int((source_faces==actual_faces).sum()),different_bone=int(different_bone.sum()),
        different_bone_hard=int(different_bone[hard].sum()),closest_point_difference_max_mm=float(difference.max()),
        closest_point_difference_p99_mm=float(np.quantile(difference,.99)),
        closest_point_difference_hard_max_mm=float(difference[hard].max()),
        scope='Runtime upstream nearest-surface construction vs shipped cons1 target_prim/uvw; no FEM steps; not anatomy validation'))


def follow_target_audit(args):
    from example.humanV2 import build_humanV2_sim
    sim=build_humanV2_sim(config('quasi'))
    rest,tets=sim.positions_np().copy(),sim.tet_idx.numpy()
    faces=sim._anchor_face.numpy();uv=sim._anchor_uv.numpy()
    np.savez(args.output/'bindings.npz',anchor_face=faces,anchor_uv=uv,
             local_offset=sim._local_offset.numpy(),pin_active=sim.pin_active.numpy())
    triangles=sim._bone_source.tris.reshape(-1,3)
    weights=np.column_stack((uv,1-uv.sum(1))).astype(float)
    def basis(points):
        # Warp mesh_eval_position(0,0)/(1,0)/(0,1) = corners2/0/1.
        p=points[triangles[faces]].astype(float)
        x=p[:,0]-p[:,2];x/=np.linalg.norm(x,axis=1,keepdims=True)
        z=np.cross(p[:,0]-p[:,2],p[:,1]-p[:,2]);z/=np.linalg.norm(z,axis=1,keepdims=True)
        y=np.cross(z,x)
        return (p*weights[:,:,None]).sum(1),np.stack((x,y,z),axis=-1)
    cp0,r0=basis(sim._bone_source.positions(1))
    local=np.einsum('nji,nj->ni',r0,rest-cp0)
    hard=sim.pin_active.numpy().astype(bool)
    rows=[]
    for frame in (1,2,4,8,11,20,40):
        sim.load_frame_targets(frame)
        target=sim.target_pos.numpy()+sim.rest_offset.numpy()
        cp,r=basis(sim._bone_source.positions(frame))
        expected=cp+np.einsum('nij,nj->ni',r,local)
        error=np.linalg.norm(target-expected,axis=1)*1000
        row=dict(frame=frame,native_vs_independent_max_mm=float(error.max()),
            native_vs_independent_hard_max_mm=float(error[hard].max()),
            target_displacement_max_mm=float(np.linalg.norm(target-rest,axis=1).max()*1000),
            fully_bound_target_quality=tet_jacobians(rest,target,tets))
        rows.append(row)
        np.savez(args.output/f'target-{frame:03d}.npz',positions=target)
    atomic_json(args.output/'result.json',dict(states=rows,
        native_target_rotation_checked=True,FEM_steps=0,
        scope='Native bone-follow targets compared to independent face-frame transport; fully-bound target is not a FEM solution'))


def solve(args):
    from example.humanV2 import build_humanV2_sim, HumanV2
    from muscle.collision.closest_point.intermuscle import InterMuscleCollider
    affine_mg=args.variant in ('mg-affine-motion','mg-affine-static')
    no_pins=args.variant.endswith('-nopins') or affine_mg
    variant = ('motion-free-soft' if args.variant=='mg-affine-motion' else 'quasi-soft') if affine_mg else args.variant.removesuffix('-nopins').removesuffix('-pins')
    passive = variant.endswith('-rest')
    soft = variant.endswith('-soft')
    variant = variant.removesuffix('-soft')
    cfg = config('mg-sync' if affine_mg else variant.removesuffix('-rest'))
    if affine_mg:
        cfg['demo']['collision']['static_bone']=not variant.startswith('motion')
        cfg['myo_mg_operator']='Affine nullspace completion + consistent saved cage rest; our experimental extension'
    if soft:
        original=json.loads((args.source/'data/humanV2/config/humanV2.json').read_text())
        stiffness=next(c['stiffness'] for c in original['constraints'] if c.get('name')=='belly_attach')
        for constraint in cfg['constraints']:
            if constraint.get('name')=='belly_attach': constraint['stiffness']=stiffness
        cfg['myo_belly_attach_restored_from_baseline']=stiffness
    if no_pins:
        for constraint in cfg['constraints']:
            if constraint.get('name')=='muscleToBonePin': constraint['region']='pinmask'
        cfg['myo_baseline_pinmask_without_authored_hard_pins']=True
    protect_pins = args.variant.endswith('-pins')
    cfg['myo_contact_pin_protection'] = protect_pins
    atomic_json(args.output/'effective-config.json',cfg)
    sim = build_humanV2_sim(cfg)
    if affine_mg:
        from rlmuscle_mg_study import affine_transfer
        affine_transfer(sim,args)
    original_inv_mass = sim.inv_mass
    if protect_pins:
        contact_mass = original_inv_mass.numpy()
        contact_mass[sim._pin_pts_np[sim.pin_active.numpy().astype(bool)]] = 0
        sim.inv_mass = wp.array(contact_mass,dtype=wp.float32,device=sim._device)
    try: driver = HumanV2(sim,cfg)
    finally: sim.inv_mass = original_inv_mass  # Material/integration masses unchanged.
    rest, tets = sim.positions_np().copy(),sim.tet_idx.numpy()
    mask = sim.tet_mask_for_muscles('R_bicepsBrachialis').astype(np.float32)
    # Independent collision meter is active even in no-resolution controls.
    meter = InterMuscleCollider(sim,cfg['rest_path'],substep_stride=1)
    pins = sim.pin_active.numpy().astype(bool)
    bone_geo = __import__('muscle.util.geo_io',fromlist=['GeoFile']).GeoFile(
        str(args.source/'data/humanV2/model/bone/bone_1.geo'))
    face_bones = bone_geo.prim_attr('muscle_id')[sim._anchor_face.numpy()[pins]]
    unique,counts = np.unique(face_bones,return_counts=True)
    atomic_json(args.output/'bindings.json',dict(hard_pins=int(pins.sum()),
        named_bone_counts={bone_geo.prim_attr_strings('muscle_id')[i]:int(n) for i,n in zip(unique,counts)}))
    previous, rows = rest.copy(),[]
    held_frame, stable, equilibria = 1, 0, []
    with (args.output/'frames.jsonl').open('w') as stream:
        for index in range(args.frames):
            # Fixed-pose activation controls; motion control stays passive.
            activation = (0. if index<20 else .4 if index<60 else 1. if index<100 else 0.) if not variant.startswith('motion') and not passive else 0.
            frame = held_frame if variant=='motion-held' else min(200,index+1) if variant.startswith('motion') else 1
            sim.set_fiber_activation(mask*activation)
            started = time.perf_counter(); driver.step_frame(frame); wp.synchronize()
            duration = time.perf_counter()-started
            current = sim.positions_np()
            quality = tet_jacobians(rest,current,tets)
            drift = float(np.linalg.norm(current-previous,axis=1).max())
            target = sim.target_pos.numpy()+sim.rest_offset.numpy()
            hard_error = float(np.max(np.linalg.norm(current[pins]-target[pins],axis=1),initial=0))
            belly_error=np.linalg.norm(current[~pins]-target[~pins],axis=1)*1000
            bd = driver.collider.inside_depth()
            md = meter.inside_depth()
            row = dict(step=index+1,bone_frame=frame,activation=activation,solve_ms=duration*1000,
                drift_mm=drift*1000,hard_error_mm=hard_error*1000,max_speed_m_s=float(np.linalg.norm(sim.vel.numpy(),axis=1).max()),
                belly_target_p50_mm=float(np.median(belly_error)),belly_target_p95_mm=float(np.quantile(belly_error,.95)),
                belly_target_max_mm=float(belly_error.max()),
                bone_inside=int((bd>1e-6).sum()),bone_max_depth_mm=float(bd.max()*1000),
                bone_free_inside=int((bd[~pins]>1e-6).sum()),bone_hard_inside=int((bd[pins]>1e-6).sum()),
                bone_free_max_depth_mm=float(bd[~pins].max()*1000),
                muscle_inside=int((md>1e-6).sum()),muscle_max_depth_mm=float(md.max()*1000),**quality)
            if affine_mg:row['native_coarse_inverted']=int(sim.count_coarse_inverted())
            rows.append(row); stream.write(json.dumps(row)+'\n'); stream.flush()
            if index%10==0 or index==args.frames-1 or (variant.startswith('motion') and frame in (2,4,8,11,20,40)):
                print(json.dumps(row),flush=True)
                np.savez(args.output/f'state-{index+1:03d}.npz',positions=current,bone_positions=driver.collider._cur_verts)
            previous = current.copy()
            if not quality['finite']: raise RuntimeError('Non-finite particles')
            if quality['inverted'] and variant not in ('dynamic','quasi'):
                np.savez(args.output/'first-inverted.npz',positions=current,bone_positions=driver.collider._cur_verts)
                break
            if variant=='motion-held':
                stable = stable+1 if drift<1e-5 else 0
                if stable>=5:
                    equilibria.append(dict(frame=frame,step=index+1,drift_mm=drift*1000))
                    held_frame=min(200,held_frame+1);stable=0
    atomic_json(args.output/'result.json',dict(variant=args.variant,steps=len(rows),requested_steps=args.frames,
        max_inverted=max(r['inverted'] for r in rows),min_j=min(r['min_j'] for r in rows),
        last=rows[-1],median_solve_ms=float(np.median([r['solve_ms'] for r in rows[1:]] or [rows[0]['solve_ms']])),
        displacement_equilibria=equilibria,active_mg=sim.use_multigrid,quasistatic=sim.quasi_static,accepted_teacher=False))


def run(args):
    if args.variant=='bicep90-duration-review':
        from review_rlmuscle_bicep_duration import run as duration_review
        return duration_review(args)
    if args.variant=='biceps-profile-smoke':
        from rlmuscle_biceps_profile import smoke
        return smoke(args)
    if args.variant=='bicep90-millard-duration-review':
        from review_rlmuscle_millard_duration import run as duration_review
        return duration_review(args)
    if args.variant in ('bicep90-snh','bicep90-snh-millard','bicep90-arap-accumulated',
                        'bicep90-arap-volume-millard','bicep90-arap-volume-millard-no-soft',
                        'bicep90-arap-volume-aniso-no-soft','bicep90-arap-volume-aniso-soft1e4',
                        'bicep90-arap-volume-aniso-soft1e2','bicep90-arap-volume-millard-soft1e2',
                        'bicep90-millard-sweep','bicep90-millard-small-sweep',
                        'bicep90-millard-mid-sweep','bicep90-millard-mid-continue','bicep90-snh-review'):
        from rlmuscle_bicep_snh import run as snh_run
        return snh_run(args)
    if args.variant in ('bicep90-volume','bicep90-volume-split','bicep90-volume-review'):
        from rlmuscle_bicep_volume import run as volume_run
        return volume_run(args)
    if args.variant in ('bicep90','bicep90-free','bicep90-review','bicep90-mask89','bicep90-mask89-review'):
        from rlmuscle_bicep_stand import run as bicep_stand
        return bicep_stand(args)
    mg_live=args.variant=='live-mujoco-mg-smoke'
    if mg_live:
        # Reuse the existing real-worker/MuJoCo transport fixture unchanged,
        # with only MG and the coupled viewer's closed-bone contact enabled.
        args.variant='live-mujoco-smoke'
    if args.variant in ('mg-cache-on','mg-cache-off'):
        from rlmuscle_mg_cache import run as cache_run
        return cache_run(args)
    if args.variant.startswith('held120-'):
        if args.variant=='held120-review':
            from review_rlmuscle_held import run as review_held
            return review_held(args)
        from rlmuscle_held_equilibrium import build_and_run
        return build_and_run(args)
    args.source = args.source.resolve(); args.output = args.output.resolve()
    os.chdir(args.source)
    wp.config.kernel_cache_dir = str(ROOT/'.cache/rlmuscle/warp-kernels')
    wp.init()
    if not wp.is_cuda_available(): raise RuntimeError('CUDA required')
    if args.variant=='fixture': contact_fixture(args)
    elif args.variant=='closed-bone-fixture':
        from rlmuscle_elbow_audit import closed_fixture
        closed_fixture(args)
    elif args.variant=='stand-links-fixture':
        from rlmuscle_stand_checks import fixtures
        fixtures(args)
    elif args.variant in ('live-soft-smoke','live-stand-links-smoke','live-stand-contacts-smoke','live-mujoco-smoke','live-activation-probe','live-activation-regression','live-elbow-audit','live-activation-volume','live-activation-bulk','live-activation-bulk-static','live-elbow-closed'):
        import shutil
        from rlmuscle_live import worker
        from rlmuscle_stream import StateStream
        stand_links=args.variant!='live-soft-smoke'
        physical=args.variant in ('live-mujoco-smoke','live-activation-probe','live-activation-regression','live-elbow-audit','live-activation-volume','live-activation-bulk','live-activation-bulk-static','live-elbow-closed')
        inter_contacts=args.variant in ('live-stand-contacts-smoke','live-mujoco-smoke','live-activation-probe','live-activation-regression','live-elbow-audit','live-activation-volume','live-activation-bulk','live-activation-bulk-static','live-elbow-closed')
        template=ROOT/'.cache/unreal/rlmuscle-bones-muscles-review-01'
        for name in ('scene.json','right-arm-rest.geo','arm-crop.json','arm-vertex-ids.npy',
                     'arm-tet-ids.npy','vertex-ids.npy','bone-vertex-ids.npy'):
            shutil.copyfile(template/name,args.output/name)
        scene=json.loads((args.output/'scene.json').read_text())
        atomic_json(args.output/'command.json',dict(sequence=1,activation=0.,paused=False,stop=False,
            bone_frame=40 if stand_links else 2,animate=False,target_deg=75.,effort=1.,coactivation=0.))
        stream=StateStream(args.output/'state.bin',scene['stream_vertices'],create=True)
        stream.close()
        worker(SimpleNamespace(source=args.source,input=ROOT/'.cache/rlmuscle/fiber-02',output=args.output,
            arm_only=True,quasistatic=True,contacts='both' if inter_contacts else 'bone',multigrid=mg_live,bone_motion=True,
            soft_bindings=True,inter_muscle_links=stand_links,
            source_motion=False,mujoco=physical,activation_probe=args.variant in ('live-activation-probe','live-activation-volume','live-activation-bulk','live-activation-bulk-static'),
            activation_regression=args.variant=='live-activation-regression',
            volume_stiffness=1e10 if args.variant=='live-activation-volume' else 0,
            bulk_modulus=1e6 if args.variant in ('live-activation-bulk','live-activation-bulk-static') else 0,
            volume_damping=0. if args.variant=='live-activation-bulk-static' else .1,
            closed_bones=mg_live or args.variant=='live-elbow-closed',held_elbow=args.variant=='live-elbow-closed',
            elbow_audit=args.variant=='live-elbow-audit',max_steps=args.frames))
        if args.variant in ('live-activation-probe','live-activation-regression','live-elbow-audit','live-activation-volume','live-activation-bulk','live-activation-bulk-static','live-elbow-closed'):return
        settings=json.loads((args.output/'solver-settings.json').read_text())
        assert settings['soft_bone_constraints']==12346 and settings['hard_tendon_pins']==2117
        assert settings['soft_bone_stiffness']==1e6 and settings['soft_bone_bindings']
        stream=StateStream(args.output/'state.bin',scene['stream_vertices'])
        try: state=stream.read()
        finally:stream.close()
        expected_frame=min(40,args.frames+1) if stand_links else 2
        assert state['step']==args.frames and state['bone_frame']==(args.frames+1 if physical else expected_frame)
        if stand_links and not physical:
            assert settings['inter_muscle_links']>0
            native=json.loads((args.output/'stand-native-readback.json').read_text())
            assert native['fixed_max_m']==0 and native['hand_rigid_max_m']<1e-6 and native['collider_source_max_m']==0
        if inter_contacts:
            expected_contacts={'AnimatedBoneMeshCollider','InterMuscleCollider'}
            if mg_live:expected_contacts.add('ClosedBoneContact')
            assert set(settings['contacts'])==expected_contacts
            if mg_live:assert settings['multigrid'] and settings['multigrid_operator']
            assert settings['contact_pin_inv_mass_max'] and all(v==0 for v in settings['contact_pin_inv_mass_max'])
        if physical:
            packet=json.loads((args.output/'physics-live.json').read_text())
            assert settings['live_mujoco'] and packet['tissue_step']==args.frames
            assert packet['activation_transfer_max_error']<1e-6 and packet['bone_collider_max_error_m']<1e-6
            assert packet['physics_steps']>args.frames and packet['relative_angle_deg']>5
            assert sum(packet['activation_by_group'].values())>0
        assert np.isfinite(np.frombuffer(state['payload'],dtype='<f4')).all()
        atomic_json(args.output/'result.json',dict(ok=True,settings=settings,stream_step=state['step'],
            bone_frame=state['bone_frame'],finite_payload=bool(np.isfinite(np.frombuffer(state['payload'],dtype='<f4')).all()),
            scope='Real live worker, native soft constraints and shared-state stream; no UE launched'))
    elif args.variant=='material-fixture':
        from rlmuscle_material_study import fixture
        fixture(args)
    elif args.variant=='accumulation-fixture':
        from rlmuscle_material_study import accumulation_fixture
        accumulation_fixture(args)
    elif args.variant=='material-review':
        from rlmuscle_material_study import review
        review(args)
    elif args.variant=='radial-fixture':
        from rlmuscle_material_study import radial_fixture
        radial_fixture(args)
    elif args.variant in ('author-bicep-quasi-converge','author-bicep-dynamic-converge'):
        from rlmuscle_equilibrium import run as equilibrium
        equilibrium(args)
    elif args.variant in ('author-bicep','author-bicep-quasi','author-bicep-complete','author-bicep-quasi-complete','author-bicep-quasi-long'):
        from rlmuscle_author_bicep import run as author_bicep
        author_bicep(args)
    elif args.variant=='author-bicep-review':
        from rlmuscle_author_bicep import review as author_bicep_review
        author_bicep_review(args)
    elif args.variant=='author-bicep-audit':
        from rlmuscle_author_bicep import audit as author_bicep_audit
        author_bicep_audit(args)
    elif args.variant in ('mg-rigid-fixture','mg-affine-fixture'):
        from rlmuscle_mg_study import fixture
        fixture(args)
    elif args.variant in ('material-volume','material-volume-motion','material-millard','material-millard-motion',
                          'material-millard-xpbd','material-millard-xpbd-motion',
                          'material-millard-radial','material-millard-radial-motion'):
        from rlmuscle_material_study import arm
        arm(args)
    elif args.variant=='cage': cage(args)
    elif args.variant=='bone-audit': bone_audit(args)
    elif args.variant=='binding-audit': binding_audit(args)
    elif args.variant=='follow-target-audit': follow_target_audit(args)
    elif args.variant in ('mg-affine-motion','mg-affine-static') or args.variant.removesuffix('-nopins').removesuffix('-pins').removesuffix('-rest').removesuffix('-soft') in ('dynamic','quasi','inter','bone','both','motion','motion-bone','motion-free','motion-held','mg','mg-sync'): solve(args)
    else: raise ValueError(args.variant)
