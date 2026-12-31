"""Native upstream material fixtures and explicit paper/config comparison controls."""
import json
import hashlib
import importlib.util
from pathlib import Path
import sys
import numpy as np
import warp as wp

from muscle.constraint.solve_kernels import (tet_snh_update_xpbd_fn, tet_volume_update_xpbd_fn,
    distance_pos_update_xpbd_fn)
from rlmuscle_stream import atomic_json


def corrected_kernels():
    """Explicit isolated derivation; frozen checkout and default viewer stay unchanged."""
    root = Path(__file__).resolve().parents[1]
    source = root/'data/rlmuscle-experiment/source-4958a494a2b0/src/muscle/constraint/solve_kernels.py'
    text = source.read_text(encoding='utf-8')
    old = 'dC = r_s - 1.7320508075688772  # sqrt(3)'
    assert text.count(old) == 1
    begin = text.index('@wp.func\ndef tet_snh_update_xpbd_fn(')
    end = text.index('# ---------------------------------------------------------------------------\n# MassSpring constraint solvers', begin)
    snippet = text[begin:end].replace(old, 'dC = r_s  # Macklin/Mueller 2021 eq.8; balances J-(1+mu/lam)')
    destination = root/'.cache/rlmuscle/material-derived'
    destination.mkdir(exist_ok=True)
    target = destination/'snh_rest_balanced.py'
    target.write_text('import warp as wp\nfrom muscle.constraint.solve_kernels import get_inv_mass_fn, update_dP\n'+snippet, encoding='utf-8')
    (destination/'provenance.json').write_text(json.dumps(dict(
        source=str(source.relative_to(root)), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        derived_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        replacement=dict(before=old, after='dC = r_s'),
        reference='https://matthias-research.github.io/pages/publications/neohookean.pdf',
        scope='One formula correction in isolated derived module; not an inversion barrier'), indent=2))
    spec = importlib.util.spec_from_file_location('myo_snh_rest_balanced', target)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


REST_BALANCED = corrected_kernels()
rest_balanced_fn = REST_BALANCED.tet_snh_update_xpbd_fn


@wp.kernel
def material_probe(pos: wp.array(dtype=wp.vec3), prev: wp.array(dtype=wp.vec3),
                   dp: wp.array(dtype=wp.vec3), dw: wp.array(dtype=float),
                   mass: wp.array(dtype=float), stopped: wp.array(dtype=int),
                   lagrange: wp.array(dtype=wp.vec3), inverse: wp.mat33,
                   volume: float, dt: float, mu: float, bulk: float, mode: int):
    ids = wp.vec4i(0, 1, 2, 3)
    if mode == 0:
        tet_snh_update_xpbd_fn(0, 0, lagrange, ids, dt, pos, prev, dp, dw,
                              mass, stopped, volume, inverse, mu, bulk, 0.0)
    elif mode == 2:
        rest_balanced_fn(0, 0, lagrange, ids, dt, pos, prev, dp, dw,
                         mass, stopped, volume, inverse, mu, bulk, 0.0)
    else:
        tet_volume_update_xpbd_fn(0, 0, lagrange, pos, prev, volume, dp, dw,
                                  0, ids, dt, bulk, -1.0, 0.0, mass, stopped, 0)


def fixture(args):
    rows = []
    for side in (.1, .01):
        rest = np.array([[side, 0, 0], [0, side, 0], [0, 0, side], [0, 0, 0]], np.float32)
        volume = side**3/6
        inverse = wp.mat33(np.eye(3, dtype=np.float32)/side)
        for mode, name, bulk in ((0, 'snh', 1e4), (2, 'snh_rest_balanced', 1e4), (1, 'volume_config_1e10', 1e10),
                                  (1, 'volume_bulk_1e4_over_V0', 1e4/volume)):
            for stretch in (1., .8):
                initial = rest*stretch
                pos, prev = wp.array(initial, dtype=wp.vec3), wp.array(initial, dtype=wp.vec3)
                dp, dw = wp.zeros(4, dtype=wp.vec3), wp.zeros(4, dtype=float)
                mass = wp.array(np.full(4, 1000*volume/4, np.float32))
                stopped = wp.zeros(4, dtype=int)
                lagrange = wp.zeros(1, dtype=wp.vec3)
                def quality():
                    p = pos.numpy().astype(float)
                    return float(np.linalg.det((p[:3]-p[3]).T)/(side**3))
                first = None
                for iteration in range(100):
                    # Mirror the upstream fine loop: it clears all multipliers every iteration.
                    lagrange.zero_()
                    wp.launch(material_probe, dim=1, inputs=[pos, prev, dp, dw, mass,
                              stopped, lagrange, inverse, volume, .004166, 1000., bulk, mode])
                    if iteration == 0:
                        first = dict(j=quality(), displacement_mm=float(np.linalg.norm(pos.numpy()-initial, axis=1).max()*1000))
                rows.append(dict(material=name, side_m=side, initial_stretch=stretch,
                    first=first, final_j=quality(), final_displacement_mm=float(np.linalg.norm(pos.numpy()-initial, axis=1).max()*1000)))
    # A rest-state material must exert zero force without loads. Diagnostic, no whitelist.
    corrected = [r for r in rows if r['material']=='snh_rest_balanced' and r['initial_stretch']==1]
    atomic_json(args.output/'result.json', dict(native_upstream_and_derived_kernels=True, states=rows,
        source_unchanged=True, accepted_teacher=False,
        note='One tetrahedron, free vertices, no gravity/activation; upstream lambda-reset semantics'))
    print(json.dumps(rows))
    assert max(r['first']['displacement_mm'] for r in corrected) < 1e-4
    assert max(abs(r['final_j']-1) for r in corrected) < 1e-4


def arm(args):
    """Author baseline BC, adding the published volume and Hill energy paths.

    Missing Otto pinmask/glue is not fabricated. This is a material control,
    not a finished replacement rig or an exact paper reproduction.
    """
    import time
    from example.humanV2 import build_humanV2_sim, HumanV2
    from muscle.defs import ConstraintType
    from muscle.collision.closest_point.intermuscle import InterMuscleCollider
    from rlmuscle_study import config
    from rlmuscle_worker import tet_jacobians
    cfg = config('motion-free' if 'motion' in args.variant else 'quasi')
    accumulated = 'xpbd' in args.variant
    if accumulated:
        # Build type-contiguous targets first. Upstream belly-target update
        # assumes contiguous ATTACH rows and is incompatible with color reorder.
        cfg.update(use_jacobi=False, use_colored_gs=False)
    for c in cfg['constraints']:
        if c.get('name') == 'belly_attach':
            c['stiffness'] = 1e6
        if c.get('name') == 'muscleToBonePin':
            c['region'] = 'pinmask'  # Documented humanV2 baseline: no authored hard pins.
    cfg['constraints'].append(dict(type='volume', name='volume', stiffness=1e10, dampingratio=.1))
    if 'radial' in args.variant:
        cfg['myo_attachment_function']='Distance to saved bone surface anchor, rest gap L0; native finite PIN spring'
    cfg['myo_control'] = 'Author baseline soft boundary + existing native volume/Millard kernels; not paper reproduction'
    sim = build_humanV2_sim(cfg)
    if 'millard' in args.variant:
        # MultiGridSim gates the fiber name, but the shared native SoA engine and
        # builder support per-tet Millard. Preserve all geometry/fields/targets.
        sim.constraint_configs = [c for c in sim.constraint_configs if c['name'] != 'fiber']
        sim.constraint_configs.append(dict(type='fibermillard', name='fiber', stiffness=1., sigma0=300000., dampingratio=.1))
        sim.build_constraints()
        sim._build_fine_belly_attach()
        sim._update_belly_attach_targets()
    if 'radial' in args.variant:
        radial_attachment(sim,args)
    if accumulated:
        from muscle.engine import clear_dP_kernel
        sim.use_colored_gs=True
        sim._build_colored_gs(list(sim.raw_constraints))
        attach_ids=np.flatnonzero(sim.c_type.numpy()==ConstraintType.ATTACH)
        attach_vertices=sim.c_pts.numpy()[attach_ids,0]
        assert len(attach_ids)==sim.NV
        point_to_cons=np.empty(sim.NV,np.int32)
        point_to_cons[sim._pin_pts_np]=np.arange(len(sim._pin_pts_np))
        target_rows=point_to_cons[attach_vertices]
        before=sim.c_restvector.numpy().copy()
        def update_scattered_targets():
            target=sim.target_pos.numpy()+sim.rest_offset.numpy()
            rv=sim.c_restvector.numpy()
            rv[attach_ids,:3]=target[target_rows]
            sim.c_restvector.assign(rv)
        sim._update_belly_attach_targets=update_scattered_targets
        sim._update_belly_attach_targets()
        after=sim.c_restvector.numpy()
        material_rows=sim.c_type.numpy()!=ConstraintType.ATTACH
        assert np.array_equal(before[material_rows],after[material_rows])
        assert np.array_equal(after[attach_ids,:3],(sim.target_pos.numpy()+sim.rest_offset.numpy())[target_rows])
        atomic_json(args.output/'scattered-target-check.json',dict(ok=True,attach_rows=len(attach_ids),
            material_metadata_changed=False,scope='Correct target upload after native constraint color reorder'))
        def clear_buffers_only():
            wp.launch(clear_dP_kernel, dim=sim.n_verts, inputs=[sim.dP,sim.dPw], device=sim._device)
        # Original fine loop resets lambda every iteration; standard XPBD resets
        # only at substep start. Native colored GS stores updated multipliers
        # and guarantees no simultaneous shared-particle writes in a color.
        sim.clear = clear_buffers_only
        sim.build_program()
        original_pre = sim.program[0]
        def pre_with_lambda_reset():
            original_pre()
            sim.c_L.zero_()
        sim.program[0] = pre_with_lambda_reset
        # Replay the identical fine sweep on the GPU; avoids ~169 tiny CPU
        # dispatch groups per sweep. Check captured vs direct actual particles.
        count=sim.fine_iters
        sim.fine_iters=1
        wp.load_module(device=sim._device)
        fine=sim.program[1]
        with wp.ScopedCapture(device=sim._device) as capture:
            fine()
        graph=capture.graph
        state={name:wp.clone(getattr(sim,name)) for name in ('pos','pprev','c_L','dP','dPw')}
        def restore():
            for name,value in state.items():wp.copy(getattr(sim,name),value)
        testmask=sim.tet_mask_for_muscles('R_bicepsBrachialis').astype(np.float32)
        sim.set_fiber_activation(testmask*.4)
        restore();fine();direct=sim.positions_np().copy()
        restore();wp.capture_launch(graph);wp.synchronize()
        error=float(np.max(np.abs(sim.positions_np()-direct)))
        assert error<1e-7
        restore();sim.set_fiber_activation(testmask*0)
        sim.fine_iters=count
        def captured_fine():
            for _ in range(count):wp.capture_launch(graph)
        sim.program[1]=captured_fine
        atomic_json(args.output/'graph-check.json',dict(ok=True,max_particle_error_m=error,
            activation=.4,scope='One fine sweep captured vs uncaptured, same native kernels and order'))
    atomic_json(args.output/'effective-config.json', dict(config=cfg, actual_constraints=sim.constraint_configs,
        actual_ranges={str(k): list(v) for k,v in sim.cons_ranges.items()}, hard_pins=int(sim.pin_active.numpy().sum()),
        volume_constraints=int(sim.cons_ranges.get(ConstraintType.TETVOLUME, (0,0))[1]),
        millard_constraints=int(sim.cons_ranges.get(ConstraintType.TETFIBERMILLARD, (0,0))[1]),
        use_jacobi=sim.use_jacobi, use_colored_gs=sim.use_colored_gs,
        lambda_reset='per_substep' if accumulated else 'per_iteration',
        color_count=len(getattr(sim,'color_type_ranges',[]))))
    assert sim.cons_ranges[ConstraintType.TETVOLUME][1] == sim.NT
    driver = HumanV2(sim,cfg)
    rest, tets = sim.positions_np().copy(), sim.tet_idx.numpy()
    mask = sim.tet_mask_for_muscles('R_bicepsBrachialis').astype(np.float32)
    bones = InterMuscleCollider(sim,cfg['rest_path'],substep_stride=1)
    _, volumes, _ = sim._batch_compute_tet_rest_matrices()
    rm = sim.rest_matrix.numpy().astype(float)
    fibers = sim.v_fiber_np[tets].sum(1)
    fibers /= np.maximum(np.linalg.norm(fibers, axis=1, keepdims=True), 1e-15)
    previous, rows = rest.copy(), []
    start_index=0
    if args.input:
        seed=args.input.resolve()
        old=json.loads((seed.parent/'effective-config.json').read_text())
        if old['config']!=cfg or old['actual_constraints']!=sim.constraint_configs:
            raise RuntimeError('Recovery configuration differs from saved source')
        start_index=int(seed.stem.removeprefix('state-'))
        positions=np.load(seed)['positions']
        assert positions.shape==rest.shape and np.isfinite(positions).all()
        q=tet_jacobians(rest,positions,tets)
        assert q['inverted']==0
        sim.pos.assign(positions);sim.pprev.assign(positions);sim.vel.zero_()
        previous=positions.copy()
        atomic_json(args.output/'recovery.json',dict(seed=str(seed),seed_sha256=hashlib.sha256(seed.read_bytes()).hexdigest(),
            start_index=start_index,config_exact=True,seed_quality=q,
            scope='Quasistatic checkpoint: current positions retained; multipliers reset at next native substep'))
    with (args.output/'frames.jsonl').open('w') as stream:
        for i in range(start_index,args.frames):
            moving = 'motion' in args.variant
            frame = min(200, i+1) if moving else 1
            activation = 0. if moving or i < 20 or i >= 120 else min(1., (i-19)/60)
            sim.set_fiber_activation(mask*activation)
            started=time.perf_counter(); driver.step_frame(frame); wp.synchronize()
            ms=(time.perf_counter()-started)*1000
            p=sim.positions_np()
            q=tet_jacobians(rest,p,tets)
            f=np.matmul(np.transpose(p[tets,:][:,:3]-p[tets,:][:,3:4],(0,2,1)),rm)
            j=np.linalg.det(f)
            stretch=np.linalg.norm(np.einsum('tij,tj->ti',f,fibers),axis=1)
            targets=sim.target_pos.numpy()+sim.rest_offset.numpy()
            distance=np.linalg.norm(p-targets,axis=1)*1000
            row=dict(step=i+1,bone_frame=frame,activation=activation,solve_ms=ms,
                drift_mm=float(np.linalg.norm(p-previous,axis=1).max()*1000),
                belly_target_p50_mm=float(np.median(distance)), belly_target_p95_mm=float(np.quantile(distance,.95)),
                biceps_mean_fiber_stretch=float(np.average(stretch[mask>0],weights=np.abs(volumes[mask>0]))),
                biceps_volume_ratio=float(np.average(j[mask>0],weights=np.abs(volumes[mask>0]))),
                max_speed_m_s=float(np.linalg.norm(sim.vel.numpy(),axis=1).max()),
                muscle_inside=int(bones.inside_count()), **q)
            stream.write(json.dumps(row)+'\n');stream.flush();rows.append(row)
            if i%10==0 or i==args.frames-1 or q['inverted']:
                np.savez(args.output/f'state-{i+1:03d}.npz',positions=p,bone_positions=driver.collider._cur_verts)
                print(json.dumps(row),flush=True)
            previous=p.copy()
            if not q['finite'] or q['inverted']:
                break
    atomic_json(args.output/'result.json',dict(variant=args.variant,steps=len(rows),last=rows[-1],
        max_inverted=max(r['inverted'] for r in rows), min_j=min(r['min_j'] for r in rows),
        source_unchanged=True, accepted_teacher=False, quasistatic=sim.quasi_static,
        active_mg=sim.use_multigrid, hard_pins=int(sim.pin_active.numpy().sum()),
        caveat='Material control only: original humanV2 all-soft BC, no claimed anatomical attachments/contact acceptance'))


def accumulation_fixture(args):
    rows=[]
    for mode,name in ((0,'upstream_snh'),(2,'rest_balanced_snh')):
        for reset in (True,False):
            side=.01
            rest=np.eye(4,3,dtype=np.float32)*side
            inverse=wp.mat33(np.eye(3,dtype=np.float32)/side)
            volume=side**3/6
            for stretch in (1.,.8):
                initial=rest*stretch
                p=wp.array(initial,dtype=wp.vec3);prev=wp.clone(p)
                dp=wp.zeros(4,dtype=wp.vec3);dw=wp.zeros(4,dtype=float)
                mass=wp.array(np.full(4,1000*volume/4,np.float32)); stopped=wp.zeros(4,dtype=int)
                lagrange=wp.zeros(1,dtype=wp.vec3)
                for i in range(100):
                    if reset:lagrange.zero_()
                    wp.launch(material_probe,dim=1,inputs=[p,prev,dp,dw,mass,stopped,lagrange,inverse,volume,.004166,1000.,10000.,mode])
                out=p.numpy().astype(float)
                j=float(np.linalg.det((out[:3]-out[3]).T)/side**3)
                rows.append(dict(material=name,reset_every_iteration=reset,initial_stretch=stretch,
                    final_j=j,displacement_mm=float(np.linalg.norm(out-initial,axis=1).max()*1000)))
    atomic_json(args.output/'result.json',dict(states=rows,native_functions=True,accepted_teacher=False))
    print(json.dumps(rows))


def review(args):
    """Scientific views of saved native particles; no resimulation or mesh edits."""
    import shutil
    from types import SimpleNamespace
    from muscle.util.geo_io import GeoFile
    from rlmuscle_worker import render
    from rlmuscle_study import ROOT, RIG
    source=args.output/'input'
    source.mkdir()
    g=GeoFile(str(RIG/'right-arm-rest.geo'))
    b=GeoFile(str(args.source/'data/humanV2/model/bone/bone_1.geo'))
    np.savez(source/'topology.npz',rest=g.positions,tets=g.tet_indices,
        muscle_ids=g.prim_attr('muscle_id'),muscle_names=np.array(g.prim_attr_strings('muscle_id')))
    np.save(source/'bone-triangles.npy',b.tet_indices)
    upstream=ROOT/'.cache/rlmuscle/material-millard-static-01'
    failed=ROOT/'.cache/rlmuscle/material-millard-xpbd-static-recovery-01'
    provenance={}
    for label, path in (('activation-0',upstream/'state-011.npz'),
                         ('activation-5',upstream/'state-111.npz'),
                         ('failed-gs-a030',failed/'state-038.npz')):
        shutil.copyfile(path,source/f'snapshot-{label}.npz')
        provenance[label]=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    atomic_json(source/'review-label.json',dict(title='MYO material control | native saved particles | NOT ACCEPTED',
        comparison='Native Millard + volume | soft body, no hard pins | same bone pose | not accepted rig'))
    atomic_json(args.output/'provenance.json',dict(snapshots=provenance,geometry_modified=False,FEM_rerun=False,renderer='matplotlib/Agg, not UE'))
    render(SimpleNamespace(input=source,source=args.source,output=args.output))


@wp.kernel
def radial_point_probe(pos:wp.array(dtype=wp.vec3),prev:wp.array(dtype=wp.vec3),
                       dp:wp.array(dtype=wp.vec3),dw:wp.array(dtype=float),
                       mass:wp.array(dtype=float),stopped:wp.array(dtype=int),
                       lagrange:wp.array(dtype=wp.vec3)):
    distance_pos_update_xpbd_fn(0,0,lagrange,-1,0,wp.vec3(0.0,0.0,0.0),pos[0],
        pos,prev,dp,dw,mass,stopped,.01,1e6,0.0,-1.0,.004166,0)


def radial_fixture(args):
    rows=[]
    for label,point in (('rest',[.01,0,0]),('tangent',[0,.01,0]),('stretched',[0,.012,0])):
        p=wp.array(np.array([point],np.float32),dtype=wp.vec3);prev=wp.clone(p)
        dp=wp.zeros(1,dtype=wp.vec3);dw=wp.zeros(1,dtype=float)
        mass=wp.array(np.array([.001],np.float32));stop=wp.zeros(1,dtype=int)
        lagrange=wp.zeros(1,dtype=wp.vec3)
        for i in range(10):
            lagrange.zero_()
            wp.launch(radial_point_probe,dim=1,inputs=[p,prev,dp,dw,mass,stop,lagrange])
        result=p.numpy()[0]
        rows.append(dict(case=label,initial=point,final=result.tolist(),
            radius_error_m=float(abs(np.linalg.norm(result)-.01))))
        if label!='stretched':assert np.linalg.norm(result-point)<1e-8
        else:assert abs(np.linalg.norm(result)-.01)<1e-7
    atomic_json(args.output/'result.json',dict(ok=True,states=rows,native_upstream_kernel=True,
        caveat='Length spring leaves tangent free; it is not a three-axis attachment or a contact'))


def radial_attachment(sim,args):
    """Use article eq.20, preserving the current anchor face/UVW and rest gap.

    No hard masks added. The source fine builder's xyz goal becomes a finite
    distance spring to its actual surface point, with L0 from original rest.
    """
    from muscle.defs import ConstraintType
    faces=sim._anchor_face.numpy();uv=sim._anchor_uv.numpy().astype(float)
    triangles=sim._bone_source.tris.reshape(-1,3)
    weights=np.column_stack((uv,1-uv.sum(1)))
    def targets(frame):
        return (sim._bone_source.positions(frame)[triangles[faces]].astype(float)*weights[:,:,None]).sum(1).astype(np.float32)
    cp0=targets(1)
    gaps=np.linalg.norm(sim.pos0_np-cp0,axis=1).astype(np.float32)
    constraints=[dict(c) for c in sim.raw_constraints]
    changed=0
    for c in constraints:
        if c['type']==ConstraintType.ATTACH:
            v=c['pts'][0]
            c.update(type=ConstraintType.PIN,restlength=float(gaps[v]),restvector=[*map(float,cp0[v]),1.])
            changed+=1
    assert changed==sim.NV  # This control deliberately retains the all-soft baseline.
    sim._finalize_constraints(constraints)
    selected=np.flatnonzero(sim.c_type.numpy()==ConstraintType.PIN)
    vertices=sim.c_pts.numpy()[selected,0]
    sim._myo_radial_frame=1
    original_load=sim.load_frame_targets
    def update():
        cp=targets(sim._myo_radial_frame)
        data=sim.c_restvector.numpy()
        data[selected,:3]=cp[vertices]
        sim.c_restvector.assign(data)
    def load(frame):
        sim._myo_radial_frame=frame
        original_load(frame)
    sim._update_belly_attach_targets=update
    sim.load_frame_targets=load
    update()
    atomic_json(args.output/'radial-attachment.json',dict(count=changed,hard_pins=int(sim.pin_active.numpy().sum()),
        rest_gap_min_m=float(gaps.min()),rest_gap_max_m=float(gaps.max()),
        named_anchor_faces_changed=False,geometry_changed=False,
        formula='norm(x - bone_surface_target) - L0',
        source='RLMuscle article eq.20, native solve_pin_kernel; our explicit table adapter'))
