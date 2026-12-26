"""Fixed 120deg arm, unchanged live tissues/contacts, bounded geometry convergence.

No UE and no MuJoCo dynamics advance: the physical registration prescribes
the SAME bones for all four independent continuations of a common seed.
"""
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import time

import numpy as np

from rlmuscle_stream import atomic_json

ROOT=Path(__file__).resolve().parents[1]


def build_and_run(args):
    from rlmuscle_live import worker
    source=args.source.resolve();output=args.output.resolve()
    template=ROOT/'.cache/unreal/rlmuscle-bones-muscles-review-01'
    for name in ('scene.json','right-arm-rest.geo','arm-crop.json','arm-vertex-ids.npy',
                 'arm-tet-ids.npy','vertex-ids.npy','bone-vertex-ids.npy'):
        shutil.copyfile(template/name,output/name)
    worker(SimpleNamespace(source=source,input=ROOT/'.cache/rlmuscle/fiber-02',output=output,
        arm_only=True,quasistatic=True,contacts='both',multigrid='mg1' in args.variant,
        bone_motion=True,soft_bindings=True,inter_muscle_links=True,source_motion=False,
        mujoco=True,closed_bones=True,offline_equilibrium=True,equilibrium_input=args.input,
        equilibrium_variant=args.variant,max_steps=args.frames))


def native_phases(sim):
    """Use ordinary source phases after the deformed capture control failed.

    The attempted graph pre/fine fixture differed5.318mm at120deg. No claim
    about its cause; do not use that acceleration in the convergence comparison.
    """
    sim.build_program()
    return dict(ok=True,cuda_graph_enabled=False,ordinary_native_phases=True,fine_iterations=sim.fine_iters,
        nsubsteps=sim.nsubsteps,coarse_enabled=sim.use_multigrid,
        contacts_and_BVH_unchanged=True,source_modified=False)


def run(sim,driver,physics,args):
    import mujoco
    import warp as wp
    from rlmuscle_equilibrium import GeometryStop
    from rlmuscle_worker import tet_jacobians
    variant=args.equilibrium_variant;output=args.output
    seed_case=variant=='held120-seed'
    activation=1. if variant.endswith('a1') else 0.
    rest=sim.pos0_np.copy();cells=sim.tet_idx.numpy()
    mask=sim.tet_mask_for_muscles('R_bicepsBrachialis')
    hard=sim._pin_pts_np[sim.pin_active.numpy().astype(bool)]
    bic=cells[mask]
    rest_t=rest[bic].astype(float)
    dm=np.transpose(rest_t[:,:3]-rest_t[:,3:4],(0,2,1))
    det0=np.linalg.det(dm);inverse=np.linalg.inv(dm);weights=abs(det0)
    directions=sim.v_fiber_dir.numpy()[bic].mean(1).astype(float)
    directions/=np.maximum(np.linalg.norm(directions,axis=1,keepdims=True),1e-12)
    def metrics(p):
        t=p[bic].astype(float);ds=np.transpose(t[:,:3]-t[:,3:4],(0,2,1))
        f=ds@inverse;j=np.linalg.det(f)
        stretch=np.linalg.norm(np.einsum('tij,tj->ti',f,directions),axis=1)
        return dict(biceps_volume_ratio=float(np.average(j,weights=weights)),
            biceps_mean_fiber_stretch=float(np.average(stretch,weights=weights)),
            biceps_inverted=int((j<=0).sum()),biceps_min_j=float(j.min()))
    frame=0
    def pose(angle):
        nonlocal frame
        frame+=1
        physics.data.qpos[0]=np.radians(angle)-physics.offset+physics.qref
        physics.data.qvel[:]=0
        mujoco.mj_forward(physics.model,physics.data)
        sim._bone_pos_stack={};driver.collider._bone_stack={}
        # Refresh actual source targets and native bone colliders BEFORE FEM.
        sim._kinematic_step(frame);driver.collider.set_frame(frame)
    def advance():
        if driver.pre_step is not None:driver.pre_step(frame)
        # No pose refresh/interpolation during a held continuation.
        for _ in range(sim.nsubsteps):sim.substep()
    sim.set_fiber_activation(np.zeros(sim.NT,np.float32))
    pose(float(np.degrees(physics.offset)))
    graph_report=native_phases(sim)
    atomic_json(output/'graph-validation.json',graph_report)
    if seed_case:
        begin=time.perf_counter()
        for i,angle in enumerate(np.linspace(np.degrees(physics.offset),120.,181)[1:],1):
            pose(float(angle));advance();wp.synchronize()
            if i%20==0:
                p=sim.positions_np();atomic_json(output/'progress.json',dict(ramp_step=i,angle_deg=float(angle),
                    elapsed_s=time.perf_counter()-begin,**tet_jacobians(rest,p,cells)))
                print(json.dumps(dict(ramp_step=i,angle_deg=float(angle))),flush=True)
        np.savez(output/'seed.npz',positions=sim.pos.numpy(),previous=sim.pprev.numpy(),velocities=sim.vel.numpy(),
            bones=physics.bones(),rest=rest,tets=cells,hard_ids=hard)
        atomic_json(output/'result.json',dict(ok=True,kind='common_seed_not_equilibrium',angle_deg=120.,
            ramp_steps=180,activation=0.,multigrid=False,graph=graph_report,
            seed_sha256=hashlib.sha256((output/'seed.npz').read_bytes()).hexdigest(),
            elapsed_s=time.perf_counter()-begin,accepted_teacher=False))
        return
    if args.equilibrium_input is None:raise RuntimeError('Supply the identical --input common seed for all cases')
    input_path=Path(args.equilibrium_input).resolve()
    # Resume an interrupted continuation, or start from the common seed.
    resume=(input_path/'checkpoint.json').exists()
    meta=json.loads((input_path/('checkpoint.json' if resume else 'result.json')).read_text())
    data_path=input_path/(meta['state'] if resume else 'seed.npz')
    expected_sha=meta['state_sha256'] if resume else meta['seed_sha256']
    if hashlib.sha256(data_path.read_bytes()).hexdigest()!=expected_sha:raise RuntimeError('Changed input state')
    seed=np.load(data_path)
    np.testing.assert_array_equal(seed['rest'],rest);np.testing.assert_array_equal(seed['tets'],cells)
    np.testing.assert_array_equal(seed['hard_ids'],hard)
    pose(120.)
    np.testing.assert_allclose(physics.bones(),seed['bones'],rtol=0,atol=1e-7)
    if resume:
        if (meta['variant'],meta['activation'])!=(variant,activation):raise RuntimeError('Resume profile mismatch')
        if meta['state_sha256']!=hashlib.sha256(data_path.read_bytes()).hexdigest():raise RuntimeError('Changed checkpoint')
    sim.pos.assign(seed['positions']);sim.pprev.assign(seed['previous']);sim.vel.assign(seed['velocities'])
    sim.set_fiber_activation(mask.astype(np.float32)*activation)
    activation_error=float(np.max(np.abs(sim.activation.numpy()-mask.astype(np.float32)*activation)))
    actual_angle=float(physics.snapshot()['angle_deg'])
    if activation_error>1e-6 or abs(actual_angle-120.)>1e-9:
        raise RuntimeError('Held pose or actual native activation mismatch')
    target=sim.target_pos.numpy()+sim.rest_offset.numpy()
    graph_report=native_phases(sim)
    atomic_json(output/'graph-validation.json',graph_report)
    initial=sim.positions_np().copy();start=int(meta['step']) if resume else 0
    limit=int(args.max_steps)
    if not start<limit<=40000:raise ValueError('Total cap must exceed checkpoint and be <=40000')
    stop=GeometryStop();g=metrics(initial)
    stop.observe(start,initial,g['biceps_volume_ratio'],g['biceps_mean_fiber_stretch'],0.,0.)
    initial_quality=tet_jacobians(rest,initial,cells)
    np.savez(output/'initial-state.npz',positions=initial,bones=physics.bones(),rest=rest,tets=cells,hard_ids=hard)
    seed_sha=meta.get('common_seed_sha256',meta.get('seed_sha256'))
    settings=dict(variant=variant,angle_deg=120.,activation=activation,activation_scope='Biceps ONLY; all other muscles0',
        actual_angle_deg=actual_angle,native_activation_max_error=activation_error,
        multigrid=sim.use_multigrid,quasistatic=True,criteria=stop.settings(),scalar_scope='Biceps; motion uses ALL arm points',
        limit=limit,start_step=start,common_seed_sha256=seed_sha,initial_quality=initial_quality,
        nsubsteps=sim.nsubsteps,fine_iterations=sim.fine_iters,graph=graph_report,
        solver_settings=json.loads((output/'solver-settings.json').read_text()),
        force_equilibrium_verified=False,geometry_accepted=False)
    atomic_json(output/'settings.json',settings)
    begin=time.perf_counter();previous=initial.copy();last_check=None;quality=initial_quality
    reason='step_limit';step=start;p=initial;elapsed_previous=float(meta.get('elapsed_total_s',0)) if resume else 0.
    def checkpoint():
        filename=f'checkpoint-step{step:05d}.npz'
        np.savez(output/filename,positions=p,previous=sim.pprev.numpy(),velocities=sim.vel.numpy(),
            bones=physics.bones(),rest=rest,tets=cells,hard_ids=hard)
        atomic_json(output/'checkpoint.json',dict(state=filename,state_sha256=hashlib.sha256((output/filename).read_bytes()).hexdigest(),
            variant=variant,activation=activation,step=step,common_seed_sha256=seed_sha,
            elapsed_total_s=elapsed_previous+time.perf_counter()-begin,criteria_last=last_check))
    with (output/'trajectory.jsonl').open('w',encoding='utf-8') as log:
        for step in range(start+1,limit+1):
            t0=time.perf_counter();advance();wp.synchronize();p=sim.positions_np().copy()
            if not np.isfinite(p).all() or np.linalg.norm(p-rest,axis=1).max()>2*np.linalg.norm(np.ptp(rest,axis=0)):
                reason='nonfinite_or_runaway';break
            g=metrics(p)
            hard_error=float(np.linalg.norm(p[hard]-target[hard],axis=1).max()*1000)
            speed=float(np.linalg.norm(sim.vel.numpy(),axis=1).max())
            checked=stop.observe(step,p,g['biceps_volume_ratio'],g['biceps_mean_fiber_stretch'],speed,hard_error)
            if checked is not None:last_check=checked
            row=dict(step=step,activation=activation,angle_deg=120.,hard_error_mm=hard_error,
                drift_mm=float(np.linalg.norm(p-previous,axis=1).max()*1000),solve_and_meter_ms=(time.perf_counter()-t0)*1000,**g)
            log.write(json.dumps(row)+'\n');previous=p.copy()
            if step%100==0 or (checked and checked['converged']):
                quality=tet_jacobians(rest,p,cells)
                if sim.use_multigrid:quality['coarse_inverted']=int(sim.count_coarse_inverted())
                log.flush();atomic_json(output/'progress.json',dict(**row,criteria=last_check,quality=quality,
                    elapsed_total_s=elapsed_previous+time.perf_counter()-begin))
                print(json.dumps(dict(step=step,criteria=last_check,elapsed_s=time.perf_counter()-begin)),flush=True)
            if step%500==0:checkpoint()
            if checked and checked['converged']:reason='geometry_stabilized';break
            if (output/'STOP').exists():reason='requested_stop';break
    checkpoint();quality=tet_jacobians(rest,p,cells)
    if sim.use_multigrid:quality['coarse_inverted']=int(sim.count_coarse_inverted())
    np.savez(output/'final-state.npz',positions=p,bones=physics.bones(),rest=rest,tets=cells,hard_ids=hard)
    atomic_json(output/'result.json',dict(ok=reason in ('geometry_stabilized','step_limit'),stop_reason=reason,
        steps=step,start_step=start,elapsed_total_s=elapsed_previous+time.perf_counter()-begin,
        geometry_stabilized=reason=='geometry_stabilized',force_equilibrium_verified=False,
        angle_deg=120.,activation=activation,multigrid=sim.use_multigrid,last_check=last_check,
        final=dict(**g,**quality),common_seed_sha256=seed_sha,geometry_accepted=False))
