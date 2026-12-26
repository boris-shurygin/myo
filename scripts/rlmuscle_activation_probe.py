"""Paired same-pose tests of the exact live tissue profile; never a live override."""
import json
import numpy as np
import warp as wp

from rlmuscle_stream import atomic_json


def run(sim,driver,physics,output,steps):
    import mujoco
    rest=sim.pos0_np.astype(float)
    cells=sim.tet_idx.numpy()
    selected=sim.tet_mask_for_muscles('R_bicepsBrachialis')
    t=cells[selected];ids=np.unique(t)
    f=sim.v_fiber_dir.numpy()[t].mean(1).astype(float)
    f/=np.maximum(np.linalg.norm(f,axis=1)[:,None],1e-12)
    dm=np.stack([rest[t[:,i]]-rest[t[:,3]] for i in range(3)],axis=-1)
    inv=np.linalg.inv(dm);weights=np.abs(np.linalg.det(dm))
    hard_ids=sim._pin_pts_np[sim.pin_active.numpy().astype(bool)]
    frame=1
    def advance(q,level):
        nonlocal frame
        physics.data.qpos[0]=q+physics.qref;mujoco.mj_forward(physics.model,physics.data)
        sim._bone_pos_stack={};driver.collider._bone_stack={}
        sim.set_fiber_activation(selected.astype(np.float32)*level)
        frame+=1;driver.step_frame(frame);wp.synchronize()
    q=np.radians(60)-physics.offset
    for angle in np.linspace(0,q,81)[1:]:advance(angle,0.)
    for _ in range(steps):advance(q,0.)
    seed=sim.positions_np().copy()
    np.save(output/'same-pose-seed.npy',seed)
    rows=[];snapshots={}
    for label,level in (('passive',0.),('half',.5),('full',1.),('passive_repeat',0.)):
        sim.pos.assign(seed);sim.pprev.assign(seed);sim.vel.zero_()
        for _ in range(steps):advance(q,level)
        p=sim.positions_np().astype(float)
        ds=np.stack([p[t[:,i]]-p[t[:,3]] for i in range(3)],axis=-1)
        deformation=ds@inv
        j=np.linalg.det(deformation)
        stretch=np.linalg.norm(np.einsum('tij,tj->ti',deformation,f),axis=1)
        snapshots[label]=p
        rows.append(dict(label=label,activation=level,
            native_activation_error=float(np.max(np.abs(sim.activation.numpy()-selected*level))),
            fiber_stretch=float(np.average(stretch,weights=weights)),
            volume_ratio=float(np.sum(np.abs(np.linalg.det(ds)))/weights.sum()),
            biceps_inverted=int((j<=0).sum()),biceps_tets=len(t),
            native_fiber_skipped=int(((j<=0)|(stretch>1.5)).sum()),
            hard_error_m=float(np.max(np.abs(p[hard_ids]-seed[hard_ids])))))
        if label=='full' and getattr(sim,'use_volume',False):
            from muscle.defs import ConstraintType
            volume_rows=sim.c_type.numpy()==ConstraintType.TETVOLUME
            mass=sim.mass.numpy();stopped=sim.stopped.numpy()
            vectors=[p[t[:,i]]-p[t[:,3]] for i in range(3)]
            grads=[np.cross(vectors[1],vectors[2])/6,np.cross(vectors[2],vectors[0])/6,np.cross(vectors[0],vectors[1])/6]
            grads.append(-sum(grads))
            inverse_mass=np.where(stopped==0,1/np.maximum(mass,1e-30),0)
            wsum=sum(np.sum(g*g,axis=1)*inverse_mass[t[:,i]] for i,g in enumerate(grads))
            rows[-1]['volume_debug']=dict(native_K_min=float(sim.c_stiffness.numpy()[volume_rows].min()),
                native_K_max=float(sim.c_stiffness.numpy()[volume_rows].max()),
                volume_damping=float(sim.c_dampingratio.numpy()[volume_rows][0]),
                biceps_below_gradient_threshold=int((wsum<=1e-9).sum()),biceps_mass_range=[float(mass[ids].min()),float(mass[ids].max())])
        np.savez(output/('same-pose-'+label+'.npz'),positions=p,bones=physics.bones())
    passive=snapshots['passive']
    for row in rows:
        diff=np.linalg.norm(snapshots[row['label']][ids]-passive[ids],axis=1)*1000
        row.update(biceps_displacement_rms_mm=float(np.sqrt(np.mean(diff*diff))),
            biceps_displacement_max_mm=float(diff.max()))
    np.savez(output/'probe-topology.npz',rest=rest,tets=cells,biceps_tets=selected,
        surface=np.asarray(sim.surf_flat).reshape(-1,3))
    report=dict(ok=True,scope='Controlled activation diagnostic, actual live profile, same fixed 60deg pose and same seeded QS state',
        live_physics_overridden=False,diagnostic_pose_prescribed=True,rows=rows,
        constraints=dict(soft_bone_K=float(sim.pin_attach_stiffness),inter_muscle_links=int(sim.n_m2m),
            contacts=[type(c).__name__ for c in sim.collision_solvers]),steps_per_condition=steps)
    atomic_json(output/'result.json',report)
    print(json.dumps(report),flush=True)
