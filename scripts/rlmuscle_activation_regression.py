"""Finite-budget activation A/B at identical bone poses; no viewer changes."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import warp as wp

from rlmuscle_stream import atomic_json


def run(sim, driver, physics, output, source, steps):
    from muscle.util.bone_source import make_bone_source
    from muscle.util.geo_io import GeoFile
    from rlmuscle_arm_stand import ElbowStandSource
    from rlmuscle_closed_bones import ClosedBoneContact

    cfg=json.loads((output/'effective-config.json').read_text())
    recorded=ElbowStandSource(make_bone_source(cfg,1),GeoFile(str(source/'data/humanV2/model/bone/bone_1.geo')))
    rest=sim.pos0_np.copy();cells=sim.tet_idx.numpy()
    selected=sim.tet_mask_for_muscles('R_bicepsBrachialis')
    t=cells[selected];ids=np.unique(t)
    surface=np.intersect1d(ids,np.unique(sim.surf_flat))
    dirs=sim.v_fiber_dir.numpy()[t].mean(1).astype(float)
    dirs/=np.maximum(np.linalg.norm(dirs,axis=1)[:,None],1e-12)
    dm=np.stack([rest[t[:,i]].astype(float)-rest[t[:,3]] for i in range(3)],axis=-1)
    inv=np.linalg.inv(dm);weights=np.abs(np.linalg.det(dm))
    humerus=recorded.rest[recorded.humerus].astype(float)
    axis=np.linalg.svd(humerus-humerus.mean(0),full_matrices=False)[2][0]
    normal=rest[ids].mean(0)-humerus.mean(0);normal-=axis*(normal@axis);normal/=np.linalg.norm(normal)
    basis=np.stack((normal,np.cross(axis,normal),axis),axis=1)
    longitudinal=rest[ids]@axis
    lo,hi=np.percentile(longitudinal,[20,80])
    belly=ids[(longitudinal>=lo)&(longitudinal<=hi)]
    hard=sim._pin_pts_np[sim.pin_active.numpy().astype(bool)]
    original_contacts=list(sim.collision_solvers)
    original_k=sim.c_stiffness.numpy().copy()
    from muscle.defs import ConstraintType
    attach=sim.c_type.numpy()==ConstraintType.ATTACH
    closed=ClosedBoneContact(sim,driver.collider,source)
    pose=SimpleNamespace(n_verts=recorded.n_verts,tris=recorded.tris,current=recorded.rest.copy())
    pose.positions=lambda frame:pose.current
    sim._bone_source=pose;driver.collider.source=pose
    frame=0

    def advance(bones, activation):
        nonlocal frame
        frame+=1;pose.current=bones
        sim._bone_pos_stack={};driver.collider._bone_stack={}
        sim.set_fiber_activation(activation)
        # All profiles use the same held-pose path, bypassing animation/control.
        if driver.pre_step is not None:driver.pre_step(frame)
        driver.collider.set_frame(frame)
        if closed in sim.collision_solvers:closed.update()
        sim.step_frame(frame)

    def metrics(p):
        ds=np.stack([p[t[:,i]]-p[t[:,3]] for i in range(3)],axis=-1)
        f=ds@inv;j=np.linalg.det(f)
        stretch=np.linalg.norm(np.einsum('tij,tj->ti',f,dirs),axis=1)
        width=np.diff(np.percentile(p[belly]@basis,[5,95],axis=0),axis=0)[0]*1000
        return dict(fiber_stretch=float(np.average(stretch,weights=weights)),
                    volume_ratio=float(np.sum(np.abs(np.linalg.det(ds)))/weights.sum()),
                    belly_widths_mm=width.tolist(),inverted=int((j<=0).sum()),
                    hard_error_m=float(np.max(np.abs(p[hard]-sim.target_pos.numpy()[hard]))))

    profiles=[('old-bone-only',True,False,False),('inter-contact',True,True,False),
              ('closed-bones',True,True,True),('early-free-belly',False,False,False)]
    rows=[];route=[]
    # Compare the source pose with its fitted hinge pose at the same angle.
    import mujoco
    reg=physics.registration
    index=int(np.argmin(abs(reg['frames']-40)))
    q=float(reg['angles'][index])
    physics.data.qpos[0]=q+physics.qref;mujoco.mj_forward(physics.model,physics.data)
    fitted=physics.bones()
    source40=recorded.positions(40).copy()
    bone_delta=np.linalg.norm(fitted[recorded.moving]-source40[recorded.moving],axis=1)*1000
    atomic_json(output/'pose-comparison.json',dict(source_frame=40,angle_deg=float(np.degrees(q+physics.offset)),
        bone_rms_mm=float(np.sqrt(np.mean(bone_delta**2))),bone_max_mm=float(bone_delta.max())))
    for pose_name,bones in [('source40',source40),('fitted40',fitted)]:
        for name,soft,inter,solid in profiles:
            if pose_name=='fitted40' and name not in ('old-bone-only','inter-contact'):continue
            sim.collision_solvers=[c for c in original_contacts if inter or type(c).__name__!='InterMuscleCollider']
            if solid:sim.collision_solvers.append(closed)
            values=original_k.copy()
            if not soft:values[attach]=0
            sim.c_stiffness.assign(values)
            sim.pos.assign(rest);sim.pprev.assign(rest);sim.vel.zero_()
            for f in np.linspace(0,1,41)[1:]:advance((recorded.rest*(1-f)+bones*f).astype(np.float32),selected.astype(np.float32)*0)
            for _ in range(steps):advance(bones,selected.astype(np.float32)*0)
            seed=sim.positions_np().copy();snapshots={}
            for label,a in [('passive',0.),('active',1.),('repeat',0.)]:
                sim.pos.assign(seed);sim.pprev.assign(seed);sim.vel.zero_()
                field=selected.astype(np.float32)*a
                for _ in range(steps):advance(bones,field)
                wp.synchronize();p=sim.positions_np().astype(float);snapshots[label]=p
                row=dict(pose=pose_name,profile=name,level=label,activation=a,**metrics(p))
                assert row['hard_error_m']<1e-6 and np.isfinite(p).all()
                delta=np.linalg.norm(p[surface]-snapshots['passive'][surface],axis=1)*1000
                row.update(surface_rms_mm=float(np.sqrt(np.mean(delta**2))),surface_max_mm=float(delta.max()))
                rows.append(row)
                np.savez(output/f'{pose_name}-{name}-{label}.npz',positions=p,bones=bones)
            # The physical route should generate the same per-tet input at a1.
            if name=='inter-contact':
                physics.command(dict(isometric=True,activation=1.))
                physics.advance(2.)
                field=np.zeros(sim.NT,np.float32)
                for group,a in physics.activation_by_group().items():
                    field+=sim.tet_mask_for_muscles(group).astype(np.float32)*a
                route.append(dict(pose=pose_name,native_field_max_error=float(np.max(abs(field-selected))),
                                  physical_activations=physics.activation_by_group()))
                assert route[-1]['native_field_max_error']<1e-6
                sim.pos.assign(seed);sim.pprev.assign(seed);sim.vel.zero_()
                for _ in range(steps):advance(bones,field)
                wp.synchronize();p=sim.positions_np().astype(float)
                delta=np.linalg.norm(p[surface]-snapshots['active'][surface],axis=1)*1000
                route[-1].update(surface_rms_vs_direct_mm=float(np.sqrt(np.mean(delta**2))),
                                 max_vs_direct_mm=float(delta.max()),metrics=metrics(p))
                np.savez(output/f'{pose_name}-physical-route.npz',positions=p,bones=bones)
            atomic_json(output/'progress.json',dict(pose=pose_name,profile=name,completed_rows=len(rows)))
            atomic_json(output/'partial-result.json',dict(rows=rows,physical_route=route))
    np.savez(output/'topology.npz',rest=rest,tets=cells,biceps_ids=ids,biceps_tets=selected,
             surface=surface,belly=belly,basis=basis,triangles=sim.surf_flat,bone_triangles=recorded.tris,
             bone_right_ids=np.unique(physics.registration['triangles'][np.char.startswith(physics.registration['bone_names'].astype(str)[physics.registration['bone_groups']],'R_')]))
    result=dict(ok=True,scope='Same rest/topology/fibers/mass/hardpins; fixed diagnostic bones, common seeded state per profile',
                steps_per_level=steps,rows=rows,physical_route=route,geometry_accepted=False,
                rest_sha256=hashlib.sha256(rest.tobytes()).hexdigest())
    atomic_json(output/'result.json',result)
    print(json.dumps(result),flush=True)


def review(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from pathlib import Path
    output=Path(output)
    data=json.loads((output/'result.json').read_text())
    topo=np.load(output/'topology.npz');ids=topo['biceps_ids'];basis=topo['basis']
    cases=list(dict.fromkeys((r['pose'],r['profile']) for r in data['rows']))
    fig,axes=plt.subplots(2,2,figsize=(12,9),layout='constrained')
    center=topo['rest'][ids].mean(0)@basis
    for column,profile in enumerate(['old-bone-only','early-free-belly']):
        for label,color in [('passive','#777777'),('active','#bb3b35')]:
            p=np.load(output/f'source40-{profile}-{label}.npz')['positions']
            xyz=(p@basis-center)*1000
            axes[0,column].scatter(xyz[ids,1],xyz[ids,2],s=3,alpha=.5,color=color,label=label)
        ax=axes[0,column];ax.set_aspect('equal');ax.set_xlim(-80,80)
        ax.set_title('Soft bone ties ON' if column==0 else 'Soft bone ties OFF')
        ax.set_xlabel('Transverse position (mm)');ax.set_ylabel('Longitudinal position (mm)');ax.legend()
    rms=[];volume=[];labels=[]
    for pose,profile in cases:
        passive=next(r for r in data['rows'] if (r['pose'],r['profile'],r['level'])==(pose,profile,'passive'))
        active=next(r for r in data['rows'] if (r['pose'],r['profile'],r['level'])==(pose,profile,'active'))
        rms.append(active['surface_rms_mm']);volume.append(active['volume_ratio']/passive['volume_ratio']*100)
        labels.append(pose+' / '+profile)
    for ax,values,title in [(axes[1,0],rms,'Surface displacement, activation 0 to 1 (RMS mm)'),
                            (axes[1,1],volume,'Active / passive absolute tet volume (%)')]:
        bars=ax.barh(labels,values,color='#ad3e37');ax.invert_yaxis();ax.set_title(title,fontsize=10)
        ax.bar_label(bars,fmt='%.2f',padding=3);ax.set_xlim(0,max(values)*1.15)
        ax.tick_params(axis='y',labelsize=8)
    fig.suptitle('Native activation A/B: fixed source pose / matched hinge, 24 QS steps per level')
    fig.savefig(output/'comparison.png',dpi=150);plt.close(fig)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Review saved regression states without a new solve')
    parser.add_argument('--review',required=True)
    review(parser.parse_args().review)
