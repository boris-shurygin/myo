"""Native rigid-invariance fixtures for the saved author-style MG cage."""
import json
import hashlib
from pathlib import Path

import numpy as np
import warp as wp

from rlmuscle_stream import atomic_json
from rlmuscle_worker import tet_jacobians


@wp.kernel
def restrict_dense_rows(offsets:wp.array(dtype=int), indices:wp.array(dtype=int),
                        values:wp.array(dtype=wp.float64), source:wp.array(dtype=wp.vec3),
                        target:wp.array(dtype=wp.vec3)):
    row=wp.tid()
    total=wp.vec3d(0.0,0.0,0.0)
    for k in range(offsets[row],offsets[row+1]):
        p=source[indices[k]]
        total=total+values[k]*wp.vec3d(wp.float64(p[0]),wp.float64(p[1]),wp.float64(p[2]))
    target[row]=wp.vec3(wp.float32(total[0]),wp.float32(total[1]),wp.float32(total[2]))


def affine_transfer(sim,args):
    """Isolated nullspace completion: retain affine motions of unsupported nodes.

    R = P+ + (Xc - P+ Xf) Xf+. For full-rank consistent P the added term
    vanishes. For the actual rank-deficient cage this selects a rest/affine
    compatible gauge instead of assigning invisible corners to world zero.
    This is OUR extension of the paper's full-rank assumption.
    """
    from rlmuscle_study import CAGE
    from muscle.mg.mg import _rest_B_p3ref
    from muscle.mg.kernel import scatter_target_kernel
    d=np.load(CAGE)
    rest=sim.pos0_np.astype(float)
    coarse=d['coarse_pos'].astype(float);ctet=d['coarse_tet']
    weights=np.column_stack((1-d['uvw'].astype(float).sum(1),d['uvw']))
    vm=np.full(sim.NV,-1,np.int32)
    for i in range(4):vm[sim.tet_np[:,i]]=sim.muscle_id_np
    offsets=np.zeros(len(coarse)+1,np.int32)
    row_indices=[None]*len(coarse);row_values=[None]*len(coarse)
    blocks=[]
    for mid in np.unique(vm):
        ids=np.flatnonzero(vm==mid)
        corners=ctet[d['cage_idx'][ids]]
        base=int(d['blk_base'][corners[0,0]])
        size=int(d['blk_dim'][base])
        p=np.zeros((len(ids),size))
        np.add.at(p,(np.repeat(np.arange(len(ids)),4),(corners-base).ravel()),weights[ids].ravel())
        # Match the author's rcond=1e-8 on P.T@P without squaring its condition.
        ri=np.linalg.pinv(p,rcond=1e-4)
        center=rest[ids].mean(0)
        scale=np.linalg.norm(np.ptp(rest[ids],axis=0))
        xf=np.column_stack((np.ones(len(ids)),(rest[ids]-center)/scale))
        xc=np.column_stack((np.ones(size),(coarse[base:base+size]-center)/scale))
        ri=ri+(xc-ri@xf)@np.linalg.pinv(xf,rcond=1e-12)
        affine_error=float(np.max(np.abs(ri@xf-xc)))
        assert affine_error<1e-8
        blocks.append(dict(muscle=sim.muscle_id_strings[mid],rows=size,columns=len(ids),
            affine_error=affine_error,projector_error=float(np.max(np.abs(p@ri@p-p))),
            max_abs_R=float(np.abs(ri).max())))
        for i in range(size):
            row_indices[base+i]=ids.astype(np.int32)
            row_values[base+i]=ri[i]
            offsets[base+i+1]=len(ids)
    assert all(v is not None for v in row_values)
    np.cumsum(offsets,out=offsets)
    indices=np.concatenate(row_indices);values=np.concatenate(row_values)
    np.savez(args.output/'affine-transfer.npz',offsets=offsets,indices=indices,values=values)
    atomic_json(args.output/'affine-transfer.json',dict(blocks=blocks,
        cage_sha256=hashlib.sha256(CAGE.read_bytes()).hexdigest(),
        fine_sha256=hashlib.sha256(Path(sim.rest_path).read_bytes()).hexdigest(),
        rcond_P=1e-4,weights_changed=False,fine_geometry_changed=False,
        extension='Our affine nullspace completion, not a shipped author operator'))
    gpu_offsets=wp.array(offsets,dtype=int,device=sim._device)
    gpu_indices=wp.array(indices,dtype=int,device=sim._device)
    gpu_values=wp.array(values,dtype=wp.float64,device=sim._device)
    def apply(source,target):
        wp.launch(restrict_dense_rows,dim=sim.coarse_NV,
            inputs=[gpu_offsets,gpu_indices,gpu_values,source,target],device=sim._device)
    def restrict_state():apply(sim.pos,sim.coarse_pos)
    def restrict_target():
        wp.launch(scatter_target_kernel,dim=sim.NCONS,
            inputs=[sim.pts,sim.target_pos,sim.rest_offset,sim.fine_target_dense],device=sim._device)
        apply(sim.fine_target_dense,sim.coarse_target_pos)
    sim._restrict_cage=restrict_state
    sim._refresh_coarse_target=restrict_target
    # R(rest fine) now reproduces the saved, unmodified baked cage rest.
    # Native constitutive helper and the original masses/BC/materials remain.
    sim.coarse_B.assign(_rest_B_p3ref(coarse,ctet))
    sim.coarse_pos.assign(d['coarse_pos'])
    sim.coarse_prev.assign(d['coarse_pos'])
    return blocks


def fixture(args):
    from example.humanV2 import build_humanV2_sim
    from rlmuscle_study import config, CAGE
    cfg=config('mg-sync')
    for c in cfg['constraints']:
        if c.get('name')=='belly_attach':c['stiffness']=1e6
        if c.get('name')=='muscleToBonePin':c['region']='pinmask'
    sim=build_humanV2_sim(cfg)
    if 'affine' in args.variant:affine_transfer(sim,args)
    rest=sim.positions_np().copy()
    tets=sim.tet_idx.numpy()
    d=np.load(CAGE)
    coarse_rest=d['coarse_pos'].copy()
    # Actual native restriction, not an algebra-only q0 estimate.
    sim._restrict_cage();wp.synchronize()
    restricted_rest=sim.coarse_pos.numpy().copy()
    before_coarse=dict(max_restricted_vs_baked_m=float(np.linalg.norm(restricted_rest-coarse_rest,axis=1).max()),
        relative_to_baked_quality=tet_jacobians(coarse_rest,restricted_rest,d['coarse_tet']))
    rows=[]
    theta=.7
    rotation=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1]],np.float32)
    cases=[('rest',np.eye(3,dtype=np.float32),np.zeros(3,np.float32)),
           ('translation',np.eye(3,dtype=np.float32),np.array([.2,-.3,.15],np.float32)),
           ('rotation_translation',rotation,np.array([.2,-.3,.15],np.float32))]
    for name,r,tr in cases:
        target=(rest@r.T+tr).astype(np.float32)
        sim.pos.assign(target)
        sim.target_pos.assign(target);sim.rest_offset.zero_()
        previous=target.copy()
        for i in range(10):
            sim._hpbd_vcycle();wp.synchronize()
            p=sim.positions_np()
            q=tet_jacobians(rest,p,tets)
            delta=float(np.linalg.norm(p-target,axis=1).max())
            row=dict(case=name,cycle=i+1,fine_max_change_mm=delta*1000,
                cycle_drift_mm=float(np.linalg.norm(p-previous,axis=1).max()*1000),
                native_coarse_inverted=int(sim.count_coarse_inverted()),**q)
            rows.append(row);previous=p.copy()
            if i==0 or i==9:
                np.savez(args.output/f'{name}-{i+1:02d}.npz',positions=p,expected=target,
                    coarse_positions=sim.coarse_pos.numpy(),coarse_baked_rest=coarse_rest)
            if not q['finite'] or q['inverted']:break
    atomic_json(args.output/'result.json',dict(variant=args.variant,native_vcycles=True,
        fine_FEM_iterations=0,hard_pins=int(sim.pin_active.numpy().sum()),
        coarse_rest=before_coarse,states=rows,
        rigid_invariance_passed=all(r['finite'] and r['inverted']==0 and r['fine_max_change_mm']<.01 for r in rows),
        accepted_teacher=False,scope='No tissue loading: whole-mesh rigid transforms must not receive deformation from MG'))
    print(json.dumps(rows))
