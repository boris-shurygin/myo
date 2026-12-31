"""Finite native checks for muscle springs and filtered elbow motion."""
import json
from pathlib import Path
import numpy as np
import warp as wp

from rlmuscle_stream import atomic_json


def fixtures(args):
    from muscle.mg.kernel import solve_m2m_glue_kernel
    from muscle.util.geo_io import GeoFile
    from muscle.util.bone_source import GeoBoneSource
    from rlmuscle_arm_stand import ElbowStandSource,rigid_fit
    from rlmuscle_muscle_links import reject_bone_crossing
    rows=[]
    initial=np.array([[0,0,0],[.1,0,0]],np.float32)
    for hard in (False,True):
        pos=wp.array(initial,dtype=wp.vec3)
        wp.launch(solve_m2m_glue_kernel,dim=1,inputs=[wp.array([0],dtype=int),wp.array([1],dtype=int),
            wp.array([.05],dtype=float),wp.array([1e-4],dtype=float),wp.array([.001,.001],dtype=float),
            wp.array([int(hard),0],dtype=int),wp.zeros(1,dtype=float),.01,1.,pos])
        p=pos.numpy()
        assert abs(np.linalg.norm(p[1]-p[0])-.05)<.05
        if hard:assert np.array_equal(p[0],initial[0])
        else:assert np.max(np.abs(p.mean(0)-initial.mean(0)))<1e-7
        rows.append(dict(hard=hard,result=p.tolist()))
    vertices=np.array([[0,0,0],[.1,0,0],[0,.1,0],[0,0,.1]],np.float32)
    faces=np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]],np.int32)
    mesh=wp.Mesh(points=wp.array(vertices,dtype=wp.vec3),indices=wp.array(faces.ravel(),dtype=int))
    p=np.array([[-.01,.01,.01],[.11,.01,.01],[-.03,.01,.01],[-.02,.01,.01],
                [.01,.01,.01],[.02,.01,.01]],np.float32)
    rejected=wp.zeros(3,dtype=int)
    wp.launch(reject_bone_crossing,dim=3,inputs=[wp.array(p,dtype=wp.vec3),wp.array([0,2,4],dtype=int),
        wp.array([1,3,5],dtype=int),mesh.id,rejected])
    reject=rejected.numpy()
    assert reject[0]!=0 and reject[1]==0 and reject[2]!=0
    geo=GeoFile(str(args.source/'data/humanV2/model/bone/bone_1.geo'))
    original=GeoBoneSource(str(args.source/'data/humanV2/model/bone'))
    source=ElbowStandSource(original,geo)
    motion=[]
    for frame in (1,20,40,100,160,200):
        p=source.positions(frame)
        r,t=rigid_fit(source.rest[source.hand],p[source.hand])
        hand=float(np.linalg.norm(source.rest[source.hand].astype(float)@r+t-p[source.hand],axis=1).max())
        fixed=float(np.abs(p[source.fixed]-source.rest[source.fixed]).max())
        assert fixed==0 and hand<1e-6
        orig=original.positions(frame)
        ro,to=rigid_fit(source.rest[source.hand],orig[source.hand])
        motion.append(dict(frame=frame,fixed_error_m=fixed,hand_rigid_error_m=hand,
            moving_displacement_m=float(np.linalg.norm(p[source.moving]-source.rest[source.moving],axis=1).max()),
            original_humerus_displacement_m=float(np.linalg.norm(orig[source.humerus]-source.rest[source.humerus],axis=1).max()),
            original_hand_nonrigid_m=float(np.linalg.norm(source.rest[source.hand].astype(float)@ro+to-orig[source.hand],axis=1).max())))
    atomic_json(args.output/'result.json',dict(ok=True,spring_response=rows,bone_filter_flags=reject.tolist(),
        motion=motion,source_geometry_changed=False,scope='Native spring/ray fixture plus actual source bone trajectories; no UE'))
