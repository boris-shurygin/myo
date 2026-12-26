"""Matched native arm MG controls and solver-independent diagnostic USD export.

Fine material, tendon pins, soft ties and rest geometry are identical on/off.
This short clip is an interoperability fixture, not equilibrated training data.
"""
import hashlib
import json
from pathlib import Path
import time

import numpy as np


def boundary(tets, rest):
    faces=np.concatenate([tets[:,[1,2,3]],tets[:,[0,3,2]],tets[:,[0,1,3]],tets[:,[0,2,1]]])
    keys=np.sort(faces,axis=1)
    _,first,counts=np.unique(keys,axis=0,return_index=True,return_counts=True)
    faces=faces[first[counts==1]]
    # The source tet convention can be either sign; orient against the mesh center
    # per owning cell, not a global centroid of a non-convex muscle.
    owner=np.tile(np.arange(len(tets)),4)[first[counts==1]]
    tri=rest[faces];centers=rest[tets[owner]].mean(1)
    inward=np.einsum('ij,ij->i',np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),centers-tri[:,0])>0
    faces[inward]=faces[inward][:,[0,2,1]]
    ids,inv=np.unique(faces,return_inverse=True)
    return ids,inv.reshape(-1,3).astype(np.int32)


def run(args):
    import warp as wp
    if not 3<=args.frames<=300:raise ValueError('This transient import fixture permits 3..300 samples, not a 40000-frame cache')
    wp.config.kernel_cache_dir=str(Path(__file__).resolve().parents[1]/'.cache/rlmuscle/warp-kernels')
    from example.humanV2 import build_humanV2_sim
    from rlmuscle_study import config, CAGE, validate_cage
    from rlmuscle_mg_study import affine_transfer
    from rlmuscle_stream import atomic_json
    from rlmuscle_worker import tet_jacobians
    mg=args.variant=='mg-cache-on'
    cfg=config('mg-sync' if mg else 'quasi')
    # Restore the original moving-body soft BC in BOTH controls.
    original=json.loads((args.source/'data/humanV2/config/humanV2.json').read_text())
    source_tie=next(c for c in original['constraints'] if c.get('name')=='belly_attach')
    next(c for c in cfg['constraints'] if c.get('name')=='belly_attach').update(source_tie)
    cfg['demo']['self_collision']['method']='none'
    cfg['demo']['collision']['enabled']=False
    atomic_json(args.output/'effective-config.json',cfg)
    sim=build_humanV2_sim(cfg)
    if mg:
        validate_cage(cfg['rest_path'])
        affine_transfer(sim,args)
    rest=sim.positions_np().copy();tets=sim.tet_idx.numpy()
    hard=sim.pin_active.numpy().astype(bool)
    mask=sim.tet_mask_for_muscles('R_bicepsBrachialis').astype(np.float32)
    ids,faces=boundary(tets,rest)
    np.savez(args.output/'topology.npz',rest=rest,tets=tets,hard_mask=hard,
             surface_ids=ids,surface_triangles=faces)
    frames=[];rows=[];previous=rest.copy()
    # Explicit bounded transient test: do not call this an equilibrium sweep.
    for i in range(args.frames):
        a=0. if i<args.frames//3 else .5 if i<2*args.frames//3 else 1.
        sim.set_fiber_activation(mask*a)
        wp.synchronize();start=time.perf_counter();sim.step_frame(1);wp.synchronize()
        elapsed=time.perf_counter()-start
        p=sim.positions_np().copy();q=tet_jacobians(rest,p,tets)
        target=sim.target_pos.numpy()+sim.rest_offset.numpy()
        # Native activation is indexed by the same fine muscle tets.
        actual=sim.activation.numpy()
        native_error=float(np.max(np.abs(actual[:len(mask)]-mask*a)))
        row=dict(frame=i,step=i+1,source_bone_frame=1,activation=a,
                 native_activation_error=native_error,solve_ms=elapsed*1000,
                 drift_mm=float(np.linalg.norm(p-previous,axis=1).max()*1000),
                 hard_error_mm=float(np.linalg.norm(p[hard]-target[hard],axis=1).max()*1000),**q)
        if mg:row['coarse_inverted']=int(sim.count_coarse_inverted())
        rows.append(row);frames.append(p);previous=p
        if not q['finite']:raise RuntimeError('Nonfinite native cache')
        if i%10==0:
            atomic_json(args.output/'progress.json',row)
            print(json.dumps(row),flush=True)
    frames=np.asarray(frames,np.float32)
    np.savez_compressed(args.output/'native-cache.npz',positions=frames,activation=np.array([r['activation'] for r in rows],np.float32),
                        frame=np.arange(len(rows)),bone_frame=np.ones(len(rows),np.int32))
    (args.output/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    result=dict(ok=True,multigrid=mg,frames=len(rows),hard_pins=int(hard.sum()),
        fine_vertices=len(rest),fine_tets=len(tets),surface_vertices=len(ids),surface_triangles=len(faces),
        median_solve_ms=float(np.median([r['solve_ms'] for r in rows[1:]])),last=rows[-1],
        max_inverted=max(r['inverted'] for r in rows),geometry_stabilized=False,
        force_equilibrium_verified=False,accepted_teacher=False,
        purpose='Transient fixed-pose cache/import interoperability, not production training',
        native_cache_sha256=hashlib.sha256((args.output/'native-cache.npz').read_bytes()).hexdigest(),
        fine_rest_sha256=hashlib.sha256(Path(cfg['rest_path']).read_bytes()).hexdigest(),
        cage_sha256=hashlib.sha256(CAGE.read_bytes()).hexdigest() if mg else None)
    atomic_json(args.output/'result.json',result)
    export_usd(args.output)


def export_usd(folder):
    """Export skinning carrier + actual surface samples, stable vertex identities.

    One fixed root is sufficient for this isometric fixture. It is not the
    moving-bone rig. AnimSequence receives the measured activation as a curve
    in UE; the input and target share a single inclusive 30Hz clock.
    """
    from pxr import Usd,UsdGeom,UsdSkel,Gf,Vt,Sdf
    from rlmuscle_stream import atomic_json
    folder=Path(folder);d=np.load(folder/'topology.npz');c=np.load(folder/'native-cache.npz')
    ids=d['surface_ids'];faces=d['surface_triangles'];rest=d['rest'][ids].copy()
    frames=c['positions'][:,ids].copy()
    # Both files share explicit UE cm, Z-up. USD stage translator handles handedness.
    rest*=100;frames*=100
    for name in ('carrier','deformation'):
        stage=Usd.Stage.CreateNew(str(folder/(name+'.usda')))
        UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z);UsdGeom.SetStageMetersPerUnit(stage,.01)
        stage.SetFramesPerSecond(30);stage.SetTimeCodesPerSecond(30)
        stage.SetStartTimeCode(0);stage.SetEndTimeCode(len(frames)-1)
        root=UsdSkel.Root.Define(stage,'/Rig') if name=='carrier' else UsdGeom.Xform.Define(stage,'/Cache')
        stage.SetDefaultPrim(root.GetPrim())
        mesh=UsdGeom.Mesh.Define(stage,str(root.GetPath())+'/Muscles')
        mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateOrientationAttr('rightHanded')
        mesh.CreateFaceVertexCountsAttr([3]*len(faces));mesh.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(rest))
        if name=='carrier':
            sk=UsdSkel.Skeleton.Define(stage,'/Rig/Skeleton');sk.CreateJointsAttr(['root'])
            sk.CreateBindTransformsAttr([Gf.Matrix4d(1)]);sk.CreateRestTransformsAttr([Gf.Matrix4d(1)])
            bind=UsdSkel.BindingAPI.Apply(mesh.GetPrim());bind.CreateSkeletonRel().SetTargets([sk.GetPath()])
            bind.CreateGeomBindTransformAttr(Gf.Matrix4d(1))
            bind.CreateJointIndicesPrimvar(False,1).Set([0]*len(rest))
            bind.CreateJointWeightsPrimvar(False,1).Set([1.]*len(rest))
            anim=UsdSkel.Animation.Define(stage,'/Rig/Animation');anim.CreateJointsAttr(['root'])
            UsdSkel.BindingAPI.Apply(sk.GetPrim()).CreateAnimationSourceRel().SetTargets([anim.GetPath()])
            for f in range(len(frames)):
                anim.CreateTranslationsAttr().Set([Gf.Vec3f(0)],f)
                anim.CreateRotationsAttr().Set([Gf.Quatf(1)],f)
                anim.CreateScalesAttr().Set([Gf.Vec3h(1)],f)
        else:
            for f,p in enumerate(frames):mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(p),f)
        stage.GetRootLayer().Save()
    # Independently decode every written native point sample and topology.
    stage=Usd.Stage.Open(str(folder/'deformation.usda'));mesh=UsdGeom.Mesh(stage.GetPrimAtPath('/Cache/Muscles'))
    decoded=np.array([np.asarray(mesh.GetPointsAttr().Get(f)) for f in range(len(frames))])
    error=float(np.abs(decoded-frames).max());assert error<1e-4
    np.testing.assert_array_equal(np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3),faces)
    atomic_json(folder/'export.json',dict(ok=True,frames=len(frames),fps=30,units='centimeters',
        topology_fixed=True,vertices=len(rest),triangles=len(faces),max_usd_roundtrip_cm=error,
        inputs='fixed root bone + actual per-frame BicepsActivation curve',
        pose_scope='isometric fixture only',activation=c['activation'].tolist(),
        accepted_teacher=False,source='actual native fine particles, no surface correction'))


def review(first,second,output):
    import sys
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/'data/rlmuscle-experiment/source-4958a494a2b0/src'))
    from muscle.util.geo_io import GeoFile
    from rlmuscle_stream import atomic_json
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    first,second,output=map(Path,(first,second,output));output.mkdir(parents=True,exist_ok=False)
    a=np.load(first/'topology.npz');b=np.load(second/'topology.npz')
    for k in a.files:np.testing.assert_array_equal(a[k],b[k])
    ca=np.load(first/'native-cache.npz');cb=np.load(second/'native-cache.npz')
    for k in ('activation','frame','bone_frame'):np.testing.assert_array_equal(ca[k],cb[k])
    cfg_a=json.loads((first/'effective-config.json').read_text());cfg_b=json.loads((second/'effective-config.json').read_text())
    assert cfg_a['constraints']==cfg_b['constraints'] and cfg_a['total_mass']==cfg_b['total_mass']
    ra=json.loads((first/'result.json').read_text());rb=json.loads((second/'result.json').read_text())
    atomic_json(output/'comparison.json',dict(fine_topology_and_pins_exact=True,
        fine_constraints_and_mass_exact=True,inputs_exact=True,off=ra,on=rb,
        speedup_per_step=ra['median_solve_ms']/rb['median_solve_ms'],
        time_to_tolerance_measured=False,accepted_teacher=False))
    geo=GeoFile(str(root/'.cache/unreal/rlmuscle-arm-final-01/right-arm-rest.geo'))
    mid=geo.prim_attr_strings('muscle_id').index('R_bicepsBrachialis')
    cells=a['tets'][geo.prim_attr('muscle_id')==mid]
    ids,faces=boundary(cells,a['rest'])
    snapshots=[a['rest'][ids],ca['positions'][-1,ids],cb['positions'][-1,ids]]
    center=snapshots[0].mean(0);extent=np.ptp(np.concatenate(snapshots),axis=0)+.03
    for azimuth in (30,210):
        fig=plt.figure(figsize=(15,7),facecolor='#11151b')
        for i,(name,points) in enumerate(zip(('Passive rest','MG OFF | a=1 | transient','MG ON | a=1 | transient'),snapshots)):
            ax=fig.add_subplot(1,3,i+1,projection='3d',facecolor=fig.get_facecolor())
            p=points-center
            colors=np.tile([.62,.16,.13,1.],(len(faces),1))
            ax.add_collection3d(Poly3DCollection(p[faces],facecolors=colors,linewidth=0,shade=True,
                lightsource=LightSource(azdeg=30,altdeg=45)))
            ax.set(xlim=(-extent[0]/2,extent[0]/2),ylim=(-extent[1]/2,extent[1]/2),zlim=(-extent[2]/2,extent[2]/2))
            ax.set_box_aspect(extent.copy(),zoom=1.2);ax.view_init(elev=10,azim=azimuth)
            ax.set_proj_type('ortho');ax.set_axis_off();ax.set_title(name,color='white')
        fig.text(.03,.94,'Same arm biceps, source pose 1, same camera / scale / light',color='white',fontsize=14)
        fig.text(.03,.04,'Actual native particles. No surface correction. These states have NOT converged.',color='white')
        fig.savefig(output/f'biceps-{azimuth}.png',dpi=130);plt.close(fig)


if __name__=='__main__':
    import sys
    if sys.argv[1]=='--review':review(*sys.argv[2:])
    else:export_usd(Path(sys.argv[1]))
