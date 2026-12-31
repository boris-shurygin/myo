"""Read-only anchor/bone diagnostics on native targets and a captured live surface."""
import json
from pathlib import Path
import numpy as np
import warp as wp

from rlmuscle_stream import StateStream,atomic_json


@wp.kernel
def distances(mesh:wp.uint64,p:wp.array(dtype=wp.vec3),phi:wp.array(dtype=float),normal_phi:wp.array(dtype=float)):
    i=wp.tid();point=p[i]
    a=wp.mesh_query_point_sign_winding_number(mesh,point,0.5)
    b=wp.mesh_query_point_sign_normal(mesh,point,0.5)
    value=float(.5);nvalue=float(.5)
    if a.result:value=wp.length(point-wp.mesh_eval_position(mesh,a.face,a.u,a.v))*a.sign
    if b.result:nvalue=wp.length(point-wp.mesh_eval_position(mesh,b.face,b.u,b.v))*b.sign
    phi[i]=value;normal_phi[i]=nvalue


def query(mesh,p):
    points=wp.array(np.ascontiguousarray(p,np.float32),dtype=wp.vec3,device='cuda:0')
    phi=wp.empty(len(p),dtype=float,device='cuda:0');normal=wp.empty_like(phi)
    wp.launch(distances,dim=len(p),inputs=[mesh.id,points,phi,normal],device='cuda:0')
    return phi.numpy(),normal.numpy()


def closed_fixture(args):
    from types import SimpleNamespace
    from muscle.util.geo_io import GeoFile
    from example.humanV2 import AnimatedBoneMeshCollider
    from rlmuscle_closed_bones import ClosedBoneContact
    from rlmuscle_mujoco import ROOT
    snapshot=np.load(ROOT/'.cache/rlmuscle/live-elbow-audit-03/anchor-bone-audit.npz')
    surface=snapshot['live_surface_ids'];initial=snapshot['live_positions'][surface]
    hard=snapshot['hard'][surface]
    geo=GeoFile(str(args.source/'data/humanV2/model/bone/bone_1.geo'))
    source=SimpleNamespace(n_verts=len(snapshot['user_bones']),tris=geo.tet_indices.ravel(),
        positions=lambda frame:snapshot['user_bones'])
    sim=SimpleNamespace(_device='cuda:0',NV=len(initial),nvm=len(initial),start_frame=1,
        pos=wp.array(initial,dtype=wp.vec3),inv_mass=wp.array((~hard).astype(np.float32)))
    bone=AnimatedBoneMeshCollider(sim,source,flip_winding=True,max_push=-1.)
    contact=ClosedBoneContact(sim,bone,args.source)
    rows=[]
    for passes in (4,16,64):
        sim.pos.assign(initial);contact.passes=passes;contact();wp.synchronize()
        current=sim.pos.numpy()
        phi=np.min([query(mesh,current)[0] for mesh in contact.meshes],axis=0)
        row=dict(passes=passes,free_inside_1mm=int(((phi<-.001)&~hard).sum()),
            free_inside_01mm=int(((phi<-.0001)&~hard).sum()),max_depth_mm=float(max(0,-phi[~hard].min())*1000),
            hard_error_m=float(np.max(np.abs(current[hard]-initial[hard]))))
        rows.append(row)
        np.save(args.output/f'projection-{passes}.npy',current)
    atomic_json(args.output/'result.json',dict(ok=True,rows=rows,scope='Actual saved user surface, native closed-solid projection only'))
    print(json.dumps(rows),flush=True)


def held_solve(sim,driver,physics,output,steps):
    import mujoco
    from rlmuscle_worker import tet_jacobians
    from rlmuscle_closed_bones import ClosedBoneContact
    contact=next(c for c in sim.collision_solvers if isinstance(c,ClosedBoneContact))
    hard=np.zeros(sim.NV,bool);hard[sim._pin_pts_np[sim.pin_active.numpy().astype(bool)]]=True
    surface=np.unique(np.asarray(sim.surf_flat))
    mask=sim.tet_mask_for_muscles('R_bicepsBrachialis').astype(np.float32)
    target=np.radians(123.34425442239241)-physics.offset
    frame=1
    for angle in list(np.linspace(0,target,171)[1:])+[target]*steps:
        frame+=1;physics.data.qpos[0]=angle+physics.qref;mujoco.mj_forward(physics.model,physics.data)
        sim._bone_pos_stack={};driver.collider._bone_stack={}
        sim.set_fiber_activation(mask*min(1.,frame/60))
        driver.step_frame(frame)
    wp.synchronize();p=sim.positions_np()
    phi=np.min([query(mesh,p)[0] for mesh in contact.meshes],axis=0)
    free=surface[~hard[surface]]
    hard_error=float(np.max(np.abs(p[hard]-sim.target_pos.numpy()[hard])))
    report=dict(ok=True,scope='Actual same-profile QS FEM to captured user angle, full activation; not equilibrium proof',
        steps=frame-1,angle_deg=123.34425442239241,free_surface_inside_1mm=int((phi[free]<-.001).sum()),
        free_surface_inside_01mm=int((phi[free]<-.0001).sum()),max_free_depth_mm=float(max(0,-phi[free].min())*1000),
        hard_error_m=hard_error,quality=tet_jacobians(sim.pos0_np,p,sim.tet_idx.numpy()))
    np.savez(output/'held-particles.npz',positions=p,bones=physics.bones())
    atomic_json(output/'result.json',report)
    assert report['free_surface_inside_01mm']==0 and hard_error<1e-6
    print(json.dumps(report),flush=True)


def run(sim,driver,physics,output,source):
    import mujoco
    from muscle.util.geo_io import GeoFile
    from rlmuscle_mujoco import ROOT
    live=ROOT/'.cache/unreal/rlmuscle-20261219-215424'
    scene=json.loads((live/'scene.json').read_text())
    packet=json.loads((live/'physics-live.json').read_text())
    stream=StateStream(live/'state.bin',scene['stream_vertices'])
    try:state=stream.read()
    finally:stream.close()
    if state is None or state['step']!=packet['tissue_step']:raise RuntimeError('Capture is not a synchronized saved user state')
    display=np.frombuffer(state['payload'],dtype='<f4').reshape(-1,3)[:len(scene['vertices'])]
    display=((display.astype(float)/100+np.array(scene['center_m']))[:,[0,2,1]])
    crop_ids=np.load(live/'arm-vertex-ids.npy');ids=np.load(live/'vertex-ids.npy')
    inverse=np.full(int(crop_ids.max())+1,-1,int);inverse[crop_ids]=np.arange(len(crop_ids))
    display_ids=inverse[ids]
    allpoints=sim.pos0_np.copy();allpoints[display_ids]=display
    surface=np.unique(display_ids)
    hard=np.zeros(sim.NV,bool);hard[sim._pin_pts_np[sim.pin_active.numpy().astype(bool)]]=True
    bone_geo=GeoFile(str(source/'data/humanV2/model/bone/bone_1.geo'))
    names=bone_geo.prim_attr_strings('muscle_id');groups=bone_geo.prim_attr('muscle_id')
    triangles=np.asarray(physics.registration['triangles'])
    bound=np.asarray(groups)[sim._anchor_face.numpy()]
    mid=np.full(sim.NV,-1,int)
    for j in range(4):mid[sim.tet_np[:,j]]=sim.muscle_id_np
    allrows=[];rest_depth={};rest_bone=np.array(physics.registration['rest'])
    physics.data.qpos[:]=packet['qpos'];mujoco.mj_forward(physics.model,physics.data)
    sim._bone_pos_stack={};driver.collider._bone_stack={}
    sim._update_slide_target(10001);driver.collider.set_frame(10001)
    target=sim.target_pos.numpy();moving_bone=physics.bones()
    observed_hard=surface[hard[surface]]
    harderror=float(np.linalg.norm(allpoints[observed_hard]-target[observed_hard],axis=1).max())
    closures={};meshfaces={}
    for bone in ('R_humerus','R_ulna','R_radius'):
        faces=triangles[groups==names.index(bone)].copy()
        edges=np.concatenate((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]))
        _,counts=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)
        closures[bone]=dict(boundary_edges=int((counts==1).sum()),nonmanifold_edges=int((counts>2).sum()))
        v=rest_bone[faces].astype(float)
        if np.einsum('ij,ij->i',v[:,0],np.cross(v[:,1],v[:,2])).sum()<0:faces=faces[:,[0,2,1]]
        meshfaces[bone]=faces
        mesh=wp.Mesh(points=wp.array(rest_bone,dtype=wp.vec3),indices=wp.array(faces.ravel(),dtype=int),
            support_winding_number=True,bvh_constructor='sah')
        rest_depth[bone]=query(mesh,sim.pos0_np)[0]
    snapshots={}
    for label,qpos in (('rest',physics.qref),('user',float(packet['qpos'][0])),('deep',np.radians(141.2)+physics.qref-physics.offset)):
        physics.data.qpos[0]=qpos;mujoco.mj_forward(physics.model,physics.data)
        sim._bone_pos_stack={};driver.collider._bone_stack={}
        sim._update_slide_target(11000+len(snapshots));driver.collider.set_frame(11000+len(snapshots))
        target=sim.target_pos.numpy();bonepos=physics.bones()
        whole_phi=None;whole_normal=None
        if label=='user':
            whole=wp.Mesh(points=wp.array(bonepos,dtype=wp.vec3),indices=wp.array(driver.collider.tris_flat,dtype=int),
                support_winding_number=True,bvh_constructor='sah')
            whole_phi,whole_normal=query(whole,allpoints[surface])
        for bone,faces in meshfaces.items():
            mesh=wp.Mesh(points=wp.array(bonepos,dtype=wp.vec3),indices=wp.array(faces.ravel(),dtype=int),
                support_winding_number=True,bvh_constructor='sah')
            phi,normal=query(mesh,target)
            inside=hard & (phi<-.001)
            foreign=inside & (bound!=names.index(bone))
            new=inside & (rest_depth[bone]>-.001)
            examples=[]
            for index in np.flatnonzero(inside)[np.argsort(phi[inside])[:12]]:
                examples.append(dict(vertex=int(index),source_vertex=int(crop_ids[index]),
                    muscle=sim.muscle_id_strings[mid[index]],bound_bone=names[bound[index]],
                    depth_mm=float(-phi[index]*1000),rest_depth_mm=float(-rest_depth[bone][index]*1000)))
            row=dict(pose=label,bone=bone,hard_inside_1mm=int(inside.sum()),hard_foreign_inside_1mm=int(foreign.sum()),
                newly_inside_1mm=int(new.sum()),max_hard_depth_mm=float(max(0,-phi[hard].min())*1000),examples=examples)
            if label=='user':
                actual,actual_normal=query(mesh,allpoints[surface])
                free_inside=(actual<-.001)&~hard[surface]
                row.update(surface_inside_1mm=int((actual<-.001).sum()),free_surface_inside_1mm=int(free_inside.sum()),
                    max_free_surface_depth_mm=float(max(0,-actual[~hard[surface]].min())*1000),
                    missed_by_bone_normal=int((free_inside & (actual_normal>=0)).sum()),
                    missed_by_whole_normal=int((free_inside & (whole_normal>=0)).sum()),
                    missed_by_whole_winding=int((free_inside & (whole_phi>=0)).sum()),
                    worst_free_points=[dict(vertex=int(surface[k]),source_vertex=int(crop_ids[surface[k]]),
                        muscle=sim.muscle_id_strings[mid[surface[k]]],bound_bone=names[bound[surface[k]]],
                        actual_depth_mm=float(-actual[k]*1000),whole_normal_phi_mm=float(whole_normal[k]*1000),
                        target_depth_mm=float(-phi[surface[k]]*1000)) for k in np.flatnonzero(free_inside)[np.argsort(actual[free_inside])[:12]]])
            allrows.append(row)
        snapshots[label]=dict(targets=target,bones=bonepos)
    np.savez(output/'anchor-bone-audit.npz',hard=hard,bound_bone=bound,live_surface_ids=surface,
        live_positions=allpoints,rest=sim.pos0_np,**{label+'_'+key:value for label,snap in snapshots.items() for key,value in snap.items()})
    # Apply the real legacy and closed-solid contact operators to the exact
    # observed surface points. No material solve or physical pose is changed.
    from types import SimpleNamespace
    from example.humanV2 import AnimatedBoneMeshCollider
    from rlmuscle_mujoco import PhysicalBoneSource
    from rlmuscle_closed_bones import ClosedBoneContact
    physics.data.qpos[:]=packet['qpos'];mujoco.mj_forward(physics.model,physics.data)
    initial=allpoints[surface].copy()
    fake=SimpleNamespace(_device='cuda:0',NV=len(surface),nvm=len(surface),start_frame=1,
        pos=wp.array(initial,dtype=wp.vec3),inv_mass=wp.array((~hard[surface]).astype(np.float32)))
    legacy=AnimatedBoneMeshCollider(fake,PhysicalBoneSource(physics),flip_winding=True,max_push=-1.)
    fixed=ClosedBoneContact(fake,legacy,source)
    def depths():
        p=fake.pos.numpy();values=[]
        for mesh in fixed.meshes:values.append(query(mesh,p)[0])
        phi=np.min(values,axis=0);free=~hard[surface]
        return dict(free_inside_1mm=int(((phi<-.001)&free).sum()),max_free_depth_mm=float(max(0,-phi[free].min())*1000),
            hard_error_m=float(np.max(np.abs(p[~free]-initial[~free]))))
    projection=[dict(stage='before',**depths())]
    for _ in range(10):legacy()
    projection.append(dict(stage='legacy10',**depths()))
    fixed();wp.synchronize()
    projection.append(dict(stage='closed4',**depths()))
    np.save(output/'projected-surface.npy',fake.pos.numpy())
    atomic_json(output/'result.json',dict(ok=True,scope='Actual native hard targets and saved user surface; no FEM steps, no rig edits',
        source_session=str(live),user_angle_deg=packet['angle_deg'],hard_surface_target_max_error_m=harderror,
        hard_surface_count=len(observed_hard),hard_count=int(hard.sum()),closed_bones=closures,rows=allrows,
        projection_fixture=projection))
    print(json.dumps(dict(ok=True,hard_surface_error_m=harderror,rows=[{k:v for k,v in r.items() if k!='examples'} for r in allrows])),flush=True)
