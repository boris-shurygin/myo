"""One unchanged right biceps, both-end source bindings, measured 90deg bones.

Short native diagnostic, no convergence claim or material changes.
The explicit mask89 variant changes only the activation mask, retaining pins.
"""
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np

from rlmuscle_stream import atomic_json

ROOT=Path(__file__).resolve().parents[1]


def principal(points):
    return np.linalg.svd(points-points.mean(0),full_matrices=False)[2][0]


def bone_angle(physics):
    r=physics.registration;p=physics.bones().astype(float);pivot=r['pivot']
    h=principal(p[r['humerus']]);u=principal(p[r['ulna']])
    if h@(pivot-p[r['humerus']].mean(0))<0:h=-h
    if u@(p[r['hand']].mean(0)-pivot)<0:u=-u
    flex=float(np.degrees(np.arccos(np.clip(h@u,-1,1))))
    return dict(shaft_flexion_deg=flex,internal_angle_deg=180-flex,
                joint_q_deg=float(np.degrees(physics.data.qpos[0])))


def run(args):
    if args.variant=='bicep90-mask89-review':
        from rlmuscle_bicep_mask_trial import review as mask_review
        return mask_review(args)
    if args.variant=='bicep90-review':return review(args)
    from rlmuscle_live import export,worker
    output=args.output.resolve();source=args.source.resolve()
    export(SimpleNamespace(source=source,input=ROOT/'.cache/rlmuscle/fiber-02',output=output,
                           bone_motion=True,muscle_names=['R_bicepsBrachialis']))
    worker(SimpleNamespace(source=source,input=ROOT/'.cache/rlmuscle/fiber-02',output=output,
        arm_only=True,quasistatic=True,contacts='bone',multigrid=False,bone_motion=True,
        soft_bindings=args.variant!='bicep90-free',inter_muscle_links=False,source_motion=False,
        mujoco=True,closed_bones=True,bicep_stand=True,max_steps=args.frames,
        mask_extension=args.variant=='bicep90-mask89'))


def solve(sim,driver,physics,args):
    import mujoco
    import warp as wp
    from scipy.optimize import brentq
    from rlmuscle_worker import tet_jacobians
    output=args.output
    rest=sim.pos0_np.copy();cells=sim.tet_np.copy()
    hard=sim._pin_pts_np[sim.pin_active.numpy().astype(bool)]
    tm=sim.v_tendonmask_np.copy();tet_mask=tm[cells].mean(1)
    rest_cells=rest[cells].astype(float)
    dm=np.transpose(rest_cells[:,:3]-rest_cells[:,3:4],(0,2,1));inverse=np.linalg.inv(dm)
    weights=abs(np.linalg.det(dm));directions=sim.v_fiber_np[cells].mean(1).astype(float)
    directions/=np.maximum(np.linalg.norm(directions,axis=1,keepdims=True),1e-12)
    frame=0
    def pose(q):
        nonlocal frame
        frame+=1;physics.data.qpos[0]=q;physics.data.qvel[:]=0
        mujoco.mj_forward(physics.model,physics.data)
        sim._bone_pos_stack={};driver.collider._bone_stack={}
        sim._kinematic_step(frame);driver.collider.set_frame(frame)
    def error(q):
        physics.data.qpos[0]=q;mujoco.mj_forward(physics.model,physics.data)
        return bone_angle(physics)['shaft_flexion_deg']-90.
    q=brentq(error,np.radians(80),np.radians(100),xtol=1e-11)
    physics.data.qpos[0]=q;mujoco.mj_forward(physics.model,physics.data)
    angle=bone_angle(physics)
    if abs(angle['shaft_flexion_deg']-90)>1e-4:raise RuntimeError('Unverified bone angle')
    atomic_json(output/'angle.json',dict(**angle,definition='Directed PCA axes: shoulder-to-elbow and elbow-to-hand',
        old_120_means='120deg flexion from straight = approximately60deg internal angle',
        angle_is_engineering_shaft_measure_not_clinical_validation=True))
    sim.set_fiber_activation(np.zeros(sim.NT,np.float32));sim.build_program()
    def advance():
        if driver.pre_step is not None:driver.pre_step(frame)
        for _ in range(sim.nsubsteps):sim.substep()
        wp.synchronize()
        if (output/'STOP').exists():raise RuntimeError('Requested stop')
    begin=time.perf_counter()
    for i,qi in enumerate(np.linspace(physics.qref,q,81)[1:],1):
        pose(float(qi));advance()
        if i%20==0:
            atomic_json(output/'progress.json',dict(phase='pose_ramp',step=i,elapsed_s=time.perf_counter()-begin))
    # One common passive reference. Deliberately bounded: not an equilibrium search.
    for _ in range(args.max_steps):advance()
    seed=(sim.pos.numpy(),sim.pprev.numpy(),sim.vel.numpy())
    target=sim.target_pos.numpy()+sim.rest_offset.numpy()
    def metrics(p):
        t=p[cells].astype(float);f=np.transpose(t[:,:3]-t[:,3:4],(0,2,1))@inverse
        j=np.linalg.det(f);stretch=np.linalg.norm(np.einsum('tij,tj->ti',f,directions),axis=1)
        regions={}
        for name,mask in [('belly',tet_mask<.5),('transition',(tet_mask>=.5)&(tet_mask<.9)),('tendon',tet_mask>=.9)]:
            regions[name]=dict(tets=int(mask.sum()),volume_ratio=float(np.average(j[mask],weights=weights[mask])),
                mean_fiber_stretch=float(np.average(stretch[mask],weights=weights[mask])))
        return dict(**tet_jacobians(rest,p,cells),regions=regions,
            hard_error_mm=float(np.linalg.norm(p[hard]-target[hard],axis=1).max()*1000))
    rows=[]
    mask_trial=bool(getattr(args,'mask_extension',False));control=None
    original_tm=tm.copy()
    if mask_trial:
        # A matched active control from EXACTLY the same passive p/pprev/v.
        sim.set_fiber_activation(np.ones(sim.NT,np.float32))
        for step in range(1,args.max_steps+1):
            advance()
            if step%20==0:atomic_json(output/'progress.json',dict(phase='matched_original_mask',step=step,
                elapsed_s=time.perf_counter()-begin))
        p=sim.positions_np().copy();control=dict(activation=1.,**metrics(p))
        np.savez(output/'control-a1.npz',positions=p,rest=rest,tets=cells,bones=physics.bones(),
                 tendonmask=original_tm,hard_ids=hard,targets=target,activation=1.)
        np.savez(output/'control-a0.npz',positions=seed[0],rest=rest,tets=cells,bones=physics.bones(),
                 tendonmask=original_tm,hard_ids=hard,targets=target,activation=0.)
        from rlmuscle_bicep_mask_trial import make_mask,apply_mask
        tm,mask_report=make_mask(rest,cells,original_tm)
        apply_mask(sim,tm)
        np.savez(output/'mask-plan.npz',rest=rest,tets=cells,original=original_tm,modified=tm,
                 distance_m=np.array(mask_report.pop('distance_m')))
        atomic_json(output/'mask-plan.json',mask_report)
        # Keep ORIGINAL region bins in metrics so changing the mask cannot
        # manufacture a change in measured volume/stretch by reclassification.
    for level in (0.,.5,1.):
        sim.pos.assign(seed[0]);sim.pprev.assign(seed[1]);sim.vel.assign(seed[2])
        sim.set_fiber_activation(np.full(sim.NT,level,np.float32))
        native_error=float(np.max(np.abs(sim.activation.numpy()-level)))
        if native_error>1e-6:raise RuntimeError('Activation field mismatch')
        if level:
            for step in range(1,args.max_steps+1):
                advance()
                if step%20==0:atomic_json(output/'progress.json',dict(phase='activation',activation=level,step=step,
                                                                    elapsed_s=time.perf_counter()-begin))
        p=sim.positions_np().copy()
        if not np.isfinite(p).all():raise RuntimeError('Nonfinite tissue')
        label=f'a{level:g}'
        np.savez(output/(label+'.npz'),positions=p,rest=rest,tets=cells,bones=physics.bones(),
                 tendonmask=tm,hard_ids=hard,targets=target,activation=level)
        rows.append(dict(label=label,activation=level,activation_steps=args.max_steps if level else 0,
            native_activation_error=native_error,**metrics(p)))
        print(json.dumps(rows[-1]),flush=True)
    # Quantify passive-relative changes in the SAME unpinned regions.
    for row in rows:
        for name,values in row['regions'].items():
            base=rows[0]['regions'][name]
            values['stretch_relative_to_passive']=values['mean_fiber_stretch']/base['mean_fiber_stretch']
            values['volume_relative_to_passive']=values['volume_ratio']/base['volume_ratio']
    atomic_json(output/'result.json',dict(ok=True,kind='short_biceps_bone_diagnostic',angle=angle,
        ramp_steps=80,passive_steps=args.max_steps,steps_per_activation=args.max_steps,
        rows=rows,vertices=sim.NV,tets=sim.NT,hard_pins=len(hard),
        tendonmask_role='Tet mean attenuates activation; vertex>.9 selects existing hard bone bindings, NOT tendon modulus',
        hard_pins_unchanged=True,source_geometry_unchanged=True,material='Current live ARAP-SVD + anisoARAP; no muscle volume constraint',
        mask_trial=mask_trial,matched_original_mask_control=control,
        region_definition='Original mask bins; identical particles in control/trial',
        soft_bindings=bool(args.soft_bindings),contacts='native bone + closed-bone adapter',
        multigrid=False,convergence_requested=False,geometry_stabilized=False,geometry_accepted=False,
        elapsed_s=time.perf_counter()-begin))


def review(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource,LinearSegmentedColormap
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from rlmuscle_mg_cache import boundary
    from muscle.util.geo_io import GeoFile
    root=args.input.resolve();output=args.output
    result=json.loads((root/'result.json').read_text());data={a:np.load(root/(a+'.npz')) for a in ('a0','a0.5','a1')}
    a=data['a0'];ids,faces=boundary(a['tets'],a['rest']);mask=a['tendonmask'][ids]
    scene=json.loads((root/'scene.json').read_text())
    geo=GeoFile(str(args.source/'data/humanV2/model/bone/bone_1.geo'))
    names=geo.prim_attr_strings('muscle_id');groups=geo.prim_attr('muscle_id')
    keep=[i for i,n in enumerate(names) if n.startswith('R_') and any(w in n for w in
        ('humerus','ulna','radius','scapula','clavicle','wrist','metacarpal','finger'))]
    bonefaces=np.concatenate([geo.tet_indices[groups==i].reshape(-1,3) for i in keep])
    # Screen coordinates from the directed humerus shaft and actual hinge axis.
    from rlmuscle_mujoco import PhysicalArm
    physics=PhysicalArm();reg=physics.registration
    long=principal(a['bones'][reg['humerus']].astype(float))
    if long@(a['bones'][reg['humerus']].mean(0)-reg['pivot'])<0:long=-long
    normal=np.array(physics.config['axis'],float);normal/=np.linalg.norm(normal)
    long-=normal*(long@normal);long/=np.linalg.norm(long)
    right=np.cross(normal,long);basis=np.stack((right,normal,long),axis=1)
    cmap=LinearSegmentedColormap.from_list('tendonmask',[(0,'#a82e25'),(.5,'#df8841'),(.9,'#eee0b0'),(1,'#faf1dc')])
    colors=cmap(mask[faces].mean(1))
    for close in (False,True):
        cloud=np.concatenate([s['positions'][ids] for s in data.values()])
        if not close:cloud=np.concatenate((cloud,a['bones'][np.unique(bonefaces)]))
        cloud=cloud@basis;center=(cloud.max(0)+cloud.min(0))/2;extent=np.ptp(cloud,axis=0)+.025
        for angle in (90,270):
            fig=plt.figure(figsize=(16,8),facecolor='#11151b')
            for i,(name,s) in enumerate(data.items()):
                ax=fig.add_subplot(1,3,i+1,projection='3d',facecolor=fig.get_facecolor())
                p=s['positions'][ids]@basis-center;bp=s['bones']@basis-center
                ax.add_collection3d(Poly3DCollection(bp[bonefaces],facecolors='#b5b1a0',alpha=.35,linewidth=0))
                ax.add_collection3d(Poly3DCollection(p[faces],facecolors=colors,linewidth=0,shade=True,
                    lightsource=LightSource(azdeg=30,altdeg=45)))
                pins=s['positions'][s['hard_ids']]@basis-center
                ax.scatter(*pins.T,s=3,c='#63d4ff',depthshade=False,alpha=.7)
                ax.set(xlim=(-extent[0]/2,extent[0]/2),ylim=(-extent[1]/2,extent[1]/2),zlim=(-extent[2]/2,extent[2]/2))
                ax.set_box_aspect(extent.copy(),zoom=1.1);ax.set_proj_type('ortho');ax.view_init(elev=0,azim=angle)
                ax.set_axis_off();ax.set_title(f"Activation {float(s['activation']):g}",color='white')
            fig.text(.03,.94,'One biceps + fixed bones | measured internal angle 90.00 deg | same camera and scale',color='white',fontsize=14)
            fig.text(.03,.045,'Red: belly | gold: transition | ivory: high tendonmask | cyan points: hard bone bindings',color='white',fontsize=11)
            fig.text(.03,.015,f"Short diagnostic: {result['steps_per_activation']} steps/activation. No convergence claim.",color='white',fontsize=10)
            fig.savefig(output/f"{'biceps' if close else 'arm'}-{angle}.png",dpi=130);plt.close(fig)
    atomic_json(output/'result.json',dict(ok=True,kind='CPU saved-state review',source=str(root),no_solver_rerun=True))


def replay_scene(dataset, output):
    """Prepare exact saved geometry for the existing viewer; no interpolation."""
    import hashlib
    from rlmuscle_live import ue_points
    dataset=Path(dataset);output=Path(output)
    if (dataset/'profile-visible-check.json').exists():
        from rlmuscle_biceps_profile import prepare_replay
        return prepare_replay(dataset,output)
    result=json.loads((dataset/'result.json').read_text())
    if result.get('kind')!='short_biceps_bone_diagnostic':raise ValueError('Expected bicep90 dataset')
    states=[np.load(dataset/(r['label']+'.npz')) for r in result['rows']]
    a=states[0];scene=json.loads((dataset/'scene.json').read_text())
    source_ids=np.load(dataset/'vertex-ids.npy');volume_ids=np.load(dataset/'arm-vertex-ids.npy')
    ids=np.searchsorted(volume_ids,source_ids)
    np.testing.assert_array_equal(volume_ids[ids],source_ids)
    tri=np.array(scene['sections'][0]['triangles']).reshape(-1,3)
    masks=a['tendonmask'][ids][tri].mean(1)
    sections=[];display_ids=[]
    for label,selected,role in [('belly',masks<.5,'Biceps'),('transition',(masks>=.5)&(masks<.9),'Muscle'),
                                ('tendon',masks>=.9,'Bone')]:
        used,local=np.unique(tri[selected],return_inverse=True)
        sections.append(dict(name=label,offset=sum(map(len,display_ids)),count=len(used),
                             triangles=local.reshape(-1,3).ravel().tolist(),biceps=True,material_role=role))
        display_ids.append(ids[used])
    display_ids=np.concatenate(display_ids)
    bone_ids=np.load(dataset/'bone-vertex-ids.npy')
    cloud=np.concatenate((a['positions'],a['bones'][bone_ids]))[:,[0,2,1]]
    center=(cloud.min(0)+cloud.max(0))/2
    scene.update(center_m=center.tolist(),sections=sections,moving_bones=False,stream_vertices=len(display_ids))
    scene['vertices']=ue_points(a['positions'][display_ids],center).tolist()
    scene['bones']['vertices']=ue_points(a['bones'][bone_ids],center).tolist()
    rendered=np.array(scene['vertices']+scene['bones']['vertices'])
    np.testing.assert_allclose((rendered.min(0)+rendered.max(0))/2,0,atol=.001)
    config=json.loads((ROOT/'.cache/rlmuscle/mujoco-arm-v3/model.json').read_text())
    front=np.asarray(config['axis'])[[0,2,1]];front=front/np.linalg.norm(front)
    scene.update(front=front.tolist(),camera_pitch=float(np.arcsin(front[2])))
    marker_vertices=[];marker_triangles=[]
    octa=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])*.10
    faces=np.array([[0,2,4],[2,1,4],[1,3,4],[3,0,4],[2,0,5],[1,2,5],[3,1,5],[0,3,5]])
    for point in ue_points(a['positions'][a['hard_ids']],center):
        marker_triangles.extend((faces+len(marker_vertices)).ravel().tolist());marker_vertices.extend((point+octa).tolist())
    scene['pin_markers']=dict(vertices=marker_vertices,triangles=marker_triangles)
    scene['replay']=dict(dataset=str(dataset.resolve()),angle=result['angle'],steps=result['steps_per_activation'],
        soft_bindings=result['soft_bindings'],hard_pins=result['hard_pins'],no_interpolation=True,
        source_state_sha256={r['label']:hashlib.sha256((dataset/(r['label']+'.npz')).read_bytes()).hexdigest()
                             for r in result['rows']})
    np.savez(output/'replay-frames.npz',**{f'state_{i}':ue_points(s['positions'][display_ids],center)
                                        for i,s in enumerate(states)})
    atomic_json(output/'replay-data.json',dict(rows=result['rows']))
    atomic_json(output/'scene.json',scene)


def replay(dataset,output):
    from rlmuscle_stream import StateStream,read_json
    output=Path(output);scene=read_json(output/'scene.json');data=read_json(output/'replay-data.json')
    frames=np.load(output/'replay-frames.npz');rows=data['rows'];stream=StateStream(output/'state.bin',scene['stream_vertices'])
    selected=None
    try:
        while not (output/'STOP').exists():
            path=output/'command.json'
            if not path.exists():time.sleep(.05);continue
            command=read_json(path)
            if command.get('stop'):break
            index=min(range(len(rows)),key=lambda i:abs(rows[i]['activation']-command['activation']))
            if selected is None or (index!=selected and not command.get('paused')):
                row=rows[index]
                stream.publish(frames[f'state_{index}'].astype('<f4').tobytes(),step=row.get('step',scene['replay']['steps']),
                    activation=row['activation'],solve_ms=0.,min_j=row['min_j'],inverted=row['inverted'],bone_frame=index+1)
                atomic_json(output/'replay-live.json',dict(ok=True,activation=row['activation'],
                    source_state=row['label'],no_solver_running=True,no_interpolation=True))
                selected=index
            time.sleep(.05)
    finally:stream.close()


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',action='store_true',required=True)
    parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();replay(args.input,args.output)
