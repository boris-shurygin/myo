"""Measure the existing arm stand before building its separate MuJoCo model."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from rlmuscle_arm_stand import ElbowStandSource, rigid_fit
from rlmuscle_stream import atomic_json


def measure(source, output):
    sys.path.insert(0,str(source/'src'))
    from muscle.util.geo_io import GeoFile
    from muscle.util.bone_source import GeoBoneSource
    geo=GeoFile(str(source/'data/humanV2/model/bone/bone_1.geo'))
    original=GeoBoneSource(str(source/'data/humanV2/model/bone'))
    stand=ElbowStandSource(original,geo)
    rest=stand.rest.astype(float)
    frames=np.unique(np.r_[np.arange(1,201,5),40,200])
    rotations=[];translations=[]
    for frame in frames:
        pose=stand.positions(int(frame))
        r,t=rigid_fit(rest[stand.ulna],pose[stand.ulna])
        rotations.append(r.T);translations.append(t)
    rotations=np.array(rotations);translations=np.array(translations)
    rv=Rotation.from_matrix(rotations).as_rotvec()
    _,_,vt=np.linalg.svd(rv)
    axis=vt[0]
    if np.median(rv@axis)<0:axis=-axis
    angles=rv@axis
    d,idx=cKDTree(rest[stand.humerus]).query(rest[stand.ulna])
    i=int(d.argmin())
    near=(rest[stand.ulna[i]]+rest[stand.humerus[idx[i]]])/2
    a=np.concatenate(((np.eye(3)[None]-rotations).reshape(-1,3),axis[None]),axis=0)
    b=np.r_[translations.ravel(),axis@near]
    pivot=np.linalg.lstsq(a,b,rcond=None)[0]
    rows=[]
    for frame,rot,t,q in zip(frames,rotations,translations,angles):
        predicted=Rotation.from_rotvec(axis*q).as_matrix()
        fitted=(rest[stand.moving]-pivot)@predicted.T+pivot
        actual=rest[stand.moving]@rot.T+t
        error=np.linalg.norm(fitted-actual,axis=1)
        rows.append(dict(frame=int(frame),relative_angle_deg=float(np.degrees(q)),
            rigid_rotation_residual_deg=float(np.degrees(Rotation.from_matrix(predicted.T@rot).magnitude())),
            hinge_vertex_p95_mm=float(np.percentile(error,95)*1000),hinge_vertex_max_mm=float(error.max()*1000)))
    output.mkdir(parents=True,exist_ok=True)
    np.savez(output/'registration.npz',frames=frames,rotations=rotations,translations=translations,
        axis=axis,pivot=pivot,angles=angles,rest=stand.rest,moving=stand.moving,fixed=stand.fixed,
        humerus=stand.humerus,ulna=stand.ulna,hand=stand.hand,triangles=stand.tris.reshape(-1,3),
        bone_groups=geo.prim_attr('muscle_id'),bone_names=np.array(geo.prim_attr_strings('muscle_id')))
    report=dict(source='Existing filtered RLMuscle arm stand; metres, Y up',
        scope='Rigid hinge fit audit only; source geometry/motion unchanged',axis=axis.tolist(),pivot_m=pivot.tolist(),
        range_relative_deg=np.degrees([angles.min(),angles.max()]).tolist(),
        max_rotation_residual_deg=max(r['rigid_rotation_residual_deg'] for r in rows),
        max_hinge_vertex_error_mm=max(r['hinge_vertex_max_mm'] for r in rows),frames=rows)
    atomic_json(output/'registration.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='frames'}),flush=True)


def build(source, output, max_angle=None):
    """Use unchanged source bones and aggregate existing attachment footprints."""
    import mujoco
    from muscle.util.geo_io import GeoFile
    reg=np.load(output/'registration.npz')
    rest=reg['rest'].astype(float);pivot=reg['pivot'];axis=reg['axis']
    triangles=reg['triangles'];moving=reg['moving'];fixed=reg['fixed']
    is_moving=np.zeros(len(rest),bool);is_moving[moving]=True
    face_moving=is_moving[triangles].all(1)
    original=GeoFile(str(source/'data/humanV2/model/muscle/restpos.geo'))
    cons=GeoFile(str(source/'data/humanV2/model/cons/cons_1.geo'))
    np.testing.assert_array_equal(original.positions,cons.positions)
    tet=original.tet_indices
    mids=np.full(len(original.positions),-1,int)
    for j in range(4):mids[tet[:,j]]=original.prim_attr('muscle_id')
    names=original.prim_attr_strings('muscle_id')
    pts=cons.point_attr('pts').astype(int).reshape(-1)
    face=cons.point_attr('target_prim').astype(int).reshape(-1)
    hard=cons.point_attr('tendonmask').reshape(-1)>.9
    group_map={'BIClong':'R_bicepsBrachialis','BICshort':'R_bicepsBrachialis','BRA':'R_brachialis',
        'TRIlong':'R_tricepsLongus','TRIlat':'R_tricepsLateralis','TRImed':'R_tricepsMedialis'}
    paths={}
    for name,group in group_map.items():
        selected=hard & (mids[pts]==names.index(group))
        origins=pts[selected & ~face_moving[face]]
        insertions=pts[selected & face_moving[face]]
        if not len(origins) or not len(insertions):
            raise RuntimeError(f'{name} lacks two source attachment footprints: {len(origins)}/{len(insertions)}')
        paths[name]=dict(group=group,origin_m=original.positions[origins].mean(0).tolist(),
            insertion_m=original.positions[insertions].mean(0).tolist(),
            origin_points=len(origins),insertion_points=len(insertions))
    root=ET.Element('mujoco',model='myo_rlmuscle_arm')
    ET.SubElement(root,'compiler',angle='radian',autolimits='true')
    ET.SubElement(root,'option',timestep='0.001',gravity='0 -9.81 0',integrator='implicitfast')
    world=ET.SubElement(root,'worldbody');assets=ET.SubElement(root,'asset')
    upper=ET.SubElement(world,'body',name='upper_arm')
    fore=ET.SubElement(upper,'body',name='forearm',pos=' '.join(map(str,pivot)))
    def principal(ids):
        _,_,vt=np.linalg.svd(rest[ids]-rest[ids].mean(0));return vt[0]
    hu=principal(reg['humerus']);ul=principal(reg['ulna'])
    if hu@(pivot-rest[reg['humerus']].mean(0))<0:hu=-hu
    if ul@(rest[reg['hand']].mean(0)-pivot)<0:ul=-ul
    offset=float(np.arccos(np.clip(hu@ul,-1,1)))
    qmax=float(reg['angles'].max()) if max_angle is None else float(np.radians(max_angle)-offset)
    ET.SubElement(fore,'joint',name='elbow',type='hinge',axis=' '.join(map(str,axis)),
        range=f'0 {qmax if max_angle is None else "inf"}',damping='0.03',armature='0.001')
    # Native source physical example mass: ForeArmR .5kg + HandR .2kg.
    # Recompute inertia for the actual cropped bone proportions; no mass from FEM.
    cloud=rest[moving]-pivot;com=cloud.mean(0);delta=cloud-com
    inertia=.7*(np.eye(3)*np.mean(np.sum(delta*delta,axis=1))-delta.T@delta/len(delta))
    vals=np.r_[np.diag(inertia),inertia[0,1],inertia[0,2],inertia[1,2]]
    ET.SubElement(fore,'inertial',mass='.7',pos=' '.join(map(str,com)),fullinertia=' '.join(map(str,vals)))
    payload=ET.SubElement(fore,'body',name='payload',pos=' '.join(map(str,rest[reg['hand']].mean(0)-pivot)))
    ET.SubElement(payload,'inertial',mass='0.000001',pos='0 0 0',diaginertia='1e-8 1e-8 1e-8')
    geom_groups=reg['bone_groups'];bone_names=reg['bone_names'].tolist()
    for i,name in enumerate(bone_names):
        if not name.startswith('R_'):continue
        if not any(w in name for w in ('humerus','ulna','radius','scapula','clavicle','wrist','metacarpal','finger')):continue
        faces=triangles[geom_groups==i]
        if not len(faces):continue
        ids,local=np.unique(faces,return_inverse=True)
        moving_bone=bool(is_moving[ids].all())
        mesh_points=rest[ids]-(pivot if moving_bone else 0)
        obj=output/(name+'.obj')
        # Faces reversed only for outward MuJoCo mesh winding; vertices unchanged.
        with obj.open('w') as f:
            for p in mesh_points:f.write('v '+' '.join(map(str,p))+'\n')
            for face_ids in local.reshape(-1,3)[:,[0,2,1]]+1:f.write('f '+' '.join(map(str,face_ids))+'\n')
        ET.SubElement(assets,'mesh',name=name,file=obj.name)
        ET.SubElement(fore if moving_bone else upper,'geom',name=name,type='mesh',mesh=name,
            contype='0',conaffinity='0',density='0',rgba='.7 .65 .5 1')
    tendon=ET.SubElement(root,'tendon')
    # A reduced triceps line must route around the elbow; a straight chord can
    # cross the hinge and incorrectly turn an extensor into a flexor.
    from scipy.spatial.transform import Rotation
    quat=Rotation.align_vectors(axis[None],np.array([[0.,0.,1.]]))[0].as_quat()[[3,0,1,2]]
    wrap_radius=.02
    ET.SubElement(upper,'geom',name='triceps_wrap',type='cylinder',pos=' '.join(map(str,pivot)),
        quat=' '.join(map(str,quat)),size=f'{wrap_radius} .06',contype='0',conaffinity='0',density='0',rgba='0 0 0 0')
    for name,path in paths.items():
        ET.SubElement(upper,'site',name=name+'_origin',pos=' '.join(map(str,path['origin_m'])),size='.002')
        ET.SubElement(fore,'site',name=name+'_insertion',pos=' '.join(map(str,np.array(path['insertion_m'])-pivot)),size='.002')
        spatial=ET.SubElement(tendon,'spatial',name=name,width='.002')
        ET.SubElement(spatial,'site',site=name+'_origin')
        if name.startswith('TRI'):
            side=(np.array(path['origin_m'])+np.array(path['insertion_m']))/2-pivot
            side-=axis*(side@axis);side=side/np.linalg.norm(side)*wrap_radius*2+pivot
            ET.SubElement(upper,'site',name=name+'_side',pos=' '.join(map(str,side)),size='.001')
            ET.SubElement(spatial,'geom',geom='triceps_wrap',sidesite=name+'_side')
        ET.SubElement(spatial,'site',site=name+'_insertion')
    contact_profiles=None
    if max_angle is not None:
        from rlmuscle_contact_profiles import add_profiles
        arm_ids=np.load(Path(__file__).resolve().parents[1]/'.cache/unreal/rlmuscle-arm-final-01/arm-vertex-ids.npy')
        contact_profiles=add_profiles(root,reg,original.positions[arm_ids])
    ET.indent(root)
    ET.ElementTree(root).write(output/'arm.xml',encoding='unicode')
    model=mujoco.MjModel.from_xml_path(str(output/'arm.xml'));data=mujoco.MjData(model)
    routing=None
    if max_angle is not None:
        from rlmuscle_tendon_routes import select_sides
        sites,routing=select_sides(model,pivot,axis,qmax)
        for name,value in sites.items():root.find(f".//site[@name='{name}_side']").set('pos',' '.join(map(str,value)))
        ET.indent(root);ET.ElementTree(root).write(output/'arm.xml',encoding='unicode')
        model=mujoco.MjModel.from_xml_path(str(output/'arm.xml'));data=mujoco.MjData(model)
    audit=[]
    for q in np.linspace(0,qmax,281 if max_angle is not None else 13):
        data.qpos[0]=q;mujoco.mj_forward(model,data)
        moment=-np.asarray(data.ten_J).reshape(model.ntendon,model.nv)[:,0]
        audit.append(dict(q_rad=float(q),lengths_m=data.ten_length.tolist(),moment_arms_m=moment.tolist(),
            contacts=int(data.ncon),minimum_gap_m=min((float(c.dist) for c in data.contact[:data.ncon]),default=None)))
    for row in audit:
        if not (np.array(row['moment_arms_m'])[:3]>0).all() or not (np.array(row['moment_arms_m'])[3:]<0).all():
            raise RuntimeError(f'Attachment footprint tendon has wrong moment-arm sign: {row}')
    # Body long axes provide a displayed geometric reference, separate from q.
    config=dict(schema='myo.rlmuscle.mujoco.v1',qmax_rad=qmax,rest_flexion_rad=offset,
        axis=axis.tolist(),pivot_m=pivot.tolist(),paths=paths,
        names=list(group_map),forearm_hand_mass_kg=.7,payload_mass_kg=0,
        mass_provenance='Shipped rl_mass humanoid ForeArmR .5kg + HandR .2kg; not validated anatomy',
        attachment_provenance='Centroids of existing source hard tendon footprints, split by source target_prim bone frame; our path reduction',
        triceps_wrap=dict(radius_m=wrap_radius,provenance='Our reduced tendon routing cylinder, not supplied anatomy/contact geometry'),
        inertial_provenance='Uniform sampled original moving bone surface cloud, normalized to source .7kg; engineering approximation',
        physics='MuJoCo one fitted hinge, no geometric scaling; mesh bones noncontact; tissue solver one-way visualization',
        tendon_audit=audit,routing=routing,contact_profiles=contact_profiles,
        upper_joint_limit_enabled=max_angle is None,command_max_angle_deg=float(np.degrees(offset+qmax)))
    atomic_json(output/'model.json',config)
    files=[output/'arm.xml',output/'model.json',output/'registration.npz',*output.glob('R_*.obj')]
    manifest=dict(files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        source_bone_sha256=hashlib.sha256((source/'data/humanV2/model/bone/bone_1.geo').read_bytes()).hexdigest(),
        source_cons_sha256=hashlib.sha256((source/'data/humanV2/model/cons/cons_1.geo').read_bytes()).hexdigest(),
        source_muscle_sha256=hashlib.sha256((source/'data/humanV2/model/muscle/restpos.geo').read_bytes()).hexdigest())
    atomic_json(output/'manifest.json',manifest)
    print(json.dumps(dict(built=True,nq=model.nq,nv=model.nv,nu=model.nu,ntendon=model.ntendon,
        rest_flexion_deg=float(np.degrees(offset)),max_flexion_deg=float(np.degrees(offset+qmax)),paths=paths)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-angle',type=float)
    args=p.parse_args()
    measure(args.source.resolve(),args.output.resolve())
    build(args.source.resolve(),args.output.resolve(),args.max_angle)
