"""Transfer the existing MyoArm rig by segment similarities; keep its path graph."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from rlmuscle_stream import atomic_json

ROOT=Path(__file__).resolve().parents[1]


def values(a):return ' '.join(map(str,np.asarray(a).ravel()))


def bone_frame(longitudinal,hinge):
    y=np.array(longitudinal,dtype=float);y/=np.linalg.norm(y)
    z=np.array(hinge,dtype=float);z-=y*(z@y);z/=np.linalg.norm(z)
    return np.column_stack((np.cross(y,z),y,z))


def build(output):
    output.mkdir(parents=True,exist_ok=True)
    reference=ROOT/'.cache/rlmuscle/mujoco-arm-v1'
    if not (reference/'registration.npz').exists():
        from prepare_rlmuscle_mujoco import measure
        reference=output/'reference-measurement'
        measure(ROOT/'data/rlmuscle-experiment/source-4958a494a2b0',reference)
    registration=np.load(reference/'registration.npz')
    if (reference/'model.json').exists():qref=json.loads((reference/'model.json').read_text())['rest_flexion_rad']
    else:
        p=registration['rest'].astype(float);pivot=registration['pivot']
        def direction(ids):
            _,_,vt=np.linalg.svd(p[ids]-p[ids].mean(0));return vt[0]
        h=direction(registration['humerus']);u=direction(registration['ulna'])
        if h@(pivot-p[registration['humerus']].mean(0))<0:h=-h
        if u@(p[registration['hand']].mean(0)-pivot)<0:u=-u
        qref=float(np.arccos(np.clip(h@u,-1,1)))
    group_map=dict(BIClong='R_bicepsBrachialis',BICshort='R_bicepsBrachialis',BRA='R_brachialis',
        TRIlong='R_tricepsLongus',TRIlat='R_tricepsLateralis',TRImed='R_tricepsMedialis')
    source_path=ROOT/'data/myoarm/model.xml'
    source=mujoco.MjModel.from_xml_path(str(source_path));sd=mujoco.MjData(source)
    sd.qpos[0]=qref;mujoco.mj_forward(source,sd)
    jid=source.joint('elbow').id
    source_elbow=sd.xanchor[jid].copy();source_axis=sd.xaxis[jid].copy()
    hum=source.body('humerus_r').id;ulna=source.body('ulna_r').id;wrist=source.body('lunate_r').id
    target_elbow=registration['pivot'];target_axis=registration['axis']
    bones=registration['rest'].astype(float);faces=registration['triangles'];groups=registration['bone_groups']
    names=registration['bone_names'].tolist()
    target_wrist=bones[np.unique(faces[groups==names.index('R_wrist')])].mean(0)
    h=bones[registration['humerus']]
    _,_,vt=np.linalg.svd(h-h.mean(0));direction=vt[0]
    if direction@(h.mean(0)-target_elbow)<0:direction=-direction
    along=(h-target_elbow)@direction
    target_shoulder=h[along>=np.percentile(along,90)].mean(0)
    maps={};report={}
    for label,source_end,target_end in (
        ('upper',sd.xpos[hum],target_shoulder),('forearm',sd.xpos[wrist],target_wrist)):
        sv=source_end-source_elbow;tv=target_end-target_elbow
        rotation=bone_frame(tv,target_axis)@bone_frame(sv,source_axis).T
        scale=np.linalg.norm(tv)/np.linalg.norm(sv)
        maps[label]=(rotation,scale)
        predicted=(source_end-source_elbow)@rotation.T*scale+target_elbow
        report[label]=dict(scale=float(scale),rotation=rotation.tolist(),source_endpoint_m=source_end.tolist(),
            target_endpoint_m=target_end.tolist(),mapped_endpoint_m=predicted.tolist(),
            endpoint_error_m=float(np.linalg.norm(predicted-target_end)))
    moving=np.zeros(source.nbody,bool)
    hand_bodies=np.zeros(source.nbody,bool)
    for i in range(1,source.nbody):moving[i]=i==ulna or moving[source.body_parentid[i]]
    for i in range(1,source.nbody):hand_bodies[i]=i==wrist or hand_bodies[source.body_parentid[i]]
    cloud=[]
    for i in range(source.ngeom):
        if source.geom_type[i]!=mujoco.mjtGeom.mjGEOM_MESH or source.geom_group[i]!=0 or not hand_bodies[source.geom_bodyid[i]]:continue
        mid=int(source.geom_dataid[i]);start=int(source.mesh_vertadr[mid])
        p=source.mesh_vert[start:start+source.mesh_vertnum[mid]].astype(float)
        cloud.extend(p@sd.geom_xmat[i].reshape(3,3).T+sd.geom_xpos[i])
    source_hand_length=float(np.linalg.norm(np.array(cloud)-sd.xpos[wrist],axis=1).max())
    target_hand_length=float(np.linalg.norm(bones[registration['hand']]-target_wrist,axis=1).max())
    hand_scale=target_hand_length/source_hand_length
    report['hand']=dict(scale=hand_scale,source_length_m=source_hand_length,
        target_length_m=target_hand_length,mapped_length_m=source_hand_length*hand_scale,
        endpoint_error_m=abs(source_hand_length*hand_scale-target_hand_length),
        source='Radial hand extent about wrist; finger pose not individually fitted')
    target_pos={0:np.zeros(3)};target_rot={0:np.eye(3)};scales={}
    for i in range(1,source.nbody):
        r,s=maps['forearm' if moving[i] else 'upper']
        origin_source,origin_target=source_elbow,target_elbow
        if hand_bodies[i]:s=hand_scale;origin_source=sd.xpos[wrist];origin_target=target_wrist
        target_pos[i]=(sd.xpos[i]-origin_source)@r.T*s+origin_target
        target_rot[i]=r@sd.xmat[i].reshape(3,3);scales[i]=s
    root=ET.Element('mujoco',model='myoarm_registered_to_rlmuscle')
    ET.SubElement(root,'compiler',angle='radian',autolimits='true',inertiafromgeom='false')
    ET.SubElement(root,'option',timestep='.001',gravity='0 -9.81 0',integrator='implicitfast',jacobian='dense')
    asset=ET.SubElement(root,'asset');world=ET.SubElement(root,'worldbody');nodes={0:world}
    for i in range(1,source.nbody):
        parent=int(source.body_parentid[i]);rp=target_rot[parent];r=target_rot[i]
        node=ET.SubElement(nodes[parent],'body',name=source.body(i).name,
            pos=values(rp.T@(target_pos[i]-target_pos[parent])),
            quat=values(Rotation.from_matrix(rp.T@r).as_quat()[[3,0,1,2]]))
        nodes[i]=node;s=scales[i]
        mass=float(source.body_mass[i]);inertia=source.body_inertia[i]*s*s
        if source.body(i).name=='payload':mass=1e-6;inertia=np.full(3,1e-8)
        ET.SubElement(node,'inertial',mass=str(mass),pos=values(source.body_ipos[i]*s),
            quat=values(source.body_iquat[i]),diaginertia=values(inertia))
    ET.SubElement(nodes[ulna],'joint',name='elbow',type='hinge',pos=values(source.jnt_pos[jid]*scales[ulna]),
        axis=values(target_rot[ulna].T@target_axis),ref=str(qref),range='0.2617993877991494 inf',damping=str(source.dof_damping[0]),
        armature=str(source.dof_armature[0]))
    debug=[]
    type_names={2:'sphere',3:'capsule',4:'ellipsoid',5:'cylinder',6:'box',7:'mesh'}
    for i in range(source.ngeom):
        body=int(source.geom_bodyid[i])
        if body==0:continue
        s=scales[body];kind=type_names[int(source.geom_type[i])]
        attrs=dict(name=source.geom(i).name,type=kind,pos=values(source.geom_pos[i]*s),
            quat=values(source.geom_quat[i]),mass='0',contype='0',conaffinity='0',
            group=str(source.geom_group[i]),rgba=values(source.geom_rgba[i]))
        if kind=='mesh':
            mid=int(source.geom_dataid[i]);v0=int(source.mesh_vertadr[mid]);f0=int(source.mesh_faceadr[mid])
            vertices=source.mesh_vert[v0:v0+source.mesh_vertnum[mid]].astype(float)*s
            triangles=source.mesh_face[f0:f0+source.mesh_facenum[mid]]
            # Native centered mesh + native geom pose avoids STL/import-origin ambiguity.
            mesh_name='mesh_'+str(i)
            ET.SubElement(asset,'mesh',name=mesh_name,vertex=values(vertices),face=values(triangles))
            attrs['mesh']=mesh_name
            if source.geom_group[i]==0:
                debug.append(dict(name=attrs['name'],body=source.body(body).name,
                    moving=bool(moving[body]),
                    vertices_local_m=(vertices@Rotation.from_quat(source.geom_quat[i][[1,2,3,0]]).as_matrix().T+
                        source.geom_pos[i]*s).tolist(),triangles=triangles.ravel().tolist()))
        else:attrs['size']=values(source.geom_size[i][:1 if kind=='sphere' else 2 if kind in ('cylinder','capsule') else 3]*s)
        ET.SubElement(nodes[body],'geom',**attrs)
    for i in range(source.nsite):
        body=int(source.site_bodyid[i]);s=scales.get(body,1.)
        ET.SubElement(nodes[body],'site',name=source.site(i).name,type='sphere',size='.001',
            pos=values(source.site_pos[i]*s),quat=values(source.site_quat[i]))
    source_root=ET.parse(source_path).getroot()
    import copy
    root.insert(0,copy.deepcopy(source_root.find('default')))
    root.append(copy.deepcopy(source_root.find('tendon')))
    root.append(copy.deepcopy(source_root.find('contact')))
    ET.indent(root);ET.ElementTree(root).write(output/'arm.xml',encoding='unicode')
    model=mujoco.MjModel.from_xml_path(str(output/'arm.xml'));data=mujoco.MjData(model)
    data.qpos[0]=qref;mujoco.mj_forward(model,data)
    maximum=160.
    rows=[]
    for angle in np.linspace(15,maximum,291):
        data.qpos[0]=np.radians(angle);mujoco.mj_forward(model,data)
        moment=-data.ten_J.reshape(6,1)[:,0]
        rows.append(dict(angle_deg=float(angle),moment_arms_m=moment.tolist(),lengths_m=data.ten_length.tolist(),
            signs_ok=bool((moment[:3]>0).all() and (moment[3:]<0).all()),contacts=int(data.ncon)))
    data.qpos[0]=qref;mujoco.mj_forward(model,data)
    config=dict(schema='myo.rlmuscle.mujoco.v3',names=['BIClong','BICshort','BRA','TRIlong','TRIlat','TRImed'],
        paths={name:dict(group=group,native_tendon=name+'_tendon',
            source_nodes=[dict(tag=c.tag,attributes=c.attrib) for c in source_root.find('tendon')
                if c.get('name')==name+'_tendon' for c in c]) for name,group in group_map.items()},
        qmin_rad=np.radians(15)-qref,qmax_rad=np.radians(maximum)-qref,
        rest_flexion_rad=qref,joint_q_reference_rad=qref,forearm_body='ulna_r',
        forearm_reference_position_m=data.xpos[model.body('ulna_r').id].tolist(),
        forearm_reference_rotation=data.xmat[model.body('ulna_r').id].reshape(3,3).tolist(),
        axis=data.xaxis[0].tolist(),pivot_m=data.xanchor[0].tolist(),registration=report,
        forearm_hand_mass_kg=float(source.body_mass[moving & (np.arange(source.nbody)!=source.body('payload').id)].sum()),
        provenance='Existing MyoArm complete path/contact graph transported by upper/forearm similarities; original local site and wrapping relationships retained',
        source_model_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
        mass_convention='Original body masses retained, local inertias times segment scale squared',
        path_graph_unchanged=True,contact_profiles_transferred=True,tendon_audit=rows,
        muscle_length_scales=(data.ten_length/sd.ten_length).tolist(),
        joint_axis_provenance='Explicit RLMuscle hinge axis in transported forearm frame; source carrying angle differs',
        contact_geoms=['upperarm_tissue_contact','forearm_tissue_contact'])
    atomic_json(output/'model.json',config)
    for mesh in debug:
        bid=model.body(mesh['body']).id
        mesh['reference_position_m']=data.xpos[bid].tolist()
        mesh['reference_rotation']=data.xmat[bid].reshape(3,3).tolist()
    atomic_json(output/'physical-bones.json',dict(meshes=debug))
    # Guide anatomy is the unchanged RLMuscle mesh; native physical surfaces remain MyoArm.
    np.savez(output/'registration.npz',**{k:registration[k] for k in registration.files})
    files=[output/name for name in ('arm.xml','model.json','registration.npz','physical-bones.json')]
    atomic_json(output/'manifest.json',dict(files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}))
    atomic_json(output/'transfer-audit.json',dict(registration=report,source_sites=source.nsite,
        target_sites=model.nsite,source_wraps=source.nwrap,target_wraps=model.nwrap,
        all_signs_ok=all(r['signs_ok'] for r in rows),bad_angles=[r['angle_deg'] for r in rows if not r['signs_ok']],
        first_contact_deg=next((r['angle_deg'] for r in rows if r['contacts']),None)))
    print(json.dumps(dict(scales={k:r['scale'] for k,r in report.items()},all_signs_ok=all(r['signs_ok'] for r in rows),
        bad_angles=[r['angle_deg'] for r in rows if not r['signs_ok']],
        first_contact_deg=next((r['angle_deg'] for r in rows if r['contacts']),None))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    build(p.parse_args().output.resolve())
