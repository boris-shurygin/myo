"""Native checks of the transported source rig; no UE/Warp and no rig edits."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco

from rlmuscle_mujoco import PhysicalArm,ROOT
from rlmuscle_stream import atomic_json


def run(output):
    rig=ROOT/'.cache/rlmuscle/mujoco-arm-v3'
    a=PhysicalArm(rig)
    source=ET.parse(ROOT/'data/myoarm/model.xml').getroot().find('tendon')
    target=ET.parse(rig/'arm.xml').getroot().find('tendon')
    def graph(node):return (node.tag,dict(node.attrib),[graph(c) for c in node])
    assert graph(source)==graph(target)
    assert all(r['endpoint_error_m']<1e-6 for r in a.config['registration'].values())
    assert np.isinf(a.model.jnt_range[0,1]) and a.model.npair==1
    assert (a.data.qpos==a.qref).all()
    assert np.max(np.abs(a.bones()-a.registration['rest']))<1e-6
    center=a.registration['rest'].mean(0)[[0,2,1]]
    reference=a.physical_bones().copy()
    # All forearm descendant body IDs are rigidly moved by the one elbow DOF.
    moving=np.zeros(a.model.nbody,bool);fore=a.body
    for i in range(1,a.model.nbody):moving[i]=i==fore or moving[a.model.body_parentid[i]]
    mobile=moving[a.debug_bodies]
    overlay_error=0.
    native_curve=[];max_error=0.
    for angle in np.linspace(15,160,291):
        q=np.radians(angle);lengths=[]
        a.data.qpos[0]=q;mujoco.mj_forward(a.model,a.data)
        transform=a.overlay_transform(center)
        quat=np.array(transform['quaternion_xyzw'])[[3,0,1,2]];mat=np.empty(9)
        mujoco.mju_quat2Mat(mat,quat)
        predicted=(reference[:,[0,2,1]]-center)*100
        predicted[mobile]=predicted[mobile]@mat.reshape(3,3).T+transform['position_cm']
        actual=(a.physical_bones()[:,[0,2,1]]-center)*100
        overlay_error=max(overlay_error,float(np.max(np.linalg.norm(predicted-actual,axis=1))))
        for delta in (-1e-5,0,1e-5):
            a.data.qpos[0]=q+delta;mujoco.mj_forward(a.model,a.data)
            lengths.append(a.data.ten_length.copy())
            if delta==0:
                moments=-a.data.ten_J.reshape(6).copy()
                native_curve.append(dict(angle_deg=float(angle),moment_arms_m=moments.tolist(),lengths_m=lengths[-1].tolist()))
        diff=(lengths[2]-lengths[0])/2e-5
        max_error=max(max_error,float(np.max(np.abs(diff+moments))))
        assert (moments[:3]>0).all() and (moments[3:]<0).all()
    assert max_error<1e-5
    assert overlay_error<.001
    # Actual rigid integrator pressure test, direct torque is FIXTURE ONLY.
    presses=[]
    for enabled in (True,False):
        model=mujoco.MjModel.from_xml_path(str(rig/'arm.xml'));data=mujoco.MjData(model)
        if not enabled:model.opt.disableflags|=int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        data.qpos[0]=np.radians(140);mujoco.mj_forward(model,data)
        maximum=140.;reaction=0.;contacts=0
        for _ in range(150):
            data.qfrc_applied[0]=40.;mujoco.mj_step(model,data)
            maximum=max(maximum,float(np.degrees(data.qpos[0])))
            reaction=min(reaction,float(data.qfrc_constraint[0]));contacts=max(contacts,data.ncon)
        presses.append(dict(contact_enabled=enabled,max_angle_deg=maximum,min_constraint_torque_nm=reaction,max_contacts=contacts))
    assert presses[0]['min_constraint_torque_nm']<0 and presses[1]['max_angle_deg']>presses[0]['max_angle_deg']+5
    a=PhysicalArm(rig);tracking=[]
    for angle in (60,100,130,60):
        a.command(dict(target_deg=angle))
        for _ in range(450):packet=a.advance(.02)
        tracking.append(packet)
        assert abs(packet['angle_deg']-angle)<8
    a.command(dict(target_deg=160))
    maximum=0.;contacts=0
    for _ in range(650):
        packet=a.advance(.02);maximum=max(maximum,packet['angle_deg']);contacts=max(contacts,packet['contacts'])
    requested=packet
    atomic_json(output/'result.json',dict(ok=True,source_path_graph_exact=True,landmarks=a.config['registration'],
        max_length_jacobian_error_m=max_error,rigid_overlay_error_cm=overlay_error,native_curve=native_curve,contact_press_fixture=presses,
        tracking=tracking,requested160=requested,requested160_max_angle_deg=maximum,requested160_max_contacts=contacts))
    print(json.dumps(dict(ok=True,jacobian_error=max_error,presses=presses,
        tracking=[p['angle_deg'] for p in tracking],max160=maximum,contacts=contacts)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    folder=p.parse_args().output.resolve();folder.mkdir(parents=True,exist_ok=True);run(folder)
