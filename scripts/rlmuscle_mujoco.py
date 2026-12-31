"""Separate muscle-driven MuJoCo arm fitted to the unchanged RLMuscle bones."""
import json
import hashlib
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RIG=ROOT/'.cache/rlmuscle/mujoco-arm-v3'
sys.path.insert(0,str(ROOT/'src'))
from myo.muscle import MuscleParameters, SeriesElasticMuscle


class PhysicalArm:
    def __init__(self, rig=RIG):
        self.rig=Path(rig)
        manifest_path=self.rig/'manifest.json'
        if manifest_path.exists():
            manifest=json.loads(manifest_path.read_text())
            for name,digest in manifest['files'].items():
                if hashlib.sha256((self.rig/name).read_bytes()).hexdigest()!=digest:
                    raise RuntimeError(f'Fitted MuJoCo artifact changed: {name}')
        self.config=json.loads((self.rig/'model.json').read_text())
        self.registration=np.load(self.rig/'registration.npz')
        xml=ET.parse(self.rig/'arm.xml').getroot()
        eq=xml.find('equality')
        if eq is None:eq=ET.SubElement(xml,'equality')
        ET.SubElement(eq,'joint',name='stand_isometric_hold',joint1='elbow',active='false',
            polycoef='0 0 0 0 0',solref='.002 1',solimp='.999 .999 .001')
        self.model=mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'))
        self.data=mujoco.MjData(self.model)
        if (self.model.nq,self.model.nv,self.model.nu)!=(1,1,0):
            raise RuntimeError('Expected one muscle-driven DOF, no native servo/motor')
        self.body=self.model.body(self.config.get('forearm_body','forearm')).id
        self.names=self.config['names']
        self.dt=float(self.model.opt.timestep)
        self.qmax=self.config['qmax_rad'];self.offset=self.config['rest_flexion_rad']
        self.qref=self.config.get('joint_q_reference_rad',0.)
        self.qmin=self.config.get('qmin_rad',0.)
        self.reference_position=np.array(self.config.get('forearm_reference_position_m',self.registration['pivot']))
        self.reference_rotation=np.array(self.config.get('forearm_reference_rotation',np.eye(3)))
        self.target=.35*self.qmax
        self.filtered_target=0.;self.target_speed=0.
        self.effort=1.;self.coactivation=0.;self.payload=0.
        self.applied_torque=0.;self.control_steps=0
        self.foreign_torque=0.
        self.integral=0.
        self.isometric=False;self.manual_excitation=0.
        self.fixture_id=self.model.equality('stand_isometric_hold').id
        source_params=json.loads((ROOT/'data/myoarm/muscles.json').read_text())
        if [p['name'] for p in source_params]!=self.names:raise RuntimeError('Physical muscle order changed')
        lengths=[]
        for q in np.linspace(self.qmin,self.qmax,31):
            self.data.qpos[0]=q+self.qref;mujoco.mj_forward(self.model,self.data);lengths.append(self.data.ten_length.copy())
        reference_lengths=np.max(lengths,axis=0)
        self.data.qpos[0]=.5*self.qmax+self.qref;mujoco.mj_forward(self.model,self.data)
        self.muscles=[]
        for i,p in enumerate(source_params):
            values={k:v for k,v in p.items() if not k.startswith('upstream_')}
            scale=float(reference_lengths[i])/(p['optimal_fiber_length']+p['tendon_slack_length'])
            if 'muscle_length_scales' in self.config:scale=self.config['muscle_length_scales'][i]
            values.update(optimal_fiber_length=p['optimal_fiber_length']*scale,
                tendon_slack_length=p['tendon_slack_length']*scale)
            self.muscles.append(SeriesElasticMuscle(MuscleParameters(**values),self.dt))
        self.data.qpos[0]=self.qref;mujoco.mj_forward(self.model,self.data)
        for m,length in zip(self.muscles,self.data.ten_length):m.reset(float(length))
        self.outputs=[m.last_output for m in self.muscles]
        self.excitation=np.zeros(6)
        self._clock=0.;self.last_packet=None
        self.debug_local=[];self.debug_bodies=[]
        debug=self.rig/'physical-bones.json'
        if debug.exists():
            for mesh in json.loads(debug.read_text())['meshes']:
                self.debug_local.extend(mesh['vertices_local_m'])
                self.debug_bodies.extend([self.model.body(mesh['body']).id]*len(mesh['vertices_local_m']))
        self.debug_local=np.array(self.debug_local)
        self.debug_bodies=np.array(self.debug_bodies,dtype=int)

    def set_payload(self, mass):
        mass=float(np.clip(mass,0,5))
        if mass==self.payload:return
        self.payload=mass
        i=self.model.body('payload').id
        self.model.body_mass[i]=max(1e-6,mass)
        self.model.body_inertia[i]=max(1e-8,.4*mass*.04**2)
        mujoco.mj_setConst(self.model,mujoco.MjData(self.model))
        mujoco.mj_forward(self.model,self.data)

    def command(self, value):
        requested=bool(value.get('isometric',self.isometric))
        if requested!=self.isometric:
            if requested:self.model.eq_data[self.fixture_id,0]=self.data.qpos[0]-self.model.qpos0[0]
            self.data.eq_active[self.fixture_id]=int(requested)
            self.isometric=requested
            self.filtered_target=float(self.data.qpos[0]-self.qref);self.target_speed=0.;self.integral=0.
            mujoco.mj_forward(self.model,self.data)
        self.manual_excitation=float(np.clip(value.get('activation',self.manual_excitation),0,1))
        if 'target_deg' in value:
            self.target=float(np.clip(np.radians(value['target_deg'])-self.offset,self.qmin,self.qmax))
        self.effort=float(np.clip(value.get('effort',self.effort),0,1))
        self.coactivation=float(np.clip(value.get('coactivation',self.coactivation),0,.5))
        if 'payload_kg' in value:self.set_payload(value['payload_kg'])

    def advance(self, duration, *, animate=False):
        self._clock+=duration
        steps=int(round(self._clock/self.dt));self._clock-=steps*self.dt
        for _ in range(steps):
            if animate:
                self.target=self.qmax*(.5-.4*np.cos(2*np.pi*float(self.data.time)/8))
            q,v=float(self.data.qpos[0]-self.qref),float(self.data.qvel[0])
            desired_speed=float(np.clip((self.target-self.filtered_target)/.2,-.3,.3))
            self.target_speed+=float(np.clip(desired_speed-self.target_speed,-self.dt,self.dt))
            self.filtered_target=float(np.clip(self.filtered_target+self.target_speed*self.dt,self.qmin,self.qmax))
            moment=-np.asarray(self.data.ten_J).reshape(6,1)[:,0]
            # Target/effort controls only; no q assignment or servo torque.
            desired=8*(self.filtered_target-q)-1.0*v+float(self.data.qfrc_bias[0])
            self.integral=float(np.clip(self.integral+8*(self.filtered_target-q)*self.dt,-5,5)) if self.effort else 0.
            desired+=self.integral
            capacity=np.array([m.params.max_isometric_force*m.capacity for m in self.muscles])
            capacity*=np.array([max(.05,1-((m.fiber_length/m.params.optimal_fiber_length-1)/m.params.force_length_width)**2)
                for m in self.muscles])
            selected=moment*desired>0
            available=float(np.sum(np.abs(moment[selected])*capacity[selected]))
            excitation=np.zeros(6)
            flex=moment>0;ext=moment<0
            flexcap=float(np.sum(moment[flex]*capacity[flex]))
            extcap=float(np.sum(-moment[ext]*capacity[ext]))
            common=self.coactivation*min(flexcap,extcap)
            if flexcap>1e-8:excitation[flex]=common/flexcap
            if extcap>1e-8:excitation[ext]=common/extcap
            if available>1e-8:excitation[selected]+=min(1.,abs(desired)/available)
            self.excitation=np.clip(excitation*self.effort,0,1)
            if self.isometric:
                self.excitation[:]=0.;self.excitation[:2]=self.manual_excitation
            lengths=self.data.ten_length.copy();velocity=-moment*v
            self.outputs=[m.step(float(u),float(length),float(speed))
                for m,u,length,speed in zip(self.muscles,self.excitation,lengths,velocity)]
            self.applied_torque=float(moment@np.array([o.tendon_force for o in self.outputs]))
            self.data.qfrc_applied[0]=self.applied_torque+self.foreign_torque
            mujoco.mj_step(self.model,self.data)
            mujoco.mj_forward(self.model,self.data)
            self.control_steps+=1
        if not np.isfinite(np.r_[self.data.qpos,self.data.qvel]).all():
            raise RuntimeError('Non-finite MuJoCo state')
        return self.snapshot()

    def bones(self):
        result=self.registration['rest'].copy()
        ids=self.registration['moving']
        result[ids]=((result[ids].astype(float)-self.reference_position)@self.reference_rotation@
            self.data.xmat[self.body].reshape(3,3).T+self.data.xpos[self.body]).astype(np.float32)
        return result

    def activation_by_group(self):
        result={}
        for i,name in enumerate(self.names):
            group=self.config['paths'][name]['group']
            if group not in result:result[group]=[0.,0.]
            weight=self.muscles[i].params.max_isometric_force
            result[group][0]+=self.outputs[i].activation*weight;result[group][1]+=weight
        return {k:a/w for k,(a,w) in result.items()}

    def physical_bones(self):
        return (np.einsum('nij,nj->ni',self.data.xmat[self.debug_bodies].reshape(-1,3,3),self.debug_local)
            +self.data.xpos[self.debug_bodies]).astype(np.float32)

    def overlay_transform(self,center):
        delta=self.data.xmat[self.body].reshape(3,3)@self.reference_rotation.T
        shift=self.data.xpos[self.body]-delta@self.reference_position
        center=np.array(center);perm=np.eye(3)[[0,2,1]]
        source_center=perm.T@center
        matrix=perm@delta@perm.T
        quat=np.empty(4);mujoco.mju_mat2Quat(quat,matrix.ravel())
        return dict(position_cm=((perm@(delta@source_center+shift)-center)*100).tolist(),
            quaternion_xyzw=quat[[1,2,3,0]].tolist())

    def snapshot(self):
        paths=[]
        for i,name in enumerate(self.names):
            adr=int(self.data.ten_wrapadr[i]);n=int(self.data.ten_wrapnum[i])
            points=self.data.wrap_xpos.reshape(-1,3)[adr:adr+n]
            paths.append(dict(name=name,points_m=points.tolist(),activation=self.outputs[i].activation,
                excitation=float(self.excitation[i]),tendon_force_n=self.outputs[i].tendon_force,
                mt_length_m=float(self.data.ten_length[i]),fiber_length_m=self.outputs[i].fiber_length,
                tendon_length_m=self.outputs[i].tendon_length,tendon_strain=self.outputs[i].tendon_strain,
                equilibrium_residual_n=self.outputs[i].equilibrium_residual))
        return dict(schema='myo.rlmuscle.physics.v1',physics_steps=self.control_steps,time_s=float(self.data.time),
            angle_deg=float(np.degrees(self.offset+self.data.qpos[0]-self.qref)),
            relative_angle_deg=float(np.degrees(self.data.qpos[0]-self.qref)),target_deg=float(np.degrees(self.offset+self.target)),
            filtered_target_deg=float(np.degrees(self.offset+self.filtered_target)),
            angular_velocity_rad_s=float(self.data.qvel[0]),effort=self.effort,coactivation=self.coactivation,
            payload_kg=self.payload,forearm_hand_mass_kg=self.config['forearm_hand_mass_kg'],applied_muscle_torque_nm=self.applied_torque,
            contacts=int(self.data.ncon),contact_torque_nm=float(self.data.qfrc_constraint[0]),
            native_servo_actuators=self.model.nu,activation_by_group=self.activation_by_group(),paths=paths,
            isometric=self.isometric,requested_biceps_excitation=self.manual_excitation,
            qpos=self.data.qpos.tolist(),qvel=self.data.qvel.tolist(),
            forearm_position_m=self.data.xpos[self.body].tolist(),forearm_rotation=self.data.xmat[self.body].reshape(3,3).tolist())


class PhysicalBoneSource:
    def __init__(self, arm):
        self.arm=arm;self.tris=arm.registration['triangles'].ravel();self.n_verts=len(arm.registration['rest'])

    def positions(self, frame):
        return self.arm.bones()


def native_checks(output):
    """Functional registration, muscle-force control and physics authority checks."""
    if RIG.name=='mujoco-arm-v3':
        from check_rlmuscle_myoarm import run
        return run(output)
    from scipy.spatial import cKDTree
    from rlmuscle_stream import atomic_json
    arm=PhysicalArm();reg=arm.registration
    points=[];max_error=0.
    for q in np.linspace(0,arm.qmax,13):
        arm.data.qpos[0]=q;mujoco.mj_forward(arm.model,arm.data)
        expected=arm.bones()
        for i in range(arm.model.ngeom):
            if arm.model.geom_type[i]!=mujoco.mjtGeom.mjGEOM_MESH:continue
            mesh=int(arm.model.geom_dataid[i]);start=int(arm.model.mesh_vertadr[mesh]);n=int(arm.model.mesh_vertnum[mesh])
            actual=arm.model.mesh_vert[start:start+n].astype(float)@arm.data.geom_xmat[i].reshape(3,3).T+arm.data.geom_xpos[i]
            # Compiled meshes change local origin/order; compare native world cloud.
            e=float(cKDTree(expected).query(actual)[0].max());max_error=max(max_error,e)
        if not np.array_equal(expected[reg['fixed']],reg['rest'][reg['fixed']]):raise AssertionError('Shoulder moved')
    assert max_error<1e-6
    # Actual physics integration under the muscle heuristic, no prescribed pose.
    trials=[]
    for fraction in (.25,.8,.25):
        arm=PhysicalArm() if not trials else arm
        arm.target=arm.qmax*fraction
        for _ in range(200):packet=arm.advance(.02)
        error=abs(arm.data.qpos[0]-arm.target)
        trials.append(dict(target_fraction=fraction,error_deg=float(np.degrees(error)),packet=packet))
        if error>np.radians(8):raise AssertionError(f'Heuristic tracking {trials[-1]}')
    # A nonzero perturbation changes q; no frame-index or controller pose overwrite.
    arm.foreign_torque=1.;before=float(arm.data.qpos[0]);arm.advance(.05)
    assert abs(float(arm.data.qpos[0])-before)>1e-5
    arm.foreign_torque=0.;arm.target=.5*arm.qmax;arm.coactivation=.2;arm.set_payload(1.)
    for _ in range(300):loaded=arm.advance(.02)
    assert abs(float(arm.data.qpos[0])-arm.target)<np.radians(8)
    assert arm.model.body_mass[arm.model.body('payload').id]==1.
    before_a=sum(loaded['activation_by_group'].values());arm.effort=0.
    for _ in range(20):released=arm.advance(.02)
    assert sum(released['activation_by_group'].values())<before_a*.01
    atomic_json(output/'result.json',dict(ok=True,native_bone_max_error_m=max_error,
        scope='Actual MuJoCo mesh/kinematic sweep and muscle-force-only tracking, no UE/Warp',trials=trials,
        loaded_coactivation=loaded,release=released))
