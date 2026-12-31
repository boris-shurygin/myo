"""Closed-solid bone projection, keeping separate bone interiors distinct."""
import numpy as np
import warp as wp


@wp.kernel
def project_bones(pos:wp.array(dtype=wp.vec3),inv_mass:wp.array(dtype=float),ids:wp.array(dtype=wp.uint64),
                  lower:wp.array(dtype=wp.vec3),upper:wp.array(dtype=wp.vec3),gap:float,passes:int):
    i=wp.tid()
    if inv_mass[i]==0.:return
    p=pos[i]
    for iteration in range(passes):
        changed=bool(False)
        for b in range(ids.shape[0]):
            lo=lower[b];hi=upper[b]
            if p[0]<lo[0]-gap or p[1]<lo[1]-gap or p[2]<lo[2]-gap:continue
            if p[0]>hi[0]+gap or p[1]>hi[1]+gap or p[2]>hi[2]+gap:continue
            q=wp.mesh_query_point_sign_winding_number(ids[b],p,0.5)
            if q.result:
                cp=wp.mesh_eval_position(ids[b],q.face,q.u,q.v)
                delta=p-cp;length=wp.length(delta)
                if length>1.e-9 and q.sign*length<gap:
                    corrected=cp+(delta/length)*(q.sign*gap)
                    if wp.length(corrected-p)>1.e-8:changed=True
                    p=corrected
        if not changed:break
    pos[i]=p


class ClosedBoneContact:
    def __init__(self,sim,bone,source,passes=64):
        from muscle.util.geo_io import GeoFile
        geo=GeoFile(str(source/'data/humanV2/model/bone/bone_1.geo'))
        groups=geo.prim_attr('muscle_id');names=geo.prim_attr_strings('muscle_id')
        faces=geo.tet_indices.reshape(-1,3)
        rest=geo.positions.astype(float)
        self.bone=bone;self.sim=sim;self.passes=passes;self.gap=1e-5
        self.coll_inv_mass=bone.coll_inv_mass
        self.meshes=[];self.used=[];self.names=[]
        for name in ('R_humerus','R_ulna','R_radius'):
            f=faces[groups==names.index(name)].copy()
            edges=np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]))
            _,counts=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)
            if not (counts==2).all():raise RuntimeError(f'{name} is not a closed manifold')
            v=rest[f]
            if np.einsum('ij,ij->i',v[:,0],np.cross(v[:,1],v[:,2])).sum()<0:f=f[:,[0,2,1]]
            mesh=wp.Mesh(points=bone.mesh.points,indices=wp.array(f.ravel(),dtype=int,device=sim._device),
                support_winding_number=True,bvh_constructor='sah')
            self.meshes.append(mesh);self.used.append(np.unique(f));self.names.append(name)
        self.ids=wp.array([m.id for m in self.meshes],dtype=wp.uint64,device=sim._device)
        self.lower=wp.zeros(3,dtype=wp.vec3,device=sim._device)
        self.upper=wp.zeros(3,dtype=wp.vec3,device=sim._device)
        self.update()

    def update(self):
        for mesh in self.meshes:mesh.refit()
        p=self.bone._cur_verts
        self.lower.assign(np.array([p[ids].min(0) for ids in self.used],np.float32))
        self.upper.assign(np.array([p[ids].max(0) for ids in self.used],np.float32))

    def __call__(self):
        wp.launch(project_bones,dim=self.sim.NV,inputs=[self.sim.pos,self.coll_inv_mass,self.ids,
            self.lower,self.upper,self.gap,self.passes],device=self.sim._device)

    def penetration_stats(self):
        # A diagnostic, not a second projection; preserve actual native state.
        from rlmuscle_elbow_audit import query
        points=self.sim.pos.numpy()
        phi=np.min([query(mesh,points)[0] for mesh in self.meshes],axis=0)
        free=self.coll_inv_mass.numpy()>0
        return dict(free_inside_01mm=int(((phi<-.0001)&free).sum()),
            max_free_depth_mm=float(max(0,-phi[free].min())*1000),bones=list(self.names))


def install(sim,driver,source):
    contact=ClosedBoneContact(sim,driver.collider,source)
    original=driver.collider.set_frame
    def set_frame(frame):
        original(frame);contact.update()
    driver.collider.set_frame=set_frame
    sim.collision_solvers.append(contact)
    return contact
