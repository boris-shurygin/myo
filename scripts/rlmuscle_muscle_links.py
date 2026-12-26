"""Conservative rest-neighbor muscle springs using the upstream XPBD kernel."""
from collections import Counter
import numpy as np
import warp as wp

from rlmuscle_stream import atomic_json


@wp.kernel
def reject_bone_crossing(pos:wp.array(dtype=wp.vec3),a:wp.array(dtype=int),b:wp.array(dtype=int),
                         mesh:wp.uint64,reject:wp.array(dtype=int)):
    i=wp.tid()
    x,y=pos[a[i]],pos[b[i]]
    d=wp.length(y-x)
    bad=int(0)
    q0=wp.mesh_query_point_sign_normal(mesh,x,0.2)
    q1=wp.mesh_query_point_sign_normal(mesh,y,0.2)
    if q0.result and q0.sign<0.0:bad=bad|1
    if q1.result and q1.sign<0.0:bad=bad|2
    if d>2.0e-5:
        direction=(y-x)/d
        hit=wp.mesh_query_ray(mesh,x+direction*1.0e-5,direction,d-2.0e-5)
        if hit.result:bad=bad|4
    reject[i]=bad


def install_links(sim, bone_mesh, output, radius=.01, stiffness=1e4):
    """One disjoint spring per free surface point, rest gaps preserved.

    Nearest-neighbor rest construction follows the author recipe. Our
    conservative matching makes endpoints disjoint, so the upstream in-place
    spring kernel cannot read particles another spring is updating in parallel.
    These generated links are not an artist-authored anatomical fascia map.
    """
    from scipy.spatial import cKDTree
    from muscle.mg.kernel import solve_m2m_glue_kernel
    rest=sim.pos0_np
    mid=np.full(sim.NV,-1,np.int32)
    for j in range(4):mid[sim.tet_np[:,j]]=sim.muscle_id_np
    if (mid<0).any():raise RuntimeError('Missing muscle identity')
    hard=np.zeros(sim.NV,bool)
    hard[sim._pin_pts_np[sim.pin_active.numpy().astype(bool)]]=True
    surface=np.unique(np.asarray(sim.surf_flat))
    surface=surface[~hard[surface]]
    distance,neighbor=cKDTree(rest[surface]).query(rest[surface],k=min(9,len(surface)))
    aa=np.repeat(surface,neighbor.shape[1]);bb=surface[neighbor.ravel()]
    dd=distance.ravel()
    eligible=(aa<bb)&(mid[aa]!=mid[bb])&(dd<=radius)&(dd>1e-6)
    pairs=np.column_stack((aa[eligible],bb[eligible])).astype(np.int32)
    if len(pairs)==0:raise RuntimeError('No neighboring free muscle surfaces found')
    flags=wp.zeros(len(pairs),dtype=int,device=sim._device)
    wp.launch(reject_bone_crossing,dim=len(pairs),inputs=[sim.pos0,
        wp.array(pairs[:,0],dtype=int,device=sim._device),wp.array(pairs[:,1],dtype=int,device=sim._device),
        bone_mesh.id,flags],device=sim._device)
    rejected=flags.numpy()
    allowed=pairs[rejected==0]
    distances=np.linalg.norm(rest[allowed[:,0]]-rest[allowed[:,1]],axis=1)
    used=np.zeros(sim.NV,bool);selected=[]
    for index in np.lexsort((allowed[:,1],allowed[:,0],distances)):
        a,b=allowed[index]
        if not used[a] and not used[b]:
            selected.append((a,b));used[[a,b]]=True
    selected=np.asarray(selected,np.int32).reshape(-1,2)
    if not len(selected):raise RuntimeError('Bone filter removed all muscle springs')
    assert len(np.unique(selected))==selected.size and not hard[selected].any()
    lengths=np.linalg.norm(rest[selected[:,0]]-rest[selected[:,1]],axis=1).astype(np.float32)
    sim.n_m2m=len(selected)
    sim.m2m_a=wp.array(selected[:,0],dtype=int,device=sim._device)
    sim.m2m_b=wp.array(selected[:,1],dtype=int,device=sim._device)
    sim.m2m_restlen=wp.array(lengths,dtype=float,device=sim._device)
    sim.m2m_compliance=wp.array(np.full(len(selected),1/stiffness,np.float32),dtype=float,device=sim._device)
    sim.m2m_L=wp.zeros(len(selected),dtype=float,device=sim._device)
    def solve_links():
        sim.m2m_L.zero_()
        wp.launch(solve_m2m_glue_kernel,dim=sim.n_m2m,
            inputs=[sim.m2m_a,sim.m2m_b,sim.m2m_restlen,sim.m2m_compliance,
                sim.mass,sim.stopped,sim.m2m_L,sim.dt,sim.omega,sim.pos],device=sim._device)
    sim._solve_m2m_glue=solve_links
    histogram=Counter(' / '.join(sorted((sim.muscle_id_strings[mid[a]],sim.muscle_id_strings[mid[b]]))) for a,b in selected)
    np.savez(output/'muscle-links.npz',pairs=selected,rest_length_m=lengths)
    report=dict(count=len(selected),radius_m=radius,stiffness=stiffness,
        candidate_pairs=len(pairs),bone_rejected_pairs=int((rejected!=0).sum()),
        disjoint_endpoints=True,hard_endpoints=0,named_pairs=dict(histogram),
        source_kernel='muscle.mg.kernel.solve_m2m_glue_kernel',
        provenance='Our rest-surface nearest-neighbor matching, not a supplied anatomical glue mask',
        explicit_muscle_collision=False)
    atomic_json(output/'muscle-links.json',report)
    return report
