"""Repair render bindings that cross disconnected source muscle components.

No FEM, anatomy edits or particle motion: only barycentric parent selection.
"""

import numpy as np


def surface_geometry_membership(points, faces, rest, geometry_counts, muscle_count=30):
    """Prove disconnected source surfaces match their own tet components."""
    unique, inverse = np.unique(points, axis=0, return_inverse=True)
    parent = np.arange(len(unique))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for face in inverse[faces]:
        a, b, c = map(find, face)
        parent[b] = a
        parent[c] = a
    _, labels = np.unique([find(i) for i in range(len(unique))], return_inverse=True)
    if labels.max()+1 != muscle_count:
        raise RuntimeError("The source no longer has the inspected separate muscle components")
    end = np.cumsum(geometry_counts)
    start = np.r_[0, end[:-1]]
    boxes = np.asarray([[rest[lo:hi].min(0), rest[lo:hi].max(0)]
                        for lo, hi in zip(start[:muscle_count], end[:muscle_count])])
    source_boxes = np.asarray([[unique[labels == i].min(0), unique[labels == i].max(0)]
                               for i in range(muscle_count)])
    cost = np.linalg.norm((source_boxes[:, None]-boxes[None]).reshape(muscle_count, muscle_count, 6), axis=2)
    mapping = cost.argmin(1)
    errors = cost[np.arange(muscle_count), mapping]
    if len(set(mapping)) != muscle_count or errors.max() > .05:
        raise RuntimeError("Source/native rest bounds do not give the verified muscle bijection")
    return mapping[labels[inverse]], errors


def closest_triangle_binding(point, vertices, triangles):
    p=vertices[triangles].astype(float)
    a,b=p[:,1]-p[:,0],p[:,2]-p[:,0]
    d=point-p[:,0]
    aa,ab,bb=np.einsum('ij,ij->i',a,a),np.einsum('ij,ij->i',a,b),np.einsum('ij,ij->i',b,b)
    da,db=np.einsum('ij,ij->i',d,a),np.einsum('ij,ij->i',d,b)
    den=aa*bb-ab*ab
    valid=den>1e-16
    u=np.divide(bb*da-ab*db,den,out=np.zeros_like(den),where=valid)
    v=np.divide(aa*db-ab*da,den,out=np.zeros_like(den),where=valid)
    weights=np.c_[1-u-v,u,v]
    inside=valid&(weights>=0).all(1)
    distances=np.where(inside,np.sum((np.einsum('ni,nij->nj',weights,p)-point)**2,axis=1),np.inf)
    for i,j in ((0,1),(1,2),(2,0)):
        edge=p[:,j]-p[:,i]
        length=np.einsum('ij,ij->i',edge,edge)
        t=np.clip(np.divide(np.einsum('ij,ij->i',point-p[:,i],edge),length,
                            out=np.zeros_like(length),where=length>1e-16),0,1)
        candidate=np.zeros_like(weights);candidate[:,i]=1-t;candidate[:,j]=t
        distance=np.sum((np.einsum('ni,nij->nj',candidate,p)-point)**2,axis=1)
        better=valid&(distance<distances)
        weights[better],distances[better]=candidate[better],distance[better]
    index=int(np.argmin(distances))
    if not np.isfinite(distances[index]):raise RuntimeError('No valid parent face in this tissue')
    w=np.r_[weights[index],0.]
    offset=w[:3]@p[index]-point
    return np.r_[triangles[index],-1],w,offset,float(np.sqrt(distances[index]))


def gpu_parent_indices(original, parents):
    """Match native sorted condensation, keeping the -1 surface sentinel."""
    used = np.unique(original[original >= 0])
    indices = np.searchsorted(used, np.maximum(parents, 0))
    valid = parents >= 0
    if (indices[valid] >= len(used)).any() or not np.array_equal(used[indices[valid]], parents[valid]):
        raise RuntimeError("A repaired parent is absent from the native sparse GPU buffer")
    return np.where(valid, indices, -1), used


def rebind_owned_vertices(rest,cells,faces,render,parents,weights,offsets,expected,vertex_geometry,available_particles=None):
    """Keep valid native rows; rebind all coincident seams of a wrong row."""
    parents,weights,offsets=[a.copy() for a in (parents,weights,offsets)]
    wrong=vertex_geometry[parents[:,0]]!=expected
    _,unique_rows,inverse=np.unique(np.c_[expected,render],axis=0,return_index=True,return_inverse=True)
    selected=np.isin(inverse,np.unique(inverse[wrong]))
    changes=[]
    for key in np.unique(inverse[selected]):
        rows=np.flatnonzero(inverse==key)
        row=int(unique_rows[key]);geo=expected[row];point=render[row].astype(float)
        good=rows[~wrong[rows]]
        if len(good):
            source=good[0];p,w,o=parents[source],weights[source],offsets[source]
            kind='existing native coincident parent';distance=float(np.linalg.norm(o))
        else:
            own=cells[(vertex_geometry[cells]==geo).all(1)]
            if available_particles is not None:
                own=own[np.isin(own,available_particles).all(1)]
            matrix=np.transpose(rest[own[:,1:]]-rest[own[:,:1]],(0,2,1))
            xyz=np.einsum('nij,nj->ni',np.linalg.inv(matrix),point-rest[own[:,0]])
            bary=np.c_[1-xyz.sum(1),xyz]
            inside=(bary>=0).all(1)&(bary<=1).all(1)
            if inside.any():
                candidates=np.flatnonzero(inside);chosen=candidates[np.argmax(bary[inside].min(1))]
                p,w,o=own[chosen],bary[chosen],np.zeros(3);kind='own native tetrahedron';distance=0.
            else:
                surface=faces[(vertex_geometry[faces]==geo).all(1)]
                if available_particles is not None:
                    surface=surface[np.isin(surface,available_particles).all(1)]
                if not len(surface):raise RuntimeError('No own boundary in the native GPU particle buffer')
                p,w,o,distance=closest_triangle_binding(point,rest,surface)
                kind='own native surface triangle'
                if distance>1.:raise RuntimeError('Own-tissue projection exceeds the native 1 cm search radius')
        parents[rows],weights[rows],offsets[rows]=p,w,o
        changes.append({'render_rows':rows.tolist(),'geometry':int(geo),'kind':kind,'rest_projection_distance_cm':distance})
    if np.any(vertex_geometry[parents[:,0]]!=expected):raise RuntimeError('A cross-tissue binding remains')
    return parents,weights,offsets,selected,changes
