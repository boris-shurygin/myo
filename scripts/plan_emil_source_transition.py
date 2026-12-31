"""Use original muscle skinning to audit hard pins around the fixed elbow."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from scripts.analyze_emil_inversions import NativeCollection
from scripts.emil_muscle_bindings import closest_triangle_binding


def plan(project):
    folder=project/'myo-rig-process/muscles'
    scene=json.loads((folder/'sceneFullBulkSOR.json').read_text(encoding='utf-8'))
    info=scene['active'];source=json.loads((folder/'source-skin-weights.json').read_text(encoding='utf-8'))
    for record in (info['derived_file'],source['source_file']):
        if hashlib.sha256(Path(record['path']).read_bytes()).hexdigest()!=record['sha256']:
            raise RuntimeError('A source transition input changed: '+record['path'])
    rig=info['rig']['reference'];names=[b['name'] for b in rig]
    if set(source['bones'])!=set(names):raise RuntimeError('Source skinning and physical rig bone names differ')
    if {b['name']:b['parent'] for b in source['reference']}!={b['name']:b['parent'] for b in rig}:
        raise RuntimeError('Source skinning and native rig hierarchy differ')
    source_frames={b['name']:b for b in source['reference']}
    frame_error=max(np.linalg.norm(np.array(b['global_position_cm'])-source_frames[b['name']]['global_position_cm']) for b in rig)
    if frame_error>.001:raise RuntimeError('Source skinning and native rig reference frames differ')
    moving={'ulna_r'}
    while True:
        more={b['name'] for b in rig if b['parent'] in moving}-moving
        if not more:break
        moving.update(more)
    # Muscle meshes and the bone mesh have the same87 names in different
    # serialized orders. Resolve source weights by their own names.
    moving_ids=np.array([i for i,n in enumerate(source['bones']) if n in moving])
    native=NativeCollection(info['derived_file']['path'])
    rest=native.read('Vertices','Vertex',1,3).astype(float)
    fixed=native.read('Vertices','KinematicWeight',9).ravel()==1.
    bones=native.read('Vertices','BoneIndices',37,dtype='<i4',nested=True)
    weights=native.read('Vertices','BoneWeights',38,nested=True)
    counts=[g['VertexCount'] for g in info['native_audit']['geometries']]
    groups=np.searchsorted(np.cumsum(counts),np.arange(len(rest)),side='right')
    caps=json.loads((folder/'attachments.json').read_text(encoding='utf-8'))['regions']
    protected=np.zeros(len(rest),dtype=bool)
    for cap in caps:protected[cap['indices']]=True
    if not fixed[protected].all():raise RuntimeError('An explicit activation endpoint is not fixed')
    archive=Path(source['archive']);data=np.load(archive)
    p,f,vg,fg=[data[k] for k in ('points','faces','vertex_geometry','face_geometry')]
    fraction=np.zeros(len(p))
    for i,(lo,hi) in enumerate(zip(data['offsets'][:-1],data['offsets'][1:])):
        ii,ww=data['indices'][lo:hi],data['weights'][lo:hi]
        fraction[i]=ww[np.isin(ii,moving_ids)].sum()/ww.sum()
    projected=np.zeros(len(rest));distance=np.zeros(len(rest));rows=[]
    for group in range(len(counts)):
        vertices=np.flatnonzero(vg==group);faces=f[fg==group]
        triangles=p[faces];low=triangles.min(1);high=triangles.max(1)
        for i in np.flatnonzero(fixed & ~protected & (groups==group)):
            distances=np.linalg.norm(p[vertices]-rest[i],axis=1);nearest=vertices[distances.argmin()]
            if distances.min()<1e-4:
                value=float(fraction[nearest]);gap=float(distances.min())
            else:
                # The nearest vertex gives an upper bound on nearest surface
                # distance. AABB lower bounds safely discard distant faces.
                lower=np.maximum(np.maximum(low-rest[i],rest[i]-high),0.)
                candidates=faces[(lower*lower).sum(1)<=distances.min()**2+1e-10]
                parent,bary,_,gap=closest_triangle_binding(rest[i],p,candidates)
                value=float(bary[:3]@fraction[parent[:3]])
            projected[i]=value;distance[i]=gap
            automatic=float(sum(w for b,w in zip(bones[i],weights[i]) if names[b] in moving))
            mixed=1e-6<value<1-1e-6
            mismatch=not mixed and abs(value-automatic)>.5
            if mixed or mismatch:
                rows.append({'vertex':int(i),'geometry':group,'source_moving_fraction':value,
                    'automatic_moving_fraction':automatic,'source_projection_cm':gap,
                    'reason':'Source blends the two elbow rigid groups' if mixed else 'Automatic pin disagrees with source rigid group'})
    indices=[r['vertex'] for r in rows]
    result={'native_source':info['derived_file'],'source_skin_mesh':source['source_file'],
        'source_archive':str(archive),'source_archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
        'original_hard_pins':int(fixed.sum()),'retained_hard_pins':int(fixed.sum())-len(indices),
        'protected_explicit_endpoint_vertices':int(protected.sum()),'release_indices':indices,'rows':rows,
        'max_source_projection_cm':float(distance.max()),'max_reference_frame_position_error_cm':float(frame_error),
        'native_bone_order':names,'source_bone_order':source['bones'],
        'scope':'Original artist muscle skinning guides only the compliant hinge transition. Preserve explicit active endpoints; do not make hard blended LBS pins or claim anatomical attachment calibration.'}
    (folder/'source-transition-plan.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    np.savez_compressed(folder/'source-transition-fractions.npz',source_moving_fraction=projected,
        projection_distance_cm=distance,original_hard=fixed,protected=protected)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[1]/'data/epic/MLDeformerSample')
    args=parser.parse_args();result=plan(args.project.resolve())
    print(json.dumps({k:result[k] for k in ('original_hard_pins','retained_hard_pins','protected_explicit_endpoint_vertices','max_source_projection_cm')},indent=2))
