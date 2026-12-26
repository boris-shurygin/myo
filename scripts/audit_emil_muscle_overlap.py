"""Read-only inter-muscle penetration depth in source and frozen rest surfaces."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.analyze_emil_inversions import NativeCollection
from scripts.audit_emil_collision_fit import inside_surface
from scripts.emil_muscle_bindings import closest_triangle_binding


def measure(points, faces, face_groups, vertex_groups):
    groups=sorted(np.unique(face_groups).tolist());parts={};rows=[];topology=[]
    _,inverse=np.unique(points,axis=0,return_inverse=True)
    for group in groups:
        own=faces[face_groups==group];ids=np.unique(own);cloud=points[ids]
        welded=inverse[own]
        edges=np.sort(np.concatenate([welded[:,[0,1]],welded[:,[1,2]],welded[:,[2,0]]]),axis=1)
        _,counts=np.unique(edges,axis=0,return_counts=True)
        topology.append(dict(geometry=group,edges_with_one_face=int((counts==1).sum()),
            edges_with_more_than_two_faces=int((counts>2).sum()),closed_target=bool((counts==2).all())))
        if (counts!=2).any():continue
        parts[group]=(own,ids,cloud.min(0),cloud.max(0))
    for target,(own,ids,low,high) in parts.items():
        triangles=points[own];tl,th=triangles.min(1),triangles.max(1)
        candidates=np.flatnonzero((vertex_groups!=target)&(points>=low).all(1)&(points<=high).all(1))
        inside=[]
        for i in candidates:
            point=points[i]
            if not inside_surface(point,triangles):continue
            upper=np.sum((points[ids]-point)**2,axis=1).min()
            lower=np.maximum(np.maximum(tl-point,point-th),0.)
            nearby=own[np.sum(lower*lower,axis=1)<=upper+1e-10]
            depth=closest_triangle_binding(point,points,nearby)[3]
            if depth>.001:inside.append((int(i),int(vertex_groups[i]),depth))
        for source in sorted({i[1] for i in inside}):
            selected=sorted((r for r in inside if r[1]==source),key=lambda r:r[2],reverse=True)
            rows.append(dict(source_geometry=source,target_geometry=target,
                vertices_deeper_than_001cm=len(selected),
                vertices_deeper_than_01cm=sum(r[2]>.01 for r in selected),
                vertices_deeper_than_04cm=sum(r[2]>.04 for r in selected),
                maximum_depth_cm=selected[0][2],
                worst=[dict(vertex=i,depth_cm=d) for i,_,d in selected[:12]]))
    return sorted(rows,key=lambda r:r['maximum_depth_cm'],reverse=True),topology


def audit(folder,output):
    source=json.loads((folder/'source-skin-weights.json').read_text(encoding='utf-8'))
    transition=json.loads((folder/'source-transition-plan.json').read_text(encoding='utf-8'))
    archive=Path(source['archive'])
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=transition['source_archive_sha256']:
        raise RuntimeError('The original source weights/surfaces archive changed')
    if hashlib.sha256(Path(source['source_file']['path']).read_bytes()).hexdigest()!=source['source_file']['sha256']:
        raise RuntimeError('The source muscle asset changed')
    original=np.load(archive)
    record=json.loads((folder/'passive-humeral-origins.json').read_text(encoding='utf-8'))
    native=NativeCollection(record['derived_file']['path'])
    if hashlib.sha256(native.path.read_bytes()).hexdigest()!=record['derived_file']['sha256']:
        raise RuntimeError('The frozen native muscle asset changed')
    points=native.read('Vertices','Vertex',1,3).astype(float)
    faces=native.read('Faces','Indices',2,3,'<i4')
    counts=[r['VertexCount'] for r in record['native_audit']['geometries']]
    groups=np.searchsorted(np.cumsum(counts),np.arange(len(points)),side='right')
    result=dict(source=source['source_file'],source_archive_sha256=transition['source_archive_sha256'],
        native_source=record['derived_file'],scenarios=[],geometry_accepted=False,
        scope='Original artist surfaces and frozen native rest boundary, no FEM or source edits. '
              'Winding inside closed components plus nearest-triangle depth. Vertex counts are not overlap volume. '
              'Depth is sampled at vertices; its maximum is a lower bound, and zero does not prove disjoint surfaces.')
    for label,p,f,fg,vg in (
        ('original_source',original['points'].astype(float),original['faces'],original['face_geometry'],original['vertex_geometry']),
        ('native_rest',points,faces,groups[faces[:,0]],groups)):
        rows,topology=measure(p,f,fg,vg)
        result['scenarios'].append(dict(label=label,pairs=rows,topology=topology,
            excluded_open_or_nonmanifold_targets=[r['geometry'] for r in topology if not r['closed_target']],
            maximum_depth_cm=max((r['maximum_depth_cm'] for r in rows),default=0)))
        output.write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(label,'maximum_depth_cm',result['scenarios'][-1]['maximum_depth_cm'],'directed_pairs',len(rows),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=Path(__file__).resolve().parents[1]/'data/epic/MLDeformerSample/myo-rig-process/muscles')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();audit(args.folder,args.output)
