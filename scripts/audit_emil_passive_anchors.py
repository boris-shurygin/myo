"""Measure missing direct anchors without treating skin weights as anatomy."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.analyze_emil_inversions import NativeCollection
from scripts.plan_emil_bone_footprints import distances


def audit(folder):
    scene=json.loads((folder/'sceneFootprintCollidersMerged.json').read_text(encoding='utf-8'))
    info=scene['active'];source=info['derived_file']
    if hashlib.sha256(Path(source['path']).read_bytes()).hexdigest()!=source['sha256']:
        raise RuntimeError('The frozen guided tissue source changed')
    bone_manifest=json.loads((folder/'bone-reference-surfaces.json').read_text(encoding='utf-8'))
    bone_source=bone_manifest['source_file']
    if hashlib.sha256(Path(bone_source['path']).read_bytes()).hexdigest()!=bone_source['sha256']:
        raise RuntimeError('The original bone source changed')
    original=json.loads((folder/'source.json').read_text(encoding='utf-8'))
    native=NativeCollection(source['path'])
    points=native.read('Vertices','Vertex',1,3).astype(float)
    fixed=native.read('Vertices','KinematicWeight',9).ravel()==1.
    bones=native.read('Vertices','BoneIndices',37,dtype='<i4',nested=True)
    names=[r['name'] for r in info['rig']['reference']]
    counts=[r['VertexCount'] for r in info['native_audit']['geometries']]
    geometry=np.searchsorted(np.cumsum(counts),np.arange(len(points)),side='right')
    surfaces=np.load(folder/'bone-reference-surfaces.npz')
    bp,bf,bg=[surfaces[k] for k in ('points','faces','face_geometry')]
    humerus_faces=bf[bg==21];humerus_points=bp[np.unique(humerus_faces)]
    rows=[]
    for group,part in enumerate(original['components']):
        own=np.flatnonzero(geometry==group);hard=own[fixed[own]]
        by_bone={}
        for i in hard:
            key=','.join(names[k] for k in bones[i]);by_bone.setdefault(key,[]).append(int(i))
        row=dict(geometry=group,source_component=part['source_component'],particles=len(own),
            actual_hard_anchors=len(hard),actual_named_bone_anchors=by_bone,
            active_footprint_authored=group in (24,25,27,28,29))
        # A location audit, not a new origin assignment: some nearby surfaces
        # slide over bone, so proximity alone cannot authorize their hard pins.
        if group in range(8,24) and any(n.startswith('humerus_r') for n in part['influencing_bones']):
            candidates=own[(points[own]>=humerus_points.min(0)-.4).all(1)
                &(points[own]<=humerus_points.max(0)+.4).all(1)]
            gap=distances(points[candidates],bp,humerus_faces)
            selected=candidates[gap<=.4]
            row['near_original_humerus']={'threshold_cm':.4,'indices':selected.tolist(),
                'count':len(selected),'already_hard_count':int(fixed[selected].sum()),
                'gap_quantiles_cm':np.quantile(gap[gap<=.4],[0,.5,1]).tolist() if len(selected) else None,
                'bounds_cm':[points[selected].min(0).tolist(),points[selected].max(0).tolist()] if len(selected) else None,
                'anatomical_origin_verified':False}
        rows.append(row)
    result=dict(native_source=source,bone_source=bone_source,rows=rows,rig_modified=False,
        scope='Actual hard anchor counts and near-humerus location evidence. '
              'No source muscle identity, anatomical attachment ground truth or pin mask is inferred.')
    (folder/'passive-anchor-audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=Path(__file__).resolve().parents[1]/
        'data/epic/MLDeformerSample/myo-rig-process/muscles')
    args=parser.parse_args();result=audit(args.folder)
    print(json.dumps([{'geometry':r['geometry'],'source_component':r['source_component'],
        'hard':r['actual_hard_anchors'],'humerus':len(r['actual_named_bone_anchors'].get('humerus_r',[])),
        'near_humerus':r.get('near_original_humerus',{}).get('count')}
        for r in result['rows']],indent=2))
