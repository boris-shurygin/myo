"""Author a declared rigid wrist-cut boundary for two unanchored distal ends.

This is a cropped-stand boundary condition, not anatomical insertion inference.
It preserves every source position and its existing offset from the bones.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.analyze_emil_inversions import NativeCollection


def plan(folder):
    info=json.loads((folder/'passive-humeral-origins.json').read_text(encoding='utf-8'))
    record=info['derived_file'];native=NativeCollection(record['path'])
    if hashlib.sha256(native.path.read_bytes()).hexdigest()!=record['sha256']:
        raise RuntimeError('The frozen passive-origin collection changed')
    points=native.read('Vertices','Vertex',1,3).astype(float)
    fixed=native.read('Vertices','KinematicWeight',9).ravel()==1.
    bb=native.read('Vertices','BoneIndices',37,dtype='<i4',nested=True)
    reference=info['rig']['reference'];by_name={r['name']:r for r in reference}
    elbow=np.array(by_name['ulna_r']['global_position_cm']);wrist=np.array(by_name['hand_r']['global_position_cm'])
    length=float(np.linalg.norm(wrist-elbow));axis=(wrist-elbow)/length
    counts=[r['VertexCount'] for r in info['native_audit']['geometries']]
    groups=np.searchsorted(np.cumsum(counts),np.arange(len(points)),side='right')
    humerus=next(i for i,r in enumerate(reference) if r['name']=='humerus_r')
    rows=[]
    # These whole source components were identified by coverage, not bad-cell
    # IDs: only two humeral points, no distal moving-frame boundary at all.
    for group,source_component in ((16,85),(21,92)):
        own=np.flatnonzero(groups==group);pins=own[fixed[own]]
        if len(pins)!=2 or any(bb[i].tolist()!=[humerus] for i in pins):
            raise RuntimeError('Reaudit distal coverage before reusing this cut-boundary plan')
        coordinate=(points[own]-elbow)@axis
        if abs(float(coordinate.max())-length)>1.:
            raise RuntimeError('The component does not end near the declared wrist cut')
        selected=own[coordinate>=coordinate.max()-.5]
        if len(selected)<3 or fixed[selected].any():raise RuntimeError('Unsupported or already constrained distal cap')
        rows.append(dict(geometry=group,source_component=source_component,indices=selected.tolist(),
            count=len(selected),cut_axis_max_cm=float(coordinate.max()),cap_thickness_cm=.5,
            previous_humeral_pin_count=2,previous_distal_pin_count=0,
            bone='ulna_r',role='Rigid continuation at cropped wrist; original reference offsets retained'))
    result=dict(native_source=record,reference=info['rig']['reference'],regions=rows,
        forearm_axis_world=axis.tolist(),elbow_cm=elbow.tolist(),wrist_cm=wrist.tolist(),forearm_length_cm=length,
        anatomical_insertion_verified=False,
        scope='Explicit cropped-stand wrist boundary on two distal-free components. '
              'No bone snapping, source motion, anatomical insertion claim or bad-cell selection. '
              'All wrist/finger bones are rigid with ulna in this1DOF stand.')
    (folder/'wrist-cut-plan.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


if __name__=='__main__':
    folder=Path(__file__).resolve().parents[1]/'data/epic/MLDeformerSample/myo-rig-process/muscles'
    r=plan(folder);print(json.dumps(r['regions'],indent=2))
