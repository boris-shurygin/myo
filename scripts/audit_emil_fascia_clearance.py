"""Read-only test of our straight fascia springs against original bone solids.

A segment crossing bone is a limitation of that authored straight spring,
not evidence that the source anatomy is broken. No links are removed here.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.analyze_emil_inversions import NativeCollection
from scripts.audit_emil_collision_fit import inside_surface


def bone_chord(a, b, triangles):
    low, high = np.minimum(a, b), np.maximum(a, b)
    selected = triangles[(triangles.max(1) >= low-1e-8).all(1) & (triangles.min(1) <= high+1e-8).all(1)]
    if not len(selected):
        return 0.
    direction = b-a
    e1, e2 = selected[:, 1]-selected[:, 0], selected[:, 2]-selected[:, 0]
    p = np.cross(direction, e2)
    determinant = np.einsum('ij,ij->i', e1, p)
    valid = np.abs(determinant) > 1e-12
    if not valid.any():
        return 0.
    selected, e1, e2, p, determinant = (x[valid] for x in (selected, e1, e2, p, determinant))
    offset = a-selected[:, 0]
    u = np.einsum('ij,ij->i', offset, p)/determinant
    q = np.cross(offset, e1)
    v = np.einsum('j,ij->i', direction, q)/determinant
    t = np.einsum('ij,ij->i', e2, q)/determinant
    hits = t[(u >= -1e-8) & (v >= -1e-8) & (u+v <= 1+1e-8) & (t > 1e-7) & (t < 1-1e-7)]
    hits = np.unique(np.round(hits, 8))
    if len(hits) < 2 or inside_surface(a, triangles) or inside_surface(b, triangles):
        return 0.
    length = 0.
    for left, right in zip(hits[:-1], hits[1:]):
        if inside_surface(a+direction*((left+right)/2), triangles):
            length += (right-left)*np.linalg.norm(direction)
    return float(length)


def audit(folder, output):
    info = json.loads((folder/'wrist-cut-boundary.json').read_text(encoding='utf-8'))
    bones = json.loads((folder/'bone-reference-surfaces.json').read_text(encoding='utf-8'))
    for record in (info['derived_file'], bones['source_file']):
        if hashlib.sha256(Path(record['path']).read_bytes()).hexdigest() != record['sha256']:
            raise RuntimeError('A frozen fascia-clearance source changed')
    native = NativeCollection(info['derived_file']['path'])
    rest = native.read('Vertices', 'Vertex', 1, 3).astype(float)
    fixed = native.read('Vertices', 'KinematicWeight', 9).ravel() == 1.
    si, ti = (native.read('PositionTargets', name, 37, dtype='<i4', nested=True) for name in ('SourceIndex', 'TargetIndex'))
    sw, tw = (native.read('PositionTargets', name, 38, nested=True) for name in ('SourceWeights', 'TargetWeights'))
    if any(not np.isclose(w.sum(), 1., atol=1e-5) for w in [*sw, *tw]):
        raise RuntimeError('Expected normalized fascia interpolation weights')
    a = np.array([w@rest[i] for i, w in zip(si, sw)])
    b = np.array([w@rest[i] for i, w in zip(ti, tw)])
    free = np.array([not fixed[np.concatenate([i, j])].all() for i, j in zip(si, ti)])
    group = np.searchsorted(np.cumsum([g['VertexCount'] for g in info['native_audit']['geometries']]), np.arange(len(rest)), side='right')
    archive = folder/'bone-reference-surfaces.npz'
    data = np.load(archive)
    bp, bf, bg = (data[k] for k in ('points', 'faces', 'face_geometry'))
    result = dict(native_source=info['derived_file'], bone_source=bones['source_file'],
                  bone_archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                  springs=len(a), free_involved=int(free.sum()), bones=[], fem_run=False, geometry_accepted=False,
                  scope='Rest straight spring chords with both endpoints outside the closed bone. '
                        'A crossing is not an anatomical diagnosis. No constraints, source meshes or poses changed.')
    for component, name in ((21, 'humerus'), (22, 'ulna'), (23, 'radius')):
        triangles = bp[bf[bg == component]].astype(float)
        low, high = triangles.min((0, 1)), triangles.max((0, 1))
        candidates = np.flatnonzero((np.maximum(a, b) >= low).all(1) & (np.minimum(a, b) <= high).all(1))
        rows = []
        for i in candidates:
            length = bone_chord(a[i], b[i], triangles)
            if length > 1e-5:
                rows.append(dict(spring=int(i), bone_chord_cm=length, free_involved=bool(free[i]),
                                 source_geometry=np.unique(group[si[i]]).tolist(), target_geometry=np.unique(group[ti[i]]).tolist(),
                                 source_particles=si[i].tolist(), target_particles=ti[i].tolist()))
        rows.sort(key=lambda r: r['bone_chord_cm'], reverse=True)
        result['bones'].append(dict(bone=name, component=component, crossings=rows,
                                    free_involved_crossings=sum(r['free_involved'] for r in rows)))
        output.write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(name, len(rows), result['bones'][-1]['free_involved_crossings'], flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=Path(__file__).resolve().parents[1]/'data/epic/MLDeformerSample/myo-rig-process/muscles')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit(args.folder, args.output)
