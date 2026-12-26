"""Read-only reference fit of saved bone hulls against free tissue particles."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.analyze_emil_inversions import NativeCollection
from scripts.emil_muscle_bindings import closest_triangle_binding


def inside_surface(point, triangles):
    v = triangles-point
    length = np.linalg.norm(v, axis=2)
    numerator = np.einsum('ij,ij->i', v[:, 0], np.cross(v[:, 1], v[:, 2]))
    denominator = length.prod(1)
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        denominator += np.einsum('ij,ij->i', v[:, i], v[:, j])*length[:, k]
    winding = abs((2*np.arctan2(numerator, denominator)).sum()/(4*np.pi))
    return bool(winding > .5)


def audit(folder, variant=''):
    info = json.loads((folder/'bone-footprints-guided.json').read_text(encoding='utf-8'))
    key = 'bone-collision-shapes'+('-'+variant if variant else '')
    hulls = json.loads((folder/(key+'.json')).read_text(encoding='utf-8'))
    for record in (info['derived_file'], hulls['source']['source_file'], *[p['file'] for p in hulls['source']['parts']]):
        if hashlib.sha256(Path(record['path']).read_bytes()).hexdigest() != record['sha256']:
            raise RuntimeError('A collision fit audit source changed')
    native = NativeCollection(info['derived_file']['path'])
    rest = native.read('Vertices', 'Vertex', 1, 3).astype(float)
    fixed = native.read('Vertices', 'KinematicWeight', 9).ravel() == 1.
    group = np.searchsorted(np.cumsum([g['VertexCount'] for g in info['native_audit']['geometries']]),
                           np.arange(len(rest)), side='right')
    data = np.load(hulls['archive'])
    hp, hf, hs = [data[k] for k in ('points', 'faces', 'face_shape')]
    bones = np.load(folder/'bone-reference-surfaces.npz')
    bp, bf, bg = [bones[k] for k in ('points', 'faces', 'face_geometry')]
    rows = []
    for part in sorted({b['source_component'] for b in hulls['source']['parts']}):
        depth = np.zeros(len(rest))
        for shape in [s for s in hulls['shapes'] if s['source_component'] == part]:
            faces = hf[hs == shape['shape']]
            vertices = hp[np.unique(faces)]
            candidates = np.flatnonzero(~fixed & (rest >= vertices.min(0)).all(1) & (rest <= vertices.max(0)).all(1))
            tri = hp[faces]
            normal = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
            normal /= np.linalg.norm(normal, axis=1)[:, None]
            normal[np.einsum('ij,ij->i', normal, vertices.mean(0)-tri[:, 0]) > 0] *= -1
            phi = (np.einsum('ij,kj->ik', rest[candidates], normal)
                   -np.einsum('ij,ij->i', tri[:, 0], normal)[None, :]).max(1)
            depth[candidates] = np.maximum(depth[candidates], np.maximum(-phi, 0.))
        source_faces = bf[bg == part]
        source_triangles = bp[source_faces]
        overlap = np.flatnonzero(depth > 1e-6)
        outside = [int(i) for i in overlap if not inside_surface(rest[i], source_triangles)]
        worst = sorted(outside, key=lambda i:depth[i], reverse=True)[:20]
        rows.append(dict(source_component=part, free_inside_proxy=int(len(overlap)),
            free_inside_proxy_outside_original_bone=len(outside),
            maximum_false_penetration_cm=float(depth[outside].max(initial=0.)),
            outside_particle_ids=outside,
            worst=[dict(particle=i, geometry=int(group[i]), proxy_depth_cm=float(depth[i]),
                        original_bone_gap_cm=closest_triangle_binding(rest[i], bp, source_faces)[3]) for i in worst]))
    result = dict(native_source=info['derived_file'], collision_source=hulls['source'], rows=rows,
        scope='Reference-pose proxy overfill at free particles; does not determine anatomical origins or validate motion')
    (folder/('bone-collision-fit-'+(variant or 'coarse')+'.json')).write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', default='')
    parser.add_argument('--folder', type=Path, default=Path(__file__).resolve().parents[1]/'data/epic/MLDeformerSample/myo-rig-process/muscles')
    args = parser.parse_args()
    result = audit(args.folder, args.variant)
    print(json.dumps([{k:r[k] for k in ('source_component', 'free_inside_proxy',
        'free_inside_proxy_outside_original_bone', 'maximum_false_penetration_cm')} for r in result['rows']], indent=2))
