"""Measure bone penetration on actual held native muscle boundaries."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from scripts.analyze_emil_inversions import NativeCollection
from scripts.audit_emil_collision_fit import inside_surface
from scripts.emil_muscle_bindings import closest_triangle_binding


def inverse_hinge(points, mapping, angle):
    axis = np.asarray(mapping['hinge_axis_world'])
    centre = np.asarray(mapping['hinge_position_cm'])
    theta = mapping['rest_flexion_rad']-math.radians(angle)
    v = points-centre
    return (v*math.cos(theta)+np.cross(axis, v)*math.sin(theta)
            +np.outer(v@axis, axis)*(1-math.cos(theta))+centre)


def audit(directory, folder, states=None):
    report = json.loads((directory/'native-solve.json').read_text(encoding='utf-8'))
    scene = report['scene']
    native_record = report['native_source']
    if hashlib.sha256(Path(native_record['path']).read_bytes()).hexdigest() != native_record['sha256']:
        raise RuntimeError('The native muscle input changed')
    bone_manifest = json.loads((folder/'bone-reference-surfaces.json').read_text(encoding='utf-8'))
    bone_source = bone_manifest['source_file']
    if hashlib.sha256(Path(bone_source['path']).read_bytes()).hexdigest() != bone_source['sha256']:
        raise RuntimeError('The source bone geometry changed')
    native = NativeCollection(native_record['path'])
    rest = native.read('Vertices', 'Vertex', 1, 3).astype(float)
    faces = native.read('Faces', 'Indices', 2, 3, '<i4')
    fixed = native.read('Vertices', 'KinematicWeight', 9).ravel() == 1.
    counts = [g['VertexCount'] for g in scene['active']['native_audit']['geometries']]
    geometry = np.searchsorted(np.cumsum(counts), np.arange(len(rest)), side='right')
    ids, first, inverse = np.unique(faces.ravel(), return_index=True, return_inverse=True)
    bones = np.load(folder/'bone-reference-surfaces.npz')
    bp, bf, bg = [bones[k] for k in ('points', 'faces', 'face_geometry')]
    rows = []
    selected = range(len(report['states'])) if states is None else states
    for index in selected:
        row = report['states'][index]
        boundary = np.load(directory/f'state-{index:03d}-boundary.npy')
        if boundary.shape != (len(faces)*3, 3) or not np.isfinite(boundary).all():
            raise RuntimeError('Invalid native boundary')
        points = rest.copy()
        points[ids] = boundary[first]
        if not np.allclose(points[faces.ravel()], boundary, rtol=0, atol=1e-6):
            raise RuntimeError('Native boundary corners disagree')
        eligible = np.zeros(len(points), dtype=bool)
        eligible[ids] = True
        eligible &= ~fixed
        parts = []
        for component, name, moving in ((21, 'humerus_r', False),
                                        (22, 'ulna_r', True), (23, 'radius_r', True)):
            local = inverse_hinge(points, scene['active']['rig']['mapping'], row['actual_angle_deg']) if moving else points
            source_faces = bf[bg == component]
            triangles = bp[source_faces]
            candidates = np.flatnonzero(eligible & (local >= triangles.min((0, 1))).all(1)
                                       & (local <= triangles.max((0, 1))).all(1))
            inside = [int(i) for i in candidates if inside_surface(local[i], triangles)]
            depths = [closest_triangle_binding(local[i], bp, source_faces)[3] for i in inside]
            order = np.argsort(depths)[::-1]
            parts.append(dict(bone=name, source_component=component,
                free_boundary_inside_original_bone=len(inside),
                maximum_depth_cm=max(depths, default=0.),
                deeper_than_001cm=int(np.count_nonzero(np.asarray(depths) > .01)),
                worst=[dict(particle=inside[j], geometry=int(geometry[inside[j]]),
                            depth_cm=depths[j]) for j in order[:20]]))
        rows.append(dict(state=index, angle_deg=row['actual_angle_deg'],
                         activations=row['actual_curves'], parts=parts))
    result = dict(native_source=native_record, bone_source=bone_manifest,
        bone_archive_sha256=hashlib.sha256((folder/'bone-reference-surfaces.npz').read_bytes()).hexdigest(), states=rows,
        geometry_accepted=False,
        scope='Actual free boundary particles against original bone triangles at the recorded hinge pose; '
              'hard attachment particles and unobserved interior particles excluded. '
              'Does not by itself establish anatomical or inter-muscle acceptance.')
    (directory/'native-bone-penetration.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--states', type=int, nargs='+')
    parser.add_argument('--folder', type=Path, default=Path(__file__).resolve().parents[1]/
                        'data/epic/MLDeformerSample/myo-rig-process/muscles')
    args = parser.parse_args()
    result = audit(args.directory, args.folder, args.states)
    print(json.dumps(result['states'], indent=2))
