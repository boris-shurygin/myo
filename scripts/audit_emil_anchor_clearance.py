"""Read-only feasibility check of prescribed tissue pins against source bones.

Positive tet volumes do not prove that a hard attachment stays outside another
bone. This check uses the stand's existing named rigid groups and hinge; it
does not move the hinge, alter attachments, or run a tissue solver.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from scripts.analyze_emil_inversions import NativeCollection
from scripts.audit_emil_collision_fit import inside_surface
from scripts.audit_emil_native_bones import inverse_hinge
from scripts.plan_emil_bone_footprints import distances


def measure_pins(local, eligible, fraction, geometry, bone_points, bone_faces, bone_moves):
    triangles = bone_points[bone_faces]
    candidates = np.flatnonzero(eligible & (local >= triangles.min((0, 1))).all(1)
                               & (local <= triangles.max((0, 1))).all(1))
    inside = np.array([i for i in candidates if inside_surface(local[i], triangles)], dtype=int)
    depth = distances(local[inside], bone_points, bone_faces) if len(inside) else np.array([])
    other_frame = np.abs(fraction[inside]-float(bone_moves)) > .01
    return dict(inside_hard_particles=len(inside), deeper_than_001cm=int((depth > .01).sum()),
                maximum_depth_cm=float(depth.max(initial=0)),
                different_rigid_frame_deeper_than_001cm=int(((depth > .01) & other_frame).sum()),
                maximum_different_frame_depth_cm=float(depth[other_frame].max(initial=0)),
                worst=[dict(particle=int(inside[j]), geometry=int(geometry[inside[j]]), depth_cm=float(depth[j]),
                            moving_fraction=float(fraction[inside[j]]), different_rigid_frame=bool(other_frame[j]))
                       for j in np.argsort(depth)[::-1][:20]])


def audit(folder, output, groups=(24, 25, 27, 28, 29), angles=(15, 75, 120, 142.4, 160)):
    info = json.loads((folder/'wrist-cut-boundary.json').read_text(encoding='utf-8'))
    bone_info = json.loads((folder/'bone-reference-surfaces.json').read_text(encoding='utf-8'))
    for record in (info['derived_file'], bone_info['source_file']):
        if hashlib.sha256(Path(record['path']).read_bytes()).hexdigest() != record['sha256']:
            raise RuntimeError('A frozen anchor-clearance source changed')
    native = NativeCollection(info['derived_file']['path'])
    rest = native.read('Vertices', 'Vertex', 1, 3).astype(float)
    fixed = native.read('Vertices', 'KinematicWeight', 9).ravel() == 1.
    bi = native.read('Vertices', 'BoneIndices', 37, dtype='<i4', nested=True)
    bw = native.read('Vertices', 'BoneWeights', 38, nested=True)
    geometry = np.searchsorted(np.cumsum([g['VertexCount'] for g in info['native_audit']['geometries']]),
                               np.arange(len(rest)), side='right')
    eligible = fixed & np.isin(geometry, groups)
    reference, mapping = info['rig']['reference'], info['rig']['mapping']
    moving = {'ulna_r'}
    while True:
        more = {r['name'] for r in reference if r['parent'] in moving}-moving
        if not more:
            break
        moving.update(more)
    fraction = np.array([sum(w for b, w in zip(ids, weights) if reference[b]['name'] in moving)
                         for ids, weights in zip(bi, bw)])
    for i in np.flatnonzero(eligible):
        if not np.isclose(sum(bw[i]), 1., atol=1e-6):
            raise RuntimeError('A selected hard attachment has unnormalised bone weights')
    archive = folder/'bone-reference-surfaces.npz'
    data = np.load(archive)
    bp, bf, bg = (data[k] for k in ('points', 'faces', 'face_geometry'))
    parts = []
    for component, name, moves in ((21, 'humerus', False), (22, 'ulna', True), (23, 'radius', True)):
        faces = bf[bg == component]
        # Winding inside requires a closed target, including exact seam welds.
        _, welded = np.unique(bp, axis=0, return_inverse=True)
        triangles = welded[faces]
        edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        if (counts != 2).any():
            raise RuntimeError('Bone clearance target is not closed: '+name)
        parts.append((component, name, moves, faces))
    axis, centre = (np.asarray(mapping[k]) for k in ('hinge_axis_world', 'hinge_position_cm'))
    v = rest-centre
    result = dict(native_source=info['derived_file'], bone_source=bone_info['source_file'],
                  bone_archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                  selected_groups=list(groups), selected_hard_particles=int(eligible.sum()), states=[],
                  geometry_accepted=False, fem_run=False,
                  scope='Prescribed hard positions against closed original bone triangles. '
                        'Vertex-sampled depth is a lower bound, not an overlap volume. '
                        'No source edits, hinge calibration or anatomy acceptance.')
    for angle in [math.degrees(mapping['rest_flexion_rad']), *angles]:
        theta = math.radians(angle)-mapping['rest_flexion_rad']
        rotated = v*math.cos(theta)+np.cross(axis, v)*math.sin(theta)+np.outer(v@axis, axis)*(1-math.cos(theta))+centre
        points = rest+fraction[:, None]*(rotated-rest)
        rows = []
        for component, name, moves, faces in parts:
            local = inverse_hinge(points, mapping, angle) if moves else points
            rows.append(dict(bone=name, component=component,
                             **measure_pins(local, eligible, fraction, geometry, bp, faces, moves)))
        result['states'].append(dict(angle_deg=float(angle), parts=rows))
        output.write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(angle, [(r['bone'], r['different_rigid_frame_deeper_than_001cm'], r['maximum_different_frame_depth_cm'])
                      for r in rows], flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=Path(__file__).resolve().parents[1]/'data/epic/MLDeformerSample/myo-rig-process/muscles')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--groups', type=int, nargs='+', default=[24, 25, 27, 28, 29])
    parser.add_argument('--angles', type=float, nargs='+', default=[15, 75, 120, 142.4, 160])
    args = parser.parse_args()
    audit(args.folder, args.output, args.groups, args.angles)
