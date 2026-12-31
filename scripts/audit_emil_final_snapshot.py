"""Inspect the last *unconverged* native held-pose snapshot, never accept it.

The normal quality report describes accepted held checkpoints. A diagnostic
stop can have none; do not mistake that empty surface audit for a clean mesh.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.analyze_emil_inversions import NativeCollection, hard_pin_prediction
from scripts.analyze_emil_surface_bindings import volumes
from scripts.analyze_emil_surface_intersections import transverse_crossings


def audit(directory, whole_surfaces=False):
    report = json.loads((directory/'native-solve.json').read_text(encoding='utf-8'))
    failure = report.get('failed_boundary')
    held_failure = bool(failure and failure.get('phase') == 'solve' and
                        (directory/'failed-particles.npy').exists())
    heartbeat_path=directory/'native-progress.json'
    heartbeat=json.loads(heartbeat_path.read_text(encoding='utf-8')) if heartbeat_path.exists() else {}
    early_reference=bool(not report.get('states') and report.get('state')==0 and
        report.get('phase')=='initialize' and heartbeat.get('state')==0 and heartbeat.get('phase')=='solve' and
        report.get('diagnostic_stop') and report.get('runtime_bone_collision_preflight',{}).get('passed'))
    if not report.get('finished') or report.get('ok') or not (report.get('phase') == 'solve' or held_failure or early_reference):
        raise RuntimeError('Expected a finalized unsuccessful held-pose diagnostic, not a live job or ramp')
    source = report['native_source']
    if report['scene']['active']['derived_file'] != source:
        raise RuntimeError('The recorded scene belongs to another native source')
    if hashlib.sha256(Path(source['path']).read_bytes()).hexdigest() != source['sha256']:
        raise RuntimeError('The frozen native source changed')
    native = NativeCollection(source['path'])
    rest = native.read('Vertices', 'Vertex', 1, 3)
    cells = native.read('Tetrahedral', 'Tetrahedron', 33, 4, '<i4')
    faces = native.read('Faces', 'Indices', 2, 3, '<i4')
    with np.load(directory/'native-particles.npz') as data:
        if any(not np.array_equal(a, data[k]) for a, k in ((rest, 'rest'), (cells, 'tet'), (faces, 'faces'))):
            raise RuntimeError('Final snapshot topology differs from the frozen source')
        points = data['positions'][-1].astype(float)
        sample = len(data['positions'])-1
        time = float(data['times'][-1])
    snapshot_kind = 'last_raw_held_snapshot'
    progress = report.get('progress')
    angle_source='recorded actual bone angle'
    if progress is None and early_reference:
        # Older small-batch runs could stop before the first1000GS telemetry
        # window. Use only their unmoved reference pose, then verify every hard
        # particle below. Actual activations are unavailable, never inferred.
        planned=report['scene']['states'][0]['angle_deg']
        rest_angle=np.degrees(report['scene']['active']['rig']['mapping']['rest_flexion_rad'])
        if abs(planned-rest_angle)>.015:raise RuntimeError('Early diagnostic is not the reference pose')
        progress=dict(angle_deg=planned,actual_curves=None)
        angle_source='planned reference confirmed against all actual hard particles'
    if failure and (directory/'failed-particles.npy').exists():
        # A native gate can fire before the next USD sample is published.
        # Prefer its exact failing particles to an older still-positive raw.
        points = np.load(directory/'failed-particles.npy').astype(float)
        sample = time = None
        snapshot_kind = 'exact_native_failure'
        progress = dict(angle_deg=failure['angle_deg'], actual_curves=failure['actual_curves'])
    if points.shape != rest.shape or not np.isfinite(points).all():
        raise RuntimeError('Invalid native final particles')
    rig = report['scene']['active']['rig']
    fixed = native.read('Vertices', 'KinematicWeight', 9).ravel() == 1.
    bones = native.read('Vertices', 'BoneIndices', 37, dtype='<i4', nested=True)
    weights = native.read('Vertices', 'BoneWeights', 38, nested=True)
    expected = hard_pin_prediction(rest, rig['reference'], rig['mapping'], progress['angle_deg'], bones, weights, fixed)
    anchor_error = float(np.linalg.norm(points[fixed]-expected[fixed], axis=1).max(initial=0))
    if early_reference and anchor_error>.0005:
        raise RuntimeError('Early reference label does not match all native hard particles')
    counts = [g['VertexCount'] for g in report['scene']['active']['native_audit']['geometries']]
    group = np.searchsorted(np.cumsum(counts), np.arange(len(points)), side='right')
    centre = np.asarray(rig['mapping']['hinge_position_cm'])
    own = []
    for geometry in range(len(counts)):
        stats, _ = transverse_crossings(points, faces[(group[faces] == geometry).all(1)], None if whole_surfaces else centre)
        own.append(dict(geometry=geometry, **stats))
    stats, pairs = transverse_crossings(points, faces, centre)
    between = 0
    grouped = []
    if len(pairs):
        geometry_pairs = np.sort(group[faces[pairs, 0]], axis=1)
        different = geometry_pairs[:, 0] != geometry_pairs[:, 1]
        between = int(different.sum())
        ids, counts = np.unique(geometry_pairs[different], axis=0, return_counts=True)
        grouped = [dict(geometries=ids[i].tolist(), crossing_triangle_pairs=int(counts[i]))
                   for i in np.argsort(counts)[::-1]]
    j = volumes(points, cells)/volumes(rest.astype(float), cells)
    result = dict(native_source=source, sample=sample, raw_time=time, angle_deg=progress['angle_deg'],
                  snapshot_kind=snapshot_kind,
                  angle_source=angle_source,
                  activations=progress['actual_curves'], diagnostic_unconverged=True,
                  minimum_J=float(j.min()), inverted=int((j <= 0).sum()), hard_anchor_error_cm=anchor_error,
                  hard_particles=int(fixed.sum()),
                  within_muscle_pairs=sum(r['strict_transverse_pairs'] for r in own), own_surfaces=own,
                  own_surface_scope='all complete muscle boundaries' if whole_surfaces else 'elbow ROI8cm',
                  inter_muscle_pairs=between, inter_muscle_by_geometry=grouped,
                  roi_triangles=stats['roi_triangles'], geometry_accepted=False, ml_training_allowed=False,
                  scope='Exact native failure when available, otherwise last raw held sample; neither is equilibrium. Strict transverse elbow '
                        'triangle pairs are not penetration depth or volume. No FEM rerun or source edit.')
    target='native-final-diagnostic-whole.json' if whole_surfaces else 'native-final-diagnostic.json'
    (directory/target).write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--whole-surfaces', action='store_true',help='Audit complete own-muscle boundaries; inter-muscle counts remain the elbow ROI')
    args = parser.parse_args()
    result = audit(args.directory, args.whole_surfaces)
    print(json.dumps({k: result[k] for k in ('sample', 'angle_deg', 'minimum_J', 'inverted',
                                            'hard_anchor_error_cm', 'within_muscle_pairs', 'inter_muscle_pairs')}, indent=2))
