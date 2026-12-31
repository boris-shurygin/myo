"""Check native cloth-contact deltas against closed muscle solids, without FEM."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.analyze_emil_inversions import NativeCollection
from scripts.analyze_emil_surface_bindings import volumes
from scripts.audit_emil_collision_fit import inside_surface
from scripts.emil_muscle_bindings import closest_triangle_binding


def signed_distance(point, points, faces):
    distance = closest_triangle_binding(point, points, faces)[3]
    return -distance if inside_surface(point, points[faces]) else distance


def audit(folder, volume=False):
    probe = json.loads((folder/('contact-directions-volume.json' if volume else 'contact-directions.json')).read_text(encoding='utf-8'))
    source = probe['source']
    if hashlib.sha256(Path(source['path']).read_bytes()).hexdigest() != source['sha256']:
        raise RuntimeError('The direction probe native source changed')
    native = NativeCollection(source['path'])
    rest = native.read('Vertices', 'Vertex', 1, 3).astype(float)
    faces = native.read('Faces', 'Indices', 2, 3, '<i4')
    cells = native.read('Tetrahedral', 'Tetrahedron', 33, 4, '<i4')
    archive_path = Path(probe['snapshot'])
    report = json.loads((archive_path.parent/'native-solve.json').read_text(encoding='utf-8'))
    if report['native_source'] != source:
        raise RuntimeError('The snapshot belongs to another native source')
    with np.load(archive_path) as data:
        if not np.array_equal(data['rest'], rest) or not np.array_equal(data['faces'], faces) or not np.array_equal(data['tet'], cells):
            raise RuntimeError('Direction-probe snapshot topology changed')
        points = data['positions'][-1].astype(float)
        raw_sample = len(data['positions'])-1
    reference = volumes(rest, cells)
    minimum_j = float((volumes(points, cells)/reference).min())
    if minimum_j <= 0:
        raise RuntimeError('Direction audit must start before any inversion')
    surface_path=archive_path.parent/'native-final-diagnostic-whole.json'
    if not surface_path.exists():
        raise RuntimeError('First audit all complete muscle boundaries with audit_emil_final_snapshot --whole-surfaces')
    surface_audit = json.loads(surface_path.read_text(encoding='utf-8'))
    if (surface_audit['native_source'] != source or surface_audit['within_muscle_pairs'] != 0 or
            surface_audit['sample'] != raw_sample or surface_audit.get('own_surface_scope')!='all complete muscle boundaries'):
        raise RuntimeError('Expected the verified non-self-intersecting source snapshot')
    group = np.searchsorted(np.cumsum([g['VertexCount'] for g in report['scene']['active']['native_audit']['geometries']]), np.arange(len(points)), side='right')
    geometry_faces = {int(g): faces[(group[faces] == g).all(1)] for g in np.unique(group)}
    rows = []
    deltas = probe['native_probe'].get('direction_pairs', probe['native_probe']['inward_pairs'])
    if 'active_inter_pairs' in probe['native_probe'] and len(deltas)!=probe['native_probe']['active_inter_pairs']:
        raise RuntimeError('Direction export was truncated; cannot claim all active inter pairs checked')
    for row in deltas:
        ids = np.asarray(row['particles'])
        inv_mass, bary, delta = (np.asarray(row[k]) for k in ('inverse_mass', 'bary', 'native_delta'))
        if group[ids[0]] == group[ids[1]]:
            raise RuntimeError('Expected an inter-muscle constraint')
        selected = geometry_faces[int(group[ids[1]])]
        movement = np.r_[inv_mass[0], -inv_mass[1:]*bary][:, None]*delta
        maximum = float(np.linalg.norm(movement, axis=1).max())
        if maximum < 1e-12:
            continue
        scale = min(1., 1e-4/maximum)
        trial = points.copy()
        trial[ids] += scale*movement
        affected = np.flatnonzero(np.isin(cells, ids).any(1))
        local_j = float((volumes(trial, cells[affected])/reference[affected]).min())
        before = signed_distance(points[ids[0]], points, selected)
        after = signed_distance(trial[ids[0]], trial, selected)
        rows.append(dict(particles=ids.tolist(), source_geometry=int(group[ids[0]]), target_geometry=int(group[ids[1]]),
                         before_signed_distance_cm=before, after_signed_distance_cm=after,
                         signed_distance_change_cm=after-before, local_trial_minimum_J=local_j,
                         maximum_trial_displacement_cm=maximum*scale,
                         outside_and_attracted=bool(before > 1e-5 and after-before < -1e-7 and local_j > 0),
                         inside_driven_deeper=bool(before < -1e-5 and after-before < -1e-7 and local_j > 0)))
    result = dict(source=source, snapshot=str(archive_path), snapshot_sha256=hashlib.sha256(archive_path.read_bytes()).hexdigest(),
                  input_minimum_J=minimum_j, input_within_muscle_crossings=surface_audit['within_muscle_pairs'],
                  input_own_surface_scope=surface_audit['own_surface_scope'],
                  native_active_inward_inter_pairs=probe['native_probe']['active_inward_inter_pairs'],
                  checked_active_inter_pairs=len(deltas),inter_contact_law=probe['native_probe']['before'].get('inter_contact_law','two_sided_cloth'),
                  outside_attracted=sum(r['outside_and_attracted'] for r in rows),
                  inside_driven_deeper=sum(r['inside_driven_deeper'] for r in rows), rows=rows,
                  minimum_trial_J=min((r['local_trial_minimum_J'] for r in rows), default=None),
                  direction_accepted=bool(rows) and all(r['local_trial_minimum_J']>0 and
                      not r['outside_and_attracted'] and not r['inside_driven_deeper'] for r in rows),
                  geometry_accepted=False, fem_run=False,
                  scope='Finite geometric direction check of actual native contact deltas. Microstep <=0.0001cm, '
                        'with all four nodes and masses, on a positive-volume real snapshot. No solver run, source '
                        'edit, anatomical claim or ML acceptance. Cloth two-sided contact is not automatically a solid-body law.')
    (folder/('volume-solid-direction-audit.json' if volume else 'closed-solid-direction-audit.json')).write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('input_minimum_J','input_within_muscle_crossings',
                                          'native_active_inward_inter_pairs','checked_active_inter_pairs','outside_attracted',
                                          'inside_driven_deeper','minimum_trial_J','direction_accepted')}, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--volume', action='store_true')
    args = parser.parse_args()
    result = audit(args.folder, args.volume)
    if not result['direction_accepted']:
        raise SystemExit(2)
