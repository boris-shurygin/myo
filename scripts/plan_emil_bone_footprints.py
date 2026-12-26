"""Select unchanged tissue particles close to explicitly assigned source bones.

Bone assignments are authoring decisions. Proximity is reproducible evidence,
not an anatomical ground-truth label or a projection of tissue onto the bone.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.analyze_emil_inversions import NativeCollection
from scripts.emil_muscle_bindings import closest_triangle_binding


def distances(points, vertices, faces):
    triangles = vertices[faces]
    low, high = triangles.min(1), triangles.max(1)
    unique = vertices[np.unique(faces)]
    result = []
    for point in points:
        upper = np.linalg.norm(unique-point, axis=1).min()
        lower = np.maximum(np.maximum(low-point, point-high), 0.)
        candidates = faces[np.sum(lower*lower, axis=1) <= upper*upper+1e-10]
        result.append(closest_triangle_binding(point, vertices, candidates)[3])
    return np.array(result)


def plan(project, threshold=.4):
    folder = project/'myo-rig-process/muscles'
    info = json.loads((folder/'attachments.json').read_text(encoding='utf-8'))
    bone_info = json.loads((folder/'bone-reference-surfaces.json').read_text(encoding='utf-8'))
    for source in (info['derived_file'], bone_info['source_file']):
        if hashlib.sha256(Path(source['path']).read_bytes()).hexdigest() != source['sha256']:
            raise RuntimeError('A footprint source changed')
    native = NativeCollection(info['derived_file']['path'])
    rest = native.read('Vertices', 'Vertex', 1, 3).astype(float)
    cells = native.read('Tetrahedral', 'Tetrahedron', 33, 4, '<i4')
    counts = json.loads((folder/'volume.json').read_text(encoding='utf-8'))['native_audit']['geometries']
    group = np.searchsorted(np.cumsum([g['VertexCount'] for g in counts]), np.arange(len(rest)), side='right')
    bones = np.load(bone_info['archive'])
    bp, bf, bg = [bones[k] for k in ('points', 'faces', 'face_geometry')]
    # Source geometry21 humerus,22 ulna,23 radius,24 scapula. Their rig weights
    # are a rigid-group mapping, not individual anatomical bone names.
    assignments = ((24, 'Biceps', 24, 23), (25, 'Brachialis', 21, 22),
                   (27, 'TricepsLateral', 21, 22), (28, 'TricepsLong', 24, 22),
                   (29, 'TricepsMedial', 21, 22))
    hinge = np.array(info['rig']['mapping']['hinge_position_cm'])
    rows = []
    candidate_distances = {}
    for geometry, muscle, origin_part, insertion_part in assignments:
        own = np.flatnonzero(group == geometry)
        for cap, bone_part in (('Origin', origin_part), ('Insertion', insertion_part)):
            candidates = own if cap == 'Origin' else own[np.linalg.norm(rest[own]-hinge, axis=1) < 8.]
            gap = distances(rest[candidates], bp, bf[bg == bone_part])
            candidate_distances[(geometry, cap)] = dict(zip(candidates.tolist(), gap.tolist()))
            selected = candidates[gap <= threshold]
            if len(selected) < 3:
                raise RuntimeError(f'No supported bone footprint for {muscle}/{cap}: min={gap.min()}, points={len(selected)}')
            old = next(r for r in info['regions'] if r['muscle'] == muscle and r['cap'] == cap)
            old_gap = distances(rest[old['indices']], bp, bf[bg == bone_part])
            rows.append(dict(muscle=muscle, geometry=geometry, cap=cap,
                bone='ulna_r' if cap == 'Insertion' else ('clavicle_r' if origin_part == 24 else 'humerus_r'),
                bone_geometry=bone_part, indices=selected.tolist(),
                maximum_distance_cm=threshold, count=len(selected),
                distance_quantiles_cm=np.quantile(gap[gap <= threshold], [0, .5, 1]).tolist(),
                previous_count=len(old['indices']), previous_distance_quantiles_cm=np.quantile(old_gap, [0, .5, 1]).tolist(),
                centroid_cm=rest[selected].mean(0).tolist(),
                bounds_cm=[rest[selected].min(0).tolist(), rest[selected].max(0).tolist()]))
    for geometry, *_ in assignments:
        caps = [r for r in rows if r['geometry'] == geometry]
        overlap = np.intersect1d(*[r['indices'] for r in caps])
        for vertex in overlap:
            gaps = [candidate_distances[(geometry, r['cap'])][int(vertex)] for r in caps]
            caps[int(np.argmax(gaps))]['indices'].remove(int(vertex))
        # A close humerus/ulna pair can put both rigid groups into one cell.
        # Preserve the small distal insertion and make its proximal one-ring
        # compliant; proximity alone cannot prescribe a zero-width hinge.
        proximal = np.zeros(len(rest), dtype=bool)
        distal = proximal.copy()
        proximal[caps[0]['indices']] = True
        distal[caps[1]['indices']] = True
        mixed = cells[proximal[cells].any(1) & distal[cells].any(1)]
        release = np.unique(mixed[proximal[mixed]])
        caps[0]['indices'] = sorted(set(caps[0]['indices'])-set(release.tolist()))
        for row in caps:
            row['removed_competing_vertices'] = len(overlap)
            row['released_proximal_hinge_vertices'] = release.tolist() if row['cap'] == 'Origin' else []
            row['count'] = len(row['indices'])
            if row['count'] < 3:
                raise RuntimeError('Competing bones leave an unsupported footprint')
            gap = [candidate_distances[(geometry, row['cap'])][i] for i in row['indices']]
            row['distance_quantiles_cm'] = np.quantile(gap, [0, .5, 1]).tolist()
            row['centroid_cm'] = rest[row['indices']].mean(0).tolist()
            row['bounds_cm'] = [rest[row['indices']].min(0).tolist(), rest[row['indices']].max(0).tolist()]
    result = dict(source=info['derived_file'], bones=bone_info['source_file'], regions=rows,
        scope='Explicit muscle-to-bone assignments and distance-selected original particles; no vertex motion, snapping, anatomical registration or automatic anatomy claim')
    (folder/'bone-footprints-plan.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


def guided_plan(project):
    """Keep the source's soft hinge away from proximity-selected hard caps.

Artist skinning guides eligibility, not anatomical bone assignment. The small
explicit olecranon footprints remain attached despite blended artist skinning.
"""
    folder = project/'myo-rig-process/muscles'
    result = json.loads((folder/'bone-footprints-plan.json').read_text(encoding='utf-8'))
    audit = source_cap_audit(project)
    baseline = json.loads((folder/'bone-footprints.json').read_text(encoding='utf-8'))
    if audit['source'] != baseline['derived_file'] or baseline['bone_footprints'] != result:
        raise RuntimeError('The source-weight footprint audit belongs to another frozen selection')
    native = NativeCollection(result['source']['path'])
    rest = native.read('Vertices', 'Vertex', 1, 3).astype(float)
    bones = np.load(folder/'bone-reference-surfaces.npz')
    bp, bf, bg = [bones[k] for k in ('points', 'faces', 'face_geometry')]
    for row in result['regions']:
        source = next(r for r in audit['rows'] if r['muscle'] == row['muscle'] and r['cap'] == row['cap'])
        if source['indices'] != row['indices']:
            raise RuntimeError('Source-weight audit belongs to a different footprint selection')
        fraction = dict(zip(source['indices'], source['source_moving_fraction']))
        if row['cap'] == 'Origin':
            selected = [i for i in row['indices'] if fraction[i] <= .01]
            rule = 'Source static fraction >=0.99; free the artist-blended joint transition'
        elif row['muscle'] in ('Biceps', 'Brachialis'):
            selected = [i for i in row['indices'] if fraction[i] >= .99]
            rule = 'Source moving fraction >=0.99, together with the existing explicit radius/ulna proximity'
        else:
            selected = row['indices']
            rule = 'Explicit olecranon footprint retained; artist blending alone is not anatomical ground truth'
        row['source_weight_rule'] = rule
        row['released_source_transition_indices'] = sorted(set(row['indices'])-set(selected))
        row['indices'], row['count'] = selected, len(selected)
        if len(selected) < 3:
            raise RuntimeError('Source guidance removed an entire supported endpoint')
        row['centroid_cm'] = rest[selected].mean(0).tolist()
        row['bounds_cm'] = [rest[selected].min(0).tolist(), rest[selected].max(0).tolist()]
        gap = distances(rest[selected], bp, bf[bg == row['bone_geometry']])
        row['distance_quantiles_cm'] = np.quantile(gap, [0, .5, 1]).tolist()
    result['source_weight_audit'] = audit
    result['scope'] += '; original artist weight transition excludes rigid cap candidates near the hinge'
    (folder/'bone-footprints-guided-plan.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


def source_cap_audit(project):
    """Project original artist weights within each cap's own muscle surface."""
    folder = project/'myo-rig-process/muscles'
    baseline = json.loads((folder/'bone-footprints.json').read_text(encoding='utf-8'))
    source = json.loads((folder/'source-skin-weights.json').read_text(encoding='utf-8'))
    for record in (baseline['derived_file'], source['source_file']):
        if hashlib.sha256(Path(record['path']).read_bytes()).hexdigest() != record['sha256']:
            raise RuntimeError('A source-weight audit input changed')
    archive_path = Path(source['archive'])
    source_sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    transition = json.loads((folder/'source-transition-plan.json').read_text(encoding='utf-8'))
    if source_sha != transition['source_archive_sha256']:
        raise RuntimeError('Original source skinning archive changed')
    native = NativeCollection(baseline['derived_file']['path'])
    rest = native.read('Vertices', 'Vertex', 1, 3).astype(float)
    data = np.load(archive_path)
    sp, sf, vg, fg, offsets, indices, weights = [data[k] for k in
        ('points', 'faces', 'vertex_geometry', 'face_geometry', 'offsets', 'indices', 'weights')]
    moving = {'ulna_r'}
    while True:
        more = {b['name'] for b in source['reference'] if b['parent'] in moving}-moving
        if not more:
            break
        moving.update(more)
    moving_ids = [i for i, name in enumerate(source['bones']) if name in moving]
    fraction = np.array([weights[a:b][np.isin(indices[a:b], moving_ids)].sum()/weights[a:b].sum()
                         for a, b in zip(offsets[:-1], offsets[1:])])
    rows = []
    for region in baseline['regions']:
        own = np.flatnonzero(vg == region['geometry'])
        faces = sf[fg == region['geometry']]
        values = []
        for vertex in region['indices']:
            gap = np.linalg.norm(sp[own]-rest[vertex], axis=1)
            if gap.min() < 1e-4:
                value = fraction[own[gap.argmin()]]
            else:
                parent, bary, _, _ = closest_triangle_binding(rest[vertex], sp, faces)
                value = bary[:3]@fraction[parent[:3]]
            values.append(float(value))
        rows.append(dict(muscle=region['muscle'], cap=region['cap'], indices=region['indices'],
                         source_moving_fraction=values))
    result = dict(source=baseline['derived_file'], source_skin_mesh=source['source_file'],
                  source_archive_sha256=source_sha, rows=rows)
    (folder/'bone-footprints-source-weight-audit.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1]/'data/epic/MLDeformerSample')
    parser.add_argument('--guided', action='store_true')
    args = parser.parse_args()
    record = guided_plan(args.project.resolve()) if args.guided else plan(args.project.resolve())
    print(json.dumps([{k:r[k] for k in ('muscle', 'cap', 'count', 'distance_quantiles_cm', 'previous_distance_quantiles_cm')}
                      for r in record['regions']], indent=2))
