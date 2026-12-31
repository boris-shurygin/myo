"""Read-only incompatibility check: hard muscle boundary inside another muscle."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.analyze_emil_inversions import NativeCollection
from scripts.audit_emil_collision_fit import inside_surface
from scripts.emil_muscle_bindings import closest_triangle_binding


def audit(scene_path, output, original_path=None):
    scene = json.loads(scene_path.read_text(encoding='utf-8'))
    record = scene['active']['derived_file']
    if hashlib.sha256(Path(record['path']).read_bytes()).hexdigest() != record['sha256']:
        raise RuntimeError('Frozen attachment audit source changed')
    native = NativeCollection(record['path'])
    points = native.read('Vertices', 'Vertex', 1, 3).astype(float)
    faces = native.read('Faces', 'Indices', 2, 3, '<i4')
    fixed = native.read('Vertices', 'KinematicWeight', 9).ravel() == 1.
    counts = [g['VertexCount'] for g in scene['active']['native_audit']['geometries']]
    groups = np.searchsorted(np.cumsum(counts), np.arange(len(points)), side='right')
    boundary = np.zeros(len(points), dtype=bool)
    boundary[faces.ravel()] = True
    rows = []
    for group in range(len(counts)):
        selected = faces[groups[faces[:, 0]] == group]
        cloud = points[np.unique(selected)]
        candidates = np.flatnonzero(fixed & boundary & (groups != group) &
                                   (points >= cloud.min(0)).all(1) & (points <= cloud.max(0)).all(1))
        for i in candidates:
            if not inside_surface(points[i], points[selected]):
                continue
            ids, bary, _, distance = closest_triangle_binding(points[i], points, selected)
            if distance <= .001:
                continue
            active = bary[:3] > 1e-8
            rows.append(dict(particle=int(i), source_geometry=int(groups[i]), target_geometry=group,
                depth_cm=distance, target_triangle=ids[:3].tolist(), bary=bary[:3].tolist(),
                target_vertices_hard=fixed[ids[:3]].tolist(),
                fully_hard_local_contact=bool(fixed[ids[:3]][active].all())))
    rows.sort(key=lambda r:r['depth_cm'], reverse=True)
    original_comparison = None
    if original_path is not None:
        original_info=json.loads(original_path.read_text(encoding='utf-8'))
        original_record=original_info['source_file']
        archive=Path(original_info['archive'])
        digest=hashlib.sha256(archive.read_bytes()).hexdigest()
        transition=json.loads(original_path.with_name('source-transition-plan.json').read_text(encoding='utf-8'))
        if (hashlib.sha256(Path(original_record['path']).read_bytes()).hexdigest()!=original_record['sha256'] or
            digest!=transition['source_archive_sha256']):
            raise RuntimeError('Original surface archive provenance changed')
        with np.load(archive) as data:
            op,of,og=[data[k] for k in ('points','faces','face_geometry')]
        for row in rows:
            source_faces=of[og==row['source_geometry']]
            target_faces=of[og==row['target_geometry']]
            _,weld=np.unique(op,axis=0,return_inverse=True)
            welded=weld[target_faces]
            edges=np.sort(np.concatenate([welded[:,[0,1]],welded[:,[1,2]],welded[:,[2,0]]]),axis=1)
            _,edge_counts=np.unique(edges,axis=0,return_counts=True)
            if not (edge_counts==2).all():
                row['original_target_closed']=False
                continue
            point=points[row['particle']]
            ids,bary,_,distance=closest_triangle_binding(point,op,source_faces)
            source_point=bary[:3]@op[ids[:3]]
            def phi(p):
                d=closest_triangle_binding(p,op,target_faces)[3]
                return -d if inside_surface(p,op[target_faces]) else d
            row.update(original_target_closed=True,original_source_projection_cm=distance,
                original_foreign_phi_at_native_point_cm=phi(point),
                original_foreign_phi_at_source_surface_cm=phi(source_point))
        original_comparison=dict(source=original_record,archive_sha256=digest,
            projected_source_inside_original_target=sum(r.get('original_foreign_phi_at_source_surface_cm',0)<-.001 for r in rows),
            scope='Nearest own original surface point tested against original foreign triangles; no geometry edit. '
                  'Native boundary pins remain our authoring, even when original artist surfaces already overlap.')
    result = dict(native_source=record, scene=str(scene_path), queried_hard_boundary=int((fixed & boundary).sum()),
        embedded_hard_points=len(rows), fully_hard_local_contacts=sum(r['fully_hard_local_contact'] for r in rows),
        maximum_depth_cm=max((r['depth_cm'] for r in rows), default=0.), rows=rows,
        original_comparison=original_comparison,
        geometry_accepted=False, fem_run=False,
        scope='Reference positions, hard boundary points inside foreign closed native muscle volumes; '
              'nearest triangle and actual hard flags. Fully hard local contact has no free gradient node. '
              'Sampled lower bound, not a proof all surfaces are disjoint or anatomical attachment ground truth.')
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('queried_hard_boundary','embedded_hard_points',
                                         'fully_hard_local_contacts','maximum_depth_cm')}))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--original',type=Path,help='Optional original source-skin-weights.json for before-tetrahedralization comparison')
    args = parser.parse_args()
    audit(args.scene, args.output, args.original)
