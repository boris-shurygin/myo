"""Inspect LFS author rig masks, with exact component/coordinate provenance checks."""
import hashlib
import json
import argparse
from pathlib import Path
import sys

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'data/rlmuscle-experiment/source-4958a494a2b0'
sys.path.insert(0, str(SOURCE/'src'))
from muscle.util.geo_io import GeoFile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    usd = ROOT/'data/rlmuscle-experiment/author-usd/Human.usd'
    assert hashlib.sha256(usd.read_bytes()).hexdigest() == '9febb48dc3fbf5f2bbd39d36cae66994dbcca20eab9d69df97b2ab213b65193e'
    geo = GeoFile(str(ROOT/'.cache/unreal/rlmuscle-arm-final-01/right-arm-rest.geo'))
    stage = Usd.Stage.Open(str(usd))
    names, ids = geo.prim_attr_strings('muscle_id'), geo.prim_attr('muscle_id')
    fields = ('materialW', 'muscleendmask', 'muscletobonemask', 'muscletomuscleglue', 'tendonmask', 'tensionendmask')
    arrays = {f: np.zeros((len(geo.positions), 3) if f == 'materialW' else len(geo.positions)) for f in fields}
    rows = []
    for prim in stage.Traverse():
        if prim.GetTypeName() != 'TetMesh':
            continue
        name = prim.GetName().removesuffix('_Tet')
        if name not in names or not np.any(ids == names.index(name)):
            continue
        positions = np.array(prim.GetAttribute('points').Get())
        transform = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        positions = np.column_stack((positions, np.ones(len(positions)))) @ transform
        positions = positions[:, :3]/positions[:, 3:]
        selected = np.unique(geo.tet_indices[ids == names.index(name)])
        distance, indices = cKDTree(positions).query(geo.positions[selected])
        row = dict(name=name, usd_vertices=len(positions), geo_vertices=len(selected),
                   max_nearest_m=float(distance.max()), unique_matches=len(np.unique(indices)), fields={})
        exact = len(positions) == len(selected) == len(np.unique(indices)) and distance.max() < 1e-6
        if exact:
            usd_to_geo=np.empty(len(indices),np.int32)
            usd_to_geo[indices]=selected
            native_tets=usd_to_geo[np.array(prim.GetAttribute('tetVertexIndices').Get())]
            original_tets=geo.tet_indices[ids==names.index(name)]
            def canonical(cells):
                cells=np.sort(cells,axis=1)
                return cells[np.lexsort(cells.T[::-1])]
            row['tet_connectivity_equal']=bool(np.array_equal(canonical(native_tets),canonical(original_tets)))
            exact=exact and row['tet_connectivity_equal']
        for field in fields:
            pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar(field)
            if not pv:
                continue
            data = np.array(pv.ComputeFlattened())
            row['fields'][field] = dict(count=len(data), min=float(data.min()), max=float(data.max()),
                                       above_075=int((data > .75).sum()))
            if exact:
                arrays[field][selected] = data[indices]
                if geo.has_point_attr(field):
                    row['fields'][field]['geo_max_difference'] = float(np.max(np.abs(data[indices]-geo.point_attr(field)[selected])))
        row['exact_bijection'] = bool(exact)
        rows.append(row)
    accepted = len(rows) == len(np.unique(ids)) and all(r['exact_bijection'] for r in rows)
    mask_checks=[]
    if accepted:
        rest=geo.positions[geo.tet_indices].astype(float)
        det0=np.linalg.det(np.transpose(rest[:,:3]-rest[:,3:4],(0,2,1)))
        for frame in (1,8,20,40):
            if frame==1: target=geo.positions
            else: target=np.load(ROOT/f'.cache/rlmuscle/follow-target-audit-02/target-{frame:03d}.npz')['positions']
            cells=target[geo.tet_indices].astype(float)
            j=np.linalg.det(np.transpose(cells[:,:3]-cells[:,3:4],(0,2,1)))/det0
            for field in ('muscleendmask','muscletobonemask','tendonmask'):
                mask=arrays[field]>.75
                bad=np.flatnonzero((j<=0)&mask[geo.tet_indices].all(1))
                mask_checks.append(dict(frame=frame,field=field,threshold=.75,pins=int(mask.sum()),
                    fully_hard_inverted=int(len(bad)), cells=[dict(tet=int(i),muscle=names[ids[i]],j=float(j[i])) for i in bad]))
    report = dict(usd_sha256=hashlib.sha256(usd.read_bytes()).hexdigest(),
                  source_commit='4958a494a2b04337a5fcc89bb2602091169cc227', components=rows, exact_mapping=accepted,
                  mask_target_compatibility=mask_checks,
                  geometry_changed=False, scope='Source field availability audit; not anatomical or FEM acceptance')
    output = args.output.resolve()
    if (output/'result.json').exists():raise RuntimeError('Preserve previous audit; choose a new output')
    output.mkdir(exist_ok=True,parents=True)
    (output/'result.json').write_text(json.dumps(report, indent=2))
    if accepted:
        np.savez(output/'fields.npz', **arrays)
    print(json.dumps(dict(exact_mapping=accepted, components=len(rows),
                         max_nearest_m=max(r['max_nearest_m'] for r in rows))))


if __name__ == '__main__':
    main()
