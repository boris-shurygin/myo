"""Read-only summary of native RLMuscle trials and their first inverted cells."""

import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'data/rlmuscle-experiment/source-4958a494a2b0/src'))
from muscle.util.geo_io import GeoFile


def cage_rank_audit(rest):
    d=np.load(ROOT/'.cache/rlmuscle/right-arm-cage.npz')
    vm=np.full(len(rest.positions),-1)
    for i in range(4): vm[rest.tet_indices[:,i]]=rest.prim_attr('muscle_id')
    weights=np.column_stack((1-d['uvw'].sum(1),d['uvw']))
    blocks=[]
    for mid in np.unique(vm):
        ids=np.flatnonzero(vm==mid)
        corners=d['coarse_tet'][d['cage_idx'][ids]]
        base=int(d['blk_base'][corners[0,0]])
        size=int(d['blk_dim'][base]); offset=int(d['blk_matoff'][base])
        p=np.zeros((len(ids),size))
        np.add.at(p,(np.repeat(np.arange(len(ids)),4),(corners-base).ravel()),weights[ids].ravel())
        singular=np.linalg.svd(p,compute_uv=False)
        inverse=d['minv_flat'][offset:offset+size*size].reshape(size,size).astype(float)
        blocks.append(dict(muscle=rest.prim_attr_strings('muscle_id')[mid],columns=size,
            rank=int((singular>singular[0]*1e-12).sum()),unused_columns=int((abs(p).sum(0)<1e-12).sum()),
            rp_identity_max_error=float(abs(inverse@(p.T@p)-np.eye(size)).max())))
    report=dict(blocks=blocks,rank_deficient_blocks=sum(b['rank']<b['columns'] for b in blocks),
                total_unused_columns=sum(b['unused_columns'] for b in blocks),
                scope='CPU algebra audit of saved transfer matrices; not a new FEM run')
    (ROOT/'.cache/rlmuscle/cage-rank-audit-01.json').write_text(json.dumps(report,indent=2))
    print(f"Cage: rank-deficient blocks={report['rank_deficient_blocks']}; unused columns={report['total_unused_columns']}")


def main():
    rest=GeoFile(str(ROOT/'.cache/unreal/rlmuscle-arm-final-01/right-arm-rest.geo'))
    cage_rank_audit(rest)
    tets=rest.tet_indices
    cells=rest.positions[tets].astype(float)
    determinant=np.linalg.det(np.stack([cells[:,i]-cells[:,3] for i in range(3)],axis=-1))
    edges=sum(np.sum((cells[:,i]-cells[:,j])**2,axis=1) for i in range(4) for j in range(i))
    quality=12*(abs(determinant)/2)**(2/3)/edges
    pins=rest.point_attr('tendonmask').astype(np.float32)>.9
    mid,names=rest.prim_attr('muscle_id'),rest.prim_attr_strings('muscle_id')
    cases=[]
    for folder in ('quasi-01','inter-01','inter-pins-01','bone-01','bone-pins-01','both-pins-01',
                   'motion-free-01','motion-bone-pins-01','motion-held-pins-01','mg-01','mg-sync-01','mg-sync-rest-01'):
        path=ROOT/'.cache/rlmuscle'/folder
        if not (path/'result.json').exists():continue
        result=json.loads((path/'result.json').read_text())
        rows=[json.loads(line) for line in (path/'frames.jsonl').read_text().splitlines()]
        bad=[]
        if (path/'first-inverted.npz').exists():
            current=np.load(path/'first-inverted.npz')['positions'][tets].astype(float)
            j=np.linalg.det(np.stack([current[:,i]-current[:,3] for i in range(3)],axis=-1))/determinant
            bad=[dict(tet=int(i),muscle=names[mid[i]],j=float(j[i]),rest_quality=float(quality[i]),
                      hard_corners=int(pins[tets[i]].sum())) for i in np.flatnonzero(j<=0)]
        resources=[json.loads(line) for line in (path/'resources.jsonl').read_text().splitlines()]
        case=dict(case=folder,steps=len(rows),median_warm_ms=float(np.median([r['solve_ms'] for r in rows[1:]] or [rows[0]['solve_ms']])),
            first_inversion_step=next((r['step'] for r in rows if r['inverted']),None),
            max_hard_error_mm=max(r['hard_error_mm'] for r in rows),last=result['last'],bad_cells=bad,
            peak_job_gib=max(s['job']['peak_job_commit_bytes'] for s in resources)/1024**3,
            min_ram_gib=min(s['memory']['ram_available_bytes'] for s in resources)/1024**3,
            min_commit_gib=min(s['memory']['commit_headroom_bytes'] for s in resources)/1024**3)
        cases.append(case)
    output=ROOT/'.cache/rlmuscle/study-summary.json'
    output.write_text(json.dumps(dict(cases=cases,geometry_accepted=False,
        scope='Native particles, volume determinants and vertex containment; not a full surface intersection audit'),indent=2))
    for case in cases:
        print(f"{case['case']}: steps={case['steps']} first_bad={case['first_inversion_step']} warm={case['median_warm_ms']:.2f}ms hard={case['max_hard_error_mm']:.5f}mm")


if __name__=='__main__':main()
