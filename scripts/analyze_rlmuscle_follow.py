"""Compare native follow controls at the same pose; guide error is not anatomy error."""

import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'data/rlmuscle-experiment/source-4958a494a2b0/src'))
from muscle.util.geo_io import GeoFile


def main():
    folder=ROOT/'.cache/rlmuscle'
    rig=ROOT/'.cache/unreal/rlmuscle-arm-final-01'
    rest=GeoFile(str(rig/'right-arm-rest.geo'))
    bones=GeoFile(str(ROOT/'data/rlmuscle-experiment/source-4958a494a2b0/data/humanV2/model/bone/bone_1.geo'))
    tets=rest.tet_indices
    bind=np.load(folder/'follow-target-audit-02/bindings.npz')
    bone_ids=bones.prim_attr('muscle_id')[bind['anchor_face']]
    common_belly=~bind['pin_active'].astype(bool)
    ref=rest.positions[tets].astype(float)
    det0=np.linalg.det(np.stack([ref[:,i]-ref[:,3] for i in range(3)],axis=-1))
    targets=[]
    for frame in (8,40):
        p=np.load(folder/f'follow-target-audit-02/target-{frame:03d}.npz')['positions'][tets].astype(float)
        jacobian=np.linalg.det(np.stack([p[:,i]-p[:,3] for i in range(3)],axis=-1))/det0
        bad=np.flatnonzero(jacobian<=0)
        targets.append(dict(frame=frame,fully_bound_target_inverted=len(bad),
            mixed_bone_cells=sum(len(np.unique(bone_ids[tets[i]]))>1 for i in bad)))
    cases=[]
    target=np.load(folder/'follow-target-audit-02/target-008.npz')['positions']
    for name in ('follow-free-01','follow-soft-01','follow-baseline-boundary-01'):
        p=np.load(folder/name/'state-008.npz')['positions']
        error=np.linalg.norm(p[common_belly]-target[common_belly],axis=1)*1000
        row=next(json.loads(line) for line in (folder/name/'frames.jsonl').read_text().splitlines()
                 if json.loads(line)['bone_frame']==8)
        cfg=json.loads((folder/name/'effective-config.json').read_text())
        k=next(c['stiffness'] for c in cfg['constraints'] if c.get('name')=='belly_attach')
        result=json.loads((folder/name/'result.json').read_text())
        cases.append(dict(case=name,source_frame=8,common_belly_vertices=int(common_belly.sum()),
            belly_attach_stiffness=k,p50_mm=float(np.median(error)),p95_mm=float(np.quantile(error,.95)),
            max_mm=float(error.max()),frame8_inverted=row['inverted'],first_inversion_frame=result['last']['bone_frame'],
            no_hard_pins=cfg.get('myo_baseline_pinmask_without_authored_hard_pins',False)))
    report=dict(cases=cases,target_fields=targets,
        scope='Native FEM at common frame8, activation0, QS, no MG/contact; guide error is not anatomical error',
        accepted_teacher=False)
    (folder/'follow-comparison-01.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
