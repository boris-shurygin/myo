"""CPU-only saved-state shape audit and formal material-scale comparison.

No FEM stepping, GPU initialization, alignment, smoothing or source edits.
The virtual-strain calculation is NOT a native force-residual measurement.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from analyze_rlmuscle_bicep_regions import boundary
from rlmuscle_stream import atomic_json

ROOT=Path(__file__).resolve().parents[1]


def run(args):
    args.output.mkdir(parents=True,exist_ok=False)
    paths=sorted(args.input.glob('*.npz'))
    states={p.stem:np.load(p) for p in paths}
    if len(states)<2:raise RuntimeError('Expected multiple saved states for comparison')
    first=next(iter(states.values()))
    rest=first['rest'].astype(float);cells=first['tets'];mask=first['tendonmask']
    for s in states.values():
        for key in ('rest','tets','tendonmask','hard_ids','targets','fibers','bones'):
            np.testing.assert_array_equal(s[key],first[key])
    rm=rest[cells];dm=np.transpose(rm[:,:3]-rm[:,3:4],(0,2,1))
    inv=np.linalg.inv(dm);volume=np.abs(np.linalg.det(dm))/6
    red=(mask[cells]==0).all(1)
    faces,owner=boundary(cells,rest)
    edges={}
    for i,face in enumerate(faces):
        for a,b in ((0,1),(1,2),(2,0)):
            edges.setdefault(tuple(sorted((int(face[a]),int(face[b])))),[]).append(i)
    adjacent=np.array([v for v in edges.values() if len(v)==2],dtype=int)
    red_pairs=adjacent[red[owner[adjacent]].all(1)]

    def measure(p):
        p=p.astype(float);q=p[cells]
        F=np.transpose(q[:,:3]-q[:,3:4],(0,2,1))@inv
        J=np.linalg.det(F)
        tr=p[faces];n=np.cross(tr[:,1]-tr[:,0],tr[:,2]-tr[:,0])
        length=np.linalg.norm(n,axis=1);valid=(length[red_pairs]>1e-18).all(1)
        n/=np.maximum(length[:,None],1e-30)
        pairs=red_pairs[valid]
        angles=np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',n[pairs[:,0]],n[pairs[:,1]]),-1,1)))
        singular=np.linalg.svd(F[red],compute_uv=False)
        return dict(red_tets=int(red.sum()),red_signed_volume_ratio=float(np.average(J[red],weights=volume[red])),
            red_inverted=int((J[red]<=0).sum()),red_J_percentiles=np.percentile(J[red],[0,5,50,95,100]).tolist(),
            red_min_singular_value_percentiles=np.percentile(singular.min(1),[0,5,50,95,100]).tolist(),
            red_surface_adjacent_pairs=len(pairs),red_surface_dihedral_deg_percentiles=np.percentile(angles,[0,50,90,95,100]).tolist(),
            red_surface_dihedral_above45=int((angles>45).sum()),red_surface_dihedral_above90=int((angles>90).sum()))

    rows={name:measure(s['positions']) for name,s in states.items()}
    seed=np.load(args.seed);rows['common_input_seed']=measure(seed['positions'])
    sys.path.insert(0,str(args.source/'src'))
    from muscle.fiber.millard import MillardCurves
    curve=MillardCurves().fl
    # One representative original rest cell, same volume-preserving virtual strain
    # for BOTH energies, fiber parallel to the contracting principal direction.
    v0=float(np.median(volume[red]));k_arap=1e6;k_millard=1.;sigma0=300000.;k_aniso=1e8
    virtual=[]
    for lam in (.99,.95,.9):
        lateral=lam**-.5
        arap=k_arap*((lam-1)-(lateral-1)*lam**-1.5)
        millard=k_millard*v0*sigma0*float(curve.eval(np.array([lam]))[0])
        aniso=.5*k_aniso*(lam-.4)**3
        virtual.append(dict(axial_stretch=lam,lateral_stretch=lateral,J=lam*lateral*lateral,
            arap_dE_dlambda=arap,millard_dE_dlambda=millard,aniso_dE_dlambda=aniso,
            abs_millard_over_arap=abs(millard/arap),abs_aniso_over_arap=abs(aniso/arap)))
    # Verify both analytic energy derivatives by independent central differences.
    for row in virtual:
        x=row['axial_stretch'];eps=1e-6
        def ea(l):return .5*k_arap*((l-1)**2+2*(l**-.5-1)**2)
        def em(l):return k_millard*v0*sigma0*float(curve.eval_integral(np.array([l]))[0])
        def en(l):return .125*k_aniso*(l-.4)**4
        for fn,key in ((ea,'arap_dE_dlambda'),(em,'millard_dE_dlambda'),(en,'aniso_dE_dlambda')):
            np.testing.assert_allclose((fn(x+eps)-fn(x-eps))/(2*eps),row[key],rtol=1e-6,atol=1e-8)
    # Continuous render colors are independent of positions and contain transitions.
    colors=np.load(args.input.parent/'surface-mask-colors.npz')
    np.testing.assert_array_equal(colors['point_mask'],mask)
    transition=(mask[cells].mean(1)>0)&(mask[cells].mean(1)<.89)
    assert len(np.unique(colors['tet_rgba'][transition],axis=0))>2
    atomic_json(args.output/'audit.json',dict(ok=True,solver_rerun=False,source_edited=False,
        states=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths],
        geometry=rows,dihedral_note='Same original adjacent red surface faces; curvature/folding proxy, not a contact test or anatomical acceptance threshold',
        material_scale=dict(representative_rest_cell_volume_m3=v0,k_arap=k_arap,k_millard=k_millard,
            sigma0_pa=sigma0,k_aniso=k_aniso,activation=1.,mask=0.,virtual_strains=virtual,
            note='Formal XPBD constraint energy derivatives along a uniform volume-preserving virtual strain, NOT measured nodal forces/Newtons/native residual or converged full-rig balance; no contacts/BC in this illustration',
            finite_difference_checks_passed=True),mask_colors_verified=True))
    print(json.dumps(dict(output=str(args.output),geometry=rows,virtual_strains=virtual),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True,help='Paired review native-input directory')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=Path,default=ROOT/'.cache/rlmuscle/bicep90-mask8050-02/a0.npz')
    p.add_argument('--source',type=Path,default=ROOT/'data/rlmuscle-experiment/source-4958a494a2b0')
    run(p.parse_args())
