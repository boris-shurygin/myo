"""Audit actual native muscle checkpoints; no FEM, rig edits or training."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.analyze_emil_inversions import NativeCollection,hard_pin_prediction
from scripts.analyze_emil_surface_bindings import volumes
from scripts.analyze_emil_surface_intersections import transverse_crossings


def analyze(directory, *, intersections=True, inter_muscle=False):
    report=json.loads((directory/'native-solve.json').read_text(encoding='utf-8'))
    source=report['native_source']
    native=NativeCollection(source['path'])
    import hashlib
    if hashlib.sha256(Path(source['path']).read_bytes()).hexdigest()!=source['sha256']:
        raise RuntimeError('The native rest checkpoint differs from this recording')
    # The scene manifest is recorded beside the immutable source inputs.
    project=Path(source['path']).parents[3]
    scene=report.get('scene') or json.loads((project/'myo-rig-process/muscles/scene.json').read_text(encoding='utf-8'))
    if scene['active']['derived_file']!=source:raise RuntimeError('The scene belongs to another native collection')
    rig=scene['active']['rig']
    rest=native.read('Vertices','Vertex',1,3)
    cells=native.read('Tetrahedral','Tetrahedron',33,4,'<i4')
    faces=native.read('Faces','Indices',2,3,'<i4')
    fixed=native.read('Vertices','KinematicWeight',9).ravel()==1.
    bones=native.read('Vertices','BoneIndices',37,dtype='<i4',nested=True)
    weights=native.read('Vertices','BoneWeights',38,nested=True)
    ids,first,inverse=np.unique(faces.ravel(),return_index=True,return_inverse=True)
    counts=[g['VertexCount'] for g in scene['active']['native_audit']['geometries']]
    geo=np.searchsorted(np.cumsum(counts),np.arange(len(rest)),side='right')
    own_faces=[faces[(geo[faces]==g).all(1)] for g in range(len(counts))]
    active_geometries=native.read('MuscleActivation','GeometryGroupIndex',5,dtype='<i4').ravel().tolist()
    centre=np.asarray(rig['mapping']['hinge_position_cm'])
    rows=[];states=[]
    for index,row in enumerate(report['states']):
        boundary=np.load(directory/f'state-{index:03d}-boundary.npy')
        if boundary.shape!=(len(faces)*3,3):raise RuntimeError('Native boundary topology changed')
        unique=boundary[first]
        if not np.allclose(unique[inverse],boundary,rtol=0,atol=1e-6):
            raise RuntimeError('Native face corners disagree on a shared particle')
        predicted=hard_pin_prediction(rest,rig['reference'],rig['mapping'],row['actual_angle_deg'],bones,weights,fixed)
        error=float(np.linalg.norm(unique[fixed[ids]]-predicted[ids][fixed[ids]],axis=1).max())
        points=rest.copy();points[ids]=unique;states.append(unique)
        groups=[]
        if intersections:
            for group,triangles in enumerate(own_faces):
                result,_=transverse_crossings(points,triangles,centre)
                if result['roi_triangles']:groups.append({'geometry':group,**result})
        rows.append({'state':index,'angle_deg':row['angle_deg'],'activations':row['activations'],
            'actual_fixed_particle_max_error_cm':error,'fixed_boundary_particles':int(fixed[ids].sum()),
            'within_muscle_transverse_pairs':sum(g['strict_transverse_pairs'] for g in groups),
            'surface_checks':groups})
    inter_muscle_rows=[]
    if inter_muscle:
        for index, boundary in [(-1, None)]+list(enumerate(states)):
            points=rest.copy()
            if boundary is not None:points[ids]=boundary
            stats,pairs=transverse_crossings(points,faces,centre)
            if len(pairs):
                muscle_pairs=np.sort(geo[faces[pairs,0]],axis=1)
                different=muscle_pairs[:,0]!=muscle_pairs[:,1]
                pair_ids, pair_counts=np.unique(muscle_pairs[different],axis=0,return_counts=True)
                order=np.argsort(pair_counts)[::-1]
                between=int(different.sum())
            else:pair_ids=[];pair_counts=[];order=[];between=0
            inter_muscle_rows.append({'state':index,'reference_rest':index==-1,
                'strict_inter_muscle_pairs':between,'roi_triangles':stats['roi_triangles'],
                'by_geometry_pair':[{'geometries':pair_ids[j].tolist(),'crossing_triangle_pairs':int(pair_counts[j])}
                                    for j in order],
                'scope':'Elbow ROI strict transverse triangle pairs; counts are not penetration depth or volume.'})
    raw_audit=None
    archive_path=directory/'native-particles.npz'
    if archive_path.exists():
        with np.load(archive_path) as archive:
            if not np.array_equal(rest,archive['rest']) or not np.array_equal(cells,archive['tet']):
                raise RuntimeError('Raw native particle export does not match the frozen topology')
            positions,times=archive['positions'],archive['times']
        reference=volumes(rest.astype(float),cells)
        minimum=np.inf;inverted=0
        for frame in positions:
            j=volumes(frame.astype(float),cells)/reference
            minimum=min(minimum,float(j.min()));inverted=max(inverted,int((j<=0).sum()))
        for row,points in zip(rows,states):
            differences=np.linalg.norm(positions[:,ids]-points,axis=2).max(1)
            index=int(np.argmin(differences))
            row.update(raw_sample=index,raw_time=float(times[index]),boundary_to_raw_max_error_cm=float(differences[index]))
            if differences[index]>.0005:raise RuntimeError('Converged boundary has no matching raw native sample')
        raw_audit={'samples':len(positions),'minimum_J':minimum,'maximum_inverted':inverted}
    responses=[]
    for after in range(len(rows)):
        for before in range(after):
            if abs(rows[before]['angle_deg']-rows[after]['angle_deg'])>1e-8:continue
            delta=np.linalg.norm(states[after]-states[before],axis=1)
            responses.append({'before':before,'after':after,'same_activation':rows[before]['activations']==rows[after]['activations'],
                'muscles':[{'geometry':g,'free_surface_max_delta_cm':float(delta[(geo[ids]==g)&~fixed[ids]].max(initial=0)),
                    'free_surface_rms_delta_cm':float(np.sqrt(np.mean(delta[(geo[ids]==g)&~fixed[ids]]**2)))
                        if ((geo[ids]==g)&~fixed[ids]).any() else 0.} for g in active_geometries]})
    result={'finished':report['finished'],'native_solve_ok':report['ok'],'states':rows,'raw_audit':raw_audit,
        'fixed_pose_response_comparisons':responses,'inter_muscle_surface_checks':inter_muscle_rows,
        'geometry_accepted':False,'ml_training_allowed':False,
        'scope':'Actual native hard anchors; raw J across all samples; local strict within-muscle surface crossings. Coplanar contacts and anatomical validity require separate review.'}
    (directory/'native-quality-audit.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--skip-intersections',action='store_true')
    parser.add_argument('--inter-muscle',action='store_true',help='Also compare inter-muscle elbow crossings with the unchanged source rest mesh')
    args=parser.parse_args()
    result=analyze(args.directory,intersections=not args.skip_intersections,inter_muscle=args.inter_muscle)
    print(json.dumps({'finished':result['finished'],'states':len(result['states']),'raw_audit':result['raw_audit'],
        'maximum_anchor_error_cm':max((s['actual_fixed_particle_max_error_cm'] for s in result['states']),default=None),
        'maximum_within_muscle_crossings':max((s['within_muscle_transverse_pairs'] for s in result['states']),default=None),
        'inter_muscle_crossings':[{'state':s['state'],'pairs':s['strict_inter_muscle_pairs']}
                                 for s in result['inter_muscle_surface_checks']]},indent=2))


if __name__=='__main__':main()
