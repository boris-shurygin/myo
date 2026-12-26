"""Local elastic-force diagnostic on real native snapshots, not a tissue solve."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.analyze_emil_inversions import NativeCollection


def star(rest,current,cells,vertex,young=100000.,poisson=.49,dt=.01):
    mu=young/(2*(1+poisson));lam=young*poisson/((1+poisson)*(1-2*poisson))
    lamhat=mu+lam;gamma=1+mu/lamhat
    residual=np.zeros(3);hessian=np.zeros((3,3));js=[]
    incident=np.flatnonzero((cells==vertex).any(1))
    for cell in incident:
        ids=cells[cell];local=int(np.flatnonzero(ids==vertex)[0])
        r=rest[ids];x=current[ids]
        dm=(r[1:]-r[0]).T;inverse=np.linalg.inv(dm)
        deformation=(x[1:]-x[0]).T@inverse;j=np.linalg.det(deformation)
        cof=np.stack((np.cross(deformation[:,1],deformation[:,2]),
                      np.cross(deformation[:,2],deformation[:,0]),
                      np.cross(deformation[:,0],deformation[:,1])),axis=1)
        gradient=inverse[local-1] if local else -inverse.sum(0)
        measure=abs(np.linalg.det(dm))/6
        stress=mu*deformation+lamhat*(j-gamma)*cof
        cofactor_gradient=cof@gradient
        residual+=measure*(stress@gradient)*dt*dt
        hessian+=measure*(mu*(gradient@gradient)*np.eye(3)
            +lamhat*np.outer(cofactor_gradient,cofactor_gradient))*dt*dt
        js.append(float(j))
    step=np.linalg.solve(hessian,-residual)
    return dict(vertex=vertex,incident_cells=incident.tolist(),minimum_J=min(js),
        residual=residual.tolist(),hessian_columns=hessian.T.tolist(),
        local_newton_step_cm=step.tolist(),local_newton_step_length_cm=float(np.linalg.norm(step)),
        young=young,poisson=poisson,dt=dt)


def audit(directory):
    report=json.loads((directory/'native-solve.json').read_text(encoding='utf-8'))
    if any(abs(a)>1e-6 for a in report['failed_boundary']['actual_curves']):
        raise RuntimeError('This constitutive diagnostic requires zero activation')
    native=NativeCollection(report['native_source']['path'])
    rest=native.read('Vertices','Vertex',1,3).astype(float)
    cells=native.read('Tetrahedral','Tetrahedron',33,4,'<i4')
    current=np.load(directory/'failed-particles.npy')
    # Validate the NumPy algebra against the installed native one-tet fixture.
    fixture_path=Path(__file__).resolve().parents[1]/'.cache/unreal/rig-process-native-fixture-03/native-checks.json'
    fixture=json.loads(fixture_path.read_text(encoding='utf-8'))
    expected=next(r for r in fixture['elastic_hessian'] if r['label']=='failed120')
    control=star(rest,current,cells[[42184]],14190)
    r_error=float(np.linalg.norm(np.array(control['residual'])-expected['native_residual']))
    h_error=float(np.max(np.abs(np.array(control['hessian_columns'])-expected['native_hessian_columns'])))
    if r_error>1e-4 or h_error>1e-3:
        raise RuntimeError('Local algebra differs from its pinned native fixture: '+str((r_error,h_error)))
    spring_source=native.read('PositionTargets','SourceIndex',37,dtype='<i4',nested=True)
    spring_target=native.read('PositionTargets','TargetIndex',37,dtype='<i4',nested=True)
    if any(14190 in a or 14190 in b for a,b in zip(spring_source,spring_target)):
        raise RuntimeError('Elastic-only star cannot represent a point with direct fascia links')
    rows=[star(rest,current,cells,14190,poisson=nu) for nu in (.49,.499)]
    result=dict(native_source=report['native_source'],snapshot=str(directory/'failed-particles.npy'),
        native_fixture=str(fixture_path),single_tet_residual_error=r_error,single_tet_hessian_error=h_error,
        rows=rows,scope='NumPy constitutive diagnostic checked against native residual/Hessian. '
            'Other nodes are held at their actual failed snapshot; this is neither global equilibrium '
            'nor an accepted correction, source edit, native solve or production cache.')
    (directory/'elastic-star-audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path)
    args=parser.parse_args();print(json.dumps(audit(args.directory),indent=2))
