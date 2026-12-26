import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rlmuscle_bicep_volume import volume_geometry


@pytest.mark.parametrize('reverse',[False,True])
def test_signed_volume_gradient_matches_finite_differences(reverse):
    points=np.array([[0.,0.,0.],[.02,0,0],[0,.03,0],[0,0,.04]])
    cells=np.array([[0,2,1,3] if reverse else [0,1,2,3]])
    masses=np.ones(4);stopped=np.zeros(4)
    v0,v,gradient,w=volume_geometry(points,points,cells,masses,stopped)
    assert np.sign(v0[0])==(1 if reverse else -1)
    for i in range(4):
        for axis in range(3):
            plus=points.copy();minus=points.copy()
            plus[i,axis]+=1e-7;minus[i,axis]-=1e-7
            numeric=(volume_geometry(points,plus,cells,masses,stopped)[1]-
                     volume_geometry(points,minus,cells,masses,stopped)[1])/2e-7
            local=int(np.flatnonzero(cells[0]==i)[0])
            np.testing.assert_allclose(gradient[0,local,axis],numeric[0],rtol=1e-8,atol=1e-12)
    np.testing.assert_allclose(gradient.sum(1),0,atol=1e-16)
    assert w[0]>0


def test_all_hard_volume_has_no_free_correction():
    points=np.array([[0.,0.,0.],[.02,0,0],[0,.03,0],[0,0,.04]])
    cells=np.array([[0,1,2,3]])
    assert volume_geometry(points,points,cells,np.ones(4),np.ones(4))[3][0]==0
    assert volume_geometry(points,points,cells,np.zeros(4),np.zeros(4))[3][0]==0


def test_bulk_calibration_matches_dimensionless_volume_projection():
    points=np.array([[0.,0.,0.],[.02,0,0],[0,.03,0],[0,0,.04]])
    cells=np.array([[0,1,2,3]])
    v0,v,g,w=volume_geometry(points,points*.9,cells,np.ones(4),np.zeros(4))
    np.testing.assert_allclose(v/v0,.9**3)
    bulk=1e6;dt=.004166
    native_alpha=1/(bulk/abs(v0[0]))/dt**2
    native_delta=-(v[0]-v0[0])/(w[0]+native_alpha)*g[0]
    normalized_g=g[0]/v0[0]
    normalized_alpha=1/(bulk*abs(v0[0]))/dt**2
    normalized_delta=-(v[0]/v0[0]-1)/((normalized_g**2).sum()+normalized_alpha)*normalized_g
    np.testing.assert_allclose(native_delta,normalized_delta,rtol=1e-12,atol=1e-15)
