"""Independent geometric checks of directed shaft/internal-angle conventions."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rlmuscle_bicep_stand import bone_angle


@pytest.mark.parametrize('flexion',[0.,45.,90.,120.,160.])
def test_internal_and_flexion_angles_survive_rigid_transform(flexion):
    t=np.linspace(.05,.3,11);angle=np.radians(flexion)
    h=np.column_stack((np.zeros_like(t),np.zeros_like(t),t))
    u=np.outer(t,[np.sin(angle),0,-np.cos(angle)])
    hand=np.array([[.4*np.sin(angle),0,-.4*np.cos(angle)]])
    points=np.concatenate((h,u,hand));pivot=np.zeros(3)
    # A non-axis-aligned rigid transform and large translation must change neither angle.
    axis=np.array([1.,2.,3.]);axis/=np.linalg.norm(axis);c,s=np.cos(.71),np.sin(.71)
    k=np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
    rotation=c*np.eye(3)+(1-c)*np.outer(axis,axis)+s*k;translation=np.array([4.,-7.,2.])
    p=points@rotation.T+translation;pivot=pivot@rotation.T+translation
    physics=SimpleNamespace(registration={'pivot':pivot,'humerus':np.arange(11),'ulna':np.arange(11,22),
        'hand':np.array([22])},bones=lambda:p,data=SimpleNamespace(qpos=np.array([angle])))
    measured=bone_angle(physics)
    assert measured['shaft_flexion_deg']==pytest.approx(flexion,abs=1e-5)
    assert measured['internal_angle_deg']==pytest.approx(180-flexion,abs=1e-5)
