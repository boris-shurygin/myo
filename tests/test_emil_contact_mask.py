"""A thin reference tendon must not start with self-contact forces."""

import numpy as np

from scripts.emil_contact_mask import reference_contact_mask


def test_reference_contact_mask_excludes_opposite_sides_of_a_thin_region():
    points=np.array([[-1,-1,-.05],[1,-1,-.05],[1,1,-.05],[-1,1,-.05],
                     [-1,-1,.05],[1,-1,.05],[1,1,.05],[-1,1,.05]],dtype=float)
    # Native Flesh inward winding, matching TriangleMesh::PointClosestTriangleQuery.
    faces=np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                    [2,3,7],[2,7,6],[0,4,7],[0,7,3],[1,2,6],[1,6,5]])[:,::-1]
    original=points.copy()
    mask,report=reference_contact_mask(points,faces,np.zeros(8,dtype=bool),radius=.2,excluded_rings=1)
    assert not mask.any()
    assert report['reference_proximate_vertices']==8
    # Equal-distance corner ties can choose a side plane; at least one pair
    # demonstrates the native negative-Phi condition in an undeformed shape.
    assert report['nearest_inward_halfspace_vertices']>0
    np.testing.assert_array_equal(points,original)

    # The same topology with adequate reference separation is eligible.
    points[:,2]*=20.
    fixed=np.zeros(8,dtype=bool);fixed[0]=True
    mask,report=reference_contact_mask(points,faces,fixed,radius=.2,excluded_rings=1)
    np.testing.assert_array_equal(mask,~fixed)
    assert report['reference_proximate_vertices']==0
