import numpy as np

from scripts.emil_attachment_plan import attachment_frontier, source_guided_frontier, same_bone_weights
from scripts.analyze_emil_inversions import hard_pin_prediction
from scripts.analyze_emil_surface_bindings import volumes
from scripts.audit_emil_anchor_clearance import measure_pins
from scripts.audit_emil_fascia_clearance import bone_chord


def test_joint_frontier_releases_cross_bone_corners_and_preserves_uniform_pins():
    cells = np.array([[0,1,2,3],[3,4,5,6],[7,8,9,10]])
    fixed = np.array([True,True,True,True,True,False,True,False,False,False,False])
    bones = np.array([44,44,44,44,45,-1,45,-1,-1,-1,-1])
    selected, mixed = attachment_frontier(cells, fixed, bones)
    np.testing.assert_array_equal(mixed, [1])
    np.testing.assert_array_equal(selected, [3,4,6])
    remaining = fixed.copy()
    remaining[selected] = False
    assert remaining[:3].all()
    assert not attachment_frontier(cells, remaining, bones)[1].size


def test_authored_blended_weights_are_guides_instead_of_impossible_hard_pins():
    rest = np.array([[-.1,0,0],[.1,0,0],[0,1,0],[0,0,1]])
    cells = np.array([[0,1,2,3]])
    reference = [{"name":"root","parent":"None"},
                 {"name":"humerus_r","parent":"root"},
                 {"name":"ulna_r","parent":"humerus_r"}]
    bones = [np.array([1]),np.array([1]),np.array([1,2]),np.array([1])]
    weights = [np.ones(1),np.ones(1),np.array([.2,.8]),np.ones(1)]
    fixed = np.ones(4, dtype=bool)
    mapping = {"hinge_axis_world":[0,0,1],"hinge_position_cm":[0,0,0],"rest_flexion_rad":0}
    posed = hard_pin_prediction(rest, reference, mapping, 160, bones, weights, fixed)
    assert volumes(posed,cells)[0] < 0
    selected, mixed, blended = source_guided_frontier(cells, fixed, bones, weights, reference)
    np.testing.assert_array_equal(selected, [2])
    assert blended == 1 and not len(mixed)
    fixed[selected] = False
    assert fixed[[0,1,3]].all()
    assert not fixed[cells].all(1).any()


def test_native_influence_order_and_unused_zero_bones_do_not_change_attachment():
    assert same_bone_weights([44,45,67],[.8,.2,0],[45,44],[.2,.8])
    assert not same_bone_weights([44,45],[.8,.2],[45,44],[.8,.2])


def test_positive_hard_tet_volume_does_not_hide_attachment_entering_another_bone():
    rest = np.array([[2.,0,0],[2.25,0,0],[2.,.25,0],[2.,0,.25]])
    cells = np.array([[0,1,2,3]])
    # Rotate a rigid attachment into a stationary closed cube. Its own volume
    # stays exactly positive, the failure missed by the old hard-cell check.
    posed = rest[:, [1,0,2]].copy()
    posed[:, 0] *= -1
    np.testing.assert_allclose(volumes(posed, cells), volumes(rest, cells))
    bone = np.array([[x,y,z] for x in (-1.,1.) for y in (1.,3.) for z in (-1.,1.)])
    faces = np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],
                      [0,4,5],[0,5,1],[2,3,7],[2,7,6],
                      [0,2,6],[0,6,4],[1,5,7],[1,7,3]])
    fixed = np.ones(4, dtype=bool)
    moving = np.ones(4)
    geometry = np.zeros(4, dtype=int)
    assert measure_pins(rest, fixed, moving, geometry, bone, faces, False)['inside_hard_particles'] == 0
    collision = measure_pins(posed, fixed, moving, geometry, bone, faces, False)
    assert collision['different_rigid_frame_deeper_than_001cm'] == 4
    assert np.isclose(collision['maximum_different_frame_depth_cm'], 1.)
    # Initial embedding in a bone sharing this frame is reported separately.
    own = measure_pins(posed, fixed, moving, geometry, bone, faces, True)
    assert own['inside_hard_particles'] == 4
    assert own['different_rigid_frame_deeper_than_001cm'] == 0


def test_fascia_chord_detects_bone_crossing_without_rejecting_an_embedded_anchor():
    bone = np.array([[x,y,z] for x in (-1.,1.) for y in (-1.,1.) for z in (-1.,1.)])
    faces = np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],
                      [0,4,5],[0,5,1],[2,3,7],[2,7,6],
                      [0,2,6],[0,6,4],[1,5,7],[1,7,3]])
    assert np.isclose(bone_chord(np.array([-2.,0,0]),np.array([2.,0,0]),bone[faces]), 2.)
    assert bone_chord(np.array([-2.,2,0]),np.array([2.,2,0]),bone[faces]) == 0
    # A point embedded in its attachment bone is a separate authoring case;
    # this rule rejects only chords with both endpoints outside the bone.
    assert bone_chord(np.array([0.,0,0]),np.array([2.,0,0]),bone[faces]) == 0
