"""Exact bone motion does not make incompatible hard tissue pins feasible."""

import numpy as np

from scripts.analyze_emil_inversions import hard_pin_prediction, spring_separation
from scripts.analyze_emil_surface_bindings import volumes


def test_cross_bone_hard_pins_can_invert_an_initially_valid_cell():
    rest = np.array([[-.1,0,0],[.1,0,0],[0,1,0],[0,0,1]])
    cells = np.array([[0,1,2,3]])
    reference = [{"name":"root","parent":"None"},
                 {"name":"humerus_r","parent":"root"},
                 {"name":"ulna_r","parent":"humerus_r"}]
    mapping = {"hinge_axis_world":[0,0,1],"hinge_position_cm":[0,0,0],"rest_flexion_rad":0}
    bones = [np.array([index]) for index in (1,1,2,1)]
    weights = [np.ones(1) for _ in rest]
    posed = hard_pin_prediction(rest, reference, mapping, 180., bones, weights, np.ones(4, dtype=bool))
    assert volumes(rest, cells)[0] > 0
    np.testing.assert_allclose(posed[2], [0,-1,0], atol=1e-14)
    np.testing.assert_allclose(posed[[0,1,3]], rest[[0,1,3]])
    assert volumes(posed, cells)[0] < 0  # No free particle can repair this cell.


def test_distance_spring_does_not_distinguish_sides_of_its_triangle():
    points = np.array([[0,0,0],[1,0,0],[0,1,0],[.2,.3,.1]])
    target, triangles, weights = np.array([3]), np.array([[0,1,2]]), np.array([[.5,.2,.3]])
    before_distance, before_side = spring_separation(points, target, triangles, weights)
    points[3,2] *= -1
    after_distance, after_side = spring_separation(points, target, triangles, weights)
    np.testing.assert_allclose(before_distance, after_distance)
    assert before_side[0] * after_side[0] < 0
