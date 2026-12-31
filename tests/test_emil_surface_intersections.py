import numpy as np

from scripts.analyze_emil_surface_bindings import volumes
from scripts.analyze_emil_surface_intersections import transverse_crossings


def test_positive_tet_volumes_do_not_establish_a_surface_without_intersections():
    tet = np.array([[0,0,0], [2,0,0], [0,2,0], [0,0,2]], dtype=float)
    rest = np.concatenate((tet, tet+4))
    cells = np.array([[0,1,2,3], [4,5,6,7]])
    faces = np.array([[a for a in cell if a != skip] for cell in cells for skip in cell])
    original, _ = transverse_crossings(rest, faces)
    assert original["strict_transverse_pairs"] == 0
    moved = rest.copy()
    moved[4:] -= 3.6
    assert np.allclose(volumes(moved, cells)/volumes(rest, cells), 1.)
    crossed, pairs = transverse_crossings(moved, faces)
    assert crossed["strict_transverse_pairs"] > 0
    assert np.all(pairs[:,0] != pairs[:,1])


def test_elbow_region_can_miss_a_real_shoulder_crossing():
    tetrahedron = np.array([[0,0,0],[2,0,0],[0,2,0],[0,0,2]], dtype=float)
    points = np.concatenate((tetrahedron, tetrahedron+.4))+[20,0,0]
    cells = np.array([[0,1,2,3],[4,5,6,7]])
    faces = np.array([[i for i in cell if i!=skip] for cell in cells for skip in cell])
    local, _ = transverse_crossings(points, faces, centre=np.zeros(3))
    complete, _ = transverse_crossings(points, faces)
    assert local['strict_transverse_pairs']==0
    assert complete['strict_transverse_pairs']>0
