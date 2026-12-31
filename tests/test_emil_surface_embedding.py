import numpy as np

from scripts.emil_surface_embedding import embedded_surface


def test_projected_axis_offset_follows_rigid_rotation_and_translation():
    rest = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],dtype=float)
    parents = np.array([[0,1,2,-1],[0,1,2,3]])
    weights = np.array([[.5,.25,.25,0],[.1,.2,.3,.4]])
    offsets = np.array([[0,0,.2],[0,0,0]])
    surface = np.array([[.25,.25,-.2],[.2,.3,.4]])
    np.testing.assert_allclose(embedded_surface(rest,rest,parents,weights,offsets),surface)
    c,s = np.cos(1.2),np.sin(1.2)
    rotation = np.array([[1,0,0],[0,c,-s],[0,s,c]])
    translation = np.array([4.,-3.,2.])
    actual = embedded_surface(rest,rest@rotation.T+translation,parents,weights,offsets)
    np.testing.assert_allclose(actual,surface@rotation.T+translation,atol=1e-14)


def test_tangential_offset_follows_rotation_with_unchanged_triangle_normal():
    rest = np.array([[0,0,0],[1,0,0],[0,1,0]],dtype=float)
    parents,weights = np.array([[0,1,2,-1]]),np.array([[.5,.25,.25,0]])
    offsets = np.array([[.12,-.07,.2]])
    surface = embedded_surface(rest,rest,parents,weights,offsets)
    c,s = np.cos(.7),np.sin(.7)
    rotation = np.array([[c,-s,0],[s,c,0],[0,0,1]])
    actual = embedded_surface(rest,rest@rotation.T,parents,weights,offsets)
    np.testing.assert_allclose(actual,surface@rotation.T,atol=1e-14)
