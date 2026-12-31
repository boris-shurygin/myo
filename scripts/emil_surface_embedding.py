"""Renderer-only reconstruction from native Flesh particles and bindings.

Uses a complete triangle frame and subtractive offsets.
Does not modify particles, solve FEM, repair inversions or calibrate anatomy.
"""

import numpy as np


def triangle_basis(points, triangles):
    p = points[triangles]
    edge = p[:,1]-p[:,0]
    edge_length = np.linalg.norm(edge,axis=1)
    normals = np.cross(edge,p[:,2]-p[:,0])
    length = np.linalg.norm(normals,axis=1)
    if (length<1e-6).any() or (edge_length<1e-6).any():
        raise RuntimeError("Degenerate parent face: do not generate surface labels")
    x,z = edge/edge_length[:,None],normals/length[:,None]
    return np.stack((x,np.cross(z,x),z),1)


def embedded_surface(rest, points, parents, weights, offsets):
    projected = parents[:,3] < 0
    if np.any(offsets[~projected] != 0):
        raise RuntimeError("Unexpected nonzero volume-binding offset")
    surface = np.einsum("ni,nij->nj",weights,points[np.maximum(parents,0)])
    if projected.any():
        triangles = parents[projected,:3]
        before,after = triangle_basis(rest,triangles),triangle_basis(points,triangles)
        local = np.einsum("ni,nji->nj",offsets[projected],before)
        rotated = np.einsum("nj,nji->ni",local,after)
        surface[projected] -= rotated
    return surface
