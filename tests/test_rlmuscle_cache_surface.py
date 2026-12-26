"""Boundary extraction must not export internal faces or inward triangles."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rlmuscle_mg_cache import boundary


def test_shared_tet_face_is_removed_and_surface_closed():
    p=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,-1]],float)
    t=np.array([[0,1,2,3],[0,2,1,4]])
    ids,faces=boundary(t,p)
    world=ids[faces]
    assert len(faces)==6
    assert not any(set(f)=={0,1,2} for f in world)
    edges=np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1)
    assert np.all(np.unique(edges,axis=0,return_counts=True)[1]==2)


def test_boundary_normals_ignore_source_tet_orientation():
    p=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float)
    for cell in ([0,1,2,3],[1,0,2,3]):
        ids,faces=boundary(np.array([cell]),p)
        tri=p[ids[faces]]
        dot=np.einsum('ij,ij->i',np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),p.mean(0)-tri[:,0])
        assert np.all(dot<0)
