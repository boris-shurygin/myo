import numpy as np
import pytest
from scripts.emil_muscle_bindings import rebind_owned_vertices, gpu_parent_indices
from scripts.emil_surface_embedding import embedded_surface


def test_rest_overlap_does_not_allow_binding_to_the_neighbor_muscle():
    rest=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],
                   [-1,-1,-1],[3,-1,-1],[-1,3,-1],[-1,-1,3]],dtype=float)
    cells=np.array([[0,1,2,3],[4,5,6,7]])
    faces=np.array([[0,1,2],[0,1,3],[0,2,3],[1,2,3]])
    point=np.array([[.25,.25,-.1],[.25,.25,-.1]])
    parents=np.tile(cells[1],(2,1))
    xyz=(point[0]-rest[4])/4
    weights=np.tile(np.r_[1-xyz.sum(),xyz],(2,1))
    offsets=np.zeros((2,3));geometry=np.repeat([0,1],4)
    assert np.allclose(embedded_surface(rest,rest,parents,weights,offsets),point)
    p,w,o,selected,changes=rebind_owned_vertices(rest,cells,faces,point,parents,weights,offsets,
                                                np.zeros(2,dtype=int),geometry)
    assert selected.all() and len(changes)==1
    assert np.all(p[:,:3]<4) and np.all(p[:,3]==-1)
    assert np.allclose(embedded_surface(rest,rest,p,w,o),point)
    moved=rest.copy();moved[4:]+=[8,0,0]
    assert np.allclose(embedded_surface(rest,moved,p,w,o),point)


def test_gpu_parents_use_condensed_indices_and_reject_missing_particles():
    original = np.array([[10,30,50,-1], [30,70,50,10]])
    repaired = np.array([[30,50,70,-1]])
    compact, used = gpu_parent_indices(original, repaired)
    assert compact.tolist() == [[1,2,3,-1]]
    assert used.tolist() == [10,30,50,70]
    with pytest.raises(RuntimeError, match="absent"):
        gpu_parent_indices(original, np.array([[20,30,50,-1]]))
