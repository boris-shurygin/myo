"""Original-ID transfer must preserve the exact component, not fit nearby points."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rlmuscle_biceps_profile import component_mapping


def fixture():
    vertex_ids=np.array([2,7,9,13,22])
    tet_ids=np.array([3,20])
    rest=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[1,1,1]],dtype=np.float32)
    cells=np.array([[0,1,2,3],[1,2,3,4]])
    return vertex_ids,tet_ids,rest,cells


def test_original_ids_survive_compaction():
    ids,tids,rest,cells=fixture()
    v,t=component_mapping(ids,tids,rest,cells,ids[1:],tids[1:],rest[1:],np.array([[0,1,2,3]]))
    np.testing.assert_array_equal(v,[1,2,3,4]);np.testing.assert_array_equal(t,[1])


def test_equal_shape_with_wrong_connectivity_is_rejected():
    ids,tids,rest,cells=fixture()
    with pytest.raises(AssertionError):
        component_mapping(ids,tids,rest,cells,ids[1:],tids[1:],rest[1:],np.array([[0,2,1,3]]))


def test_nearby_geometry_cannot_replace_authored_coordinates():
    ids,tids,rest,cells=fixture();changed=rest[1:].copy();changed[0,0]+=.001
    with pytest.raises(AssertionError):
        component_mapping(ids,tids,rest,cells,ids[1:],tids[1:],changed,np.array([[0,1,2,3]]))
