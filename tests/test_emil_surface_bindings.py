"""A surface can reconstruct at rest while following the wrong tissue."""

import json

import numpy as np

from scripts.analyze_emil_surface_bindings import analyze


def test_coincident_rest_volumes_do_not_validate_cross_tissue_bindings(tmp_path):
    tetrahedron = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]], dtype=float)
    rest = np.concatenate([tetrahedron, tetrahedron])
    cells = np.array([[0,1,2,3],[4,5,6,7]])
    boundary = np.array([[4,6,5],[4,5,7],[4,7,6],[5,6,7]])
    np.savez(tmp_path / "native-particles.npz", rest=rest, positions=rest[None], tet=cells, faces=boundary)
    weights = np.array([[.7,.1,.1,.1],[.6,.2,.1,.1],[.6,.1,.2,.1]])
    points = weights @ tetrahedron
    np.savez(tmp_path / "native-fat-render.npz", points=points, faces=np.array([[0,1,2]]))
    (tmp_path / "coupled.json").write_text(json.dumps({"native_audit":{"geometries":[
        {"name":"Muscle", "VertexCount":4}, {"name":"Fat", "VertexCount":4}]}}))
    (tmp_path / "dataset").mkdir()
    (tmp_path / "dataset/report.json").write_text(json.dumps({"states":[{"angle_deg":75}]}))

    def bind(indices):
        np.savez(tmp_path / "native-fat-bindings.npz", parents=np.tile(indices,(3,1)),
                 weights=weights, offsets=np.zeros((3,3)), mask=np.ones(3))
        return analyze(tmp_path)

    wrong = bind([0,1,2,3])
    assert wrong["rest_reconstruction"]["minus_offset_max_error_cm"] < 1e-10
    assert not wrong["all_bindings_reference_fat"]
    assert wrong["vertices_bound_to_other_tissues"] == 3

    corrected = bind([4,5,6,7])
    assert corrected["all_bindings_reference_fat"]
    assert corrected["vertices_bound_to_other_tissues"] == 0
