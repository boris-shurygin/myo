import numpy as np

from scripts.emil_cache_correspondence import match_imported_vertices, to_imported_positions


def test_real_import_ids_survive_render_reordering_and_split_vertices():
    base = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    raw_ids = np.array([1, 2, 0, 2])
    native_map = np.array([2, 0, 1, 1, 2])
    source_to_import = match_imported_vertices(
        base[raw_ids], np.array([[2, 0, 1]]), base[native_map],
        np.array([[1, 2, 0]]), native_map)
    np.testing.assert_array_equal(source_to_import, raw_ids)
    target = base + np.array([[0., 0., 2.], [0., 0., 3.], [0., 0., 4.]])
    np.testing.assert_array_equal(to_imported_positions(target[raw_ids], source_to_import), target)
