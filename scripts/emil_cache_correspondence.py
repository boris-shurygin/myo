"""Match source render rows to the real imported skeletal vertex IDs.

No FEM, nearest-neighbor inference, or invented ML vertex map. Exact rest
positions and triangle winding must prove the imported mesh correspondence.
"""

import numpy as np


def canonical_triangles(faces):
    faces = np.asarray(faces)
    start = np.argmin(faces, axis=1)
    values = np.take_along_axis(faces, (start[:, None] + np.arange(3)) % 3, axis=1)
    return values[np.lexsort((values[:, 2], values[:, 1], values[:, 0]))]


def match_imported_vertices(source_points, source_faces, imported_points, imported_faces, native_map):
    """Return source-render -> native-import IDs after exact geometry checks."""
    source_points, imported_points = map(np.asarray, (source_points, imported_points))
    native_map = np.asarray(native_map, dtype=np.intp)
    if len(native_map) != len(imported_points) or (native_map < 0).any():
        raise RuntimeError("The complete native imported render map is required")
    ids, first_import = np.unique(native_map, return_index=True)
    if not np.array_equal(ids, np.arange(len(ids))):
        raise RuntimeError("The native imported source IDs have gaps")
    base = imported_points[first_import]
    if not np.array_equal(base[native_map], imported_points):
        raise RuntimeError("Native split render vertices disagree on their source position")
    raw_unique, raw_inverse = np.unique(source_points, axis=0, return_inverse=True)
    imported_unique, imported_order = np.unique(base, axis=0, return_index=True)
    if len(imported_unique) != len(base) or not np.array_equal(raw_unique, imported_unique):
        raise RuntimeError("Source and native imported positions are not an exact bijection")
    source_to_import = imported_order[raw_inverse]
    if not np.array_equal(canonical_triangles(source_to_import[np.asarray(source_faces)]),
                          canonical_triangles(native_map[np.asarray(imported_faces)])):
        raise RuntimeError("Source and imported triangle topology or winding differ")
    return source_to_import


def to_imported_positions(render_positions, source_to_import):
    """Collapse only coincident source seams; preserve actual native ID order."""
    ids, first, inverse = np.unique(source_to_import, return_index=True, return_inverse=True)
    if not np.array_equal(ids, np.arange(len(ids))):
        raise RuntimeError("Imported IDs must form the complete native base mesh")
    result = np.asarray(render_positions)[first]
    if not np.allclose(result[inverse], render_positions, rtol=0, atol=1e-6):
        raise RuntimeError("Coincident render seams have different target positions")
    return result
