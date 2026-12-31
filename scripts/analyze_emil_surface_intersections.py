"""Detect local transverse surface crossings independently of tet inversions.

Coplanar overlaps and touching are excluded. Positive results establish a
crossing; zero results are not a proof of global collision freedom.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def segment_hits(start, end, triangle):
    direction = end-start
    edge1, edge2 = triangle[:, 1]-triangle[:, 0], triangle[:, 2]-triangle[:, 0]
    h = np.cross(direction, edge2)
    det = np.einsum("ij,ij->i", edge1, h)
    valid = np.abs(det) > 1e-12
    inv = np.divide(1., det, out=np.zeros_like(det), where=valid)
    s = start-triangle[:, 0]
    u = inv*np.einsum("ij,ij->i", s, h)
    q = np.cross(s, edge1)
    v = inv*np.einsum("ij,ij->i", direction, q)
    t = inv*np.einsum("ij,ij->i", edge2, q)
    eps = 1e-7
    return valid & (u > eps) & (v > eps) & (u+v < 1-eps) & (t > eps) & (t < 1-eps)


def transverse_crossings(points, faces, centre=None, radius=8.):
    """AABB sweep + strict segment/triangle tests, excluding adjacent faces."""
    triangles = points[faces]
    if centre is None:
        selected = np.arange(len(faces))
    else:
        distance = np.linalg.norm(triangles-centre, axis=2)
        selected = np.flatnonzero((distance.min(1) < radius) & (distance.max(1) < radius+2))
    tri, f = triangles[selected], faces[selected]
    low, high = tri.min(1), tri.max(1)
    order = np.argsort(low[:, 0], kind="stable")
    tri, f, low, high, selected = [x[order] for x in (tri, f, low, high, selected)]
    pairs, broad_count = [], 0
    for i in range(len(tri)):
        stop = np.searchsorted(low[:, 0], high[i, 0], side="right")
        j = np.arange(i+1, stop)
        j = j[((low[j] <= high[i]) & (high[j] >= low[i])).all(1)]
        j = j[~(f[j, :, None] == f[i, None, :]).any((1, 2))]
        if not len(j):
            continue
        broad_count += len(j)
        hit = np.zeros(len(j), dtype=bool)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            hit |= segment_hits(np.broadcast_to(tri[i, a], (len(j), 3)),
                                np.broadcast_to(tri[i, b], (len(j), 3)), tri[j])
            hit |= segment_hits(tri[j, a], tri[j, b], np.broadcast_to(tri[i], (len(j), 3, 3)))
        pairs.extend((int(selected[i]), int(selected[k])) for k in j[hit])
    return ({"roi_triangles":len(tri), "nonadjacent_AABB_pairs":broad_count,
             "strict_transverse_pairs":len(pairs), "sample_face_pairs":pairs[:20]},
            np.asarray(pairs, dtype=np.int32).reshape(-1, 2))


def analyze(directory, renderer=None, indices=None):
    info = json.loads((directory/"coupled.json").read_text())
    rig = json.loads((directory/"rig.json").read_text())
    centre = np.asarray(rig["mapping"]["hinge_position_cm"])
    with np.load(directory/"native-particles.npz") as archive:
        positions, faces = archive["positions"].astype(float), archive["faces"]
    first = sum(g["VertexCount"] for g in info["native_audit"]["geometries"][:-1])
    if "Fat" not in info["native_audit"]["geometries"][-1]["name"]:
        raise RuntimeError("The final native Geometry must be Fat")
    fat_faces = faces[(faces >= first).all(1)]
    streams = [("native_fat_boundary", positions, fat_faces)]
    if renderer is not None:
        with np.load(renderer/"surface-reference.npz") as archive:
            streams.append(("embedded_fat_surface", archive["positions"].astype(float), archive["faces"]))
    indices = list(range(len(positions))) if indices is None else indices
    rows, arrays = [], {}
    for index in indices:
        row = {"index":index}
        for label, p, f in streams:
            row[label], pairs = transverse_crossings(p[index], f, centre)
            arrays[f"{label}_{index}"] = pairs
        rows.append(row)
    np.savez_compressed(directory/"surface-crossings-diagnostic.npz", **arrays)
    result = {"states":rows, "roi_centre_cm":centre.tolist(), "roi_radius_cm":8.,
              "scope":"Local strict transverse intersections only; coplanar overlap and touching excluded",
              "fem_rerun":False, "positions_changed":False}
    (directory/"surface-crossings-diagnostic.json").write_text(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--renderer", type=Path)
    parser.add_argument("--indices", type=int, nargs="+")
    args = parser.parse_args()
    result = analyze(args.directory, args.renderer, args.indices)
    print(json.dumps({"states":[{"index":s["index"], **{
        k:v["strict_transverse_pairs"] for k,v in s.items() if isinstance(v, dict)}} for s in result["states"]]}, indent=2))


if __name__ == "__main__":
    main()
