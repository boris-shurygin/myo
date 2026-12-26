"""Read-only audit of exported native Emil Fat particles and surface bindings.

Inputs are the ignored native-particles, native-fat-render and native-fat-bindings
NPZ files from a diagnostic UE probe. This does not run or approximate a FEM solve.
"""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np


def volumes(points, cells):
    edges = points[cells[:, 1:]] - points[cells[:, :1]]
    return np.einsum("ij,ij->i", np.cross(edges[:, 0], edges[:, 1]), edges[:, 2]) / 6


def edge_counts(faces):
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, count = np.unique(edges, axis=0, return_counts=True)
    return {"boundary_edges":int((count == 1).sum()), "nonmanifold_edges":int((count > 2).sum())}


def coincident_spread(values, groups, count):
    low = np.full((count, values.shape[1]), np.inf)
    high = np.full_like(low, -np.inf)
    np.minimum.at(low, groups, values)
    np.maximum.at(high, groups, values)
    return float((high-low).max())


def extract_bindings(asset, count, directory):
    """Read version-pinned serialized arrays, not process memory or guessed layouts.

    UE5.8 FValueType v4 and ManagedArray v1 metadata identify each array. The
    caller then verifies every row against the exact native render rest mesh.
    """
    raw = asset.read_bytes()
    definitions = {"parents":("<i4",4,33,16), "weights":("<f4",4,39,None),
                   "offsets":("<f4",3,1,12), "mask":("<f4",1,9,4)}
    candidates = {name:[] for name in definitions}
    start = 0
    token = struct.pack("<i", count)
    while True:
        start = raw.find(token, start)
        if start < 0:
            break
        for name,(dtype,columns,array_type,item_size) in definitions.items():
            words = 7 if item_size else 6
            header_start = start-words*4
            if header_start < 16:
                continue
            header = struct.unpack_from("<"+"i"*words, raw, header_start)
            if (header[0:2] != (4,array_type) or header[4:6] != (1,1)
                    or item_size and header[-1] != item_size):
                continue
            if start+4+count*columns*4 > len(raw):
                continue
            attribute, number, group, group_number = struct.unpack_from("<4i", raw, header_start-16)
            candidates[name].append((start+4,(group,group_number)))
        start += 1
    if any(len(values) != 1 for values in candidates.values()):
        raise RuntimeError("Not a uniquely identified UE5.8 Fat binding array set: "+str(candidates))
    if len({values[0][1] for values in candidates.values()}) != 1:
        raise RuntimeError("Binding arrays belong to different native groups")
    arrays = {}
    for name,(dtype,columns,_,_) in definitions.items():
        values = np.frombuffer(raw, dtype=dtype, count=count*columns, offset=candidates[name][0][0])
        arrays[name] = values.reshape(count,columns) if columns > 1 else values
    np.savez_compressed(directory / "native-fat-bindings.npz", **arrays)
    record = {"asset":str(asset.resolve()),"sha256":hashlib.sha256(raw).hexdigest(),
              "native_format":"UE5.8 FValueType4 / ManagedArray1",
              "array_offsets":{name:values[0][0] for name,values in candidates.items()}}
    (directory / "binding-extraction.json").write_text(json.dumps(record,indent=2),encoding="utf-8")


def analyze(directory, particle_source=None):
    source = particle_source or directory
    with np.load(source / "native-particles.npz") as archive:
        rest = archive["rest"].astype(np.float64)
        states = archive["positions"].astype(np.float64)
        cells = archive["tet"]
        sim_faces = archive["faces"]
    with np.load(directory / "native-fat-bindings.npz") as archive:
        parents = archive["parents"]
        weights = archive["weights"].astype(np.float64)
        offsets = archive["offsets"].astype(np.float64)
        mask = archive["mask"]
    with np.load(source / "native-fat-render.npz") as archive:
        surface = archive["points"].astype(np.float64)
        faces = archive["faces"]
    topology = json.loads((directory / "coupled.json").read_text())["native_audit"]
    report = json.loads((source / "dataset/report.json").read_text())
    first = sum(g["VertexCount"] for g in topology["geometries"][:-1])
    last = first + topology["geometries"][-1]["VertexCount"]
    if "Fat" not in topology["geometries"][-1]["name"]:
        raise RuntimeError("The final native Geometry must be Fat")
    if parents.shape != (len(surface), 4) or weights.shape != parents.shape or offsets.shape != surface.shape:
        raise RuntimeError("Bindings and native render LOD have different vertex correspondence")
    if not np.isfinite(weights).all() or not np.isfinite(offsets).all() or not np.isfinite(states).all():
        raise RuntimeError("Nonfinite native export")
    nonnegative = parents[parents >= 0]
    if nonnegative.min() < 0 or nonnegative.max() >= len(rest) or not (mask == 1).all():
        raise RuntimeError("Some surface vertices are unbound or reference invalid native particles")
    foreign = ((parents >= 0) & ((parents < first) | (parents >= last))).any(1)
    if np.max(np.abs(weights.sum(1)-1)) > 1e-5:
        raise RuntimeError("Invalid native barycentric weight sums")
    embedded = (rest[np.maximum(0, parents)] * weights[:, :, None]).sum(1)
    minus_error = np.linalg.norm(embedded-offsets-surface, axis=1)
    plus_error = np.linalg.norm(embedded+offsets-surface, axis=1)
    if minus_error.max() > 1e-4:
        raise RuntimeError("Serialized arrays do not reconstruct the exact native render LOD")
    unique, groups, duplicates = np.unique(surface, axis=0, return_inverse=True, return_counts=True)
    welded = groups[faces]
    bindings_differ = {name:coincident_spread(value, groups, len(unique))
                      for name,value in (("parents",parents),("weights",weights),("offsets",offsets))}
    selected = (cells >= first).all(1) & (cells < last).all(1)
    fat_cells = cells[selected]
    reference_volumes = volumes(rest, fat_cells)
    if (reference_volumes <= 0).any():
        raise RuntimeError("The actual native Fat rest cells have nonpositive volume")
    cell_lookup = {tuple(sorted(map(int, cell))):i for i,cell in enumerate(cells)}
    face_owners = {}
    for cell_index, cell in enumerate(cells):
        for omitted in range(4):
            face = tuple(sorted(int(v) for j,v in enumerate(cell) if j != omitted))
            face_owners.setdefault(face, []).append(cell_index)
    projected = parents[:, 3] < 0
    owner = np.empty(len(parents), dtype=np.intp)
    for use_surface in (False, True):
        subset = np.flatnonzero(projected == use_surface)
        keys, inverse = np.unique(np.sort(parents[subset, :3 if use_surface else 4], axis=1),
                                  axis=0, return_inverse=True)
        indices = []
        for key in keys:
            key = tuple(map(int, key))
            if use_surface:
                owners = face_owners.get(key, [])
                if len(owners) != 1:
                    raise RuntimeError("A projected vertex does not reference one native exterior face")
                indices.append(owners[0])
            else:
                indices.append(cell_lookup[key])
        owner[subset] = np.asarray(indices)[inverse]
    rows = []
    for state, points in zip(report["states"], states):
        all_jacobian = volumes(points, cells) / volumes(rest, cells)
        jacobian = all_jacobian[selected]
        bad = jacobian <= 0
        rows.append({"angle_deg":state["angle_deg"], "inverted_fat_tets":int(bad.sum()),
            "minimum_J":float(jacobian.min()),
            "render_vertices_whose_parent_cell_is_inverted":int((all_jacobian[owner] <= 0).sum()),
            "render_triangles_touching_those_vertices":int((all_jacobian[owner][faces] <= 0).any(1).sum())})
    if len(rows) != len(report["states"]):
        raise RuntimeError("The export omitted completed native states")
    result = {"diagnostic_only":True,"fem_rerun":False,"native_positions_modified":False,
        "render_vertices":len(surface),"render_triangles":len(faces),"unique_positions":len(unique),
        "coincident_position_groups":int((duplicates > 1).sum()),
        "maximum_coincident_binding_difference":bindings_differ,
        "welded_render_topology":edge_counts(welded),
        "simulation_boundary_topology":edge_counts(sim_faces[(sim_faces >= first).all(1)]),
        "all_bindings_reference_fat":not bool(foreign.any()),
        "vertices_bound_to_other_tissues":int(foreign.sum()),
        "all_vertices_bound":True,
        "surface_projected_vertices":int(projected.sum()),
        "maximum_surface_offset_cm":float(np.linalg.norm(offsets,axis=1).max()),
        "rest_reconstruction":{
            "minus_offset_max_error_cm":float(minus_error.max()),
            "plus_offset_max_error_cm":float(plus_error.max()),
            "plus_offset_vertices_over_0_001_cm":int((plus_error > .001).sum())},
        "states":rows,
        "limits":"Topological continuity and rest reconstruction do not establish anatomical quality; parent-cell inversions do not explain all shading artifacts"}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--particle-source", type=Path,
                        help="Reuse native particles, report and unchanged render mesh from this probe")
    parser.add_argument("--extract-flesh", type=Path, help="Extract serialized bindings from this UE5.8 asset")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.extract_flesh:
        source = args.particle_source or args.directory
        with np.load(source / "native-fat-render.npz") as archive:
            count = len(archive["points"])
        extract_bindings(args.extract_flesh, count, args.directory)
    result = analyze(args.directory, args.particle_source)
    output = args.output or args.directory / "surface-binding-audit.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
