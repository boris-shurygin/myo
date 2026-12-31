"""Locate native Emil inversions and audit their attachments without solving FEM.

Reads the diagnostic native USD export (native-particles.npz) and the frozen
UE5.8 editor Flesh asset. File parsing is version-pinned and checked against
every exported native rest point and tetrahedron before attributes are used.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np

from scripts.analyze_emil_surface_bindings import volumes


class NativeCollection:
    def __init__(self, path):
        self.path = Path(path)
        self.raw = self.path.read_bytes()
        # FPackageFileSummary: saved hash/header size precede optimized custom
        # versions in this package version. Reject other layouts explicitly.
        if struct.unpack_from("<I5i", self.raw) != (0x9E2A83C1, -9, 864, 522, 1018, 0):
            raise RuntimeError("Expected the inspected UE5.8 editor package version")
        at = 52 + struct.unpack_from("<i", self.raw, 48)[0] * 20
        count = struct.unpack_from("<i", self.raw, at)[0]
        at += 4 + (count if count > 0 else -2 * count)
        name_count, at = struct.unpack_from("<2i", self.raw, at + 4)
        self.names = []
        for _ in range(name_count):
            count = struct.unpack_from("<i", self.raw, at)[0]
            at += 4
            size, terminator = (count, 1) if count > 0 else (-2 * count, 2)
            self.names.append(self.raw[at:at+size-terminator].decode("utf-8" if count > 0 else "utf-16-le"))
            at += size + 4  # serialized case-sensitive/insensitive name hashes

    def read(self, group, attribute, type_id, columns=1, dtype="<f4", nested=False, *, max_nested_count=1000):
        key = struct.pack("<4i", self.names.index(attribute), 0, self.names.index(group), 0)
        matches, start = [], 0
        while True:
            at = self.raw.find(key, start)
            if at < 0:
                break
            if struct.unpack_from("<2i", self.raw, at+16) == (4, type_id):
                matches.append(at+16)
            start = at+1
        if len(matches) != 1:
            raise RuntimeError(f"Not one native {group}.{attribute} attribute: {matches}")
        at = matches[0]
        _, _, _, _, persistent, version = struct.unpack_from("<6i", self.raw, at)
        if persistent != 1 or version != 1:
            raise RuntimeError("Unexpected FValueType/ManagedArray serialization")
        at += 24
        if nested:
            count = struct.unpack_from("<i", self.raw, at)[0]
            at += 4
            values = []
            for _ in range(count):
                size = struct.unpack_from("<i", self.raw, at)[0]
                at += 4
                if not 0 <= size <= max_nested_count or at + np.dtype(dtype).itemsize * size > len(self.raw):
                    raise RuntimeError("Unexpected nested native attribute length")
                values.append(np.frombuffer(self.raw, dtype=dtype, count=size, offset=at).copy())
                at += np.dtype(dtype).itemsize * size
            return values
        item_size, count = struct.unpack_from("<2i", self.raw, at)
        at += 8
        if item_size != columns * np.dtype(dtype).itemsize:
            raise RuntimeError("Unexpected native bulk element size")
        return np.frombuffer(self.raw, dtype=dtype, count=count*columns, offset=at).reshape(count, columns).copy()


def quality(rest, cells):
    lengths_squared = sum(np.sum((rest[cells[:, i]]-rest[cells[:, j]])**2, axis=1)
                          for i in range(4) for j in range(i))
    return 12 * np.power(3 * volumes(rest, cells), 2/3) / lengths_squared


def hard_pin_prediction(rest, reference, mapping, angle_deg, bones, weights, fixed):
    moving = {"ulna_r"}
    while True:
        more = {bone["name"] for bone in reference if bone["parent"] in moving} - moving
        if not more:
            break
        moving.update(more)
    axis = np.asarray(mapping["hinge_axis_world"])
    hinge = np.asarray(mapping["hinge_position_cm"])
    theta = math.radians(angle_deg) - mapping["rest_flexion_rad"]
    vector = rest-hinge
    rotated = (vector*math.cos(theta) + np.cross(axis, vector)*math.sin(theta)
               + np.outer(vector@axis, axis)*(1-math.cos(theta)) + hinge)
    result = rest.copy()
    for vertex in np.flatnonzero(fixed):
        result[vertex] = sum((rotated[vertex] if reference[index]["name"] in moving else rest[vertex])*weight
                             for index, weight in zip(bones[vertex], weights[vertex]))
    return result


def spring_separation(points, target, triangles, weights):
    vertices = points[triangles]
    edge = points[target] - (vertices*weights[:, :, None]).sum(1)
    normal = np.cross(vertices[:, 1]-vertices[:, 0], vertices[:, 2]-vertices[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    return np.linalg.norm(edge, axis=1), np.einsum("ij,ij->i", edge, normal)


def analyze(directory, asset):
    with np.load(directory/"native-particles.npz") as archive:
        rest, positions, cells = (archive[name].astype(float if name != "tet" else np.intp)
                                  for name in ("rest", "positions", "tet"))
        faces = archive["faces"]
    native = NativeCollection(asset)
    if (not np.array_equal(native.read("Vertices", "Vertex", 1, 3), rest)
            or not np.array_equal(native.read("Tetrahedral", "Tetrahedron", 33, 4, "<i4"), cells)):
        raise RuntimeError("Serialized collection differs from the native USD rest mesh")
    fixed = native.read("Vertices", "KinematicWeight", 9).ravel() == 1
    mass = native.read("Vertices", "Mass", 9).ravel()
    bones = native.read("Vertices", "BoneIndices", 37, dtype="<i4", nested=True)
    weights = native.read("Vertices", "BoneWeights", 38, nested=True)
    targets = native.read("PositionTargets", "TargetIndex", 37, dtype="<i4", nested=True)
    sources = native.read("PositionTargets", "SourceIndex", 37, dtype="<i4", nested=True)
    source_weights = native.read("PositionTargets", "SourceWeights", 38, nested=True)
    stiffness = native.read("PositionTargets", "Stiffness", 9).ravel()
    zero = native.read("PositionTargets", "IsZeroRestLength", 6, dtype="u1").ravel()
    sliding = native.read("PositionTargets", "IsAnisotropic", 6, dtype="u1").ravel()
    topology = json.loads((directory/"coupled.json").read_text())["native_audit"]
    geometries = topology["geometries"]
    group = np.searchsorted(np.cumsum([g["VertexCount"] for g in geometries]), np.arange(len(rest)), side="right")
    fat = (group[cells] == len(geometries)-1).all(1)
    report = json.loads((directory/"dataset/report.json").read_text())
    rig = json.loads((directory/"rig.json").read_text())
    reference_volume = volumes(rest, cells)
    if (reference_volume <= 0).any():
        raise RuntimeError("Nonpositive native undeformed cell volumes")
    q = quality(rest, cells)
    bound_to_bone = np.array([bool(len(row)) for row in bones])
    bone_springs = np.array([i for i, (source, target) in enumerate(zip(sources, targets))
                            if len(source)==1 and len(target)==1 and fixed[target[0]]
                            and not fixed[source[0]] and bound_to_bone[source[0]]], dtype=np.intp)
    bone_source = np.array([sources[i][0] for i in bone_springs], dtype=np.intp)
    bone_target = np.array([targets[i][0] for i in bone_springs], dtype=np.intp)
    bone_radius = np.linalg.norm(rest[bone_source]-rest[bone_target], axis=1)
    moving = {"ulna_r"}
    while True:
        more = {b["name"] for b in rig["reference"] if b["parent"] in moving}-moving
        if not more:
            break
        moving.update(more)
    moves = np.array([any(rig["reference"][i]["name"] in moving for i in row) for row in bones])
    mixed_motion = ((bound_to_bone[cells] & moves[cells]).any(1)
                    & (bound_to_bone[cells] & ~moves[cells]).any(1))
    hinge_springs = np.isin(bone_source, np.unique(cells[mixed_motion]))
    vertex_targets = {}
    for index, indices in enumerate(targets):
        if len(indices) != 1:
            raise RuntimeError("This diagnostic expects the measured single-target springs")
        vertex_targets.setdefault(int(indices[0]), []).append(index)
    fat_springs = np.array([i for i, target in enumerate(targets)
                            if group[target[0]] == len(geometries)-1], dtype=np.intp)
    fat_targets = np.array([targets[i][0] for i in fat_springs])
    fat_triangles = np.array([sources[i] for i in fat_springs])
    fat_weights = np.array([source_weights[i] for i in fat_springs])
    _, rest_side = spring_separation(rest, fat_targets, fat_triangles, fat_weights)
    owners = {}
    for cell_index, cell in enumerate(cells):
        for omitted in range(4):
            face = tuple(sorted(v for i, v in enumerate(cell) if i != omitted))
            owners.setdefault(face, []).append(cell_index)
    fat_source_cells = []
    for triangle in fat_triangles:
        owner = owners[tuple(sorted(triangle))]
        if len(owner) != 1:
            raise RuntimeError("Fat spring source is not an exterior native muscle triangle")
        fat_source_cells.append(owner[0])
    fat_source_cells = np.array(fat_source_cells)
    rows = []
    for state, points in zip(report["states"], positions):
        jacobian = volumes(points, cells) / reference_volume
        bad = jacobian <= 0
        prediction = hard_pin_prediction(rest, rig["reference"], rig["mapping"], state["angle_deg"], bones, weights, bound_to_bone)
        error = np.linalg.norm(prediction[fixed]-points[fixed], axis=1)
        _, side = spring_separation(points, fat_targets, fat_triangles, fat_weights)
        crossed = (rest_side*side < 0) & (np.abs(rest_side) > 1e-5)
        details = []
        for index in np.flatnonzero(bad):
            cell = cells[index]
            details.append({"tet":int(index),"geometry":int(group[cell[0]]),
                "corners":cell.tolist(),"J":float(jacobian[index]),"rest_volume_cm3":float(reference_volume[index]),
                "rest_quality":float(q[index]),"hard_pinned_corners":int(fixed[cell].sum()),
                "rest_center_cm":rest[cell].mean(0).tolist(),"posed_center_cm":points[cell].mean(0).tolist(),
                "fat_attachment_side_crossings":int((crossed & np.isin(fat_targets, cell)).sum()),
                "inverted_muscle_source_cells":int((np.isin(fat_targets, cell) & (jacobian[fat_source_cells] <= 0)).sum())})
        orbit = {}
        if len(bone_springs):
            current = points[bone_source]-points[bone_target]
            original = prediction[bone_source]-points[bone_target]
            lengths, original_lengths = np.linalg.norm(current, axis=1), np.linalg.norm(original, axis=1)
            usable = ((lengths > 1e-8) & (original_lengths > 1e-8)
                      & (bone_radius > 1e-6) & ~zero[bone_springs].astype(bool))
            angles = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", current[usable], original[usable])
                                                 /(lengths[usable]*original_lengths[usable]), -1, 1)))
            position_error = np.linalg.norm(points[bone_source]-prediction[bone_source], axis=1)
            hinge_error = position_error[hinge_springs]
            orbit = {"finite_bone_spring_position_error_median_cm":float(np.median(position_error)),
                     "finite_bone_spring_position_error_p95_cm":float(np.percentile(position_error,95)),
                     "finite_bone_spring_position_error_max_cm":float(position_error.max()),
                     "finite_hinge_spring_position_error_median_cm":float(np.median(hinge_error)) if len(hinge_error) else None,
                     "finite_hinge_spring_position_error_p95_cm":float(np.percentile(hinge_error,95)) if len(hinge_error) else None,
                     "finite_bone_spring_distance_error_median_cm":float(np.median(np.abs(lengths-bone_radius))),
                     "finite_bone_spring_direction_change_median_deg":float(np.median(angles)) if len(angles) else None}
        rows.append({"angle_deg":state["angle_deg"],"inverted_all":int(bad.sum()), **orbit,
            "inverted_fat":int((bad & fat).sum()),"fully_fixed_inverted":int((bad & fixed[cells].all(1)).sum()),
            "hard_pin_hinge_prediction_max_error_cm":float(error.max()),
            "fat_attachment_side_crossings":int(crossed.sum()),
            "minimum_J":float(jacobian.min()),"minimum_fat_J":float(jacobian[fat].min()),
            "by_geometry":[{"index":i,"name":g["name"],"inverted":int((bad & (group[cells[:,0]]==i)).sum())}
                           for i,g in enumerate(geometries) if (bad & (group[cells[:,0]]==i)).any()],
            "cells":details})
    if len(rows) != len(report["states"]):
        raise RuntimeError("Incomplete native position export")
    corners = sorted({v for row in rows for cell in row["cells"] if cell["geometry"]==len(geometries)-1 for v in cell["corners"]})
    attachments = []
    for vertex in corners:
        for index in vertex_targets.get(vertex, []):
            source = sources[index]
            source_mass = float(np.dot(mass[source], source_weights[index]))
            attachments.append({"vertex":vertex,"spring":index,"source_geometries":np.unique(group[source]).tolist(),
                "stiffness":float(stiffness[index]),"target_mass":float(mass[vertex]),
                "source_effective_mass":source_mass,"source_to_target_mass_ratio":source_mass/float(mass[vertex]),
                "zero_rest_length":bool(zero[index])})
    fat_faces = faces[(group[faces] == len(geometries)-1).all(1)]
    edges = np.sort(np.concatenate([fat_faces[:, [0,1]], fat_faces[:, [1,2]], fat_faces[:, [2,0]]]), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    bad_edges = edges[counts > 2]
    bad_tets = {cell["tet"] for row in rows for cell in row["cells"]}
    edge_mask = np.zeros(len(cells), dtype=bool)
    for edge in bad_edges:
        edge_mask |= np.isin(cells, edge).sum(axis=1) == 2
    edge_cells = np.flatnonzero(edge_mask).tolist()
    ratios = [row["source_to_target_mass_ratio"] for row in attachments]
    return {"diagnostic_only":True,"geometry_accepted":False,"ml_training_allowed":False,
        "source_flesh":{"path":str(asset.resolve()),"sha256":hashlib.sha256(native.raw).hexdigest()},
        "rest_and_tets_exactly_match_native_usd":True,"particles":len(rest),"tetrahedra":len(cells),
        "rest_quality_minimum":float(q.min()),"rest_fat_quality_minimum":float(q[fat].min()),
        "native_fixed_particles":int(fixed.sum()),"fat_bad_vertex_attachments":attachments,"states":rows,
        "finite_bone_springs":len(bone_springs),
        "finite_hinge_bone_springs":int(hinge_springs.sum()),
        "finite_bone_spring_rest_radius_range_cm":[float(bone_radius.min()),float(bone_radius.max())] if len(bone_radius) else [],
        "finite_bone_spring_zero_rest_length_flags":zero[bone_springs].tolist(),
        "fat_point_triangle_springs":len(fat_springs),"fat_sliding_springs":int(sliding[fat_springs].sum()),
        "fat_bad_attachment_mass_ratio_percentiles":dict(zip(("min","median","p95","max"), np.percentile(ratios, [0,50,95,100]).tolist())) if ratios else {},
        "fat_nonmanifold_edges":bad_edges.tolist(),"inverted_tets_incident_to_those_edges":sorted(bad_tets.intersection(edge_cells)),
        "limits":"Counts and attachment diagnostics do not establish an acceptable rendered surface or an inversion-free constitutive model"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--collection", type=Path)
    args = parser.parse_args()
    asset = args.collection
    if asset is None:
        path = json.loads((args.directory/"coupled.json").read_text())["flesh"].split(".")[0]
        asset = Path(__file__).resolve().parents[1]/"integrations/unreal/MyoD1/Content"/(path[6:]+".uasset")
    result = analyze(args.directory, asset)
    (args.directory/"inversion-debug.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"rest_and_tets_exactly_match_native_usd":True,
        "states":[{k:v for k,v in row.items() if k not in ("cells","by_geometry")} for row in result["states"]]}, indent=2))


if __name__ == "__main__":
    main()
