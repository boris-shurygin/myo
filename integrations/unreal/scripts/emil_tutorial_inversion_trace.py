"""Read inversion onset from an existing native USD stream; no FEM or edits."""

import json
import math
from pathlib import Path
import sys

import numpy as np
import unreal

from emil_tutorial_aligned import DATA


def trace(case):
    if case not in ("attachments-bound", "NoDynamicSprings", "FatSliding", "NoSOR",
                    "attachments-v5/vector-frontier", "attachments-v5/bulk-049", "attachments-v5/source-guided",
                    "attachments-v5/source-guided-neo", "attachments-v5/source-guided-rest",
                    "attachments-v5/source-guided-rest-03", "attachments-v5/source-guided-neo-03",
                    "attachments-v5/source-guided-free", "attachments-v5/source-guided-free-049",
                    "attachments-v5/vector-rest-neo", "attachments-v5/painted-attachments-049",
                    "attachments-v5/painted-biceps-active", "attachments-v5/painted-biceps-sor19",
                    "attachments-v5/painted-biceps-batch", "attachments-v5/painted-biceps-deep"):
        raise RuntimeError("Not an owned fixed-hinge diagnostic")
    directory = DATA / case
    manifest = json.loads((directory / "cache.json").read_text())
    audit = json.loads((directory / "inversion-debug.json").read_text())
    rig = json.loads((directory / "rig.json").read_text())
    sys.path.insert(0, str(DATA.parents[4]))
    from scripts.analyze_emil_inversions import NativeCollection
    from scripts.analyze_emil_surface_bindings import volumes
    native = NativeCollection(audit["source_flesh"]["path"])
    bones = native.read("Vertices", "BoneIndices", 37, dtype="<i4", nested=True)
    weights = native.read("Vertices", "BoneWeights", 38, nested=True)
    fixed = native.read("Vertices", "KinematicWeight", 9).ravel() == 1
    unreal.load_module("ChaosCachingUSD")
    from pxr import Usd, Tf
    Tf.Type.FindByName("UEUsdGeomTetMesh")
    stage = Usd.Stage.Open(manifest["native_recording"]["usd_path"])
    prim = next(p for p in stage.Traverse() if p.HasAttribute("tetVertexIndices"))
    attr = prim.GetAttribute("points")
    rest = np.asarray(attr.Get(Usd.TimeCode.Default()), dtype=np.float64)
    cells = np.asarray(prim.GetAttribute("tetVertexIndices").Get(), dtype=np.intp)
    if not np.array_equal(rest, native.read("Vertices", "Vertex", 1, 3)):
        raise RuntimeError("The raw USD stream has different native rest positions")
    reference_volume = volumes(rest, cells)
    if (reference_volume <= 0).any():
        raise RuntimeError("The raw USD stream has invalid rest cell volumes")
    topology = json.loads((directory/"coupled.json").read_text())["native_audit"]["geometries"]
    group = np.searchsorted(np.cumsum([g["VertexCount"] for g in topology]), np.arange(len(rest)), side="right")
    fat = (group[cells] == 30).all(1)
    mapping = rig["mapping"]
    axis, hinge = np.asarray(mapping["hinge_axis_world"]), np.asarray(mapping["hinge_position_cm"])
    moving = {"ulna_r"}
    while True:
        more = {b["name"] for b in rig["reference"] if b["parent"] in moving}-moving
        if not more:
            break
        moving.update(more)
    candidates = np.array([i for i in np.flatnonzero(fixed) if len(weights[i])
        and sum(w for b,w in zip(bones[i],weights[i]) if rig["reference"][b]["name"] in moving)
            /sum(weights[i]) > 1-1e-6],dtype=np.intp)
    if not len(candidates):
        raise RuntimeError("No rigid forearm marker under this bench's actual bone weights")
    vectors = rest[candidates] - hinge
    vectors -= (vectors @ axis)[:, None] * axis
    chosen = candidates[np.argmax(np.linalg.norm(vectors, axis=1))]
    before = rest[chosen] - hinge
    before -= np.dot(before, axis)*axis
    times, angles, jacobians = attr.GetTimeSamples(), [], []
    for time in times:
        points = np.asarray(attr.Get(time), dtype=np.float64)
        vector = points[chosen] - hinge
        vector -= np.dot(vector, axis)*axis
        angle = math.atan2(np.dot(axis, np.cross(before, vector)), np.dot(before, vector))
        angles.append(math.degrees(angle+mapping["rest_flexion_rad"]))
        jacobians.append(volumes(points, cells)/reference_volume)
    all_values = np.asarray(jacobians)
    ids = np.flatnonzero((all_values <= 0).any(0))
    values = all_values[:, ids]
    counts = (all_values <= 0).sum(1)
    fat_counts = (all_values[:, fat] <= 0).sum(1)
    np.savez_compressed(directory/"native-inversion-trace.npz", times=times, angle_deg=angles,
                        tet_ids=ids, J=values, inverted_all=counts, inverted_fat=fat_counts,
                        minimum_J=all_values.min(1), minimum_fat_J=all_values[:, fat].min(1))
    final_fat = {cell["tet"] for cell in audit["states"][-1]["cells"] if cell["geometry"] == 30}
    rows, transient_rows = [], []
    for column, cell in enumerate(ids):
        if not fat[cell]:
            continue
        first = int(np.flatnonzero(values[:, column] <= 0)[0])
        static = first >= 3 and np.ptp(angles[first-3:first+1]) < .001
        row = {"tet":int(cell),"first_negative_sample":first,"first_negative_angle_deg":angles[first],
                     "first_negative_while_angle_static":bool(static),"first_J":float(values[first, column]),
                     "final_J":float(values[-1, column])}
        (rows if cell in final_fat else transient_rows).append(row)
    result = {"diagnostic_only":True,"fem_rerun":False,"raw_native_samples":len(times),
        "tracked_trajectory_union_cells":len(ids),"bone_angle_marker_vertex":int(chosen),
        "maximum_inverted_all":int(counts.max()),"maximum_inverted_fat":int(fat_counts.max()),
        "minimum_trajectory_J":float(all_values.min()),"minimum_trajectory_fat_J":float(all_values[:,fat].min()),
        "samples_with_inversions":int((counts>0).sum()),
        "final_bad_fat_cells":rows,"other_transient_bad_fat_cells":transient_rows,
        "scope":"All tetrahedra at every saved raw native sample, including motion and settling"}
    (directory/"inversion-onset.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if "REQUEST" in globals():
    RESULT = trace(REQUEST.get("case", "attachments-bound"))
