"""Inspect signed native tet volumes before any render binding or ML inference."""

import json
import re
from pathlib import Path

import numpy as np
import unreal

from emil_tutorial_refined import DATA


def audit(directory="probe"):
    if directory not in ("probe", "ramped-probe", "headless-ramped-probe", "incompressible-fat-probe"):
        raise ValueError("Choose a completed native refined probe")
    folder = DATA / directory
    manifest = json.loads((folder / "cache.json").read_text(encoding="utf-8"))
    report = json.loads((folder / "dataset/report.json").read_text(encoding="utf-8"))
    if not report.get("ok") or not report.get("finished") or report.get("cancelled"):
        raise RuntimeError("Do not treat interrupted native samples as accepted states")
    geometry = json.loads((folder / "coupled.json").read_text(encoding="utf-8"))["native_audit"]["geometries"]
    offset, fat_first, fat_last = 0, None, None
    for row in geometry:
        if "Fat" in row["name"]:
            if fat_first is not None: raise RuntimeError("Expected one Fat volume")
            fat_first, fat_last = offset, offset + row["VertexCount"]
        offset += row["VertexCount"]
    if fat_first is None: raise RuntimeError("No Fat geometry in the audited native collection")
    unreal.load_module("ChaosCachingUSD")
    from pxr import Usd, Tf
    Tf.Type.FindByName("UEUsdGeomTetMesh")
    selected = manifest["training_usd"]
    stage = Usd.Stage.Open(selected["usd_path"])
    candidates = [p for p in stage.Traverse() if p.HasAttribute("tetVertexIndices") and p.HasAttribute("points")]
    if len(candidates) != 1: raise RuntimeError("Expected one native coupled tet mesh")
    prim = candidates[0]
    tet = np.asarray(prim.GetAttribute("tetVertexIndices").Get(), dtype=np.int32)
    points = prim.GetAttribute("points")
    times = points.GetTimeSamples()
    fat = ((tet >= fat_first) & (tet < fat_last)).all(axis=1)
    rows, baseline, inverted_masks = [], None, []
    for state in report["states"]:
        index = state["index"]
        vertices = np.asarray(points.Get(times[index]), dtype=np.float64)
        if len(vertices) != offset: raise RuntimeError("Native position count changed")
        edges = vertices[tet[:, 1:]] - vertices[tet[:, :1]]
        volume = np.einsum("ij,ij->i", np.cross(edges[:, 0], edges[:, 1]), edges[:, 2]) / 6.
        if not np.isfinite(volume).all(): raise RuntimeError("Nonfinite native tet volume")
        if baseline is None:
            if not (volume > 0).all():
                raise RuntimeError("The first probe state is not a strictly positive orientation reference")
            baseline = volume
        inverted = np.flatnonzero(fat & (volume <= 0))
        inverted_masks.append(volume <= 0)
        rows.append({"index": index, "angle_deg": state["angle_deg"], "activations": state["activations"],
                     "negative_or_zero_all": int((volume <= 0).sum()), "negative_or_zero_fat": len(inverted),
                     "minimum_fat_signed_volume_cm3": float(volume[fat].min()),
                     "minimum_fat_volume_ratio_to_first_pose": float((volume[fat]/baseline[fat]).min()),
                     "fat_inverted_tet_centers_cm": vertices[tet[inverted]].mean(axis=1).tolist()})
    # Export only corners involved in inverted tets. Native Dataflow exposes
    # individual float getters, while its string converter rejects float arrays.
    # A fully fixed inverted tet cannot be repaired by additional solver sweeps.
    pin_check = {"available": False}
    try:
        from emil_tutorial_diagnostics import _Snapshot
        union = np.any(inverted_masks, axis=0)
        corners = np.unique(tet[union])
        flesh = manifest["source_assets"]["flesh"]
        snapshot = _Snapshot(flesh, flesh.split(".", 1)[0].rsplit("/", 1)[0], "CachePinCornersV1")
        node, pin = snapshot.attribute("Vertices", "KinematicWeight", "FloatAttributeData")
        snapshot.size("vertex_count", node, pin)
        for index in corners:
            scalar = snapshot.graph.node("FGetFloatArrayElementDataflowNode", "Pin" + str(index), Index=int(index))
            snapshot.graph.wire(node, scalar, pin, "FloatArray")
            snapshot.emit("p" + str(index), scalar, "FloatValue")
        text, snapshot_path = snapshot.save()
        if int(text["vertex_count"]) != offset: raise RuntimeError("The native pin mask has an unexpected length")
        mask = np.zeros(offset)
        for index in corners: mask[index] = float(text["p" + str(index)])
        fixed = (mask[tet] >= .999).all(axis=1)
        pin_check = {"available": True, "checked_inverted_tets": int(union.sum()), "checked_vertices": len(corners),
                     "fully_fixed_in_inverted_union": int((fixed & union).sum()), "native_snapshot": snapshot_path}
        for row, inverted in zip(rows, inverted_masks):
            row["negative_or_zero_fully_fixed_tets"] = int((inverted & fixed).sum())
    except Exception as error:
        pin_check["error"] = str(error)
    result = {"source": selected, "native_tetrahedra": len(tet), "fat_tetrahedra": int(fat.sum()),
              "orientation_reference": "First completed probe pose; not an exported rest-volume Jacobian",
              "particle_positions_modified": False, "render_bindings_used": False, "ml_used": False,
              "kinematic_pin_audit": pin_check,
              "no_inverted_elements": all(row["negative_or_zero_all"] == 0 for row in rows), "states": rows}
    (folder / "tet-volume-audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return {k: value for k, value in result.items() if k != "source"} | {"source_usd": selected["usd_path"]}


if "REQUEST" in globals():
    RESULT = audit(REQUEST.get("directory", "probe"))
