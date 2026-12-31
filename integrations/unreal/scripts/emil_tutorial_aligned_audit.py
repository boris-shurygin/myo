"""Audit native tet Jacobians against the USD's actual undeformed rest mesh."""

import json
import importlib

import numpy as np
import unreal

import emil_tutorial_aligned
importlib.reload(emil_tutorial_aligned)
from emil_tutorial_aligned import locations, write


def signed_volumes(points, tetrahedra):
    edges = points[tetrahedra[:, 1:]] - points[tetrahedra[:, :1]]
    return np.einsum("ij,ij->i", np.cross(edges[:, 0], edges[:, 1]), edges[:, 2]) / 6.


def audit(mode="passive"):
    root, directory, _ = locations(mode)
    report = json.loads((directory / "dataset/report.json").read_text())
    manifest = json.loads((directory / "cache.json").read_text())
    topology = json.loads((directory / "coupled.json").read_text())["native_audit"]
    if not report.get("finished") or not report.get("ok") or report.get("cancelled"):
        raise RuntimeError("An incomplete native probe is not a finished geometry validation")
    if report.get("native_driver_compatible") is not True:
        raise RuntimeError("The native probe has no verified compatible skeletal driver")
    unreal.load_module("ChaosCachingUSD")
    from pxr import Usd, Tf
    Tf.Type.FindByName("UEUsdGeomTetMesh")
    stage = Usd.Stage.Open(manifest["training_usd"]["usd_path"])
    prims = [p for p in stage.Traverse() if p.HasAttribute("tetVertexIndices") and p.HasAttribute("points")]
    if len(prims) != 1:
        raise RuntimeError("Expected one native coupled tet mesh")
    tet = np.asarray(prims[0].GetAttribute("tetVertexIndices").Get(), dtype=np.intp)
    attr = prims[0].GetAttribute("points")
    rest = np.asarray(attr.Get(Usd.TimeCode.Default()), dtype=np.float64)
    if rest.shape != (topology["counts"]["Vertices"], 3):
        raise RuntimeError("The native USD omitted the undeformed rest-particle positions")
    rest_volumes = signed_volumes(rest, tet)
    if not np.isfinite(rest_volumes).all() or (rest_volumes <= 0).any():
        raise RuntimeError("Invalid signed orientation in the actual native rest mesh")
    ranges, offset = [], 0
    for geometry in topology["geometries"]:
        end = offset + geometry["VertexCount"]
        ranges.append((geometry["name"], ((tet >= offset) & (tet < end)).all(axis=1)))
        offset = end
    times = attr.GetTimeSamples()
    rows, masks, first_positions = [], [], None
    for state, time in zip(report["states"], times):
        positions = np.asarray(attr.Get(time), dtype=np.float64)
        if first_positions is None:
            first_positions = positions.copy()
        displacement = float(np.linalg.norm(positions-first_positions, axis=1).max())
        volumes = signed_volumes(positions, tet)
        if not np.isfinite(volumes).all():
            raise RuntimeError("Nonfinite native tet volume")
        inverted = volumes <= 0
        masks.append(inverted)
        groups = [{"name":name, "tetrahedra":int(mask.sum()),
                   "inverted":int((mask & inverted).sum()),
                   "minimum_J":float((volumes[mask] / rest_volumes[mask]).min())}
                  for name, mask in ranges]
        rows.append({"index":state["index"], "angle_deg":state["angle_deg"],
            "actual_angle_deg":state["actual_angle_deg"], "activations":state["activations"],
            "max_particle_displacement_vs_first_cm":displacement,
            "inverted_all":int(inverted.sum()),
            "inverted_fat":sum(g["inverted"] for g in groups if "Fat" in g["name"]),
            "minimum_J":float((volumes / rest_volumes).min()), "geometries":groups})
    if len(rows) != len(report["states"]):
        raise RuntimeError("The selected USD has fewer frames than completed native probe states")
    if any(abs(row["angle_deg"]-rows[0]["angle_deg"]) > 10
           and row["max_particle_displacement_vs_first_cm"] < 1 for row in rows):
        raise RuntimeError("Bones moved but native tissue particles did not follow; reject this probe")
    union = np.any(masks, axis=0)
    corners = np.unique(tet[union])
    pins = {"available":False, "inverted_union_tets":int(union.sum()), "corners":len(corners)}
    if len(corners) <= 1500:
        from emil_tutorial_diagnostics import _Snapshot
        snapshot = _Snapshot(manifest["source_assets"]["flesh"], root, "InvertedCornerPins")
        node, pin = snapshot.attribute("Vertices", "KinematicWeight", "FloatAttributeData")
        for index in corners:
            scalar = snapshot.graph.node("FGetFloatArrayElementDataflowNode", "Pin"+str(index), Index=int(index))
            snapshot.graph.wire(node, scalar, pin, "FloatArray")
            snapshot.emit("p"+str(index), scalar, "FloatValue")
        if len(corners):
            values, asset = snapshot.save()
            fixed = np.zeros(len(rest), dtype=bool)
            for index in corners:
                fixed[index] = float(values["p"+str(index)]) == 1.
            fixed_tets = fixed[tet].all(axis=1)
            pins.update(available=True, diagnostic=asset,
                        fully_fixed_inverted_union=int((union & fixed_tets).sum()))
            from emil_tutorial_interactive_assets import file_record
            selected = np.unique(tet[union & fixed_tets]).tolist()
            write(directory, "incompatible-attachment-selection.json", {
                "source_flesh":manifest["source_assets"]["flesh"],
                "source_flesh_record":file_record(unreal.load_asset(manifest["source_assets"]["flesh"])),
                "selection":"Pinned corners of measured fully fixed inverted tetrahedra; diagnostic selection only",
                "native_original_vertices":len(rest), "native_original_pinned":topology["pinned_particles"],
                "fully_fixed_inverted_union":int((union & fixed_tets).sum()),
                "selected_vertices":selected, "selected_count":len(selected)})
            for row, mask in zip(rows, masks):
                row["fully_fixed_inverted_tets"] = int((mask & fixed_tets).sum())
        else:
            pins.update(available=True, fully_fixed_inverted_union=0)
    result = {"mode":mode, "source_usd":manifest["training_usd"],
        "diagnostic_only":True, "geometry_accepted":False, "ml_training_allowed":False,
        "native_drive_valid":True,
        "particles":len(rest), "tetrahedra":len(tet), "geometry_groups":len(ranges),
        "orientation_reference":"Native USD default points authored by WriteTetMesh from the actual rest collection",
        "rest_inverted_tets":0, "particle_positions_modified":False,
        "render_bindings_used":False, "ml_used":False, "kinematic_pin_audit":pins,
        "no_inverted_elements":not bool(union.any()), "states":rows}
    write(directory, "tet-volume-audit.json", result)
    return {key:value for key,value in result.items() if key != "source_usd"}


if "REQUEST" in globals():
    RESULT = audit(REQUEST.get("mode", "passive"))
