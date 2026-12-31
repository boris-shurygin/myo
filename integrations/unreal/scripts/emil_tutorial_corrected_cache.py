"""Diagnostic corrected surface -> native GeometryCache -> native ML reader.

Reads completed native equilibria. Does not launch FEM, training or a
production teacher. The installed stock CPU embedding/exporter is bypassed.
"""

import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import unreal

from emil_tutorial_aligned import DATA, ROOT, BASE, write
from emil_tutorial_interactive_assets import editor_only, file_record
from emil_tutorial_ml import _NativeTrainingAPI, _model
from emil_native_geometry_cache import write_cache, sample_ground_truth, require_cpu_mesh_buffers

sys.path.insert(0, str(DATA.parents[4]))
from scripts.analyze_emil_surface_bindings import extract_bindings
from scripts.emil_surface_embedding import embedded_surface
from scripts.emil_cache_correspondence import match_imported_vertices, to_imported_positions

CASES = {"PaintedAttachments049":"painted-attachments-049", "PaintedBicepsDeep":"painted-biceps-deep"}
SOURCES = {"Fat":"SK_RightFatV1", "Muscles":"SK_RightMusclesClosed", "Skin":"SK_RightSkinImportedV2"}


def input_record(path):
    with path.open("rb") as stream:
        value = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path":str(path), "sha256":value, "size_bytes":path.stat().st_size}


def render_arrays(mesh):
    require_cpu_mesh_buffers()
    dynamic = unreal.DynamicMesh()
    _, outcome = unreal.GeometryScript_AssetUtils.copy_mesh_from_skeletal_mesh(mesh, dynamic,
        unreal.GeometryScriptCopyMeshFromAssetOptions(apply_build_settings=False),
        unreal.GeometryScriptMeshReadLOD(lod_type=unreal.GeometryScriptLODType.RENDER_DATA, lod_index=0))
    if outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
        raise RuntimeError("Cannot read the native render LOD")
    _, points, vgaps = dynamic.get_all_vertex_positions(False)
    _, faces, fgaps = dynamic.get_all_triangle_indices(False)
    if vgaps or fgaps:
        raise RuntimeError("Native render LOD has index gaps")
    return (np.asarray([p.to_tuple() for p in points.convert_vector_list_to_array()], dtype=np.float32),
            np.asarray([f.to_tuple() for f in faces.convert_triangle_list_to_array()], dtype=np.int32))


def fixed_skin_fallback(mesh, points, rig):
    """Prove mask-zero shoulder-cut vertices use only unchanged bones."""
    if rig["mapping"]["changed_local_tracks"] != ["ulna_r"]:
        raise RuntimeError("Revalidate unbound skin for a different rig motion")
    source = unreal.DynamicMesh()
    _, outcome = unreal.GeometryScript_AssetUtils.copy_mesh_from_skeletal_mesh(mesh, source,
        unreal.GeometryScriptCopyMeshFromAssetOptions(apply_build_settings=False),
        unreal.GeometryScriptMeshReadLOD(lod_type=unreal.GeometryScriptLODType.SOURCE_MODEL, lod_index=0))
    if outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
        raise RuntimeError("Cannot verify the unbound skin's source weights")
    _, values, gaps = source.get_all_vertex_positions(False)
    if gaps:
        raise RuntimeError("The source skin has vertex gaps")
    source_points = np.asarray([p.to_tuple() for p in values.convert_vector_list_to_array()], dtype=np.float32)
    wanted = {tuple(p) for p in points}
    _, info = unreal.GeometryScript_BoneWeights.get_all_bones_info(source)
    names = {b.index:str(b.name) for b in info}
    parent = {b["name"]:b["parent"] for b in rig["reference"]}
    seen, influenced = set(), set()
    for i, point in enumerate(source_points):
        key = tuple(point)
        if key not in wanted:
            continue
        _, weights, valid = source.get_vertex_bone_weights(i)
        active = [names[w.bone_index] for w in weights if w.weight > 0]
        if not valid or not active:
            raise RuntimeError("The unbound source skin has no bone weights")
        for name in active:
            ancestor = name
            while ancestor != "None":
                if ancestor == "ulna_r":
                    raise RuntimeError("Unbound moving skin needs native skinning, not a rest fallback")
                ancestor = parent[ancestor]
        seen.add(key)
        influenced.update(active)
    if seen != wanted:
        raise RuntimeError("An unbound skin point has no exact weighted source counterpart")
    return {"mask_zero_render_rows":len(points), "unique_source_points":len(wanted),
        "bone_names":sorted(influenced), "all_influences_fixed_in_this_rig":True,
        "fallback":"Unchanged native skinning on the fixed shoulder cut"}


def probe(request):
    editor_only()
    case, role = request.get("case", "PaintedAttachments049"), request.get("role", "Fat")
    if case not in CASES or role not in SOURCES:
        raise RuntimeError("Choose an owned completed native case and tissue role")
    directory = DATA/"attachments-v5"/CASES[case]
    report = json.loads((directory/"dataset/report.json").read_text())
    if not report.get("finished") or not report.get("ok"):
        raise RuntimeError("A completed successful native recording is required")
    index = request.get("indices", [1, len(report["states"])-1])
    if (len(index) != 2 or any(type(i) is not int or not 0 <= i < len(report["states"]) for i in index)
            or index[0] == index[1]):
        raise RuntimeError("This transport probe uses two distinct accepted states")
    revision = request.get("muscle_binding_revision", "v2")
    if revision not in ("v1", "v2"):
        raise RuntimeError("Choose a recorded muscle binding revision")
    output = DATA/"corrected-cache-v5"/CASES[case]/(role.lower()+("-v2" if role=="Muscles" and revision=="v2" else ""))
    output.mkdir(parents=True, exist_ok=True)
    inputs = {name:input_record(path) for name, path in {
        "particles":directory/"native-particles.npz", "report":directory/"dataset/report.json",
        "binding_manifest":DATA/"renderer-v5"/CASES[case]/"coupled.json"}.items()}
    if role == "Skin":
        inputs["rig"] = input_record(directory/"rig.json")
    if role == "Muscles" and revision == "v2":
        inputs["muscle_repair"] = input_record(DATA/"renderer-v5/muscles-own-volume-v2/repair.json")
    manifest_path = output/"probe.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        asset = unreal.load_asset(existing["cache"]["asset"])
        if (existing["indices"] != index or existing.get("inputs") != inputs
                or file_record(asset) != existing["cache"]["record"]
                or any(file_record(unreal.load_asset(p)) != v for p,v in existing["source_meshes"].items())):
            raise RuntimeError("The existing corrected cache proof changed")
        with np.load(output/"native-ground-truth-check.npz") as archive:
            expected = archive["expected"]
        native_output = {}
        mesh = unreal.load_asset(next(p for p in existing["source_meshes"] if "/InteractiveV1/" in p))
        sampled = sample_ground_truth(asset, mesh, range(len(expected)), existing["native_ground_truth_vertices"], native_output)
        error = float(np.linalg.norm(sampled-expected, axis=2).max())
        if not np.isfinite(sampled).all() or error > existing["error_limit_cm"]:
            raise RuntimeError("The reused cache no longer passes native ground-truth decoding")
        existing.update(native_output=native_output, maximum_native_mapped_error_cm=error)
        write(output, "probe.json", existing)
        return dict(existing, reused_verified_probe=True)
    raw_mesh = unreal.load_asset(BASE+"/"+SOURCES[role])
    model_asset = unreal.load_asset(BASE+f"/InteractiveV1/ML/MLD_ImportMap{role}V1")
    model = _model(model_asset)
    target_mesh = model.get_editor_property("skeletal_mesh")
    api = _NativeTrainingAPI()
    native_map = np.asarray([int(v) for v in re.findall(r"-?\d+", api.property_text(model, "VertexMap", 8000000))], dtype=np.int32)
    records = {mesh.get_path_name():file_record(mesh) for mesh in (raw_mesh, target_mesh)}
    render, faces = render_arrays(raw_mesh)
    imported, imported_faces = render_arrays(target_mesh)
    correspondence = match_imported_vertices(render, faces, imported, imported_faces, native_map)
    base_count = int(native_map.max()+1)
    with np.load(directory/"native-particles.npz") as archive:
        rest, cells, positions = archive["rest"], archive["tet"], archive["positions"][index]
    render_info = json.loads((DATA/"renderer-v5"/CASES[case]/"coupled.json").read_text())
    physical = Path(render_info["flesh_record"]["path"])
    if hashlib.sha256(physical.read_bytes()).hexdigest() != render_info["flesh_record"]["sha256"]:
        raise RuntimeError("The verified renderer binding collection changed")
    bound, fallback = np.ones(len(render), dtype=bool), None
    if role == "Muscles":
        repair_dir = DATA/("renderer-v5/muscles-own-volume-"+revision)
        repair = json.loads((repair_dir/"repair.json").read_text())
        digest = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
        if (digest(rest) != repair["rest_sha256"] or digest(cells) != repair["tetrahedra_sha256"]
                or file_record(raw_mesh)["sha256"] != repair["source_mesh_sha256"]):
            raise RuntimeError("The own-volume muscle bindings belong to another source")
        with np.load(repair["bindings_npz"]) as archive:
            parents, weights, offsets = [archive[k] for k in ("parents", "weights", "offsets")]
    else:
        extract_bindings(physical, len(render), output)
        with np.load(output/"native-fat-bindings.npz") as archive:
            parents, weights, offsets = [archive[k] for k in ("parents", "weights", "offsets")]
            mask = archive["mask"]
        if not np.isin(mask, [0,1]).all():
            raise RuntimeError("Expected the inspected binary native binding mask")
        bound = mask == 1
        if not bound.all():
            if role != "Skin":
                raise RuntimeError("The complete Fat surface must be bound")
            fallback = fixed_skin_fallback(raw_mesh, render[~bound], json.loads((directory/"rig.json").read_text()))
        groups = render_info["native_audit"]["geometries"]
        first = sum(g["VertexCount"] for g in groups[:-1])
        last = first + groups[-1]["VertexCount"]
        if "Fat" not in groups[-1]["name"] or not ((parents == -1) | ((parents >= first) & (parents < last))).all():
            raise RuntimeError("Fat/Skin labels must use only the Fat volume")
    if np.linalg.norm(embedded_surface(rest.astype(float), rest.astype(float), parents[bound], weights[bound], offsets[bound])-render[bound], axis=1).max() > 5e-5:
        raise RuntimeError("The selected binding table does not reconstruct the source render mesh")
    labels = []
    for p in positions:
        surface = render.copy()
        surface[bound] = embedded_surface(rest.astype(float), p.astype(float), parents[bound], weights[bound], offsets[bound])
        labels.append(to_imported_positions(surface, correspondence))
    labels = np.asarray([labels[0], labels[1], labels[1]], dtype=np.float32)
    expanded = labels[:, native_map]
    template = unreal.load_asset(ROOT+"/RendererV5/CacheTransportProbe/GC_CorrectedNativeWriter")
    target = ROOT+f"/CorrectedCacheV5/{case}/GC_{role}TransportProbe"+("V2" if role=="Muscles" and revision=="v2" else "")
    precision = .0005
    cache, cache_record = write_cache(template, target_mesh, expanded, base_count, target, precision)
    native_output = {}
    sampled = sample_ground_truth(cache, target_mesh, range(len(labels)), base_count, native_output)
    error = np.linalg.norm(sampled-labels, axis=2)
    limit = 2*precision+5e-5
    if not np.isfinite(sampled).all() or error.max() > limit:
        raise RuntimeError("Native source-ID mapped ground truth differs from corrected labels")
    for path, before in records.items():
        if file_record(unreal.load_asset(path)) != before:
            raise RuntimeError("Writing a corrected cache modified an input mesh")
    if any(input_record(Path(value["path"])) != value for value in inputs.values()):
        raise RuntimeError("Writing a corrected cache modified a native input checkpoint")
    np.savez_compressed(output/"native-ground-truth-check.npz", expected=labels, native=sampled,
                        source_to_import=correspondence, native_vertex_map=native_map)
    return write(output, "probe.json", {"case":case, "role":role, "indices":index, "cache":cache_record,
        "muscle_binding_revision":revision if role=="Muscles" else None,
        "source_meshes":records, "inputs":inputs, "source_native_recording":str(directory/"dataset/report.json"),
        "source_binding_collection":render_info["flesh_record"], "native_ground_truth_vertices":base_count,
        "native_frames":len(labels), "maximum_native_mapped_error_cm":float(error.max()),
        "native_output":native_output,
        "fixed_skin_fallback":fallback,
        "error_limit_cm":limit, "native_mapping_function":"UMLDeformerGeomCacheModel::SampleGroundTruthPositionsAtFrame",
        "source_geometry_and_winding_exact":True, "input_meshes_unchanged":True, "source_physics_changed":False,
        "fem_rerun":False, "diagnostic_only":True, "production_teacher":False, "ml_training_started":False})


if "REQUEST" in globals():
    RESULT = probe(REQUEST)
