"""Reproducible own-component muscle render bindings; no FEM or anatomy edit."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import unreal

from emil_tutorial_aligned import DATA, BASE, write
from emil_tutorial_interactive_assets import editor_only, file_record
from emil_tutorial_corrected_cache import render_arrays

sys.path.insert(0, str(DATA.parents[4]))
from scripts.analyze_emil_inversions import NativeCollection
from scripts.analyze_emil_surface_bindings import extract_bindings
from scripts.emil_muscle_bindings import surface_geometry_membership, rebind_owned_vertices, gpu_parent_indices
from scripts.emil_surface_embedding import embedded_surface


def prepare():
    editor_only()
    directory = DATA/"renderer-v5/muscles-own-volume-v2"
    directory.mkdir(parents=True, exist_ok=True)
    source = json.loads((DATA/"renderer-v5/painted-attachments-049/coupled.json").read_text())
    asset = unreal.load_asset(source["flesh"])
    if file_record(asset) != source["flesh_record"]:
        raise RuntimeError("The verified muscle render collection changed")
    mesh = unreal.load_asset(BASE+"/SK_RightMusclesClosed")
    mesh_record = file_record(mesh)
    prior = json.loads((DATA/"renderer-v5/muscles-own-volume-v1/repair.json").read_text())
    if prior["source_mesh_sha256"] != mesh_record["sha256"]:
        raise RuntimeError("The frozen native render export belongs to another source")
    with np.load(prior["render_npz"]) as archive:
        render, faces = archive["points"], archive["faces"]
    native = NativeCollection(Path(source["flesh_record"]["path"]))
    rest = native.read("Vertices", "Vertex", 1, 3)
    cells = native.read("Tetrahedral", "Tetrahedron", 33, 4, "<i4")
    with np.load(DATA/"attachments-v5/painted-attachments-049/native-particles.npz") as archive:
        native_faces = archive["faces"]
        if not np.array_equal(archive["rest"], rest) or not np.array_equal(archive["tet"], cells):
            raise RuntimeError("The native particle topology differs from the frozen source")
    raw_dir = directory/"original-native-arrays"
    raw_dir.mkdir(exist_ok=True)
    extract_bindings(native.path, len(render), raw_dir)
    with np.load(raw_dir/"native-fat-bindings.npz") as archive:
        original = {k:archive[k] for k in ("parents", "weights", "offsets")}
        if not (archive["mask"] == 1).all():
            raise RuntimeError("A source muscle render vertex is unbound")
    counts = [g["VertexCount"] for g in source["native_audit"]["geometries"]]
    expected, bounds_errors = surface_geometry_membership(render, faces, rest, counts)
    vertex_geometry = np.searchsorted(np.cumsum(counts), np.arange(len(rest)), side="right")
    digest = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
    repair_file = directory/"repair.json"
    if repair_file.exists():
        info = json.loads(repair_file.read_text())
        if (info["rest_sha256"] != digest(rest) or info["tetrahedra_sha256"] != digest(cells)
                or info["source_mesh_sha256"] != mesh_record["sha256"]
                or any(info["original_"+k+"_sha256"] != digest(v) for k,v in original.items())):
            raise RuntimeError("The existing own-volume muscle checkpoint changed")
        with np.load(info["bindings_npz"]) as archive:
            parents, weights, offsets = [archive[k] for k in ("parents", "weights", "offsets")]
        valid = parents >= 0
        if not (vertex_geometry[np.maximum(parents, 0)][valid] == np.broadcast_to(expected[:, None], parents.shape)[valid]).all():
            raise RuntimeError("The existing repair still references another muscle")
        error = np.linalg.norm(embedded_surface(rest.astype(float), rest.astype(float), parents, weights, offsets)-render, axis=1).max()
        if error > 5e-5:
            raise RuntimeError("The existing repair changes source rest positions")
        gpu_parent_indices(original["parents"], parents)
        return dict(info, reused_verified_repair=True, rest_recheck_error_cm=float(error))
    p, w, o, selected, changes = rebind_owned_vertices(rest.astype(float), cells, native_faces,
        render, original["parents"], original["weights"], original["offsets"], expected, vertex_geometry,
        available_particles=np.unique(original["parents"][original["parents"]>=0]))
    gpu_parents, gpu_particles = gpu_parent_indices(original["parents"], p)
    error = np.linalg.norm(embedded_surface(rest.astype(float), rest.astype(float), p, w, o)-render, axis=1).max()
    if error > 5e-5:
        raise RuntimeError("Own-volume bindings failed to preserve the source mesh")
    bindings_path, render_path = directory/"bindings.npz", directory/"render.npz"
    np.savez_compressed(bindings_path, parents=p, weights=w, offsets=o, selected=selected,
                        gpu_parents=gpu_parents, gpu_particles=gpu_particles)
    np.savez_compressed(render_path, points=render, faces=faces)
    return write(directory, "repair.json", {"source_mesh":mesh.get_path_name().split(".")[0],
        "source_mesh_sha256":mesh_record["sha256"], "render_vertices":len(render),
        "changed_render_rows":int(selected.sum()), "changed_unique_points":len(changes),
        "cross_tissue_rows_after":0, "rest_max_error_cm":float(error),
        "rest_sha256":digest(rest), "tetrahedra_sha256":digest(cells),
        **{"original_"+k+"_sha256":digest(v) for k,v in original.items()},
        "bindings_npz":str(bindings_path), "render_npz":str(render_path), "changes":changes,
        "gpu_particle_count":len(gpu_particles), "gpu_parent_mapping":"Native sorted condensation of unchanged original parents",
        "maximum_projection_distance_cm":max(c["rest_projection_distance_cm"] for c in changes),
        "maximum_component_bounds_error_cm":float(bounds_errors.max()),
        "native_physical_arrays_changed":False, "geometry_accepted":False, "ml_training_allowed":False})


if "REQUEST" in globals():
    RESULT = prepare()
