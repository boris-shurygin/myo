"""Select recorded native equilibria for the angle/three-activation dataset.

This is an offline USD operation. Particle positions and all other sampled
attributes are copied verbatim; only the selected sample clock changes.
"""

import hashlib
import json
import math
from pathlib import Path
import struct


PROJECT = Path(__file__).resolve().parents[3]
CONTENT = PROJECT / "integrations/unreal/MyoD1/Content"
ROOT = "/Game/Generated/EmilTutorialRight/InteractiveV1"
LEVEL = ROOT + "/L_RightInteractiveDataset"
DATA = PROJECT / "data/epic/emil/tutorial-right/interactive"
MANIFEST = DATA / "cache.json"
ROLES = ("Muscles", "Fat", "Skin")
BOUNDARY_MATCH_CM = .01


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export_times(count):
    """Match the stock exporter's float32 CurrentTime += float32(1/30)."""
    f32 = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]
    result, current, step = [], f32(0.), f32(1. / 30.)
    for _ in range(count):
        result.append(current)
        current = f32(current + step)
    return result


def export_layout(state_count):
    """Add only enough exact holds to survive the native float interval count."""
    f32 = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]
    requested, count = state_count + 1, state_count + 2
    while True:
        times = export_times(count)
        intervals = int(f32(f32(times[-1]-times[0]) / f32(1/30)))
        if intervals >= requested:
            return times, intervals
        count += 1


def _states(report, expected_solver_timing=(5, 100)):
    if (not report.get("finished") or not report.get("ok") or report.get("cancelled")
            or report.get("error") or report.get("failure")):
        raise RuntimeError("Only a completed successful native recording may be selected")
    solver = report["solver"]
    if (report.get("native_driver_compatible") is False
            or tuple(expected_solver_timing) == (5,20) and report.get("native_driver_compatible") is not True):
        raise RuntimeError("The native tissue driver was not confirmed compatible")
    if ((solver.get("substeps"), solver.get("iterations")) != tuple(expected_solver_timing)
            or solver.get("quasistatic") is not True or solver.get("curve_override") is not True):
        raise RuntimeError("Unexpected recorded native quasistatic solver timing: " + str(expected_solver_timing))
    if (report.get("check_interval_gs_sweeps") != 1000
            or float(report.get("drift_threshold_cm", math.inf)) != .005):
        raise RuntimeError("Expected strict 1000-sweep/0.005cm convergence checks")
    states = report["states"]
    if not isinstance(states, list) or not states:
        raise RuntimeError("Expected an ordered nonempty native state list")
    result = []
    for index, state in enumerate(states):
        if type(state.get("index")) is not int or state["index"] != index or state.get("converged") is not True:
            raise RuntimeError("Native states must be consecutively indexed and converged")
        angle = float(state["angle_deg"])
        activation = list(map(float, state["activations"]))
        if (not math.isfinite(angle) or not 0 <= angle <= 180 or len(activation) != 3
                or any(not math.isfinite(a) or not 0 <= a <= 1 for a in activation)):
            raise RuntimeError("Invalid physical angle/three-activation label")
        sweeps = state["gs_sweeps"]
        drift = float(state["max_drift_1000_sweeps_cm"])
        if (type(sweeps) is not int or sweeps < 4000 or sweeps % 1000
                or sweeps > report["budget_gs_sweeps"] or not 0 <= drift < .005):
            raise RuntimeError("Reported state did not pass the strict native convergence budget")
        if abs(float(state["animation_time_s"]) - index / 30.) > 1e-5:
            raise RuntimeError("Reported state order differs from its authored animation frame")
        actual = state.get("actual_curves")
        if actual is not None and (len(actual) != 3 or any(
                not math.isfinite(float(a)) or abs(float(a)-b) > 1e-4 for a, b in zip(actual, activation))):
            raise RuntimeError("Native curve readback differs from the authored activation label")
        if "plan" in report and (report["plan"][index]["angle_deg"] != state["angle_deg"]
                or report["plan"][index]["activations"] != state["activations"]):
            raise RuntimeError("Recorded state differs from the authored training plan")
        boundary = Path(state["boundary_file"])
        if not boundary.is_absolute() or not boundary.is_file():
            raise RuntimeError("Accepted native boundary must be an existing absolute file")
        result.append({"index": index, "angle_deg": angle, "activations": activation,
            "boundary_file": str(boundary.resolve()), "boundary_sha256": _digest(boundary),
            "reported_gs_sweeps": sweeps, "reported_max_drift_cm": drift})
        window = state.get("source_sample_window")
        if window is None:
            frames, start = state.get("report_frame_window"), report.get("record_start_report_frame")
            if (not isinstance(frames, list) or len(frames) != 2
                    or any(type(i) is not int for i in frames) or frames[1] < frames[0]
                    or type(start) is not int or frames[0] <= start):
                raise RuntimeError("Native selection requires the reported recording/settling frame window")
            # Start() is issued in one callback, then the next game frame is
            # the nominal first recorded sample. This offset is not assumed
            # exact: independent cache/publication callbacks get +/-3 samples.
            nominal = [i-start-1 for i in frames]
            window = [max(0, nominal[0]-3), nominal[1]+3]
            result[-1].update(report_frame_window=frames, record_start_report_frame=start,
                             nominal_accepted_source_index=nominal[1], publication_allowance_samples=3)
        if window is not None:
            if (not isinstance(window, list) or len(window) != 2
                    or any(type(i) is not int or i < 0 for i in window) or window[1] < window[0]):
                raise RuntimeError("Invalid reported native source-sample window")
            result[-1]["source_sample_window"] = window
    if "plan" in report and len(report["plan"]) != len(result):
        raise RuntimeError("Native recording did not finish every authored training state")
    return result


def _boundary(path, count):
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(values, list) or len(values) != count
            or any(not isinstance(p, list) or len(p) != 3
                   or any(not math.isfinite(float(c)) for c in p) for p in values)):
        raise RuntimeError("Accepted procedural boundary differs from native face-corner topology")
    return values


def _error(values, other, indices, boundary=False):
    import numpy as np
    positions = np.asarray(values, dtype=np.float64)
    other = np.asarray(other, dtype=np.float64)
    indices = np.asarray(indices, dtype=np.intp)
    difference = positions[indices] - (other if boundary else other[indices])
    distances = np.linalg.norm(difference, axis=1)
    if not np.all(np.isfinite(distances)):
        raise RuntimeError("Non-finite native boundary difference")
    maximum = float(np.max(distances))
    # math.dist uses a compensated/scaled norm. Preserve its decision exactly
    # at either strict acceptance boundary despite a vectorized norm's last bit.
    if min(abs(maximum-.005), abs(maximum-BOUNDARY_MATCH_CM)) < 1e-12:
        maximum = max(math.dist(positions[particle], other[corner] if boundary else other[particle])
                      for corner, particle in enumerate(indices))
    return maximum


def build_dataset_usd(metadata, report, recording_dir, destination, expected_solver_timing=(5, 100)):
    """Find nearest chronological native matches and prove three stability windows.

    The N accepted rows become N+1 native GC frames, with one terminal hold.
    USD receives the minimal exact terminal duplicates required by the stock
    float interval truncation. Export must be called with MaxNumFrames=N+1.
    """
    from pxr import Usd
    import numpy as np

    states = _states(report, expected_solver_timing)
    sweeps_per_frame = report["solver"]["substeps"] * report["solver"]["iterations"]
    history_stride, remainder = divmod(report["check_interval_gs_sweeps"], sweeps_per_frame)
    if remainder or history_stride < 1:
        raise RuntimeError("Convergence checks must span a whole number of native frames")
    source, directory = Path(metadata["usd_path"]).resolve(), Path(recording_dir).resolve()
    destination = Path(destination).resolve()
    if not source.is_file() or not source.is_relative_to(directory):
        raise ValueError("Finalized native USD must exist inside recording_dir")
    if destination == source or destination.suffix.lower() not in (".usd", ".usda", ".usdc"):
        raise ValueError("Derived USD must use a distinct explicit output path")
    original = {"usd_path": str(source), "sha256": _digest(source), "size_bytes": source.stat().st_size}
    if original["sha256"] != metadata["sha256"] or original["size_bytes"] != metadata["size_bytes"]:
        raise RuntimeError("Finalized raw USD differs from its hash/size manifest")
    manifest = destination.with_suffix(destination.suffix + ".provenance.json")
    output_times, native_interval_count = export_layout(len(states))
    if destination.exists() or manifest.exists():
        if not destination.is_file() or not manifest.is_file():
            raise ValueError("Partial derived output exists; choose an explicit new revision")
        existing = json.loads(manifest.read_text(encoding="utf-8"))
        saved = [{k: row[k] for k in state} for row, state in zip(existing.get("selected_native_states", []), states)]
        if (existing.get("builder_revision") != 1 or existing.get("source_cache") != original
                or existing.get("usd_path") != str(destination) or saved != states
                or len(existing.get("selected_native_states", [])) != len(states)
                or existing.get("derived_sample_times_s") != output_times
                or existing.get("sha256") != _digest(destination)
                or existing.get("size_bytes") != destination.stat().st_size):
            raise ValueError("Existing derived output provenance differs; choose a new revision")
        return dict(existing, reused_verified_dataset=True)

    stage = Usd.Stage.Open(str(source), load=Usd.Stage.LoadNone)
    if stage is None or stage.GetRootLayer().subLayerPaths:
        raise RuntimeError("Expected a monolithic finalized native USD layer")
    animated = [(attribute, list(attribute.GetTimeSamples())) for prim in stage.Traverse()
                for attribute in prim.GetAttributes() if attribute.GetTimeSamples()]
    point_attributes = [(attribute, times) for attribute, times in animated if attribute.GetName() == "points"]
    if len(point_attributes) != 1:
        raise RuntimeError("Expected exactly one native animated particle array")
    points, times = point_attributes[0]
    if (len(times) < 7 or any(not math.isfinite(t) for t in times)
            or any(abs((b-a)-1/30) >= 1e-5 for a, b in zip(times, times[1:]))
            or any(authored != times for _, authored in animated)):
        raise RuntimeError("All native animated attributes must share a continuous 30fps sample clock")
    faces = points.GetPrim().GetAttribute("faceVertexIndices")
    if not faces.IsValid() or faces.GetTimeSamples():
        raise RuntimeError("Expected the native static faceVertexIndices topology")
    indices = list(map(int, faces.Get()))
    particle_count = len(points.Get(Usd.TimeCode(times[0])))
    if not indices or len(indices) % 3 or min(indices) < 0 or max(indices) >= particle_count:
        raise RuntimeError("Invalid native particle/face topology")
    indices = np.asarray(indices, dtype=np.intp)

    def read(index):
        values = points.Get(Usd.TimeCode(times[index]))
        if values is None or len(values) != particle_count:
            raise RuntimeError("Native particle topology changed during the recording")
        # Vt arrays expose their native float buffer; one float64 conversion
        # avoids millions of per-corner GfVec3f Python indexing operations.
        return np.asarray(values, dtype=np.float64)

    # A small exact subset rejects unrelated samples cheaply. Every candidate
    # that survives is compared against every published procedural face corner.
    probes = sorted(set(round(i*(len(indices)-1)/63) for i in range(64)))
    signatures = [[tuple(read_value[indices[corner]]) for corner in probes]
                  for index in range(len(times)) for read_value in [read(index)]]
    selected, provenance, previous = [], [], -1
    for state in states:
        boundary = np.asarray(_boundary(state["boundary_file"], len(indices)), dtype=np.float64)
        signature = [boundary[corner] for corner in probes]
        candidates = []
        window = state.get("source_sample_window", [0, len(times)-1])
        if window[0] >= len(times):
            raise RuntimeError("Reported source-sample window starts after the finalized native recording")
        for candidate in range(max(previous+1, window[0]+3*history_stride), min(window[1]+1, len(times))):
            if max(math.dist(a, b) for a, b in zip(signatures[candidate], signature)) > BOUNDARY_MATCH_CM:
                continue
            value = read(candidate)
            error = _error(value, boundary, indices, True)
            if error > BOUNDARY_MATCH_CM:
                continue
            history_indices = [candidate-i*history_stride for i in (3, 2, 1, 0)]
            if history_indices[0] <= previous:
                continue
            history = [read(index) for index in history_indices[:-1]] + [value]
            drifts = [_error(a, b, indices) for a, b in zip(history, history[1:])]
            if any(drift >= .005 for drift in drifts):
                continue
            candidates.append((error, candidate, history_indices, drifts))
        if not candidates:
            raise RuntimeError("No exact chronological native boundary with three strict 1000-sweep windows: " + str(state["index"]))
        error, candidate, history_indices, drifts = min(candidates, key=lambda x: (x[0], -x[1]))
        values = read(candidate)
        if not np.all(np.isfinite(values)):
            raise RuntimeError("Selected native particle array contains non-finite coordinates")
        selected.append(candidate)
        previous = candidate
        provenance.append(dict(state, source_sample_index=candidate, source_time_s=times[candidate],
            boundary_max_error_cm=error, strict_history_sample_indices=history_indices,
            strict_history_source_times_s=[times[index] for index in history_indices],
            strict_window_max_boundary_drifts_cm=drifts))
        if "nominal_accepted_source_index" in state:
            provenance[-1]["observed_accepted_sample_offset"] = candidate-state["nominal_accepted_source_index"]
    del signatures
    output_indices = selected + [selected[-1]] * (len(output_times)-len(selected))
    destination.parent.mkdir(parents=True, exist_ok=True)
    derived = Usd.Stage.CreateNew(str(destination))
    if derived is None:
        raise RuntimeError("Cannot create the separate selected native USD")
    derived.GetRootLayer().TransferContent(stage.GetRootLayer())
    attributes = []
    for attribute, original_times in animated:
        target = derived.GetAttributeAtPath(attribute.GetPath())
        for raw_time in original_times:
            target.ClearAtTime(Usd.TimeCode(raw_time))
        for source_index, output_time in zip(output_indices, output_times):
            value = attribute.Get(Usd.TimeCode(times[source_index]))
            if value is None or not target.Set(value, Usd.TimeCode(output_time)):
                raise RuntimeError("Cannot preserve a native selected attribute: " + str(attribute.GetPath()))
        if list(target.GetTimeSamples()) != output_times or any(
                target.Get(Usd.TimeCode(out)) != attribute.Get(Usd.TimeCode(times[index]))
                for index, out in zip(output_indices, output_times)):
            raise RuntimeError("A selected native attribute changed during USD export")
        attributes.append({"path": str(attribute.GetPath()), "original_samples": len(original_times),
            "derived_samples": len(output_times), "selected_values_equal_source": True})
    derived.SetStartTimeCode(output_times[0])
    derived.SetEndTimeCode(output_times[-1])
    if not derived.GetRootLayer().Save():
        raise RuntimeError("Cannot save selected native USD")
    if _digest(source) != original["sha256"] or source.stat().st_size != original["size_bytes"]:
        raise RuntimeError("Raw native input changed during selection")
    training_states = [{"index": row["index"], "angle_deg": row["angle_deg"],
                        "activations": row["activations"]} for row in states]
    training_states.append(dict(training_states[-1], index=len(states), terminal_hold=True))
    result = {"builder_revision": 1, "usd_path": str(destination), "sha256": _digest(destination),
        "size_bytes": destination.stat().st_size, "source_cache": original,
        "source_samples": len(times), "source_points_prim": str(points.GetPrim().GetPath()),
        "particle_count": particle_count, "boundary_corner_count": len(indices),
        "selected_native_states": provenance, "training_states": training_states,
        "derived_samples": len(output_times), "derived_sample_times_s": output_times,
        "requested_native_geometry_cache_frames": len(states)+1, "native_geometry_cache_frame_rate": 30,
        "terminal_duplicate_holds": len(output_times)-len(states), "source_geometry_unchanged": True,
        "stock_native_interval_count": native_interval_count,
        "source_time_codes_per_second": stage.GetTimeCodesPerSecond(),
        "retiming_clock": "Native seconds authored directly; float32 CurrentTime += float32(1/30), metadata unchanged",
        "published_boundary_match_tolerance_cm": BOUNDARY_MATCH_CM,
        "boundary_tolerance_reason": "Published procedural geometry and independently recorded USD may bracket the accepted native frame; raw stability remains strictly <0.005cm",
        "selection": "Nearest full procedural-boundary match <=0.01cm in strictly increasing native sample order and reported source window, plus three native 1000-sweep stability windows",
        "attributes": attributes, "native_gc_exported": False,
        "scope": "Unchanged selected full native particle arrays; stock surface GeometryCache export remains a separate validation"}
    manifest.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _asset_file(asset):
    path = asset.get_path_name() if hasattr(asset, "get_path_name") else str(asset)
    package = path.split(".", 1)[0]
    if not package.startswith("/Game/"):
        raise ValueError("Expected a project-owned saved asset")
    filename = (CONTENT/package[len("/Game/"):]).with_suffix(".uasset").resolve()
    if not filename.is_relative_to(CONTENT.resolve()):
        raise ValueError("Asset path escapes project Content")
    return filename


def _record(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": _digest(path), "size_bytes": path.stat().st_size}


def _assert_files(records):
    for name, record in records.items():
        if _record(name) != record:
            raise RuntimeError("A protected source/dataset file changed: " + name)


def _editor_world():
    import unreal
    editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    if editor.get_game_world() is not None:
        raise RuntimeError("End PIE before finalizing or exporting native training data")
    return editor.get_editor_world()


def finalize(report_path=None, expected_solver_timing=(5, 100)):
    """Persist the completed owned recording and select its native equilibria."""
    import emil_tutorial as tutorial
    import emil_tutorial_cache as cache
    import emil_tutorial_interactive_ml as roles
    import emil_tutorial_ml as ml
    world = _editor_world()
    if world.get_path_name().split(".", 1)[0] != LEVEL:
        raise RuntimeError("Finalize only the private InteractiveV1 recording level")
    path = Path(report_path) if report_path else DATA/"dataset/report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    _states(report, expected_solver_timing)
    protected = roles._protected(ml)
    arm = tutorial.actors(world)
    flesh = arm.get_editor_property("flesh_component").get_rest_collection()
    source_assets = {"flesh": flesh.get_path_name(), "animation": report["animation"],
        "driver": tutorial.meshes(arm)["Bones"].get_skinned_asset().get_path_name(),
        "meshes": {role: tutorial.meshes(arm)[role].get_skinned_asset().get_path_name() for role in ROLES}}
    for asset in [source_assets["flesh"], source_assets["animation"], source_assets["driver"],
                  *source_assets["meshes"].values()]:
        filename = _asset_file(asset)
        protected[str(filename)] = _record(filename)
    protected[str(path.resolve())] = _record(path)
    try:
        native = cache.finalize(world, ROOT)
        destination = CONTENT/ROOT[len("/Game/"):]/"Cache/USDTraining/native-equilibria.usdc"
        selected = build_dataset_usd(native, report, Path(native["usd_path"]).parent, destination,
                                     expected_solver_timing)
        result = {"native_recording": native, "training_usd": selected,
            "runtime_report": str(path.resolve()), "source_assets": source_assets,
            "protected_files": protected, "native_gc_exported": False,
            "geometry_edited": False, "ml_trained": False}
        _write(MANIFEST, result)
        return result
    finally:
        _assert_files(protected)


def _export_role(role, manifest, prepare_only=False):
    """Use the stock selected-actor command with only one non-null surface."""
    import unreal
    import emil_tutorial as tutorial
    if role not in ROLES:
        raise ValueError("Choose Muscles, Fat or Skin")
    root = ROOT+"/Datasets/"+role
    level = root+"/L_"+role+"Training"
    level_file = (CONTENT/level[len("/Game/"):]).with_suffix(".umap")
    if not level_file.is_file() and not unreal.EditorAssetLibrary.does_asset_exist(level):
        world = _editor_world()
        current = world.get_path_name().split(".", 1)[0]
        if current != LEVEL and not current.startswith(ROOT+"/Datasets/"):
            world = unreal.EditorLoadingAndSavingUtils.load_map(LEVEL)
        if world is None:
            raise RuntimeError("Cannot load the private native recording level")
        if tutorial.actors(world).get_editor_property("flesh_component").get_rest_collection().get_path_name() != manifest["source_assets"]["flesh"]:
            raise RuntimeError("The owned clone source does not contain the finalized frozen Flesh collection")
        if not unreal.EditorLoadingAndSavingUtils.save_map(world, level):
            raise RuntimeError("Cannot clone the private per-surface training map")
        world = None
    world = unreal.EditorLoadingAndSavingUtils.load_map(level)
    if world is None or world.get_path_name().split(".", 1)[0] != level:
        raise RuntimeError("Cannot activate the private per-surface training map")
    arm = tutorial.actors(world)
    source = manifest["source_assets"]
    body = arm.get_editor_property("flesh_component")
    body.set_rest_collection(unreal.load_asset(source["flesh"]))
    meshes = tutorial.meshes(arm, include_empty=True)
    role_mesh = unreal.load_asset(source["meshes"][role])
    if role_mesh is None:
        raise RuntimeError("The verified imported training surface is missing: "+role)
    for name, mesh in meshes.items():
        mesh.set_skeletal_mesh_asset(role_mesh if name == role else None)
    actual = [mesh for mesh in arm.get_components_by_class(unreal.SkeletalMeshComponent)
              if mesh.get_skinned_asset() is not None]
    if len(actual) != 1 or actual[0].get_name() != role:
        raise RuntimeError("Native surface export requires exactly one named non-null skeletal mesh")
    if not unreal.EditorLoadingAndSavingUtils.save_map(world, level):
        raise RuntimeError("Cannot save the private single-surface training map")
    # Switching a previously visited source map can retain its other render
    # packages until GC. A fresh retry can load the existing one-role map
    # directly; release unused packages before the stock all-frame compressor.
    unreal.collect_garbage()
    from emil_tutorial_ml import trim_native_allocator
    allocation = trim_native_allocator()
    if prepare_only:
        return {"role": role, "level": level, "mesh": role_mesh.get_path_name(),
            "allocator_before_export": allocation, "ready_for_native_export": True,
            "native_gc_exported": False, "source_geometry_unchanged": True}
    selected = manifest["training_usd"]
    frames = selected["requested_native_geometry_cache_frames"]
    usd = Path(selected["usd_path"])
    command = (f'ChaosDeformable.CreateGeometryCache UsdFile "{usd.as_posix()}" '
               f'FrameRate 30 MaxNumFrames {frames}')
    subsystem = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    previous_selection = subsystem.get_selected_level_actors()
    try:
        subsystem.set_selected_level_actors([arm])
        unreal.SystemLibrary.execute_console_command(world, command)
    finally:
        subsystem.set_selected_level_actors(previous_selection)
    registry = unreal.AssetRegistryHelpers.get_asset_registry()
    registry.scan_paths_synchronous([root], force_rescan=True)
    found = [data.get_asset() for data in registry.get_assets_by_path(root, recursive=True)
             if str(data.asset_class_path.asset_name) == "GeometryCache"
             and str(data.asset_name).startswith(arm.get_name())]
    if len(found) != 1:
        raise RuntimeError("Native command did not produce exactly one matching role Geometry Cache")
    asset = found[0]
    tracks = list(asset.get_editor_property("tracks"))
    start, end = asset.get_editor_property("start_frame"), asset.get_editor_property("end_frame")
    if len(tracks) != 1 or (start, end) != (0, frames-1):
        raise RuntimeError("Native role Geometry Cache did not contain every requested matching training frame")
    duration = float(tracks[0].get_editor_property("duration"))
    if abs(duration-(frames-1)/30) > 1e-5:
        raise RuntimeError("Native role Geometry Cache frame clock differs from its authored training animation")
    for name, value in {"MyoInteractiveRole": role, "MyoSourceSkinMesh": role_mesh.get_path_name(),
        "MyoSourceUSD": str(usd), "MyoSourceUSDSHA256": selected["sha256"],
        "MyoSourceTrainingAnimation": source["animation"]}.items():
        unreal.EditorAssetLibrary.set_metadata_tag(asset, name, value)
    if not unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False):
        raise RuntimeError("Cannot persist the native per-surface Geometry Cache")
    return {"role": role, "level": level, "command": command, "asset": asset.get_path_name(),
        "start_frame": start, "end_frame": end, "native_frame_count": end-start+1,
        "duration_s": duration, "tracks": len(tracks), "mesh": role_mesh.get_path_name(),
        "file": _record(_asset_file(asset)), "allocator_before_export": allocation, "native_gc_exported": True}


def export(roles=ROLES):
    """Export each surface in a distinct owned level; verify immutable inputs."""
    import unreal
    _editor_world()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    protected = manifest["protected_files"]
    for record in (manifest["native_recording"], manifest["training_usd"]):
        protected[str(Path(record["usd_path"]).resolve())] = {
            "path": str(Path(record["usd_path"]).resolve()), "sha256": record["sha256"],
            "size_bytes": record["size_bytes"]}
    _assert_files(protected)
    try:
        results = manifest.setdefault("geometry_caches", {})
        for role in roles:
            results[role] = _export_role(role, manifest)
            _assert_files(protected)
            manifest["native_gc_exported"] = all(name in results for name in ROLES)
            _write(MANIFEST, manifest)
        return manifest
    finally:
        # Only owned per-role maps were edited. Keep the final lightweight map
        # active instead of loading every source surface after a large export.
        _assert_files(protected)


def prepare_export(role):
    """Measure a single-role editor baseline without invoking the compressor."""
    _editor_world()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    _assert_files(manifest["protected_files"])
    result = _export_role(role, manifest, prepare_only=True)
    _assert_files(manifest["protected_files"])
    return result


if "REQUEST" in globals():
    action = REQUEST.get("action", "inspect")
    if action == "finalize":
        RESULT = finalize(REQUEST.get("report"))
    elif action == "export":
        RESULT = export(REQUEST.get("roles", ROLES))
    elif action == "prepare_export":
        RESULT = prepare_export(REQUEST["role"])
    elif action == "select":
        RESULT = build_dataset_usd(REQUEST["metadata"], REQUEST["report"],
                                   REQUEST["recording_dir"], REQUEST["destination"])
    else:
        RESULT = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.is_file() else {"prepared": False}
