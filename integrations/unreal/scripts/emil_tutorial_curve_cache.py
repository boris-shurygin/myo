"""Record converged section-8 states and export a separate native skin dataset.

No geometry is synthesized. Raw native Flesh USD, selected training USD, and
the pose-animation cache have separate paths. Unreal imports are lazy so the
selection and provenance checks can also run outside the editor.
"""

import hashlib
import json
import math
from pathlib import Path
import struct


PROJECT = Path(__file__).resolve().parents[3]
BASE = "/Game/Generated/EmilTutorialRight"
ROOT = BASE + "/Curves"
LEVEL = ROOT + "/L_RightCurveDatasetV1"
TAG = "TutorialRightCurveDatasetRecord"
TRACK = "RightCurveDataset"
COLLECTION = ROOT + "/Cache/CC_RightCurveDatasetV1"
FLESH = BASE + "/Flesh_CoupledCurvesImportedSkinV1"
SKIN = BASE + "/SK_RightSkinImportedV1"
CONTENT = PROJECT / "integrations/unreal/MyoD1/Content"
DATA = PROJECT / "data/epic/emil/tutorial-right"
RAW_DIRECTORY = CONTENT / ROOT[len("/Game/"):] / "Cache/USD"
DERIVED_DIRECTORY = RAW_DIRECTORY.parent / "USDTraining"
PREPARED = DATA / "curve-cache-prepare.json"
MANIFEST = DATA / "curve-cache.json"


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def _write(path,value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2),encoding="utf-8")
    temporary.replace(path)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _asset_file(path):
    package = str(path).split(".",1)[0]
    if not package.startswith("/Game/"):
        raise ValueError("Expected a generated /Game asset")
    return CONTENT / (package[len("/Game/"):]+".uasset")


def _golden_fingerprints():
    """Protect the existing source-animation recordings and surface caches."""
    files = set()
    for name in ("cache.json","cache-loop.json","geometry-cache.json","geometry-cache-imported.json"):
        path = DATA/name
        if not path.is_file():
            continue
        files.add(path)
        record = _read(path)
        if record.get("usd_path"):
            files.add(Path(record["usd_path"]))
        for entry in record.get("geometry_caches",[]):
            files.add(_asset_file(entry["asset"]))
    result = {}
    for path in sorted(files):
        path = path.resolve()
        if not path.is_relative_to(PROJECT) or not path.is_file():
            raise RuntimeError("Cannot fingerprint a golden pose-cache artifact: "+str(path))
        result[str(path)] = {"sha256":_digest(path),"size_bytes":path.stat().st_size}
    return result


def _assert_golden(expected):
    for name,value in expected.items():
        path = Path(name)
        if not path.is_file() or path.stat().st_size!=value["size_bytes"] or _digest(path)!=value["sha256"]:
            raise RuntimeError("A protected pose-cache artifact changed: "+name)


def _editor_only():
    import unreal
    editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    if editor.get_game_world() is not None:
        raise RuntimeError("End PIE before preparing or finalizing the curve dataset")
    return editor.get_editor_world()


def _dataset_world():
    world = _editor_only()
    if world.get_path_name().split(".",1)[0]!=LEVEL:
        raise RuntimeError("Load the isolated curve-dataset map; exporting from the golden map can overwrite its Geometry Cache")
    return world


def recorder(world):
    import unreal
    managers = [actor for actor in unreal.GameplayStatics.get_all_actors_of_class(world,unreal.ChaosCacheManager)
                if TAG in map(str,actor.tags)]
    if len(managers)!=1:
        raise RuntimeError("The curve dataset requires exactly one separately tagged native recorder")
    manager = managers[0]
    collection = manager.get_editor_property("cache_collection")
    if collection is None or collection.get_path_name().split(".",1)[0]!=COLLECTION:
        raise RuntimeError("Curve recorder references an unexpected cache collection")
    observed = list(manager.get_editor_property("observed_components"))
    if len(observed)!=1:
        raise RuntimeError("Curve recorder must observe exactly one Flesh component")
    directory = str(observed[0].get_editor_property("usd_cache_directory").get_editor_property("path"))
    if directory!=ROOT+"/Cache/USD":
        raise RuntimeError("Curve recorder does not use the isolated USD directory")
    return manager


def _verify_prepared(prepared,world):
    import emil_tutorial as tutorial
    _assert_golden(prepared["golden_pose_cache"])
    for key,path in (("flesh",prepared["flesh"]),("skin",prepared["skin_mesh"]),("animation",prepared["animation"])):
        if _digest(_asset_file(path))!=prepared[key+"_sha256"]:
            raise RuntimeError("A prepared curve dataset asset changed: "+path)
    arm = tutorial.actors(world)
    if arm.get_editor_property("flesh_component").get_rest_collection().get_path_name()!=prepared["flesh"]:
        raise RuntimeError("The private curve actor no longer uses its prepared frozen Flesh collection")
    if tutorial.meshes(arm)["Skin"].get_skinned_asset().get_path_name().split(".",1)[0]!=SKIN:
        raise RuntimeError("The private curve actor no longer uses the imported training skin")
    return arm


def prepare():
    """Create the isolated recording map and imported-skin binding, without PIE."""
    import unreal
    import emil_tutorial as tutorial
    import emil_tutorial_curves as curves
    import emil_tutorial_ml as ml
    _editor_only()
    protected = _golden_fingerprints()
    # SaveMap cannot replace an existing loaded private package through this
    # Save-As route. Reuse its already copied scene, then repopulate our actors.
    private_file = CONTENT/(LEVEL[len("/Game/"):]+".umap")
    if not private_file.is_file() and not unreal.EditorAssetLibrary.does_asset_exist(LEVEL):
        tutorial.prepare("curves")
        world = _editor_only()
        # The exporter chooses a package next to the actor's map. A separate
        # saved package is mandatory; never export from the golden pose map.
        if not unreal.EditorLoadingAndSavingUtils.save_map(world,LEVEL):
            raise RuntimeError("Cannot create the isolated curve-dataset map")
    # SaveMap writes the new package but does not activate it. Release this
    # Python reference before loading, then verify the actual active map.
    world = None
    if unreal.EditorLoadingAndSavingUtils.load_map(LEVEL) is None:
        raise RuntimeError("Cannot load the saved isolated curve-dataset map")
    world = _dataset_world()
    source = curves.coupled()
    source_sha = _digest(_asset_file(source.get_path_name()))
    imported = unreal.load_asset(SKIN)
    if imported is None:
        raise RuntimeError("Prepare the original imported skin used by pose ML before the curve dataset")
    flesh = unreal.load_asset(FLESH)
    if flesh is None:
        binding = ml.bind_imported_skin(BASE,SKIN,source.get_path_name(),"CoupledCurvesImportedSkinV1")
        flesh = unreal.load_asset(binding["flesh"])
        unreal.EditorAssetLibrary.set_metadata_tag(flesh,"MyoSourceCurveFleshSHA256",source_sha)
        if not unreal.EditorAssetLibrary.save_loaded_asset(flesh,only_if_is_dirty=False):
            raise RuntimeError("Cannot persist curve-specific imported-skin binding provenance")
    elif unreal.EditorAssetLibrary.get_metadata_tag(flesh,"MyoSourceCurveFleshSHA256")!=source_sha:
        raise RuntimeError("The curve source collection changed; use a new explicit dataset revision")
    arm = tutorial.actors(world)
    tutorial.meshes(arm)["Skin"].set_skeletal_mesh_asset(imported)
    arm.get_editor_property("flesh_component").set_rest_collection(flesh)
    subsystem = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    # These are actors in the just-saved private map. Their source assets are
    # preserved; none may observe the new record through an old cache directory.
    for manager in unreal.GameplayStatics.get_all_actors_of_class(world,unreal.ChaosCacheManager):
        subsystem.destroy_actor(manager)
    manager = subsystem.spawn_actor_from_class(unreal.ChaosCacheManager,unreal.Vector())
    manager.set_actor_label("Tutorial_RightArm_CurveDataset")
    manager.set_editor_property("tags",[unreal.Name(TAG)])
    for key,value in (("start_on_begin_play",False),("create_new_cache_collection_asset_on_record",False),
                      ("cache_mode",unreal.CacheMode.RECORD),("start_mode",unreal.StartMode.TIMED)):
        manager.set_editor_property(key,value)
    collection = unreal.load_asset(COLLECTION)
    if collection is None:
        collection = unreal.AssetToolsHelpers.get_asset_tools().create_asset(COLLECTION.rsplit("/",1)[1],
            ROOT+"/Cache",unreal.ChaosCacheCollection,unreal.CacheCollectionFactory())
    caches = list(collection.get_editor_property("caches"))
    if caches and (len(caches)!=1 or caches[0].get_name()!=TRACK):
        raise RuntimeError("The private curve collection contains an unexpected cache track")
    if not caches:
        collection.set_editor_property("caches",[unreal.new_object(unreal.ChaosCache,outer=collection,name=TRACK)])
    manager.set_cache_collection(collection)
    manager.set_editor_property("observed_components",[])
    manager.find_or_add_observed_component(arm.get_editor_property("flesh_component"),TRACK)
    observed = list(manager.get_editor_property("observed_components"))
    if len(observed)!=1:
        raise RuntimeError("Native curve recorder did not register one Flesh component")
    observed[0].set_editor_property("cache_name",unreal.Name(TRACK))
    observed[0].set_editor_property("playback_enabled",True)
    observed[0].set_editor_property("usd_cache_directory",unreal.DirectoryPath(ROOT+"/Cache/USD"))
    manager.set_editor_property("observed_components",observed)
    RAW_DIRECTORY.mkdir(parents=True,exist_ok=True)
    if not unreal.EditorAssetLibrary.save_loaded_asset(collection,only_if_is_dirty=False):
        raise RuntimeError("Cannot persist private curve cache collection")
    if not unreal.EditorLoadingAndSavingUtils.save_map(world,LEVEL):
        raise RuntimeError("Cannot persist private curve recording scene")
    recorder(world)
    _assert_golden(protected)
    result = {"level":LEVEL,"root":ROOT,"collection":COLLECTION,"track":TRACK,"raw_directory":str(RAW_DIRECTORY),
        "flesh":flesh.get_path_name(),"flesh_sha256":_digest(_asset_file(flesh.get_path_name())),
        "skin_mesh":SKIN,"skin_sha256":_digest(_asset_file(SKIN)),
        "animation":curves.ANIMATION,"animation_sha256":_digest(_asset_file(curves.ANIMATION)),
        "curve":"BicepsActivation","frames":11,"source_range":[0,10],"frame_rate":30,
        "golden_pose_cache":protected,"native_solver_executed":False,"native_gc_exported":False}
    _write(PREPARED,result)
    return result


def run(folder):
    """Submit eleven strict equilibrium holds; no pose-cache recorder is reused."""
    import importlib
    import emil_tutorial_runtime as runtime
    prepared = _read(PREPARED)
    world = _dataset_world()
    recorder(world)
    _verify_prepared(prepared,world)
    runtime.stop()
    importlib.reload(runtime)
    result = runtime.begin("curves",True,False,folder,curve_dataset=True)
    prepared["runtime_output"] = result["output"]
    prepared["runtime_script_sha256"] = _digest(Path(runtime.__file__))
    _write(PREPARED,prepared)
    return result


def finalize(report_path=None):
    """Save the real recording and select only native states proven converged."""
    import unreal
    import emil_tutorial as tutorial
    from emil_tutorial_cache import usd_metadata
    prepared = _read(PREPARED)
    world = _dataset_world()
    manager = recorder(world)
    report_path = Path(report_path) if report_path else Path(prepared["runtime_output"])/"emil.json"
    report = _read(report_path)
    if not report.get("finished") or not report.get("ok") or report.get("cancelled") or report.get("error"):
        raise RuntimeError("The eleven-state curve run must finish successfully before cache selection")
    arm = _verify_prepared(prepared,world)
    body = arm.get_editor_property("flesh_component")
    prefix = arm.get_level().get_path_name()+"."
    if not body.get_path_name().startswith(prefix):
        raise RuntimeError("Cannot resolve the native curve component cache basename")
    basename = body.get_path_name()[len(prefix):]
    candidates = [RAW_DIRECTORY/(basename+suffix) for suffix in (".usd",".usda",".usdc")]
    candidates = [path for path in candidates if path.is_file()]
    if len(candidates)!=1:
        raise RuntimeError("Expected exactly one finalized private curve USD recording")
    source = candidates[0]
    collection = manager.get_editor_property("cache_collection")
    if not unreal.EditorAssetLibrary.save_loaded_asset(collection,only_if_is_dirty=False):
        raise RuntimeError("Cannot persist the completed native curve cache collection")
    native = {"usd_path":str(source.resolve()),"sha256":_digest(source),"size_bytes":source.stat().st_size,
        "collection":collection.get_path_name(),"component":body.get_path_name(),"usd_metadata":usd_metadata(source)}
    selected = build_dataset_usd(native,report,RAW_DIRECTORY,DERIVED_DIRECTORY/source.name)
    result = {"native_recording":native,"training_usd":selected,"runtime_report":str(report_path.resolve()),
        "runtime_report_sha256":_digest(report_path),"prepared":prepared,"native_gc_exported":False,
        "geometry_edited":False,"ml_trained":False}
    _assert_golden(prepared["golden_pose_cache"])
    _write(MANIFEST,result)
    return result


def export():
    """Run the stock surface exporter in the private map and read back its range."""
    import unreal
    import emil_tutorial as tutorial
    from emil_tutorial_cache import generate_geometry_cache
    world = _dataset_world()
    manifest = _read(MANIFEST)
    prepared = manifest["prepared"]
    selected = manifest["training_usd"]
    source = Path(selected["usd_path"])
    if _digest(source)!=selected["sha256"]:
        raise RuntimeError("Selected training USD changed after provenance validation")
    _assert_golden(prepared["golden_pose_cache"])
    arm = _verify_prepared(prepared,world)
    result = generate_geometry_cache(world,arm,ROOT,str(source),30,11)
    if len(result["geometry_caches"])!=1:
        raise RuntimeError("Expected exactly one private curve skin Geometry Cache")
    cache = result["geometry_caches"][0]
    if (cache["start_frame"],cache["end_frame"])!=(0,10) or len(cache["tracks"])!=1:
        raise RuntimeError("Native curve Geometry Cache did not contain the requested eleven frames0..10")
    if abs(cache["tracks"][0]["duration_s"]-10/30)>1e-5:
        raise RuntimeError("Native curve Geometry Cache has an unexpected frame clock")
    asset = unreal.load_asset(cache["asset"])
    for key,value in (("MyoSourceSkinMesh",SKIN),("MyoSourceUSD",str(source)),
                      ("MyoSourceUSDSHA256",selected["sha256"]),("MyoSourceCurve","BicepsActivation")):
        unreal.EditorAssetLibrary.set_metadata_tag(asset,key,value)
    if not unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False):
        raise RuntimeError("Cannot persist curve Geometry Cache provenance")
    _assert_golden(prepared["golden_pose_cache"])
    manifest.update(geometry_cache=result,native_gc_exported=True,
        native_gc_frame_count=11,training_custom_range=[0,10],
        geometry_cache_note="Stock native surface interpolation and compression; selected source particle arrays are unchanged")
    _write(MANIFEST,manifest)
    return manifest


def _curve_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _curve_f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def curve_export_times(count=13):
    """Match native float CurrentTime += float(1/30), starting at zero."""
    result, current, step = [], _curve_f32(0.), _curve_f32(1. / 30.)
    for _ in range(count):
        result.append(current)
        current = _curve_f32(current + step)
    return result


def _curve_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(name + " must be an integer")
    return value


def _curve_finite(value, name):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(name + " must be finite")
    return value


def _curve_report_states(report):
    if (not report.get("finished") or not report.get("ok") or report.get("cancelled")
            or report.get("error") or report.get("failure")):
        raise RuntimeError("Only a completed, successful, uncancelled native dataset may be exported")
    solver = report["solver"]
    if (solver.get("substeps"), solver.get("iterations")) != (5, 100):
        raise RuntimeError("Curve dataset requires the recorded native 5x100 solver")
    if not solver.get("quasistatic") or not solver.get("curve_override"):
        raise RuntimeError("Curve dataset requires native quasistatics and curve override")
    invariance = report["bone_invariance"]
    if invariance.get("bones") != 87:
        raise RuntimeError("Curve dataset must validate all 87 source bones")
    for name, tolerance in (("max_translation_drift_cm", 1e-4),
                            ("max_rotation_quaternion_drift", 1e-5),
                            ("max_scale_drift", 1e-5)):
        measured = _curve_finite(invariance[name], name)
        if not 0. <= measured <= tolerance:
            raise RuntimeError("Curve dataset changed source bone transforms: " + name)
    expected_names = [f"curve-{index:03d}" for index in range(11)]
    states = report["states"]
    if list(states) != expected_names:
        raise RuntimeError("Curve dataset needs exactly 11 ordered curve-000..curve-010 states")
    result = []
    for index, name in enumerate(expected_names):
        state = states[name]
        target = (index if index <= 5 else 10 - index) / 5.
        if _curve_integer(state["curve_index"], "curve_index") != index:
            raise RuntimeError("Curve index disagrees with state name: " + name)
        if abs(_curve_finite(state["animation_time_s"], "animation_time_s") - index / 30.) > 1e-6:
            raise RuntimeError("Curve source frame time mismatch: " + name)
        if abs(_curve_finite(state["curve"], "curve") - target) > 1e-5:
            raise RuntimeError("Curve source activation mismatch: " + name)
        frames = _curve_integer(state["frames"], "frames")
        sweeps = _curve_integer(state["gs_sweeps"], "gs_sweeps")
        stable = _curve_integer(state["consecutive_stable_windows"], "consecutive_stable_windows")
        drift = _curve_finite(state["max_drift_1000_gs_sweeps_cm"], "accepted native drift")
        if (state.get("converged") is not True or frames < 8 or sweeps != frames * 500
                or not 4000 <= sweeps <= 50000 or sweeps % 1000
                or stable < 3 or state.get("check_interval_gs_sweeps") != 1000
                or not 0. <= drift < .005):
            raise RuntimeError("Curve state did not pass the strict native convergence contract: " + name)
        boundary = Path(state["boundary_file"])
        if not boundary.is_absolute() or not boundary.is_file():
            raise RuntimeError("Curve state requires an existing absolute accepted boundary_file: " + name)
        result.append((name, state, target, boundary.resolve()))
    return result


def _curve_activation_blocks(levels):
    """Reject repeated/ambiguous plateaus; unmatched transition samples are allowed."""
    blocks = []
    for index, level in enumerate(levels):
        if level is None:
            continue
        if blocks and blocks[-1]["level"] == level and blocks[-1]["last"] == index - 1:
            blocks[-1]["last"] = index
        else:
            blocks.append({"level": level, "first": index, "last": index})
    expected = list(range(6)) + list(range(4, -1, -1))
    if [block["level"] for block in blocks] != expected:
        raise RuntimeError("Native USD has missing, reordered, or ambiguous constant-activation blocks")
    return blocks


def _curve_boundary_error(values, other, indices, other_is_boundary=False):
    maximum = 0.
    for corner, particle in enumerate(indices):
        difference = math.dist(values[particle], other[corner] if other_is_boundary else other[particle])
        if not math.isfinite(difference):
            raise RuntimeError("Non-finite native boundary difference")
        maximum = max(maximum, difference)
    return maximum


def build_dataset_usd(metadata, report, recording_dir, destination):
    """Select exact native equilibria, then retime a derived copy for stock GC export."""
    from pxr import Usd

    states = _curve_report_states(report)
    source = Path(metadata["usd_path"]).resolve()
    directory, destination = Path(recording_dir).resolve(), Path(destination).resolve()
    if not source.is_relative_to(directory) or not source.is_file():
        raise ValueError("Native source USD must exist inside recording_dir")
    if destination == source or destination.suffix.lower() not in (".usd", ".usda", ".usdc"):
        raise ValueError("Derived destination must be a distinct, new USD file")
    manifest_path = destination.with_suffix(destination.suffix + ".provenance.json")
    original_sha, original_size = _curve_sha256(source), source.stat().st_size
    if original_sha != metadata["sha256"] or original_size != metadata["size_bytes"]:
        raise RuntimeError("Native USD differs from its finalized hash/size manifest")
    if destination.exists() or manifest_path.exists():
        if not destination.is_file() or not manifest_path.is_file():
            raise ValueError("Partial derived output exists; choose an explicit new revision")
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        source_record = {"usd_path": str(source), "sha256": original_sha, "size_bytes": original_size}
        provenance = existing.get("selected_native_states", [])
        matches = (existing.get("builder_revision") == 1 and existing.get("source_cache") == source_record
            and existing.get("usd_path") == str(destination)
            and existing.get("size_bytes") == destination.stat().st_size
            and existing.get("sha256") == _curve_sha256(destination)
            and existing.get("derived_sample_times_s") == curve_export_times()
            and existing.get("bone_invariance") == report["bone_invariance"] and len(provenance) == 11)
        if matches:
            for saved, (name, accepted, target, boundary_path) in zip(provenance, states):
                matches &= (saved.get("state") == name and saved.get("curve_index") == accepted["curve_index"]
                    and saved.get("animation_time_s") == accepted["animation_time_s"]
                    and saved.get("activation") == target and saved.get("boundary_file") == str(boundary_path)
                    and saved.get("boundary_sha256") == _curve_sha256(boundary_path)
                    and saved.get("reported_frames") == accepted["frames"]
                    and saved.get("reported_gs_sweeps") == accepted["gs_sweeps"])
        if not matches:
            raise ValueError("Derived output provenance differs; choose an explicit new revision")
        return dict(existing, reused_verified_dataset=True)
    stage = Usd.Stage.Open(str(source), load=Usd.Stage.LoadNone)
    if stage is None or stage.GetRootLayer().subLayerPaths:
        raise RuntimeError("Expected one readable native monolithic USD layer")
    animated = [(attribute, list(attribute.GetTimeSamples()))
                for prim in stage.Traverse() for attribute in prim.GetAttributes()
                if attribute.GetTimeSamples()]
    point_attributes = [(attribute, times) for attribute, times in animated if attribute.GetName() == "points"]
    if len(point_attributes) != 1:
        raise RuntimeError("Expected exactly one native animated points prim")
    points, times = point_attributes[0]
    if not times or any(not math.isfinite(t) for t in times) or any(b <= a for a, b in zip(times, times[1:])):
        raise RuntimeError("Native point sample times must be finite and strictly increasing")
    if any(abs((b - a) - 1. / 30.) >= 1e-5 for a, b in zip(times, times[1:])):
        raise RuntimeError("Native recording lost or retimed samples; two samples must equal 1000 GS sweeps at 30 FPS")
    for attribute, authored_times in animated:
        if len(authored_times) > 1 and authored_times != times:
            raise RuntimeError("Animated native attribute does not use the exact particle sample clock: " + str(attribute.GetPath()))
    prim = points.GetPrim()
    activation = prim.GetAttribute("activation")
    faces = prim.GetAttribute("faceVertexIndices")
    if not activation.IsValid() or list(activation.GetTimeSamples()) != times:
        raise RuntimeError("Native activation must be authored at every native particle sample")
    if not faces.IsValid() or faces.GetTimeSamples():
        raise RuntimeError("Native boundary requires static faceVertexIndices")
    indices = [int(index) for index in faces.Get()]
    particle_count = len(points.Get(Usd.TimeCode(times[0])))
    if not particle_count or not indices or len(indices) % 3 or min(indices) < 0 or max(indices) >= particle_count:
        raise RuntimeError("Native USD face/particle topology is invalid")

    levels = []
    for raw_time in times:
        values = activation.Get(Usd.TimeCode(raw_time))
        if values is None or len(values) != particle_count or any(not math.isfinite(float(v)) for v in values):
            raise RuntimeError("Native activation count/values disagree with the particle array")
        active = [float(v) for v in values if v >= 0.]
        if not active:
            raise RuntimeError("Native activation sample contains no nonnegative muscle activation")
        maximum = max(active)
        level = round(maximum * 5.)
        levels.append(level if 0 <= level <= 5 and abs(maximum - level / 5.) <= 1e-5 else None)
    blocks = _curve_activation_blocks(levels)

    def read_points(index):
        values = points.Get(Usd.TimeCode(times[index]))
        if values is None or len(values) != particle_count:
            raise RuntimeError("Native USD particle topology changed")
        if any(not math.isfinite(float(c)) for point in values for c in point):
            raise RuntimeError("Native USD contains a non-finite particle position")
        return values

    selected, provenance, previous = [], [], -1
    for (name, accepted, target, boundary_path), block in zip(states, blocks):
        boundary = json.loads(boundary_path.read_text(encoding="utf-8"))
        if (not isinstance(boundary, list) or len(boundary) != len(indices)
                or any(not isinstance(p, (tuple, list)) or len(p) != 3
                       or any(not math.isfinite(float(c)) for c in p) for p in boundary)):
            raise RuntimeError("Accepted procedural boundary topology/values mismatch: " + name)
        found = None
        # Latest valid state within this unique plateau; never pick merely the nearest pose.
        for candidate in range(block["last"], max(block["first"] + 5, previous), -1):
            values = read_points(candidate)
            error = _curve_boundary_error(values, boundary, indices, True)
            if error >= .01:
                continue
            history_indices = [candidate - 6, candidate - 4, candidate - 2, candidate]
            if history_indices[0] < block["first"]:
                continue
            history = [read_points(index) for index in history_indices[:-1]] + [values]
            drifts = [_curve_boundary_error(a, b, indices) for a, b in zip(history, history[1:])]
            if any(drift >= .005 for drift in drifts):
                continue
            found = (candidate, error, history_indices, drifts)
            break
        if found is None:
            raise RuntimeError("No accepted native boundary with three strict 1000-sweep stability windows: " + name)
        candidate, error, history_indices, drifts = found
        selected.append(candidate)
        previous = candidate
        provenance.append({"state": name, "curve_index": accepted["curve_index"],
            "animation_time_s": accepted["animation_time_s"], "activation": target,
            "source_sample_index": candidate, "source_time_s": times[candidate],
            "activation_block_sample_indices": [block["first"], block["last"]],
            "boundary_file": str(boundary_path), "boundary_sha256": _curve_sha256(boundary_path),
            "boundary_max_error_cm": error, "strict_history_sample_indices": history_indices,
            "strict_history_source_times_s": [times[index] for index in history_indices],
            "strict_window_max_boundary_drifts_cm": drifts,
            "reported_frames": accepted["frames"], "reported_gs_sweeps": accepted["gs_sweeps"]})
        del boundary

    output_times = curve_export_times()
    output_indices = selected + [selected[-1], selected[-1]]
    destination.parent.mkdir(parents=True, exist_ok=True)
    derived = Usd.Stage.CreateNew(str(destination))
    if derived is None:
        raise RuntimeError("Cannot create derived curve USD")
    derived.GetRootLayer().TransferContent(stage.GetRootLayer())
    attribute_records = []
    for attribute, original_times in animated:
        target_attribute = derived.GetAttributeAtPath(attribute.GetPath())
        if not target_attribute.IsValid():
            raise RuntimeError("Derived layer lost native attribute: " + str(attribute.GetPath()))
        for raw_time in original_times:
            target_attribute.ClearAtTime(Usd.TimeCode(raw_time))
        for source_index, output_time in zip(output_indices, output_times):
            value = attribute.Get(Usd.TimeCode(times[source_index]))
            if value is None or not target_attribute.Set(value, Usd.TimeCode(output_time)):
                raise RuntimeError("Cannot preserve selected native attribute: " + str(attribute.GetPath()))
        if list(target_attribute.GetTimeSamples()) != output_times:
            raise RuntimeError("Derived attribute does not contain exactly the 13 selected/hold times")
        for source_index, output_time in zip(output_indices, output_times):
            if target_attribute.Get(Usd.TimeCode(output_time)) != attribute.Get(Usd.TimeCode(times[source_index])):
                raise RuntimeError("Selected native attribute values changed: " + str(attribute.GetPath()))
        attribute_records.append({"path": str(attribute.GetPath()), "original_samples": len(original_times),
                                  "derived_samples": 13, "selected_values_equal_source": True})
    derived.SetStartTimeCode(output_times[0])
    derived.SetEndTimeCode(output_times[-1])
    if not derived.GetRootLayer().Save():
        raise RuntimeError("Cannot persist derived curve USD")
    if _curve_sha256(source) != original_sha or source.stat().st_size != original_size:
        raise RuntimeError("Native input USD changed during derived export")
    result = {"builder_revision": 1, "usd_path": str(destination),
        "sha256": _curve_sha256(destination), "size_bytes": destination.stat().st_size,
        "source_cache": {"usd_path": str(source), "sha256": original_sha, "size_bytes": original_size},
        "source_samples": len(times), "source_points_prim": str(prim.GetPath()),
        "particle_count": particle_count, "boundary_corner_count": len(indices),
        "selected_native_states": provenance, "derived_samples": 13,
        "derived_sample_times_s": output_times, "requested_native_geometry_cache_frames": 11,
        "native_geometry_cache_frame_rate": 30, "source_geometry_unchanged": True,
        "terminal_duplicate_holds": 2,
        "terminal_hold_reason": "Stock CreateGeometryCache computes interval count without +1; two exact terminal duplicates avoid exclusive-end and float truncation.",
        "retiming_clock": "Native float32 CurrentTime += float32(1/30), starting at zero; GC frames start at0.",
        "selection": "Latest accepted surface match inside each unique chronological activation plateau, with three strict 2-sample/1000-GS stability windows.",
        "bone_invariance": report["bone_invariance"], "attributes": attribute_records,
        "scope": "Exact selected full native particle arrays; final GeometryCache uses native lossy compression."}
    manifest_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if "REQUEST" in globals():
    action = REQUEST.get("action","inspect")
    if action=="prepare":
        RESULT = prepare()
    elif action=="run":
        RESULT = run(SESSION_OUTPUT)
    elif action=="finalize":
        RESULT = finalize(REQUEST.get("report"))
    elif action=="export":
        RESULT = export()
    else:
        RESULT = _read(MANIFEST) if MANIFEST.is_file() else {"prepared":PREPARED.is_file(),"native_gc_exported":False}
