"""Three-second native cached section-8 viewer, separate from all training data."""

import hashlib
import json
import math
from pathlib import Path
import time


from emil_tutorial_curve_cache import BASE, ROOT, LEVEL as DATASET_LEVEL, COLLECTION, TRACK, CONTENT, DATA, MANIFEST


LEVEL = ROOT+"/L_RightCurveViewerV1"
TAG = "TutorialRightCurveCachePlayback"
VIEW_DIRECTORY = CONTENT/ROOT[len("/Game/"):]/"Cache/USDViewSlow"
VIEW_MANIFEST = DATA/"curve-viewer.json"
ML_ASSET = BASE+"/ML/MLD_RightSkinCurvesV1"


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path,value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2),encoding="utf-8")
    temporary.replace(path)


def playback_manager(world):
    import unreal
    managers = [actor for actor in unreal.GameplayStatics.get_all_actors_of_class(world,unreal.ChaosCacheManager)
                if TAG in map(str,actor.tags)]
    if len(managers)!=1:
        raise RuntimeError("Prepare exactly one separately tagged curve-cache playback manager")
    return managers[0]


def _cached_solver(world):
    """Disable FEM before PIE creates the private viewer's solver."""
    import unreal
    actors = unreal.GameplayStatics.get_all_actors_of_class(world,unreal.DeformableSolverActor)
    if len(actors)!=1:
        raise RuntimeError("The private curve viewer needs exactly one solver")
    solver = actors[0].get_editor_property("solver_component")
    timing = solver.get_editor_property("solver_timing")
    timing.set_editor_property("NumSubSteps",1)
    timing.set_editor_property("NumSolverIterations",1)
    solver.set_editor_property("solver_timing",timing)
    constraints = solver.get_editor_property("solver_constraints")
    constraints.set_editor_property("enable_position_targets",False)
    constraints.set_editor_property("enable_kinematics",False)
    corotated = constraints.get_editor_property("corotated_constraints")
    corotated.set_editor_property("enable_corotated_constraint",False)
    constraints.set_editor_property("corotated_constraints",corotated)
    gs = constraints.get_editor_property("gauss_seidel_constraints")
    gs.set_editor_property("use_gauss_seidel_constraints",False)
    constraints.set_editor_property("gauss_seidel_constraints",gs)
    solver.set_editor_property("solver_constraints",constraints)
    activation = solver.get_editor_property("solver_muscle_activation")
    activation.set_editor_property("do_muscle_activation",False)
    activation.set_editor_property("override_muscle_activation_with_animated_curves",False)
    solver.set_editor_property("solver_muscle_activation",activation)
    solver.set_component_tick_enabled(False)


def prepare_playback(world=None):
    """Load a private viewer map and point its native adapter at a view-only USD."""
    import unreal
    import emil_tutorial as tutorial
    import emil_tutorial_curve_cache as dataset
    dataset._editor_only()
    manifest = _read(MANIFEST)
    prepared = manifest["prepared"]
    dataset._assert_golden(prepared["golden_pose_cache"])
    source = Path(manifest["training_usd"]["usd_path"])
    slow = build_slow_usd(manifest,VIEW_DIRECTORY/source.name)
    private_file = CONTENT/(LEVEL[len("/Game/"):]+".umap")
    if not private_file.is_file() and not unreal.EditorAssetLibrary.does_asset_exist(LEVEL):
        if unreal.EditorLoadingAndSavingUtils.load_map(DATASET_LEVEL) is None:
            raise RuntimeError("Cannot load the saved curve dataset map for a viewer copy")
        world = dataset._dataset_world()
        if not unreal.EditorLoadingAndSavingUtils.save_map(world,LEVEL):
            raise RuntimeError("Cannot create the separate curve viewer map")
    world = None
    if unreal.EditorLoadingAndSavingUtils.load_map(LEVEL) is None:
        raise RuntimeError("Cannot load the separate curve viewer map")
    world = dataset._editor_only()
    if world.get_path_name().split(".",1)[0]!=LEVEL:
        raise RuntimeError("Curve viewer preparation did not activate its private map")
    arm = dataset._verify_prepared(prepared,world)
    # Only this viewer map changes. Neither the record map nor its collection
    # and USD files are modified by configuring playback.
    subsystem = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    for manager in unreal.GameplayStatics.get_all_actors_of_class(world,unreal.ChaosCacheManager):
        subsystem.destroy_actor(manager)
    manager = subsystem.spawn_actor_from_class(unreal.ChaosCacheManager,unreal.Vector())
    manager.set_actor_label("Tutorial_RightArm_CurveCachePlayback")
    manager.set_editor_property("tags",[unreal.Name(TAG)])
    manager.set_editor_property("start_on_begin_play",False)
    manager.set_editor_property("create_new_cache_collection_asset_on_record",False)
    manager.set_editor_property("cache_mode",unreal.CacheMode.PLAY)
    manager.set_editor_property("start_mode",unreal.StartMode.TIMED)
    manager.set_editor_property("replay_events_in_static_pose_mode",False)
    collection = unreal.load_asset(COLLECTION)
    if collection is None:
        raise RuntimeError("Finalize the private native curve cache before viewing it")
    manager.set_cache_collection(collection)
    manager.set_editor_property("observed_components",[])
    manager.find_or_add_observed_component(arm.get_editor_property("flesh_component"),TRACK)
    observed = list(manager.get_editor_property("observed_components"))
    if len(observed)!=1:
        raise RuntimeError("Native curve playback must observe exactly one Flesh component")
    observed[0].set_editor_property("playback_enabled",True)
    observed[0].set_editor_property("usd_cache_directory",unreal.DirectoryPath(ROOT+"/Cache/USDViewSlow"))
    manager.set_editor_property("observed_components",observed)
    _cached_solver(world)
    tutorial.layer(arm,"skin")
    if not unreal.EditorLoadingAndSavingUtils.save_map(world,LEVEL):
        raise RuntimeError("Cannot persist the private cached-curve viewer map")
    dataset._assert_golden(prepared["golden_pose_cache"])
    result = {"level":LEVEL,"playback_manager":manager.get_path_name(),"slow_cache":slow,
        "source_animation":prepared["animation"],"source_rate":1/9,"ml_asset":ML_ASSET,
        "first_sample_at_zero":True,"skeleton_delay_frames":0,"fem_enabled":False,
        "layers":["muscles","fat","skin"],"native_playback_validated":False}
    _write(VIEW_MANIFEST,result)
    return result


def require_curve_ml_asset(ml_asset_path=None):
    import emil_tutorial_ml_view
    asset,tags = emil_tutorial_ml_view._trained_asset(ml_asset_path or ML_ASSET)
    if int(tags["MLDeformer.Trained.NumCurves"] or 0)!=1:
        raise RuntimeError("The separate curve ML asset must be trained with the BicepsActivation input")
    return asset.get_path_name()


def initialize_runtime(runtime):
    """Initialize independent playback bookkeeping; FRAME11 starts both clocks."""
    viewer = _read(VIEW_MANIFEST)
    slow = viewer["slow_cache"]
    if _curve_view_fingerprint(slow)["sha256"]!=slow["sha256"]:
        raise RuntimeError("Curve viewer USD changed after preparation")
    if runtime["USE_ML_SKIN"]:
        import emil_tutorial_ml_view
        asset = require_curve_ml_asset(runtime["ML_ASSET_PATH"])
        skin = runtime["MESHES"]["Skin"]
        if skin.get_skinned_asset()!=emil_tutorial_ml_view.trained_skin(asset) or skin.get_num_bones()!=87:
            raise RuntimeError("The curve viewer skin does not match the trained native87-bone input mesh")
        viewer = dict(viewer,ml_asset=asset)
    runtime["CURVE_CACHE_STATE"] = {"viewer":viewer,"epoch":0,"step":0,"hold":0,
        "frame_wall":[],"last_wall":time.monotonic(),"previous_boundary":None,
        "capture_views":[],"capture_value":None,"capture_ready":0,"restore_ml_weight":False}
    for mesh in runtime["MESHES"].values(): mesh.set_play_rate(1/9)
    runtime["REPORT"]["curve_cache"] = viewer
    runtime["REPORT"]["validation_scope"] = "Native cached curve playback and GPU deformation at a fixed reference skeleton; no constitutive FEM"


def start_runtime(runtime):
    """Zero-based USD and source clip start together, including after loop reset."""
    for mesh in runtime["MESHES"].values():
        mesh.stop()
        mesh.set_position(0.,False)
        mesh.set_play_rate(1/9)
        mesh.play(False)
    runtime["MANAGER"].start(0.)


def tick(runtime,delta):
    """Loop the original curve clip slowly while the native adapter streams USD."""
    import unreal
    import emil_tutorial as tutorial
    state = runtime["CURVE_CACHE_STATE"]
    meshes,report = runtime["MESHES"],runtime["REPORT"]
    now = time.monotonic()
    if not state["hold"]:
        state["frame_wall"].append(now-state["last_wall"])
        state["frame_wall"] = state["frame_wall"][-30:]
    state["last_wall"] = now
    runtime["SAMPLES"] += 1
    source_time = meshes["Bones"].get_position()
    if not math.isfinite(source_time) or not 0.<=source_time<=runtime["CLIP"].get_play_length()+1e-5:
        raise RuntimeError("Cached curve animation returned an invalid source time")
    runtime["POSITION"] = source_time
    activation = meshes["Bones"].get_anim_instance().get_curve_value("BicepsActivation")
    expected = max(0.,min(source_time*6.,2.-source_time*6.))
    if not math.isfinite(activation) or abs(activation-expected)>1e-4:
        raise RuntimeError("Cached viewer did not evaluate the original BicepsActivation curve")
    if runtime["USE_ML_SKIN"]:
        skin_activation = meshes["Skin"].get_anim_instance().get_curve_value("BicepsActivation")
        if not math.isfinite(skin_activation) or abs(skin_activation-activation)>1e-4:
            raise RuntimeError("Skin and bone components disagree on the original activation curve")
    fps = len(state["frame_wall"])/max(.001,sum(state["frame_wall"]))
    report["progress"] = {"frame":runtime["FRAME"],"animation_time_s":source_time,
        "expected_cache_time_s":source_time*9,"actual_activation_curve":activation,
        "stream_fps":fps,"cache_restarts":state["epoch"],"native_samples":runtime["SAMPLES"]}
    if runtime["FRAME"]%30==0:
        runtime["save"]()
        unreal.SystemLibrary.print_string(runtime["WORLD"],f"Emil | curve CACHE | {fps:.1f} FPS | activation {activation:.2f}",
            True,False,unreal.LinearColor(.7,1.,.8,1.),2.,unreal.Name("TutorialStatus"))
    length = runtime["CLIP"].get_play_length()
    if not runtime["TESTING"]:
        if source_time>=length-1e-6:
            start_runtime(runtime)
            state["epoch"] += 1
        return
    plan = [("rising",1,0),("peak",5,0),("released",10,0)]
    if runtime["LOOP_TEST"]: plan.append(("restarted-peak",5,1))
    label,index,epoch = plan[state["step"]]
    if not state["hold"]:
        if state["epoch"]<epoch:
            if source_time>=length-1e-6:
                start_runtime(runtime)
                state["epoch"] += 1
            return
        if source_time+1e-6<index/30: return
        runtime["SOLVER"].set_component_tick_enabled(False)
        for mesh in meshes.values(): mesh.stop()
        state["held_time"],state["hold"] = source_time,1
        return
    state["hold"] += 1
    if state["hold"]<5: return
    key = f"{label}-frame-{index:03d}"
    if state["hold"]==5:
        from pxr import Usd
        metadata = state["viewer"]["slow_cache"]
        stage = Usd.Stage.Open(metadata["usd_path"])
        prim = next(p for p in stage.Traverse() if p.GetAttribute("points").IsValid())
        attr = prim.GetAttribute("points")
        ids = prim.GetAttribute("faceVertexIndices").Get()
        actual = runtime["points"]()
        values = attr.Get(Usd.TimeCode(state["held_time"]*9))
        if len(actual)!=len(ids) or any(not math.isfinite(c) for p in actual for c in p):
            raise RuntimeError("Native curve-cache boundary topology or coordinates changed")
        errors = [math.dist(point,values[particle]) for point,particle in zip(actual,ids)]
        if max(errors)>.01 or abs(state["held_time"]-index/30)>1e-4:
            raise RuntimeError("Native zero-start cache and original curve animation clocks disagree")
        bones = runtime["curve_bone_pose"]()
        reference = state.setdefault("bone_pose",bones)
        for name,value in bones.items():
            initial = reference[name]
            rotation = min(math.dist(value["rotation_xyzw"],initial["rotation_xyzw"]),
                math.dist(tuple(-v for v in value["rotation_xyzw"]),initial["rotation_xyzw"]))
            if (math.dist(value["translation_cm"],initial["translation_cm"])>1e-4 or rotation>1e-5
                    or math.dist(value["scale"],initial["scale"])>1e-5):
                raise RuntimeError("The cached curve viewer changed the fixed source bone transforms")
        report["states"][key] = {"curve_index":index,"activation":activation,"source_time_s":state["held_time"],
            "expected_cache_time_s":state["held_time"]*9,"boundary_max_error_cm":max(errors),
            "boundary_rms_error_cm":math.sqrt(sum(error*error for error in errors)/len(errors)),
            "cache_epoch":state["epoch"],"fixed_source_bones":87}
        if runtime["USE_ML_SKIN"]:
            import emil_tutorial_ml_view
            report["states"][key]["ml_skin"] = emil_tutorial_ml_view.validate_native(tutorial.actors(runtime["WORLD"]))
        state["previous_boundary"] = actual
        state["capture_views"] = ["muscles","fat","skin"] if runtime["CAPTURE"] else []
        if runtime["CAPTURE"] and runtime["USE_ML_SKIN"]: state["capture_views"].append("skin-ml-zero")
        (runtime["OUTPUT"]/(key+"-vertices.json")).write_text(json.dumps(actual))
        runtime["save"]()
        return
    if state["hold"]==6:
        drift = max(math.dist(a,b) for a,b in zip(runtime["points"](),state["previous_boundary"]))
        report.setdefault("cache_pause_drift_cm",[]).append(drift)
        if drift>1e-5: raise RuntimeError("Paused native curve-cache geometry drifts")
    if runtime["PENDING"]:
        if not runtime["PENDING"].exists():
            if now-runtime["PENDING_TIME"]>15: raise RuntimeError("Native curve screenshot did not arrive")
            return
        runtime["PENDING"] = None
        if state["restore_ml_weight"]:
            import emil_tutorial_ml_view
            actor = tutorial.actors(runtime["WORLD"])
            emil_tutorial_ml_view.set_weight(actor,1.)
            emil_tutorial_ml_view.evaluate_held_pose(actor)
            state["restore_ml_weight"] = False
    if state["capture_views"] or state["capture_value"]:
        if state["capture_value"] is None:
            value = state["capture_views"].pop(0)
            state["capture_value"] = value
            if value=="skin-ml-zero":
                import emil_tutorial_ml_view
                emil_tutorial_ml_view.set_weight(tutorial.actors(runtime["WORLD"]),0.)
                state["restore_ml_weight"] = True
            tutorial.layer(tutorial.actors(runtime["WORLD"]),"skin" if value=="skin-ml-zero" else value)
            unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_invalidate_viewports()
            state["capture_ready"] = runtime["FRAME"]+5
            return
        if runtime["FRAME"]<state["capture_ready"]: return
        value,state["capture_value"] = state["capture_value"],None
        if runtime["USE_ML_SKIN"] and value in ("skin","skin-ml-zero"):
            import emil_tutorial_ml_view
            actor = tutorial.actors(runtime["WORLD"])
            evaluation = emil_tutorial_ml_view.evaluate_held_pose(actor)
            weights = evaluation["after"]
            expected_weight = 0. if value=="skin-ml-zero" else 1.
            actual = weights["components"][0]
            if abs(actual["mean_morph_weight"]-expected_weight)>1e-6:
                raise RuntimeError("The held-curve native ML weights did not update before capture")
            report["states"][key].setdefault("ml_render_comparison",{})[value] = weights
            report["states"][key].setdefault("held_native_ml_evaluations",{})[value] = evaluation
        runtime["PENDING"] = runtime["OUTPUT"]/(key+"-"+value+".png")
        runtime["PENDING_TIME"] = now
        report["capture_request"] = str(runtime["PENDING"])
        runtime["native_screenshot"](runtime["PENDING"])
        runtime["save"]()
        return
    state["step"] += 1
    if state["step"]==len(plan):
        report["ok"] = True
        runtime["finish"]()
        return
    state["hold"],state["last_wall"] = 0,now
    for mesh in meshes.values(): mesh.play(False)
    runtime["SOLVER"].set_component_tick_enabled(True)


def _curve_view_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _curve_view_fingerprint(record):
    path = Path(record["usd_path"]).resolve()
    if not path.is_file() or path.stat().st_size != record["size_bytes"]:
        raise RuntimeError("Curve source USD size differs from its finalized manifest: " + str(path))
    digest = _curve_view_sha256(path)
    if digest != record["sha256"]:
        raise RuntimeError("Curve source USD hash differs from its finalized manifest: " + str(path))
    return {"usd_path": str(path), "sha256": digest, "size_bytes": path.stat().st_size}


def _curve_view_source_contract(dataset):
    if dataset.get("native_gc_exported") is not True:
        raise RuntimeError("Export and validate the native curve Geometry Cache before preparing its viewer")
    if dataset.get("native_gc_frame_count") != 11:
        raise RuntimeError("Curve viewer requires eleven validated native Geometry Cache frames")
    if dataset.get("training_custom_range") != [0, 10]:
        raise RuntimeError("Curve viewer requires native source frames 0..10")
    training, native = dataset["training_usd"], dataset["native_recording"]
    if (training.get("derived_samples") != 13
            or training.get("requested_native_geometry_cache_frames") != 11
            or training.get("native_geometry_cache_frame_rate") != 30
            or len(training.get("selected_native_states", [])) != 11):
        raise RuntimeError("Curve viewer needs the finalized thirteen-sample USD for eleven native states")
    if [state.get("curve_index") for state in training["selected_native_states"]] != list(range(11)):
        raise RuntimeError("Curve viewer source states are missing or reordered")
    source_record = _curve_view_fingerprint(training)
    native_record = _curve_view_fingerprint(native)
    original = training["source_cache"]
    if (Path(original["usd_path"]).resolve() != Path(native_record["usd_path"])
            or original["sha256"] != native_record["sha256"]
            or original["size_bytes"] != native_record["size_bytes"]):
        raise RuntimeError("Selected curve USD provenance refers to a different native recording")
    cache_entries = dataset.get("geometry_cache", {}).get("geometry_caches")
    if cache_entries is not None:
        if len(cache_entries) != 1 or (cache_entries[0].get("start_frame"), cache_entries[0].get("end_frame")) != (0, 10):
            raise RuntimeError("Native curve Geometry Cache range was not validated as 0..10")
    return training, source_record, native_record


def build_slow_usd(dataset_manifest, destination):
    """Copy exact first-eleven native arrays and stretch only authored times by nine."""
    from pxr import Usd

    training, source_record, native_record = _curve_view_source_contract(dataset_manifest)
    source = Path(source_record["usd_path"])
    destination = Path(destination).resolve()
    if (destination in (source, Path(native_record["usd_path"]))
            or destination.name != source.name or destination.suffix.lower() not in (".usd", ".usda", ".usdc")):
        raise ValueError("Viewer USD must be a distinct derived file retaining the native component basename")
    manifest_path = destination.with_suffix(destination.suffix + ".provenance.json")
    original = Usd.Stage.Open(str(source), load=Usd.Stage.LoadNone)
    if original is None or original.GetRootLayer().subLayerPaths:
        raise RuntimeError("Expected one readable monolithic selected curve USD")
    animated = [(attribute, list(attribute.GetTimeSamples()))
                for prim in original.Traverse() for attribute in prim.GetAttributes()
                if attribute.GetTimeSamples()]
    point_sets = [(attribute, times) for attribute, times in animated if attribute.GetName() == "points"]
    if len(point_sets) != 1:
        raise RuntimeError("Curve viewer requires exactly one animated native points prim")
    points, all_times = point_sets[0]
    if (len(all_times) != 13 or any(not math.isfinite(time) for time in all_times)
            or any(b <= a for a, b in zip(all_times, all_times[1:]))
            or all_times != training["derived_sample_times_s"] or all_times[0] != 0.):
        raise RuntimeError("Selected curve USD does not contain its declared thirteen-sample clock starting at zero")
    for attribute, times in animated:
        if len(times) > 1 and times != all_times:
            raise RuntimeError("Selected animated attribute has a different native clock: " + str(attribute.GetPath()))
    source_times = all_times[:11]
    slow_times = [time * 9. for time in source_times]
    if any(not math.isfinite(time) for time in slow_times) or any(b <= a for a, b in zip(slow_times, slow_times[1:])):
        raise RuntimeError("Curve viewer retiming must remain finite and strictly increasing")
    duration = slow_times[-1] - slow_times[0]
    if abs(duration - 3.) > 1e-5:
        raise RuntimeError("Ninefold curve retiming did not produce the expected approximately three-second clip")
    if destination.exists() or manifest_path.exists():
        if not destination.is_file() or not manifest_path.is_file():
            raise ValueError("Partial curve viewer output exists; choose an explicit new revision")
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (previous.get("builder_revision") != 1 or previous.get("usd_path") != str(destination)
                or previous.get("source_cache") != source_record
                or previous.get("native_source_cache") != native_record
                or previous.get("source_sample_times_s") != source_times
                or previous.get("slow_sample_times_s") != slow_times
                or previous.get("samples") != 11 or previous.get("view_only") is not True
                or previous.get("source_rate") != 1. / 9.
                or previous.get("size_bytes") != destination.stat().st_size
                or previous.get("sha256") != _curve_view_sha256(destination)):
            raise ValueError("Existing curve viewer provenance differs; choose an explicit new revision")
        if (_curve_view_fingerprint(training) != source_record
                or _curve_view_fingerprint(dataset_manifest["native_recording"]) != native_record):
            raise RuntimeError("A curve source changed during verified viewer reuse")
        return dict(previous, reused_verified_viewer=True)

    first = points.Get(Usd.TimeCode(source_times[0]))
    last = points.Get(Usd.TimeCode(source_times[-1]))
    if first is None or last is None or not len(first) or len(first) != len(last):
        raise RuntimeError("Curve viewer source has empty or inconsistent particle arrays")
    count = len(first)
    for raw_time in source_times:
        values = points.Get(Usd.TimeCode(raw_time))
        if values is None or len(values) != count or any(not math.isfinite(float(c)) for point in values for c in point):
            raise RuntimeError("Curve viewer source particle topology/values changed")
    # The source's two exporter padding samples must be exact terminal copies.
    for padding_time in all_times[11:]:
        if points.Get(Usd.TimeCode(padding_time)) != last:
            raise RuntimeError("Selected curve USD has nonterminal geometry in its declared padding samples")
    seam = {"supported": False, "reason": "No static faceVertexIndices attribute"}
    faces = points.GetPrim().GetAttribute("faceVertexIndices")
    if faces.IsValid() and not faces.GetTimeSamples():
        ids = [int(value) for value in faces.Get()]
        if not ids or len(ids) % 3 or min(ids) < 0 or max(ids) >= count:
            raise RuntimeError("Curve viewer source boundary topology is invalid")
        differences = [math.dist(first[index], last[index]) for index in ids]
        seam = {"supported": True, "boundary_corners": len(ids),
            "max_cm": max(differences), "rms_cm": math.sqrt(sum(value * value for value in differences) / len(differences)),
            "scope": "First versus last exact selected boundary; restarting the viewer does not alter this seam"}

    destination.parent.mkdir(parents=True, exist_ok=True)
    derived = Usd.Stage.CreateNew(str(destination))
    if derived is None:
        raise RuntimeError("Cannot create derived curve viewer USD")
    derived.GetRootLayer().TransferContent(original.GetRootLayer())
    attributes = []
    for attribute, times in animated:
        target = derived.GetAttributeAtPath(attribute.GetPath())
        if not target.IsValid():
            raise RuntimeError("Curve viewer copy lost a native attribute: " + str(attribute.GetPath()))
        for raw_time in times:
            target.ClearAtTime(Usd.TimeCode(raw_time))
        for raw_time, slow_time in zip(source_times, slow_times):
            value = attribute.Get(Usd.TimeCode(raw_time))
            if value is None or not target.Set(value, Usd.TimeCode(slow_time)):
                raise RuntimeError("Cannot preserve selected viewer attribute: " + str(attribute.GetPath()))
        if list(target.GetTimeSamples()) != slow_times:
            raise RuntimeError("Curve viewer attribute does not contain exactly eleven retimed samples")
        for raw_time, slow_time in zip(source_times, slow_times):
            if target.Get(Usd.TimeCode(slow_time)) != attribute.Get(Usd.TimeCode(raw_time)):
                raise RuntimeError("Curve viewer changed a native attribute value: " + str(attribute.GetPath()))
        attributes.append({"path": str(attribute.GetPath()), "source_samples": len(times),
            "viewer_samples": 11, "selected_values_equal_source": True})
    derived.SetStartTimeCode(slow_times[0])
    derived.SetEndTimeCode(slow_times[-1])
    if not derived.GetRootLayer().Save():
        raise RuntimeError("Cannot persist derived curve viewer USD")
    if (_curve_view_fingerprint(training) != source_record
            or _curve_view_fingerprint(dataset_manifest["native_recording"]) != native_record):
        raise RuntimeError("A curve source changed during viewer retiming")
    result = {"builder_revision": 1, "usd_path": str(destination),
        "sha256": _curve_view_sha256(destination), "size_bytes": destination.stat().st_size,
        "source_cache": source_record, "native_source_cache": native_record,
        "source_sample_times_s": source_times, "slow_sample_times_s": slow_times,
        "source_samples": 13, "samples": 11, "dropped_terminal_padding_samples": 2,
        "source_rate": 1. / 9., "retime_scale": 9., "exact_duration_s": duration,
        "duration_s": duration, "first_raw_time_s": slow_times[0], "last_raw_time_s": slow_times[-1],
        "source_geometry_unchanged": True, "selected_arrays_equal_source": True,
        "velocity_arrays_preserved": True, "activation_arrays_preserved": True,
        "static_attributes_preserved": True, "view_only": True,
        "restart_seam": seam, "attributes": attributes,
        "scope": "Viewer-only ninefold retiming of exact native equilibria; no geometry, velocity, activation or solver edits"}
    manifest_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if "REQUEST" in globals():
    RESULT = prepare_playback() if REQUEST.get("action")=="prepare" else _read(VIEW_MANIFEST)
