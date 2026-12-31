"""Record genuine native Flesh equilibria for the fixed interactive arm.

This module never synthesizes deformation. All labels are published native
particle positions and a separately recorded Chaos USD stream.
"""
import importlib
import json
import math
from pathlib import Path
import time
import traceback

import unreal
from emil_tutorial_interactive_assets import ROOT, DATA, LEVEL, CURVES, editor_only, write

ANIMATION = ROOT + "/A_InteractiveTrainingV1"
BENCH_ANIMATION = ROOT + "/A_InteractiveBenchmarkV1"
HANDLE = WORLD = SOLVER = MANAGER = BOUNDARY = None
MESHES = {}
REPORT = {}
POSE_STEP_DEGREES = None
REVIEW_HOLD = False
RAMP = None
EXACT_REFERENCE_PREFLIGHT_ANGLE = None


def plan(benchmark=False):
    if benchmark:
        return [{"angle_deg":75., "activations":list(a)} for a in ((0,0,0),(1,1,0),(0,0,0))]
    # Independent flexor inputs, antagonist effort and coactivation at each pose.
    activations = ((0,0,0),(.5,.5,0),(1,1,0),(1,0,0),(0,1,0),
                   (0,0,.5),(0,0,1),(.5,.5,.5),(1,1,1))
    return [{"angle_deg":float(q),"activations":list(a)}
            for q in (15,45,75,105,135,160) for a in activations]


def _uniform_curve_settings():
    """Own float32 samples at every authored frame; no quantized key times."""
    path = ROOT+"/CCS_InteractiveUniformV1"
    class_path = "/Script/Engine.AnimCurveCompressionCodec_UniformIndexable"
    codec_class = unreal.load_class(None,class_path)
    if codec_class is None:
        raise RuntimeError("The installed native Uniform Indexable curve codec is unavailable")
    settings = unreal.load_asset(path)
    if settings is None:
        settings = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
            path.rsplit("/",1)[1],ROOT,unreal.AnimCurveCompressionSettings,
            unreal.AnimCurveCompressionSettingsFactory())
        if settings is None:
            raise RuntimeError("Cannot create the owned interactive curve settings")
        codec = unreal.new_object(codec_class,outer=settings,name="UniformIndexable")
        settings.set_editor_property("codec",codec)
        if not unreal.EditorAssetLibrary.save_loaded_asset(settings,only_if_is_dirty=False):
            raise RuntimeError("Cannot save the owned native Uniform Indexable curve codec")
    if not isinstance(settings,unreal.AnimCurveCompressionSettings):
        raise RuntimeError("The owned interactive curve settings have the wrong class")
    codec = settings.get_editor_property("codec")
    if codec is None or codec.get_class().get_path_name()!=class_path:
        raise RuntimeError("The owned interactive curve codec changed")
    return settings


def _finish_interactive_compression(clip):
    """Invalidate only these two unused owned clips through public native APIs."""
    import ctypes
    from emil_tutorial_ml import _NativeTrainingAPI
    from emil_tutorial_standalone import _finish_compression
    if clip.get_path_name().split(".",1)[0] not in (ANIMATION,BENCH_ANIMATION):
        raise RuntimeError("Only the exact interactive training/benchmark clips may be recompressed")
    api = _NativeTrainingAPI()
    api.dlls["engine"] = ctypes.PyDLL(str(Path(api.dlls["core"]._name).with_name("UnrealEditor-Engine.dll")))
    wait = api._function("engine","?WaitOnExistingCompression@UAnimSequence@@QEAAX_N@Z",
        None,[ctypes.c_void_p,ctypes.c_bool])
    clear = api._function("engine","?ClearAllCachedCookedPlatformData@UAnimSequence@@UEAAXXZ",
        None,[ctypes.c_void_p])
    pointer = api.pointer(clip)
    wait(pointer,True)
    clear(pointer)
    _finish_compression(clip)  # Current settings DDC key, wait, compressed-data-valid check.


def _animation_preflight(clip,mesh,rows,benchmark):
    """Read every native COMPRESSED label before spending time on FEM."""
    from emil_bench import reference
    from emil_bench_rig import build_tracks
    from emil_tutorial_interactive_assets import ANGLE_ANIMATION,file_record
    from emil_tutorial_standalone import _pose_values,_unit_quaternion
    from emil_tutorial_interactive_ml import _protected,_assert_protected
    import emil_tutorial_ml as ml
    protected = _protected(ml)
    protected.update({record["path"]:record for record in (file_record(mesh),file_record(unreal.load_asset(ANGLE_ANIMATION)))})
    # _protected uses the same path/hash/size schema as file_record.
    try:
        records = rows+[rows[-1]]
        times = [index/30 for index in range(len(records))]
        tracks,mapping = build_tracks(reference(mesh),[math.radians(row["angle_deg"]) for row in records])
        if (EXACT_REFERENCE_PREFLIGHT_ANGLE is not None
                and abs(EXACT_REFERENCE_PREFLIGHT_ANGLE-math.degrees(mapping["rest_flexion_rad"]))>1e-9):
            raise RuntimeError("The direct reference-pose check must use the actual mesh reference angle")
        names,raw = _pose_values(clip,mesh,times,source_raw=True)
        _,compressed = _pose_values(clip,mesh,times)
        _,angle = _pose_values(unreal.load_asset(ANGLE_ANIMATION),mesh,
            [row["angle_deg"]/30 for row in records])
        if len(names)!=87 or set(map(str,names))!=set(tracks):
            raise RuntimeError("Native preflight did not evaluate the complete fixed87-bone rig")
        max_curve=max_raw_curve=max_difference=0.
        maxima={"position_cm":0.,"unit_quaternion":0.,"scale":0.,
                "angle_clip_position_cm":0.,"angle_clip_unit_quaternion":0.,"angle_clip_scale":0.,
                "raw_compressed_position_cm":0.,"raw_compressed_unit_quaternion":0.,"raw_compressed_scale":0.}
        frames=[]
        reference_angle_clip_error = {"position_cm":0.,"unit_quaternion":0.,"scale":0.}
        import struct
        def native_floats(values):
            return [struct.unpack("<f",struct.pack("<f",value))[0] for value in values]
        def errors(a,b):
            qa,_ = _unit_quaternion(a["rotation_xyzw"])
            qb,_ = _unit_quaternion(b["rotation_xyzw"])
            return (math.dist(a["translation_cm"],b["translation_cm"]),
                min(math.dist(qa,qb),math.dist(qa,[-value for value in qb])),
                max(abs(x-y) for x,y in zip(a["scale"],b["scale"])))
        for index,(row,authored,evaluated,angle_pose) in enumerate(zip(records,raw,compressed,angle)):
            if set(authored["curves"])!=set(CURVES) or set(evaluated["curves"])!=set(CURVES):
                raise RuntimeError("Native interactive animation has missing or additional activation curves")
            actual=[evaluated["curves"][name] for name in CURVES]
            raw_values=[authored["curves"][name] for name in CURVES]
            for expected,r,c in zip(row["activations"],raw_values,actual):
                max_curve=max(max_curve,abs(c-expected));max_raw_curve=max(max_raw_curve,abs(r-expected))
                max_difference=max(max_difference,abs(c-r))
            for name,track in tracks.items():
                expected={"translation_cm":native_floats(track["position_cm"]),
                    "rotation_xyzw":native_floats(track["rotations_xyzw"][index]),"scale":native_floats(track["scale"])}
                for pose in (authored,evaluated):
                    p,q,s=errors(pose["bones"][name],expected)
                    for key,value in zip(("position_cm","unit_quaternion","scale"),(p,q,s)):
                        maxima[key]=max(maxima[key],value)
                p,q,s=errors(evaluated["bones"][name],angle_pose["bones"][name])
                if EXACT_REFERENCE_PREFLIGHT_ANGLE is not None and abs(row["angle_deg"]-EXACT_REFERENCE_PREFLIGHT_ANGLE)<1e-9:
                    # The old angle clip is interpolated off its authored grid.
                    # The exact reference control instead uses all 87 native
                    # raw/compressed bones vs build_tracks(reference, ref_angle)
                    # above, under the same precision bounds. Record the old
                    # clip's interpolation error separately, never hide it.
                    for key,value in zip(reference_angle_clip_error,(p,q,s)):
                        reference_angle_clip_error[key]=max(reference_angle_clip_error[key],value)
                else:
                    for key,value in zip(("angle_clip_position_cm","angle_clip_unit_quaternion","angle_clip_scale"),(p,q,s)):
                        maxima[key]=max(maxima[key],value)
                p,q,s=errors(authored["bones"][name],evaluated["bones"][name])
                for key,value in zip(("raw_compressed_position_cm","raw_compressed_unit_quaternion","raw_compressed_scale"),(p,q,s)):
                    maxima[key]=max(maxima[key],value)
            frames.append({"index":index,"time_s":times[index],"angle_deg":row["angle_deg"],
                "expected":row["activations"],"raw":raw_values,"compressed":actual})
        # Keep the already measured native pose precision bounds separate from
        # activation accuracy. RAW-to-COMPRESSED local translations can differ
        # by 9.17066e-5 cm even with the full-precision ACL codec. Both compressed
        # clips must still agree to 1e-5, as must all authored activations.
        bone_tolerances={key:(1e-4 if key in ("position_cm","raw_compressed_position_cm") else 1e-5)
            for key in maxima}
        if (max(max_curve,max_raw_curve,max_difference)>1e-5
                or any(maxima[key]>limit for key,limit in bone_tolerances.items())):
            raise RuntimeError("Native interactive compressed preflight failed: "+str({
                "curves":max_curve,"raw_curves":max_raw_curve,"raw_compressed_difference":max_difference,**maxima}))
        settings=clip.get_editor_property("curve_compression_settings")
        return write("animation-benchmark-preflight.json" if benchmark else "animation-training-preflight.json",{
            "ok":True,"animation":file_record(clip),"curve_compression_settings":file_record(settings),
            "codec":settings.get_editor_property("codec").get_class().get_path_name(),
            "evaluation":"AnimPoseExtensions native RAW and COMPRESSED; no raw fallback",
            "num_frames":len(records),"num_bones":87,"curve_order":list(CURVES),
            "max_curve_error":max_curve,"max_raw_curve_error":max_raw_curve,
            "max_raw_compressed_curve_difference":max_difference,"bone_errors":maxima,
            "tolerance":1e-5,"bone_tolerances":bone_tolerances,"frames":frames,"source_packages_unchanged":True,
            "direct_reference_angle_deg":EXACT_REFERENCE_PREFLIGHT_ANGLE,
            "reference_vs_interpolated_angle_clip_error":reference_angle_clip_error})
    finally:
        _assert_protected(protected)


def animation(benchmark=False):
    editor_only()
    path = BENCH_ANIMATION if benchmark else ANIMATION
    rows = plan(benchmark)
    mesh = unreal.load_asset(ROOT+"/SK_RightDriver")
    clip = unreal.load_asset(path)
    if clip is None:
        from emil_bench import reference
        from emil_bench_rig import build_tracks
        # The repeated terminal state is a real hold for native cache export.
        records = rows+[rows[-1]]
        tracks, _ = build_tracks(reference(mesh),[math.radians(r["angle_deg"]) for r in records])
        factory = unreal.AnimSequenceFactory()
        factory.set_editor_property("target_skeleton",mesh.skeleton)
        clip = unreal.AssetToolsHelpers.get_asset_tools().create_asset(path.rsplit("/",1)[1],ROOT,unreal.AnimSequence,factory)
        c = clip.get_editor_property("controller")
        c.open_bracket("Native interactive training poses and muscle curves",False)
        try:
            c.set_frame_rate(unreal.FrameRate(30,1),False)
            c.set_number_of_frames(unreal.FrameNumber(len(rows)),False)
            for name,t in tracks.items():
                c.add_bone_curve(name,False)
                if not c.set_bone_track_keys(name,[unreal.Vector(*t["position_cm"])]*len(records),
                        [unreal.Quat(*q) for q in t["rotations_xyzw"]],
                        [unreal.Vector(*t["scale"])]*len(records),False):
                    raise RuntimeError("Cannot author native training track "+name)
            for column,name in enumerate(CURVES):
                identifier = unreal.AnimationCurveIdentifierExtensions.set_curve_identifier(
                    unreal.AnimationCurveIdentifier(),name,unreal.RawCurveTrackTypes.RCT_FLOAT)
                if not c.add_curve(identifier,0,False) or not c.set_curve_keys(identifier,
                    [unreal.RichCurveKey(time=i/30,value=float(row["activations"][column]),
                        interp_mode=unreal.RichCurveInterpMode.RCIM_LINEAR) for i,row in enumerate(records)],False):
                    raise RuntimeError("Cannot author native training curve "+name)
        finally:
            c.close_bracket(False)
        from emil_tutorial_standalone import _lossless_bone_settings
        clip.set_editor_property("bone_compression_settings",_lossless_bone_settings())
    clip.set_editor_property("curve_compression_settings",_uniform_curve_settings())
    _finish_interactive_compression(clip)
    if not unreal.EditorAssetLibrary.save_loaded_asset(clip,only_if_is_dirty=False):
        raise RuntimeError("Cannot save the lossless interactive animation")
    _animation_preflight(clip,mesh,rows,benchmark)
    return clip,rows


def prepare(benchmark=False):
    editor_only()
    world = unreal.EditorLoadingAndSavingUtils.load_map(LEVEL)
    from emil_tutorial import actors,meshes
    arm = actors(world)
    clip,rows = animation(benchmark)
    for mesh in meshes(arm).values():
        mesh.override_animation_data(clip,False,False,0.,1.)
    if not benchmark:
        import emil_tutorial_cache
        emil_tutorial_cache.prepare(world,arm,ROOT)
    unreal.EditorLoadingAndSavingUtils.save_map(world,LEVEL)
    return write("benchmark-prepare.json" if benchmark else "dataset-prepare.json",
        {"animation":clip.get_path_name(),"states":rows,"level":LEVEL,"source":"native Flesh only"})


def save():
    if REPORT:
        path = Path(REPORT["report_path"])
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(REPORT,indent=2,allow_nan=False),encoding="utf-8")
        for attempt in range(6):
            try:
                temp.replace(path)
                return
            except PermissionError:
                if attempt == 5: raise
                time.sleep(.01 * (attempt + 1))


def stop():
    global HANDLE,WORLD,SOLVER,MANAGER,BOUNDARY,RAMP
    if HANDLE is not None:
        unreal.unregister_slate_post_tick_callback(HANDLE)
        HANDLE = None
    if MANAGER is not None:
        MANAGER.stop()
    if WORLD is not None:
        if SOLVER is not None: SOLVER.set_component_tick_enabled(False)
        unreal.SystemLibrary.execute_console_command(WORLD,"t.OverrideFPS 0")
        unreal.SystemLibrary.execute_console_command(WORLD,"p.Chaos.DebugDraw.Deformable.SimulationMesh 0")
    WORLD = SOLVER = MANAGER = BOUNDARY = None
    RAMP = None
    MESHES.clear()


def hold_for_review():
    """Stop callbacks only after every requested native state has converged."""
    global HANDLE
    if (WORLD is None or REPORT.get("finished") or len(REPORT["states"]) != len(REPORT["plan"])
            or not all(state.get("converged") for state in REPORT["states"])):
        raise RuntimeError("An unfinished native solve cannot become a quality-review checkpoint")
    if HANDLE is not None:
        unreal.unregister_slate_post_tick_callback(HANDLE)
        HANDLE = None
    SOLVER.set_component_tick_enabled(False)
    REPORT["quality_review_hold"] = {"all_states_converged_before_hold":True,
        "frame":REPORT["frame"], "solve_wall_s":time.perf_counter()-REPORT["started_qpc"],
        "purpose":"Native GPU surface review; dataset callback unregistered, no additional labels"}
    save()


def finish(error=None):
    REPORT.update(finished=True,ok=error is None,finished_wall_s=time.perf_counter()-REPORT["started_qpc"])
    if error: REPORT["error"] = error
    save()
    stop()
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_request_end_play()


def start(benchmark=False):
    global HANDLE,REPORT
    stop()
    info = prepare(benchmark)
    output = DATA / ("benchmark" if benchmark else "dataset")
    output.mkdir(parents=True,exist_ok=True)
    REPORT = {"schema":"myo.emil_interactive_native_dataset.v1","report_path":str(output/"report.json"),
        "output":str(output),"animation":info["animation"],"plan":info["states"],"benchmark":benchmark,
        "states":[],"frame":0,"index":0,"settle_frames":0,"stable_windows":0,
        "started_qpc":time.perf_counter(),"finished":False,"ok":False,
        "pose_step_degrees":POSE_STEP_DEGREES,
        "drift_threshold_cm":.005,"check_interval_gs_sweeps":1000,"budget_gs_sweeps":30000}
    save()
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_play_simulate()
    HANDLE = unreal.register_slate_post_tick_callback(tick)
    return {"submitted":True,"report":REPORT["report_path"],"states":len(info["states"])}


def initialize(world):
    global WORLD,SOLVER,MANAGER,BOUNDARY
    from emil_tutorial import actors,meshes
    WORLD = world
    arm = actors(world)
    body = arm.get_editor_property("flesh_component")
    MESHES.update(meshes(arm))
    from emil_tutorial_diagnostics import animation_compatible
    if not animation_compatible(body, MESHES["Bones"]):
        raise RuntimeError("The Flesh TransformSource does not match the actual animated bone mesh")
    REPORT["native_driver_compatible"] = True
    SOLVER = unreal.GameplayStatics.get_all_actors_of_class(world,unreal.DeformableSolverActor)[0].get_editor_property("solver_component")
    SOLVER.set_component_tick_enabled(False)
    BOUNDARY = body.get_editor_property("mesh")
    BOUNDARY.set_visibility(False)
    for name,mesh in MESHES.items():
        mesh.remove_tick_prerequisite_component(body)
        SOLVER.add_tick_prerequisite_component(mesh)
        if name!="Bones":
            mesh.call_method("SetMeshDeformer",(unreal.load_asset("/ChaosFlesh/Deformers/DG_FleshDeformer"),))
    body.add_tick_prerequisite_component(SOLVER)
    unreal.SystemLibrary.execute_console_command(world,"t.OverrideFPS 30")
    unreal.SystemLibrary.execute_console_command(world,"p.Chaos.DebugDraw.Deformable.SimulationMesh 1")
    if not REPORT["benchmark"]:
        import emil_tutorial_cache
        MANAGER = emil_tutorial_cache._managers(world)[0]
        unreal.SystemLibrary.execute_console_command(world,"p.Chaos.Caching.USD.WriteBinary 1")
    timing = SOLVER.get_editor_property("solver_timing")
    muscle = SOLVER.get_editor_property("solver_muscle_activation")
    REPORT["solver"] = {"substeps":int(timing.get_editor_property("NumSubSteps")),
        "iterations":int(timing.get_editor_property("NumSolverIterations")),
        "muscle_activation_enabled":bool(muscle.get_editor_property("do_muscle_activation")),
        "curve_override":bool(muscle.get_editor_property("override_muscle_activation_with_animated_curves")),
        "quasistatic":bool(SOLVER.get_editor_property("solver_evolution").get_editor_property("SolverQuasistatics").get_editor_property("bDoQuasistatics"))}
    audit = json.loads((DATA/"coupled.json").read_text(encoding="utf-8"))["native_audit"]
    REPORT["native_particle_count"] = audit["counts"]["Vertices"]
    REPORT["native_boundary_corner_count"] = 3*sum(g["FaceCount"] for g in audit["geometries"])
    REPORT["rig_mapping"] = json.loads((DATA/"rig.json").read_text(encoding="utf-8"))["mapping"]
    if not REPORT["solver"]["curve_override"] or not REPORT["solver"]["quasistatic"]:
        raise RuntimeError("Training requires native curve activation and quasistatics")


PREVIOUS = None
LAST_QPC = None
ADVANCE = False
DRAIN = 0


def tick(delta):
    global PREVIOUS,LAST_QPC,ADVANCE,DRAIN,RAMP
    try:
        game = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world()
        if WORLD is None:
            if game is None: return
            PREVIOUS,LAST_QPC,ADVANCE,DRAIN = None,None,False,0
            initialize(game)
        elif game is None:
            finish("PIE ended before native recording completed"); return
        REPORT["frame"] += 1
        if REPORT["frame"]==11:
            if MANAGER is not None: MANAGER.start()
            REPORT["record_start_report_frame"] = REPORT["frame"]
            SOLVER.set_component_tick_enabled(True)
        if REPORT["frame"]<12: return
        if RAMP is not None:
            RAMP["frame"] += 1
            fraction = min(1., RAMP["frame"] / RAMP["steps"])
            position = (RAMP["first"] + fraction) / 30.
            for mesh in MESHES.values(): mesh.set_position(position, False)
            REPORT["ramp_progress"] = dict(RAMP, fraction=fraction)
            if RAMP["frame"] >= RAMP["steps"] + 2:
                REPORT["index"] = RAMP["first"] + 1
                REPORT["settle_frames"] = REPORT["stable_windows"] = 0
                PREVIOUS,LAST_QPC,RAMP = None,None,None
                save()
            return
        if ADVANCE:
            if REPORT["index"]+1==len(REPORT["plan"]):
                DRAIN += 1
                if DRAIN>=7:
                    hold_for_review() if REVIEW_HOLD else finish()
                return
            if POSE_STEP_DEGREES:
                first = REPORT["index"]
                before, after = REPORT["plan"][first:first+2]
                steps = max(1, math.ceil(abs(after["angle_deg"]-before["angle_deg"]) / POSE_STEP_DEGREES),
                            math.ceil(max(abs(a-b) for a,b in zip(before["activations"], after["activations"])) / .05))
                RAMP = {"first":first,"steps":steps,"frame":0}
                ADVANCE = False
                return
            REPORT["index"] += 1
            REPORT["settle_frames"] = REPORT["stable_windows"] = 0
            for mesh in MESHES.values(): mesh.set_position(REPORT["index"]/30,False)
            PREVIOUS,LAST_QPC,ADVANCE = None,None,False
            return
        now = time.perf_counter()
        if LAST_QPC is not None:
            REPORT["last_native_frame_wall_s"] = now-LAST_QPC
        LAST_QPC = now
        index = REPORT["index"]
        row = REPORT["plan"][index]
        curves = [float(MESHES["Bones"].get_anim_instance().get_curve_value(name)) for name in CURVES]
        if any(abs(a-b)>1e-4 for a,b in zip(curves,row["activations"])):
            raise RuntimeError(f"Native activation readback differs at state {index}: {curves}")
        REPORT["settle_frames"] += 1
        sweeps = REPORT["settle_frames"]*REPORT["solver"]["substeps"]*REPORT["solver"]["iterations"]
        if sweeps%1000: return
        positions = [p.to_tuple() for p in unreal.ProceduralMeshLibrary.get_section_from_procedural_mesh(BOUNDARY,0)[0]]
        # Native procedural rendering duplicates each face's three corners;
        # its 22,242 positions are not the 3,494 unique simulation particles.
        if len(positions)!=REPORT["native_boundary_corner_count"] or any(not math.isfinite(c) or abs(c)>1000 for p in positions for c in p):
            raise RuntimeError("Native low-resolution Flesh returned invalid particles: "+str({
                "count":len(positions),"max_abs_cm":max((abs(c) for p in positions for c in p),default=None),
                "head":positions[:3]}))
        drift = max(math.dist(a,b) for a,b in zip(positions,PREVIOUS)) if PREVIOUS is not None else None
        PREVIOUS = positions
        REPORT["stable_windows"] = REPORT["stable_windows"]+1 if drift is not None and drift<.005 else 0
        REPORT["progress"] = {"state":index,"angle_deg":row["angle_deg"],"curves":curves,
            "gs_sweeps":sweeps,"max_drift_1000_sweeps_cm":drift,"stable_windows":REPORT["stable_windows"]}
        save()
        if REPORT["stable_windows"]<3:
            if sweeps>=REPORT["budget_gs_sweeps"]:
                raise RuntimeError("Native low-resolution Flesh did not converge: "+str(REPORT["progress"]))
            return
        bones = MESHES["Bones"]
        joints = {name:bones.get_socket_transform(name,unreal.RelativeTransformSpace.RTS_COMPONENT).translation.to_tuple()
                  for name in ("humerus_r","ulna_r","hand_r")}
        up = [e-s for s,e in zip(joints["humerus_r"],joints["ulna_r"])]
        low = [h-e for e,h in zip(joints["ulna_r"],joints["hand_r"])]
        cosine = sum(a*b for a,b in zip(up,low))/(math.sqrt(sum(a*a for a in up))*math.sqrt(sum(b*b for b in low)))
        actual_angle = math.degrees(math.acos(max(-1.,min(1.,cosine))))
        mapping = REPORT["rig_mapping"]
        anchor_error = max(math.dist(joints["humerus_r"],mapping["fixed_humerus_position_cm"]),
                           math.dist(joints["ulna_r"],mapping["hinge_position_cm"]))
        if abs(actual_angle-row["angle_deg"])>.01 or anchor_error>.005:
            raise RuntimeError(f"The native rig changed its fixed anchors or requested angle: {actual_angle}, {anchor_error}")
        path = Path(REPORT["output"])/(f"state-{index:03d}-vertices.json")
        path.write_text(json.dumps(positions),encoding="utf-8")
        REPORT["states"].append({"index":index,**row,"boundary_file":str(path),"converged":True,
            "gs_sweeps":sweeps,"max_drift_1000_sweeps_cm":drift,
            "report_frame_window":[REPORT["frame"]-REPORT["settle_frames"]+1,REPORT["frame"]],
            "elapsed_wall_s":now-REPORT["started_qpc"],
            "actual_curves":curves,"animation_time_s":bones.get_position(),
            "actual_angle_deg":actual_angle,"fixed_anchor_max_error_cm":anchor_error,"joints_cm":joints})
        ADVANCE = True
        # Screenshots are taken in a separate viewer after native recording.
        # Automation capture pumps Slate callbacks and can re-enter this state
        # machine, invalidating the raw frame-to-sweep correspondence.
        save()
    except Exception:
        finish(traceback.format_exc())


if "REQUEST" in globals():
    action = REQUEST.get("action","benchmark")
    if action in ("benchmark","record"):
        # Persistent callbacks must live in the imported module, not runpy's
        # temporary globals. Reload is safe only before registering callbacks.
        module = importlib.import_module("emil_tutorial_interactive_dataset")
        module.stop()
        importlib.reload(module)
        RESULT = module.start(action=="benchmark")
    elif action=="stop":
        module = importlib.import_module("emil_tutorial_interactive_dataset")
        module.stop()
        unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_request_end_play()
        RESULT = {"stopped":True}
