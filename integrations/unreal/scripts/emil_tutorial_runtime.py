"""Native tutorial playback with the original animation and measured FEM output."""

import json
import math
from pathlib import Path
import time
import traceback
import unreal

HANDLE = None
WORLD = None
SOLVER = None
BOUNDARY = None
MESHES = {}
MANAGER = None
RECORD = False
CACHED = False
LOOP_TEST = False
DEBUG_PREVIOUS = None
ML_COMPONENT = None
ML_ASSET_PATH = None
SCREENSHOTS = []
CURVE_TIMING_PREVIOUS = None
CURVE_BONES = None
CURVE_DATASET = False
CURVE_DRAIN = 0
CURVE_TIMINGS = []
CURVE_TICK_PREVIOUS = None
CURVE_CHECK_SWEEPS = 1000
CURVE_BUDGET_SWEEPS = 50000
CURVE_DRIFT_CM = .005
CURVE_STABLE_WINDOWS = 3


def stop(cancel=False):
    global HANDLE,WORLD,SOLVER,BOUNDARY,MANAGER,DEBUG_PREVIOUS,ML_COMPONENT,CURVE_TIMING_PREVIOUS
    if cancel and globals().get("REPORT") and not REPORT.get("finished"):
        REPORT["cancelled"] = True
        if REPORT.get("stage")=="curves":
            REPORT.update(status="cancelled",ok=False,finished=True)
        save()
    if HANDLE is not None:
        unreal.unregister_slate_post_tick_callback(HANDLE)
    if ML_COMPONENT is not None and WORLD is not None:
        import emil_tutorial_ml_view
        import emil_tutorial
        emil_tutorial_ml_view.deactivate(emil_tutorial.actors(WORLD))
        ML_COMPONENT = None
    if MANAGER is not None:
        MANAGER.stop()
        MANAGER = None
    if WORLD is not None and (RECORD or CACHED or CURVE_DATASET):
        unreal.SystemLibrary.execute_console_command(WORLD,"t.OverrideFPS 0")
    if WORLD is not None and DEBUG_PREVIOUS is not None:
        unreal.SystemLibrary.execute_console_command(WORLD,f"p.Chaos.DebugDraw.Deformable.SimulationMesh {DEBUG_PREVIOUS}")
        DEBUG_PREVIOUS = None
    if CURVE_TIMING_PREVIOUS is not None:
        component,substeps,iterations = CURVE_TIMING_PREVIOUS
        timing = component.get_editor_property("solver_timing")
        timing.set_editor_property("NumSubSteps",substeps)
        timing.set_editor_property("NumSolverIterations",iterations)
        component.set_editor_property("solver_timing",timing)
        CURVE_TIMING_PREVIOUS = None
    HANDLE = WORLD = SOLVER = BOUNDARY = None
    MESHES.clear()
    SCREENSHOTS.clear()
    globals().pop("CURVE_CACHE_STATE",None)


def save():
    (OUTPUT/"emil.json").write_text(json.dumps(REPORT,indent=2))


def begin(stage,testing,capture,folder,paused=False,position=0.,record=False,cached=False,loop_testing=False,ml_skin=False,curve_dataset=False,ml_asset=None):
    global HANDLE,OUTPUT,REPORT,STAGE,TESTING,CAPTURE,PAUSED,POSITION,FRAME,START,PENDING,PREVIOUS,STABLE,SETTLE,SAMPLES,RECORD,CACHED,LOOP_TEST,CURVE_STEP,CURVE_ADVANCE
    global USE_ML_SKIN,ML_ASSET_PATH,CURVE_BONES,CURVE_DATASET,CURVE_DRAIN,CURVE_TICK_PREVIOUS
    if testing and position!=0.:
        raise ValueError("Finite tutorial validation starts at animation time zero")
    if curve_dataset and (stage!="curves" or not testing or record or cached):
        raise ValueError("The curve dataset requires the finite curves test and its separate native recorder")
    if ml_asset and (not ml_skin or not isinstance(ml_asset,str) or not ml_asset.startswith("/Game/")):
        raise ValueError("A /Game/ ML asset path requires ML skin playback")
    stop()
    RECORD = record
    CACHED = cached
    LOOP_TEST = loop_testing
    USE_ML_SKIN = ml_skin
    ML_ASSET_PATH = ml_asset
    CURVE_DATASET,CURVE_DRAIN = bool(curve_dataset),0
    CURVE_TIMINGS.clear()
    CURVE_TICK_PREVIOUS = None
    STAGE,TESTING,CAPTURE,PAUSED = stage,testing,capture,paused
    POSITION,FRAME,SAMPLES = position,0,0
    PREVIOUS,PENDING,STABLE,SETTLE = None,None,0,0
    CURVE_STEP,CURVE_ADVANCE = 0,False
    CURVE_BONES = None
    OUTPUT = Path(folder)/("tutorial-"+stage+"-"+str(time.time_ns()))
    OUTPUT.mkdir(parents=True)
    REPORT = {"ok":False,"stage":stage,"side":"right","states":{},"physics_feedback":False,
              "source":"original Emil ANIM_Emil_liftWeights","mujoCo_connected":False,
              "validation_scope":"finite native playback and terminal convergence; anatomical quality assessed separately"}
    if CAPTURE: REPORT["capture_backend"] = "Native UE viewport screenshot; no user desktop or input access"
    if RECORD:
        REPORT["validation_scope"] = "Native USD recording of original source animation, 91 states over 0–3 s"
    if CACHED:
        REPORT["validation_scope"] = "Native Chaos Cache playback and GPU deformation; no constitutive FEM solve"
    if STAGE=="curves":
        REPORT["source"] = "Native CurveSamplingAnimationAssetTerminal at the original reference pose"
        REPORT["validation_scope"] = "Native isometric curve response and release at fixed source bone transforms"
        REPORT.update(status="running",cancelled=False,finished=False)
        REPORT["curve_convergence"] = {"budget_gs_sweeps_per_state":CURVE_BUDGET_SWEEPS,
            "check_interval_gs_sweeps":CURVE_CHECK_SWEEPS,"drift_threshold_cm":CURVE_DRIFT_CM,
            "required_stable_windows":CURVE_STABLE_WINDOWS,
            "first_check_is_baseline":True,"bone_count":87,
            "bone_translation_tolerance_cm":1e-4,"bone_quaternion_tolerance":1e-5,"bone_scale_tolerance":1e-5}
        if CURVE_DATASET:
            REPORT["curve_dataset"] = True
            REPORT["validation_scope"] = "Eleven native converged curve states for a separate skin training dataset"
        if CACHED:
            REPORT.pop("curve_convergence",None)
            REPORT["validation_scope"] = "Native cached curve playback and GPU deformation; no constitutive FEM"
    START = time.monotonic()
    save()
    try:
        if STAGE=="curves" and TESTING and not CACHED:
            prepare_curve_solver()
        unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_play_simulate()
        HANDLE = unreal.register_slate_post_tick_callback(tick)
    except Exception:
        finish(traceback.format_exc())
        raise
    return {"submitted":True,"output":str(OUTPUT),"stage":stage}


def prepare_curve_solver():
    """Set only the finite curve test's iterations before PIE creates its solver."""
    global CURVE_TIMING_PREVIOUS
    import emil_tutorial as tutorial
    editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    if editor.get_game_world() is not None:
        raise RuntimeError("End PIE before configuring the finite curve test")
    if RECORD or CACHED:
        raise ValueError("The finite curve test cannot record or replay the source-animation cache")
    world = editor.get_editor_world()
    tutorial.actors(world)  # Verify that this is the owned tutorial scene.
    solvers = unreal.GameplayStatics.get_all_actors_of_class(world,unreal.DeformableSolverActor)
    if len(solvers)!=1:
        raise RuntimeError("The finite curve test requires exactly one tutorial solver")
    component = solvers[0].get_editor_property("solver_component")
    timing = component.get_editor_property("solver_timing")
    # Keep scalar originals: mutating a returned struct must not mutate our backup.
    CURVE_TIMING_PREVIOUS = (component,int(timing.get_editor_property("NumSubSteps")),
                             int(timing.get_editor_property("NumSolverIterations")))
    timing.set_editor_property("NumSubSteps",5)
    timing.set_editor_property("NumSolverIterations",100)
    component.set_editor_property("solver_timing",timing)
    REPORT["curve_convergence"].update(substeps=5,iterations=100,gs_sweeps_per_frame=500,
        check_interval_frames=2,timing_applied_before_pie=True,editor_timing_restored_on_stop=True)
    save()


def cache_tick(delta):
    """Stream native cached particles; verify rendered-output boundaries while held."""
    global SAMPLES,POSITION,CACHE_HOLD,CACHE_STEP,CACHE_PREVIOUS,PENDING,PENDING_TIME,CACHE_LAST_WALL,CACHE_FRAME_TIMES,CACHE_CAPTURE_VIEWS,CACHE_DIRECTION,CACHE_RESTART_WAIT,CACHE_CAPTURE_READY,CACHE_CAPTURE_VALUE
    global CACHE_TURNS,CACHE_RESTARTS,CACHE_RESTORE_ML_WEIGHT
    import emil_tutorial as tutorial
    if "CACHE_STEP" not in globals() or FRAME==12:
        CACHE_STEP,CACHE_HOLD,CACHE_PREVIOUS = 0,0,None
        CACHE_DIRECTION,CACHE_RESTART_WAIT = 1,0
        CACHE_TURNS,CACHE_RESTARTS = 0,0
        CACHE_RESTORE_ML_WEIGHT = False
        CACHE_LAST_WALL,CACHE_FRAME_TIMES = time.monotonic(),[]
        # USD's first sample is pose0 at raw time1/30. Its streaming clock
        # starts at0 independently of StartTime; delay the clip by one frame.
        for mesh in MESHES.values(): mesh.play(False)
    now = time.monotonic()
    if not CACHE_HOLD:
        CACHE_FRAME_TIMES.append(now-CACHE_LAST_WALL)
        CACHE_FRAME_TIMES = CACHE_FRAME_TIMES[-30:]
    CACHE_LAST_WALL = now
    measured_fps = len(CACHE_FRAME_TIMES)/max(.001,sum(CACHE_FRAME_TIMES))
    SAMPLES += 1
    POSITION = MESHES["Bones"].get_position()
    REPORT["progress"] = {"frame":FRAME,"animation_time_s":POSITION,
        "wall_fps":SAMPLES/max(.001,time.monotonic()-START),"stream_fps":measured_fps,"native_samples":SAMPLES,
        "cache_direction":CACHE_DIRECTION,"cache_restarts":CACHE_RESTARTS}
    if FRAME%30==0:
        save()
        unreal.SystemLibrary.print_string(WORLD,f"Emil tutorial | {STAGE} | native CACHE | {measured_fps:.1f} FPS",
            True,False,unreal.LinearColor(.7,1.,.8,1.),2.,unreal.Name("TutorialStatus"))
    if not TESTING or LOOP_TEST:
        if CACHE_RESTART_WAIT:
            CACHE_RESTART_WAIT -= 1
            for mesh in MESHES.values(): mesh.play(False)
        elif CACHE_DIRECTION==1 and POSITION>=3.:
            for mesh in MESHES.values():
                mesh.set_position(max(0.,6.-POSITION),False)
                mesh.set_play_rate(-1.)
            CACHE_DIRECTION = -1
            CACHE_TURNS += 1
        elif CACHE_DIRECTION==-1 and POSITION<=1e-5:
            for mesh in MESHES.values():
                mesh.stop(); mesh.set_position(0.,False); mesh.set_play_rate(1.)
            MANAGER.start(0.)
            CACHE_DIRECTION,CACHE_RESTART_WAIT = 1,1
            CACHE_RESTARTS += 1
        if not LOOP_TEST: return
    targets = (1.,2.,2.9666666667)
    if not CACHE_HOLD:
        if LOOP_TEST:
            ready = ((CACHE_DIRECTION==1 and CACHE_TURNS==0 and POSITION>=1.),
                     (CACHE_DIRECTION==-1 and POSITION<=1.),
                     (CACHE_DIRECTION==1 and CACHE_RESTARTS>=1 and POSITION>=1.))[CACHE_STEP]
            if not ready: return
        elif POSITION<targets[CACHE_STEP]: return
        SOLVER.set_component_tick_enabled(False)
        for mesh in MESHES.values(): mesh.stop()
        CACHE_HOLD = 1
        return
    CACHE_HOLD += 1
    if CACHE_HOLD<5: return
    if CACHE_HOLD==5:
        from pxr import Usd
        metadata = json.loads((tutorial.DATA/"cache.json").read_text())
        stage = Usd.Stage.Open(metadata["usd_path"])
        prim = next(p for p in stage.Traverse() if p.GetAttribute("points").IsValid())
        attr = prim.GetAttribute("points")
        times = attr.GetTimeSamples()
        ids = prim.GetAttribute("faceVertexIndices").Get()
        actual = points()
        if len(actual)!=len(ids): raise RuntimeError("Native cache boundary topology changed")
        if any(not math.isfinite(c) for p in actual for c in p):
            raise RuntimeError("Native cached boundary contains non-finite coordinates")
        center = round(POSITION*30)
        candidates = []
        for index in (max(0,min(len(times)-1,center)),):
            values = attr.Get(times[index])
            if any(not math.isfinite(c) for p in values for c in p):
                raise RuntimeError("Native USD contains non-finite coordinates")
            errors = [math.dist(a,values[i]) for a,i in zip(actual,ids)]
            candidates.append((max(errors),index,math.sqrt(sum(e*e for e in errors)/len(errors))))
        error,index,rms = min(candidates)
        if error>.01: raise RuntimeError(f"Native streamed cache disagrees with USD by {error} cm")
        key = f"frame-{index:03d}"
        if LOOP_TEST: key = ("forward","return","restarted")[CACHE_STEP]+"-"+key
        REPORT["states"][key] = {"source_time_s":index/30,"usd_time":times[index],
            "boundary_max_error_cm":error,"boundary_rms_error_cm":rms,
            "skeletal_time_before_hold_s":POSITION,"skeletal_cache_time_error_s":abs(POSITION-index/30)}
        if USE_ML_SKIN:
            import emil_tutorial_ml_view
            REPORT["states"][key]["ml_skin"] = emil_tutorial_ml_view.validate_native(tutorial.actors(WORLD))
        if abs(POSITION-index/30)>1e-4:
            raise RuntimeError("Native cache and skeletal animation clocks disagree")
        CACHE_PREVIOUS = actual
        CACHE_CAPTURE_VIEWS = ["muscles","fat","skin"] if "Skin" in MESHES else ["muscles"]
        if USE_ML_SKIN:
            CACHE_CAPTURE_VIEWS.append("skin-ml-zero")
        CACHE_CAPTURE_READY,CACHE_CAPTURE_VALUE = 0,None
        (OUTPUT/(key+"-vertices.json")).write_text(json.dumps(actual))
        save()
        return
    if CACHE_HOLD==6:
        drift = max(math.dist(a,b) for a,b in zip(points(),CACHE_PREVIOUS))
        REPORT.setdefault("cache_pause_drift_cm",[]).append(drift)
        if drift>1e-5: raise RuntimeError("Paused native cache geometry drifts")
    if PENDING:
        if not PENDING.exists():
            if time.monotonic()-PENDING_TIME>15: raise RuntimeError("External cache capture did not arrive")
            return
        PENDING = None
        if CACHE_RESTORE_ML_WEIGHT:
            import emil_tutorial_ml_view
            emil_tutorial_ml_view.set_weight(tutorial.actors(WORLD),1.)
            CACHE_RESTORE_ML_WEIGHT = False
    if CAPTURE and (CACHE_CAPTURE_VIEWS or CACHE_CAPTURE_VALUE):
        if CACHE_CAPTURE_VALUE is None:
            CACHE_CAPTURE_VALUE = CACHE_CAPTURE_VIEWS.pop(0)
            value = CACHE_CAPTURE_VALUE
            if value=="skin-ml-zero":
                import emil_tutorial_ml_view
                emil_tutorial_ml_view.set_weight(tutorial.actors(WORLD),0.)
                CACHE_RESTORE_ML_WEIGHT = True
            tutorial.layer(tutorial.actors(WORLD),"skin" if value=="skin-ml-zero" else value)
            unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_invalidate_viewports()
            CACHE_CAPTURE_READY = FRAME+5
            return
        if FRAME<CACHE_CAPTURE_READY: return
        value,CACHE_CAPTURE_VALUE = CACHE_CAPTURE_VALUE,None
        key = next(reversed(REPORT["states"]))
        if USE_ML_SKIN and value in ("skin","skin-ml-zero"):
            import emil_tutorial_ml_view
            actor = tutorial.actors(WORLD)
            weights = emil_tutorial_ml_view.read_weights(actor)
            expected_weight = 0. if value=="skin-ml-zero" else 1.
            actual = weights["components"][0]
            if abs(actual["mean_morph_weight"]-expected_weight)>1e-6:
                raise RuntimeError("The held-pose native ML weights did not update before capture")
            REPORT["states"][key].setdefault("ml_render_comparison",{})[value] = weights
            emil_tutorial_ml_view.refresh_render_data(actor)
        PENDING = OUTPUT/(key+"-"+value+".png"); PENDING_TIME = time.monotonic()
        REPORT["capture_request"] = str(PENDING)
        native_screenshot(PENDING)
        save(); return
    CACHE_STEP += 1
    if CACHE_STEP==len(targets):
        REPORT["ok"] = True
        finish(); return
    CACHE_HOLD = 0
    CACHE_LAST_WALL = time.monotonic()
    for mesh in MESHES.values(): mesh.play(False)
    SOLVER.set_component_tick_enabled(True)


def pose(position):
    for mesh in MESHES.values():
        mesh.set_position(position,False)
        mesh.override_animation_data(CLIP,False,False,position,1.)


def native_screenshot(path):
    """Render the owned UE viewport without reading or focusing the user's desktop."""
    camera = unreal.GameplayStatics.get_all_actors_of_class(WORLD,unreal.CameraActor)[0]
    task = unreal.AutomationLibrary.take_high_res_screenshot(1280,720,str(path),camera=camera,force_game_view=True)
    SCREENSHOTS.append(task)


def curve_bone_pose():
    """Read all source bone transforms, including rotations that leave joints fixed."""
    bones = MESHES["Bones"]
    result = {}
    for index in range(bones.get_num_bones()):
        name = bones.get_bone_name(index)
        transform = bones.get_socket_transform(name,unreal.RelativeTransformSpace.RTS_COMPONENT)
        values = {"translation_cm":transform.translation.to_tuple(),
                  "rotation_xyzw":transform.rotation.to_tuple(),"scale":transform.scale3d.to_tuple()}
        if any(not math.isfinite(value) for vector in values.values() for value in vector):
            raise RuntimeError("The curve test returned a non-finite bone transform: "+str(name))
        result[str(name)] = values
    if len(result)!=87:
        raise RuntimeError("The curve test must preserve all 87 source bones")
    return result


def curve_tick(positions):
    """Hold each native sampled curve value until the quasistatic solve settles."""
    global CURVE_STEP,CURVE_ADVANCE,POSITION,SETTLE,STABLE,PREVIOUS,PENDING,PENDING_TIME,CURVE_BONES,CURVE_DRAIN
    if PAUSED and not TESTING:
        REPORT["progress"]["actual_activation_curve"] = MESHES["Bones"].get_anim_instance().get_curve_value("BicepsActivation")
        return
    plan = (("rest",0.,0.),("contracted",5/30,1.),("released",10/30,0.))
    if CURVE_DATASET:
        plan = tuple((f"curve-{index:03d}",index/30,min(index,10-index)/5) for index in range(11))
    bone_pose = curve_bone_pose()
    if CURVE_BONES is None:
        CURVE_BONES = bone_pose
    bone_drift = max(math.dist(value["translation_cm"],CURVE_BONES[name]["translation_cm"])
                     for name,value in bone_pose.items())
    # q and -q represent the same rotation.
    rotation_drift = max(min(math.dist(value["rotation_xyzw"],CURVE_BONES[name]["rotation_xyzw"]),
        math.dist(tuple(-v for v in value["rotation_xyzw"]),CURVE_BONES[name]["rotation_xyzw"]))
        for name,value in bone_pose.items())
    scale_drift = max(math.dist(value["scale"],CURVE_BONES[name]["scale"]) for name,value in bone_pose.items())
    invariants = REPORT.setdefault("bone_invariance",{"bones":87,"max_translation_drift_cm":0.,
        "max_rotation_quaternion_drift":0.,"max_scale_drift":0.})
    for key,value in (("max_translation_drift_cm",bone_drift),("max_rotation_quaternion_drift",rotation_drift),
                      ("max_scale_drift",scale_drift)):
        invariants[key] = max(invariants[key],value)
    if bone_drift>1e-4 or rotation_drift>1e-5 or scale_drift>1e-5:
        raise RuntimeError("Source bone transforms changed during the isometric curve test")
    if CURVE_ADVANCE:
        if CURVE_DATASET and CURVE_STEP==len(plan)-1:
            # The native recorder's threaded publication needs terminal drain
            # callbacks. Postprocessing still checks the actual USD samples.
            CURVE_DRAIN += 1
            REPORT["curve_dataset_terminal_drain_callbacks"] = CURVE_DRAIN
            if CURVE_DRAIN<7: return
            low,high,released = [json.loads((OUTPUT/(f"curve-{index:03d}-vertices.json")).read_text())
                                 for index in (0,5,10)]
            rms = lambda a,b:math.sqrt(sum(math.dist(p,q)**2 for p,q in zip(a,b))/len(a))
            response,release = rms(low,high),rms(low,released)
            REPORT["isometric_response"] = {"boundary_activation_rms_cm":response,
                "boundary_release_rms_cm":release,"max_joint_drift_cm":invariants["max_translation_drift_cm"]}
            REPORT["ok"] = (len(REPORT["states"])==11 and all(state["converged"] for state in REPORT["states"].values())
                            and response>.01 and release<response*.5)
            if not REPORT["ok"]:
                REPORT["failure"] = {"kind":"isometric_response","measurements":REPORT["isometric_response"]}
            finish(); return
        CURVE_STEP += 1
        if CURVE_STEP==len(plan):
            if TESTING:
                low,high,released = [json.loads((OUTPUT/(label+"-vertices.json")).read_text()) for label,_,_ in plan]
                rms = lambda a,b:math.sqrt(sum(math.dist(p,q)**2 for p,q in zip(a,b))/len(a))
                response,release = rms(low,high),rms(low,released)
                states = list(REPORT["states"].values())
                drift = max(math.dist(state["joints_cm"][key],states[0]["joints_cm"][key])
                            for state in states for key in states[0]["joints_cm"])
                REPORT["isometric_response"] = {"boundary_activation_rms_cm":response,
                    "boundary_release_rms_cm":release,"max_joint_drift_cm":drift}
                REPORT["ok"] = (response>.01 and release<response*.5 and drift<1e-4
                    and all(state["converged"] for state in states)
                    and abs(REPORT["states"]["contracted"]["curve"]-1.)<=.001)
                if not REPORT["ok"]:
                    REPORT["failure"] = {"kind":"isometric_response","measurements":REPORT["isometric_response"]}
                finish(); return
            CURVE_STEP = 0
        POSITION = plan[CURVE_STEP][1]
        pose(POSITION)
        CURVE_ADVANCE,SETTLE,STABLE,PREVIOUS = False,0,0,None
        return
    label,_,target = plan[CURVE_STEP]
    value = MESHES["Bones"].get_anim_instance().get_curve_value("BicepsActivation")
    if not math.isfinite(value) or abs(value-target)>.001:
        raise RuntimeError(f"The native animation curve was not evaluated: {value} != {target}")
    SETTLE += 1
    sweeps_per_frame = REPORT["solver"]["substeps"]*REPORT["solver"]["iterations"]
    sweeps = SETTLE*sweeps_per_frame
    REPORT["progress"].update(state=label,actual_activation_curve=value,state_gs_sweeps=sweeps)
    if sweeps%CURVE_CHECK_SWEEPS: return
    drift = max(math.dist(a,b) for a,b in zip(positions,PREVIOUS)) if PREVIOUS else None
    PREVIOUS = positions
    STABLE = STABLE+1 if drift is not None and drift<CURVE_DRIFT_CM else 0
    REPORT["settling"] = {"state":label,"frames":SETTLE,"gs_sweeps":sweeps,
        "budget_gs_sweeps":CURVE_BUDGET_SWEEPS,"check_interval_gs_sweeps":CURVE_CHECK_SWEEPS,
        "max_drift_1000_gs_sweeps_cm":drift,"drift_threshold_cm":CURVE_DRIFT_CM,
        "consecutive_stable_windows":STABLE,"required_stable_windows":CURVE_STABLE_WINDOWS,
        "converged":STABLE>=CURVE_STABLE_WINDOWS}
    save()
    if STABLE<CURVE_STABLE_WINDOWS:
        if sweeps>=CURVE_BUDGET_SWEEPS:
            REPORT["failure"] = {"kind":"curve_convergence_budget",**REPORT["settling"]}
            raise RuntimeError(f"Native curve-driven tissue did not converge within {CURVE_BUDGET_SWEEPS} GS sweeps: {label}")
        return
    boundary_file = OUTPUT/(label+"-vertices.json")
    REPORT["states"][label] = {"curve":value,**REPORT["settling"],
        "curve_index":CURVE_STEP,"animation_time_s":POSITION,"boundary_file":str(boundary_file.resolve()),
        "bone_transforms":bone_pose,
        "joints_cm":{name:MESHES["Bones"].get_socket_transform(name,unreal.RelativeTransformSpace.RTS_COMPONENT).translation.to_tuple()
                     for name in ("humerus_r","ulna_r","hand_r")}}
    boundary_file.write_text(json.dumps(positions))
    CURVE_ADVANCE = True
    if CAPTURE:
        PENDING = OUTPUT/(label+".png"); PENDING_TIME = time.monotonic()
        REPORT["capture_request"] = str(PENDING)
        SOLVER.set_component_tick_enabled(False)
        native_screenshot(PENDING)
    save()


def points():
    return [p.to_tuple() for p in unreal.ProceduralMeshLibrary.get_section_from_procedural_mesh(BOUNDARY,0)[0]]


def layer_input():
    """Layer keys also work in Simulate viewport, where game input is uncaptured."""
    if TESTING or "Skin" not in MESHES: return
    import ctypes
    from ctypes import wintypes
    import os
    import emil_tutorial as tutorial
    api = ctypes.windll.user32
    api.GetForegroundWindow.restype = wintypes.HWND
    api.GetWindowThreadProcessId.argtypes = (wintypes.HWND,ctypes.POINTER(wintypes.DWORD))
    api.GetAsyncKeyState.argtypes = (ctypes.c_int,)
    api.GetAsyncKeyState.restype = ctypes.c_short
    pid = wintypes.DWORD()
    api.GetWindowThreadProcessId(api.GetForegroundWindow(),ctypes.byref(pid))
    if pid.value!=os.getpid(): return
    previous = globals().setdefault("LAYER_KEYS",set())
    for key,value in ((49,"muscles"),(50,"fat"),(51,"skin")):
        down = bool(api.GetAsyncKeyState(key)&0x8000)
        if down and key not in previous:
            tutorial.layer(tutorial.actors(WORLD),value)
            REPORT["visible_layer"] = value
        if down: previous.add(key)
        else: previous.discard(key)


def finish(error=None):
    if error: REPORT["error"] = error
    if REPORT.get("stage")=="curves":
        if error: REPORT["ok"] = False
        REPORT["status"] = "passed" if REPORT["ok"] else "failed"
    REPORT["finished"] = True
    save()
    stop()
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_request_end_play()


def initialize(world):
    global WORLD,SOLVER,MESHES,BOUNDARY,CLIP,MANAGER,DEBUG_PREVIOUS,ML_COMPONENT,ML_ASSET_PATH
    import emil_tutorial as tutorial
    WORLD = world
    arm = tutorial.actors(world)
    MESHES.update(tutorial.meshes(arm))
    if USE_ML_SKIN:
        import emil_tutorial_ml_view
        if STAGE=="curves" and CACHED:
            import emil_tutorial_curve_view
            ML_ASSET_PATH = emil_tutorial_curve_view.require_curve_ml_asset(ML_ASSET_PATH)
        else:
            ML_ASSET_PATH = ML_ASSET_PATH or tutorial.ROOT+"/ML/MLD_RightSkinPoseV2"
        MESHES["Skin"].set_skeletal_mesh_asset(emil_tutorial_ml_view.trained_skin(ML_ASSET_PATH))
    CLIP = unreal.load_asset(tutorial.clip(STAGE))
    SOLVER = unreal.GameplayStatics.get_all_actors_of_class(world,unreal.DeformableSolverActor)[0].get_editor_property("solver_component")
    SOLVER.set_component_tick_enabled(False)
    body = arm.get_editor_property("flesh_component")
    BOUNDARY = body.get_editor_property("mesh")
    BOUNDARY.set_visibility(False)
    for mesh in MESHES.values():
        if mesh.get_num_bones()!=87:
            raise RuntimeError("The original Emil skeleton was not preserved")
        mesh.set_position(POSITION,False)
        mesh.override_animation_data(CLIP,False,False,POSITION,1.)
        mesh.remove_tick_prerequisite_component(body)
        SOLVER.add_tick_prerequisite_component(mesh)
    body.add_tick_prerequisite_component(SOLVER)
    for name,mesh in MESHES.items():
        if name!="Bones" and not (USE_ML_SKIN and name=="Skin"):
            mesh.call_method("SetMeshDeformer",(unreal.load_asset("/ChaosFlesh/Deformers/DG_FleshDeformer"),))
    if USE_ML_SKIN:
        ML_COMPONENT = emil_tutorial_ml_view.activate(arm,ML_ASSET_PATH,skin=MESHES["Skin"])
        REPORT["ml_skin"] = emil_tutorial_ml_view.inspect(arm)
    camera = unreal.GameplayStatics.get_all_actors_of_class(world,unreal.CameraActor)[0]
    player = unreal.GameplayStatics.get_player_controller(world,0)
    if player:
        pawn = player.get_controlled_pawn()
        if pawn: pawn.set_actor_hidden_in_game(True)
        player.set_view_target_with_blend(camera)
    REPORT["solver"] = {"substeps":SOLVER.get_editor_property("solver_timing").get_editor_property("NumSubSteps"),
        "iterations":SOLVER.get_editor_property("solver_timing").get_editor_property("NumSolverIterations"),
        "fixed_timestep":SOLVER.get_editor_property("solver_timing").get_editor_property("FixTimeStep"),
        "threaded_advance":SOLVER.get_editor_property("solver_timing").get_editor_property("bDoThreadedAdvance"),
        "quasistatic":SOLVER.get_editor_property("solver_evolution").get_editor_property("SolverQuasistatics").get_editor_property("bDoQuasistatics"),
        "gravity":SOLVER.get_editor_property("solver_forces").get_editor_property("enable_gravity"),
        "floor":SOLVER.get_editor_property("solver_collisions").get_editor_property("use_floor"),
        "muscles_in_one_collection":True,
        "length_activation":SOLVER.get_editor_property("solver_muscle_activation").get_editor_property("do_muscle_activation")}
    REPORT["solver"]["curve_override"] = SOLVER.get_editor_property("solver_muscle_activation").get_editor_property("override_muscle_activation_with_animated_curves")
    if STAGE=="curves": REPORT["solver"]["length_activation"] = False
    if STAGE=="curves" and TESTING and not CACHED:
        settings = REPORT["solver"]
        if (settings["substeps"],settings["iterations"])!=(5,100):
            raise RuntimeError("The finite curve test did not inherit the pre-PIE 5x100 solver settings")
        if not settings["quasistatic"] or not settings["curve_override"]:
            raise RuntimeError("The finite curve test requires native quasistatics and curve activation override")
    REPORT["source_clip_length_s"] = CLIP.get_play_length()
    if CURVE_DATASET:
        import emil_tutorial_curve_cache
        MANAGER = emil_tutorial_curve_cache.recorder(world)
        REPORT["curve_recorder"] = MANAGER.get_path_name()
        unreal.SystemLibrary.execute_console_command(world,"t.OverrideFPS 30")
        unreal.SystemLibrary.execute_console_command(world,"p.Chaos.Caching.USD.WriteBinary 1")
    if RECORD:
        import emil_tutorial_cache
        managers = emil_tutorial_cache._managers(world)
        if len(managers)!=1:
            raise RuntimeError("Prepare exactly one native tutorial recorder before PIE")
        MANAGER = managers[0]
        unreal.SystemLibrary.execute_console_command(world,"t.OverrideFPS 30")
        unreal.SystemLibrary.execute_console_command(world,"p.Chaos.Caching.USD.WriteBinary 1")
    if CACHED:
        import emil_tutorial_cache
        if STAGE=="curves":
            import emil_tutorial_curve_view
            MANAGER = emil_tutorial_curve_view.playback_manager(world)
        else:
            MANAGER = emil_tutorial_cache._managers(world,emil_tutorial_cache.PLAYBACK_TAG)[0]
        if not TESTING:
            DEBUG_PREVIOUS = unreal.SystemLibrary.get_console_variable_int_value("p.Chaos.DebugDraw.Deformable.SimulationMesh")
            unreal.SystemLibrary.execute_console_command(world,"p.Chaos.DebugDraw.Deformable.SimulationMesh 0")
        # The native adapter marks cached particles inactive. Keep only its
        # normal solver output/GPU upload path, with constitutive solves off.
        timing = SOLVER.get_editor_property("solver_timing")
        timing.set_editor_property("num_sub_steps",1)
        timing.set_editor_property("num_solver_iterations",1)
        SOLVER.set_editor_property("solver_timing",timing)
        constraints = SOLVER.get_editor_property("solver_constraints")
        constraints.set_editor_property("enable_position_targets",False)
        constraints.set_editor_property("enable_kinematics",False)
        co = constraints.get_editor_property("corotated_constraints")
        co.set_editor_property("enable_corotated_constraint",False)
        constraints.set_editor_property("corotated_constraints",co)
        gs = constraints.get_editor_property("gauss_seidel_constraints")
        gs.set_editor_property("use_gauss_seidel_constraints",False)
        constraints.set_editor_property("gauss_seidel_constraints",gs)
        SOLVER.set_editor_property("solver_constraints",constraints)
        activation = SOLVER.get_editor_property("solver_muscle_activation")
        activation.set_editor_property("do_muscle_activation",False)
        SOLVER.set_editor_property("solver_muscle_activation",activation)
        REPORT["solver"].update(substeps=1,iterations=1,length_activation=False,
            constitutive_constraints=False,position_targets=False,kinematics=False,
            purpose="Native cached-particle output and GPU upload only")
        if TESTING:
            unreal.SystemLibrary.execute_console_command(world,"t.OverrideFPS 30")
        REPORT["cached_playback"] = True
        if STAGE=="curves":
            emil_tutorial_curve_view.initialize_runtime(globals())
    save()


def tick(delta):
    global FRAME,POSITION,PENDING,PENDING_TIME,PREVIOUS,STABLE,SETTLE,SAMPLES,CURVE_TICK_PREVIOUS
    try:
        game = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world()
        if WORLD is None:
            if game is None: return
            initialize(game)
        elif game is None:
            stop(cancel=True); return
        layer_input()
        if unreal.GameplayStatics.is_game_paused(game):
            if STAGE=="curves": CURVE_TICK_PREVIOUS = None
            return
        FRAME += 1
        if FRAME==11:
            if RECORD or CURVE_DATASET: MANAGER.start()
            SOLVER.set_component_tick_enabled(True)
            if CACHED:
                if STAGE=="curves":
                    import emil_tutorial_curve_view
                    emil_tutorial_curve_view.start_runtime(globals())
                else:
                    MANAGER.start(0.)
        if FRAME<12: return
        if CACHED:
            if STAGE=="curves":
                import emil_tutorial_curve_view
                emil_tutorial_curve_view.tick(globals(),delta)
            else:
                cache_tick(delta)
            return
        if PENDING:
            if not PENDING.exists():
                if time.monotonic()-PENDING_TIME>15: raise RuntimeError("External capture did not arrive")
                return
            PENDING = None
            if STAGE=="curves":
                # The screenshot disabled simulation. Reenable it, then wait for
                # the next native frame instead of charging this callback as GS.
                SOLVER.set_component_tick_enabled(True)
                CURVE_TICK_PREVIOUS = None
                return
        SOLVER.set_component_tick_enabled(True)
        SAMPLES += 1
        actual_time = MESHES["Bones"].get_position()
        if abs(actual_time-POSITION)>1e-4:
            raise RuntimeError(f"Animation did not evaluate the requested pose: {actual_time} != {POSITION}")
        # Curve holds only need the expensive native procedural-mesh conversion
        # at a 1000-GS checkpoint. Bone/curve checks still run every frame.
        read_boundary = True
        frame_wall = None
        if STAGE=="curves":
            now = time.perf_counter()
            if CURVE_TICK_PREVIOUS is not None: frame_wall = now-CURVE_TICK_PREVIOUS
            CURVE_TICK_PREVIOUS = now
            sweeps_per_frame = REPORT["solver"]["substeps"]*REPORT["solver"]["iterations"]
            read_boundary = (not CURVE_ADVANCE and not (PAUSED and not TESTING)
                             and (SETTLE+1)*sweeps_per_frame%CURVE_CHECK_SWEEPS==0)
        positions = None
        boundary_read = None
        if read_boundary:
            started = time.perf_counter()
            positions = points()
            boundary_read = time.perf_counter()-started
            if not positions or any(not math.isfinite(c) for p in positions for c in p):
                raise RuntimeError("Native FEM returned empty or non-finite geometry")
            if any(abs(c)>1000 for p in positions for c in p):
                raise RuntimeError("Native FEM exceeded the source arm's workspace")
        if STAGE=="curves":
            CURVE_TIMINGS.append({"frame":FRAME,"boundary_read_s":boundary_read,"frame_wall_s":frame_wall})
            del CURVE_TIMINGS[:-60]
            REPORT["curve_profile"] = {"recent_samples":list(CURVE_TIMINGS),"max_samples":60,
                "scope":"Measured boundary conversion and wall intervals between active callbacks; includes solver, render and callback work, not isolated FEM timing"}
        vertex_count = len(positions) if positions is not None else REPORT.get("progress",{}).get("vertices")
        REPORT["progress"] = {"frame":FRAME,"animation_time_s":POSITION,"vertices":vertex_count,
                              "native_samples":SAMPLES,"actual_animation_time_s":actual_time,
                              "hand_position_cm":MESHES["Bones"].get_socket_transform("hand_r",unreal.RelativeTransformSpace.RTS_COMPONENT).translation.to_tuple(),
                              "wall_fps":SAMPLES/max(.001,time.monotonic()-START)}
        if FRAME%10==0:
            save()
            unreal.SystemLibrary.print_string(game,f"Emil tutorial | {STAGE} | {REPORT['progress']['wall_fps']:.1f} FPS | animation {POSITION:.2f} s",
                True,False,unreal.LinearColor(.7,1.,.8,1.),2.,unreal.Name("TutorialStatus"))
        if STAGE=="curves":
            curve_tick(positions)
            return
        if TESTING:
            key = f"frame-{round(POSITION*30):03d}"
            if round(POSITION*30) in (0,30,60,90) and key not in REPORT["states"]:
                REPORT["states"][key] = dict(REPORT["progress"])
                (OUTPUT/(key+"-vertices.json")).write_text(json.dumps(positions))
                if CAPTURE:
                    PENDING = OUTPUT/(key+".png"); PENDING_TIME = time.monotonic()
                    REPORT["capture_request"] = str(PENDING)
                    SOLVER.set_component_tick_enabled(False)
                    native_screenshot(PENDING)
                    save(); return
            if POSITION>=3.:
                if RECORD:
                    # Threaded advance publishes completed native frames later
                    # than the input callback. Drain while holding the last pose
                    # before stopping the USD adapter, which flushes its writer.
                    SETTLE += 1
                    if SETTLE<7: return
                    REPORT["native_recording"] = {"samples_requested":SAMPLES,"source_start_s":0.,
                        "source_end_s":POSITION,"clock_override_fps":30,
                        "terminal_drain_callbacks":SETTLE,
                        "note":"Actual USD time samples and playback are validated after PIE."}
                    REPORT["ok"] = SAMPLES>=91
                    finish(); return
                SETTLE += 1
                if SETTLE%10==0:
                    drift = max(math.dist(a,b) for a,b in zip(positions,PREVIOUS)) if PREVIOUS else None
                    PREVIOUS = positions
                    STABLE = STABLE+1 if drift is not None and drift<.005 else 0
                    REPORT["terminal_settling"] = {"frames":SETTLE,"max_drift_10_frames_cm":drift,"converged":STABLE>=3}
                    save()
                    if STABLE>=3 or SETTLE>=300:
                        initial = json.loads((OUTPUT/"frame-000-vertices.json").read_text())
                        displacement = math.sqrt(sum(math.dist(a,b)**2 for a,b in zip(initial,positions))/len(positions))
                        REPORT["pose_response_rms_cm"] = displacement
                        REPORT["ok"] = STABLE>=3 and displacement>1.
                        (OUTPUT/"terminal-vertices.json").write_text(json.dumps(positions))
                        finish(); return
                return
            POSITION = min(3.,round(POSITION*30+1)/30)
        elif not PAUSED:
            # Traverse the source range in both directions without a discontinuous reset.
            phase = (SAMPLES/30)%6.
            POSITION = phase if phase<=3. else 6.-phase
        pose(POSITION)
        unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_invalidate_viewports()
    except Exception:
        finish(traceback.format_exc())
