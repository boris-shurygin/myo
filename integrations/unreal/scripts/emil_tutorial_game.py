"""Separate uncooked native-cache viewer. Only user input changes its camera."""

import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import unreal

sys.path.insert(0,str(Path(__file__).resolve().parent))
from emil_performance import FrameMeter
from emil_tutorial_standalone import digest

CONFIG = json.loads(Path(os.environ["MYO_TUTORIAL_GAME_CONFIG"]).read_text(encoding="utf-8"))
OUTPUT = Path(CONFIG["output"])
METADATA = json.loads(Path(CONFIG["manifest"]).read_text(encoding="utf-8"))
TESTING = CONFIG["testing"]
CAPTURE = CONFIG["capture"]
WORLD = ARM = SOLVER = BODY = BOUNDARY = MANAGER = CAMERA = CONTROLLER = CLIP = None
MESHES = {}
KEYS = {}
FRAME = EPOCH = 0
PAUSED = False
READY = time.monotonic()+2.
LAST_REPORT = 0.
BENCHMARK_STARTED = None
BENCHMARK_LAYER = None
BENCHMARK_LAYERS = []
HOLD = None
METER = FrameMeter(OUTPUT)
FRAME_TIMING = {"timingSource":"time.perf_counter",
    "implementation":time.get_clock_info("perf_counter").implementation,
    "resolution_s":time.get_clock_info("perf_counter").resolution}
REPORT = {"ok":False,"mode":METADATA["mode"],"states":{},"physics_feedback":False,
    "mujoCo_connected":False,"fem_enabled":False,"native_game_validated":False,
    "engine":unreal.SystemLibrary.get_engine_version(),"uncooked_game":True,
    "clock":"Zero-start native cache and native animation start/reset in one callback",
    "performance_timing":FRAME_TIMING,
    "user_controls":"1 muscles/bones,2 subcutaneous,3 skin; Space pause; RMB orbit; Wheel/W/S zoom; A/D orbit; R reset; F4 timings; Esc exit"}


def save():
    temporary = OUTPUT/"emil.tmp"
    temporary.write_text(json.dumps(REPORT,indent=2),encoding="utf-8")
    temporary.replace(OUTPUT/"emil.json")


def key_value(name):
    if name not in KEYS:
        value = unreal.Key()
        value.set_editor_property("KeyName",name)
        KEYS[name] = value
    return KEYS[name]


def key(name):
    return CONTROLLER.was_input_key_just_pressed(key_value(name))


def layer(value):
    for name,mesh in MESHES.items():
        mesh.set_visibility(name=="Bones" or name=="Muscles" and value!="skin" or
                            name=="Fat" and value=="fat" or name=="Skin" and value=="skin")
    REPORT["layer"] = value


def _dot(a,b):
    return a.x*b.x+a.y*b.y+a.z*b.z


def quaternion_unit(values):
    length = math.sqrt(sum(value*value for value in values))
    if not math.isfinite(length) or length<1e-12: raise RuntimeError("Degenerate source quaternion interpolation")
    return [value/length for value in values]


def quaternion_blend(first,second,alpha):
    """Match native animation's normalized shortest-path quaternion interpolation."""
    first,second = quaternion_unit(first),quaternion_unit(second)
    sign = -1. if sum(a*b for a,b in zip(first,second))<0. else 1.
    return quaternion_unit([a*(1.-alpha)+sign*b*alpha for a,b in zip(first,second)])


def camera_initialize():
    """Use the map's camera/controller and the original viewer's orbit controls."""
    global CAMERA_STATE
    bones = MESHES["Bones"]
    points = {name:bones.get_socket_transform(name,unreal.RelativeTransformSpace.RTS_WORLD).translation
              for name in ("humerus_r","ulna_r","hand_r")}
    up = points["humerus_r"]-points["ulna_r"]; up /= up.length()
    right = points["hand_r"]-points["ulna_r"]
    right -= up*_dot(right,up); right /= right.length()
    front = unreal.Vector(up.y*right.z-up.z*right.y,up.z*right.x-up.x*right.z,up.x*right.y-up.y*right.x)
    center = points["humerus_r"]-up*12
    offset = CAMERA.get_actor_location()-center
    distance = offset.length()
    yaw = math.degrees(math.atan2(_dot(offset,right),_dot(offset,front)))
    pitch = math.degrees(math.asin(max(-1.,min(1.,_dot(offset,up)/distance))))
    CAMERA_STATE = {"center":center,"up":up,"right":right,"front":front,
        "distance":distance,"yaw":yaw,"pitch":pitch,"reset":(distance,yaw,pitch)}
    CONTROLLER.set_view_target_with_blend(CAMERA)
    pawn = CONTROLLER.get_controlled_pawn()
    if pawn:
        pawn.set_actor_hidden_in_game(True)
        pawn.set_actor_tick_enabled(False)


def camera_update(dt):
    state = CAMERA_STATE
    if key("R"):
        state["distance"],state["yaw"],state["pitch"] = state["reset"]
    dx,dy = CONTROLLER.get_input_mouse_delta()
    if CONTROLLER.is_input_key_down(key_value("RightMouseButton")):
        state["yaw"] -= dx*.25
        state["pitch"] = max(-75.,min(75.,state["pitch"]+dy*.25))
    if key("MouseScrollUp"): state["distance"] = max(25.,state["distance"]*.9)
    if key("MouseScrollDown"): state["distance"] = min(500.,state["distance"]/.9)
    for name,sign in (("W",-1),("S",1)):
        if CONTROLLER.is_input_key_down(key_value(name)):
            state["distance"] = max(25.,min(500.,state["distance"]+sign*60*dt))
    for name,sign in (("A",-1),("D",1)):
        if CONTROLLER.is_input_key_down(key_value(name)): state["yaw"] += sign*45*dt
    yaw,pitch = math.radians(state["yaw"]),math.radians(state["pitch"])
    direction = (state["front"]*math.cos(yaw)+state["right"]*math.sin(yaw))*math.cos(pitch)+state["up"]*math.sin(pitch)
    eye = state["center"]+direction*state["distance"]
    CAMERA.set_actor_location(eye,False,True)
    CAMERA.set_actor_rotation(unreal.MathLibrary.make_rot_from_xz(state["center"]-eye,state["up"]),False)


def start_cycle():
    """Reset BOTH clocks together, including every wrap; no rendered-frame delay."""
    for mesh in MESHES.values():
        mesh.stop()
        mesh.set_position(0.,False)
        mesh.set_play_rate(METADATA["animation_rate"])
        mesh.play(False)
    MANAGER.start(0.)
    SOLVER.set_component_tick_enabled(True)


def initialize(world):
    global WORLD,ARM,SOLVER,BODY,BOUNDARY,MANAGER,CAMERA,CONTROLLER,CLIP
    WORLD = world
    if CONFIG["ml_skin"]:
        import emil_tutorial_ml_view as ml_view
        unreal.AssetRegistryHelpers.get_asset_registry().scan_paths_synchronous(
            [CONFIG["ml_asset"].rsplit("/",1)[0]],force_rescan=True)
        _,tags = ml_view._trained_asset(CONFIG["ml_asset"])
        if int(tags["MLDeformer.Trained.NumCurves"] or 0)!=(1 if METADATA["mode"]=="curves" else 0):
            raise RuntimeError("The selected ML model has incompatible pose/curve inputs")
    # Editor-only module descriptors suppress automatic loading in -game, but
    # the installed editor target includes these public USD runtime facilities.
    unreal.load_module("ChaosCachingUSD")
    from pxr import Tf
    schema = Tf.Type.FindByName("UEUsdGeomTetMesh")
    if not schema:
        raise RuntimeError("ChaosCachingUSD did not register the native tetmesh schema")
    REPORT["native_usd_schema"] = schema.typeName
    arms = [actor for actor in unreal.GameplayStatics.get_all_actors_of_class(world,unreal.FleshActor)
            if "TutorialRight" in map(str,actor.tags)]
    if len(arms)!=1: raise RuntimeError("Expected exactly one original right-arm actor")
    ARM = arms[0]
    MESHES.update({mesh.get_name():mesh for mesh in ARM.get_components_by_class(unreal.SkeletalMeshComponent)
                  if mesh.get_name() in ("Bones","Muscles","Fat","Skin") and mesh.get_skinned_asset()})
    if set(MESHES)!={"Bones","Muscles","Fat","Skin"}:
        raise RuntimeError("The saved standalone map is missing a tissue layer")
    solvers = unreal.GameplayStatics.get_all_actors_of_class(world,unreal.DeformableSolverActor)
    if len(solvers)!=1: raise RuntimeError("Expected one native cached-output solver")
    SOLVER = solvers[0].get_editor_property("solver_component")
    constraints = SOLVER.get_editor_property("solver_constraints")
    timing = SOLVER.get_editor_property("solver_timing")
    if (SOLVER.is_component_tick_enabled() or timing.get_editor_property("NumSubSteps")!=1
            or timing.get_editor_property("NumSolverIterations")!=1
            or timing.get_editor_property("FixTimeStep") or timing.get_editor_property("bDoThreadedAdvance")
            or constraints.get_editor_property("bEnablePositionTargets")
            or constraints.get_editor_property("bEnableKinematics")
            or constraints.get_editor_property("CorotatedConstraints").get_editor_property("bEnableCorotatedConstraint")
            or constraints.get_editor_property("GaussSeidelConstraints").get_editor_property("bUseGaussSeidelConstraints")
            or SOLVER.get_editor_property("solver_muscle_activation").get_editor_property("bDoMuscleActivation")):
        raise RuntimeError("The standalone map was not saved with constitutive FEM disabled")
    BODY = ARM.get_editor_property("flesh_component")
    BOUNDARY = BODY.get_editor_property("mesh")
    BOUNDARY.set_visibility(False)
    managers = [actor for actor in unreal.GameplayStatics.get_all_actors_of_class(world,unreal.ChaosCacheManager)
                if "TutorialRightStandalonePlayback" in map(str,actor.tags)]
    if len(managers)!=1: raise RuntimeError("Expected the separately tagged native cache manager")
    MANAGER = managers[0]
    # ECacheMode is editor-only in Python's generated enum wrappers. The owned
    # map fingerprint protects the prepared Play setting; the public runtime
    # predicate additionally prevents ever starting a recorder here.
    if MANAGER.get_editor_property("bStartOnBeginPlay") or MANAGER.is_recording():
        raise RuntimeError("Standalone cache playback must be explicitly started at zero")
    if CONFIG["ml_skin"]:
        MESHES["Skin"].set_skeletal_mesh_asset(ml_view.trained_skin(CONFIG["ml_asset"]))
    CLIP = unreal.load_asset(METADATA["animation"])
    for name,mesh in MESHES.items():
        if mesh.get_num_bones()!=87: raise RuntimeError("The complete87-bone skeleton must be preserved")
        mesh.override_animation_data(CLIP,False,False,0.,METADATA["animation_rate"])
        mesh.get_anim_instance().set_animation_asset(CLIP,False,METADATA["animation_rate"])
        mesh.stop(); mesh.set_position(0.,False)
        mesh.remove_tick_prerequisite_component(BODY)
        SOLVER.add_tick_prerequisite_component(mesh)
        if name!="Bones" and not (CONFIG["ml_skin"] and name=="Skin"):
            mesh.call_method("SetMeshDeformer",(unreal.load_asset("/ChaosFlesh/Deformers/DG_FleshDeformer"),))
    BODY.add_tick_prerequisite_component(SOLVER)
    if CONFIG["ml_skin"]:
        REPORT["ml_skin"] = ml_view.activate(ARM,CONFIG["ml_asset"],skin=MESHES["Skin"])
    cameras = unreal.GameplayStatics.get_all_actors_of_class(world,unreal.CameraActor)
    if len(cameras)!=1: raise RuntimeError("Expected the saved original camera")
    CAMERA = cameras[0]
    CONTROLLER = unreal.GameplayStatics.get_player_controller(world,0)
    if CONTROLLER is None: raise RuntimeError("Standalone player controller is unavailable")
    camera_initialize()
    layer("muscles")
    unreal.SystemLibrary.execute_console_command(world,
        "p.Chaos.DebugDraw.Deformable.SimulationMesh "+("1" if TESTING else "0"))
    REPORT["components"] = {name:{"asset":mesh.get_skinned_asset().get_path_name(),"bones":mesh.get_num_bones()}
                            for name,mesh in MESHES.items()}
    REPORT["fem_settings_verified_before_start"] = True
    REPORT["cache_first_time_s"] = METADATA["first_cache_time_s"]
    start_cycle()
    save()


def verify_clock(phase):
    """Compare the uncorrected native output with the same-time authored cache."""
    from pxr import Usd
    stage = Usd.Stage.Open(METADATA["usd"]["usd_path"])
    prim = next(p for p in stage.Traverse() if p.GetAttribute("points").IsValid())
    rows = METADATA["animation_proof"]["poses"]
    frame = MESHES["Bones"].get_position()*30
    first = min(len(rows)-1,max(0,int(math.floor(frame))))
    second = min(len(rows)-1,first+1)
    alpha = frame-first
    translation = rotation = scale = 0.
    for name,a in rows[first]["bones"].items():
        b = rows[second]["bones"][name]
        expected_p = [x+(y-x)*alpha for x,y in zip(a["translation_cm"],b["translation_cm"])]
        expected_s = [x+(y-x)*alpha for x,y in zip(a["scale"],b["scale"])]
        q = quaternion_blend(a["rotation_xyzw"],b["rotation_xyzw"],alpha)
        actual_pose = MESHES["Bones"].get_socket_transform(name,unreal.RelativeTransformSpace.RTS_PARENT_BONE_SPACE)
        translation = max(translation,math.dist(actual_pose.translation.to_tuple(),expected_p))
        scale = max(scale,math.dist(actual_pose.scale3d.to_tuple(),expected_s))
        actual_q = quaternion_unit(actual_pose.rotation.to_tuple())
        rotation = max(rotation,min(math.dist(actual_q,q),math.dist(actual_q,[-v for v in q])))
    if translation>1e-4 or rotation>1e-5 or scale>1e-5:
        REPORT["last_bone_clock_probe"] = {"cache_time_s":phase,"bone_max_translation_error_cm":translation,
            "bone_max_quaternion_error":rotation,"bone_max_scale_error":scale,"bone_count":87}
        raise RuntimeError(f"The standalone native bone pose differs from its verified source: {translation}, {rotation}, {scale}")
    REPORT["last_bone_clock_probe"] = {"cache_time_s":phase,"bone_max_translation_error_cm":translation,
        "bone_max_quaternion_error":rotation,"bone_max_scale_error":scale,"bone_count":87,"passed":True}
    positions = prim.GetAttribute("points").Get(Usd.TimeCode(phase))
    indices = prim.GetAttribute("faceVertexIndices").Get()
    actual = unreal.ProceduralMeshLibrary.get_section_from_procedural_mesh(BOUNDARY,0)[0]
    if len(actual)!=len(indices) or not actual:
        raise RuntimeError(f"Native cached output boundary topology: actual={len(actual)}, expected={len(indices)}")
    errors = [math.dist(point.to_tuple(),positions[index]) for point,index in zip(actual,indices)]
    if any(not math.isfinite(value) for value in errors) or max(errors)>.01:
        raise RuntimeError("Native game cache and animation clocks disagree: "+str(max(errors))+" cm")
    return {"cache_time_s":phase,"animation_time_s":MESHES["Bones"].get_position(),
        "boundary_max_error_cm":max(errors),"boundary_rms_error_cm":math.sqrt(sum(e*e for e in errors)/len(errors)),
        "bone_max_translation_error_cm":translation,"bone_max_quaternion_error":rotation,
        "bone_max_scale_error":scale,"bone_count":87,"forced_pose_alignment":False,"epoch":EPOCH}


def verify_test_ml():
    """Finite isolated checks only; ordinary user playback needs no editor ABI."""
    if not TESTING:
        raise RuntimeError("Native ML diagnostics are restricted to finite isolated tests")
    import emil_tutorial_ml_view as ml_view
    from emil_tutorial_ml import _NativeTrainingAPI
    cache_mode = _NativeTrainingAPI().property_text(MANAGER,"CacheMode")
    if cache_mode.rsplit("::",1)[-1]!="Play":
        raise RuntimeError("The native standalone cache manager is not in Play mode: "+cache_mode)
    native = ml_view.validate_native(ARM)
    weights = ml_view.read_weights(ARM)
    _,tags = ml_view._trained_asset(CONFIG["ml_asset"])
    expected_count = int(tags["MLDeformer.MorphModel.NumMorphTargets"] or 0)
    components = weights["components"]
    if len(components)!=1:
        raise RuntimeError("Standalone ML validation requires one native skin component")
    record = components[0]
    if (record["count"]!=expected_count or not record["has_valid_transforms"]
            or abs(record["mean_morph_weight"]-1.)>1e-6
            or not all(math.isfinite(value) for value in record["weights"])):
        raise RuntimeError("Standalone native ML weights/transforms did not reach their trained state")
    result = {"native_setup":native,"native_weights":weights,"expected_morph_targets":expected_count,
        "native_cache_mode":cache_mode,
        "rendered_gpu_effect_proven":False,
        "scope":"Native compatibility, initialized inference and finite registered morph weights; inspect rendered images separately"}
    if METADATA["mode"]=="curves":
        curves = {name:float(MESHES[name].get_anim_instance().get_curve_value("BicepsActivation"))
                  for name in ("Bones","Skin")}
        if any(not math.isfinite(value) for value in curves.values()) or abs(curves["Skin"]-curves["Bones"])>1e-4:
            raise RuntimeError("Standalone skin and bones evaluate different BicepsActivation curves")
        result["actual_BicepsActivation"] = curves
    return result


def test_tick(phase):
    global HOLD
    duration = METADATA["duration_s"]
    plan = [("forward",duration/6,0),("peak",duration/2,0),
            ("return",duration*5/6,0),("restarted",duration/6,1)]
    index = len(REPORT["states"])
    label,target,epoch = plan[index]
    if HOLD is None:
        if EPOCH<epoch or phase<target: return
        SOLVER.set_component_tick_enabled(False)
        for mesh in MESHES.values(): mesh.stop()
        HOLD = {"label":label,"phase":phase,"frame":FRAME,"views":["muscles","fat","skin"] if CAPTURE else [],
                "pending":None,"ready":0,"value":None}
        return
    if FRAME-HOLD["frame"]<4: return
    if "proof" not in HOLD:
        HOLD["proof"] = verify_clock(HOLD["phase"])
        if CONFIG["ml_skin"]: HOLD["proof"]["ml_inference"] = verify_test_ml()
    if HOLD["pending"]:
        if not HOLD["pending"].is_file():
            if time.monotonic()-HOLD["requested"]>15: raise RuntimeError("Native game screenshot did not arrive")
            return
        HOLD["pending"] = None
    if HOLD["views"] or HOLD["value"]:
        if HOLD["value"] is None:
            HOLD["value"] = HOLD["views"].pop(0)
            layer(HOLD["value"])
            HOLD["ready"] = FRAME+4
            return
        if FRAME<HOLD["ready"]: return
        target = OUTPUT/(label+"-"+HOLD["value"]+".png")
        HOLD["value"] = None
        HOLD["pending"],HOLD["requested"] = target,time.monotonic()
        unreal.SystemLibrary.execute_console_command(WORLD,f'HighResShot 1 filename="{target.as_posix()}"')
        return
    REPORT["states"][label] = HOLD["proof"]
    HOLD = None
    save()
    if len(REPORT["states"])==len(plan):
        REPORT.update(ok=True,finished=True,native_game_validated=True)
        save()
        unreal.SystemLibrary.execute_console_command(WORLD,"quit")
        return
    for mesh in MESHES.values(): mesh.play(False)
    SOLVER.set_component_tick_enabled(True)


def tick(delta):
    global FRAME,EPOCH,PAUSED,LAST_REPORT,BENCHMARK_STARTED,BENCHMARK_LAYER
    try:
        now = time.monotonic()
        METER.observe(time.perf_counter())
        if WORLD is None:
            if now<READY: return True
            name = METADATA["level"].rsplit("/",1)[-1]
            world = unreal.find_object(None,METADATA["level"]+"."+name)
            if world is None: return True
            initialize(world)
            return True
        FRAME += 1
        if key("Escape"):
            REPORT.update(ok=True,finished=True,exit_reason="user")
            save(); unreal.SystemLibrary.execute_console_command(WORLD,"quit")
            return False
        for name,value in (("One","muscles"),("Two","fat"),("Three","skin")):
            if key(name): layer(value)
        if key("F4"): unreal.SystemLibrary.execute_console_command(WORLD,"stat unit")
        if key("SpaceBar") and not TESTING:
            PAUSED = not PAUSED
            SOLVER.set_component_tick_enabled(not PAUSED)
            for mesh in MESHES.values(): mesh.stop() if PAUSED else mesh.play(False)
        camera_update(min(.1,max(0.,delta)))
        phase = MESHES["Bones"].get_position()/METADATA["animation_rate"]
        if not math.isfinite(phase): raise RuntimeError("Native animation returned a nonfinite time")
        if not REPORT.get("viewer_ready") and (not TESTING or BOUNDARY.get_num_sections()>0):
            REPORT["viewer_ready"] = True
        benchmark_seconds = CONFIG.get("benchmark_seconds",0.)
        if benchmark_seconds and REPORT.get("viewer_ready"):
            if BENCHMARK_STARTED is None: BENCHMARK_STARTED = now
            elapsed = now-BENCHMARK_STARTED
            views = ("muscles","fat","skin") if benchmark_seconds>=9. else ("muscles",)
            value = views[min(len(views)-1,int(elapsed/benchmark_seconds*len(views)))]
            if value!=BENCHMARK_LAYER:
                if BENCHMARK_LAYER is not None:
                    BENCHMARK_LAYERS.append({"layer":BENCHMARK_LAYER,"sample":METER.summary(),
                        "window":"Final two seconds before the layer switch; first second after switch excluded"})
                BENCHMARK_LAYER = value
                layer(value)
            if now-BENCHMARK_STARTED>=benchmark_seconds:
                BENCHMARK_LAYERS.append({"layer":BENCHMARK_LAYER,"sample":METER.summary(),
                    "window":"Final two seconds before exit; first second after switch excluded"})
                REPORT["benchmark"] = {"duration_s":now-BENCHMARK_STARTED,"steady_state":METER.summary(),
                    "layers":BENCHMARK_LAYERS,
                    "timing":FRAME_TIMING,
                    "debug_mesh":False,"captures":False,"native_diagnostic_abi":False,
                    "scope":"Ordinary cached viewer after readiness; final two-second frame window"}
                REPORT.update(ok=True,finished=True,exit_reason="benchmark_complete")
                save(); unreal.SystemLibrary.execute_console_command(WORLD,"quit")
                return False
        if not PAUSED and HOLD is None and phase>=METADATA["duration_s"]-1e-6:
            EPOCH += 1
            start_cycle()  # All skeletal clocks and the adapter reset together.
            phase = 0.
        if TESTING: test_tick(phase)
        if now-LAST_REPORT>=1.:
            LAST_REPORT = now
            REPORT["progress"] = {"frame":FRAME,"cache_time_s":phase,"epoch":EPOCH,
                "animation_time_s":MESHES["Bones"].get_position(),"paused":PAUSED,
                "actual_activation":MESHES["Bones"].get_anim_instance().get_curve_value("BicepsActivation")}
            REPORT["performance"] = METER.summary()
            unreal.SystemLibrary.print_string(WORLD,
                f'Emil {METADATA["mode"]} | CACHE | {METER.text()}\n1 Muscles  2 Fat  3 Skin | Space Pause | RMB Orbit  Wheel Zoom  R Reset | Esc Exit',
                True,False,unreal.LinearColor(.8,1.,.9,1.),1.5,unreal.Name("TutorialStandaloneStatus"))
            save()
        return not REPORT.get("finished",False)
    except Exception:
        REPORT.update(ok=False,finished=True,error=traceback.format_exc())
        save(); unreal.log_error(REPORT["error"])
        unreal.SystemLibrary.execute_console_command(WORLD,"quit")
        return False


if METADATA["first_cache_time_s"]!=0. or METADATA["fem_enabled"]:
    raise RuntimeError("Prepare the zero-start native cache with FEM disabled first")
if digest(METADATA["usd"]["usd_path"])!=METADATA["usd"]["sha256"]:
    raise RuntimeError("Standalone native USD differs from its saved provenance")
save()
HANDLE = unreal.register_ticker_callback(tick,0.)
