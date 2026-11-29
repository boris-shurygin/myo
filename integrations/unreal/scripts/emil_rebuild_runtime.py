"""Stage-by-stage review of the independent Emil reconstruction."""

import json
import math
import os
from pathlib import Path
import time
import traceback

import unreal

ROOT = "/Game/Generated/EmilArm_v2"
SOURCE = "/Game/ExampleContent/5_5_ChaosFlesh/Characters/Emil"
OUTPUT = Path(os.environ["MYO_EMIL_OUTPUT"])
MODE = os.environ["MYO_EMIL_MODE"]
CAPTURE = os.environ.get("MYO_EMIL_CAPTURE") == "1"
EDITOR_SESSION = os.environ.get("MYO_EDITOR_SESSION") == "1"
REPORT = {"ok": False, "stage": MODE, "states": {}, "physics_feedback": False}
WORLD = ARM = CAMERA = None
COMPONENTS = {}
TICK = 0
INDEX = 0
WAIT = 0
PENDING = None
PENDING_SINCE = None
STARTED = time.monotonic()
SOLVER = BOUNDARY = None
NATIVE_FRAME = 0
NATIVE_ANGLE = 53.346
PREVIOUS = None
STABLE = 0
NATIVE_PLAN = [("native-rest",53.346,0.),("passive-055",55.,0.),("passive-090",90.,0.),
               ("passive-132",132.,0.),("active-090",90.,.85),("released-090",90.,0.)]
POSES = [("source-02", "source", 2.), ("source-04", "source", 4.),
         ("source-06", "source", 6.), ("source-09", "source", 9.), ("source-12", "source", 12.),
         ("retarget-055", "retarget", 1.1), ("retarget-090", "retarget", 1.8),
         ("retarget-132", "retarget", 2.64)]


def save():
    (OUTPUT/"emil.json").write_text(json.dumps(REPORT, indent=2))


def finish():
    global WORLD,ARM,CAMERA,SOLVER,BOUNDARY
    if EDITOR_SESSION:
        import emil_rebuild
        emil_rebuild.ACTIVE_JOB = None
        unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_request_end_play()
        WORLD = ARM = CAMERA = SOLVER = BOUNDARY = None
        COMPONENTS.clear()
    else:
        unreal.SystemLibrary.execute_console_command(WORLD,"quit")


def capture(label):
    global PENDING,PENDING_SINCE
    PENDING = OUTPUT/(label+".png")
    PENDING_SINCE = time.monotonic()
    if SOLVER:
        SOLVER.set_component_tick_enabled(False)
    if EDITOR_SESSION:
        # FinishLoadingBeforeScreenshot can pump the editor while a solver tick
        # is active. An external window capture keeps that out of the FEM loop.
        REPORT["capture_request"] = str(PENDING)
        save()
    else:
        unreal.SystemLibrary.execute_console_command(WORLD,f"HighResShot 1 filename={PENDING.as_posix()}")


def native_tick():
    global INDEX, WAIT, PENDING, NATIVE_FRAME, NATIVE_ANGLE, PREVIOUS, STABLE
    if INDEX == len(NATIVE_PLAN):
        REPORT["finished"] = True
        REPORT["ok"] = all(s["converged"] for s in REPORT["states"].values())
        save()
        finish()
        return False
    label,target,activation = NATIVE_PLAN[INDEX]
    NATIVE_FRAME += 1
    if NATIVE_FRAME < 12:
        return True
    SOLVER.set_component_tick_enabled(True)
    delta = max(-.5,min(.5,target-NATIVE_ANGLE))
    NATIVE_ANGLE += delta
    for component in COMPONENTS.values():
        component.set_position(NATIVE_ANGLE*.02,False)
        component.get_anim_instance().set_preview_curve_override("EmilBiceps",activation,False)
    if abs(delta) > .00001:
        WAIT,PREVIOUS,STABLE = 0,None,0
        return True
    WAIT += 1
    if WAIT%10:
        return True
    points = [p.to_tuple() for p in unreal.ProceduralMeshLibrary.get_section_from_procedural_mesh(BOUNDARY,0)[0]]
    if not points:
        raise RuntimeError("Native biceps boundary missing")
    drift = max(math.dist(a,b) for a,b in zip(points,PREVIOUS)) if PREVIOUS else None
    REPORT["progress"] = {"pose":label,"elbow_deg":NATIVE_ANGLE,"settle_frames":WAIT,"drift_10_frames_cm":drift}
    save()
    PREVIOUS = points
    STABLE = STABLE+1 if drift is not None and drift<.001 else 0
    if STABLE<3 and WAIT<400:
        return True
    REPORT["states"][label] = {"elbow_deg":NATIVE_ANGLE,"activation":activation,"settle_frames":WAIT,
        "drift_10_frames_cm":drift,"converged":STABLE>=3,"vertices":len(points)}
    curve = COMPONENTS["SK_BicepsSource"].get_anim_instance().get_curve_value("EmilBiceps")
    REPORT["states"][label]["actual_activation_curve"] = curve
    if abs(curve-activation)>.001:
        raise RuntimeError("Native biceps curve did not reach the requested activation")
    (OUTPUT/(label+"-vertices.json")).write_text(json.dumps(points))
    if CAPTURE:
        capture(label)
    INDEX += 1
    WAIT,PREVIOUS,STABLE = 0,None,0
    save()
    return True


def tick(delta):
    global WORLD, ARM, CAMERA, TICK, INDEX, WAIT, PENDING, SOLVER, BOUNDARY
    try:
        if time.monotonic()-STARTED < 2:
            return True
        if EDITOR_SESSION and WORLD is not None and unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world() is None:
            REPORT["cancelled"] = True
            save()
            WORLD = ARM = CAMERA = SOLVER = BOUNDARY = None
            COMPONENTS.clear()
            return False
        if WORLD is None:
            level = "L_EmilOriginal" if MODE == "rebuild-original" else "L_EmilWorkspace"
            WORLD = (unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world() if EDITOR_SESSION
                     else unreal.find_object(None, ROOT+f"/{level}.{level}"))
            if WORLD is None:
                return True
            ARM = next(a for a in unreal.GameplayStatics.get_all_actors_of_class(WORLD, unreal.FleshActor)
                       if a.get_class().get_name().startswith("BP_Emil"))
            flesh = ARM.get_editor_property("flesh_component")
            BOUNDARY = flesh.get_editor_property("mesh")
            BOUNDARY.set_visibility(False)
            for component in ARM.get_components_by_class(unreal.SkeletalMeshComponent):
                if component.get_skinned_asset() is None:
                    continue
                name = component.get_skinned_asset().get_name()
                COMPONENTS[name] = component
                component.set_visibility(name in ("SK_Bones", "SK_BicepsSource","SKM_skeleton_upper_body","SKM_Emil_upperBodyMuscles"))
                if name == "SK_BicepsSource" and component.get_num_bones() != 87:
                    raise RuntimeError("Isolated source biceps must retain all 87 original bones")
            REPORT["components"] = {n:{"asset":c.get_skinned_asset().get_path_name(),"bones":c.get_num_bones()} for n,c in COMPONENTS.items()}
            if "SK_BicepsSource" not in COMPONENTS and MODE != "rebuild-original":
                raise RuntimeError("Independent biceps render component missing")
            for actor in unreal.GameplayStatics.get_all_actors_of_class(WORLD, unreal.DeformableSolverActor):
                SOLVER = actor.get_editor_property("solver_component")
                SOLVER.set_component_tick_enabled(False)
            REPORT["solver"] = {
                "quasistatic": SOLVER.get_editor_property("solver_evolution").get_editor_property("SolverQuasistatics").get_editor_property("bDoQuasistatics"),
                "connected_bodies": [c.get_path_name() for c in SOLVER.get_editor_property("connected_objects").get_editor_property("DeformableComponents")],
                "substeps": SOLVER.get_editor_property("solver_timing").get_editor_property("NumSubSteps"),
                "iterations": SOLVER.get_editor_property("solver_timing").get_editor_property("NumSolverIterations")}
            if MODE.startswith("rebuild-biceps"):
                animation = unreal.load_asset("/Game/Generated/EmilArm_v1/A_ElbowAngles")
                for component in COMPONENTS.values():
                    component.remove_tick_prerequisite_component(flesh)
                    SOLVER.add_tick_prerequisite_component(component)
                    component.override_animation_data(animation,False,False,NATIVE_ANGLE*.02,1.)
                    component.get_anim_instance().set_animation_asset(animation,False,1.)
                    component.stop()
                    component.set_position(NATIVE_ANGLE*.02,False)
                flesh.add_tick_prerequisite_component(SOLVER)
            CAMERA = unreal.GameplayStatics.get_all_actors_of_class(WORLD, unreal.CameraActor)[0]
            unreal.GameplayStatics.get_player_controller(WORLD, 0).set_view_target_with_blend(CAMERA)
            presentation = json.loads((Path(__file__).resolve().parents[3]/"data/epic/emil/motion.json").read_text())["presentation"]
            frame = unreal.Transform(location=unreal.Vector(*presentation["translation_cm"]), rotation=unreal.Quat(*presentation["rotation_xyzw"]).rotator())
            center = unreal.Vector(10, 0, 6)
            pos = center+unreal.Vector(.42, .90, .12)*210
            CAMERA.set_actor_location(unreal.MathLibrary.inverse_transform_location(frame,pos), False, True)
            CAMERA.set_actor_rotation(unreal.MathLibrary.inverse_transform_rotation(frame,unreal.MathLibrary.find_look_at_rotation(pos,center)),False)
        if PENDING:
            if not PENDING.is_file():
                if time.monotonic()-PENDING_SINCE>10:
                    raise RuntimeError("Screenshot did not finish within ten seconds")
                return True
            PENDING = None
        if MODE.startswith("rebuild-biceps"):
            return native_tick()
        if INDEX == len(POSES):
            REPORT["ok"] = True
            save()
            finish()
            return False
        label, clip, value = POSES[INDEX]
        if WAIT == 0:
            animation = unreal.load_asset(SOURCE+"/Animation/ANIM_Emil_liftWeights" if clip=="source" else "/Game/Generated/EmilArm_v1/A_ElbowAngles")
            for component in COMPONENTS.values():
                component.override_animation_data(animation,False,False,value,1.)
                component.get_anim_instance().set_animation_asset(animation,False,1.)
                component.stop()
                component.set_position(value,False)
        WAIT += 1
        if WAIT < 8:
            return True
        bones = COMPONENTS["SKM_Emil_upperBodyMuscles" if MODE == "rebuild-original" else "SK_BicepsSource"]
        names = ("humerus_l","ulna_l","hand_l","ulna_l_twist_00")
        poses = {n: bones.get_socket_transform(n,unreal.RelativeTransformSpace.RTS_COMPONENT) for n in names}
        a = poses["ulna_l"].translation-poses["humerus_l"].translation
        b = poses["hand_l"].translation-poses["ulna_l"].translation
        angle = math.degrees(math.acos(max(-1., min(1., (a.x*b.x+a.y*b.y+a.z*b.z)/(a.length()*b.length())))))
        REPORT["states"][label] = {"clip":clip,"time":value,"elbow_deg":angle,"bones":{n:{"p":t.translation.to_tuple(),"q":t.rotation.to_tuple()} for n,t in poses.items()}}
        if CAPTURE:
            capture(label)
        INDEX += 1
        WAIT = 0
        save()
    except Exception:
        REPORT["error"] = traceback.format_exc()
        save()
        finish()
        return False
    return True


save()
HANDLE = unreal.register_ticker_callback(tick, 0.)
