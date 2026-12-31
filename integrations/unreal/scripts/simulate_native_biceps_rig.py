"""Measure native tissue with moving bone attachments and recorded MuJoCo activation."""

import json
import hashlib
import math
import os
from pathlib import Path
import time
import traceback

import unreal

PROJECT = Path(__file__).resolve().parents[3]
ROOT = "/Game/Generated/NativeBiceps_v2"
OUTPUT = Path(os.environ["MYO_NATIVE_OUTPUT"])
CAPTURE = os.environ.get("MYO_NATIVE_CAPTURE") == "1"
SOURCE = json.loads((PROJECT / "data/unreal/native_biceps/input.json").read_text(encoding="utf-8"))
MOTION = json.loads((PROJECT / "data/unreal/native_biceps/motion.json").read_text(encoding="utf-8"))
REPORT = {"ok": False, "deformer": "native_chaos_flesh", "physics_feedback": False,
    "engine": unreal.SystemLibrary.get_engine_version(), "states": {}, "rigged": True,
    "null_rhi": "-NullRHI" in unreal.SystemLibrary.get_command_line(),
    "source": "Recorded free MuJoCo heuristic episode, v2 activation and bone poses"}
WORLD = COMPONENT = DRIVER = MESH = INSTANCE = None
READY = time.monotonic() + 2
TICKS = 0
APPLIED = 0
BASE = ORIGIN = INSERTION = INITIAL_BONE = None
FINISHED = None
BONES = {}


def save():
    (OUTPUT / "native.json").write_text(json.dumps(REPORT, indent=2), encoding="utf-8")


def positions():
    section = unreal.ProceduralMeshLibrary.get_section_from_procedural_mesh(MESH, 0)
    points = [[p.x, p.y, p.z] for p in section[0]]
    if not points or not all(math.isfinite(v) for p in points for v in p):
        raise RuntimeError("Native rig surface is empty or nonfinite")
    return points, list(section[1])


def sample(label):
    points, indices = positions()
    state = MOTION["frames"][APPLIED]
    muscle = next(m for m in state["muscles"] if m["name"] == "BICshort")
    actual_curve = INSTANCE.get_curve_value("MyoBICshort")
    if abs(actual_curve - muscle["activation"]) > .002:
        raise RuntimeError("Rig activation curve disagrees with physical activation")
    bone = DRIVER.get_socket_transform("MyoRadius", unreal.RelativeTransformSpace.RTS_COMPONENT)
    requested = MOTION["radius_in_canonical"][APPLIED]
    bone_error = math.dist([bone.translation.x, bone.translation.y, bone.translation.z], requested["position_cm"])
    REPORT["last_bone"] = {"actual": str(bone), "requested": requested, "position_error_cm": bone_error}
    if bone_error > .02:
        raise RuntimeError(f"Native bone position disagrees with MuJoCo: {bone_error} cm")
    origin_drift = max(math.dist(points[i], BASE[i]) for i in ORIGIN)
    attachment_error = []
    for i in INSERTION:
        expected = bone.transform_location(INITIAL_BONE.inverse_transform_location(unreal.Vector(*BASE[i])))
        attachment_error.append(math.dist(points[i], [expected.x, expected.y, expected.z]))
    insertion_error = max(attachment_error)
    if origin_drift > .02 or insertion_error > .05:
        raise RuntimeError(f"Native bone attachments disagree: {origin_drift=}, {insertion_error=}")
    errors = [math.dist(p, b) for p, b in zip(points, BASE)]
    volume = 0.
    for i in range(0, len(indices), 3):
        a, b, c = (points[indices[i+j]] for j in range(3))
        volume += a[0]*(b[1]*c[2]-b[2]*c[1]) + a[1]*(b[2]*c[0]-b[0]*c[2]) + a[2]*(b[0]*c[1]-b[1]*c[0])
    REPORT["states"][label] = {"vertices": len(points), "source_sequence": state["sequence"],
        "source_angle_deg": math.degrees(state["joints"][0]["angle_rad"]), "source_muscle": muscle,
        "actual_curve": actual_curve, "bone_position_error_cm": bone_error,
        "origin_drift_cm": origin_drift, "insertion_error_cm": insertion_error,
        "origin_corners": len(ORIGIN), "insertion_corners": len(INSERTION),
        "rms_displacement_cm": math.sqrt(sum(e*e for e in errors) / len(errors)),
        "max_displacement_cm": max(errors), "surface_volume_abs_cm3": abs(volume / 6.)}
    (OUTPUT / f"native-{label}-vertices.json").write_text(json.dumps(points), encoding="utf-8")
    if CAPTURE:
        frame = OUTPUT / f"native-{label}.png"
        unreal.SystemLibrary.execute_console_command(WORLD,
            f"HighResShot {os.environ['MYO_NATIVE_WIDTH']}x{os.environ['MYO_NATIVE_HEIGHT']} filename={frame.as_posix()}")
        REPORT["states"][label]["frame"] = str(frame)
    save()


def tick(delta):
    global WORLD, COMPONENT, DRIVER, MESH, INSTANCE, TICKS, APPLIED, BASE, ORIGIN, INSERTION, INITIAL_BONE, FINISHED
    try:
        now = time.monotonic()
        if now < READY:
            return True
        if FINISHED is not None:
            if not CAPTURE or all((OUTPUT / f"native-{label}.png").is_file() for label in REPORT["states"]):
                REPORT["ok"] = True
                save()
                unreal.SystemLibrary.execute_console_command(WORLD, "quit")
                return False
            if now - FINISHED > 5:
                raise RuntimeError("Native rig frames were not saved")
            return True
        if WORLD is None:
            WORLD = unreal.find_object(None, ROOT + "/L_NativeBiceps.L_NativeBiceps")
            if WORLD is None:
                return True
            actor = unreal.GameplayStatics.get_all_actors_of_class(WORLD, unreal.FleshActor)[0]
            COMPONENT = actor.get_editor_property("flesh_component")
            MESH = COMPONENT.get_editor_property("mesh")
            DRIVER = actor.get_component_by_class(unreal.SkeletalMeshComponent)
            DRIVER.override_animation_data(unreal.load_asset(ROOT + "/A_MuJoCoMotion_v3"), False, False, 0., 1.)
            DRIVER.stop()
            DRIVER.set_position(0., False)
            INSTANCE = DRIVER.get_anim_instance()
            solver = unreal.GameplayStatics.get_all_actors_of_class(WORLD, unreal.DeformableSolverActor)[0].get_editor_property("solver_component")
            connected = solver.get_editor_property("connected_objects").get_editor_property("deformable_components")
            if COMPONENT not in connected:
                raise RuntimeError("Native rig was not persisted in the solver")
            REPORT.update(persisted_solver_connection=True, component_class=COMPONENT.get_class().get_name(),
                flesh=COMPONENT.get_rest_collection().get_path_name(), fixed_solver_dt_s=1/60,
                source_sha256=SOURCE["source_sha256"], geometry_sha256=SOURCE["geometry_sha256"])
            timing = solver.get_editor_property("solver_timing")
            REPORT["solver_timing"] = {key: timing.get_editor_property(key) for key in (
                "NumSubSteps", "NumSolverIterations", "FixTimeStep", "TimeStepSize", "bDoThreadedAdvance")}
            for pose in MOTION.get("render_bones_in_canonical", [[]])[0]:
                actors = unreal.GameplayStatics.get_all_actors_with_tag(WORLD, "NativeBone_" + pose["name"])
                if len(actors) != 1:
                    raise RuntimeError("Native scene is missing its persisted MyoArm bones")
                BONES[pose["name"]] = actors[0]
            REPORT["rendered_bones"] = len(BONES)
            save()
            return True
        TICKS += 1
        if TICKS < 180:
            return True
        if BASE is None:
            BASE, indices = positions()
            caps = SOURCE["caps"]
            ORIGIN = [i for i, p in enumerate(BASE) if p[2] >= caps["origin_min_z"]]
            INSERTION = [i for i, p in enumerate(BASE) if p[2] <= caps["insertion_max_z"]]
            if min(len(ORIGIN), len(INSERTION)) < 3:
                REPORT["cap_diagnostic"] = {"min": [min(p[j] for p in BASE) for j in range(3)],
                    "max": [max(p[j] for p in BASE) for j in range(3)],
                    "origin_corners": len(ORIGIN), "insertion_corners": len(INSERTION),
                    "bone": str(DRIVER.get_socket_transform("MyoRadius", unreal.RelativeTransformSpace.RTS_COMPONENT))}
                raise RuntimeError("Cannot identify both native cap attachments")
            INITIAL_BONE = DRIVER.get_socket_transform("MyoRadius", unreal.RelativeTransformSpace.RTS_COMPONENT)
            (OUTPUT / "native-topology.json").write_text(json.dumps({"vertices": len(BASE),
                "triangles": [indices[i:i+3] for i in range(0, len(indices), 3)]}), encoding="utf-8")
            sample("initial")
        simulated_time = (TICKS - 180) / 60.
        for label, when in (("hold90", 2.8), ("flex130", 7.8), ("coactivation130", 11.8), ("return90", 18.)):
            if simulated_time >= when and label not in REPORT["states"]:
                sample(label)
        if "return90" in REPORT["states"]:
            if REPORT["states"]["flex130"]["max_displacement_cm"] < .1:
                raise RuntimeError("Native tissue did not respond to the moving skeleton")
            REPORT["scope"] = "Native anatomical tissue with bone-driven attachments and recorded MuJoCo activation; one muscle, no feedback or skin"
            asset = PROJECT / "integrations/unreal/MyoD1/Content/Generated/NativeBiceps_v2/Flesh_BICshort.uasset"
            REPORT["asset_sha256"] = hashlib.sha256(asset.read_bytes()).hexdigest()
            FINISHED = now
            save()
            return True
        frames = MOTION["frames"]
        APPLIED = min(len(frames) - 1, round(simulated_time / frames[0]["control_dt_s"]))
        DRIVER.set_position(frames[APPLIED]["simulation_time_s"], False)
        for pose in MOTION.get("render_bones_in_canonical", [[]] * len(frames))[APPLIED]:
            position = pose["position_cm"]
            BONES[pose["name"]].set_actor_transform(unreal.Transform(
                location=unreal.Vector(position[0], position[1], position[2] + 100),
                rotation=unreal.Quat(*pose["quaternion_xyzw"]).rotator()), False, True)
        if TICKS % 60 == 0:
            REPORT.update(simulated_time_s=simulated_time, source_sequence=APPLIED)
            save()
        return True
    except Exception:
        REPORT["ok"] = False
        REPORT["error"] = traceback.format_exc()
        unreal.log_error(REPORT["error"])
        save()
        if WORLD is not None:
            unreal.SystemLibrary.execute_console_command(WORLD, "quit")
        return False


save()
HANDLE = unreal.register_ticker_callback(tick, 0.)
