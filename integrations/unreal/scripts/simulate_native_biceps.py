"""Read real native Flesh vertices under NullRHI, driven by a MuJoCo activation trace."""

import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback

import unreal

PROJECT = Path(__file__).resolve().parents[3]
OUTPUT = Path(os.environ["MYO_NATIVE_OUTPUT"])
CAPTURE = os.environ.get("MYO_NATIVE_CAPTURE") == "1"
INPUT = json.loads((PROJECT / "data/unreal/native_biceps/input.json").read_text(encoding="utf-8"))
TRACE = json.loads((PROJECT / "data/unreal/native_biceps/trace.json").read_text(encoding="utf-8"))
REPORT = {"ok": False, "deformer": "native_chaos_flesh", "physics_feedback": False,
          "engine": unreal.SystemLibrary.get_engine_version(), "states": {},
          "null_rhi": "-NullRHI" in unreal.SystemLibrary.get_command_line(),
          "source": "myo.character_state.v2 clamped-joint activation trace"}
WORLD = COMPONENT = DRIVER = INSTANCE = MESH = None
STARTED = None
READY = time.monotonic() + 2
BASE = None
ANCHORS = None
LAST_SAVE = 0.
FINISHED = None


def save():
    (OUTPUT / "native.json").write_text(json.dumps(REPORT, indent=2), encoding="utf-8")


def positions():
    if MESH.get_num_sections() < 1:
        raise RuntimeError("NullRHI did not produce a readable native Flesh surface")
    points = unreal.ProceduralMeshLibrary.get_section_from_procedural_mesh(MESH, 0)[0]
    result = [[p.x, p.y, p.z] for p in points]
    if not result or not all(math.isfinite(v) for p in result for v in p):
        raise RuntimeError("Native Flesh surface is empty or nonfinite")
    return result


def sample(label, state):
    global BASE, ANCHORS
    points = positions()
    if BASE is None:
        BASE = points
        section = unreal.ProceduralMeshLibrary.get_section_from_procedural_mesh(MESH, 0)
        indices = list(section[1])
        triangles = [indices[i:i+3] for i in range(0, len(indices), 3)]
        (OUTPUT / "native-topology.json").write_text(json.dumps({"triangles": triangles,
            "source": "native Flesh visualization mesh", "vertices": len(points)}), encoding="utf-8")
        cap = INPUT["caps"]
        ANCHORS = [i for i, p in enumerate(points) if p[2] <= cap["insertion_max_z"] or p[2] >= cap["origin_min_z"]]
        if len(ANCHORS) < 6:
            raise RuntimeError("Missing native attachment caps")
    if len(points) != len(BASE):
        raise RuntimeError("Native surface topology changed during activation")
    errors = [math.dist(p, b) for p, b in zip(points, BASE)]
    actual = INSTANCE.get_curve_value("MyoBICshort")
    m = next(m for m in state["muscles"] if m["name"] == "BICshort")
    if abs(actual - m["activation"]) > .002:
        raise RuntimeError(f"Native curve disagrees with MuJoCo activation: {actual} vs {m['activation']}")
    drift = max(errors[i] for i in ANCHORS)
    if drift > .001:
        raise RuntimeError(f"Native attachment moved: {drift} cm")
    indices = list(unreal.ProceduralMeshLibrary.get_section_from_procedural_mesh(MESH, 0)[1])
    terms = []
    for i in range(0, len(indices), 3):
        a, b, c = (points[indices[i+j]] for j in range(3))
        terms.append(a[0]*(b[1]*c[2]-b[2]*c[1]) + a[1]*(b[2]*c[0]-b[0]*c[2]) + a[2]*(b[0]*c[1]-b[1]*c[0]))
    volume = abs(math.fsum(terms) / 6)
    REPORT["states"][label] = {"vertices": len(points), "actual_curve": actual,
        "surface_volume_abs_cm3": volume,
        "source_muscle": m, "source_sequence": state["sequence"],
        "rms_displacement_cm": math.sqrt(sum(v*v for v in errors) / len(errors)),
        "max_displacement_cm": max(errors), "anchor_drift_cm": drift, "anchor_corners": len(ANCHORS)}
    (OUTPUT / f"native-{label}-vertices.json").write_text(json.dumps(points), encoding="utf-8")
    if CAPTURE:
        frame = OUTPUT / f"native-{label}.png"
        unreal.SystemLibrary.execute_console_command(WORLD,
            f"HighResShot {os.environ['MYO_NATIVE_WIDTH']}x{os.environ['MYO_NATIVE_HEIGHT']} filename={frame.as_posix()}")
        REPORT["states"][label]["frame"] = str(frame)
    save()


def tick(delta):
    global WORLD, COMPONENT, DRIVER, INSTANCE, MESH, STARTED, LAST_SAVE, FINISHED
    try:
        now = time.monotonic()
        if now < READY:
            return True
        if FINISHED is not None:
            if not CAPTURE or all((OUTPUT / f"native-{label}.png").is_file() for label in ("relaxed", "active", "released")):
                unreal.SystemLibrary.execute_console_command(WORLD, "quit")
                return False
            if now - FINISHED > 5:
                raise RuntimeError("Native rendered frames were not saved")
            return True
        if WORLD is None:
            WORLD = unreal.find_object(None, "/Game/Generated/NativeBiceps_v1/L_NativeBiceps.L_NativeBiceps")
            if WORLD is None:
                return True
            actors = unreal.GameplayStatics.get_all_actors_of_class(WORLD, unreal.FleshActor)
            if len(actors) != 1:
                raise RuntimeError("The single-muscle proof must contain exactly one native Flesh actor")
            actor = actors[0]
            COMPONENT = actor.get_editor_property("flesh_component")
            MESH = COMPONENT.get_editor_property("mesh")
            DRIVER = actor.get_component_by_class(unreal.SkeletalMeshComponent)
            animation = unreal.load_asset("/Game/Generated/NativeBiceps_v1/A_ActivationCycle")
            DRIVER.override_animation_data(animation, False, False, 0., 1.)
            DRIVER.stop()
            INSTANCE = DRIVER.get_anim_instance()
            if INSTANCE is None:
                raise RuntimeError("Native curve carrier has no animation instance")
            DRIVER.set_position(0., False)
            solver = unreal.GameplayStatics.get_all_actors_of_class(WORLD, unreal.DeformableSolverActor)[0].get_editor_property("solver_component")
            connected = solver.get_editor_property("connected_objects").get_editor_property("deformable_components")
            if COMPONENT not in connected:
                raise RuntimeError("The saved native solver does not contain the muscle")
            REPORT.update(solver_class=solver.get_class().get_name(), component_class=COMPONENT.get_class().get_name(),
                flesh=COMPONENT.get_rest_collection().get_path_name(), persisted_solver_connection=True)
            timing = solver.get_editor_property("solver_timing")
            # Runtime Python does not retain every editor snake-case alias.
            REPORT["solver_timing"] = {key: timing.get_editor_property(key) for key in (
                "NumSubSteps", "NumSolverIterations", "FixTimeStep", "TimeStepSize", "bDoThreadedAdvance")}
            # Settle the zero-activation specimen before defining its baseline.
            STARTED = now + 4.
            save()
            return True
        elapsed = now - STARTED
        frames = TRACE["frames"]
        index = max(0, min(len(frames) - 1, int(elapsed / frames[0]["control_dt_s"])))
        state = frames[index]
        muscle = next(m for m in state["muscles"] if m["name"] == "BICshort")
        DRIVER.set_position(muscle["activation"], False)
        if elapsed >= 1.5 and "relaxed" not in REPORT["states"]:
            sample("relaxed", state)
        if elapsed >= 4.7 and "active" not in REPORT["states"]:
            sample("active", state)
        if elapsed >= 13. and "release_early" not in REPORT["states"]:
            sample("release_early", state)
        if elapsed >= 30. and "released" not in REPORT["states"]:
            sample("released", state)
            active = REPORT["states"]["active"]["rms_displacement_cm"]
            released = REPORT["states"]["released"]["rms_displacement_cm"]
            if active < .001:
                raise RuntimeError("Native anatomical Flesh did not respond to the physical activation")
            if released > active * .1:
                raise RuntimeError(f"Native release did not recover: {active=}, {released=}")
            asset = PROJECT / "integrations/unreal/MyoD1/Content/Generated/NativeBiceps_v1/Flesh_BICshort.uasset"
            REPORT.update(ok=True, asset_sha256=hashlib.sha256(asset.read_bytes()).hexdigest(),
                source_sha256=INPUT["source_sha256"],
                scope="Actual native anatomical Flesh response/release, one clamped muscle; not a full moving arm or skin")
            save()
            FINISHED = now
            return True
        if now - LAST_SAVE > 1:
            REPORT.update(last_sequence=state["sequence"], source_activation=muscle["activation"], elapsed_s=elapsed)
            save()
            LAST_SAVE = now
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
HANDLE = unreal.register_ticker_callback(tick, .02)
