"""Check native Flesh shape change and release at fixed endpoints in PIE."""

import json
import math
import os
from pathlib import Path
import time
import traceback

import unreal

unreal.EditorPythonScripting.set_keep_python_script_alive(True)
PATH = Path(os.environ["MYO_ACTIVATION_REPORT"])
AUTOPLAY = os.environ.get("MYO_ACTIVATION_AUTOPLAY") == "1"
REPORT = {"ok": False, "physics_feedback": False, "native_autoplay": AUTOPLAY, "states": {}}
STATE, READY = "start", time.monotonic() + 2
DEADLINE = time.monotonic() + 75
COMPONENT = DRIVER = INSTANCE = ACTOR = WORLD = None
INITIAL_TRANSFORM = None
BASE = None
FRAME = None
LABELS = iter(("relaxed", "active", "released"))
CURRENT = None
PLATEAU_SINCE = None


def positions():
    mesh = COMPONENT.get_editor_property("mesh")
    if mesh.get_num_sections() < 1:
        raise RuntimeError("Native Flesh did not build its visible simulation mesh")
    points = unreal.ProceduralMeshLibrary.get_section_from_procedural_mesh(mesh, 0)[0]
    result = [[p.x, p.y, p.z] for p in points]
    if not result or not all(math.isfinite(v) for p in result for v in p):
        raise RuntimeError("Empty or nonfinite simulation positions")
    return result


def distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def finish():
    unreal.unregister_slate_post_tick_callback(HANDLE)
    PATH.write_text(json.dumps(REPORT, indent=2), encoding="utf-8")
    unreal.log(f"MYO_FLESH_ACTIVATION {PATH}: ok={REPORT['ok']}")
    unreal.EditorPythonScripting.set_keep_python_script_alive(False)


def tick(delta_time):
    global STATE, READY, WORLD, ACTOR, COMPONENT, DRIVER, INSTANCE, INITIAL_TRANSFORM, BASE, FRAME, CURRENT, PLATEAU_SINCE
    try:
        if time.monotonic() > DEADLINE:
            raise RuntimeError(f"Flesh activation probe timed out in {STATE}")
        if time.monotonic() < READY:
            return
        editor = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
        if STATE == "start":
            actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors()
            camera = next(a for a in actors if isinstance(a, unreal.CameraActor) and a.get_actor_label() == "FleshProbeCamera")
            editor.pilot_level_actor(camera)
            editor.set_exact_camera_view(True)
            editor.editor_set_game_view(True)
            editor.editor_request_begin_play()
            STATE, READY = "play", time.monotonic() + 2
        elif STATE == "play":
            WORLD = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world()
            if WORLD is None:
                return
            ACTOR = unreal.GameplayStatics.get_all_actors_of_class(WORLD, unreal.FleshActor)[0]
            COMPONENT = ACTOR.get_editor_property("flesh_component")
            DRIVER = ACTOR.get_component_by_class(unreal.SkeletalMeshComponent)
            if DRIVER is None:
                raise RuntimeError("Saved activation driver component is missing")
            if not AUTOPLAY:
                DRIVER.set_animation_mode(unreal.AnimationMode.ANIMATION_SINGLE_NODE)
                DRIVER.stop()
            INSTANCE = DRIVER.get_anim_instance()
            if INSTANCE is None:
                raise RuntimeError("Single-node animation instance was not initialized")
            solver_actor = unreal.GameplayStatics.get_all_actors_of_class(WORLD, unreal.DeformableSolverActor)[0]
            solver = solver_actor.get_editor_property("solver_component")
            connected = solver.get_editor_property("connected_objects").get_editor_property("deformable_components")
            if COMPONENT not in connected:
                raise RuntimeError("The saved solver connection is missing; native standalone would not receive activation")
            REPORT["persisted_solver_connection"] = True
            INITIAL_TRANSFORM = str(ACTOR.get_actor_transform())
            STATE = "next"
        elif STATE == "next":
            CURRENT = next(LABELS, None)
            if CURRENT is None:
                active = REPORT["states"]["active"]["rms_from_relaxed_cm"]
                released = REPORT["states"]["released"]["rms_from_relaxed_cm"]
                if active < .001:
                    raise RuntimeError("Changing activation did not deform the mesh")
                if released >= active * .5:
                    raise RuntimeError(f"Release did not recover towards the relaxed shape: {active=}, {released=}")
                REPORT.update(ok=True, scope="Native Flesh activation and release on a non-anatomical specimen; no MyoArm coupling")
                editor.editor_request_end_play()
                finish()
                return
            value = .8 if CURRENT == "active" else 0.
            if not AUTOPLAY:
                INSTANCE.set_preview_curve_override("ProbeActivation", value, False)
            REPORT["states"][CURRENT] = {"requested_curve": value}
            PLATEAU_SINCE = None
            STATE, READY = ("plateau", time.monotonic()) if AUTOPLAY else ("settled", time.monotonic() + 4)
        elif STATE == "plateau":
            actual = INSTANCE.get_curve_value("ProbeActivation")
            expected = REPORT["states"][CURRENT]["requested_curve"]
            if abs(actual - expected) > .001:
                PLATEAU_SINCE = None
            elif PLATEAU_SINCE is None:
                PLATEAU_SINCE = time.monotonic()
            elif time.monotonic() - PLATEAU_SINCE >= .5:
                STATE = "settled"
        elif STATE == "settled":
            points = positions()
            actual = INSTANCE.get_curve_value("ProbeActivation")
            expected = REPORT["states"][CURRENT]["requested_curve"]
            if abs(actual - expected) > .001:
                raise RuntimeError(f"Animation curve did not reach its requested value: {actual=}, {expected=}")
            if str(ACTOR.get_actor_transform()) != INITIAL_TRANSFORM:
                raise RuntimeError("Specimen transform changed with activation")
            if BASE is None:
                BASE = points
            if len(points) != len(BASE):
                raise RuntimeError("Simulation mesh topology changed")
            errors = [distance(a, b) for a, b in zip(points, BASE)]
            anchors = [i for i, p in enumerate(BASE) if abs(abs(p[2]) - 6) < 1e-3
                       and min(abs(math.hypot(*p[:2]) - .5), abs(math.hypot(*p[:2]) - 2)) < 1e-3]
            if not anchors:
                raise RuntimeError("Cannot identify fixed endpoint rings in the simulation mesh")
            drift = max(errors[i] for i in anchors)
            if drift > .001:
                raise RuntimeError(f"Fixed muscle endpoints moved: {drift} cm")
            REPORT["states"][CURRENT].update(actual_curve=actual, vertices=len(points),
                rms_from_relaxed_cm=math.sqrt(sum(e * e for e in errors) / len(errors)),
                max_from_relaxed_cm=max(errors), fixed_end_drift_cm=drift, fixed_end_corners=len(anchors),
                specimen_transform_unchanged=True)
            (PATH.parent / f"{CURRENT}-vertices.json").write_text(json.dumps(points), encoding="utf-8")
            FRAME = PATH.parent / f"{CURRENT}.png"
            unreal.SystemLibrary.execute_console_command(WORLD, f"HighResShot 640x360 filename={FRAME.as_posix()}")
            STATE, READY = "capture", time.monotonic() + 1
        elif STATE == "capture":
            if not FRAME.exists():
                return
            REPORT["states"][CURRENT]["frame"] = str(FRAME)
            STATE = "next"
        PATH.write_text(json.dumps(REPORT, indent=2), encoding="utf-8")
    except Exception:
        REPORT["error"] = traceback.format_exc()
        unreal.log_error(REPORT["error"])
        if unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).is_in_play_in_editor():
            unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_request_end_play()
        finish()


PATH.write_text(json.dumps(REPORT), encoding="utf-8")
HANDLE = unreal.register_slate_post_tick_callback(tick)
