"""Native Flesh viewer: layers, camera, live MuJoCo and recorded verification."""

import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import unreal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from emil_performance import FrameMeter

PROJECT = Path(__file__).resolve().parents[3]
ROOT = "/Game/Generated/EmilArm_v1"
OUTPUT = Path(os.environ["MYO_EMIL_OUTPUT"])
CAPTURE = os.environ.get("MYO_EMIL_CAPTURE") == "1"
INTERACTIVE = os.environ.get("MYO_EMIL_INTERACTIVE") == "1"
LIVE = os.environ.get("MYO_EMIL_LIVE") == "1"
NULL_RHI = "-NullRHI" in unreal.SystemLibrary.get_command_line()
MODE = os.environ.get("MYO_EMIL_MODE", "tour")
PERF = MODE in ("perf", "perf-no-flesh", "perf-debug")
READ_BOUNDARY = (not INTERACTIVE and not PERF) or MODE.startswith("audit") or MODE in ("perf-debug", "cache-bake")
AUTOMATED = MODE.startswith(("audit", "review")) or MODE in ("cache-bake", "cache-stream-validate", "cache-interpolation", "cache-probe", "cache-probe-play")
MOTION_PATH = PROJECT / "data/epic/emil/motion.json"
MOTION = json.loads(MOTION_PATH.read_text())
sys.path.insert(0, str(PROJECT / "src"))
from myo.emil_tissue import biceps_fiber_drive
FIBER_PATH = PROJECT / "data/epic/emil/fiber-driver-active.json"
FIBER_CALIBRATION = json.loads(FIBER_PATH.read_text()) if FIBER_PATH.exists() else None
REPORT = {"ok": False, "deformer": "native_chaos_flesh", "physics_feedback": False,
          "motion_sha256": hashlib.sha256(MOTION_PATH.read_bytes()).hexdigest(), "states": {},
          "layer_changes": [], "live_mujoco": LIVE, "null_rhi": NULL_RHI, "engine": unreal.SystemLibrary.get_engine_version()}
REVISION_PATH = PROJECT / "data/epic/emil/attachment-revision-v2.json"
REPORT["attachment_revision"] = json.loads(REVISION_PATH.read_text()) if REVISION_PATH.exists() else []
WORLD = FLESH = BOUNDARY = CAMERA = CONTROLLER = None
COMPONENTS = {}
HUD = {}
TICKS = 0
SOURCE_TIME = 1.
LAYER = 1
PAUSED = False
YAW = 65.
PITCH = 10.
DISTANCE = 210.
CENTER = unreal.Vector(10, 0, 6)
LAST = time.monotonic()
READY = LAST + 2
FINISHED = None
PENDING = []
LAYER_HOLD = 0
HOLD_KIND = "active"
KEYS = {}
INPUT_ACTIONS = set()
BRIDGE = CURRENT = None
REST_ACTORS = []
METER = FrameMeter(OUTPUT)
LAST_REPORT = 0.
PERF_START = None
PERF_SETTLE = 0
HEALTH_STARTED = False
HEALTH_LAST = 0.
CACHE_SESSION = None
ANATOMY_FRAME = False
VIEW_FRAME = unreal.Transform(location=unreal.Vector(*MOTION["presentation"]["translation_cm"]),
                              rotation=unreal.Quat(*MOTION["presentation"]["rotation_xyzw"]).rotator())
FLEXION_STAGE = 0
FLEXION_WAIT = 0


def source_state():
    if LIVE and CURRENT is not None:
        return CURRENT["packet"]
    index = min(len(MOTION["frames"]) - 1, round(SOURCE_TIME / MOTION["dt_s"]))
    return MOTION["frames"][index]


def muscle_curves(packet):
    a = {m["name"]: m["activation"] for m in packet["muscles"]}
    return {"EmilBiceps": (a["BIClong"] + a["BICshort"]) / 2, "EmilBrachialis": a["BRA"],
            "EmilTricepsLong": a["TRIlong"], "EmilTricepsLateral": a["TRIlat"], "EmilTricepsMedial": a["TRImed"]}


def apply_live(state):
    global CURRENT, SOURCE_TIME
    CURRENT = state
    SOURCE_TIME = state["source_time_s"]
    angle = math.degrees(state["packet"]["joints"][0]["angle_rad"])
    if not 0 <= angle <= 160:
        raise RuntimeError("Physical angle exceeds the tested renderer pose domain; no physical clamp was applied")
    for component in COMPONENTS.values():
        instance = component.get_anim_instance()
        for name, value in muscle_curves(state["packet"]).items():
            instance.set_preview_curve_override(name, value, False)
        if FIBER_CALIBRATION:
            drive = biceps_fiber_drive(state["packet"], FIBER_CALIBRATION)
            instance.set_preview_curve_override(drive["curve"], drive["value"], False)
        component.set_position(angle * .02, False)
    REPORT["last_live_apply"] = {"angle": angle, "time_s": COMPONENTS["Bones"].get_position(),
        "asset": COMPONENTS["Bones"].get_anim_instance().get_animation_asset().get_path_name()}
    REPORT["live_received"] = REPORT.get("live_received", 0) + 1
    REPORT["live_source_steps"] = state["total_control_steps"]


def recorded_pose(time_s):
    global SOURCE_TIME
    SOURCE_TIME = time_s
    for component in COMPONENTS.values():
        component.set_position(time_s, False)


def save():
    (OUTPUT / "emil.json").write_text(json.dumps(REPORT, indent=2), encoding="utf-8")


def layer(value):
    global LAYER
    LAYER = value
    for name, component in COMPONENTS.items():
        component.set_visibility((name == "Bones" and value < 3) or (name == "Muscles" and value < 3)
                                 or (name == "Fat" and value == 2) or (name == "Skin" and value == 3))
    REPORT["layer_changes"].append({"layer": value, "source_time": SOURCE_TIME,
                                   "visible": {n: c.is_visible() for n, c in COMPONENTS.items()}})
    save()


def key(name):
    return CONTROLLER.was_input_key_just_pressed(input_key(name))


def input_key(name):
    if name not in KEYS:
        value = unreal.Key()
        value.set_editor_property("KeyName", name)
        KEYS[name] = value
    return KEYS[name]


def input_action(name):
    if name not in INPUT_ACTIONS:
        INPUT_ACTIONS.add(name)
        REPORT["input_actions"] = sorted(INPUT_ACTIONS)
        save()


def camera_update(dt):
    global YAW, PITCH, DISTANCE, CENTER
    if key("R"):
        YAW, PITCH, DISTANCE, CENTER = 65., 10., 210., unreal.Vector(10, 0, 6)
        input_action("camera_reset")
    dx, dy = CONTROLLER.get_input_mouse_delta()
    if CONTROLLER.is_input_key_down(input_key("RightMouseButton")):
        YAW -= dx * .25
        PITCH = max(-75., min(75., PITCH + dy * .25))
    if key("MouseScrollUp"):
        DISTANCE = max(35., DISTANCE * .90)
        input_action("zoom")
    if key("MouseScrollDown"):
        DISTANCE = min(250., DISTANCE / .90)
    if CONTROLLER.is_input_key_down(input_key("W")):
        DISTANCE = max(35., DISTANCE - 35 * dt)
        input_action("zoom")
    if CONTROLLER.is_input_key_down(input_key("S")):
        DISTANCE = min(250., DISTANCE + 35 * dt)
    for name, sign in (("A", -1), ("D", 1)):
        if CONTROLLER.is_input_key_down(input_key(name)):
            YAW += sign * 45 * dt
            input_action("orbit")
    y, p = math.radians(YAW), math.radians(PITCH)
    position = CENTER + unreal.Vector(math.cos(y)*math.cos(p), math.sin(y)*math.cos(p), math.sin(p)) * DISTANCE
    rotation = unreal.MathLibrary.find_look_at_rotation(position, CENTER)
    if ANATOMY_FRAME:
        position = unreal.MathLibrary.inverse_transform_location(VIEW_FRAME, position)
        rotation = unreal.MathLibrary.inverse_transform_rotation(VIEW_FRAME, rotation)
    CAMERA.set_actor_location(position, False, True)
    CAMERA.set_actor_rotation(rotation, False)


def hud_create():
    for actor in unreal.GameplayStatics.get_all_actors_of_class(WORLD, unreal.TextRenderActor):
        for tag in actor.tags:
            if str(tag).startswith("EmilHUD_"):
                HUD[str(tag)[8:]] = actor.get_component_by_class(unreal.TextRenderComponent)
    if set(HUD) != {"title", "phase", "values", "controls"}:
        raise RuntimeError("Missing camera HUD")
    HUD["title"].set_text("EMIL / ARM TISSUES")
    HUD["controls"].set_text("1 Muscles   2 Subcutaneous   3 Skin   |   Space Pause   |   RMB Orbit   Wheel Zoom   R Camera   F4 Timings   Esc Exit")


def sample(label):
    section = unreal.ProceduralMeshLibrary.get_section_from_procedural_mesh(BOUNDARY, 0) if READ_BOUNDARY else None
    points = [[p.x, p.y, p.z] for p in section[0]] if section else []
    if READ_BOUNDARY and (not points or not all(math.isfinite(x) for p in points for x in p)):
        raise RuntimeError("Native tissue boundary is empty or nonfinite")
    source = source_state()
    index = source["sequence"] if LIVE else min(len(MOTION["frames"]) - 1, round(SOURCE_TIME / MOTION["dt_s"]))
    expected = muscle_curves(source)
    curves = {name: COMPONENTS["Bones"].get_anim_instance().get_curve_value(name) for name in MOTION["curves"]}
    errors = [abs(v - expected[n]) for n, v in curves.items()]
    REPORT["last_animation"] = {"source_time": SOURCE_TIME, "source_index": index,
                               "curves": curves, "expected": expected}
    if max(errors) > .025:
        raise RuntimeError("Emil activation curve differs from MuJoCo")
    driver = None
    if FIBER_CALIBRATION:
        driver = biceps_fiber_drive(source, FIBER_CALIBRATION)
        driver["actual_curve"] = COMPONENTS["Bones"].get_anim_instance().get_curve_value(driver["curve"])
        if abs(driver["actual_curve"] - driver["value"]) > .025:
            raise RuntimeError("Flesh fiber-strain drive differs from its physical source")
    bones = [COMPONENTS["Bones"].get_socket_transform(n, unreal.RelativeTransformSpace.RTS_COMPONENT).translation
             for n in ("humerus_l", "ulna_l", "hand_l")]
    a, b = bones[1] - bones[0], bones[2] - bones[1]
    actual_angle = math.degrees(math.acos(max(-1., min(1., (a.x*b.x + a.y*b.y + a.z*b.z) /
                                                          (a.length() * b.length())))))
    requested_angle = math.degrees(source["joints"][0]["angle_rad"])
    if abs(actual_angle - requested_angle) > 1.:
        raise RuntimeError(f"Emil elbow differs from MuJoCo: {actual_angle} vs {requested_angle}")
    REPORT["states"][label] = {"source_index": index, "source_time": SOURCE_TIME, "layer": LAYER,
        "source_angle_deg": requested_angle, "actual_angle_deg": actual_angle, "curves": curves,
        "curve_error_max": max(errors), "vertices": len(points), "triangles": len(section[1]) // 3 if section else 0,
        "native_boundary_read": READ_BOUNDARY}
    if driver:
        REPORT["states"][label]["fiber_driver"] = driver
    REPORT["states"][label]["bone_transforms"] = {
        str(n): {"position": list(COMPONENTS["Bones"].get_socket_transform(n, unreal.RelativeTransformSpace.RTS_COMPONENT).translation.to_tuple()),
                 "rotation": list(COMPONENTS["Bones"].get_socket_transform(n, unreal.RelativeTransformSpace.RTS_COMPONENT).rotation.to_tuple())}
        for n in MOTION["tracks"]}
    if LIVE:
        REPORT["states"][label]["source_packet"] = source
    if READ_BOUNDARY:
        (OUTPUT / f"emil-{label}-vertices.json").write_text(json.dumps(points), encoding="utf-8")
    if CAPTURE:
        target = OUTPUT / f"emil-{label}.png"
        unreal.SystemLibrary.execute_console_command(WORLD, f"HighResShot 1 filename={target.as_posix()}")
        REPORT["states"][label]["frame"] = str(target)
        PENDING.append(target)
    save()


def performance_probe(now):
    global PERF_START, PERF_SETTLE, FINISHED
    if CURRENT is None:
        return
    if SOURCE_TIME < 3.5:
        value = BRIDGE.take()
        if value is not None:
            apply_live(value)
        if SOURCE_TIME < 3.5:
            BRIDGE.request()
        return
    if PERF_SETTLE < 20:
        PERF_SETTLE += 1
        return
    if PERF_START is None:
        PERF_START = now
        METER.reset(now)
        unreal.HealthSnapshotBlueprintLibrary.start_performance_snapshots()
        REPORT["benchmark"] = {"mode": MODE, "start_epoch_s": time.time(), "duration_s": 12.,
            "description": "Held physical elbow at 90 degrees, biceps/brachialis activation 0.85",
            "native_flesh_enabled": MODE != "perf-no-flesh", "debug_boundary": READ_BOUNDARY}
        return
    if now - PERF_START >= 12.:
        unreal.HealthSnapshotBlueprintLibrary.log_performance_snapshot("MYO_EMIL_PERF_" + MODE, False)
        unreal.HealthSnapshotBlueprintLibrary.stop_performance_snapshots()
        REPORT["benchmark"].update(end_epoch_s=time.time(), measured_wall_s=now - PERF_START)
        REPORT.update(ok=True, performance=METER.summary())
        if CAPTURE:
            target = OUTPUT / "emil-performance.png"
            unreal.SystemLibrary.execute_console_command(WORLD, f"HighResShot 1 filename={target.as_posix()}")
            REPORT["states"]["performance"] = {"frame": str(target)}
            PENDING.append(target)
        FINISHED = now
        save()


def tick(delta):
    global WORLD, FLESH, BOUNDARY, CAMERA, CONTROLLER, TICKS, SOURCE_TIME, PAUSED, LAST, FINISHED, LAYER_HOLD, HOLD_KIND, BRIDGE, LAST_REPORT, HEALTH_STARTED, HEALTH_LAST, FLEXION_STAGE, FLEXION_WAIT, CACHE_SESSION, ANATOMY_FRAME
    try:
        now = time.monotonic()
        dt, LAST = min(.1, now - LAST), now
        METER.observe(now)
        if now < READY:
            return True
        if FINISHED is not None:
            if not CAPTURE or all(Path(s["frame"]).is_file() for s in REPORT["states"].values()):
                if not REPORT["ok"]:
                    REPORT["ok"] = True
                    save()
                if not INTERACTIVE or AUTOMATED:
                    unreal.SystemLibrary.execute_console_command(WORLD, "quit")
                    return False
            if not INTERACTIVE or AUTOMATED:
                if now - FINISHED > 10:
                    raise RuntimeError("Emil screenshots were not saved")
                return True
        if WORLD is None:
            level = "L_EmilReview" if MODE.startswith("review") else ("L_EmilPlayback" if MODE in ("cache-play", "cache-stream-validate", "cache-native-probe") else ("L_EmilFiber" if MODE == "audit-fiber" else ("L_EmilAudit" if MODE.startswith("audit") else ("L_EmilCache" if MODE.startswith("cache") else "L_EmilArm"))))
            WORLD = unreal.find_object(None, ROOT + f"/{level}.{level}")
            if WORLD is None:
                return True
            actor = next(a for a in unreal.GameplayStatics.get_all_actors_of_class(WORLD, unreal.FleshActor)
                         if a.get_class().get_name().startswith("BP_EmilArm"))
            FLESH = actor.get_editor_property("flesh_component")
            ANATOMY_FRAME = "EmilAnatomyFrame" in map(str, actor.tags)
            REPORT["anatomy_solver_frame"] = ANATOMY_FRAME
            transform = actor.get_actor_transform()
            if ANATOMY_FRAME and (transform.translation.length() > .00001 or
                                  abs(abs(transform.rotation.w)-1.) > .000001 or
                                  max(abs(v-1.) for v in transform.scale3d.to_tuple()) > .000001):
                raise RuntimeError("Keep the native Flesh actor at identity; apply presentation rotation to the camera")
            BOUNDARY = FLESH.get_editor_property("mesh")
            BOUNDARY.set_visibility(False)
            for component in actor.get_components_by_class(unreal.SkeletalMeshComponent):
                mesh = component.get_skinned_asset()
                name = {"SK_Bones": "Bones", "SK_Muscles": "Muscles", "SK_Review_Biceps": "Muscles", "SK_Fat_v2": "Fat", "SK_Skin": "Skin"}.get(mesh.get_name())
                if name:
                    COMPONENTS[name] = component
            if set(COMPONENTS) != {"Bones", "Muscles", "Fat", "Skin"}:
                raise RuntimeError("Missing layer component")
            solver = unreal.GameplayStatics.get_all_actors_of_class(WORLD, unreal.DeformableSolverActor)[0].get_editor_property("solver_component")
            for component in COMPONENTS.values():
                # Children inherit the Flesh root's transform prerequisite.
                # Remove that edge before ordering pose -> solver -> Flesh.
                component.remove_tick_prerequisite_component(FLESH)
                solver.add_tick_prerequisite_component(component)
            FLESH.add_tick_prerequisite_component(solver)
            if not READ_BOUNDARY:
                unreal.SystemLibrary.execute_console_command(WORLD, "p.Chaos.DebugDraw.Deformable.SimulationMesh 0")
            if MODE == "perf-no-flesh" or MODE in ("cache-probe-play", "cache-interpolation"):
                solver.set_component_tick_enabled(False)
            for component in COMPONENTS.values():
                start = 1.8 if LIVE else SOURCE_TIME
                animation = unreal.load_asset(ROOT + ("/A_ElbowAngles" if LIVE else "/A_MuJoCoExercise_v2"))
                component.override_animation_data(animation, False, False, start, 1.)
                # OverrideAnimationData updates saved component data; an existing
                # single-node instance must switch its current asset explicitly.
                component.get_anim_instance().set_animation_asset(animation, False, 1.)
                component.stop()
                component.set_position(start, False)
            if LIVE:
                # Let imports/model initialization finish before starting the
                # CPU-heavy tissue solver. The first physical packet is the gate.
                solver.set_component_tick_enabled(False)
                sys.path.insert(0, str(Path(__file__).resolve().parent))
                from emil_live_bridge import LiveBridge
                BRIDGE = LiveBridge(PROJECT, OUTPUT, biceps_only=MODE == "audit-biceps")
                REPORT["biceps_only_fixture"] = MODE == "audit-biceps"
                REPORT["mujoco_pid"] = BRIDGE.process.pid
            REPORT["render_deformers"] = {}
            for name in (() if NULL_RHI else ("Muscles", "Fat", "Skin")):
                instance = COMPONENTS[name].get_mesh_deformer_instance()
                if instance is None:
                    raise RuntimeError("Missing native render deformer for " + name)
                REPORT["render_deformers"][name] = {"class": instance.get_class().get_name(),
                    "amount_set": instance.set_float_variable("Amount", 0. if MODE == "perf-no-flesh" else 1.)}
            for name, path in (("Fat", ROOT + "/M_Subcutaneous"), ("Skin", "/Game/Generated/Bones_v1/M_EmilSkin")):
                material = unreal.load_asset(path)
                for slot in range(max(1, COMPONENTS[name].get_num_materials())):
                    COMPONENTS[name].set_material(slot, material)
            CAMERA = unreal.GameplayStatics.get_all_actors_of_class(WORLD, unreal.CameraActor)[0]
            CONTROLLER = unreal.GameplayStatics.get_player_controller(WORLD, 0)
            CONTROLLER.set_view_target_with_blend(CAMERA)
            hud_create()
            layer(1)
            REPORT["viewer_limits"] = {"cpu_threads": int(os.environ.get("MYO_EMIL_CPU_THREADS", "2")),
                                       "fps_cap": int(os.environ.get("MYO_EMIL_FPS_CAP", "10")),
                                       "normal_priority": os.environ.get("MYO_EMIL_NORMAL_PRIORITY") == "1",
                                       "debug_boundary": READ_BOUNDARY}
            REPORT["viewer_clock"] = {"mode": "wall_clock_bounded" if INTERACTIVE else "recorded_lockstep",
                                      "physical_control_dt_s": .02, "max_control_steps_per_frame": 3}
            if PERF:
                unreal.SystemLibrary.execute_console_command(WORLD, "stat unit")
            REPORT["components"] = {n: c.get_path_name() for n, c in COMPONENTS.items()}
            save()
            if MODE.startswith("audit"):
                for rest_actor in unreal.GameplayStatics.get_all_actors_of_class(WORLD, unreal.FleshActor):
                    for tag in rest_actor.tags:
                        if str(tag).startswith("EmilRest_"):
                            REST_ACTORS.append((str(tag)[9:], rest_actor))
        if LIVE and CURRENT is None:
            value = BRIDGE.take()
            if value is not None:
                apply_live(value)
                solver = unreal.GameplayStatics.get_all_actors_of_class(WORLD, unreal.DeformableSolverActor)[0].get_editor_property("solver_component")
                solver.set_component_tick_enabled(True)
                if MODE == "bridge-smoke":
                    REPORT.update(ok=True, bridge_startup={"elapsed_s": time.monotonic()-BRIDGE.started,
                        "first_sequence": value["packet"]["sequence"]})
                    FINISHED = now
                    save()
                    return True
        for number, name in ((1, "One"), (2, "Two"), (3, "Three")):
            if key(name):
                input_action("layer_" + str(number))
                layer(number)
        if key("SpaceBar"):
            PAUSED = not PAUSED
            input_action("pause" if PAUSED else "resume")
            if BRIDGE:
                BRIDGE.reset_clock()
                # Pause the displayed tissue state as well as the physical
                # producer; otherwise quasistatic relaxation keeps moving it.
                solver = unreal.GameplayStatics.get_all_actors_of_class(WORLD, unreal.DeformableSolverActor)[0].get_editor_property("solver_component")
                solver.set_component_tick_enabled(not PAUSED)
        if key("F4"):
            unreal.SystemLibrary.execute_console_command(WORLD, "stat unit")
            input_action("frame_timings")
        camera_update(dt)
        state = source_state()
        phase = "ISOMETRIC / FIXED ELBOW" if SOURCE_TIME < 6 else "CURL / MUJOCO HEURISTIC"
        if LIVE and CURRENT is None:
            phase = "STARTING LOCAL MUJOCO"
        if PAUSED:
            phase += " / PAUSED"
        HUD["phase"].set_text(phase)
        HUD["values"].set_text(f"Elbow {math.degrees(state['joints'][0]['angle_rad']):.0f} deg     Biceps activation {muscle_curves(state)['EmilBiceps']:.2f}     View {LAYER}/3\n" + METER.text())
        TICKS += 1
        if (INTERACTIVE or PERF) and now - LAST_REPORT >= 1.:
            LAST_REPORT = now
            REPORT["playback"] = {"paused": PAUSED, "time_s": SOURCE_TIME,
                                  "yaw": YAW, "pitch": PITCH, "distance_cm": DISTANCE}
            REPORT["performance"] = METER.summary()
            if INTERACTIVE:
                with (OUTPUT / "playback-clock.jsonl").open("a", encoding="utf-8") as clock_log:
                    clock_log.write(json.dumps({"epoch_s": time.time(), "source_time_s": SOURCE_TIME,
                        "total_control_steps": CURRENT["total_control_steps"] if CURRENT else None,
                        "paused": PAUSED, "fps": REPORT["performance"]["fps"]}) + "\n")
            save()
        BOUNDARY.set_visibility(False)
        if TICKS < 40 or (LIVE and CURRENT is None):
            return True
        if PERF:
            performance_probe(now)
            return True
        if INTERACTIVE and not HEALTH_STARTED:
            unreal.HealthSnapshotBlueprintLibrary.start_performance_snapshots()
            HEALTH_STARTED, HEALTH_LAST = True, now
            if BRIDGE:
                BRIDGE.reset_clock()
        if INTERACTIVE and now - HEALTH_LAST >= 5.:
            unreal.HealthSnapshotBlueprintLibrary.log_performance_snapshot("MYO_EMIL_VIEWER", True)
            HEALTH_LAST = now
        if REST_ACTORS:
            boundaries = {}
            for name, rest_actor in REST_ACTORS:
                mesh = rest_actor.get_editor_property("flesh_component").get_editor_property("mesh")
                boundaries[name] = [[p.x, p.y, p.z] for p in unreal.ProceduralMeshLibrary.get_section_from_procedural_mesh(mesh, 0)[0]]
                rest_actor.destroy_actor()
            (OUTPUT / "native-rest-boundaries.json").write_text(json.dumps(boundaries), encoding="utf-8")
            (PROJECT / "data/epic/emil/native-rest-boundaries.json").write_text(json.dumps(boundaries), encoding="utf-8")
            (OUTPUT / "source-attachments.json").write_bytes((PROJECT / "data/epic/emil/audit.json").read_bytes())
            REST_ACTORS.clear()
        if INTERACTIVE and not REPORT.get("viewer_ready"):
            REPORT.update(ok=True, viewer_ready=True)
            save()
        PENDING[:] = [path for path in PENDING if not path.is_file()]
        if PENDING:
            TICKS -= 1
            return True
        if MODE.startswith("cache-probe") or MODE == "cache-bake":
            if CACHE_SESSION is None:
                from emil_cache import CacheProbe, CachePlaybackProbe, CacheRecorder
                probe = CacheRecorder if MODE == "cache-bake" else (CachePlaybackProbe if MODE.endswith("play") else CacheProbe)
                CACHE_SESSION = probe(WORLD, COMPONENTS, FLESH, BOUNDARY, REPORT, OUTPUT, recorded_pose,
                                      **({"motion": MOTION} if MODE == "cache-bake" else {}))
            if CACHE_SESSION.tick():
                FINISHED = now
                save()
                if MODE == "cache-bake":
                    unreal.SystemLibrary.execute_console_command(WORLD, "quit")
                    return False
            elif TICKS % 25 == 0:
                save()
            return True
        if MODE in ("cache-stream-validate", "review-cuff"):
            if CACHE_SESSION is None:
                from emil_cache import NativeCacheValidation
                solver = unreal.GameplayStatics.get_all_actors_of_class(WORLD, unreal.DeformableSolverActor)[0].get_editor_property("solver_component")
                CACHE_SESSION = NativeCacheValidation(WORLD, COMPONENTS, solver, BOUNDARY, OUTPUT, REPORT, sample, layer)
                if MODE == "review-cuff":
                    CACHE_SESSION.plan = {i: [(label+"-flesh", 1), (label+"-source", 1)]
                                          for i, label in ((50,"review-relaxed"), (175,"review-isometric"),
                                              (440,"review-055"), (500,"review-090"), (685,"review-132"))}
                    CACHE_SESSION.before_view = lambda label: COMPONENTS["Muscles"].get_mesh_deformer_instance().set_float_variable(
                        "Amount", 0. if label.endswith("-source") else 1.)
            SOURCE_TIME = COMPONENTS["Bones"].get_position()
            if CACHE_SESSION.tick():
                FINISHED = now
                save()
            return True
        if MODE == "cache-interpolation":
            if CACHE_SESSION is None:
                from emil_cache import CacheInterpolation
                CACHE_SESSION = CacheInterpolation(WORLD, BOUNDARY, REPORT)
            if CACHE_SESSION.tick():
                FINISHED = now
                save()
            return True
        if MODE == "cache-native-probe":
            if CACHE_SESSION is None:
                from emil_cache import NativePlaybackProbe
                CACHE_SESSION = NativePlaybackProbe(WORLD, COMPONENTS, FLESH, BOUNDARY, REPORT, OUTPUT, recorded_pose)
            if CACHE_SESSION.tick():
                FINISHED = now
                save()
            return True
        if MODE == "cache-play":
            if CACHE_SESSION is None:
                from emil_cache import NativeCachePlayer
                solver = unreal.GameplayStatics.get_all_actors_of_class(WORLD, unreal.DeformableSolverActor)[0].get_editor_property("solver_component")
                CACHE_SESSION = NativeCachePlayer(WORLD, COMPONENTS, solver, REPORT)
                METER.reset(now)
            SOURCE_TIME = CACHE_SESSION.tick(PAUSED)
            HUD["title"].set_text("EMIL / RECORDED MUJOCO + FLESH CACHE")
            return True
        if MODE == "audit-stability":
            if CACHE_SESSION is None:
                from emil_stability import StabilityProbe
                CACHE_SESSION = StabilityProbe(BOUNDARY, OUTPUT, REPORT, recorded_pose, sample)
            if CACHE_SESSION.tick():
                FINISHED = now
                save()
            return True
        if MODE in ("audit-flexion", "audit-fiber"):
            stages = (("bend-055", 8.8), ("bend-090", 10.), ("bend-112", 10.5),
                      ("bend-125", 11.), ("bend-130", 12.), ("bend-132", 13.7)) if MODE == "audit-flexion" else (
                          ("specimen-relaxed", 1.), ("specimen-active", 3.5), ("specimen-flexed", 13.7))
            if FLEXION_STAGE >= len(stages):
                FINISHED = now
                return True
            label, source_time = stages[FLEXION_STAGE]
            if FLEXION_WAIT == 0:
                SOURCE_TIME = source_time
                for component in COMPONENTS.values():
                    component.set_position(SOURCE_TIME, False)
            FLEXION_WAIT += 1
            if FLEXION_WAIT >= 30:
                sample(label)
                FLEXION_STAGE += 1
                FLEXION_WAIT = 0
            return True
        if MODE == "inspect":
            for frame, number, label in ((40, 1, "muscles"), (55, 2, "subcutaneous"), (70, 3, "skin")):
                if TICKS == frame:
                    layer(number)
                if TICKS == frame + 10:
                    sample(label)
            if TICKS >= 85:
                FINISHED = now
            return True
        if not REPORT["states"]:
            sample("relaxed")
            if not INTERACTIVE:
                HOLD_KIND, LAYER_HOLD = "relaxed", 28
        if LAYER_HOLD:
            LAYER_HOLD -= 1
            if LAYER_HOLD == 20:
                layer(2)
            elif LAYER_HOLD == 14:
                sample(HOLD_KIND + "-subcutaneous")
            elif LAYER_HOLD == 12:
                layer(3)
            elif LAYER_HOLD == 6:
                sample(HOLD_KIND + "-skin")
            elif LAYER_HOLD == 4:
                layer(1)
            return True
        if SOURCE_TIME >= 3.5 and "active-muscles" not in REPORT["states"]:
            sample("active-muscles")
            if not INTERACTIVE:
                HOLD_KIND, LAYER_HOLD = "active", 28
            return True
        if SOURCE_TIME >= 5.8 and "released" not in REPORT["states"]:
            sample("released")
        if SOURCE_TIME >= 8.8 and "extended" not in REPORT["states"]:
            sample("extended")
        if SOURCE_TIME >= 9.8 and "raising" not in REPORT["states"]:
            sample("raising")
        if SOURCE_TIME >= 13.7 and "flexed" not in REPORT["states"]:
            sample("flexed")
        if SOURCE_TIME >= 17.8 and "lowered" not in REPORT["states"]:
            sample("lowered")
            if not INTERACTIVE:
                FINISHED = now
        if PENDING:
            return True
        if not PAUSED:
            if LIVE:
                value = BRIDGE.take()
                if value is not None:
                    apply_live(value)
                BRIDGE.request(realtime=INTERACTIVE)
            else:
                SOURCE_TIME += dt if INTERACTIVE else .05
                if SOURCE_TIME > (len(MOTION["frames"]) - 1) * MOTION["dt_s"]:
                    SOURCE_TIME = 0.
                for component in COMPONENTS.values():
                    component.set_position(SOURCE_TIME, False)
        return True
    except Exception:
        REPORT["ok"] = False
        REPORT["error"] = traceback.format_exc()
        save()
        unreal.log_error(REPORT["error"])
        if WORLD is not None:
            unreal.SystemLibrary.execute_console_command(WORLD, "quit")
        return False


save()
HANDLE = unreal.register_ticker_callback(tick, 0.)
