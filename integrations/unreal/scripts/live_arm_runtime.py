"""Loopback V2 receiver in the installed editor's -game mode, not a packaged game."""

import json
import math
import os
from pathlib import Path
import socket
import sys
import time
import traceback

import unreal

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / ".cache/unreal/python311"))
sys.path.insert(0, str(ROOT / "src"))
from myo.unreal_surface import prepare as prepare_surface, deform, response_scales
OUTPUT = Path(os.environ["MYO_LIVE_OUTPUT"])
SURFACES = json.loads((ROOT / "data/unreal/live_arm/surfaces.json").read_text(encoding="utf-8"))
GEOMETRY = json.loads((ROOT / "data/unreal/myoarm/geometry.json").read_text(encoding="utf-8"))
RESPONSE = json.loads((ROOT / "data/unreal/live_arm/flesh-response.json").read_text(encoding="utf-8"))
SOCKET = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
SOCKET.bind(("127.0.0.1", 0))
SOCKET.setblocking(False)
REPORT = {"ok": False, "received": 0, "physics_feedback": False, "phases": {}, "samples": [],
          "deformation": "Measured Flesh response, fiber-length thickness and biceps axial-shortening proxies; not live tissue dynamics"}
WORLD = None
BONES, BODIES, MUSCLES, HUD = {}, {}, {}, {}
PAYLOAD = None
SEQUENCE = -1
LAST_RECEIVE = LAST_REPORT = 0.
LAST_EPISODE = None
CAPTURES = set()
CURRENT_PHASE = None
PHASE_START_TIME = 0.
PHASE_START_WALL = 0.


def save_report():
    temporary = OUTPUT / "live.json.tmp"
    temporary.write_text(json.dumps(REPORT, separators=(",", ":")), encoding="utf-8")
    temporary.replace(OUTPUT / "live.json")


def pose(body):
    w, x, y, z = body["quaternion_wxyz"]
    q = unreal.Quat(-x, y, -z, w)
    p = body["position_m"]
    return unreal.Transform(unreal.Vector(p[0] * 100, -p[1] * 100, p[2] * 100), q.rotator())


def initialize():
    global WORLD, PAYLOAD
    WORLD = unreal.find_object(None, "/Game/Generated/LiveArm_v1/L_LiveArm.L_LiveArm")
    if WORLD is None:
        return False
    for actor in unreal.GameplayStatics.get_all_actors_of_class(WORLD, unreal.Actor):
        for tag in actor.tags:
            tag = str(tag)
            if tag.startswith("MyoGeom:"):
                BONES[tag.split(":", 1)[1]] = actor
            elif tag.startswith("MyoBody:"):
                BODIES[tag.split(":", 1)[1]] = actor
            elif tag == "MyoPayload":
                PAYLOAD = actor
            elif tag.startswith("MyoHUD:"):
                HUD[tag.split(":", 1)[1]] = actor.get_component_by_class(unreal.TextRenderComponent)
            elif tag.startswith("MyoMuscle:"):
                name = tag.split(":", 1)[1]
                surface = actor.get_component_by_class(unreal.ProceduralMeshComponent)
                surface.set_visibility(True)
                surface.set_hidden_in_game(False)
                surface.set_editor_property("use_attach_parent_bound", False)
                material = surface.create_dynamic_material_instance(0)
                MUSCLES[name] = {"actor": actor, "surface": surface, "material": material, "created": False}
    if len(BONES) != 32 or len(MUSCLES) != 6 or PAYLOAD is None or len(HUD) != 4:
        raise RuntimeError(f"Incomplete live level: {len(BONES)} bones, {len(MUSCLES)} muscles, {len(HUD)} labels")
    for entry in SURFACES["muscles"]:
        muscle = MUSCLES[entry["name"]]
        muscle["entry"] = entry
        muscle["arrays"] = prepare_surface(entry)
    (OUTPUT / "bridge-ready.json").write_text(json.dumps({"port": SOCKET.getsockname()[1]}), encoding="utf-8")
    REPORT["ready"] = True
    REPORT["response_source"] = RESPONSE["source_sha256"]
    return True


def update_surface(muscle, state, body_poses, shorten_belly=True):
    entry = muscle["entry"]
    bands = response_scales(RESPONSE, state["activation"])
    if not all(math.isfinite(v) and .5 < v < 2 for v in bands):
        raise RuntimeError(f"Unstable Flesh surface field: {bands}")
    proximal = body_poses[entry["proximal_body"]]
    distal = body_poses[entry["distal_body"]]
    activation = state["activation"]
    base = (.56, .11, .07) if entry["name"].startswith("BIC") else (.34, .10, .17) if entry["name"].startswith("TRI") else (.30, .05, .04)
    brightness = .7 + .7 * activation
    color = unreal.LinearColor(*(c * brightness for c in base), 1.)
    muscle["material"].set_vector_parameter_value("MuscleTint", color)
    fiber_ratio = state["fiber_length_m"] / entry["fiber_reference_length_m"]
    vertex_array, normal_array, max_offset = deform(muscle["arrays"], proximal, distal, bands, fiber_ratio, shorten_belly)
    _, _, activation_offset = deform(muscle["arrays"], proximal, distal, bands)
    vertices = vertex_array.tolist()
    orientation = distal["quaternion_wxyz"]
    shape = (fiber_ratio, activation, float(shorten_belly))
    refresh_normals = (not muscle["created"]
        or max(abs(a - b) for a, b in zip(orientation, muscle["normal_orientation"])) > .025
        or max(abs(a - b) for a, b in zip(shape, muscle["normal_shape"])) > .015)
    normals = normal_array.tolist() if refresh_normals else []
    if refresh_normals:
        muscle["normal_orientation"] = orientation
        muscle["normal_shape"] = shape
    surface = muscle["surface"]
    if not muscle["created"]:
        indices = [i for face in entry["triangles"] for i in face]
        surface.create_mesh_section_linear_color(0, vertices, indices, normals, [], [], [], [], [], [], False, False)
        muscle["created"] = True
        origin, extent, radius = unreal.SystemLibrary.get_component_bounds(surface)
        muscle["diagnostic"] = {"origin": [origin.x, origin.y, origin.z],
            "extent": [extent.x, extent.y, extent.z], "radius": radius,
            "material": str(surface.get_material(0)), "actor_transform": str(muscle["actor"].get_actor_transform()),
            "scale": str(surface.get_editor_property("relative_scale3d")),
            "vertices": len(vertices), "triangles": len(indices) // 3,
            "vertex0": vertices[0], "surface_visible": surface.is_visible()}
    else:
        surface.update_mesh_section_linear_color(0, vertices, normals, [], [], [], [], [], [], False)
    return {"activation": activation, "response_activation": activation,
            "flesh_band_scale": bands, "surface_offset_max_cm": max_offset,
            "activation_offset_max_cm": activation_offset, "fiber_length_ratio": fiber_ratio,
            "fiber_length_m": state["fiber_length_m"], "tendon_force_N": state["tendon_force_N"],
            "surface_diagnostic": muscle.get("diagnostic")}


def apply(envelope):
    global LAST_EPISODE, CURRENT_PHASE, PHASE_START_TIME, PHASE_START_WALL
    state = envelope["state"]
    if envelope["schema"] != "myo.unreal_live.v1" or state["schema"] != "myo.character_state.v2":
        raise RuntimeError("Unsupported live packet schema")
    if state["geometry_sha256"] != SURFACES["geometry_sha256"]:
        raise RuntimeError("Live model geometry does not match the surface export")
    poses = {p["name"]: p for p in state["body_poses"]}
    for name, actor in BODIES.items():
        actor.set_actor_transform(pose(poses[name]), False, True)
    for offset in GEOMETRY["mesh_offsets_si"]:
        body = BODIES[offset["body"]]
        p = offset["position_m"]
        w, x, y, z = offset["quaternion_wxyz"]
        local = unreal.Transform(unreal.Vector(p[0] * 100, -p[1] * 100, p[2] * 100), unreal.Quat(-x, y, -z, w).rotator())
        world = unreal.MathLibrary.compose_transforms(local, body.get_actor_transform())
        BONES[offset["name"]].set_actor_transform(world, False, True)
    payload_position = poses["payload"]["position_m"]
    PAYLOAD.set_actor_location(unreal.Vector(payload_position[0] * 100, -payload_position[1] * 100,
                                            payload_position[2] * 100), False, True)
    inspection = envelope.get("inspection")
    shorten = inspection.get("shorten_belly", True) if inspection else True
    measured = {m["name"]: update_surface(MUSCLES[m["name"]], m, poses, shorten) for m in state["muscles"]}
    joint = state["joints"][0]
    HUD["Status"].set_text(f"{envelope['phase']} | angle {math.degrees(joint['angle_rad']):.0f} / {math.degrees(joint['target_angle_rad']):.0f} deg | {state['simulation_time_s']:.1f} s")
    if inspection:
        HUD["Title"].set_text("MYO | fixed-pose inspection")
        mode = "axial + radial" if shorten else "radial only"
        HUD["Status"].set_text(f"FIXED {inspection['angle_deg']} deg | flexors a={inspection['flexor_activation']:.1f} | {mode}")
        REPORT["inspection"] = inspection
    for group, prefix in (("Biceps", "BIC"), ("Triceps", "TRI")):
        selected = [m for m in state["muscles"] if m["name"].startswith(prefix)]
        a = max(m["activation"] for m in selected)
        force = sum(m["tendon_force_N"] for m in selected)
        HUD[group].set_text(f"{group}  activation {a:.2f} | tendon force {force:.0f} N")
    REPORT.update(ok=True, received=REPORT["received"] + 1, last_sequence=state["sequence"],
                  last_episode=state["episode"], last_simulation_time_s=state["simulation_time_s"],
                  angle_deg=math.degrees(joint["angle_rad"]), muscles=measured)
    witnesses = {}
    for name in ("humerus_r", "radius_r", "ulna_r"):
        actor = BONES[name]
        position = actor.get_actor_location()
        axes = (actor.get_actor_forward_vector(), actor.get_actor_right_vector(), actor.get_actor_up_vector())
        witnesses[name] = {"position_cm": [position.x, position.y, position.z],
                           "axes": [[v.x, v.y, v.z] for v in axes]}
    phase = envelope["phase"]
    if phase != CURRENT_PHASE or LAST_EPISODE != state["episode"]:
        CURRENT_PHASE = phase
        PHASE_START_TIME = state["simulation_time_s"]
        PHASE_START_WALL = time.monotonic()
    REPORT["phases"][phase] = REPORT["phases"].get(phase, 0) + 1
    if not REPORT["samples"] or state["simulation_time_s"] - REPORT["samples"][-1]["time_s"] >= .2 or LAST_EPISODE != state["episode"]:
        REPORT["samples"].append({"time_s": state["simulation_time_s"], "episode": state["episode"],
                                  "sequence": state["sequence"], "phase": phase,
                                  "angle_deg": math.degrees(joint["angle_rad"]),
                                  "bones": witnesses,
                                  "muscles": {name: {k: v for k, v in m.items() if k not in ("flesh_band_scale", "surface_diagnostic")}
                                              for name, m in measured.items()}})
    LAST_EPISODE = state["episode"]
    capture_delay = 2.8 if phase in ("Raise", "Lower") else 2. if phase == "Coactivation" else 1.
    capture_ready = time.monotonic() - PHASE_START_WALL >= 1.5 if inspection else state["simulation_time_s"] - PHASE_START_TIME >= capture_delay
    if os.environ.get("MYO_LIVE_CAPTURE") == "1" and phase not in CAPTURES and capture_ready:
        filename = OUTPUT / f"{phase.lower()}.png"
        width = os.environ.get("MYO_LIVE_WIDTH", "640")
        height = os.environ.get("MYO_LIVE_HEIGHT", "360")
        unreal.SystemLibrary.execute_console_command(WORLD, f"HighResShot {width}x{height} filename={filename.as_posix()}")
        CAPTURES.add(phase)
        REPORT.setdefault("captures", {})[phase] = {"path": str(filename), "sequence": state["sequence"],
            "episode": state["episode"], "time_s": state["simulation_time_s"]}


def tick(delta):
    global LAST_RECEIVE, LAST_REPORT, SEQUENCE, WORLD, PAYLOAD
    try:
        payload_valid = True
        if REPORT.get("ready"):
            try:
                payload_valid = unreal.SystemLibrary.is_valid(PAYLOAD)
            except TypeError:
                # Destroyed Python wrappers cannot be passed to a UFUNCTION.
                payload_valid = False
        if REPORT.get("ready") and not payload_valid:
            # Home restarts the presentation level, while MuJoCo keeps running.
            BONES.clear()
            BODIES.clear()
            MUSCLES.clear()
            HUD.clear()
            WORLD = PAYLOAD = None
            REPORT["ready"] = False
            REPORT["camera_resets"] = REPORT.get("camera_resets", 0) + 1
        if not REPORT.get("ready"):
            if not initialize():
                return True
        latest = None
        for _ in range(128):
            try:
                payload, address = SOCKET.recvfrom(65535)
            except BlockingIOError:
                break
            if address[0] != "127.0.0.1":
                continue
            candidate = json.loads(payload)
            seq = candidate["state"]["sequence"]
            if seq > SEQUENCE:
                SEQUENCE, latest = seq, candidate
        now = time.monotonic()
        if latest is not None:
            started = time.perf_counter()
            apply(latest)
            REPORT["last_update_ms"] = (time.perf_counter() - started) * 1000
            REPORT["max_update_ms"] = max(REPORT.get("max_update_ms", 0), REPORT["last_update_ms"])
            REPORT["update_ms_sum"] = REPORT.get("update_ms_sum", 0) + REPORT["last_update_ms"]
            REPORT["mean_update_ms"] = REPORT["update_ms_sum"] / REPORT["received"]
            if "first_packet_monotonic" not in REPORT:
                REPORT["first_packet_monotonic"] = now
            elapsed = now - REPORT["first_packet_monotonic"]
            REPORT["update_hz"] = (REPORT["received"] - 1) / elapsed if elapsed else 0.
            LAST_RECEIVE = now
        elif LAST_RECEIVE and now - LAST_RECEIVE > .5:
            HUD["Status"].set_text("STALE | model snapshots stopped; last pose held")
            REPORT["stale"] = True
        if now - LAST_REPORT > 1.:
            REPORT["snapshot_age_s"] = now - LAST_RECEIVE if LAST_RECEIVE else None
            save_report()
            LAST_REPORT = now
        return True
    except Exception:
        REPORT.update(ok=False, error=traceback.format_exc())
        unreal.log_error(REPORT["error"])
        save_report()
        SOCKET.close()
        if WORLD is not None:
            try:
                unreal.SystemLibrary.execute_console_command(WORLD, "quit")
            except TypeError:
                pass
        return False


save_report()
HANDLE = unreal.register_ticker_callback(tick, .04)
