"""Local MuJoCo heuristic driver and rest-surface export for the UE prototype."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import socket
import subprocess
import time

import numpy as np

from .geometry import MYOARM_MUSCLES
from .runtime import load_controller
from .telemetry import make_packet, encode_packet
from .unreal_geometry import MyoToUnreal, write_json
from .unreal_muscles import read_obj, apply_fit

ROOT = Path(__file__).resolve().parents[2]
SURFACE_DIR = ROOT / "data/unreal/live_arm"
DEMO_CONFIG = ROOT / "configs/d1_unreal_demo.json"


def export_surfaces(output=SURFACE_DIR):
    """Keep the existing BodyParts3D registration and two-bone attachment blend."""
    prepared = json.loads((ROOT / "data/unreal/muscles/muscles.json").read_text(encoding="utf-8"))
    source = prepared["source"]
    env, _, _ = load_controller("heuristic", DEMO_CONFIG)
    try:
        env.reset(seed=41)
        geometry = env.geometry
        if prepared["geometry_sha256"] != geometry.fingerprint:
            raise ValueError("Muscle source registration does not match MyoArm")
        model, data = env.model, env.data
        humerus = model.body("humerus_r").id
        elbow = (data.xanchor[geometry.elbow_id] - data.xpos[humerus]) @ data.xmat[humerus].reshape(3, 3)
        muscles = []
        for muscle_index, name in enumerate(MYOARM_MUSCLES):
            entry = next(e for e in source["assets"] if e["myo_id"] == name)
            path = ROOT / "data/bodyparts3d/source" / (entry["element_id"] + ".obj")
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError(f"Changed anatomical source: {name}")
            vertices, faces = read_obj(path)
            proximal = apply_fit(vertices, prepared["fits"]["humerus_r"])
            distal_body = "radius_r" if name.startswith("BIC") else "ulna_r"
            distal = apply_fit(vertices, prepared["fits"][distal_body])
            t = np.clip((elbow[1] - proximal[:, 1] + .025) / .045, 0, 1)
            weights = t * t * (3 - 2 * t)
            # The canonical Flesh-to-surface transfer uses longitudinal slices.
            # Its activation residual is applied before the explicit pose blend.
            center = proximal.mean(axis=0)
            _, _, axes = np.linalg.svd(proximal - center, full_matrices=False)
            axis = axes[0] * (1 if axes[0, 1] > 0 else -1)
            along = (proximal - center) @ axis
            u = (along - along.min()) / np.ptp(along)
            radial = proximal - center - along[:, None] * axis
            ue_proximal = MyoToUnreal.positions(proximal)
            ue_faces = faces[:, [0, 2, 1]]
            normals = np.zeros_like(ue_proximal)
            a, b, c = (ue_proximal[ue_faces[:, i]] for i in range(3))
            face_normals = np.cross(b - a, c - a)
            for i in range(3):
                np.add.at(normals, ue_faces[:, i], face_normals)
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
            muscles.append({"name": name, "element_id": entry["element_id"],
                "fiber_reference_length_m": env.muscles[muscle_index].fiber_length,
                "source_sha256": entry["sha256"], "proximal_body": "humerus_r", "distal_body": distal_body,
                "proximal_cm": ue_proximal.tolist(), "normals": normals.tolist(),
                "distal_cm": MyoToUnreal.positions(distal).tolist(),
                "radial_cm": MyoToUnreal.positions(radial).tolist(),
                "longitudinal_u": u.tolist(), "distal_weight": weights.tolist(),
                "triangles": faces[:, [0, 2, 1]].tolist()})
        report = {"schema": "myo.unreal_live_surfaces.v1", "geometry_sha256": geometry.fingerprint,
            "physics_feedback": False, "muscles": muscles, "source": source,
            "deformation": "Measured Flesh response, fiber-length thickness and biceps axial-shortening proxies; not live tissue dynamics"}
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "surfaces.json", report)
        return report
    finally:
        env.close()


def demo_command(t):
    """Targets only. Neither this protocol nor its heuristic assigns q or torque."""
    t %= 24.
    if t < 2:
        return "Hold", 40., 1., 0.
    if t < 7:
        return "Raise", 110., 1., 0.
    if t < 12:
        return "Lower", 35., 1., 0.
    if t < 15:
        return "Hold", 70., 1., 0.
    if t < 20:
        return "Coactivation", 70., 1., .16
    if t < 22:
        return "Release", 70., 0., 0.
    return "Recover", 40., 1., 0.


def demo_action(env, coactivation):
    action = env.baseline_action().astype(float)
    if coactivation:
        # Add matched antagonistic excitation in torque-capacity coordinates.
        # Real delayed activation, compliance and any resulting motion stay in MuJoCo.
        capacity = np.array([m.params.max_isometric_force * m.capacity for m in env.muscles])
        torque = env.moment_arms * capacity
        flex, ext = torque > 0, torque < 0
        a, b = float(torque[flex].sum()), float(-torque[ext].sum())
        if min(a, b) > 0:
            common = coactivation * min(a, b)
            action[flex] += common / a
            action[ext] += common / b
    return np.clip(action, 0, 1).astype(np.float32)


def run_inspection_host(command_file, output):
    """Replay labeled fixed-pose initial states; this is not a live physics run."""
    fixtures = json.loads((SURFACE_DIR / "flexion-inspection.json").read_text(encoding="utf-8"))
    if fixtures["schema"] != "myo.unreal_flexion_inspection.v1":
        raise ValueError("Unsupported flexion fixture schema")
    process = None
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        command = json.loads(command_file.read_text(encoding="utf-8"))
        process = subprocess.Popen(command, cwd=ROOT)
        ready = output / "bridge-ready.json"
        while process.poll() is None and not ready.exists():
            time.sleep(.05)
        if process.poll() is not None:
            return process.returncode
        port = json.loads(ready.read_text(encoding="utf-8"))["port"]
        started, sequence = time.monotonic(), 0
        with (output / "model.jsonl").open("w", encoding="utf-8") as log:
            while process.poll() is None:
                index = int((time.monotonic() - started) / fixtures["case_seconds"]) % len(fixtures["cases"])
                case = fixtures["cases"][index]
                envelope = {k: v for k, v in case.items() if k != "metrics"}
                envelope["state"]["sequence"] = sequence
                payload = encode_packet(envelope)
                if len(payload) > 65507:
                    raise RuntimeError("Inspection frame exceeds the UDP payload limit")
                sock.sendto(payload, ("127.0.0.1", port))
                log.write(json.dumps(envelope, separators=(",", ":")) + "\n")
                log.flush()
                sequence += 1
                time.sleep(.05)
        return process.returncode
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait(timeout=10)
        sock.close()


def run_host(command_file, output, inspect_flexion=False):
    """The profiler starts this root inside its Job Object; UE inherits all limits."""
    if inspect_flexion:
        return run_inspection_host(command_file, output)
    command = json.loads(command_file.read_text(encoding="utf-8"))
    env, _, _ = load_controller("heuristic", DEMO_CONFIG)
    env.reset(seed=41, options={"q": math.radians(40), "target_angle": math.radians(40)})
    ready = output / "bridge-ready.json"
    report = {"ok": False, "controller": "baseline_heuristic_with_explicit_coactivation_phase",
              "physics_feedback": False, "frames": 0, "episodes": 1}
    process = None
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        process = subprocess.Popen(command, cwd=ROOT)
        while process.poll() is None and not ready.exists():
            time.sleep(.05)
        if process.poll() is not None:
            return process.returncode
        port = json.loads(ready.read_text(encoding="utf-8"))["port"]
        seq, episode = 0, 0
        start = time.perf_counter()
        next_tick, next_send = start, 0.
        with (output / "model.jsonl").open("w", encoding="utf-8") as log:
            while process.poll() is None:
                now = time.perf_counter()
                if now < next_tick:
                    time.sleep(min(.01, next_tick - now))
                    continue
                phase, target, trigger, coactivation = demo_command(env.time)
                env.set_command(math.radians(target), trigger)
                _, _, terminated, truncated, _ = env.step(demo_action(env, coactivation))
                if env.time + 1e-9 >= next_send:
                    state = make_packet(env, seq, episode, "unreal_heuristic_live")
                    envelope = {"schema": "myo.unreal_live.v1", "state": state, "phase": phase}
                    payload = encode_packet(envelope)
                    if len(payload) > 65507:
                        raise RuntimeError("Live frame exceeds the UDP payload limit")
                    sock.sendto(payload, ("127.0.0.1", port))
                    log.write(json.dumps(envelope, separators=(",", ":")) + "\n")
                    log.flush()
                    seq += 1
                    next_send += .05
                    report.update(ok=True, frames=seq, last_simulation_time_s=env.time,
                                  wall_lag_s=(now - start) - (episode * env.config.episode_seconds + env.time))
                    write_json(output / "model-summary.json", report)
                next_tick += env.control_dt
                if terminated or truncated:
                    # End-of-episode state is explicit, never a hidden within-episode reset.
                    episode += 1
                    env.reset(seed=41 + episode, options={"q": math.radians(40), "target_angle": math.radians(40)})
                    next_send = 0.
                    report["episodes"] = episode + 1
        return process.returncode
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait(timeout=10)
        sock.close()
        env.close()
        write_json(output / "model-summary.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--engine-command", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--inspect-flexion", action="store_true")
    args = parser.parse_args()
    if args.export:
        report = export_surfaces()
        print(f"Exported {len(report['muscles'])} registered BodyParts3D surfaces")
        return 0
    if not args.engine_command or not args.output:
        parser.error("Use --export or --engine-command and --output")
    return run_host(args.engine_command, args.output, args.inspect_flexion)


if __name__ == "__main__":
    raise SystemExit(main())
