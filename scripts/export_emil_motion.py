"""MuJoCo exercise packets and an explicit renderer-only retarget to Emil."""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from myo.runtime import load_controller
from myo.telemetry import make_packet
from myo.unreal_live import DEMO_CONFIG, ROOT, demo_action

OUTPUT = ROOT / "data/epic/emil"


def quat_matrix(xyzw):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(xyzw)[[3, 0, 1, 2]])
    return matrix.reshape(3, 3)


def matrix_quat(matrix):
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.asarray(matrix).ravel())
    return q[[1, 2, 3, 0]].tolist()


def retarget(bones, angles):
    """Keep Emil's proportions/rest pose; drive its left ulna with MuJoCo flexion."""
    by_name = {b["name"]: b for b in bones}
    global_matrices = {b["name"]: quat_matrix(b["rotation"]) for b in bones}
    positions = {b["name"]: np.asarray(b["position_cm"]) for b in bones}
    upper = positions["ulna_l"] - positions["humerus_l"]
    lower = positions["hand_l"] - positions["ulna_l"]
    upper, lower = upper / np.linalg.norm(upper), lower / np.linalg.norm(lower)
    rest_angle = float(np.arccos(np.clip(upper @ lower, -1, 1)))
    axis = np.cross(upper, lower)
    axis /= np.linalg.norm(axis)
    tracks = {}
    for bone in bones:
        name, parent = bone["name"], bone["parent"]
        parent_matrix = global_matrices.get(parent, np.eye(3))
        parent_position = positions.get(parent, np.zeros(3))
        local_position = parent_matrix.T @ (positions[name] - parent_position)
        local_rotation = parent_matrix.T @ global_matrices[name]
        rotations = []
        for angle in angles:
            if name == "ulna_l":
                delta = angle - rest_angle
                q = np.r_[np.cos(delta / 2), axis * np.sin(delta / 2)]
                matrix = np.empty(9)
                mujoco.mju_quat2Mat(matrix, q)
                r = parent_matrix.T @ matrix.reshape(3, 3) @ global_matrices[name]
            else:
                r = local_rotation
            rotations.append(matrix_quat(r))
        tracks[name] = {"position_cm": local_position.tolist(), "rotations_xyzw": rotations}
    return tracks, {"rest_elbow_angle_rad": rest_angle, "world_flexion_axis": axis.tolist(),
                    "source": "MyoArm right elbow flexion -> Emil left ulna; visual bone lengths remain Emil's"}


def export():
    frames, phases = [], []
    env, _, _ = load_controller("heuristic", DEMO_CONFIG)
    try:
        env.reset(seed=41, options={"q": float(np.deg2rad(90)), "target_angle": float(np.deg2rad(90))})
        lengths = env.muscle_lengths()
        frames.append(make_packet(env, 0, 0, "emil_isometric_fixture"))
        phases.append("isometric")
        # An explicit clamped isometric fixture: only the normal delayed muscle
        # states advance. This does not claim to balance a freely moving joint.
        for i in range(round(6 / env.config.physics_dt)):
            t = i * env.config.physics_dt
            excitation = np.asarray([.85 if 1.5 <= t < 4 else 0.] * 3 + [0.] * 3)
            env._previous_excitation[:] = excitation
            env._muscle_outputs = [m.step(float(a), float(length), 0.)
                                   for m, a, length in zip(env.muscles, excitation, lengths)]
            env.data.time = (i + 1) * env.config.physics_dt
            if (i + 1) % env.config.frame_skip == 0:
                frames.append(make_packet(env, len(frames), 0, "emil_isometric_fixture"))
                phases.append("isometric")
        env.reset(seed=41, options={"q": float(np.deg2rad(90)), "target_angle": float(np.deg2rad(90))})
        for _ in range(round(12 / env.control_dt)):
            t = env.time
            target = 55. if t < 3 else 132. if t < 8 else 90.
            env.set_command(float(np.deg2rad(target)), 1.)
            _, _, terminated, truncated, _ = env.step(demo_action(env, 0.))
            frames.append(make_packet(env, len(frames), 1, "emil_free_curl_heuristic"))
            phases.append("curl")
            if terminated or truncated:
                raise RuntimeError("MuJoCo exercise ended early")
    finally:
        env.close()
    bones = json.loads((OUTPUT / "geometry.json").read_text())["bones"]
    tracks, mapping = retarget(bones, [f["joints"][0]["angle_rad"] for f in frames])
    angle_tracks, _ = retarget(bones, np.deg2rad(np.arange(161)))
    (OUTPUT / "angle-poses.json").write_text(json.dumps({"tracks": angle_tracks, "dt_s": .02,
        "curves": list(("EmilBiceps", "EmilBrachialis", "EmilTricepsLong", "EmilTricepsLateral", "EmilTricepsMedial")),
        "scope": "Rigid bone pose parameterization only; no baked tissue geometry"}, separators=(",", ":")), encoding="utf-8")
    positions = {b["name"]: np.asarray(b["position_cm"]) for b in bones}
    up = positions["humerus_l"] - positions["ulna_l"]
    up /= np.linalg.norm(up)
    right = positions["hand_l"] - positions["ulna_l"]
    right -= up * (up @ right)
    right /= np.linalg.norm(right)
    front = np.cross(up, right)
    presentation = np.stack((right, front, up))
    translation = np.asarray([0., 0., 22.]) - presentation @ positions["humerus_l"]
    curves = {"EmilBiceps": [], "EmilBrachialis": [], "EmilTricepsLong": [],
              "EmilTricepsLateral": [], "EmilTricepsMedial": []}
    for frame in frames:
        a = {m["name"]: m["activation"] for m in frame["muscles"]}
        for curve, value in (("EmilBiceps", (a["BIClong"] + a["BICshort"]) / 2),
                             ("EmilBrachialis", a["BRA"]), ("EmilTricepsLong", a["TRIlong"]),
                             ("EmilTricepsLateral", a["TRIlat"]), ("EmilTricepsMedial", a["TRImed"])):
            curves[curve].append(value)
    report = {"schema": "myo.emil_motion.v1", "physics_feedback": False,
              "frames": frames, "phases": phases, "tracks": tracks, "curves": curves,
              "retarget": mapping, "dt_s": frames[0]["control_dt_s"],
              "presentation": {"rotation_xyzw": matrix_quat(presentation), "translation_cm": translation.tolist(),
                               "description": "Rigid renderer frame: humerus vertical, elbow flexion in the XZ plane"},
              "other_muscles": "Passive Flesh tissue; no invented extra MuJoCo actuators"}
    path = OUTPUT / "motion.json"
    path.write_text(json.dumps(report, separators=(",", ":")), encoding="utf-8")
    angles = np.rad2deg([f["joints"][0]["angle_rad"] for f in frames])
    return {"frames": len(frames), "angle_range_deg": [float(angles.min()), float(angles.max())],
            "max_biceps_activation": max(curves["EmilBiceps"]),
            "motion_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


if __name__ == "__main__":
    print(json.dumps(export(), indent=2))
