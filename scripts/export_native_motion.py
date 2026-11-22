"""Record free MuJoCo motion and rigid bone targets for the native Flesh rig."""

import json
from pathlib import Path

import mujoco
import numpy as np

from myo.runtime import load_controller
from myo.telemetry import make_packet
from myo.unreal_geometry import MyoToUnreal, write_json
from myo.unreal_live import DEMO_CONFIG, ROOT, demo_action


def bone_target(packet, canonical):
    """Radius-local UE cm -> the muscle's rigid canonical UE frame."""
    poses = {p["name"]: p for p in packet["body_poses"]}
    def rotation(pose):
        values = np.empty(9)
        mujoco.mju_quat2Mat(values, np.asarray(pose["quaternion_wxyz"]))
        return values.reshape(3, 3)
    h, r = poses["humerus_r"], poses["radius_r"]
    rh, rr = rotation(h), rotation(r)
    reflection = MyoToUnreal.basis
    basis = np.asarray(canonical["basis_rows"])
    center = np.asarray(canonical["center_cm"])
    matrix = basis @ reflection @ rh.T @ rr @ reflection
    position = basis @ (MyoToUnreal.positions(rh.T @ (
        np.asarray(r["position_m"]) - np.asarray(h["position_m"]))) - center)
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, matrix.ravel())
    return {"position_cm": position.tolist(), "quaternion_xyzw": quaternion[[1, 2, 3, 0]].tolist()}


def render_bones(env, canonical):
    """Reuse compiled MyoArm mesh offsets; transform only at the renderer boundary."""
    h = env.model.body("humerus_r").id
    rh = env.data.xmat[h].reshape(3, 3)
    b, c = np.asarray(canonical["basis_rows"]), np.asarray(canonical["center_cm"])
    result = []
    names = {"humerus_r", "radius_r", "ulna_r", "scapula_r", "clavicle_r"}
    for i in range(env.model.ngeom):
        if env.model.geom(i).name not in names or env.model.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        matrix = b @ MyoToUnreal.basis @ rh.T @ env.data.geom_xmat[i].reshape(3, 3) @ MyoToUnreal.basis
        position = b @ (MyoToUnreal.positions(rh.T @ (env.data.geom_xpos[i] - env.data.xpos[h])) - c)
        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion, matrix.ravel())
        result.append({"name": env.model.geom(i).name, "mesh_id": int(env.model.geom_dataid[i]),
            "position_cm": position.tolist(), "quaternion_xyzw": quaternion[[1, 2, 3, 0]].tolist()})
    return result


def export(output=None):
    output = output or ROOT / "data/unreal/native_biceps"
    source = json.loads((ROOT / "data/unreal/native_biceps/input.json").read_text(encoding="utf-8"))
    env, _, _ = load_controller("heuristic", DEMO_CONFIG)
    try:
        env.reset(seed=41, options={"q": float(np.deg2rad(90)), "target_angle": float(np.deg2rad(90))})
        if env.geometry.fingerprint != source["geometry_sha256"]:
            raise ValueError("Native surface and motion use different MyoArm geometry")
        frames = [make_packet(env, 0, 0, "native_flesh_free_motion")]
        bones = [render_bones(env, source["canonical_to_humerus"])]
        for _ in range(round(16 / env.control_dt)):
            t = env.time
            target = 90. if t < 3 or t >= 12 else 130.
            env.set_command(float(np.deg2rad(target)), 1.)
            _, _, terminated, truncated, _ = env.step(demo_action(env, .16 if 8 <= t < 12 else 0.))
            frames.append(make_packet(env, len(frames), 0, "native_flesh_free_motion"))
            bones.append(render_bones(env, source["canonical_to_humerus"]))
            if terminated or truncated:
                raise RuntimeError("Native motion recording ended before the full sequence")
        targets = [bone_target(f, source["canonical_to_humerus"]) for f in frames]
        payload = {"schema": "myo.native_flesh_motion.v1", "physics_feedback": False,
            "scope": "Recorded free MuJoCo joint with delayed heuristic control; rigid attachment targets only",
            "frames": frames, "radius_in_canonical": targets,
            "render_bones_in_canonical": bones,
            "canonical_to_humerus": source["canonical_to_humerus"],
            "geometry_sha256": source["geometry_sha256"], "source_sha256": source["source_sha256"]}
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "motion.json", payload)
        angles = np.rad2deg([f["joints"][0]["angle_rad"] for f in frames])
        return {"frames": len(frames), "min_angle_deg": float(angles.min()), "max_angle_deg": float(angles.max()),
                "final_angle_deg": float(angles[-1]), "output": str(output / "motion.json")}
    finally:
        env.close()


if __name__ == "__main__":
    print(json.dumps(export(), indent=2))
