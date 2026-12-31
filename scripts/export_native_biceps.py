"""Prepare licensed anatomical input and a delayed activation trace for native Flesh."""

import hashlib
import json
from pathlib import Path

import numpy as np

from myo.runtime import load_controller
from myo.telemetry import make_packet
from myo.unreal_live import DEMO_CONFIG, ROOT

OUTPUT = ROOT / "data/unreal/native_biceps"


def export(output=OUTPUT):
    source = json.loads((ROOT / "data/unreal/live_arm/surfaces.json").read_text(encoding="utf-8"))
    entry = next(e for e in source["muscles"] if e["name"] == "BICshort")
    original = ROOT / "data/bodyparts3d/source" / (entry["element_id"] + ".obj")
    if hashlib.sha256(original.read_bytes()).hexdigest() != entry["source_sha256"]:
        raise ValueError("Changed BodyParts3D anatomical source")
    vertices = np.asarray(entry["proximal_cm"])
    triangles = np.asarray(entry["triangles"], dtype=np.intp)
    parent = np.arange(len(vertices))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for face in triangles:
        for i in face[1:]:
            parent[find(int(i))] = find(int(face[0]))
    roots = np.array([find(i) for i in range(len(vertices))])
    labels, counts = np.unique(roots, return_counts=True)
    keep = roots == labels[np.argmax(counts)]
    remap = np.cumsum(keep) - 1
    selected_faces = np.all(keep[triangles], axis=1)
    faces = remap[triangles[selected_faces]]
    v = vertices[keep]
    center = v.mean(0)
    _, _, axes = np.linalg.svd(v - center, full_matrices=False)
    z = axes[0]
    # Match the existing source's proximal-to-distal coordinate orientation.
    direction = (np.asarray(entry["longitudinal_u"])[keep] - .5) @ (v - center)
    if z @ direction < 0:
        z = -z
    x = axes[1]
    y = np.cross(z, x)
    basis = np.stack((x, y, z))
    canonical = (v - center) @ basis.T
    lo, hi = canonical[:, 2].min(), canonical[:, 2].max()
    caps = {"insertion_max_z": float(lo + .12 * (hi - lo)),
            "origin_min_z": float(hi - .12 * (hi - lo))}
    payload = {"schema": "myo.native_biceps_input.v1", "name": "BICshort",
        "vertices_cm": canonical.tolist(), "triangles": faces.tolist(), "caps": caps,
        "source_sha256": entry["source_sha256"], "source": source["source"],
        "geometry_sha256": source["geometry_sha256"],
        "canonical_to_humerus": {"basis_rows": basis.tolist(), "center_cm": center.tolist()},
        "retained_source_vertex_indices": np.flatnonzero(keep).tolist(),
        "discarded_vertices": int((~keep).sum()), "discarded_faces": int((~selected_faces).sum()),
        "scope": "Largest connected BodyParts3D short-head surface, rigid PCA frame; preliminary end-cap attachments, no analytic deformation"}
    env, _, _ = load_controller("heuristic", DEMO_CONFIG)
    try:
        if env.geometry.fingerprint != source["geometry_sha256"]:
            raise ValueError("Native surface registration does not match the current MyoArm model")
        output.mkdir(parents=True, exist_ok=True)
        (output / "input.json").write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        env.reset(seed=41, options={"q": float(np.deg2rad(90)), "target_angle": float(np.deg2rad(90))})
        lengths = env.muscle_lengths()
        frames = []
        # Explicitly externally clamped joint. Advance the normal delayed muscles,
        # not the free-joint equation; no force is returned by the visual tissue.
        for i in range(round(9 / env.config.physics_dt)):
            t = i * env.config.physics_dt
            u = .8 if 2 <= t < 5 else 0.
            excitation = np.array([u] * 3 + [0.] * 3)
            env._previous_excitation[:] = excitation
            env._muscle_outputs = [m.step(float(a), float(length), 0.) for m, a, length in zip(env.muscles, excitation, lengths)]
            env.data.time = (i + 1) * env.config.physics_dt
            if (i + 1) % env.config.frame_skip == 0:
                packet = make_packet(env, len(frames), 0, "native_flesh_clamped_activation")
                frames.append(packet)
        trace = {"schema": "myo.native_flesh_trace.v1", "scope": "Clamped 90-degree joint, real motor delay/activation/series elasticity; no free-motion claim",
            "frames": frames, "physics_feedback": False}
        (output / "trace.json").write_text(json.dumps(trace, separators=(",", ":")), encoding="utf-8")
    finally:
        env.close()
    return {"vertices": len(v), "faces": len(faces), "discarded_vertices": payload["discarded_vertices"],
        "caps": caps, "frames": len(frames), "input_sha256": hashlib.sha256((output / "input.json").read_bytes()).hexdigest()}


if __name__ == "__main__":
    print(json.dumps(export(), indent=2))
