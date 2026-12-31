"""Export explicitly clamped, static-equilibrium visual inspection cases."""

import argparse
import json
from pathlib import Path

import numpy as np

from myo.runtime import load_controller
from myo.telemetry import make_packet
from myo.unreal_live import DEMO_CONFIG, SURFACE_DIR
from myo.unreal_surface import prepare, deform, response_scales, rotation_ue


def shape_metrics(entry, vertices, proximal):
    arrays = prepare(entry)
    axis = arrays["axial_vector"]
    axis = axis / np.linalg.norm(axis)
    position = np.asarray(proximal["position_m"]) * (100, -100, 100)
    local = (vertices - position) @ rotation_ue(proximal["quaternion_wxyz"])
    projection = local @ axis
    u = arrays["longitudinal_u"]
    # The same material landmarks, not a new bounding box after each deformation.
    low, high = (np.abs(u - value) < .04 for value in (.3, .7))
    belly_span = float(projection[high].mean() - projection[low].mean())
    centerline = arrays["proximal_cm"].mean(0)
    radial = local - centerline - ((local - centerline) @ axis)[:, None] * axis
    middle = (u > .35) & (u < .65)
    radius = float(np.sqrt(np.mean(np.sum(radial[middle] ** 2, axis=1))))
    triangles = arrays["triangles"]
    a, b, c = (vertices[triangles[:, i]] for i in range(3))
    volume = float(abs(np.sum(a * np.cross(b, c))) / 6)
    return {"belly_landmark_span_cm": belly_span, "belly_radius_rms_cm": radius,
            "signed_mesh_volume_abs_cm3": volume}


def fixed_pose(env, angle, activation, sequence=0):
    """Initialize an externally clamped state; never a free-motion controller test."""
    env.reset(seed=41, options={"q": float(np.deg2rad(angle)), "target_angle": float(np.deg2rad(angle))})
    env._muscle_outputs = [m.reset(float(length), activation=activation if i < 3 else 0.)
        for i, (m, length) in enumerate(zip(env.muscles, env.muscle_lengths()))]
    env._previous_excitation[:] = [activation] * 3 + [0.] * 3
    return make_packet(env, sequence, sequence, "fixed_pose_flexion_inspection")


def export(output):
    surfaces = json.loads((SURFACE_DIR / "surfaces.json").read_text(encoding="utf-8"))
    atlas = json.loads((SURFACE_DIR / "flesh-response.json").read_text(encoding="utf-8"))
    env, _, _ = load_controller("heuristic", DEMO_CONFIG)
    cases = []
    try:
        for angle, activation, shorten in [(q, a, True) for q in (90, 110, 130) for a in (0., .5, 1.)] + [(130, 1., False)]:
            # An externally held pose and initialized equilibrium, not env.step(),
            # a free movement, or evidence of immediate activation after a command.
            state = fixed_pose(env, angle, activation, len(cases))
            before = env.data.qpos.copy(), env.data.qvel.copy(), env.time
            poses = {p["name"]: p for p in state["body_poses"]}
            measured = {m["name"]: m for m in state["muscles"]}
            metrics = {}
            for entry in surfaces["muscles"]:
                m = measured[entry["name"]]
                ratio = m["fiber_length_m"] / entry["fiber_reference_length_m"]
                proximal, distal = poses[entry["proximal_body"]], poses[entry["distal_body"]]
                vertices, normals, offset = deform(prepare(entry), proximal, distal,
                    response_scales(atlas, m["activation"]), ratio, shorten_belly=shorten)
                if not np.isfinite(vertices).all() or not np.isfinite(normals).all():
                    raise AssertionError("Non-finite surface in flexion inspection")
                metrics[entry["name"]] = shape_metrics(entry, vertices, proximal) | {
                    "activation": m["activation"], "fiber_length_ratio": ratio,
                    "tendon_force_N": m["tendon_force_N"], "offset_max_cm": offset}
            np.testing.assert_array_equal(env.data.qpos, before[0])
            np.testing.assert_array_equal(env.data.qvel, before[1])
            assert env.time == before[2]
            name = f"q{angle}_a{round(activation * 100):03}" + ("" if shorten else "_radial_only")
            cases.append({"schema": "myo.unreal_live.v1", "phase": name, "state": state,
                "inspection": {"fixed_pose": True, "shorten_belly": shorten,
                    "angle_deg": angle, "flexor_activation": activation,
                    "initialization": "static_muscle_equilibrium_with_external_joint_clamp"}, "metrics": metrics})
        report = {"schema": "myo.unreal_flexion_inspection.v1", "physics_feedback": False,
            "scope": "Fixed-pose initialized muscle equilibria; not a live movement or controller test",
            "display_fiber_ratio_range": [.45, 1.5], "case_seconds": 4., "cases": cases}
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, separators=(",", ":")), encoding="utf-8")
        return report
    finally:
        env.close()


def validate(directory):
    live = json.loads((directory / "live.json").read_text(encoding="utf-8"))
    fixtures = json.loads((SURFACE_DIR / "flexion-inspection.json").read_text(encoding="utf-8"))
    captures = live.get("captures", {})
    expected = {c["phase"]: c for c in fixtures["cases"]}
    if not live.get("ok") or set(captures) != set(expected):
        raise AssertionError(f"Incomplete inspection: missing {set(expected) - set(captures)}")
    model = {row["state"]["sequence"]: row for row in map(json.loads,
        (directory / "model.jsonl").read_text(encoding="utf-8").splitlines())}
    for phase, capture in captures.items():
        frame = Path(capture["path"])
        assert frame.is_file() and frame.stat().st_size > 1000, f"Missing image: {phase}"
        packet = model[capture["sequence"]]
        assert packet["phase"] == phase and packet["inspection"]["fixed_pose"]
        case = expected[phase]
        assert packet["state"]["joints"] == case["state"]["joints"]
        assert packet["state"]["muscles"] == case["state"]["muscles"]
    for angle in (90, 110, 130):
        quiet, active = (expected[f"q{angle}_a{a:03}"]["metrics"]["BIClong"] for a in (0, 100))
        assert active["belly_radius_rms_cm"] > quiet["belly_radius_rms_cm"]
        assert active["belly_landmark_span_cm"] < quiet["belly_landmark_span_cm"]
    result = {"ok": True, "captures": len(captures), "fixed_pose_only": True,
        "physics_feedback": False, "live_update_hz": live["update_hz"],
        "scope": "Matched fixed-pose inputs and shape metrics; rendered anatomy still requires visual review"}
    (directory / "validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=SURFACE_DIR / "flexion-inspection.json")
    parser.add_argument("--validate", type=Path, help="Audit a captured fixed-pose viewer run")
    args = parser.parse_args()
    if args.validate:
        print(json.dumps(validate(args.validate), indent=2))
    else:
        result = export(args.output)
        print(json.dumps({"output": str(args.output), "cases": len(result["cases"]), "scope": result["scope"]}))
