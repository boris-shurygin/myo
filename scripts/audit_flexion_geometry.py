"""Offline shape sweep; records volume drift and does not certify mesh contacts."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from inspect_unreal_flexion import fixed_pose, shape_metrics
from myo.runtime import load_controller
from myo.unreal_live import DEMO_CONFIG, SURFACE_DIR
from myo.unreal_surface import prepare, deform, response_scales


def audit(output):
    surfaces = json.loads((SURFACE_DIR / "surfaces.json").read_text(encoding="utf-8"))
    atlas = json.loads((SURFACE_DIR / "flesh-response.json").read_text(encoding="utf-8"))
    prepared = [(entry, prepare(entry)) for entry in surfaces["muscles"]]
    supported_derivative = min(float(np.min(1 + (1 - ratio) * arrays["axial_profile_derivative"]))
        for entry, arrays in prepared if entry["name"].startswith("BIC") for ratio in (.45, 1.5))
    assert supported_derivative > 0, "Axial map reverses within the supported display range"
    env, _, _ = load_controller("heuristic", DEMO_CONFIG)
    started = time.perf_counter()
    rows, previous = [], {}
    endpoint_error = max_step = 0.
    minimum_area_ratio = minimum_derivative = float("inf")
    minimum_area_case = None
    try:
        for angle in range(90, 146):
            for activation in (0., .5, 1.):
                state = fixed_pose(env, angle, activation)
                poses = {p["name"]: p for p in state["body_poses"]}
                measured = {m["name"]: m for m in state["muscles"]}
                before = env.data.qpos.copy(), env.data.qvel.copy(), env.time
                metrics = {}
                for entry, arrays in prepared:
                    muscle = measured[entry["name"]]
                    ratio = muscle["fiber_length_m"] / entry["fiber_reference_length_m"]
                    p, d = poses[entry["proximal_body"]], poses[entry["distal_body"]]
                    vertices, normals, _ = deform(arrays, p, d, response_scales(atlas, muscle["activation"]), ratio)
                    neutral, _, _ = deform(arrays, p, d, [1.] * 6)
                    assert np.isfinite(vertices).all() and np.isfinite(normals).all()
                    ends = (arrays["longitudinal_u"] < 1e-8) | (arrays["longitudinal_u"] > 1 - 1e-8)
                    endpoint_error = max(endpoint_error, float(np.max(np.abs(vertices[ends] - neutral[ends]))))
                    triangles = arrays["triangles"]
                    used = np.unique(triangles)
                    np.testing.assert_allclose(np.linalg.norm(normals[used], axis=1), 1., atol=1e-7)
                    a, b, c = (vertices[triangles[:, i]] for i in range(3))
                    na, nb, nc = (neutral[triangles[:, i]] for i in range(3))
                    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
                    reference = np.linalg.norm(np.cross(nb - na, nc - na), axis=1) / 2
                    assert np.all(area > 1e-12), "Collapsed triangle in the sampled surface"
                    ratios = area / reference
                    triangle = int(np.argmin(ratios))
                    if ratios[triangle] < minimum_area_ratio:
                        minimum_area_ratio = float(ratios[triangle])
                        minimum_area_case = {"angle_deg": angle, "activation": activation,
                            "muscle": entry["name"], "triangle": triangle,
                            "area_cm2": float(area[triangle]),
                            "reference_area_cm2": float(reference[triangle])}
                    key = (entry["name"], activation)
                    if key in previous:
                        max_step = max(max_step, float(np.max(np.linalg.norm(vertices - previous[key], axis=1))))
                    previous[key] = vertices
                    if entry["name"].startswith("BIC"):
                        bounded = float(np.clip(ratio, .45, 1.5))
                        # Positive derivative rules out reversal only in the local
                        # axial map, not intersections after pose blending.
                        minimum_derivative = min(minimum_derivative,
                            float(np.min(1 + (1 - bounded) * arrays["axial_profile_derivative"])))
                        metrics[entry["name"]] = shape_metrics(entry, vertices, p)
                np.testing.assert_array_equal(env.data.qpos, before[0])
                np.testing.assert_array_equal(env.data.qvel, before[1])
                assert env.time == before[2]
                rows.append({"angle_deg": angle, "activation": activation, "muscles": metrics})
        assert endpoint_error < 1e-8 and minimum_derivative > 0
        volume_changes = []
        for angle in range(90, 146):
            quiet, active = [r for r in rows if r["angle_deg"] == angle and r["activation"] in (0., 1.)]
            for name in quiet["muscles"]:
                q, a = quiet["muscles"][name], active["muscles"][name]
                assert a["belly_radius_rms_cm"] > q["belly_radius_rms_cm"]
                assert a["belly_landmark_span_cm"] < q["belly_landmark_span_cm"]
                volume_changes.append({"angle_deg": angle, "name": name,
                    "relative_change": a["signed_mesh_volume_abs_cm3"] / q["signed_mesh_volume_abs_cm3"] - 1})
        result = {"ok": True, "cases": len(rows), "surfaces_per_case": len(prepared),
            "wall_seconds": time.perf_counter() - started,
            "endpoint_error_max_cm": endpoint_error, "axial_mapping_derivative_min": minimum_derivative,
            "supported_ratio_derivative_min_at_mesh_vertices": supported_derivative,
            "triangle_area_ratio_min": minimum_area_ratio, "max_vertex_step_per_degree_cm": max_step,
            "minimum_area_case": minimum_area_case,
            "volume_change_max": max(volume_changes, key=lambda v: v["relative_change"]),
            "volume_changes": volume_changes, "samples": rows, "physics_feedback": False,
            "scope": "Static equilibrium sweep, no collapsed sampled triangles; self-intersections and tissue contacts not certified"}
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
        return {k: v for k, v in result.items() if k not in ("samples", "volume_changes")}
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".cache/unreal/flexion-cpu/audit.json"))
    print(json.dumps(audit(parser.parse_args().output), indent=2))
