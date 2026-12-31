"""The live presentation boundary must preserve the reviewed pose fixtures."""

import json
from pathlib import Path

import numpy as np
import pytest

from myo.runtime import load_controller
from myo.telemetry import make_packet
from myo.unreal_live import DEMO_CONFIG, export_surfaces, demo_action
from myo.unreal_surface import prepare, deform, response_scales


def test_equilibrium_response_does_not_mix_antagonist_channels():
    atlas = {"grid": [
        {"activation": 0., "scales": [1.] * 6},
        {"activation": 1., "scales": [1., 1.05, 1.06, 1.06, 1.05, 1.]},
    ]}
    before = json.loads(json.dumps(atlas))
    active = response_scales(atlas, .8)
    quiet = response_scales(atlas, 0.)
    assert active[2] > 1.04
    assert quiet == [1.] * 6
    assert active[0] == active[-1] == 1.
    assert atlas == before


def test_live_surface_transfer_preserves_pose_units_and_has_no_physics_feedback(tmp_path):
    if not Path("data/unreal/muscles/muscles.json").exists():
        pytest.skip("Prepare licensed local muscle fixtures first")
    exported = export_surfaces(tmp_path)
    env, _, _ = load_controller("heuristic", DEMO_CONFIG)
    try:
        for angle in (45, 90):
            env.reset(seed=41, options={"q": float(np.deg2rad(angle))})
            before = env.data.qpos.copy(), env.data.qvel.copy(), env.time
            poses = {p["name"]: p for p in make_packet(env, 0, 0, "boundary_test")["body_poses"]}
            for entry in exported["muscles"]:
                arrays = prepare(entry)
                proximal, distal = poses[entry["proximal_body"]], poses[entry["distal_body"]]
                vertices, normals, offset = deform(arrays, proximal, distal, [1] * 6)
                fixture = json.loads(Path(f"data/unreal/muscles/{entry['name']}_{angle}.json").read_text())
                np.testing.assert_allclose(vertices, fixture["vertices_cm"], atol=1e-7)
                assert offset == 0
                changed, _, offset = deform(arrays, proximal, distal, [1, 1.05, 1.1, 1.1, 1.05, 1])
                assert offset > .01 and np.max(np.abs(changed - vertices)) > .01
                assert np.isfinite(normals).all()
                shortened, _, lf_offset = deform(arrays, proximal, distal, [1] * 6, fiber_ratio=.8)
                assert lf_offset > .01 and np.max(np.abs(shortened - vertices)) > .01
                np.testing.assert_array_equal(arrays["proximal_cm"], entry["proximal_cm"])
            np.testing.assert_array_equal(env.data.qpos, before[0])
            np.testing.assert_array_equal(env.data.qvel, before[1])
            assert env.time == before[2]
    finally:
        env.close()


def test_demo_coactivation_uses_the_normal_delayed_muscle_path():
    if not Path("data/myoarm/manifest.json").exists():
        pytest.skip("Prepare the local MyoArm source first")
    env, _, _ = load_controller("heuristic", DEMO_CONFIG)
    try:
        env.reset(seed=41, options={"q": 1.2, "target_angle": 1.2})
        before = env.data.qpos.copy(), env.data.qvel.copy(), env.time
        action = demo_action(env, .16)
        assert np.min(action[3:]) >= .15
        np.testing.assert_array_equal(env.data.qpos, before[0])
        np.testing.assert_array_equal(env.data.qvel, before[1])
        assert env.time == before[2]
        env.step(action)
        state = env.telemetry()
        assert np.max(state["delayed_excitation"]) < .04
        assert np.max(state["activation"]) < .04
        for _ in range(9):
            env.step(demo_action(env, .16))
        assert np.min(env.telemetry()["activation"][3:]) > .1
    finally:
        env.close()


def test_high_flexion_shortens_biceps_belly_without_moving_endpoints(tmp_path):
    if not Path("data/unreal/muscles/muscles.json").exists():
        pytest.skip("Prepare licensed local muscle fixtures first")
    exported = export_surfaces(tmp_path)
    env, _, _ = load_controller("heuristic", DEMO_CONFIG)
    try:
        env.reset(seed=41, options={"q": float(np.deg2rad(130))})
        poses = {p["name"]: p for p in make_packet(env, 0, 0, "fixed_pose_test")["body_poses"]}
        for entry, muscle, length in zip(exported["muscles"], env.muscles, env.muscle_lengths()):
            if not entry["name"].startswith("BIC"):
                continue
            muscle.reset(float(length), activation=1.)
            ratio = muscle.fiber_length / entry["fiber_reference_length_m"]
            arrays = prepare(entry)
            proximal, distal = poses[entry["proximal_body"]], poses[entry["distal_body"]]
            current, normals, _ = deform(arrays, proximal, distal, [1.] * 6, ratio)
            radial, _, _ = deform(arrays, proximal, distal, [1.] * 6, ratio, shorten_belly=False)
            # Same material landmarks along the belly, not its attached endpoints.
            low, high = (np.abs(arrays["longitudinal_u"] - u) < .04 for u in (.3, .7))
            current_span = np.linalg.norm(current[high].mean(0) - current[low].mean(0))
            radial_span = np.linalg.norm(radial[high].mean(0) - radial[low].mean(0))
            assert current_span < .85 * radial_span
            ends = (arrays["longitudinal_u"] < 1e-8) | (arrays["longitudinal_u"] > 1 - 1e-8)
            np.testing.assert_allclose(current[ends], radial[ends], atol=1e-8)
            # Axial shortening must not fold the distal attachment transition.
            attached = arrays["distal_weight"] > 1e-8
            np.testing.assert_allclose(current[attached], radial[attached], atol=1e-8)
            used = np.unique(arrays["triangles"])
            np.testing.assert_allclose(np.linalg.norm(normals[used], axis=1), 1., atol=1e-8)
            if entry["name"] == "BIClong":
                assert ratio < .65
                saturated, _, _ = deform(arrays, proximal, distal, [1.] * 6, .65)
                assert np.max(np.abs(current - saturated)) > .01
    finally:
        env.close()
