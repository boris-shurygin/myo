"""Protect anatomical source shape and the attachment coordinate boundary; no UE mocks."""

import importlib.util
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from myo.runtime import load_controller
from myo.telemetry import make_packet
from myo.unreal_live import DEMO_CONFIG


def script(name):
    spec = importlib.util.spec_from_file_location(name, Path("scripts") / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_native_input_preserves_source_and_rigid_attachment_frames(tmp_path):
    path = Path("data/unreal/live_arm/surfaces.json")
    if not path.exists():
        pytest.skip("Prepare licensed local BodyParts3D sources first")
    script("export_native_biceps").export(tmp_path)
    source = json.loads(path.read_text(encoding="utf-8"))["muscles"][1]
    assert source["name"] == "BICshort"
    native = json.loads((tmp_path / "input.json").read_text())
    vertices = np.asarray(native["vertices_cm"])
    basis = np.asarray(native["canonical_to_humerus"]["basis_rows"])
    center = np.asarray(native["canonical_to_humerus"]["center_cm"])
    np.testing.assert_allclose(vertices @ basis + center,
        np.asarray(source["proximal_cm"])[native["retained_source_vertex_indices"]], atol=1e-10)
    assert np.linalg.det(basis) == pytest.approx(1.)
    trace = json.loads((tmp_path / "trace.json").read_text())
    muscles = [next(m for m in f["muscles"] if m["name"] == "BICshort") for f in trace["frames"]]
    onset = next(m for m in muscles if m["excitation_command"] == .8)
    assert onset["excitation_delayed"] == 0
    assert onset["activation"] < .01
    assert max(m["activation"] for m in muscles) > .79
    assert all(m["tendon_length_m"] > 0 for m in muscles)
    env, _, _ = load_controller("heuristic", DEMO_CONFIG)
    try:
        motion_export = script("export_native_motion")
        boundary = motion_export.bone_target
        for angle in (90, 130):
            env.reset(seed=41, options={"q": float(np.deg2rad(angle))})
            packet = make_packet(env, 0, 0, "native_boundary_check")
            before = env.data.qpos.copy(), env.data.qvel.copy(), env.time
            target = boundary(packet, native["canonical_to_humerus"])
            quat = np.asarray(target["quaternion_xyzw"])[[3, 0, 1, 2]]
            matrix = np.empty(9)
            mujoco.mju_quat2Mat(matrix, quat)
            local_si = np.array([.01, -.03, .02])
            canonical = matrix.reshape(3, 3) @ (local_si * [100, -100, 100]) + target["position_cm"]
            humerus_si = (canonical @ basis + center) / [100, -100, 100]
            h, r = env.model.body("humerus_r").id, env.model.body("radius_r").id
            recovered = env.data.xmat[h].reshape(3, 3) @ humerus_si + env.data.xpos[h]
            expected = env.data.xmat[r].reshape(3, 3) @ local_si + env.data.xpos[r]
            np.testing.assert_allclose(recovered, expected, atol=1e-10)
            for rendered in motion_export.render_bones(env, native["canonical_to_humerus"]):
                geom = env.model.geom(rendered["name"]).id
                local = (np.asarray(rendered["position_cm"]) @ basis + center) / [100, -100, 100]
                np.testing.assert_allclose(env.data.xmat[h].reshape(3, 3) @ local + env.data.xpos[h],
                    env.data.geom_xpos[geom], atol=1e-10)
            np.testing.assert_array_equal(env.data.qpos, before[0])
            np.testing.assert_array_equal(env.data.qvel, before[1])
            assert env.time == before[2]
    finally:
        env.close()
