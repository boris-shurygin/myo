"""Geometry regressions against the locally prepared, licensed MyoArm assets."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from myo.geometry import MyoArmGeometry


@pytest.fixture(scope="module")
def geometry():
    if not Path("data/myoarm/manifest.json").exists():
        pytest.skip("Run python3 scripts/prepare_myoarm.py to check real MyoArm assets")
    return MyoArmGeometry()


@pytest.mark.parametrize("degrees", [15, 45, 75, 105, 129])
def test_spatial_paths_obey_virtual_work_and_share_render_attachments(geometry, degrees):
    model = geometry.model
    data = mujoco.MjData(model)
    angle = np.deg2rad(degrees)
    data.qpos[0] = angle
    mujoco.mj_forward(model, data)
    epsilon = 1e-6
    finite_difference = (geometry.lengths_at(angle + epsilon)
                         - geometry.lengths_at(angle - epsilon)) / (2 * epsilon)
    np.testing.assert_allclose(geometry.moment_arms(data), -finite_difference, atol=1e-8)
    for tendon_id, points in zip(geometry.tendon_ids, geometry.path_points(data)):
        address = model.tendon_adr[tendon_id]
        count = model.tendon_num[tendon_id]
        first, last = model.wrap_objid[[address, address + count - 1]]
        np.testing.assert_allclose(points[0], data.site_xpos[first], atol=1e-12)
        np.testing.assert_allclose(points[-1], data.site_xpos[last], atol=1e-12)
    assert np.all(geometry.moment_arms(data)[:3] > 0)
    assert np.all(geometry.moment_arms(data)[3:] < 0)


def test_only_external_muscles_apply_forces_and_payload_is_hand_fixed(geometry):
    model = geometry.model
    assert (model.nq, model.nv, model.nu, model.na) == (1, 1, 0, 0)
    assert np.all(model.tendon_stiffness == 0)
    assert np.all(model.tendon_damping == 0)
    data = mujoco.MjData(model)
    hand = model.body("lunate_r").id
    positions = []
    for angle in (0.5, 1.5):
        data.qpos[0] = angle
        mujoco.mj_forward(model, data)
        np.testing.assert_array_equal(data.qfrc_actuator, 0)
        relative = data.xmat[hand].reshape(3, 3).T @ (data.xpos[geometry.payload_id] - data.xpos[hand])
        np.testing.assert_allclose(relative, [0, -0.08, 0], atol=1e-12)
        positions.append(data.xpos[geometry.payload_id].copy())
    assert np.linalg.norm(positions[0] - positions[1]) > 0.2
