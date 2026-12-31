"""Environment contracts and actual muscle-to-rigid-body coupling."""

import json

import numpy as np
import pytest

from myo.env import PreacherCurlConfig, PreacherCurlEnv


def test_seeded_rollouts_repeat_and_observations_cover_delay_state():
    first, second = PreacherCurlEnv(), PreacherCurlEnv()
    try:
        obs_a, _ = first.reset(seed=7)
        obs_b, _ = second.reset(seed=7)
        np.testing.assert_array_equal(obs_a, obs_b)
        assert len(first.observation_names) == obs_a.size
        assert first.observation_space.contains(obs_a)
        expected_delay_entries = sum(len(m.delay.pending) for m in first.muscles)
        assert sum("pending_excitation" in n for n in first.observation_names) == expected_delay_entries
        for _ in range(8):
            action = first.baseline_action()
            a, b = first.step(action), second.step(action)
            np.testing.assert_array_equal(a[0], b[0])
            assert a[1:4] == b[1:4]
        json.dumps(first.telemetry(), allow_nan=False)
    finally:
        first.close()
        second.close()


def test_gravity_moves_forearm_while_upper_arm_remains_fixed():
    env = PreacherCurlEnv(PreacherCurlConfig(initial_activation=0, motor_delay=0))
    try:
        env.reset(seed=1, options={"q": float(np.deg2rad(75)), "qvel": 0.0})
        upper_arm_id = env.model.body("upper_arm").id
        upper_arm_position = env.data.xpos[upper_arm_id].copy()
        initial_angle = env.telemetry()["q"]
        for _ in range(5):
            env.step(np.zeros(4, dtype=np.float32))
        assert env.model.nv == 1
        assert env.model.nu == 0
        assert env.telemetry()["q"] < initial_angle
        np.testing.assert_array_equal(env.data.xpos[upper_arm_id], upper_arm_position)
    finally:
        env.close()


def test_external_tendon_forces_produce_the_documented_elbow_torque():
    env = PreacherCurlEnv(PreacherCurlConfig(initial_activation=0, motor_delay=0))
    try:
        env.reset(seed=2, options={"q": float(np.deg2rad(75)), "qvel": 0.0})
        for _ in range(4):
            _, _, _, _, info = env.step(np.array([0.3, 0.3, 0.3, 0.0], dtype=np.float32))
        expected = float(env.moment_arms @ np.asarray(info["tendon_force_N"]))
        assert expected > 0
        assert info["muscle_torque_Nm"] == pytest.approx(expected)
        assert env.data.qfrc_applied[env.dof_index] == pytest.approx(info["applied_muscle_torque_Nm"])
        assert info["applied_muscle_torque_Nm"] == pytest.approx(
            env.moment_arms @ np.asarray(info["applied_tendon_force_N"]))
        assert max(info["tendon_strain"]) > 0
        assert max(info["activation"]) > 0
    finally:
        env.close()


def test_time_limit_is_truncation_and_finished_episode_requires_reset():
    env = PreacherCurlEnv(PreacherCurlConfig(episode_seconds=0.04))
    try:
        env.reset(seed=3)
        _, _, terminated, truncated, _ = env.step(env.baseline_action())
        assert not terminated and not truncated
        _, _, terminated, truncated, _ = env.step(env.baseline_action())
        assert not terminated and truncated
        with pytest.raises(RuntimeError, match="reset"):
            env.step(np.zeros(4))
    finally:
        env.close()
