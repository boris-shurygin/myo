"""Frequency changes feedback timing, not transport, goal availability or physics."""
import numpy as np
import pytest

from myo import vertical_length_ppo as baseline
from myo.vertical_length_frequency import FrequencyEnv
from servo_fixture import dataset


class Recorder:
    def __init__(self, action):
        self.action = action
        self.observations = []

    def predict(self, observation, deterministic=True):
        self.observations.append(observation.copy())
        return self.action.copy(), None


def test_fine_commands_preserve_physics_and_causal_goal(dataset):
    original = baseline.LengthEnv(dataset)
    original.reset(seed=0, options=dict(clip_index=0, start_frame=30))
    action = original.clip["commands"][30]
    reference_obs = original.observation().copy()
    expected, reward, _, _, info = original.step(action)
    for period in (.02, .01, .005):
        recorder = Recorder(action)
        env = FrequencyEnv(dataset, recorder, period)
        observed, _ = env.reset(seed=0, options=dict(clip_index=0, start_frame=30))
        np.testing.assert_array_equal(observed, reference_obs)
        observed, actual_reward, _, _, actual = env.step(action)
        np.testing.assert_array_equal(env.physical.data.qpos, original.physical.data.qpos)
        np.testing.assert_array_equal(env.physical.fiber_lengths(), original.physical.fiber_lengths())
        np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-12)
        assert actual_reward == pytest.approx(reward, abs=1e-14)
        assert len(recorder.observations) == round(.02/period)-1
        for obs in recorder.observations:
            np.testing.assert_array_equal(obs[:4], reference_obs[:4])
        assert actual["interval_dt_s"] == pytest.approx(.02)
        assert actual["cost"] == pytest.approx(info["cost"], abs=1e-15)
        env.close()


def test_fast_feedback_retains_transport_and_20ms_sensor_window(dataset):
    recorder = Recorder(np.array([.8, .2]))
    env = FrequencyEnv(dataset, recorder, .005)
    env.reset(seed=0, options=dict(clip_index=0, start_frame=0))
    original_fiber = env.physical.fiber_lengths().copy()
    before_delivery = env.physical.delivered.copy()
    env.step(recorder.action)
    np.testing.assert_array_equal(env.physical.delivered, before_delivery)
    assert not np.array_equal(env.physical.delivered, recorder.action)
    np.testing.assert_allclose(env.fiber_velocity,
        (env.physical.fiber_lengths()-original_fiber)/.02, rtol=0, atol=1e-12)
    for row in env.fine_trace:
        np.testing.assert_allclose(row[9:11], (np.asarray(row[7:9])-original_fiber)/.02, rtol=0, atol=1e-12)
    assert env.raw_history.shape == (16, 2)
    env.close()
