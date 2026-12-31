"""Causal D1 history and release semantics through the delayed muscle path."""
import numpy as np
import pytest
from myo.env import PreacherCurlConfig, PreacherCurlEnv


def test_command_history_contains_sent_action_and_reset_does_not_leak_episode():
    env = PreacherCurlEnv(PreacherCurlConfig(task_mode="interactive", initial_activation=0))
    try:
        first, _ = env.reset(seed=3)
        initial = dict(zip(env.observation_names, first))
        env.set_command(1.8, 0.0)
        before = env.observe()
        assert env.time == 0
        assert env.data.qpos[0] == pytest.approx(initial['angle_centered_rad'] + env.config.reference_center)
        action = np.full(4, 0.8)
        obs, _, _, _, info = env.step(action)
        values = dict(zip(env.observation_names, obs))
        assert values['history/1/excitation/biceps_long'] == pytest.approx(0.8)
        assert values['history/1/command/trigger'] == 0
        assert values['history/1/sensor/angle_centered_rad'] == before[0]
        assert info['excitation'] == pytest.approx(action)
        assert info['delayed_excitation'] == [0.0] * 4
        assert info['reward_components']['position_tracking'] == 0
        assert info['reward_components']['velocity_tracking'] == 0
        assert sum('pending_excitation' in n for n in env.observation_names) == sum(len(m.delay.pending) for m in env.muscles)
        reset, _ = env.reset(seed=3)
        np.testing.assert_array_equal(reset, first)
    finally:
        env.close()


def test_release_preserves_queued_excitation_and_passive_limit_reports_substep_peaks():
    env = PreacherCurlEnv(PreacherCurlConfig(task_mode="interactive", initial_activation=0.4))
    try:
        env.reset(seed=0, options={'q': float(env.angle_limits[0] + 0.05), 'qvel': -0.2})
        env.set_command(1.5, 0)
        _, _, _, _, state = env.step(np.zeros(4))
        assert min(state['activation']) > 0.3
        assert min(state['delayed_excitation']) == pytest.approx(0.4)
        assert state['substep_peaks']['outward_limit_velocity_rad_s'] >= 0.2
        assert state['substep_peaks']['passive_limit_torque_Nm'] > 0
        assert state['applied_force_time_s'] < state['t']
        np.testing.assert_allclose(np.array(state['fiber_length_m']) + state['tendon_length_m'],
                                   state['musculotendon_length_m'], atol=1e-14)
    finally:
        env.close()
