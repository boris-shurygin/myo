"""Display invariants on real MuJoCo scenes; GUI-free CLI control-loop checks."""

import pickle

import mujoco
import numpy as np

from myo import demo
from myo.env import PreacherCurlEnv
from myo.visualization import append_arm_geometry, configure_camera, configure_options


def _physics_snapshot(env):
    # MuJoCo's pickle includes integration state and derived/cache fields.
    # A stray mj_forward on the real data must not pass as a read-only draw.
    return (
        pickle.dumps(env.model),
        pickle.dumps(env.data),
        tuple(muscle.state_vector().tobytes() for muscle in env.muscles),
        tuple(muscle.last_output for muscle in env.muscles),
        env._previous_excitation.tobytes(),
        env._step_count,
    )


def test_real_scene_and_legend_helpers_leave_the_physics_snapshot_unchanged():
    env = PreacherCurlEnv()
    try:
        env.reset(seed=12)
        for _ in range(4):
            env.step(env.baseline_action())
        before = _physics_snapshot(env)
        scene = mujoco.MjvScene(env.model, maxgeom=512)
        append_arm_geometry(scene, env)
        configure_camera(env.model, mujoco.MjvCamera())
        configure_options(mujoco.MjvOption())
        overlays = demo.text_overlays(env, paused=True)
        strip = demo.activation_strip()
        assert scene.ngeom > 0
        assert any("PAUSED" in overlay[2] for overlay in overlays)
        assert strip.dtype == np.uint8 and strip.ndim == 3 and strip.shape[2] == 3
        assert _physics_snapshot(env) == before
    finally:
        env.close()
