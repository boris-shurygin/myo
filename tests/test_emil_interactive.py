"""Free dynamics, delayed release and the actual nonblocking viewer subprocess."""

import math
from pathlib import Path
import time

import pytest
import numpy as np

from myo.emil_interactive import InteractiveArm


pytestmark = pytest.mark.skipif(not Path("data/myoarm").exists(), reason="Prepare the pinned MyoArm model first")


def test_interactive_targets_coactivation_release_and_delayed_protection():
    arm = InteractiveArm()
    try:
        arm.set_control(target_angle_rad=math.radians(110.))
        for _ in range(350):
            held = arm.advance(1)
        assert abs(math.degrees(held["packet"]["joints"][0]["angle_rad"])-110.) < 1.
        arm.set_control(target_angle_rad=math.radians(110.), coactivation=.16)
        for _ in range(100):
            tense = arm.advance(1)
        assert abs(math.degrees(tense["packet"]["joints"][0]["angle_rad"])-110.) < 1.
        assert min(m["activation"] for m in tense["packet"]["muscles"]) > .1
        arm.set_control(target_angle_rad=math.radians(110.), effort=0.)
        released = arm.advance(1)
        assert all(m["excitation_command"] == 0. for m in released["packet"]["muscles"])
        assert min(m["excitation_delayed"] for m in released["packet"]["muscles"]) > .1
        assert min(m["activation"] for m in released["packet"]["muscles"]) > .1
        protective = 0.
        for _ in range(150):
            state = arm.advance(1)
            assert not state["terminated"]
            protective = max(protective, *(m["excitation_command"] for m in state["packet"]["muscles"]))
        assert math.degrees(state["packet"]["joints"][0]["angle_rad"]) < 30.
        assert protective > .05  # Effort0 has not disabled the ordinary delayed brake.
        arm.set_control(target_angle_rad=math.radians(55.))
        for _ in range(300):
            state = arm.advance(1)
        assert abs(math.degrees(state["packet"]["joints"][0]["angle_rad"])-55.) < 1.
        for muscle in state["packet"]["muscles"]:
            assert muscle["tendon_length_m"] > 0 and muscle["fiber_length_m"] > 0
            assert 0 < muscle["remaining_capacity"] <= 1
        assert state["packet"]["schema"] == "myo.character_state.v2"
        assert state["packet"]["physics_dt_s"] == .001
        assert state["packet"]["control_dt_s"] == .02
    finally:
        arm.close()


def test_actual_child_pause_drains_inflight_state_and_resume_does_not_catch_up(tmp_path):
    from integrations.unreal.scripts.emil_interactive_bridge import InteractiveBridge

    def receive(bridge):
        deadline = time.monotonic()+30.
        while time.monotonic() < deadline:
            state = bridge.take()
            if state is not None:
                return state
            time.sleep(.005)
        pytest.fail("The actual local child did not return its state")

    bridge = InteractiveBridge(Path.cwd(), tmp_path, record=True)
    try:
        started = time.monotonic()
        ready = bridge.take()  # Startup/pipe work never waits on the caller.
        assert time.monotonic()-started < .25
        initial = ready if ready is not None else receive(bridge)
        assert initial["source_time_s"] == 0. and initial["completed_steps"] == 0
        assert bridge.request(math.radians(110.), realtime=False, steps=3)
        assert not bridge.request(math.radians(110.), paused=True)
        inflight = receive(bridge)
        assert inflight["completed_steps"] == 3 and inflight["transport_paused"]
        assert bridge.request(math.radians(110.), paused=True)
        paused = receive(bridge)
        assert paused["paused"] and paused["completed_steps"] == 0
        assert paused["source_time_s"] == inflight["source_time_s"]
        assert paused["packet"]["muscles"] == inflight["packet"]["muscles"]
        time.sleep(.05)
        assert not bridge.request(math.radians(110.), paused=False)  # Resume starts a fresh wall clock.
        deadline = time.monotonic()+.5
        while not bridge.request(math.radians(110.)):
            assert time.monotonic() < deadline
            time.sleep(.005)
        resumed = receive(bridge)
        assert 1 <= resumed["completed_steps"] <= 3
        assert resumed["source_time_s"]-paused["source_time_s"] <= .060001
        assert resumed["packet"]["sequence"] > paused["packet"]["sequence"]
        assert bridge.reset()
        reset = receive(bridge)
        assert reset["packet"]["episode"] == 1 and reset["source_time_s"] == 0.
        assert math.degrees(reset["packet"]["joints"][0]["angle_rad"]) == pytest.approx(75.)
    finally:
        bridge.close()
    assert bridge.process.poll() == 0
    assert (tmp_path/"interactive-mujoco-contract.json").is_file()
    assert (tmp_path/"interactive-mujoco-state.jsonl").stat().st_size > 0


def test_live_load_change_updates_inertia_without_resetting_delayed_muscles_or_pose():
    arm = InteractiveArm()
    try:
        arm.set_control(target_angle_rad=math.radians(80.))
        for _ in range(30): arm.advance()
        env = arm.env
        before = arm.advance(0)
        q, velocity, time_s = env.data.qpos.copy(), env.data.qvel.copy(), env.time
        inertia = float(env.model.dof_M0[env.dof_index])
        arm.set_control(target_angle_rad=math.radians(80.), payload_mass_kg=3., paused=True)
        changed = arm.advance(0)
        assert np.array_equal(q, env.data.qpos) and np.array_equal(velocity, env.data.qvel)
        assert env.time == time_s and changed["packet"]["muscles"] == before["packet"]["muscles"]
        assert env.model.body_mass[env.payload_id] == changed["packet"]["payload_mass_kg"] == 3.
        assert env.model.dof_M0[env.dof_index] > inertia
        assert np.allclose(env.model.body_inertia[env.payload_id], .4 * 3. * .055**2)
        arm.set_control(target_angle_rad=math.radians(80.), payload_mass_kg=0., paused=True)
        unloaded = arm.advance(0)
        assert unloaded["packet"]["payload_mass_kg"] == 0.
        assert 0 < env.model.dof_M0[env.dof_index] < inertia
        assert env.time == time_s and np.array_equal(q, env.data.qpos)
        arm.reset()
        assert arm.env.payload_mass == 0. and math.degrees(arm.env.data.qpos[arm.env.qpos_index]) == pytest.approx(75.)
    finally:
        arm.close()


def test_heuristic_holds_same_pose_with_increasing_load_and_greater_muscle_force():
    arm = InteractiveArm()
    forces = []
    try:
        for mass in (.5, 1., 3.):
            arm.set_payload_mass(mass)
            arm.reset()
            for _ in range(350): state = arm.advance()
            assert not state["terminated"]
            assert abs(math.degrees(state["packet"]["joints"][0]["angle_rad"])-75.) < 1.
            forces.append(sum(m["tendon_force_N"] for m in state["packet"]["muscles"] if m["name"] in ("BIClong", "BICshort", "BRA")))
        assert forces[0] < forces[1] < forces[2]
    finally:
        arm.close()


def test_physical_debug_copies_actual_model_without_changing_physics_and_preserves_scale(tmp_path):
    from myo.emil_physics import PhysicsDebug
    from integrations.unreal.scripts.emil_physics_boundary import PhysicsBoundary
    import json
    import mujoco

    arm = InteractiveArm()
    try:
        for _ in range(10): arm.advance()
        env = arm.env
        original = (env.data.qpos.copy(), env.data.qvel.copy(), env.time)
        debug = PhysicsDebug(env)
        path = tmp_path / "geometry.json"
        record = debug.export(path)
        snapshot = debug.snapshot()
        geometry = json.loads(path.read_text())
        assert record["geoms"] == len(snapshot["geoms"]) and record["meshes"] > 1
        assert snapshot["angle_rad"] == env.data.qpos[env.qpos_index]
        assert snapshot["tendon_geoms"] and all(g["type"] == mujoco.mjtGeom.mjGEOM_CAPSULE for g in snapshot["tendon_geoms"])
        tendon_names = {row["tendon_id"]: row["name"] for row in geometry["muscle_tendons"]}
        assert set(tendon_names.values()) == set(env.muscle_names)
        assert {row["tendon_id"] for row in snapshot["tendon_geoms"]} <= set(tendon_names)
        assert all(env.model.tendon(index).name == name+"_tendon" for index, name in tendon_names.items())
        assert np.array_equal(original[0], env.data.qpos) and np.array_equal(original[1], env.data.qvel)
        assert original[2] == env.time
        # Synthetic destination with deliberately different segment lengths:
        # only the elbow/plane align; individual limbs must never be rescaled.
        reference = [{"name": n, "global_position_cm": p} for n, p in (
            ("humerus_r", [0., 0., 35.]), ("ulna_r", [0., 0., 0.]), ("hand_r", [20., 0., 12.]))]
        boundary = PhysicsBoundary(geometry["reference"], reference)
        assert np.allclose(boundary.position(geometry["reference"]["elbow_position_m"]), [0, 0, 0])
        first, second = snapshot["geoms"][:2]
        distance = math.dist(first["position_m"], second["position_m"])
        assert math.dist(boundary.position(first["position_m"]), boundary.position(second["position_m"])) == pytest.approx(distance * 100.)
        q = boundary.orientation(first["quaternion_wxyz"])
        assert np.linalg.norm(q) == pytest.approx(1.)
        # A hinge axis is an axial vector under the renderer's reflection.
        # Its mapped cross product must predict the actual MuJoCo wrist motion.
        copied = mujoco.MjData(env.model)
        mujoco.mj_copyData(copied, env.model, env.data)
        epsilon = 1e-6
        copied.qpos[env.qpos_index] += epsilon
        mujoco.mj_forward(env.model, copied)
        before = np.asarray(boundary.position(snapshot["wrist_position_m"]))
        after = np.asarray(boundary.position(copied.xpos[env.model.body("lunate_r").id]))
        centre = np.asarray(boundary.position(snapshot["elbow_position_m"]))
        axis = np.asarray(boundary.axis(snapshot["hinge_axis"]))
        np.testing.assert_allclose((after-before)/epsilon, np.cross(axis,before-centre),atol=2e-5)
        assert np.array_equal(original[0],env.data.qpos) and original[2] == env.time
    finally:
        arm.close()
