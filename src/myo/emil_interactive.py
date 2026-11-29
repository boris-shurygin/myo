"""Free MuJoCo arm dynamics for the interactive Emil viewer's local stdio child."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import uuid

import numpy as np
import mujoco

from .env import PreacherCurlEnv
from .runtime import policy_contract, read_config
from .telemetry import make_packet
from .unreal_live import DEMO_CONFIG, demo_action, demo_command


STATE_SCHEMA = "myo.emil_interactive.v1"
CONTROL_SCHEMA = "myo.emil_control.v1"
MAX_STEPS = 3
PAYLOAD_LIMITS_KG = (0., 10.)
PAYLOAD_STEP_KG = .5


class InteractiveArm:
    """Commands and a causal heuristic; every physical advance uses env.step.

    Effort is the existing trigger preference. Voluntary coactivation scales
    with that preference; the heuristic's protective muscle commands do not.
    The long episode horizon prevents the old48-second automatic demo reset.
    An explicit reset is the only operation that resets pose, delay or fatigue.
    """

    def __init__(self, config_path: Path = DEMO_CONFIG):
        self.env = PreacherCurlEnv(replace(read_config(config_path), episode_seconds=86400.))
        self.run_id = "emil_interactive_"+uuid.uuid4().hex
        self.sequence = self.total_steps = self.episode = 0
        self.control = {"target_angle_rad": math.radians(75.), "effort": 1.,
                        "coactivation": 0., "mode": "manual", "paused": False}
        self.demo_epoch = 0.
        self.phase = "manual"
        self.terminated = self.truncated = False
        self.reason = None
        self.physics_debug = None
        self.mass_changes = 0
        self.contract = {**policy_contract(self.env), "controller": "heuristic",
            "controller_kind": "causal comparison heuristic",
            "motor_delay_s": self.env.config.motor_delay,
            "muscle_timing": {muscle.params.name: {
                "transport_delay_s": muscle.params.motor_delay,
                "activation_tau_s": muscle.params.activation_time_constant,
                "deactivation_tau_s": muscle.params.deactivation_time_constant}
                for muscle in self.env.muscles},
            "state_schema": STATE_SCHEMA, "control_schema": CONTROL_SCHEMA,
            "maximum_steps_per_request": MAX_STEPS, "config_source": str(config_path),
            "payload_limits_kg": list(PAYLOAD_LIMITS_KG), "payload_step_kg": PAYLOAD_STEP_KG,
            "config": asdict(self.env.config), "episode_horizon_s": self.env.config.episode_seconds,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "physics_feedback_from_renderer": False, "automatic_pose_resets": False,
            "effort_semantics": "Trigger preference, not an output multiplier; protection uses normal delay",
            "coactivation_allocation": "Matched antagonistic effective torque capacities, including active scale, force-length and remaining capacity",
            "clock": "Fixed physics/control steps; capped work per renderer request; no wall-time catch-up burst"}
        self.reset()

    def reset(self):
        mass = self.env.payload_mass
        self.env.reset(seed=41, options={"q": math.radians(75.), "target_angle": math.radians(75.),
                                       "payload_mass": mass if mass > 0 else self.env.config.payload_mass})
        if mass == 0: self.set_payload_mass(0.)
        self.control.update(target_angle_rad=math.radians(75.), effort=1., coactivation=0.,
                            mode="manual", paused=False, payload_mass_kg=self.env.payload_mass)
        self.demo_epoch = self.env.time
        self.phase, self.reason = "manual", None
        self.terminated = self.truncated = False

    def set_payload_mass(self, mass):
        """Explicit user load change; keep q/qvel, muscle state, delay and time.

        Recompute derived model constants using scratch data. The geometry and
        sphere radius stay fixed; its mass and corresponding inertia change.
        Zero means an unloaded hand, never an automatic controller rescue.
        """
        if (type(mass) not in (int, float) or not math.isfinite(mass)
                or not PAYLOAD_LIMITS_KG[0] <= mass <= PAYLOAD_LIMITS_KG[1]):
            raise ValueError("Interactive payload must be finite and within0..10kg")
        env = self.env
        if mass == env.payload_mass: return
        env.payload_mass = float(mass)
        env.model.body_mass[env.payload_id] = mass
        env.model.body_inertia[env.payload_id] = .4 * mass * .055 ** 2
        mujoco.mj_setConst(env.model, mujoco.MjData(env.model))
        mujoco.mj_forward(env.model, env.data)
        self.mass_changes += 1

    def set_control(self, *, target_angle_rad, effort=1., coactivation=0., mode="manual", paused=False,
                    payload_mass_kg=None):
        if (not all(type(value) in (int, float) and math.isfinite(value)
                    for value in (target_angle_rad, effort, coactivation)) or
                not 0. <= effort <= 1. or not 0. <= coactivation <= 1. or
                mode not in ("manual", "demo") or type(paused) is not bool):
            raise ValueError("Use finite SI target, effort/coactivation in0..1, manual/demo mode and boolean pause")
        if mode == "demo" and self.control["mode"] != "demo":
            self.demo_epoch = self.env.time
        if payload_mass_kg is not None: self.set_payload_mass(payload_mass_kg)
        self.control = {"target_angle_rad": float(target_angle_rad), "effort": float(effort),
                        "coactivation": float(coactivation), "mode": mode, "paused": paused,
                        "payload_mass_kg": self.env.payload_mass}
        if mode == "manual":
            self.env.set_command(float(target_angle_rad), float(effort))

    def advance(self, steps=1):
        if type(steps) is not int or not 0 <= steps <= MAX_STEPS:
            raise ValueError("A request may advance zero to three control steps")
        started = time.perf_counter()
        completed = 0
        if not self.control["paused"] and not (self.terminated or self.truncated):
            for _ in range(steps):
                effort = self.control["effort"]
                coactivation = self.control["coactivation"]
                if self.control["mode"] == "demo":
                    self.phase, degrees, trigger, extra = demo_command(self.env.time-self.demo_epoch)
                    effort *= trigger
                    coactivation = max(coactivation, extra)
                    self.env.set_command(math.radians(degrees), effort)
                else:
                    self.phase = "manual"
                    self.env.set_command(self.control["target_angle_rad"], effort)
                _, _, self.terminated, self.truncated, info = self.env.step(
                    self._action(coactivation*effort))
                completed += 1
                self.total_steps += 1
                if self.terminated or self.truncated:
                    self.reason = info.get("termination_reason") or "interactive_episode_horizon"
                    break
        self.sequence += 1
        packet = make_packet(self.env, self.sequence, self.episode, self.run_id)
        result = {"schema": STATE_SCHEMA, "packet": packet, "contract": self.contract,
            "source_time_s": self.env.time, "phase": "paused" if self.control["paused"] else self.phase,
            "control": dict(self.control), "paused": self.control["paused"],
            "total_control_steps": self.total_steps, "completed_steps": completed,
            "compute_seconds": time.perf_counter()-started, "terminated": self.terminated,
            "truncated": self.truncated, "termination_reason": self.reason,
            "payload_mass_changes": self.mass_changes}
        if self.physics_debug is not None:
            result["physics_scene"] = self.physics_debug.snapshot()
        return result

    def _action(self, coactivation):
        action = demo_action(self.env, 0.).astype(float)
        if coactivation:
            capacities = []
            for muscle in self.env.muscles:
                params = muscle.params
                ratio = muscle.fiber_length/params.optimal_fiber_length
                length_factor = max(0., 1.-((ratio-1.)/params.force_length_width)**2)
                capacities.append(params.max_isometric_force*params.active_force_scale*
                                  muscle.capacity*length_factor)
            torque = self.env.moment_arms*np.asarray(capacities)
            flex, ext = torque > 0, torque < 0
            available_flex, available_ext = float(torque[flex].sum()), float(-torque[ext].sum())
            if min(available_flex, available_ext) > 1e-8:
                common = coactivation*min(available_flex, available_ext)
                action[flex] += common/available_flex
                action[ext] += common/available_ext
        return np.clip(action, 0., 1.).astype(np.float32)

    def handle(self, request):
        if request.get("schema") != CONTROL_SCHEMA or type(request.get("sequence")) is not int or request["sequence"] < 0:
            raise ValueError("Invalid local interactive control contract")
        command = request.get("command")
        if command == "reset":
            self.episode += 1
            self.reset()
            state = self.advance(0)
        elif command == "step":
            self.set_control(**request["control"])
            state = self.advance(request["steps"])
        else:
            raise ValueError("Choose step, reset or quit")
        state["request_sequence"] = request["sequence"]
        return state

    def close(self):
        self.env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--record", action="store_true", help="Record every emitted state for finite native validation")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    arm = InteractiveArm()
    from .emil_physics import PhysicsDebug
    arm.physics_debug = PhysicsDebug(arm.env)
    arm.contract["physics_debug"] = arm.physics_debug.export(args.output / "interactive-physics-geometry.json")
    log = (args.output/"interactive-mujoco-state.jsonl").open("w", encoding="utf-8") if args.record else None
    try:
        (args.output/"interactive-mujoco-contract.json").write_text(json.dumps(arm.contract, indent=2), encoding="utf-8")

        def emit(state):
            line = json.dumps(state, separators=(",", ":"), allow_nan=False)
            if log:
                log.write(line+"\n")
                log.flush()
            print(line, flush=True)

        initial = arm.advance(0)
        initial["request_sequence"] = -1
        emit(initial)
        previous_sequence = -1
        for line in sys.stdin:
            request = json.loads(line)
            if request.get("command") == "quit":
                break
            if request.get("sequence", -1) <= previous_sequence:
                raise ValueError("Out-of-order local interactive request")
            state = arm.handle(request)
            previous_sequence = request["sequence"]
            emit(state)
    finally:
        if log:
            log.close()
        arm.close()


if __name__ == "__main__":
    main()
