"""Independent physical factors for the length-servo ablation study.

Historical vertical variants and their source-pinned checkpoints stay unchanged.
"""
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import math
import hashlib

import mujoco
import numpy as np

from .delay import FixedStepDelay
from .vertical_muscles import VerticalConfig, VerticalMuscles


@dataclass(frozen=True)
class AblationConfig(VerticalConfig):
    variant: int = 4
    elasticity_enabled: bool = True

    @property
    def elastic(self):
        return self.elasticity_enabled

    @property
    def delayed(self):
        return self.motor_delay_s > 0

    @property
    def activation_dynamic(self):
        return True

    @property
    def queue_steps(self):
        # This adapter exposes the actual physics-grid FIFO, not control frames.
        return round(self.motor_delay_s/self.physics_dt)


CONDITIONS = {
    "full40": AblationConfig(),
    "rigid40": AblationConfig(elasticity_enabled=False),
    "elastic0": AblationConfig(motor_delay_s=0.),
    "elastic10": AblationConfig(motor_delay_s=.01),
}


class AblationPlant(VerticalMuscles):
    def __init__(self, config=AblationConfig()):
        if config.variant != 4:
            raise ValueError("Ablation keeps activation dynamics enabled")
        # The old constructor requires control-grid delay. Construct its identical
        # geometry/law with zero transport, then install the real physics-grid FIFO.
        super().__init__(replace(config, motor_delay_s=0.))
        self.config = config
        self.delays = [FixedStepDelay(config.physics_dt, config.motor_delay_s) for _ in range(2)]

    def state(self):
        values = [self.position, self.velocity]
        if self.config.elastic:
            values.extend(self.fiber_lengths())
        values.extend(self.activation)
        if self.delays[0].delay_steps:
            values.extend(np.stack([d.pending for d in self.delays], axis=-1).ravel())
        return np.asarray(values, dtype=np.float32)

    def step(self, command):
        if self.config.elastic:
            # Full40 follows the exact historical solver, operation for operation.
            return super().step(command)
        command = np.asarray(command, dtype=float)
        if command.shape != (2,) or np.any((command < 0)|(command > 1)) or not np.isfinite(command).all():
            raise ValueError("Two finite excitation commands in [0,1] required")
        self.excitation = command.copy()
        for _ in range(self.config.frame_skip):
            self.delivered = np.array([d.step(float(u)) for d, u in zip(self.delays, command)])
            for index, (muscle, u) in enumerate(zip(self.muscles, self.delivered)):
                previous = self.activation[index]
                tau = muscle.params.activation_time_constant if u > previous else muscle.params.deactivation_time_constant
                self.activation[index] = u+(previous-u)*math.exp(-self.config.physics_dt/tau)
                muscle.activation = float(self.activation[index])
            velocities = np.array([-self.velocity, self.velocity])
            forces = [m._fiber_forces(float(length), float(a), 1., float(v))
                      for m, length, a, v in zip(self.muscles, self.fiber_lengths(), self.activation, velocities)]
            # Rigid constraint transmits the same active + viscous fiber law;
            # passive stiffness is zero. No series state and no compressive cable.
            self.applied_forces = np.array([max(0., f[0]+f[2]) for f in forces])
            self.data.qfrc_applied[0] = self.applied_forces[0]-self.applied_forces[1]
            mujoco.mj_step(self.model, self.data)
            if abs(self.position) > .28 or not np.isfinite(self.data.qpos).all():
                raise RuntimeError("Vertical load left the benchmark workspace; no clamp or rescue applied")
        mujoco.mj_forward(self.model, self.data)
        return self.state()

    def contract(self):
        physical = ["position_m", "velocity_m_s"]
        if self.config.elastic:
            physical += ["fiber_length_m/upper", "fiber_length_m/lower"]
        physical += ["activation/upper", "activation/lower"]
        pending = [f"pending_physics/{age}/{side}" for age in range(self.config.queue_steps)
                   for side in ("upper", "lower")]
        sources = [Path(__file__), Path(__file__).with_name("vertical_muscles.py"),
                   Path(__file__).with_name("muscle.py"), Path(__file__).with_name("delay.py"),
                   Path(__file__).with_name("fatigue.py")]
        return dict(schema="myo.vertical_length_physics.v1", config=asdict(self.config),
                    mujoco_version=mujoco.__version__, control_dt_s=self.config.dt,
                    physics_dt_s=self.config.physics_dt, physical_names=physical,
                    state_names=physical+pending, action_mapping=["upper", "lower"],
                    action_semantics="excitation_0_1_held_for20ms_before_transport_and_activation",
                    source_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
