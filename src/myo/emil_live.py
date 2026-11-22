"""Local lockstep MuJoCo driver for the native Emil Flesh viewer."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

from .runtime import load_controller
from .telemetry import make_packet
from .unreal_live import DEMO_CONFIG, demo_action


class EmilExercise:
    """An explicit isometric fixture followed by a free heuristic curl episode."""

    def __init__(self, *, biceps_only=False):
        self.env, _, _ = load_controller("heuristic", DEMO_CONFIG)
        self.total_steps = self.cycle_steps = self.cycle = 0
        self.phase = "isometric"
        self.biceps_only = biceps_only
        self.reset()

    def reset(self):
        self.env.reset(seed=41, options={"q": math.pi / 2, "target_angle": math.pi / 2})
        self.lengths = self.env.muscle_lengths()

    def advance(self, steps):
        for _ in range(steps):
            if self.cycle_steps >= 900:
                self.cycle_steps = 0
                self.cycle += 1
                self.phase = "isometric"
                self.reset()
            if self.cycle_steps == 300:
                self.reset()
                self.phase = "curl"
            if self.phase == "isometric":
                t = self.cycle_steps * self.env.control_dt
                level = .85 if 1.5 <= t < 4 else 0.
                excitation = np.asarray([level, level, 0. if self.biceps_only else level, 0., 0., 0.])
                self.env._previous_excitation[:] = excitation
                # The fixture holds the joint; the normal muscle transport delay,
                # activation and series-elastic state advance at physics_dt.
                for _ in range(self.env.config.frame_skip):
                    self.env._muscle_outputs = [m.step(float(u), float(length), 0.)
                        for m, u, length in zip(self.env.muscles, excitation, self.lengths)]
                    self.env.data.time += self.env.config.physics_dt
            else:
                t = self.env.time
                target = 55. if t < 3 else 132. if t < 8 else 90.
                self.env.set_command(math.radians(target), 1.)
                _, _, terminated, truncated, _ = self.env.step(demo_action(self.env, 0.))
                if terminated or truncated:
                    raise RuntimeError("Live MuJoCo episode ended early")
            self.total_steps += 1
            self.cycle_steps += 1
        packet = make_packet(self.env, self.total_steps, self.cycle * 2 + (self.phase == "curl"),
                             "emil_live_" + self.phase + ("_biceps_only" if self.biceps_only else ""))
        return {"source_time_s": self.cycle_steps * self.env.control_dt, "phase": self.phase,
                "cycle": self.cycle, "total_control_steps": self.total_steps, "packet": packet}

    def close(self):
        self.env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--biceps-only", action="store_true", help="Diagnostic isometric fixture: excite only the two physical biceps channels")
    args = parser.parse_args()
    exercise = EmilExercise(biceps_only=args.biceps_only)
    try:
        if not math.isclose(exercise.env.control_dt, .02):
            raise ValueError("Emil exercise expects the tested 50 Hz control contract")
        with (args.output / "live-mujoco-state.jsonl").open("w", encoding="utf-8") as log:
            def emit(state):
                line = json.dumps(state, separators=(",", ":"))
                log.write(line + "\n")
                log.flush()
                print(line, flush=True)
            emit(exercise.advance(50))
            for line in sys.stdin:
                command = json.loads(line)
                if command["command"] == "quit":
                    break
                steps = int(command["steps"])
                if command["command"] != "step" or not 1 <= steps <= 10:
                    raise ValueError("Invalid local viewer clock request")
                emit(exercise.advance(steps))
    finally:
        exercise.close()


if __name__ == "__main__":
    main()
