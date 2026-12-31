"""Calibrate the visual strain reference with a clamped, relaxed MuJoCo arm."""

import json
from pathlib import Path

from myo.runtime import load_controller
from myo.telemetry import make_packet
from myo.unreal_live import DEMO_CONFIG


ROOT = Path(__file__).resolve().parents[1]


def export():
    folder = ROOT / "data/epic/emil"
    motion = json.loads((folder / "motion.json").read_text())
    angle = motion["retarget"]["rest_elbow_angle_rad"]
    env, _, _ = load_controller("heuristic", DEMO_CONFIG)
    try:
        env.reset(seed=41, options={"q": angle, "target_angle": angle})
        lengths = env.muscle_lengths()
        for _ in range(round(1. / env.config.physics_dt)):
            env._muscle_outputs = [m.step(0., float(length), 0.) for m, length in zip(env.muscles, lengths)]
            env.data.time += env.config.physics_dt
        packet = make_packet(env, 0, 0, "emil_visual_fiber_reference_fixture")
        references = {m["name"]: m["fiber_length_m"] for m in packet["muscles"] if m["name"] in ("BIClong", "BICshort")}
        calibration = {"schema": "myo.emil_fiber_driver.v1", "reference_angle_rad": angle,
                       "reference_fiber_length_m": references, "minimum_preferred_fiber_ratio": .5,
                       "physics_feedback": False, "physical_activation_preserved": True,
                       "description": "Renderer-only preferred-strain adapter, not anatomical registration or a new physical actuator"}
        (folder / "fiber-calibration.json").write_text(json.dumps(calibration, indent=2))
        return calibration
    finally:
        env.close()


if __name__ == "__main__":
    print(json.dumps(export(), indent=2))
