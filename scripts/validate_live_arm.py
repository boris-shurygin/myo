"""Audit real UE measurements against the authoritative MuJoCo stream."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from myo.runtime import load_controller
from myo.unreal_geometry import MyoToUnreal
from myo.unreal_live import DEMO_CONFIG


def validate(directory):
    live = json.loads((directory / "live.json").read_text(encoding="utf-8"))
    frames = {row["state"]["sequence"]: row["state"] for row in
              map(json.loads, (directory / "model.jsonl").read_text(encoding="utf-8").splitlines())}
    if not live.get("ok") or live.get("error"):
        raise AssertionError(live.get("error", "Live renderer did not succeed"))
    samples = live["samples"]
    phases = set(live["phases"])
    required = {"Raise", "Lower", "Coactivation", "Release", "Recover"}
    if not required <= phases:
        raise AssertionError(f"Incomplete movement protocol: missing {required - phases}")
    angles = [s["angle_deg"] for s in samples]
    assert min(angles) < 40 and max(angles) > 100, "Arm did not follow the target range"
    env, _, _ = load_controller("heuristic", DEMO_CONFIG)
    max_position, max_orientation, max_activation = 0., 0., 0.
    try:
        env.reset(seed=41)
        for sample in samples:
            state = frames[sample["sequence"]]
            expected = {m["name"]: m for m in state["muscles"]}
            for name, measured in sample["muscles"].items():
                max_activation = max(max_activation, abs(expected[name]["activation"] - measured["activation"]))
                assert abs(expected[name]["tendon_force_N"] - measured["tendon_force_N"]) < 1e-7
                assert abs(expected[name]["fiber_length_m"] - measured["fiber_length_m"]) < 1e-9
            env.data.qpos[env.qpos_index] = state["joints"][0]["angle_rad"]
            mujoco.mj_forward(env.model, env.data)
            for name, measured in sample["bones"].items():
                geom = env.model.geom(name).id
                position = MyoToUnreal.positions(env.data.geom_xpos[geom])
                rotation = MyoToUnreal.basis @ env.data.geom_xmat[geom].reshape(3, 3) @ MyoToUnreal.basis
                max_position = max(max_position, float(np.max(np.abs(position - measured["position_cm"]))))
                max_orientation = max(max_orientation, float(np.max(np.abs(rotation - np.asarray(measured["axes"]).T))))
        assert max_activation < 1e-9, "Renderer activation differs from the matched MuJoCo sequence"
        assert max_position < 1e-3 and max_orientation < 1e-5, "UE bones do not match MuJoCo world geometry"
        raise_samples = [s for s in samples if s["phase"] == "Raise"]
        coactive = [s for s in samples if s["phase"] == "Coactivation"]
        biceps_offset = max(s["muscles"]["BIClong"]["activation_offset_max_cm"] for s in raise_samples)
        triceps_offset = max(s["muscles"]["TRIlong"]["activation_offset_max_cm"] for s in coactive)
        assert biceps_offset > .001, "Biceps activation did not change its anatomical surface"
        assert triceps_offset > .001, "Triceps coactivation did not change its anatomical surface"
        # A quiet antagonist must not receive the flexor's activation deformation.
        quiet = [s for s in samples if s["phase"] in ("Raise", "Lower")
                 and s["muscles"]["TRIlong"]["activation"] < .001]
        assert quiet, "No independent antagonist state was observed"
        assert max(s["muscles"]["TRIlong"]["activation_offset_max_cm"] for s in quiet) < .01
        result = {"ok": True, "samples": len(samples), "phases": sorted(phases),
            "angle_range_deg": [min(angles), max(angles)], "activation_error_max": max_activation,
            "bone_position_error_max_cm": max_position, "bone_axis_error_max": max_orientation,
            "biceps_offset_max_cm": biceps_offset, "triceps_offset_max_cm": triceps_offset,
            "physics_feedback": False}
        (directory / "validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(validate(parser.parse_args().directory), indent=2))
