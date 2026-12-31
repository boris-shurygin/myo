"""Evaluate frozen coded motion policies, preserving per-trajectory outcomes."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch
import numpy as np

from myo.train_vertical_ppo import write_json
from myo.vertical_motion import evaluate, VerticalMotionEnv, Motion
from myo.vertical_motion_ppo import load_motion


def probe_codes(model):
    """Different known reference continuations from one identical full state."""
    env = VerticalMotionEnv()
    env.reset(options={"motion": asdict(Motion("probe_hold", 0., 0., "hold"))})
    balanced = env.physical.excitation.copy()
    for _ in range(30):
        env.step(balanced)
    snapshot = env.snapshot()
    initial = env.physical.state().copy()
    branches = []
    for target in (.016, -.016):
        env.restore(snapshot)
        env.motion = Motion("probe_continuation", 0., target)
        assert np.array_equal(env.physical.state(), initial)
        obs = env.observation()
        with torch.no_grad():
            code = model.policy.mlp_extractor.encode(torch.as_tensor(obs[None])).numpy()[0].tolist()
        rows = []
        for _ in range(100):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, failed, done, _ = env.step(action)
            rows.append([float(x) for x in (env.physical.time, env.physical.position,
                                           env.physical.velocity, *action)])
            if failed or done:
                break
        branches.append({"target_m": target, "initial_code": code, "failed": failed,
                         "displacement_m": float(env.physical.position-initial[0]), "samples": rows})
    env.close()
    return {"meaning": "known training continuations; only reference/code differs initially",
            "identical_initial_state": initial.tolist(), "branches": branches,
            "up_down_separation_m": branches[0]["displacement_m"]-branches[1]["displacement_m"],
            "directions_correct": bool(not any(b["failed"] for b in branches)
                                       and branches[0]["displacement_m"] > .005
                                       and branches[1]["displacement_m"] < -.005)}


def probe_perturbations(model):
    """Unannounced native +/-0.5N forces for100ms; no torque/state rescue."""
    results = []
    for target in (-.012, .004, .012):
        branches = []
        for force in (0., .5, -.5):
            env = VerticalMotionEnv()
            obs, _ = env.reset(options={"motion": asdict(Motion("pulse_hold", target, target, "hold"))})
            rows, pulse_count = [], 0
            for _ in range(200):
                active = 2.-1e-9 <= env.physical.time < 2.1-1e-9
                # The rig has one moving body. xfrc is a world-space force on it.
                env.physical.data.xfrc_applied[1, 2] = force if active else 0.
                pulse_count += int(active)
                action, _ = model.predict(obs, deterministic=True)
                obs, _, failed, done, _ = env.step(action)
                rows.append([env.physical.time, env.physical.position, env.physical.velocity])
                if failed or done:
                    break
            env.physical.data.xfrc_applied[:] = 0.
            env.close()
            a = np.array(rows)
            good = (abs(a[:, 1]-target) <= .005) & (abs(a[:, 2]) <= .03)
            branches.append({"force_N": force, "failed": failed, "pulse_control_intervals": pulse_count,
                             "passed": bool(not failed and good.mean() >= .9), "samples": a.tolist()})
        base = np.array(branches[0]["samples"])
        for branch in branches[1:]:
            a = np.array(branch["samples"])
            assert np.array_equal(a[:100], base[:100]), "Pulse leaked into prehistory"
            assert branch["pulse_control_intervals"] == 5
            assert (a[100, 2]-base[100, 2])*branch["force_N"] > 0, "Native force had no expected velocity effect"
            difference = a[:, 1]-base[:len(a), 1]
            branch["peak_deflection_m_20ms_sampled"] = float(np.max(abs(difference[100:])))
            branch["last_second_deflection_rms_m"] = float(np.sqrt(np.mean(difference[a[:, 0] >= 3.]**2)))
        results.append({"target_m": target, "branches": branches})
    return {"force_duration_s": .1, "onset_s": 2., "announced_to_policy": False,
            "results": results, "passed": sum(b["passed"] for r in results for b in r["branches"][1:]),
            "total": 6}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--stage", type=int, choices=(0, 1, 2))
    parser.add_argument("--codes", action="store_true", help="Also probe known opposite continuations from one native state")
    parser.add_argument("--perturbations", action="store_true", help="Probe small unannounced native force pulses")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    description = json.loads(Path(str(args.controller)+'.metadata.json').read_text())
    loader, evaluator = load_motion, evaluate
    if description['contract']['environment']['schema'] == 'myo.vertical_repertoire.v1':
        from myo.vertical_repertoire import load_repertoire, evaluate_repertoire
        loader, evaluator = load_repertoire, evaluate_repertoire
    model, env, metadata = loader(args.controller)
    result = evaluator(model, env.stage if args.stage is None else args.stage, args.split, keep_samples=True)
    if args.codes:
        result["code_probe"] = probe_codes(model)
    if args.perturbations:
        result["perturbations"] = probe_perturbations(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {"controller_sha256": metadata["checkpoint_sha256"], "split": args.split,
                             "sampling": "deterministic means; no extra exploration", **result})
    print({k: result[k] for k in ("passed", "total", "failures", "position_rmse_m", "velocity_rmse_m_s")})
    model.get_env().close()


if __name__ == "__main__":
    main()
