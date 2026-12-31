"""Prepare and train the coded vertical executor; no direct-executor prerequisite."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from .body_predictor import load_predictor
from .pretrained_vertical import predictor_identity
from .train_vertical_ppo import write_json
from .vertical_motion import VerticalMotionEnv, motions, evaluate, rank
from .vertical_motion_ppo import make_model, load_motion, save_motion, parameter_hash


def prepare(root, predictor_path, *, env_type=VerticalMotionEnv, catalog=motions):
    root.mkdir(parents=True, exist_ok=False)
    _, _, metadata = load_predictor(predictor_path)
    env = env_type()
    checks = []
    for motion in catalog("train", 0):
        env.reset(options={"motion": asdict(motion)})
        errors = []
        for _ in range(200):
            qref, vref = motion.reference(env.physical.time)
            acceleration = 80*(qref-env.physical.position)+16*(vref-env.physical.velocity)
            command = env.physical.command_for_force(env.physical.config.mass_kg*(9.81+acceleration), 5.)
            _, _, failed, done, info = env.step(command)
            errors.append(info["error_m"])
            if failed or done:
                break
        checks.append({"motion": motion.name, "physical_failure": failed,
                       "position_rmse_m": float(np.sqrt(np.mean(np.square(errors))))})
    manifest = {"schema": "myo.vertical_motion_manifest.v1", "contract": env.contract(),
                "predictor_identity": predictor_identity(metadata),
                "native_heuristic_checks": checks,
                "meaning": "feasibility diagnostic only; no excitation labels used in PPO"}
    write_json(root/"manifest.json", manifest)
    env.close()
    print(json.dumps({"manifest": str(root/"manifest.json"), "heuristic_checks": checks}), flush=True)


def main(argv=None, *, env_type=VerticalMotionEnv, catalog=motions,
         load_checkpoint=load_motion, evaluator=evaluate):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "train"))
    parser.add_argument("--root", type=Path, default=Path("runs/ase_vertical"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--predictor", type=Path, default=Path("runs/body_predictor/best.pt"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stage", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=131072)
    parser.add_argument("--block", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.mode == "prepare":
        prepare(args.root, args.predictor, env_type=env_type, catalog=catalog)
        return
    if args.block <= 0 or args.steps <= 0 or args.block % 1024 or args.steps % args.block:
        parser.error("Use positive complete 1024-step rollouts and complete blocks")
    manifest_path = args.root/"manifest.json"
    manifest = json.loads(manifest_path.read_text())
    output = args.output or args.root/f"stage{args.stage}_seed{args.seed}"
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    same_stage_resume = False
    if args.resume:
        model, env, _ = load_checkpoint(args.resume, resume=True)
        same_stage_resume = env.stage == args.stage
        if env.stage != args.stage:
            env.stage = args.stage  # Takes effect at the next native episode reset.
            model.progress = {"history": [], "updates": [], "stale": 0, "confirmations": 0}
        if args.learning_rate is not None:
            model.learning_rate = args.learning_rate
            model.lr_schedule = lambda _: args.learning_rate
            for group in model.policy.optimizer.param_groups:
                group["lr"] = args.learning_rate
    else:
        body, _, metadata = load_predictor(args.predictor)
        identity = predictor_identity(metadata)
        if identity != manifest["predictor_identity"]:
            raise ValueError("Prepared predictor identity mismatch")
        env = env_type(args.stage)
        model = make_model(env, body, identity, seed=args.seed,
                           learning_rate=args.learning_rate or 3e-4)
    if env.contract() != manifest["contract"] or model.predictor_identity != manifest["predictor_identity"]:
        raise ValueError("Prepared motion/predictor contract mismatch")
    model.training_config = {"algorithm": "coded PPO; no direct executor or teacher excitations",
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "seed": model.seed, "stage": args.stage, "learning_rate": model.learning_rate,
        "versions": {k: version(k) for k in ("torch", "mujoco", "numpy", "stable-baselines3")}}
    progress = model.progress
    initial_step = model.num_timesteps
    fixed_predictor = parameter_hash(model.policy.mlp_extractor.predictor)
    started = time.monotonic()
    summary = {"status": "running", "training": model.training_config,
        "maximum_additional_transitions": args.steps, "block_transitions": args.block,
        "initial_steps": initial_step, "resume": str(args.resume) if args.resume else None,
        "cpu_affinity": sorted(os.sched_getaffinity(0)), "torch_threads": torch.get_num_threads(),
        "parameters": sum(p.numel() for p in model.policy.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.policy.parameters() if p.requires_grad),
        "selection": "validation failures, pass count, full-trajectory position RMSE; never test",
        "pass_criterion": "no failure and >=90% of all frames within5mm and30mm/s",
        "progress": progress}

    def collect_audit():
        if model.last_audit and (not progress["updates"] or progress["updates"][-1]["steps"] != model.num_timesteps):
            progress["updates"].append({"steps": model.num_timesteps, **model.last_audit})

    class Audit(BaseCallback):
        def _on_step(self):
            return True

        def _on_rollout_start(self):
            collect_audit()

    validation = evaluator(model, args.stage)
    training = evaluator(model, args.stage, "train")
    summary["initial_validation"], summary["initial_train"] = validation, training
    if "best_key" not in progress:
        progress["best_key"] = list(rank(validation))
        progress["anchor_key"] = list(rank(validation))
        progress["best_steps"] = model.num_timesteps
        progress["best_validation"] = validation
    # Each run also retains its exact parent, rather than hiding a no-improvement run.
    save_motion(model, env, output/"initial.zip")
    if same_stage_resume:
        parent_best = args.resume if model.num_timesteps == progress["best_steps"] else args.resume.parent/"best.zip"
        description = json.loads(Path(str(parent_best)+".metadata.json").read_text())
        if (description["trained_steps"] != progress["best_steps"]
                or description["contract"] != model.motion_contract
                or description["checkpoint_sha256"] != hashlib.sha256(parent_best.read_bytes()).hexdigest()):
            raise ValueError("Resume parent best identity mismatch")
        shutil.copyfile(parent_best, output/"best.zip")
        shutil.copyfile(Path(str(parent_best)+".metadata.json"), output/"best.zip.metadata.json")
    else:
        save_motion(model, env, output/"best.zip")
    write_json(output/"summary.json", summary)
    stop = "fixed_step_budget"
    for _ in range(args.steps//args.block):
        model.learn(args.block, reset_num_timesteps=False, callback=Audit())
        collect_audit()
        if parameter_hash(model.policy.mlp_extractor.predictor) != fixed_predictor:
            raise RuntimeError("Frozen predictor changed during PPO")
        validation = evaluator(model, args.stage)
        training = evaluator(model, args.stage, "train")
        key = rank(validation)
        improved = key < tuple(progress["best_key"])
        if improved:
            progress.update(best_key=list(key), best_steps=model.num_timesteps, best_validation=validation)
        anchor = progress["anchor_key"]
        meaningful = (key[:2] < tuple(anchor[:2]) or
                      (key[:2] == tuple(anchor[:2]) and anchor[2]-key[2] >= max(.00025, .02*abs(anchor[2]))))
        if meaningful:
            progress["anchor_key"], progress["stale"] = list(key), 0
        else:
            progress["stale"] += 1
        ready = validation["passed"] == validation["total"] and training["passed"] == training["total"]
        progress["confirmations"] = progress["confirmations"]+1 if ready else 0
        progress["history"].append({"steps": model.num_timesteps, "validation": validation,
            "train": training, "stale": progress["stale"], "ppo": model.last_audit})
        if improved:
            save_motion(model, env, output/"best.zip")
        save_motion(model, env, output/"last.zip")
        summary.update(elapsed_s=time.monotonic()-started, trained_steps=model.num_timesteps)
        write_json(output/"summary.json", summary)
        print(f"steps={model.num_timesteps} train={training['passed']}/{training['total']} "
              f"val={validation['passed']}/{validation['total']} "
              f"q={validation['position_rmse_m']*1000:.3f}mm "
              f"v={validation['velocity_rmse_m_s']*1000:.2f}mm/s "
              f"fail={validation['failures']} stale={progress['stale']}", flush=True)
        if progress["confirmations"] >= 2:
            stop = "ready_for_code_probe"
            break
        # A still-improving train repertoire is not a validation plateau.
        recent = progress["history"][-5:]
        train_improving = len(recent) < 5 or any(rank(r["train"]) < rank(recent[0]["train"]) for r in recent[1:])
        if progress["stale"] >= 4 and not train_improving:
            stop = "validation_and_train_plateau"
            break
    summary.update(status="complete", stop_reason=stop, elapsed_s=time.monotonic()-started,
                   trained_steps=model.num_timesteps,
                   selection_frozen_before_test={"steps": progress["best_steps"], "key": progress["best_key"]})
    write_json(output/"summary.json", summary)
    model.get_env().close()


if __name__ == "__main__":
    main()
