"""Run the pinned muscle-length PPO study; no changes to native dynamics."""
import argparse
import copy
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from myo import vertical_length_fast_continue as e
from myo.train_vertical_hierarchy import backoff_rejected_rollout
from myo.vertical_length_fast_continue import Monitor, configure_phase, verify_training_configuration


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n")



class Capture(BaseCallback):
    def _on_rollout_start(self):
        backoff_rejected_rollout(self.model, self.model.study)

    def _on_step(self):
        return True


def main(args):
    torch.set_num_threads(1)
    if not args.dataset.exists():
        raise FileNotFoundError("Reuse the pinned original dataset")
    args.output.mkdir(parents=True, exist_ok=bool(args.resume))
    started = time.monotonic()
    if args.parent:
        if e.sha256(args.parent) != e.PARENT_SHA:
            raise ValueError("Pinned parent SHA mismatch")
        model, env, metadata = e.previous.load(args.parent, resume=True)
        if Path(env.dataset) != args.dataset.resolve():
            raise ValueError("Continuation must retain the recorded dataset")
        model, env = e.adopt_parent(model, env, metadata, args.parent)
        study = model.study
        study.update(cpu_affinity=sorted(os.sched_getaffinity(0)), nice=os.getpriority(os.PRIO_PROCESS, 0),
                     torch_threads=torch.get_num_threads())
    elif args.resume:
        model, env, _ = e.load(args.resume, resume=True)
        study = model.study
        if study["stop_reason"] is not None:
            raise ValueError("Finished study requires a versioned continuation")
        if Path(env.dataset) != args.dataset.resolve():
            raise ValueError("Resume must retain the recorded dataset")
        started -= study["elapsed_s"]
        previous_best = args.resume.parent/"best.zip"
        if previous_best.resolve() != (args.output/"best.zip").resolve():
            for suffix in ("", ".metadata.json"):
                shutil.copy2(str(previous_best)+suffix, str(args.output/"best.zip")+suffix)
        study["events"].append(dict(kind="resume", steps=model.num_timesteps, parent=str(args.resume)))
    else:
        raise ValueError("Specify --parent for versioned continuation or --resume")
    if not args.smoke:
        verify_training_configuration(model)
    monitor = Monitor(**study["monitor"])
    source_dir = args.output/"sources"
    source_dir.mkdir(exist_ok=True)
    resolved = e.contract(env.dataset)
    for path in resolved["sources"]:
        destination = source_dir/path
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copy2(e.ROOT/path, destination)
    write(args.output/"protocol.json", resolved)

    def persist(filename="last.zip"):
        study.update(monitor=asdict(monitor), trained_steps=model.num_timesteps,
                     elapsed_s=time.monotonic()-started)
        e.save(model, env, args.output/filename)
        write(args.output/"summary.json", study)

    def evaluate(split="validation", deterministic=True, seeds=(0,), samples=True):
        panel = e.evaluate(model, args.dataset, split, deterministic=deterministic, seeds=seeds, samples=samples)
        study["evaluation_physical_steps"] += sum(c["physical_steps"] for c in panel["cases"])
        return panel

    if args.parent:
        initial = evaluate()
        if [initial["failures"], initial["mean_profile_mse"]] != study["best_key"]:
            raise ValueError("Parent replay differs from saved best metric")
        write(args.output/"initial_train.json", evaluate("train"))
        write(args.output/"initial_evaluation.json", initial)
        persist("best.zip")
        persist("start.zip")
        print("INITIAL", study["best_key"], "L_mm", initial["length_rmse_mm"],
              "V_mm_s", initial["velocity_rmse_mm_s"], flush=True)
    persist()
    if args.smoke:
        # Plumbing only: discarded branch, shorten the inherited rollout explicitly.
        model.n_steps, model.batch_size, model.n_epochs = 128, 128, 1
        model.rollout_buffer = e.previous.PreciseBuffer(128, model.observation_space, model.action_space,
            device=model.device, gamma=model.gamma, gae_lambda=model.gae_lambda, n_envs=1)
        model.learn(128, reset_num_timesteps=False, callback=Capture())
        study["run_id"] = "ML-FP2-smoke"
        study["status"], study["stop_reason"] = "complete", "smoke_only"
        write(args.output/"smoke_audit.json", model.last_audit)
        persist()
        print("SMOKE", model.last_audit, flush=True)
        return
    while study["stop_reason"] is None:
        model.learn(e.PROTOCOL["rollout"], reset_num_timesteps=False, callback=Capture())
        with (args.output/"updates.jsonl").open("a") as f:
            f.write(json.dumps(dict(steps=model.num_timesteps, phase=monitor.phase,
                lr=float(model.learning_rate), k=model.concentration, **model.last_audit))+"\n")
        if model.num_timesteps % e.PROTOCOL["evaluation_interval"]:
            continue
        panel = evaluate()
        train_panel = evaluate("train")
        write(args.output/f"train_{model.num_timesteps:07d}.json", train_panel)
        key = [panel["failures"], panel["mean_profile_mse"]]
        old_phase, old_start = monitor.phase, monitor.phase_start
        probe_anchor = study.get("probe_anchor")
        reason = monitor.observe(model.num_timesteps, panel)
        # A probe is judged against its pre-probe record, not only its final substep.
        if old_phase == "probe" and model.num_timesteps-old_start >= e.PROTOCOL["probe_steps"] and reason != "success":
            progressed = key[1] <= probe_anchor*(1-e.PROTOCOL["significant_fraction"])
            reason = None if progressed else "motor_plateau"
            if progressed:
                monitor.phase, monitor.phase_start, monitor.stale = "post_probe", model.num_timesteps, 0
        write(args.output/f"evaluation_{model.num_timesteps:07d}.json", panel)
        row = dict(steps=model.num_timesteps, evaluated_phase=old_phase, m=key[1],
            successes=panel["successes"], total=panel["total"], failures=panel["failures"],
            length_rmse_mm=panel["length_rmse_mm"], velocity_rmse_mm_s=panel["velocity_rmse_mm_s"],
            train_successes=train_panel["successes"], train_m=train_panel["mean_profile_mse"],
            train_failures=train_panel["failures"], stale=monitor.stale, lr=float(model.learning_rate), k=model.concentration)
        study["history"].append(row)
        better = key < study["best_key"]
        if better:
            study["best_key"], study["best_steps"] = key, model.num_timesteps
        print("EVAL", json.dumps(row), flush=True)
        if not np.isfinite(key[1]):
            reason = "numerical_failure"
        if old_phase != monitor.phase:
            if monitor.phase == "probe":
                study["probe_anchor"] = monitor.anchor
            configure_phase(model, monitor.phase)
            study["events"].append(dict(kind="phase", steps=model.num_timesteps,
                new=monitor.phase, lr=float(model.learning_rate), k=model.concentration))
            print("PHASE", monitor.phase, model.learning_rate, model.concentration, flush=True)
            persist(old_phase+"_end.zip")
        if better:
            persist("best.zip")
        study["stop_reason"] = reason
        persist()
    study["status"] = "evaluating"
    persist()
    # Keep the actual last training model untouched during separate strict evaluations.
    for label, filename in (("selected", "best.zip"), ("last", "last.zip")):
        candidate, _, _ = e.load(args.output/filename)
        for split in ("validation", "train", "test"):
            panel = e.evaluate(candidate, args.dataset, split)
            write(args.output/f"{label}_{split}.json", panel)
            study["evaluation_physical_steps"] += sum(c["physical_steps"] for c in panel["cases"])
        sampled = e.evaluate(candidate, args.dataset, "test", deterministic=False,
                             seeds=tuple(e.PROTOCOL["sampled_seeds"]), samples=False)
        write(args.output/f"{label}_sampled.json", sampled)
        study["evaluation_physical_steps"] += sum(c["physical_steps"] for c in sampled["cases"])
        candidate.get_env().close()
    study["status"] = "complete"
    persist()
    print("STOP", study["stop_reason"], model.num_timesteps, "BEST", study["best_steps"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("runs/muscle_length_ppo/dataset.pt"))
    parser.add_argument("--output", type=Path, default=Path("runs/muscle_length_fast/continued5"))
    parser.add_argument("--smoke", action="store_true")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--resume", type=Path)
    group.add_argument("--parent", type=Path)
    main(parser.parse_args())
