"""ASE v1.1 with the normalization/sampling semantics of rl-games 1.1.4."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
import time

import mujoco
import numpy as np
import torch

from myo.vertical_ase import (ASEConfig, MotionDataset, evaluate,
                            evaluation_panel, generate_dataset, sha256)
from myo.vertical_ase_reference import ReferenceTrainer as ASETrainer


def write(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def append(path, data):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(data, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/ase_repro/reference"))
    parser.add_argument("--dataset", type=Path, default=Path("runs/ase_repro/motions.pt"))
    parser.add_argument("--generate-data", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    if args.generate_data:
        if args.dataset.exists():
            raise FileExistsError("Preserve the existing recorded dataset")
        print(json.dumps(generate_dataset(args.dataset)), flush=True)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_file = Path("docs/ase-reference-protocol.md")
    if args.resume:
        resolved = json.loads((args.output/"protocol.json").read_text())
        protocol_identity = resolved["protocol_sha256"]
    else:
        if (args.output/"protocol.json").exists():
            raise FileExistsError("Use --resume; do not overwrite a study")
        protocol_identity = sha256(protocol_file)
    dataset = MotionDataset(args.dataset)
    config = ASEConfig()
    trainer = ASETrainer(dataset, config)
    panel = evaluation_panel(dataset)
    if args.resume:
        monitor = trainer.load(args.resume, protocol_identity)
        # A stale checkpoint must not silently append behind a future journal.
        for journal in ("updates.jsonl", "evaluations.jsonl"):
            if (args.output/journal).exists():
                latest = json.loads((args.output/journal).read_text().splitlines()[-1])["steps"]
                if latest > trainer.steps:
                    raise ValueError("Training journal is ahead of resume checkpoint")
    else:
        resolved = {"study": "ASE-REPRO-01", "version": "1.1", "config": asdict(config),
                    "protocol_sha256": protocol_identity, "runner_sha256": sha256(__file__),
                    "contract": trainer.contract(), "dataset_path": str(args.dataset.resolve()),
                    "evaluation_threshold": panel["threshold"], "evaluation_interval": 32768,
                    "minimum_steps": 262144, "patience": 6, "significant_fraction": .02,
                    "motor_budget": None, "python": platform.python_version(),
                    "versions": {"torch": torch.__version__, "numpy": np.__version__, "mujoco": mujoco.__version__},
                    "cpu_affinity": sorted(os.sched_getaffinity(0)), "threads": torch.get_num_threads(),
                    "started_utc": datetime.now(timezone.utc).isoformat()}
        write(args.output/"protocol.json", resolved)
        (args.output/"protocol.snapshot.md").write_bytes(protocol_file.read_bytes())
        sources = args.output/"sources"
        sources.mkdir()
        for name in resolved["contract"]["sources"]:
            shutil.copyfile(Path("src/myo")/name, sources/name)
        shutil.copyfile(__file__, sources/Path(__file__).name)
        initial = evaluate(trainer, panel)
        append(args.output/"evaluations.jsonl", initial)
        monitor = {"best_rank": [initial["failures"], initial["metric"]], "best_steps": 0,
                   "anchor_rank": [initial["failures"], initial["metric"]], "stale": 0,
                   "success_count": 0, "elapsed_s": 0.}
        trainer.save(args.output/"best.pt", protocol_identity, monitor)
        write(args.output/"best_validation.json", initial)
        trainer.save(args.output/"last.pt", protocol_identity, monitor)
        print(json.dumps({k: v for k, v in initial.items() if k not in ("codes", "traces_qv")}), flush=True)
    started = time.monotonic()
    prior_elapsed = monitor["elapsed_s"]
    stop = None
    try:
        while stop is None:
            collected = time.monotonic()
            batch = trainer.collect()
            collected = time.monotonic()-collected
            updated = time.monotonic()
            metrics = trainer.update(batch)
            metrics.update(collect_seconds=collected, update_seconds=time.monotonic()-updated)
            append(args.output/"updates.jsonl", metrics)
            print(json.dumps(metrics), flush=True)
            if trainer.steps % 32768 == 0:
                result = evaluate(trainer, panel)
                append(args.output/"evaluations.jsonl", result)
                rank = [result["failures"], result["metric"]]
                anchor = monitor["anchor_rank"]
                progress = rank[0] < anchor[0] or (rank[0] == anchor[0] and rank[1] <= .98*anchor[1])
                if progress:
                    monitor["anchor_rank"], monitor["stale"] = rank, 0
                else:
                    monitor["stale"] += 1
                monitor["success_count"] = monitor["success_count"]+1 if result["success"] else 0
                monitor["elapsed_s"] = prior_elapsed+time.monotonic()-started
                if rank < monitor["best_rank"]:
                    monitor["best_rank"], monitor["best_steps"] = rank, trainer.steps
                    trainer.save(args.output/"best.pt", protocol_identity, monitor)
                    write(args.output/"best_validation.json", result)
                trainer.save(args.output/"last.pt", protocol_identity, monitor)
                write(args.output/"last_validation.json", result)
                print("EVALUATION "+json.dumps({k: v for k, v in result.items() if k not in ("codes", "traces_qv")}), flush=True)
                if monitor["success_count"] >= 2:
                    stop = "success"
                elif trainer.steps >= 262144 and monitor["stale"] >= 6:
                    stop = "motor_plateau"
    except KeyboardInterrupt:
        stop = "interrupted"
    except FloatingPointError as error:
        stop = "numerical_failure"
        write(args.output/"failure.json", {"steps": trainer.steps, "error": str(error)})
    monitor["elapsed_s"] = prior_elapsed+time.monotonic()-started
    trainer.save(args.output/"last.pt", protocol_identity, monitor)
    summary = {"stop_reason": stop, "steps": trainer.steps, "optimizer_updates": trainer.updates,
               "discriminator_updates": trainer.updates, "monitor": monitor,
               "final_evaluation_complete": False, "finished_utc": datetime.now(timezone.utc).isoformat()}
    write(args.output/"summary.json", summary)
    if stop in ("success", "motor_plateau"):
        # Opening the held-out test is a finalization step, after checkpoint selection.
        test = evaluation_panel(dataset, "test")
        for name in ("best", "last"):
            trainer.load(args.output/f"{name}.pt", protocol_identity)
            result = {"validation": evaluate(trainer, panel), "test": evaluate(trainer, test),
                      "sampled_validation": [evaluate(trainer, panel, sampled_seed=seed) for seed in range(801, 817)],
                      "sampled_test": [evaluate(trainer, test, sampled_seed=seed) for seed in range(801, 817)]}
            write(args.output/f"{name}_evaluation.json", result)
        summary["final_evaluation_complete"] = True
        write(args.output/"summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
