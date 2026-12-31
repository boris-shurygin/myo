"""Summarize recorded ASE metrics; no simulation or checkpoint modification."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_lines(path):
    return [json.loads(row) for row in path.read_text().splitlines()] if path.exists() else []


def compact(result):
    keys = ("steps", "metric", "failures", "cases", "precision", "coverage", "directions", "success",
            "center_displacement_std_m", "style_reward_mean", "skill_reward_mean")
    output = {key: result[key] for key in keys}
    traces = result["traces_qv"]
    accelerations = [np.diff(np.asarray(t)[:, 1])/.02 for t in traces if len(t) > 2]
    jerks = [np.diff(a)/.02 for a in accelerations if len(a) > 1]
    output["acceleration_rms_m_s2"] = float(np.sqrt(np.mean(np.concatenate(accelerations)**2))) if accelerations else None
    output["jerk_rms_proxy_m_s3"] = float(np.sqrt(np.mean(np.concatenate(jerks)**2))) if jerks else None
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/ase_repro/main"))
    args = parser.parse_args()
    root = args.root
    output = root/"report"
    output.mkdir(exist_ok=True)
    evaluations = read_lines(root/"evaluations.jsonl")
    updates = read_lines(root/"updates.jsonl")
    report = {"root": str(root.resolve()), "evaluations": [{k: v for k, v in row.items() if k not in ("codes", "traces_qv")} for row in evaluations],
              "optimizer_updates": updates[-1]["updates"] if updates else 0,
              "steps": updates[-1]["steps"] if updates else 0,
              "summary": json.loads((root/"summary.json").read_text()) if (root/"summary.json").exists() else None,
              "final": {}, "warnings": []}
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True, constrained_layout=True)
    if evaluations:
        steps = np.asarray([row["steps"] for row in evaluations])/1000
        axes[0].plot(steps, [row["metric"] for row in evaluations], "o-", label="M: ошибка распределения")
        axes[1].plot(steps, [row["precision"] for row in evaluations], "o-", label="Precision")
        axes[1].plot(steps, [row["coverage"] for row in evaluations], "o-", label="Coverage")
        axes[1].plot(steps, [row["failures"]/row["cases"] for row in evaluations], "o-", label="Физические срывы")
    if updates:
        steps = np.asarray([row["steps"] for row in updates])/1000
        for key, label in (("style_mean", "r_D"), ("skill_mean", "r_q"), ("reward_mean", "r lower")):
            axes[2].plot(steps, [row[key] for row in updates], label=label, alpha=.7)
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend()
    axes[-1].set_xlabel("Моторные переходы, тыс.")
    axes[0].set_ylabel("Нормированная дистанция")
    axes[1].set_ylabel("Доля")
    axes[2].set_ylabel("Награда")
    fig.suptitle("ASE-REPRO-01 · lower · одинаковая панель кодов/состояний")
    fig.savefig(output/"learning.png", dpi=150)
    fig.savefig(output/"learning.svg")
    plt.close(fig)
    for name in ("best", "last"):
        path = root/f"{name}_evaluation.json"
        if path.exists():
            final = json.loads(path.read_text())
            record = {split: compact(final[split]) for split in ("validation", "test")}
            for split in ("validation", "test"):
                samples = final[f"sampled_{split}"]
                record[f"sampled_{split}"] = {key: {"mean": float(np.mean([r[key] for r in samples])),
                                                           "std": float(np.std([r[key] for r in samples]))}
                                              for key in ("metric", "failures", "precision", "coverage", "center_displacement_std_m")}
            report["final"][name] = record
        else:
            path = root/f"{name}_validation.json"
            if not path.exists():
                continue
            final = {"validation": json.loads(path.read_text())}
        result = final["validation"]
        count = len(result["codes"])
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, constrained_layout=True)
        for col, start in enumerate((-.04, 0., .04)):
            for index in range(count):
                trace = np.asarray(result["traces_qv"][col*count+index])
                if not len(trace):
                    continue
                time = .02*np.arange(1, len(trace)+1)
                axes[0, col].plot(time, 1000*trace[:, 0], alpha=.6)
                axes[1, col].plot(time, 1000*trace[:, 1], alpha=.6)
            axes[0, col].set_title(f"Старт {start*1000:+.0f} мм · те же 16 разных z")
            axes[1, col].set_xlabel("Время, с")
        for ax in axes.flat:
            ax.grid(alpha=.25)
        axes[0, 0].set_ylabel("Положение, мм")
        axes[1, 0].set_ylabel("Скорость, мм/с")
        fig.suptitle(f"ASE · {name} · {result['steps']} переходов · средние команды")
        fig.savefig(output/f"{name}_codes.png", dpi=150)
        fig.savefig(output/f"{name}_codes.svg")
        plt.close(fig)
    report["continuations"] = {}
    for path in sorted(output.glob("continuation_*.json")):
        result = json.loads(path.read_text())
        report["continuations"][str(result["steps"])] = {
            key: value for key, value in result.items() if key != "traces_qv"}
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, constrained_layout=True)
        for col, start in enumerate((-.04, 0., .04)):
            for trace in result["traces_qv"][16*col:16*(col+1)]:
                trace = np.asarray(trace)
                if not len(trace):
                    continue
                time = .02*np.arange(1, len(trace)+1)
                axes[0, col].plot(time, 1000*trace[:, 0], alpha=.6)
                axes[1, col].plot(time, 1000*trace[:, 1], alpha=.6)
            axes[0, col].set_title(f"Старт {start*1000:+.0f} мм · те же 16 разных z")
            axes[1, col].set_xlabel("Время, с")
        for ax in axes.flat:
            ax.grid(alpha=.25)
            ax.axvline(1., color="black", linestyle=":", linewidth=1)
        axes[0, 0].set_ylabel("Положение, мм")
        axes[1, 0].set_ylabel("Скорость, мм/с")
        fig.suptitle(f"ASE · продолжение до 6 с · {result['steps']} переходов · без обновлений")
        fig.savefig(output/f"continuation_{result['steps']}_codes.png", dpi=150)
        fig.savefig(output/f"continuation_{result['steps']}_codes.svg")
        plt.close(fig)
    (output/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"steps": report["steps"], "final_checkpoints": list(report["final"]), "warnings": report["warnings"]}))


if __name__ == "__main__":
    main()
