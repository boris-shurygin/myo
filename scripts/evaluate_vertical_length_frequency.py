"""Evaluate one frozen small policy at three feedback periods, without PPO or noise."""
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from myo import vertical_length_size as small
from myo import vertical_length_frequency as probe
from myo.vertical_motion_ppo import parameter_hash


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n")


def main():
    torch.set_num_threads(1)
    root = Path("runs/muscle_length_size")
    gate = json.loads((root/"gate_result.json").read_text())
    if not gate["frequency_authorized"]:
        raise ValueError("Size gate did not authorize the frequency probe")
    checkpoint = root/"small20/fresh/best.zip"
    model, env, meta = small.load(checkpoint)
    data = env.dataset
    out = Path("runs/muscle_length_frequency")
    out.mkdir(exist_ok=False)
    sources = [Path(probe.__file__), Path(__file__), Path("docs/muscle-length-frequency-protocol.md")]
    summary = dict(protocol="MUSCLE-LENGTH-FREQUENCY-01 v1.0", status="running",
        checkpoint=str(checkpoint), checkpoint_sha256=small.sha256(checkpoint),
        policy_sha256=parameter_hash(model.policy), dataset_sha256=small.sha256(data),
        size_gate_sha256=small.sha256(root/"gate_result.json"), optimizer_updates=0,
        periods_s=[.02, .01, .005], goal_period_s=.02, sensor_velocity_window_s=.02,
        command_history_window_s=.08, command_history_bins=4, physics_dt_s=.001,
        transport_s=.04, activation_tau_s=.015, deactivation_tau_s=.05,
        source_sha256={str(p): small.sha256(p) for p in sources}, physical_steps=0, control_decisions=0,
        compatibility=[], panels={})
    write(out/"summary.json", summary)
    started = time.monotonic()
    for period in summary["periods_s"]:
        label = f"{round(period*1000)}ms"
        summary["panels"][label] = {}
        for split in ("validation", "train", "test"):
            panel = probe.evaluate(model, data, period, split)
            if period == .02:
                original = json.loads((checkpoint.parent/f"selected_{split}.json").read_text())
                for a, b in zip(original["cases"], panel["cases"], strict=True):
                    np.testing.assert_array_equal(a["samples"], b["samples"])
                    assert a["mse"] == b["mse"]
                    assert a["passed"] == b["passed"]
                summary["compatibility"].append(f"20ms exact {split}: trajectories/actions/M/pass, {len(panel['cases'])} cases")
            write(out/f"{label}_{split}.json", panel)
            summary["panels"][label][split] = {k: v for k, v in panel.items() if k != "cases"}
            summary["physical_steps"] += sum(len(c["fine_samples"])*round(period/.001) for c in panel["cases"])
            summary["control_decisions"] += sum(c["control_decisions"] for c in panel["cases"])
            write(out/"summary.json", summary)
            print(label, split, panel["successes"], panel["total"], panel["length_rmse_mm"], panel["velocity_rmse_mm_s"], flush=True)
    assert parameter_hash(model.policy) == summary["policy_sha256"]
    assert small.sha256(checkpoint) == meta["checkpoint_sha256"]
    summary.update(status="complete", elapsed_s=time.monotonic()-started,
                   unchanged_policy=True, unchanged_checkpoint=True)
    write(out/"summary.json", summary)
    report(out, summary)


def report(out, summary):
    lines = ["# Частота исполнения одной frozen policy", "",
             "Actor2×32, одни веса, deterministic mean, transport40мс. Нового PPO-обучения нет.", "",
             "| Период сети | Split | Pass | Failures | M | Длина, мм | Скорость, мм/с |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for label, panels in summary["panels"].items():
        for split, p in panels.items():
            lines.append(f"|{label}|{split}|{p['successes']}/{p['total']}|{p['failures']}|"
                         f"{p['mean_profile_mse']:.5f}|{p['length_rmse_mm']:.3f}|{p['velocity_rmse_mm_s']:.3f}|")
    lines += ["", "Задания и оценка остаются на20-мс сетке. Скорости измеряются за20мс,",
              "история80мс усредняется по четырём20-мс окнам. Весов/critic/noise updates нет.", "",
              "## Совпадение исходного режима", ""] + [f"- {s}" for s in summary["compatibility"]]
    panels = {label: json.loads((out/f"{label}_test.json").read_text()) for label in summary["panels"]}
    for start in (0, 120):
        fig, axes = plt.subplots(4, 4, figsize=(14, 10), sharex=True)
        fig.subplots_adjust(left=.07, right=.985, bottom=.07, top=.92, wspace=.28, hspace=.30)
        cases = [c for c in panels["20ms"]["cases"] if c["start_frame"] == start]
        for col, case in enumerate(cases):
            base = np.asarray(case["samples"])
            axes[0, col].set_title(case["family"])
            for row, (actual, target, label_y) in enumerate(((1, 5, "Верхняя длина, мм"),
                  (2, 6, "Нижняя длина, мм"), (3, 7, "Верхняя скорость, мм/с"), (4, 8, "Нижняя скорость, мм/с"))):
                ax = axes[row, col]
                for label, panel in panels.items():
                    other = next(c for c in panel["cases"] if c["name"] == case["name"] and c["start_frame"] == start)
                    a = np.asarray(other["samples"])
                    ax.plot(a[:, 0]-base[0, 0]+.02, 1000*a[:, actual], label=label)
                ax.plot(base[:, 0]-base[0, 0]+.02, 1000*base[:, target], "k--", lw=1.5, label="Эталон")
                if col == 0: ax.set_ylabel(label_y)
                if row == 3: ax.set_xlabel("Время, с")
                ax.grid(alpha=.2)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"Одна frozen policy: 20/10/5мс, test от {start*.02:g}с; общая сетка метрик20мс")
        for suffix in ("png", "svg"): fig.savefig(out/f"test_start_{start}.{suffix}", dpi=150)
        plt.close(fig)
        lines += ["", f"![Траектории от {start*.02:g}с](test_start_{start}.png)"]
    lines += ["", "## Отдельные test-случаи", "", "| Семейство | Начало, с | 20мс M/pass | 10мс M/pass | 5мс M/pass |",
              "|---|---:|---:|---:|---:|"]
    for case in panels["20ms"]["cases"]:
        cells=[]
        for panel in panels.values():
            c=next(c for c in panel["cases"] if c["name"]==case["name"] and c["start_frame"]==case["start_frame"])
            cells.append(f"{c['mse']:.5f}/{c['passed']}")
        lines.append(f"|{case['family']}|{case['start_frame']*.02:g}|"+"|".join(cells)+"|")
    (out/"README.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
