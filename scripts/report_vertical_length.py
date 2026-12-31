"""Read-only figures and summary of the muscle-length PPO study."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(root):
    out = root/"report"
    out.mkdir(exist_ok=True)
    read = lambda name: json.loads((root/name).read_text())
    summary = read("summary.json")
    initial = read("initial_evaluation.json")
    history = summary["history"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, key, label in zip(axes.flat, ("m", "successes", "length_rmse_mm", "velocity_rmse_mm_s"),
                              ("M: длина + скорость", "Пройдено dev-случаев", "RMSE длины, мм", "RMSE скорости, мм/с")):
        value = initial["mean_profile_mse"] if key == "m" else initial[key]
        ax.plot([0]+[r["steps"] for r in history], [value]+[r[key] for r in history], marker=".")
        for event in summary["events"]:
            if event["kind"] == "phase":
                ax.axvline(event["steps"], color="gray", alpha=.3, lw=1)
        ax.set(xlabel="Обучающие переходы", ylabel=label)
        ax.grid(alpha=.2)
    fig.suptitle(f"PPO: целевые длины/скорости → возбуждения; {summary['stop_reason']}")
    for suffix in ("png", "svg"):
        fig.savefig(out/f"learning.{suffix}", dpi=150)
    plt.close(fig)
    panels = {label: read(f"{label}_test.json") for label in ("selected", "last")}
    for start in (0, 120):
        cases = [c for c in panels["selected"]["cases"] if c["start_frame"] == start]
        fig, axes = plt.subplots(4, 4, figsize=(14, 11), sharex=True, layout="constrained")
        for col, case in enumerate(cases):
            a = np.asarray(case["samples"])
            t = a[:, 0]-a[0, 0]+.02
            axes[0, col].set_title(case["family"])
            for row, (actual, target, ylabel) in enumerate(((1, 5, "Верхняя: длина, мм"),
                    (2, 6, "Нижняя: длина, мм"), (3, 7, "Верхняя: скорость, мм/с"),
                    (4, 8, "Нижняя: скорость, мм/с"))):
                ax = axes[row, col]
                ax.plot(t, a[:, actual]*1000, color="#2475b5", label="Best по dev")
                other = next(c for c in panels["last"]["cases"] if c["name"] == case["name"] and c["start_frame"] == start)
                b = np.asarray(other["samples"])
                ax.plot(b[:, 0]-b[0, 0]+.02, b[:, actual]*1000, color="#e28c28", alpha=.65, label="Last")
                ax.plot(t, a[:, target]*1000, "k--", lw=1.6, label="Эталон")
                if col == 0:
                    ax.set_ylabel(ylabel)
                if row == 3:
                    ax.set_xlabel("Время исполнения, с")
                ax.grid(alpha=.2)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"Отложенный test: обе мышцы; начало reference {start*.02:g} с; без сдвига времени")
        for suffix in ("png", "svg"):
            fig.savefig(out/f"test_start_{start}.{suffix}", dpi=150)
        plt.close(fig)
    lines = ["# Результат MUSCLE-LENGTH-PPO-01", "",
             f"Остановка: `{summary['stop_reason']}`, переходов{summary['trained_steps']}; best{summary['best_steps']}.", "",
             "| Модель | Split | Pass | Failures | M | Длина RMSE, мм | Скорость RMSE, мм/с |",
             "|---|---|---:|---:|---:|---:|---:|"]
    sampled_notes = []
    for label in ("selected", "last"):
        for split in ("train", "validation", "test"):
            panel = read(f"{label}_{split}.json")
            lines.append(f"|{label}|{split}|{panel['successes']}/{panel['total']}|{panel['failures']}|"
                         f"{panel['mean_profile_mse']:.5f}|{panel['length_rmse_mm']:.3f}|{panel['velocity_rmse_mm_s']:.3f}|")
        sampled = read(f"{label}_sampled.json")
        counts = [sum(c["passed"] for c in sampled["cases"] if c["seed"] == seed) for seed in sampled["seeds"]]
        sampled_notes += ["", f"{label}, sampled seeds801…816: pass{np.mean(counts):.2f}±{np.std(counts):.2f}/8; "
                         f"M{sampled['mean_profile_mse']:.5f}, failures{sampled['failures']}.", ""]
    lines += sampled_notes + ["", "![Обучение](learning.png)", "", "![Test от начала](test_start_0.png)", "",
              "![Test от середины](test_start_120.png)", "",
              "Длины относятся к волокнам, скорости усреднены за20мс. Нет выравнивания/сглаживания. "
              "Начальные состояния восстановлены из физических записей; это не проверка всех произвольных целей и возмущений."]
    lines += ["", "## Отдельные test-случаи выбранной модели", "",
              "| Семейство | Начало, с | Длина верхней/нижней, мм | Скорость верхней/нижней, мм/с | Pass |",
              "|---|---:|---:|---:|---|"]
    for case in panels["selected"]["cases"]:
        length = "/".join(f"{1000*x:.2f}" for x in case["length_rmse_m"])
        velocity = "/".join(f"{1000*x:.2f}" for x in case["velocity_rmse_m_s"])
        lines.append(f"|{case['family']}|{case['start_frame']*.02:g}|{length}|{velocity}|{case['passed']}|")
    lines += ["", "## Физическая телеметрия test", "",
              "Средние по всем кадрам; команды, активации и силы остаются разными величинами.", "",
              "| Модель | Возбуждение верх/низ | Активация верх/низ | Сила верх/низ, Н |",
              "|---|---:|---:|---:|"]
    bias_notes = []
    for label, panel in panels.items():
        trace = np.concatenate([np.asarray(c["samples"]) for c in panel["cases"]])
        values = ["/".join(f"{x:.3f}" for x in trace[:, sl].mean(axis=0))
                  for sl in (slice(9, 11), slice(11, 13), slice(13, 15))]
        lines.append(f"|{label}|"+"|".join(values)+"|")
        error = (trace[:, 1:3]-trace[:, 5:7])*1000
        bias_notes += ["", f"{label}: среднее смещение длины верх/низ "
                  f"{error[:, 0].mean():.3f}/{error[:, 1].mean():.3f} мм; "
                  f"стандартное отклонение ошибки "
                  f"{error[:, 0].std():.3f}/{error[:, 1].std():.3f} мм.", ""]
    lines += bias_notes
    (out/"README.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines[:14]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/muscle_length_ppo/ML01-fresh"))
    main(parser.parse_args().root)
