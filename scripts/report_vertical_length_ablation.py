"""Read-only figures and summary of the muscle-length PPO study."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def detail(root):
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
        if key != "successes":
            ax.set_yscale("log")
        ax.grid(alpha=.2)
    fig.suptitle(f"{summary['condition']}: PPO по длинам/скоростям; {summary['stop_reason']}")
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
        fig.suptitle(f"{summary['condition']}: test обеих мышц; начало reference {start*.02:g} с; без сдвига времени")
        for suffix in ("png", "svg"):
            fig.savefig(out/f"test_start_{start}.{suffix}", dpi=150)
        plt.close(fig)
    lines = [f"# MUSCLE-LENGTH-ABLATION-01: {summary['condition']}", "",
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


def main():
    import torch
    root = Path("runs/muscle_length_ablation")
    roots = {"full40": Path("runs/muscle_length_ppo/ML01-fresh")}
    roots.update({name: root/name/"fresh" for name in ("rigid40", "elastic0", "elastic10")})
    summaries = {name: json.loads((path/"summary.json").read_text()) for name, path in roots.items()}
    assert all(s["status"] == "complete" for s in summaries.values())
    for name in ("rigid40", "elastic0", "elastic10"):
        detail(roots[name])
    out = root/"report"
    out.mkdir(exist_ok=True)
    labels = {"full40": "Упругость, 40 мс", "rigid40": "Без упругости, 40 мс",
              "elastic0": "Упругость, 0 мс", "elastic10": "Упругость, 10 мс"}
    for filename, limit in (("learning_comparison", None), ("early_comparison", 65536)):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.subplots_adjust(left=.09, right=.985, bottom=.075, top=.93, wspace=.25, hspace=.30)
        for name, path in roots.items():
            initial = json.loads((path/"initial_evaluation.json").read_text())
            history = summaries[name]["history"]
            for ax, key, title in zip(axes.flat, ("m", "successes", "length_rmse_mm", "velocity_rmse_mm_s"),
                                     ("M (ниже лучше)", "Dev пройдено из 8", "Длина RMSE, мм", "Скорость RMSE, мм/с")):
                value = initial["mean_profile_mse"] if key == "m" else initial[key]
                ax.plot([0]+[r["steps"] for r in history], [value]+[r[key] for r in history], label=labels[name])
                ax.set(xlabel="Обучающие переходы", ylabel=title)
                ax.grid(alpha=.2)
        axes[0, 0].set_yscale("log")
        axes[1, 0].set_yscale("log")
        axes[1, 1].set_yscale("log")
        axes[0, 0].legend(fontsize=8)
        fig.suptitle("PPO по длинам/скоростям: независимые физические абляции, seed0")
        if limit is not None:
            for ax in axes.flat:
                ax.set_xlim(0, limit)
            fig.suptitle("Первые 65536 переходов: кривые заканчиваются там, где остановлено обучение")
        for suffix in ("png", "svg"):
            fig.savefig(out/f"{filename}.{suffix}", dpi=150)
        plt.close(fig)
    lines = ["# Сравнение физических абляций", "",
             "Сети, PPO, reward/gate и генератор заданий одинаковы; labels записаны в каждой физике отдельно.", "",
             "| Условие | Stop | Переходы | Первые dev8/8 | Подтверждение | Best | Время main, мин |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for name, s in summaries.items():
        first = next((r["steps"] for r in s["history"] if r["successes"] == 8), None)
        confirmed = s["trained_steps"] if s["stop_reason"] == "success" else None
        lines.append(f"|{name}|{s['stop_reason']}|{s['trained_steps']}|{first or '—'}|{confirmed or '—'}|{s['best_steps']}|{s['elapsed_s']/60:.2f}|")
    lines += ["", "Sampled использует k выбранного checkpoint: остановки в разных стадиях могут дать разную ширину шума.", "",
              "| Условие | Train | Dev | Test | Test M | Длина, мм | Скорость, мм/с | Sampled test | k |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, path in roots.items():
        panels = {split: json.loads((path/f"selected_{split}.json").read_text()) for split in ("train", "validation", "test")}
        sampled = json.loads((path/"selected_sampled.json").read_text())
        p = panels["test"]
        cells = [f"{v['successes']}/{v['total']}" for v in panels.values()]
        chosen = next(row for row in summaries[name]["history"] if row["steps"] == summaries[name]["best_steps"])
        lines.append(f"|{name}|"+"|".join(cells)+f"|{p['mean_profile_mse']:.5f}|{p['length_rmse_mm']:.3f}|{p['velocity_rmse_mm_s']:.3f}|{sampled['successes']}/{sampled['total']}|{chosen['k']:g}|")
    lines += ["", "## Последняя модель и выбор по dev", "",
              "Test last — диагностика; модель не перевыбиралась задним числом по test.", "",
              "| Условие | Test best | Test last | Длина last, мм | Скорость last, мм/с | Sampled last |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, path in roots.items():
        best = json.loads((path/"selected_test.json").read_text())
        last = json.loads((path/"last_test.json").read_text())
        sampled = json.loads((path/"last_sampled.json").read_text())
        lines.append(f"|{name}|{best['successes']}/8|{last['successes']}/8|{last['length_rmse_mm']:.3f}|{last['velocity_rmse_mm_s']:.3f}|{sampled['successes']}/{sampled['total']}|")
    lines += ["", "## Общие бюджетные срезы", "",
              "Best здесь не подставляется: сравниваются реальные mean evaluations на данном числе переходов.", "",
              "| Переходы | full40 M / pass | rigid40 M / pass | elastic0 M / pass | elastic10 M / pass |",
              "|---:|---:|---:|---:|---:|"]
    # Keep useful pairwise cuts after the earliest run stopped; never invent values.
    histories = {name: {r["steps"]: r for r in s["history"]} for name, s in summaries.items()}
    cuts = set.union(*(set(history) for name, history in histories.items() if name != "full40"))
    cuts.update((32768, 65536, 98304, 131072))
    for steps in sorted(cuts):
        cells = []
        for history in histories.values():
            row = history.get(steps)
            cells.append(f"{row['m']:.5f} / {row['successes']}" if row else "—")
        lines.append(f"|{steps}|"+"|".join(cells)+"|")
    lines += ["", "## Сравнение native-целей", "",
              "По всем20 записям. q-RMSE относительно full40 показывает отличие самих физических labels.", "",
              "| Условие | q min/max, мм | q-RMSE vs full40, мм | Размах волокон min/max, мм | RMS скорости волокон, мм/с |",
              "|---|---:|---:|---:|---:|"]
    datasets = {name: torch.load(root/name/"dataset.pt", weights_only=False) for name in roots}
    full = datasets["full40"]
    for name, bundle in datasets.items():
        clips = [c for rows in bundle["records"].values() for c in rows]
        baseline = [c for rows in full["records"].values() for c in rows]
        arrays = [np.asarray(c["samples"]) for c in clips]
        q = np.concatenate([a[:, 5] for a in arrays])*1000
        delta = np.concatenate([a[:, 5]-b["samples"][:, 5] for a, b in zip(arrays, baseline)])
        ranges = np.concatenate([np.ptp(a[:, 1:3], axis=0)*1000 for a in arrays])
        v = np.concatenate([a[:, 3:5] for a in arrays])
        lines.append(f"|{name}|{q.min():.2f}/{q.max():.2f}|{np.sqrt(np.mean(delta**2))*1000:.3f}|{ranges.min():.2f}/{ranges.max():.2f}|{np.sqrt(np.mean(v**2))*1000:.3f}|")
    lines += ["", "![Обучение](learning_comparison.png)", "",
              "![Первые65536](early_comparison.png)", "",
              "Baseline переиспользован только после битового compatibility audit native данных и PPO update.", "",
              "Скорость по одному seed и разным физически допустимым targets не является универсальной оценкой sample complexity."]
    (out/"README.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines[:19]))


if __name__ == "__main__":
    main()


