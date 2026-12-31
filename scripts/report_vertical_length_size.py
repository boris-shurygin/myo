"""Read-only actor-size comparison and the preregistered frequency gate."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from myo import vertical_length_size as e
from report_vertical_length_ablation import detail


def read(path):
    return json.loads(Path(path).read_text())


def main():
    root = Path("runs/muscle_length_size")
    gate = read(root/"comparison_gate.json")
    baseline = Path(gate["baseline"])
    small = root/"small20/fresh"
    summary = read(small/"summary.json")
    if summary["status"] != "complete":
        raise ValueError("Report requires a finished study")
    assert e.sha256(baseline/"best.zip") == gate["baseline_checkpoint_sha256"]
    assert e.sha256(baseline/"selected_validation.json") == gate["baseline_validation_sha256"]
    assert e.sha256(baseline/"selected_train.json") == gate["baseline_train_sha256"]
    assert e.sha256("runs/muscle_length_ppo/dataset.pt") == gate["data_sha256"]
    panels = {split: read(small/f"selected_{split}.json") for split in ("train", "validation")}
    t = gate["thresholds"]
    checks = dict(no_failures=all(p["failures"] == 0 for p in panels.values()),
        validation_pass=panels["validation"]["successes"] >= t["validation_min_successes"],
        validation_m=panels["validation"]["mean_profile_mse"] <= t["validation_max_m"],
        train_pass=panels["train"]["successes"] >= t["train_min_successes"],
        train_m=panels["train"]["mean_profile_mse"] <= t["train_max_m"])
    result = dict(protocol="MUSCLE-LENGTH-SIZE-01 v1.0", checks=checks,
                  frequency_authorized=all(checks.values()), test_used_for_gate=False,
                  gate_sha256=e.sha256(root/"comparison_gate.json"), best_steps=summary["best_steps"],
                  source_panels={split: e.sha256(small/f"selected_{split}.json") for split in panels})
    (root/"gate_result.json").write_text(json.dumps(result, indent=2)+"\n")
    detail(small)
    report = small/"report/README.md"
    report.write_text(report.read_text().replace("MUSCLE-LENGTH-ABLATION-01", "MUSCLE-LENGTH-SIZE-01"))
    out = root/"report"; out.mkdir(exist_ok=True)
    roots = {"4×128 actor": baseline, "2×32 actor": small}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.subplots_adjust(left=.09, right=.985, bottom=.08, top=.93, wspace=.28, hspace=.30)
    for label, path in roots.items():
        s, initial = read(path/"summary.json"), read(path/"initial_evaluation.json")
        for ax, key, title in zip(axes.flat, ("m", "successes", "length_rmse_mm", "velocity_rmse_mm_s"),
                                  ("Dev M", "Dev pass /8", "Длина RMSE, мм", "Скорость RMSE, мм/с")):
            value = initial["mean_profile_mse"] if key == "m" else initial[key]
            ax.plot([0]+[r["steps"] for r in s["history"]], [value]+[r[key] for r in s["history"]], label=label)
            ax.set(xlabel="Переходы PPO, control20мс", ylabel=title)
            ax.grid(alpha=.2)
            if key != "successes": ax.set_yscale("log")
    axes[0, 0].legend()
    fig.suptitle("Размер actor: critic4×128, full40, одинаковые данные/протокол, seed0")
    for suffix in ("png", "svg"): fig.savefig(out/f"learning_comparison.{suffix}", dpi=150)
    plt.close(fig)
    lines = ["# Сравнение размера актора", "", "Полная физика40мс, control20мс, critic4×128; один seed.", "",
             "| Actor | Stop | Переходы | Best | Время main, мин |",
             "|---|---|---:|---:|---:|"]
    for label, path in roots.items():
        s = read(path/"summary.json")
        lines.append(f"|{label}|{s['stop_reason']}|{s['trained_steps']}|{s['best_steps']}|{s['elapsed_s']/60:.2f}|")
    lines += ["", "| Actor | Checkpoint | Split | Pass | Failures | M | Длина, мм | Скорость, мм/с |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for label, path in roots.items():
        for checkpoint in ("selected", "last"):
            for split in ("train", "validation", "test"):
                p = read(path/f"{checkpoint}_{split}.json")
                lines.append(f"|{label}|{checkpoint}|{split}|{p['successes']}/{p['total']}|{p['failures']}|"
                             f"{p['mean_profile_mse']:.5f}|{p['length_rmse_mm']:.3f}|{p['velocity_rmse_mm_s']:.3f}|")
    lines += ["", "Best выбран по dev, last приведён отдельно; test не перевыбирает модель.", "",
              "## Порог перехода к частоте", "", f"Пройден: **{result['frequency_authorized']}**.", ""]
    lines += [f"- {key}: {value}" for key, value in checks.items()]
    lines += ["", "## Общие фактические срезы", "", "| Переходы | 4×128 M/pass | 2×32 M/pass |", "|---:|---:|---:|"]
    histories = [{r["steps"]: r for r in read(path/"summary.json")["history"]} for path in roots.values()]
    common = set(histories[0]) & set(histories[1])
    for step in sorted(common):
        cells = [f"{h[step]['m']:.5f}/{h[step]['successes']}" for h in histories]
        lines.append(f"|{step}|"+"|".join(cells)+"|")
    lines += ["", "![Обучение](learning_comparison.png)", "",
              "[Траектории обеих мышц](../small20/fresh/report/README.md)", ""]
    (out/"README.md").write_text("\n".join(lines))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
