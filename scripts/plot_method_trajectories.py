"""Plot recorded evaluations only; never load policies or run a simulator."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
COLORS = ["#2675b8", "#e18525", "#26996a", "#a357ad"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/method_trajectory_comparison")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sources, selections, figures, rows = {}, {}, [], []
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})

    def source(name):
        path = ROOT / name
        sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    def read(name):
        return json.loads(source(name).read_text())

    def save(fig, name, title, note):
        for ax in fig.axes:
            ax.grid(alpha=.22)
        fig.suptitle(title, fontsize=15)
        fig.text(.5, .012, note, ha="center", fontsize=9)
        fig.tight_layout(rect=(0, .04, 1, .90))
        for suffix in ("png", "svg"):
            fig.savefig(out / f"{name}.{suffix}", dpi=155)
        plt.close(fig)
        figures.append({"name": name, "title": title, "note": note})

    def record(method, case, a, acceleration=False):
        for sample in a:
            if acceleration:
                t, actual, target, q, v = sample[:5]
                rows.append([method, case, t, t + .02, q, v, "", "", actual, target])
            else:
                t, q, v, qr, vr = sample[:5]
                rows.append([method, case, t, t, q, v, qr, vr, "", ""])

    lower_paths = [
        ("CALM: 10 эталонов", "runs/calm_incremental/control/control10/best_evaluation.json"),
        ("CALM: 50, исторический", "runs/calm_aggregate/seed0/selected_evaluation.json"),
        ("CALM: 50, блок 1024", "runs/calm_full_batch/control/best_evaluation.json"),
        ("CALM: 50, блок 5120", "runs/calm_full_batch/covered/best_evaluation.json"),
    ]
    lower = []
    for label, path in lower_paths:
        d = read(path)
        cases = d.get("panels", d)["test"]["cases"]
        lower.append((label, {c["skill"]["name"]: c for c in cases}))
    names = list(lower[0][1])  # Entire pre-existing ten-skill panel, not best/worst selection.
    selections["lower"] = {"split": "test", "names": names,
                           "selection": "All ten skills of the previous control10 panel."}
    for page in range(2):
        fig, axes = plt.subplots(2, 5, figsize=(16, 6.7), sharex=True)
        for col, name in enumerate(names[5 * page:5 * page + 5]):
            base = lower[0][1][name]
            a0 = np.asarray(base["samples"])
            family = {"hold": "Удержание", "move": "Перемещение", "brake": "Торможение"}[base["skill"]["family"]]
            axes[0, col].set_title(f"{family}\n{name.removeprefix('test_')}")
            for label, cases in lower:
                c = cases[name]
                assert c["skill"] == base["skill"], (label, name, "different task")
                a = np.asarray(c["samples"])
                np.testing.assert_allclose(a[:, [0, 3, 4]], a0[:, [0, 3, 4]], rtol=0, atol=1e-12)
                record(label, name, a)
            for row, (actual, target, unit) in enumerate(((1, 3, "Положение, мм"), (2, 4, "Скорость, мм/с"))):
                ax = axes[row, col]
                for index, (label, cases) in enumerate(lower):
                    a = np.asarray(cases[name]["samples"])
                    ax.plot(a[:, 0], a[:, actual] * 1000, color=COLORS[index], lw=1.6, label=label)
                ax.plot(a0[:, 0], a0[:, target] * 1000, "k--", lw=2, label="Эталон", zorder=10)
                if col == 0:
                    ax.set_ylabel(unit)
                if row == 1:
                    ax.set_xlabel("Время, с")
        h, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, labels, loc="upper center", bbox_to_anchor=(.5, .935), ncol=5, fontsize=9)
        save(fig, f"lower_common_{page + 1}", f"Нижний контроллер: общие эталоны, test — часть {page + 1}/2",
             "Сохранённые исполнения средними командами. Своё лучшее по validation состояние каждой модели; без сдвига времени.")

    # Upper policies trained with two different fixed repertoires, identical tasks.
    upper = [("Нижний: 9 эталонов", read("runs/calm_aggregate/upper_study/original9/selected_evaluation.json")["test"]["cases"]),
             ("Нижний: 50 эталонов", read("runs/calm_aggregate/upper_study/expanded50/selected_evaluation.json")["test"]["cases"])]
    for page, indices in (("holds", range(4)), ("moves", range(4, 8))):
        fig, axes = plt.subplots(2, 4, figsize=(14, 6.5), sharex=True)
        for col, index in enumerate(indices):
            base = upper[0][1][index]
            a0 = np.asarray(base["samples"])
            task = base["task"]
            axes[0, col].set_title(f"{task['start_m'] * 1000:g} → {task['end_m'] * 1000:g} мм")
            for j, (label, cases) in enumerate(upper):
                c = cases[index]
                assert c["task"] == task
                a = np.asarray(c["samples"])
                np.testing.assert_allclose(a[:, [0, 3, 4]], a0[:, [0, 3, 4]], rtol=0, atol=1e-12)
                record(label, task["name"], a)
                for row, actual in enumerate((1, 2)):
                    axes[row, col].plot(a[:, 0], a[:, actual] * 1000, color=COLORS[j], label=label)
            for row, target in enumerate((3, 4)):
                axes[row, col].plot(a0[:, 0], a0[:, target] * 1000, "k--", lw=2, label="Цель", zorder=10)
                if row == 1:
                    axes[row, col].set_xlabel("Время, с")
        axes[0, 0].set_ylabel("Положение, мм")
        axes[1, 0].set_ylabel("Скорость, мм/с")
        h, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, labels, loc="upper center", bbox_to_anchor=(.5, .94), ncol=3)
        save(fig, f"upper_{page}", "Вся иерархия CALM: одинаковые задачи верхнего уровня, test",
             "Это заданные цели верхнего, а не траектории, закреплённые за одним кодом нижнего. Средние команды.")
    selections["upper"] = "All eight test tasks; original9 versus expanded50, selected checkpoints."

    panel = read("runs/ase_vertical/velocity_calibration_seed0/final_test.json")["normal"]
    dynamic = panel["cases"][16:20]
    assert [c["task"]["family"] for c in dynamic] == ["oscillate", "fast_up", "slow_up", "sine"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.5), sharex=True)
    for col, (title, c) in enumerate(zip(("Осцилляция", "Быстрый подъём", "Медленный подъём", "Синусоида"), dynamic)):
        a = np.asarray(c["samples"])
        record("Иерархия без D + калибровка", c["task"]["name"], a)
        axes[0, col].set_title(title)
        for row, (actual, target) in enumerate(((1, 3), (2, 4))):
            axes[row, col].plot(a[:, 0], a[:, actual] * 1000, color=COLORS[0], label="Исполнение")
            axes[row, col].plot(a[:, 0], a[:, target] * 1000, "k--", lw=2, label="Цель", zorder=10)
            if row == 1:
                axes[row, col].set_xlabel("Время, с")
    axes[0, 0].set_ylabel("Положение, мм")
    axes[1, 0].set_ylabel("Скорость, мм/с")
    h, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, labels, loc="upper center", bbox_to_anchor=(.5, .94), ncol=2)
    save(fig, "tracking_without_d", "Историческая иерархия без D: все четыре циклические test-задачи",
         "PPO и последующая калибровка одного столбца весов actor по train. Это не результат одного PPO без калибровки.")
    selections["without_d"] = [c["task"]["name"] for c in dynamic]

    acc = read("runs/direct_acceleration_style/ADS01-L1/selected_validation.json")
    profiles = [c for c in acc["cases"] if c["context"] == [0., 0., 1.]]
    assert len(profiles) == 9
    selections["acceleration"] = {"split": "validation", "context": [0., 0., 1.],
                                 "names": [c["skill"] for c in profiles]}
    fig, axes = plt.subplots(3, 3, figsize=(13, 9.5))
    for ax, c in zip(axes.flat, profiles):
        a = np.asarray(c["samples"])
        record("PPO: прямая ошибка ускорения", c["skill"], a, acceleration=True)
        ax.plot(a[:, 0] * 1000, a[:, 1], color=COLORS[0], label="Исполнение")
        ax.plot(a[:, 0] * 1000, a[:, 2], "k--", lw=2, label="Целевое ускорение", zorder=10)
        ax.axvspan(0, 100, color="gray", alpha=.12)
        ax.set(title=c["skill"].removeprefix("train_"), xlabel="Начало интервала, мс", ylabel="Ускорение, м/с²")
    h, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, labels, loc="upper center", bbox_to_anchor=(.5, .95), ncol=2)
    save(fig, "acceleration_profiles", "PPO по прямой ошибке ускорений: все 9 профилей, validation",
         "Начало: q=v=0, темп 1. Каждая точка — среднее ускорение за 20 мс; серые первые 100 мс не оценивались.")

    # ASE has no one-to-one pairing of random latent codes and reference clips.
    import torch
    torch.set_num_threads(1)
    bundle = torch.load(source("runs/ase_repro/motions.pt"), weights_only=False, map_location="cpu")
    dt = bundle["physical_contract"]["control_dt_s"]
    assert dt == .02
    continued = read("runs/ase_repro/reference/report/continuation_393216.json")
    evaluation = read("runs/ase_repro/reference/best_evaluation.json")
    assert continued["prefix_exact"] and continued["updates"] == 0
    mean = np.asarray(continued["traces_qv"])[16:32]
    noisy = np.asarray(evaluation["sampled_test"][0]["traces_qv"])[16:32]
    assert continued["steps"] == evaluation["test"]["steps"]
    np.testing.assert_array_equal(mean[:, :50], np.asarray(evaluation["test"]["traces_qv"])[16:32])
    seed = evaluation["sampled_test"][0]["sampled_seed"]
    assert seed == 801
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    codecolors = plt.cm.turbo(np.linspace(.05, .95, 16))
    for clip, color in zip(bundle["records"]["test"], COLORS):
        a = np.asarray(clip["pairs"])[:301]
        t = np.arange(len(a)) * dt
        for row in (0, 1):
            axes[row, 0].plot(t, a[:, row] * 1000, color=color, label=clip["family"])
        for time, (q, v) in zip(t, a):
            rows.append(["ASE: запись " + clip["family"], "test version 5", time, time, q, v, "", "", "", ""])
    for col, traces in ((1, mean), (2, noisy)):
        for code, a in enumerate(traces):
            t = np.arange(1, len(a) + 1) * dt
            for row in (0, 1):
                axes[row, col].plot(t, a[:, row] * 1000, color=codecolors[code], lw=1.2, alpha=.9)
            for time, (q, v) in zip(t, a):
                rows.append([f"ASE: {'mean' if col == 1 else 'sampled 801'}", f"code {code + 1}", time, time, q, v, "", "", "", ""])
    axes[0, 0].set_title("Три записанных эталона (test), 6 с")
    axes[0, 1].set_title("16 постоянных кодов: средние команды, 6 с")
    axes[0, 2].set_title("Те же коды: моторный шум, 1 с; seed 801")
    for row in (0, 1):
        limits = [ax.get_ylim() for ax in axes[row]]
        bounds = min(x[0] for x in limits), max(x[1] for x in limits)
        for ax in axes[row]:
            ax.set_ylim(bounds)
    for col in range(3):
        axes[1, col].set_xlabel("Время, с")
    axes[0, 0].set_ylabel("Положение, мм")
    axes[1, 0].set_ylabel("Скорость, мм/с")
    axes[0, 0].legend(fontsize=9, loc="upper right")
    save(fig, "ase_repertoire", "ASE: записанные движения и полученный репертуар — best 393216",
         "Старт q=v=0. Кодам не назначался эталон: столбцы показывают наборы движений, а не попарное выполнение задания.")
    selections["ase"] = {"checkpoint_steps": continued["steps"], "start_q_m": 0., "start_v_m_s": 0.,
                         "codes": "all 16 pre-existing evaluation codes, in original order",
                         "sampled_seed": seed, "reference": "all 3 test clips, first 6 s, no alignment"}

    with (out / "trajectories.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "case", "interval_start_or_sample_time_s", "state_time_s",
                         "q_m", "v_m_s", "reference_q_m", "reference_v_m_s",
                         "interval_mean_a_m_s2", "reference_a_m_s2"])
        writer.writerows(rows)
    # Ensure this report did not alter inputs, and record exact provenance.
    for name, digest in sources.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
    manifest = {"sources_sha256": sources, "selections": selections, "figures": figures,
                "new_physical_transitions": 0, "weight_updates": 0, "input_hashes_unchanged": True,
                "alignment": "Original timestamps; no shift, smoothing, rescaling of time or best-code matching.",
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    lines = ["# Сравнение сохранённых траекторий", "", "Пунктир — эталон/цель, цвет — физическое исполнение.",
             "Все пары CALM проверены на совпадение задачи, времён и эталонных q/v.",
             "Показаны все 10 общих навыков, все 8 задач верхнего, все 4 циклические задачи и все 9 профилей ускорений.",
             "ASE не задаёт соответствие код–эталон; показаны все 16 кодов из нулевого старта.",
             "Это сравнение сохранённых результатов разных исследований, не контролируемый A/B всех алгоритмов.", "",
             "Файлы: [CSV в SI](trajectories.csv), [источники и SHA-256](manifest.json).", ""]
    for entry in figures:
        name = entry["name"]
        lines += [f"## {entry['title']}", "", entry["note"], "", f"![{entry['title']}]({name}.png)",
                  "", f"[Векторная версия]({name}.svg)", ""]
    (out / "README.md").write_text("\n".join(lines))
    print(json.dumps({"figures": len(figures), "csv_rows": len(rows), "sources": len(sources),
                      "checks": "matched targets/times, ASE prefix, all input hashes unchanged",
                      "output": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
