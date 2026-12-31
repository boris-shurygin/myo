"""Read-only chronology of MD01 regressions from saved evaluation panels."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT = Path("runs/motion_similarity_discovery/MD01")
NAMES = ("hold", "up", "down", "fast_up", "fast_down")


def read_lines(name):
    return [json.loads(line) for line in (OUT / name).read_text().splitlines()]


def case_id(case):
    return f"{case['split']}:{case['skill']}:{case['context']}"


def main():
    panels = read_lines("evaluations.jsonl")
    monitors = {row["steps"]: row for row in read_lines("monitor.jsonl")}
    updates = read_lines("updates.jsonl")
    # Recompute the published physical acceptance without loading or fitting a policy.
    for panel in panels:
        assert len({case_id(c) for c in panel["cases"]}) == 25
        for case in panel["cases"]:
            trace = np.asarray(case["samples"], dtype=float)
            scored = trace[trace[:, 13] > 20]
            assert len(scored) == 25
            speed = (0, .005, -.005, .012, -.012)[case["skill"]]
            rmse = float(np.sqrt(np.mean((scored[:, 2] - speed) ** 2)))
            q0 = float(trace[trace[:, 13] == 20, 1][0])
            drift = float(scored[-1, 1] - q0)
            span = float(np.ptp(np.r_[q0, scored[:, 1]]))
            failed = bool(trace[:, 10].any())
            error = (rmse / .005) ** 2 + 100 * failed
            error += (drift / .003) ** 2 if not speed else 0
            passed = not failed and rmse <= (.004 if case["skill"] >= 3 else .003)
            passed = bool(passed and (.5 <= scored[:, 2].mean() / speed <= 1.5
                                     if speed else abs(drift) <= .003 and span <= .003))
            assert passed == case["passed"]
            assert abs(error - case["M"]) < 1e-10
        assert sum(c["passed"] for c in panel["cases"]) == panel["successes"]
        assert abs(np.mean([c["M"] for c in panel["cases"]]) - panel["mean_profile_mse"]) < 1e-10

    best = min(panels, key=lambda p: (p["failures"], -p["successes"], p["mean_profile_mse"]))
    minimum = min(panels, key=lambda p: p["mean_profile_mse"])
    baseline = {case_id(c): c for c in best["cases"]}
    records = []
    for panel in panels:
        losses = []
        for case in panel["cases"]:
            old = baseline[case_id(case)]
            if old["passed"] and not case["passed"]:
                fields = ("v_mean_mm_s", "v_rmse_mm_s", "gain", "window_score")
                losses.append(dict(case_id=case_id(case), q0_mm=case["q0_mm"],
                                   best={f: old[f] for f in fields},
                                   current={f: case[f] for f in fields}))
        records.append(dict(steps=panel["steps"], passes=panel["successes"],
                            M=panel["mean_profile_mse"], S=panel["mean_window_score"],
                            family_passes={n: panel["families"][n]["successes"] for n in NAMES},
                            family_M={n: float(np.mean([c["M"] for c in panel["cases"]
                                                       if c["skill"] == k])) for k, n in enumerate(NAMES)},
                            lost_from_best=losses,
                            progress=monitors.get(panel["steps"], {}).get("progress", [])))
    transitions = [dict(steps=s, before=r["phase"], after=r["following"])
                   for s, r in monitors.items() if r["phase"] != r["following"]]
    first_drop = next(r["steps"] for r in records
                      if r["steps"] > best["steps"] and r["passes"] < best["successes"])
    interval = [u for u in updates if best["steps"] < u["steps"] <= first_drop]
    audit = dict(evaluation_panels=len(panels), recomputed_cases=sum(len(p["cases"]) for p in panels),
                 best_step=best["steps"], minimum_M_step=minimum["steps"],
                 first_post_best_drop=first_drop,
                 first_drop_updates=dict(accepted=sum(u["accepted_steps"] for u in interval),
                                         rejected=sum(len(u["rejected_kl"]) for u in interval),
                                         LR=sorted({u["lr"] for u in interval}),
                                         k=sorted({u["k"] for u in interval})),
                 transitions=transitions, panels=records,
                 limits="Mean-policy panels every 8192 decisions; intermediate test panels/weights unavailable. "
                        "Conditional std averages use changing rollout observations; not a fixed-state comparison. "
                        "No simulations or optimizer updates.")
    target = OUT / "retention_audit"
    target.mkdir(exist_ok=True)
    (target / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    with (target / "timeline.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["steps", "passes", "M", "S", *NAMES, "progress"])
        for r in records:
            writer.writerow([r["steps"], r["passes"], r["M"], r["S"],
                             *r["family_passes"].values(), ";".join(r["progress"])])

    x = np.array([r["steps"] for r in records]) / 1000
    fig, axes = plt.subplots(4, 1, figsize=(11, 11), sharex=True, constrained_layout=True)
    axes[0].plot(x, [r["passes"] for r in records], "o-", ms=3)
    axes[0].axhline(best["successes"], color="grey", ls=":")
    axes[0].set(ylabel="Passed / 25", ylim=(15, 25))
    axes[1].plot(x, [r["M"] for r in records], "o-", ms=3)
    axes[1].set(ylabel="Physical M (lower is better)", ylim=(0, .65))
    for k, name in enumerate(NAMES):
        axes[2].plot(x, [r["family_passes"][name] for r in records],
                     "o-", ms=3, label=name, alpha=.8)
    axes[2].set(ylabel="Passed / 5 per skill", ylim=(-.2, 5.2))
    axes[2].legend(ncol=5, fontsize=9, loc="lower right")
    ux = np.array([u["steps"] for u in updates]) / 1000
    for channel, label in enumerate(("q command", "v command")):
        axes[3].plot(ux, [u["action_std"][channel] for u in updates], label=label)
    axes[3].set(ylabel="Mean conditional action std", yscale="log",
                xlabel="Middle-controller decisions, thousands")
    axes[3].legend(fontsize=9)
    marks = ((139.264, "best", "green"), (147.456, "first drop", "red"),
             (188.416, "fast_up lost", "orange"), (212.992, "LR/k change", "black"))
    for ax in axes:
        for at, label, color in marks:
            ax.axvline(at, color=color, ls="--", alpha=.5)
        ax.axvspan(212.992, 393.216, color="grey", alpha=.06)
        ax.grid(alpha=.2)
        ax.set_xlim(120, 395)
    axes[0].set_title("MD01: regression started during discovery (LR 3e-4, k=1)")
    for i, (at, label, color) in enumerate(marks):
        axes[0].text(at + 1, 24.7 - (i % 2) * .8, label, color=color, fontsize=9)
    for ext in ("png", "svg"):
        fig.savefig(target / f"retention.{ext}", dpi=150)
    plt.close(fig)
    print(json.dumps({k: v for k, v in audit.items() if k != "panels"}))


if __name__ == "__main__":
    main()
