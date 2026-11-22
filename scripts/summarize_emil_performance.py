"""Compare native UE frame statistics and guarded hardware samples."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import statistics


def summarize(directory):
    run = json.loads((directory / "summary.json").read_text())
    report = json.loads((directory / "emil.json").read_text())
    if run["status"] != "completed" or run["active_processes_after_stop"] or not report["ok"]:
        raise ValueError("Performance run did not finish cleanly")
    probe = report["benchmark"]
    samples = [json.loads(line) for line in (directory / "samples.jsonl").read_text().splitlines()]
    samples = [s for s in samples if probe["start_epoch_s"] <= datetime.fromisoformat(s["utc"]).timestamp() <= probe["end_epoch_s"]]
    if len(samples) < 8:
        raise ValueError("Too few measured hardware samples")
    text = (directory / "engine.log").read_text(encoding="utf-8")
    text = text[text.index("======= Snapshot: MYO_EMIL_PERF_"):]
    def value(pattern):
        return float(re.search(pattern, text).group(1))
    processes = [p for s in samples for p in s["job"]["processes"] if p["name"] in ("UnrealEditor.exe", "UnrealEditor-Cmd.exe", "python.exe")]
    if any(p["affinity_mask"].bit_count() != run["settings"]["cores"] for p in processes):
        raise ValueError("Unexpected CPU affinity")
    if run["settings"]["normal_priority"] and any(p["priority_class"] != 32 for p in processes):
        raise ValueError("Normal process priority was not applied")
    result = {"directory": str(directory), "mode": probe["mode"], "cpu_threads": run["settings"]["cores"],
              "fps_cap": run["settings"]["fps"], "fps": value(r"AvgFPS:([\d.]+)"),
              "frame_ms": value(r"FT: Avg: ([\d.]+)ms"), "game_thread_ms": value(r"GT:  Avg ([\d.]+)ms"),
              "render_thread_ms": value(r"RT:  Avg ([\d.]+)ms"), "gpu_elapsed_ms": value(r"GPU: Avg ([\d.]+)ms"),
              "job_cpu_percent": statistics.mean(s["job_cpu_percent_of_machine"] for s in samples),
              "board_gpu_percent": statistics.mean(s["gpu"]["utilization_percent"] for s in samples),
              "board_vram_mib_max": max(s["gpu"]["vram_used_mib"] for s in samples),
              "gpu_c_max": max(s["gpu"]["temperature_c"] for s in samples),
              "peak_job_commit_gib": run["metrics"]["peak_job_commit_gib"], "samples": len(samples),
              "gpu_time_note": "Elapsed GPU frame timing can include CPU starvation; compare with board utilization and solver-off probe"}
    (directory / "performance-validation.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directories", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([summarize(p) for p in args.directories], indent=2))
