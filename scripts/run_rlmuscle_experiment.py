"""Run the isolated, owner-requested RLMuscle control with Windows resource limits."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from unreal_profile_win32 import ProcessJob, system_sample, keep_awake


ROOT = Path(__file__).resolve().parents[1]
GIB = 1024**3


def gpu_sample():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=4,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    rows = result.stdout.strip().splitlines()
    if len(rows) != 1:
        raise RuntimeError("The experiment expects one desktop GPU")
    return dict(zip(("used_mib", "total_mib", "utilization_percent", "temperature_c"),
                    map(float, rows[0].split(","))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("smoke", "baseline", "fiber", "render", "audit", "study"), required=True)
    parser.add_argument("--variant", default="quasi")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--cores", type=int, default=6)
    parser.add_argument("--timeout-seconds", type=int, default=900)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    output = args.output.resolve()
    if (output / "summary.json").exists():
        raise RuntimeError("Use a new output directory; an earlier report must be preserved")
    output.mkdir(parents=True, exist_ok=True)
    metadata_path = ROOT / "data/rlmuscle-experiment/source-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    source = (args.source or metadata_path.parent / ("source-" + metadata["source_commit"][:12])).resolve()
    python = ROOT / ".cache/rlmuscle/venv/Scripts/python.exe"
    command = [str(python), "-u", str(ROOT / "scripts/rlmuscle_worker.py"),
               "--case", args.case, "--source", str(source), "--output", str(output),
               "--frames", str(args.frames)]
    command += ["--variant", args.variant]
    if args.input:
        command += ["--input", str(args.input.resolve())]
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = str(args.cores)
    os.environ["PYTHONUTF8"] = "1"
    os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache/rlmuscle/matplotlib")
    memory = system_sample()
    if min(memory["ram_available_bytes"], memory["commit_headroom_bytes"]) < 6 * GIB:
        raise RuntimeError("Both available RAM and commit headroom must exceed 6 GiB")
    initial_gpu = gpu_sample()
    if initial_gpu["used_mib"] > 9 * 1024:
        raise RuntimeError("GPU memory reserve is insufficient")
    report = dict(case=args.case, command=command, source_commit=metadata["source_commit"],
                  asset_commit=metadata["asset_commit"], reserve_gib=6, job_limit_gib=8,
                  cores=args.cores, initial_memory=memory, initial_gpu=initial_gpu,
                  status="running", published_or_redistributed=False)
    (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    job = ProcessJob(args.cores, 8 * GIB)
    started = time.monotonic()
    samples = []
    reason = None
    last_sample = None
    try:
        keep_awake(True,display=False)
        job.start(command, source, output / "worker.log")
        print(json.dumps({"pid": job.pid, "output": str(output), "case": args.case}), flush=True)
        with (output / "resources.jsonl").open("w", encoding="utf-8") as stream:
            while True:
                last_sample = job.sample()
                memory = system_sample()
                gpu = gpu_sample()
                sample = dict(elapsed_s=time.monotonic() - started, job=last_sample,
                              memory=memory, gpu=gpu)
                stream.write(json.dumps(sample) + "\n")
                stream.flush()
                samples.append(sample)
                (output / "resource-live.json").write_text(json.dumps(sample, indent=2), encoding="utf-8")
                if last_sample["root_exit_code"] != 259 and last_sample["active_processes"] == 0:
                    break
                if memory["ram_available_bytes"] < 6 * GIB:
                    reason = "system_ram_reserve"
                elif memory["commit_headroom_bytes"] < 6 * GIB:
                    reason = "commit_reserve"
                elif gpu["used_mib"] > 9 * 1024:
                    reason = "gpu_memory_reserve"
                elif gpu["temperature_c"] > 84:
                    reason = "gpu_temperature"
                elif sample["elapsed_s"] > args.timeout_seconds:
                    reason = "timeout"
                elif (output / "STOP").exists():
                    reason = "requested_stop"
                if reason:
                    job.stop()
                    break
                time.sleep(1)
    except BaseException as exc:
        reason = "monitor_error: " + repr(exc)
        job.stop()
        raise
    finally:
        report.update(status="stopped_by_guard" if reason else
                      "passed" if last_sample and last_sample["root_exit_code"] == 0 else "failed",
                      stop_reason=reason, elapsed_s=time.monotonic() - started,
                      last_job=last_sample, peak_job_commit_bytes=max(
                          (s["job"]["peak_job_commit_bytes"] for s in samples), default=0),
                      peak_gpu_used_mib=max((s["gpu"]["used_mib"] for s in samples), default=0))
        (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        job.close()
        keep_awake(False,display=False)
    print(json.dumps({key: report[key] for key in ("status", "stop_reason", "elapsed_s",
                                                  "peak_job_commit_bytes", "peak_gpu_used_mib")}), flush=True)
    if report["status"] != "passed":
        sys.exit(1)


if __name__ == "__main__":
    main()
