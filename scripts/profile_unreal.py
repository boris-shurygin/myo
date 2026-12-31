"""Bounded desktop load experiments. No installation, training or auto-ramping."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from unreal_profile_win32 import ProcessJob, system_sample, verify_job, keep_awake

ROOT = Path(__file__).resolve().parent.parent
GIB = 1024**3
STOP_FILE = ROOT / ".cache/unreal/STOP_PROFILE"


def gpu_sample():
    executable = shutil.which("nvidia-smi")
    if not executable:
        raise RuntimeError("nvidia-smi is required for the desktop load experiment")
    result = subprocess.run([
        executable, "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
        "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=3,
        creationflags=subprocess.CREATE_NO_WINDOW)
    rows = [[float(value.strip()) for value in line.split(",")] for line in result.stdout.strip().splitlines()]
    if len(rows) != 1:
        raise RuntimeError("This experiment expects the single RTX 3060 desktop GPU")
    return dict(zip(("utilization_percent", "vram_used_mib", "vram_total_mib", "temperature_c", "power_w"), rows[0]))


def build_command(args, output):
    engine = Path(args.engine_root)
    version = json.loads((engine / "Engine/Build/Build.version").read_text())
    expected = json.loads((ROOT / "integrations/unreal/engine-version.json").read_text())
    if [version[key] for key in ("MajorVersion", "MinorVersion", "PatchVersion", "Changelist")] != [
        expected[key] for key in ("major", "minor", "patch", "changelist")]:
        raise RuntimeError("Unvalidated engine build")
    if args.stage in ("viewer", "render-bones") and args.view != "activation":
        preparation = ROOT / ".cache/unreal/User/Saved/Myo/bones-import.json"
        prepared = json.loads(preparation.read_text(encoding="utf-8")) if preparation.exists() else {}
        if not prepared.get("ok") or not prepared.get("mesh_files") or not all(Path(p).is_file() for p in prepared["mesh_files"]):
            raise RuntimeError("Persisted bone assets are missing. Run the prepare-bones stage first.")
        if args.view == "muscles" and (not prepared.get("muscle_mesh_files") or not all(Path(p).is_file() for p in prepared["muscle_mesh_files"])):
            raise RuntimeError("Muscle surfaces are missing. Export myo.unreal_muscles and run prepare-bones first.")
    if args.stage == "viewer" and args.view == "activation":
        preparation = ROOT / ".cache/unreal/User/Saved/Myo/flesh-activation-import.json"
        prepared = json.loads(preparation.read_text(encoding="utf-8")) if preparation.exists() else {}
        if not prepared.get("ok") or not prepared.get("asset_files") or not all(Path(p).is_file() for p in prepared["asset_files"]):
            raise RuntimeError("Flesh activation assets are missing. Run prepare-activation first.")
    if args.stage == "viewer" and args.view == "live":
        preparation = ROOT / ".cache/unreal/User/Saved/Myo/live-arm-import.json"
        prepared = json.loads(preparation.read_text(encoding="utf-8")) if preparation.exists() else {}
        if not prepared.get("ok") or prepared.get("deformer") != "flesh_equilibrium_atlas_v1" or not prepared.get("asset_files") or not all(Path(p).is_file() for p in prepared["asset_files"]):
            raise RuntimeError("Prepare the live arm with --stage prepare-arm first")
        if not (ROOT / "data/unreal/live_arm/flesh-response.json").is_file():
            raise RuntimeError("Measure the native Flesh response with --stage bake-arm first")
        if args.inspect_flexion and not (ROOT / "data/unreal/live_arm/flexion-inspection.json").is_file():
            raise RuntimeError("Export fixed-pose cases with scripts/inspect_unreal_flexion.py first")
    project = ROOT / "integrations/unreal/MyoD1/MyoD1.uproject"
    cache = ROOT / ".cache/unreal"
    (cache / "ShaderWorking").mkdir(parents=True, exist_ok=True)
    os.environ["UE-LocalDataCachePath"] = str(cache / "DerivedDataCache")
    executable = "UnrealEditor.exe" if args.visible else "UnrealEditor-Cmd.exe"
    command = [str(engine / "Engine/Binaries/Win64" / executable), str(project),
               f"-UserDir={cache / 'User'}", f"-corelimit={args.cores}", "-NoSplash", "-NoLiveCoding",
               "-NoP4", "-NoSound", "-unattended", "-NoZen", "-ddc=InstalledNoZenLocalFallback",
               "-stdout", "-FullStdOutLogOutput", f"-abslog={output / 'engine.log'}"]
    command.append(f"-ShaderWorkingDir={cache / 'ShaderWorking'}")
    if args.stage == "editor":
        command.insert(2,"/Engine/Maps/Entry" if args.emil_step=="ml-training" else
                       "/Game/Generated/EmilTutorialRight/L_EmilTutorialRight" if args.emil_step=="tutorial" and
                       (ROOT/"integrations/unreal/MyoD1/Content/Generated/EmilTutorialRight/L_EmilTutorialRight.umap").exists() else
                       "/Game/Generated/EmilArmBench/L_ArmBench" if args.emil_step=="bench" and
                       (ROOT/"integrations/unreal/MyoD1/Content/Generated/EmilArmBench/L_ArmBench.umap").exists()
                       else "/Game/Generated/EmilArm_v2/"+(
                           "L_EmilSourceReview" if args.emil_step in ("source-review","bench") else "L_EmilWorkspace"))
        os.environ["MYO_EDITOR_OUTPUT"] = str(output)
        os.environ["MYO_EDITOR_SCRIPT"] = str(ROOT / "integrations/unreal/scripts/emil_editor_session.py")
        command += ["-d3d11", "-windowed", "-ResX=1280", "-ResY=720",
                    "-ExecCmds=py import runpy; runpy.run_path(__import__('os').environ['MYO_EDITOR_SCRIPT'])"]
    elif args.stage in ("probe", "prepare-bones", "prepare-flesh", "verify-flesh", "prepare-activation", "prepare-arm", "prepare-native-muscle", "prepare-emil"):
        script = {"prepare-bones": "prepare_bones.py", "prepare-activation": "prepare_flesh_activation.py", "prepare-arm": "prepare_live_arm.py", "prepare-native-muscle": "prepare_native_biceps.py"}.get(args.stage, "probe_editor.py")
        if args.stage == "prepare-native-muscle" and args.native_rig:
            script = "prepare_native_biceps_rig.py"
        if args.stage == "prepare-emil":
            script = "prepare_emil.py"
            os.environ["MYO_EMIL_STEP"] = args.emil_step
        command += ["-NullRHI", "-run=pythonscript",
                    f"-script={ROOT / 'integrations/unreal/scripts' / script}"]
        if args.stage in ("prepare-flesh", "verify-flesh"):
            command.append("-myo-flesh-probe" if args.stage == "prepare-flesh" else "-myo-flesh-verify")
        if args.stage in ("prepare-flesh", "verify-flesh", "prepare-activation", "prepare-arm", "prepare-native-muscle", "prepare-emil"):
            os.environ["MYO_FLESH_REPORT"] = str(output / "preparation.json")
    elif args.stage in ("simulate-emil", "render-emil"):
        command.insert(2, "/Game/Generated/EmilArm_v2/L_EmilOriginal" if args.emil_step == "rebuild-original" else "/Game/Generated/EmilArm_v2/L_EmilWorkspace" if args.emil_step.startswith("rebuild") else "/Game/Generated/EmilArm_v1/" + ("L_EmilReview" if args.emil_step.startswith("review") else ("L_EmilPlayback" if args.emil_step in ("cache-play", "cache-stream-validate", "cache-native-probe") else ("L_EmilFiber" if args.emil_step == "audit-fiber" else ("L_EmilAudit" if args.emil_step.startswith("audit") else ("L_EmilCache" if args.emil_step.startswith("cache") else "L_EmilArm"))))))
        os.environ["MYO_EMIL_OUTPUT"] = str(output)
        os.environ["MYO_EMIL_MODE"] = args.emil_step
        os.environ["MYO_EMIL_CAPTURE"] = "1" if args.stage == "render-emil" and (not args.visible or args.emil_step.startswith("rebuild-biceps")) else "0"
        os.environ["MYO_EMIL_INTERACTIVE"] = "1" if args.visible else "0"
        os.environ["MYO_EMIL_LIVE"] = "1" if args.emil_live else "0"
        os.environ["MYO_EMIL_NORMAL_PRIORITY"] = "1" if args.normal_priority else "0"
        os.environ["MYO_EMIL_CPU_THREADS"] = str(args.cores)
        os.environ["MYO_EMIL_FPS_CAP"] = str(args.fps)
        os.environ["MYO_EMIL_SCRIPT"] = str(ROOT / "integrations/unreal/scripts" / ("emil_rebuild_runtime.py" if args.emil_step.startswith("rebuild") else "emil_runtime.py"))
        command += ["-game", "-ForceEnablePython",
                    f"-ExecCmds=t.MaxFPS {args.fps},r.VSync 0,r.AntiAliasingMethod 1,py import runpy; runpy.run_path(__import__('os').environ['MYO_EMIL_SCRIPT'])"]
        if args.stage == "simulate-emil":
            command.append("-NullRHI")
        else:
            command += ["-d3d11", "-windowed", f"-ResX={args.width}", f"-ResY={args.height}"]
            if not args.visible:
                command.append("-RenderOffscreen")
    elif args.stage in ("simulate-native-muscle", "render-native-muscle"):
        native_root = "/Game/Generated/NativeBiceps_v2" if args.native_rig else "/Game/Generated/NativeBiceps_v1"
        command.insert(2, native_root + "/L_NativeBiceps")
        os.environ["MYO_NATIVE_OUTPUT"] = str(output)
        os.environ["MYO_NATIVE_SCRIPT"] = str(ROOT / "integrations/unreal/scripts" / (
            "simulate_native_biceps_rig.py" if args.native_rig else "simulate_native_biceps.py"))
        os.environ["MYO_NATIVE_CAPTURE"] = "1" if args.stage == "render-native-muscle" else "0"
        os.environ["MYO_NATIVE_WIDTH"] = str(args.width)
        os.environ["MYO_NATIVE_HEIGHT"] = str(args.height)
        command += ["-game", "-ForceEnablePython",
            f"-ExecCmds=t.MaxFPS {args.fps},r.AntiAliasingMethod 1,py import runpy; runpy.run_path(__import__('os').environ['MYO_NATIVE_SCRIPT'])"]
        if args.stage == "simulate-native-muscle":
            command.append("-NullRHI")
        else:
            command += ["-d3d11", "-windowed", f"-ResX={args.width}", f"-ResY={args.height}"]
            if not args.visible:
                command.append("-RenderOffscreen")
    else:
        # UnrealEdMisc reads only the FIRST post-project token as a map.
        map_name = f"/Game/Generated/{'Muscles' if args.view == 'muscles' else 'Bones'}_v1/L_{'Muscles' if args.view == 'muscles' else 'Bones'}_{args.pose}"
        if args.stage == "render-activation" or args.view == "activation":
            map_name = "/Game/Generated/FleshActivation_v1/L_Activation"
        if args.view == "live":
            map_name = "/Game/Generated/LiveArm_v1/L_LiveArm"
        if args.stage == "bake-arm":
            map_name = "/Game/Generated/FleshActivation_v1/L_Activation"
        command.insert(2, "/Engine/Maps/Entry" if args.stage == "render-entry" else map_name)
        if args.stage in ("viewer", "bake-arm"):
            command.append("-game")
        exec_commands = f"t.MaxFPS {args.fps}"
        if args.view == "live":
            os.environ["MYO_LIVE_OUTPUT"] = str(output)
            os.environ["MYO_LIVE_CAPTURE"] = "1" if args.capture_frame else "0"
            os.environ["MYO_LIVE_WIDTH"] = str(args.width)
            os.environ["MYO_LIVE_HEIGHT"] = str(args.height)
            os.environ["MYO_LIVE_SCRIPT"] = str(ROOT / "integrations/unreal/scripts/live_arm_runtime.py")
            os.environ["OPENBLAS_NUM_THREADS"] = "1"
            command.append("-ForceEnablePython")
            exec_commands += ",r.AntiAliasingMethod 1,py import runpy; runpy.run_path(__import__('os').environ['MYO_LIVE_SCRIPT'])"
            if args.verify_reload:
                command += ["-csvCaptureFrames=260", "-csvExecCmds=200:Open /Game/Generated/LiveArm_v1/L_LiveArm"]
        if args.stage == "bake-arm":
            os.environ["MYO_LIVE_OUTPUT"] = str(output)
            os.environ["MYO_LIVE_SCRIPT"] = str(ROOT / "integrations/unreal/scripts/bake_flesh_response.py")
            command.append("-ForceEnablePython")
            exec_commands += ",py import runpy; runpy.run_path(__import__('os').environ['MYO_LIVE_SCRIPT'])"
        if args.stage == "viewer" and args.capture_frame and args.view != "live":
            # Startup ExecCmds runs before asynchronous meshes/materials finish.
            # The native CSV frame command takes the image after warm-up.
            frames = (120, 170, 230) if args.view == "activation" else (120,)
            command += [f"-csvCaptureFrames={max(frames) + 40}",
                        "-csvExecCmds=" + ",".join(f"{f}:HighResShot {args.width}x{args.height}" for f in frames)]
        command += ["-d3d11", "-windowed", f"-ResX={args.width}", f"-ResY={args.height}",
                    f"-ExecCmds={exec_commands}"]
        if not args.visible:
            command.append("-RenderOffscreen")
        if args.stage == "render-bones":
            os.environ["MYO_PREVIEW_REPORT"] = str(output / "preview.json")
            os.environ["MYO_PREVIEW_CAPTURE"] = "1" if args.capture_frame else "0"
            os.environ["MYO_PREVIEW_WIDTH"] = str(args.width)
            os.environ["MYO_PREVIEW_HEIGHT"] = str(args.height)
            os.environ["MYO_PREVIEW_VIEW"] = args.view
            command.append(f"-ExecutePythonScript={ROOT / 'integrations/unreal/scripts/preview_bones.py'}")
        if args.stage == "render-activation":
            os.environ["MYO_ACTIVATION_REPORT"] = str(output / "activation.json")
            os.environ["MYO_ACTIVATION_AUTOPLAY"] = "1" if args.activation_autoplay else "0"
            command.append(f"-ExecutePythonScript={ROOT / 'integrations/unreal/scripts/preview_flesh_activation.py'}")
    return command


def violation(sample, args):
    if STOP_FILE.exists():
        return "manual_stop_file"
    if sample["ram_available_bytes"] < args.min_free_gib * GIB:
        return "system_ram_reserve"
    if sample["commit_headroom_bytes"] < args.min_free_gib * GIB:
        return "commit_reserve"
    if sample["gpu"]["vram_used_mib"] > args.max_vram_mib:
        return "vram_budget"
    if sample["gpu"]["temperature_c"] >= args.max_gpu_c:
        return "gpu_temperature"
    if sample.get("interval_s", 0) > 5:
        return "monitor_stall"
    job = sample.get("job", {})
    if max(job.get("private_bytes_sum", 0), job.get("peak_job_commit_bytes", 0)) > args.job_gib * GIB * 0.9:
        return "job_commit_reserve"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("editor", "selftest", "baseline", "probe", "prepare-bones", "prepare-flesh", "verify-flesh", "prepare-activation", "prepare-arm", "bake-arm", "prepare-native-muscle", "simulate-native-muscle", "render-native-muscle", "prepare-emil", "simulate-emil", "render-emil", "render-activation", "render-entry", "render-bones", "viewer"), default="baseline")
    parser.add_argument("--emil-step", default="inventory", help="Emil preparation operation (under the normal resource guard)")
    parser.add_argument("--emil-live", action="store_true", help="Run a local MuJoCo child and feed current joint/activation states to native Flesh")
    parser.add_argument("--seconds", type=int, default=15, help="Run budget 1..120 seconds; 0 allows an interactive window to run until exit")
    parser.add_argument("--cores", default="2", help="Logical CPU count or 'all'; profiling defaults to two")
    parser.add_argument("--normal-priority", action="store_true", help="Normal process priority for the user viewer; profiling defaults to below-normal")
    parser.add_argument("--job-gib", type=float, default=6)
    parser.add_argument("--min-free-gib", type=float, default=6)
    parser.add_argument("--max-vram-mib", type=float, default=8192)
    parser.add_argument("--max-gpu-c", type=float, default=75)
    parser.add_argument("--fps", type=int, choices=(0, 10, 20, 30, 60), help="Frame cap; 0 removes the cap")
    parser.add_argument("--width", type=int, choices=(640, 960, 1280), default=640)
    parser.add_argument("--height", type=int, choices=(360, 540, 720), default=360)
    parser.add_argument("--visible", action="store_true", help="Open a rendering window under the same job limits")
    parser.add_argument("--native-rig", action="store_true", help="Use native bone attachments and recorded free MuJoCo motion")
    parser.add_argument("--capture-frame", action="store_true", help="Capture a bone frame (and verify the Play camera in editor mode)")
    parser.add_argument("--pose", type=int, choices=(15, 45, 90, 120), default=90)
    parser.add_argument("--view", choices=("bones", "muscles", "activation", "live"), default="bones")
    parser.add_argument("--activation-autoplay", action="store_true", help="Verify the saved native activation cycle instead of overriding its curve")
    parser.add_argument("--verify-reload", action="store_true", help="Reload the live presentation at native frame 200; MuJoCo keeps running")
    parser.add_argument("--inspect-flexion", action="store_true", help="Show labeled fixed-pose equilibria at 90/110/130 degrees and flexor activation 0/.5/1")
    parser.add_argument("--engine-root", default=r"C:\Program Files\Epic Games\UE_5.8")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--expected-map", help="Override the legacy demo map name for a separate guarded viewer")
    args = parser.parse_args()
    try:
        args.cores = os.cpu_count() if args.cores == "all" else int(args.cores)
    except ValueError:
        parser.error("--cores expects a logical CPU count or 'all'")
    if not 1 <= args.cores <= os.cpu_count():
        parser.error("--cores exceeds the available logical CPU count")
    if args.fps is None:
        args.fps = 30 if args.stage in ("simulate-native-muscle", "render-native-muscle") else 10
    if args.native_rig and args.stage not in ("prepare-native-muscle", "simulate-native-muscle", "render-native-muscle"):
        parser.error("--native-rig requires a native muscle stage")
    if args.emil_live and args.stage not in ("simulate-emil", "render-emil"):
        parser.error("--emil-live requires an Emil runtime stage")
    if args.emil_step in ("perf", "perf-no-flesh", "perf-debug") and not args.emil_live:
        parser.error("The held-pose Emil performance probe requires --emil-live")
    if args.visible and not (args.stage.startswith("render-") or args.stage in ("viewer", "editor")):
        parser.error("--visible requires a rendering stage or viewer")
    if args.capture_frame and args.stage not in ("render-bones", "viewer"):
        parser.error("--capture-frame requires render-bones or viewer")
    if args.view == "activation" and args.stage not in ("viewer", "render-activation"):
        parser.error("--view activation requires viewer or render-activation")
    if args.view == "live" and args.stage != "viewer":
        parser.error("--view live requires viewer")
    if args.verify_reload and args.view != "live":
        parser.error("--verify-reload requires --view live")
    if args.inspect_flexion and (args.view != "live" or args.verify_reload):
        parser.error("--inspect-flexion requires --view live without --verify-reload")
    if args.activation_autoplay and args.stage != "render-activation":
        parser.error("--activation-autoplay requires render-activation")
    if not 0 <= args.seconds <= 120 or not 0.125 <= args.job_gib <= 8 or args.min_free_gib < 4:
        parser.error("Use 0..120 seconds, 0.125..8 GiB job commit and at least 4 GiB free RAM")
    if args.seconds == 0 and not args.visible:
        parser.error("An unlimited run requires an interactive visible window")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or ROOT / ".cache/unreal/profiles" / f"{stamp}-{args.stage}"
    output.mkdir(parents=True, exist_ok=False)
    report = {"stage": args.stage, "settings": vars(args) | {"output": str(output)},
              "started_utc": stamp, "status": "running", "samples": 0}
    (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    job = None
    records = []
    awake = False
    start = time.monotonic()
    try:
        if args.stage not in ("baseline", "selftest"):
            keep_awake(True)
            awake = True
            report["temporary_execution_request"] = "system/display awake until this guarded process exits"
        if args.stage == "selftest":
            report["selftest"] = verify_job(output)
            report["status"] = "passed"
        else:
            previous = system_sample()
            initial = previous | {"gpu": gpu_sample()}
            if violation(initial, args):
                raise RuntimeError(f"Preflight refused launch: {violation(initial, args)}")
            if args.stage != "baseline":
                command = build_command(args, output)
                report["command"] = command
                if args.view == "live":
                    engine_command_file = output / "engine-command.json"
                    engine_command_file.write_text(json.dumps(command), encoding="utf-8")
                    command = [sys.executable, "-m", "myo.unreal_live", "--engine-command", str(engine_command_file), "--output", str(output)]
                    if args.inspect_flexion:
                        command.append("--inspect-flexion")
                    report["host_command"] = command
                job = ProcessJob(args.cores, int(args.job_gib * GIB), normal_priority=args.normal_priority)
                job.start(command, ROOT, output / "console.log")
                report["root_pid"] = job.pid
                report["affinity_mask"] = job.affinity_mask
            last_time, previous_job_cpu = start, 0
            with (output / "samples.jsonl").open("w", encoding="utf-8") as log:
                while True:
                    sample = system_sample()
                    sample["gpu"] = gpu_sample()
                    now = time.monotonic()
                    sample["elapsed_s"], sample["interval_s"] = now - start, now - last_time
                    sample["utc"] = datetime.now(timezone.utc).isoformat()
                    total = sample["cpu_total_ticks"] - previous["cpu_total_ticks"]
                    idle = sample["cpu_idle_ticks"] - previous["cpu_idle_ticks"]
                    sample["system_cpu_percent"] = 100 * (total - idle) / total if total else None
                    if job:
                        sample["job"] = job.sample()
                        sample["job_cpu_percent_of_machine"] = (sample["job"]["cpu_ticks"] - previous_job_cpu) / 1e7 / (now - last_time) / os.cpu_count() * 100
                        previous_job_cpu = sample["job"]["cpu_ticks"]
                    records.append(sample)
                    live = {"elapsed_s": sample["elapsed_s"], "cpu_job_percent": sample.get("job_cpu_percent_of_machine"),
                            "cpu_system_percent": sample["system_cpu_percent"], "cpu_threads": args.cores,
                            "gpu_percent": sample["gpu"]["utilization_percent"], "vram_mib": sample["gpu"]["vram_used_mib"],
                            "gpu_c": sample["gpu"]["temperature_c"]}
                    temporary = output / "resource-live.tmp"
                    try:
                        temporary.write_text(json.dumps(live), encoding="utf-8")
                        temporary.replace(output / "resource-live.json")
                    except OSError:
                        pass  # The viewer may briefly hold the optional HUD snapshot open.
                    log.write(json.dumps(sample) + "\n")
                    log.flush()
                    reason = violation(sample, args)
                    if reason:
                        report["status"], report["stop_reason"] = "stopped_by_guard", reason
                        break
                    if job and sample["job"]["root_exit_code"] != 259:
                        report["editor_exit_code"] = sample["job"]["root_exit_code"]
                        report["status"] = "completed" if sample["job"]["root_exit_code"] == 0 else "editor_failed"
                        break
                    if args.seconds and now - start >= args.seconds:
                        report["status"] = "sampled" if not job else "stopped_at_time_budget"
                        break
                    previous, last_time = sample, now
                    time.sleep(0.75)
    except BaseException as error:
        report["status"], report["error"] = "failed", repr(error)
    finally:
        if awake:
            keep_awake(False)
        if job:
            try:
                job.stop()
                for _ in range(30):
                    state = job.sample()
                    if not state["active_processes"]:
                        break
                    time.sleep(0.1)
                report["active_processes_after_stop"] = state["active_processes"]
                if state["active_processes"]:
                    report["status"] = "cleanup_failed"
            except Exception as error:
                report["status"], report["cleanup_error"] = "cleanup_failed", repr(error)
            finally:
                job.close()
        report["wall_seconds"], report["samples"] = time.monotonic() - start, len(records)
        if args.stage in ("prepare-flesh", "verify-flesh", "prepare-activation", "prepare-arm", "prepare-native-muscle", "prepare-emil"):
            preparation_path = output / "preparation.json"
            if preparation_path.exists():
                report["preparation"] = json.loads(preparation_path.read_text(encoding="utf-8"))
            if report["status"] in ("completed", "stopped_at_time_budget") and (
                report.get("editor_exit_code") != 0 or not report.get("preparation", {}).get("ok")
            ):
                report["status"] = "preparation_failed"
        if args.stage in ("simulate-native-muscle", "render-native-muscle"):
            path = output / "native.json"
            if path.exists():
                report["native"] = json.loads(path.read_text(encoding="utf-8"))
            if report["status"] in ("completed", "stopped_at_time_budget") and (
                report.get("editor_exit_code") != 0 or not report.get("native", {}).get("ok")
            ):
                report["status"] = "native_simulation_failed"
            labels = ("initial", "hold90", "flex130", "coactivation130", "return90") if args.native_rig else ("relaxed", "active", "released")
            if args.stage == "render-native-muscle" and report["status"] == "completed" and not all(
                (output / f"native-{label}.png").is_file() for label in labels
            ):
                report["status"] = "native_capture_failed"
        if args.stage in ("simulate-emil", "render-emil"):
            path = output / "emil.json"
            if path.exists():
                report["emil"] = json.loads(path.read_text(encoding="utf-8"))
            if report["status"] in ("completed", "stopped_at_time_budget") and not report.get("emil", {}).get("ok"):
                report["status"] = "emil_failed"
        console_path = output / "console.log"
        preview_path = output / "preview.json"
        if preview_path.exists():
            report["preview"] = json.loads(preview_path.read_text(encoding="utf-8"))
        if args.stage == "render-bones" and not report.get("preview", {}).get("ok"):
            report["status"] = "preview_failed"
        activation_path = output / "activation.json"
        if activation_path.exists():
            report["activation"] = json.loads(activation_path.read_text(encoding="utf-8"))
        if args.stage == "render-activation" and not report.get("activation", {}).get("ok"):
            report["status"] = "activation_failed"
        if args.view == "live":
            live_path = output / "live.json"
            if live_path.exists():
                report["live"] = json.loads(live_path.read_text(encoding="utf-8"))
            if report["status"] in ("completed", "stopped_at_time_budget") and (
                not report.get("live", {}).get("ok") or report.get("live", {}).get("received", 0) < 20
                or (args.verify_reload and report.get("live", {}).get("camera_resets", 0) < 1)
            ):
                report["status"] = "live_failed"
            if args.inspect_flexion and args.capture_frame and report["status"] in ("completed", "stopped_at_time_budget"):
                fixtures = json.loads((ROOT / "data/unreal/live_arm/flexion-inspection.json").read_text(encoding="utf-8"))
                expected = {c["phase"] for c in fixtures["cases"]}
                captures = report.get("live", {}).get("captures", {})
                if set(captures) != expected or not all(Path(c["path"]).is_file() for c in captures.values()):
                    report["status"] = "inspection_capture_failed"
        if args.stage == "bake-arm":
            response = output / "response.json"
            if response.exists():
                report["response"] = json.loads(response.read_text(encoding="utf-8"))
            if report["status"] in ("completed", "stopped_at_time_budget") and not report.get("response", {}).get("ok"):
                report["status"] = "response_failed"
        if console_path.exists():
            console = console_path.read_text(encoding="utf-8", errors="replace")
            # A visible Windows -game process can leave stdout empty while its
            # explicit engine log contains the initialization and map evidence.
            engine_log = output / "engine.log"
            if not console.strip() and engine_log.exists():
                console = engine_log.read_text(encoding="utf-8", errors="replace")
            if args.stage == "viewer" and args.capture_frame and args.view != "live":
                captures = re.findall(r'High resolution screenshot saved as (.+)', console)
                report["frames"] = []
                for i, capture in enumerate(captures):
                    source = Path(capture.strip()).resolve()
                    screenshot_root = (ROOT / ".cache/unreal/User/Saved/Screenshots").resolve()
                    if source.is_relative_to(screenshot_root) and source.is_file():
                        destination = output / (f"frame-{i}.png" if args.view == "activation" else "frame.png")
                        shutil.copyfile(source, destination)
                        report["frames"].append(str(destination))
                if report["frames"]:
                    report["frame"] = report["frames"][-1]
                if len(report["frames"]) < (3 if args.view == "activation" else 1):
                    report["status"] = "viewer_capture_failed"
            report["engine_initialized"] = "Engine is initialized. Leaving FEngineLoop::Init()" in console
            report["configured_shader_workers"] = [int(n) for n in re.findall(r"Using (\d+) local workers for shader compilation", console)]
            report["loaded_maps"] = re.findall(r'Cmd: MAP LOAD FILE="([^"]+)"', console)
            report["loaded_maps"] += re.findall(r'LogLoad: LoadMap:\s*(\S+)', console)
            if args.stage.startswith("render-") or args.stage in ("viewer", "simulate-native-muscle", "simulate-emil"):
                expected_map = "Entry" if args.stage == "render-entry" else f"L_{'Muscles' if args.view == 'muscles' else 'Bones'}_{args.pose}"
                if args.stage == "render-activation" or args.view == "activation":
                    expected_map = "L_Activation"
                if args.view == "live":
                    expected_map = "L_LiveArm"
                if args.stage in ("simulate-native-muscle", "render-native-muscle"):
                    expected_map = "L_NativeBiceps"
                if args.stage in ("simulate-emil", "render-emil"):
                    expected_map = "L_EmilOriginal" if args.emil_step == "rebuild-original" else "L_EmilWorkspace" if args.emil_step.startswith("rebuild") else "L_EmilReview" if args.emil_step.startswith("review") else ("L_EmilPlayback" if args.emil_step in ("cache-play", "cache-stream-validate", "cache-native-probe") else ("L_EmilFiber" if args.emil_step == "audit-fiber" else ("L_EmilAudit" if args.emil_step.startswith("audit") else ("L_EmilCache" if args.emil_step.startswith("cache") else "L_EmilArm"))))
                expected_map = args.expected_map or expected_map
                report["target_map_loaded"] = any(Path(path.split("?")[0]).stem == expected_map for path in report["loaded_maps"])
                if not report["target_map_loaded"] and report["status"] in ("completed", "stopped_at_time_budget"):
                    report["status"] = "target_not_loaded"
            report["fatal_log_lines"] = [line for line in console.splitlines() if any(marker in line for marker in (
                "Fatal error:", "Fatal error!", "Unhandled Exception:", "=== Critical error:",
                "Assertion failed:", "Ensure condition failed:", "GPU crashed", "DXGI_ERROR_DEVICE_REMOVED"))][:10]
            if report["fatal_log_lines"]:
                report["status"] = "engine_log_failure"
        if records:
            report["metrics"] = {
                "min_free_ram_gib": min(s["ram_available_bytes"] for s in records) / GIB,
                "max_system_cpu_percent": max(s["system_cpu_percent"] or 0 for s in records),
                "mean_system_cpu_percent": sum(s["system_cpu_percent"] or 0 for s in records) / len(records),
                "max_vram_mib": max(s["gpu"]["vram_used_mib"] for s in records),
                "max_gpu_percent": max(s["gpu"]["utilization_percent"] for s in records),
                "mean_gpu_percent": sum(s["gpu"]["utilization_percent"] for s in records) / len(records),
                "max_gpu_c": max(s["gpu"]["temperature_c"] for s in records),
                "max_interval_s": max(s["interval_s"] for s in records),
                "peak_job_commit_gib": max(s.get("job", {}).get("peak_job_commit_bytes", 0) for s in records) / GIB,
                "max_shader_workers": max(sum(p["name"] == "ShaderCompileWorker.exe" for p in s.get("job", {}).get("processes", [])) for s in records),
            }
        (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        display = report.copy()
        if args.stage == "prepare-emil" and "preparation" in display:
            display["preparation"] = {k: v for k, v in display["preparation"].items()
                                      if k not in ("assets", "bones", "parts")}
        if "live" in display:
            display["live"] = {k: v for k, v in display["live"].items() if k not in ("samples", "muscles")}
        if "native" in display:
            display["native"] = {**display["native"], "states": {
                label: {k: v for k, v in state.items() if k != "source_muscle"}
                for label, state in display["native"].get("states", {}).items()}}
        print(json.dumps({"output": str(output), **display}, indent=2))
    return 0 if report["status"] in ("passed", "sampled", "completed", "stopped_at_time_budget") else 1


if __name__ == "__main__":
    sys.exit(main())
