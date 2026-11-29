"""View the right-arm Epic Flesh tutorial stages with Emil's original animation."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from review_emil_source import ensure_editor, show_editor


ROOT = Path(__file__).resolve().parents[1]
STAGES = ("source", "volume", "passive", "fibers", "fat", "skin", "curves")


def request(value, timeout=300.):
    """Submit one command to the existing guarded editor without another UE launch."""
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/unreal_session.py"), "--script",
         str(ROOT / "integrations/unreal/scripts/emil_tutorial_job.py"),
         "--args", json.dumps(value), "--timeout", str(timeout)],
        capture_output=True, text=True,
    )
    if result.returncode:
        raise RuntimeError(result.stdout.strip() or result.stderr.strip())
    return json.loads(result.stdout)["result"]


def read_report(output):
    try:
        return json.loads((output / "emil.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def wait_for_test(output, timeout):
    started = time.monotonic()
    last_update = 0.
    while time.monotonic() - started < timeout:
        report = read_report(output)
        if report:
            if report.get("error"):
                raise RuntimeError(str(report["error"]))
            if report.get("cancelled"):
                raise RuntimeError("Tutorial validation was cancelled; inspect " + str(output))
            if report.get("finished"):
                print(json.dumps(report, indent=2), flush=True)
                if not report.get("ok"):
                    raise RuntimeError("Tutorial validation did not pass; inspect " + str(output))
                return report
            if time.monotonic() - last_update >= 5:
                print(report.get("settling") or report.get("progress") or
                      "Initializing the native tutorial stage...", flush=True)
                last_update = time.monotonic()
        time.sleep(.25)
    raise TimeoutError("Tutorial validation did not finish; inspect " + str(output))


def capture_once(path, report):
    path = path.resolve()
    if not path.is_relative_to(ROOT) or path.suffix.lower()!=".png":
        raise RuntimeError("Use a PNG screenshot path inside the workspace")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary = path.with_name(path.stem+"-capture-"+str(time.time_ns())+".png")
    request({"action":"screenshot","output":str(temporary)})
    started = time.monotonic()
    while not temporary.exists():
        if time.monotonic()-started>30:
            raise TimeoutError("Native tutorial screenshot was not saved: "+str(path))
        time.sleep(.1)
    temporary.replace(path)
    print("Native viewport captured:",path,flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Uses the original Emil animation from Epic's tutorial. This path does not run MuJoCo. "
               "Uses native Flesh for muscles and the coupled subcutaneous layer.",
    )
    parser.add_argument("--stage", choices=STAGES, default="passive")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Create/open the stage without starting simulation")
    parser.add_argument("--open-graph", action="store_true",
                        help="Open the prepared stage's Dataflow graph")
    parser.add_argument("--pause", action="store_true",
                        help="Hold the selected original-animation time")
    parser.add_argument("--time", type=float, default=0., metavar="SECONDS",
                        help="Original Emil animation time (default: 0)")
    parser.add_argument("--test", action="store_true",
                        help="Run a finite native validation and wait for its measured result")
    parser.add_argument("--test-captures", action="store_true",
                        help="Save the requested validation poses; requires --test")
    parser.add_argument("--record-cache", action="store_true",
                        help="Record 0–3 s with the native Chaos Flesh USD adapter; implies --test")
    parser.add_argument("--play-cache", action="store_true",help="Play a matching native cache with constitutive FEM disabled")
    parser.add_argument("--test-loop", action="store_true",help="Validate a cached cycle and its restart; requires --play-cache")
    parser.add_argument("--ml-skin", action="store_true",help="Use the matching trained native Neural Morph; requires --stage skin or curves with --play-cache")
    parser.add_argument("--ml-asset", metavar="/Game/PATH",
                        help="Saved trained ML asset with --ml-skin; defaults to PoseV2 for skin or CurvesV1 for curves")
    parser.add_argument("--capture", type=Path, metavar="PNG",
                        help="Save the current editor view and its report")
    parser.add_argument("--timeout", type=float, default=300., metavar="SECONDS",
                        help="Maximum wait for one preparation request (default: 300)")
    parser.add_argument("--test-timeout", type=float, default=1200., metavar="SECONDS",
                        help="Maximum wait for finite validation (default: 1200)")
    args = parser.parse_args()
    if args.test_loop:
        args.test = True
        if not args.play_cache: parser.error("--test-loop requires --play-cache")
    if args.ml_skin and (not args.play_cache or args.stage not in ("skin","curves")):
        parser.error("--ml-skin requires --stage skin or curves with --play-cache and a trained matching model")
    if args.ml_asset and (not args.ml_skin or not args.ml_asset.startswith("/Game/")):
        parser.error("--ml-asset requires --ml-skin and a /Game/ asset path")
    if args.record_cache:
        args.test = True
        if args.pause:
            parser.error("--record-cache plays the source animation; omit --pause")
        if args.test_captures:
            parser.error("Capture poses during cache playback; recording requires consecutive native frames")
    if args.play_cache and (args.record_cache or args.stage in ("source","volume")):
        parser.error("--play-cache requires a simulation stage and cannot be combined with recording")
    if args.play_cache and args.pause:
        parser.error("Use the editor Pause control during native streamed playback")
    if args.play_cache and args.time!=0:
        parser.error("Native streamed playback currently starts at --time 0")
    if args.stage=="curves" and args.record_cache:
        parser.error("Use the separate curve dataset recorder; --play-cache views a completed curve dataset")
    if args.stage=="curves" and args.time>10/30:
        parser.error("The native curve-sampling clip spans 0–1/3 s")
    if args.time < 0:
        parser.error("--time must be nonnegative")
    if args.test and args.time!=0:
        parser.error("Finite tutorial tests start at --time 0")
    if args.timeout <= 0 or args.test_timeout <= 0:
        parser.error("Timeouts must be positive")
    if args.test_captures and not args.test:
        parser.error("--test-captures requires --test")
    if args.test and (args.prepare_only or args.stage in ("source", "volume")):
        parser.error("--test requires a simulation stage without --prepare-only")

    # First ML-plugin startup may install Epic's pinned Python dependencies.
    session = ensure_editor("tutorial",startup_timeout=900.)
    request({"action": "stop"})
    for _ in range(50):
        inspection = request({"action": "inspect"})
        if "UEDPIE_" not in inspection.get("world", ""):
            break
        time.sleep(.1)
    else:
        raise TimeoutError("The previous Play session did not stop")

    print("Preparing Epic tutorial, right arm:", args.stage, flush=True)
    prepared = request({"action": "prepare", "stage": args.stage,"record":args.record_cache,"cached":args.play_cache}, timeout=args.timeout)
    if args.open_graph:
        request({"action": "open_graph", "stage": args.stage})
    if args.prepare_only or args.stage == "volume":
        show_editor(session)
        if args.capture:
            capture_once(args.capture, prepared)
        print("Right-arm tutorial stage prepared:", args.stage, flush=True)
        return
    if args.stage == "source":
        result = request({"action": "pose", "stage": "source",
                          "playing": not args.pause, "time": args.time})
        show_editor(session)
        if args.capture:
            capture_once(args.capture, result)
        print("Original Emil animation | right arm | " +
              ("paused" if args.pause else "playing"), flush=True)
        return

    result = request({"action": "run", "stage": args.stage, "testing": args.test,
                      "capture": args.test_captures, "paused": args.pause, "time": args.time,"record":args.record_cache,"cached":args.play_cache,"loop_testing":args.test_loop,"ml_skin":args.ml_skin,"ml_asset":args.ml_asset})
    output = Path(result["output"])
    print("Tutorial report:", output / "emil.json", flush=True)
    show_editor(session)
    # The runtime captures its own viewport. Desktop grabbing would observe the
    # user's input desktop even when this editor lives on an isolated desktop.
    if args.test:
        report = wait_for_test(output, args.test_timeout)
        if args.record_cache:
            for _ in range(50):
                if "UEDPIE_" not in request({"action":"inspect"}).get("world",""):
                    break
                time.sleep(.1)
            cache = request({"action":"finalize_cache"})
            report["native_cache"] = cache
            samples = [a for a in cache.get("usd_metadata",{}).get("animated_attributes",[]) if a["attribute"]=="points"]
            if len(samples)!=1 or samples[0]["samples"]<91 or samples[0]["last_time"]-samples[0]["first_time"]<2.9999:
                report["ok"] = False
                report["error"] = "Native USD did not flush the complete 0–3 s interval"
            (output/"emil.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
            if not report["ok"]:
                raise RuntimeError(report["error"])
            target = ROOT/"data/epic/emil/tutorial-right/cache.json"
            target.write_text(json.dumps({"stage":args.stage,"recording":str(output),**cache},indent=2),encoding="utf-8")
            print(json.dumps(cache,indent=2),flush=True)
    else:
        report = result
        if args.capture:
            started = time.monotonic()
            while time.monotonic() - started < 30:
                current = read_report(output)
                if current and current.get("error"):
                    raise RuntimeError(str(current["error"]))
                if current and (current.get("progress") or current.get("states")):
                    report = current
                    break
                time.sleep(.1)
            else:
                raise TimeoutError("The tutorial view did not initialize for capture; inspect " + str(output))
    if args.capture:
        capture_once(args.capture, report)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, TimeoutError, subprocess.CalledProcessError) as error:
        print("Emil tutorial: " + str(error), file=sys.stderr, flush=True)
        raise SystemExit(1)
