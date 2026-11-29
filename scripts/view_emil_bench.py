"""Open the fixed right-arm fixture in a visible, resource-guarded Unreal session."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from review_emil_source import ensure_editor,show_editor

ROOT = Path(__file__).resolve().parents[1]


def request(value,timeout=90):
    result = subprocess.run([sys.executable,str(ROOT/"scripts/unreal_session.py"),"--script",
        str(ROOT/"integrations/unreal/scripts/emil_bench_job.py"),"--args",json.dumps(value),
        "--timeout",str(timeout)],capture_output=True,text=True)
    if result.returncode:
        raise RuntimeError(result.stdout.strip() or result.stderr.strip())
    return json.loads(result.stdout)["result"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup",action="store_true")
    parser.add_argument("--angle",type=float,default=90.)
    parser.add_argument("--stage",choices=("rig","passive","activation","mujoco"),default="rig")
    parser.add_argument("--activation",type=float,default=.85)
    parser.add_argument("--test",action="store_true",help="Run a finite validation and wait for its measured result")
    parser.add_argument("--test-captures",action="store_true",help="Capture settled states during a finite native test")
    parser.add_argument("--pause",action="store_true")
    parser.add_argument("--capture",type=Path)
    args = parser.parse_args()
    session = ensure_editor("bench")
    request({"action":"stop"})
    for _ in range(40):
        result = request({"action":"inspect"})
        if "UEDPIE_" not in result["world"]:
            break
        time.sleep(.1)
    if args.setup or not result["world"].startswith("/Game/Generated/EmilArmBench/"):
        request({"action":"setup"})
    if args.stage!="rig":
        for role in ("Biceps","Brachialis","TricepsLong","TricepsLateral","TricepsMedial"):
            if role+"Driver" not in result.get("components",{}):
                print("Preparing native Flesh:",role,flush=True)
                request({"action":"prepare_flesh","role":role})
        result = request({"action":"run","mode":args.stage,"testing":args.test,"capture":args.test_captures,
            "hold_angle":args.angle if args.pause else None,"activation":args.activation})
        output = Path(result["output"])
        print("Native report:",output/"emil.json",flush=True)
        show_editor(session)
        if args.test_captures:
            subprocess.run([sys.executable,str(ROOT/"scripts/capture_unreal_session.py"),str(output)],check=True)
        elif args.test:
            last_update = 0.
            while True:
                report = json.loads((output/"emil.json").read_text())
                if report.get("finished") or report.get("cancelled"):
                    print(json.dumps(report,indent=2))
                    if not report.get("ok"):
                        raise RuntimeError("Native validation did not pass; inspect "+str(output))
                    return
                if time.monotonic()-last_update>5:
                    print(report.get("settling") or report.get("progress") or "Initializing native solver...",flush=True)
                    last_update = time.monotonic()
                time.sleep(.25)
        return
    result = request({"action":"pose","playing":not args.pause,"angle":args.angle})
    if args.capture:
        args.capture.parent.mkdir(parents=True,exist_ok=True)
        args.capture.with_suffix(".json").write_text(json.dumps(result,indent=2))
        subprocess.run([sys.executable,str(ROOT/"scripts/capture_unreal_session.py"),str(args.capture),"--once"],check=True)
    show_editor(session)
    print("Fixed right-arm bench | "+("paused" if args.pause else "20-130 degrees loop"))


if __name__=="__main__":
    try:
        main()
    except (RuntimeError,TimeoutError,subprocess.CalledProcessError) as error:
        print(str(error),file=sys.stderr)
        raise SystemExit(1)
