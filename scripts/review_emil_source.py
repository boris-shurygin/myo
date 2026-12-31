"""Pose the original Emil meshes in the already open guarded editor, without Flesh."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import ctypes as ct
from ctypes import wintypes as wt
from unreal_session import load_session,session_window

ROOT = Path(__file__).resolve().parents[1]


def request(value):
    result = subprocess.run([sys.executable,str(ROOT/"scripts/unreal_session.py"),
        "--script",str(ROOT/"integrations/unreal/scripts/emil_source_review.py"),
        "--args",json.dumps(value),"--timeout","60"],capture_output=True,text=True)
    if result.returncode:
        raise RuntimeError(result.stdout.strip() or result.stderr.strip())
    return json.loads(result.stdout)["result"]


def ensure_editor(scene="source-review",startup_timeout=90.):
    session = load_session()
    if session is not None:
        if session_window(session) is None:
            raise RuntimeError("UE is running on another Windows desktop. Its window is not visible here; "
                "the existing session must be closed before starting the source viewer on this desktop.")
        return session
    folder = ROOT/".cache/unreal"
    folder.mkdir(parents=True,exist_ok=True)
    log_path = folder/"source-launcher.log"
    print("Starting Unreal Editor on this desktop; waiting for the source model...",flush=True)
    with log_path.open("w",encoding="utf-8") as log:
        monitor = subprocess.Popen([sys.executable,str(ROOT/"scripts/profile_unreal.py"),
            "--stage","editor","--emil-step",scene,"--seconds","0","--visible",
            "--cores","all","--normal-priority","--fps","30","--job-gib","8"],
            cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW)
    started = time.monotonic()
    while time.monotonic()-started<startup_timeout:
        session = load_session()
        if session is not None and session_window(session) is not None:
            return session
        if monitor.poll() is not None:
            raise RuntimeError("UE launch failed; see "+str(log_path)+"\n"+log_path.read_text(encoding="utf-8")[-3000:])
        time.sleep(.2)
    raise TimeoutError("UE did not become ready within "+str(startup_timeout)+" seconds. Monitor log: "+str(log_path))


def show_editor(session):
    hwnd = session_window(session)
    if hwnd is None:
        raise RuntimeError("The editor window is not on this desktop")
    api = ct.WinDLL("user32",use_last_error=True)
    api.ShowWindow.argtypes = [wt.HWND,ct.c_int]
    api.SetForegroundWindow.argtypes = [wt.HWND]
    api.IsIconic.argtypes = [wt.HWND]
    if api.IsIconic(hwnd):
        api.ShowWindow(hwnd,9)
    api.SetForegroundWindow(hwnd)
    print("Model shown in the MyoD1 Unreal Editor window (PID "+str(session["pid"])+").",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup",action="store_true",help="Create/open the independent source-only map")
    parser.add_argument("--side",choices=("right","left"),default="right")
    parser.add_argument("--clip",choices=("reference","lift","rom"),default="lift")
    parser.add_argument("--time",type=float)
    parser.add_argument("--play",action="store_true",help="Loop the original animation in the editor")
    parser.add_argument("--full",action="store_true",help="Show the original complete muscle mesh instead of the isolated biceps")
    parser.add_argument("--framing",choices=("elbow","arm"),default="elbow")
    parser.add_argument("--azimuth",type=float)
    parser.add_argument("--distance",type=float)
    parser.add_argument("--capture",type=Path,help="Save an editor window PNG and a source-only JSON report")
    parser.add_argument("--report",action="store_true",help="Print the complete geometry report as JSON")
    args = parser.parse_args()
    if args.time is None:
        args.time = 2. if args.play and args.clip!="reference" else 0.
    if args.azimuth is None:
        args.azimuth = 90. if args.side=="right" else 270.
    session = ensure_editor()
    clip = {"reference":"reference","lift":"ANIM_Emil_liftWeights","rom":"ANIM_Emil_MH_techROM"}[args.clip]
    request({"action":"setup" if args.setup else "pose","clip":clip,"time":args.time,
        "playing":args.play,"full_muscles":args.full,"side":args.side})
    camera = request({"action":"view","framing":args.framing,"azimuth":args.azimuth,
        "distance":args.distance if args.distance is not None else (240. if args.framing=="arm" else 65.)})
    report = request({"action":"inspect"})
    report.update({"clip":clip,"time":args.time,"playing":args.play,"camera":camera})
    if args.capture:
        args.capture.parent.mkdir(parents=True,exist_ok=True)
        args.capture.with_suffix(".json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        subprocess.run([sys.executable,str(ROOT/"scripts/capture_unreal_session.py"),str(args.capture),"--once"],check=True)
    show_editor(session)
    if args.report:
        print(json.dumps(report,indent=2))
    else:
        print("Source clip:",args.clip,"|",("looping" if args.play else "paused"),
              "| arm:",report["side"],"| muscles:",("all" if args.full else "biceps"),"| Flesh actors:",report["flesh_actors"])


if __name__=="__main__":
    try:
        main()
    except (RuntimeError,TimeoutError,subprocess.CalledProcessError) as error:
        print("Source viewer: "+str(error),file=sys.stderr,flush=True)
        raise SystemExit(1)
