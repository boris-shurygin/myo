"""Submit a workspace script to the already running guarded Unreal Editor."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
import time
import uuid
import ctypes as ct
from ctypes import wintypes as wt

ROOT = Path(__file__).resolve().parents[1]


def load_session():
    """Reject stale markers and PID reuse instead of queuing requests to a dead editor."""
    from unreal_profile_win32 import open_process, get_exit, get_image, close_handle
    path = ROOT/".cache/unreal/editor-session.json"
    if not path.exists():
        return None
    session = json.loads(path.read_text(encoding="utf-8"))
    handle = open_process(0x1000,False,session["pid"])
    if not handle:
        return None
    try:
        code = wt.DWORD()
        name = ct.create_unicode_buffer(32768)
        length = wt.DWORD(len(name))
        if (not get_exit(handle,ct.byref(code)) or code.value!=259 or
                not get_image(handle,0,name,ct.byref(length)) or Path(name.value).name!="UnrealEditor.exe"):
            return None
    finally:
        close_handle(handle)
    return session


def session_window(session):
    """EnumWindows only sees windows on the caller's desktop."""
    api = ct.WinDLL("user32",use_last_error=True)
    api.GetWindowThreadProcessId.argtypes = [wt.HWND,ct.POINTER(wt.DWORD)]
    api.IsWindowVisible.argtypes = [wt.HWND]
    api.GetWindowRect.argtypes = [wt.HWND,ct.POINTER(wt.RECT)]
    callback_type = ct.WINFUNCTYPE(wt.BOOL,wt.HWND,wt.LPARAM)
    windows = []
    @callback_type
    def visit(hwnd,param):
        pid = wt.DWORD()
        api.GetWindowThreadProcessId(hwnd,ct.byref(pid))
        if pid.value==session["pid"] and api.IsWindowVisible(hwnd):
            rect = wt.RECT()
            api.GetWindowRect(hwnd,ct.byref(rect))
            windows.append(((rect.right-rect.left)*(rect.bottom-rect.top),hwnd))
        return True
    api.EnumWindows(visit,0)
    return max(windows)[1] if windows else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--script",type=Path)
    parser.add_argument("--action",choices=("inspect","prepare","play","stop"),default="inspect")
    parser.add_argument("--step",default="rebuild-biceps-bones")
    parser.add_argument("--capture",action="store_true",help="Capture paused review poses from the visible editor")
    parser.add_argument("--args",type=json.loads,default={})
    parser.add_argument("--args-file",type=Path,help="Read script arguments as UTF-8 JSON")
    parser.add_argument("--timeout",type=float,default=60.)
    args = parser.parse_args()
    if args.args_file:
        args.args = json.loads(args.args_file.read_text(encoding="utf-8-sig"))
    if args.script is None:
        args.script = ROOT/"integrations/unreal/scripts/emil_session_job.py"
        args.args = {"action":args.action,"step":args.step,"capture":args.capture}
    session = load_session()
    if session is None:
        parser.error("No running editor session. Launch view-emil-source.cmd first.")
    folder = Path(session["directory"])
    request = {"action":"inspect"}
    if args.script:
        script = args.script.resolve()
        request = {"action":"script","script":script.relative_to(ROOT).as_posix(),"args":args.args}
    name = f"{time.time_ns()}-{uuid.uuid4().hex}"
    path = folder/"requests"/(name+".json")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(request),encoding="utf-8")
    start = time.monotonic()
    temporary.replace(path)
    response = folder/(name+".result.json")
    next_health_check = start
    while not response.exists():
        if time.monotonic() >= next_health_check:
            running = load_session()
            if running is None or running["pid"] != session["pid"]:
                reason = "editor process exited"
                summary = folder/"summary.json"
                if summary.is_file():
                    status = json.loads(summary.read_text(encoding="utf-8"))
                    reason = status.get("stop_reason") or (
                        status.get("status") if status.get("status") != "running" else None) or reason
                raise RuntimeError(f"Editor stopped during request {name}: {reason}; inspect {folder}")
            next_health_check = time.monotonic()+.5
        if time.monotonic()-start>args.timeout:
            raise TimeoutError(f"Editor did not finish request {name}; inspect {folder}")
        time.sleep(.05)
    result = json.loads(response.read_text(encoding="utf-8"))
    result["round_trip_seconds"] = time.monotonic()-start
    print(json.dumps(result,indent=2),flush=True)
    if result["ok"] and args.capture and args.action=="play":
        capture = subprocess.run([sys.executable,str(ROOT/"scripts/capture_unreal_session.py"),
            result["result"]["output"]],creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        raise SystemExit(capture.returncode)
    raise SystemExit(0 if result["ok"] else 1)


if __name__=="__main__":
    main()
