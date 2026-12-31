"""Send test keys only to the UE window belonging to one guarded profile job."""

import argparse
import ctypes as C
from ctypes import wintypes as W
import json
from pathlib import Path
import time


def main(directory, *, minimum_seconds=0., exit_key=False):
    user = C.WinDLL("user32", use_last_error=True)
    callback_type = C.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)
    user.EnumWindows.argtypes = [callback_type, W.LPARAM]
    user.GetWindowThreadProcessId.argtypes = [W.HWND, C.POINTER(W.DWORD)]
    user.GetClientRect.argtypes = [W.HWND, C.POINTER(W.RECT)]
    user.PostMessageW.argtypes = [W.HWND, W.UINT, W.WPARAM, W.LPARAM]
    user.PostMessageW.restype = W.BOOL
    user.MapVirtualKeyW.argtypes = [W.UINT, W.UINT]
    def report():
        try:
            return json.loads((directory / "emil.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
    def wait(predicate, seconds=8):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            value = report()
            if predicate(value):
                return value
            time.sleep(.1)
        raise RuntimeError("Emil control check timed out")
    wait(lambda r: r.get("viewer_ready"), 55)
    deadline = time.monotonic() + minimum_seconds + 15
    while minimum_seconds:
        rows = (directory / "samples.jsonl").read_text().splitlines()
        if json.loads(rows[-1])["elapsed_s"] >= minimum_seconds:
            break
        if time.monotonic() > deadline:
            raise RuntimeError("Viewer did not remain running for the requested interval")
        time.sleep(.5)
    rows = (directory / "samples.jsonl").read_text().splitlines()
    processes = json.loads(rows[-1])["job"]["processes"]
    pids = {p["pid"] for p in processes if p["name"] in ("UnrealEditor.exe", "UnrealEditor-Cmd.exe")}
    if len(pids) != 1:
        raise RuntimeError("Expected exactly one guarded UE process")
    candidates = []
    @callback_type
    def enum(hwnd, _):
        pid, rect = W.DWORD(), W.RECT()
        user.GetWindowThreadProcessId(hwnd, C.byref(pid))
        if pid.value in pids:
            user.GetClientRect(hwnd, C.byref(rect))
            if rect.right - rect.left >= 640 and rect.bottom - rect.top >= 360:
                candidates.append(hwnd)
        return True
    user.EnumWindows(enum, 0)
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one UE game window, found {len(candidates)}")
    hwnd = candidates[0]
    def message(code, key, param):
        if not user.PostMessageW(hwnd, code, key, param):
            raise C.WinError(C.get_last_error())
    def press(vk, hold=.2):
        scan = user.MapVirtualKeyW(vk, 0)
        message(0x100, vk, 1 | scan << 16)
        time.sleep(hold)
        message(0x101, vk, 1 | scan << 16 | 1 << 30 | 1 << 31)
    for number in (2, 3, 1):
        press(ord(str(number)))
        wait(lambda r: "layer_" + str(number) in r.get("input_actions", []))
    press(0x20)
    paused = wait(lambda r: r.get("playback", {}).get("paused"))
    time.sleep(.7)
    if report()["playback"]["time_s"] != paused["playback"]["time_s"]:
        raise RuntimeError("Playback continued while paused")
    press(0x20)
    wait(lambda r: "resume" in r.get("input_actions", []))
    press(ord("A"), .6)
    wait(lambda r: "orbit" in r.get("input_actions", []))
    press(ord("W"), .6)
    wait(lambda r: "zoom" in r.get("input_actions", []))
    press(ord("R"))
    result = wait(lambda r: "camera_reset" in r.get("input_actions", []))
    press(0x73)  # F4: native UE frame timings.
    result = wait(lambda r: "frame_timings" in r.get("input_actions", []))
    if result.get("performance", {}).get("fps", 0) <= 0:
        raise RuntimeError("Viewer did not publish its FPS measurement")
    validation = {"ok": True, "target_pid": next(iter(pids)), "input_actions": result["input_actions"],
                  "pause_time_s": paused["playback"]["time_s"], "method": "WM_KEYDOWN/UP to the guarded UE HWND only"}
    (directory / "controls-validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    # Close this test viewer through its own normal window close event.
    if exit_key:
        press(0x1B)
    else:
        message(0x10, 0, 0)
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--minimum-seconds", type=float, default=0.)
    parser.add_argument("--exit-key", action="store_true")
    args = parser.parse_args()
    main(args.directory, minimum_seconds=args.minimum_seconds, exit_key=args.exit_key)
