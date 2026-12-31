"""Capture requested paused poses from the existing editor window."""

import argparse
import ctypes as ct
from ctypes import wintypes as wt
import json
from pathlib import Path
import time
from PIL import Image, ImageGrab


def print_window(hwnd):
    """Ask DWM to render the owned window, even when the desktop has no focus."""
    api = ct.WinDLL("user32",use_last_error=True)
    gdi = ct.WinDLL("gdi32",use_last_error=True)
    api.GetWindowRect.argtypes = [wt.HWND,ct.POINTER(wt.RECT)]
    api.GetWindowDC.argtypes = [wt.HWND]
    api.GetWindowDC.restype = wt.HDC
    api.ReleaseDC.argtypes = [wt.HWND,wt.HDC]
    api.PrintWindow.argtypes = [wt.HWND,wt.HDC,wt.UINT]
    gdi.CreateCompatibleDC.argtypes = [wt.HDC]
    gdi.CreateCompatibleDC.restype = wt.HDC
    gdi.CreateDIBSection.argtypes = [wt.HDC,ct.c_void_p,wt.UINT,ct.POINTER(ct.c_void_p),wt.HANDLE,wt.DWORD]
    gdi.CreateDIBSection.restype = wt.HBITMAP
    gdi.SelectObject.argtypes = [wt.HDC,wt.HANDLE]
    gdi.SelectObject.restype = wt.HANDLE
    gdi.DeleteObject.argtypes = [wt.HANDLE]
    gdi.DeleteDC.argtypes = [wt.HDC]
    class Header(ct.Structure):
        _fields_ = [("size",wt.DWORD),("width",wt.LONG),("height",wt.LONG),("planes",wt.WORD),
                    ("bits",wt.WORD),("compression",wt.DWORD),("image_size",wt.DWORD),
                    ("xppm",wt.LONG),("yppm",wt.LONG),("used",wt.DWORD),("important",wt.DWORD)]
    rect = wt.RECT()
    api.GetWindowRect(hwnd,ct.byref(rect))
    width,height = rect.right-rect.left,rect.bottom-rect.top
    header = Header(ct.sizeof(Header),width,-height,1,32,0,width*height*4,0,0,0,0)
    source = api.GetWindowDC(hwnd)
    target = gdi.CreateCompatibleDC(source)
    pixels = ct.c_void_p()
    bitmap = gdi.CreateDIBSection(source,ct.byref(header),0,ct.byref(pixels),None,0)
    previous = gdi.SelectObject(target,bitmap)
    try:
        if not api.PrintWindow(hwnd,target,2):
            raise RuntimeError("PrintWindow could not capture the editor")
        return Image.frombytes("RGB",(width,height),ct.string_at(pixels,width*height*4),"raw","BGRX")
    finally:
        gdi.SelectObject(target,previous)
        gdi.DeleteObject(bitmap)
        gdi.DeleteDC(target)
        api.ReleaseDC(hwnd,source)


def capture_editor(hwnd,path):
    api = ct.WinDLL("user32",use_last_error=True)
    api.GetForegroundWindow.restype = wt.HWND
    api.SetForegroundWindow.argtypes = [wt.HWND]
    api.ShowWindow.argtypes = [wt.HWND,ct.c_int]
    api.IsIconic.argtypes = [wt.HWND]
    api.SetWindowPos.argtypes = [wt.HWND,wt.HWND,ct.c_int,ct.c_int,ct.c_int,ct.c_int,wt.UINT]
    api.GetWindowRect.argtypes = [wt.HWND,ct.POINTER(wt.RECT)]
    api.GetWindowThreadProcessId.argtypes = [wt.HWND,ct.POINTER(wt.DWORD)]
    api.AttachThreadInput.argtypes = [wt.DWORD,wt.DWORD,wt.BOOL]
    kernel = ct.WinDLL("kernel32")
    if api.IsIconic(hwnd):
        api.ShowWindow(hwnd,9)
    foreground = api.GetForegroundWindow()
    current_thread = kernel.GetCurrentThreadId()
    foreground_thread = api.GetWindowThreadProcessId(foreground,None)
    attached = foreground_thread!=current_thread and api.AttachThreadInput(current_thread,foreground_thread,True)
    try:
        api.SetForegroundWindow(hwnd)
    finally:
        if attached:
            api.AttachThreadInput(current_thread,foreground_thread,False)
    # PrintWindow can return an old D3D frame while the editor is occluded.
    # Expose only this owned window briefly, then restore its normal z-order.
    flags = 0x1|0x2|0x10|0x40  # keep position/size, no activation, show
    if not api.SetWindowPos(hwnd,wt.HWND(-1),0,0,0,0,flags):
        raise ct.WinError(ct.get_last_error())
    try:
        time.sleep(.7)
        rect = wt.RECT()
        api.GetWindowRect(hwnd,ct.byref(rect))
        frame = ImageGrab.grab(bbox=(rect.left,rect.top,rect.right,rect.bottom),all_screens=True)
    finally:
        api.SetWindowPos(hwnd,wt.HWND(-2),0,0,0,0,flags)
    temporary = path.with_suffix(".tmp")
    frame.save(temporary,format="PNG")
    temporary.replace(path)
    print("Captured",path.name,frame.size,flush=True)


def editor_window(pid):
    api = ct.WinDLL("user32",use_last_error=True)
    api.GetWindowThreadProcessId.argtypes = [wt.HWND,ct.POINTER(wt.DWORD)]
    api.GetWindowRect.argtypes = [wt.HWND,ct.POINTER(wt.RECT)]
    api.IsWindowVisible.argtypes = [wt.HWND]
    callback_type = ct.WINFUNCTYPE(wt.BOOL,wt.HWND,wt.LPARAM)
    candidates = []
    @callback_type
    def visit(hwnd,param):
        owner = wt.DWORD()
        api.GetWindowThreadProcessId(hwnd,ct.byref(owner))
        if owner.value==pid and api.IsWindowVisible(hwnd):
            rect = wt.RECT()
            api.GetWindowRect(hwnd,ct.byref(rect))
            area = (rect.right-rect.left)*(rect.bottom-rect.top)
            candidates.append((area,hwnd))
        return True
    api.EnumWindows(visit,0)
    if not candidates:
        raise RuntimeError("The guarded editor has no visible window")
    return max(candidates)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--once",action="store_true",help="Capture the editor immediately to the output PNG")
    args = parser.parse_args()
    output = args.output.resolve()
    root = Path(__file__).resolve().parents[1]
    session = json.loads((root/".cache/unreal/editor-session.json").read_text())
    hwnd = editor_window(session["pid"])
    if args.once:
        output.parent.mkdir(parents=True,exist_ok=True)
        capture_editor(hwnd,output)
        return 0
    start = time.monotonic()
    while time.monotonic()-start<1200:
        try:
            report = json.loads((output/"emil.json").read_text())
        except (FileNotFoundError,json.JSONDecodeError):
            time.sleep(.1)
            continue
        name = report.get("capture_request")
        if name:
            path = Path(name).resolve()
            if not path.is_relative_to(output):
                raise RuntimeError("Screenshot path escapes the requested report directory")
            if not path.exists():
                time.sleep(.5)
                capture_editor(hwnd,path)
        if report.get("finished") or report.get("error") or report.get("cancelled"):
            print("Review finished:",report.get("ok"),report.get("error",""),flush=True)
            return 0 if report.get("ok") else 1
        time.sleep(.1)
    raise TimeoutError("The editor pose review did not finish within twenty minutes")


if __name__=="__main__":
    raise SystemExit(main())
