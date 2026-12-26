"""Capture one owned Unreal window on the Codex desktop, including its HUD."""

import argparse
import ctypes as ct
from ctypes import wintypes as wt
from pathlib import Path
import time

from capture_unreal_session import editor_window, print_window
from unreal_profile_win32 import open_process, get_image, get_exit, close_handle


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pid',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    output=args.output.resolve()
    root=Path(__file__).resolve().parents[1]
    if not output.is_relative_to(root/'.cache/unreal'):raise ValueError('Capture outside workspace cache')
    api=ct.WinDLL('user32');api.GetThreadDesktop.argtypes=[wt.DWORD];api.GetThreadDesktop.restype=wt.HANDLE
    api.GetUserObjectInformationW.argtypes=[wt.HANDLE,ct.c_int,ct.c_void_p,wt.DWORD,ct.POINTER(wt.DWORD)]
    name,length=ct.create_unicode_buffer(512),wt.DWORD()
    if not api.GetUserObjectInformationW(api.GetThreadDesktop(ct.WinDLL('kernel32').GetCurrentThreadId()),2,
        name,ct.sizeof(name),ct.byref(length)) or not name.value.startswith('CodexSandboxDesktop'):
        raise RuntimeError('Automated window capture must stay on the Codex desktop')
    handle=open_process(0x1000,False,args.pid)
    if not handle:raise RuntimeError('The owned Unreal process has exited')
    try:
        code=wt.DWORD();path=ct.create_unicode_buffer(32768);size=wt.DWORD(len(path))
        if not get_exit(handle,ct.byref(code)) or code.value!=259 or not get_image(handle,0,path,ct.byref(size)) or Path(path.value).name!='UnrealEditor.exe':
            raise RuntimeError('Capture target is not a running Unreal editor/game')
    finally:close_handle(handle)
    time.sleep(.3)
    output.parent.mkdir(parents=True,exist_ok=True)
    print_window(editor_window(args.pid)).save(output)


if __name__=='__main__':main()
