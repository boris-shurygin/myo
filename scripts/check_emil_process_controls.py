"""Send keys exclusively to one owned UE window on the Codex sandbox desktop."""

import argparse
import ctypes as ct
from ctypes import wintypes as wt
import json
from pathlib import Path
import time
import traceback

from capture_unreal_session import editor_window,print_window
from unreal_profile_win32 import open_process,get_image,close_handle


def main(pid,directory):
    directory=directory.resolve(strict=True)
    repo=Path(__file__).resolve().parents[1]
    if not directory.is_relative_to(repo/'.cache/unreal'):raise ValueError('Expected an owned diagnostic output folder')
    user=ct.WinDLL('user32',use_last_error=True)
    user.GetThreadDesktop.argtypes=[wt.DWORD];user.GetThreadDesktop.restype=wt.HANDLE
    user.GetUserObjectInformationW.argtypes=[wt.HANDLE,ct.c_int,ct.c_void_p,wt.DWORD,ct.POINTER(wt.DWORD)]
    name,length=ct.create_unicode_buffer(512),wt.DWORD()
    desktop=user.GetThreadDesktop(ct.WinDLL('kernel32').GetCurrentThreadId())
    if not user.GetUserObjectInformationW(desktop,2,name,ct.sizeof(name),ct.byref(length)) or not name.value.startswith('CodexSandboxDesktop'):
        raise RuntimeError('Automated input is allowed only on the isolated desktop')
    handle=open_process(0x1000,False,pid)
    if not handle:raise RuntimeError('The target UE process is not running')
    try:
        image=ct.create_unicode_buffer(32768);size=wt.DWORD(len(image))
        if not get_image(handle,0,image,ct.byref(size)) or Path(image.value).name!='UnrealEditor.exe':
            raise RuntimeError('Unexpected target process image')
    finally:close_handle(handle)
    samples=(directory/'samples.jsonl').read_text(encoding='utf-8').splitlines()
    owned={p['pid'] for p in json.loads(samples[-1])['job']['processes'] if p['name']=='UnrealEditor.exe'}
    if owned!={pid}:raise RuntimeError('The target PID does not belong to this guarded job')
    hwnd=editor_window(pid)
    user.GetWindowThreadProcessId.argtypes=[wt.HWND,ct.POINTER(wt.DWORD)]
    user.PostMessageW.argtypes=[wt.HWND,wt.UINT,wt.WPARAM,wt.LPARAM];user.PostMessageW.restype=wt.BOOL
    user.MapVirtualKeyW.argtypes=[wt.UINT,wt.UINT]
    def report():return json.loads((directory/'process-demo.json').read_text(encoding='utf-8'))
    def wait(predicate,seconds=8.):
        deadline=time.monotonic()+seconds
        while time.monotonic()<deadline:
            value=report()
            if predicate(value):return value
            time.sleep(.1)
        raise RuntimeError('Window-key result did not arrive')
    def press(key,hold=.3):
        actual=wt.DWORD();user.GetWindowThreadProcessId(hwnd,ct.byref(actual))
        if actual.value!=pid:raise RuntimeError('Window ownership changed')
        scan=user.MapVirtualKeyW(key,0)
        if not user.PostMessageW(hwnd,0x100,key,1|(scan<<16)):raise ct.WinError(ct.get_last_error())
        try:time.sleep(hold)
        finally:
            if not user.PostMessageW(hwnd,0x101,key,1|(scan<<16)|(1<<30)|(1<<31)):raise ct.WinError(ct.get_last_error())
    wait(lambda r:r.get('ready'))
    press(0x20)
    paused=wait(lambda r:r['physical_request']['paused'])
    time.sleep(.5);paused=report();simulation_time=paused['packet']['simulation_time_s']
    before=paused['camera']
    press(ord('A'),.6)
    orbit=wait(lambda r:abs(r['camera']['yaw_deg']-before['yaw_deg'])>10.)
    press(ord('W'),.5)
    pitch=wait(lambda r:abs(r['camera']['pitch_deg']-orbit['camera']['pitch_deg'])>8.)
    press(ord('Q'),.4)
    zoom=wait(lambda r:r['camera']['distance_cm']<pitch['camera']['distance_cm']*.98)
    press(ord('R'))
    reset=wait(lambda r:abs(r['camera']['yaw_deg'])<.01 and abs(r['camera']['pitch_deg']-5.)<.01 and abs(r['camera']['distance_cm']-245.)<.01)
    press(ord('4'))
    overlay=wait(lambda r:r['mode']==4)
    if overlay['camera']!=reset['camera'] or overlay['packet']['simulation_time_s']!=simulation_time:
        raise RuntimeError('Camera/mode operations changed the paused physical state or camera')
    press(ord('1'));wait(lambda r:r['mode']==1)
    load=overlay['physical_request']['payload_mass_kg']
    press(0x6B)
    increased=wait(lambda r:r['physical_request']['payload_mass_kg']==load+.5)
    press(0x6D);wait(lambda r:r['physical_request']['payload_mass_kg']==load)
    # Native window capture includes the actual HUD. No focus or mouse changes.
    print_window(hwnd).save(directory/'keyboard-window.png')
    result={'ok':True,'target_pid':pid,'method':'WM_KEYDOWN/UP sent only to the guarded UE HWND on the isolated desktop',
        'orbit':orbit['camera'],'pitch':pitch['camera'],'zoom':zoom['camera'],'reset':reset['camera'],
        'mode4':overlay['mode'],'pause_simulation_time_s':simulation_time,'load_increase_request_kg':increased['physical_request']['payload_mass_kg']}
    (directory/'keyboard-validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    press(0x1B)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pid',type=int,required=True);parser.add_argument('--directory',type=Path,required=True)
    args=parser.parse_args()
    try:main(args.pid,args.directory)
    except Exception:
        (args.directory/'process-error.json').write_text(json.dumps({'error':traceback.format_exc()}),encoding='utf-8')
        raise
