"""Send camera keys only to the owned RLMuscle window on the Codex desktop."""

import argparse
import ctypes as ct
from ctypes import wintypes as wt
import json
import math
from pathlib import Path
import time

from capture_unreal_session import editor_window
from rlmuscle_stream import atomic_json,read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--solver', action='store_true', help='Also verify activation, pause, isolation, and Esc exit')
    parser.add_argument('--motion', action='store_true', help='Verify source-frame keyboard control and moving bone readback')
    parser.add_argument('--physical',action='store_true',help='Verify MuJoCo target/effort/mode keys')
    parser.add_argument('--schedule',action='store_true',help='Verify Space holds physics while tissues run; P pauses all')
    args = parser.parse_args()
    output = args.output.resolve(strict=True)
    if not output.is_relative_to(Path(__file__).resolve().parents[1]/'.cache/unreal'):
        raise ValueError('Expected owned session')
    user = ct.WinDLL('user32', use_last_error=True)
    user.GetThreadDesktop.argtypes = [wt.DWORD]; user.GetThreadDesktop.restype = wt.HANDLE
    user.GetUserObjectInformationW.argtypes = [wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD, ct.POINTER(wt.DWORD)]
    name, length = ct.create_unicode_buffer(512), wt.DWORD()
    if not user.GetUserObjectInformationW(user.GetThreadDesktop(ct.WinDLL('kernel32').GetCurrentThreadId()),
        2, name, ct.sizeof(name), ct.byref(length)) or not name.value.startswith('CodexSandboxDesktop'):
        raise RuntimeError('Automated input requires the isolated desktop')
    pid = json.loads((output/'pids.json').read_text())['game']
    sample = json.loads((output/'resource-live.json').read_text())
    if pid not in {p['pid'] for p in sample['job']['processes'] if p['name']=='UnrealEditor.exe'}:
        raise RuntimeError('UE PID is not in this guarded job')
    hwnd = editor_window(pid)
    user.PostMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
    user.GetWindowThreadProcessId.argtypes = [wt.HWND, ct.POINTER(wt.DWORD)]
    def report(): return read_json(output/'mesh-readback.json')
    def wait(predicate):
        until = time.monotonic()+8
        while time.monotonic()<until:
            value = report()
            if predicate(value): return value
            time.sleep(.1)
        raise RuntimeError('Keyboard operation was not acknowledged')
    def key(letter, hold=.4):
        actual = wt.DWORD(); user.GetWindowThreadProcessId(hwnd, ct.byref(actual))
        if actual.value != pid: raise RuntimeError('Window ownership changed')
        code = ord(letter); scan = user.MapVirtualKeyW(code, 0)
        if not user.PostMessageW(hwnd, 0x100, code, 1|(scan<<16)): raise ct.WinError(ct.get_last_error())
        try: time.sleep(hold)
        finally: user.PostMessageW(hwnd, 0x101, code, 1|(scan<<16)|(1<<30)|(1<<31))
    before = report()['camera']
    scene=read_json(output/'scene.json')
    framing=scene['vertices']+scene['bones']['vertices']
    extent=max(max(p[i] for p in framing)-min(p[i] for p in framing) for i in range(3))
    front=scene['front']
    reset_yaw=math.atan2(front[1],front[0]);reset_pitch=scene.get('camera_pitch',.06)
    if scene.get('solver_options',{}).get('mujoco'):
        axis=list(scene['physics_model']['axis'])
        if scene.get('camera_prefer_biceps_front') and sum(axis[i]*front[j] for j,i in enumerate((0,2,1)))<0:
            axis=[-v for v in axis]
        reset_yaw=math.atan2(axis[2],axis[0]);reset_pitch=math.asin(axis[1])
    expected_reset=dict(yaw=reset_yaw,pitch=reset_pitch,distance_cm=extent*2.8)
    key('A'); orbit = wait(lambda r: abs(r['camera']['yaw']-before['yaw'])>.1)
    key('W'); pitch = wait(lambda r: r['camera']['pitch']-before['pitch']>.1)
    key('Q'); zoom = wait(lambda r: r['camera']['distance_cm']<before['distance_cm']*.98)
    key('R', .1); reset = wait(lambda r: all(abs(r['camera'][k]-v)<.001 for k,v in expected_reset.items()))
    result = dict(ok=True, method='WM_KEYDOWN/UP to owned sandbox HWND',
        pid=pid, before=before, orbit=orbit['camera'], pitch=pitch['camera'], zoom=zoom['camera'], reset=reset['camera'],
        expected_reset=expected_reset)
    if args.schedule:
        settings=read_json(output/'solver-settings.json')
        options=read_json(output/'scene.json')['solver_options']
        if options.get('biceps_profile')=='aniso-volume':
            assert settings['biceps_profile']['rest_topology_fibers_exact']
            assert settings['biceps_profile']['volume_tets']==3938
            materials=read_json(output/'viewer-live.json')['material_readback']
            assert materials['R_bicepsBrachialis'].endswith('M_BicepsMask.M_BicepsMask')
        if options.get('soft_bindings'):
            assert settings['soft_bone_stiffness']==options['soft_bone_stiffness']
            assert settings['soft_bone_stiffness_min']==settings['soft_bone_stiffness_max']==options['soft_bone_stiffness']
            assert settings['soft_bone_constraints']>0
        def wait_schedule(predicate):
            until=time.monotonic()+40
            while time.monotonic()<until:
                value=read_json(output/'viewer-live.json')
                if predicate(value):return value
                time.sleep(.1)
            raise RuntimeError('Motion/tissue clock control not acknowledged')
        wait_schedule(lambda r:r.get('physics') is not None)
        key(' ',.15)
        held=wait_schedule(lambda r:r.get('physics',{}).get('motion_paused') is True)
        start=held['last_state']['step'];packet=held['physics']
        settled=wait_schedule(lambda r:r.get('physics',{}).get('motion_paused') and r['last_state']['step']>=start+3)
        for field in ('time_s','physics_steps','qpos','qvel','activation_by_group'):
            assert settled['physics'][field]==packet[field],field
        assert settled['last_state']['bone_frame']==held['last_state']['bone_frame']
        assert settled['physics']['tissue_steps_at_pose']>packet['tissue_steps_at_pose']
        assert settled['physics']['activation_transfer_max_error']<1e-6
        from capture_unreal_session import print_window
        print_window(hwnd).save(output/'motion-held-tissues-running.png')
        key('P',.15)
        frozen=wait_schedule(lambda r:r['paused'] and (output/'solver-pause.json').exists()
            and read_json(output/'solver-pause.json')['command_sequence']==r['command_sequence'])
        step=read_json(output/'solver-pause.json')['step']
        wait_schedule(lambda r:r['last_state']['step']==step)
        time.sleep(1.2)
        assert read_json(output/'viewer-live.json')['last_state']['step']==step
        key('P',.15)
        resumed_tissues=wait_schedule(lambda r:not r['paused'] and r['last_state']['step']>=step+2)
        assert resumed_tissues['physics']['time_s']==packet['time_s']
        key(' ',.15)
        resumed=wait_schedule(lambda r:not r.get('physics',{}).get('motion_paused',True)
            and r['physics']['time_s']>packet['time_s'])
        result['schedule']=dict(ok=True,held_time_s=packet['time_s'],held_qpos=packet['qpos'],
            held_activation=packet['activation_by_group'],tissue_step_before=start,
            tissue_step_after=settled['last_state']['step'],full_pause_step=step,
            physics_time_after_resume_s=resumed['physics']['time_s'],held_bone_frame=held['last_state']['bone_frame'],
            soft_bone_stiffness=settings['soft_bone_stiffness'],soft_bone_constraints=settings['soft_bone_constraints'])
    if args.physical:
        def wait_physics(predicate):
            until=time.monotonic()+15
            while time.monotonic()<until:
                value=read_json(output/'viewer-live.json')
                if predicate(value):return value
                time.sleep(.1)
            raise RuntimeError('Physical keyboard control not acknowledged')
        initial=wait_physics(lambda r:r.get('physics') is not None)['physics']['target_deg']
        key(chr(0x26),.1)
        raised=wait_physics(lambda r:abs(r['physics']['target_deg']-initial-5)<.001)
        key(chr(0x28),.1)
        lowered=wait_physics(lambda r:abs(r['physics']['target_deg']-initial)<.001)
        key('Z',.1);released=wait_physics(lambda r:r['physics']['effort']==0)
        key('X',.1);engaged=wait_physics(lambda r:r['physics']['effort']==1)
        key('4',.1);wait_physics(lambda r:r['mode']==4)
        from capture_unreal_session import print_window
        print_window(hwnd).save(output/'physical-overlay.png')
        key('1',.1);restored=wait_physics(lambda r:r['mode']==1)
        if scene.get('solver_options',{}).get('biceps_profile')=='aniso-volume':
            assert restored['material_readback']['R_bicepsBrachialis'].endswith('M_BicepsMask.M_BicepsMask')
        key('I',.15);wait_physics(lambda r:r['physics'].get('isometric') is True)
        key('X',.15);wait_physics(lambda r:r['physics']['requested_biceps_excitation']==1)
        key('Z',.15);wait_physics(lambda r:r['physics']['requested_biceps_excitation']==0)
        key('I',.15);wait_physics(lambda r:r['physics'].get('isometric') is False)
        key('X',.15);wait_physics(lambda r:r['physics']['effort']==1)
        result['physical_keys']=dict(target_before=initial,target_raised=raised['physics']['target_deg'],
            target_restored=lowered['physics']['target_deg'],release=0,effort=1,modes=[4,1],isometric_keys=True)
    if args.solver:
        def wait_view(predicate):
            until = time.monotonic()+50
            while time.monotonic()<until:
                value = json.loads((output/'viewer-live.json').read_text())
                if predicate(value): return value
                time.sleep(.1)
            raise RuntimeError('Solver control was not acknowledged')
        wait_view(lambda r:r.get('last_state') is not None)
        if args.motion:
            key(chr(0x26))
            moved = wait_view(lambda r:r['last_state']['bone_frame']>=11)
            atomic_json(output/'test-control.json',dict(bone_frame=40))
            moved = wait_view(lambda r:r['last_state']['bone_frame']==40)
            native = wait(lambda r:40 in r.get('bone_frames',[]))
            assert native['bone_error_cm']<.0001
            from capture_unreal_session import print_window
            print_window(hwnd).save(output/'motion-40.png')
            result.update(actual_bone_frame=moved['last_state']['bone_frame'],bone_readback=native)
        key('X'); active = wait_view(lambda r:r['last_state']['activation']==1.)
        key('B'); wait_view(lambda r:r['only_biceps'])
        key('B'); wait_view(lambda r:not r['only_biceps'])
        key('Z'); relaxed = wait_view(lambda r:r['last_state']['activation']==0.)
        key('P'); wait(lambda r:r['paused'])
        time.sleep(1)
        step = json.loads((output/'viewer-live.json').read_text())['last_state']['step']
        time.sleep(1.2)
        assert json.loads((output/'viewer-live.json').read_text())['last_state']['step'] == step
        key('P'); wait(lambda r:not r['paused'])
        result.update(actual_activation_X=active['last_state']['activation'], actual_activation_Z=relaxed['last_state']['activation'],
                      biceps_isolation=True, paused_step=step, escape_requested=True)
    atomic_json(output/'keyboard-validation.json', result)
    if args.solver or args.schedule: key(chr(27), .1)
    print('Camera keyboard checks passed')


if __name__ == '__main__': main()
