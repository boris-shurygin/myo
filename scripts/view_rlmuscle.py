"""Launch an independent UE viewer and an external Warp solver under one job guard."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from rlmuscle_stream import StateStream, atomic_json, read_json
from run_rlmuscle_experiment import gpu_sample
from unreal_profile_win32 import ProcessJob, system_sample

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / 'data/rlmuscle-experiment/ue/RLMuscleViewer.uproject'
ENGINE = Path('C:/Program Files/Epic Games/UE_5.8/Engine/Binaries/Win64/UnrealEditor.exe')
SOURCE = ROOT / 'data/rlmuscle-experiment/source-4958a494a2b0'
INPUT = ROOT / '.cache/rlmuscle/fiber-02'
PYTHON = ROOT / '.cache/rlmuscle/venv/Scripts/python.exe'
GIB = 1024**3


def command(output, prepare=False):
    args = [str(ENGINE), str(PROJECT)]
    if not prepare:
        args += ['/Game/RLMuscle/L_Viewer?game=/Script/Engine.GameModeBase', '-game', '-d3d11',
                 '-windowed', '-ResX=1280', '-ResY=720']
    else:
        args += ['-nullrhi', '-unattended']
    script = ROOT / 'integrations/unreal/scripts/rlmuscle_viewer.py'
    # Installed source: TargetPlatformManager skips UBT under -Multiprocess;
    # TurnkeySupport skips SDK detection under -unattended. Neither is needed
    # for uncooked procedural rendering; keep .NET build tools out of the viewer.
    args += ['-unattended', '-Multiprocess', '-NoSplash', '-NoLiveCoding', '-NoP4', '-NoSound', '-NoAnalytics', '-NoZen',
             '-ddc=InstalledNoZenLocalFallback', '-stdout', '-FullStdOutLogOutput', '-corelimit=6',
             '-UserDir='+str(ROOT / '.cache/unreal/rlmuscle-user'),
             '-ShaderWorkingDir='+str(ROOT / '.cache/unreal/rlmuscle-shaders'),
             '-abslog='+str(output / 'engine.log'),
             '-ini:Engine:[/Script/PythonScriptPlugin.PythonScriptPluginSettings]:bRunPipInstallOnStartup=False']
    if prepare:
        args += ['-ExecutePythonScript='+str(script)]
    else:
        args += ["-ExecCmds=t.MaxFPS 60,r.VSync 0,py import runpy; runpy.run_path(__import__('os').environ['MYO_RLM_SCRIPT'])"]
    return args


def environment(output, prepare=False):
    os.environ.update(MYO_RLM_ROOT=str(ROOT), MYO_RLM_OUTPUT=str(output), MYO_RLM_PREP=str(int(prepare)),
                      MYO_RLM_SCRIPT=str(ROOT / 'integrations/unreal/scripts/rlmuscle_viewer.py'),
                      PYTHONUTF8='1', OMP_NUM_THREADS='6', OPENBLAS_NUM_THREADS='6', MKL_NUM_THREADS='6')
    os.environ['UE-LocalDataCachePath'] = str(ROOT / '.cache/unreal/DerivedDataCache')
    os.environ.update(DOTNET_CLI_HOME=str(ROOT/'.cache/unreal/dotnet-home'), DOTNET_CLI_TELEMETRY_OPTOUT='1')


def child(args):
    output = args.output
    environment(output)
    with (output / 'game-stdout.log').open('wb') as game_log, (output / 'solver.log').open('wb') as solver_log:
        game = subprocess.Popen(command(output), cwd=ROOT, stdout=game_log, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        atomic_json(output / 'pids.json', dict(game=game.pid))
        solver = None
        started = time.monotonic()
        captures = set()
        test_stage, stage_step = 0, 0
        try:
            while game.poll() is None:
                if (output / 'viewer-error.json').exists():
                    raise RuntimeError('UE Python failed; inspect viewer-error.json')
                if solver is None and (output / 'viewer-ready.json').exists():
                    worker_command = [str(PYTHON), '-u', str(ROOT/'scripts/rlmuscle_live.py'),
                        '--mode', 'worker', '--source', str(SOURCE), '--input', str(INPUT), '--output', str(output)]
                    if args.arm_only: worker_command.append('--arm-only')
                    worker_command += ['--contacts',args.contacts]
                    for flag in ('quasistatic','multigrid','bone_motion','source_motion','mujoco'):
                        if getattr(args,flag): worker_command.append('--'+flag.replace('_','-'))
                    worker_command.append('--soft-bindings' if args.soft_bindings else '--no-soft-bindings')
                    worker_command+=['--soft-bone-stiffness',str(args.soft_bone_stiffness)]
                    worker_command+=['--biceps-profile',args.biceps_profile]
                    worker_command.append('--inter-muscle-links' if args.inter_muscle_links else '--no-inter-muscle-links')
                    worker_command.append('--closed-bones' if args.closed_bones else '--no-closed-bones')
                    if args.replay:
                        worker_command=[sys.executable,'-u',str(ROOT/'scripts/rlmuscle_bicep_stand.py'),
                                        '--replay','--input',str(args.replay),'--output',str(output)]
                    solver = subprocess.Popen(worker_command,
                        cwd=SOURCE, stdout=solver_log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
                    atomic_json(output / 'pids.json', dict(game=game.pid, solver=solver.pid))
                if solver is not None and solver.poll() is not None and not (output / 'STOP').exists():
                    request = read_json(output/'command.json')
                    if not request.get('stop') or solver.returncode != 0:
                        raise RuntimeError('External solver exited unexpectedly; inspect solver.log')
                if args.test_replay and (output/'viewer-live.json').exists() and test_stage<2:
                    live=read_json(output/'viewer-live.json');state=live.get('last_state')
                    ready=state is not None and (state['activation']<.01 if test_stage==0 else state['activation']>.99)
                    if ready:
                        label='passive' if test_stage==0 else 'active'
                        subprocess.run([sys.executable,str(ROOT/'scripts/capture_emil_process_window.py'),
                            '--pid',str(game.pid),'--output',str(output/f'full-arm-{label}.png')],check=True)
                        if test_stage==0:
                            atomic_json(output/'test-control.json',dict(activation=1.));test_stage=1
                        else:
                            subprocess.run([sys.executable,str(ROOT/'scripts/check_rlmuscle_controls.py'),
                                '--output',str(output)],check=True)
                            atomic_json(output/'test-result.json',dict(ok=True,replay=True,no_FEM=True,
                                mesh_readback=read_json(output/'mesh-readback.json'),
                                captures=['full-arm-passive.png','full-arm-active.png']))
                            (output/'STOP').touch();test_stage=2
                elif args.test_profile and (output/'viewer-live.json').exists() and test_stage<6:
                    from rlmuscle_biceps_profile import viewer_test_tick
                    previous=test_stage
                    test_stage,stage_step=viewer_test_tick(args,game,test_stage,stage_step)
                    if test_stage!=previous:
                        atomic_json(output/'test-stage.json',dict(stage=test_stage,step=stage_step))
                        print(json.dumps(dict(profile_test_stage=test_stage,step=stage_step)),flush=True)
                elif args.test_schedule and (output/'viewer-live.json').exists():
                    live=read_json(output/'viewer-live.json');state=live.get('last_state')
                    if test_stage==0 and state and state['step']>=3:
                        check=[sys.executable,str(ROOT/'scripts/check_rlmuscle_controls.py'),
                            '--output',str(output),'--schedule']
                        if args.biceps_profile!='original':check.append('--physical')
                        subprocess.run(check,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
                        keyboard=read_json(output/'keyboard-validation.json')
                        atomic_json(output/'test-result.json',dict(ok=True,schedule=keyboard['schedule'],
                            keyboard=keyboard,mesh_readback=read_json(output/'mesh-readback.json'),
                            captures=['motion-held-tissues-running.png'],geometry_accepted=False))
                        (output/'STOP').touch();test_stage=1
                elif args.test_isometric and (output/'viewer-live.json').exists():
                    live=read_json(output/'viewer-live.json');state=live.get('last_state');p=live.get('physics')
                    if state and p:
                        if test_stage==0 and state['step']>=20:
                            subprocess.run([sys.executable,str(ROOT/'scripts/check_rlmuscle_controls.py'),
                                '--output',str(output),'--physical'],check=True,creationflags=subprocess.CREATE_NO_WINDOW)
                            atomic_json(output/'test-control.json',dict(target_deg=125.,mode=1,only_biceps=True,distance_scale=.65))
                            test_stage=1
                        elif test_stage==1 and p['angle_deg']>=118 and abs(p['angular_velocity_rad_s'])<.05:
                            # Compare at the physically reached angle. Waiting
                            # for a requested target would also test the heuristic.
                            atomic_json(output/'test-control.json',dict(isometric=True,activation=0.))
                            stage_step=state['step'];test_stage=2
                        elif test_stage==2 and p.get('isometric') and p['activation_by_group']['R_bicepsBrachialis']<.001 and state['step']>=stage_step+30:
                            atomic_json(output/'test-control.json',dict(paused=True));pause_started=time.monotonic();test_stage=3
                        elif test_stage in (3,5) and live.get('paused') and time.monotonic()-pause_started>2:
                            import numpy as np
                            scene=read_json(output/'scene.json')
                            stream=StateStream(output/'state.bin',scene['stream_vertices'])
                            try:sample=stream.read()
                            finally:stream.close()
                            current=read_json(output/'physics-live.json')
                            if sample['step']!=current['tissue_step'] or sample['step']!=state['step']:continue
                            label='relaxed' if test_stage==3 else 'active'
                            np.save(output/(label+'.npy'),np.frombuffer(sample['payload'],dtype='<f4').reshape(-1,3))
                            atomic_json(output/(label+'-physics.json'),current)
                            subprocess.run([sys.executable,str(ROOT/'scripts/capture_emil_process_window.py'),
                                '--pid',str(game.pid),'--output',str(output/('biceps-'+label+'.png'))],
                                check=True,creationflags=subprocess.CREATE_NO_WINDOW)
                            if test_stage==3:
                                atomic_json(output/'test-control.json',dict(paused=False,activation=1.));stage_step=state['step'];test_stage=4
                            else:
                                before=read_json(output/'relaxed-physics.json')
                                section=next(s for s in scene['sections'] if s['biceps'])
                                start=section['offset'];end=start+section['count']
                                delta=np.load(output/'active.npy')[start:end]-np.load(output/'relaxed.npy')[start:end]
                                displacement=np.linalg.norm(delta,axis=1)*10
                                result=dict(ok=True,isometric=True,joint_drift_deg=abs(current['angle_deg']-before['angle_deg']),
                                    activation_before=before['activation_by_group'],activation_after=current['activation_by_group'],
                                    biceps_rms_mm=float(np.sqrt(np.mean(displacement**2))),max_biceps_mm=float(displacement.max()),
                                    captures=['biceps-relaxed.png','biceps-active.png'],geometry_accepted=False,
                                    mesh_readback=read_json(output/'mesh-readback.json'))
                                assert result['joint_drift_deg']<.01 and result['biceps_rms_mm']>.1
                                atomic_json(output/'test-result.json',result);(output/'STOP').touch();test_stage=6
                        elif test_stage==4 and p['activation_by_group']['R_bicepsBrachialis']>.999 and state['step']>=stage_step+40:
                            atomic_json(output/'test-control.json',dict(paused=True));pause_started=time.monotonic();test_stage=5
                elif args.test and args.mujoco and (output/'viewer-live.json').exists():
                    live=read_json(output/'viewer-live.json')
                    state=live.get('last_state');physics=live.get('physics')
                    if state and physics:
                        if test_stage==0 and state['step']>=25:
                            subprocess.run([sys.executable,str(ROOT/'scripts/check_rlmuscle_controls.py'),
                                '--output',str(output),'--physical'],check=True,creationflags=subprocess.CREATE_NO_WINDOW)
                            atomic_json(output/'test-control.json',dict(target_deg=120.,mode=4,coactivation=0.))
                            stage_step=state['step'];test_stage=1
                        elif test_stage==1 and physics['angle_deg']>=115 and live.get('mode')==4:
                            subprocess.run([sys.executable,str(ROOT/'scripts/capture_emil_process_window.py'),
                                '--pid',str(game.pid),'--output',str(output/'physics-overlay.png')],
                                check=True,creationflags=subprocess.CREATE_NO_WINDOW)
                            atomic_json(output/'test-control.json',dict(mode=1,paused=True))
                            stage_step=state['step'];test_stage=2;pause_started=time.monotonic()
                        elif test_stage==2 and live.get('paused') and time.monotonic()-pause_started>2:
                            subprocess.run([sys.executable,str(ROOT/'scripts/capture_emil_process_window.py'),
                                '--pid',str(game.pid),'--output',str(output/'muscles.png')],
                                check=True,creationflags=subprocess.CREATE_NO_WINDOW)
                            atomic_json(output/'test-control.json',dict(target_deg=160.,mode=4,paused=False))
                            test_stage=3
                        elif test_stage==3 and physics['angle_deg']>=135:
                            subprocess.run([sys.executable,str(ROOT/'scripts/capture_emil_process_window.py'),
                                '--pid',str(game.pid),'--output',str(output/'physics-deep.png')],
                                check=True,creationflags=subprocess.CREATE_NO_WINDOW)
                            atomic_json(output/'test-control.json',dict(mode=1,paused=True))
                            test_stage=4;pause_started=time.monotonic()
                        elif test_stage==4 and live.get('paused') and time.monotonic()-pause_started>2:
                            subprocess.run([sys.executable,str(ROOT/'scripts/capture_emil_process_window.py'),
                                '--pid',str(game.pid),'--output',str(output/'muscles-deep.png')],
                                check=True,creationflags=subprocess.CREATE_NO_WINDOW)
                            assert live['live_mujoco'] and physics['activation_transfer_max_error']<1e-6
                            atomic_json(output/'test-result.json',dict(ok=True,live_mujoco=True,
                                physics=physics,keyboard=json.loads((output/'keyboard-validation.json').read_text()),
                                mesh_readback=json.loads((output/'mesh-readback.json').read_text()),
                                captures=['physics-overlay.png','muscles.png','physics-deep.png','muscles-deep.png'],geometry_accepted=False))
                            (output/'STOP').touch();test_stage=5
                elif args.test and (output / 'viewer-live.json').exists():
                    live = read_json(output/'viewer-live.json')
                    state = live.get('last_state')
                    if state:
                        step = state['step']
                        if test_stage == 0 and step >= 30:
                            subprocess.run([sys.executable, str(ROOT/'scripts/check_rlmuscle_controls.py'),
                                '--output', str(output)], check=True, creationflags=subprocess.CREATE_NO_WINDOW)
                        name, activation = (('rest', .4), ('partial', 1.), ('full', 0.))[min(test_stage, 2)]
                        threshold = 30 if test_stage == 0 else stage_step+40
                        if test_stage < 3 and step >= threshold:
                            subprocess.run([sys.executable, str(ROOT/'scripts/capture_emil_process_window.py'),
                                '--pid', str(game.pid), '--output', str(output/(name+'.png'))], check=True,
                                creationflags=subprocess.CREATE_NO_WINDOW)
                            current = json.loads((output/'viewer-live.json').read_text())['last_state']
                            atomic_json(output / 'test-control.json', dict(activation=activation))
                            stage_step = current['step']
                            test_stage += 1
                            captures.add(name)
                        if test_stage == 3 and step >= stage_step+20:
                            atomic_json(output/'test-result.json', dict(ok=True, captures=sorted(captures),
                                keyboard=json.loads((output/'keyboard-validation.json').read_text()),
                                mesh_readback=json.loads((output/'mesh-readback.json').read_text()),
                                live_external_solver=True, geometry_accepted=False))
                            (output / 'STOP').touch()
                if (output / 'STOP').exists() and time.monotonic()-started > 5:
                    # UE gets a grace period to process Esc-equivalent stop.
                    if not (output / 'stop-requested.txt').exists():
                        (output / 'stop-requested.txt').write_text(str(time.monotonic()))
                    elif time.monotonic()-float((output / 'stop-requested.txt').read_text()) > 10:
                        raise RuntimeError('Viewer did not handle stop')
                if solver is None and time.monotonic()-started > 180:
                    raise RuntimeError('Viewer initialization timed out')
                time.sleep(.25)
            if game.returncode:
                raise RuntimeError('UE exited with code '+str(game.returncode))
        finally:
            (output / 'STOP').touch()
            if solver:
                try: solver.wait(timeout=5)
                except subprocess.TimeoutExpired: solver.terminate(); solver.wait(timeout=5)
            if game.poll() is None:
                game.terminate(); game.wait(timeout=10)


def guarded(argv, output, timeout):
    memory = system_sample()
    if min(memory['ram_available_bytes'], memory['commit_headroom_bytes']) < 6*GIB:
        raise RuntimeError('Need 6 GiB free RAM and commit headroom')
    if gpu_sample()['used_mib'] > 9*1024:
        raise RuntimeError('GPU memory reserve insufficient')
    job = ProcessJob(6, 8*GIB, normal_priority=True)
    reason, last = None, None
    started = time.monotonic()
    report = dict(status='running', command=argv, reserve_gib=6, job_limit_gib=8)
    atomic_json(output / 'summary.json', report)
    try:
        job.start(argv, ROOT, output / 'guarded-stdout.log')
        with (output / 'resources.jsonl').open('w') as stream:
            while True:
                last, memory, gpu = job.sample(), system_sample(), gpu_sample()
                sample = dict(elapsed_s=time.monotonic()-started, job=last, memory=memory, gpu=gpu)
                stream.write(json.dumps(sample)+'\n'); stream.flush()
                atomic_json(output / 'resource-live.json', sample)
                if last['active_processes'] == 0: break
                if min(memory['ram_available_bytes'], memory['commit_headroom_bytes']) < 6*GIB:
                    reason = 'system_memory_reserve'
                elif gpu['used_mib'] > 9*1024: reason = 'gpu_memory_reserve'
                elif gpu['temperature_c'] > 84: reason = 'gpu_temperature'
                elif timeout and sample['elapsed_s'] > timeout: reason = 'timeout'
                if reason: job.stop(); break
                time.sleep(1)
    except BaseException as exc:
        reason = repr(exc); job.stop(); raise
    finally:
        job.close()
        report.update(status='stopped_by_guard' if reason else 'passed' if last and last['root_exit_code']==0 else 'failed',
                      stop_reason=reason, elapsed_s=time.monotonic()-started, last_job=last)
        atomic_json(output / 'summary.json', report)
    if report['status'] != 'passed': raise RuntimeError(str(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--test-isometric',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--test-schedule',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--test-profile',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--test-replay',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--arm-only', action='store_true', help='Calculate only the same 22 whole right-arm volumes')
    parser.add_argument('--full-body', dest='arm_only', action='store_false', help='Control: calculate all source muscles')
    parser.set_defaults(arm_only=True)
    parser.add_argument('--quasistatic', action='store_true')
    parser.add_argument('--biceps-profile',choices=('original','aniso-volume'),default='original')
    parser.add_argument('--background',choices=('light','dark'),default='light')
    parser.add_argument('--contacts', choices=('none','bone','inter','both'), default='none')
    parser.add_argument('--multigrid', action='store_true', help='Experimental HPBD with state synchronization')
    parser.add_argument('--bone-motion', action='store_true', help='Filtered source elbow motion; T autoplay, arrows choose frame')
    parser.add_argument('--soft-bindings', action=argparse.BooleanOptionalAction, default=None,
                        help='Soft muscle-body ties to bones; enabled by default with moving bones')
    parser.add_argument('--soft-bone-stiffness',type=float,default=1e2,
                        help='Soft tie stiffness: default 100, previous control 1e4, original 1e6')
    parser.add_argument('--inter-muscle-links', action=argparse.BooleanOptionalAction,default=None,
                        help='Rest-neighbor muscle springs; enabled by default for the arm stand')
    parser.add_argument('--source-motion',action='store_true',help='Debug: retain original shoulder and finger animation')
    parser.add_argument('--mujoco',action='store_true',help='Physical arm fitted to source proportions; native pose and muscle activations')
    parser.add_argument('--closed-bones',action=argparse.BooleanOptionalAction,default=None,
                        help='Closed-solid contact for the three elbow bones; default on with MuJoCo')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--replay',type=Path,help='Inspect saved bicep90 states without running a tissue solver')
    args = parser.parse_args()
    if not 0<args.soft_bone_stiffness<float('inf'):parser.error('Soft bone stiffness must be finite and positive')
    if args.replay:
        args.replay=args.replay.resolve(strict=True)
        if args.mujoco or args.multigrid or args.bone_motion or not args.arm_only:
            parser.error('Replay requires fixed bones and saved states')
        if (args.test and not args.test_replay) or args.test_isometric or args.test_schedule:
            parser.error('Live solver test mode does not apply to saved-state replay')
        args.quasistatic=True;args.bone_motion=False;args.inter_muscle_links=False
    if args.test_isometric:args.test=True;args.mujoco=True
    if args.test_schedule:args.test=True;args.mujoco=True;args.quasistatic=True
    if args.test_replay:
        if not args.replay:parser.error('Replay review requires --replay')
        args.test=True
    if args.test_profile:
        args.test=True;args.mujoco=True;args.quasistatic=True;args.biceps_profile='aniso-volume'
    if args.mujoco:
        if not args.arm_only or args.source_motion:parser.error('MuJoCo mode requires the isolated arm, without --source-motion')
        args.bone_motion=True
        if not (ROOT/'.cache/rlmuscle/mujoco-arm-v3/model.json').exists():
            parser.error('Prepare transferred model with scripts/prepare_rlmuscle_myoarm.py first')
    if args.soft_bindings is None: args.soft_bindings=args.bone_motion
    if args.closed_bones is None:args.closed_bones=args.mujoco
    if args.inter_muscle_links is None:args.inter_muscle_links=args.arm_only
    if args.biceps_profile!='original' and (not args.mujoco or not args.quasistatic or args.multigrid
                                           or not args.soft_bindings or args.soft_bone_stiffness!=100.):
        parser.error('Biceps profile requires MuJoCo, quasistatic, soft ties K100 and MG off')
    args.output = (args.output or ROOT/'.cache/unreal'/('rlmuscle-'+time.strftime('%Y%m%d-%H%M%S'))).resolve()
    if not args.output.is_relative_to(ROOT/'.cache/unreal'): parser.error('Output must stay under .cache/unreal')
    if args.child: child(args); return
    if args.multigrid and not args.arm_only: parser.error('This cage belongs only to the right-arm model')
    if args.test:
        import ctypes as ct
        from ctypes import wintypes as wt
        user = ct.WinDLL('user32')
        user.GetThreadDesktop.argtypes = [wt.DWORD]; user.GetThreadDesktop.restype = wt.HANDLE
        user.GetUserObjectInformationW.argtypes = [wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD, ct.POINTER(wt.DWORD)]
        name, size = ct.create_unicode_buffer(512), wt.DWORD()
        if not user.GetUserObjectInformationW(user.GetThreadDesktop(ct.WinDLL('kernel32').GetCurrentThreadId()),
            2, name, ct.sizeof(name), ct.byref(size)) or not name.value.startswith('CodexSandboxDesktop'):
            raise RuntimeError('Automated graphics/key checks require the isolated Codex desktop')
    import msvcrt
    lock_path = ROOT/'.cache/unreal/rlmuscle-viewer.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    session_lock = lock_path.open('a+b')
    session_lock.seek(0, 2)
    if session_lock.tell() == 0: session_lock.write(b'0'); session_lock.flush()
    session_lock.seek(0)
    try: msvcrt.locking(session_lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        session_lock.close()
        raise RuntimeError('An RLMuscle viewer/preparation is already running')
    # Keep this handle alive until main returns, releasing on normal/error exit.
    from unreal_session import load_session
    if load_session(): raise RuntimeError('Close the existing guarded UE session first')
    if (args.output / 'summary.json').exists(): raise RuntimeError('Use a new session directory')
    args.output.mkdir(parents=True, exist_ok=True)
    PROJECT.parent.mkdir(parents=True, exist_ok=True)
    if not PROJECT.exists():
        atomic_json(PROJECT, dict(FileVersion=3, EngineAssociation='5.8', Plugins=[
            dict(Name=name, Enabled=True) for name in ('PythonScriptPlugin','EditorScriptingUtilities','ProceduralMeshComponent')]))
        config = PROJECT.parent / 'Config'; config.mkdir(exist_ok=True)
        (config / 'DefaultEngine.ini').write_text('''[/Script/EngineSettings.GameMapsSettings]
EditorStartupMap=/Engine/Maps/Entry
GameDefaultMap=/Engine/Maps/Entry
[/Script/Engine.RendererSettings]
r.DefaultFeature.AutoExposure=False
r.DefaultFeature.MotionBlur=False
r.DynamicGlobalIlluminationMethod=0
r.ReflectionMethod=0
[/Script/PythonScriptPlugin.PythonScriptPluginSettings]
bDeveloperMode=True
''')
    environment(args.output, args.prepare)
    if args.prepare:
        guarded(command(args.output, True), args.output, 600)
        if not (args.output/'prepared.json').exists(): raise RuntimeError('Level preparation failed')
        return
    if not (PROJECT.parent/'Content/RLMuscle/L_Viewer.umap').exists():
        raise RuntimeError('Prepare once: view-rlmuscle.cmd --prepare')
    required=[]
    if args.background=='light':required.append('M_BackgroundLight.uasset')
    if args.biceps_profile!='original':required.append('M_BicepsMask.uasset')
    if any(not (PROJECT.parent/'Content/RLMuscle'/name).exists() for name in required):
        raise RuntimeError('Prepare new display assets once: view-rlmuscle.cmd --prepare')
    export_command = [str(PYTHON), str(ROOT/'scripts/rlmuscle_live.py'), '--mode','export', '--source',str(SOURCE),
                      '--input',str(INPUT), '--output',str(args.output)]
    if args.bone_motion: export_command.append('--bone-motion')
    if args.replay:
        from rlmuscle_bicep_stand import replay_scene
        replay_scene(args.replay,args.output)
    else:subprocess.run(export_command,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    scene = json.loads((args.output/'scene.json').read_text())
    scene['solver_options'] = dict(quasistatic=args.quasistatic,contacts=args.contacts,multigrid=args.multigrid,
                                   bone_motion=args.bone_motion,soft_bindings=args.soft_bindings,
                                   soft_bone_stiffness=args.soft_bone_stiffness,
                                   inter_muscle_links=args.inter_muscle_links,source_motion=args.source_motion,mujoco=args.mujoco,
                                   closed_bones=args.closed_bones,experimental=True)
    scene['solver_options'].update(biceps_profile=args.biceps_profile,background=args.background)
    if args.biceps_profile!='original':
        from rlmuscle_biceps_profile import decorate_scene
        decorate_scene(scene,args.output)
    if args.mujoco:
        scene['physics_model']=json.loads((ROOT/'.cache/rlmuscle/mujoco-arm-v3/model.json').read_text())
        meshes=json.loads((ROOT/'.cache/rlmuscle/mujoco-arm-v3/physical-bones.json').read_text())['meshes']
        import numpy as np
        from rlmuscle_live import ue_points
        groups=[];native_offset=0;offsets={}
        for mesh in meshes:offsets[mesh['name']]=native_offset;native_offset+=len(mesh['vertices_local_m'])
        for moving in (False,True):
            vertices=[];triangles=[];indices=[]
            for mesh in meshes:
                if mesh['moving']!=moving:continue
                p=np.array(mesh['vertices_local_m'])@np.array(mesh['reference_rotation']).T+mesh['reference_position_m']
                triangles.extend((np.array(mesh['triangles'])+len(vertices)).tolist());vertices.extend(p.tolist())
                indices.extend(range(offsets[mesh['name']],offsets[mesh['name']]+len(p)))
            probes=[0,len(vertices)//2,len(vertices)-1]
            groups.append(dict(moving=moving,vertices=ue_points(np.array(vertices),np.array(scene['center_m'])).tolist(),
                triangles=triangles,probe_local_indices=probes,probe_native_indices=[indices[i] for i in probes]))
        scene['physical_bones']=dict(groups=groups)
    atomic_json(args.output/'scene.json',scene)
    stream = StateStream(args.output/'state.bin', scene.get('stream_vertices',len(scene['vertices'])), create=True); stream.close()
    argv = [sys.executable, '-u', str(Path(__file__)), '--child', '--output', str(args.output)]
    if args.replay:argv+=['--replay',str(args.replay)]
    if args.test: argv.append('--test')
    if args.test_isometric:argv.append('--test-isometric')
    if args.test_schedule:argv.append('--test-schedule')
    if args.test_profile:argv.append('--test-profile')
    if args.test_replay:argv.append('--test-replay')
    argv.append('--arm-only' if args.arm_only else '--full-body')
    argv += ['--contacts',args.contacts]
    for flag in ('quasistatic','multigrid','bone_motion','source_motion','mujoco'):
        if getattr(args,flag): argv.append('--'+flag.replace('_','-'))
    argv.append('--soft-bindings' if args.soft_bindings else '--no-soft-bindings')
    argv+=['--soft-bone-stiffness',str(args.soft_bone_stiffness)]
    argv+=['--biceps-profile',args.biceps_profile,'--background',args.background]
    argv.append('--inter-muscle-links' if args.inter_muscle_links else '--no-inter-muscle-links')
    argv.append('--closed-bones' if args.closed_bones else '--no-closed-bones')
    print('RLMuscle live viewer: '+str(args.output), flush=True)
    guarded(argv, args.output, 900 if args.test and args.biceps_profile!='original' else
            600 if args.test_isometric else 300 if args.test else 0)
    if (args.output/'viewer-error.json').exists(): raise RuntimeError('Viewer reported an error')
    if args.test and not (args.output/'test-result.json').exists(): raise RuntimeError('Finite viewer checks did not finish')


if __name__ == '__main__':
    main()
