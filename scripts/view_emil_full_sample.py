"""Run the separate full Emil sample arm without changing the existing viewer."""

import argparse
import json
import os
from pathlib import Path
import sys

import profile_unreal as profile

ROOT = Path(__file__).resolve().parents[1]
LEVEL = '/Game/MyoFullSample/ArmBench/L_RightArm'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=ROOT/'data/epic/MLDeformerSample/MLDeformerSample.uproject')
    parser.add_argument('--prepare',action='store_true',help='Create the private arm assets from the downloaded full sample')
    parser.add_argument('--testing',action='store_true',help='Finite 30-second physical command validation on the isolated desktop')
    parser.add_argument('--pose-probe',action='store_true',help='Finite native ML render comparison at held deep poses, without physics')
    parser.add_argument('--process-stage',choices=('source','skeleton','right-bones'),
        help='Headless authoring-process checkpoint; no skin ML, tissue caches or graphics')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--cores',default='all')
    parser.add_argument('--fps',type=int,choices=(30,60),default=60)
    args = parser.parse_args()
    if sum((args.prepare,args.testing,args.pose_probe,bool(args.process_stage)))>1: parser.error('Choose one finite operation')
    project = args.project.resolve(strict=True)
    if not project.is_relative_to(ROOT/'data') or project.suffix!='.uproject':
        raise ValueError('Expected the separate full sample under data/')
    required = ('Content/Characters/Emil/Models/MusculoSkeletalSystem/skm_emil_skeleton.uasset'
        if args.process_stage else 'Content/Characters/Emil/Deformers/MLD_NMMl_flesh_upperBody.uasset')
    if not (project.parent/required).is_file():
        raise RuntimeError('The full MLDeformerSample_5.8 project is incomplete')
    if not args.prepare and not args.process_stage and not (project.parent/'Content/MyoFullSample/ArmBench/L_RightArm.umap').is_file():
        raise RuntimeError('Prepare this separate stand first: view-emil-full-sample.cmd --prepare')
    from unreal_session import load_session
    session = load_session()
    if session:
        raise RuntimeError(f"A guarded editor is still running (PID {session['pid']}); close it before starting this viewer")
    if args.testing or args.pose_probe:
        # Automated windows must stay on the Codex sandbox desktop.
        import ctypes as ct
        from ctypes import wintypes as wt
        api = ct.WinDLL('user32',use_last_error=True)
        api.GetThreadDesktop.argtypes=[wt.DWORD];api.GetThreadDesktop.restype=wt.HANDLE
        api.GetUserObjectInformationW.argtypes=[wt.HANDLE,ct.c_int,ct.c_void_p,wt.DWORD,ct.POINTER(wt.DWORD)]
        name,length=ct.create_unicode_buffer(512),wt.DWORD()
        desktop=api.GetThreadDesktop(ct.WinDLL('kernel32').GetCurrentThreadId())
        if not api.GetUserObjectInformationW(desktop,2,name,ct.sizeof(name),ct.byref(length)) or not name.value.startswith('CodexSandboxDesktop'):
            raise RuntimeError('Automated rendering requires the isolated Codex desktop')

    run_folder = None
    def build(settings,folder):
        nonlocal run_folder
        run_folder = folder
        os.environ['UE-LocalDataCachePath']=str(ROOT/'.cache/unreal/DerivedDataCache')
        os.environ['DOTNET_CLI_HOME']=str(ROOT/'.cache/unreal/dotnet-home')
        os.environ['MYO_FULL_SAMPLE_OUTPUT']=str(folder)
        os.environ['MYO_FULL_SAMPLE_SESSION']=str(folder)
        os.environ['MYO_FULL_SAMPLE_PREPARE']='1' if args.prepare else '0'
        os.environ['MYO_FULL_SAMPLE_TESTING']='1' if args.testing else '0'
        os.environ['MYO_FULL_SAMPLE_POSE_PROBE']='1' if args.pose_probe else '0'
        os.environ['MYO_FULL_SAMPLE_BOOTSTRAP']=str(ROOT/'integrations/unreal/scripts/emil_full_sample_bootstrap.py')
        shaders=ROOT/'.cache/unreal/full-sample-shaders'
        shaders.mkdir(parents=True,exist_ok=True)
        command=[str(Path(settings.engine_root)/'Engine/Binaries/Win64/UnrealEditor.exe'),str(project),
            '/Engine/Maps/Entry' if args.prepare or args.process_stage else LEVEL+'?game=/Script/Engine.GameModeBase',
            '-d3d11','-NoSplash','-NoLiveCoding','-NoP4','-NoSound','-NoAnalytics',
            '-NoZen','-ddc=InstalledNoZenLocalFallback','-stdout','-FullStdOutLogOutput',
            f'-abslog={folder/"engine.log"}',f'-UserDir={ROOT/".cache/unreal/full-sample-user"}',
            f'-ShaderWorkingDir={shaders}',f'-corelimit={settings.cores}',
            '-windowed','-ResX=1280','-ResY=720','-EnablePlugins=PythonScriptPlugin,EditorScriptingUtilities',
            '-ini:Engine:[/Script/PythonScriptPlugin.PythonScriptPluginSettings]:bRunPipInstallOnStartup=False',
            f'-ExecCmds=t.MaxFPS {args.fps},r.VSync 0,py import runpy; '
            "runpy.run_path(__import__('os').environ['MYO_FULL_SAMPLE_BOOTSTRAP'])"]
        if args.process_stage:
            scripts = {'source':'emil_process_source_audit.py','skeleton':'emil_process_skeleton_check.py',
                'right-bones':'emil_process_right_bones.py'}
            command = [token for token in command if token not in ('-d3d11','-windowed','-ResX=1280','-ResY=720')
                and not token.startswith('-ExecCmds=')]
            command += ['-NullRHI','-run=pythonscript',f'-script={ROOT/"integrations/unreal/scripts"/scripts[args.process_stage]}']
        if args.prepare or args.testing or args.pose_probe or args.process_stage: command.append('-unattended')
        if not args.prepare and not args.process_stage: command.append('-game')
        (folder/'sample-project.json').write_text(json.dumps({'project':str(project),
            'level':None if args.process_stage else LEVEL,'process_stage':args.process_stage,
            'previous_viewer_modified':False,'activation_deformation':False},indent=2),encoding='utf-8')
        return command

    profile.build_command=build
    sys.argv=['profile_unreal.py','--stage','editor' if args.prepare or args.process_stage else 'viewer','--visible',
        '--seconds','0','--cores',args.cores,'--job-gib','8','--min-free-gib','6',
        '--fps',str(args.fps),'--width','1280','--height','720','--normal-priority']
    if args.output: sys.argv+=['--output',str(args.output.resolve())]
    if not args.prepare and not args.process_stage: sys.argv+=['--expected-map','L_RightArm']
    result = profile.main()
    if run_folder is not None:
        error = run_folder/'bootstrap-error.json'
        if error.exists(): raise RuntimeError(error.read_text(encoding='utf-8'))
        report_name = ('source-rig-audit.json' if args.process_stage=='source' else 'skeleton-check.json') if args.process_stage else (
            'prepare-progress.json' if args.prepare else 'native-pose-probe.json' if args.pose_probe else 'full-sample-live.json')
        report = run_folder/report_name
        if not report.exists(): raise RuntimeError('No stand result; inspect '+str(run_folder))
        record = json.loads(report.read_text(encoding='utf-8'))
        if not record.get('ok') or args.prepare and record.get('stage')!=5:
            raise RuntimeError('Stand initialization failed: '+str(record.get('error',run_folder)))
        if args.testing and (not record.get('test_complete') or record['maximum_held_angle_error_deg']>.05):
            raise RuntimeError('Finite physical-to-renderer check failed; inspect '+str(report))
    return result


if __name__=='__main__':
    raise SystemExit(main())
