"""Prepare or view the separate muscle-rig process checkpoint under the resource guard."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import profile_unreal as profile

ROOT=Path(__file__).resolve().parents[1]


def mark_guard_stop(folder):
    """Finalize an interrupted diagnostic report after the owned UE job exits."""
    summary_path=folder/'summary.json';report_path=folder/'native-solve.json'
    if not summary_path.exists() or not report_path.exists():return False
    summary=json.loads(summary_path.read_text(encoding='utf-8'))
    terminal=summary.get('status')
    if terminal not in ('stopped_by_guard','editor_failed') or summary.get('active_processes_after_stop')!=0:return False
    report=json.loads(report_path.read_text(encoding='utf-8'))
    reason=('Resource guard: '+summary['stop_reason'] if terminal=='stopped_by_guard' else
            'Native editor failed: '+str(summary.get('editor_exit_code')))
    stop=dict(reason=report.get('error') or reason,resource_stop=terminal=='stopped_by_guard',resource_reason=reason,
        source_summary=str(summary_path),metrics=summary.get('metrics'))
    (folder/'quality-stop.json').write_text(json.dumps(stop,indent=2),encoding='utf-8')
    if not report.get('finished'):
        report.update(finished=True,ok=False,stopped_before_complete_plan=True,
            diagnostic_stop=stop,error=reason,wall_seconds=summary['wall_seconds'])
        report_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=ROOT/'data/epic/MLDeformerSample/MLDeformerSample.uproject')
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--author-stage',choices=('muscle-source','muscle-volume','muscle-attachments','muscle-active','muscle-scene','biceps-alone','biceps-contact','biceps-contact-zero','biceps-contact-no-sor','biceps-contact-masked','biceps-bones','biceps-bones-sor','full-contact-rig','full-bulk-control','full-bulk-sor','air-gap-control','lumped-mass-control','sliding-fascia-control','full-bones-control','settled-inversion-control','source-skin-weights','bone-surface-audit','source-hinge-audit','source-transition-control','bone-footprints','footprint-bones','footprint-guided','footprint-sliding','footprint-sliding-merged','footprint-colliders-v2','footprint-colliders-fitted','footprint-colliders-merged','fat-source','collider-probe','collider-shape-audit','collider-refined-audit','collider-navigable-audit','collider-batched-audit','collider-merged-audit','collider-native-planes','bone-field-audit','bone-field-scene','bone-field-sliding','passive-humeral-origins','passive-origins-sliding','passive-origins-no-sor','minimum-volume-control','minimum-volume-no-sor','minimum-volume-isotropic','surface-contact-control','surface-contact-gia','wrist-cut-boundary','wrist-cut-contact-reference','wrist-cut-contact-multipass','wrist-cut-contact-half','wrist-cut-contact-block','wrist-cut-contact-block-volume','bone-visible-fascia','closed-solid-reference','closed-solid-reference-volume16'),
        help='Finite headless tissue authoring checkpoint in the private process namespace')
    parser.add_argument('--test',action='store_true',help='Finite scripted controls/camera/frame validation on the Codex desktop')
    parser.add_argument('--keyboard-test',action='store_true',help='Finite actual window-key test on the isolated desktop')
    parser.add_argument('--solve-muscles',action='store_true',help='Finite native quasistatic validation; headless, no production dataset')
    parser.add_argument('--resume-native-entry',type=Path,help='Diagnostic: restore a matching held-reference native entry after original rest constraints initialize')
    parser.add_argument('--native-checks',action='store_true',help='Enable the verified private C++ diagnostic plugin for complete particle readback')
    parser.add_argument('--live-collision-probe',action='store_true',help='Finite read-only bone-collider motion check, with tissue simulation detached')
    parser.add_argument('--native-case',choices=('Full','BicepsAlone','BicepsContact','BicepsContactZero','BicepsContactNoSOR','BicepsContactMasked','BicepsBones','BicepsBonesSOR','FullContactRig','FullBulk','FullBulkSOR','AirGap','LumpedMass','FasciaSliding','FullBones','FullBulkSettled','SourceTransition','BoneFootprints','BoneFootprintsBones','BoneFootprintsGuided','FootprintSliding','FootprintSlidingMerged','FootprintCollidersV2','FootprintCollidersFitted','FootprintCollidersMerged','ColliderProbe','FootprintBoneFields','FootprintBoneFieldsSliding','PassiveHumeralOrigins','PassiveOriginsSliding','PassiveOriginsNoSOR','PassiveOriginsMinVolume','PassiveOriginsMinVolumeNoSOR','PassiveOriginsMinVolumeIsotropic','PassiveOriginsSurfaceContact','PassiveOriginsSurfaceContactGIA','WristCutBoundary','WristCutGIAReference','WristCutGIAReferenceMulti','WristCutGIAReferenceHalf','WristCutGIAReferenceContact32','WristCutGIAReferenceContact32Volume8','BoneVisibleFasciaReference','ClosedSolidReference','ClosedSolidReferenceVolume16'),default='Full')
    parser.add_argument('--review-native',type=Path,help='Finite actual-frame review of held native solver boundaries; no FEM')
    parser.add_argument('--review-states',type=int,nargs='+',help='Only these held snapshot indices, including a final unconverged diagnostic if present')
    parser.add_argument('--highlight-geometry',type=int,help='Diagnostic cyan color for one native muscle geometry; independent of activation')
    parser.add_argument('--isolate-geometry',type=int,help='Review only this native muscle and the bones, using the normal lit material')
    parser.add_argument('--recover-native',type=Path,help='Read raw particles from a stopped owned diagnostic recording; no FEM')
    parser.add_argument('--source-bone-probe',action='store_true',help='Diagnostic: render the unisolated stock bone mesh')
    parser.add_argument('--cores',default='all')
    parser.add_argument('--fps',type=int,choices=(30,60),default=60)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if sum((args.prepare,args.test,args.keyboard_test,args.solve_muscles,args.live_collision_probe,bool(args.review_native),bool(args.recover_native),bool(args.author_stage)))>1:parser.error('Choose one finite operation')
    if args.live_collision_probe and not args.native_checks:parser.error('--live-collision-probe requires --native-checks')
    if args.resume_native_entry and not (args.solve_muscles and args.native_checks):
        parser.error('--resume-native-entry requires --solve-muscles --native-checks')
    if args.source_bone_probe and not args.test:parser.error('The unisolated source probe requires --test')
    if args.review_states is not None and not args.review_native:parser.error('--review-states requires --review-native')
    if args.highlight_geometry is not None and not args.review_native:parser.error('--highlight-geometry requires --review-native')
    if args.isolate_geometry is not None and (not args.review_native or args.highlight_geometry is not None):parser.error('--isolate-geometry requires --review-native and cannot be combined with highlighting')
    if (args.native_case.startswith('FootprintBoneFields') or args.native_case in ('PassiveHumeralOrigins','PassiveOriginsSliding','PassiveOriginsNoSOR','PassiveOriginsMinVolume','PassiveOriginsMinVolumeNoSOR','PassiveOriginsMinVolumeIsotropic','PassiveOriginsSurfaceContact','PassiveOriginsSurfaceContactGIA','WristCutBoundary','WristCutGIAReference','WristCutGIAReferenceMulti','WristCutGIAReferenceHalf','WristCutGIAReferenceContact32','WristCutGIAReferenceContact32Volume8','BoneVisibleFasciaReference','ClosedSolidReference','ClosedSolidReferenceVolume16') or args.author_stage in ('bone-field-audit','bone-field-scene','bone-field-sliding','passive-humeral-origins','passive-origins-sliding','passive-origins-no-sor','minimum-volume-control','minimum-volume-no-sor','minimum-volume-isotropic','surface-contact-control','surface-contact-gia','wrist-cut-boundary','wrist-cut-contact-reference','wrist-cut-contact-multipass','wrist-cut-contact-half','wrist-cut-contact-block','wrist-cut-contact-block-volume','bone-visible-fascia','closed-solid-reference','closed-solid-reference-volume16')) and not args.native_checks:
        parser.error('Native bone fields require --native-checks')
    project=args.project.resolve(strict=True)
    if not project.is_relative_to(ROOT/'data'):raise ValueError('The process project must be under ignored data/')
    manifest=project.parent/'myo-rig-process/demo.json'
    headless=args.prepare or bool(args.author_stage) or args.solve_muscles or args.live_collision_probe or bool(args.recover_native)
    if not headless and not manifest.is_file():raise RuntimeError('Prepare the separate stand first: view-emil-process.cmd --prepare')
    from unreal_session import load_session
    if load_session():raise RuntimeError('Close the existing guarded editor before the process stand')
    if args.test or args.keyboard_test or args.review_native:
        import ctypes as ct
        from ctypes import wintypes as wt
        user=ct.WinDLL('user32');user.GetThreadDesktop.argtypes=[wt.DWORD];user.GetThreadDesktop.restype=wt.HANDLE
        user.GetUserObjectInformationW.argtypes=[wt.HANDLE,ct.c_int,ct.c_void_p,wt.DWORD,ct.POINTER(wt.DWORD)]
        name,length=ct.create_unicode_buffer(512),wt.DWORD()
        if not user.GetUserObjectInformationW(user.GetThreadDesktop(ct.WinDLL('kernel32').GetCurrentThreadId()),
            2,name,ct.sizeof(name),ct.byref(length)) or not name.value.startswith('CodexSandboxDesktop'):
            raise RuntimeError('Automated graphics checks require the isolated desktop')
    folder_used=None
    def build(settings,folder):
        nonlocal folder_used
        folder_used=folder
        if args.review_native:
            native=args.review_native.resolve(strict=True)
            if not native.is_relative_to(ROOT/'.cache/unreal') or not (native/'native-solve.json').exists():
                raise ValueError('Review an owned native diagnostic run under .cache/unreal/')
            os.environ['MYO_RIG_NATIVE_REVIEW']=str(native)
            os.environ['MYO_RIG_REVIEW_STATES']=json.dumps(args.review_states)
            os.environ['MYO_RIG_REVIEW_HIGHLIGHT']=json.dumps(args.highlight_geometry)
            os.environ['MYO_RIG_REVIEW_ISOLATE']=json.dumps(args.isolate_geometry)
        if args.recover_native:
            native=args.recover_native.resolve(strict=True)
            if not native.is_relative_to(ROOT/'.cache/unreal') or not (native/'quality-stop.json').exists():
                raise ValueError('Recover only an explicitly stopped owned diagnostic under .cache/unreal/')
            os.environ['MYO_RIG_RECOVER_NATIVE']=str(native)
        os.environ.update({'UE-LocalDataCachePath':str(ROOT/'.cache/unreal/DerivedDataCache'),
            'DOTNET_CLI_HOME':str(ROOT/'.cache/unreal/dotnet-home'),
            'MYO_FULL_SAMPLE_SESSION':str(folder),'MYO_RIG_OUTPUT':str(folder),
            'MYO_RIG_MANIFEST':str(manifest),'MYO_RIG_TESTING':'1' if args.test else '0',
            'MYO_RIG_KEYBOARD_TEST':'1' if args.keyboard_test else '0',
            'MYO_RIG_AUTHOR_STAGE':args.author_stage or '',
            'MYO_RIG_SOURCE_BONE_PROBE':'1' if args.source_bone_probe else '0'})
        record=json.loads(manifest.read_text(encoding='utf-8')) if not headless else None
        command=[str(Path(settings.engine_root)/'Engine/Binaries/Win64/UnrealEditor.exe'),str(project),
            '/Engine/Maps/Entry' if headless else record['level']+'?game=/Script/Engine.GameModeBase',
            '-NoSplash','-NoLiveCoding','-NoP4','-NoSound','-NoAnalytics','-NoZen',
            '-ddc=InstalledNoZenLocalFallback','-stdout','-FullStdOutLogOutput',
            f'-abslog={folder/"engine.log"}',f'-UserDir={ROOT/".cache/unreal/full-sample-user"}',
            f'-ShaderWorkingDir={ROOT/".cache/unreal/full-sample-shaders"}',f'-corelimit={settings.cores}',
            '-EnablePlugins=PythonScriptPlugin,EditorScriptingUtilities,ProceduralMeshComponent,ChaosFlesh,GeometryScripting'+(',MyoFleshNative' if args.native_checks else ''),
            '-ini:Engine:[/Script/PythonScriptPlugin.PythonScriptPluginSettings]:bRunPipInstallOnStartup=False']
        if args.solve_muscles or args.live_collision_probe:
            suffix='' if args.native_case=='Full' else args.native_case
            native_scene=project.parent/f'myo-rig-process/muscles/scene{suffix}.json'
            if not native_scene.exists():raise RuntimeError('Prepare this native case first: '+str(native_scene))
            os.environ['MYO_RIG_NATIVE_SCENE']=str(native_scene)
            if args.resume_native_entry:
                entry=args.resume_native_entry.resolve(strict=True)
                if not entry.is_relative_to(ROOT/'.cache/unreal') or not (entry.parent/'native-solve.json').exists():
                    raise ValueError('Resume an owned diagnostic native entry with source provenance')
                os.environ['MYO_RIG_NATIVE_RESTART']=str(entry)
            else:os.environ.pop('MYO_RIG_NATIVE_RESTART',None)
            if args.solve_muscles and args.native_case.startswith('ClosedSolid'):
                os.environ['MYO_NATIVE_CONTACT_TRACE']=str(folder/'native-contact-entry')
            os.environ['MYO_RIG_SOLVER_BOOTSTRAP']=str(ROOT/'integrations/unreal/scripts'/(
                'emil_process_live_collision.py' if args.live_collision_probe else 'emil_process_native.py'))
            command+=['-unattended','-NullRHI',
                "-ExecCmds=py import runpy; runpy.run_path(__import__('os').environ['MYO_RIG_SOLVER_BOOTSTRAP'])"]
        elif headless:
            script='emil_process_recover.py' if args.recover_native else 'emil_process_muscles.py' if args.author_stage else 'emil_process_scene.py'
            command+=['-unattended','-NullRHI','-run=pythonscript',f'-script={ROOT/"integrations/unreal/scripts"/script}']
        else:
            os.environ['MYO_RIG_BOOTSTRAP']=str(ROOT/'integrations/unreal/scripts'/('emil_process_review.py' if args.review_native else 'emil_process_game.py'))
            command+=['-game','-d3d11','-windowed','-ResX=1280','-ResY=720',
                f'-ExecCmds=t.MaxFPS {args.fps},r.VSync 0,py import runpy; '
                "runpy.run_path(__import__('os').environ['MYO_RIG_BOOTSTRAP'])"]
            if args.test or args.keyboard_test or args.review_native:command.append('-unattended')
        return command
    original_violation=profile.violation
    def violation(sample,settings):
        error=folder_used/'process-error.json' if folder_used else None
        reason=original_violation(sample,settings) or ('process_script_error' if error and error.exists() else None)
        expected_bootstrap='live-collision.json' if args.live_collision_probe else 'native-solve.json'
        if not reason and (args.solve_muscles or args.live_collision_probe) and sample.get('elapsed_s',0)>90 and not (folder_used/expected_bootstrap).exists():
            reason='native_bootstrap_did_not_start'
        if not reason and args.solve_muscles and sample.get('elapsed_s',0)>180:
            progress=folder_used/'native-progress.json'
            if not progress.exists():progress=folder_used/'native-solve.json'
            if progress.exists() and time.time()-progress.stat().st_mtime>120:
                reason='native_progress_stall'
        return reason
    profile.build_command,profile.violation=build,violation
    sys.argv=['profile_unreal.py','--stage','editor' if headless else 'viewer','--visible','--seconds','0',
        '--cores',args.cores,'--fps',str(args.fps),'--job-gib','8','--min-free-gib','6','--normal-priority']
    if args.output:sys.argv+=['--output',str(args.output.resolve())]
    if not headless:sys.argv+=['--expected-map','L_RigProcess']
    result=profile.main()
    if args.solve_muscles and folder_used is not None:mark_guard_stop(folder_used)
    if folder_used is not None:
        error=folder_used/'process-error.json'
        if error.exists():raise RuntimeError(error.read_text(encoding='utf-8'))
        report=folder_used/('live-collision.json' if args.live_collision_probe else 'native-recovery.json' if args.recover_native else 'native-review.json' if args.review_native else 'native-solve.json' if args.solve_muscles else 'process-author.json' if args.author_stage else 'process-prepare.json' if args.prepare else 'process-demo.json')
        if not report.exists():raise RuntimeError('Missing process report: '+str(folder_used))
        record=json.loads(report.read_text(encoding='utf-8'))
        if not record.get('ok'):raise RuntimeError('Process stand failed: '+str(report))
        if args.test and (not record.get('test_complete') or record['max_angle_error_deg']>.03):
            raise RuntimeError('Finite process stand validation failed: '+str(report))
        if args.keyboard_test:
            validation=folder_used/'keyboard-validation.json'
            if not validation.exists() or not json.loads(validation.read_text(encoding='utf-8')).get('ok'):
                raise RuntimeError('Actual window-key validation failed')
    return result


if __name__=='__main__':raise SystemExit(main())
