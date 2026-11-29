"""Launch a separate right-arm cached viewer, without an editor window or exit timer."""

import argparse
import contextlib
import ctypes as ct
from ctypes import wintypes as wt
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import time

import profile_unreal as profile
from unreal_session import load_session

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data/epic/emil/tutorial-right"
BASE = "/Game/Generated/EmilTutorialRight"


def desktop_name():
    """Read the caller's desktop; never switch focus, input or Windows desktops."""
    user = ct.WinDLL("user32",use_last_error=True)
    kernel = ct.WinDLL("kernel32",use_last_error=True)
    user.GetThreadDesktop.argtypes,user.GetThreadDesktop.restype = [wt.DWORD],wt.HANDLE
    user.GetUserObjectInformationW.argtypes = [wt.HANDLE,ct.c_int,ct.c_void_p,wt.DWORD,ct.POINTER(wt.DWORD)]
    kernel.GetCurrentThreadId.restype = wt.DWORD
    name,needed = ct.create_unicode_buffer(512),wt.DWORD()
    desktop = user.GetThreadDesktop(kernel.GetCurrentThreadId())
    if not user.GetUserObjectInformationW(desktop,2,name,ct.sizeof(name),ct.byref(needed)):
        raise ct.WinError(ct.get_last_error())
    return name.value


@contextlib.contextmanager
def viewer_lock():
    """Prevent two full-resource viewers without touching any existing process."""
    kernel = ct.WinDLL("kernel32",use_last_error=True)
    kernel.CreateMutexW.argtypes,kernel.CreateMutexW.restype = [ct.c_void_p,wt.BOOL,wt.LPCWSTR],wt.HANDLE
    kernel.ReleaseMutex.argtypes = [wt.HANDLE]
    kernel.CloseHandle.argtypes = [wt.HANDLE]
    ct.set_last_error(0)
    handle = kernel.CreateMutexW(None,True,"Local\\MyoTutorialStandaloneViewer")
    if not handle: raise ct.WinError(ct.get_last_error())
    if ct.get_last_error()==183:
        kernel.CloseHandle(handle)
        raise RuntimeError("Close the existing separate Emil viewer before opening another")
    try:
        yield
    finally:
        kernel.ReleaseMutex(handle)
        kernel.CloseHandle(handle)


def _sha(path):
    import hashlib
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def _prepared(mode):
    path = DATA/("standalone-"+mode+".json")
    if not path.is_file(): return None
    result = json.loads(path.read_text(encoding="utf-8"))
    if (result.get("revision")!=1 or result.get("mode")!=mode or result.get("fem_enabled") is not False
            or result.get("first_cache_time_s")!=0.):
        raise RuntimeError("The standalone viewer manifest is incompatible; prepare an explicit new revision")
    records = [result["map"],*result["source_files"],result["usd"]]
    if mode=="lift":
        records.extend([result["animation_proof"]["derived"],result["animation_proof"]["bone_compression_settings"]])
    for record in records:
        filename = Path(record.get("path",record.get("usd_path",""))).resolve()
        if (not filename.is_relative_to(ROOT) or not filename.is_file()
                or filename.stat().st_size!=record["size_bytes"] or _sha(filename)!=record["sha256"]):
            raise RuntimeError("A standalone source/derived file changed: "+str(filename))
    return result


def _build_command(args,output,options,preparing):
    engine = Path(args.engine_root)
    version = json.loads((engine/"Engine/Build/Build.version").read_text(encoding="utf-8"))
    expected = json.loads((ROOT/"integrations/unreal/engine-version.json").read_text(encoding="utf-8"))
    if [version[k] for k in ("MajorVersion","MinorVersion","PatchVersion","Changelist")]!=[
            expected[k] for k in ("major","minor","patch","changelist")]:
        raise RuntimeError("Unvalidated Unreal build")
    cache = ROOT/".cache/unreal"
    user = cache/"StandaloneUser"
    shader = cache/"StandaloneShaders"
    shader.mkdir(parents=True,exist_ok=True)
    os.environ["UE-LocalDataCachePath"] = str(cache/"DerivedDataCache")
    os.environ["UE_PYTHONPATH"] = str(cache/"User/Intermediate/PipInstall/Lib/site-packages")
    ml_asset = options.ml_asset or BASE+"/ML/"+(
        "MLD_RightSkinCurvesV1" if options.mode=="curves" else "MLD_RightSkinPoseV2")
    config = {"output":str(output),"mode":options.mode,"ml_skin":options.ml_skin,
        "ml_asset":ml_asset if options.ml_skin else None,"testing":options.test,
        "capture":options.test_captures,"benchmark_seconds":options.benchmark_seconds,
        "manifest":str(DATA/("standalone-"+options.mode+".json"))}
    config_path = output/"game-config.json"
    config_path.write_text(json.dumps(config,indent=2),encoding="utf-8")
    os.environ["MYO_TUTORIAL_GAME_CONFIG"] = str(config_path)
    project = ROOT/"integrations/unreal/MyoD1/MyoD1.uproject"
    command = [str(engine/"Engine/Binaries/Win64"/("UnrealEditor-Cmd.exe" if preparing else "UnrealEditor.exe")),str(project)]
    if not preparing:
        command.append(_prepared(options.mode)["level"])
    command += [f"-UserDir={user}",f"-ShaderWorkingDir={shader}",f"-corelimit={args.cores}",
        "-NoSplash","-NoLiveCoding","-NoP4","-NoSound","-unattended","-NoZen",
        "-ddc=InstalledNoZenLocalFallback","-NoAssetRegistryCacheWrite","-stdout","-FullStdOutLogOutput",
        f"-abslog={output/'engine.log'}",
        "-ini:Engine:[/Script/PythonScriptPlugin.PythonScriptPluginSettings]:bRunPipInstallOnStartup=False,"
        "[/Script/PythonScriptPlugin.PythonScriptPluginSettings]:bOfflineOnly=True,"
        "[/Script/PythonScriptPlugin.PythonScriptPluginSettings]:bDeveloperMode=False"]
    if preparing:
        command += ["-NullRHI","-run=pythonscript",
            f"-script={ROOT/'integrations/unreal/scripts/emil_tutorial_standalone.py'}"]
    else:
        os.environ["MYO_TUTORIAL_GAME_SCRIPT"] = str(ROOT/"integrations/unreal/scripts/emil_tutorial_game_bootstrap.py")
        command += ["-game","-ForceEnablePython","-d3d11","-windowed","-ResX=1280","-ResY=720",
            f"-ExecCmds=t.MaxFPS {options.fps},r.VSync 0,r.AntiAliasingMethod 1,py import runpy; runpy.run_path(__import__('os').environ['MYO_TUTORIAL_GAME_SCRIPT'])"]
    return command


def run_guard(options,preparing):
    """Reuse the existing process-tree/RAM/GPU guards without its editor bootstrap."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = ROOT/".cache/unreal/profiles"/(stamp+"-tutorial-"+("prepare-" if preparing else "game-")+options.mode)
    previous_builder,previous_argv,previous_violation = profile.build_command,sys.argv,profile.violation
    startup = {"started":None,"ready":False}
    def build(args,folder):
        command = _build_command(args,folder,options,preparing)
        startup["started"] = time.monotonic()
        return command
    def violation(sample,args):
        reason = previous_violation(sample,args)
        if reason or preparing or startup["started"] is None: return reason
        try:
            report = json.loads((output/"emil.json").read_text(encoding="utf-8"))
        except (OSError,ValueError):
            report = {}
        if report.get("error"): return "viewer_bootstrap_or_runtime_error"
        startup["ready"] = startup["ready"] or (report.get("viewer_ready") is True
            and report.get("fem_settings_verified_before_start") is True and len(report.get("components",{}))==4)
        if not startup["ready"] and time.monotonic()-startup["started"]>options.startup_timeout:
            return "viewer_startup_timeout"
        return None
    profile.build_command,profile.violation = build,violation
    sys.argv = ["profile_unreal.py","--stage","probe" if preparing else "editor",
        "--seconds",str(120 if preparing else options.test_timeout if options.test else 0),
        "--cores","2" if preparing else options.cores,"--job-gib","6" if preparing else str(options.job_gib),
        "--min-free-gib","6","--output",str(output),"--engine-root",options.engine_root]
    if not preparing: sys.argv += ["--visible","--normal-priority","--fps",str(options.fps)]
    try:
        result = profile.main()
    finally:
        profile.build_command,sys.argv,profile.violation = previous_builder,previous_argv,previous_violation
    summary = json.loads((output/"summary.json").read_text(encoding="utf-8"))
    record_path = output/("preparation.json" if preparing else "emil.json")
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else {}
    if result or record.get("error") or summary.get("status")!="completed":
        raise RuntimeError("The guarded standalone run did not complete: "+str(output)+"\n"+
                           str(record.get("error") or summary.get("stop_reason") or summary.get("error") or summary["status"]))
    if preparing and not record.get("ok"):
        raise RuntimeError("Native standalone preparation did not produce a verified manifest: "+str(output))
    if not preparing and not record.get("viewer_ready"):
        raise RuntimeError("The separate viewer exited before native initialization: "+str(output))
    if options.test and not preparing and not (record.get("ok") and record.get("native_game_validated")):
        raise RuntimeError("Standalone clock/render validation did not pass: "+str(output))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__,epilog=
        "Uses the original Emil lift or section-8 curve animation and native cached tissues. "
        "MuJoCo is not connected. This is uncooked UnrealEditor -game, not a packaged executable.")
    parser.add_argument("--mode",choices=("lift","curves"),default="lift")
    parser.add_argument("--prepare-only",action="store_true",help="Prepare private native viewer assets, then exit")
    parser.add_argument("--ml-skin",action="store_true",help="Use the matching trained native ML skin")
    parser.add_argument("--ml-asset",help="Saved /Game/ ML asset; defaults to PoseV2 or CurvesV1")
    parser.add_argument("--fps",type=int,choices=(0,30,60),default=60,help="User frame cap; 0 uses all available rendering throughput")
    parser.add_argument("--cores",default="all")
    parser.add_argument("--job-gib",type=float,default=8.)
    parser.add_argument("--test",action="store_true",help="Finite clock/restart proof; requires the isolated test desktop")
    parser.add_argument("--test-captures",action="store_true",help="Save native viewport frames with --test")
    parser.add_argument("--test-timeout",type=int,default=120,help="Finite test budget, at most120 seconds; user viewing has no timer")
    parser.add_argument("--startup-timeout",type=float,default=90.,help="Wait for initial native readiness; no deadline after the viewer is ready")
    parser.add_argument("--benchmark-seconds",type=float,default=0.,help="Measure ordinary viewing for this many seconds after readiness, then exit; default0 stays open")
    parser.add_argument("--engine-root",default=r"C:\Program Files\Epic Games\UE_5.8")
    args = parser.parse_args()
    if args.ml_asset and (not args.ml_skin or not args.ml_asset.startswith("/Game/")):
        parser.error("--ml-asset requires --ml-skin and a /Game/ asset path")
    if args.test_captures and not args.test: parser.error("--test-captures requires --test")
    if not 1<=args.test_timeout<=120: parser.error("Use1..120 seconds for a finite test")
    if args.startup_timeout<=0: parser.error("The startup timeout must be positive")
    if args.benchmark_seconds<0 or args.benchmark_seconds and (args.test or args.prepare_only):
        parser.error("--benchmark-seconds requires ordinary viewing and a nonnegative duration")
    if not .125<=args.job_gib<=8.: parser.error("Use a job commit limit within0.125..8GiB")
    session = load_session()
    if session is not None:
        raise RuntimeError("Close the existing guarded editor service before this separate viewer (PID "+str(session["pid"])+").")
    if args.test and not desktop_name().startswith("CodexSandboxDesktop"):
        raise RuntimeError("Automated rendering checks must run on the isolated test desktop")
    with viewer_lock():
        if _prepared(args.mode) is None:
            print("Preparing separate native cached viewer assets under the resource guard...",flush=True)
            run_guard(args,True)
        if args.prepare_only:
            print("Prepared:",DATA/("standalone-"+args.mode+".json"),flush=True)
            return
        print("Opening separate Emil viewer | 1/2/3 layers | RMB orbit | Wheel zoom | R reset | Space pause | Esc exit",flush=True)
        print("Rendering cap:",args.fps or "unlimited","FPS; no user-view timeout.",flush=True)
        output = run_guard(args,False)
        print("Viewer report:",output/"emil.json",flush=True)


if __name__=="__main__":
    try:
        main()
    except (RuntimeError,OSError,ValueError) as error:
        print("Emil viewer: "+str(error),file=sys.stderr,flush=True)
        raise SystemExit(1)
