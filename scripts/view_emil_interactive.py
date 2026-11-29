"""Open the prepared right-arm stand with live local MuJoCo and user commands."""

import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import time

import profile_unreal as profile
from unreal_session import load_session
from view_emil_demo import ROOT,DATA,desktop_name,viewer_lock,_sha


def prepared(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise RuntimeError("Prepare the interactive stand first; manifest missing: "+str(path))
    result = json.loads(path.read_text(encoding="utf-8"))
    if (result.get("schema")!="myo.emil_tutorial_interactive.v1"
            or not str(result.get("level","")).startswith("/Game/")
            or not result.get("source_files") or not isinstance(result.get("contracts"),dict)):
        raise RuntimeError("The prepared interactive manifest has an incompatible contract")
    for record in result["source_files"]:
        filename = Path(record["path"]).resolve()
        if (not filename.is_relative_to(ROOT) or not filename.is_file()
                or _sha(filename)!=record["sha256"]
                or "size_bytes" in record and filename.stat().st_size!=record["size_bytes"]):
            raise RuntimeError("An interactive source/derived file changed: "+str(filename))
    return result


def build_command(args,output,options):
    engine = Path(args.engine_root)
    version = json.loads((engine/"Engine/Build/Build.version").read_text(encoding="utf-8"))
    expected = json.loads((ROOT/"integrations/unreal/engine-version.json").read_text(encoding="utf-8"))
    if [version[k] for k in ("MajorVersion","MinorVersion","PatchVersion","Changelist")]!=[
            expected[k] for k in ("major","minor","patch","changelist")]:
        raise RuntimeError("Unvalidated Unreal build")
    metadata = prepared(options.manifest)
    cache = ROOT/".cache/unreal"
    shader = cache/"StandaloneShaders"
    shader.mkdir(parents=True,exist_ok=True)
    os.environ["UE-LocalDataCachePath"] = str(cache/"DerivedDataCache")
    os.environ["UE_PYTHONPATH"] = str(cache/"User/Intermediate/PipInstall/Lib/site-packages")
    config = {"output":str(output),"manifest":str(Path(options.manifest).resolve()),
        "mode":"demo" if options.demo else "manual","testing":options.test,
        "capture":options.test_captures}
    config_path = output/"interactive-config.json"
    config_path.write_text(json.dumps(config,indent=2),encoding="utf-8")
    os.environ["MYO_TUTORIAL_INTERACTIVE_CONFIG"] = str(config_path)
    os.environ["MYO_TUTORIAL_INTERACTIVE_SCRIPT"] = str(
        ROOT/"integrations/unreal/scripts/emil_tutorial_live_bootstrap.py")
    return [str(engine/"Engine/Binaries/Win64/UnrealEditor.exe"),
        str(ROOT/"integrations/unreal/MyoD1/MyoD1.uproject"),metadata["level"],
        f"-UserDir={cache/'StandaloneUser'}",f"-ShaderWorkingDir={shader}",f"-corelimit={args.cores}",
        "-NoSplash","-NoLiveCoding","-NoP4","-NoSound","-unattended","-NoZen",
        "-ddc=InstalledNoZenLocalFallback","-NoAssetRegistryCacheWrite","-stdout","-FullStdOutLogOutput",
        f"-abslog={output/'engine.log'}",
        "-ini:Engine:[/Script/PythonScriptPlugin.PythonScriptPluginSettings]:bRunPipInstallOnStartup=False,"
        "[/Script/PythonScriptPlugin.PythonScriptPluginSettings]:bOfflineOnly=True,"
        "[/Script/PythonScriptPlugin.PythonScriptPluginSettings]:bDeveloperMode=False",
        "-game","-ForceEnablePython","-d3d11","-windowed","-ResX=1280","-ResY=720",
        f"-ExecCmds=t.MaxFPS {options.fps},r.VSync 0,r.AntiAliasingMethod 1,py import runpy; "
        "runpy.run_path(__import__('os').environ['MYO_TUTORIAL_INTERACTIVE_SCRIPT'])"]


def native_pixel_difference(output,first,second):
    import numpy as np
    from PIL import Image
    images = []
    for filename in (first,second):
        path = Path(filename).resolve()
        if not path.is_relative_to(output.resolve()): raise ValueError("Native comparison frame escapes its run output")
        with Image.open(path) as image:
            images.append(np.asarray(image.convert("RGB"),dtype=np.int16))
    if images[0].shape!=images[1].shape or images[0].shape[:2]!=(720,1280):
        raise RuntimeError("The native comparison viewport dimensions changed")
    difference = np.abs(images[1]-images[0])
    return {"mean_abs_rgb":float(difference.mean()),
        "changed_pixels_above_6":int(np.count_nonzero(difference.max(axis=2)>6)),
        "viewport_size":[1280,720],"physical_state_held":True,"dynamic_screen_messages":False}


def verify_gpu_render_comparisons(output,report):
    """Measure native viewport pixels; never infer rendered deformation from setters."""
    comparisons = report.get("gpu_render_comparisons",{})
    if not report.get("gpu_render_comparisons_ready") or set(comparisons)!={"Muscles","Fat","Skin"}:
        raise RuntimeError("Native ML blend comparison frames were not produced for every role")
    results = {}
    for role,record in comparisons.items():
        if record.get("restored_weight")!=1. or record.get("screen_messages_disabled") is not True:
            raise RuntimeError("The native ML comparison did not restore its blend or exclude the dynamic HUD")
        for weight in (0,1):
            shot = record["weight"+str(weight)]
            if (shot["physical_packet"]!=record["physical_packet"] or not shot["visual"].get("validated")
                    or shot["visual"].get("input_sequence")!=record["input_sequence"]
                    or not shot["native"].get("native_cpu_setup_verified")
                    or shot["native"].get("component_weight")!=weight
                    or shot["native"].get("source_animation_advanced") is not False):
                raise RuntimeError("The ML0/1 frames do not share a verified held physical input: "+role)
        measured = native_pixel_difference(output,record["weight0"]["frame"],record["weight1"]["frame"])
        measured["scope"] = "Native same-pose ML0/1 image difference; anatomical accuracy is not established"
        record["pixel_comparison"] = measured
        if measured["changed_pixels_above_6"]<50:
            raise RuntimeError("No material native GPU deformation measured for "+role+": "+str(measured))
        results[role] = measured
    report["rendered_gpu_effect_proven"] = True
    return results


def verify_renderer_activation_fixture(output,report):
    """Prove response to curves at fixed q independently of real physical tests."""
    import copy
    record = report.get("renderer_activation_fixture",{})
    if (not record.get("diagnostic_only") or record.get("sent_to_physics") is not False
            or not record.get("restored_real_packet") or not record.get("ready_for_pixel_comparison")
            or not record.get("screen_messages_disabled") or set(record.get("phases",{}))!={"rest","flex"}):
        raise RuntimeError("The renderer-only activation fixture or physical-state restoration is incomplete")
    physical = record["physical_packet"]
    original_muscles = {item["name"]:item for item in physical["muscles"]}
    for phase_name,phase in record["phases"].items():
        envelope = phase["fixture_input"]
        if (envelope.get("schema")!="myo.emil_renderer_fixture.v1"
                or envelope["renderer_diagnostic_fixture"].get("sent_to_physics") is not False):
            raise RuntimeError("The renderer fixture was mislabeled as physical telemetry")
        candidate = copy.deepcopy(envelope["packet"])
        for muscle in candidate["muscles"]:
            expected = 1. if phase_name=="flex" and muscle["name"] in ("BIClong","BICshort","BRA") else 0.
            if muscle["activation"]!=expected: raise RuntimeError("The renderer fixture has an unexpected activation")
            muscle["activation"] = original_muscles[muscle["name"]]["activation"]
        if candidate!=physical: raise RuntimeError("The renderer fixture changed more than activation values")
        if set(phase["frames"])!={"Muscles","Fat","Skin"}: raise RuntimeError("An activation fixture layer was not captured")
        expected_curves = {"BicepsActivation":float(phase_name=="flex"),
            "BrachialisActivation":float(phase_name=="flex"),"TricepsActivation":0.}
        for shot in phase["frames"].values():
            visual,native = shot["visual"],shot["native"]
            if (not visual.get("validated") or visual.get("input_kind")!="renderer_activation_fixture"
                    or visual.get("fixture_phase")!=phase_name or visual.get("input_sequence")!=physical["sequence"]
                    or not native.get("native_cpu_setup_verified") or native.get("component_weight")!=1.
                    or native.get("source_animation_advanced") is not False):
                raise RuntimeError("The native activation fixture did not validate its held input")
            for component in visual["components"].values():
                if component.get("bone_count")!=87 or any(abs(component["curves"][name]-value)>1e-5
                        for name,value in expected_curves.items()):
                    raise RuntimeError("The fixture's actual native bones/curves differ from its request")
    restored = record["restored_visual_readback"]
    if not restored.get("validated") or restored.get("input_kind")!="physical" or restored.get("input_sequence")!=physical["sequence"]:
        raise RuntimeError("Actual native input did not return to the unchanged physical packet")
    results = {}
    for role in ("Muscles","Fat","Skin"):
        measured = native_pixel_difference(output,record["phases"]["rest"]["frames"][role]["frame"],
            record["phases"]["flex"]["frames"][role]["frame"])
        measured["scope"] = "Renderer-only activation0 versus flexor activation1 at the same real physical q; not a physical episode"
        if measured["changed_pixels_above_6"]<50:
            raise RuntimeError("No visible native GPU activation response for "+role+": "+str(measured))
        results[role] = measured
    record["pixel_comparisons"] = results
    record["rendered_gpu_activation_response_proven"] = True
    report["rendered_gpu_activation_response_proven"] = True
    return results


def run_guard(options):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = ROOT/".cache/unreal/profiles"/(stamp+"-tutorial-interactive")
    previous_builder,previous_argv,previous_violation = profile.build_command,sys.argv,profile.violation
    startup = {"started":None,"ready":False}
    def build(args,folder):
        command = build_command(args,folder,options)
        startup["started"] = time.monotonic()
        return command
    def violation(sample,args):
        reason = previous_violation(sample,args)
        if reason or startup["started"] is None: return reason
        try:
            report = json.loads((output/"emil.json").read_text(encoding="utf-8"))
        except (OSError,ValueError):
            report = {}
        if report.get("error"): return "interactive_bootstrap_or_runtime_error"
        startup["ready"] = startup["ready"] or report.get("viewer_ready") is True
        if not startup["ready"] and time.monotonic()-startup["started"]>options.startup_timeout:
            return "interactive_startup_timeout"
        return None
    profile.build_command,profile.violation = build,violation
    sys.argv = ["profile_unreal.py","--stage","editor",
        "--seconds",str(options.test_timeout if options.test else 0),
        "--cores",options.cores,"--job-gib",str(options.job_gib),"--min-free-gib","6",
        "--output",str(output),"--engine-root",options.engine_root,
        "--visible","--normal-priority","--fps",str(options.fps)]
    try:
        result = profile.main()
    finally:
        profile.build_command,sys.argv,profile.violation = previous_builder,previous_argv,previous_violation
    summary = json.loads((output/"summary.json").read_text(encoding="utf-8"))
    path = output/"emil.json"
    report = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if result or summary.get("status")!="completed" or report.get("error") or not report.get("viewer_ready"):
        raise RuntimeError("The guarded interactive viewer did not complete: "+str(output)+"\n"+
            str(report.get("error") or summary.get("stop_reason") or summary.get("error") or summary["status"]))
    if options.test and not (report.get("ok") and report.get("native_game_validated")):
        raise RuntimeError("The scripted live MuJoCo/render test did not pass: "+str(output))
    if options.test_captures:
        try:
            report["gpu_pixel_validation"] = verify_gpu_render_comparisons(output,report)
            report["activation_pixel_validation"] = verify_renderer_activation_fixture(output,report)
        except Exception as error:
            if "gpu_pixel_validation" not in report: report["rendered_gpu_effect_proven"] = False
            report["rendered_gpu_activation_response_proven"] = False
            report["ok"] = False
            report["gpu_pixel_validation_error"] = str(error)
            path.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
            raise
        path.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__,epilog=
        "Up/Down target angle; Left/Right preferred effort; Z release; X full effort; C coactivation. "
        "1/2/3 tissue layers, 4 physical model, +/- payload mass, H detailed telemetry, RMB orbit, wheel zoom, Space pause, Esc exit. "
        "MuJoCo owns motion; the local heuristic supplies delayed muscle commands. No viewing timer.")
    parser.add_argument("--manifest",type=Path,default=DATA/"interactive.json")
    parser.add_argument("--demo",action="store_true",help="Explicit automatic target commands; the physical joint remains free")
    parser.add_argument("--fps",type=int,choices=(0,30,60),default=60)
    parser.add_argument("--cores",default="all")
    parser.add_argument("--job-gib",type=float,default=8.)
    parser.add_argument("--test",action="store_true",help="Finite scripted physics/render proof on the isolated test desktop")
    parser.add_argument("--test-captures",action="store_true")
    parser.add_argument("--test-timeout",type=int,default=120)
    parser.add_argument("--startup-timeout",type=float,default=90.)
    parser.add_argument("--engine-root",default=r"C:\Program Files\Epic Games\UE_5.8")
    args = parser.parse_args()
    if args.test_captures and not args.test: parser.error("--test-captures requires --test")
    if not 1<=args.test_timeout<=120: parser.error("Use1..120 seconds for the finite isolated test")
    if args.startup_timeout<=0: parser.error("The startup timeout must be positive")
    if not .125<=args.job_gib<=8.: parser.error("Use a job limit within0.125..8GiB")
    if args.test and args.demo: parser.error("The finite test supplies its own explicit commands")
    session = load_session()
    if session is not None:
        raise RuntimeError("Close the existing guarded editor before the separate viewer (PID "+str(session["pid"])+").")
    if args.test and not desktop_name().startswith("CodexSandboxDesktop"):
        raise RuntimeError("Automated rendering checks require the isolated test desktop")
    with viewer_lock():
        prepared(args.manifest)
        print("Opening interactive MuJoCo arm | arrows target/effort | +/- load | 1/2/3 layers 4 physics | H details | Esc exit",flush=True)
        output = run_guard(args)
        print("Interactive viewer report:",output/"emil.json",flush=True)


if __name__=="__main__":
    try:
        main()
    except (RuntimeError,OSError,ValueError) as error:
        print("Emil interactive: "+str(error),file=sys.stderr,flush=True)
        raise SystemExit(1)
