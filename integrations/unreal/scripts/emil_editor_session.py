"""One guarded editor; local file requests avoid repeated engine startup."""

import json
import os
from pathlib import Path
import runpy
import sys
import time
import traceback
import unreal

PROJECT = Path(__file__).resolve().parents[3]
SESSION = Path(os.environ["MYO_EDITOR_OUTPUT"])
INBOX = SESSION/"requests"
INBOX.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(Path(__file__).resolve().parent))


def write(path,value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value,indent=2),encoding="utf-8")
    temporary.replace(path)


def inspect():
    editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    world = editor.get_editor_world()
    game = editor.get_game_world()
    return {"editor_pid":os.getpid(),"engine":unreal.SystemLibrary.get_engine_version(),
            "world":(world or game).get_path_name(),"playing":game is not None,
            "flesh_actors":[a.get_path_name() for a in unreal.GameplayStatics.get_all_actors_of_class(world or game,unreal.FleshActor)]}


def desktop_name():
    """Record the real Win32 desktop so an isolated worker is not mistaken for the viewer."""
    if os.name!="nt": return None
    import ctypes as ct
    from ctypes import wintypes as wt
    api = ct.WinDLL("user32")
    api.GetThreadDesktop.argtypes = [wt.DWORD]
    api.GetThreadDesktop.restype = wt.HANDLE
    api.GetUserObjectInformationW.argtypes = [wt.HANDLE,ct.c_int,ct.c_void_p,wt.DWORD,ct.POINTER(wt.DWORD)]
    desktop = api.GetThreadDesktop(ct.WinDLL("kernel32").GetCurrentThreadId())
    name,length = ct.create_unicode_buffer(512),wt.DWORD()
    return name.value if api.GetUserObjectInformationW(desktop,2,name,ct.sizeof(name),ct.byref(length)) else None


def poll(delta):
    requests = sorted(INBOX.glob("*.json"))
    if not requests:
        return
    path = requests[0]
    response = SESSION/(path.stem+".result.json")
    started = time.monotonic()
    try:
        request = json.loads(path.read_text(encoding="utf-8"))
        path.rename(path.with_suffix(".running"))
        if request.get("action")=="inspect":
            result = inspect()
        else:
            script = (PROJECT/request["script"]).resolve()
            if not script.is_relative_to(PROJECT) or script.suffix!=".py":
                raise ValueError("Session scripts must be Python files inside this workspace")
            namespace = runpy.run_path(str(script),init_globals={"REQUEST":request.get("args",{}),
                "SESSION_OUTPUT":str(SESSION)},run_name="__main__")
            result = namespace.get("RESULT",{})
        write(response,{"ok":True,"seconds":time.monotonic()-started,"result":result})
    except Exception:
        write(response,{"ok":False,"seconds":time.monotonic()-started,"error":traceback.format_exc()})


os.environ["MYO_EDITOR_SESSION"] = "1"
BACKGROUND_REALTIME = False
if (desktop_name() or "").startswith("CodexSandboxDesktop"):
    # Match Epic's editor automation: keep background viewports updating on
    # the isolated desktop. This reflected native setter does not SaveConfig
    # or broadcast a preference edit, and needs no version-specific DLL ABI.
    performance = unreal.find_object(None,"/Script/UnrealEd.Default__EditorPerformanceSettings")
    if performance is None:
        raise RuntimeError("The isolated editor performance settings CDO is missing")
    unreal.get_default_object(unreal.SystemLibrary).call_method("SetBoolPropertyByName",(
        performance,unreal.Name("bThrottleCPUWhenNotForeground"),False))
    BACKGROUND_REALTIME = True
    performance = None
world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
for actor in unreal.GameplayStatics.get_all_actors_of_class(world,unreal.FleshActor):
    actor.get_editor_property("flesh_component").get_editor_property("mesh").set_visibility(False)
    for component in actor.get_components_by_class(unreal.SkeletalMeshComponent):
        asset = component.get_skinned_asset()
        if asset and not world.get_path_name().startswith(("/Game/Generated/EmilArmBench/","/Game/Generated/EmilTutorialRight/")):
            component.set_visibility(asset.get_name() in ("SK_Bones","SK_BicepsSource"))
for actor in unreal.GameplayStatics.get_all_actors_of_class(world,unreal.DeformableSolverActor):
    actor.get_editor_property("solver_component").set_component_tick_enabled(False)
cameras = unreal.GameplayStatics.get_all_actors_of_class(world,unreal.CameraActor)
if cameras:
    presentation = json.loads((PROJECT/"data/epic/emil/motion.json").read_text())["presentation"]
    frame = unreal.Transform(location=unreal.Vector(*presentation["translation_cm"]),
                             rotation=unreal.Quat(*presentation["rotation_xyzw"]).rotator())
    center = unreal.Vector(10,0,6)
    pos = center+unreal.Vector(.42,.90,.12)*210
    cameras[0].set_actor_location(unreal.MathLibrary.inverse_transform_location(frame,pos),False,True)
    cameras[0].set_actor_rotation(unreal.MathLibrary.inverse_transform_rotation(frame,
        unreal.MathLibrary.find_look_at_rotation(pos,center)),False)
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).pilot_level_actor(cameras[0])
if world.get_path_name().startswith("/Game/Generated/EmilArm_v2/L_EmilSourceReview."):
    source_script = PROJECT/"integrations/unreal/scripts/emil_source_review.py"
    runpy.run_path(str(source_script),init_globals={"REQUEST":{"action":"pose",
        "clip":"ANIM_Emil_liftWeights","time":2.,"full_muscles":True,"playing":True}},run_name="__main__")
    runpy.run_path(str(source_script),init_globals={"REQUEST":{"action":"view",
        "framing":"arm","azimuth":90.,"distance":240.}},run_name="__main__")
elif world.get_path_name().startswith("/Game/Generated/EmilArmBench/"):
    import emil_bench
    import emil_bench_runtime
    import emil_bench_editor
    emil_bench_editor.install()
    emil_bench_runtime.start(world,playing=False,angle=90.)
    emil_bench.frame(world)
elif world.get_path_name().startswith("/Game/Generated/EmilTutorialRight/"):
    import emil_tutorial
    arm = emil_tutorial.actors(world)
    for component in emil_tutorial.meshes(arm).values():
        component.set_visibility(True)
        component.call_method("SetMeshDeformer",(None,))
    emil_tutorial.frame(world,arm)
unreal.SystemLibrary.execute_console_command(world,"t.MaxFPS 30")
HANDLE = unreal.register_slate_post_tick_callback(poll)
write(PROJECT/".cache/unreal/editor-session.json",{"pid":os.getpid(),"directory":str(SESSION),"ready":True,"desktop":desktop_name(),"background_realtime":BACKGROUND_REALTIME})
write(SESSION/"editor-ready.json",inspect())
# Python references to the old level prevent Save As from replacing it later.
world = actor = component = asset = None
cameras = []
