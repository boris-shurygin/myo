"""Prepare or run a rebuild stage inside the existing editor session."""

import json
import importlib
import os
from pathlib import Path
import runpy
import time
import unreal

session = Path(SESSION_OUTPUT)
action = REQUEST.get("action","inspect")
if action=="prepare":
    if unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world() is not None:
        raise RuntimeError("Stop the current simulation before preparing assets")
    import prepare_emil
    import emil_rebuild
    importlib.reload(emil_rebuild)
    step = REQUEST["step"]
    if not step.startswith("rebuild"):
        raise ValueError("This job only prepares the independent rebuild")
    output = session/(step+"-"+str(time.time_ns()))
    output.mkdir()
    os.environ["MYO_EMIL_STEP"] = step
    os.environ["MYO_FLESH_REPORT"] = str(output/"preparation.json")
    prepare_emil.main()
    data = json.loads((output/"preparation.json").read_text())
    RESULT = {k:data[k] for k in ("ok","step","level","flesh") if k in data}
    RESULT["report"] = str(output/"preparation.json")
elif action=="play":
    import emil_rebuild
    if unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world() is not None:
        raise RuntimeError("A simulation is already running in this editor")
    output = session/("play-"+str(time.time_ns()))
    output.mkdir()
    os.environ["MYO_EMIL_OUTPUT"] = str(output)
    os.environ["MYO_EMIL_MODE"] = REQUEST.get("step","rebuild-biceps-bones")
    os.environ["MYO_EMIL_CAPTURE"] = "1" if REQUEST.get("capture") else "0"
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_play_simulate()
    JOB = runpy.run_path(str(Path(__file__).with_name("emil_rebuild_runtime.py")))
    emil_rebuild.ACTIVE_JOB = JOB
    RESULT = {"submitted":True,"output":str(output)}
elif action=="stop":
    import emil_rebuild
    job = getattr(emil_rebuild,"ACTIVE_JOB",None)
    if job:
        unreal.unregister_ticker_callback(job["HANDLE"])
        job["tick"].__globals__["REPORT"]["cancelled"] = True
        job["save"]()
        job["finish"]()
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_request_end_play()
    RESULT = {"end_play_requested":True}
else:
    editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    game = editor.get_game_world()
    world = game or editor.get_editor_world()
    RESULT = {"editor_pid":os.getpid(),"world":world.get_path_name(),"playing":game is not None}
