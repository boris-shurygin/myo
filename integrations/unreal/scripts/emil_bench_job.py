"""File-queue entry point for the fixed right-arm bench."""

import json
import importlib
import unreal
import emil_bench
import emil_bench_runtime
import emil_bench_editor

action = REQUEST.get("action","inspect")
importlib.reload(emil_bench)
if action in ("setup","pose"):
    emil_bench_runtime.stop()
    importlib.reload(emil_bench_runtime)
editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
emil_bench_editor.install(REQUEST.get("angle"))
if action=="setup":
    RESULT = emil_bench.setup()
elif action=="prepare_flesh":
    if editor.get_game_world() is not None:
        raise RuntimeError("End Play before preparing native Flesh")
    import emil_bench_flesh
    importlib.reload(emil_bench_flesh)
    RESULT = emil_bench_flesh.prepare(editor.get_editor_world(),REQUEST.get("role","Biceps"))
elif action=="run":
    if editor.get_game_world() is not None:
        raise RuntimeError("End Play before starting another native stage")
    emil_bench_runtime.stop()
    importlib.reload(emil_bench_runtime)
    # Set render association before duplicating the PIE world, never during a solver tick.
    for actor in unreal.GameplayStatics.get_all_actors_of_class(editor.get_editor_world(),unreal.FleshActor):
        tags = [str(t).removeprefix("Bench_") for t in actor.tags if str(t).startswith("Bench_")]
        if tags:
            collection = actor.get_editor_property("flesh_component").get_rest_collection()
            target = emil_bench.components(editor.get_editor_world())[tags[0]].get_skinned_asset()
            if collection.get_editor_property("target_deformation_skeleton")!=target:
                collection.set_editor_property("target_deformation_skeleton",target)
                unreal.EditorAssetLibrary.save_loaded_asset(collection)
    RESULT = emil_bench_runtime.begin(REQUEST.get("mode","passive"),REQUEST.get("testing",False),
                                     REQUEST.get("capture",False),SESSION_OUTPUT,
                                     REQUEST.get("hold_angle"),REQUEST.get("activation",.85))
else:
    world = editor.get_game_world() or editor.get_editor_world()
    if action=="stop":
        emil_bench_runtime.stop()
        if editor.get_game_world():
            unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_request_end_play()
        RESULT = {"stopped":True}
    elif action=="pose":
        emil_bench_runtime.start(world,playing=REQUEST.get("playing",False),angle=float(REQUEST.get("angle",90.)))
        RESULT = emil_bench.inspect(world)
    else:
        RESULT = emil_bench.inspect(world) if "Bones" in emil_bench.components(world) else {"world":world.get_path_name()}
unreal.SystemLibrary.collect_garbage()
