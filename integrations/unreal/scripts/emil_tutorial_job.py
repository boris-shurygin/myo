"""File-queue commands for the original-animation right-arm tutorial rebuild."""

import importlib
import unreal
import emil_tutorial as tutorial

importlib.reload(tutorial)
editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
action = REQUEST.get("action","inspect")
stage = REQUEST.get("stage","passive")
if action=="prepare" and stage=="curves" and REQUEST.get("cached",False):
    import emil_tutorial_curve_view
    importlib.reload(emil_tutorial_curve_view)
    RESULT = emil_tutorial_curve_view.prepare_playback()
elif action=="prepare":
    import emil_tutorial_paint
    importlib.reload(emil_tutorial_paint)
    RESULT = tutorial.prepare(stage)
    if REQUEST.get("cached",False):
        import json
        import emil_tutorial_cache
        importlib.reload(emil_tutorial_cache)
        metadata = json.loads((tutorial.DATA/"cache.json").read_text())
        if metadata["stage"]!=stage and not (stage in ("fat","skin") and metadata["stage"] in ("fat","skin")):
            raise RuntimeError("Record a matching tutorial stage before cached playback")
        import emil_tutorial_loop
        importlib.reload(emil_tutorial_loop)
        loop = emil_tutorial_loop.build_loop(metadata,tutorial.ROOT)
        world = editor.get_editor_world()
        manager = emil_tutorial_cache.prepare_playback(world,tutorial.actors(world),tutorial.ROOT,streaming=True)
        observed = list(manager.get_editor_property("observed_components"))
        observed[0].set_editor_property("usd_cache_directory",unreal.DirectoryPath(loop["loop"]["usd_directory_asset"]))
        manager.set_editor_property("observed_components",observed)
        if not unreal.EditorLoadingAndSavingUtils.save_map(world,tutorial.LEVEL):
            raise RuntimeError("Cannot save tutorial playback scene")
        RESULT["playback"] = manager.get_path_name()
    if REQUEST.get("record",False):
        import emil_tutorial_cache
        importlib.reload(emil_tutorial_cache)
        world = editor.get_editor_world()
        manager = emil_tutorial_cache.prepare(world,tutorial.actors(world),tutorial.ROOT)
        if not unreal.EditorLoadingAndSavingUtils.save_map(world,tutorial.LEVEL):
            raise RuntimeError("Cannot save tutorial recording scene")
        RESULT["recorder"] = manager.get_path_name()
elif action=="finalize_cache":
    import emil_tutorial_cache
    importlib.reload(emil_tutorial_cache)
    RESULT = emil_tutorial_cache.finalize(editor.get_editor_world(),tutorial.ROOT)
elif action=="export_training_cache":
    import json
    import emil_tutorial_cache
    importlib.reload(emil_tutorial_cache)
    metadata = json.loads((tutorial.DATA/"cache.json").read_text())
    world = editor.get_editor_world()
    RESULT = emil_tutorial_cache.generate_geometry_cache(world,tutorial.actors(world),tutorial.ROOT,metadata["usd_path"])
    (tutorial.DATA/"geometry-cache.json").write_text(json.dumps(RESULT,indent=2))
elif action=="screenshot":
    from pathlib import Path
    world = editor.get_game_world() or editor.get_editor_world()
    cameras = unreal.GameplayStatics.get_all_actors_of_class(world,unreal.CameraActor)
    if not cameras: raise RuntimeError("Open the tutorial scene before capturing its camera")
    output = Path(REQUEST["output"]).resolve()
    if not output.is_relative_to(tutorial.PROJECT) or output.suffix.lower()!=".png":
        raise ValueError("Tutorial screenshots must be PNG files inside this workspace")
    tutorial.SCREENSHOT_TASK = unreal.AutomationLibrary.take_high_res_screenshot(
        1280,720,str(output),camera=cameras[0],force_game_view=True)
    RESULT = {"submitted":True,"output":str(output),"backend":"native UE viewport"}
elif action=="pose":
    import emil_source_playback
    world = editor.get_editor_world()
    components = list(tutorial.meshes(tutorial.actors(world)).values())
    clip = unreal.load_asset(tutorial.CLIP)
    position = REQUEST.get("time",0.)
    emil_source_playback.stop()
    for component in components:
        component.call_method("SetMeshDeformer",(None,))
        component.set_position(position,False)
        component.override_animation_data(clip,False,False,position,1.)
    if REQUEST.get("playing",True):
        emil_source_playback.start(components,clip,position)
    RESULT = tutorial.inspect(world)
elif action=="layer":
    world = editor.get_game_world() or editor.get_editor_world()
    RESULT = {"visible_layer":tutorial.layer(tutorial.actors(world),REQUEST["layer"])}
elif action=="open_graph":
    if stage=="source":
        raise ValueError("The source stage has no Flesh graph; choose volume, passive or fibers")
    if stage=="curves":
        import emil_tutorial_curves
        asset = emil_tutorial_curves.coupled()
    elif stage in ("fat","skin"):
        import emil_tutorial_layers
        asset = emil_tutorial_layers.coupled()
    else:
        name = "MuscleVolumeClosed" if stage=="volume" else ("MusclesFibersClosed" if stage=="fibers" else "MusclesPassiveClosed")
        asset = unreal.load_asset(tutorial.ROOT+"/Flesh_"+name)
    unreal.get_editor_subsystem(unreal.AssetEditorSubsystem).open_editor_for_assets([asset])
    RESULT = {"opened":asset.get_path_name()}
elif action=="stop":
    import emil_source_playback
    emil_source_playback.stop()
    import emil_tutorial_runtime
    emil_tutorial_runtime.stop(cancel=True)
    if editor.get_game_world():
        unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_request_end_play()
    RESULT = {"stopped":True}
elif action=="run":
    import emil_tutorial_runtime
    emil_tutorial_runtime.stop()
    importlib.reload(emil_tutorial_runtime)
    RESULT = emil_tutorial_runtime.begin(stage,REQUEST.get("testing",False),REQUEST.get("capture",False),
        SESSION_OUTPUT,REQUEST.get("paused",False),REQUEST.get("time",0.),REQUEST.get("record",False),REQUEST.get("cached",False),REQUEST.get("loop_testing",False),REQUEST.get("ml_skin",False),ml_asset=REQUEST.get("ml_asset"))
else:
    world = editor.get_game_world() or editor.get_editor_world()
    try:
        RESULT = tutorial.inspect(world)
    except StopIteration:
        RESULT = {"world":world.get_path_name(),"playing":editor.get_game_world() is not None}
