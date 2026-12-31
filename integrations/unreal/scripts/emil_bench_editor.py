"""Restore a synchronized kinematic preview after either manual or scripted End Play."""

import unreal

HANDLE = None
SAW_PLAY = False
PREVIEW_ANGLE = 90.


def tick(delta):
    global SAW_PLAY
    editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    if editor.get_game_world() is not None:
        SAW_PLAY = True
        return
    if not SAW_PLAY:
        return
    SAW_PLAY = False
    world = editor.get_editor_world()
    if world is not None and world.get_path_name().startswith("/Game/Generated/EmilArmBench/"):
        import emil_bench_runtime
        emil_bench_runtime.start(world,playing=False,angle=PREVIEW_ANGLE)


def install(angle=None):
    global HANDLE,PREVIEW_ANGLE,SAW_PLAY
    if angle is not None:
        PREVIEW_ANGLE = angle
    if HANDLE is None:
        SAW_PLAY = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world() is not None
        HANDLE = unreal.register_slate_post_tick_callback(tick)
