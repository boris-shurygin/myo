"""Sample an unchanged source animation in the editor; no simulation or deformer."""

import time
import unreal

HANDLE = None
COMPONENTS = []
ANIMATION = None


def stop():
    global HANDLE, COMPONENTS, ANIMATION
    if HANDLE is not None:
        unreal.unregister_slate_post_tick_callback(HANDLE)
    HANDLE = None
    COMPONENTS = []
    ANIMATION = None


def tick(delta):
    position = (OFFSET+time.monotonic()-START)%LENGTH
    for mesh in COMPONENTS:
        mesh.set_position(position,False)
        # This forces evaluation even when an unfocused editor world does not tick its actors.
        mesh.override_animation_data(ANIMATION,True,False,position,1.)
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_invalidate_viewports()


def start(components,animation,position):
    global HANDLE, COMPONENTS, ANIMATION, OFFSET, START, LENGTH
    stop()
    COMPONENTS = list(components)
    ANIMATION = animation
    OFFSET = position
    START = time.monotonic()
    LENGTH = animation.get_play_length()
    HANDLE = unreal.register_slate_post_tick_callback(tick)
