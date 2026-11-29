"""Inspect saved V2 native surfaces without another FEM solve or ML training."""

import json
import math
from pathlib import Path

import unreal

from emil_tutorial_refined import ROOT, DATA, PREVIOUS


def preview(request):
    editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    if editor.get_game_world(): raise RuntimeError("End recording before native preview")
    root, directory = (ROOT + "/Probe", DATA / "probe") if request.get("probe", True) else (ROOT, DATA)
    if request.get("ramped"):
        root, directory = ROOT + "/RampedProbe", DATA / "ramped-probe"
    if request.get("headless_ramped"):
        root, directory = ROOT + "/HeadlessRampedProbe", DATA / "headless-ramped-probe"
    if request.get("incompressible_fat"):
        root, directory = ROOT + "/IncompressibleFatProbe", DATA / "incompressible-fat-probe"
    manifest = json.loads((directory / "cache.json").read_text())
    states = json.loads((directory / "dataset/report.json").read_text())["plan"]
    index = request.get("index", 1)
    world = editor.get_editor_world()
    subsystem = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    if request.get("setup"):
        world = unreal.EditorLoadingAndSavingUtils.load_map(PREVIOUS + "/L_RightInteractiveViewerV1")
        for role in ("Muscles", "Fat"):
            actor = subsystem.spawn_actor_from_class(unreal.GeometryCacheActor, unreal.Vector())
            actor.tags = [unreal.Name("RefinedPreview" + role)]
            component = actor.get_component_by_class(unreal.GeometryCacheComponent)
            cache = unreal.load_asset(manifest["geometry_caches"][role]["asset"])
            if not component.set_geometry_cache(cache): raise RuntimeError("Cannot assign native surface " + role)
            component.set_editor_property("manual_tick", True)
            component.play()
            component.set_component_tick_enabled(False)
        actor = subsystem.spawn_actor_from_class(unreal.SkeletalMeshActor, unreal.Vector())
        actor.tags = [unreal.Name("RefinedPreviewSourceFat")]
        from emil_tutorial_interactive_ml import mesh_path
        actor.get_component_by_class(unreal.SkeletalMeshComponent).set_skeletal_mesh_asset(unreal.load_asset(mesh_path("Fat")))
    for actor in unreal.GameplayStatics.get_all_actors_of_class(world, unreal.GeometryCacheActor):
        component = actor.get_component_by_class(unreal.GeometryCacheComponent)
        component.tick_at_this_time(index / 30., False, False, False)
        component.set_visibility(not ((request.get("source_fat", False) and "RefinedPreviewFat" in map(str, actor.tags))
                                    or (request.get("isolate_fat", False) and "RefinedPreviewMuscles" in map(str, actor.tags))))
    arm = next(actor for actor in unreal.GameplayStatics.get_all_actors_of_class(world, unreal.SkeletalMeshActor)
               if "InteractiveArm" in map(str, actor.tags))
    bones = arm.get_component_by_class(unreal.SkeletalMeshComponent)
    from emil_tutorial_live_visual import _animation
    _animation(bones, unreal.load_asset(PREVIOUS + "/A_RightElbowAngle"), states[index]["angle_deg"] / 30.)
    bones.set_update_animation_in_editor(True)
    source = next(actor for actor in unreal.GameplayStatics.get_all_actors_of_class(world, unreal.SkeletalMeshActor)
                  if "RefinedPreviewSourceFat" in map(str, actor.tags)).get_component_by_class(unreal.SkeletalMeshComponent)
    _animation(source, unreal.load_asset(PREVIOUS + "/A_RightElbowAngle"), states[index]["angle_deg"] / 30.)
    source.set_update_animation_in_editor(True)
    source.set_visibility(request.get("source_fat", False))
    rig = json.loads((DATA / "rig.json").read_text())
    points = {row["name"]: unreal.Vector(*row["global_position_cm"]) for row in rig["reference"]}
    up = points["humerus_r"] - points["ulna_r"]; up /= up.length()
    side = points["hand_r"] - points["ulna_r"]
    side -= up * (side.x*up.x + side.y*up.y + side.z*up.z); side /= side.length()
    front = unreal.Vector(up.y*side.z-up.z*side.y, up.z*side.x-up.x*side.z, up.x*side.y-up.y*side.x)
    yaw = math.radians(request.get("yaw", 0.))
    center = points["ulna_r"] + up * 8.
    eye = center + (front*math.cos(yaw) + side*math.sin(yaw))*110. + up*8.
    camera = unreal.GameplayStatics.get_all_actors_of_class(world, unreal.CameraActor)[0]
    camera.set_actor_location(eye, False, True)
    camera.set_actor_rotation(unreal.MathLibrary.make_rot_from_xz(center-eye, up), False)
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).pilot_level_actor(camera)
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_set_game_view(True)
    if request.get("capture"):
        unreal.AutomationLibrary.take_high_res_screenshot(1280, 720, request["capture"], camera)
    return {"index": index, "state": states[index],
            "source": "Unchanged native LBS Fat, no solver/ML" if request.get("source_fat") else "Stock native Geometry Cache, no ML",
            "yaw": request.get("yaw", 0.)}


RESULT = preview(REQUEST)
