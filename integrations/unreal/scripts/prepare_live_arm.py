"""Prepare the live arm with anatomical surfaces and a measured Flesh response."""

import json
import os
from pathlib import Path
import sys
import traceback

import unreal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_bones import viewer_game_mode

ROOT = "/Game/Generated/LiveArm_v1"
PROJECT = Path(__file__).resolve().parents[3]


def surface_blueprint(tools):
    bp = unreal.load_asset(ROOT + "/BP_LiveSurface")
    if bp is None:
        factory = unreal.BlueprintFactory()
        factory.set_editor_property("parent_class", unreal.Actor)
        bp = tools.create_asset("BP_LiveSurface", ROOT, unreal.Blueprint, factory)
        subsystem = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
        handles = subsystem.k2_gather_subobject_data_for_blueprint(bp)
        handle, reason = subsystem.add_new_subobject(unreal.AddNewSubobjectParams(
            parent_handle=handles[0], new_class=unreal.ProceduralMeshComponent, blueprint_context=bp))
        component = unreal.SubobjectDataBlueprintFunctionLibrary.get_object(
            unreal.SubobjectDataBlueprintFunctionLibrary.get_data(handle))
        if not isinstance(component, unreal.ProceduralMeshComponent):
            raise RuntimeError(str(reason))
        component.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
        component.set_mobility(unreal.ComponentMobility.MOVABLE)
        component.set_editor_property("use_attach_parent_bound", False)
        subsystem.rename_subobject(handle, "ArmSurface")
        unreal.BlueprintEditorLibrary.compile_blueprint(bp)
        if not unreal.EditorAssetLibrary.save_loaded_asset(bp, only_if_is_dirty=False):
            raise RuntimeError("Cannot save the surface blueprint")
    return bp


def muscle_material(tools):
    result = unreal.load_asset(ROOT + "/M_AnatomicalMuscle_v3")
    if result is None:
        result = tools.create_asset("M_AnatomicalMuscle_v3", ROOT, unreal.Material, unreal.MaterialFactoryNew())
        result.set_editor_property("two_sided", True)
        editing = unreal.MaterialEditingLibrary
        color = editing.create_material_expression(result, unreal.MaterialExpressionVectorParameter)
        color.set_editor_property("parameter_name", "MuscleTint")
        color.set_editor_property("default_value", unreal.LinearColor(.4, .06, .04, 1.))
        if not editing.connect_material_property(color, "", unreal.MaterialProperty.MP_BASE_COLOR):
            raise RuntimeError("Cannot connect muscle tint")
        ambient = editing.create_material_expression(result, unreal.MaterialExpressionMultiply)
        ambient.set_editor_property("const_b", .12)
        if not editing.connect_material_expressions(color, "", ambient, "A"):
            raise RuntimeError("Cannot connect muscle ambient shading")
        editing.connect_material_property(ambient, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)
        for prop, value in ((unreal.MaterialProperty.MP_ROUGHNESS, .65), (unreal.MaterialProperty.MP_SPECULAR, .2)):
            constant = editing.create_material_expression(result, unreal.MaterialExpressionConstant)
            constant.set_editor_property("r", value)
            editing.connect_material_property(constant, "", prop)
        editing.recompile_material(result)
        if not unreal.EditorAssetLibrary.save_loaded_asset(result, only_if_is_dirty=False):
            raise RuntimeError("Cannot save the muscle material")
    return result


def main():
    report = {"ok": False, "physics_feedback": False}
    try:
        surfaces = json.loads((PROJECT / "data/unreal/live_arm/surfaces.json").read_text(encoding="utf-8"))
        response = json.loads((PROJECT / "data/unreal/live_arm/flesh-response.json").read_text(encoding="utf-8"))
        geometry = json.loads((PROJECT / "data/unreal/myoarm/geometry.json").read_text(encoding="utf-8"))
        if surfaces["geometry_sha256"] != geometry["geometry_sha256"] or response["schema"] != "myo.flesh_response.v1":
            raise RuntimeError("Mismatched live arm inputs")
        unreal.EditorLoadingAndSavingUtils.load_map("/Game/Generated/Bones_v1/L_Bones_90")
        actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
        current = actors.get_all_level_actors()
        for entry in geometry["bodies_si"]:
            body = actors.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector())
            body.static_mesh_component.set_mobility(unreal.ComponentMobility.MOVABLE)
            body.set_actor_label("MyoBody_" + entry["name"])
            body.set_editor_property("tags", ["MyoBody:" + entry["name"]])
        names = {e["name"] for e in geometry["mesh_offsets_si"]}
        for actor in current:
            if isinstance(actor, unreal.StaticMeshActor) and actor.static_mesh_component.static_mesh is not None:
                actor.static_mesh_component.set_mobility(unreal.ComponentMobility.MOVABLE)
                name = actor.get_actor_label()
                if name in names:
                    actor.set_editor_property("tags", ["MyoGeom:" + name])
                elif name.startswith("payload"):
                    actor.set_editor_property("tags", ["MyoPayload"])
        tools = unreal.AssetToolsHelpers.get_asset_tools()
        bp = surface_blueprint(tools)
        material = muscle_material(tools)
        for entry in surfaces["muscles"]:
            actor = actors.spawn_actor_from_class(bp.generated_class(), unreal.Vector())
            actor.set_actor_label("LiveMuscle_" + entry["name"])
            actor.set_editor_property("tags", ["MyoMuscle:" + entry["name"]])
            actor.get_component_by_class(unreal.ProceduralMeshComponent).set_material(0, material)
        camera = next(a for a in current if isinstance(a, unreal.CameraActor))
        # A closer initial view; the existing navigator still controls the camera.
        center = unreal.Vector(18, 9, 102)
        old = camera.get_actor_location()
        distance = (old - center).length() * .85
        position = center + unreal.Vector(.26, -.954, .15) * distance
        navigator = camera.get_attach_parent_actor()
        navigator.set_actor_location(position, False, True)
        navigator.set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(position, center), False)
        for start in current:
            if isinstance(start, unreal.PlayerStart):
                start.set_actor_location(camera.get_actor_location(), False, True)
                start.set_actor_rotation(camera.get_actor_rotation(), False)
        for name, caption, height in (("Title", "MYO | MuJoCo heuristic", 5.2),
                                      ("Status", "Waiting for local model...", 4.4),
                                      ("Biceps", "Biceps", -4.1), ("Triceps", "Triceps", -4.8)):
            label = actors.spawn_actor_from_class(unreal.TextRenderActor, unreal.Vector())
            label.set_editor_property("tags", ["MyoHUD:" + name])
            label.attach_to_actor(camera, "None", unreal.AttachmentRule.KEEP_RELATIVE,
                                  unreal.AttachmentRule.KEEP_RELATIVE, unreal.AttachmentRule.KEEP_RELATIVE, False)
            label.set_actor_relative_location(unreal.Vector(28, 0, height), False, True)
            label.set_actor_relative_rotation(unreal.Rotator(pitch=0, yaw=180, roll=0), False, True)
            text = label.get_component_by_class(unreal.TextRenderComponent)
            text.set_text(caption)
            text.set_horizontal_alignment(unreal.HorizTextAligment.EHTA_CENTER)
            text.set_world_size(.45)
            if name == "Biceps":
                text.set_text_render_color(unreal.Color(r=255, g=155, b=110, a=255))
            elif name == "Triceps":
                text.set_text_render_color(unreal.Color(r=230, g=140, b=200, a=255))
        world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
        world.get_world_settings().set_editor_property("default_game_mode", viewer_game_mode())
        level = ROOT + "/L_LiveArm"
        if not unreal.EditorLoadingAndSavingUtils.save_map(world, level):
            raise RuntimeError("Cannot save live arm level")
        paths = [level + ".umap", bp.get_path_name().split(".")[0] + ".uasset", material.get_path_name().split(".")[0] + ".uasset"]
        content = Path(unreal.Paths.project_content_dir())
        files = [str(content / p.removeprefix("/Game/")) for p in paths]
        if not all(Path(p).is_file() for p in files):
            raise RuntimeError("Live scene assets were not persisted")
        report.update(ok=True, level=level, geometry_sha256=geometry["geometry_sha256"], asset_files=files,
                      muscles=[e["name"] for e in surfaces["muscles"]], deformer="flesh_equilibrium_atlas_v1")
    except Exception:
        report["error"] = traceback.format_exc()
        unreal.log_error(report["error"])
        raise
    finally:
        encoded = json.dumps(report, indent=2)
        Path(os.environ["MYO_FLESH_REPORT"]).write_text(encoded, encoding="utf-8")
        (Path(unreal.Paths.project_saved_dir()) / "Myo/live-arm-import.json").write_text(encoded, encoding="utf-8")


if __name__ == "__main__":
    main()
