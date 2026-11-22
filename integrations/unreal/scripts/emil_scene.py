"""Persist a standalone Emil viewer scene and MuJoCo-driven animation."""

import json
import unreal


def animation_asset(angle_driver=False):
    from prepare_emil import PROJECT, ROOT
    motion = json.loads((PROJECT / "data/epic/emil" / ("angle-poses.json" if angle_driver else "motion.json")).read_text())
    name = "A_ElbowAngles" if angle_driver else "A_MuJoCoExercise_v2"
    animation = unreal.load_asset(ROOT + "/" + name)
    if animation is not None:
        return animation
    factory = unreal.AnimSequenceFactory()
    factory.set_editor_property("target_skeleton", unreal.load_asset(ROOT + "/SKEL_EmilArm"))
    animation = unreal.AssetToolsHelpers.get_asset_tools().create_asset(name, ROOT, unreal.AnimSequence, factory)
    controller = animation.get_editor_property("controller")
    controller.open_bracket("MuJoCo Emil renderer boundary", False)
    controller.set_number_of_frames(unreal.FrameNumber(150), False)
    controller.set_frame_rate(unreal.FrameRate(150, 1), False)
    controller.set_frame_rate(unreal.FrameRate(50, 1), False)
    count = len(next(iter(motion["tracks"].values()))["rotations_xyzw"])
    if (count - 1) % 5 or abs(motion["dt_s"] - .02) > 1e-9:
        raise RuntimeError("Animation duration must align with the tested 50/30 Hz compression grids")
    controller.set_number_of_frames(unreal.FrameNumber(count - 1), False)
    for name, track in motion["tracks"].items():
        controller.add_bone_curve(name, False)
        if not controller.set_bone_track_keys(name, [unreal.Vector(*track["position_cm"])] * count,
                [unreal.Quat(*r) for r in track["rotations_xyzw"]], [unreal.Vector(1, 1, 1)] * count, False):
            raise RuntimeError("Cannot import Emil bone " + name)
    curves = {name: [0.] * count for name in motion["curves"]} if angle_driver else motion["curves"]
    for name, values in curves.items():
        identifier = unreal.AnimationCurveIdentifierExtensions.set_curve_identifier(
            unreal.AnimationCurveIdentifier(), name, unreal.RawCurveTrackTypes.RCT_FLOAT)
        controller.add_curve(identifier, 0, False)
        keys = [unreal.RichCurveKey(time=i * motion["dt_s"], value=v,
                                   interp_mode=unreal.RichCurveInterpMode.RCIM_LINEAR) for i, v in enumerate(values)]
        if not controller.set_curve_keys(identifier, keys, False):
            raise RuntimeError("Cannot import activation " + name)
    controller.close_bracket(False)
    unreal.EditorAssetLibrary.save_loaded_asset(animation, only_if_is_dirty=False)
    return animation


def prepare(report):
    from prepare_emil import ROOT, PROJECT
    from prepare_bones import viewer_game_mode
    from emil_polish import prepare as isolate_bones
    bone_report = {"step": "bones"}
    isolate_bones(bone_report)
    report["bone_components"] = bone_report["retained_bone_components"]
    animation = animation_asset()
    angle_animation = animation_asset(True)
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    blueprint = unreal.load_asset(ROOT + "/BP_EmilArm_v2")
    subsystem = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
    lib = unreal.SubobjectDataBlueprintFunctionLibrary
    if blueprint is None:
        factory = unreal.BlueprintFactory()
        factory.set_editor_property("parent_class", unreal.FleshActor)
        blueprint = tools.create_asset("BP_EmilArm_v2", ROOT, unreal.Blueprint, factory)
    handles = subsystem.k2_gather_subobject_data_for_blueprint(blueprint)
    existing = {lib.get_object(lib.get_data(h)).get_name(): lib.get_object(lib.get_data(h)) for h in handles}
    for item in tuple(existing.values()):
        if isinstance(item, unreal.SkeletalMeshComponent) and item.get_skinned_asset():
            name = {"SK_Bones": "Bones", "SK_Muscles": "Muscles", "SK_Fat_v2": "Fat", "SK_Skin": "Skin"}.get(item.get_skinned_asset().get_name())
            if name:
                existing[name] = item
    rest = unreal.load_asset(ROOT + "/Flesh_CoupledArm")
    rest.set_editor_property("target_deformation_skeleton", None)
    unreal.EditorAssetLibrary.save_loaded_asset(rest)
    template = next(c for c in existing.values() if isinstance(c, unreal.FleshComponent))
    template.set_rest_collection(rest)
    deformer = unreal.load_asset("/ChaosFlesh/Deformers/DG_FleshDeformer")
    from prepare_bones import material
    skin_material = material("M_EmilSkin", (.57, .32, .20), two_sided=True)
    unreal.MaterialEditingLibrary.set_material_usage(skin_material, unreal.MaterialUsage.MATUSAGE_SKELETAL_MESH)
    unreal.MaterialEditingLibrary.set_material_usage(skin_material, unreal.MaterialUsage.MATUSAGE_MESH_DEFORMER)
    unreal.MaterialEditingLibrary.recompile_material(skin_material)
    unreal.EditorAssetLibrary.save_loaded_asset(skin_material)
    fat_material = unreal.load_asset(ROOT + "/M_Subcutaneous")
    if fat_material is None:
        fat_material = tools.create_asset("M_Subcutaneous", ROOT, unreal.Material, unreal.MaterialFactoryNew())
        edit = unreal.MaterialEditingLibrary
        base = edit.create_material_expression(fat_material, unreal.MaterialExpressionConstant3Vector)
        base.set_editor_property("constant", unreal.LinearColor(.85, .62, .25, 1.))
        edit.connect_material_property(base, "", unreal.MaterialProperty.MP_BASE_COLOR)
        opacity = edit.create_material_expression(fat_material, unreal.MaterialExpressionConstant)
        opacity.set_editor_property("r", .35)
        edit.connect_material_property(opacity, "", unreal.MaterialProperty.MP_OPACITY)
        fat_material.set_editor_property("blend_mode", unreal.BlendMode.BLEND_TRANSLUCENT)
        fat_material.set_editor_property("two_sided", True)
        edit.recompile_material(fat_material)
        unreal.EditorAssetLibrary.save_loaded_asset(fat_material)
    unreal.MaterialEditingLibrary.set_material_usage(fat_material, unreal.MaterialUsage.MATUSAGE_SKELETAL_MESH)
    unreal.MaterialEditingLibrary.set_material_usage(fat_material, unreal.MaterialUsage.MATUSAGE_MESH_DEFORMER)
    fat_material.set_editor_property("translucency_lighting_mode", unreal.TranslucencyLightingMode.TLM_SURFACE_PER_PIXEL_LIGHTING)
    opacity = unreal.MaterialEditingLibrary.get_material_property_input_node(fat_material, unreal.MaterialProperty.MP_OPACITY)
    opacity.set_editor_property("r", .20)
    unreal.MaterialEditingLibrary.recompile_material(fat_material)
    unreal.EditorAssetLibrary.save_loaded_asset(fat_material)
    for name, asset in (("Bones", "SK_Bones"), ("Muscles", "SK_Muscles"),
                         ("Fat", "SK_Fat_v2"), ("Skin", "SK_Skin")):
        component = existing.get(name)
        if component is None:
            handle, reason = subsystem.add_new_subobject(unreal.AddNewSubobjectParams(
                parent_handle=handles[0], new_class=unreal.SkeletalMeshComponent, blueprint_context=blueprint))
            component = lib.get_object(lib.get_data(handle))
            if not isinstance(component, unreal.SkeletalMeshComponent):
                raise RuntimeError("Cannot create viewer surface: " + str(reason))
            subsystem.rename_subobject(handle, name)
        component.set_skeletal_mesh_asset(unreal.load_asset(ROOT + "/" + asset))
        if name in ("Fat", "Skin"):
            for index in range(max(1, component.get_num_materials())):
                component.set_material(index, fat_material if name == "Fat" else skin_material)
        component.override_animation_data(animation, False, False, 0., 1.)
        component.set_editor_property("visibility_based_anim_tick_option", unreal.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES)
        component.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
        if name != "Bones":
            component.set_editor_property("set_mesh_deformer", True)
            component.set_editor_property("mesh_deformer", deformer)
        component.set_visibility(name in ("Muscles", "Bones"))
    unreal.BlueprintEditorLibrary.compile_blueprint(blueprint)
    unreal.EditorAssetLibrary.save_loaded_asset(blueprint, only_if_is_dirty=False)
    unreal.EditorLoadingAndSavingUtils.new_blank_map(False)
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    actor = actors.spawn_actor_from_class(blueprint.generated_class(), unreal.Vector(0, 0, -120))
    presentation = json.loads((PROJECT / "data/epic/emil/motion.json").read_text())["presentation"]
    view_frame = unreal.Transform(location=unreal.Vector(*presentation["translation_cm"]),
        rotation=unreal.Quat(*presentation["rotation_xyzw"]).rotator())
    # Native active-strain directions are expressed in the source anatomy frame.
    # Rotate the view, not the FEM particle rest positions.
    actor.set_actor_transform(unreal.Transform(), False, True)
    actor.set_editor_property("tags", [unreal.Name("EmilAnatomyFrame")])
    actor.set_actor_label("EmilArm")
    component = actor.get_editor_property("flesh_component")
    component.set_rest_collection(unreal.load_asset(ROOT + "/Flesh_CoupledArm"))
    forces = component.get_editor_property("body_forces")
    forces.set_editor_property("apply_gravity", False)
    component.set_editor_property("body_forces", forces)
    solver = actors.spawn_actor_from_class(unreal.DeformableSolverActor, unreal.Vector())
    solver_component = solver.get_editor_property("solver_component")
    timing = solver_component.get_editor_property("solver_timing")
    for key, value in (("num_sub_steps", 4), ("num_solver_iterations", 25),
                       ("fix_time_step", True), ("time_step_size", 1 / 30), ("do_threaded_advance", False)):
        timing.set_editor_property(key, value)
    solver_component.set_editor_property("solver_timing", timing)
    constraints = solver_component.get_editor_property("solver_constraints")
    gs = constraints.get_editor_property("gauss_seidel_constraints")
    gs.set_editor_property("use_gauss_seidel_constraints", True)
    gs.set_editor_property("use_gs_neohookean", True)
    gs.set_editor_property("omega_sor", 1.3)
    constraints.set_editor_property("gauss_seidel_constraints", gs)
    solver_component.set_editor_property("solver_constraints", constraints)
    evolution = solver_component.get_editor_property("solver_evolution")
    quasi = evolution.get_editor_property("solver_quasistatics")
    quasi.set_editor_property("do_quasistatics", True)
    evolution.set_editor_property("solver_quasistatics", quasi)
    solver_component.set_editor_property("solver_evolution", evolution)
    muscle = solver_component.get_editor_property("solver_muscle_activation")
    muscle.set_editor_property("override_muscle_activation_with_animated_curves", True)
    muscle.set_editor_property("do_muscle_activation", True)
    solver_component.set_editor_property("solver_muscle_activation", muscle)
    forces = solver_component.get_editor_property("solver_forces")
    forces.set_editor_property("enable_gravity", False)
    solver_component.set_editor_property("solver_forces", forces)
    collisions = solver_component.get_editor_property("solver_collisions")
    collisions.set_editor_property("use_floor", False)
    solver_component.set_editor_property("solver_collisions", collisions)
    component.enable_simulation_from_actor(solver)
    camera = actors.spawn_actor_from_class(unreal.CameraActor, unreal.Vector(80, 105, 35))
    camera.set_actor_label("EmilCamera")
    camera.set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(camera.get_actor_location(), unreal.Vector(31, 0, 3)), False)
    camera.camera_component.set_field_of_view(36)
    settings = unreal.PostProcessSettings()
    settings.set_editor_property("override_auto_exposure_method", True)
    settings.set_editor_property("auto_exposure_method", unreal.AutoExposureMethod.AEM_MANUAL)
    settings.set_editor_property("override_auto_exposure_apply_physical_camera_exposure", True)
    settings.set_editor_property("auto_exposure_apply_physical_camera_exposure", False)
    settings.set_editor_property("override_auto_exposure_bias", True)
    settings.set_editor_property("auto_exposure_bias", 0.)
    camera.camera_component.set_editor_property("post_process_settings", settings)
    camera.camera_component.set_editor_property("post_process_blend_weight", 1.)
    camera.set_editor_property("auto_activate_for_player", unreal.AutoReceiveInput.PLAYER0)
    hud_material = unreal.load_asset(ROOT + "/M_HUDUnlit")
    if hud_material is None:
        hud_material = unreal.EditorAssetLibrary.duplicate_asset(
            "/Engine/EngineMaterials/DefaultTextMaterialOpaque", ROOT + "/M_HUDUnlit")
        hud_material.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_UNLIT)
    color = unreal.MaterialEditingLibrary.get_material_property_input_node(hud_material, unreal.MaterialProperty.MP_EMISSIVE_COLOR)
    if not isinstance(color, unreal.MaterialExpressionVertexColor):
        color = unreal.MaterialEditingLibrary.create_material_expression(hud_material, unreal.MaterialExpressionVertexColor)
    if not unreal.MaterialEditingLibrary.connect_material_property(color, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR):
        raise RuntimeError("Cannot connect the unlit camera HUD")
    unreal.MaterialEditingLibrary.recompile_material(hud_material)
    unreal.EditorAssetLibrary.save_loaded_asset(hud_material)
    for tag, z, size, color in (("title", 8., .68, unreal.Color(235, 228, 215, 255)),
                               ("phase", 6.8, .42, unreal.Color(235, 174, 98, 255)),
                               ("values", -7., .40, unreal.Color(210, 215, 220, 255)),
                               ("controls", -8.4, .32, unreal.Color(160, 174, 188, 255))):
        label = actors.spawn_actor_from_class(unreal.TextRenderActor, unreal.Vector())
        label.set_editor_property("tags", [unreal.Name("EmilHUD_" + tag)])
        label.attach_to_actor(camera, "None", unreal.AttachmentRule.KEEP_RELATIVE,
                              unreal.AttachmentRule.KEEP_RELATIVE, unreal.AttachmentRule.KEEP_RELATIVE, False)
        label.set_actor_relative_location(unreal.Vector(50, -15., z), False, True)
        label.set_actor_relative_rotation(unreal.Rotator(yaw=180), False, True)
        text = label.get_component_by_class(unreal.TextRenderComponent)
        text.set_world_size(size)
        text.set_text_render_color(color)
        text.set_text_material(hud_material)
        text.set_editor_property("cast_shadow", False)
        text.set_horizontal_alignment(unreal.HorizTextAligment.EHTA_LEFT)
        text.set_text("")
    for rotation, intensity, priority in ((unreal.Rotator(pitch=-35, yaw=-55), 4., 1),
                                           (unreal.Rotator(pitch=-20, yaw=135), 2., 0),
                                           (unreal.Rotator(pitch=-60, yaw=-150), 1., 0)):
        light = actors.spawn_actor_from_class(unreal.DirectionalLight, unreal.Vector(),
            unreal.MathLibrary.inverse_transform_rotation(view_frame, rotation))
        light.set_editor_property("tags", [unreal.Name("EmilAnatomyFrame")])
        light.light_component.set_mobility(unreal.ComponentMobility.MOVABLE)
        light.light_component.set_intensity(intensity)
        light.light_component.set_forward_shading_priority(priority)
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    world.get_world_settings().set_editor_property("default_game_mode", viewer_game_mode())
    level = ROOT + "/L_EmilArm"
    if not unreal.EditorLoadingAndSavingUtils.save_map(world, level):
        raise RuntimeError("Cannot persist Emil viewer")
    report.update(ok=True, level=level, animation=animation.get_path_name(), layers=3,
                  simulation="native Chaos Flesh, quasistatic GS NeoHookean", physics_feedback=False)
