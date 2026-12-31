"""Small native Flesh activation fixture; deliberately not the anatomical arm."""

import json
import os
from pathlib import Path
import sys
import traceback

import unreal

ROOT = "/Game/Generated/FleshActivation_v1"
CURVE = "ProbeActivation"
SKELETAL_CUBE = "/Engine/EngineMeshes/SkeletalCube.SkeletalCube"
DRIVER_MESH = SKELETAL_CUBE

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_bones import add_camera_navigation, material as preview_material, viewer_game_mode


def driver_assets(tools, root=ROOT, curve=CURVE, curve_points=None):
    # The stock cube is only a hidden curve carrier. It is never edited/saved.
    mesh = unreal.load_asset(SKELETAL_CUBE)
    skeleton = mesh.get_editor_property("skeleton")
    animation = unreal.load_asset(root + "/A_ActivationCycle")
    if animation is None:
        factory = unreal.AnimSequenceFactory()
        factory.set_editor_property("target_skeleton", skeleton)
        animation = tools.create_asset("A_ActivationCycle", root, unreal.AnimSequence, factory)
        controller = animation.get_editor_property("controller")
        controller.set_frame_rate(unreal.FrameRate(30, 1), False)
        controller.set_number_of_frames(unreal.FrameNumber(180), False)
        identifier = unreal.AnimationCurveIdentifierExtensions.set_curve_identifier(
            unreal.AnimationCurveIdentifier(), curve, unreal.RawCurveTrackTypes.RCT_FLOAT)
        if not controller.add_curve(identifier, 0, False):
            raise RuntimeError("Cannot create diagnostic activation curve")
        keys = []
        for t, v in curve_points or ((0., 0.), (1., 0.), (2., .8), (3., .8), (4., 0.), (6., 0.)):
            key = unreal.RichCurveKey()
            key.set_editor_property("time", t)
            key.set_editor_property("value", v)
            key.set_editor_property("interp_mode", unreal.RichCurveInterpMode.RCIM_LINEAR)
            keys.append(key)
        if not controller.set_curve_keys(identifier, keys, False):
            raise RuntimeError("Cannot set diagnostic activation keys")
    if not unreal.EditorAssetLibrary.save_loaded_asset(animation, only_if_is_dirty=False):
        raise RuntimeError("Cannot save diagnostic animation")
    return mesh, animation


def specimen_blueprint(tools, mesh, animation, root=ROOT, autoplay=True):
    blueprint = unreal.load_asset(f"{root}/BP_ActivationSpecimen")
    subsystem = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
    data_library = unreal.SubobjectDataBlueprintFunctionLibrary
    if blueprint is None:
        factory = unreal.BlueprintFactory()
        factory.set_editor_property("parent_class", unreal.FleshActor)
        blueprint = tools.create_asset("BP_ActivationSpecimen", root, unreal.Blueprint, factory)
        handles = subsystem.k2_gather_subobject_data_for_blueprint(blueprint)
        handle, reason = subsystem.add_new_subobject(unreal.AddNewSubobjectParams(
            parent_handle=handles[0], new_class=unreal.SkeletalMeshComponent, blueprint_context=blueprint))
        data = data_library.get_data(handle)
        skel = data_library.get_object(data)
        if not isinstance(skel, unreal.SkeletalMeshComponent):
            raise RuntimeError(f"Cannot add the activation curve component: {reason}")
        subsystem.rename_subobject(handle, "ActivationDriver")
    else:
        handles = subsystem.k2_gather_subobject_data_for_blueprint(blueprint)
        skel = next(data_library.get_object(data_library.get_data(h)) for h in handles
                    if isinstance(data_library.get_object(data_library.get_data(h)), unreal.SkeletalMeshComponent))
    skel.set_skeletal_mesh_asset(mesh)
    skel.override_animation_data(animation, autoplay, autoplay, 0., 1.)
    skel.set_visibility(False)
    skel.set_editor_property("visibility_based_anim_tick_option", unreal.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES)
    unreal.BlueprintEditorLibrary.compile_blueprint(blueprint)
    if not unreal.EditorAssetLibrary.save_loaded_asset(blueprint, only_if_is_dirty=False):
        raise RuntimeError("Cannot save activation specimen blueprint")
    return blueprint


def main():
    report_path = Path(unreal.Paths.project_saved_dir()) / "Myo/flesh-activation-import.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {"ok": False, "physics_feedback": False}
    try:
        tools = unreal.AssetToolsHelpers.get_asset_tools()
        driver_mesh, animation = driver_assets(tools)
        library = unreal.DataflowEditorBlueprintLibrary
        graph = unreal.load_asset(f"{ROOT}/DF_Activation")
        new_graph = graph is None
        if graph is None:
            graph = tools.create_asset("DF_Activation", ROOT, unreal.Dataflow, unreal.DataflowAssetFactory())
        def node(kind, name, properties):
            result = library.add_dataflow_node(graph, kind, name, unreal.Vector2D()) if new_graph else unreal.Name(name)
            if str(result) == "None":
                raise RuntimeError(f"Cannot add {kind}")
            for key, value in properties.items():
                if not library.set_dataflow_node_property(graph, result, key, value):
                    raise RuntimeError(f"Cannot set {name}.{key}")
            return result
        def connect(a, output, b, input):
            if not new_graph:
                return
            if not library.connect_dataflow_nodes(graph, a, output, b, input):
                raise RuntimeError(f"Cannot connect {a}.{output} -> {b}.{input}")
        # The stock skeletal conversion initializes a v10 GeometryCollection and
        # the TransformSource schema needed to deliver animated activation curves.
        seed = node("FSkeletalMeshToCollectionDataflowNode", "Skeleton", {
            "SkeletalMesh": DRIVER_MESH, "bImportTransformOnly": "True"})
        volume = node("FRadialTetrahedronDataflowNodes", "Volume", {
            "InnerRadius": "0.5", "OuterRadius": "2.0", "Height": "12.0",
            "RadialSample": "2", "AngularSample": "8", "VerticalSample": "6", "BulgeRatio": "0.2"})
        material = node("FSetFleshDefaultPropertiesNode", "Material", {
            "VertexStiffness": "100000", "VertexDamping": "0.05", "VertexIncompressibility": "0.6"})
        endpoints = node("FMakeIntArrayFromListDataflowNode", "FixedEnds", {"List": "0-15,80-95"})
        origin = node("FMakeIntArrayDataflowNode", "Origin", {"Start": "0", "Count": "16"})
        insertion = node("FMakeIntArrayDataflowNode", "Insertion", {"Start": "80", "Count": "16"})
        fixed = node("FSetVerticesKinematicDataflowNode", "Attachments", {})
        fibers = node("FComputeFiberFieldNode", "Fibers", {"bShowMuscleColor": "False"})
        activation = node("FComputeMuscleActivationDataNode_v2", "Activation", {})
        params = node("FSetMuscleActivationParameterNode", "Parameters", {"GlobalFiberLengthRatioAtMaxActivation": "0.7"})
        curves = node("FReadSkeletalMeshCurvesDataflowNode", "Curves", {
            "SkeletalMesh": DRIVER_MESH,
            "CurveMuscleNameArray": f'((CurveName="{CURVE}",MuscleName=""))'})
        terminal = node("FFleshAssetTerminalDataflowNode", "FleshAssetTerminal", {})
        chain = [seed, volume, material, fixed, fibers, activation, params, curves, terminal]
        for a, b in zip(chain, chain[1:]):
            connect(a, "Collection", b, "Collection")
        connect(endpoints, "IntArray", fixed, "VertexIndicesIn")
        for a, name in ((origin, "Origin"), (insertion, "Insertion")):
            connect(a, "IntArray", fibers, name + "Indices")
            connect(a, "IntArray", activation, name + "IndicesIn")
        flesh = unreal.load_asset(f"{ROOT}/Flesh_Activation")
        if flesh is None:
            flesh = tools.create_asset("Flesh_Activation", ROOT, unreal.FleshAsset, unreal.FleshAssetFactory())
        flesh.set_dataflow_asset(graph)
        flesh.set_dataflow_terminal("FleshAssetTerminal")
        if not library.set_dataflow_node_property(graph, terminal, "FleshAsset", flesh.get_path_name()):
            raise RuntimeError("Cannot bind Flesh terminal")
        if unreal.DataflowBlueprintLibrary.evaluate_dataflow(graph, flesh):
            raise RuntimeError("Dataflow activation setup failed")
        for asset in (graph, flesh):
            if not unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False):
                raise RuntimeError(f"Cannot save {asset}")
        unreal.EditorLoadingAndSavingUtils.new_blank_map(False)
        actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
        blueprint = specimen_blueprint(tools, driver_mesh, animation)
        actor = actors.spawn_actor_from_class(blueprint.generated_class(), unreal.Vector(0, 0, 100))
        actor.set_actor_label("Flesh activation specimen - not anatomical")
        component = actor.get_editor_property("flesh_component")
        component.set_rest_collection(flesh)
        component.set_editor_property("material", preview_material("M_FleshProbePreview_v1", (.5, .12, .08), two_sided=True))
        body_forces = component.get_editor_property("body_forces")
        body_forces.set_editor_property("apply_gravity", False)
        component.set_editor_property("body_forces", body_forces)
        solver = actors.spawn_actor_from_class(unreal.DeformableSolverActor, unreal.Vector())
        solver_component = solver.get_editor_property("solver_component")
        timing = solver_component.get_editor_property("solver_timing")
        timing.set_editor_property("num_sub_steps", 2)
        timing.set_editor_property("num_solver_iterations", 5)
        timing.set_editor_property("fix_time_step", True)
        timing.set_editor_property("time_step_size", 1 / 60)
        timing.set_editor_property("do_threaded_advance", False)
        solver_component.set_editor_property("solver_timing", timing)
        forces = solver_component.get_editor_property("solver_forces")
        forces.set_editor_property("enable_gravity", False)
        solver_component.set_editor_property("solver_forces", forces)
        collisions = solver_component.get_editor_property("solver_collisions")
        collisions.set_editor_property("use_floor", False)
        solver_component.set_editor_property("solver_collisions", collisions)
        constraints = solver_component.get_editor_property("solver_constraints")
        gs = constraints.get_editor_property("gauss_seidel_constraints")
        gs.set_editor_property("use_gauss_seidel_constraints", True)
        gs.set_editor_property("use_gs_neohookean", True)
        constraints.set_editor_property("gauss_seidel_constraints", gs)
        solver_component.set_editor_property("solver_constraints", constraints)
        muscle = solver_component.get_editor_property("solver_muscle_activation")
        muscle.set_editor_property("override_muscle_activation_with_animated_curves", True)
        solver_component.set_editor_property("solver_muscle_activation", muscle)
        # This persists both sides of the connection. Setting only PrimarySolver
        # renders a volume but leaves it outside the solver's per-frame data loop.
        component.enable_simulation_from_actor(solver)
        # The native solver reads animation curves from components on this owner.
        skel = actor.get_component_by_class(unreal.SkeletalMeshComponent)
        if skel is None:
            raise RuntimeError("The activation driver did not survive blueprint compilation")
        camera = actors.spawn_actor_from_class(unreal.CameraActor, unreal.Vector(35, -50, 108))
        camera.set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(camera.get_actor_location(), unreal.Vector(0, 0, 100)), False)
        camera.set_actor_label("FleshProbeCamera")
        camera.camera_component.set_field_of_view(30)
        camera.set_editor_property("auto_activate_for_player", unreal.AutoReceiveInput.PLAYER0)
        add_camera_navigation(actors, camera)
        for caption, height in (("Flesh activation test", 108.5),
                                ("Fixed ends | 0 -> 0.8 -> 0 | 6 s", 92.5)):
            position = unreal.Vector(0, 0, height)
            label = actors.spawn_actor_from_class(unreal.TextRenderActor, position)
            label.set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(position, camera.get_actor_location()), False)
            text = label.get_component_by_class(unreal.TextRenderComponent)
            text.set_text(caption)
            text.set_world_size(.65)
            text.set_horizontal_alignment(unreal.HorizTextAligment.EHTA_CENTER)
        light = actors.spawn_actor_from_class(unreal.DirectionalLight, unreal.Vector(), unreal.Rotator(-35, -45, 0))
        light.light_component.set_mobility(unreal.ComponentMobility.MOVABLE)
        light.light_component.set_intensity(3)
        light.light_component.set_forward_shading_priority(1)
        fill = actors.spawn_actor_from_class(unreal.DirectionalLight, unreal.Vector(), unreal.Rotator(-20, 130, 0))
        fill.light_component.set_mobility(unreal.ComponentMobility.MOVABLE)
        fill.light_component.set_intensity(1.5)
        world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
        world.get_world_settings().set_editor_property("default_game_mode", viewer_game_mode())
        level = ROOT + "/L_Activation"
        if not unreal.EditorLoadingAndSavingUtils.save_map(world, level):
            raise RuntimeError("Cannot save activation level")
        packages = (graph.get_path_name(), flesh.get_path_name(), blueprint.get_path_name(),
                    animation.get_path_name(), level)
        content = Path(unreal.Paths.project_content_dir())
        asset_files = [str(content / (p.split(".")[0].removeprefix("/Game/") +
                       (".umap" if p == level else ".uasset"))) for p in packages]
        if not all(Path(p).is_file() for p in asset_files):
            raise RuntimeError("Activation assets were not persisted")
        report.update(ok=True, asset=flesh.get_path_name(), graph=graph.get_path_name(), level=level,
                      asset_files=asset_files, animation=animation.get_path_name(), cycle_seconds=6,
                      curve=CURVE, fixed_vertex_indices=list(range(16)) + list(range(80, 96)),
                      scope="Native Flesh activation fixture, not yet the BodyParts3D arm")
    except Exception:
        report["error"] = traceback.format_exc()
        unreal.log_error(report["error"])
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if os.environ.get("MYO_FLESH_REPORT"):
            Path(os.environ["MYO_FLESH_REPORT"]).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
