"""Anatomical BodyParts3D input -> native Flesh tetrahedra, fibers and activation."""

import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import unreal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_flesh_activation import driver_assets, specimen_blueprint
from prepare_bones import material as preview_material, add_camera_navigation, viewer_game_mode, create_mesh, frame_camera, transform

PROJECT = Path(__file__).resolve().parents[3]
ROOT = "/Game/Generated/NativeBiceps_v1"
CURVE = "MyoBICshort"


def main(rigged=False):
    report = {"ok": False, "physics_feedback": False, "deformer": "native_chaos_flesh"}
    try:
        input_path = PROJECT / "data/unreal/native_biceps/input.json"
        source = json.loads(input_path.read_text(encoding="utf-8"))
        tools = unreal.AssetToolsHelpers.get_asset_tools()
        mesh_path = ROOT + "/SM_BICshort_" + hashlib.sha256(input_path.read_bytes()).hexdigest()[:10]
        mesh = unreal.load_asset(mesh_path)
        if mesh is None:
            dynamic = unreal.DynamicMesh()
            vertices = source["vertices_cm"]
            buffers = unreal.GeometryScriptSimpleMeshBuffers(
                vertices=[unreal.Vector(*v) for v in vertices],
                triangles=[unreal.IntVector(*f) for f in source["triangles"]],
                uv0=[unreal.Vector2D(v[0] * .1, v[2] * .1) for v in vertices])
            unreal.GeometryScript_MeshEdits.append_buffers_to_mesh(dynamic, buffers)
            mesh, outcome = unreal.GeometryScript_NewAssetUtils.create_new_static_mesh_asset_from_mesh(
                dynamic, mesh_path, unreal.GeometryScriptCreateNewStaticMeshAssetOptions(enable_nanite=False))
            if mesh is None or outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
                raise RuntimeError("Cannot create the anatomical input surface")
        if rigged:
            from native_biceps_rig import create_rig
            motion = json.loads((PROJECT / "data/unreal/native_biceps/motion.json").read_text(encoding="utf-8"))
            driver_mesh, animation = create_rig(tools, ROOT, source, motion)
        else:
            driver_mesh, animation = driver_assets(tools, ROOT, CURVE, ((0., 0.), (1., 1.), (6., 1.)))
        graph = unreal.load_asset(ROOT + "/DF_BICshort")
        fresh = graph is None
        if fresh:
            graph = tools.create_asset("DF_BICshort", ROOT, unreal.Dataflow, unreal.DataflowAssetFactory())
        library = unreal.DataflowEditorBlueprintLibrary
        def node(kind, name, properties=None):
            n = library.add_dataflow_node(graph, kind, name, unreal.Vector2D()) if fresh else unreal.Name(name)
            if str(n) == "None":
                raise RuntimeError(f"Cannot add native node {kind}")
            for key, value in (properties or {}).items():
                if not library.set_dataflow_node_property(graph, n, key, value):
                    raise RuntimeError(f"Cannot set {name}.{key}={value}")
            return n
        def connect(a, output, b, input):
            if fresh and not library.connect_dataflow_nodes(graph, a, output, b, input):
                raise RuntimeError(f"Cannot connect {a}.{output} -> {b}.{input}")
        skeleton = node("FSkeletalMeshToCollectionDataflowNode", "Skeleton", {
            "SkeletalMesh": driver_mesh.get_path_name(), "bImportTransformOnly": "True"})
        surface = node("FStaticMeshToCollectionDataflowNode_v2", "Anatomy", {"StaticMesh": mesh.get_path_name()})
        volume = node("FCreateTetrahedronDataflowNode", "NativeTetrahedra", {
            "Method": "TetWild", "MaxIterations": "8", "IdealEdgeLengthRel": "0.02" if rigged else "0.04",
            "EpsRel": "0.005", "bCoarsen": "True"})
        material = node("FSetFleshDefaultPropertiesNode", "Material", {
            "VertexStiffness": "100000", "VertexDamping": "0.05", "VertexIncompressibility": "0.95"})
        if rigged:
            attachment = node("FKinematicMuscleAttachmentsDataflowNode", "BoneAttachments", {"SkeletalMeshIn": driver_mesh.get_path_name()})
            attachment_nodes = [attachment]
        else:
            origin_fixed = node("FSetVerticesKinematicDataflowNode", "OriginAttachment")
            insertion_fixed = node("FSetVerticesKinematicDataflowNode", "InsertionAttachment")
            attachment_nodes = [origin_fixed, insertion_fixed]
        fibers = node("FComputeFiberFieldNode", "Fibers", {"bShowMuscleColor": "False"})
        activation = node("FComputeMuscleActivationDataNode_v2", "Activation")
        params = node("FSetMuscleActivationParameterNode", "Parameters", {"GlobalFiberLengthRatioAtMaxActivation": "0.7"})
        curves = node("FReadSkeletalMeshCurvesDataflowNode", "Curves", {
            "SkeletalMesh": driver_mesh.get_path_name(), "CurveMuscleNameArray": f'((CurveName="{CURVE}",MuscleName="{mesh.get_name()}_Tet0"))'})
        bindings = node("FGenerateSurfaceBindings", "RenderBindings", {"StaticMeshIn": mesh.get_path_name(), "SurfaceProjectionSearchRadius": "2.0"})
        terminal = node("FFleshAssetTerminalDataflowNode", "FleshAssetTerminal")
        chain = [skeleton, volume, material, *attachment_nodes, fibers, activation, params, curves, bindings, terminal]
        for a, b in zip(chain, chain[1:]):
            connect(a, "Collection", b, "Collection")
        connect(surface, "Collection", volume, "SourceCollection")
        caps = source["caps"]
        for name, lo, hi in (("Origin", caps["origin_min_z"], 100.),
                             ("Insertion", -100., caps["insertion_max_z"])):
            box = f"(Min=(X=-100,Y=-100,Z={lo}),Max=(X=100,Y=100,Z={hi}))"
            selection = node("FCollectionVertexSelectionByBoxDataflowNode", name + "Cap", {"Box": box})
            indices = node("FSelectionToVertexListDataflowNode", name + "Indices")
            connect(volume, "Collection", selection, "Collection")
            connect(selection, "VertexSelection", indices, "VertexSelection")
            if rigged:
                connect(indices, "VertexList", attachment, name + "VertexIndicesIn")
            else:
                connect(indices, "VertexList", origin_fixed if name == "Origin" else insertion_fixed, "VertexIndicesIn")
            connect(indices, "VertexList", fibers, name + "Indices")
            connect(indices, "VertexList", activation, name + "IndicesIn")
        flesh = unreal.load_asset(ROOT + "/Flesh_BICshort")
        if flesh is None:
            flesh = tools.create_asset("Flesh_BICshort", ROOT, unreal.FleshAsset, unreal.FleshAssetFactory())
        flesh.set_dataflow_asset(graph)
        flesh.set_dataflow_terminal("FleshAssetTerminal")
        if not library.set_dataflow_node_property(graph, terminal, "FleshAsset", flesh.get_path_name()):
            raise RuntimeError("Cannot bind native Flesh terminal")
        if unreal.DataflowBlueprintLibrary.evaluate_dataflow(graph, flesh):
            raise RuntimeError("Native anatomical tetrahedral setup failed")
        for asset in (mesh, graph, flesh):
            if not unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False):
                raise RuntimeError(f"Cannot persist {asset}")
        unreal.EditorLoadingAndSavingUtils.new_blank_map(False)
        actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
        blueprint = specimen_blueprint(tools, driver_mesh, animation, ROOT, autoplay=False)
        actor = actors.spawn_actor_from_class(blueprint.generated_class(), unreal.Vector())
        actor.set_actor_label("Native BodyParts3D BICshort")
        component = actor.get_editor_property("flesh_component")
        component.set_rest_collection(flesh)
        component.set_editor_property("material", preview_material("M_NativeBiceps_v1", (.48, .055, .04), two_sided=True))
        forces = component.get_editor_property("body_forces")
        forces.set_editor_property("apply_gravity", False)
        component.set_editor_property("body_forces", forces)
        solver = actors.spawn_actor_from_class(unreal.DeformableSolverActor, unreal.Vector())
        solver_component = solver.get_editor_property("solver_component")
        timing = solver_component.get_editor_property("solver_timing")
        for key, value in (("num_sub_steps", 2), ("num_solver_iterations", 15), ("fix_time_step", True),
                           ("time_step_size", 1/60), ("do_threaded_advance", False)):
            timing.set_editor_property(key, value)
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
        component.enable_simulation_from_actor(solver)
        # The visualization section is built on tick, not by SetRestCollection.
        # Preparation checks asset bounds; the game-mode probe checks actual vertices.
        actor.set_actor_location(unreal.Vector(0, 0, 100), False, True)
        origin, extent, radius = unreal.SystemLibrary.get_component_bounds(component)
        if radius < 1:
            raise RuntimeError("Empty native tetrahedral bounds")
        bone_actors = []
        if rigged:
            directory = PROJECT / "data/unreal/myoarm"
            geometry = json.loads((directory / "geometry.json").read_text(encoding="utf-8"))
            if geometry["geometry_sha256"] != source["geometry_sha256"]:
                raise RuntimeError("Native muscle and rendered bones use different MyoArm geometry")
            bone_material = preview_material("M_BonePreview_v1", (.78, .70, .52), two_sided=True)
            for pose in motion["render_bones_in_canonical"][0]:
                entry = next(e for e in geometry["meshes"] if e["id"] == pose["mesh_id"])
                bone = actors.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector())
                bone.set_actor_label("NativeBone_" + pose["name"])
                bone.set_editor_property("tags", [unreal.Name("NativeBone_" + pose["name"])])
                bone.static_mesh_component.set_mobility(unreal.ComponentMobility.MOVABLE)
                bone.static_mesh_component.set_static_mesh(create_mesh(directory, entry))
                bone.static_mesh_component.set_material(0, bone_material)
                bone.static_mesh_component.set_simulate_physics(False)
                bone.static_mesh_component.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
                shifted = {**pose, "position_cm": [pose["position_cm"][0], pose["position_cm"][1], pose["position_cm"][2] + 100]}
                bone.set_actor_transform(transform(shifted), False, True)
                bone_actors.append(bone)
        camera = actors.spawn_actor_from_class(unreal.CameraActor, unreal.Vector(65, -90, 103))
        camera.set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(camera.get_actor_location(), unreal.Vector(0, 0, 101)), False)
        camera.camera_component.set_field_of_view(40)
        camera.set_editor_property("auto_activate_for_player", unreal.AutoReceiveInput.PLAYER0)
        camera_bounds = None
        if rigged:
            # Flesh's procedural bounds are initialized on tick. Use the persisted
            # bone bounds here; the anatomical muscle lies within this arm frame.
            camera_bounds = frame_camera(bone_actors, camera, direction=(-1.5, -1.0, .2))
        add_camera_navigation(actors, camera)
        for rotation, intensity, priority in ((unreal.Rotator(-35, -45, 0), 4., 1),
                                               (unreal.Rotator(-20, 130, 0), 2., 0)):
            light = actors.spawn_actor_from_class(unreal.DirectionalLight, unreal.Vector(), rotation)
            light.light_component.set_mobility(unreal.ComponentMobility.MOVABLE)
            light.light_component.set_intensity(intensity)
            light.light_component.set_forward_shading_priority(priority)
        world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
        world.get_world_settings().set_editor_property("default_game_mode", viewer_game_mode())
        level = ROOT + "/L_NativeBiceps"
        if not unreal.EditorLoadingAndSavingUtils.save_map(world, level):
            raise RuntimeError("Cannot persist native anatomical level")
        report.update(ok=True, level=level, flesh=flesh.get_path_name(), graph=graph.get_path_name(),
            curve=CURVE, source_sha256=source["source_sha256"], caps=caps, rigged=rigged,
            bounds_extent_cm=[extent.x, extent.y, extent.z], rendered_bones=len(bone_actors),
            camera_bounds=camera_bounds,
            scope="Native anatomical Flesh volume; bone attachments" if rigged else "Native anatomical Flesh volume, fixed caps")
        target = PROJECT / ("data/unreal/native_biceps/rig-preparation.json" if rigged else "data/unreal/native_biceps/preparation.json")
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    except Exception:
        report["error"] = traceback.format_exc()
        unreal.log_error(report["error"])
        raise
    finally:
        Path(os.environ["MYO_FLESH_REPORT"]).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
