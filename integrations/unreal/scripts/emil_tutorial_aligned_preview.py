"""Matching native surface, tet-boundary and original-LBS views, with no solve."""

import json
import math
import importlib

import numpy as np
import unreal

import emil_tutorial_aligned
importlib.reload(emil_tutorial_aligned)
from emil_tutorial_aligned import locations, PREVIOUS


def tagged(world, cls, tag):
    return next((a for a in unreal.GameplayStatics.get_all_actors_of_class(world, cls)
                 if tag in map(str, a.tags)), None)


def review_light(world, eye, center):
    lights = unreal.GameplayStatics.get_all_actors_of_class(world, unreal.DirectionalLight)
    if not lights:
        raise RuntimeError("The owned comparison map has no directional light")
    for index, actor in enumerate(lights):
        component = actor.get_component_by_class(unreal.DirectionalLightComponent)
        component.set_mobility(unreal.ComponentMobility.MOVABLE)
        component.set_intensity(0. if index else 3.)
        if index == 0:
            actor.set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(eye, center), False)


def boundary_material(root):
    path = root + "/M_TetBoundaryDiagnostic"
    material = unreal.load_asset(path)
    if material is None:
        material = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
            "M_TetBoundaryDiagnostic", root, unreal.Material, unreal.MaterialFactoryNew())
        material.set_editor_property("two_sided", True)
        color = unreal.MaterialEditingLibrary.create_material_expression(material, unreal.MaterialExpressionConstant3Vector)
        color.set_editor_property("constant", unreal.LinearColor(.65,.48,.22,1.))
        unreal.MaterialEditingLibrary.connect_material_property(color,"",unreal.MaterialProperty.MP_BASE_COLOR)
        roughness = unreal.MaterialEditingLibrary.create_material_expression(material, unreal.MaterialExpressionConstant)
        roughness.set_editor_property("r",.75)
        unreal.MaterialEditingLibrary.connect_material_property(roughness,"",unreal.MaterialProperty.MP_ROUGHNESS)
        unreal.MaterialEditingLibrary.recompile_material(material)
        unreal.EditorAssetLibrary.save_loaded_asset(material, only_if_is_dirty=False)
    return material


def raw_fat(world, manifest, topology, index):
    """Display unchanged native boundary positions; orient normals from rest tets."""
    unreal.load_module("ChaosCachingUSD")
    from pxr import Usd, Tf
    Tf.Type.FindByName("UEUsdGeomTetMesh")
    stage = Usd.Stage.Open(manifest["training_usd"]["usd_path"])
    prim = next(p for p in stage.Traverse() if p.HasAttribute("tetVertexIndices"))
    attr = prim.GetAttribute("points")
    points = np.asarray(attr.Get(attr.GetTimeSamples()[index]), dtype=np.float64)
    rest = np.asarray(attr.Get(Usd.TimeCode.Default()), dtype=np.float64)
    faces = np.asarray(prim.GetAttribute("faceVertexIndices").Get(), dtype=np.intp).reshape(-1,3)
    tet = np.asarray(prim.GetAttribute("tetVertexIndices").Get(), dtype=np.intp)
    first = sum(g["VertexCount"] for g in topology["geometries"][:-1])
    if "Fat" not in topology["geometries"][-1]["name"]:
        raise RuntimeError("The final native Geometry must be Fat")
    faces = faces[(faces >= first).all(axis=1)].copy()
    lookup = {}
    for cell in tet[(tet >= first).all(axis=1)]:
        for opposite in range(4):
            face = tuple(sorted(int(v) for j,v in enumerate(cell) if j != opposite))
            lookup[face] = int(cell[opposite])
    for face in faces:
        opposite = lookup[tuple(sorted(map(int,face)))]
        p = rest[face]
        normal = np.cross(p[1]-p[0], p[2]-p[0])
        if np.dot(normal, rest[opposite]-p[0]) > 0:
            face[1], face[2] = face[2], face[1]
    actor = tagged(world, unreal.Actor, "AlignedRawFat")
    if actor is None:
        actor = unreal.get_editor_subsystem(unreal.EditorActorSubsystem).spawn_actor_from_class(unreal.Actor, unreal.Vector())
        actor.tags = [unreal.Name("AlignedRawFat")]
        component = actor.call_method("AddComponentByClass", (unreal.ProceduralMeshComponent, False, unreal.Transform(), False))
    else:
        component = actor.get_component_by_class(unreal.ProceduralMeshComponent)
    vertices = [unreal.Vector(*p) for p in points[first:]]
    indices = (faces-first).ravel().tolist()
    normals, tangents = unreal.ProceduralMeshLibrary.calculate_tangents_for_mesh(vertices, indices, [])
    component.create_mesh_section_linear_color(0, vertices, indices, normals, [], [], [], [], [], tangents, False, False)
    root = manifest["source_assets"]["driver"].split(".",1)[0].rsplit("/",1)[0]
    component.set_material(0, boundary_material(root))
    component.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
    return component


def preview(request):
    root, directory, _ = locations(request.get("mode", "passive"))
    editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    if editor.get_game_world():
        raise RuntimeError("End the native recording before rendering held comparison views")
    manifest = json.loads((directory / "cache.json").read_text())
    report = json.loads((directory / "dataset/report.json").read_text())
    index = request.get("index", 4)
    state = report["states"][index]
    kind = request.get("surface", "native")
    if kind not in ("native", "boundary", "source"):
        raise ValueError("Choose native, boundary or source surface")
    caches = manifest.get("geometry_caches", {})
    if kind == "native" and not all(role in caches for role in ("Muscles", "Fat")):
        raise RuntimeError("The CPU surface comparison requires its diagnostic native Geometry Cache export")
    subsystem = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    world = editor.get_editor_world()
    if request.get("setup"):
        world = unreal.EditorLoadingAndSavingUtils.load_map(PREVIOUS + "/L_RightInteractiveViewerV1")
        if not unreal.EditorLoadingAndSavingUtils.save_map(world, root + "/L_Comparison"):
            raise RuntimeError("Cannot save independent geometry comparison map")
        world = unreal.EditorLoadingAndSavingUtils.load_map(root + "/L_Comparison")
        for role in ("Muscles", "Fat"):
            if role not in caches:
                continue
            actor = subsystem.spawn_actor_from_class(unreal.GeometryCacheActor, unreal.Vector())
            actor.tags = [unreal.Name("Aligned" + role)]
            component = actor.get_component_by_class(unreal.GeometryCacheComponent)
            if not component.set_geometry_cache(unreal.load_asset(manifest["geometry_caches"][role]["asset"])):
                raise RuntimeError("Cannot load the diagnostic native surface: " + role)
            component.set_editor_property("manual_tick", True)
            component.play()
            component.set_component_tick_enabled(False)
        actor = subsystem.spawn_actor_from_class(unreal.SkeletalMeshActor, unreal.Vector())
        actor.tags = [unreal.Name("AlignedSourceFat")]
        actor.get_component_by_class(unreal.SkeletalMeshComponent).set_skeletal_mesh_asset(
            unreal.load_asset(manifest["source_assets"]["meshes"]["Fat"]))
    for role in ("Muscles", "Fat"):
        actor = tagged(world, unreal.GeometryCacheActor, "Aligned"+role)
        if actor is None:
            continue
        component = actor.get_component_by_class(unreal.GeometryCacheComponent)
        component.tick_at_this_time(index/30., False, False, False)
        component.set_visibility(role == "Muscles" and not request.get("isolate_fat", True)
                                 or role == "Fat" and kind == "native")
    from emil_tutorial_live_visual import _animation
    bones = tagged(world, unreal.SkeletalMeshActor, "InteractiveArm").get_component_by_class(unreal.SkeletalMeshComponent)
    source = tagged(world, unreal.SkeletalMeshActor, "AlignedSourceFat").get_component_by_class(unreal.SkeletalMeshComponent)
    animation = unreal.load_asset(manifest["source_assets"]["animation"])
    for mesh in (bones, source):
        _animation(mesh, animation, index/30.)
        mesh.set_update_animation_in_editor(True)
    source.set_visibility(kind == "source")
    topology = json.loads((directory / "coupled.json").read_text())["native_audit"]
    raw = raw_fat(world, manifest, topology, index)
    raw.set_visibility(kind == "boundary")
    p = {name:unreal.Vector(*point) for name,point in state["joints_cm"].items()}
    up = p["humerus_r"]-p["ulna_r"]; up /= up.length()
    side = p["hand_r"]-p["ulna_r"]
    side -= up*(side.x*up.x+side.y*up.y+side.z*up.z); side /= side.length()
    front = unreal.Vector(up.y*side.z-up.z*side.y, up.z*side.x-up.x*side.z, up.x*side.y-up.y*side.x)
    yaw = math.radians(request.get("yaw", 0.))
    center = p["ulna_r"]+up*8.
    eye = center+(front*math.cos(yaw)+side*math.sin(yaw))*110.+up*8.
    camera = unreal.GameplayStatics.get_all_actors_of_class(world, unreal.CameraActor)[0]
    camera.set_actor_location(eye, False, True)
    camera.set_actor_rotation(unreal.MathLibrary.make_rot_from_xz(center-eye, up), False)
    review_light(world, eye, center)
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).pilot_level_actor(camera)
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_set_game_view(True)
    if request.get("capture"):
        unreal.AutomationLibrary.take_high_res_screenshot(1280,720,request["capture"],camera)
    return {"state":state, "surface":kind, "yaw":request.get("yaw",0.), "solver_running":False,
            "ml_used":False, "native_positions_modified":False, "raw_normals":"Oriented from adjacent rest tetrahedra"}


def live(request):
    """Capture the held GPU deformer before finalizing its native USD recorder."""
    import emil_tutorial_interactive_dataset as p
    from emil_tutorial import actors, layer
    if (p.WORLD is None or p.HANDLE is not None or p.REPORT.get("finished")
            or not p.REPORT.get("quality_review_hold", {}).get("all_states_converged_before_hold")
            or not p.REPORT.get("native_driver_compatible")
            or len(p.REPORT["states"]) != len(p.REPORT["plan"])
            or not all(state.get("converged") for state in p.REPORT["states"])):
        raise RuntimeError("Live review requires all accepted states, a frozen solver and an unregistered dataset callback")
    state = p.REPORT["states"][-1]
    deformer = p.MESHES["Fat"].get_editor_property("mesh_deformer")
    if deformer is None or deformer.get_path_name().split(".", 1)[0] != "/ChaosFlesh/Deformers/DG_FleshDeformer":
        raise RuntimeError("The live Fat component does not use the stock native Flesh deformer")
    layer(actors(p.WORLD), "fat")
    p.MESHES["Muscles"].set_visibility(False)
    unreal.SystemLibrary.execute_console_command(p.WORLD, "p.Chaos.DebugDraw.Deformable.SimulationMesh 0")
    joints = {name:unreal.Vector(*point) for name,point in state["joints_cm"].items()}
    up = joints["humerus_r"]-joints["ulna_r"]; up /= up.length()
    side = joints["hand_r"]-joints["ulna_r"]
    side -= up*(side.x*up.x+side.y*up.y+side.z*up.z); side /= side.length()
    front = unreal.Vector(up.y*side.z-up.z*side.y, up.z*side.x-up.x*side.z, up.x*side.y-up.y*side.x)
    yaw = math.radians(request.get("yaw", 0.))
    center = joints["ulna_r"]+up*8.
    eye = center+(front*math.cos(yaw)+side*math.sin(yaw))*110.+up*8.
    camera = unreal.GameplayStatics.get_all_actors_of_class(p.WORLD, unreal.CameraActor)[0]
    camera.set_actor_location(eye, False, True)
    camera.set_actor_rotation(unreal.MathLibrary.make_rot_from_xz(center-eye, up), False)
    review_light(p.WORLD, eye, center)
    player = unreal.GameplayStatics.get_player_controller(p.WORLD, 0)
    if player:
        pawn = player.get_controlled_pawn()
        if pawn:
            pawn.set_actor_hidden_in_game(True)
        player.set_view_target_with_blend(camera)
    unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).set_level_viewport_camera_info(
        eye, unreal.MathLibrary.make_rot_from_xz(center-eye, up))
    if request.get("capture"):
        task = unreal.AutomationLibrary.take_high_res_screenshot(
            1280, 720, request["capture"], camera=camera, force_game_view=True)
        # Retain the native asynchronous screenshot task until the next request.
        globals()["LIVE_SCREENSHOT"] = task
    return {"state":state, "surface":"live GPU Flesh deformer", "yaw":request.get("yaw", 0.),
            "solver_running":False, "ml_used":False, "native_positions_modified":False,
            "deformer":deformer.get_path_name()}


if "REQUEST" in globals():
    RESULT = live(REQUEST) if REQUEST.get("live") else preview(REQUEST)
