"""Prepare the fixed right-arm rig and separate native low-resolution Flesh inputs.

Source render surfaces, bone weights and reference proportions are read-only.
Only simulation proxies are reduced. No constitutive response is synthesized.
"""
import hashlib
import json
import math
from pathlib import Path

import unreal

from prepare_emil import PROJECT, SOURCE, copy_dynamic
from emil_flesh import Graph
from emil_tutorial import ROOT as BASE, sources as render_sources, NONVOLUMETRIC_FRAGMENTS
from emil_source_arm import PARTS
from emil_bench import reference
from emil_bench_rig import build_tracks

ROOT = BASE + "/InteractiveV1"
DATA = PROJECT / "data/epic/emil/tutorial-right/interactive"
LEVEL = ROOT + "/L_RightInteractiveDataset"
ANGLE_ANIMATION = ROOT + "/A_RightElbowAngle"
CURVES = ("BicepsActivation", "BrachialisActivation", "TricepsActivation")
ACTIVE = {"Biceps": 95, "Brachialis": 96, "TricepsLateral": 98,
          "TricepsLong": 99, "TricepsMedial": 100}


def write(name, value):
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / name
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")
    return value


def file_record(asset):
    path = (PROJECT / "integrations/unreal/MyoD1/Content" /
            asset.get_path_name().split(".")[0][len("/Game/"):]).with_suffix(".uasset")
    return {"path": str(path), "sha256": hashlib.file_digest(path.open("rb"), "sha256").hexdigest(),
            "size_bytes": path.stat().st_size}


def editor_only():
    if unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world() is not None:
        raise RuntimeError("End PIE before preparing the interactive rig")


def metadata(mesh):
    from emil_tutorial_curves import _metadata_class, _metadata_names
    existing = _metadata_names(mesh)
    if existing == sorted(CURVES) or set(existing) == set(CURVES):
        return
    if existing:
        raise RuntimeError("Use a new derived asset instead of replacing existing curve metadata")
    host = unreal.new_object(unreal.Skeleton)
    for name in CURVES:
        if not host.add_curve_meta_data(unreal.Name(name), False):
            raise RuntimeError("Cannot create native curve metadata: " + name)
    cls = _metadata_class()
    source = next(x for x in host.get_editor_property("asset_user_data") if x.get_class() == cls)
    value = unreal.SystemLibrary.duplicate_object(source, mesh, unreal.Name("InteractiveMuscleCurves"))
    others = [x for x in mesh.get_editor_property("asset_user_data") if x.get_class() != cls]
    mesh.set_editor_property("asset_user_data", others + [value])
    if set(_metadata_names(mesh)) != set(CURVES):
        raise RuntimeError("The derived carrier did not preserve its curve metadata")


def rig():
    editor_only()
    original = unreal.load_asset(render_sources()["Bones"])
    protected = {"bones": file_record(original), "skeleton": file_record(original.skeleton)}
    mesh = unreal.load_asset(ROOT + "/SK_RightDriver")
    if mesh is None:
        mesh = unreal.EditorAssetLibrary.duplicate_asset(original.get_path_name(), ROOT + "/SK_RightDriver")
        metadata(mesh)
        unreal.EditorAssetLibrary.save_loaded_asset(mesh, only_if_is_dirty=False)
    bones = reference(mesh)
    tracks, mapping = build_tracks(bones, [math.radians(i) for i in range(181)])
    animation = unreal.load_asset(ANGLE_ANIMATION)
    if animation is None:
        factory = unreal.AnimSequenceFactory()
        factory.set_editor_property("target_skeleton", mesh.skeleton)
        animation = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
            "A_RightElbowAngle", ROOT, unreal.AnimSequence, factory)
        controller = animation.get_editor_property("controller")
        controller.open_bracket("Right arm: fixed shoulder and elbow axis", False)
        controller.set_frame_rate(unreal.FrameRate(30, 1), False)
        controller.set_number_of_frames(unreal.FrameNumber(180), False)
        for name, track in tracks.items():
            controller.add_bone_curve(name, False)
            if not controller.set_bone_track_keys(name,
                    [unreal.Vector(*track["position_cm"])] * 181,
                    [unreal.Quat(*q) for q in track["rotations_xyzw"]],
                    [unreal.Vector(*track["scale"])] * 181, False):
                raise RuntimeError("Cannot create fixed hinge track: " + name)
        controller.close_bracket(False)
        from emil_tutorial_standalone import _lossless_bone_settings, _finish_compression
        animation.set_editor_property("bone_compression_settings", _lossless_bone_settings())
        _finish_compression(animation)
        unreal.EditorAssetLibrary.save_loaded_asset(animation, only_if_is_dirty=False)
    if protected != {"bones": file_record(original), "skeleton": file_record(original.skeleton)}:
        raise RuntimeError("The interactive rig changed a source asset")
    return write("rig.json", {"driver": mesh.get_path_name(), "animation": animation.get_path_name(),
        "bone_count": len(bones), "reference": bones, "mapping": mapping,
        "angle_time": "seconds = physical elbow angle in degrees / 30",
        "angle_domain_degrees": [0, 180], "curves": list(CURVES),
        "protected": protected, "physics_feedback": False})


def _static(mesh, name):
    path = ROOT + "/Sim/SM_" + name
    asset = unreal.load_asset(path)
    if asset is None:
        asset, result = unreal.GeometryScript_NewAssetUtils.create_new_static_mesh_asset_from_mesh(
            mesh, path, unreal.GeometryScriptCreateNewStaticMeshAssetOptions(enable_nanite=False))
        if asset is None or result != unreal.GeometryScriptOutcomePins.SUCCESS:
            raise RuntimeError("Cannot create native simulation input: " + name)
        unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False)
    return asset


def proxies():
    editor_only()
    rig_info = rig()
    manifest = DATA / "proxies.json"
    if manifest.is_file():
        result = json.loads(manifest.read_text(encoding="utf-8"))
        if all(unreal.EditorAssetLibrary.does_asset_exist(p["asset"]) for p in result["parts"]):
            return result
    original = unreal.load_asset(SOURCE + "/Meshes/SKM_Emil_upperBodyMuscles")
    before = file_record(original)
    raw = copy_dynamic(original)
    _, parts = raw.split_mesh_by_components(unreal.DynamicMeshPool())
    selected = [i for i in PARTS["right"]["muscles"] if i not in NONVOLUMETRIC_FRAGMENTS]
    passive = unreal.DynamicMesh()
    entries = []
    reverse = {value: key for key, value in ACTIVE.items()}
    for index in selected:
        part = parts[index]
        before_count = part.get_triangle_count()
        original_closed = part.get_is_closed_mesh()
        if not original_closed:
            part.weld_mesh_edges(unreal.GeometryScriptWeldEdgesOptions(tolerance=.0001))
        if not part.get_is_closed_mesh():
            part.fill_all_mesh_holes(unreal.GeometryScriptFillHolesOptions())
        target = 240 if index in ACTIVE.values() else 100
        part.apply_simplify_to_triangle_count(target,
            unreal.GeometryScriptSimplifyMeshOptions(allow_seam_collapse=True))
        part.compact_mesh()
        if not part.get_is_closed_mesh() or part.get_triangle_count() < 4:
            raise RuntimeError("The native reduced muscle is not a closed volume: " +
                str((index, before_count, part.get_triangle_count(), part.get_is_closed_mesh())))
        item = {"source_component": index, "source_triangles": before_count,
                "source_topology_closed": original_closed,
                "simulation_triangles": part.get_triangle_count(), "simulation_vertices": part.get_vertex_count()}
        if index in reverse:
            role = reverse[index]
            asset = _static(part, "Sim" + role)
            _, values, _ = part.get_all_vertex_positions(False)
            points = [p.to_tuple() for p in values.convert_vector_list_to_array()]
            shoulder = next(b["global_position_cm"] for b in rig_info["reference"] if b["name"] == "humerus_r")
            elbow = rig_info["mapping"]["hinge_position_cm"]
            axis = [b-a for a, b in zip(shoulder, elbow)]
            length = math.sqrt(sum(x*x for x in axis))
            axis = [x/length for x in axis]
            projections = [sum(x*y for x, y in zip(p, axis)) for p in points]
            lo, hi = min(projections), max(projections)
            caps = {}
            for name, origin in (("Origin", True), ("Insertion", False)):
                cloud = [p for p, v in zip(points, projections)
                         if (v <= lo + .12*(hi-lo) if origin else v >= hi - .12*(hi-lo))]
                caps[name] = {"min": [min(p[k] for p in cloud)-.15 for k in range(3)],
                              "max": [max(p[k] for p in cloud)+.15 for k in range(3)], "vertices": len(cloud)}
            item.update(role=role, asset=asset.get_path_name(), caps=caps,
                curve="BicepsActivation" if role == "Biceps" else (
                    "BrachialisActivation" if role == "Brachialis" else "TricepsActivation"))
        else:
            passive.append_mesh(part, unreal.Transform())
            item.update(role="passive", asset=None)
        entries.append(item)
    passive.compact_mesh()
    passive_asset = _static(passive, "SimPassiveMuscles")
    for entry in entries:
        if entry["role"] == "passive": entry["asset"] = passive_asset.get_path_name()
    fat = copy_dynamic(unreal.load_asset(BASE + "/SK_RightFatV1"))
    fat.apply_simplify_to_triangle_count(600, unreal.GeometryScriptSimplifyMeshOptions(allow_seam_collapse=True))
    fat.compact_mesh()
    if not fat.get_is_closed_mesh():
        raise RuntimeError("The reduced fat input is not closed")
    fat_asset = _static(fat, "SimFat")
    if before != file_record(original):
        raise RuntimeError("Native proxy preparation changed source geometry")
    return write("proxies.json", {"root": ROOT, "driver": rig_info["driver"], "parts": entries,
        "fat": {"asset": fat_asset.get_path_name(), "triangles": fat.get_triangle_count(),
                "vertices": fat.get_vertex_count()}, "source": before,
        "render_geometry_modified": False, "scope": "Native simplified simulation inputs only"})


def volume(entry, driver):
    role = entry["role"]
    name = "Volume" + role
    asset = unreal.load_asset(ROOT + "/Flesh_" + name)
    if asset: return asset
    g = Graph(ROOT, name)
    skeleton = g.node("FSkeletalMeshToCollectionDataflowNode", "Skeleton", SkeletalMesh=driver, bImportTransformOnly="True")
    source = g.node("FStaticMeshToCollectionDataflowNode_v2", "ProxySurface", StaticMesh=entry["asset"])
    tet = g.node("FCreateTetrahedronDataflowNode", "Tetrahedra", Method="TetWild", MaxIterations=5,
                 IdealEdgeLengthRel=.1, EpsRel=.003, bCoarsen="True")
    g.wire(skeleton, tet)
    g.wire(source, tet, input="SourceCollection")
    material = g.node("FSetFleshDefaultPropertiesNode", "Material", Density=100 if role == "Fat" else 1000,
                      VertexStiffness=10000 if role == "Fat" else 100000)
    g.wire(tet, material)
    last = material
    if role != "Fat":
        bone = g.node("FSetFleshBonePositionTargetBindingDataflowNode_v2", "BoneAttachments",
                      SkeletalMeshIn=driver, SearchRadius=.8, SkeletalBindingMode="Dataflow_SkeletalBinding_Kinematic")
        g.wire(last, bone)
        last = bone
    if "caps" in entry:
        selections = {}
        for cap, bounds in entry["caps"].items():
            lo, hi = bounds["min"], bounds["max"]
            select = g.node("FCollectionVertexSelectionByBoxDataflowNode", cap,
                Box=f"(Min=(X={lo[0]},Y={lo[1]},Z={lo[2]}),Max=(X={hi[0]},Y={hi[1]},Z={hi[2]}))")
            g.wire(last, select)
            indices = g.node("FSelectionToVertexListDataflowNode", cap + "Indices")
            g.wire(select, indices, "VertexSelection", "VertexSelection")
            selections[cap] = indices
        fibers = g.node("FComputeFiberFieldNode", "Fibers", MaxIterations=500)
        active = g.node("FComputeMuscleActivationDataNode_v2", "Activation")
        g.wire(last, fibers)
        g.wire(fibers, active)
        for cap, selection in selections.items():
            g.wire(selection, fibers, "VertexList", cap + "Indices")
            g.wire(selection, active, "VertexList", cap + "IndicesIn")
        parameters = g.node("FSetMuscleActivationParameterNode", "Parameters", GlobalFiberLengthRatioAtMaxActivation=.5)
        g.wire(active, parameters)
        read = g.node("FReadSkeletalMeshCurvesDataflowNode", "PhysicalActivation", SkeletalMesh=driver,
            CurveMuscleNameArray=f'((CurveName="{entry["curve"]}",MuscleName="{unreal.load_asset(entry["asset"]).get_name()}_Tet0"))')
        g.wire(parameters, read)
        last = read
    return g.save(name, last)


def volumes():
    info = proxies()
    unique = {item["role"]: item for item in info["parts"]}
    unique["Fat"] = {"role": "Fat", "asset": info["fat"]["asset"]}
    result = {role: volume(entry, info["driver"]).get_path_name() for role, entry in unique.items()}
    return write("volumes.json", result)


def coupled(imported=False):
    editor_only()
    paths = volumes()
    name = "CoupledImportedV1" if imported else "CoupledCoarseV1"
    existing = unreal.load_asset(ROOT + "/Flesh_" + name)
    if existing is not None:
        return {"flesh": existing.get_path_name(), "reused": True}
    g = Graph(ROOT, name)
    last = g.node("FGetFleshAssetDataflowNode", "Passive", FleshAsset=paths["passive"])
    output = "Output"
    for role in ACTIVE:
        source = g.node("FGetFleshAssetDataflowNode", role, FleshAsset=paths[role])
        append = g.node("FAppendTetrahedralCollectionDataflowNode_v2", "Append" + role, bMergeTransform="True")
        g.wire(last, append, output)
        g.wire(source, append, "Output", "CollectionToAppend")
        last, output = append, "Collection"
    springs = g.node("FSetVertexTrianglePositionTargetBindingDataflowNode", "InterMuscleSprings",
                     PositionTargetStiffness=10, SearchRadius=1)
    g.wire(last, springs, output)
    fat = g.node("FGetFleshAssetDataflowNode", "Fat", FleshAsset=paths["Fat"])
    append = g.node("FAppendTetrahedralCollectionDataflowNode_v2", "AppendFat", bMergeTransform="True")
    g.wire(springs, append)
    g.wire(fat, append, "Output", "CollectionToAppend")
    selection = g.node("FConvertSelectionTypesDataflowNode", "FatVertices")
    g.wire(append, selection)
    g.wire(append, selection, "CollectionToAppendGeometrySelection", "In")
    coupling = g.node("FSetVertexTrianglePositionTargetBindingDataflowNode", "FatMuscleSprings",
                      PositionTargetStiffness=10, SearchRadius=1)
    g.wire(append, coupling)
    g.wire(selection, coupling, "Out", "VertexSelection")
    last = coupling
    surfaces = (("Muscles", BASE + "/SK_RightMusclesClosed"),
                ("Fat", BASE + "/SK_RightFatV1"),
                ("Skin", BASE + "/SK_RightSkinImportedV2"))
    if imported:
        from emil_tutorial_interactive_ml import mesh_path
        surfaces = tuple((role, mesh_path(role)) for role, _ in surfaces)
        if any(unreal.load_asset(path) is None for _, path in surfaces):
            raise RuntimeError("Import all three verified training surfaces before binding")
    for role, mesh in surfaces:
        node = g.node("FGenerateSurfaceBindings", role + "Bindings", SkeletalMeshIn=mesh,
                      SurfaceProjectionSearchRadius=3)
        g.wire(last, node)
        if role != "Muscles":
            g.wire(append, node, "CollectionToAppendGeometryGroupGuids", "GeometryGroupGuidsIn")
        last = node
    asset = g.save(name, last)
    asset.set_editor_property("skeletal_mesh", unreal.load_asset(ROOT + "/SK_RightDriver"))
    asset.set_editor_property("target_deformation_skeleton", None)
    unreal.EditorAssetLibrary.save_loaded_asset(asset, only_if_is_dirty=False)
    from emil_tutorial_diagnostics import audit
    topology = audit(asset.get_path_name(), ROOT, name, details=True)
    return write("coupled-imported.json" if imported else "coupled.json", {"flesh": asset.get_path_name(), "volumes": paths,
        "native_audit": topology, "render_geometry_modified": False,
        "geometry_scope": "Reduced native simulation proxies, unchanged source render surfaces"})


def scene(imported=False):
    editor_only()
    info = coupled(imported)
    from emil_tutorial import actors, meshes, LEVEL as ORIGINAL_LEVEL
    if not unreal.EditorAssetLibrary.does_asset_exist(LEVEL):
        world = unreal.EditorLoadingAndSavingUtils.load_map(ORIGINAL_LEVEL)
        if not unreal.EditorLoadingAndSavingUtils.save_map(world, LEVEL):
            raise RuntimeError("Cannot create private interactive dataset map")
    world = unreal.EditorLoadingAndSavingUtils.load_map(LEVEL)
    arm = actors(world)
    values = meshes(arm)
    values["Bones"].set_skeletal_mesh_asset(unreal.load_asset(ROOT + "/SK_RightDriver"))
    values["Skin"].set_skeletal_mesh_asset(unreal.load_asset(BASE + "/SK_RightSkinImportedV2"))
    if imported:
        from emil_tutorial_interactive_ml import mesh_path
        for role in ("Muscles", "Fat", "Skin"):
            values[role].set_skeletal_mesh_asset(unreal.load_asset(mesh_path(role)))
    body = arm.get_editor_property("flesh_component")
    body.set_rest_collection(unreal.load_asset(info["flesh"]))
    for mesh in values.values():
        mesh.override_animation_data(unreal.load_asset(ANGLE_ANIMATION), False, False, 75/30, 1.)
        mesh.set_position(75/30, False)
    for actor in unreal.GameplayStatics.get_all_actors_of_class(world, unreal.ChaosCacheManager):
        unreal.get_editor_subsystem(unreal.EditorActorSubsystem).destroy_actor(actor)
    from emil_tutorial import solver, frame
    component = solver(unreal.GameplayStatics.get_all_actors_of_class(world, unreal.DeformableSolverActor)[0], "curves")
    timing = component.get_editor_property("solver_timing")
    timing.set_editor_property("NumSubSteps", 5)
    timing.set_editor_property("NumSolverIterations", 100)
    component.set_editor_property("solver_timing", timing)
    frame(world, arm)
    if not unreal.EditorLoadingAndSavingUtils.save_map(world, LEVEL):
        raise RuntimeError("Cannot save private interactive dataset map")
    return write("scene.json", {"level": LEVEL, "flesh": info["flesh"],
        "animation": ANGLE_ANIMATION, "driver": values["Bones"].get_skinned_asset().get_path_name()})


if "REQUEST" in globals():
    action = REQUEST.get("action", "rig")
    RESULT = {"rig": rig, "proxies": proxies, "volumes": volumes,
              "coupled": coupled, "scene": scene,
              "scene_imported": lambda: scene(True)}[action]()
