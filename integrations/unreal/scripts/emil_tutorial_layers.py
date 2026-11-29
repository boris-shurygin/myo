"""Right-only fat/skin and the coupled native setup from the Emil tutorial.

The only geometric adaptation is the recorded shoulder crop. Render surfaces
retain source detail; only the separate static fat simulation input is reduced.
"""

from collections import defaultdict
import hashlib
import json
import math

import unreal

from emil_flesh import Graph
from prepare_emil import PROJECT, SOURCE, copy_dynamic
from emil_tutorial import ROOT, DATA, sources as muscle_sources


REVISION = "V1"
PROPOSAL = DATA / "right-layer-crop-proposal-v2.json"
AUDIT = DATA / "source-fat-skin.json"
MANIFEST = DATA / "layers-provenance.json"
# Measured in the unmodified official source coordinate system (centimetres).
# Keep the negative side of every plane.  These constants make preparation
# reproducible with the downloaded tutorial assets alone.
CROP_PLANES = (
    {"origin_cm": [-7.228527927398682, 0., 0.], "normal": [1., 0., 0.]},
    {"origin_cm": [-8.515778541564941, 0., 130.], "normal": [1., 0., -.6]},
    {"origin_cm": [-6.725128936767578, 0., 140.], "normal": [1., 0., .4]},
)


def _editor_only():
    if unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world() is not None:
        raise RuntimeError("End Play before preparing tutorial fat and skin assets")


def _digest(asset_path):
    package = asset_path.split(".", 1)[0]
    path = PROJECT / "integrations/unreal/MyoD1/Content" / (package[6:] + ".uasset")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _planes():
    return [{key:list(value) for key,value in plane.items()} for plane in CROP_PLANES]


def _stage(stage):
    """Reuse completed stages; preserve unfinished attempts and use a new name.

    Graph.save writes its node-name record only after evaluation and both saves
    succeeded.  A partially created in-memory graph must never be treated as a
    graph that can be reopened through Graph's non-editing path.
    """
    record_path = PROJECT / "data/epic/emil/graph-names.json"
    names = json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else {}
    attempt = 1
    while True:
        name = stage + REVISION + ("" if attempt == 1 else "_Attempt" + str(attempt))
        graph_path, flesh_path = ROOT + "/DF_" + name, ROOT + "/Flesh_" + name
        graph, flesh = unreal.load_asset(graph_path), unreal.load_asset(flesh_path)
        if graph is not None and flesh is not None and "FleshAssetTerminal" in names.get(graph_path, {}):
            return name, flesh
        if graph is None and flesh is None:
            return name, None
        unreal.log_warning("Preserving unfinished tutorial stage; using a new attempt: " + name)
        attempt += 1


def _distance(point, plane):
    return sum((point[k]-plane["origin_cm"][k])*plane["normal"][k] for k in range(3))


def _cut(mesh, planes):
    for plane in planes:
        frame = unreal.Transform(location=unreal.Vector(*plane["origin_cm"]),
                                 rotation=unreal.MathLibrary.make_rot_from_z(unreal.Vector(*plane["normal"])))
        mesh.apply_mesh_plane_cut(frame, unreal.GeometryScriptMeshPlaneCutOptions(fill_holes=True, fill_spans=True))


def _points(mesh):
    _, vectors, gaps = mesh.get_all_vertex_positions(False)
    if gaps:
        raise RuntimeError("Compact the cropped layer before reading indexed positions")
    return [tuple(v.to_tuple()) for v in vectors.convert_vector_list_to_array()]


def _bones(mesh):
    _, info = unreal.GeometryScript_BoneWeights.get_all_bones_info(mesh)
    return [str(b.name) for b in info]


def _topology(mesh, require_closed=False):
    closed = mesh.get_is_closed_mesh()
    _, parts = mesh.split_mesh_by_components(unreal.DynamicMeshPool())
    result = {"vertices":mesh.get_vertex_count(), "triangles":mesh.get_triangle_count(),
              "closed":closed, "connected_components":len(parts)}
    if not result["vertices"] or not result["triangles"]:
        raise RuntimeError("The right-layer crop is empty")
    if require_closed and (not closed or len(parts) != 1):
        raise RuntimeError("Fat simulation input must be one closed component: " + str(result))
    return result


def _crop_report(mesh, planes):
    points = _points(mesh)
    maximum = [max(_distance(point, plane) for point in points) for plane in planes]
    if any(distance > .001 for distance in maximum):
        raise RuntimeError("Native crop retained geometry outside its right-shoulder planes: " + str(maximum))
    return {"bounds_cm":{"min":[min(p[k] for p in points) for k in range(3)],
                         "max":[max(p[k] for p in points) for k in range(3)]},
            "maximum_plane_signed_distances_cm":maximum}


def _skin_uv_samples(mesh, planes):
    points = _points(mesh)
    _, triangles, gaps = mesh.get_all_triangle_indices(False)
    if gaps:
        raise RuntimeError("Unexpected triangle gaps in original skin")
    samples = []
    for index, tri in enumerate(triangles.convert_triangle_list_to_array()):
        ids = tri.to_tuple()
        if not all(_distance(points[i], plane) < -.01 for i in ids for plane in planes):
            continue
        uv = mesh.get_triangle_u_vs(0, index)
        if uv[3]:
            samples.append((index, [points[i] for i in ids], [v.to_tuple() for v in uv[:3]]))
        if len(samples) == 64:
            break
    if not samples:
        raise RuntimeError("No original skin UV samples available for preservation check")
    return samples


def _check_skin_uvs(mesh, samples):
    for triangle, original_points, original_uvs in samples:
        ids, valid = mesh.get_triangle_indices(triangle)
        if not valid:
            raise RuntimeError("An interior skin triangle was removed by the shoulder crop")
        for vertex, expected in zip(ids.to_tuple(), original_points):
            position, valid = mesh.get_vertex_position(vertex)
            if not valid or math.dist(position.to_tuple(), expected) > 1e-4:
                raise RuntimeError("The shoulder crop moved an interior source skin vertex")
        current = mesh.get_triangle_u_vs(0, triangle)
        if not current[3] or any(math.dist(v.to_tuple(), expected) > 1e-6 for v,expected in zip(current[:3],original_uvs)):
            raise RuntimeError("The shoulder crop changed an interior source skin UV")


def _weights(mesh, index):
    _, weights, valid = mesh.get_vertex_bone_weights(index)
    return {w.bone_index:float(w.weight) for w in weights} if valid else {}


def _source_weight_buckets(source):
    buckets = defaultdict(list)
    for i, point in enumerate(_points(source)):
        buckets[tuple(round(c*1000) for c in point)].append((point, _weights(source,i)))
    return buckets


def _check_skin_weights(source, target, buckets):
    if _bones(source) != _bones(target) or len(_bones(target)) != 87:
        raise RuntimeError("The cropped skin must preserve all 87 source bones")
    missing = [i for i in range(target.get_vertex_count()) if not _weights(target,i)]
    if missing:
        _, selection = target.convert_index_array_to_mesh_selection(missing,unreal.GeometryScriptMeshSelectionType.VERTICES)
        unreal.GeometryScript_BoneWeights.transfer_bone_weights_from_mesh(source,target,selection=selection)
    retained = 0
    for i,point in enumerate(_points(target)):
        weights = _weights(target,i)
        if not weights or abs(sum(weights.values())-1.) > .001:
            raise RuntimeError("Missing or unnormalized cropped skin bone weights")
        matches = [(p,w) for p,w in buckets.get(tuple(round(c*1000) for c in point),()) if math.dist(point,p)<1e-4]
        if matches:
            if not any(max(abs(weights.get(k,0.)-original.get(k,0.)) for k in set(weights)|set(original)) < 1e-5
                       for _,original in matches):
                raise RuntimeError("The shoulder crop changed retained source skin weights")
            retained += 1
    return {"verified_retained_source_vertices":retained, "cap_vertices_with_missing_weights_filled":len(missing),
            "full_source_bone_count":87}


def _skeletal(mesh, path, source_skin, materials):
    result = unreal.load_asset(path)
    if result is None:
        result,outcome = unreal.GeometryScript_NewAssetUtils.create_new_skeletal_mesh_asset_from_mesh(
            mesh,source_skin.skeleton,path,unreal.GeometryScriptCreateNewSkeletalMeshAssetOptions(
                enable_recompute_normals=False,enable_recompute_tangents=False,
                materials=materials,use_mesh_bone_proportions=True))
        if result is None or outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
            raise RuntimeError("Cannot create right layer " + path)
        if not unreal.EditorAssetLibrary.save_loaded_asset(result,only_if_is_dirty=False):
            raise RuntimeError("Cannot save right layer " + path)
    return result


def _fat_material():
    path = ROOT + "/M_TutorialFat"
    material = unreal.load_asset(path)
    if material is None:
        material = unreal.AssetToolsHelpers.get_asset_tools().create_asset("M_TutorialFat",ROOT,unreal.Material,unreal.MaterialFactoryNew())
        node = unreal.MaterialEditingLibrary.create_material_expression(material,unreal.MaterialExpressionConstant3Vector,-300,0)
        node.set_editor_property("constant",unreal.LinearColor(.84,.62,.25,1.))
        unreal.MaterialEditingLibrary.connect_material_property(node,"",unreal.MaterialProperty.MP_BASE_COLOR)
        unreal.MaterialEditingLibrary.recompile_material(material)
        unreal.EditorAssetLibrary.save_loaded_asset(material)
    changed = False
    for property_name,usage in (("used_with_skeletal_mesh",unreal.MaterialUsage.MATUSAGE_SKELETAL_MESH),
                                ("used_with_mesh_deformer",unreal.MaterialUsage.MATUSAGE_MESH_DEFORMER)):
        if not material.get_editor_property(property_name):
            unreal.MaterialEditingLibrary.set_material_usage(material,usage)
            changed = True
    if changed:
        unreal.MaterialEditingLibrary.recompile_material(material)
        unreal.EditorAssetLibrary.save_loaded_asset(material)
    return material


def _fat_render_material(path):
    asset = unreal.load_asset(path)
    if asset is not None:
        materials = list(asset.get_editor_property("materials"))
        material = _fat_material()
        changed = False
        for slot in materials:
            if slot.material_interface!=material:
                slot.material_interface = material
                changed = True
        if changed:
            asset.set_editor_property("materials",materials)
            unreal.EditorAssetLibrary.save_loaded_asset(asset)


def sources():
    """Prepare cropped high-detail render layers and a separate closed FatSim."""
    _editor_only()
    paths = {"Fat":ROOT+"/SK_RightFat"+REVISION, "Skin":ROOT+"/SK_RightSkin"+REVISION,
             "FatSim":ROOT+"/SM_RightFatSim"+REVISION}
    planes = _planes()
    source_paths = {"Fat":SOURCE+"/Meshes/SM_EmilFat", "Skin":SOURCE+"/Meshes/SKM_skin_coarse"}
    hashes = {key:_digest(path) for key,path in source_paths.items()}
    if all(unreal.EditorAssetLibrary.does_asset_exist(p) for p in paths.values()) and MANIFEST.exists():
        previous = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if previous["source_sha256"] != hashes or previous["crop_planes"] != planes:
            raise RuntimeError("Source layers/crop changed; rebuild with an explicit new layer revision")
        _fat_render_material(paths["Fat"])
        return paths
    if AUDIT.exists():
        audit = json.loads(AUDIT.read_text(encoding="utf-8"))
        if any(audit["assets"][key]["source_sha256_after"] != hashes[key] for key in hashes):
            raise RuntimeError("Original layer assets no longer match the read-only source audit")

    original_skin_asset = unreal.load_asset(source_paths["Skin"])
    original_skin = copy_dynamic(original_skin_asset)
    skin = unreal.DynamicMesh()
    original_skin.copy_mesh_to_mesh(skin)
    uv_samples = _skin_uv_samples(original_skin,planes)
    buckets = _source_weight_buckets(original_skin)
    _cut(skin,planes)
    _check_skin_uvs(skin,uv_samples)
    skin.compact_mesh()
    skin_report = _check_skin_weights(original_skin,skin,buckets)
    skin_report.update(_topology(skin), verified_unchanged_uv_triangles=len(uv_samples))
    skin_report.update(_crop_report(skin,planes))
    original_materials = {str(m.material_slot_name):m.material_interface for m in original_skin_asset.materials}
    _skeletal(skin,paths["Skin"],original_skin_asset,original_materials)

    fat = copy_dynamic(unreal.load_asset(source_paths["Fat"]))
    _cut(fat,planes)
    fat.compact_mesh()
    fat_report = _topology(fat,require_closed=True)
    fat_report.update(_crop_report(fat,planes))
    # Weights are for fallback skinning of the render surface, not for physical
    # constraints, origin/insertion labels, or the fat simulation law.
    unreal.GeometryScript_BoneWeights.transfer_bone_weights_from_mesh(original_skin,fat)
    if _bones(fat) != _bones(original_skin):
        raise RuntimeError("Fat presentation weights did not preserve the full source skeleton")
    fat_material = _fat_material()
    _skeletal(fat,paths["Fat"],original_skin_asset,{"Fat":fat_material})

    sim = unreal.DynamicMesh()
    fat.copy_mesh_to_mesh(sim)
    sim.apply_simplify_to_triangle_count(4000,unreal.GeometryScriptSimplifyMeshOptions(allow_seam_collapse=True))
    # Native simplification can move vertices across a planar shoulder cap.
    # Enforce the same recorded crop again on this simulation-only copy.
    _cut(sim,planes)
    sim.compact_mesh()
    sim_report = _topology(sim,require_closed=True)
    sim_report.update(_crop_report(sim,planes))
    if not unreal.EditorAssetLibrary.does_asset_exist(paths["FatSim"]):
        asset,outcome = unreal.GeometryScript_NewAssetUtils.create_new_static_mesh_asset_from_mesh(
            sim,paths["FatSim"],unreal.GeometryScriptCreateNewStaticMeshAssetOptions(enable_nanite=False))
        if asset is None or outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
            raise RuntimeError("Cannot create separate fat simulation surface")
        unreal.EditorAssetLibrary.save_loaded_asset(asset)
    if any(_digest(source_paths[key]) != hashes[key] for key in hashes):
        raise RuntimeError("An original layer asset changed during preparation")
    report = {"revision":REVISION, "side":"right", "source_assets":source_paths,"source_sha256":hashes,
              "source_provenance":"data/epic/emil/provenance.json",
              "crop_definition":"emil_tutorial_layers.CROP_PLANES; measured on original official meshes",
              "crop_proposal":str(PROPOSAL.relative_to(PROJECT)) if PROPOSAL.exists() else None,
              "read_only_source_audit":str(AUDIT.relative_to(PROJECT)) if AUDIT.exists() else None,
              "crop_planes":planes,"crop_keep":"dot(point-origin,normal) <= 0; native planar caps",
              "geometry_changes":"Shoulder cuts/caps only on render meshes; separate FatSim downsampled to approximately 4000 triangles",
              "source_coordinates":"Unchanged for retained original vertices; cut/cap vertices are newly interpolated",
              "physical_skin_weight_coupling":False,"fat_weights_scope":"Presentation fallback skinning only, transferred from original skin",
              "assets":paths,"skin":skin_report,"fat_render":fat_report,"fat_simulation_input":sim_report}
    MANIFEST.write_text(json.dumps(report,indent=2),encoding="utf-8")
    _fat_render_material(paths["Fat"])
    return paths


def fat_volume():
    """Freeze native TetWild topology for the separate reduced static fat input."""
    paths = sources()
    name, existing = _stage("FatVolume")
    if existing is not None:
        return existing
    g = Graph(ROOT,name)
    skeleton = g.node("FSkeletalMeshToCollectionDataflowNode","Skeleton",SkeletalMesh=muscle_sources()["Bones"],bImportTransformOnly="True")
    surface = g.node("FStaticMeshToCollectionDataflowNode_v2","FatSurface",StaticMesh=paths["FatSim"])
    tet = g.node("FCreateTetrahedronDataflowNode","FatTetrahedra",Method="TetWild")
    g.wire(skeleton,tet)
    g.wire(surface,tet,input="SourceCollection")
    return g.save(name,tet)


def coupled():
    """Append fat to tutorial muscle simulation, couple and bind the two layers."""
    _editor_only()
    paths = sources()
    name, existing = _stage("CoupledLayers")
    if existing is not None:
        return existing
    muscles = unreal.load_asset(ROOT+"/Flesh_MusclesFibersClosed")
    if muscles is None:
        from emil_tutorial import fibers
        muscles = fibers()
    frozen_fat = fat_volume()
    g = Graph(ROOT,name)
    muscle = g.node("FGetFleshAssetDataflowNode","ActiveMuscles",FleshAsset=muscles.get_path_name())
    fat = g.node("FGetFleshAssetDataflowNode","FrozenFat",FleshAsset=frozen_fat.get_path_name())
    material = g.node("FSetFleshDefaultPropertiesNode","FatMaterial",Density=100,VertexStiffness=10000)
    g.wire(fat,material,output="Output")
    append = g.node("FAppendTetrahedralCollectionDataflowNode_v2","AppendFat",bMergeTransform="True")
    g.wire(muscle,append,output="Output")
    g.wire(material,append,input="CollectionToAppend")
    selection = g.node("FConvertSelectionTypesDataflowNode","FatVertices")
    g.wire(append,selection)
    g.wire(append,selection,"CollectionToAppendGeometrySelection","In")
    springs = g.node("FSetVertexTrianglePositionTargetBindingDataflowNode","MuscleFatSprings",
                     PositionTargetStiffness=10,SearchRadius=.5)
    g.wire(append,springs)
    g.wire(selection,springs,"Out","VertexSelection")
    last = springs
    for role in ("Fat","Skin"):
        binding = g.node("FGenerateSurfaceBindings",role+"SurfaceBindings",SkeletalMeshIn=paths[role])
        g.wire(last,binding)
        g.wire(append,binding,"CollectionToAppendGeometryGroupGuids","GeometryGroupGuidsIn")
        last = binding
    asset = g.save(name,last)
    asset.set_editor_property("skeletal_mesh",unreal.load_asset(muscle_sources()["Bones"]))
    asset.set_editor_property("target_deformation_skeleton",unreal.load_asset(paths["Skin"]))
    unreal.EditorAssetLibrary.save_loaded_asset(asset)
    (DATA/"layers-coupling.json").write_text(json.dumps({"flesh":asset.get_path_name(),"muscle_collection":muscles.get_path_name(),
        "fat_volume":frozen_fat.get_path_name(),"fat_material":{"density":100,"stiffness":10000},
        "coupling":{"native_node":"SetVertexTrianglePositionTargetBinding","point_selection":"Appended fat geometry only",
                    "stiffness":10,"search_radius_cm":.5},
        "render_binding":{"Fat":"Appended fat GUIDs only","Skin":"Appended fat GUIDs only"},
        "tutorial_stage":"6 fat coupling / 7 skin bindings; cache and ML not produced by this function"},indent=2),encoding="utf-8")
    return asset
