"""Isolate original muscle surfaces without changing the production solver/cache."""

import json
import unreal


def prepare(report):
    from prepare_emil import PROJECT, ROOT, SOURCE, copy_dynamic
    from emil_flesh import Graph
    folder = ROOT + "/Review"
    source = unreal.load_asset(SOURCE+"/Meshes/SKM_Emil_upperBodyMuscles")
    dynamic = copy_dynamic(source)
    _, parts = dynamic.split_mesh_by_components(unreal.DynamicMeshPool())
    records = json.loads((PROJECT / "data/epic/emil/surfaces.json").read_text())["muscles"]
    geometry = {}
    for record in records:
        part = parts[record["id"]]
        part.compact_mesh()
        _, positions, _ = part.get_all_vertex_positions(False)
        _, triangles, _ = part.get_all_triangle_indices(False)
        points = list(positions.convert_vector_list_to_array())
        weights = []
        for i in range(len(points)):
            _, ws, valid = unreal.GeometryScript_BoneWeights.get_vertex_bone_weights(part, i)
            if not valid:
                raise RuntimeError("Missing review skin weights")
            weights.append([[w.bone_index, w.weight] for w in ws])
        geometry[record["name"]] = {"points": [p.to_tuple() for p in points],
            "triangles": [t.to_tuple() for t in triangles.convert_triangle_list_to_array()], "weights": weights}
    (PROJECT / "data/epic/emil/review-surfaces.json").write_text(json.dumps(geometry))
    part = parts[59]
    path = folder + "/SK_Review_Biceps"
    mesh = unreal.load_asset(path)
    if mesh is None:
        mesh, outcome = unreal.GeometryScript_NewAssetUtils.create_new_skeletal_mesh_asset_from_mesh(
            part, unreal.load_asset(ROOT+"/SKEL_EmilArm"), path,
            unreal.GeometryScriptCreateNewSkeletalMeshAssetOptions(enable_recompute_normals=True,
                enable_recompute_tangents=True, materials={"Surface": source.materials[0].material_interface},
                use_mesh_bone_proportions=True))
        if mesh is None or outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
            raise RuntimeError("Cannot create isolated source biceps")
        unreal.EditorAssetLibrary.save_loaded_asset(mesh)
    graph = Graph(folder, "Review", edit=report["step"] == "review-owned")
    source_node = graph.node("FGetFleshAssetDataflowNode", "Original", FleshAsset=ROOT+"/Flesh_CoupledArm")
    binding = graph.node("FGenerateSurfaceBindings", "IsolatedBicepsBinding", SkeletalMeshIn=path,
                         SurfaceProjectionSearchRadius=3.)
    graph.wire(source_node, binding, output="Output")
    if report["step"] == "review-owned":
        own = graph.node("FGetFleshAssetDataflowNode", "BicepsVolume", FleshAsset=ROOT+"/Volumes/Flesh_BicepsComposite")
        guids = graph.node("FAppendTetrahedralCollectionDataflowNode_v2", "BicepsGuids")
        graph.wire(own, guids, output="Output", input="CollectionToAppend")
        graph.wire(guids, binding, output="CollectionToAppendGeometryGroupGuids", input="GeometryGroupGuidsIn")
    flesh = graph.save("Review", binding)
    world = unreal.EditorLoadingAndSavingUtils.load_map(ROOT+"/L_EmilPlayback")
    actor = next(a for a in unreal.GameplayStatics.get_all_actors_of_class(world, unreal.FleshActor)
                 if a.get_class().get_name().startswith("BP_EmilArm"))
    actor.get_editor_property("flesh_component").set_rest_collection(flesh)
    for component in actor.get_components_by_class(unreal.SkeletalMeshComponent):
        if component.get_skinned_asset().get_name() == "SK_Muscles":
            component.set_skeletal_mesh_asset(mesh)
            component.set_material(0, source.materials[0].material_interface)
    if not unreal.EditorLoadingAndSavingUtils.save_map(world, ROOT+"/L_EmilReview"):
        raise RuntimeError("Cannot save isolated muscle review")
    report.update(ok=True, level=ROOT+"/L_EmilReview", source_component=59,
                  production_assets_changed=False, review_mesh=path)
