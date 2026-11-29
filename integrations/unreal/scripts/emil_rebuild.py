"""Rebuild from unchanged Emil surfaces, with separate acceptance stages."""

import json
import os
import unreal

ROOT = "/Game/Generated/EmilArm_v2"


def prepare(report):
    from prepare_emil import PROJECT, SOURCE, copy_dynamic
    folder = PROJECT / "data/epic/emil/rebuild"
    folder.mkdir(parents=True, exist_ok=True)
    source = unreal.load_asset(SOURCE+"/Meshes/SKM_Emil_upperBodyMuscles")
    dynamic = copy_dynamic(source)
    _, info = unreal.GeometryScript_BoneWeights.get_all_bones_info(dynamic)
    report["source_bone_indices"] = {str(b.index): str(b.name) for b in info}
    _, parts = dynamic.split_mesh_by_components(unreal.DynamicMeshPool())
    part = parts[59]
    unreal.GeometryScript_BoneWeights.copy_bones_from_mesh(dynamic, part)
    part.compact_mesh()
    _, positions, _ = part.get_all_vertex_positions(False)
    weights = []
    for i, p in enumerate(positions.convert_vector_list_to_array()):
        _, ws, valid = unreal.GeometryScript_BoneWeights.get_vertex_bone_weights(part, i)
        if not valid:
            raise RuntimeError("Missing original biceps skin weights")
        weights.append({"position": p.to_tuple(), "weights": {str(info[w.bone_index].name): w.weight for w in ws}})
    (folder/"source-biceps.json").write_text(json.dumps(weights))
    path = ROOT+"/SK_BicepsSource"
    mesh = unreal.load_asset(path)
    if mesh is None:
        mesh, outcome = unreal.GeometryScript_NewAssetUtils.create_new_skeletal_mesh_asset_from_mesh(
            part, source.skeleton, path, unreal.GeometryScriptCreateNewSkeletalMeshAssetOptions(
                enable_recompute_normals=True, enable_recompute_tangents=True,
                materials={"Surface": source.materials[0].material_interface}, use_mesh_bone_proportions=True))
        if mesh is None or outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
            raise RuntimeError("Cannot preserve original biceps")
        unreal.EditorAssetLibrary.save_loaded_asset(mesh)
    if os.environ.get("MYO_EDITOR_SESSION")=="1":
        world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
        if not world.get_path_name().startswith(ROOT+"/"):
            raise RuntimeError("Open the independent rebuild level before editing in a persistent session")
        unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).eject_pilot_level_actor()
    else:
        world = unreal.EditorLoadingAndSavingUtils.load_map("/Game/Generated/EmilArm_v1/L_EmilArm")
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    old_solvers = unreal.GameplayStatics.get_all_actors_of_class(world, unreal.DeformableSolverActor)
    original_solver = old_solvers[0].get_editor_property("solver_component")
    groups = {name: original_solver.get_editor_property(name) for name in (
        "solver_timing","solver_constraints","solver_evolution","solver_muscle_activation","solver_forces","solver_collisions")}
    for old in unreal.GameplayStatics.get_all_actors_of_class(world, unreal.FleshActor):
        actors.destroy_actor(old)
    for old in old_solvers:
        actors.destroy_actor(old)
    solver_actor = actors.spawn_actor_from_class(unreal.DeformableSolverActor,unreal.Vector())
    solver_actor.set_actor_label("EmilRebuildSolver")
    solver = solver_actor.get_editor_property("solver_component")
    for name,value in groups.items():
        solver.set_editor_property(name,value)
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    blueprint = unreal.load_asset(ROOT+"/BP_EmilRebuild")
    if blueprint is None:
        factory = unreal.BlueprintFactory()
        factory.set_editor_property("parent_class",unreal.FleshActor)
        blueprint = tools.create_asset("BP_EmilRebuild",ROOT,unreal.Blueprint,factory)
        subsystem = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
        lib = unreal.SubobjectDataBlueprintFunctionLibrary
        handles = subsystem.k2_gather_subobject_data_for_blueprint(blueprint)
        for name,asset in (("Bones","/Game/Generated/EmilArm_v1/SK_Bones"),
                           ("Biceps",path),("Fat","/Game/Generated/EmilArm_v1/SK_Fat_v2"),
                           ("Skin","/Game/Generated/EmilArm_v1/SK_Skin")):
            handle,reason = subsystem.add_new_subobject(unreal.AddNewSubobjectParams(
                parent_handle=handles[0],new_class=unreal.SkeletalMeshComponent,blueprint_context=blueprint))
            component = lib.get_object(lib.get_data(handle))
            subsystem.rename_subobject(handle,name)
            component.set_skeletal_mesh_asset(unreal.load_asset(asset))
            component.set_editor_property("set_mesh_deformer",True)
            component.set_editor_property("mesh_deformer",None)
            component.set_editor_property("visibility_based_anim_tick_option",unreal.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES)
            component.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
        unreal.BlueprintEditorLibrary.compile_blueprint(blueprint)
        unreal.EditorAssetLibrary.save_loaded_asset(blueprint)
    arm = actors.spawn_actor_from_class(blueprint.generated_class(),unreal.Vector())
    forces = arm.get_editor_property("flesh_component").get_editor_property("body_forces")
    forces.set_editor_property("apply_gravity",False)
    arm.get_editor_property("flesh_component").set_editor_property("body_forces",forces)
    arm.set_actor_label("EmilRebuild")
    for component in arm.get_components_by_class(unreal.SkeletalMeshComponent):
        if component.get_skinned_asset() is None:
            continue
        name = component.get_skinned_asset().get_name()
        if name == "SK_Muscles":
            component.set_skeletal_mesh_asset(mesh)
            component.set_material(0, source.materials[0].material_interface)
        component.set_editor_property("set_mesh_deformer", True)
        component.set_editor_property("mesh_deformer", None)
    arm.get_editor_property("flesh_component").set_rest_collection(None)
    arm.get_editor_property("flesh_component").enable_simulation_from_actor(solver.get_owner())
    solver.set_component_tick_enabled(False)
    if report["step"].startswith("rebuild-biceps"):
        biceps(report, part, mesh, arm, solver, weights)
    level = "L_EmilWorkspace"
    if report["step"] == "rebuild-original":
        level = "L_EmilOriginal"
        original_bones = unreal.load_asset(SOURCE+"/Meshes/SKM_skeleton_upper_body")
        for component in arm.get_components_by_class(unreal.SkeletalMeshComponent):
            if component.get_name()=="Bones":
                component.set_skeletal_mesh_asset(original_bones)
            elif component.get_name()=="Biceps":
                component.set_skeletal_mesh_asset(source)
        raw = copy_dynamic(original_bones)
        _,vertices,_ = raw.get_all_vertex_positions(False)
        _,triangles,_ = raw.get_all_triangle_indices(False)
        (folder/"original-bones.json").write_text(json.dumps({
            "points":[v.to_tuple() for v in vertices.convert_vector_list_to_array()],
            "triangles":[t.to_tuple() for t in triangles.convert_triangle_list_to_array()]}))
        report["unmodified_source_assets"] = [source.get_path_name(),original_bones.get_path_name()]
    if not unreal.EditorLoadingAndSavingUtils.save_map(world, ROOT+"/"+level):
        raise RuntimeError("Cannot save independent rebuild baseline")
    report.update(ok=True, level=ROOT+"/"+level, source_component=59,
                  deformation="native Flesh" if report["step"].startswith("rebuild-biceps") else "original skeletal skinning, no Flesh",
                  production_assets_changed=False)


def biceps(report, part, mesh, arm, solver, weights):
    from emil_flesh import Graph
    use_bones = report["step"].endswith("-bones")
    path = ROOT+"/SM_BicepsSource"
    static = unreal.load_asset(path)
    if static is None:
        static, outcome = unreal.GeometryScript_NewAssetUtils.create_new_static_mesh_asset_from_mesh(
            part,path,unreal.GeometryScriptCreateNewStaticMeshAssetOptions(enable_nanite=False))
        if static is None or outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
            raise RuntimeError("Cannot preserve biceps volume surface")
        unreal.EditorAssetLibrary.save_loaded_asset(static)
    volume_path = ROOT+"/Flesh_BicepsVolume"
    if not unreal.EditorAssetLibrary.does_asset_exist(volume_path):
        volume = Graph(ROOT,"BicepsVolume")
        skeleton = volume.node("FSkeletalMeshToCollectionDataflowNode","Skeleton",SkeletalMesh=mesh.get_path_name(),bImportTransformOnly="True")
        surface = volume.node("FStaticMeshToCollectionDataflowNode_v2","Surface",StaticMesh=path)
        tetrahedra = volume.node("FCreateTetrahedronDataflowNode","Tetrahedra",Method="TetWild",MaxIterations=8,
                                IdealEdgeLengthRel=.035,EpsRel=.001,bCoarsen="False")
        volume.wire(skeleton,tetrahedra)
        volume.wire(surface,tetrahedra,input="SourceCollection")
        volume.save("BicepsVolume",tetrahedra)
    graph_name = "BicepsBoneBindingFrozen" if use_bones else "BicepsAuthorWeightsFrozen"
    graph = Graph(ROOT,graph_name)
    tet = graph.node("FGetFleshAssetDataflowNode","FrozenTetrahedra",FleshAsset=volume_path)
    material = graph.node("FSetFleshDefaultPropertiesNode","Material",VertexStiffness=100000,Density=1000,
                          VertexDamping=.05,VertexIncompressibility=.6 if use_bones else .85)
    graph.wire(tet,material,output="Output")
    # Use the artist's nearly rigid shoulder/forearm skin regions to define
    # attachment envelopes, rather than a percentage of the muscle's height.
    # These are rig masks, not a claim that skin weights identify tendon anatomy.
    if use_bones:
        from prepare_emil import SOURCE
        ends = graph.node("FSetFleshBonePositionTargetBindingDataflowNode_v2","BoneAttachments",
                          SkeletalMeshIn=SOURCE+"/Meshes/SKM_skeleton_upper_body",SearchRadius=.8,
                          SkeletalBindingMode="Dataflow_SkeletalBinding_Kinematic")
    else:
        ends = graph.node("FKinematicMuscleAttachmentsDataflowNode","Attachments",SkeletalMeshIn=mesh.get_path_name())
    fibers = graph.node("FComputeFiberFieldNode","FiberField",bShowMuscleColor="False",MaxIterations=500)
    active = graph.node("FComputeMuscleActivationDataNode_v2","ActiveStrain")
    report["attachment_envelopes"] = {}
    for name,group in (("Origin",lambda n:n=="clavicle_l" or n.startswith("spine_")),
                       ("Insertion",lambda n:n.startswith("ulna_l"))):
        cloud = [v["position"] for v in weights if sum(w for n,w in v["weights"].items() if group(n))>.95]
        if not cloud:
            raise RuntimeError("No artist-weighted attachment region: "+name)
        lo = [min(p[k] for p in cloud)-.08 for k in range(3)]
        hi = [max(p[k] for p in cloud)+.08 for k in range(3)]
        report["attachment_envelopes"][name] = {"source_vertices":len(cloud),"min":lo,"max":hi}
        select = graph.node("FCollectionVertexSelectionByBoxDataflowNode",name,
                            Box=f"(Min=(X={lo[0]},Y={lo[1]},Z={lo[2]}),Max=(X={hi[0]},Y={hi[1]},Z={hi[2]}))")
        indices = graph.node("FSelectionToVertexListDataflowNode",name+"Indices")
        graph.wire(tet,select,output="Output")
        graph.wire(select,indices,"VertexSelection","VertexSelection")
        if not use_bones:
            graph.wire(indices,ends,"VertexList",name+"VertexIndicesIn")
        graph.wire(indices,fibers,"VertexList",name+"Indices")
        graph.wire(indices,active,"VertexList",name+"IndicesIn")
    graph.wire(material,ends)
    graph.wire(ends,fibers)
    graph.wire(fibers,active)
    parameters = graph.node("FSetMuscleActivationParameterNode","Parameters",GlobalFiberLengthRatioAtMaxActivation=.65)
    graph.wire(active,parameters)
    curves = graph.node("FReadSkeletalMeshCurvesDataflowNode","Activation",SkeletalMesh=mesh.get_path_name(),
                        CurveMuscleNameArray='((CurveName="EmilBiceps",MuscleName="SM_BicepsSource_Tet0"))')
    graph.wire(parameters,curves)
    binding = graph.node("FGenerateSurfaceBindings","BicepsOnly",SkeletalMeshIn=mesh.get_path_name(),SurfaceProjectionSearchRadius=1.)
    graph.wire(curves,binding)
    flesh = graph.save(graph_name,binding)
    arm.get_editor_property("flesh_component").set_rest_collection(flesh)
    for component in arm.get_components_by_class(unreal.SkeletalMeshComponent):
        if component.get_skinned_asset()==mesh:
            component.set_editor_property("mesh_deformer",unreal.load_asset("/ChaosFlesh/Deformers/DG_FleshDeformer"))
    # Start with a single unconflated native muscle, without the old inter-tissue springs.
    timing = solver.get_editor_property("solver_timing")
    timing.set_editor_property("num_sub_steps",5 if use_bones else 1)
    timing.set_editor_property("num_solver_iterations",20 if use_bones else 80)
    solver.set_editor_property("solver_timing",timing)
    constraints = solver.get_editor_property("solver_constraints")
    constraints.set_editor_property("enable_kinematics",True)
    constraints.set_editor_property("enable_position_targets",True)
    gs = constraints.get_editor_property("gauss_seidel_constraints")
    gs.set_editor_property("use_gauss_seidel_constraints",True)
    gs.set_editor_property("use_gs_neohookean",False)
    gs.set_editor_property("omega_sor",1.6 if use_bones else 1.4)
    constraints.set_editor_property("gauss_seidel_constraints",gs)
    solver.set_editor_property("solver_constraints",constraints)
    evolution = solver.get_editor_property("solver_evolution")
    quasi = evolution.get_editor_property("solver_quasistatics")
    report["inherited_quasistatics"] = quasi.get_editor_property("do_quasistatics")
    quasi.set_editor_property("do_quasistatics",True)
    evolution.set_editor_property("solver_quasistatics",quasi)
    solver.set_editor_property("solver_evolution",evolution)
    muscle = solver.get_editor_property("solver_muscle_activation")
    muscle.set_editor_property("do_muscle_activation",True)
    muscle.set_editor_property("override_muscle_activation_with_animated_curves",True)
    solver.set_editor_property("solver_muscle_activation",muscle)
    solver.set_component_tick_enabled(False)
    report["flesh"] = flesh.get_path_name()

