"""Native Flesh volumes on the fixed right-arm bench, with independent render bindings."""

import json
import unreal
from prepare_emil import copy_dynamic
from emil_flesh import Graph
from emil_bench import ROOT,DATA,ROLES,CURVES,surfaces,animation_asset,curve_assets,components


def volume(role):
    paths = surfaces()
    mesh = unreal.load_asset(paths[role])
    static_path = ROOT+"/SM_"+role
    if not unreal.EditorAssetLibrary.does_asset_exist(static_path):
        static,outcome = unreal.GeometryScript_NewAssetUtils.create_new_static_mesh_asset_from_mesh(
            copy_dynamic(mesh),static_path,unreal.GeometryScriptCreateNewStaticMeshAssetOptions(enable_nanite=False))
        if static is None or outcome!=unreal.GeometryScriptOutcomePins.SUCCESS:
            raise RuntimeError("Cannot create unchanged Flesh input "+role)
        unreal.EditorAssetLibrary.save_loaded_asset(static)
    volume_name = role+"Volume"
    if not unreal.EditorAssetLibrary.does_asset_exist(ROOT+"/Flesh_"+volume_name):
        graph = Graph(ROOT,volume_name)
        seed = graph.node("FSkeletalMeshToCollectionDataflowNode","Skeleton",SkeletalMesh=paths["Bones"],bImportTransformOnly="True")
        surface = graph.node("FStaticMeshToCollectionDataflowNode_v2","Surface",StaticMesh=static_path)
        tet = graph.node("FCreateTetrahedronDataflowNode","Tetrahedra",Method="TetWild",MaxIterations=8,
                         IdealEdgeLengthRel=.04,EpsRel=.001,bCoarsen="False")
        graph.wire(seed,tet)
        graph.wire(surface,tet,input="SourceCollection")
        graph.save(volume_name,tet)
    name = role+"BoundV2"
    if (unreal.EditorAssetLibrary.does_asset_exist(ROOT+"/DF_"+name) and
            not unreal.EditorAssetLibrary.does_asset_exist(ROOT+"/Flesh_"+name)):
        # A failed preparation can leave an unsaved partial graph without its
        # generated node-name map. Recreate only that unfinished derived graph.
        if not unreal.EditorAssetLibrary.delete_asset(ROOT+"/DF_"+name):
            raise RuntimeError("Cannot replace unfinished bench graph "+name)
    graph = Graph(ROOT,name)
    tet = graph.node("FGetFleshAssetDataflowNode","FrozenVolume",FleshAsset=ROOT+"/Flesh_"+volume_name)
    material = graph.node("FSetFleshDefaultPropertiesNode","Material",VertexStiffness=100000,
                          Density=1000,VertexDamping=.05,VertexIncompressibility=.6)
    graph.wire(tet,material,output="Output")
    bone = graph.node("FSetFleshBonePositionTargetBindingDataflowNode_v2","BoneSurfaceAttachments",
        SkeletalMeshIn=paths["Bones"],SearchRadius=.8,SkeletalBindingMode="Dataflow_SkeletalBinding_Kinematic")
    graph.wire(material,bone)
    fibers = graph.node("FComputeFiberFieldNode","FiberField",bShowMuscleColor="False",MaxIterations=500)
    graph.wire(bone,fibers)
    active = graph.node("FComputeMuscleActivationDataNode_v2","ActiveStrain")
    graph.wire(fibers,active)
    raw = copy_dynamic(mesh)
    _,info = unreal.GeometryScript_BoneWeights.get_all_bones_info(raw)
    names = {b.index:str(b.name) for b in info}
    _,vertices,_ = raw.get_all_vertex_positions(False)
    vertices = vertices.convert_vector_list_to_array()
    clouds = {"Origin":[],"Insertion":[]}
    forearm_candidates = []
    for i,p in enumerate(vertices):
        _,weights,_ = raw.get_vertex_bone_weights(i)
        forearm = sum(w.weight for w in weights if names[w.bone_index].startswith("ulna_r"))
        forearm_candidates.append((forearm,p.to_tuple()))
        upper = sum(w.weight for w in weights if names[w.bone_index].startswith(("clavicle_r","spine_"))
                    or (role!="Biceps" and names[w.bone_index].startswith("humerus_r")))
        if forearm>.95:
            clouds["Insertion"].append(p.to_tuple())
        if upper>.95:
            clouds["Origin"].append(p.to_tuple())
    selection_method = "source forearm weight >0.95"
    if not clouds["Insertion"]:
        # Source triceps endpoints have mixed humerus/ulna skinning, not rigid ulna weights.
        # These paints define the fiber field only; native bone-surface constraints
        # independently determine the mechanical attachment.
        ranked = sorted(forearm_candidates,reverse=True)
        count = max(8,len(ranked)//50)
        if ranked[0][0]<=0:
            raise RuntimeError("No forearm-weight evidence for "+role)
        clouds["Insertion"] = [p for w,p in ranked[:count] if w>0]
        selection_method = "strongest 2% source forearm weights (minimum 8 vertices)"
    envelopes = {}
    selections = {}
    for end,cloud in clouds.items():
        if not cloud:
            raise RuntimeError("No source-weight fiber landmark for "+role+" "+end)
        margin = .3 if end=="Insertion" and selection_method.startswith("strongest") else .08
        lo,hi = ([min(p[k] for p in cloud)-margin for k in range(3)],
                 [max(p[k] for p in cloud)+margin for k in range(3)])
        envelopes[end] = {"source_vertices":len(cloud),"min":lo,"max":hi,
                          "selection":selection_method if end=="Insertion" else "source upper weights >0.95"}
        select = graph.node("FCollectionVertexSelectionByBoxDataflowNode",end,
            Box=f"(Min=(X={lo[0]},Y={lo[1]},Z={lo[2]}),Max=(X={hi[0]},Y={hi[1]},Z={hi[2]}))")
        indices = graph.node("FSelectionToVertexListDataflowNode",end+"Indices")
        graph.wire(tet,select,output="Output")
        selections[end] = (select,indices)
        graph.wire(indices,fibers,"VertexList",end+"Indices")
        graph.wire(indices,active,"VertexList",end+"IndicesIn")
    separate = graph.node("FCollectionSelectionSetOperationDataflowNode","DisjointOrigin",
                          Operation="Dataflow_SetOperation_Subtract")
    graph.wire(selections["Origin"][0],separate,"VertexSelection","SelectionA")
    graph.wire(selections["Insertion"][0],separate,"VertexSelection","SelectionB")
    graph.wire(separate,selections["Origin"][1],"Selection","VertexSelection")
    graph.wire(selections["Insertion"][0],selections["Insertion"][1],"VertexSelection","VertexSelection")
    params = graph.node("FSetMuscleActivationParameterNode","Parameters",GlobalFiberLengthRatioAtMaxActivation=.7)
    graph.wire(active,params)
    curves = graph.node("FReadSkeletalMeshCurvesDataflowNode","Activation",SkeletalMesh=paths["Bones"],
        CurveMuscleNameArray=f'((CurveName="{CURVES[role]}",MuscleName="SM_{role}_Tet0"))')
    graph.wire(params,curves)
    binding = graph.node("FGenerateSurfaceBindings","OwnSurfaceOnly",SkeletalMeshIn=paths[role],SurfaceProjectionSearchRadius=1.)
    graph.wire(curves,binding)
    flesh = graph.save(name,binding)
    flesh.set_editor_property("target_deformation_skeleton",mesh)
    unreal.EditorAssetLibrary.save_loaded_asset(flesh)
    report = {"role":role,"flesh":flesh.get_path_name(),"render_surface":paths[role],
        "source_component":ROLES[role],"source_provenance":"data/epic/emil/bench/surfaces.json",
        "curve":CURVES[role],"fiber_landmarks":envelopes,"attachments":"native bone-surface search, 0.8 cm",
        "landmarks_scope":"author skin-weight envelopes for fiber field only; not anatomical tendon-footprint labels"}
    (DATA/(role+"-flesh.json")).write_text(json.dumps(report,indent=2))
    return flesh


def blueprint():
    path = ROOT+"/BP_BenchMuscleV2"
    asset = unreal.load_asset(path)
    if asset is None:
        factory = unreal.BlueprintFactory()
        factory.set_editor_property("parent_class",unreal.FleshActor)
        asset = unreal.AssetToolsHelpers.get_asset_tools().create_asset("BP_BenchMuscleV2",ROOT,unreal.Blueprint,factory)
        subsystem = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
        lib = unreal.SubobjectDataBlueprintFunctionLibrary
        handles = subsystem.k2_gather_subobject_data_for_blueprint(asset)
        for name in ("BonesDriver","Surface","CurveDriver"):
            handle,reason = subsystem.add_new_subobject(unreal.AddNewSubobjectParams(
                parent_handle=handles[0],new_class=unreal.SkeletalMeshComponent,blueprint_context=asset))
            subsystem.rename_subobject(handle,name)
            mesh = lib.get_object(lib.get_data(handle))
            mesh.set_editor_property("set_mesh_deformer",True)
            mesh.set_editor_property("mesh_deformer",None)
            mesh.set_editor_property("visibility_based_anim_tick_option",unreal.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES)
            mesh.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
        unreal.BlueprintEditorLibrary.compile_blueprint(asset)
        unreal.EditorAssetLibrary.save_loaded_asset(asset)
    return asset


def solver(world):
    existing = [a for a in unreal.GameplayStatics.get_all_actors_of_class(world,unreal.DeformableSolverActor)
                if a.get_actor_label()=="Bench_FleshSolver"]
    actor = existing[0] if existing else unreal.get_editor_subsystem(unreal.EditorActorSubsystem).spawn_actor_from_class(unreal.DeformableSolverActor,unreal.Vector())
    actor.set_actor_label("Bench_FleshSolver")
    component = actor.get_editor_property("solver_component")
    timing = component.get_editor_property("solver_timing")
    for k,v in (("NumSubSteps",5),("NumSolverIterations",20),("FixTimeStep",True),("TimeStepSize",1/30),("bDoThreadedAdvance",False)):
        timing.set_editor_property(k,v)
    component.set_editor_property("solver_timing",timing)
    constraints = component.get_editor_property("solver_constraints")
    constraints.set_editor_property("enable_kinematics",True)
    constraints.set_editor_property("enable_position_targets",True)
    gs = constraints.get_editor_property("gauss_seidel_constraints")
    gs.set_editor_property("use_gauss_seidel_constraints",True)
    gs.set_editor_property("use_gs_neohookean",False)
    gs.set_editor_property("omega_sor",1.6)
    constraints.set_editor_property("gauss_seidel_constraints",gs)
    component.set_editor_property("solver_constraints",constraints)
    evolution = component.get_editor_property("solver_evolution")
    quasi = evolution.get_editor_property("SolverQuasistatics")
    quasi.set_editor_property("bDoQuasistatics",True)
    evolution.set_editor_property("SolverQuasistatics",quasi)
    component.set_editor_property("solver_evolution",evolution)
    muscle = component.get_editor_property("solver_muscle_activation")
    muscle.set_editor_property("do_muscle_activation",True)
    muscle.set_editor_property("override_muscle_activation_with_animated_curves",True)
    component.set_editor_property("solver_muscle_activation",muscle)
    forces = component.get_editor_property("solver_forces")
    forces.set_editor_property("enable_gravity",False)
    component.set_editor_property("solver_forces",forces)
    collision = component.get_editor_property("solver_collisions")
    collision.set_editor_property("use_floor",False)
    component.set_editor_property("solver_collisions",collision)
    component.set_component_tick_enabled(False)
    return actor


def prepare(world,role):
    import emil_bench_runtime
    emil_bench_runtime.stop()
    flesh = volume(role)
    template = blueprint()
    solver_actor = solver(world)
    subsystem = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    for kind in (unreal.SkeletalMeshActor,unreal.FleshActor):
        for actor in unreal.GameplayStatics.get_all_actors_of_class(world,kind):
            if "Bench_"+role in map(str,actor.tags):
                subsystem.destroy_actor(actor)
    actor = subsystem.spawn_actor_from_class(template.generated_class(),unreal.Vector())
    actor.set_actor_label("Bench_"+role)
    actor.set_editor_property("tags",[unreal.Name("Bench_"+role)])
    paths = surfaces()
    animation = animation_asset()
    carrier,curve_animation = curve_assets()[role]
    fixture_angle = components(world)["Bones"].get_position()/.02
    for mesh in actor.get_components_by_class(unreal.SkeletalMeshComponent):
        if mesh.get_name()=="CurveDriver":
            mesh.set_skeletal_mesh_asset(carrier)
            mesh.set_visibility(False)
            mesh.override_animation_data(curve_animation,False,False,0.,1.)
            continue
        if mesh.get_name() not in ("BonesDriver","Surface"):
            continue
        is_driver = mesh.get_name()=="BonesDriver"
        mesh.set_skeletal_mesh_asset(unreal.load_asset(paths["Bones" if is_driver else role]))
        mesh.set_visibility(not is_driver)
        mesh.override_animation_data(animation,False,False,fixture_angle*.02,1.)
        # Editor preview is ordinary skinning. The native deformer starts in PIE,
        # after the collection and its animated driver have both been initialized.
        mesh.call_method("SetMeshDeformer",(None,))
    component = actor.get_editor_property("flesh_component")
    component.set_rest_collection(flesh)
    component.get_editor_property("mesh").set_visibility(False)
    forces = component.get_editor_property("body_forces")
    forces.set_editor_property("apply_gravity",False)
    component.set_editor_property("body_forces",forces)
    component.enable_simulation_from_actor(solver_actor)
    if not unreal.EditorLoadingAndSavingUtils.save_map(world,ROOT+"/L_ArmBench"):
        raise RuntimeError("Cannot persist native bench")
    return {"role":role,"flesh":flesh.get_path_name(),"bodies":len(unreal.GameplayStatics.get_all_actors_of_class(world,unreal.FleshActor))}
