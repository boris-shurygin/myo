"""Right-arm adaptation of Epic's Emil 5.6 tutorial, using native Dataflow nodes."""

import json
import math
import itertools
import unreal
from prepare_emil import PROJECT, SOURCE, copy_dynamic
from emil_flesh import Graph
from emil_source_arm import PARTS

ROOT = "/Game/Generated/EmilTutorialRight"
LEVEL = ROOT+"/L_EmilTutorialRight"
DATA = PROJECT/"data/epic/emil/tutorial-right"
TUTORIAL = "https://dev.epicgames.com/community/learning/tutorials/RZwB/unreal-engine-chaos-flesh-muscle-simulation-tutorial-5-6"
CLIP = SOURCE+"/Animation/ANIM_Emil_liftWeights"
NONVOLUMETRIC_FRAGMENTS = {90,91}  # Each is one isolated triangle, not a closed muscle surface.


def level(stage):
    return ROOT+"/L_RightBicepsCurves" if stage=="curves" else LEVEL


def clip(stage):
    return ROOT+"/A_RightCurveSamplingV1" if stage=="curves" else CLIP


def sources():
    DATA.mkdir(parents=True,exist_ok=True)
    result = {}
    for name,source_name,key in (("Bones","SKM_skeleton_upper_body","bones"),
                                 ("Muscles","SKM_Emil_upperBodyMuscles","muscles")):
        path = ROOT+"/SK_Right"+name+("Closed" if name=="Muscles" else "")
        selected = [i for i in PARTS["right"][key] if name!="Muscles" or i not in NONVOLUMETRIC_FRAGMENTS]
        source = unreal.load_asset(SOURCE+"/Meshes/"+source_name)
        mesh = unreal.load_asset(path)
        if mesh is None:
            raw = copy_dynamic(source)
            _,parts = raw.split_mesh_by_components(unreal.DynamicMeshPool())
            combined = unreal.DynamicMesh()
            unreal.GeometryScript_BoneWeights.copy_bones_from_mesh(raw,combined)
            combined.mesh_create_bone_weights()
            for index in selected:
                part = parts[index]
                unreal.GeometryScript_BoneWeights.copy_bones_from_mesh(raw,part)
                combined.append_mesh(part,unreal.Transform())
            combined.compact_mesh()
            mesh,outcome = unreal.GeometryScript_NewAssetUtils.create_new_skeletal_mesh_asset_from_mesh(
                combined,source.skeleton,path,unreal.GeometryScriptCreateNewSkeletalMeshAssetOptions(
                    enable_recompute_normals=False,enable_recompute_tangents=False,
                    materials={"Surface":source.materials[0].material_interface},use_mesh_bone_proportions=True))
            if mesh is None or outcome!=unreal.GeometryScriptOutcomePins.SUCCESS:
                raise RuntimeError("Cannot preserve original right "+name)
            unreal.EditorAssetLibrary.save_loaded_asset(mesh)
        result[name] = {"asset":mesh.get_path_name(),"source":source.get_path_name(),
                        "source_components":selected}
    report = {"tutorial":TUTORIAL,"side":"right","source_provenance":"data/epic/emil/provenance.json",
              "geometry_edits":False,"bone_hierarchy":"complete source skeleton",
              "animation":CLIP,"assets":result,
              "omitted_nonvolumetric_fragments":[{"source_component":i,"vertices":3,"triangles":1} for i in sorted(NONVOLUMETRIC_FRAGMENTS)]}
    (DATA/"provenance.json").write_text(json.dumps(report,indent=2))
    return {k:v["asset"] for k,v in result.items()}


def volume():
    paths = sources()
    path = ROOT+"/Flesh_MuscleVolumeClosed"
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        return unreal.load_asset(path)
    g = Graph(ROOT,"MuscleVolumeClosed")
    skeleton = g.node("FSkeletalMeshToCollectionDataflowNode","Skeleton",SkeletalMesh=paths["Bones"],bImportTransformOnly="True")
    surface = g.node("FSkeletalMeshToCollectionDataflowNode","MuscleSurface",SkeletalMesh=paths["Muscles"])
    tet = g.node("FCreateTetrahedronDataflowNode","Tetrahedra",Method="TetWild")
    g.wire(skeleton,tet)
    g.wire(surface,tet,input="SourceCollection")
    return g.save("MuscleVolumeClosed",tet)


def color_volume():
    paths = sources()
    frozen = volume()
    colors = Graph(ROOT,"MuscleColorsClosed")
    geometry = colors.node("FGetFleshAssetDataflowNode","FrozenTopology",FleshAsset=frozen.get_path_name())
    surface = colors.node("FSkeletalMeshToCollectionDataflowNode","OriginalMuscleSurface",SkeletalMesh=paths["Muscles"])
    transfer = colors.node("FGeometryCollectionTransferVertexAttributeNode","TransferSourceColors",
                           AttributeKey='(Attribute="Color",Group="Vertices")')
    colors.wire(geometry,transfer,output="Output")
    colors.wire(surface,transfer,input="FromCollection")
    return colors.save("MuscleColorsClosed",transfer)


def constraints(name):
    paths = sources()
    frozen = color_volume()
    if (unreal.EditorAssetLibrary.does_asset_exist(ROOT+"/DF_"+name) and
            not unreal.EditorAssetLibrary.does_asset_exist(ROOT+"/Flesh_"+name)):
        if not unreal.EditorAssetLibrary.delete_asset(ROOT+"/DF_"+name):
            raise RuntimeError("Cannot replace unfinished tutorial graph "+name)
    g = Graph(ROOT,name)
    source = g.node("FGetFleshAssetDataflowNode","FrozenTetrahedra",FleshAsset=frozen.get_path_name())
    material = g.node("FSetFleshDefaultPropertiesNode","MuscleMaterial",Density=1000,VertexStiffness=100000)
    g.wire(source,material,output="Output")
    bones = g.node("FSetFleshBonePositionTargetBindingDataflowNode_v2","BoneAttachments",
                   SkeletalMeshIn=paths["Bones"],SearchRadius=.8,SkeletalBindingMode="Dataflow_SkeletalBinding_Kinematic")
    g.wire(material,bones)
    fascia = g.node("FSetVertexTrianglePositionTargetBindingDataflowNode","InterMuscleSprings",
                    PositionTargetStiffness=10,SearchRadius=1)
    g.wire(bones,fascia)
    return g,fascia


def bound_asset(g,last,name):
    paths = sources()
    bindings = g.node("FGenerateSurfaceBindings","MuscleRenderBindings",SkeletalMeshIn=paths["Muscles"])
    g.wire(last,bindings)
    asset = g.save(name,bindings)
    asset.set_editor_property("skeletal_mesh",unreal.load_asset(paths["Bones"]))
    asset.set_editor_property("target_deformation_skeleton",unreal.load_asset(paths["Muscles"]))
    unreal.EditorAssetLibrary.save_loaded_asset(asset)
    return asset


def passive():
    g,last = constraints("MusclesPassiveClosed")
    return bound_asset(g,last,"MusclesPassiveClosed")


def source_paint():
    """Author editable brush stamps on the source surface, not on tet topology."""
    from emil_tutorial_paint import export_source_vertices,paint_source
    name = "BicepsSourcePaintV1"
    asset = unreal.load_asset(ROOT+"/Flesh_"+name)
    if asset is not None:
        return asset
    paths = sources()
    points = export_source_vertices(paths["Muscles"],ROOT)
    raw = copy_dynamic(unreal.load_asset(SOURCE+"/Meshes/SKM_Emil_upperBodyMuscles"))
    _,parts = raw.split_mesh_by_components(unreal.DynamicMeshPool())
    _,vertices,_ = parts[95].get_all_vertex_positions(False)
    original = [p.to_tuple() for p in vertices.convert_vector_list_to_array()]
    buckets = {}
    for p in original:
        buckets.setdefault(tuple(round(c*1000) for c in p),[]).append(p)
    def member(p):
        key = tuple(round(c*1000) for c in p)
        return any(math.dist(p,q)<.0002 for d in itertools.product((-1,0,1),repeat=3)
                   for q in buckets.get(tuple(key[i]+d[i] for i in range(3)),()))
    is_biceps = [member(p) for p in points]
    if sum(is_biceps)!=len(original):
        raise RuntimeError("Source biceps paint correspondence is incomplete")
    brushes = {"Origin":{"center_cm":[-16.5,1.6,138.5],"radii_cm":[4.5,3.5,3.5]},
               "Insertion":{"center_cm":[-39.8,.3,113.0],"radii_cm":[2.2,1.8,2.8]}}
    maps = {name:[float(inside and sum(((p[k]-brush["center_cm"][k])/brush["radii_cm"][k])**2
                    for k in range(3))<=1) for p,inside in zip(points,is_biceps)] for name,brush in brushes.items()}
    if any(a and b for a,b in zip(maps["Origin"],maps["Insertion"])) or any(not any(v) for v in maps.values()):
        raise RuntimeError("Source paints are empty or overlapping")
    g = Graph(ROOT,name)
    source = g.node("FSkeletalMeshToCollectionDataflowNode","SourceMuscleSurface",SkeletalMesh=paths["Muscles"])
    last,_ = paint_source(g,source,maps)
    asset = g.save(name,last)
    asset.set_editor_property("skeletal_mesh",unreal.load_asset(paths["Muscles"]))
    unreal.EditorAssetLibrary.save_loaded_asset(asset)
    (DATA/"source-paint.json").write_text(json.dumps({"source_mesh":paths["Muscles"],"source_vertices":len(points),
        "source_component":95,"biceps_vertices":sum(is_biceps),"brushes":brushes,
        "painted_vertices":{k:sum(v) for k,v in maps.items()},
        "authoring":"Explicit source-surface brush stamps, editable native PaintWeightMap; no skin-weight thresholds.",
        "scope":"Initial proximal/distal cap paint; anatomical footprint not independently validated."},indent=2))
    return asset


def fibers():
    from emil_tutorial_paint import transfer_maps
    painted = source_paint()
    name = "MusclesFibersClosed"
    g,last = constraints(name)
    source = g.node("FGetFleshAssetDataflowNode","PaintedSourceSurface",FleshAsset=painted.get_path_name())
    last,selections = transfer_maps(g,last,source,("Origin","Insertion"),threshold=.5,source_output="Output")
    field = g.node("FComputeFiberFieldNode","MuscleFiberField",MaxIterations=500)
    g.wire(last,field)
    active = g.node("FComputeMuscleActivationDataNode_v2","MuscleActivationData")
    g.wire(field,active)
    for key,selection in selections.items():
        g.wire(selection,field,"VertexIndices",key+"Indices")
        g.wire(selection,active,"VertexIndices",key+"IndicesIn")
    parameters = g.node("FSetMuscleActivationParameterNode","MuscleParameters")
    g.wire(active,parameters)
    return bound_asset(g,parameters,name)


def blueprint():
    asset = unreal.load_asset(ROOT+"/BP_TutorialRightLayers")
    if asset is not None:
        return asset
    factory = unreal.BlueprintFactory()
    factory.set_editor_property("parent_class",unreal.FleshActor)
    asset = unreal.AssetToolsHelpers.get_asset_tools().create_asset("BP_TutorialRightLayers",ROOT,unreal.Blueprint,factory)
    sub = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
    lib = unreal.SubobjectDataBlueprintFunctionLibrary
    parent = sub.k2_gather_subobject_data_for_blueprint(asset)[0]
    for name in ("Bones","Muscles","Fat","Skin"):
        handle,reason = sub.add_new_subobject(unreal.AddNewSubobjectParams(
            parent_handle=parent,new_class=unreal.SkeletalMeshComponent,blueprint_context=asset))
        sub.rename_subobject(handle,name)
        component = lib.get_object(lib.get_data(handle))
        component.set_editor_property("set_mesh_deformer",True)
        component.set_editor_property("mesh_deformer",None)
        component.set_editor_property("visibility_based_anim_tick_option",unreal.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES)
        component.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
    unreal.BlueprintEditorLibrary.compile_blueprint(asset)
    unreal.EditorAssetLibrary.save_loaded_asset(asset)
    return asset


def solver(actor,stage="passive"):
    component = actor.get_editor_property("solver_component")
    timing = unreal.SolverTimingGroup()
    timing.set_editor_property("NumSubSteps",5)
    timing.set_editor_property("NumSolverIterations",20)
    component.set_editor_property("solver_timing",timing)
    constraints = component.get_editor_property("solver_constraints")
    gs = constraints.get_editor_property("gauss_seidel_constraints")
    gs.set_editor_property("use_gauss_seidel_constraints",True)
    constraints.set_editor_property("gauss_seidel_constraints",gs)
    component.set_editor_property("solver_constraints",constraints)
    evolution = component.get_editor_property("solver_evolution")
    quasi = evolution.get_editor_property("SolverQuasistatics")
    quasi.set_editor_property("bDoQuasistatics",True)
    evolution.set_editor_property("SolverQuasistatics",quasi)
    component.set_editor_property("solver_evolution",evolution)
    force = component.get_editor_property("solver_forces")
    force.set_editor_property("enable_gravity",False)
    component.set_editor_property("solver_forces",force)
    muscle = component.get_editor_property("solver_muscle_activation")
    muscle.set_editor_property("do_muscle_activation",stage in ("fibers","fat","skin","curves"))
    muscle.set_editor_property("override_muscle_activation_with_animated_curves",stage=="curves")
    component.set_editor_property("solver_muscle_activation",muscle)
    component.set_component_tick_enabled(False)
    return component


def actors(world):
    found = unreal.GameplayStatics.get_all_actors_of_class(world,unreal.FleshActor)
    return next(a for a in found if "TutorialRight" in map(str,a.tags))


def meshes(actor,include_empty=False):
    return {m.get_name():m for m in actor.get_components_by_class(unreal.SkeletalMeshComponent)
            if m.get_name() in ("Bones","Muscles","Fat","Skin") and
            (include_empty or m.get_skinned_asset() is not None)}


def layer(actor,value):
    if value not in ("muscles","fat","skin"):
        raise ValueError("Choose muscles, fat or skin")
    components = meshes(actor)
    if value!="muscles" and value.title() not in components:
        raise RuntimeError("Prepare the coupled fat/skin stage before changing layers")
    for name,mesh in components.items():
        mesh.set_visibility(name=="Bones" or name=="Muscles" and value!="skin" or
                            name=="Fat" and value=="fat" or name=="Skin" and value=="skin")
    return value


def frame(world,arm):
    bones = meshes(arm)["Bones"]
    p = {n:bones.get_socket_transform(n,unreal.RelativeTransformSpace.RTS_COMPONENT).translation
         for n in ("humerus_r","ulna_r","hand_r")}
    up = p["humerus_r"]-p["ulna_r"]; up /= up.length()
    right = p["hand_r"]-p["ulna_r"]
    right -= up*(right.x*up.x+right.y*up.y+right.z*up.z); right /= right.length()
    front = unreal.Vector(up.y*right.z-up.z*right.y,up.z*right.x-up.x*right.z,up.x*right.y-up.y*right.x)
    center = p["humerus_r"]-up*24
    eye = center+front*225+up*22
    sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    cameras = unreal.GameplayStatics.get_all_actors_of_class(world,unreal.CameraActor)
    camera = cameras[0] if cameras else sub.spawn_actor_from_class(unreal.CameraActor,eye)
    camera.set_actor_location(eye,False,True)
    camera.set_actor_rotation(unreal.MathLibrary.make_rot_from_xz(center-eye,up),False)
    camera.camera_component.set_field_of_view(42.)
    lights = unreal.GameplayStatics.get_all_actors_of_class(world,unreal.DirectionalLight)
    light = lights[0] if lights else sub.spawn_actor_from_class(unreal.DirectionalLight,eye)
    light.get_component_by_class(unreal.DirectionalLightComponent).set_intensity(6.)
    light.set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(eye,center),False)
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).pilot_level_actor(camera)
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_set_game_view(True)


def prepare(stage):
    import emil_source_playback,emil_bench_runtime
    emil_source_playback.stop(); emil_bench_runtime.stop()
    editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    if editor.get_game_world():
        raise RuntimeError("End Play before changing tutorial stages")
    paths = sources()
    if stage=="volume": volume()
    if stage in ("fat","skin","curves"):
        import emil_tutorial_layers
        paths.update(emil_tutorial_layers.sources())
        flesh = emil_tutorial_layers.coupled()
        if stage=="curves":
            import emil_tutorial_curves
            emil_tutorial_curves.prepare()
            flesh = emil_tutorial_curves.coupled()
        # A single Flesh component serves all three surface bindings. The
        # native deformer supports this association when no single target is set.
        if flesh.get_editor_property("target_deformation_skeleton") is not None:
            flesh.set_editor_property("target_deformation_skeleton",None)
            unreal.EditorAssetLibrary.save_loaded_asset(flesh)
    else:
        flesh = fibers() if stage=="fibers" else (passive() if stage=="passive" else None)
    if stage not in ("source","volume","passive","fibers","fat","skin","curves"):
        raise RuntimeError("Tutorial stage not prepared yet: "+stage)
    world = editor.get_editor_world()
    scene = level(stage)
    if world.get_path_name()!=scene+"."+scene.rsplit("/",1)[1]:
        if unreal.EditorAssetLibrary.does_asset_exist(scene):
            world = unreal.EditorLoadingAndSavingUtils.load_map(scene)
        else:
            unreal.EditorLoadingAndSavingUtils.new_blank_map(False)
            world = editor.get_editor_world()
    sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    existing = [a for a in unreal.GameplayStatics.get_all_actors_of_class(world,unreal.FleshActor) if "TutorialRight" in map(str,a.tags)]
    desired_class = blueprint().generated_class()
    for actor in existing:
        if actor.get_class()!=desired_class:
            sub.destroy_actor(actor)
    existing = [a for a in existing if a.get_class()==desired_class]
    arm = existing[0] if existing else sub.spawn_actor_from_class(desired_class,unreal.Vector())
    arm.set_actor_label("Emil_Tutorial_RightArm")
    arm.set_editor_property("tags",[unreal.Name("TutorialRight")])
    animation = unreal.load_asset(clip(stage))
    for name,m in meshes(arm,include_empty=True).items():
        m.set_skeletal_mesh_asset(unreal.load_asset(paths[name]) if name in paths else None)
        m.call_method("SetMeshDeformer",(None,))
        m.set_visibility(name in paths and (name=="Bones" or name=="Muscles" and stage!="skin" or name=="Fat" and stage=="fat" or name=="Skin" and stage=="skin"))
        if name not in paths: continue
        m.set_position(0.,False)
        m.override_animation_data(animation,False,False,0.,1.)
        m.set_update_animation_in_editor(True)
    solvers = unreal.GameplayStatics.get_all_actors_of_class(world,unreal.DeformableSolverActor)
    sa = solvers[0] if solvers else sub.spawn_actor_from_class(unreal.DeformableSolverActor,unreal.Vector())
    sa.set_actor_label("Tutorial_FleshSolver")
    solver(sa,stage)
    body = arm.get_editor_property("flesh_component")
    body.set_rest_collection(flesh)
    body.get_editor_property("mesh").set_visibility(False)
    # Replacing the two-component actor must not leave the old Flesh body connected.
    connected = sa.get_editor_property("solver_component").get_editor_property("connected_objects")
    connected.set_editor_property("deformable_components",[])
    sa.get_editor_property("solver_component").set_editor_property("connected_objects",connected)
    body.enable_simulation_from_actor(sa)
    frame(world,arm)
    if not unreal.EditorLoadingAndSavingUtils.save_map(world,scene):
        raise RuntimeError("Cannot persist tutorial scene")
    (DATA/"stage.json").write_text(json.dumps({"stage":stage,"level":scene,"animation":clip(stage),
        "source_clip_length_s":animation.get_play_length(),"source_geometry_only_right":True,
        "mujoCo_connected":False,"flesh":flesh.get_path_name() if flesh else None},indent=2))
    return inspect(world)


def inspect(world):
    arm = actors(world)
    animation = meshes(arm)["Bones"].get_editor_property("animation_data").get_editor_property("anim_to_play")
    return {"world":world.get_path_name(),"side":"right","animation":animation.get_path_name() if animation else None,
            "flesh":str(arm.get_editor_property("flesh_component").get_rest_collection()),
            "components":{n:{"asset":m.get_skinned_asset().get_path_name(),"bones":m.get_num_bones(),
                             "time":m.get_position(),"deformer":str(m.get_mesh_deformer_instance())} for n,m in meshes(arm).items()}}
