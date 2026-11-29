"""Build the right-arm fixture independently of source review and the older Flesh demo."""

import json
import math
from pathlib import Path
import unreal
from prepare_emil import PROJECT,SOURCE,copy_dynamic
from emil_bench_rig import build_tracks

ROOT = "/Game/Generated/EmilArmBench"
LEVEL = ROOT+"/L_ArmBench"
DATA = PROJECT/"data/epic/emil/bench"
ROLES = {"Biceps":95,"Brachialis":96,"TricepsLateral":98,"TricepsLong":99,"TricepsMedial":100}
CURVES = {name:"Bench"+name for name in ROLES}


def components(world):
    result = {}
    for kind in (unreal.SkeletalMeshActor,unreal.FleshActor):
        for actor in unreal.GameplayStatics.get_all_actors_of_class(world,kind):
            tags = [str(t).removeprefix("Bench_") for t in actor.tags if str(t).startswith("Bench_")]
            if not tags:
                continue
            meshes = [m for m in actor.get_components_by_class(unreal.SkeletalMeshComponent) if m.get_skinned_asset()]
            if isinstance(actor,unreal.FleshActor):
                for m in meshes:
                    suffix = {"BonesDriver":"Driver","CurveDriver":"CurveDriver","Surface":""}.get(m.get_name())
                    if suffix is not None:
                        result[tags[0]+suffix] = m
            elif meshes:
                result[tags[0]] = meshes[0]
    return result


def reference(mesh):
    modifier = unreal.SkeletonModifier()
    modifier.set_skeletal_mesh(mesh)
    records = []
    for n in modifier.get_all_bone_names():
        local,world = modifier.get_bone_transform(n,False),modifier.get_bone_transform(n,True)
        records.append({"name":str(n),"parent":str(modifier.get_parent_name(n)),
            "local_position_cm":local.translation.to_tuple(),"local_rotation_xyzw":local.rotation.to_tuple(),
            "local_scale":local.scale3d.to_tuple(),"global_position_cm":world.translation.to_tuple(),
            "global_rotation_xyzw":world.rotation.to_tuple()})
    return records


def animation_asset():
    animation = unreal.load_asset(ROOT+"/A_RightElbowPoseV2")
    if animation is not None:
        return animation
    bones = unreal.load_asset("/Game/Generated/EmilArm_v2/SK_SourceRightArmBones")
    records = reference(bones)
    tracks,mapping = build_tracks(records,[math.radians(i) for i in range(151)])
    DATA.mkdir(parents=True,exist_ok=True)
    (DATA/"rig.json").write_text(json.dumps({"reference":records,"mapping":mapping},indent=2))
    factory = unreal.AnimSequenceFactory()
    factory.set_editor_property("target_skeleton",bones.skeleton)
    animation = unreal.AssetToolsHelpers.get_asset_tools().create_asset("A_RightElbowPoseV2",ROOT,unreal.AnimSequence,factory)
    controller = animation.get_editor_property("controller")
    controller.open_bracket("Fixed right shoulder and elbow hinge",False)
    controller.set_number_of_frames(unreal.FrameNumber(150),False)
    controller.set_frame_rate(unreal.FrameRate(150,1),False)
    controller.set_frame_rate(unreal.FrameRate(50,1),False)
    controller.set_number_of_frames(unreal.FrameNumber(150),False)
    for name,track in tracks.items():
        controller.add_bone_curve(name,False)
        if not controller.set_bone_track_keys(name,[unreal.Vector(*track["position_cm"])]*151,
                [unreal.Quat(*q) for q in track["rotations_xyzw"]],[unreal.Vector(*track["scale"])]*151,False):
            raise RuntimeError("Cannot create fixed bench track "+name)
    controller.close_bracket(False)
    unreal.EditorAssetLibrary.save_loaded_asset(animation,only_if_is_dirty=False)
    return animation


def curve_assets():
    from prepare_flesh_activation import driver_assets
    result = {}
    for role,curve in CURVES.items():
        folder = ROOT+"/Curves/"+role
        animation = unreal.load_asset(folder+"/A_ActivationCycle")
        if animation is not None:
            result[role] = (unreal.load_asset("/Engine/EngineMeshes/SkeletalCube"),animation)
        else:
            result[role] = driver_assets(unreal.AssetToolsHelpers.get_asset_tools(),folder,
                curve,((0.,0.),(1.,1.),(6.,1.)))
    return result


def surfaces():
    from emil_source_arm import prepare,PARTS
    original = prepare("right")
    paths = {"Bones":original["bones"],"Biceps":original["biceps"]}
    paths.update({name:ROOT+"/SK_"+name for name in ROLES if name!="Biceps"})
    paths["PassiveMuscles"] = ROOT+"/SK_PassiveMuscles"
    DATA.mkdir(parents=True,exist_ok=True)
    provenance = {"source_provenance":"data/epic/emil/provenance.json","side":"right","geometry_edits":False,
        "assets":{name:{"derived":path,"source":SOURCE+"/Meshes/"+(
            "SKM_skeleton_upper_body" if name=="Bones" else "SKM_Emil_upperBodyMuscles"),
            "source_components":PARTS["right"]["bones"] if name=="Bones" else (
                [i for i in PARTS["right"]["muscles"] if i not in ROLES.values()]
                if name=="PassiveMuscles" else [ROLES[name]])} for name,path in paths.items()}}
    (DATA/"surfaces.json").write_text(json.dumps(provenance,indent=2))
    if all(unreal.EditorAssetLibrary.does_asset_exist(path) for path in paths.values()):
        return paths
    source = unreal.load_asset(SOURCE+"/Meshes/SKM_Emil_upperBodyMuscles")
    raw = copy_dynamic(source)
    _,parts = raw.split_mesh_by_components(unreal.DynamicMeshPool())
    for name,path in paths.items():
        if unreal.EditorAssetLibrary.does_asset_exist(path):
            continue
        selected = ([i for i in PARTS["right"]["muscles"] if i not in ROLES.values()]
                    if name=="PassiveMuscles" else [ROLES[name]])
        combined = unreal.DynamicMesh()
        unreal.GeometryScript_BoneWeights.copy_bones_from_mesh(raw,combined)
        combined.mesh_create_bone_weights()
        for i in selected:
            unreal.GeometryScript_BoneWeights.copy_bones_from_mesh(raw,parts[i])
            combined.append_mesh(parts[i],unreal.Transform())
        combined.compact_mesh()
        mesh,outcome = unreal.GeometryScript_NewAssetUtils.create_new_skeletal_mesh_asset_from_mesh(
            combined,source.skeleton,path,unreal.GeometryScriptCreateNewSkeletalMeshAssetOptions(
                enable_recompute_normals=False,enable_recompute_tangents=False,
                materials={"Surface":source.materials[0].material_interface},use_mesh_bone_proportions=True))
        if mesh is None or outcome!=unreal.GeometryScriptOutcomePins.SUCCESS:
            raise RuntimeError("Cannot preserve bench surface "+name)
        unreal.EditorAssetLibrary.save_loaded_asset(mesh)
    return paths


def frame(world):
    bones = components(world)["Bones"]
    p = {n:bones.get_socket_transform(n,unreal.RelativeTransformSpace.RTS_COMPONENT).translation
         for n in ("humerus_r","ulna_r","hand_r")}
    up = p["humerus_r"]-p["ulna_r"]
    up /= up.length()
    right = p["hand_r"]-p["ulna_r"]
    right -= up*(right.x*up.x+right.y*up.y+right.z*up.z)
    right /= right.length()
    front = unreal.Vector(up.y*right.z-up.z*right.y,up.z*right.x-up.x*right.z,up.x*right.y-up.y*right.x)
    center = p["humerus_r"]-up*24
    eye = center+front*225+up*22
    camera = unreal.GameplayStatics.get_all_actors_of_class(world,unreal.CameraActor)[0]
    camera.set_actor_location(eye,False,True)
    camera.set_actor_rotation(unreal.MathLibrary.make_rot_from_xz(center-eye,up),False)
    camera.camera_component.set_field_of_view(42.)
    for i,light in enumerate(unreal.GameplayStatics.get_all_actors_of_class(world,unreal.DirectionalLight)):
        light.get_component_by_class(unreal.DirectionalLightComponent).set_intensity(6. if i==0 else 0.)
        light.set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(eye,center),False)
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).pilot_level_actor(camera)


def setup():
    import emil_source_playback
    import emil_bench_runtime
    emil_source_playback.stop()
    emil_bench_runtime.stop()
    editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    if editor.get_game_world() is not None:
        raise RuntimeError("End Play before preparing the bench")
    DATA.mkdir(parents=True,exist_ok=True)
    paths = surfaces()
    animation = animation_asset()
    world = editor.get_editor_world()
    if world.get_path_name()!=LEVEL+".L_ArmBench":
        if not unreal.EditorAssetLibrary.does_asset_exist(LEVEL):
            if not unreal.EditorLoadingAndSavingUtils.save_map(world,LEVEL):
                raise RuntimeError("Cannot create the independent bench map")
        world = unreal.EditorLoadingAndSavingUtils.load_map(LEVEL)
    subsystem = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    for kind in (unreal.SkeletalMeshActor,unreal.FleshActor,unreal.DeformableSolverActor,unreal.ChaosCacheManager,unreal.TextRenderActor):
        for actor in unreal.GameplayStatics.get_all_actors_of_class(world,kind):
            subsystem.destroy_actor(actor)
    for name,path in paths.items():
        actor = subsystem.spawn_actor_from_class(unreal.SkeletalMeshActor,unreal.Vector())
        actor.set_actor_label("Bench_"+name)
        actor.set_editor_property("tags",[unreal.Name("Bench_"+name)])
        mesh = actor.get_component_by_class(unreal.SkeletalMeshComponent)
        mesh.set_skeletal_mesh_asset(unreal.load_asset(path))
        mesh.set_editor_property("set_mesh_deformer",True)
        mesh.set_editor_property("mesh_deformer",None)
        mesh.set_editor_property("visibility_based_anim_tick_option",unreal.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES)
        mesh.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
        mesh.set_update_animation_in_editor(True)
        mesh.override_animation_data(animation,False,False,90*.02,1.)
    frame(world)
    if not unreal.EditorLoadingAndSavingUtils.save_map(world,LEVEL):
        raise RuntimeError("Cannot save the fixed fixture")
    return {"level":LEVEL,"surfaces":paths,"animation":animation.get_path_name(),"stage":"rig"}


def inspect(world):
    selected = components(world)
    bones = selected["Bones"]
    p = {n:bones.get_socket_transform(n,unreal.RelativeTransformSpace.RTS_COMPONENT).translation.to_tuple()
         for n in ("clavicle_r","humerus_r","ulna_r","hand_r","ulna_r_twist_01")}
    a = [y-x for x,y in zip(p["humerus_r"],p["ulna_r"])]
    b = [y-x for x,y in zip(p["ulna_r"],p["hand_r"])]
    cosine = sum(x*y for x,y in zip(a,b))/math.dist(p["humerus_r"],p["ulna_r"])/math.dist(p["ulna_r"],p["hand_r"])
    angle = math.degrees(math.acos(max(-1.,min(1.,cosine))))
    return {"world":world.get_path_name(),"side":"right","elbow_degrees":angle,"joint_positions_cm":p,
        "flesh_actors":len(unreal.GameplayStatics.get_all_actors_of_class(world,unreal.FleshActor)),
        "solvers":len(unreal.GameplayStatics.get_all_actors_of_class(world,unreal.DeformableSolverActor)),
        "components":{n:{"mesh":m.get_skinned_asset().get_path_name(),"bones":m.get_num_bones(),
                         "angle_parameter_degrees":None if n.endswith("CurveDriver") else m.get_position()/.02,
                         "activation_parameter":m.get_position() if n.endswith("CurveDriver") else None,
                         "hand_position_cm":None if n.endswith("CurveDriver") else m.get_socket_transform("hand_r",unreal.RelativeTransformSpace.RTS_COMPONENT).translation.to_tuple(),
                         "deformer":str(m.get_mesh_deformer_instance())} for n,m in selected.items()}}
