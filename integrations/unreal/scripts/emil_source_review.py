"""Review original Emil geometry and source animation, with no Flesh actors."""

import json
import math
from pathlib import Path
import unreal
import emil_source_playback

from prepare_emil import PROJECT,SOURCE,copy_dynamic

ROOT = "/Game/Generated/EmilArm_v2"
LEVEL = ROOT+"/L_EmilSourceReview"
DATA = PROJECT/"data/epic/emil/rebuild"


def actors(world):
    return {str(tag):actor for actor in unreal.GameplayStatics.get_all_actors_of_class(world,unreal.SkeletalMeshActor)
            for tag in actor.tags if str(tag).startswith("SourceReview_")}


def component(actor):
    return actor.get_component_by_class(unreal.SkeletalMeshComponent)


def arm_side(world):
    name = component(actors(world)["SourceReview_Bones"]).get_skinned_asset().get_name()
    return "right" if "RightArm" in name else "left"


def set_arm(world,side):
    from emil_source_arm import prepare
    paths = prepare(side)
    for tag,kind in (("Bones","bones"),("Biceps","biceps"),("AllMuscles","muscles")):
        actor = actors(world)["SourceReview_"+tag]
        asset = unreal.load_asset(paths[kind])
        mesh = component(actor)
        if mesh.get_skinned_asset()!=asset:
            mesh.set_skeletal_mesh_asset(asset)
        actor.set_actor_label("Source_"+side.title()+"_"+tag)


def setup():
    emil_source_playback.stop()
    DATA.mkdir(parents=True,exist_ok=True)
    if not unreal.EditorAssetLibrary.does_asset_exist(ROOT+"/SK_BicepsSource"):
        source = unreal.load_asset(SOURCE+"/Meshes/SKM_Emil_upperBodyMuscles")
        raw = copy_dynamic(source)
        _,parts = raw.split_mesh_by_components(unreal.DynamicMeshPool())
        part = parts[59]
        unreal.GeometryScript_BoneWeights.copy_bones_from_mesh(raw,part)
        isolated,outcome = unreal.GeometryScript_NewAssetUtils.create_new_skeletal_mesh_asset_from_mesh(
            part,source.skeleton,ROOT+"/SK_BicepsSource",unreal.GeometryScriptCreateNewSkeletalMeshAssetOptions(
                materials={"Surface":source.materials[0].material_interface},use_mesh_bone_proportions=True))
        if isolated is None or outcome!=unreal.GeometryScriptOutcomePins.SUCCESS:
            raise RuntimeError("Cannot isolate the unchanged source biceps")
        unreal.EditorAssetLibrary.save_loaded_asset(isolated)
    editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    if editor.get_game_world() is not None:
        raise RuntimeError("End Play before reviewing the source")
    world = editor.get_editor_world()
    if world.get_path_name()!=LEVEL+".L_EmilSourceReview":
        if not unreal.EditorAssetLibrary.does_asset_exist(LEVEL):
            if not unreal.EditorLoadingAndSavingUtils.save_map(world,LEVEL):
                raise RuntimeError("Cannot create the independent source review")
        world = unreal.EditorLoadingAndSavingUtils.load_map(LEVEL)
    subsystem = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    for kind in (unreal.FleshActor,unreal.DeformableSolverActor,unreal.ChaosCacheManager,unreal.SkeletalMeshActor):
        for actor in unreal.GameplayStatics.get_all_actors_of_class(world,kind):
            subsystem.destroy_actor(actor)
    for name,path in (("Bones",SOURCE+"/Meshes/SKM_skeleton_upper_body"),
                      ("Biceps",ROOT+"/SK_BicepsSource"),
                      ("AllMuscles",SOURCE+"/Meshes/SKM_Emil_upperBodyMuscles")):
        actor = subsystem.spawn_actor_from_class(unreal.SkeletalMeshActor,unreal.Vector())
        actor.set_actor_label("Source_"+name)
        actor.set_editor_property("tags",[unreal.Name("SourceReview_"+name)])
        mesh = component(actor)
        mesh.set_skeletal_mesh_asset(unreal.load_asset(path))
        mesh.set_editor_property("set_mesh_deformer",True)
        mesh.set_editor_property("mesh_deformer",None)
        mesh.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
        mesh.set_update_animation_in_editor(True)
        mesh.set_visibility(name!="AllMuscles")
    bone_mesh = unreal.load_asset(SOURCE+"/Meshes/SKM_skeleton_upper_body")
    raw = copy_dynamic(bone_mesh)
    _,info = unreal.GeometryScript_BoneWeights.get_all_bones_info(raw)
    names = {b.index:str(b.name) for b in info}
    if (DATA/"source-contact-candidate.json").exists():
        contact = json.loads((DATA/"source-contact-candidate.json").read_text())
        _,points,_ = raw.get_all_vertex_positions(False)
        points = points.convert_vector_list_to_array()
        contact["bone_vertices"] = []
        for i in contact["bone_triangle"]:
            _,weights,valid = unreal.GeometryScript_BoneWeights.get_vertex_bone_weights(raw,i)
            if not valid:
                raise RuntimeError("Missing original bone skin weights")
            contact["bone_vertices"].append({"position":points[i].to_tuple(),
                "weights":{names[w.bone_index]:w.weight for w in weights if w.weight>0}})
        (DATA/"source-contact-rig.json").write_text(json.dumps(contact,indent=2))
    if not unreal.EditorLoadingAndSavingUtils.save_map(world,LEVEL):
        raise RuntimeError("Cannot save the source-only review")
    return world


def pose(world,request):
    emil_source_playback.stop()
    set_arm(world,request.get("side","right"))
    clip = request.get("clip","reference")
    animation = None if clip=="reference" else unreal.load_asset(SOURCE+"/Animation/"+clip)
    if clip!="reference" and animation is None:
        raise RuntimeError("Original animation not found: "+clip)
    for actor in actors(world).values():
        mesh = component(actor)
        # SetAnimationMode does not reinitialize an existing single-node instance.
        # Recreate it from AnimationData so both the asset and sampled time change.
        mesh.set_animation_mode(unreal.AnimationMode.ANIMATION_BLUEPRINT)
        mesh.override_animation_data(animation,True,request.get("playing",False),float(request.get("time",0.)),1.)
        mesh.set_update_animation_in_editor(True)
        name = str(actor.tags[0])
        if name!="SourceReview_Bones":
            mesh.set_visibility((name=="SourceReview_AllMuscles")==request.get("full_muscles",False))
    viewport = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    viewport.editor_set_game_view(True)
    if request.get("playing",False) and animation is not None:
        emil_source_playback.start([component(a) for a in actors(world).values()],animation,float(request.get("time",0.)))
    return {"clip":clip,"time":request.get("time",0.),"note":"Inspect after the next editor frame"}


def dot(a,b):
    return a.x*b.x+a.y*b.y+a.z*b.z


def cross(a,b):
    return unreal.Vector(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x)


def view(world,request):
    bone = component(actors(world)["SourceReview_Bones"])
    suffix = "r" if arm_side(world)=="right" else "l"
    p = {n:bone.get_socket_transform(n,unreal.RelativeTransformSpace.RTS_COMPONENT).translation
         for n in ("humerus_"+suffix,"ulna_"+suffix,"hand_"+suffix)}
    shoulder,elbow,hand = (p[n+suffix] for n in ("humerus_","ulna_","hand_"))
    up = shoulder-elbow
    up /= up.length()
    right = hand-elbow
    right -= up*dot(right,up)
    right /= right.length()
    front = cross(up,right)
    angle = math.radians(float(request.get("azimuth",90.)))
    # Frame the reach envelope, rather than the current curled hand position.
    center = (shoulder-up*24 if request.get("framing")=="arm" else elbow+up*2)
    eye = center+(right*math.cos(angle)+front*math.sin(angle)+up*.15)*float(request.get("distance",45.))
    camera = unreal.GameplayStatics.get_all_actors_of_class(world,unreal.CameraActor)[0]
    camera.set_actor_location(eye,False,True)
    camera.set_actor_rotation(unreal.MathLibrary.make_rot_from_xz(center-eye,up),False)
    camera.camera_component.set_field_of_view(42. if request.get("framing")=="arm" else 36.)
    for i,light in enumerate(unreal.GameplayStatics.get_all_actors_of_class(world,unreal.DirectionalLight)):
        light.get_component_by_class(unreal.DirectionalLightComponent).set_intensity(6. if i==0 else 0.)
        light.set_actor_rotation(unreal.MathLibrary.find_look_at_rotation(eye,center),False)
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).pilot_level_actor(camera)
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_invalidate_viewports()
    unreal.SystemLibrary.execute_console_command(world,"showflag.grid 0")
    unreal.SystemLibrary.execute_console_command(world,"showflag.billboard 0")
    return {"camera":eye.to_tuple(),"focus":center.to_tuple()}


def skinned_point(mesh,point,weights):
    modifier = unreal.SkeletonModifier()
    modifier.set_skeletal_mesh(mesh.get_skinned_asset())
    result = unreal.Vector()
    for name,weight in weights.items():
        if weight<=0:
            continue
        reference = modifier.get_bone_transform(name,True)
        current = mesh.get_socket_transform(name,unreal.RelativeTransformSpace.RTS_COMPONENT)
        local = unreal.MathLibrary.inverse_transform_location(reference,unreal.Vector(*point))
        result += unreal.MathLibrary.transform_location(current,local)*weight
    return result


def triangle_closest(p,a,b,c):
    ab,ac = b-a,c-a
    n = cross(ab,ac)
    projection = p-n*(dot(p-a,n)/dot(n,n))
    d00,d01,d11 = dot(ab,ab),dot(ab,ac),dot(ac,ac)
    d20,d21 = dot(projection-a,ab),dot(projection-a,ac)
    denominator = d00*d11-d01*d01
    u,v = (d11*d20-d01*d21)/denominator,(d00*d21-d01*d20)/denominator
    if u>=0 and v>=0 and u+v<=1:
        return projection
    candidates = []
    for x,y in ((a,b),(b,c),(c,a)):
        edge = y-x
        t = max(0.,min(1.,dot(p-x,edge)/dot(edge,edge)))
        candidates.append(x+edge*t)
    return min(candidates,key=lambda q:(q-p).length())


def audit(world,kind="biceps"):
    """Compare the saved isolated asset back to the original component, after asset creation."""
    from emil_source_arm import PARTS
    source = copy_dynamic(unreal.load_asset(SOURCE+"/Meshes/"+(
        "SKM_skeleton_upper_body" if kind=="bones" else "SKM_Emil_upperBodyMuscles")))
    _,parts = source.split_mesh_by_components(unreal.DynamicMeshPool())
    original = unreal.DynamicMesh()
    unreal.GeometryScript_BoneWeights.copy_bones_from_mesh(source,original)
    original.mesh_create_bone_weights()
    for index in PARTS[arm_side(world)][kind]:
        unreal.GeometryScript_BoneWeights.copy_bones_from_mesh(source,parts[index])
        original.append_mesh(parts[index],unreal.Transform())
    tag = {"biceps":"Biceps","bones":"Bones","muscles":"AllMuscles"}[kind]
    derived = copy_dynamic(component(actors(world)["SourceReview_"+tag]).get_skinned_asset())
    def extract(mesh):
        mesh.compact_mesh()
        _,positions,_ = mesh.get_all_vertex_positions(False)
        positions = positions.convert_vector_list_to_array()
        _,info = unreal.GeometryScript_BoneWeights.get_all_bones_info(mesh)
        names = {b.index:str(b.name) for b in info}
        keys = [tuple(round(c,5) for c in p.to_tuple()) for p in positions]
        weights = {}
        for i,key in enumerate(keys):
            _,values,valid = unreal.GeometryScript_BoneWeights.get_vertex_bone_weights(mesh,i)
            if not valid:
                raise RuntimeError("Missing saved skin weights")
            weights.setdefault(key,[]).append({names[v.bone_index]:v.weight for v in values if v.weight>0})
        _,triangles,_ = mesh.get_all_triangle_indices(False)
        attributes = {}
        for i,triangle in enumerate(triangles.convert_triangle_list_to_array()):
            ids = triangle.to_tuple()
            uv = unreal.GeometryScript_MeshQueries.get_triangle_u_vs(mesh,0,i)
            normals = unreal.GeometryScript_MeshQueries.get_triangle_normals(mesh,i)
            colors = unreal.GeometryScript_MeshQueries.get_triangle_vertex_colors(mesh,i)
            corners = {}
            for j,index in enumerate(ids):
                corners[keys[index]] = {"uv":uv[-4+j].to_tuple() if uv[-1] else None,
                    "normal":normals[-4+j].to_tuple() if normals[-1] else None,
                    "color":colors[-4+j].to_tuple() if colors[-1] else None}
            attributes[tuple(sorted(corners))] = corners
        return weights,attributes
    a,ta = extract(original)
    b,tb = extract(derived)
    result = {"source_vertices":original.get_vertex_count(),"derived_vertices":derived.get_vertex_count(),
        "unique_source_positions":len(a),"unique_derived_positions":len(b),"source_triangles":len(ta),
        "derived_triangles":len(tb),"positions_match_1e5_cm":set(a)==set(b),"triangles_match":set(ta)==set(tb)}
    result["vertex_x_range_cm"] = [min(p[0] for p in b),max(p[0] for p in b)]
    result["influencing_bones"] = sorted({n for group in b.values() for weights in group for n in weights})
    result["duplicate_vertex_counts_match"] = all(len(a[k])==len(b[k]) for k in set(a)&set(b))
    weight_differences = []
    for k in set(a)&set(b):
        x = sorted(a[k],key=lambda w:tuple(sorted(w.items())))
        y = sorted(b[k],key=lambda w:tuple(sorted(w.items())))
        for u,v in zip(x,y):
            weight_differences.extend(abs(u.get(n,0)-v.get(n,0)) for n in set(u)|set(v))
    result["max_saved_weight_difference"] = max(weight_differences)
    for field in ("uv","normal","color"):
        differences = []
        missing = 0
        for key in set(ta)&set(tb):
            for point in key:
                x,y = ta[key][point][field],tb[key][point][field]
                if x is None or y is None:
                    missing += 1
                else:
                    differences.append(max(abs(u-v) for u,v in zip(x,y)))
        result[field] = {"max_component_difference":max(differences,default=None),"missing_corners":missing}
    (DATA/("saved-source-"+arm_side(world)+"-"+kind+"-audit.json")).write_text(json.dumps(result,indent=2))
    return result


def inspect(world):
    selected = actors(world)
    bone = component(selected["SourceReview_Bones"])
    biceps = component(selected["SourceReview_Biceps"])
    original_muscles = component(selected["SourceReview_AllMuscles"])
    candidate = {"scope":"No local geometric contact candidate has been selected"}
    side = arm_side(world)
    suffix = "r" if side=="right" else "l"
    if side=="left" and (DATA/"source-contact-rig.json").exists():
        contact = json.loads((DATA/"source-contact-rig.json").read_text())
        point = skinned_point(biceps,contact["biceps_point"],contact["biceps_weights"])
        original_point = skinned_point(original_muscles,contact["biceps_point"],contact["biceps_weights"])
        triangle = [skinned_point(bone,v["position"],v["weights"]) for v in contact["bone_vertices"]]
        closest = triangle_closest(point,*triangle)
        candidate = {"scope":"geometric contact candidate, not an anatomical footprint annotation",
             "biceps_point":point.to_tuple(),"bone_point":closest.to_tuple(),"gap_cm":(point-closest).length(),
             "isolated_vs_original_skinning_cm":(point-original_point).length(),
             "bone_triangle_weights":[v["weights"] for v in contact["bone_vertices"]]}
    positions = {n:bone.get_socket_transform(n,unreal.RelativeTransformSpace.RTS_COMPONENT).translation
                 for n in ("humerus_"+suffix,"ulna_"+suffix,"hand_"+suffix)}
    shoulder,elbow,hand = (positions[n+suffix] for n in ("humerus_","ulna_","hand_"))
    upper,lower = shoulder-elbow,hand-elbow
    flexion = 180-math.degrees(math.acos(max(-1.,min(1.,dot(upper,lower)/(upper.length()*lower.length())))))
    material = unreal.load_asset(SOURCE+"/Materials/M_Emil_MSS_Msl_Top1")
    deformations = {"world_position_offset":str(unreal.MaterialEditingLibrary.get_material_property_input_node(
        material,unreal.MaterialProperty.MP_WORLD_POSITION_OFFSET))}
    return {"world":world.get_path_name(),"side":side,"elbow_flexion_degrees":flexion,
        "flesh_actors":len(unreal.GameplayStatics.get_all_actors_of_class(world,unreal.FleshActor)),
        "solver_actors":len(unreal.GameplayStatics.get_all_actors_of_class(world,unreal.DeformableSolverActor)),
        "meshes":{n:{"asset":component(a).get_skinned_asset().get_path_name(),"bones":component(a).get_num_bones(),
                     "animation_time":component(a).get_position(),"visible":component(a).is_visible(),
                     "mesh_deformer":str(component(a).get_mesh_deformer_instance())} for n,a in selected.items()},
        "candidate_contact":candidate,
        "source_materials":[str(m.material_interface) for m in original_muscles.get_skinned_asset().materials],
        "material_offsets":deformations,
        "bone_poses":{n:{"p":bone.get_socket_transform(n,unreal.RelativeTransformSpace.RTS_COMPONENT).translation.to_tuple(),
                           "scale":bone.get_socket_transform(n,unreal.RelativeTransformSpace.RTS_COMPONENT).scale3d.to_tuple()}
                      for n in ("humerus_"+suffix,"ulna_"+suffix,"hand_"+suffix,"ulna_"+suffix+"_twist_00")}}


action = REQUEST.get("action","inspect")
world = setup() if action=="setup" else unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
if world is None or not world.get_path_name().startswith(LEVEL+"."):
    raise RuntimeError("Open the source-only review before inspecting geometry")
if action in ("setup","pose"):
    RESULT = pose(world,REQUEST)
elif action=="view":
    RESULT = view(world,REQUEST)
elif action=="audit":
    RESULT = audit(world,REQUEST.get("kind","biceps"))
elif action=="save":
    subsystem = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    for actor in unreal.GameplayStatics.get_all_actors_of_class(world,unreal.TextRenderActor):
        subsystem.destroy_actor(actor)
    if not unreal.EditorLoadingAndSavingUtils.save_map(world,LEVEL):
        raise RuntimeError("Cannot save the source review")
    RESULT = inspect(world)
else:
    RESULT = inspect(world)
unreal.SystemLibrary.collect_garbage()
