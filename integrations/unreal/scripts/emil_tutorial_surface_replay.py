"""Render exact held native checkpoints with no FEM or ML inference."""

import hashlib
import importlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import unreal

import emil_tutorial as tutorial
import emil_tutorial_cache as cache
from emil_tutorial_aligned import DATA, ROOT, write
from emil_tutorial_aligned_preview import review_light
from emil_tutorial_diagnostics import animation_compatible

CASES = {"Bulk049":"bulk-049", "SourceGuided":"source-guided",
         "SourceGuidedRest":"source-guided-rest", "SourceGuidedRest03":"source-guided-rest-03",
         "SourceGuidedNeo":"source-guided-neo", "SourceGuidedNeo03":"source-guided-neo-03",
         "SourceGuidedFree":"source-guided-free", "SourceGuidedFree049":"source-guided-free-049",
         "VectorRestNeo":"vector-rest-neo", "PaintedAttachments049":"painted-attachments-049",
         "PaintedBicepsActive":"painted-biceps-active", "PaintedBicepsSOR19":"painted-biceps-sor19",
         "PaintedBicepsBatch":"painted-biceps-batch", "PaintedBicepsDeep":"painted-biceps-deep"}
DEFORMER = ROOT+"/RendererV5/DG_FleshSurfaceV5"
MUSCLE_DEFORMER = ROOT+"/RendererV5/DG_MuscleSurfaceV5"
REFERENCE_TAG = "MyoSurfaceReferenceV5"


def reference_surface(world, directory, output, flesh_record, render_root):
    """Independent full-frame surface from the same unmodified native particles.

    White silhouettes test GPU positions without involving normals or lighting.
    Quantize binding weights/offsets as the native half GPU buffers do.
    """
    sys.path.insert(0,str(DATA.parents[4]))
    from scripts.analyze_emil_surface_bindings import extract_bindings
    from scripts.emil_surface_embedding import embedded_surface
    extract_bindings(Path(flesh_record["path"]),576064,output)
    with np.load(output/"native-fat-bindings.npz") as archive:
        parents = archive["parents"]
        weights = archive["weights"].astype(float)
        offsets = archive["offsets"].astype(float)
        mask = archive["mask"]
    if not np.all(mask==1):
        raise RuntimeError("The silhouette reference expects fully bound Fat vertices")
    with np.load(directory/"native-particles.npz") as archive:
        rest,positions = archive["rest"],archive["positions"]
    with np.load(DATA/"attachments-bound/native-fat-render.npz") as archive:
        render,faces = archive["points"],archive["faces"]
    geometry = json.loads((output/"coupled.json").read_text())["native_audit"]["geometries"]
    first = sum(g["VertexCount"] for g in geometry[:-1])
    last = first+geometry[-1]["VertexCount"]
    if not ((parents==-1) | ((parents>=first)&(parents<last))).all():
        raise RuntimeError("The GPU reference has a parent outside the Fat volume")
    rest_error = np.linalg.norm(embedded_surface(rest.astype(float),rest.astype(float),parents,weights,offsets)-render,axis=1).max()
    if rest_error>5e-5:
        raise RuntimeError("The GPU reference does not reconstruct the exact native render mesh")
    weights = weights.astype(np.float16).astype(float)
    offsets = offsets.astype(np.float16).astype(float)
    _,unique,inverse = np.unique(render,axis=0,return_index=True,return_inverse=True)
    surfaces = []
    for points in positions:
        full = embedded_surface(rest.astype(float),points.astype(float),parents,weights,offsets)
        compact = full[unique]
        if not np.allclose(compact[inverse],full,rtol=0,atol=1e-6):
            raise RuntimeError("Coincident render seams have different deformed positions")
        surfaces.append(compact)
    np.savez_compressed(output/"surface-reference.npz",positions=np.asarray(surfaces,dtype=np.float32),faces=inverse[faces])
    muscle_reference=False
    repair_directory=DATA/"renderer-v5/muscles-own-volume-v2"
    if (repair_directory/"repair.json").exists():
        repair=json.loads((repair_directory/"repair.json").read_text())
        with np.load(directory/"native-particles.npz") as archive:
            cells=archive["tet"]
        digest=lambda array:hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
        if digest(rest)==repair["rest_sha256"] and digest(cells)==repair["tetrahedra_sha256"]:
            arrays=output/"muscles-native-arrays";arrays.mkdir(exist_ok=True)
            extract_bindings(Path(flesh_record["path"]),repair["render_vertices"],arrays)
            with np.load(arrays/"native-fat-bindings.npz") as archive:
                original={k:archive[k] for k in ("parents","weights","offsets")}
            if any(digest(original[k])!=repair["original_"+k+"_sha256"] for k in original):
                raise RuntimeError("The original muscle binding table differs from the verified repair")
            with np.load(repair["bindings_npz"]) as archive:
                mp,mw,mo,selected=[archive[k] for k in ("parents","weights","offsets","selected")]
            # Native buffers are half; generated own-volume exceptions are
            # float constants in the private muscle shader.
            qw=mw.astype(np.float16).astype(float);qo=mo.astype(np.float16).astype(float)
            qw[selected],qo[selected]=mw[selected],mo[selected]
            with np.load(repair["render_npz"]) as archive:muscle_faces=archive["faces"]
            mpositions=[embedded_surface(rest.astype(float),p.astype(float),mp,qw,qo) for p in positions]
            np.savez_compressed(output/"muscles-surface-reference.npz",positions=np.asarray(mpositions,dtype=np.float32),faces=muscle_faces)
            muscle_reference=True
    material = unreal.load_asset(render_root+"/M_WhiteSurfaceReference")
    if material is None:
        material = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
            "M_WhiteSurfaceReference",render_root,unreal.Material,unreal.MaterialFactoryNew())
        material.set_editor_property("shading_model",unreal.MaterialShadingModel.MSM_UNLIT)
        material.set_editor_property("two_sided",True)
        material.set_editor_property("used_with_skeletal_mesh",True)
        material.set_editor_property("used_with_mesh_deformer",True)
        color = unreal.MaterialEditingLibrary.create_material_expression(material,unreal.MaterialExpressionConstant3Vector)
        color.set_editor_property("constant",unreal.LinearColor(1.,1.,1.,1.))
        unreal.MaterialEditingLibrary.connect_material_property(color,"",unreal.MaterialProperty.MP_EMISSIVE_COLOR)
        unreal.MaterialEditingLibrary.recompile_material(material)
        unreal.EditorAssetLibrary.save_loaded_asset(material,only_if_is_dirty=False)
    actor = unreal.get_editor_subsystem(unreal.EditorActorSubsystem).spawn_actor_from_class(unreal.Actor,unreal.Vector())
    actor.tags = [unreal.Name(REFERENCE_TAG)]
    return {"native_particles_modified":False,"render_vertices":len(render),"welded_vertices":len(unique),
            "half_binding_buffers":True,"native_states":len(surfaces),"rest_max_error_cm":float(rest_error),
            "all_parents_in_fat":True,"muscles_own_volume_reference":muscle_reference,
            "purpose":"GPU position silhouette control only"}


def deformer_for(role,output):
    if role=="Muscles" and (output/"muscles-surface-reference.npz").exists():
        info=json.loads((DATA/"renderer-v5/muscles-own-volume-v2/deformer.json").read_text())
        from emil_tutorial_interactive_assets import file_record
        mesh=unreal.load_asset("/Game/Generated/EmilTutorialRight/SK_RightMusclesClosed")
        if file_record(mesh)!=info["source_mesh_record"]:
            raise RuntimeError("The muscle shader constants no longer match their source mesh")
        return MUSCLE_DEFORMER
    return DEFORMER


def locations(request):
    case = request.get("case","SourceGuidedRest")
    if case not in CASES:
        raise RuntimeError("Not an owned native surface checkpoint")
    directory = DATA/"attachments-v5"/CASES[case]
    report = json.loads((directory/"dataset/report.json").read_text())
    manifest = json.loads((directory/"cache.json").read_text())
    root = ROOT+"/AttachmentsV5/"+case
    output = DATA/"renderer-v5"/CASES[case]
    render_root = ROOT+"/RendererV5/"+case
    return directory,report,manifest,root,output,render_root


def held_usd(manifest, root, index):
    """Two identical held samples copied from one proven native equilibrium."""
    unreal.load_module("ChaosCachingUSD")
    from pxr import Usd,Tf
    Tf.Type.FindByName("UEUsdGeomTetMesh")
    source = Path(manifest["training_usd"]["usd_path"])
    content = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_content_dir()))
    relative = root+f"/Cache/USDHold{index:03d}"
    # The native adapter locates the stream by the recorded component filename,
    # not the derived training USD's generic filename.
    destination = content/relative[6:]/Path(manifest["native_recording"]["usd_path"]).name
    if destination.exists():
        return relative
    destination.parent.mkdir(parents=True,exist_ok=True)
    original = hashlib.sha256(source.read_bytes()).hexdigest()
    stage = Usd.Stage.Open(str(source))
    stage.GetRootLayer().Export(str(destination))
    held = Usd.Stage.Open(str(destination))
    modified = []
    for prim in held.Traverse():
        for attr in prim.GetAttributes():
            times = attr.GetTimeSamples()
            if not times:
                continue
            value = attr.Get(times[index])
            for time in times:
                attr.ClearAtTime(time)
            attr.Set(value,1/30)
            attr.Set(value,30.)
            modified.append(str(attr.GetPath()))
    held.SetStartTimeCode(1/30); held.SetEndTimeCode(30.)
    held.GetRootLayer().Save()
    if hashlib.sha256(source.read_bytes()).hexdigest()!=original:
        raise RuntimeError("The source native checkpoint changed")
    destination.with_suffix(".view.json").write_text(json.dumps({
        "source":str(source),"source_sha256":original,"native_state_index":index,
        "purpose":"Held diagnostic view only, no new deformation or training labels",
        "held_native_attributes":modified},indent=2),encoding="utf-8")
    return relative


def prepare(request):
    directory,report,manifest,root,output,render_root = locations(request)
    editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    if editor.get_game_world() or not report.get("finished") or not report.get("ok"):
        raise RuntimeError("Only render completed native equilibria outside recording PIE")
    import emil_tutorial_fat_binding_probe as bindings
    bindings = importlib.reload(bindings)
    info = bindings.prepare(directory,render_root,output)
    level = render_root+"/L_SurfaceReplay"
    if unreal.EditorAssetLibrary.does_asset_exist(level):
        world = unreal.EditorLoadingAndSavingUtils.load_map(level)
        actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
        for actor in unreal.GameplayStatics.get_all_actors_of_class(world,unreal.Actor):
            if REFERENCE_TAG in map(str,actor.tags):
                actors.destroy_actor(actor)
    else:
        world = unreal.EditorLoadingAndSavingUtils.load_map(root+"/L_NativeGeometryProbe")
        if not unreal.EditorLoadingAndSavingUtils.save_map(world,level):
            raise RuntimeError("Cannot save the private cached renderer map")
    world = unreal.EditorLoadingAndSavingUtils.load_map(level)
    reference = reference_surface(world,directory,output,info["flesh_record"],render_root)
    write(output,"surface-reference.json",reference)
    arm = tutorial.actors(world)
    arm.get_editor_property("flesh_component").set_rest_collection(unreal.load_asset(info["flesh"]))
    manager = cache.prepare_playback(world,arm,root,streaming=False)
    observed = list(manager.get_editor_property("observed_components"))
    observed[0].set_editor_property("usd_cache_directory",unreal.DirectoryPath(held_usd(manifest,root,0)))
    manager.set_editor_property("observed_components",observed)
    solver = unreal.GameplayStatics.get_all_actors_of_class(world,unreal.DeformableSolverActor)[0].get_editor_property("solver_component")
    solver.set_component_tick_enabled(False)
    timing = solver.get_editor_property("solver_timing")
    timing.set_editor_property("num_sub_steps",1); timing.set_editor_property("num_solver_iterations",1)
    solver.set_editor_property("solver_timing",timing)
    constraints = solver.get_editor_property("solver_constraints")
    constraints.set_editor_property("enable_position_targets",False)
    constraints.set_editor_property("enable_kinematics",False)
    corotated = constraints.get_editor_property("corotated_constraints")
    corotated.set_editor_property("enable_corotated_constraint",False)
    constraints.set_editor_property("corotated_constraints",corotated)
    gs = constraints.get_editor_property("gauss_seidel_constraints")
    gs.set_editor_property("use_gauss_seidel_constraints",False)
    constraints.set_editor_property("gauss_seidel_constraints",gs)
    solver.set_editor_property("solver_constraints",constraints)
    activation = solver.get_editor_property("solver_muscle_activation")
    activation.set_editor_property("do_muscle_activation",False)
    solver.set_editor_property("solver_muscle_activation",activation)
    for name,mesh in tutorial.meshes(arm).items():
        mesh.override_animation_data(unreal.load_asset(report["animation"]),False,False,0.,1.)
        if name!="Bones":
            mesh.call_method("SetMeshDeformer",(unreal.load_asset(deformer_for(name,output)),))
    unreal.EditorLoadingAndSavingUtils.save_map(world,level)
    unreal.SystemLibrary.collect_garbage()
    if request.get("start",True):
        unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_play_simulate()
    return {"submitted":True,"case":request.get("case","SourceGuidedRest"),"fem_enabled":False,"cache_only":True}


def play(request):
    _,_,_,_,_,render_root = locations(request)
    editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    if editor.get_game_world():
        raise RuntimeError("An existing PIE world must be ended first")
    unreal.EditorLoadingAndSavingUtils.load_map(render_root+"/L_SurfaceReplay")
    unreal.SystemLibrary.collect_garbage()
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_play_simulate()
    return {"submitted":True,"fem_enabled":False,"cache_only":True}


def control(request):
    pending = getattr(tutorial,"SURFACE_REPLAY_CAPTURE",None)
    if request.get("action")=="capture_status":
        if pending is None:
            raise RuntimeError("No owned diagnostic screenshot task")
        return {"done":pending["task"].is_task_done(),"capture":pending["path"]}
    if pending and not pending["task"].is_task_done():
        raise RuntimeError("Wait for the previous diagnostic capture before changing its view")
    directory,report,manifest,root,output,render_root = locations(request)
    editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    world = editor.get_game_world()
    if world is None:
        raise RuntimeError("No cached renderer PIE world")
    index = int(request.get("index",len(report["states"])-1))
    state = report["states"][index]
    arm = tutorial.actors(world); meshes = tutorial.meshes(arm)
    body = arm.get_editor_property("flesh_component")
    solver = unreal.GameplayStatics.get_all_actors_of_class(world,unreal.DeformableSolverActor)[0].get_editor_property("solver_component")
    action = request.get("action","inspect")
    if action=="seek":
        solver.set_component_tick_enabled(False)
        if not animation_compatible(body,meshes["Bones"]):
            raise RuntimeError("The replay driver is incompatible")
        for name,mesh in meshes.items():
            mesh.override_animation_data(unreal.load_asset(report["animation"]),False,False,index/30.,1.)
            # OverrideAnimationData updates serialized defaults; an existing
            # SingleNodeInstance also needs its live playback position set.
            mesh.set_position(index/30.,False)
            mesh.remove_tick_prerequisite_component(body)
            solver.add_tick_prerequisite_component(mesh)
        body.add_tick_prerequisite_component(solver)
        manager = cache._managers(world,cache.PLAYBACK_TAG)[0]
        manager.stop()
        observed = list(manager.get_editor_property("observed_components"))
        observed[0].set_editor_property("usd_cache_directory",unreal.DirectoryPath(held_usd(manifest,root,index)))
        manager.set_editor_property("observed_components",observed)
        manager.set_editor_property("cache_mode",unreal.CacheMode.PLAY)
        unreal.SystemLibrary.execute_console_command(world,"p.Chaos.DebugDraw.Deformable.SimulationMesh 1")
        manager.start(.1)
        solver.set_component_tick_enabled(True)
        return {"index":index,"native_angle_deg":state["angle_deg"],"held_cache_only":True,"fem_enabled":False}
    if action=="inspect":
        actual = [p.to_tuple() for p in unreal.ProceduralMeshLibrary.get_section_from_procedural_mesh(body.get_editor_property("mesh"),0)[0]]
        expected = json.loads(Path(state["boundary_file"]).read_text())
        error = max(math.dist(a,b) for a,b in zip(actual,expected)) if len(actual)==len(expected) else None
        joints = {name:meshes["Bones"].get_socket_transform(name,unreal.RelativeTransformSpace.RTS_COMPONENT).translation.to_tuple()
                  for name in state["joints_cm"]}
        bone_error = max(math.dist(point,state["joints_cm"][name]) for name,point in joints.items())
        up = np.subtract(joints["ulna_r"],joints["humerus_r"])
        low = np.subtract(joints["hand_r"],joints["ulna_r"])
        angle = math.degrees(math.acos(float(np.clip(up@low/(np.linalg.norm(up)*np.linalg.norm(low)),-1.,1.))))
        held = error is not None and error<.0005 and bone_error<.005 and abs(angle-state["angle_deg"])<.01
        if held:
            solver.set_component_tick_enabled(False)
        return write(output,f"particle-proof-{index:03d}.json",{
            "index":index,"corners":len(actual),"maximum_native_particle_error_cm":error,
            "maximum_native_bone_error_cm":bone_error,"actual_angle_deg":angle,
            "held":held,"fem_enabled":False,"ml_used":False})
    if action!="capture" or solver.is_component_tick_enabled():
        raise RuntimeError("Freeze and verify the exact native particle state before capturing")
    proof = json.loads((output/f"particle-proof-{index:03d}.json").read_text())
    if not proof["held"]:
        raise RuntimeError("Native particle proof failed")
    current_bone_error = max(math.dist(
        meshes["Bones"].get_socket_transform(name,unreal.RelativeTransformSpace.RTS_COMPONENT).translation.to_tuple(),point)
        for name,point in state["joints_cm"].items())
    manager = cache._managers(world,cache.PLAYBACK_TAG)[0]
    expected_cache = root+f"/Cache/USDHold{index:03d}"
    current_cache = manager.get_editor_property("observed_components")[0].get_editor_property("usd_cache_directory").path
    if current_bone_error>=.005 or current_cache!=expected_cache:
        raise RuntimeError("The live bones/cache are not the requested frozen native state")
    view = request.get("view","fat")
    tutorial.layer(arm,view)
    if request.get("isolate",True):
        for name,mesh in meshes.items():
            mesh.set_visibility(name==view.title() or name=="Bones" and view=="muscles")
    body.get_editor_property("mesh").set_visibility(False)
    renderer = request.get("renderer","gpu")
    target=meshes[view.title()]
    white=request.get("white",False) or renderer=="reference"
    # Remove temporal jitter from the paired position-only silhouette control.
    unreal.SystemLibrary.execute_console_command(world,"r.AntiAliasingMethod "+("0" if request.get("white",False) or renderer=="reference" else "1"))
    unreal.SystemLibrary.execute_console_command(world,"r.ScreenPercentage 100")
    unreal.SystemLibrary.execute_console_command(world,"r.DynamicRes.OperationMode 0")
    if renderer not in ("gpu","reference","stock") or renderer!="gpu" and view not in ("fat","muscles"):
        raise RuntimeError("Reference/stock controls are available for Fat/Muscles")
    if white:meshes["Bones"].set_visibility(False)
    expected_deformer = unreal.load_asset("/ChaosFlesh/Deformers/DG_FleshDeformer" if renderer=="stock" else deformer_for(view.title(),output))
    if target.get_editor_property("mesh_deformer") != expected_deformer:
        target.call_method("SetMeshDeformer",(expected_deformer,))
    reference_actor = next(a for a in unreal.GameplayStatics.get_all_actors_of_class(world,unreal.Actor)
                           if REFERENCE_TAG in map(str,a.tags))
    reference = reference_actor.get_component_by_class(unreal.ProceduralMeshComponent)
    if reference is not None:reference.set_visibility(False)
    if renderer=="reference":
        if reference is None:
            reference = reference_actor.call_method("AddComponentByClass",(unreal.ProceduralMeshComponent,False,unreal.Transform(),False))
            tutorial.SURFACE_REPLAY_REFERENCE_ROLE = None
        file="surface-reference.npz" if view=="fat" else "muscles-surface-reference.npz"
        with np.load(output/file) as archive:points,faces=archive["positions"][index],archive["faces"]
        if reference.get_num_sections()==0 or getattr(tutorial,"SURFACE_REPLAY_REFERENCE_ROLE",None)!=view:
            reference.create_mesh_section_linear_color(0,[unreal.Vector(*p) for p in points.tolist()],
                faces.ravel().tolist(),[],[],[],[],[],[],[],False,False)
            # Editing a UCS component property can reconstruct its actor and
            # destroy this runtime component. The role is diagnostic state.
            tutorial.SURFACE_REPLAY_REFERENCE_ROLE = view
            reference.set_material(0,unreal.load_asset(render_root+"/M_WhiteSurfaceReference"))
            reference.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
        else:
            reference.update_mesh_section_linear_color(0,[unreal.Vector(*p) for p in points.tolist()],[],[],[],[],[],[],[],False)
        reference.set_world_transform(target.get_world_transform(),False,True)
        reference.set_visibility(True)
        target.set_visibility(False)
    elif white:
        material = unreal.load_asset(render_root+"/M_WhiteSurfaceReference")
        for slot in range(target.get_num_materials()):target.set_material(slot,material)
    else:
        original = target.get_skinned_asset().get_editor_property("materials")
        for slot,material_slot in enumerate(original):
            target.set_material(slot,material_slot.get_editor_property("material_interface"))
    unreal.SystemLibrary.execute_console_command(world,"p.Chaos.DebugDraw.Deformable.SimulationMesh 0")
    joints = {name:unreal.Vector(*p) for name,p in state["joints_cm"].items()}
    up = joints["humerus_r"]-joints["ulna_r"]; up /= up.length()
    side = joints["hand_r"]-joints["ulna_r"]
    side -= up*(side.x*up.x+side.y*up.y+side.z*up.z); side /= side.length()
    front = unreal.Vector(up.y*side.z-up.z*side.y,up.z*side.x-up.x*side.z,up.x*side.y-up.y*side.x)
    yaw = math.radians(float(request.get("yaw",90.)))
    center = joints["ulna_r"]+up*8.
    eye = center+(front*math.cos(yaw)+side*math.sin(yaw))*110.+up*8.
    camera = unreal.GameplayStatics.get_all_actors_of_class(world,unreal.CameraActor)[0]
    camera.set_actor_location(eye,False,True)
    camera.set_actor_rotation(unreal.MathLibrary.make_rot_from_xz(center-eye,up),False)
    review_light(world,eye,center)
    player = unreal.GameplayStatics.get_player_controller(world,0)
    if player:
        pawn = player.get_controlled_pawn()
        if pawn:
            pawn.set_actor_hidden_in_game(True)
        player.set_view_target_with_blend(camera)
    images = output/"images"; images.mkdir(parents=True,exist_ok=True)
    suffix = "-"+renderer+"-white" if request.get("white",False) or renderer=="reference" else ""
    state_suffix=f"-s{index:03d}" if sum(s["angle_deg"]==state["angle_deg"] for s in report["states"])>1 else ""
    path = images/f"{view}{state_suffix}-{state['angle_deg']:.2f}-{request.get('yaw',90)}{suffix}.png"
    task = unreal.AutomationLibrary.take_high_res_screenshot(1280,720,str(path),camera=camera,delay=.35,force_game_view=True)
    tutorial.SURFACE_REPLAY_CAPTURE = {"task":task,"path":str(path)}
    return {"capture":str(path),"index":index,"native_particles_unchanged":True,"fem_enabled":False,"ml_used":False}


if "REQUEST" in globals():
    action = REQUEST.get("action","inspect")
    RESULT = {"prepare":prepare,"play":play}.get(action,control)(REQUEST)
