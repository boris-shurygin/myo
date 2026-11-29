"""Prepare private uncooked -game maps from the saved native tutorial caches."""

import hashlib
import json
import math
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
BASE = "/Game/Generated/EmilTutorialRight"
ROOT = BASE+"/Standalone"
CONTENT = PROJECT/"integrations/unreal/MyoD1/Content"
DATA = PROJECT/"data/epic/emil/tutorial-right"
REVISION = 1


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def package_file(path, extension=".uasset"):
    package = str(path).split(".",1)[0]
    if not package.startswith("/Game/"):
        raise ValueError("Expected a saved /Game package")
    result = (CONTENT/package[len("/Game/"):]).with_suffix(extension).resolve()
    if not result.is_relative_to(CONTENT.resolve()):
        raise ValueError("Package escaped project Content")
    return result


def fingerprint(path):
    path = Path(path).resolve()
    return {"path":str(path),"sha256":digest(path),"size_bytes":path.stat().st_size}


def manifest_path(mode):
    if mode not in ("lift","curves"):
        raise ValueError("Choose lift or curves")
    return DATA/("standalone-"+mode+".json")


def _write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2),encoding="utf-8")
    temporary.replace(path)


def _finish_compression(animation):
    """Wait through public native animation APIs; COMPRESSED must never fall back to raw."""
    import ctypes
    from emil_tutorial_ml import _NativeTrainingAPI
    api = _NativeTrainingAPI()  # Editor preparation only; never imported by the -game viewer.
    api.dlls["engine"] = ctypes.PyDLL(str(Path(api.dlls["core"]._name).with_name("UnrealEditor-Engine.dll")))
    wait = api._function("engine","?WaitOnExistingCompression@UAnimSequence@@QEAAX_N@Z",
                         None,[ctypes.c_void_p,ctypes.c_bool])
    valid = api._function("engine","?IsCompressedDataValid@UAnimSequence@@QEBA_NXZ",
                          ctypes.c_bool,[ctypes.c_void_p])
    cache = api._function("engine","?CacheDerivedDataForCurrentPlatform@UAnimSequence@@QEAAXXZ",
                          None,[ctypes.c_void_p])
    pointer = api.pointer(animation)
    wait(pointer,True)
    if animation.get_path_name().startswith(ROOT+"/"):
        clear = api._function("engine","?ClearAllCachedCookedPlatformData@UAnimSequence@@UEAAXXZ",
                              None,[ctypes.c_void_p])
        clear(pointer)  # Only our unused derived clip; never clear source assets.
    # Re-evaluate the CURRENT platform/settings DDC key even if older compressed
    # data was valid. A settings change must not silently keep the prior codec.
    cache(pointer)
    wait(pointer,True)
    if not valid(pointer):
        raise RuntimeError("Native compressed animation data is unavailable: "+animation.get_path_name())


def _pose_values(animation,mesh,times,source_raw=False):
    """Read native authored or compressed bone/curve values without editing them."""
    import unreal
    if not hasattr(unreal,"AnimPoseExtensions") or not hasattr(unreal,"AnimationLibrary"):
        unreal.load_module("AnimationBlueprintLibrary")
    _finish_compression(animation)
    modifier = unreal.SkeletonModifier()
    if not modifier.set_skeletal_mesh(mesh):
        raise RuntimeError("Cannot inspect the original reference skeleton")
    names = list(modifier.get_all_bone_names())
    if len(names)!=87:
        raise RuntimeError("The native source must retain all87 reference bones")
    options = unreal.AnimPoseEvaluationOptions(optional_skeletal_mesh=mesh,evaluate_curves=True,
        evaluation_type=unreal.AnimDataEvalType.RAW if source_raw else unreal.AnimDataEvalType.COMPRESSED,
        incorporate_root_motion_into_pose=False)
    records = []
    curves = list(unreal.AnimationLibrary.get_animation_curve_names(animation,unreal.RawCurveTrackTypes.RCT_FLOAT))
    for sample_time in times:
        pose = unreal.AnimPoseExtensions.get_anim_pose_at_time(animation,sample_time,options)
        if set(map(str,pose.get_bone_names()))!=set(map(str,names)):
            raise RuntimeError("Native source animation did not evaluate the full87-bone pose")
        values = {}
        for name in names:
            transform = pose.get_bone_pose(name,unreal.AnimPoseSpaces.LOCAL)
            values[str(name)] = {"translation_cm":list(transform.translation.to_tuple()),
                "rotation_xyzw":list(transform.rotation.to_tuple()),"scale":list(transform.scale3d.to_tuple())}
            if any(not math.isfinite(v) for group in values[str(name)].values() for v in group):
                raise RuntimeError("Nonfinite native source bone pose")
        curve_values = {str(n):float(pose.get_curve_weight(n)) for n in curves}
        if any(not math.isfinite(value) for value in curve_values.values()):
            raise RuntimeError("Nonfinite native source animation curve")
        records.append({"bones":values,"curves":curve_values})
    return names,records


def _lossless_bone_settings():
    """Use official full-precision ACL and bypass near-constant-track preprocessing."""
    import unreal
    path = ROOT+"/BCS_RightLiftLosslessV3"
    codec_path = "/Script/ACLPlugin.AnimBoneCompressionCodec_ACLCustom"
    codec_class = unreal.load_class(None,codec_path)
    if codec_class is None:
        raise RuntimeError("The installed full-precision ACL codec is unavailable")
    from emil_tutorial_ml import _NativeTrainingAPI
    native = _NativeTrainingAPI()
    formats = {"RotationFormat":"ACLRF_Quat_128","TranslationFormat":"ACLVF_Vector3_96","ScaleFormat":"ACLVF_Vector3_96"}
    settings = unreal.load_asset(path)
    if settings is None or not package_file(path).is_file():
        # An interrupted creation may leave only our unsaved object in memory.
        if settings is None:
            settings = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
                "BCS_RightLiftLosslessV3",ROOT,unreal.AnimBoneCompressionSettings,
                unreal.AnimBoneCompressionSettingsFactory())
        codec = unreal.find_object(settings,"Lossless") or unreal.new_object(codec_class,outer=settings,name="Lossless")
        for name,value in formats.items():
            if not native.import_property(codec,name,value):
                raise RuntimeError("Cannot set the native full-precision ACL format: "+name)
        if not native.import_property(codec,"ErrorThreshold","0"):
            raise RuntimeError("Cannot disable ACL approximation")
        for name in ("KeyframeStrippingProportion","KeyframeStrippingThreshold"):
            if not native.import_property(codec,name,"(Default=0,PerPlatform=())"):
                raise RuntimeError("Cannot disable native keyframe stripping: "+name)
        settings.set_editor_property("codecs",[codec])
        if not unreal.EditorAssetLibrary.save_loaded_asset(settings,only_if_is_dirty=False):
            raise RuntimeError("Cannot save the owned lossless bone codec")
    codecs = list(settings.get_editor_property("codecs"))
    if (len(codecs)!=1 or codecs[0].get_class().get_path_name()!=codec_path
            or any(native.property_text(codecs[0],name)!=value for name,value in formats.items())
            or float(native.property_text(codecs[0],"ErrorThreshold"))!=0.
            or any(float(native.property_text(codecs[0],name+".Default"))!=0.
                for name in ("KeyframeStrippingProportion","KeyframeStrippingThreshold"))):
        raise RuntimeError("The owned lossless compression settings changed")
    return settings


def _unit_quaternion(values):
    length = math.sqrt(sum(value*value for value in values))
    if not math.isfinite(length) or length<1e-12:
        raise RuntimeError("Native animation returned a degenerate quaternion")
    return [value/length for value in values],length


def _lift_clip(source,mesh):
    """Create a private six-second native clip from source0..3 and its exact reverse."""
    import unreal
    path = ROOT+"/A_RightLiftLoopV1"
    provenance = DATA/"standalone-lift-animation.json"
    source_record = fingerprint(package_file(source.get_path_name()))
    existing = unreal.load_asset(path)
    if existing is not None and (provenance.is_file() or package_file(path).is_file()):
        if not provenance.is_file():
            raise RuntimeError("An unverified saved standalone animation already exists")
        report = json.loads(provenance.read_text(encoding="utf-8"))
        if (report.get("source")!=source_record or report.get("revision")!=REVISION
                or report.get("asset")!=existing.get_path_name()
                or report.get("derived")!=fingerprint(package_file(path))):
            raise RuntimeError("Standalone animation provenance changed; use an explicit new revision")
        return existing,report
    names,forward = _pose_values(source,mesh,[i/30 for i in range(91)],source_raw=True)
    _,source_compressed = _pose_values(source,mesh,[i/30 for i in range(91)])
    source_compression_rotation = source_compression_translation = 0.
    for raw,compressed in zip(forward,source_compressed):
        for name,value in raw["bones"].items():
            other = compressed["bones"][name]
            a,_ = _unit_quaternion(value["rotation_xyzw"])
            b,_ = _unit_quaternion(other["rotation_xyzw"])
            source_compression_rotation = max(source_compression_rotation,min(math.dist(a,b),math.dist(a,[-v for v in b])))
            source_compression_translation = max(source_compression_translation,math.dist(value["translation_cm"],other["translation_cm"]))
    records = forward+forward[-2::-1]
    factory = unreal.AnimSequenceFactory()
    factory.set_editor_property("target_skeleton",mesh.skeleton)
    clip = existing or unreal.AssetToolsHelpers.get_asset_tools().create_asset(
        "A_RightLiftLoopV1",ROOT,unreal.AnimSequence,factory)
    if clip is None:
        raise RuntimeError("Cannot create the private native loop animation")
    clip.set_editor_property("bone_compression_settings",_lossless_bone_settings())
    clip.set_editor_property("allow_frame_stripping",False)
    for name in ("curve_compression_settings","enable_root_motion",
                 "root_motion_root_lock","force_root_lock"):
        clip.set_editor_property(name,source.get_editor_property(name))
    controller = clip.get_editor_property("controller")
    controller.open_bracket("Exact original right-arm lift and return",False)
    try:
        controller.remove_all_bone_tracks(False)
        controller.remove_all_curves_of_type(unreal.RawCurveTrackTypes.RCT_FLOAT,False)
        controller.set_frame_rate(unreal.FrameRate(30,1),False)
        controller.set_number_of_frames(unreal.FrameNumber(180),False)
        for name in names:
            values = [row["bones"][str(name)] for row in records]
            if not controller.add_bone_curve(name,False) or not controller.set_bone_track_keys(name,
                    [unreal.Vector(*v["translation_cm"]) for v in values],
                    [unreal.Quat(*v["rotation_xyzw"]) for v in values],
                    [unreal.Vector(*v["scale"]) for v in values],False):
                raise RuntimeError("Cannot preserve the original bone track: "+str(name))
        for name in records[0]["curves"]:
            identifier = unreal.AnimationCurveIdentifierExtensions.set_curve_identifier(
                unreal.AnimationCurveIdentifier(),name,unreal.RawCurveTrackTypes.RCT_FLOAT)
            if not controller.add_curve(identifier,0,False) or not controller.set_curve_keys(identifier,
                    [unreal.RichCurveKey(time=i/30,value=row["curves"][name],
                     interp_mode=unreal.RichCurveInterpMode.RCIM_LINEAR) for i,row in enumerate(records)],False):
                raise RuntimeError("Cannot preserve the original animation curve: "+name)
    finally:
        controller.close_bracket(False)
    if not unreal.EditorAssetLibrary.save_loaded_asset(clip,only_if_is_dirty=False):
        raise RuntimeError("Cannot save the private native loop animation")
    _,evaluated = _pose_values(clip,mesh,[i/30 for i in range(181)])
    translation = rotation = scale = curve_error = source_norm_error = derived_norm_error = 0.
    worst_rotation = None
    for frame,(expected,actual) in enumerate(zip(records,evaluated)):
        for name in expected["bones"]:
            a,b = expected["bones"][name],actual["bones"][name]
            translation = max(translation,math.dist(a["translation_cm"],b["translation_cm"]))
            qa,na = _unit_quaternion(a["rotation_xyzw"])
            qb,nb = _unit_quaternion(b["rotation_xyzw"])
            distance = min(math.dist(qa,qb),math.dist(qa,[-v for v in qb]))
            source_norm_error = max(source_norm_error,abs(na-1.))
            derived_norm_error = max(derived_norm_error,abs(nb-1.))
            if worst_rotation is None or distance>rotation:
                worst_rotation = {"bone":name,"frame":frame,"time_s":frame/30,
                    "source_norm":na,"derived_norm":nb,"unit_quaternion_error":distance,
                    "raw_quaternion_error":min(math.dist(a["rotation_xyzw"],b["rotation_xyzw"]),
                        math.dist(a["rotation_xyzw"],[-v for v in b["rotation_xyzw"]]))}
            rotation = max(rotation,distance)
            scale = max(scale,math.dist(a["scale"],b["scale"]))
        if set(expected["curves"])!=set(actual["curves"]):
            raise RuntimeError("Native loop compression changed the source curve names")
        curve_error = max(curve_error,max((abs(v-actual["curves"][n]) for n,v in expected["curves"].items()),default=0.))
    if translation>1e-4 or rotation>1e-5 or scale>1e-5 or curve_error>1e-5 or abs(clip.get_play_length()-6.)>1e-6:
        raise RuntimeError(f"Native loop compression changed source poses: translation={translation}, rotation={rotation}, scale={scale}, curve={curve_error}")
    report = {"revision":REVISION,"asset":clip.get_path_name(),"source":source_record,
        "derived":fingerprint(package_file(path)),"samples":181,"sample_rate":30,"duration_s":6.,
        "bone_compression_settings":fingerprint(package_file(clip.get_editor_property("bone_compression_settings").get_path_name())),
        "source_sample_times_s":[i/30 for i in range(91)]+[i/30 for i in range(89,-1,-1)],
        "max_translation_error_cm":translation,"max_quaternion_error":rotation,"max_scale_error":scale,
        "max_curve_error":curve_error,"native_compression_finished":True,"raw_fallback_allowed":False,
        "rotation_comparison":"Normalized sign-invariant quaternion orientation; original source values retained below",
        "max_source_quaternion_norm_error":source_norm_error,"max_derived_quaternion_norm_error":derived_norm_error,
        "worst_rotation":worst_rotation,
        "source_evaluation":"Native RAW authored poses used by editor Flesh/training; own COMPRESSED playback verified against these",
        "original_source_compression_difference":{"max_unit_quaternion_error":source_compression_rotation,
            "max_translation_error_cm":source_compression_translation,
            "scope":"Original RAW/COMP evaluation disagreement; this does not establish a codec-only error bound"},
        "poses":records,"source_asset_changed":False,"geometry_edits":False}
    _write(provenance,report)
    return clip,report


def prepare(mode,ml_skin=False,ml_asset=None):
    """Save only owned maps/clip/USD; original maps and all recordings stay untouched."""
    import unreal
    import emil_tutorial as tutorial
    import emil_tutorial_curve_view as curves
    import emil_tutorial_ml_view as ml_view
    manifest_path(mode)
    editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    if editor.get_game_world() is not None:
        raise RuntimeError("End PIE before preparing the separate game viewer")
    if ml_asset and not ml_skin:
        raise ValueError("A selected ML asset requires ML skin")
    selected_ml = (curves.require_curve_ml_asset(ml_asset) if mode=="curves"
        else ml_asset or BASE+"/ML/MLD_RightSkinPoseV2") if ml_skin else None
    if selected_ml:
        ml_view.trained_skin(selected_ml)  # Fail before writing if the network is not trained.
    level = ROOT+("/L_RightLiftViewerV1" if mode=="lift" else "/L_RightCurvesViewerV1")
    if mode=="lift":
        metadata = json.loads((DATA/"cache-loop.json").read_text(encoding="utf-8"))
        source_level,source_animation = tutorial.LEVEL,tutorial.CLIP
        source_files = [Path(metadata["usd_path"]),Path(metadata["source_cache"]["usd_path"])]
        collection,track = metadata["cache_collection"],metadata["track"]
        target_dir = ROOT+"/Cache/USDLiftZero"
    else:
        metadata = json.loads(curves.MANIFEST.read_text(encoding="utf-8"))
        source_level = curves.DATASET_LEVEL
        source_animation = metadata["prepared"]["animation"]
        source_files = [Path(metadata["training_usd"]["usd_path"]),Path(metadata["native_recording"]["usd_path"])]
        collection,track = curves.COLLECTION,curves.TRACK
        target_dir = ROOT+"/Cache/USDCurvesSlow"
    protected = source_files+[package_file(source_level,".umap"),package_file(source_animation),
        package_file(collection),package_file(BASE+"/SK_RightSkinV1")]
    before = [fingerprint(path) for path in protected]
    try:
        if mode=="lift":
            import importlib
            import emil_tutorial_standalone_cache as standalone_cache
            importlib.reload(standalone_cache)
            usd = standalone_cache.build_zero_start_loop(metadata,CONTENT/target_dir[len("/Game/"):]/source_files[0].name)
        else:
            usd = curves.build_slow_usd(metadata,CONTENT/target_dir[len("/Game/"):]/source_files[0].name)
        if not package_file(level,".umap").is_file():
            if unreal.EditorLoadingAndSavingUtils.load_map(source_level) is None:
                raise RuntimeError("Cannot load the saved source map for the separate viewer")
            world = editor.get_editor_world()
            if not unreal.EditorLoadingAndSavingUtils.save_map(world,level):
                raise RuntimeError("Cannot create the owned standalone viewer map")
        world = None
        if unreal.EditorLoadingAndSavingUtils.load_map(level) is None:
            raise RuntimeError("Cannot activate the private standalone viewer map")
        world = editor.get_editor_world()
        if world.get_path_name().split(".",1)[0]!=level:
            raise RuntimeError("Standalone preparation did not activate its private map")
        arm = tutorial.actors(world)
        meshes = tutorial.meshes(arm)
        if set(meshes)!={"Bones","Muscles","Fat","Skin"}:
            raise RuntimeError("The separate viewer needs all four existing layer components")
        originals = [mesh.get_skinned_asset() for mesh in meshes.values()]
        originals += [mesh.skeleton for mesh in originals]
        originals.append(arm.get_editor_property("flesh_component").get_editor_property("rest_collection"))
        for asset in originals:
            path = package_file(asset.get_path_name())
            if path not in protected:
                protected.append(path)
                before.append(fingerprint(path))
        source = unreal.load_asset(source_animation)
        clip,animation_proof = _lift_clip(source,meshes["Bones"].get_skinned_asset()) if mode=="lift" else (source,None)
        if mode=="curves":
            names,poses = _pose_values(source,meshes["Bones"].get_skinned_asset(),[i/30 for i in range(11)])
            animation_proof = {"asset":source.get_path_name(),"samples":11,"poses":poses,
                "source_sample_times_s":[i/30 for i in range(11)]}
        for mesh in meshes.values():
            mesh.set_position(0.,False)
            mesh.override_animation_data(clip,False,False,0.,1. if mode=="lift" else 1/9)
            mesh.stop()
        # Keep the native original skin/bindings in this saved map. ML replaces
        # only the runtime skin, using its own trained mesh metadata.
        meshes["Skin"].set_skeletal_mesh_asset(unreal.load_asset(BASE+"/SK_RightSkinV1"))
        curves._cached_solver(world)  # Disable constitutive work BEFORE -game initialization.
        solver = unreal.GameplayStatics.get_all_actors_of_class(world,unreal.DeformableSolverActor)[0].get_editor_property("solver_component")
        timing = solver.get_editor_property("solver_timing")
        timing.set_editor_property("FixTimeStep",False)
        timing.set_editor_property("bDoThreadedAdvance",False)
        solver.set_editor_property("solver_timing",timing)
        # SetComponentTickEnabled changes transient TickState. Persist the
        # documented nested start flag too, before this map is loaded in -game.
        from emil_tutorial_ml import _NativeTrainingAPI
        native = _NativeTrainingAPI()
        tick_flag = "PrimaryComponentTick.bStartWithTickEnabled"
        if not native.import_property(solver,tick_flag,"False") or native.property_text(solver,tick_flag)!="False":
            raise RuntimeError("Could not persist the owned solver's disabled initial tick")
        actor_subsystem = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
        for manager in unreal.GameplayStatics.get_all_actors_of_class(world,unreal.ChaosCacheManager):
            actor_subsystem.destroy_actor(manager)
        manager = actor_subsystem.spawn_actor_from_class(unreal.ChaosCacheManager,unreal.Vector())
        manager.set_actor_label("Tutorial_RightArm_StandaloneCache")
        manager.set_editor_property("tags",[unreal.Name("TutorialRightStandalonePlayback")])
        manager.set_editor_property("start_on_begin_play",False)
        manager.set_editor_property("create_new_cache_collection_asset_on_record",False)
        manager.set_editor_property("cache_mode",unreal.CacheMode.PLAY)
        manager.set_editor_property("start_mode",unreal.StartMode.TIMED)
        manager.set_cache_collection(unreal.load_asset(collection))
        manager.set_editor_property("observed_components",[])
        manager.find_or_add_observed_component(arm.get_editor_property("flesh_component"),track)
        observed = list(manager.get_editor_property("observed_components"))
        if len(observed)!=1:
            raise RuntimeError("Standalone cache manager must observe one Flesh component")
        observed[0].set_editor_property("playback_enabled",True)
        observed[0].set_editor_property("usd_cache_directory",unreal.DirectoryPath(target_dir))
        manager.set_editor_property("observed_components",observed)
        tutorial.layer(arm,"muscles")
        if not unreal.EditorLoadingAndSavingUtils.save_map(world,level):
            raise RuntimeError("Cannot save the standalone map with FEM disabled")
        result = {"revision":REVISION,"mode":mode,"level":level,"map":fingerprint(package_file(level,".umap")),
            "usd":usd,"animation":clip.get_path_name(),"animation_proof":animation_proof,
            "animation_rate":1. if mode=="lift" else 1/9,"duration_s":6. if mode=="lift" else 3.,
            "cache_collection":collection,"track":track,"usd_directory_asset":target_dir,
            "source_files":before,"fem_enabled":False,"first_cache_time_s":0.,
            "ml_asset":selected_ml,"source_level":source_level,"native_game_validated":False,
            "scope":"Uncooked UnrealEditor -game; native cache and GPU skin, no MuJoCo or constitutive FEM"}
        _write(manifest_path(mode),result)
        return result
    finally:
        if [fingerprint(path) for path in protected]!=before:
            raise RuntimeError("An original map, animation, skin, collection or native recording changed")


if "REQUEST" in globals():
    if REQUEST.get("action","prepare")!="prepare":
        raise ValueError("Standalone preparation accepts only the prepare action")
    prepared = prepare(REQUEST.get("mode","lift"),REQUEST.get("ml_skin",False),REQUEST.get("ml_asset"))
    RESULT = {key:value for key,value in prepared.items() if key not in ("animation_proof","source_files")}
    RESULT["manifest"] = str(manifest_path(prepared["mode"]))
    RESULT["animation_proof"] = {key:value for key,value in prepared["animation_proof"].items() if key!="poses"}
elif __name__=="__main__":
    import os
    import traceback
    config = json.loads(Path(os.environ["MYO_TUTORIAL_GAME_CONFIG"]).read_text(encoding="utf-8"))
    output = Path(config["output"])/"preparation.json"
    try:
        result = {"ok":True,**prepare(config["mode"],config["ml_skin"],config.get("ml_asset"))}
    except Exception:
        output.write_text(json.dumps({"ok":False,"error":traceback.format_exc()},indent=2),encoding="utf-8")
        raise
    output.write_text(json.dumps(result,indent=2),encoding="utf-8")
