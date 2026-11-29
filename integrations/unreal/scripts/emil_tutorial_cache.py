"""Native Chaos Cache recording setup for the right-arm Emil tutorial scene."""

import hashlib
from pathlib import Path
import unreal


TAG = "TutorialRightCacheRecord"
PLAYBACK_TAG = "TutorialRightCachePlayback"
TRACK = "TutorialRight"


def _editor_only():
    editor = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
    if editor.get_game_world() is not None:
        raise RuntimeError("End PIE and stop recording before preparing/saving the tutorial cache")


def _collection_path(root):
    return root.rstrip("/")+"/Cache/CC_TutorialRight"


def _physical_directory(root):
    package = root.rstrip("/")+"/Cache/USD"
    if not package.startswith("/Game/"):
        raise ValueError("Tutorial cache root must be inside /Game")
    content = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_content_dir()))
    return content/package[len("/Game/"):]


def _managers(world, tag=TAG):
    return [a for a in unreal.GameplayStatics.get_all_actors_of_class(world, unreal.ChaosCacheManager)
            if tag in map(str, a.tags)]


def prepare(world, arm, root="/Game/Generated/EmilTutorialRight"):
    """Configure one native recorder; caller saves its level and starts it in PIE."""
    _editor_only()
    _physical_directory(root).mkdir(parents=True, exist_ok=True)
    managers = _managers(world)
    if len(managers)>1:
        raise RuntimeError("Multiple tutorial cache recorders in this scene")
    manager = managers[0] if managers else unreal.get_editor_subsystem(
        unreal.EditorActorSubsystem).spawn_actor_from_class(unreal.ChaosCacheManager, unreal.Vector())
    manager.set_actor_label("Tutorial_RightArm_Cache")
    manager.set_editor_property("tags", [unreal.Name(TAG)])
    manager.set_editor_property("start_on_begin_play", False)
    manager.set_editor_property("create_new_cache_collection_asset_on_record", False)
    manager.set_editor_property("cache_mode", unreal.CacheMode.RECORD)
    manager.set_editor_property("start_mode", unreal.StartMode.TIMED)
    collection = unreal.load_asset(_collection_path(root))
    if collection is None:
        collection = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
            "CC_TutorialRight", root.rstrip("/")+"/Cache",
            unreal.ChaosCacheCollection, unreal.CacheCollectionFactory())
    caches = list(collection.get_editor_property("caches"))
    if caches and (len(caches)!=1 or caches[0].get_name()!=TRACK):
        raise RuntimeError("Tutorial cache collection must contain only the TutorialRight track")
    if not caches:
        track = unreal.new_object(unreal.ChaosCache, outer=collection, name=TRACK)
        collection.set_editor_property("caches", [track])
    manager.set_cache_collection(collection)
    manager.set_editor_property("observed_components", [])
    manager.find_or_add_observed_component(arm.get_editor_property("flesh_component"), TRACK)
    observed = list(manager.get_editor_property("observed_components"))
    if len(observed)!=1:
        raise RuntimeError("Native recorder did not register exactly one Flesh component")
    observed[0].set_editor_property("cache_name", unreal.Name(TRACK))
    observed[0].set_editor_property("playback_enabled", True)
    observed[0].set_editor_property("usd_cache_directory", unreal.DirectoryPath(root.rstrip("/")+"/Cache/USD"))
    manager.set_editor_property("observed_components", observed)
    if not unreal.EditorAssetLibrary.save_loaded_asset(collection, only_if_is_dirty=False):
        raise RuntimeError("Cannot save the tutorial cache collection setup")
    return manager


def finalize(world, root="/Game/Generated/EmilTutorialRight"):
    """Save the native collection after PIE; report the actual adapter output file."""
    _editor_only()
    managers = _managers(world)
    if len(managers)!=1:
        raise RuntimeError("Expected exactly one tutorial cache recorder after PIE")
    collection = managers[0].get_editor_property("cache_collection")
    if collection is None or collection.get_path_name().split(".", 1)[0]!=_collection_path(root):
        raise RuntimeError("Recorder does not reference the expected tutorial cache collection")
    caches = list(collection.get_editor_property("caches"))
    if len(caches)!=1 or caches[0].get_name()!=TRACK:
        raise RuntimeError("Native tutorial recording track is missing or ambiguous")
    arms = [a for a in unreal.GameplayStatics.get_all_actors_of_class(world, unreal.FleshActor)
            if "TutorialRight" in map(str, a.tags)]
    if len(arms)!=1:
        raise RuntimeError("Expected one tutorial arm for native USD filename matching")
    arm = arms[0]
    body = arm.get_editor_property("flesh_component")
    # Matches FFleshCacheAdapter::GetUSDCacheFileName: path relative to actor's level.
    prefix = arm.get_level().get_path_name()+"."
    full = body.get_path_name()
    if not full.startswith(prefix):
        raise RuntimeError("Flesh component is not contained in the tutorial actor's level")
    basename = full[len(prefix):]
    directory = _physical_directory(root)
    files = [directory/(basename+extension) for extension in (".usd", ".usda", ".usdc")]
    files = [p for p in files if p.is_file()]
    if len(files)!=1:
        raise RuntimeError("Expected one completed native USD recording for "+basename+"; found "+str(files))
    path = files[0]
    stat = path.stat()
    if stat.st_size==0:
        raise RuntimeError("Native tutorial USD recording is empty")
    if not unreal.EditorAssetLibrary.save_loaded_asset(collection, only_if_is_dirty=False):
        raise RuntimeError("Cannot save the recorded tutorial cache collection after PIE")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"cache_collection":collection.get_path_name(), "track":TRACK,
        "component":body.get_path_name(), "usd_path":str(path.resolve()),
        "size_bytes":stat.st_size, "mtime_ns":stat.st_mtime_ns, "sha256":digest,
        "track_num_recorded_frames":caches[0].get_editor_property("num_recorded_frames"),
        "track_recorded_duration_s":caches[0].get_editor_property("recorded_duration"),
        "storage":"native Chaos Flesh USD adapter; track counters are not a USD sample-count audit",
        "usd_metadata":usd_metadata(path)}


def usd_metadata(path):
    """Read sample times through the installed USD bindings, without loading point arrays."""
    try:
        from pxr import Usd
    except ImportError as error:
        return {"supported":False, "reason":str(error)}
    stage = Usd.Stage.Open(str(Path(path).resolve()), load=Usd.Stage.LoadNone)
    if stage is None:
        raise RuntimeError("Cannot open completed native USD cache: "+str(path))
    animated = []
    for prim in stage.Traverse():
        for attribute in prim.GetAttributes():
            times = attribute.GetTimeSamples()
            if not times:
                continue
            intervals = [b-a for a,b in zip(times,times[1:])]
            animated.append({"prim":str(prim.GetPath()), "attribute":attribute.GetName(),
                "samples":len(times), "first_time":times[0], "last_time":times[-1],
                "min_interval":min(intervals) if intervals else None,
                "max_interval":max(intervals) if intervals else None})
    return {"supported":True, "time_codes_per_second":stage.GetTimeCodesPerSecond(),
        "stage_start_time":stage.GetStartTimeCode(), "stage_end_time":stage.GetEndTimeCode(),
        "animated_attributes":animated,
        "scope":"USD-authored time codes; native adapter records InTime directly"}


def prepare_playback(world, arm, root="/Game/Generated/EmilTutorialRight", streaming=False):
    """Configure native playback; static mode supports explicit deterministic seeks."""
    _editor_only()
    collection = unreal.load_asset(_collection_path(root))
    if collection is None:
        raise RuntimeError("Record the tutorial Chaos Cache before preparing playback")
    managers = _managers(world, PLAYBACK_TAG)
    if len(managers)>1:
        raise RuntimeError("Multiple tutorial playback managers in this scene")
    manager = managers[0] if managers else unreal.get_editor_subsystem(
        unreal.EditorActorSubsystem).spawn_actor_from_class(unreal.ChaosCacheManager, unreal.Vector())
    manager.set_actor_label("Tutorial_RightArm_CachePlayback")
    manager.set_editor_property("tags", [unreal.Name(PLAYBACK_TAG)])
    manager.set_editor_property("start_on_begin_play", False)
    manager.set_editor_property("cache_mode", unreal.CacheMode.PLAY if streaming else unreal.CacheMode.NONE)
    manager.set_editor_property("start_mode", unreal.StartMode.TIMED)
    manager.set_editor_property("replay_events_in_static_pose_mode", False)
    manager.set_cache_collection(collection)
    manager.set_editor_property("observed_components", [])
    manager.find_or_add_observed_component(arm.get_editor_property("flesh_component"), TRACK)
    observed = list(manager.get_editor_property("observed_components"))
    if len(observed)!=1:
        raise RuntimeError("Native playback did not register exactly one Flesh component")
    observed[0].set_editor_property("playback_enabled", True)
    observed[0].set_editor_property("usd_cache_directory", unreal.DirectoryPath(root.rstrip("/")+"/Cache/USD"))
    manager.set_editor_property("observed_components", observed)
    return manager


def seek(manager, seconds):
    """Apply a native cached state; caller applies the matching skeletal pose separately."""
    if manager.get_editor_property("cache_mode")!=unreal.CacheMode.NONE:
        raise RuntimeError("Explicit seek requires static CacheMode.NONE, not streaming playback")
    if seconds<0:
        raise ValueError("Cache time must be non-negative")
    manager.set_current_time(float(seconds))


def generate_geometry_cache(world, arm, root, usd_path, frame_rate=30, max_num_frames=90):
    """Invoke Epic's native selected-actor export command and inspect the resulting assets."""
    _editor_only()
    path = Path(usd_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    if frame_rate<=0 or max_num_frames<=0:
        raise ValueError("Geometry Cache export needs a positive frame rate and frame count")
    registry = unreal.AssetRegistryHelpers.get_asset_registry()
    before = {str(a.package_name) for a in registry.get_assets_by_path(root, recursive=True)
              if str(a.asset_class_path.asset_name)=="GeometryCache"}
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    selection = actors.get_selected_level_actors()
    # The native command exports every non-null skeletal component. Only the
    # skin is training data; the high-detail fat display is unnecessary here.
    detached = [(mesh,mesh.get_skinned_asset()) for mesh in arm.get_components_by_class(unreal.SkeletalMeshComponent)
                if mesh.get_name()!="Skin" and mesh.get_skinned_asset() is not None]
    command = (f'ChaosDeformable.CreateGeometryCache UsdFile "{path.as_posix()}" '
               f'FrameRate {float(frame_rate)} MaxNumFrames {int(max_num_frames)}')
    try:
        for mesh,_ in detached: mesh.set_skeletal_mesh_asset(None)
        actors.set_selected_level_actors([arm])
        unreal.SystemLibrary.execute_console_command(world, command)
    finally:
        for mesh,asset in detached: mesh.set_skeletal_mesh_asset(asset)
        actors.set_selected_level_actors(selection)
    registry.scan_paths_synchronous([root], force_rescan=True)
    assets = []
    for data in registry.get_assets_by_path(root, recursive=True):
        if str(data.asset_class_path.asset_name)!="GeometryCache" or not str(data.asset_name).startswith(arm.get_name()):
            continue
        asset = data.get_asset()
        tracks = list(asset.get_editor_property("tracks"))
        if not tracks:
            raise RuntimeError("Native Geometry Cache export produced no tracks; inspect the UE log")
        if not unreal.EditorAssetLibrary.save_loaded_asset(asset,only_if_is_dirty=False):
            raise RuntimeError("Native Geometry Cache could not be persisted")
        assets.append({"asset":asset.get_path_name(), "reused_package":str(data.package_name) in before,
            "start_frame":asset.get_editor_property("start_frame"),
            "end_frame":asset.get_editor_property("end_frame"),
            "tracks":[{"name":track.get_name(), "duration_s":track.get_editor_property("duration")} for track in tracks]})
    if not assets:
        raise RuntimeError("Native Geometry Cache export created no matching asset; inspect the UE log")
    return {"command":command, "usd_path":str(path), "requested_frame_rate":frame_rate,
        "max_num_frames":max_num_frames, "geometry_caches":assets,
        "scope":"native surface interpolation export; imported vertex correspondence and ML training remain separate checks"}
