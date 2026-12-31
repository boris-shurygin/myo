"""Native Chaos Cache recording/playback for the complete Emil tissue volume."""

import json
import hashlib
from pathlib import Path
import time

import unreal


def asset_signature():
    root = Path(__file__).resolve().parents[3] / "integrations/unreal/MyoD1/Content/Generated/EmilArm_v1"
    names = ("Flesh_CoupledArm.uasset", "A_MuJoCoExercise_v2.uasset", "SK_Bones.uasset", "SK_Muscles.uasset", "SK_Fat_v2.uasset", "SK_Skin.uasset", "L_EmilCache.umap", "L_EmilPlayback.umap")
    return {n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in names}


def cache_file_signature(path):
    project = Path(__file__).resolve().parents[3]
    path = path.resolve()
    relative = path.relative_to(project / "integrations/unreal/MyoD1/Content/Generated/EmilArm_v1/Cache/USD")
    stat = path.stat()
    return {"name": relative.as_posix(), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def prepare(report):
    from prepare_emil import ROOT
    world = unreal.EditorLoadingAndSavingUtils.load_map(ROOT + "/L_EmilArm")
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    manager = actors.spawn_actor_from_class(unreal.ChaosCacheManager, unreal.Vector())
    manager.set_actor_label("EmilTissueCache")
    manager.set_editor_property("start_on_begin_play", False)
    manager.set_editor_property("cache_mode", unreal.CacheMode.RECORD)
    manager.set_editor_property("tags", [unreal.Name("EmilCacheRecord")])
    manager.set_editor_property("start_mode", unreal.StartMode.TIMED)
    path = ROOT + "/Cache/CC_EmilArm"
    collection = unreal.load_asset(path)
    if collection is None:
        collection = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
            "CC_EmilArm", ROOT + "/Cache", unreal.ChaosCacheCollection, unreal.CacheCollectionFactory())
    if not collection.get_editor_property("caches"):
        # The native USD adapter keeps samples on disk; the collection needs
        # the matching named track object for random-access playback lookup.
        track = unreal.new_object(unreal.ChaosCache, outer=collection, name="EmilArm")
        collection.set_editor_property("caches", [track])
    manager.set_cache_collection(collection)
    arm = unreal.GameplayStatics.get_all_actors_of_class(world, unreal.FleshActor)[0]
    manager.find_or_add_observed_component(arm.get_editor_property("flesh_component"), "EmilArm")
    observed = list(manager.get_editor_property("observed_components"))
    for item in observed:
        item.set_editor_property("playback_enabled", True)
        item.set_editor_property("usd_cache_directory", unreal.DirectoryPath(ROOT + "/Cache/USD"))
    manager.set_editor_property("observed_components", observed)
    playback = actors.spawn_actor_from_class(unreal.ChaosCacheManager, unreal.Vector())
    playback.set_editor_property("tags", [unreal.Name("EmilCachePlayback")])
    playback.set_editor_property("start_on_begin_play", False)
    playback.set_editor_property("cache_mode", unreal.CacheMode.NONE)
    playback.set_cache_collection(collection)
    playback.set_editor_property("observed_components", observed)
    streaming = actors.spawn_actor_from_class(unreal.ChaosCacheManager, unreal.Vector())
    streaming.set_editor_property("tags", [unreal.Name("EmilCacheStreaming")])
    streaming.set_editor_property("start_on_begin_play", False)
    streaming.set_editor_property("cache_mode", unreal.CacheMode.PLAY)
    streaming.set_cache_collection(collection)
    streaming.set_editor_property("observed_components", observed)
    unreal.EditorAssetLibrary.save_loaded_asset(collection, only_if_is_dirty=False)
    if not unreal.EditorLoadingAndSavingUtils.save_map(world, ROOT + "/L_EmilCache"):
        raise RuntimeError("Cannot save native cache scene")
    # Keep the native cache adapter's output/GPU upload path, while disabling
    # constitutive/attachment solving. Cached particle ranges are inactive.
    solver = unreal.GameplayStatics.get_all_actors_of_class(world, unreal.DeformableSolverActor)[0].get_editor_property("solver_component")
    timing = solver.get_editor_property("solver_timing")
    timing.set_editor_property("num_sub_steps", 1)
    timing.set_editor_property("num_solver_iterations", 1)
    timing.set_editor_property("fix_time_step", False)
    solver.set_editor_property("solver_timing", timing)
    constraints = solver.get_editor_property("solver_constraints")
    constraints.set_editor_property("enable_position_targets", False)
    constraints.set_editor_property("enable_kinematics", False)
    corotated = constraints.get_editor_property("corotated_constraints")
    corotated.set_editor_property("enable_corotated_constraint", False)
    constraints.set_editor_property("corotated_constraints", corotated)
    gs = constraints.get_editor_property("gauss_seidel_constraints")
    gs.set_editor_property("use_gauss_seidel_constraints", False)
    constraints.set_editor_property("gauss_seidel_constraints", gs)
    solver.set_editor_property("solver_constraints", constraints)
    muscle = solver.get_editor_property("solver_muscle_activation")
    muscle.set_editor_property("do_muscle_activation", False)
    solver.set_editor_property("solver_muscle_activation", muscle)
    if not unreal.EditorLoadingAndSavingUtils.save_map(world, ROOT + "/L_EmilPlayback"):
        raise RuntimeError("Cannot save native cached-particle viewer")
    report.update(ok=True, level=ROOT + "/L_EmilCache", cache_collection=path)


class CacheProbe:
    def __init__(self, world, components, flesh, boundary, report, output, apply_pose):
        self.world, self.components, self.flesh, self.boundary = world, components, flesh, boundary
        self.report, self.output = report, output
        tag = "EmilCachePlayback" if isinstance(self, CachePlaybackProbe) else "EmilCacheRecord"
        self.manager = next(a for a in unreal.GameplayStatics.get_all_actors_of_class(world, unreal.ChaosCacheManager)
                            if tag in map(str, a.tags))
        self.frame = 0
        self.recorded = {}
        self.apply_pose = apply_pose

    def points(self):
        return [[p.x, p.y, p.z] for p in unreal.ProceduralMeshLibrary.get_section_from_procedural_mesh(self.boundary, 0)[0]]

    def tick(self):
        if self.frame == 0:
            self.apply_pose(1.)
            unreal.SystemLibrary.execute_console_command(self.world, "t.OverrideFPS 50")
            unreal.SystemLibrary.execute_console_command(self.world, "p.Chaos.Caching.USD.WriteBinary 1")
            self.manager.start()
        if self.frame in (16, 48):
            self.recorded[str(self.frame)] = self.points()
        if self.frame == 24:
            self.apply_pose(3.5)
        if self.frame == 64:
            self.manager.stop()
            collection = unreal.load_asset("/Game/Generated/EmilArm_v1/Cache/CC_EmilArm")
            self.report["cache_probe"] = {"cache_count": len(collection.get_editor_property("Caches")),
                                          "recorded_frames": self.frame}
            (self.output / "cache-probe-source.json").write_text(json.dumps(self.recorded))
            folder = Path(__file__).resolve().parents[3] / "data/epic/emil"
            (folder / "cache-probe-reference.json").write_text(json.dumps(self.recorded))
            self.report["ok"] = bool(collection.get_editor_property("Caches"))
            return True
        self.frame += 1
        return False


class CachePlaybackProbe(CacheProbe):
    def tick(self):
        if self.frame == 0:
            folder = Path(__file__).resolve().parents[3] / "data/epic/emil"
            self.recorded = json.loads((folder / "cache-probe-reference.json").read_text())
            self.manager.start(0.)
            self.manager.set_current_time(.32)
            self.apply_pose(1.)
        if self.frame == 24:
            self.manager.set_current_time(.96)
            self.apply_pose(3.5)
        if self.frame in (16, 48):
            import math
            points = self.points()
            expected = self.recorded[str(self.frame)]
            if len(points) != len(expected):
                raise RuntimeError("Native cache topology differs from its recording")
            errors = [math.dist(a, b) for a, b in zip(points, expected)]
            self.report.setdefault("cache_playback", {})[str(self.frame)] = {
                "rms_cm": math.sqrt(sum(e*e for e in errors)/len(errors)), "max_cm": max(errors)}
            if max(errors) > .05:
                raise RuntimeError("Native cache playback differs from the recorded Flesh geometry")
        if self.frame == 52:
            self.report["ok"] = True
            return True
        self.frame += 1
        return False


class NativePlaybackProbe(CacheProbe):
    def tick(self):
        import math
        if self.frame == 0:
            folder = Path(__file__).resolve().parents[3] / "data/epic/emil"
            self.recorded = json.loads((folder / "cache-probe-reference.json").read_text())
            self.manager = next(a for a in unreal.GameplayStatics.get_all_actors_of_class(self.world, unreal.ChaosCacheManager)
                                if "EmilCacheStreaming" in map(str, a.tags))
            unreal.SystemLibrary.execute_console_command(self.world, "t.OverrideFPS 50")
            self.apply_pose(1.)
            self.manager.start()
        if self.frame == 24:
            self.apply_pose(3.5)
        if self.frame in (16,48):
            points = self.points()
            expected = self.recorded[str(self.frame)]
            if len(points) != len(expected):
                raise RuntimeError("Native cache probe topology differs")
            errors = [math.dist(a,b) for a,b in zip(points,expected)]
            self.report.setdefault("native_cache_probe", {})[str(self.frame)] = {
                "rms_cm": math.sqrt(sum(e*e for e in errors)/len(errors)), "max_cm": max(errors)}
            if max(errors) > .01:
                raise RuntimeError("Native playback output differs from recorded points")
            name = "cache-active" if self.frame == 48 else "cache-relaxed"
            target = self.output / (name+".png")
            unreal.SystemLibrary.execute_console_command(self.world, f"HighResShot 1 filename={target.as_posix()}")
            self.report["states"][name] = {"frame": str(target)}
        if self.frame == 56:
            self.report["ok"] = True
            return True
        self.frame += 1
        return False


class CacheRecorder(CacheProbe):
    """Record one native solver result for every 20 ms MuJoCo sample."""
    def __init__(self, *args, motion, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.report.get("anatomy_solver_frame"):
            raise RuntimeError("Rebuild the arm scene in the common anatomy/solver frame before baking")
        self.motion = motion
        self.started = time.monotonic()
        self.references = {}

    def tick(self):
        count, dt = len(self.motion["frames"])-1, self.motion["dt_s"]
        if self.frame == 0:
            unreal.SystemLibrary.execute_console_command(self.world, "t.OverrideFPS 50")
            unreal.SystemLibrary.execute_console_command(self.world, "p.Chaos.Caching.USD.WriteBinary 1")
            unreal.SystemLibrary.execute_console_command(self.world, "p.Chaos.Caching.USD.SaveFrequency 100")
            self.apply_pose(dt)
            self.manager.start()
        elif self.frame <= count:
            index = self.frame
            if index in (50, 175, 290, 440, 490, 500, 525, 550, 600, 685, 890, 900):
                self.references[str(index)] = self.points()
            if self.frame < count:
                self.apply_pose((self.frame+1)*dt)
        else:
            self.manager.stop()
            folder = Path(__file__).resolve().parents[3] / "data/epic/emil"
            (folder / "cache-reference.json").write_text(json.dumps(self.references))
            metadata = {"version": 1, "source": "Recorded MuJoCo + native Chaos Flesh USD cache",
                        "dt_s": dt, "duration_s": count*dt, "sample_offset_s": 0.,
                        "samples": count, "record_wall_s": time.monotonic()-self.started,
                        "motion_sha256": self.report["motion_sha256"], "asset_signature": asset_signature(),
                        "physics_feedback": False}
            basename = self.flesh.get_path_name().split(":PersistentLevel.")[-1]
            cache_path = folder.parents[2] / "integrations/unreal/MyoD1/Content/Generated/EmilArm_v1/Cache/USD" / (basename+".usd")
            metadata["cache_file"] = cache_file_signature(cache_path)
            (folder / "cache-metadata.json").write_text(json.dumps(metadata, indent=2))
            self.report.update(ok=True, cache_recording=metadata)
            return True
        self.report["cache_progress"] = {"frame": self.frame, "total": count}
        self.frame += 1
        return False


class CachePlayer:
    def __init__(self, world, report):
        folder = Path(__file__).resolve().parents[3] / "data/epic/emil"
        self.metadata = json.loads((folder / "cache-metadata.json").read_text())
        if self.metadata["motion_sha256"] != report["motion_sha256"]:
            raise RuntimeError("Native tissue cache was baked from a different MuJoCo episode")
        if self.metadata["asset_signature"] != asset_signature():
            raise RuntimeError("Native tissue cache is stale after anatomy, binding or animation changes; bake again")
        signature = self.metadata["cache_file"]
        path = folder.parents[2] / "integrations/unreal/MyoD1/Content/Generated/EmilArm_v1/Cache/USD" / signature["name"]
        if cache_file_signature(path) != signature:
            raise RuntimeError("Native tissue recording was replaced or is incomplete; bake again")
        self.manager = next(a for a in unreal.GameplayStatics.get_all_actors_of_class(world, unreal.ChaosCacheManager)
                            if "EmilCachePlayback" in map(str, a.tags))
        report.update(cached_playback=True, live_mujoco=False, cache=self.metadata)

    def seek(self, time_s):
        self.manager.set_current_time(time_s + self.metadata["sample_offset_s"])


class NativeCachePlayer(CachePlayer):
    """Native cached particles -> normal Flesh GPU upload, with FEM disabled."""
    def __init__(self, world, components, solver, report):
        super().__init__(world, report)
        self.report = report
        self.components, self.solver = components, solver
        self.manager = next(a for a in unreal.GameplayStatics.get_all_actors_of_class(world, unreal.ChaosCacheManager)
                            if "EmilCacheStreaming" in map(str, a.tags))
        self.paused = False
        self.restart()
        report["viewer_clock"] = {"mode": "native_world_delta_time", "recording_dt_s": self.metadata["dt_s"],
                                  "interpolated": True, "live_mujoco": False}
        report["cache_clock"] = "Native skeletal animation and cache share world delta time; solver ranges inactive, FEM constraints disabled"

    def restart(self):
        started = time.perf_counter()
        for component in self.components.values():
            component.set_position(0., False)
            component.play(False)
        self.manager.start(0.)
        self.report.setdefault("cache_restarts_ms", []).append((time.perf_counter()-started)*1000)

    def tick(self, paused):
        if paused != self.paused:
            self.solver.set_component_tick_enabled(not paused)
            for component in self.components.values():
                if paused:
                    component.stop()
                else:
                    component.play(False)
            self.paused = paused
        position = self.components["Bones"].get_position()
        if not paused and position >= self.metadata["duration_s"]-.0001:
            self.restart()
            position = 0.
        return position


class NativeCacheValidation:
    """Check the actual native playback/output/GPU path against baked samples."""
    def __init__(self, world, components, solver, boundary, output, report, sample, layer):
        unreal.SystemLibrary.execute_console_command(world, "t.OverrideFPS 50")
        self.player = NativeCachePlayer(world, components, solver, report)
        self.boundary, self.output, self.report = boundary, output, report
        self.sample, self.layer = sample, layer
        folder = Path(__file__).resolve().parents[3] / "data/epic/emil"
        self.references = json.loads((folder / "cache-reference.json").read_text())
        (output / "native-rest-boundaries.json").write_bytes((folder / "native-rest-boundaries.json").read_bytes())
        (output / "source-attachments.json").write_bytes((folder / "audit.json").read_bytes())
        self.plan = {
            50: [("relaxed", 1), ("relaxed-subcutaneous", 2), ("relaxed-skin", 3)],
            175: [("active-muscles", 1), ("active-subcutaneous", 2), ("active-skin", 3)],
            290: [("released", 1)], 440: [("extended", 1), ("bend-055", 1)],
            490: [("raising", 1)], 500: [("bend-090", 1)], 525: [("bend-112", 1)],
            550: [("bend-125", 1)], 600: [("bend-130", 1)],
            685: [("bend-132", 1), ("flexed", 1), ("flexed-subcutaneous", 2), ("flexed-skin", 3)],
            890: [("lowered", 1)]}
        self.seen, self.queue = set(), []
        self.hold_frame = 0
        self.previous = None
        self.before_view = None

    def tick(self):
        import math
        position = self.player.tick(bool(self.queue))
        index = round(position/.02)
        if not self.queue and index in self.plan and index not in self.seen:
            self.seen.add(index)
            self.queue = list(self.plan[index])
            self.player.tick(True)
            self.hold_frame = 0
            self.previous = None
        if self.queue:
            label, view = self.queue[0]
            if self.hold_frame == 0:
                self.layer(view)
                if self.before_view:
                    self.before_view(label)
            self.hold_frame += 1
            if self.hold_frame >= 4:
                points = [p.to_tuple() for p in unreal.ProceduralMeshLibrary.get_section_from_procedural_mesh(self.boundary, 0)[0]]
                expected = self.references[str(index)]
                if len(points) != len(expected):
                    raise RuntimeError("Native streamed cache topology differs from recording")
                errors = [math.dist(a, b) for a, b in zip(points, expected)]
                self.report.setdefault("cache_agreement", {})[label] = {
                    "rms_cm": math.sqrt(sum(e*e for e in errors)/len(errors)), "max_cm": max(errors)}
                if max(errors) > .01:
                    raise RuntimeError("Native streamed cache differs from recording by more than 0.1 mm")
                if self.previous:
                    drift = max(math.dist(a,b) for a,b in zip(points, self.previous))
                    self.report.setdefault("cache_pause_drift_cm", []).append(drift)
                    if drift > .00001:
                        raise RuntimeError("Cached tissues move while playback is paused")
                self.previous = points
                self.sample(label)
                self.queue.pop(0)
                self.hold_frame = 0
        if len(self.seen) == len(self.plan) and not self.queue:
            self.report["ok"] = True
            return True
        return False


class CacheInterpolation:
    def __init__(self, world, boundary, report):
        self.player = CachePlayer(world, report)
        self.boundary, self.report = boundary, report
        self.frame = self.stage = 0
        self.points = []

    def tick(self):
        import math
        times = (10., 10.02, 10.01)
        if self.frame == 0:
            self.player.seek(times[self.stage])
        self.frame += 1
        if self.frame >= 4:
            self.points.append([p.to_tuple() for p in unreal.ProceduralMeshLibrary.get_section_from_procedural_mesh(self.boundary, 0)[0]])
            self.stage += 1
            self.frame = 0
        if self.stage == 3:
            a, b, middle = self.points
            errors = [math.dist(m, [(x+y)/2 for x,y in zip(p,q)]) for p,q,m in zip(a,b,middle)]
            self.report["cache_interpolation"] = {"times_s": times, "boundary_corners": len(middle),
                "rms_cm": math.sqrt(sum(e*e for e in errors)/len(errors)), "max_cm": max(errors)}
            self.report["ok"] = max(errors) < .001
            if not self.report["ok"]:
                raise RuntimeError("Native USD cache does not interpolate between samples")
            return True
        return False
