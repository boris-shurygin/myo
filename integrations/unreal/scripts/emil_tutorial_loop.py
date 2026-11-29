"""Create a reversible viewer USD copy; keep the native recording unchanged for ML.

This module does not call Unreal, run Flesh, or change particle positions. Call
build_loop only after the recorder has finalized and playback has stopped.
Native USD time codes are elapsed seconds despite the stage's 24 fps metadata.
The first recorded sample is pose zero at raw time 1/30 s, not at time zero.
"""

import hashlib
import json
import math
from pathlib import Path
import shutil


PROJECT = Path(__file__).resolve().parents[3]
REVISION = 2


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def mirrored_times(times):
    """Append samples N-2..0 without repeating the turn sample N-1."""
    times = list(map(float, times))
    if len(times) < 2 or any(not math.isfinite(t) for t in times):
        raise ValueError("A loop requires at least two finite authored sample times")
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Authored cache sample times must increase strictly")
    return [(source, 2 * times[-1] - source) for source in reversed(times[:-1])]


def forward_times(times):
    """Use the first 91 recorded states; later drain/hold frames are not a new clip."""
    times = list(map(float, times))
    if len(times) < 91:
        raise RuntimeError("Expected at least 91 finalized native samples; truncated recordings cannot form the loop")
    return times[:91]


def _cache_directory(root):
    if not root.startswith("/Game/"):
        raise ValueError("Tutorial root must use a /Game asset mount")
    content = (PROJECT / "integrations/unreal/MyoD1/Content").resolve()
    directory = (content / root[len("/Game/"):]).resolve()
    if not directory.is_relative_to(content):
        raise ValueError("Tutorial root escapes the project's Content directory")
    return directory / "Cache"


def _animated_attributes(stage):
    return [(attribute, list(attribute.GetTimeSamples()))
            for prim in stage.Traverse() for attribute in prim.GetAttributes()
            if attribute.GetTimeSamples()]


def build_loop(metadata, root="/Game/Generated/EmilTutorialRight"):
    """Return and persist provenance for a 181-sample, six-second viewer copy.

    metadata is the finalized native cache manifest returned by
    emil_tutorial_cache.finalize. The input mapping and original USD are never
    changed. The result describes the derived USD and is written separately to
    data/epic/emil/tutorial-right/cache-loop.json. Existing native cache track
    duration/frame counters remain the original recording's values.
    """
    from pxr import Usd

    directory = _cache_directory(root)
    source = Path(metadata["usd_path"]).resolve()
    if not source.is_relative_to((directory / "USD").resolve()):
        raise ValueError("Expected the original native USD under this tutorial's Cache/USD")
    if not source.is_file() or source.suffix.lower() not in (".usd", ".usda", ".usdc"):
        raise ValueError("Expected a finalized native USD file")
    source_sha = _sha256(source)
    if source_sha != metadata["sha256"]:
        raise RuntimeError("Native recording differs from the finalized manifest; recording may still be active")
    if "size_bytes" in metadata and source.stat().st_size != metadata["size_bytes"]:
        raise RuntimeError("Native recording size differs from the finalized manifest")

    original = Usd.Stage.Open(str(source), load=Usd.Stage.LoadNone)
    if original is None:
        raise RuntimeError("Cannot open the original native USD recording")
    animated = _animated_attributes(original)
    point_sets = [(attribute, times) for attribute, times in animated if attribute.GetName() == "points"]
    if not point_sets:
        raise RuntimeError("Native recording has no animated particle positions")
    recorded_times = point_sets[0][1]
    times = forward_times(recorded_times)
    intervals = [b-a for a, b in zip(times, times[1:])]
    if any(abs(step - 1/30) > 1e-5 for step in intervals):
        raise RuntimeError("Native recording is not sampled at the expected 30 Hz")
    if abs(times[0] - 1/30) > 1e-5 or abs(times[-1] - times[0] - 3) > 1e-5:
        raise RuntimeError("Native recording has an unexpected one-frame clock offset or duration")
    for attribute, attribute_times in animated:
        if len(attribute_times) == 1:
            continue
        if attribute_times != recorded_times:
            raise RuntimeError("Animated USD attributes have inconsistent source sample clocks: " + str(attribute.GetPath()))

    destination = directory / "USDLoop" / source.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    # The native adapter finds this exact component basename in a configured
    # directory. Copying keeps that identity and the first 91 authored states.
    # Only this viewer copy drops any additional terminal drain/hold samples.
    shutil.copyfile(source, destination)
    loop = Usd.Stage.Open(str(destination), load=Usd.Stage.LoadNone)
    if loop is None:
        raise RuntimeError("Cannot open the derived viewer USD")
    loop.GetRootLayer().Reload()
    schedule = mirrored_times(times)
    reports = []
    velocity_samples_nonzero = 0
    max_velocity_component = 0.
    for attribute, attribute_times in animated:
        if len(attribute_times) == 1:
            continue
        target = loop.GetAttributeAtPath(attribute.GetPath())
        if not target:
            raise RuntimeError("Copied USD lost an attribute: " + str(attribute.GetPath()))
        for terminal_hold_time in attribute_times[91:]:
            if not target.ClearAtTime(Usd.TimeCode(terminal_hold_time)):
                raise RuntimeError("Cannot remove a terminal hold sample from the viewer copy")
        for source_time, target_time in schedule:
            value = attribute.Get(Usd.TimeCode(source_time))
            if value is None or not target.Set(value, Usd.TimeCode(target_time)):
                raise RuntimeError("Cannot mirror an authored USD sample: " + str(attribute.GetPath()))
        # Velocity arrays are preserved as recorded. Reversing a visual cache is
        # not a new physical trajectory; cached particles remain inactive.
        if attribute.GetName() == "velocities":
            for source_time in times:
                values = attribute.Get(Usd.TimeCode(source_time))
                magnitude = max((abs(float(component)) for vector in values for component in vector), default=0.)
                max_velocity_component = max(max_velocity_component, magnitude)
                velocity_samples_nonzero += magnitude > 0
        authored = target.GetTimeSamples()
        if len(authored) != 181:
            raise RuntimeError("Viewer USD did not produce exactly 181 samples per animated attribute")
        for source_time in times:
            if target.Get(Usd.TimeCode(source_time)) != attribute.Get(Usd.TimeCode(source_time)):
                raise RuntimeError("An original forward sample changed during loop construction")
        for source_time, target_time in schedule:
            if target.Get(Usd.TimeCode(target_time)) != attribute.Get(Usd.TimeCode(source_time)):
                raise RuntimeError("A reverse sample differs from its recorded source")
        reports.append({"prim": str(attribute.GetPrim().GetPath()), "attribute": attribute.GetName(),
                        "samples": len(authored), "first_time": authored[0], "last_time": authored[-1]})
    last = schedule[-1][1]
    loop.SetStartTimeCode(times[0])
    loop.SetEndTimeCode(last)
    if not loop.GetRootLayer().Save():
        raise RuntimeError("Cannot persist the viewer loop USD")
    if _sha256(source) != source_sha:
        raise RuntimeError("The original native recording changed during loop construction")

    stat = destination.stat()
    result = dict(metadata)
    result.update({"usd_path": str(destination.resolve()), "sha256": _sha256(destination),
        "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
        "playback_only": True, "flesh_resimulated": False, "ml_training_source": False,
        "source_cache": {"usd_path": str(source), "sha256": source_sha,
                         "size_bytes": source.stat().st_size},
        "loop": {"builder_revision": REVISION, "source_samples": len(recorded_times),
                 "used_forward_samples": len(times), "discarded_terminal_samples": len(recorded_times)-len(times),
                 "discarded_terminal_time_range_s": [recorded_times[91], recorded_times[-1]] if len(recorded_times)>91 else None,
                 "samples": 181,
                 "first_raw_time_s": times[0], "turn_raw_time_s": times[-1], "last_raw_time_s": last,
                 "cache_clock_offset_s": times[0], "turn_duration_s": 3., "total_duration_s": 6.,
                 "exact_forward_duration_s": times[-1]-times[0], "exact_period_s": last-times[0],
                 "reverse_source_indices": "89..0", "forward_samples_preserved": True,
                 "reverse_samples_equal_sources": True, "velocity_arrays_preserved": True,
                 "nonzero_velocity_samples": velocity_samples_nonzero,
                 "max_recorded_velocity_component": max_velocity_component,
                 "usd_directory_asset": root.rstrip("/")+"/Cache/USDLoop",
                 "scope": "Visual time reversal of recorded states; no new Flesh solve or geometry edits"},
        "usd_metadata": {"supported": True, "time_codes_per_second": loop.GetTimeCodesPerSecond(),
                         "stage_start_time": times[0], "stage_end_time": last,
                         "animated_attributes": reports,
                         "scope": "Raw USD time codes are native elapsed seconds, not frame numbers"}})
    output = PROJECT / "data/epic/emil/tutorial-right/cache-loop.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.replace(output)
    return result
