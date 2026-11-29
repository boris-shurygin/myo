"""Retimestamp the native lift loop for an uncooked standalone viewer.

This helper makes a separate USD copy and changes authored times only. It does
not import Unreal, run Flesh, or change recorded particle/activation arrays.
PXR must be provided by the calling UE process; importing this module is safe
outside UE without loading PXR.
"""

import hashlib
import json
import math
from pathlib import Path
import shutil


PROJECT = Path(__file__).resolve().parents[3]
CONTENT = PROJECT / "integrations/unreal/MyoD1/Content"
ROOT = CONTENT / "Generated/EmilTutorialRight"
REVISION = 1
SAMPLES = 181


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _fingerprint(record):
    path = Path(record["usd_path"]).resolve()
    if not path.is_file() or path.stat().st_size != record["size_bytes"]:
        raise RuntimeError("Standalone cache source size differs from its manifest: " + str(path))
    digest = _sha256(path)
    if digest != record["sha256"]:
        raise RuntimeError("Standalone cache source hash differs from its manifest: " + str(path))
    return {"usd_path": str(path), "sha256": digest, "size_bytes": path.stat().st_size}


def _paths(metadata, destination):
    root = ROOT.resolve()
    if not root.is_relative_to(CONTENT.resolve()) or not root.is_relative_to(PROJECT.resolve()):
        raise ValueError("Tutorial Content must stay inside the workspace")
    source = Path(metadata["usd_path"]).resolve()
    native = Path(metadata["source_cache"]["usd_path"]).resolve()
    destination = Path(destination).resolve()
    if (not source.is_relative_to((root / "Cache/USDLoop").resolve())
            or not native.is_relative_to((root / "Cache/USD").resolve())):
        raise ValueError("Expected the original tutorial lift loop and its native recording")
    if (not destination.is_relative_to((root / "Standalone/Cache").resolve())
            or not destination.is_relative_to(CONTENT.resolve())
            or not destination.is_relative_to(PROJECT.resolve())
            or destination in (source, native) or destination.name != source.name
            or destination.suffix.lower() not in (".usd", ".usda", ".usdc")):
        raise ValueError("Standalone USD must retain the component basename in its own Standalone/Cache directory")
    return source, native, destination


def _source_contract(metadata):
    loop = metadata.get("loop", {})
    if (metadata.get("playback_only") is not True or metadata.get("ml_training_source") is not False
            or loop.get("samples") != SAMPLES or loop.get("used_forward_samples") != 91
            or loop.get("forward_samples_preserved") is not True
            or loop.get("reverse_samples_equal_sources") is not True):
        raise RuntimeError("Standalone playback requires the finalized 181-sample native lift loop")


def _attributes(stage):
    return [(attribute, list(attribute.GetTimeSamples()))
            for prim in stage.Traverse() for attribute in prim.GetAttributes()]


def _reload_clean(layer):
    # False also means a clean layer is already current, not an I/O failure.
    # Keep unsaved source edits intact; verify clocks, values and hashes below.
    if layer.dirty:
        raise RuntimeError("Refusing to discard unsaved USD edits: " + layer.identifier)
    layer.Reload()


def _verify_values(source_attributes, derived, source_times, target_times, Usd):
    copied = _attributes(derived)
    if [str(attribute.GetPath()) for attribute, _ in copied] != [
            str(attribute.GetPath()) for attribute, _ in source_attributes]:
        raise RuntimeError("Standalone USD changed native attribute identities or order")
    reports = []
    for attribute, times in source_attributes:
        target = derived.GetAttributeAtPath(attribute.GetPath())
        if not target.IsValid() or target.Get() != attribute.Get():
            raise RuntimeError("Standalone USD changed a native default value: " + str(attribute.GetPath()))
        expected = target_times if len(times) > 1 else times
        if list(target.GetTimeSamples()) != expected:
            raise RuntimeError("Standalone USD has an unexpected attribute clock: " + str(attribute.GetPath()))
        if len(times) > 1:
            for raw_time, target_time in zip(source_times, target_times):
                if target.Get(Usd.TimeCode(target_time)) != attribute.Get(Usd.TimeCode(raw_time)):
                    raise RuntimeError("Standalone USD changed a native animated value: " + str(attribute.GetPath()))
        elif times and target.Get(Usd.TimeCode(times[0])) != attribute.Get(Usd.TimeCode(times[0])):
            raise RuntimeError("Standalone USD changed a single-sample constant: " + str(attribute.GetPath()))
        reports.append({"path": str(attribute.GetPath()), "source_samples": len(times),
            "viewer_samples": len(expected), "native_values_preserved": True})
    if derived.GetStartTimeCode() != 0. or derived.GetEndTimeCode() != 6.:
        raise RuntimeError("Standalone USD stage bounds must be exactly 0..6 seconds")
    return reports


def build_zero_start_loop(metadata, destination):
    """Return provenance for 181 exact native states authored at times i/30.

    ``metadata`` is the existing cache-loop.json mapping. The destination must
    be a separate same-basename file under this tutorial's Standalone/Cache.
    Existing output is reused only after provenance, bytes and values match;
    partial or different output requires an explicit new destination.
    """
    _source_contract(metadata)
    source, _, destination = _paths(metadata, destination)
    source_record = _fingerprint(metadata)
    native_record = _fingerprint(metadata["source_cache"])
    try:
        from pxr import Usd

        original = Usd.Stage.Open(str(source), load=Usd.Stage.LoadNone)
        if original is None or original.GetRootLayer().subLayerPaths:
            raise RuntimeError("Expected one readable monolithic native lift-loop USD")
        _reload_clean(original.GetRootLayer())
        attributes = _attributes(original)
        point_sets = [(attribute, times) for attribute, times in attributes
                      if attribute.GetName() == "points" and times]
        if len(point_sets) != 1:
            raise RuntimeError("Standalone lift loop requires one animated native points prim")
        _, source_times = point_sets[0]
        if (len(source_times) != SAMPLES
                or any(not math.isfinite(time) for time in source_times)
                or any(abs(b-a-1/30) > 1e-5 for a, b in zip(source_times, source_times[1:]))
                or abs(source_times[0]-1/30) > 1e-5
                or abs(source_times[-1]-source_times[0]-6.) > 1e-5):
            raise RuntimeError("Native lift loop must contain 181 samples at 30 Hz with a one-frame offset")
        loop = metadata["loop"]
        if (abs(loop["first_raw_time_s"]-source_times[0]) > 1e-12
                or abs(loop["last_raw_time_s"]-source_times[-1]) > 1e-12):
            raise RuntimeError("Native lift loop clock differs from its finalized provenance")
        for attribute, times in attributes:
            if len(times) > 1 and times != source_times:
                raise RuntimeError("Native animated attributes have inconsistent clocks: " + str(attribute.GetPath()))
        target_times = [index/30 for index in range(SAMPLES)]
        sidecar = destination.with_suffix(destination.suffix + ".provenance.json")
        identity = {"builder_revision": REVISION, "usd_path": str(destination),
            "source_cache": source_record, "native_source_cache": native_record,
            "source_loop_provenance": loop, "source_sample_times_s": source_times,
            "raw_sample_times_s": target_times, "samples": SAMPLES,
            "first_raw_time_s": 0., "last_raw_time_s": 6., "duration_s": 6.,
            "source_clock_offset_s": source_times[0], "cache_clock_offset_s": 0.,
            "view_only": True, "native_arrays_unchanged": True,
            "source_geometry_unchanged": True, "velocity_arrays_preserved": True,
            "activation_arrays_preserved": True, "static_attributes_preserved": True,
            "single_sample_constants_preserved": True}
        if destination.exists() or sidecar.exists():
            if not destination.is_file() or not sidecar.is_file():
                raise ValueError("Partial standalone cache exists; choose an explicit new destination")
            previous = json.loads(sidecar.read_text(encoding="utf-8"))
            if (any(previous.get(name) != value for name, value in identity.items())
                    or previous.get("size_bytes") != destination.stat().st_size
                    or previous.get("sha256") != _sha256(destination)):
                raise ValueError("Existing standalone cache provenance differs; choose an explicit new destination")
            reused = Usd.Stage.Open(str(destination), load=Usd.Stage.LoadNone)
            if reused is None or reused.GetRootLayer().subLayerPaths:
                raise RuntimeError("Cannot open the verified standalone cache")
            _reload_clean(reused.GetRootLayer())
            reports = _verify_values(attributes, reused, source_times, target_times, Usd)
            if previous.get("attributes") != reports:
                raise ValueError("Existing standalone cache attribute provenance differs")
            return dict(previous, reused_verified_viewer=True)

        destination.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation keeps partial output explicit and never overwrites
        # an existing viewer or either native source.
        with source.open("rb") as reader, destination.open("xb") as writer:
            shutil.copyfileobj(reader, writer)
        derived = Usd.Stage.Open(str(destination), load=Usd.Stage.LoadNone)
        if derived is None:
            raise RuntimeError("Cannot open the separate standalone lift-loop copy")
        for attribute, times in attributes:
            if len(times) < 2:
                continue
            target = derived.GetAttributeAtPath(attribute.GetPath())
            if not target.IsValid():
                raise RuntimeError("Standalone copy lost a native attribute: " + str(attribute.GetPath()))
            # Clear every old sample before setting any new time: clocks
            # overlap, so interleaving clear/set would erase shifted values.
            for raw_time in times:
                if not target.ClearAtTime(Usd.TimeCode(raw_time)):
                    raise RuntimeError("Cannot clear the copied native sample clock")
            for raw_time, target_time in zip(source_times, target_times):
                value = attribute.Get(Usd.TimeCode(raw_time))
                if value is None or not target.Set(value, Usd.TimeCode(target_time)):
                    raise RuntimeError("Cannot retimestamp a native attribute: " + str(attribute.GetPath()))
        derived.SetStartTimeCode(0.)
        derived.SetEndTimeCode(6.)
        reports = _verify_values(attributes, derived, source_times, target_times, Usd)
        if not derived.GetRootLayer().Save():
            raise RuntimeError("Cannot persist and reload the standalone lift-loop copy")
        _reload_clean(derived.GetRootLayer())
        _verify_values(attributes, derived, source_times, target_times, Usd)
        result = dict(identity, sha256=_sha256(destination), size_bytes=destination.stat().st_size,
            attributes=reports, scope="Viewer clock retimestamping only; no Flesh solve or native array edits")
        with sidecar.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
        return result
    finally:
        # Also audit failed builds/reuse: the raw ML source and reversible loop
        # are immutable even when a separate viewer copy is incomplete.
        if (_fingerprint(metadata) != source_record
                or _fingerprint(metadata["source_cache"]) != native_record):
            raise RuntimeError("A native source changed during standalone cache construction")
