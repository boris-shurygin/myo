"""Measure a native Flesh equilibrium response atlas, not a movement cache."""

import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback

import unreal

OUTPUT = Path(os.environ["MYO_LIVE_OUTPUT"])
ROOT = Path(__file__).resolve().parents[3]
REPORT = {"ok": False, "physics_feedback": False, "samples": []}
VALUES = [0., .2, .4, .6, .8, 1., .5, .7, 0.]
INDEX = 0
READY = time.monotonic() + 2
WORLD = None
DRIVER = INSTANCE = MESH = None
BASE = BANDS = None


def tick(delta):
    global WORLD, DRIVER, INSTANCE, MESH, BASE, BANDS, READY, INDEX
    try:
        if time.monotonic() < READY:
            return True
        if WORLD is None:
            WORLD = unreal.find_object(None, "/Game/Generated/FleshActivation_v1/L_Activation.L_Activation")
            actor = unreal.GameplayStatics.get_all_actors_of_class(WORLD, unreal.FleshActor)[0]
            component = actor.get_editor_property("flesh_component")
            MESH = component.get_editor_property("mesh")
            DRIVER = actor.get_component_by_class(unreal.SkeletalMeshComponent)
            animation = unreal.load_asset("/Game/Generated/FleshActivation_v1/A_ActivationCycle")
            controller = animation.get_editor_property("controller")
            identifier = unreal.AnimationCurveIdentifierExtensions.set_curve_identifier(
                unreal.AnimationCurveIdentifier(), "ProbeActivation", unreal.RawCurveTrackTypes.RCT_FLOAT)
            keys = []
            for value in (0., 1.):
                key = unreal.RichCurveKey()
                key.set_editor_property("time", value)
                key.set_editor_property("value", value)
                key.set_editor_property("interp_mode", unreal.RichCurveInterpMode.RCIM_LINEAR)
                keys.append(key)
            if not controller.set_curve_keys(identifier, keys, False):
                raise RuntimeError("Cannot initialize the diagnostic identity curve")
            # Only this process's project animation changes; nothing is saved.
            DRIVER.override_animation_data(animation, False, False, 0., 1.)
            DRIVER.stop()
            INSTANCE = DRIVER.get_anim_instance()
            DRIVER.set_position(0., False)
            READY = time.monotonic() + 2
            return True
        points = unreal.ProceduralMeshLibrary.get_section_from_procedural_mesh(MESH, 0)[0]
        xyz = [(p.x, p.y, p.z) for p in points]
        actual = INSTANCE.get_curve_value("ProbeActivation")
        if abs(actual - VALUES[INDEX]) > .002:
            raise RuntimeError(f"The native curve did not reach {VALUES[INDEX]}: {actual}")
        if BASE is None:
            BASE = xyz
            BANDS = [[] for _ in range(6)]
            for i, (x, y, z) in enumerate(BASE):
                radius = math.hypot(x, y)
                if radius > 1.8:
                    BANDS[max(0, min(5, round((z + 6) / 12 * 5)))].append((i, radius))
            if not all(BANDS):
                raise RuntimeError("Missing native radial response bands")
        scales = [sum(math.hypot(xyz[i][0], xyz[i][1]) / r for i, r in band) / len(band) for band in BANDS]
        offsets = [math.dist(p, b) for p, b in zip(xyz, BASE)]
        anchors = [i for i, b in enumerate(BASE) if abs(abs(b[2]) - 6) < .001
                   and min(abs(math.hypot(*b[:2]) - .5), abs(math.hypot(*b[:2]) - 2)) < .001]
        drift = max(offsets[i] for i in anchors)
        if drift > .001 or not all(math.isfinite(s) and .5 < s < 2 for s in scales):
            raise RuntimeError("Invalid response or moving native anchors")
        REPORT["samples"].append({"requested_activation": VALUES[INDEX], "activation": actual,
            "scales": scales, "max_displacement_cm": max(offsets), "anchor_drift_cm": drift})
        INDEX += 1
        if INDEX == len(VALUES):
            grid = REPORT["samples"][:6]
            if grid[-1]["max_displacement_cm"] < .05 or max(offsets) > .001:
                raise RuntimeError("Native activation/release response failed")
            errors = []
            for sample in REPORT["samples"][6:8]:
                lo = max(i for i, g in enumerate(grid) if g["activation"] <= sample["activation"])
                a, b = grid[lo], grid[lo + 1]
                t = (sample["activation"] - a["activation"]) / (b["activation"] - a["activation"])
                errors.append(max(abs(x - (u * (1 - t) + v * t)) for x, u, v in zip(sample["scales"], a["scales"], b["scales"])))
            if max(errors) > .003:
                raise RuntimeError(f"Response interpolation error is too large: {errors}")
            asset = ROOT / "integrations/unreal/MyoD1/Content/Generated/FleshActivation_v1/Flesh_Activation.uasset"
            atlas = {"schema": "myo.flesh_response.v1", "engine": unreal.SystemLibrary.get_engine_version(),
                "source_sha256": hashlib.sha256(asset.read_bytes()).hexdigest(), "grid": grid,
                "heldout_scale_error_max": max(errors), "physics_feedback": False,
                "scope": "Quasistatic canonical native Flesh response; not live tissue interaction or a motion replay"}
            target = ROOT / "data/unreal/live_arm/flesh-response.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(atlas, indent=2), encoding="utf-8")
            REPORT.update(ok=True, atlas=str(target), heldout_scale_error_max=max(errors))
            (OUTPUT / "response.json").write_text(json.dumps(REPORT, indent=2), encoding="utf-8")
            unreal.SystemLibrary.execute_console_command(WORLD, "quit")
            return False
        DRIVER.set_position(VALUES[INDEX], False)
        READY = time.monotonic() + 2
        (OUTPUT / "response.json").write_text(json.dumps(REPORT, indent=2), encoding="utf-8")
        return True
    except Exception:
        REPORT["error"] = traceback.format_exc()
        (OUTPUT / "response.json").write_text(json.dumps(REPORT, indent=2), encoding="utf-8")
        unreal.log_error(REPORT["error"])
        if WORLD:
            unreal.SystemLibrary.execute_console_command(WORLD, "quit")
        return False


unreal.register_ticker_callback(tick, .05)
