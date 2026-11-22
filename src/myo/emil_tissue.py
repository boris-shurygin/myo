"""Explicit visual strain adapter; these values are not muscle activations."""


BICEPS_FIBER_CURVE = "FleshBicepsFiberDrive"


def biceps_fiber_drive(packet, calibration):
    muscles = {m["name"]: m for m in packet["muscles"]}
    references = calibration["reference_fiber_length_m"]
    ratio = sum(muscles[name]["fiber_length_m"] / references[name]
                for name in ("BIClong", "BICshort")) / 2.
    minimum = calibration["minimum_preferred_fiber_ratio"]
    preferred = max(minimum, min(1., ratio))
    return {"curve": BICEPS_FIBER_CURVE, "value": (1. - preferred) / (1. - minimum),
            "physical_fiber_ratio": ratio, "preferred_native_ratio": preferred,
            "source": "Current series-elastic fiber lengths, normalized at the Emil reference pose"}
