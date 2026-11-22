"""Measure residual native tissue motion at held poses, including forearm/fat."""

import json
import math
import unreal


class StabilityProbe:
    def __init__(self, boundary, output, report, pose, sample):
        self.boundary, self.output, self.report = boundary, output, report
        self.pose, self.sample = pose, sample
        self.stage = self.frame = 0
        self.previous = None
        self.parts = json.loads((output / "native-rest-boundaries.json").read_text())

    def tick(self):
        stages = (("stable-relaxed", 1.), ("stable-isometric", 3.5), ("stable-flexed", 13.7))
        if self.stage == len(stages):
            self.report["ok"] = all(s["max_cm"] < .01 for records in self.report["stability"].values() for s in records)
            if not self.report["ok"]:
                raise RuntimeError("Residual native tissue motion exceeds 0.1 mm at a held pose")
            return True
        label, t = stages[self.stage]
        if self.frame == 0:
            self.pose(t)
            self.previous = None
        if self.frame >= 60 and self.frame % 4 == 0:
            points = list(unreal.ProceduralMeshLibrary.get_section_from_procedural_mesh(self.boundary, 0)[0])
            if self.previous:
                errors = [math.dist(a.to_tuple(), b.to_tuple()) for a, b in zip(points, self.previous)]
                regions, start = {}, 0
                for name, rest in self.parts.items():
                    values = errors[start:start+len(rest)]
                    regions[name] = {"rms_cm": math.sqrt(sum(x*x for x in values)/len(values)), "max_cm": max(values)}
                    start += len(rest)
                self.report.setdefault("stability", {}).setdefault(label, []).append({
                    "frame": self.frame, "rms_cm": math.sqrt(sum(x*x for x in errors)/len(errors)),
                    "max_cm": max(errors), "regions": regions})
            self.previous = points
        self.frame += 1
        if self.frame >= 80:
            self.sample(label)
            self.stage += 1
            self.frame = 0
        return False
