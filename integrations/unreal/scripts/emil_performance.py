"""Wall-clock frame measurements; resource use comes from the external guard."""

from collections import deque
import json


class FrameMeter:
    def __init__(self, output):
        self.output = output
        self.previous = None
        self.frames = deque()
        self.resources = {}
        self.last_resource_read = 0.

    def reset(self, now):
        self.previous = now
        self.frames.clear()

    def observe(self, now):
        if self.previous is not None:
            self.frames.append((now, now - self.previous))
        self.previous = now
        while self.frames and self.frames[0][0] < now - 2.:
            self.frames.popleft()
        if now - self.last_resource_read >= .75:
            self.last_resource_read = now
            try:
                self.resources = json.loads((self.output / "resource-live.json").read_text())
            except (OSError, ValueError):
                pass

    def summary(self):
        values = [dt for _, dt in self.frames]
        result = {"fps": len(values) / sum(values) if values else 0.,
                  "frame_ms": 1000 * sum(values) / len(values) if values else 0.,
                  "window_frames": len(values), "resources": self.resources,
                  "measurement": "UE main-loop callbacks over a two-second wall-clock window"}
        if values:
            result["p95_frame_ms"] = 1000 * sorted(values)[int(.95 * (len(values) - 1))]
        return result

    def text(self):
        data = self.summary()
        text = f"FPS {data['fps']:.1f}   Frame {data['frame_ms']:.1f} ms"
        cpu, gpu = self.resources.get("cpu_job_percent"), self.resources.get("gpu_percent")
        if cpu is not None and gpu is not None:
            text += f"   UE CPU {cpu:.0f}%   GPU {gpu:.0f}%   VRAM {self.resources['vram_mib']/1024:.1f} GiB"
        return text
