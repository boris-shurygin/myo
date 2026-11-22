"""Nonblocking stdio transport to a local, job-contained MuJoCo subprocess."""

import atexit
import json
import os
import queue
import subprocess
import threading
import time


class LiveBridge:
    def __init__(self, project, output, *, biceps_only=False):
        self.messages = queue.SimpleQueue()
        self.pending = True
        self.received_initial = False
        self.started = time.monotonic()
        self.control_clock = self.started
        self.log = (output / "live-mujoco.log").open("w", encoding="utf-8")
        environment = os.environ.copy()
        environment["OPENBLAS_NUM_THREADS"] = "1"
        command = [str(project / ".venv/Scripts/python.exe"), "-m", "myo.emil_live", "--output", str(output)]
        if biceps_only:
            command.append("--biceps-only")
        self.process = subprocess.Popen(command, cwd=str(project), env=environment, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=self.log, text=True, encoding="utf-8", bufsize=1,
            creationflags=subprocess.CREATE_NO_WINDOW | (subprocess.NORMAL_PRIORITY_CLASS if os.environ.get("MYO_EMIL_NORMAL_PRIORITY") == "1" else subprocess.BELOW_NORMAL_PRIORITY_CLASS))
        def reader():
            try:
                for line in self.process.stdout:
                    self.messages.put(json.loads(line))
            except Exception as error:
                self.messages.put({"error": repr(error)})
        threading.Thread(target=reader, daemon=True).start()
        atexit.register(self.close)

    def take(self):
        try:
            value = self.messages.get_nowait()
        except queue.Empty:
            if self.process.poll() is not None:
                raise RuntimeError(f"MuJoCo child exited; inspect {self.log.name}") from None
            timeout = 5 if self.received_initial else 30
            if self.pending and time.monotonic() - self.started > timeout:
                stage = "step response" if self.received_initial else "initialization"
                raise RuntimeError(f"MuJoCo {stage} exceeded {timeout} seconds; inspect {self.log.name}") from None
            return None
        if "error" in value:
            raise RuntimeError(value["error"])
        self.pending = False
        self.received_initial = True
        return value

    def request(self, *, realtime=False):
        if not self.pending:
            steps = 3
            if realtime:
                now = time.monotonic()
                elapsed = now - self.control_clock
                if elapsed < .02:
                    return
                steps = min(3, int(elapsed / .02))
                self.control_clock = now if elapsed >= .06 else self.control_clock + steps * .02
            self.process.stdin.write(json.dumps({"command": "step", "steps": steps}) + "\n")
            self.process.stdin.flush()
            self.pending = True
            self.started = time.monotonic()

    def reset_clock(self):
        self.control_clock = time.monotonic()

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.write('{"command":"quit"}\n')
                self.process.stdin.flush()
                self.process.wait(timeout=1)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()
        self.log.close()
