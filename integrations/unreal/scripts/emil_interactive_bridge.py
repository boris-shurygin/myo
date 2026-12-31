"""Bounded nonblocking transport to the free MuJoCo interactive arm child."""

import atexit
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import threading
import time


class InteractiveBridge:
    """One request in flight; pipe I/O runs off the Unreal game thread."""

    def __init__(self, project, output, *, python=None, record=False):
        project, output = Path(project), Path(output)
        output.mkdir(parents=True, exist_ok=True)
        self.messages, self.requests = queue.Queue(maxsize=1), queue.Queue(maxsize=1)
        self.closed = self.received_initial = self.paused = self.reset_pending = False
        self.pending, self.pending_sequence = True, -1
        self.sequence = 0
        self.started = self.control_clock = time.perf_counter()
        self.last_sent_control = None
        self.desired_control = None
        self.log = (output/"interactive-mujoco.log").open("w", encoding="utf-8")
        environment = os.environ.copy()
        environment.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
        environment["PYTHONPATH"] = str(project/"src")+os.pathsep+environment.get("PYTHONPATH", "")
        default_python = project/(".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python3")
        command = [str(python or default_python), "-m", "myo.emil_interactive", "--output", str(output)]
        if record:
            command.append("--record")
        try:
            self.process = subprocess.Popen(command, cwd=str(project), env=environment,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                text=True, encoding="utf-8", bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "NORMAL_PRIORITY_CLASS", 0))
        except Exception:
            self.log.close()
            raise

        def reader():
            try:
                for line in self.process.stdout:
                    self._latest(json.loads(line))
                if not self.closed:
                    self._latest({"error": "MuJoCo state pipe closed; inspect "+str(self.log.name)})
            except Exception as error:
                if not self.closed:
                    self._latest({"error": repr(error)})

        def writer():
            while True:
                request = self.requests.get()
                if request is None:
                    return
                try:
                    self.process.stdin.write(json.dumps(request, separators=(",", ":"))+"\n")
                    self.process.stdin.flush()
                    if request["command"] == "quit":
                        return
                except (OSError, ValueError) as error:
                    if not self.closed:
                        self._latest({"error": repr(error)})
                    return

        self.reader = threading.Thread(target=reader, daemon=True)
        self.writer = threading.Thread(target=writer, daemon=True)
        self.reader.start()
        self.writer.start()
        atexit.register(self.close)

    def _latest(self, value):
        while True:
            try:
                self.messages.put_nowait(value)
                return
            except queue.Full:
                try:
                    self.messages.get_nowait()
                except queue.Empty:
                    pass

    def take(self):
        """Return the latest completed state; never wait for child startup/steps."""
        if self.closed:
            return None
        try:
            value = self.messages.get_nowait()
        except queue.Empty:
            if self.process.poll() is not None:
                raise RuntimeError("MuJoCo child exited; inspect "+str(self.log.name))
            timeout = 5. if self.received_initial else 30.
            if self.pending and time.perf_counter()-self.started > timeout:
                stage = "step response" if self.received_initial else "initialization"
                raise RuntimeError(f"MuJoCo {stage} exceeded {timeout:g} seconds; inspect {self.log.name}")
            return None
        if "error" in value:
            raise RuntimeError(value["error"])
        if (value.get("schema") != "myo.emil_interactive.v1" or
                value.get("packet", {}).get("schema") != "myo.character_state.v2" or
                value.get("request_sequence") != self.pending_sequence):
            raise RuntimeError("MuJoCo interactive response schema/sequence mismatch")
        self.pending = False
        if not self.received_initial:
            self.reset_clock()
        self.received_initial = True
        value["transport_paused"] = self.paused
        value["latest_requested_control"] = dict(self.desired_control) if self.desired_control else None
        return value

    def _submit(self, command, **values):
        request = {"schema": "myo.emil_control.v1", "sequence": self.sequence, "command": command, **values}
        self.requests.put_nowait(request)
        self.pending_sequence = self.sequence
        self.sequence += 1
        self.pending, self.started = True, time.perf_counter()
        return True

    def request(self, target_angle_rad, effort=1., coactivation=0., *, realtime=True,
                paused=False, mode="manual", steps=1, payload_mass_kg=None):
        """Submit latest controls, or return False while the previous request runs.

        Pause still drains its in-flight response. It then acknowledges changed
        controls without stepping physics. Resume drops accumulated wall time.
        """
        if (not all(type(value) in (int, float) and math.isfinite(value) for value in (target_angle_rad, effort, coactivation)) or
                not 0 <= effort <= 1 or not 0 <= coactivation <= 1 or mode not in ("manual", "demo") or
                type(paused) is not bool or type(steps) is not int or not 1 <= steps <= 3):
            raise ValueError("Invalid interactive controls")
        control = {"target_angle_rad": float(target_angle_rad), "effort": float(effort),
                   "coactivation": float(coactivation), "mode": mode, "paused": paused}
        if payload_mass_kg is not None:
            if (type(payload_mass_kg) not in (int, float) or not math.isfinite(payload_mass_kg)
                    or not 0 <= payload_mass_kg <= 10):
                raise ValueError("Interactive payload must be within0..10kg")
            control["payload_mass_kg"] = float(payload_mass_kg)
        self.desired_control = dict(control)
        if paused or paused != self.paused:
            self.reset_clock()
        self.paused = paused
        if self.closed or self.pending:
            return False
        if self.reset_pending:
            self.reset_pending = False
            self.reset_clock()
            self.last_sent_control = None
            return self._submit("reset")
        if paused:
            if control == self.last_sent_control:
                return False
            steps = 0
        elif realtime:
            now = time.perf_counter()
            elapsed = now-self.control_clock
            if elapsed < .02:
                return False
            steps = min(3, int(elapsed/.02))
            self.control_clock = now if elapsed >= .06 else self.control_clock+steps*.02
        self.last_sent_control = dict(control)
        return self._submit("step", control=control, steps=steps)

    def reset_clock(self):
        self.control_clock = time.perf_counter()

    def reset(self):
        """Latch an explicit user reset; pending physics completes first."""
        self.reset_pending = True
        if self.closed or self.pending:
            return False
        self.reset_pending = False
        self.last_sent_control = None
        self.reset_clock()
        return self._submit("reset")

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.process.poll() is None:
                try:
                    self.requests.put_nowait({"command": "quit"})
                except queue.Full:
                    pass
                try:
                    self.process.wait(timeout=1.)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=1.)
        finally:
            try:
                self.requests.put_nowait(None)
            except queue.Full:
                pass
            self.writer.join(timeout=.2)
            self.reader.join(timeout=.2)
            for stream in (self.process.stdin, self.process.stdout, self.log):
                stream.close()
