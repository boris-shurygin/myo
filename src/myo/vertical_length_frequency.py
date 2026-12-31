"""Frozen-policy feedback-frequency probe; goals and metrics remain on the 20ms grid."""
from __future__ import annotations

from collections import deque
from dataclasses import replace

import numpy as np

from . import vertical_length_ppo as baseline


class FrequencyEnv(baseline.LengthEnv):
    def __init__(self, dataset, model, period_s, split="validation"):
        super().__init__(dataset, split)
        ticks = round(period_s / .001)
        if ticks not in (5, 10, 20) or abs(ticks*.001-period_s) > 1e-12:
            raise ValueError("Pinned probe periods are 5, 10 and 20ms")
        self.period_s, self.repeats = period_s, 20//ticks
        self.model = model
        self.physical = baseline.VerticalMuscles(replace(baseline.VerticalConfig(variant=4), frame_skip=ticks))
        self.fine_trace = []

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.raw_history = np.repeat(self.history, self.repeats, axis=0)
        self.fine_trace = []
        if self.frame:
            previous = baseline.VerticalMuscles(self.physical.config)
            previous.restore(self.clip["snapshots"][self.frame-1])
            points = [self._point(previous)]
            command = self.clip["commands"][self.frame-1]
            for _ in range(self.repeats):
                previous.step(command)
                points.append(self._point(previous))
            # Replaying the past must arrive at the recorded present, not a future state.
            np.testing.assert_array_equal(previous.data.qpos, self.physical.data.qpos)
            np.testing.assert_array_equal(previous.fiber_lengths(), self.physical.fiber_lengths())
        else:
            points = [self._point(self.physical) for _ in range(self.repeats+1)]
        self.points = deque(points, maxlen=self.repeats+1)
        return obs, info

    @staticmethod
    def _point(plant):
        fiber = plant.fiber_lengths().copy()
        return plant.time, fiber, plant.path_lengths()-fiber

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset the finished frequency probe")
        failed = False
        started = self.physical.time
        held_target = self.clip["samples"][self.frame, 1:5].copy()
        for index in range(self.repeats):
            if index:
                action, _ = self.model.predict(self.observation(), deterministic=True)
            try:
                self.physical.step(action)
            except RuntimeError as error:
                if "left the benchmark workspace" not in str(error):
                    raise
                failed = True
            self.points.append(self._point(self.physical))
            elapsed = self.points[-1][0]-self.points[0][0]
            if self.repeats == 1:
                elapsed = self.physical.time-started
            if elapsed <= 0:
                elapsed = baseline.DT
            # At reference start0, repeated initial points represent the unrecorded past.
            if self.start_frame == 0 and self.physical.time-started < baseline.DT and self.frame == 0:
                elapsed = baseline.DT
            self.fiber_velocity = (self.points[-1][1]-self.points[0][1])/elapsed
            self.tendon_velocity = (self.points[-1][2]-self.points[0][2])/elapsed
            self.raw_history = np.vstack((self.raw_history[1:], np.asarray(action)))
            self.history = self.raw_history.reshape(4, self.repeats, 2).mean(axis=1)
            self.fine_trace.append([self.physical.time, *action, *self.physical.activation,
                                   *self.physical.forces(), *self.physical.fiber_lengths(),
                                   *self.fiber_velocity, *held_target])
            if failed:
                break
        self.frame += 1
        target = self.clip["samples"][self.frame]
        fiber = self.physical.fiber_lengths()
        cost = float(baseline.tracking_cost(fiber, self.fiber_velocity, target[1:3], target[3:5]))
        remaining = self.end_frame-self.frame
        self.done = bool(failed or remaining == 0)
        reward = 1-min(cost, baseline.MAX_COST)-baseline.MAX_COST*remaining*failed
        info = dict(physical_failure=failed, physical_episode_id=self.episode,
                    time_s=self.physical.time, interval_dt_s=self.physical.time-started,
                    cost=cost, fiber_length_m=fiber.copy(), fiber_velocity_m_s=self.fiber_velocity.copy(),
                    target_length_m=target[1:3].copy(), target_velocity_m_s=target[3:5].copy(),
                    q_m=self.physical.position, v_m_s=self.physical.velocity,
                    activation=self.physical.activation.copy(), tendon_force_N=self.physical.forces(),
                    issued_excitation=np.asarray(action).copy())
        return self.observation(), float(reward), self.done, False, info


def evaluate(model, dataset, period_s, split="validation"):
    env = FrequencyEnv(dataset, model, period_s, split)
    rows = []
    try:
        for index, clip in enumerate(env.bundle["records"][split]):
            for start in (0, 120):
                obs, _ = env.reset(seed=0, options=dict(clip_index=index, start_frame=start))
                lengths, velocities, costs, trace = [], [], [], []
                while not env.done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, _, _, _, info = env.step(action)
                    lengths.append(info["fiber_length_m"]-info["target_length_m"])
                    velocities.append(info["fiber_velocity_m_s"]-info["target_velocity_m_s"])
                    costs.append(info["cost"])
                    trace.append([info["time_s"], *info["fiber_length_m"], *info["fiber_velocity_m_s"],
                                  *info["target_length_m"], *info["target_velocity_m_s"], *info["issued_excitation"],
                                  *info["activation"], *info["tendon_force_N"], info["q_m"], info["v_m_s"]])
                lr = np.sqrt(np.mean(np.asarray(lengths)**2, axis=0))
                vr = np.sqrt(np.mean(np.asarray(velocities)**2, axis=0))
                metric = (sum(costs)+baseline.MAX_COST*(baseline.EPISODE_STEPS-len(costs)))/baseline.EPISODE_STEPS
                rows.append(dict(name=clip["name"], family=clip["family"], start_frame=start, seed=0,
                    failed=info["physical_failure"], passed=bool(not info["physical_failure"] and max(lr)<=.002 and max(vr)<=.02),
                    mse=float(metric), physical_steps=len(costs), control_decisions=len(env.fine_trace),
                    length_rmse_m=lr.tolist(), velocity_rmse_m_s=vr.tolist(), samples=trace, fine_samples=env.fine_trace))
    finally:
        env.close()
    return dict(split=split, deterministic=True, period_s=period_s, goal_period_s=.02,
        successes=sum(c["passed"] for c in rows), total=len(rows), failures=sum(c["failed"] for c in rows),
        mean_profile_mse=float(np.mean([c["mse"] for c in rows])),
        length_rmse_mm=1000*float(np.mean([c["length_rmse_m"] for c in rows])),
        velocity_rmse_mm_s=1000*float(np.mean([c["velocity_rmse_m_s"] for c in rows])), cases=rows)
