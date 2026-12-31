"""Frozen hierarchy recovery after external force pulses on the vertical load."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from . import goal_skill_upper as u

ROOT = u.ROOT
PROTOCOL = ROOT / 'docs/goal-skill-disturbance-protocol.md'
OUT = ROOT / 'runs/goal_skill_disturbance/GSD01'
UPPER = u.OUT / 'best.zip'
UPPER_SHA = 'aa3a13560289ea17aec3c65afbee68ea53da8b2b5c57d305493ec8722c1efdc6'
FORCES = (.2, 1., 5., 10.)
DURATIONS = (.010, .040, .200, .800)
ONSETS = (.8, 3.)
FINE_COLUMNS = ['time_s', 'dt_s', 'external_force_N', 'q_m', 'v_m_s',
                'excitation0', 'excitation1', 'delivered0', 'delivered1',
                'activation0', 'activation1', 'tendon_force0_N', 'tendon_force1_N',
                'tendon_strain0', 'tendon_strain1', 'lower_q_m', 'lower_v_m_s', 'skill']
SOURCES = tuple(dict.fromkeys((PROTOCOL, Path(__file__),
    ROOT / 'scripts/evaluate_goal_skill_disturbance.py', *u.SOURCES,
    *(ROOT / f'src/myo/{name}.py' for name in ('vertical_muscles', 'muscle', 'delay',
        'fatigue', 'vertical_servo_skills', 'vertical_kinematic_skills',
        'vertical_five_skills_relative')))))


@dataclass(frozen=True)
class Pulse:
    force_N: float
    duration_s: float
    onset_s: float

    @property
    def end_s(self):
        return self.onset_s + self.duration_s

    @property
    def key(self):
        return f'F{self.force_N:+g}_D{round(self.duration_s*1000)}_T{round(self.onset_s*1000)}'


def pulses():
    return [Pulse(sign * force, duration, onset) for onset in ONSETS
            for sign in (-1, 1) for duration in DURATIONS for force in FORCES]


def case_id(task, pulse):
    return task.name + '__' + pulse.key


def state_hash(value):
    digest = hashlib.sha256()

    def add(x):
        if isinstance(x, torch.Tensor):
            add(x.detach().cpu().numpy())
        elif isinstance(x, np.ndarray):
            digest.update(str((x.dtype.str, x.shape)).encode())
            digest.update(x.tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=repr):
                add(k)
                add(x[k])
        elif isinstance(x, (tuple, list)):
            digest.update(type(x).__name__.encode())
            for item in x:
                add(item)
        else:
            digest.update((type(x).__name__ + ':' + repr(x)).encode())

    add(value)
    return digest.hexdigest()


def identities(model, stack):
    return dict(upper=u.native.parameter_hash(model.policy), frozen=u.identities(stack),
                optimizer=state_hash(model.policy.optimizer.state_dict()),
                timesteps=model.num_timesteps, updates=model._n_updates)


def load_frozen():
    if u.similarity.sha(UPPER) != UPPER_SHA:
        raise ValueError('Use the preselected GSU01 best122880 checkpoint')
    stack = u.load_stack()
    model, env, meta = u.load(UPPER, stack)
    model.get_env().close()
    model.policy.eval().requires_grad_(False)
    return model, stack, meta


def contract(model, stack):
    return dict(study='GOAL-SKILL-DISTURBANCE-01', version='1.0',
        parent_sha=UPPER_SHA, identities=identities(model, stack), parent=u.contract(stack),
        tasks=[asdict(t) for t in u.compact_tasks('test')],
        force_grid_N=list(FORCES), durations_s=list(DURATIONS), onsets_s=list(ONSETS),
        signs=[-1, 1], episodes=512, controls=8, updates=0,
        execution='upper argmax100ms / middle mean20ms / muscle mean5ms / physics1ms',
        force='world-Z force on load body, no torque; applied on exact 5ms intervals',
        success='native survival and all final500ms samples within2mm/10mm_s',
        recovery='first continuous500ms within2mm/10mm_s after force end',
        coverage='report +/-18mm excursions; continue until native failure or6s',
        trace_columns=u.TRACE_COLUMNS, fine_columns=FINE_COLUMNS,
        sources={str(p.relative_to(ROOT)):u.similarity.sha(p) for p in SOURCES})


class DisturbanceEnv(u.GoalEnv):
    """Keep the parent clocks/reward; log coverage exits without terminating."""

    def step(self, action):
        if self.done:
            raise RuntimeError('Reset the terminated disturbance episode')
        skill = int(np.asarray(action).item())
        if not self.action_space.contains(skill):
            raise ValueError('Unknown skill')
        rows, guards = [], []
        failed = False
        for _ in range(u.REPEAT):
            target = self.target(skill)
            self.active_target, self.active_skill = target, skill
            _, bad, _ = self.world.step_targets(target[None])
            self.steps += 1
            p = self.physical
            q, v = p.position, p.velocity
            failed = bool(bad[0])
            goal = np.asarray(self.motion.reference(self.steps * u.DT))
            style = self.scores()
            cost = float(((q-goal[0])/.005)**2 + .25*((v-goal[1])/.010)**2)
            reward = -min(cost, 25) + .15*float(style.max())
            strain = (p.path_lengths()-p.fiber_lengths()-.12)/.12
            rows.append([self.steps*u.DT, q, v, *goal, skill, *target,
                         float(style.max()), float(style[skill]), cost, reward, failed,
                         *p.excitation, *p.delivered, *p.activation, *p.forces(), *strain])
            guards.append(not -.018 <= q <= .018)
            if not np.isfinite(rows[-1]).all():
                raise RuntimeError('Non-finite physics; stop the registered evaluation')
            if failed or self.steps >= u.END:
                break
        self.last_code = skill
        self.done = failed or self.steps >= u.END
        penalty = u.failure_penalty(self.steps, len(rows)) if failed else 0.
        return (self.observation(), float(np.asarray(rows)[:, 11].sum()/u.REPEAT)-penalty,
                self.done, False, dict(rows=rows, physical_failure=failed, coverage=guards))


class ForcePulse:
    """Apply force at existing muscle ticks, retaining every native 1ms step."""

    def __init__(self, env, pulse):
        self.env, self.pulse = env, pulse
        self.plant = env.physical
        self.original = self.plant.step
        joint = mujoco.mj_name2id(self.plant.model, mujoco.mjtObj.mjOBJ_JOINT, 'height')
        self.body = int(self.plant.model.jnt_bodyid[joint])
        self.origin_s = self.plant.time - env.steps*u.DT
        self.fine = []

    def __enter__(self):
        p = self.plant
        assert p.config.frame_skip == 5 and p.config.physics_dt == .001
        for t in (self.pulse.onset_s, self.pulse.end_s):
            assert abs(t/.005-round(t/.005)) < 1e-8
        assert not p.data.xfrc_applied.any()
        p.step = self.step
        return self

    def step(self, command):
        p = self.plant
        started = p.time
        tick = round((started-self.origin_s)/.001)
        assert tick % 5 == 0
        first = round(self.pulse.onset_s/.001)
        end = round(self.pulse.end_s/.001)
        force = self.pulse.force_N if first <= tick < end else 0.
        p.data.xfrc_applied[self.body, 2] = force
        try:
            return self.original(command)
        finally:
            elapsed = p.time-started
            strain = (p.path_lengths()-p.fiber_lengths()-.12)/.12
            self.fine.append([p.time-self.origin_s, elapsed, force, p.position, p.velocity,
                              *p.excitation, *p.delivered, *p.activation, *p.forces(), *strain,
                              *self.env.active_target, self.env.active_skill])
            p.data.xfrc_applied[self.body] = 0.

    def __exit__(self, *exc):
        self.plant.step = self.original
        self.plant.data.xfrc_applied[:] = 0.


@torch.no_grad()
def finish(env, model, pulse):
    rows = []
    with ForcePulse(env, pulse) as port:
        while not env.done:
            action = model.predict(env.observation(), deterministic=True)[0]
            _, _, _, _, info = env.step(action)
            rows.extend(info['rows'])
    return np.asarray(rows, dtype=float), np.asarray(port.fine, dtype=float)


@torch.no_grad()
def controls(model, stack):
    env = DisturbanceEnv(stack, 'test')
    bank = {}
    try:
        for task in u.compact_tasks('test'):
            env.reset(seed=0, options=dict(task=asdict(task)))
            snapshots = {0.: copy.deepcopy(env.snapshot())}
            rows, fine = [], []
            with ForcePulse(env, Pulse(0., .01, .8)) as port:
                while not env.done:
                    action = model.predict(env.observation(), deterministic=True)[0]
                    _, _, _, _, info = env.step(action)
                    rows.extend(info['rows'])
                    time = round(env.steps*u.DT, 6)
                    if time in ONSETS:
                        snapshots[time] = copy.deepcopy(env.snapshot())
                fine = np.asarray(port.fine, dtype=float)
            a = np.asarray(rows, dtype=float)
            bank[task.name] = dict(task=asdict(task), rows=a, fine=fine, snapshots=snapshots)
    finally:
        env.close()
    return bank


def continuation(env, model, baseline, pulse, *, use_prefix=True):
    onset = pulse.onset_s if use_prefix else 0.
    env.restore(copy.deepcopy(baseline['snapshots'][onset]))
    rows, fine = finish(env, model, pulse)
    prefix = baseline['rows'][baseline['rows'][:, 0] <= onset+1e-10]
    fine_prefix = baseline['fine'][baseline['fine'][:, 0] <= onset+1e-10]
    return np.vstack((prefix, rows)), np.vstack((fine_prefix, fine))


def summarize(task, pulse, rows, fine, baseline):
    a, f = np.asarray(rows), np.asarray(fine)
    original = u.report_case(task, a)
    error = a[:, 1:3]-a[:, 3:5]
    good = (abs(error[:, 0]) <= .002) & (abs(error[:, 1]) <= .010)
    completed = a[-1, 0] >= 6.-1e-9
    failed = bool(a[:, 12].any())
    final = a[:, 0] >= 5.5-1e-9
    final_second = a[:, 0] >= 5.-1e-9
    coverage = abs(a[:, 1]) > .018
    fine_coverage = abs(f[:, 3]) > .018
    after = a[:, 0] >= pulse.onset_s-1e-9
    post_force = a[:, 0] >= pulse.end_s-1e-9
    recovery_delay = confirmed_delay = None
    start = None
    for i in np.flatnonzero(post_force):
        if not good[i]:
            start = None
        elif start is None:
            start = i
        if start is not None and a[i, 0]-a[start, 0] >= .5-1e-9:
            recovery_delay = float(max(0., a[start, 0]-pulse.end_s))
            confirmed_delay = float(max(0., a[i, 0]-pulse.end_s))
            break
    passed = bool(completed and not failed and final.any() and good[final].all())
    aligned = baseline['rows'][:len(a)]
    np.testing.assert_allclose(a[:, 0], aligned[:, 0], rtol=0, atol=1e-14)
    active = abs(f[:, 2]) > 0
    delivered_J = float(np.sum(f[:, 1]*f[:, 2]))
    expected_force = np.where((np.rint((f[:, 0]-f[:, 1])/.001) >= round(pulse.onset_s/.001)) &
                              (np.rint((f[:, 0]-f[:, 1])/.001) < round(pulse.end_s/.001)), pulse.force_N, 0.)
    np.testing.assert_array_equal(f[:, 2], expected_force)
    if completed:
        np.testing.assert_allclose(delivered_J, pulse.force_N*pulse.duration_s, atol=1e-10, rtol=0)
    return dict(id=case_id(task, pulse), task=asdict(task), pulse=asdict(pulse),
        passed=passed, native_failed=failed, completed=bool(completed),
        end_time_s=float(a[-1, 0]), final_fraction=float(good[final].mean()) if final.any() else 0.,
        final_second_fraction=float(good[final_second].mean()) if final_second.any() else 0.,
        final_error_mm=float(error[-1, 0]*1000), final_v_error_mm_s=float(error[-1, 1]*1000),
        final_style=float(a[final, 8].mean()) if final.any() else None,
        recovery_delay_s=recovery_delay, recovery_confirmed_delay_s=confirmed_delay,
        peak_goal_error_mm=float(np.max(abs(error[after, 0]))*1000),
        peak_control_deviation_mm=float(np.max(abs(a[after, 1]-aligned[after, 1]))*1000),
        peak_speed_mm_s=float(np.max(abs(f[f[:, 0] >= pulse.onset_s-1e-9, 4]))*1000),
        coverage_exit=bool(fine_coverage.any() or coverage.any()),
        first_coverage_exit_s=float(f[np.flatnonzero(fine_coverage)[0], 0]) if fine_coverage.any() else None,
        planned_impulse_N_s=pulse.force_N*pulse.duration_s, delivered_impulse_N_s=delivered_J,
        delivered_duration_s=float(f[active, 1].sum()),
        strict_parent_passed=bool(original['passed'] and not fine_coverage.any()),
        parent_fraction=original['fraction'], parent_style=original['style'], M=original['M'],
        skill_counts=original['skill_counts'], switches=original['switches'])
