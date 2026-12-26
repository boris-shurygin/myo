"""Avoid false equilibrium from imposed zero velocities or tiny creeping steps."""
import importlib.util
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('rlmuscle_equilibrium',Path(__file__).parents[1]/'scripts/rlmuscle_equilibrium.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def run_positions(positions,speed=0.,**kwargs):
    criterion=module.GeometryStop(window=10,consecutive=3,minimum_steps=0,**kwargs)
    result=None
    for step,p in enumerate(positions):
        value=criterion.observe(step,np.array([[p,0.,0.]]),1.,1.,speed,0.)
        if value is not None:result=value
    return result


def test_stable_requires_three_windows():
    assert not run_positions([0.]*21)['converged']
    assert run_positions([0.]*31)['converged']


def test_small_steps_with_accumulated_creep_are_rejected():
    result=run_positions([i*3e-6 for i in range(31)])
    assert result['max_step_mm']<.01
    assert not result['converged']


def test_periodic_return_does_not_hide_window_motion():
    result=run_positions([30e-6*np.sin(i*2*np.pi/10) for i in range(31)],step_mm=.1)
    assert result['max_step_mm']<.1
    assert result['max_window_excursion_mm']>.02
    assert not result['converged']


def test_dynamic_speed_prevents_false_stability_at_output_frames():
    assert not run_positions([0.]*31,speed=.001)['converged']


def test_scalar_change_prevents_accepting_stationary_points():
    criterion=module.GeometryStop(window=10,consecutive=3,minimum_steps=0)
    last=None
    for step in range(31):
        value=criterion.observe(step,np.zeros((2,3)),1.+step*2e-5,1.,0.,0.)
        if value is not None:last=value
    assert last['max_step_mm']==0.
    assert not last['converged']
