"""Shared physical corpus fixture for the retained vertical-servo regressions."""
import numpy as np
import pytest
import torch

from myo import vertical_length_ppo as e


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    torch.set_num_threads(1)
    plant = e.VerticalMuscles(e.VerticalConfig(variant=4))
    plant.reset()
    history = np.tile(plant.excitation, (4, 1))
    samples, snapshots, histories, commands = [], [], [], []
    velocity = np.zeros(2)
    for frame in range(301):
        samples.append(np.r_[plant.time, plant.fiber_lengths(), velocity, plant.position, plant.velocity])
        snapshots.append(plant.snapshot()); histories.append(history.copy())
        if frame == 300:
            break
        command = plant.command_for_force(9.81+.3*np.sin(frame/12), 5.)
        before = plant.fiber_lengths().copy()
        plant.step(command)
        velocity = (plant.fiber_lengths()-before)/.02
        commands.append(command.copy())
        history = np.vstack((history[1:], command))
    clip = dict(name="toy_sine", family="sine", samples=np.asarray(samples), snapshots=snapshots,
                histories=np.asarray(histories), commands=np.asarray(commands))
    bundle = dict(schema=e.SCHEMA, physics=plant.contract(),
                  records={split: [clip] for split in ("train", "validation", "test")})
    path = tmp_path_factory.mktemp("length-servo")/"dataset.pt"
    torch.save(bundle, path)
    return path
