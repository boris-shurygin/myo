"""One code per behavior across contexts; do not silently restore a reference clock."""

import numpy as np
import torch
import copy

from myo import vertical_five_skills as n
from myo import vertical_five_skills_relative as relative
from test_vertical_kinematic_skills import build
from servo_fixture import dataset


def toy_bank(data,lower,identity):
    world=n.base.World(data,lower,identity);starts={};demos={}
    for split,positions in n.CONTEXTS.items():
        starts[split]=[];demos[split]=[]
        for context,q in enumerate(positions):
            world.servos[0].reset_position(q)
            world.history[0]=[q,0.];world.targets[0]=(np.array([q,0])-n.TARGET_CENTER)/n.TARGET_SCALE
            starts[split].append(world.snapshot())
            for k,v in enumerate(n.SPEEDS):
                h=np.tile(np.c_[q-v*np.arange(16)*.02,np.full(16,v)]/[.05,.1],(45,1,1)).reshape(45,32)
                demos[split].append(dict(skill=k,context=context,histories=h.astype(np.float32)))
    world.close();return dict(starts=starts,demonstrations=demos,references=n.canonical_references())


def test_acceptance_distinguishes_hold_directions_and_speed_without_endpoint_target():
    trace=np.zeros((40,14));trace[:,13]=np.arange(6,46)
    trace[:,1]=.004+.005*np.arange(40)*.02;trace[:,2]=.005
    assert n.metrics(trace,.004,1)['passed']
    assert not n.metrics(trace,.004,2)['passed']
    assert not n.metrics(trace,.004,3)['passed']
    shifted=trace.copy();shifted[:,1]+=.01
    assert n.metrics(shifted,.014,1)['passed']
    trace[:,1]=.004;trace[:,2]=0.
    assert n.metrics(trace,.004,0)['passed']
    trace[-1,1]+=.004
    assert not n.metrics(trace,.004,0)['passed']


def test_relative_commands_match_absolute_lower_execution_and_keep_actual_history(dataset):
    torch.set_num_threads(1)
    data,lower,original,identity,unused,unused_env=build(dataset,'reward_speed50')
    bank=toy_bank(data,lower,identity)
    model,env=relative.make_model(data,lower,identity,bank,n_steps=32,n_epochs=1)
    env.burnin_predictor=lambda obs:np.array([.5,.5])
    env.reset(seed=0,options=dict(skill=0,context=0))
    obs=env.observation()
    with torch.no_grad():code=model.policy.mlp_extractor.encode(torch.as_tensor(obs[None]))[0].numpy()
    predicted=model.predict(obs,deterministic=True)[0]
    np.testing.assert_allclose(relative.task_from_code(model,obs[:18],code),
                               relative.physical_target(float(obs[0])*.05,predicted),rtol=0,atol=1e-12)
    world=n.base.World(data,lower,identity);world.restore(copy.deepcopy(env.world.snapshot()))
    for action in (np.array([.5,.5]),np.array([.65,.8]),np.array([.25,.25])):
        q=env.physical.position;target=relative.physical_target(q,action)
        if action[0]==.5:assert target[0]==q
        _,_,failed,_,info=env.step(action);world.step_targets(target[None])
        assert not failed
        np.testing.assert_array_equal(info['target'],target)
        np.testing.assert_array_equal(env.physical.state(),world.plants[0].state())
        np.testing.assert_array_equal(env.world.targets,world.targets)
        np.testing.assert_array_equal(env.world.history,world.history)
    world.close();env.close();original.close();unused_env.close()
