"""Protect the corrected generalized task and real PPO continuation."""
import copy

import numpy as np
import pytest
import torch

from myo import vertical_kinematic_servo as e
from servo_fixture import dataset


def test_kinematic_goals_causal_sensors_timing_and_reward(dataset):
    env=e.KinematicEnv(dataset)
    obs,_=env.reset(seed=0,options=dict(clip_index=0,start_frame=90))
    assert obs.shape==(29,)
    np.testing.assert_array_equal(obs[:2],(env.clip['samples'][90,5:7]/[.05,.1]).astype(np.float32))
    explicit=env.observation(.01,.02)
    clip=env.clip
    changed=copy.deepcopy(clip)
    changed['samples'][:,1:5]+=100
    changed['samples'][91:,5:7]+=100
    changed['commands'][:]=0
    env.clip=changed
    np.testing.assert_array_equal(env.observation(),obs)
    np.testing.assert_array_equal(env.observation(.01,.02),explicit)
    env.clip=clip
    before=env.physical.time
    for micro in range(4):
        _,reward,_,_,info=env.step(clip['commands'][90])
        assert info['reward_boundary']==(micro==3)
        if micro<3:assert reward==0
    assert env.physical.time-before==pytest.approx(.02,abs=1e-14)
    assert env.frame==91
    assert info['cost']==pytest.approx(e.tracking_cost(info['q_m'],info['v_m_s'],*clip['samples'][91,5:7]))
    assert info['cost']<1e-20
    assert reward==pytest.approx(1,abs=1e-14)
    assert env.physical.config.motor_delay_s==.04
    env.close()


def test_small_qv_policy_resume_keeps_exact_next_ppo_and_clock_is_private(dataset,tmp_path):
    torch.set_num_threads(1)
    model,env=e.make_model(dataset,n_steps=128,n_epochs=1)
    assert model.initialization['actor_parameters_with_head']==2116
    assert model.policy.mlp_extractor.policy_net[0].in_features==28
    assert model.policy.mlp_extractor.value_net[0].in_features==29
    x=torch.tensor(np.tile(model._last_obs[0],(2,1)));x[:,-1]=torch.tensor([0.,1.])
    with torch.no_grad():means=model.policy.get_distribution(x).distribution.mean
    torch.testing.assert_close(means[0],means[1],atol=0,rtol=0)
    model.learning_rate=1e-6;model._setup_lr_schedule()
    model.concentration=729.;model.install_exploration()
    model.learn(128,reset_num_timesteps=False)
    assert model.last_audit['accepted_steps']>0
    path=tmp_path/'policy.zip';e.save(model,env,path)
    model.learn(128,reset_num_timesteps=False)
    weights=e.parameter_hash(model.policy);physical=env.physical.state().copy()
    rollout=copy.deepcopy(model.rollout_buffer.__dict__)
    restored,other,_=e.load(path,resume=True)
    restored.learn(128,reset_num_timesteps=False)
    assert e.parameter_hash(restored.policy)==weights
    np.testing.assert_array_equal(other.physical.state(),physical)
    for name in ('observations','actions','rewards','returns','advantages','log_probs','values'):
        np.testing.assert_array_equal(getattr(restored.rollout_buffer,name),rollout[name])
    metadata=path.with_suffix('.zip.metadata.json')
    metadata.write_text(metadata.read_text().replace('target_q_m/.05','wrong_units'))
    with pytest.raises(ValueError,match='contract mismatch'):e.load(path)
    env.close();other.close()
