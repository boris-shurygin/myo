"""Protect the q/v hierarchy interface and exact continuation with frozen lower."""
from unittest.mock import patch

import numpy as np
import torch

from myo import vertical_kinematic_servo as lower
from myo import vertical_kinematic_error as error_lower
from myo import vertical_kinematic_reward as reward_lower
from myo import vertical_kinematic_skills as s
from servo_fixture import dataset


def build(dataset,view='absolute'):
    data=s.ServoDataset(dataset,expected_sha=s.sha256(dataset))
    runtime=reward_lower if view=='reward_speed50' else error_lower if view=='target_minus_actual' else lower
    muscle,original=runtime.make_model(dataset,n_steps=32,n_epochs=1)
    muscle.policy.requires_grad_(False)
    identity=dict(policy_sha256=s.parameter_hash(muscle.policy),fixture=True,
        goal_view='absolute' if view=='absolute' else 'target_minus_actual',contract=dict(schema=runtime.SCHEMA))
    model,env=s.make_model(data,muscle,identity,n_steps=32,n_epochs=1)
    return data,muscle,original,identity,model,env


def test_qv_hierarchy_resume_keeps_frozen_lower_and_next_joint_update(dataset,tmp_path):
    torch.set_num_threads(1)
    data,muscle,original,identity,model,env=build(dataset)
    def d_step(item):
        h=torch.as_tensor(item.bank_h[:16]);r=torch.as_tensor(item.bank_r[:16])
        with torch.no_grad():z=item.policy.mlp_extractor.encoder(r)
        loss=(item.discriminator(h,z)-1).square().mean()
        item.disc_optimizer.zero_grad(set_to_none=True);loss.backward();item.disc_optimizer.step()
    # Tiny fixture has no distinct bad trajectories. Actual bootstrap QA is a study gate.
    with patch.object(s.SkillPPO,'fit_discriminator',return_value=dict(ready=True,updates=0)), \
         patch.object(s.SkillPPO,'physical_bootstrap_audit',return_value=dict(passed=True,pairs=32,
             native_ranked_better_fraction=1.,reward_margin=.1)):
        model.learn(32);model.pending_h,model.pending_r=[],[]
        model.learn(32,reset_num_timesteps=False);d_step(model)
        assert model.accepted_steps>0
        path=tmp_path/'skills.zip';s.save(model,env,path)
        model.learn(32,reset_num_timesteps=False);d_step(model)
        weights=s.parameter_hash(model.policy);disc=s.parameter_hash(model.discriminator)
        physical=env.physical.state().copy()
        original_dataset=s.ServoDataset
        def fixture(path):return original_dataset(path,expected_sha=s.sha256(path))
        with patch.object(s,'ServoDataset',fixture):
            restored,other,_=s.load(path,muscle,identity,resume=True)
        restored.learn(32,reset_num_timesteps=False);d_step(restored)
        assert s.parameter_hash(restored.policy)==weights
        assert s.parameter_hash(restored.discriminator)==disc
        assert s.parameter_hash(muscle.policy)==identity['policy_sha256']
        np.testing.assert_array_equal(other.physical.state(),physical)
        other.close()
    env.close();original.close()
