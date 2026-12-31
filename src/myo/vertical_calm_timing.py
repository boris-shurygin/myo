"""Explicit conditioning-duration experiment; motor and physical timing unchanged."""
import copy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from .vertical_calm import CalmEnv,CalmPPO,contract,load_calm
from .vertical_motion_ppo import parameter_hash


class TimedCalmEnv(CalmEnv):
    def __init__(self,stage=0,split='train',hold_steps=(50,150)):
        super().__init__(stage,split)
        self.hold_steps=tuple(map(int,hold_steps))
        if not 10<=self.hold_steps[0]<=self.hold_steps[1]<=250:
            raise ValueError('Condition duration must be200..5000ms')

    def _condition(self):
        super()._condition()
        if not self.tracking:
            self.next_switch=round(self.physical.time/.02)+int(self.np_random.integers(
                self.hold_steps[0],self.hold_steps[1]+1))

    def contract(self):
        return {**super().contract(),'schema':'myo.vertical_calm_timing.v1',
                'actual_code_switch_steps':list(self.hold_steps),
                'change':'only held reference-code duration; native motor/FIFO/activation law unchanged',
                'timing_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def transfer_duration(model,old,hold_steps,parent_sha):
    saved=old.snapshot();rewards=copy.deepcopy(model.get_env().envs[0].rewards)
    env=TimedCalmEnv(old.stage,old.split,hold_steps)
    env.restore(saved)
    # The active command/observation is preserved. Extend only its remaining
    # holding interval; no future queued muscle command is edited.
    env.next_switch=max(env.next_switch,round(env.physical.time/.02)+env.hold_steps[0])
    if not np.array_equal(old.observation(),env.observation()):raise RuntimeError('Condition transfer changed observation')
    model.set_env(env,force_reset=False);model.bind(env)
    wrapper=model.get_env().envs[0];wrapper.needs_reset=env.done;wrapper.rewards=rewards
    model.condition_duration_transfer={'parent_sha256':parent_sha,'hold_steps':list(hold_steps),
                                        'same_weights_optimizer_physics_fifo_and_observation':True}
    old.close()
    return env


def load_calm_runtime(path,*,resume=False):
    path=Path(path);meta=json.loads(Path(str(path)+'.metadata.json').read_text())
    if meta['contract']['environment']['schema']=='myo.vertical_calm.v1':return load_calm(path,resume=resume)
    if meta['contract']['environment']['schema']!='myo.vertical_calm_timing.v1':
        raise ValueError('Unknown CALM conditioning-time contract')
    env=TimedCalmEnv(meta['stage'],hold_steps=meta['contract']['environment']['actual_code_switch_steps'])
    expected=contract(env,meta['contract']['predictor_identity'])
    if expected!=meta['contract'] or hashlib.sha256(path.read_bytes()).hexdigest()!=meta['checkpoint_sha256']:
        raise ValueError('Timed CALM checkpoint contract/identity mismatch')
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    model=CalmPPO.load(path,env=env,device='cpu',force_reset=False)
    if (model.calm_contract!=expected or model.num_timesteps!=meta['trained_steps'] or
        parameter_hash(model.policy)!=meta['policy_weights_sha256'] or
        parameter_hash(model.discriminator)!=meta['discriminator_weights_sha256']):
        raise ValueError('Timed CALM runtime identity mismatch')
    saved=model.runtime_checkpoint;env.restore(saved['environment']);model.bind(env)
    wrapper=model.get_env().envs[0];wrapper.needs_reset=env.done;wrapper.rewards=saved['monitor_rewards']
    rng=(saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model,env,meta
