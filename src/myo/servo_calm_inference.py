"""Execute a learned skill from its code, independently of the reference encoder."""
import numpy as np
import torch

from .vertical_acceleration_window import PreciseBeta
from .vertical_servo_skills import TARGET_CENTER, TARGET_SCALE


@torch.no_grad()
def muscle_task_from_code(model,state,code,*,deterministic=True):
    """Return absolute [fiber lengths2, fiber velocities2] in SI units.

    A future goal policy can supply unit8 codes directly. This function does
    not call E, D or the critic, and does not change any policy parameters.
    """
    state=torch.as_tensor(np.asarray(state),dtype=torch.float32)
    code=torch.as_tensor(np.asarray(code),dtype=torch.float64)
    single=state.ndim==1
    if single:state,code=state[None],code[None]
    if state.shape[-1]!=24 or code.shape[-1]!=8:
        raise ValueError('Skill interface requires state24 and code8')
    if not torch.allclose(code.norm(dim=-1),torch.ones(code.shape[0],dtype=code.dtype),atol=1e-5,rtol=0):
        raise ValueError('CALM skill codes must lie on the unit sphere')
    features=model.policy.mlp_extractor.policy_net(torch.cat((state,code),-1))
    distribution=PreciseBeta(model.concentration)
    distribution.action_dim=4
    distribution.proba_distribution(model.policy.action_net(features))
    action=distribution.get_actions(deterministic).numpy()
    targets=TARGET_CENTER+(2*action-1)*TARGET_SCALE
    return targets[0] if single else targets
