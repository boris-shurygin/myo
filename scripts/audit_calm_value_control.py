"""Verify one native raw-value update against the historical implementation."""
import torch
from myo.vertical_calm_curriculum import load_curriculum
from myo.vertical_calm_value import transfer_value,ValueSettings
from myo.vertical_calm import CalmCallback


def main():
    torch.set_num_threads(1)

    parent='runs/calm_curriculum/stage1_32k/initial.zip'
    a,e,_=load_curriculum(parent,resume=True)
    a.learn(1024,reset_num_timesteps=False,callback=CalmCallback())
    expected={k:v.clone() for k,v in a.policy.state_dict().items()}
    disc={k:v.clone() for k,v in a.discriminator.state_dict().items()}
    opt=a.policy.optimizer.state_dict()
    a.get_env().close()
    b,e,_=load_curriculum(parent,resume=True)
    e=transfer_value(b,e,ValueSettings(False))
    b.learn(1024,reset_num_timesteps=False,callback=CalmCallback())
    for k,v in expected.items():
        key=k.replace('value_net.weight','value_net.linear.weight') if k=='value_net.weight' else k
        if k=='value_net.bias':key='value_net.linear.bias'
        assert torch.equal(v,b.policy.state_dict()[key]),k
    for k,v in disc.items():assert torch.equal(v,b.discriminator.state_dict()[k]),k
    other=b.policy.optimizer.state_dict()
    for p,state in opt['state'].items():
        for k,v in state.items():assert torch.equal(v,other['state'][p][k]),(p,k)
    print({'raw_matches_legacy_policy_D_RMSprop':True,'accepted':b.last_audit['accepted_steps']})
    b.get_env().close()

if __name__ == "__main__":
    main()
