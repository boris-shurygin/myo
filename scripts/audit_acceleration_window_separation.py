"""Frozen D separation on known reference windows and fresh physical policy windows."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from myo import vertical_acceleration_window_continuous as e

PARENT=Path('runs/acceleration_window/ACC-WIN02')
DATA=Path('runs/acceleration_window_debug/AWC01')


def describe(x):
    return dict(count=len(x),mean=float(x.mean()),std=float(x.std()),minimum=float(x.min()),maximum=float(x.max()))


def run(output):
    output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    results=dict(method='Known11 reference windows vs fresh1024 policy windows from AWC01; no updates',cases={})
    for label,filename in (('best','best.zip'),('last','last.zip')):
        model,_,meta=e.load(PARENT/filename)
        data=dict(np.load(DATA/label/'rollout.npz'))
        assert data['next_obs'][:,27:42].all()
        real=(e.windows(e.reference())/e.ACC_SCALE).astype(np.float32)
        fake=data['next_obs'][:,12:27]
        ref=torch.tensor(e.native.skills()[0].features()[None])
        case=dict(parent_steps=meta['trained_steps'],checkpoint_sha256=e.sha256(PARENT/filename),
            data_sha256=e.sha256(DATA/label/'rollout.npz'),models={})
        for name,discriminator,encoder in (
            ('frozen_reward',model.reward_discriminator,model.reward_encoder),
            ('live_fit',model.discriminator,model.policy.mlp_extractor.encoder)):
            with torch.no_grad():
                z=encoder(ref)
                positive=discriminator(torch.tensor(real),z.expand(len(real),-1))
                negative=discriminator(torch.tensor(fake),z.expand(len(fake),-1))
                pr=(2*F.softplus(positive/20)).clamp(max=20).numpy()
                nr=(2*F.softplus(negative/20)).clamp(max=20).numpy()
                p,n=positive.numpy(),negative.numpy()
            row=dict(real_score=describe(p),policy_score=describe(n),real_reward=describe(pr),policy_reward=describe(nr),
                true_positive_fraction=float(np.mean(p>0)),true_negative_fraction=float(np.mean(n<0)),
                balanced_accuracy=float(.5*(np.mean(p>0)+np.mean(n<0))),
                pairwise_auc=float(np.mean(p[:,None]>n[None,:])+.5*np.mean(p[:,None]==n[None,:])),
                minimum_score_gap=float(p.min()-n.max()),minimum_reward_gap=float(pr.min()-nr.max()),
                discriminator_sha256=e.parameter_hash(discriminator),encoder_sha256=e.parameter_hash(encoder))
            if name=='frozen_reward':
                np.testing.assert_allclose(nr,data['raw_rewards'],rtol=0,atol=5e-7)
                row['actual_reward_replay_max_error']=float(np.max(abs(nr-data['raw_rewards'])))
            case['models'][name]=row
        results['cases'][label]=case;model.get_env().close()
    results['sources']={Path(__file__).name:e.sha256(__file__)}
    (output/'report.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    (output/Path(__file__).name).write_text(Path(__file__).read_text())
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);run(parser.parse_args().output)
