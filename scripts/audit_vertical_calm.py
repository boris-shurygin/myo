"""Read-only counterfactual audit over all unambiguous reference-code pairs."""
import argparse
from pathlib import Path

import numpy as np
import torch

from myo.train_vertical_calm import load_training_calm
from myo.train_vertical_ppo import write_json
from myo.vertical_calm import reference_bank,features,HISTORY_TIMES,incompatible_history
from myo.vertical_motion_ppo import parameter_hash


def audit(model,stage,split):
    entries,clips,_=reference_bank(stage,split)
    index=np.linspace(0,len(entries)-1,128,dtype=int)
    h=torch.as_tensor(np.stack([features(entries[i][0],entries[i][1]+.8+HISTORY_TIMES) for i in index]))
    r=torch.as_tensor(clips[index])
    with torch.no_grad():
        z=model.policy.mlp_extractor.encoder(r)
        matched=model.discriminator(h,z)
        negatives=[];paired=[];margins=[];eligible=torch.zeros(128,dtype=torch.bool)
        for offset in range(1,128):
            wrong=r.roll(offset,0)
            valid=((r-wrong).square().mean(-1)>.1)&incompatible_history(h,wrong)
            if not valid.any():continue
            prediction=model.discriminator(h,z.roll(offset,0))
            negatives.append(prediction[valid]);paired.append(matched[valid])
            margins.append(matched[valid]-prediction[valid]);eligible|=valid
        negative=torch.cat(negatives);positive=torch.cat(paired);delta=torch.cat(margins)
    return {'real_histories':128,'candidate_wrong_pairs':128*127,
            'unambiguous_wrong_pairs':len(negative),'histories_with_wrong_pairs':int(eligible.sum()),
            'real_accuracy':float((matched>0).float().mean()),
            'wrong_accuracy':float((negative<0).float().mean()),
            'paired_classification_accuracy':float(((positive>0)&(negative<0)).float().mean()),
            'paired_ranking_accuracy':float((delta>0).float().mean()),
            'matched_minus_wrong_logit':float(delta.mean()),
            'protocol':'all127 cyclic pairings of128 stratified clips, same existing overlap/exclusion thresholds; histories are correlated labels, not independent episodes'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();torch.set_num_threads(1)
    if args.output.exists():raise FileExistsError(args.output)
    model,env,meta=load_training_calm(args.controller)
    unchanged=parameter_hash(model.policy),parameter_hash(model.discriminator)
    result={'checkpoint_sha256':meta['checkpoint_sha256'],'no_training':True,
            'splits':{s:audit(model,env.stage,s) for s in ('train','validation')}}
    assert unchanged==(parameter_hash(model.policy),parameter_hash(model.discriminator))
    args.output.parent.mkdir(parents=True,exist_ok=True);write_json(args.output,result)
    print(result,flush=True);model.get_env().close()


if __name__=='__main__':main()
