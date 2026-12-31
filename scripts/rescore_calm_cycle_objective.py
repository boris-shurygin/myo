"""Score the SAME native full/partial motions under a new frozen E/D checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import SCALES
from myo.vertical_calm_gate import load_gate
from myo.vertical_calm_stationary import load_stationary
from myo.vertical_calm_motion_sampling import load_motion_sampling
from myo.vertical_calm_history import load_history
from myo.vertical_calm_vector import load_vector
from myo.vertical_calm_direction import load_direction
from myo.vertical_calm_curriculum import load_curriculum
from myo.vertical_motion_ppo import parameter_hash
from audit_calm_cycle_objective import ALIGNMENTS, VARIANTS, causal_histories, score_histories


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit',type=Path,default=Path('runs/calm_cycle_objective'))
    p.add_argument('--controller',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    summary=json.loads((args.audit/'summary.json').read_text())
    source=Path(__file__).with_name('audit_calm_cycle_objective.py')
    if summary['source_sha256']!=hashlib.sha256(source.read_bytes()).hexdigest():
        raise ValueError('Native audit source identity mismatch')
    metadata=json.loads(Path(str(args.controller)+'.metadata.json').read_text())
    loader=(load_curriculum if 'curriculum_training' in metadata else
            load_direction if 'direction_training' in metadata else
            load_history if 'history_training' in metadata else
            load_motion_sampling if 'motion_sampling_training' in metadata else
            load_stationary if 'stationary_training' in metadata else load_gate)
    torch.set_num_threads(1)
    if metadata['contract'].get('schema')=='myo.vertical_calm_vector.v1':
        model,metadata=load_vector(args.controller)
        env=model.get_env().envs[0].unwrapped
    else:model,env,metadata=loader(args.controller)
    if env.physical.contract()!=summary['physical_contract']:
        raise ValueError('Rescoring physics/timing mismatch')
    before=parameter_hash(model.policy),parameter_hash(model.discriminator)
    rows=[]
    with np.load(args.audit/'traces.npz') as raw,torch.no_grad():
        for i,episode in enumerate(summary['episodes']):
            histories={v:(causal_histories(raw[f'{i}_{v}_qv'])/SCALES).reshape(-1,20) for v in VARIANTS}
            for alignment in ALIGNMENTS:
                reference=raw[f'{i}_{alignment}_reference']
                codes=model.policy.mlp_extractor.encoder(torch.tensor(reference)).numpy()
                rewards={v:score_histories(model,histories[v],codes)[1] for v in VARIANTS}
                for region in ('active','complete_cycles','second_cycle'):
                    mask=raw[f'{i}_mask_{region}']
                    ticks=np.flatnonzero(mask)
                    discount=.99**(ticks-ticks[0])
                    for variant in VARIANTS:
                        rows.append(dict(task=episode['task']['name'],alignment=alignment,region=region,
                            variant=variant,reward_mean=float(rewards[variant][mask].mean()),
                            discounted_return=float(np.sum(rewards[variant][mask]*discount))))
    aggregate=[]
    for alignment in ALIGNMENTS:
        for region in ('active','complete_cycles','second_cycle'):
            full=[r for r in rows if r['alignment']==alignment and r['region']==region and r['variant']=='full']
            for variant in VARIANTS[1:]:
                other=[r for r in rows if r['alignment']==alignment and r['region']==region and r['variant']==variant]
                delta=np.array([f['reward_mean']-o['reward_mean'] for f,o in zip(full,other)])
                returns=np.array([f['discounted_return']-o['discounted_return'] for f,o in zip(full,other)])
                aggregate.append(dict(alignment=alignment,region=region,variant=variant,
                    full_above=int(np.sum(delta>1e-6)),full_return_above=int(np.sum(returns>1e-6)),
                    mean_reward_margin=float(delta.mean()),mean_return_margin=float(returns.mean()),total=len(full)))
    assert before==(parameter_hash(model.policy),parameter_hash(model.discriminator))
    write_json(args.output,dict(controller_sha256=metadata['checkpoint_sha256'],
        native_trace_sha256=hashlib.sha256((args.audit/'traces.npz').read_bytes()).hexdigest(),
        weights_unchanged=True,rows=rows,aggregate=aggregate,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        note='Original native trajectories; re-encoded references with current E; no new physics or training'))
    print([r for r in aggregate if r['region']=='active' and r['variant']=='hold_center'])
    model.get_env().close()


if __name__=='__main__':main()
