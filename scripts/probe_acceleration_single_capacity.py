"""Diagnostic cloned actor regression; no teacher data enter the native PPO run."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch

from audit_acceleration_single import episode
from myo import vertical_acceleration_single as experiment
from myo.train_vertical_ppo import write_json


def run(args):
    torch.set_num_threads(1)
    model, _, meta = experiment.load(args.checkpoint)
    teacher = episode(model, teacher=(.065, 28., 9., True), record_inputs=True)
    observations = torch.tensor(teacher.pop('observations'), dtype=torch.float32)
    targets = torch.tensor(np.asarray(teacher['samples'])[:, 5:7], dtype=torch.float32)
    parameters = [p for n, p in model.policy.named_parameters() if
        n.startswith(('mlp_extractor.actor_private.', 'mlp_extractor.policy_net.', 'action_net.'))]
    original = copy.deepcopy(model.policy.state_dict())
    branches = []
    for lr in (1.5e-5, 3e-4):
        model.policy.load_state_dict(original)
        # A fresh supervised optimizer; this probes function capacity, not PPO LR.
        optimizer = torch.optim.RMSprop(parameters, lr=lr, alpha=.99, eps=1e-5)
        trace = []
        for update in range(args.updates+1):
            distribution = model.policy.get_distribution(observations).distribution
            mse = (distribution.mean-targets).square().mean()
            if update % 100 == 0:
                trace.append(dict(update=update, command_rmse=float(mse.detach().sqrt())))
            if update < args.updates:
                optimizer.zero_grad(set_to_none=True)
                (mse/.01**2).backward()
                torch.nn.utils.clip_grad_norm_(parameters, .5)
                optimizer.step()
        executed = episode(model)
        branches.append(dict(lr=lr, trace=trace, physical_execution=executed))
        print(lr,'command RMSE',trace[0]['command_rmse'],'->',trace[-1]['command_rmse'],
            'aRMSE',executed['total_acceleration_rmse_m_s2'],
            'q_end_mm',1000*executed['end_q_m'],'practical',executed['practical_pass'],flush=True)
    write_json(args.output, dict(checkpoint=str(args.checkpoint), sha256=meta['checkpoint_sha256'],
        note='actor-only supervised regression on one feasible physical execution; E/body/critic fixed; '
             'fresh optimizer, direct labels, no RL and no claim of task/context generalization',
        teacher=teacher, branches=branches))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--updates', type=int, default=2000)
    run(p.parse_args())
