"""Paired physical counterfactuals of one command: real return versus GAE."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import betaincinv
import torch

from myo import vertical_acceleration_single as experiment
from myo.train_vertical_ppo import write_json


def value(model, observation):
    with torch.no_grad():
        return float(model.policy.predict_values(torch.tensor(observation[None])).flatten()[0])


def trial(model, saved, observation, command, uniforms):
    env = experiment.SingleSkillEnv(); env.restore(saved); model.bind(env)
    rewards, values, accelerations = [], [value(model, observation)], []
    for i, uniform in enumerate(uniforms):
        if i:
            with torch.no_grad():
                d = model.policy.get_distribution(torch.tensor(observation[None])).distribution
            command = betaincinv(d.concentration1.numpy()[0], d.concentration0.numpy()[0], uniform)
        observation, reward, failed, _, info = env.step(command)
        rewards.append(reward); values.append(value(model, observation))
        accelerations.append([info['physical_time_s'], info['acceleration_m_s2'],
                              info['target_acceleration_m_s2']])
        if env.done:
            if failed:
                values[-1] = 0.
            break
    rewards, values = np.asarray(rewards), np.asarray(values)
    td = rewards+model.gamma*values[1:]-values[:-1]
    powers = model.gamma**np.arange(len(rewards))
    result = dict(raw_discounted_return=float(np.sum(powers*rewards)),
        bootstrapped_return=float(np.sum(powers*rewards)+model.gamma**len(rewards)*values[-1]),
        one_step_td=float(td[0]), gae=float(np.sum((model.gamma*model.gae_lambda)**np.arange(len(td))*td)),
        failed=failed, accelerations=accelerations)
    result.update({f'gae_lambda_{lam:g}':float(np.sum((model.gamma*lam)**np.arange(len(td))*td))
                   for lam in (.9,.95,.97,.99,1.)})
    assert abs(result['gae_lambda_1']-(result['bootstrapped_return']-values[0])) < 1e-8
    return result


def run(args):
    torch.set_num_threads(1)
    model, _, meta = experiment.load(args.checkpoint)
    env = experiment.SingleSkillEnv(); model.bind(env); observation, _ = env.reset()
    states = []
    for _ in range(round(max(args.times)/.02)+1):
        if any(abs(env.physical.time-t)<1e-8 for t in args.times):
            states.append((env.physical.time, env.snapshot(), observation.copy()))
        command, _ = model.predict(observation, deterministic=True)
        observation, *_ = env.step(command)
    results = []
    for time, saved, observation in states:
        with torch.no_grad():
            mean = model.policy.get_distribution(torch.tensor(observation[None])).distribution.mean.numpy()[0]
        pairs = []
        for seed in range(args.seeds):
            uniforms = np.random.default_rng(501+seed).uniform(1e-8,1-1e-8,(100,2))
            branches = [trial(model,saved,observation,np.clip(mean+sign*np.array([.003,-.003]),0.,1.),uniforms)
                        for sign in (-1,1)]
            pairs.append(dict(seed=501+seed, negative=branches[0], positive=branches[1]))
        summary = {}
        for key in ('raw_discounted_return','bootstrapped_return','one_step_td','gae',
                    'gae_lambda_0.9','gae_lambda_0.95','gae_lambda_0.97','gae_lambda_0.99','gae_lambda_1'):
            difference = np.array([p['positive'][key]-p['negative'][key] for p in pairs])
            summary[key] = dict(positive_minus_negative=float(difference.mean()),
                standard_error=float(difference.std(ddof=1)/np.sqrt(len(difference))),
                positive_fraction=float(np.mean(difference>0)))
        results.append(dict(time_s=time, paired_seed_count=args.seeds, summary=summary, pairs=pairs))
        print(time,summary,flush=True)
    write_json(args.output,dict(checkpoint=str(args.checkpoint),sha256=meta['checkpoint_sha256'],
        note='evaluation only; one perturbed command; future Beta samples have correct marginals '
             'and paired inverse-CDF uniforms; frozen D/critic; finite 2s rollout plus SB3 timeout value',
        states=results))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seeds',type=int,default=8)
    p.add_argument('--times',type=float,nargs='+',default=[.16,.30,.44,.58])
    run(p.parse_args())
