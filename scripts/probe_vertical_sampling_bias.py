"""Frozen evaluation laws and activation rectification under muscle noise."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np
import torch

from myo.compact_velocity_reward import VelocityCompactEnv
from myo.compact_temporal_exploration import score
from myo.vertical_adaptation_study import StudyExecutor, load_study_pair
from myo.vertical_alternating import lower_observation
from myo.vertical_calm_compact import compact_tasks
from myo.vertical_motion_ppo import parameter_hash


class SampleExecutor(StudyExecutor):
    @torch.no_grad()
    def excitation(self, state, code):
        remaining = 5-round(self.rig.physical.time/.02) % 5
        return self.lower.predict(lower_observation(self.rig, code, remaining), deterministic=False)[0]


def evaluate(upper, lower, sampled):
    env = VelocityCompactEnv(upper.executor_bundle, split='validation')
    env.executor = (SampleExecutor if sampled else StudyExecutor)(upper.executor_bundle, lower, env)
    cases = []
    for seed in ([33000, 33001, 33002] if sampled else [33000]):
        for i, task in enumerate(compact_tasks('validation')):
            torch.manual_seed(seed+100*i)
            obs, _ = env.reset(options={'task': asdict(task)})
            rows = []; total = 0.; discount = 1.
            while not env.done:
                action, _ = upper.predict(obs, deterministic=True)
                obs, reward, failed, _, info = env.step(action)
                rows.extend(info['lower_samples'])
                total += discount*reward; discount *= .99**5
            a = np.asarray(rows); r = score(task, rows, failed)
            valid = a[:, 0] >= (task.onset_s+1 if task.family == 'step' else .4)
            stationary = a[:, 0] >= 4.
            r.update(seed=seed, signed_error_m=float((a[valid, 1]-a[valid, 3]).mean()),
                return_=float(total),
                tail_excitation=a[stationary, 5:7].mean(0).tolist(),
                tail_activation=a[stationary, 7:9].mean(0).tolist(),
                tail_activation_minus_excitation=(a[stationary, 7:9]-a[stationary, 5:7]).mean(0).tolist())
            cases.append(r)
    env.close()
    return dict(passed=sum(c['passed'] for c in cases), total=len(cases),
        rmse_m=float(np.mean([c['scored_rmse_m'] for c in cases])),
        signed_error_m=float(np.mean([c['signed_error_m'] for c in cases])),
        mean_return=float(np.mean([c['return_'] for c in cases])),
        tail_activation_minus_excitation=np.mean([c['tail_activation_minus_excitation'] for c in cases],0).tolist(),
        failures=sum(c['failed'] for c in cases), cases=cases)


def activation_probe(lower, env):
    from myo.muscle import MuscleParameters, SeriesElasticMuscle
    env.reset()
    code = env.executor.code([.5])
    x = lower_observation(env, code, 5)
    with torch.no_grad():
        distribution = lower.policy.get_distribution(torch.tensor(x[None])).distribution
        alpha = float(distribution.concentration1[0, 0]); beta = float(distribution.concentration0[0, 0])
    result = []
    for ratio in (1/9, 1., 9.):
        rng = np.random.default_rng(51000)
        commands = rng.beta(alpha*ratio, beta*ratio, 3000)
        for tau_up, tau_down in ((.015,.05), (.015,.015), (.05,.015)):
            activation = alpha/(alpha+beta)
            trace = []
            for command in commands:
                for _ in range(20):
                    tau = tau_up if command > activation else tau_down
                    activation = command+(activation-command)*math.exp(-.001/tau)
                    trace.append(activation)
            # Use the SAME input realization for the asymmetric/symmetric
            # controls. Exclude10s burn-in, compare time averages over50s.
            a = np.asarray(trace)[10000:]
            u = np.repeat(commands,20)[10000:]
            result.append(dict(concentration_ratio=ratio, tau_up=tau_up,tau_down=tau_down,
                mean_command=float(u.mean()), command_std=float(u.std()),
                mean_activation=float(a.mean()), bias=float((a-u).mean())))
        # Verify the scalar calculation against the actual series-elastic
        # muscle update (no transport here, command is already delayed).
        p = MuscleParameters(max_isometric_force=80.,optimal_fiber_length=.48,tendon_slack_length=.12,
            motor_delay=0.,activation_time_constant=.015,deactivation_time_constant=.05,
            fatigue_rate=0.,recovery_rate=0.,force_length_width=.8)
        muscle = SeriesElasticMuscle(p,.001)
        muscle.reset(.6)
        activation = muscle.activation
        for command in commands[:50]:
            for _ in range(20):
                tau = .015 if command>activation else .05
                activation=command+(activation-command)*math.exp(-.001/tau)
                muscle.step(float(command), .6)
                if abs(muscle.activation-activation)>1e-12:
                    raise AssertionError('Scalar activation differs from actual muscle')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('runs/vertical_adaptation_study'))
    args=p.parse_args(); torch.set_num_threads(1)
    paths=dict(initial='warm/initial', warm='warm/last', strong='strong_prior/last',
               wide_initial='wide_noise/initial', wide='wide_noise/last')
    results={}
    for name, relative in paths.items():
        upper, lower, env=load_study_pair(args.root/'screen'/relative)
        hashes=parameter_hash(upper.policy),parameter_hash(lower.policy)
        results[name]={mode:evaluate(upper,lower,mode=='sample') for mode in ('mean','sample')}
        (args.root/'sampling_bias.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
        if name=='initial':
            results['activation_probe']=activation_probe(lower,env)
        assert hashes==(parameter_hash(upper.policy),parameter_hash(lower.policy))
        env.close()
        (args.root/'sampling_bias.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
        print(name,{m:{k:v for k,v in r.items() if k!='cases'} for m,r in results[name].items()},flush=True)
