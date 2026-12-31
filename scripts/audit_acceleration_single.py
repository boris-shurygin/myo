"""Read-only physical reward/credit probes for the single motor-task study."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Beta

from myo import vertical_acceleration_single as experiment
from myo.train_vertical_ppo import write_json


def episode(model, *, teacher=None, bump=0., bump_phase=None, record_inputs=False,
            constant_preload=False, noise_seed=None, teacher_blend=1.):
    env = experiment.SingleSkillEnv(); model.bind(env)
    observation, _ = env.reset(); rows, inputs = [], []
    preload = env.physical.excitation.copy()
    fixed_preload = preload.copy()
    rng = np.random.default_rng(noise_seed)
    while not env.done:
        if record_inputs:
            inputs.append(observation.copy())
        if constant_preload:
            command = preload
        elif teacher is None:
            command, _ = model.predict(observation, deterministic=True)
            if bump_phase is not None and bump_phase[0] <= env.physical.time < bump_phase[1]:
                command = np.clip(command+np.array([bump, -bump]), 0., 1.)
        else:
            lead, kp, kd, velocity_compensation = teacher
            t = env.physical.time+lead
            qr, vr = experiment.reference(t)
            acceleration = float(experiment.task().acceleration(t-.2))
            acceleration += kp*(qr-env.physical.position-lead*env.physical.velocity)
            acceleration += kd*(vr-env.physical.velocity)
            command = env.physical.command_for_force(env.physical.config.mass_kg*(9.81+acceleration), 5.)
            if velocity_compensation:
                # Algebraic diagnostic inverse of the native fiber law at the
                # desired path speed. No changes to the plant or delayed queue.
                lengths = env.physical.fiber_lengths()
                passive = np.array([m._fiber_forces(float(l), 0., 1.)[1]
                    for m, l in zip(env.physical.muscles, lengths)])
                net = env.physical.config.mass_kg*(9.81+acceleration)
                lower = max(passive[1]+5., passive[0]+5.-net)
                forces = np.array([lower+net, lower])
                command = []
                for muscle, length, velocity, force in zip(env.physical.muscles, lengths, (-vr, vr), forces):
                    active, elastic, damping, *_ = muscle._fiber_forces(float(length), 1., 1., float(velocity))
                    command.append(np.clip((force-elastic-damping)/max(active, 1e-8), 0., 1.))
                command = np.asarray(command)
            if teacher_blend != 1.:
                # Offline causal-controller probe only; never used as a PPO action.
                policy_command, _ = model.predict(observation, deterministic=True)
                command = teacher_blend*command+(1-teacher_blend)*policy_command
        if noise_seed is not None:
            from scipy.special import betaincinv
            with torch.no_grad():
                d = model.policy.get_distribution(torch.tensor(observation[None])).distribution
                concentration = (d.concentration1+d.concentration0).numpy()[0]
            command = np.asarray(command, dtype=float).copy()
            inside = (command > 0.) & (command < 1.)
            command[inside] = betaincinv(command[inside]*concentration[inside],
                (1-command[inside])*concentration[inside], rng.uniform(1e-8,1-1e-8,2)[inside])
            assert np.array_equal(preload, fixed_preload), 'Exploration mutated the fixed preload mean'
        observation, reward, failed, _, info = env.step(command)
        rows.append([info['physical_time_s'], info['physical_q_m'], info['physical_v_m_s'],
            info['acceleration_m_s2'], info['target_acceleration_m_s2'], *command, reward])
    rows = np.asarray(rows)
    result = experiment.metrics(rows, failed)
    result.update(reward_return=float(rows[:, -1].sum()),
        discounted_return=float(np.sum(rows[:, -1]*model.gamma**np.arange(len(rows)))),
        samples=rows.tolist())
    with torch.no_grad():
        terminal_value = 0. if failed else float(model.policy.predict_values(torch.tensor(observation[None])).flatten()[0])
    result.update(timeout_bootstrap_value=terminal_value,
        bootstrapped_discounted_return=result['discounted_return']+model.gamma**len(rows)*terminal_value)
    if record_inputs:
        result['observations'] = np.asarray(inputs).tolist()
    return result


def credit(model, path):
    a = np.load(path)
    observations = torch.as_tensor(a['observations'].reshape(-1, experiment.base.OBS_SIZE))
    concentrations = torch.as_tensor(a['concentrations'], dtype=torch.float64)
    actions = torch.as_tensor(a['actions'].reshape(-1, 2), dtype=torch.float64)
    advantages = a['advantages'].reshape(-1).astype(float)
    advantages = (advantages-advantages.mean())/(advantages.std()+1e-8)
    alpha, beta = concentrations[:, :2], concentrations[:, 2:]
    old = Beta(alpha, beta); c = alpha+beta
    score = c*(actions.log()-(1-actions).log()-torch.digamma(alpha)+torch.digamma(beta))
    # A marginal fixed-concentration natural-gradient proxy, NOT the NN update.
    proxy = advantages[:, None]*score.numpy()*old.variance.numpy()
    with torch.no_grad():
        new = model.policy.get_distribution(observations).distribution
        delta = new.mean.double().numpy()-old.mean.numpy()
        new_lp = Beta(new.concentration1.double(), new.concentration0.double()).log_prob(actions).sum(-1)
        change = (new_lp-old.log_prob(actions).sum(-1)).numpy()
    times = a['physical_rows'][:, 0]-.02
    result = {}
    for name, mask in (
            ('all', np.ones(len(times), dtype=bool)),
            ('accelerate_commands_60ms_lead', (times >= .14)&(times < .39)),
            ('brake_commands_60ms_lead', (times >= .39)&(times < .64)),
            ('tail_commands', times >= .64)):
        result[name] = dict(count=int(mask.sum()), mean_advantage=float(advantages[mask].mean()),
            fixed_concentration_marginal_natural_gradient_proxy=proxy[mask].mean(0).tolist(),
            actual_mean_command_change=delta[mask].mean(0).tolist(),
            exact_mean_log_probability_change=float(change[mask].mean()))
    return result


def phase_kernel(model, *, physical_path=False):
    """Local NN coupling at the same physical state, varying only task phase."""
    env = experiment.SingleSkillEnv(); observation, _ = env.reset()
    if physical_path:
        executed = episode(model, record_inputs=True)
        path_times = np.asarray(executed['samples'])[:, 0]-.02
        path_observations = np.asarray(executed['observations'], dtype=np.float32)
    parameters = [p for p in model.policy.parameters() if p.requires_grad]
    gradients, preconditioned, commands, times = [], [], [], (.16, .26, .36, .46, .56, .66)
    for time in times:
        if physical_path:
            x = path_observations[np.argmin(abs(path_times-time))].copy()
        else:
            x = observation.copy(); x[12] = (time-.2)/experiment.task().duration_s
        distribution = model.policy.get_distribution(torch.tensor(x[None])).distribution
        mean = distribution.mean[0]; commands.append(mean.detach().tolist())
        grad = torch.autograd.grad(mean[0]-mean[1], parameters, allow_unused=True)
        gradients.append(torch.cat([g.flatten() for g in grad if g is not None]).double())
        scaled = []
        for p, g in zip(parameters, grad):
            if g is not None:
                state = model.policy.optimizer.state.get(p, {})
                average = state.get('square_avg', torch.zeros_like(g))
                denominator = average.sqrt()+model.policy.optimizer.param_groups[0]['eps']
                scaled.append((g/denominator).flatten())
        preconditioned.append(torch.cat(scaled).double())
    gradients = torch.stack(gradients); kernel = gradients@gradients.T
    norms = kernel.diag().clamp_min(1e-30).sqrt()
    cosine = kernel/norms[:, None]/norms[None]
    eigenvalues = torch.linalg.eigvalsh(kernel).flip(0)
    adapted = torch.stack(preconditioned)@gradients.T
    adapted_norm = adapted.diag().clamp_min(1e-30).sqrt()
    return dict(times_s=list(times), mean_commands=commands, net_command_gradient_norm=norms.tolist(),
        net_command_gradient_cosine=cosine.tolist(), kernel_eigenvalues=eigenvalues.tolist(),
        rmsprop_local_update_cosine=(adapted/adapted_norm[:, None]/adapted_norm[None]).tolist(),
        rmsprop_kernel_eigenvalues=torch.linalg.eigvalsh(adapted).flip(0).tolist(),
        note=('local Jacobian on the executed mean-policy physical path' if physical_path else
              'local Jacobian at fixed reset physical inputs')+'; not an impossibility/capacity proof')


def reward_field(model, rows):
    """Does reducing actual acceleration-history error locally raise reward?"""
    rows = np.asarray(rows); size = experiment.base.HISTORY
    histories, references, errors = [], [], []
    for i, row in enumerate(rows):
        h = np.zeros(4*size, np.float32); error = np.zeros(size, np.float32)
        valid = min(i+1, size); recent = rows[i-valid+1:i+1]
        h[size-valid:size] = recent[:, 3]/experiment.base.ACC_SCALE
        h[2*size-valid:2*size] = (recent[:, 0]-.02-.2)/experiment.task().duration_s
        h[3*size-valid:3*size] = 1/experiment.task().duration_s
        h[4*size-valid:4*size] = 1.
        error[size-valid:size] = (recent[:, 3]-recent[:, 4])/experiment.base.ACC_SCALE
        histories.append(h); errors.append(error); references.append(experiment.task().features())
    history = torch.tensor(np.asarray(histories), requires_grad=True)
    error = torch.tensor(np.asarray(errors))
    with torch.no_grad():
        z = model.policy.mlp_extractor.encoder(torch.tensor(np.asarray(references)))
    reward = lambda x: (2*torch.nn.functional.softplus(model.discriminator(x, z)/20.)).clamp(max=20)
    r = reward(history)
    reconstruction_error = float(np.max(abs(r.detach().numpy()-rows[:, -1])))
    assert reconstruction_error < 1e-5, 'Reconstructed D history does not match the actual native reward'
    gradient = torch.autograd.grad(r.sum(), history)[0][:, :size]
    directional = (-gradient*error).sum(-1).detach().numpy()
    with torch.no_grad():
        closer = history.detach().clone(); closer[:, :size] -= .1*error
        exact = history.detach().clone(); exact[:, :size] -= error
        gain = (reward(closer)-r).numpy(); exact_gain = (reward(exact)-r).numpy()
    result = dict(native_reward_reconstruction_max_error=reconstruction_error)
    t = rows[:, 0]
    for name, mask in (('all', np.ones(len(rows), dtype=bool)),
            ('accelerate', (t >= .2-1e-9)&(t <= .45+1e-9)),
            ('brake', (t > .45+1e-9)&(t <= .7+1e-9)), ('tail', t > .7+1e-9)):
        result[name] = dict(count=int(mask.sum()),
            local_correct_direction_fraction=float(np.mean(directional[mask] > 0)),
            ten_percent_closer_reward_improves_fraction=float(np.mean(gain[mask] > 0)),
            ten_percent_closer_mean_reward_gain=float(gain[mask].mean()),
            exact_history_mean_reward_gain=float(exact_gain[mask].mean()),
            local_directional_derivative_mean=float(directional[mask].mean()))
    return result


def run(args):
    torch.set_num_threads(1)
    model, _, metadata = experiment.load(args.checkpoint)
    result = dict(checkpoint=str(args.checkpoint), sha256=metadata['checkpoint_sha256'],
        native_steps=model.num_timesteps, baseline=episode(model))
    result['baseline_reward_field'] = reward_field(model, result['baseline']['samples'])
    if args.rollout:
        result['credit'] = credit(model, args.rollout)
    if args.kernel:
        result['phase_kernel'] = phase_kernel(model)
        result['physical_path_kernel'] = phase_kernel(model, physical_path=True)
    if args.physical:
        result['constant_preload'] = episode(model, constant_preload=True)
        result['teacher_grid'] = []
        for velocity_compensation in (False, True):
            for lead in (.04, .065, .09):
                for kp, kd in ((28., 9.), (60., 15.), (100., 20.)):
                    item = episode(model, teacher=(lead, kp, kd, velocity_compensation))
                    item['parameters'] = dict(lead_s=lead, kp=kp, kd=kd,
                        velocity_compensation=velocity_compensation)
                    result['teacher_grid'].append(item)
        result['paired_command_bumps'] = []
        for name, phase in (('accelerate', (.14, .39)), ('brake', (.39, .64))):
            for bump in (-.003, -.001, .001, .003):
                item = episode(model, bump=bump, bump_phase=phase)
                item.update(phase=name, upper_bump=bump, lower_bump=-bump)
                result['paired_command_bumps'].append(item)
    if args.controller_seeds:
        comparison = {}
        for name, options in (('policy', {}), ('preload', dict(constant_preload=True)),
                              ('teacher', dict(teacher=(.065,28.,9.,True)))):
            cases = [episode(model, noise_seed=args.controller_seed_start+seed, **options) for seed in range(args.controller_seeds)]
            comparison[name] = dict(cases=cases, mean_return=float(np.mean([x['reward_return'] for x in cases])),
                mean_acceleration_rmse=float(np.mean([x['total_acceleration_rmse_m_s2'] for x in cases])))
            print('stochastic controller',name,'mean_return',comparison[name]['mean_return'],
                'aRMSE',comparison[name]['mean_acceleration_rmse'],flush=True)
        for name in ('preload','policy'):
            comparison['teacher_minus_'+name] = {}
            for key in ('reward_return','discounted_return','bootstrapped_discounted_return'):
                difference = np.array([a[key]-b[key] for a,b in
                    zip(comparison['teacher']['cases'], comparison[name]['cases'])])
                comparison['teacher_minus_'+name][key] = dict(mean=float(difference.mean()),
                    standard_error=float(difference.std(ddof=1)/np.sqrt(len(difference))))
        comparison['seed_start'] = args.controller_seed_start
        result['stochastic_controller_comparison'] = comparison
    write_json(args.output, result)
    print(json.dumps({k:v for k,v in result.items() if k not in
        ('baseline','teacher_grid','paired_command_bumps','stochastic_controller_comparison')}, indent=2))
    for kind in ('baseline', 'teacher_grid', 'paired_command_bumps'):
        items = [result[kind]] if kind == 'baseline' else result.get(kind, [])
        for x in items:
            print(kind, x.get('parameters', (x.get('phase'), x.get('upper_bump'))),
                'aRMSE',round(x['total_acceleration_rmse_m_s2'],5),
                'q_end_mm',round(x['end_q_m']*1000,3),'v_end_mm_s',round(x['end_v_m_s']*1000,3),
                'return',round(x['reward_return'],5),'discounted',round(x['discounted_return'],5),
                'practical',x['practical_pass'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--rollout', type=Path)
    p.add_argument('--physical', action='store_true')
    p.add_argument('--kernel', action='store_true')
    p.add_argument('--controller-seeds', type=int, default=0)
    p.add_argument('--controller-seed-start', type=int, default=601)
    p.add_argument('--output', type=Path, required=True)
    run(p.parse_args())
