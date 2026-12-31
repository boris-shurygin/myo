"""Train-only conditional D calibration on dense holds and nearby negatives."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import HISTORY_TIMES, SCALES
from myo.vertical_calm_quality import quality_bank, reward_metrics, incompatible_pairs
from myo.vertical_calm_reward import RewardMapping, enable_reward_mapping, save_reward
from myo.vertical_motion_ppo import parameter_hash
from train_vertical_calm_quality import load_quality


@torch.no_grad()
def local_panel(model):
    """Development only: peak position on stationary hold histories."""
    from myo.vertical_calm import catalog, features
    q = np.linspace(-.04, .04, 161)
    h = np.zeros((len(q), 10, 2), dtype=np.float32)
    h[:, :, 0] = q[:, None]/SCALES[0]
    h = torch.tensor(h.reshape(-1, 20))
    result = []
    for task in (t for t in catalog('validation') if t.family == 'hold'):
        r = torch.tensor(features(task, np.arange(21)*.1)[None])
        z = model.policy.mlp_extractor.encoder(r)
        score = model.discriminator(h, z.expand(len(h), -1))
        peak = float(q[int(score.argmax())])
        result.append({'target_mm': task.start_m*1000, 'peak_mm': peak*1000,
                       'absolute_error_mm': abs(peak-task.start_m)*1000})
    return {'cases': result, 'maximum_peak_error_mm': max(c['absolute_error_mm'] for c in result)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=4096)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    model, env, meta = load_quality(args.parent, resume=True)
    enable_reward_mapping(model, RewardMapping(5.))
    model.discriminator.requires_grad_(True)
    policy_before = parameter_hash(model.policy)
    rng = torch.get_rng_state()
    torch.manual_seed(1701)
    quality = model.reward_quality
    train = quality_bank(0, 'train', quality)
    development = quality_bank(0, 'validation', quality)
    th, tr, left, right = train[:4]
    with torch.no_grad():
        tz = model.policy.mlp_extractor.encoder(tr)
    replay_h = torch.tensor(model.replay_history)
    replay_r = torch.tensor(model.replay_reference)
    with torch.no_grad():
        replay_z = model.policy.mlp_extractor.encoder(replay_r)
    args.output.mkdir(parents=True)
    start = time.monotonic()
    before = reward_metrics(model, development, quality)
    summary = {'status': 'running', 'parent_sha256': meta['checkpoint_sha256'],
               'policy_before': policy_before, 'seed': 1701,
               'before': before, 'before_local': local_panel(model), 'trace': [],
               'data': 'train reference panel plus uniform stationary holds q in [-16,16]mm; local incompatible histories; original replay',
               'test_opened': False, 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    # No actor/critic/E updates, no native transitions. The old D optimizer is
    # retained. Development panels select a calibration, not new task labels.
    best = None
    for update in range(1, args.updates+1):
        index = torch.randint(len(th), (128,))
        real_h = th[index].clone().requires_grad_(True)
        real_z = tz[index]
        real = model.discriminator(real_h, real_z)
        pair = torch.randint(len(left), (128,))
        wrong = model.discriminator(th[left[pair]], tz[right[pair]])
        base_loss = .5*(F.softplus(-real).mean()+F.softplus(wrong).mean())

        # The reference conditioning is also densified. E is fixed; holds are
        # sampled from TRAIN's existing amplitude range, never final-test clips.
        position = torch.empty(128).uniform_(-.016, .016)
        r = torch.zeros(128, 21, 2)
        r[:, :, 0] = position[:, None]/SCALES[0]
        with torch.no_grad():
            z = model.policy.mlp_extractor.encoder(r.flatten(1))
        h = torch.zeros(128, 10, 2)
        h[:, :, 0] = position[:, None]/SCALES[0]
        h = h.flatten(1).requires_grad_(True)
        positive = model.discriminator(h, z)
        displaced = h.detach().reshape(-1, 10, 2).clone()
        shift = torch.empty(128).uniform_(.008, .03)*torch.where(torch.rand(128) < .5, -1., 1.)
        velocity = torch.empty(128).uniform_(-.06, .06)
        displaced[:, :, 0] += (shift[:, None]+velocity[:, None]*torch.tensor(HISTORY_TIMES))/SCALES[0]
        displaced[:, :, 1] = velocity[:, None]/SCALES[1]
        displaced = displaced.flatten(1)
        valid = incompatible_pairs(displaced, r.flatten(1), quality)
        negative = model.discriminator(displaced[valid], z[valid])
        local_loss = .5*(F.softplus(-positive[valid]).mean()+F.softplus(negative).mean())

        generated = torch.randint(len(replay_h), (128,))
        fake = model.discriminator(replay_h[generated], replay_z[generated])
        generated_loss = .5*(F.softplus(-real).mean()+F.softplus(fake).mean())
        gradients = torch.autograd.grad(real.sum()+positive.sum(), (real_h, h), create_graph=True)
        r1 = .5*sum(g.square().sum(-1).mean() for g in gradients)
        l2 = sum(p.square().mean() for p in model.discriminator.parameters() if p.ndim >= 2)
        loss = (base_loss+local_loss+generated_loss)/3 + quality.r1*r1
        loss += .01*model.discriminator.logit.weight.square().mean()+1e-4*l2
        model.disc_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.discriminator.parameters(), 5.)
        model.disc_optimizer.step()
        if update % 128 == 0:
            metrics = reward_metrics(model, development, quality)
            local = local_panel(model)
            row = {'updates': update, 'development': metrics, 'local': local,
                   'loss': float(loss.detach()), 'valid_local_negatives': int(valid.sum())}
            summary['trace'].append(row)
            summary['elapsed_s'] = time.monotonic()-start
            write_json(args.output/'summary.json', summary)
            print(json.dumps({'updates': update, 'passed': metrics['passed'],
                              'peak_error_mm': local['maximum_peak_error_mm'],
                              'real': metrics['real_accuracy'], 'wrong': metrics['wrong_accuracy']}), flush=True)
            if metrics['passed'] and local['maximum_peak_error_mm'] <= 5.:
                best = copy.deepcopy(model.discriminator.state_dict()), copy.deepcopy(model.disc_optimizer.state_dict())
                summary['selected_updates'] = update
                break
    summary['passed'] = best is not None
    if best:
        model.discriminator.load_state_dict(best[0]); model.disc_optimizer.load_state_dict(best[1])
    model.discriminator.requires_grad_(False)
    torch.set_rng_state(rng)
    assert parameter_hash(model.policy) == policy_before
    summary.update(status='complete', elapsed_s=time.monotonic()-start,
                   after=reward_metrics(model, development, quality), after_local=local_panel(model))
    model.reward_calibration_transfer = {k: summary[k] for k in
        ('parent_sha256', 'source_sha256', 'seed', 'data', 'passed')}
    if best:
        save_reward(model, env, args.output/'calibrated.zip')
    write_json(args.output/'summary.json', summary)
    print(json.dumps({'passed': summary['passed'], 'elapsed_s': summary['elapsed_s']}), flush=True)
    model.get_env().close()


if __name__ == '__main__':
    main()
