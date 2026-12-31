"""Incremental active repertoire with stable global skill IDs and native PPO.

Only active references enter E regularization, D fitting and D quality panels.
The historical full-bank D normalizer remains fixed across stages and branches.
"""
from dataclasses import asdict
from functools import lru_cache
import copy
import hashlib
import json
from pathlib import Path
import random
import time

import gymnasium as gym
import mujoco
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import vertical_calm_full_batch as base
from . import vertical_calm_balanced as historical
from .vertical_calm import CLIP_TIMES, SCALES, features
from .vertical_calm_balanced import RewardQuality, classification_threshold, incompatible_pairs


FIRST_IDS = (2, 14, 22, 38, 39)
SECOND_IDS = (7, 17, 26, 44, 45)
ALL_IDS = FIRST_IDS + SECOND_IDS
skills = historical.skills
contract = historical.contract
parameter_hash = historical.parameter_hash


def _ids(values):
    result = tuple(values)
    if not result or len(set(result)) != len(result) or any(
            not isinstance(i, (int, np.integer)) or i < 0 or i >= 50 for i in result):
        raise ValueError('Active IDs must be distinct global indices in the fifty-skill bank')
    return tuple(int(i) for i in result)


def bank(split='train', phase='canonical', active_ids=None):
    ids = tuple(range(50)) if active_ids is None else _ids(active_ids)
    source = historical.bank(split, phase)
    clips = source['clips'][list(ids)].copy()
    histories = source['histories'][list(ids)].copy()
    return dict(tasks=tuple(source['tasks'][i] for i in ids), global_ids=ids,
                clips=clips, overlap=source['overlap'][list(ids)].copy(), histories=histories,
                weights=np.full(len(ids), 1./len(ids)), mean=source['mean'].copy(),
                std=source['std'].copy(), code_indices={row.tobytes(): i for i, row in enumerate(clips)},
                sha256=hashlib.sha256(clips.tobytes()+histories.tobytes()).hexdigest())


def discriminator_batch(data, all_h, all_r, current_count, size=128):
    fake = None
    if len(all_h):
        index = torch.randint(len(all_h), (size,))
        if current_count:
            index[:size//2] = torch.randint(len(all_h)-current_count, len(all_h), (size//2,))
        fake, clips = all_h[index], all_r[index]
        index = np.array([data['code_indices'][row.numpy().tobytes()] for row in clips])
    else:
        index = torch.randint(len(data['tasks']), (size,)).numpy()
        clips = torch.tensor(data['clips'][index])
    offsets = torch.randint(data['histories'].shape[1], (size,)).numpy()
    return torch.tensor(data['histories'][index, offsets]), clips, fake


@lru_cache(maxsize=24)
def quality_panel(split, phase, active_ids):
    data = bank(split, phase, active_ids)
    count = len(active_ids)
    offsets = np.linspace(0, data['histories'].shape[1]-1, 8).round().astype(int)
    h = torch.tensor(data['histories'][:, offsets].reshape(-1, 20))
    r = torch.tensor(np.repeat(data['clips'], len(offsets), axis=0))
    families = [task.family for task in data['tasks'] for _ in offsets]
    left, right = [], []
    quality = RewardQuality(position_tolerance_m=.002, velocity_tolerance_m_s=.005)
    for i in range(len(h)):
        # Distinct other active codes only; fixed fifty-bank offsets can alias
        # the same code or the positive itself when the bank is small.
        candidates = np.array([(i//len(offsets)+k) % count for k in range(1, min(8, count-1)+1)])
        refs = torch.tensor(data['clips'][candidates])
        if not len(refs):
            continue
        valid = incompatible_pairs(h[i:i+1].expand(len(refs), -1), refs, quality)
        left.extend([i]*int(valid.sum()))
        right.extend((candidates[valid.numpy()]*len(offsets)).tolist())
    if not left or set(families) != {families[i] for i in left}:
        raise ValueError('Active repertoire needs valid conditional negatives for every present family')
    return h, r, torch.tensor(left, dtype=torch.long), torch.tensor(right, dtype=torch.long), families


class IncrementalEnv(base.ExpandedEnv):
    def __init__(self, phase='warm', split='train', *, active_ids=FIRST_IDS,
                 n_steps=1024, n_epochs=10):
        self.active_ids = _ids(active_ids)
        super().__init__(phase, split, n_steps=n_steps, coverage=False, n_epochs=n_epochs)
        self.motion = skills(split)[self.active_ids[0]]

    def reset(self, *, seed=None, options=None):
        # Filling a future-reset queue does not change the ongoing physical
        # episode at PPO/stage boundaries. Preserve warm phase sampling.
        gym.Env.reset(self, seed=seed)
        if options and 'skill' in options:
            allowed = [asdict(skills(self.split)[i]) for i in self.active_ids]
            if options['skill'] not in allowed:
                raise ValueError('Reset requested an inactive reference')
        elif not self.remaining_cases:
            self.remaining_cases = self.np_random.permutation(self.active_ids).tolist()
        return super().reset(seed=None, options=options)

    def snapshot(self):
        return {**super().snapshot(), 'active_ids': self.active_ids}

    def restore(self, saved):
        if tuple(saved['active_ids']) != self.active_ids:
            raise ValueError('Incremental snapshot active repertoire mismatch')
        super().restore(saved)
        if not set(self.remaining_cases).issubset(self.active_ids) or self.skill_index() not in self.active_ids:
            raise ValueError('Snapshot contains an inactive episode or sampler entry')

    def contract(self):
        return {**super().contract(), 'schema': 'myo.vertical_calm_incremental.v1',
                'active_ids': list(self.active_ids),
                'incremental_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'active_banks': {split: bank(split, self.phase, self.active_ids)['sha256']
                                 for split in ('train', 'validation', 'test')},
                'D_reference_coverage': 'uniform active codes; conditional negatives use active codes only',
                'D_normalizer': 'unchanged canonical full-fifty-bank normalization, fixed across stages',
                'block_sampling': 'active shuffled cycle persists across rollout boundaries; expansion clears future queue only'}


class IncrementalCallback(base.FullBatchCallback):
    def _on_rollout_start(self):
        super()._on_rollout_start()
        self.model.incremental_collecting = True
        self.model.full_batch_collection['active_ids'] = list(self.model.active_ids)

    def _on_rollout_end(self):
        super()._on_rollout_end()
        self.model.incremental_collecting = False
        coverage = self.model.last_coverage
        if any(coverage['transition_counts'][i] for i in set(range(50))-set(self.model.active_ids)):
            raise RuntimeError('Collected an inactive skill in an incremental PPO block')
        coverage['active_full_coverage'] = all(coverage['completed_counts'][i] > 0 for i in self.model.active_ids)


class IncrementalPPO(base.ExpandedPPO):
    def encoder_regularization(self):
        index = torch.randint(len(self.train_clips), (64,))
        z = self.policy.mlp_extractor.encoder(torch.tensor(self.train_clips[index]))
        near = self.policy.mlp_extractor.encoder(torch.tensor(self.overlap_clips[index]))
        return ((z-near).square().sum(-1).mean()+.5*(torch.logsumexp(-2*torch.pdist(z).square(), 0)
                                                   -np.log(64*63/2)))

    @torch.no_grad()
    def quality(self):
        outputs = {}
        quality = RewardQuality(position_tolerance_m=.002, velocity_tolerance_m_s=.005)
        phase = self.get_env().envs[0].unwrapped.phase
        for split in ('train', 'validation'):
            h, r, left, right, families = quality_panel(split, phase, self.active_ids)
            z = self.policy.mlp_extractor.encoder(r)
            outputs[split] = self.discriminator(h, z), self.discriminator(h[left], z[right]), left, families
        train_real, train_wrong, _, _ = outputs['train']
        threshold = classification_threshold(train_real.numpy(), train_wrong.numpy(), quality)
        result = dict(threshold=threshold, splits={}, active_ids=list(self.active_ids))
        for split, (real, wrong, left, families) in outputs.items():
            ranks = {family: float((real[left]-wrong)[torch.tensor(
                [families[i] == family for i in left.tolist()])].gt(0).float().mean())
                     for family in sorted(set(families))}
            margin = (2*F.softplus(real[left])).clamp(max=20)-(2*F.softplus(wrong)).clamp(max=20)
            result['splits'][split] = dict(real=float((real > threshold['threshold']).float().mean()),
                wrong=float((wrong < threshold['threshold']).float().mean()),
                rank=float((real[left] > wrong).float().mean()), family_ranking=ranks,
                margin=float(margin.median()), loss=float(.5*(F.softplus(-real).mean()+F.softplus(wrong).mean())))
        result['score'] = min(min(row['real']/.85, row['wrong']/.85, row['rank']/.9,
                             min(row['family_ranking'].values())/.8, row['margin']/.2)
                             for row in result['splits'].values())
        result['passed'] = bool(threshold['train_passed'] and result['score'] >= 1.)
        json.dumps(result, allow_nan=False)
        return result

    def fit_discriminator(self, maximum_updates=32768, minimum_updates=32):
        start = time.monotonic(); policy_before = parameter_hash(self.policy)
        current_h = np.asarray(self.pending_history, np.float32).reshape(-1, 20)
        current_r = np.asarray(self.pending_reference, np.float32).reshape(-1, 42)
        all_h = np.concatenate((self.replay_history, current_h))
        all_r = np.concatenate((self.replay_reference, current_r))
        h = torch.tensor(all_h); references = torch.tensor(all_r)
        before = self.quality(); metrics = before; trace = []
        best_key = (before['score'], -before['splits']['validation']['loss'])
        best = copy.deepcopy(self.discriminator.state_dict()), copy.deepcopy(self.disc_optimizer.state_dict())
        best_update = stale = updates = 0; stop = 'maximum_updates'
        data = bank(phase=self.get_env().envs[0].unwrapped.phase, active_ids=self.active_ids)
        quality = RewardQuality(position_tolerance_m=.002, velocity_tolerance_m_s=.005)
        empty_h, empty_r = torch.empty((0,20)), torch.empty((0,42))
        for updates in range(1, maximum_updates+1):
            real, clips, fake = discriminator_batch(data, h, references, len(current_h))
            if fake is not None:
                conditional_real, conditional_clips, _ = discriminator_batch(data, empty_h, empty_r, 0)
            else:
                conditional_real, conditional_clips = real, clips
            with torch.no_grad():
                z = self.policy.mlp_extractor.encoder(clips)
                conditional_z = self.policy.mlp_extractor.encoder(conditional_clips)
                wrong_h = conditional_real.roll(int(torch.randint(1, 128, ()).item()), 0)
                mask = incompatible_pairs(wrong_h, conditional_clips, quality)
            normalized = self.discriminator.normalized(torch.cat((real, conditional_real))).detach().requires_grad_(True)
            both_positive = self.discriminator.forward_normalized(normalized, torch.cat((z, conditional_z)))
            positive, conditional_positive = both_positive.chunk(2)
            conditional = (.5*(F.softplus(-conditional_positive[mask]).mean()+
                           F.softplus(self.discriminator(wrong_h[mask], conditional_z[mask])).mean()) if mask.any() else None)
            if fake is not None:
                generated = self.discriminator(fake, z)
                classification = .5*(F.softplus(-positive).mean()+F.softplus(generated).mean())
                if conditional is not None:
                    classification = (2*classification+conditional)/3
            elif conditional is not None:
                classification = conditional
            else:
                continue
            gradient = torch.autograd.grad(both_positive.sum(), normalized, create_graph=True)[0]
            l2 = sum(p.square().sum() for p in self.discriminator.parameters() if p.ndim > 1)
            loss = classification+5.*gradient.square().sum(-1).mean()+.01*self.discriminator.logit.weight.square().sum()+1e-4*l2
            self.disc_optimizer.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(self.discriminator.parameters(), 5.); self.disc_optimizer.step()
            if updates % 128 == 0:
                metrics = self.quality()
                trace.append(dict(updates=updates, quality=metrics))
                key = (metrics['score'], -metrics['splits']['validation']['loss'])
                if key[0] > best_key[0]+.002 or (key[0] >= best_key[0] and key[1] > best_key[1]+.001):
                    best_key = key; best_update = updates; stale = 0
                    best = copy.deepcopy(self.discriminator.state_dict()), copy.deepcopy(self.disc_optimizer.state_dict())
                else:
                    stale += 1
                if updates % 1024 == 0:
                    print('D', updates, 'score', round(metrics['score'], 4), metrics['passed'], flush=True)
                if metrics['passed'] and updates >= minimum_updates:
                    stop = 'quality_reached'; break
                if stale >= 64:
                    stop = 'development_plateau'; break
        if stop != 'quality_reached':
            self.discriminator.load_state_dict(best[0]); self.disc_optimizer.load_state_dict(best[1])
            metrics = self.quality()
        self.replay_history = all_h[-8192:].copy(); self.replay_reference = all_r[-8192:].copy()
        self.pending_history = []; self.pending_reference = []
        if parameter_hash(self.policy) != policy_before:
            raise RuntimeError('D fitting changed the policy')
        return dict(passed=bool(metrics['passed']), stop_reason=stop, updates=updates, selected_updates=best_update,
                    before=before, after=metrics, trace=trace, elapsed_s=time.monotonic()-start)


def _install_active(model, env, ids):
    model.active_ids = env.active_ids = _ids(ids)
    data = bank(active_ids=ids)
    model.train_clips, model.overlap_clips = data['clips'], data['overlap']


def configure_active(model, env, ids):
    ids = _ids(ids)
    if model.incremental_collecting:
        raise RuntimeError('Expand the repertoire only between complete PPO blocks')
    if not set(env.active_ids).issubset(ids):
        raise ValueError('Incremental stages must retain every previously active skill')
    if ids == env.active_ids:
        return
    if env.skill_index() not in ids:
        raise ValueError('The current physical episode must remain active')
    _install_active(model, env, ids)
    env.remaining_cases = []
    # Old generated/replay windows stay valid because expansion retains all old
    # IDs. New quality panels are keyed by active IDs and contain the full union.
    model.last_quality = None


set_active_ids = configure_active


def fresh(predictor, identity, seed=0, active_ids=FIRST_IDS, n_steps=1024, n_epochs=10):
    ids = _ids(active_ids)
    model, env = base.fresh(predictor, identity, seed, n_steps, n_epochs, coverage=False)
    model.__class__ = IncrementalPPO
    env.__class__ = IncrementalEnv
    _install_active(model, env, ids)
    env.motion = skills(env.split)[ids[0]]
    model.incremental_collecting = False
    return model, env


def save(model, env, path):
    if model.active_ids != env.active_ids or model.incremental_collecting:
        raise ValueError('Save incremental checkpoints only between consistent complete PPO blocks')
    base.save(model, env, path)


def load(path, *, resume=False):
    path = Path(path)
    meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    environment = meta['contract']['environment']
    settings = environment['full_batch_settings']
    if settings['coverage']:
        raise ValueError('Incremental study uses the partial-block sampler')
    env = IncrementalEnv(environment['phase'], active_ids=environment['active_ids'],
                         n_steps=settings['n_steps'], n_epochs=settings['n_epochs'])
    expected = contract(env, meta['contract']['predictor_identity'])
    if expected != meta['contract'] or hashlib.sha256(path.read_bytes()).hexdigest() != meta['checkpoint_sha256']:
        raise ValueError('Incremental checkpoint/source identity mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model = IncrementalPPO.load(path, env=env, device='cpu', force_reset=False)
    # SB3's JSON model data represents tuples as lists. Its inherited setup
    # also recreates the historical full-bank regularizer inputs, so restore
    # these derived inputs from the validated active contract after loading.
    model.active_ids = _ids(model.active_ids)
    if (model.calm_contract != expected or model.num_timesteps != meta['trained_steps'] or
            model.active_ids != env.active_ids or model.incremental_collecting or
            model.n_steps != settings['n_steps'] or model.n_epochs != settings['n_epochs'] or
            model.rollout_buffer.buffer_size != settings['n_steps'] or
            parameter_hash(model.policy) != meta['policy_weights_sha256'] or
            parameter_hash(model.discriminator) != meta['discriminator_weights_sha256']):
        raise ValueError('Incremental runtime identity mismatch')
    _install_active(model, env, model.active_ids)
    saved = model.runtime_checkpoint
    env.restore(saved['environment'])
    model.bind(env)
    vector = model.get_env()
    vector._seeds, vector._options = model.vector_reset_queue['seeds'], model.vector_reset_queue['options']
    vector.envs[0].needs_reset, vector.envs[0].rewards = env.done, saved['monitor_rewards']
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta


@torch.no_grad()
def evaluate(model, split='validation', samples=False, skill_ids=None, *, active_ids=None):
    if skill_ids is not None and active_ids is not None:
        raise ValueError('Specify either skill_ids or active_ids, not both')
    requested = skill_ids if skill_ids is not None else active_ids
    ids = model.active_ids if requested is None else _ids(requested)
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    mode = model.policy.training; env = IncrementalEnv('canonical', split, active_ids=ids); model.bind(env); cases = []
    try:
        for global_id in ids:
            task = skills(split)[global_id]
            obs, _ = env.reset(options={'skill': asdict(task)}); rows = []
            while not env.done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, failed, _, info = env.step(action)
                rows.append([env.physical.time, env.physical.position, env.physical.velocity, info['q_ref'], info['v_ref']])
            a = np.asarray(rows); error = a[:, 1]-a[:, 3]; ve = a[:, 2]-a[:, 4]
            h = torch.tensor(np.stack([np.pad(a[max(0, i-9):i+1, 1:3], ((max(0, 9-i), 0), (0, 0)),
                                                   mode='edge').ravel()/np.tile(SCALES, 10) for i in range(len(a))]), dtype=torch.float32)
            refs = torch.tensor(np.repeat(features(task, CLIP_TIMES)[None], len(a), axis=0))
            incompatible = incompatible_pairs(h, refs, RewardQuality(position_tolerance_m=.002, velocity_tolerance_m_s=.005)).numpy()
            valid = a[:, 0] >= .2
            fraction = float((~incompatible[valid]).mean()) if valid.any() else (0. if failed else float('nan'))
            span = abs(task.end_m-task.start_m)
            coverage = float(np.ptp(a[:, 1])/span) if span > 1e-9 else 1.
            passed = bool(not failed and fraction >= .9 and (span < 1e-9 or coverage >= .75))
            sign = np.sign(task.end_m-task.start_m)
            case = dict(canonical_index=global_id, global_id=global_id, skill=asdict(task), passed=passed, failed=bool(failed), compatibility=fraction,
                        coverage=coverage, position_rmse_m=float(np.sqrt(np.mean(error**2))),
                        velocity_rmse_m_s=float(np.sqrt(np.mean(ve**2))),
                        overshoot_m=float(max(0., np.max(sign*(a[:, 1]-task.end_m)))),
                        final_error_m=float(error[-1]))
            if samples:
                case['samples'] = rows
            json.dumps(case, allow_nan=False)
            cases.append(case)
    finally:
        env.close(); random.setstate(outer[0]); np.random.set_state(outer[1]); torch.set_rng_state(outer[2])
        model.policy.set_training_mode(mode)
    return dict(passed=sum(c['passed'] for c in cases), total=len(cases), failures=sum(c['failed'] for c in cases),
                position_rmse_m=float(np.mean([c['position_rmse_m'] for c in cases])),
                families={f: dict(passed=sum(c['passed'] for c in cases if c['skill']['family'] == f),
                                 total=sum(c['skill']['family'] == f for c in cases)) for f in ('hold', 'move', 'brake')},
                cases=cases)
