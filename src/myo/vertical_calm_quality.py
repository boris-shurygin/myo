"""Quality-gated discriminator fitting; historical CALM contracts stay intact."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import hashlib
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .vertical_calm import CalmPPO, HISTORY_TIMES, SCALES, catalog, features, reference_bank
from .vertical_motion_ppo import MotionPPO, parameter_hash


@dataclass(frozen=True)
class RewardQuality:
    position_tolerance_m: float = .005
    velocity_tolerance_m_s: float = .03
    real_accuracy: float = .85
    wrong_accuracy: float = .85
    ranking_accuracy: float = .90
    family_ranking_accuracy: float = .80
    reward_margin: float = .20
    check_updates: int = 32
    maximum_updates: int = 2048
    plateau_checks: int = 32
    consecutive_passes: int = 2
    r1: float = 5.


def incompatible_pairs(histories, references, quality):
    """Reject only histories outside tolerance of EVERY window of a reference.

    Position and velocity tolerances are engineering task tolerances. Comparing
    whole clips alone would miss distinct short holds and mislabel shared phases.
    """
    native = F.interpolate(references.reshape(-1, 21, 2).transpose(1, 2),
                           size=101, mode='linear', align_corners=True)
    windows = native.unfold(-1, 10, 1).permute(0, 2, 3, 1)
    scale = torch.as_tensor(SCALES / np.array([
        quality.position_tolerance_m, quality.velocity_tolerance_m_s]),
        dtype=histories.dtype, device=histories.device)
    distance = ((windows - histories.detach().reshape(-1, 1, 10, 2)) * scale).square().mean((-1, -2))
    return distance.min(-1).values > 1.


def quality_bank(stage, split, quality):
    """Deterministic development panels; NEVER reads the final test split."""
    if split not in ('train', 'validation'):
        raise ValueError('Quality stopping panels are train/development only')
    histories, references, families, names = [], [], [], []
    for task in catalog(split, stage):
        for start in (0., .8, 1.6):
            reference = features(task, start + np.arange(21) * .1)
            for offset in (.12, .78, 1.54):
                histories.append(features(task, start + offset + HISTORY_TIMES))
                references.append(reference)
                families.append(task.family)
                names.append(task.name)
    h, r = torch.tensor(np.array(histories)), torch.tensor(np.array(references))
    left, right = [], []
    for i in range(len(h)):
        valid = incompatible_pairs(h[i:i+1].expand(len(r), -1), r, quality)
        j = valid.nonzero().flatten()
        left.extend([i] * len(j)); right.extend(j.tolist())
    return h, r, torch.tensor(left), torch.tensor(right), families, names


def reward_metrics(model, bank, quality):
    h, r, left, right, families, names = bank
    with torch.no_grad():
        z = model.policy.mlp_extractor.encoder(r)
        matched = model.discriminator(h, z)
        wrong = torch.cat([model.discriminator(h[left[i:i+1024]], z[right[i:i+1024]])
                           for i in range(0, len(left), 1024)])
        delta = matched[left] - wrong
        margin = (2 * F.softplus(matched[left])).clamp(max=20) - (2 * F.softplus(wrong)).clamp(max=20)
        per_family = {}
        for family in sorted(set(families)):
            mask = torch.tensor([families[i] == family for i in left.tolist()])
            per_family[family] = float((delta[mask] > 0).float().mean()) if mask.any() else 0.
        coverage = {name: len(set(left.tolist()) & {i for i, n in enumerate(names) if n == name}) /
                    names.count(name) for name in sorted(set(names))}
        metrics = {'real_accuracy': float((matched > 0).float().mean()),
                   'wrong_accuracy': float((wrong < 0).float().mean()),
                   'ranking_accuracy': float((delta > 0).float().mean()),
                   'reward_margin_median': float(margin.median()),
                   'classification_loss': float(.5 * (F.softplus(-matched).mean() + F.softplus(wrong).mean())),
                   'pairs': len(left), 'histories': len(h), 'task_coverage': coverage,
                   'family_ranking': per_family,
                   'real_reward_mean': float((2 * F.softplus(matched)).clamp(max=20).mean()),
                   'wrong_reward_mean': float((2 * F.softplus(wrong)).clamp(max=20).mean())}
    metrics['passed'] = bool(metrics['real_accuracy'] >= quality.real_accuracy and
                             metrics['wrong_accuracy'] >= quality.wrong_accuracy and
                             metrics['ranking_accuracy'] >= quality.ranking_accuracy and
                             min(per_family.values()) >= quality.family_ranking_accuracy and
                             min(coverage.values()) >= .5 and
                             metrics['reward_margin_median'] >= quality.reward_margin)
    return metrics


def quality_score(metrics, quality):
    """Worst normalized criterion, then classification loss breaks plateaus."""
    return min(metrics['real_accuracy']/quality.real_accuracy,
               metrics['wrong_accuracy']/quality.wrong_accuracy,
               metrics['ranking_accuracy']/quality.ranking_accuracy,
               min(metrics['family_ranking'].values())/quality.family_ranking_accuracy,
               metrics['reward_margin_median']/quality.reward_margin)


class RewardQualityFailure(RuntimeError):
    pass


class QualityCalmPPO(CalmPPO):
    def train_discriminator(self):
        # Invoked by CalmPPO AFTER the PPO update; fit before the next rollout.
        report = self.fit_discriminator()
        self.last_quality = report
        self.quality_history.append(report)
        if not report['passed']:
            raise RewardQualityFailure(report['stop_reason'])
        return report

    def train(self):
        # Measure the identical development panel around the encoder update.
        panel = quality_bank(self.calm_stage, 'validation', self.reward_quality)
        before = reward_metrics(self, panel, self.reward_quality)
        MotionPPO.train(self)
        after = reward_metrics(self, panel, self.reward_quality)
        self.quality_shift = {'before_ppo': before, 'after_ppo_before_d': after}
        self.last_audit['discriminator'] = self.train_discriminator()

    def fit_discriminator(self):
        q = self.reward_quality
        started = time.monotonic()
        policy_before = parameter_hash(self.policy)
        train_bank = quality_bank(self.calm_stage, 'train', q)
        panel = quality_bank(self.calm_stage, 'validation', q)
        current_h = np.asarray(self.pending_history, dtype=np.float32).reshape(-1, 20)
        current_r = np.asarray(self.pending_reference, dtype=np.float32).reshape(-1, 42)
        combined_h = np.concatenate((self.replay_history, current_h))
        combined_r = np.concatenate((self.replay_reference, current_r))
        before = reward_metrics(self, panel, q)
        trace = [{'updates': 0, 'development': before}]
        best = copy.deepcopy(self.discriminator.state_dict()), copy.deepcopy(self.disc_optimizer.state_dict())
        best_key = (quality_score(before, q), -before['classification_loss'])
        best_updates = 0; stale = 0; passes = int(before['passed']); updates = 0
        stop = 'maximum_updates'
        self.policy.set_training_mode(False)
        with torch.no_grad():
            generated_z = self.policy.mlp_extractor.encoder(torch.tensor(combined_r)) if len(combined_r) else None
        generated = torch.tensor(combined_h)
        training = {}
        entries, _, _ = reference_bank(self.calm_stage)
        while updates < q.maximum_updates:
            for _ in range(min(q.check_updates, q.maximum_updates - updates)):
                # Diverse continuous real windows, not just the stopping panels.
                indices = torch.randint(len(self.train_clips), (128,))
                clips = torch.as_tensor(self.train_clips[indices.numpy()])
                offsets = torch.randint(91, (128,)).numpy() * .02
                real = torch.tensor(np.stack([features(entries[i][0], entries[i][1] + offset + HISTORY_TIMES)
                                              for i, offset in zip(indices.tolist(), offsets)]), requires_grad=True)
                with torch.no_grad():
                    z = self.policy.mlp_extractor.encoder(clips)
                    wrong = clips.roll(int(torch.randint(1, 128, ()).item()), 0)
                    valid = incompatible_pairs(real, wrong, q)
                    wrong_z = self.policy.mlp_extractor.encoder(wrong)
                positive = self.discriminator(real, z)
                # Use the SAME history for matched and mismatched pairs. Different
                # history samplers would let D classify their sampling artifacts.
                if not valid.any():
                    continue
                wrong_logits = self.discriminator(real.detach()[valid], wrong_z[valid])
                conditional_loss = .5 * (F.softplus(-positive[valid]).mean() + F.softplus(wrong_logits).mean())
                if len(generated):
                    index = torch.randint(len(generated), (128,))
                    if len(current_h):
                        index[:64] = torch.randint(len(self.replay_history), len(combined_h), (64,))
                    fake = self.discriminator(generated[index], generated_z[index])
                    generated_loss = .5 * (F.softplus(-positive).mean() + F.softplus(fake).mean())
                    classification = (2 * generated_loss + conditional_loss) / 3
                else:
                    fake = None
                    classification = conditional_loss
                gradient = torch.autograd.grad(positive.sum(), real, create_graph=True)[0]
                r1 = gradient.square().sum(-1).mean()
                l2 = sum(p.square().sum() for p in self.discriminator.parameters() if p.ndim > 1)
                loss = classification + q.r1 * r1 + .01 * self.discriminator.logit.weight.square().sum() + 1e-4 * l2
                self.disc_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.discriminator.parameters(), 5.)
                self.disc_optimizer.step()
                updates += 1
                training = {'loss': float(loss.detach()), 'r1': float(r1.detach()),
                            'generated_accuracy': float((fake < 0).float().mean()) if fake is not None else None}
            metrics = reward_metrics(self, panel, q)
            trace.append({'updates': updates, 'development': metrics, 'training': training})
            if updates % 256 == 0:
                print(f"D updates={updates} real={metrics['real_accuracy']:.3f} "
                      f"wrong={metrics['wrong_accuracy']:.3f} rank={metrics['ranking_accuracy']:.3f}", flush=True)
            key = (quality_score(metrics, q), -metrics['classification_loss'])
            if key > (best_key[0] + .002, best_key[1]):
                best_key = key; best_updates = updates; stale = 0
                best = copy.deepcopy(self.discriminator.state_dict()), copy.deepcopy(self.disc_optimizer.state_dict())
            else:
                stale += 1
            passes = passes + 1 if metrics['passed'] else 0
            if passes >= q.consecutive_passes:
                stop = 'quality_reached'; break
            if stale >= q.plateau_checks:
                stop = 'development_plateau'; break
        passed = stop == 'quality_reached'
        if not passed:
            self.discriminator.load_state_dict(best[0]); self.disc_optimizer.load_state_dict(best[1])
        # A rollout enters replay once, independent of the number of D updates.
        self.replay_history = combined_h[-8192:].copy()
        self.replay_reference = combined_r[-8192:].copy()
        self.pending_history = []; self.pending_reference = []
        if parameter_hash(self.policy) != policy_before:
            raise RuntimeError('Discriminator fitting changed policy/encoder')
        return {'passed': passed, 'stop_reason': stop, 'updates': updates,
                'selected_updates': updates if passed else best_updates,
                'before': before, 'after': reward_metrics(self, panel, q),
                'train_after': reward_metrics(self, train_bank, q), 'trace': trace,
                'shift': getattr(self, 'quality_shift', None),
                'generated_samples': len(combined_h), 'elapsed_s': time.monotonic() - started}


def enable_quality(model, quality=None):
    """Explicit training-schedule transfer; unchanged physics/action contracts."""
    model.__class__ = QualityCalmPPO
    if quality is not None:
        model.reward_quality = quality
    elif isinstance(model.reward_quality, dict):
        model.reward_quality = RewardQuality(**model.reward_quality)
    if not hasattr(model, 'quality_history'):
        model.quality_history = []
    return model


def quality_contract(quality):
    from pathlib import Path
    return {'schema': 'myo.calm_reward_quality.v1', 'quality': asdict(quality),
            'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'validation_usage': 'development stopping panel, reused; final test remains unopened'}
