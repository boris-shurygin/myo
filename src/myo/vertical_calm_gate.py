"""Train-calibrated classification gate; native PPO rewards stay unshifted.

Keep the 85% sensitivity/specificity requirements, but choose the decision
threshold from train conditional pairs rather than assuming logit=0.
"""
import copy
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .vertical_calm import contract
from .vertical_calm_coverage import CoverageSettings
from .vertical_calm_exploration import (ExplorationCalmEnv, ExplorationCalmPPO,
    ExplorationSettings, exploration_contract, save_exploration)
from .vertical_calm_quality import (quality_bank, reward_metrics, quality_score, incompatible_pairs)
from .vertical_motion_ppo import parameter_hash


def classification_threshold(real, wrong, quality):
    """Midpoint of the train admissible interval; ties cannot fake separation."""
    lower = float(np.quantile(wrong, quality.wrong_accuracy))
    upper = float(np.quantile(real, 1.-quality.real_accuracy))
    threshold = (lower+upper)/2
    accepted = float(np.mean(real > threshold))
    rejected = float(np.mean(wrong < threshold))
    return dict(threshold=threshold, admissible_interval=[lower, upper],
                train_real_accuracy=accepted, train_wrong_accuracy=rejected,
                train_passed=bool(lower <= upper and accepted >= quality.real_accuracy and
                                  rejected >= quality.wrong_accuracy))


@torch.no_grad()
def conditional_logits(model, panel):
    h, r, left, right, _, _ = panel
    z = model.policy.mlp_extractor.encoder(r)
    real = model.discriminator(h, z).numpy().astype(float)
    wrong = torch.cat([model.discriminator(h[left[i:i+1024]], z[right[i:i+1024]])
                       for i in range(0, len(left), 1024)]).numpy().astype(float)
    return real, wrong


def calibrated_metrics(model):
    q = model.reward_quality
    metrics = reward_metrics(model, model._development_panel, q)
    real, wrong = conditional_logits(model, model._gate_train_panel)
    calibration = classification_threshold(real, wrong, q)
    vr, vw = conditional_logits(model, model._development_panel)
    metrics['zero_threshold_real_accuracy'] = metrics['real_accuracy']
    metrics['zero_threshold_wrong_accuracy'] = metrics['wrong_accuracy']
    metrics['zero_threshold_passed'] = metrics['passed']
    metrics['classification_threshold'] = calibration['threshold']
    metrics['calibration'] = calibration
    metrics['real_accuracy'] = float(np.mean(vr > calibration['threshold']))
    metrics['wrong_accuracy'] = float(np.mean(vw < calibration['threshold']))
    # Reward contrast/ranking below are from the ACTUAL unshifted D, not the
    # classification threshold. No threshold is passed to style_reward/PPO.
    metrics['passed'] = bool(calibration['train_passed'] and
        metrics['real_accuracy'] >= q.real_accuracy and metrics['wrong_accuracy'] >= q.wrong_accuracy and
        metrics['ranking_accuracy'] >= q.ranking_accuracy and
        min(metrics['family_ranking'].values()) >= q.family_ranking_accuracy and
        min(metrics['task_coverage'].values()) >= .5 and metrics['reward_margin_median'] >= q.reward_margin)
    return metrics


class CalibratedGateEnv(ExplorationCalmEnv):
    def contract(self):
        return {**super().contract(), 'schema': 'myo.vertical_calm_calibrated_gate.v1',
                'gate_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


class CalibratedGatePPO(ExplorationCalmPPO):
    def _setup_model(self):
        super()._setup_model()
        self._gate_train_panel = quality_bank(0, 'train', self.reward_quality)

    def _excluded_save_params(self):
        return super()._excluded_save_params()+['_gate_train_panel']

    def fit_discriminator(self, *, minimum_updates=None):
        settings = self.coverage_settings
        minimum = settings.minimum_d_updates if minimum_updates is None else minimum_updates
        before_policy = parameter_hash(self.policy)
        start = time.monotonic()
        current_h = np.asarray(self.pending_history, dtype=np.float32).reshape(-1, 20)
        current_r = np.asarray(self.pending_reference, dtype=np.float32).reshape(-1, 42)
        all_h = np.concatenate((self.replay_history, current_h))
        all_r = np.concatenate((self.replay_reference, current_r))
        h = torch.tensor(all_h)
        with torch.no_grad():
            fake_z = self.policy.mlp_extractor.encoder(torch.tensor(all_r)) if len(all_r) else None
        before = calibrated_metrics(self)
        best = copy.deepcopy(self.discriminator.state_dict()), copy.deepcopy(self.disc_optimizer.state_dict())
        key = (quality_score(before, self.reward_quality), -before['classification_loss'])
        best_update = 0; trace = []; metrics = before; passed = False
        bank = self._reference_cache
        weights = torch.tensor(bank['weights'])
        for update in range(1, settings.maximum_d_updates+1):
            indices = torch.multinomial(weights, 128, replacement=True).numpy()
            offsets = torch.randint(91, (128,)).numpy()
            real = torch.tensor(bank['histories'][indices, offsets])
            clips = torch.tensor(bank['clips'][indices])
            with torch.no_grad():
                z = self.policy.mlp_extractor.encoder(clips)
                wrong = clips.roll(int(torch.randint(1, 128, ()).item()), 0)
                mask = incompatible_pairs(real, wrong, self.reward_quality)
                wrong_z = self.policy.mlp_extractor.encoder(wrong)
            normalized = self.discriminator.normalized(real).detach().requires_grad_(True)
            positive = self.discriminator.forward_normalized(normalized, z)
            conditional = None
            if mask.any():
                negative_code = self.discriminator(real[mask], wrong_z[mask])
                conditional = .5*(F.softplus(-positive[mask]).mean()+F.softplus(negative_code).mean())
            if len(h):
                index = torch.randint(len(h), (128,))
                if len(current_h):
                    index[:64] = torch.randint(len(self.replay_history), len(h), (64,))
                generated = self.discriminator(h[index], fake_z[index])
                classification = .5*(F.softplus(-positive).mean()+F.softplus(generated).mean())
                if conditional is not None:
                    classification = (2*classification+conditional)/3
            elif conditional is not None:
                generated = None; classification = conditional
            else:
                continue
            gradient = torch.autograd.grad(positive.sum(), normalized, create_graph=True)[0]
            penalty = gradient.square().sum(-1).mean()
            l2 = sum(p.square().sum() for p in self.discriminator.parameters() if p.ndim > 1)
            loss = classification+settings.r1*penalty+.01*self.discriminator.logit.weight.square().sum()+1e-4*l2
            self.disc_optimizer.zero_grad(set_to_none=True)
            loss.backward(); nn.utils.clip_grad_norm_(self.discriminator.parameters(), 5.)
            self.disc_optimizer.step()
            if update % settings.check_updates == 0 or update == settings.maximum_d_updates:
                metrics = calibrated_metrics(self)
                trace.append(dict(updates=update, real=metrics['real_accuracy'], wrong=metrics['wrong_accuracy'],
                                  ranking=metrics['ranking_accuracy'], margin=metrics['reward_margin_median'], threshold=metrics['classification_threshold']))
                if update % 256 == 0:
                    print(f"D updates={update} real={metrics['real_accuracy']:.3f} "
                          f"wrong={metrics['wrong_accuracy']:.3f} rank={metrics['ranking_accuracy']:.3f}", flush=True)
                candidate = (quality_score(metrics, self.reward_quality), -metrics['classification_loss'])
                if candidate > key:
                    key = candidate; best_update = update
                    best = copy.deepcopy(self.discriminator.state_dict()), copy.deepcopy(self.disc_optimizer.state_dict())
                if metrics['passed'] and update >= minimum:
                    passed = True
                    break
        if not passed:
            self.discriminator.load_state_dict(best[0]); self.disc_optimizer.load_state_dict(best[1])
            metrics = calibrated_metrics(self)
        self.replay_history = all_h[-8192:].copy(); self.replay_reference = all_r[-8192:].copy()
        self.pending_history = []; self.pending_reference = []
        if parameter_hash(self.policy) != before_policy:
            raise RuntimeError('Discriminator changed policy/encoder')
        return dict(passed=passed, stop_reason='quality_reached' if passed else 'maximum_updates',
                    updates=update, selected_updates=update if passed else best_update,
                    before=before, after=metrics, trace=trace, generated_samples=len(all_h),
                    elapsed_s=time.monotonic()-start)


def gate_contract():
    return dict(schema='myo.calm_calibrated_gate_training.v1',
        threshold='midpoint [quantile(train wrong,.85), quantile(train real,.15)]; '
                  'train and validation must both satisfy original acceptance/rejection limits',
        reward='unchanged raw D logits: min(20,2*softplus(logit)); failure -10',
        contrast='original unshifted reward margin and ranking/family/coverage criteria',
        historical_audit='inherited quality_before/after_ppo_before_d metrics use zero threshold for comparison',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def transfer_gate(model, old):
    saved = old.snapshot()
    monitor = copy.deepcopy(model.get_env().envs[0].rewards)
    seeds = copy.deepcopy(model.get_env()._seeds)
    options = copy.deepcopy(model.get_env()._options)
    env = CalibratedGateEnv(model.coverage_settings, model.exploration_settings)
    env.restore(saved)
    model.__class__ = CalibratedGatePPO
    model._gate_train_panel = quality_bank(0, 'train', model.reward_quality)
    np.testing.assert_array_equal(old.observation(), env.observation())
    model.set_env(env, force_reset=False); model.bind(env)
    vector = model.get_env()
    vector._seeds = seeds; vector._options = options
    vector.envs[0].needs_reset = env.done; vector.envs[0].rewards = monitor
    old.close()
    return env


def save_gate(model, env, path):
    save_exploration(model, env, path)
    meta_path = Path(str(path)+'.metadata.json')
    meta = json.loads(meta_path.read_text()); meta['gate_training'] = gate_contract()
    meta_path.write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')


def load_gate(path, *, resume=False):
    path = Path(path)
    meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    config = meta['exploration_training']
    env = CalibratedGateEnv(CoverageSettings(**config['coverage']['settings']), ExplorationSettings(**config['settings']))
    expected = contract(env, meta['contract']['predictor_identity'])
    if (expected != meta['contract'] or meta['gate_training'] != gate_contract() or
        hashlib.sha256(path.read_bytes()).hexdigest() != meta['checkpoint_sha256']):
        raise ValueError('Calibrated gate checkpoint contract/identity mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model = CalibratedGatePPO.load(path, env=env, device='cpu', force_reset=False)
    if (model.calm_contract != expected or exploration_contract(model) != config or
        model.num_timesteps != meta['trained_steps'] or
        parameter_hash(model.policy) != meta['policy_weights_sha256'] or
        parameter_hash(model.discriminator) != meta['discriminator_weights_sha256']):
        raise ValueError('Calibrated gate runtime identity mismatch')
    saved = model.runtime_checkpoint
    env.restore(saved['environment']); model.bind(env)
    vector = model.get_env()
    vector._seeds = copy.deepcopy(model.vector_reset_queue['seeds'])
    vector._options = copy.deepcopy(model.vector_reset_queue['options'])
    vector.envs[0].needs_reset = env.done; vector.envs[0].rewards = saved['monitor_rewards']
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta
