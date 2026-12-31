"""Versioned warm continuation: preserve the 5ms line, stop only at plateau."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from . import vertical_length_fast as previous
from .vertical_direct_acceleration import DirectPPO
from .vertical_motion_ppo import parameter_hash

ROOT, sha256 = previous.ROOT, previous.sha256
FastEnv, evaluate = previous.FastEnv, previous.evaluate
configure_phase = previous.configure_phase
verify_training_configuration = previous.verify_training_configuration
SCHEMA = 'myo.vertical_length_fast_continue.v1'
PARENT_SHA = '59263d14a01611d419c166bdc939d89eb00c71fca834764403810c56ddeafe82'
PROTOCOL = copy.deepcopy(previous.PROTOCOL)
PROTOCOL.update(version='1.1', run_kind='warm continuation until plateau',
    success_stop=False, regular_train_diagnostics=True, parent_steps=196608,
    parent_checkpoint_sha256=PARENT_SHA)


def adopt_parent(model, env, metadata, path):
    """Change study bookkeeping only; no optimizer, physical or RNG reset."""
    old = model.study
    if old['stop_reason'] != 'success' or old['status'] != 'complete':
        raise ValueError('Continuation requires the completed success parent')
    if old['protocol']['version'] != '1.0' or old['best_steps'] != model.num_timesteps:
        raise ValueError('Continuation parent must be v1.0 last=best')
    study = copy.deepcopy(old)
    study.update(run_id='ML-FP2-plateau', condition='continued5', protocol=PROTOCOL,
        status='running', stop_reason=None, elapsed_s=0.,
        continuation_start_steps=model.num_timesteps, inherited_history_length=len(old['history']),
        parent_elapsed_s=old['elapsed_s'],
        parent=dict(path=str(Path(path).resolve()), checkpoint_sha256=metadata['checkpoint_sha256'],
                    policy_sha256=metadata['policy_sha256'], steps=model.num_timesteps,
                    stop_reason=old['stop_reason'], monitor=copy.deepcopy(old['monitor'])))
    study['events'].append(dict(kind='versioned_continuation', steps=model.num_timesteps,
        old_version='1.0', new_version='1.1', change='disable success stop; retain plateau clock and all runtime state'))
    model.study = study
    return model, env


class Monitor(previous.Monitor):
    def observe(self, steps, panel):
        mse = panel['mean_profile_mse']
        improved = mse <= self.anchor*(1-PROTOCOL['significant_fraction'])
        if improved:
            self.anchor = mse
        self.stale = 0 if improved else self.stale+1
        passed = not panel['failures'] and panel['successes'] == panel['total']
        self.confirmations = self.confirmations+1 if passed else 0
        # Keep pass diagnostics, but a completed panel never terminates this version.
        elapsed = steps-self.phase_start
        following = None
        if self.phase in ('discovery', 'consolidation') and elapsed >= PROTOCOL['minimum_phase_steps']:
            following = {'discovery':'consolidation', 'consolidation':'acquisition'}[self.phase]
        elif self.phase == 'probe' and elapsed >= PROTOCOL['probe_steps']:
            if not improved:
                return 'motor_plateau'
            following = 'post_probe'
        elif elapsed >= PROTOCOL['minimum_phase_steps'] and self.stale >= PROTOCOL['patience']:
            following = {'acquisition':'refinement', 'refinement':'probe'}.get(self.phase)
            if following is None:
                return 'motor_plateau'
        if following:
            self.phase, self.phase_start, self.stale = following, steps, 0
        return None


def contract(dataset):
    result = copy.deepcopy(previous.contract(dataset))
    result.update(schema=SCHEMA, protocol=PROTOCOL)
    for path in (Path(__file__), ROOT/'scripts/train_vertical_length_fast_continue.py',
                 ROOT/'docs/muscle-length-fast-ppo-continuation-protocol.md'):
        result['sources'][str(path.relative_to(ROOT))] = sha256(path)
    return result

def save(model, env, path):
    path = Path(path)
    vec = model.get_env()
    model.length_contract = contract(env.dataset)
    model.dataset_path = env.dataset
    model.runtime_checkpoint = dict(environment=env.snapshot(), python_rng=random.getstate(),
        numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
        monitor_rewards=copy.deepcopy(vec.envs[0].rewards), seeds=vec._seeds, options=vec._options)
    temporary = path.with_name("."+path.stem+".writing.zip")
    model.save(temporary)
    metadata = dict(contract=model.length_contract, dataset_path=env.dataset,
        trained_steps=model.num_timesteps, checkpoint_sha256=sha256(temporary), policy_sha256=parameter_hash(model.policy))
    sidecar = Path(str(temporary)+".metadata.json")
    sidecar.write_text(json.dumps(metadata, indent=2)+"\n")
    os.replace(temporary, path); os.replace(sidecar, Path(str(path)+".metadata.json"))


def load(path, *, resume=False):
    path = Path(path)
    meta = json.loads(Path(str(path)+".metadata.json").read_text())
    expected = json.loads(json.dumps(contract(meta["dataset_path"])))
    if meta["contract"] != expected or sha256(path) != meta["checkpoint_sha256"]:
        raise ValueError("Continuation muscle-length checkpoint contract mismatch")
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = FastEnv(meta["dataset_path"])
    model = DirectPPO.load(path, env=env, device="cpu", force_reset=False)
    if model.length_contract != expected or model.num_timesteps != meta["trained_steps"] or parameter_hash(model.policy) != meta["policy_sha256"]:
        raise ValueError("Continuation muscle-length checkpoint identity mismatch")
    saved = model.runtime_checkpoint
    env.restore(saved["environment"])
    vec = model.get_env()
    vec._seeds, vec._options = saved["seeds"], saved["options"]
    vec.envs[0].needs_reset, vec.envs[0].rewards = env.done, saved["monitor_rewards"]
    model.install_exploration()
    rng = (saved["python_rng"], saved["numpy_rng"], saved["torch_rng"]) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta
