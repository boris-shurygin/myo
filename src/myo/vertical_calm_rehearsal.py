"""Cumulative reference rehearsal for normalized CALM; unchanged native plant."""
import copy
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from .vertical_calm import CLIP_TIMES, HISTORY_TIMES, features, contract
from .vertical_calm_curriculum import curriculum_tasks, curriculum_contract
from .vertical_calm_value import ValueEnv, ValuePPO, ValueSettings, value_contract, save_value
from .vertical_calm_coverage import CoverageSettings
from .vertical_calm_exploration import ExplorationSettings, exploration_contract
from .vertical_calm_direction import direction_contract
from .vertical_calm_gate import gate_contract
from .vertical_calm_quality import incompatible_pairs
from .vertical_motion_ppo import parameter_hash


@lru_cache(maxsize=6)
def rehearsal_bank(stage, split='train'):
    tasks = []
    seen = set()
    for previous in range(stage+1):
        for task in curriculum_tasks(previous, split):
            key = features(task, CLIP_TIMES).tobytes()
            if key not in seen:
                seen.add(key); tasks.append(task)
    clips = np.stack([features(t, CLIP_TIMES) for t in tasks])
    overlap = np.stack([features(t, .02+CLIP_TIMES) for t in tasks])
    histories = np.stack([[features(t, offset+HISTORY_TIMES) for offset in np.arange(91)*.02] for t in tasks])
    weights = np.full(len(tasks), 1./len(tasks))
    digest = hashlib.sha256(clips.tobytes()+histories.tobytes()+weights.tobytes()).hexdigest()
    return dict(tasks=tuple(tasks), clips=clips, overlap=overlap, histories=histories,
                weights=weights, sha256=digest)


def rehearsal_contract(stage):
    return dict(schema='myo.calm_rehearsal_training.v1', stage=stage,
        datasets={split:[asdict(t) for t in rehearsal_bank(stage, split)['tasks']]
                  for split in ('train','validation')},
        bank_sha256={s:rehearsal_bank(stage,s)['sha256'] for s in ('train','validation')},
        sampling='uniform over unique canonical references from all stages through the current one',
        learning='same cumulative references in native episodes, E regularizer, D real pairs and D QA',
        normalization='unchanged frozen parent D coordinates; continued train-only output-preserving value statistics',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


class RehearsalEnv(ValueEnv):
    def __init__(self, coverage, exploration, stage, value_settings):
        super().__init__(coverage, exploration, stage, value_settings)
        self.bank = rehearsal_bank(stage)

    def contract(self):
        current = rehearsal_contract(self.curriculum_stage)
        return {**super().contract(), 'schema':'myo.vertical_calm_rehearsal.v1',
                'rehearsal_training':current, 'dataset':current['datasets'],
                'direction_training':{**direction_contract(), 'panels':'cumulative canonical inverse reaches'}}


def rehearsal_panels(stage,split,quality):
    bank=rehearsal_bank(stage,split)
    histories=[];refs=[];families=[];names=[]
    dh=[];dr=[];dw=[];groups=[]
    task_index={(t.start_m,t.end_m):i for i,t in enumerate(bank['tasks']) if t.family=='reach'}
    pair_groups={key:i for i,key in enumerate(sorted({tuple(sorted(p)) for p in task_index}))}
    for i,t in enumerate(bank['tasks']):
        for offset in range(0,91,5):
            h=bank['histories'][i,offset]
            histories.append(h);refs.append(bank['clips'][i]);families.append(t.family);names.append(t.name)
            if t.family=='reach':
                other=task_index[(t.end_m,t.start_m)]
                dh.append(h);dr.append(bank['clips'][i]);dw.append(bank['clips'][other])
                groups.append(pair_groups[tuple(sorted((t.start_m,t.end_m)))])
    h,r=map(lambda x:torch.tensor(np.array(x)),(histories,refs))
    left=[];right=[]
    for i in range(len(h)):
        valid=incompatible_pairs(h[i:i+1].expand(len(r),-1),r,quality).nonzero().flatten()
        left.extend([i]*len(valid));right.extend(valid.tolist())
    qbank=(h,r,torch.tensor(left),torch.tensor(right),families,names)
    h,r,w=map(lambda x:torch.tensor(np.array(x)),(dh,dr,dw))
    mask=incompatible_pairs(h,w,quality)
    return qbank,(h[mask],r[mask],w[mask],torch.tensor(groups)[mask])



def configure_rehearsal(model, stage):
    model.curriculum_stage = stage
    bank = rehearsal_bank(stage)
    model._reference_cache = bank
    model.train_clips = bank['clips']; model.overlap_clips = bank['overlap']
    train, td = rehearsal_panels(stage, 'train', model.reward_quality)
    validation, vd = rehearsal_panels(stage, 'validation', model.reward_quality)
    model._gate_train_panel = train; model._development_panel = validation
    model._direction_panels = {'train':td, 'validation':vd}


class RehearsalPPO(ValuePPO):
    def _setup_model(self):
        super()._setup_model()
        configure_rehearsal(self, self.curriculum_stage)


def transfer_rehearsal(model, old):
    before = parameter_hash(model.policy), parameter_hash(model.discriminator)
    env = RehearsalEnv(model.coverage_settings, model.exploration_settings,
                       model.curriculum_stage, model.value_settings)
    env.restore(old.snapshot()); env.done = True
    model.__class__ = RehearsalPPO
    configure_rehearsal(model, model.curriculum_stage)
    model.replay_history = np.empty((0,20), dtype=np.float32)
    model.replay_reference = np.empty((0,42), dtype=np.float32)
    model.pending_history = []; model.pending_reference = []
    model.set_env(env, force_reset=True); model.bind(env); old.close()
    assert before == (parameter_hash(model.policy), parameter_hash(model.discriminator))
    return env


def save_rehearsal(model, env, path):
    save_value(model, env, path)
    p = Path(str(path)+'.metadata.json'); meta = json.loads(p.read_text())
    meta['rehearsal_training'] = rehearsal_contract(model.curriculum_stage)
    meta['direction_training'] = {**direction_contract(), 'panels':'cumulative canonical inverse reaches'}
    p.write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')


def load_rehearsal(path, *, resume=False):
    path = Path(path); meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    cfg = meta['exploration_training']; stage = meta['curriculum_training']['stage']
    settings = ValueSettings(**meta['value_training']['settings'])
    env = RehearsalEnv(CoverageSettings(**cfg['coverage']['settings']), ExplorationSettings(**cfg['settings']), stage, settings)
    expected = contract(env, meta['contract']['predictor_identity'])
    if (meta['contract'] != expected or meta['value_training'] != value_contract(settings)
            or meta['rehearsal_training'] != rehearsal_contract(stage)
            or meta['curriculum_training'] != curriculum_contract(stage)
            or meta['gate_training'] != gate_contract()
            or meta['direction_training'] != {**direction_contract(), 'panels': 'cumulative canonical inverse reaches'}
            or hashlib.sha256(path.read_bytes()).hexdigest() != meta['checkpoint_sha256']):
        raise ValueError('Rehearsal checkpoint contract mismatch')
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    model = RehearsalPPO.load(path, env=env, device='cpu', force_reset=False)
    head = model.policy.value_net
    if (model.calm_contract != expected or exploration_contract(model) != cfg
            or model.curriculum_stage != stage or model.value_settings != settings
            or model.num_timesteps != meta['trained_steps']
            or parameter_hash(model.policy) != meta['policy_weights_sha256']
            or parameter_hash(model.discriminator) != meta['discriminator_weights_sha256']
            or dict(mean=float(head.mean), std=float(head.scale), count=int(head.count)) != meta['value_statistics']):
        raise ValueError('Rehearsal runtime identity mismatch')
    saved = model.runtime_checkpoint; env.restore(saved['environment']); model.bind(env)
    vector = model.get_env(); vector._seeds = copy.deepcopy(model.vector_reset_queue['seeds'])
    vector._options = copy.deepcopy(model.vector_reset_queue['options'])
    vector.envs[0].needs_reset = env.done; vector.envs[0].rewards = saved['monitor_rewards']
    rng = (saved['python_rng'], saved['numpy_rng'], saved['torch_rng']) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta
