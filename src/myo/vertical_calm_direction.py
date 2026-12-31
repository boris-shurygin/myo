"""Retain low-speed opposite-motion negatives and verify directional conditioning."""
from dataclasses import replace
import copy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from .vertical_calm import CLIP_TIMES,HISTORY_TIMES,features,contract
from .vertical_calm_coverage import CoverageSettings
from .vertical_calm_exploration import ExplorationSettings,exploration_contract
from .vertical_calm_gate import CalibratedGateEnv,CalibratedGatePPO,calibrated_metrics,gate_contract,save_gate
from .vertical_calm_quality import incompatible_pairs,quality_bank
from .vertical_hierarchy import Task
from .vertical_motion_ppo import parameter_hash


def direction_panel(quality,split):
    width={'train':.016,'validation':.012}[split]
    histories=[];references=[];wrong=[];groups=[]
    for group,(a,b) in enumerate(((0.,width),(-width,0.),(-width,width))):
        for reverse in (False,True):
            start,end=(b,a) if reverse else (a,b)
            good=Task('direction','reach',start,end,2.,onset_s=0.)
            other=Task('reverse','reach',end,start,2.,onset_s=0.)
            for t in (.2,.4,.6,.8,.9,1.,1.1,1.2,1.4,1.6,1.8):
                histories.append(features(good,t-.18+HISTORY_TIMES))
                references.append(features(good,CLIP_TIMES))
                wrong.append(features(other,CLIP_TIMES));groups.append(group)
    h,r,w=map(lambda x:torch.tensor(np.array(x)),(histories,references,wrong))
    mask=incompatible_pairs(h,w,quality)
    return h[mask],r[mask],w[mask],torch.tensor(groups)[mask]


@torch.no_grad()
def direction_metrics(model):
    result={}
    for split,(h,r,w,groups) in model._direction_panels.items():
        encoder=model.policy.mlp_extractor.encoder
        good=model.discriminator(h,encoder(r));bad=model.discriminator(h,encoder(w))
        margins=(2*F.softplus(good)).clamp(max=20)-(2*F.softplus(bad)).clamp(max=20)
        ranks={str(int(g)):float((good[groups==g]>bad[groups==g]).float().mean()) for g in groups.unique()}
        rank=float((good>bad).float().mean())
        median=float(margins.median())
        result[split]=dict(samples=len(h),ranking=rank,group_ranking=ranks,reward_margin_median=median,
            passed=bool(rank>=.9 and min(ranks.values())>=.8 and median>=.2))
    result['passed']=all(result[s]['passed'] for s in ('train','validation'))
    return result


def direction_contract():
    return dict(schema='myo.calm_direction_training.v1',velocity_tolerance_m_s=.005,
        rank=.9,minimum_group_rank=.8,median_raw_reward_margin=.2,
        panels='known canonical 2s reaches in both directions; train16mm/validation12mm; omit shared compatible phases',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


class DirectionEnv(CalibratedGateEnv):
    def contract(self):
        return {**super().contract(),'schema':'myo.vertical_calm_direction.v1',
                'direction_training':direction_contract()}


class DirectionPPO(CalibratedGatePPO):
    def _setup_model(self):
        super()._setup_model()
        self._direction_panels={s:direction_panel(self.reward_quality,s) for s in ('train','validation')}

    def _excluded_save_params(self):
        return super()._excluded_save_params()+['_direction_panels']

    def fit_discriminator(self,*,minimum_updates=None):
        settings=self.coverage_settings
        minimum=settings.minimum_d_updates if minimum_updates is None else minimum_updates
        initial=direction_metrics(self)
        total=0;trace=[];best_update=0
        best_key=(min(initial[s]['ranking'] for s in ('train','validation')),
                  min(initial[s]['reward_margin_median'] for s in ('train','validation')))
        best=copy.deepcopy(self.discriminator.state_dict()),copy.deepcopy(self.disc_optimizer.state_dict())
        passed=False
        while total<settings.maximum_d_updates:
            remaining=settings.maximum_d_updates-total
            self.coverage_settings=replace(settings,maximum_d_updates=remaining)
            try:
                fitted=super().fit_discriminator(minimum_updates=min(remaining,max(settings.check_updates,minimum-total)))
            finally:self.coverage_settings=settings
            total+=fitted['updates']
            metrics=direction_metrics(self)
            key=(min(metrics[s]['ranking'] for s in ('train','validation')),
                 min(metrics[s]['reward_margin_median'] for s in ('train','validation')))
            trace.append(dict(updates=total,global_passed=fitted['passed'],direction=metrics))
            if key>best_key:
                best_key=key;best_update=total
                best=copy.deepcopy(self.discriminator.state_dict()),copy.deepcopy(self.disc_optimizer.state_dict())
            if fitted['passed'] and metrics['passed'] and total>=minimum:
                passed=True;break
            if not fitted['passed']:break
        if not passed and best is not None:
            self.discriminator.load_state_dict(best[0]);self.disc_optimizer.load_state_dict(best[1])
        return dict(passed=passed,updates=total,selected_updates=total if passed else best_update,
                    after=calibrated_metrics(self),direction=direction_metrics(self),trace=trace,
                    stop_reason='quality_and_direction_reached' if passed else 'direction_quality_cap')


def transfer_direction(model,old):
    before=parameter_hash(model.policy),parameter_hash(model.discriminator)
    model.reward_quality=replace(model.reward_quality,velocity_tolerance_m_s=.005)
    env=DirectionEnv(model.coverage_settings,model.exploration_settings)
    env.restore(old.snapshot())
    vector=model.get_env();seeds,options=copy.deepcopy(vector._seeds),copy.deepcopy(vector._options)
    rewards=copy.deepcopy(vector.envs[0].rewards)
    model.__class__=DirectionPPO
    model._development_panel=quality_bank(0,'validation',model.reward_quality)
    model._gate_train_panel=quality_bank(0,'train',model.reward_quality)
    model._direction_panels={s:direction_panel(model.reward_quality,s) for s in ('train','validation')}
    model.set_env(env,force_reset=False);model.bind(env)
    vector=model.get_env();vector._seeds=seeds;vector._options=options
    vector.envs[0].needs_reset=env.done;vector.envs[0].rewards=rewards
    np.testing.assert_array_equal(env.observation(),old.observation())
    assert before==(parameter_hash(model.policy),parameter_hash(model.discriminator))
    old.close()
    return env


def save_direction(model,env,path):
    save_gate(model,env,path)
    p=Path(str(path)+'.metadata.json');meta=json.loads(p.read_text())
    meta['direction_training']=direction_contract()
    p.write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')


def load_direction(path,*,resume=False):
    path=Path(path);meta=json.loads(Path(str(path)+'.metadata.json').read_text())
    cfg=meta['exploration_training']
    env=DirectionEnv(CoverageSettings(**cfg['coverage']['settings']),ExplorationSettings(**cfg['settings']))
    expected=contract(env,meta['contract']['predictor_identity'])
    if (meta['contract']!=expected or meta['direction_training']!=direction_contract()
            or meta['gate_training']!=gate_contract()
            or hashlib.sha256(path.read_bytes()).hexdigest()!=meta['checkpoint_sha256']):
        raise ValueError('Direction checkpoint contract mismatch')
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    model=DirectionPPO.load(path,env=env,device='cpu',force_reset=False)
    if (model.calm_contract!=expected or exploration_contract(model)!=cfg
            or model.num_timesteps!=meta['trained_steps']
            or parameter_hash(model.policy)!=meta['policy_weights_sha256']
            or parameter_hash(model.discriminator)!=meta['discriminator_weights_sha256']):
        raise ValueError('Direction runtime identity mismatch')
    saved=model.runtime_checkpoint;env.restore(saved['environment']);model.bind(env)
    vector=model.get_env();vector._seeds=copy.deepcopy(model.vector_reset_queue['seeds'])
    vector._options=copy.deepcopy(model.vector_reset_queue['options'])
    vector.envs[0].needs_reset=env.done;vector.envs[0].rewards=saved['monitor_rewards']
    rng=(saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model,env,meta
