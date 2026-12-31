"""Isolate discriminator learning, mean/sample execution, and native code control."""
import argparse
from dataclasses import asdict
import time

import numpy as np
import torch
from pathlib import Path

from myo.train_vertical_ppo import write_json
from myo.train_vertical_calm import (load_training_calm,save_training_calm,discriminator_audit,
                                     update_discriminator_only)
from myo.vertical_calm import CalmEnv,catalog,features,CLIP_TIMES
from myo.vertical_calm_hierarchy import calm_bundle,CalmHierarchyEnv
from myo.vertical_motion_ppo import parameter_hash
from myo.vertical_hierarchy import Task


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--warmup-groups',type=int,default=32)
    p.add_argument('--components',type=int,choices=range(1,9),default=8)
    p.add_argument('--lower-mode',choices=('mean','sample'),default='mean')
    p.add_argument('--warmup-checkpoint',type=Path)
    args=p.parse_args();torch.set_num_threads(1)
    if args.output.exists():raise FileExistsError(args.output)
    if args.warmup_checkpoint and args.warmup_checkpoint.exists():raise FileExistsError(args.warmup_checkpoint)
    model,env,meta=load_training_calm(args.controller)
    started=time.monotonic()
    h=np.asarray(model.pending_history).reshape(-1,10,2)[:,-1]
    result={'parent_sha256':meta['checkpoint_sha256'],'training_steps':model.num_timesteps,
            'code_execution_mode':args.lower_mode,
            'sampled_training_q_mm_percentiles':np.percentile(h[:,0]*50,[5,50,95]).tolist(),
            'discriminator_before':discriminator_audit(model,env.stage),'execution':[]}
    result['discriminator_before_train']=discriminator_audit(model,env.stage,'train')
    probe=CalmEnv(env.stage);model.bind(probe)
    for deterministic,seed in ((True,0),(False,0),(False,1),(False,2)):
        torch.manual_seed(seed)
        obs,_=probe.reset(options={'task':asdict(Task('hold','hold',0.,0.)),'tracking':True})
        rows=[]
        while not probe.done:
            command,_=model.predict(obs,deterministic=deterministic)
            obs,_,failed,_,_=probe.step(command)
            rows.append([probe.physical.time,probe.physical.position,probe.physical.velocity,
                         *command,*probe.physical.activation])
        a=np.asarray(rows);tail=a[:,0]>=5.
        result['execution'].append({'deterministic':deterministic,'seed':seed,'failed':bool(failed),
            'tail_q_mean_mm':float(a[tail,1].mean()*1000) if tail.any() else None,
            'tail_q_rmse_mm':float(np.sqrt(np.mean(a[tail,1]**2))*1000) if tail.any() else None,
            'mean_excitation':a[:,3:5].mean(0).tolist(),'mean_activation':a[:,5:7].mean(0).tolist(),
            'samples':a.tolist()})
    native=CalmHierarchyEnv(calm_bundle(args.controller,args.components,args.lower_mode))
    result['chart']=native.executor.bundle['chart'];result['native_codes']=[]
    points=[np.full(args.components,.5)]
    for axis in range(args.components):
        for value in (.1,.9):
            point=np.full(args.components,.5);point[axis]=value;points.append(point)
    for point in points:
        if args.lower_mode=='sample':torch.manual_seed(9001)
        native.reset(options={'task':asdict(Task('hold','hold',0.,0.))});rows=[]
        for _ in range(30):
            _,_,failed,done,info=native.step(point);rows.extend(info['lower_samples'])
            if failed or done:break
        a=np.array(rows)
        result['native_codes'].append({'action':point.tolist(),'final_q_mm':float(a[-1,1]*1000),
            'failed':bool(failed),'code_norm':float(np.linalg.norm(native.last_code)),'samples':a.tolist()})
    # Arbitrary PCA axes can be far from the learned reference manifold. Test
    # known E(R) codes as well, from exactly the same complete native state.
    result['known_codes']=[]
    for task in catalog('train',env.stage):
        with torch.no_grad():
            z=model.policy.mlp_extractor.encoder(torch.as_tensor(features(task,CLIP_TIMES)[None])).numpy()[0]
        point=np.clip(.5*(1+(z-native.executor.center)@native.executor.basis/native.executor.scales),0.,1.)
        reconstruction=float(np.linalg.norm(native.executor.code(point)-z))
        if args.components==8 and reconstruction>2e-6:raise RuntimeError('Known code reconstruction mismatch')
        if args.lower_mode=='sample':torch.manual_seed(9001)
        native.reset(options={'task':asdict(Task('same_start','hold',0.,0.))});rows=[]
        for _ in range(30):
            _,_,failed,done,info=native.step(point);rows.extend(info['lower_samples'])
            if failed or done:break
        a=np.asarray(rows)
        result['known_codes'].append({'task':asdict(task),'reconstruction_error':reconstruction,
            'final_q_mm':float(a[-1,1]*1000),'failed':bool(failed),'samples':a.tolist()})
    original=parameter_hash(model.policy)
    for _ in range(args.warmup_groups):update_discriminator_only(model)
    assert parameter_hash(model.policy)==original
    result['discriminator_after']=discriminator_audit(model,env.stage)
    result['discriminator_after_train']=discriminator_audit(model,env.stage,'train')
    result['warmup_groups']=args.warmup_groups
    result['policy_unchanged']=True;result['elapsed_s']=time.monotonic()-started
    if args.warmup_checkpoint:
        model.disc_warmup_groups=getattr(model,'disc_warmup_groups',0)+args.warmup_groups
        model.discriminator_warmup_parent={'checkpoint_sha256':meta['checkpoint_sha256'],
                                          'groups':args.warmup_groups,'policy_unchanged':True}
        args.warmup_checkpoint.parent.mkdir(parents=True,exist_ok=True)
        save_training_calm(model,env,args.warmup_checkpoint)
    write_json(args.output,result)
    print({'D_before':result['discriminator_before']['matched_minus_wrong_logit'],
           'D_after':result['discriminator_after']['matched_minus_wrong_logit'],
           'wrong_before':result['discriminator_before']['wrong_reference_accuracy'],
           'wrong_after':result['discriminator_after']['wrong_reference_accuracy'],
           'code_q_mm':[r['final_q_mm'] for r in result['native_codes']],
           'known_code_q_mm':[r['final_q_mm'] for r in result['known_codes']],
           'mean_vs_sample_q_mm':[r['tail_q_mean_mm'] for r in result['execution']]},flush=True)
    model.get_env().close();probe.close();native.close()


if __name__=='__main__':main()
