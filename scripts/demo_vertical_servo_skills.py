"""Inspect skill codes over the frozen learned muscle servo; no goal controller."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import queue
import time

import numpy as np
import torch
from myo.vertical_ase import ASEConfig

from myo.vertical_servo_skills import (ROOT, ServoDataset, SkillTrainer, ServoWorld,
    load_servo, sphere, excitation, sha256)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=ROOT/'runs/servo_skills/ase1')
    p.add_argument('--checkpoint',choices=('best','last'),default='best')
    p.add_argument('--code',type=int,default=0)
    p.add_argument('--initial-mm',type=float,default=0.)
    p.add_argument('--seconds',type=float)
    p.add_argument('--view',action='store_true')
    args = p.parse_args()
    if not 0<=args.code<16 or abs(args.initial_mm)>18:
        p.error('Use code0…15 and an initial position within±18mm')
    seconds = args.seconds if args.seconds is not None else (6. if args.view else 1.)
    if seconds<=0: p.error('Duration must be positive')
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    dataset, (model, _) = ServoDataset(), load_servo()
    resolved = json.loads((args.run/'protocol.json').read_text())
    raw = resolved['config']
    config = ASEConfig(**dict(raw,units=tuple(raw['units']),style_units=tuple(raw['style_units'])))
    t = SkillTrainer(dataset,model,config)
    document = 'servo-skills-ase-latent-protocol.md' if resolved['version'] in ('1.1','1.2') else 'servo-skills-ase-protocol.md'
    if resolved['protocol_sha256'] != sha256(ROOT/'docs'/document):
        raise ValueError('Demo protocol differs from archived study')
    t.load(args.run/f'{args.checkpoint}.pt',resolved['protocol_sha256'])
    w = ServoWorld(dataset,replace(t.config,num_envs=1),model)
    w.reset_one(0,np.random.default_rng(6000),q=args.initial_mm/1000)
    codes = sphere(16,t.config.latent_dim,torch.Generator().manual_seed(6001))
    index, paused, failed, steps = args.code, False, False, 0
    keys, viewer, deadline = queue.SimpleQueue(), None, time.monotonic()
    if args.view:
        from myo.vertical_viewer import VerticalViewer
        viewer = VerticalViewer(w.plants[0],key_callback=keys.put,camera_distance=2.2)
    q_values = [w.plants[0].position]
    try:
        while steps*.02<seconds-1e-9:
            if viewer is not None and not viewer.is_running(): break
            while not keys.empty():
                key = keys.get()
                if key==32: paused = not paused
                elif key in (262,263): index = (index+(1 if key==262 else -1))%16
                elif key==ord('R'): w.reset_one(0,np.random.default_rng(6000),q=args.initial_mm/1000)
            if not paused:
                with torch.no_grad():
                    mean = t.network.action_mean(t.observation_moments.normalize(w.state()),codes[index:index+1])
                _, terminal, _ = w.step(excitation(mean).numpy())
                failed, steps = bool(terminal[0]), steps+1
                q_values.append(w.plants[0].position)
            if viewer is not None:
                import mujoco
                overlay = [(mujoco.mjtFont.mjFONT_NORMAL,mujoco.mjtGridPos.mjGRID_TOP,
                    f'SKILL SERVO | code {index}/15 | {args.checkpoint}\nSkill20ms | muscle5ms | transport40ms\n'
                    'Left/Right: code | Space: pause | R: reset\nNo goal controller; codes have no assigned target angle','')]
                viewer.sync(w.plants[0],overlays=overlay)
                deadline += .02
                time.sleep(max(0.,deadline-time.monotonic()))
                if paused: deadline = time.monotonic()
            if failed: break
    finally:
        if viewer is not None: viewer.close()
        w.close(); t.world.close()
    print(json.dumps(dict(code=index,steps=steps,failed=failed,q_min_mm=1000*min(q_values),
        q_max_mm=1000*max(q_values),q_final_mm=1000*q_values[-1],muscle_decisions=steps*4)))


if __name__=='__main__':
    main()
