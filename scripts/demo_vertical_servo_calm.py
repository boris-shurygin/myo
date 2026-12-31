"""Replay selectable CALM references through the two learned motor levels."""
import argparse
import json
from pathlib import Path
import queue
import time

import torch
from myo import vertical_servo_calm as c


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller',type=Path,default=c.ROOT/'runs/servo_skills/calm1/best.zip')
    p.add_argument('--split',choices=('train','validation','test'),default='validation')
    p.add_argument('--clip',type=int,default=0)
    p.add_argument('--start-frame',type=int,choices=(0,90),default=0)
    p.add_argument('--view',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1);torch.set_flush_denormal(True)
    dataset,(lower,_)=c.ServoDataset(),c.load_servo()
    if not 0<=args.clip<len(dataset.records[args.split]):p.error('Clip index outside selected split')
    model,saved,_=c.load(args.controller,lower)
    saved.close()
    env=c.SkillEnv(dataset,lower,args.split);env.reward_evaluator=model.style_reward
    index=args.clip
    def reset():return env.reset(seed=0,options=dict(clip_index=index,start_frame=args.start_frame))[0]
    obs=reset();viewer=None;keys=queue.SimpleQueue();paused=False;deadline=time.monotonic()
    if args.view:
        from myo.vertical_viewer import VerticalViewer
        viewer=VerticalViewer(env.physical,key_callback=keys.put,camera_distance=2.2)
    info={};steps=0
    try:
        while viewer is not None or not env.done:
            if viewer is not None and not viewer.is_running():break
            while not keys.empty():
                key=keys.get()
                if key==32:paused=not paused
                elif key==ord('R'):obs=reset();paused=False;steps=0
                elif key in (262,263):
                    index=(index+(1 if key==262 else -1))%len(dataset.records[args.split])
                    obs=reset();paused=False;steps=0
            if not paused and not env.done:
                action,_=model.predict(obs,deterministic=True)
                obs,_,_,_,info=env.step(action);steps+=1
            if viewer is not None:
                import mujoco
                target=env.clip['pairs'][env.frame,0]
                overlay=[(mujoco.mjtFont.mjFONT_NORMAL,mujoco.mjtGridPos.mjGRID_TOP,
                    f'CALM SKILLS | {env.clip["name"]}\nE(reference2s) | skill20ms | muscle5ms | transport40ms\n'
                    'Left/Right: restart another reference | R: restart | Space: pause\n'
                    f'Episode {env.steps*.02:.2f}/2.40s | Goal controller not trained','')]
                viewer.sync(env.physical,target_m=float(target),overlays=overlay)
                deadline+=.02;time.sleep(max(0.,deadline-time.monotonic()))
                if paused or env.done:deadline=time.monotonic()
            elif env.done:break
    finally:
        if viewer is not None:viewer.close()
        env.close()
    print(json.dumps(dict(clip=env.clip['name'],steps=steps,failed=info.get('physical_failure'),
        q_final_mm=env.physical.position*1000,q_ref_final_mm=info.get('q_ref_m',0.)*1000)))


if __name__=='__main__':main()
