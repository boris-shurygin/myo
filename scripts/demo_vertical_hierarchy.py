"""Interactive task -> learned code -> learned muscles; no automatic resets."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import queue
import time

import numpy as np
import torch

from myo.vertical_hierarchy import Task, load_high


def hierarchy_overlays(env,mode,amplitude,period,upper_repeat,title='LEARNED HIERARCHY'):
    import mujoco
    q,v=env.motion.reference(env.physical.time)
    return [(mujoco.mjtFont.mjFONT_NORMAL,mujoco.mjtGridPos.mjGRID_TOP,
        f'{title} | {mode}\nTarget {q*1000:+.1f} mm | Speed {v*1000:+.1f} mm/s\n'
        f'Upper {upper_repeat*20}ms | Muscles 20ms',''),
        (mujoco.mjtFont.mjFONT_NORMAL,mujoco.mjtGridPos.mjGRID_BOTTOM,
        '1 hold 2 sine 3 cycle 4 fast-up 5 slow-up 6 steps\n'
        'Arrows: target | A/Z: amplitude | Q/E: period\n'
        'Space: pause | R: restart | P/O: push +/-2N\n'
        f'Amplitude {amplitude*1000:.0f}mm | Period {period:.1f}s | Error {(env.physical.position-q)*1000:+.1f}mm','')]


def main(*,load_controller=load_high,title='LEARNED HIERARCHY'):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controller',type=Path)
    parser.add_argument('--view',action='store_true')
    parser.add_argument('--seed',type=int,default=0,help='Reproducible motor-noise sequence for stochastic executors')
    parser.add_argument('--seconds',type=float)
    parser.add_argument('--mode',choices=('hold','sine','oscillate','fast_up','slow_up','sequence'),default='hold')
    parser.add_argument('--target-mm',type=float,default=0.)
    parser.add_argument('--amplitude-mm',type=float,default=30.)
    parser.add_argument('--period',type=float,default=5.6)
    parser.add_argument('--initial-mm',type=float,default=0.)
    parser.add_argument('--output',type=Path,help='Optional native trajectory JSON; never overwritten')
    parser.add_argument('--snapshot',type=Path,help='Optional final rendered PNG; set MUJOCO_GL=egl for headless use')
    args=parser.parse_args()
    if args.output is not None and args.output.exists():raise FileExistsError(args.output)
    if args.snapshot is not None and args.snapshot.exists():raise FileExistsError(args.snapshot)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    expected_sha=None
    if args.controller is None:
        selected=json.loads(Path('runs/ase_vertical/stand.json').read_text())
        args.controller=Path(selected['controller'])
        expected_sha=selected['checkpoint_sha256']
    if abs(args.target_mm)>30 or not 5<=args.amplitude_mm<=30 or args.period<4.8:
        parser.error('Use targets/amplitudes within30mm; period>=4.8s')
    if abs(args.initial_mm)>30 or (args.seconds is not None and args.seconds<=0):
        parser.error('Initial position must be within30mm; positive duration')
    model,env,metadata=load_controller(args.controller)
    if expected_sha is not None and expected_sha!=metadata['checkpoint_sha256']:
        raise ValueError('Default stand checkpoint identity mismatch')
    limit=args.seconds if args.seconds is not None else (float('inf') if args.view else 24.)
    upper_repeat=env.upper_repeat
    env.upper_repeat=1  # Same held upper action, but render every native20ms.
    env.episode_seconds=limit
    env.reset(options={'task':asdict(Task('initial','hold',args.initial_mm/1000,args.initial_mm/1000))})
    mode,target,amplitude,period=args.mode,args.target_mm/1000,args.amplitude_mm/1000,args.period
    program_start=0.;program=None;preparation=None;changed=True;paused=False;restarts=0
    keys=queue.SimpleQueue()
    viewer=None
    if args.view:
        from myo.vertical_viewer import VerticalViewer
        viewer=VerticalViewer(env.physical,key_callback=keys.put,camera_distance=2.2)
    rows=[];events=[];failed=False;deadline=time.monotonic();ticks=0;held_action=None
    push_force=0.;push_until=0.
    try:
        while env.physical.time+1e-9<limit:
            if viewer is not None and not viewer.is_running():break
            while not keys.empty():
                key=keys.get()
                events.append({'time_s':env.physical.time,'key':key})
                if key==32:paused=not paused
                elif key in (265,264):target=float(np.clip(target+(.005 if key==265 else -.005),-.03,.03));mode='hold';changed=True
                elif key in range(49,55):mode=('hold','sine','oscillate','fast_up','slow_up','sequence')[key-49];changed=True
                elif key in (ord('A'),ord('Z')):amplitude=float(np.clip(amplitude+(.005 if key==ord('A') else -.005),.005,.03));changed=True
                elif key in (ord('Q'),ord('E')):period=float(np.clip(period+(.5 if key==ord('Q') else -.5),4.8,12.));changed=True
                elif key in (ord('P'),ord('O')):
                    push_force=2. if key==ord('P') else -2.
                    push_until=env.physical.time+.1
                elif key==ord('R'):
                    env.reset(options={'task':asdict(Task('restart','hold',args.initial_mm/1000,args.initial_mm/1000))})
                    restarts+=1;changed=True
                    ticks=0;held_action=None
                    push_force=0.;push_until=0.
            if changed:
                program_start=env.physical.time
                entry_q=float(env.motion.reference(program_start)[0])
                preparation=Task('prepare_cycle','reach',entry_q,-amplitude,2.,onset_s=program_start)
                program=Task('live',mode if mode not in ('hold','sequence') else 'hold',
                             -amplitude,amplitude,period,onset_s=program_start+2.,repeat=True)
                changed=False
            if mode=='hold':env.motion=Task('manual','hold',target,target)
            elif mode=='sequence':
                goal=(.03,-.025,.015,-.03,0.)[int((env.physical.time-program_start+1e-9)/4.)%5]
                env.motion=Task('sequence','hold',goal,goal)
            else:env.motion=preparation if env.physical.time<program.onset_s else program
            if not paused:
                force=push_force if env.physical.time<push_until-1e-9 else 0.
                env.physical.data.xfrc_applied[1,2]=force
                if held_action is None or ticks%upper_repeat==0:
                    held_action,_=model.predict(env.observation(),deterministic=True)
                _,_,failed,done,info=env.step(held_action)
                ticks+=1
                rows.append([env.physical.time,env.physical.position,env.physical.velocity,info['q_ref'],info['v_ref'],
                             *info['excitation'],*env.physical.activation,*env.physical.forces(),*info['code'],force])
            if viewer is not None:
                q,v=env.motion.reference(env.physical.time)
                viewer.sync(env.physical,target_m=q,overlays=hierarchy_overlays(env,mode,amplitude,period,upper_repeat,title))
                deadline+=.02
                time.sleep(max(0.,deadline-time.monotonic()))
                if paused:deadline=time.monotonic()
            if failed or (not paused and done):break
        if args.snapshot is not None:
            if viewer is not None:
                viewer.close()
                viewer=None
            import struct,zlib,mujoco
            from myo.vertical_visualization import render_frame
            q,v=env.motion.reference(env.physical.time)
            pixels=render_frame(env.physical,target_m=q,overlays=hierarchy_overlays(env,mode,amplitude,period,upper_repeat,title),
                                camera_distance=2.2)
            def chunk(kind,data):
                return struct.pack('!I',len(data))+kind+data+struct.pack('!I',zlib.crc32(kind+data))
            h,w,_=pixels.shape
            raw=b''.join(b'\0'+row.tobytes() for row in pixels)
            args.snapshot.parent.mkdir(parents=True,exist_ok=True)
            args.snapshot.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('!2I5B',w,h,8,2,0,0,0))+
                                      chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b''))
    finally:
        if viewer is not None:viewer.close()
        model.get_env().close()
    a=np.array(rows)
    result={'seconds':env.physical.time,'physical_failure':failed,'explicit_restarts':restarts,
            'position_rmse_m':float(np.sqrt(np.mean((a[:,1]-a[:,3])**2))) if len(a) else None}
    if args.output is not None:
        from myo.train_vertical_ppo import write_json
        args.output.parent.mkdir(parents=True,exist_ok=True)
        write_json(args.output,{'controller_sha256':metadata['checkpoint_sha256'],
            'program':vars(args)|{'controller':str(args.controller),'output':str(args.output),
                                 'snapshot':str(args.snapshot) if args.snapshot is not None else None},
            'result':result,'input_events':events,'final_mode':mode,
            'columns':['time_s','position_m','velocity_m_s','q_ref_m','v_ref_m_s',
                'upper_excitation','lower_excitation','upper_activation','lower_activation',
                'upper_force_N','lower_force_N',*[f'code{i}' for i in range(8)],'external_force_N'],'samples':rows})
    print(json.dumps(result))


if __name__=='__main__':main()
