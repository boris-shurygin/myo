"""Interactive compact CALM lower + task PPO upper, without automatic resets."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import queue
import time

import numpy as np
import torch

from myo.compact_velocity_reward import SCHEMA, load_velocity_compact
from myo.vertical_calm_compact import load_compact
from myo.vertical_hierarchy import Task


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, required=True)
    p.add_argument('--view', action='store_true')
    p.add_argument('--seconds', type=float)
    p.add_argument('--mode', choices=('hold', 'sine', 'oscillate', 'fast_up', 'slow_up'), default='hold')
    p.add_argument('--target-mm', type=float, default=0.)
    p.add_argument('--amplitude-mm', type=float, default=6.)
    p.add_argument('--period', type=float, default=4.8)
    args = p.parse_args()
    if (abs(args.target_mm) > 6 or not 1 <= args.amplitude_mm <= 6 or args.period < 4.8
            or args.seconds is not None and args.seconds <= 0):
        p.error('Use target within +/-6mm, amplitude1..6mm, period>=4.8s and positive duration')
    torch.set_num_threads(1)
    meta = json.loads(Path(str(args.controller)+'.metadata.json').read_text())
    loader = load_velocity_compact if meta['contract']['schema'] == SCHEMA else load_compact
    model, env, meta = loader(args.controller)
    trained_repeat = env.upper_repeat
    # Render every native20ms; hold the upper action for its stored100ms period.
    # Equivalence to the aggregate environment step is covered by native tests.
    env.upper_repeat = 1
    limit = args.seconds if args.seconds is not None else (float('inf') if args.view else 12.)
    env.episode_seconds = limit
    mode, target, amplitude, period = args.mode, args.target_mm/1000, args.amplitude_mm/1000, args.period
    start = target if mode == 'hold' else -amplitude
    env.reset(options={'task': asdict(Task('initial', 'hold', start, start))})
    program = Task('live', mode, -amplitude, amplitude, period, repeat=True)
    preparation = None
    keys = queue.SimpleQueue(); viewer = None
    if args.view:
        from myo.vertical_viewer import VerticalViewer
        viewer = VerticalViewer(env.physical, key_callback=keys.put, camera_distance=2.2)
    held = None; ticks = 0; paused = False; failed = False; restarts = 0
    count = 0; squared_error = 0.; deadline = time.monotonic()
    try:
        while env.physical.time+1e-9 < limit:
            if viewer is not None and not viewer.is_running():
                break
            changed = False
            while not keys.empty():
                key = keys.get()
                if key == 32:
                    paused = not paused
                elif key in (265, 264):
                    target = float(np.clip(target+(.001 if key == 265 else -.001), -.006, .006))
                    mode = 'hold'
                elif 49 <= key <= 53:
                    mode = ('hold', 'sine', 'oscillate', 'fast_up', 'slow_up')[key-49]; changed = True
                elif key in (ord('A'), ord('Z')):
                    amplitude = float(np.clip(amplitude+(.001 if key == ord('A') else -.001), .001, .006)); changed = True
                elif key in (ord('Q'), ord('E')):
                    period = float(np.clip(period+(.5 if key == ord('Q') else -.5), 4.8, 12.)); changed = True
                elif key == ord('R'):
                    initial = target if mode == 'hold' else -amplitude
                    env.reset(options={'task': asdict(Task('restart', 'hold', initial, initial))})
                    held = None; ticks = 0; restarts += 1
                    program = Task('live', mode, -amplitude, amplitude, period, repeat=True)
                    preparation = None
            if changed:
                now = env.physical.time
                entry = env.motion.reference(now)[0]
                preparation = Task('prepare', 'reach', entry, -amplitude, 2.4, onset_s=now)
                program = Task('live', mode, -amplitude, amplitude, period, onset_s=now+2.4, repeat=True)
            env.motion = (Task('manual', 'hold', target, target) if mode == 'hold' else
                          preparation if preparation is not None and env.physical.time < program.onset_s else program)
            if not paused:
                if held is None or ticks % trained_repeat == 0:
                    held, _ = model.predict(env.observation(), deterministic=True)
                _, _, failed, done, info = env.step(held)
                ticks += 1; count += 1
                squared_error += (env.physical.position-info['q_ref'])**2
                if failed or done:
                    break
            if viewer is not None:
                import mujoco
                q, v = env.motion.reference(env.physical.time)
                text = (f'COMPACT CALM + PPO | {mode}\nTarget {q*1000:+.1f}mm | Speed {v*1000:+.1f}mm/s\n'
                        f'Upper {trained_repeat*20}ms | Muscles20ms | 1kg\n'
                        '1 hold 2 sine 3 cycle 4 fast-up 5 slow-up\n'
                        'Up/Down target1mm | A/Z amplitude | Q/E period\nSpace pause | R explicit restart')
                viewer.sync(env.physical, target_m=q, overlays=[(mujoco.mjtFont.mjFONT_NORMAL,
                    mujoco.mjtGridPos.mjGRID_TOP, text, '')])
                deadline += .02
                time.sleep(max(0., deadline-time.monotonic()))
                if paused:
                    deadline = time.monotonic()
    finally:
        if viewer is not None:
            viewer.close()
        model.get_env().close()
    print(json.dumps(dict(checkpoint_sha256=meta['checkpoint_sha256'], mode=mode,
        seconds=env.physical.time, native_commands=count, physical_failure=bool(failed),
        explicit_restarts=restarts, position_rmse_m=float(np.sqrt(squared_error/count)) if count else None,
        upper_period_s=trained_repeat*.02, muscle_period_s=.02, exploration=False)))


if __name__ == '__main__':
    main()
