"""Start the isolated stock-sample arm preparation or uncooked game viewer."""

import json
import os
from pathlib import Path
import sys
import time
import traceback
import unreal

sys.path.insert(0,str(Path(__file__).resolve().parent))
OUTPUT = Path(os.environ['MYO_FULL_SAMPLE_OUTPUT'])
PREPARE = os.environ.get('MYO_FULL_SAMPLE_PREPARE')=='1'
STARTED = time.monotonic()
STAGE = 0
STEPS = ({'action':'new_map'},{'action':'bench','angle':75.},{'action':'crop'},
         {'action':'frame_arm','distance':190.,'side':-1.},{'action':'save'})


def tick(delta):
    global STAGE
    try:
        if time.monotonic()-STARTED<2.:
            return True
        if PREPARE:
            from emil_full_sample_preview import dispatch
            result = dispatch(STEPS[STAGE])
            STAGE += 1
            (OUTPUT/'prepare-progress.json').write_text(json.dumps({'stage':STAGE,'total':len(STEPS),
                'ok':True,'result':result},indent=2),encoding='utf-8')
            if STAGE<len(STEPS): return True
            unreal.SystemLibrary.quit_editor()
        else:
            world = unreal.find_object(None,'/Game/MyoFullSample/ArmBench/L_RightArm.L_RightArm')
            if world is None:
                if time.monotonic()-STARTED>60.: raise RuntimeError('No game world within 60 seconds')
                return True
            if os.environ.get('MYO_FULL_SAMPLE_POSE_PROBE')=='1':
                import emil_full_sample_probe
                emil_full_sample_probe.ACTIVE = emil_full_sample_probe.Probe(OUTPUT)
            else:
                from emil_full_sample_live import start
                start(OUTPUT,testing=os.environ.get('MYO_FULL_SAMPLE_TESTING')=='1')
        return False
    except Exception:
        error = traceback.format_exc()
        (OUTPUT/'bootstrap-error.json').write_text(json.dumps({'ok':False,'error':error},indent=2),encoding='utf-8')
        unreal.log_error(error)
        if PREPARE:
            unreal.SystemLibrary.quit_editor()
        else:
            from emil_full_sample_preview import world as current_world
            unreal.SystemLibrary.execute_console_command(current_world(),'quit')
        return False


HANDLE = unreal.register_ticker_callback(tick,0.)
