"""Read an explicitly rejected/stopped native stream without restarting FEM."""

import json
import os
from pathlib import Path
import sys
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parent))
OUTPUT=Path(os.environ['MYO_RIG_OUTPUT'])
SOURCE=Path(os.environ['MYO_RIG_RECOVER_NATIVE'])

try:
    import emil_process_native as native
    record=json.loads((SOURCE/'native-solve.json').read_text(encoding='utf-8'))
    stop=json.loads((SOURCE/'quality-stop.json').read_text(encoding='utf-8-sig'))
    native.OUTPUT=SOURCE
    native.CACHE_ROOT=native.ROOT+'/NativeChecks/'+SOURCE.name.replace('-','_')
    native.REPORT=record
    native.INFO=record.get('scene') or native.INFO
    native.REPORT.update(finished=True,ok=False,stopped_before_complete_plan=True,diagnostic_stop=stop,
        error=stop.get('reason','Recording stopped before the complete activation plan'))
    native.export()
    (OUTPUT/'native-recovery.json').write_text(json.dumps({'ok':True,'native_geometry_accepted':False,
        'fem_rerun':False,'source':str(SOURCE),'raw_audit':native.REPORT['raw_audit']},indent=2),encoding='utf-8')
except Exception:
    (OUTPUT/'process-error.json').write_text(json.dumps({'error':traceback.format_exc()}),encoding='utf-8')
    raise
