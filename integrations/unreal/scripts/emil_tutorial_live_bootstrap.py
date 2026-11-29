"""Report early live-game import failures and exit only this owned viewer."""

import json
import os
from pathlib import Path
import runpy
import traceback

import unreal

try:
    runpy.run_path(str(Path(__file__).with_name("emil_tutorial_live_game.py")),run_name="__main__")
except Exception:
    error = traceback.format_exc()
    try:
        config = json.loads(Path(os.environ["MYO_TUTORIAL_INTERACTIVE_CONFIG"]).read_text(encoding="utf-8"))
        output = Path(config["output"]).resolve()
        project = Path(__file__).resolve().parents[3]
        if output.is_relative_to(project/".cache/unreal"):
            (output/"emil.json").write_text(json.dumps({"ok":False,"finished":True,
                "viewer_ready":False,"error":error,"failure_stage":"bootstrap"},indent=2),encoding="utf-8")
    finally:
        unreal.log_error(error)
        unreal.SystemLibrary.execute_console_command(None,"quit")
