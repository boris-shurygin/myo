"""Run compiled native fixtures in the private host project under the guard."""

import os
from pathlib import Path
import sys

import profile_unreal as profile

ROOT=Path(__file__).resolve().parents[1]


def build(settings,folder):
    folder=folder.resolve()
    os.environ.update(MYO_NATIVE_CHECK_OUTPUT=str(folder),
        **{'UE-LocalDataCachePath':str(ROOT/'.cache/unreal/DerivedDataCache')})
    engine=Path(settings.engine_root)
    script=os.environ.get('MYO_NATIVE_CHECK_SCRIPT','emil_process_native_checks.py')
    if script not in ('emil_process_native_checks.py','emil_process_contact_probe.py'):
        raise ValueError('Choose an owned native fixture script')
    project=ROOT/'.cache/unreal/native-plugin-work/HostProject/HostProject.uproject'
    return [str(engine/'Engine/Binaries/Win64/UnrealEditor.exe'),str(project),
        '-unattended','-NullRHI','-NoSplash','-NoSound','-NoLiveCoding','-NoP4','-NoAnalytics','-NoZen',
        '-ddc=InstalledNoZenLocalFallback',f'-abslog={folder/"engine.log"}',
        f'-UserDir={ROOT/".cache/unreal/native-check-user"}',f'-corelimit={settings.cores}',
        '-EnablePlugins=PythonScriptPlugin,EditorScriptingUtilities,MyoFleshNative',
        '-ini:Engine:[/Script/PythonScriptPlugin.PythonScriptPluginSettings]:bRunPipInstallOnStartup=False',
        '-run=pythonscript',f'-script={ROOT/"integrations/unreal/scripts"/script}']


if __name__=='__main__':
    profile.build_command=build
    raise SystemExit(profile.main())
