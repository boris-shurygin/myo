"""Build the private native check plugin under the existing resource guard."""

import os
import json
from pathlib import Path
import shutil
from contextlib import contextmanager
import msvcrt
import subprocess
import sys

import profile_unreal as profile

ROOT=Path(__file__).resolve().parents[1]


@contextmanager
def exclusive_build():
    """Keep source copying and compilation in one exclusive workspace session."""
    path=ROOT/'.cache/unreal/native-plugin-work/build.lock'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as stream:
        stream.seek(0,2)
        if not stream.tell():stream.write(b'0');stream.flush()
        stream.seek(0)
        try:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as error:
            raise RuntimeError('Another native build owns the private source/compiler workspace') from error
        try:yield
        finally:
            stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)


def build(settings,folder):
    # A UE job plus UBT/PCH exceeded system commit reserve even while RAM was
    # plentiful. Serialize builds with all editors; never close another app.
    editors=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',
        'if (@(Get-Process -Name UnrealEditor -ErrorAction SilentlyContinue).Count) { exit 9 }'],
        capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
    if editors.returncode:
        raise RuntimeError('Finish the Unreal session before compiling: UE and UBT share the system commit reserve')
    folder=folder.resolve()
    os.environ.update(DOTNET_CLI_HOME=str(ROOT/'.cache/unreal/dotnet-home'),
        DOTNET_CLI_TELEMETRY_OPTOUT='1',DOTNET_GENERATE_ASPNET_CERTIFICATE='false',
        DOTNET_ADD_GLOBAL_TOOLS_TO_PATH='false')
    portable=ROOT/'.cache/unreal/portable-toolchain'
    if (portable/'toolchain-ready.json').exists():
        receipt=json.loads((portable/'toolchain-ready.json').read_text(encoding='utf-8-sig'))
        import hashlib
        for record in receipt['tools']:
            if hashlib.sha256(Path(record['path']).read_bytes()).hexdigest().lower()!=record['sha256'].lower():
                raise RuntimeError('A verified portable compiler tool changed')
        os.environ['UE_SDKS_ROOT']=str(portable/'AutoSDK')
    engine=Path(settings.engine_root)
    ubt=engine/'Engine/Binaries/DotNET/UnrealBuildTool/UnrealBuildTool.dll'
    runtime=json.loads(ubt.with_suffix('.runtimeconfig.json').read_bytes())
    runtime['runtimeOptions']['configProperties'].update({
        'System.GC.Server':False,'System.GC.HeapCount':1,'System.GC.HeapHardLimit':2*1024**3})
    runtime_path=folder/'ubt.runtimeconfig.json'
    runtime_path.write_text(json.dumps(runtime),encoding='utf-8')
    host=ROOT/'.cache/unreal/native-plugin-work/HostProject'
    plugin=host/'Plugins/MyoFleshNative'
    shutil.copytree(ROOT/'integrations/unreal/native/MyoFleshNative',plugin,dirs_exist_ok=True)
    project=host/'HostProject.uproject'
    project.write_text(json.dumps({'FileVersion':3,'Plugins':[{'Name':'MyoFleshNative','Enabled':True}]}))
    # UBT5.8 creates a global Trace.uba before processing its log arguments.
    # The code, generated headers and compiler outputs use the private host.
    return [str(engine/'Engine/Binaries/ThirdParty/DotNet/10.0/win-x64/dotnet.exe'),
        'exec','--runtimeconfig',str(runtime_path),str(ubt),
        'UnrealEditor','Win64','Development','-Project='+str(project),
        '-plugin='+str(plugin/'MyoFleshNative.uplugin'),'-noubtmakefiles','-nohotreload',
        '-NoUBA','-UBARootDir='+str(ROOT/'.cache/unreal/uba-native'),
        '-MaxParallelActions=1','-Log='+str(folder/'ubt.log')]


if __name__=='__main__':
    with exclusive_build():
        profile.build_command=build
        raise SystemExit(profile.main())
