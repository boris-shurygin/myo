"""Copy only the built private plugin into the separate process sample project."""

import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]


def main():
    source=ROOT/'.cache/unreal/native-plugin-work/HostProject/Plugins/MyoFleshNative'
    target=ROOT/'data/epic/MLDeformerSample/Plugins/MyoFleshNative'
    binary='Binaries/Win64/UnrealEditor-MyoFleshNative.dll'
    engine=Path('C:/Program Files/Epic Games/UE_5.8/Engine')
    compiled=json.loads((source/'Binaries/Win64/UnrealEditor.modules').read_bytes())
    installed=json.loads((engine/'Binaries/Win64/UnrealEditor.modules').read_bytes())
    if compiled['BuildId']!=installed['BuildId']:
        raise RuntimeError('Private plugin build ID differs from the installed engine')
    if not (source/binary).is_file():raise RuntimeError('Build the private plugin first')
    if not target.resolve().is_relative_to(ROOT/'data'):raise RuntimeError('Wrong plugin destination')
    # A loaded DLL cannot be overwritten on Windows. Do not stop any viewer or
    # try to remove/rename a locked plugin; let the copy report that condition.
    target.mkdir(parents=True,exist_ok=True)
    shutil.copy2(source/'MyoFleshNative.uplugin',target/'MyoFleshNative.uplugin')
    for folder in ('Source','Binaries'):
        shutil.copytree(source/folder,target/folder,dirs_exist_ok=True)
    digest=hashlib.sha256((target/binary).read_bytes()).hexdigest()
    record=dict(plugin=str(target),binary=str(target/binary),sha256=digest,build_id=compiled['BuildId'],
        enabled_by_default=False,engine_binaries_changed=False,
        scope='Private optional process plugin; enable explicitly for native diagnostic runs')
    manifest=target.parents[1]/'myo-rig-process/native-plugin.json'
    manifest.write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps(record,indent=2))


if __name__=='__main__':main()
