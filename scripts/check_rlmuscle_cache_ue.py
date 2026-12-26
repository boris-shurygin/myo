"""Run the native UE cache/ML sampler fixture in its own project and job guard."""
import argparse
import json
import os
from pathlib import Path

from view_rlmuscle import ROOT, ENGINE, guarded, environment


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--export-carrier',nargs='?',const='auto',help='Import/export the carrier with rendering, before NullRHI import')
    p.add_argument('--carrier-fbx',type=Path,help='Verified owned FBX exported in a prior graphics stage')
    p.add_argument('--resume-check',type=Path,help='Reuse a completed native ground-truth checkpoint without reimport')
    p.add_argument('--graphics',action='store_true')
    p.add_argument('--train-smoke',action='store_true',help='Train a tiny diagnostic network; never a production teacher')
    a=p.parse_args();a.input=a.input.resolve();a.output=a.output.resolve()
    if not (a.input/'export.json').exists():raise RuntimeError('Export a native solver clip first')
    if a.output.exists():raise RuntimeError('Preserve previous diagnostics; choose a fresh output')
    a.output.mkdir(parents=True)
    project=ROOT/'data/rlmuscle-experiment/ue-cache/RLMuscleCache.uproject'
    if not project.exists():
        project.parent.mkdir(parents=True,exist_ok=True)
        names=['PythonScriptPlugin','EditorScriptingUtilities','USDImporter','GeometryScripting',
               'SkeletalMeshModelingTools','MLDeformerFramework','NeuralMorphModel']
        project.write_text(json.dumps(dict(FileVersion=3,EngineAssociation='5.8',
            Plugins=[dict(Name=n,Enabled=True) for n in names]),indent=2))
    environment(a.output,True)
    os.environ['UE_PYTHONPATH']=str(ROOT/'.cache/unreal/User/Intermediate/PipInstall/Lib/site-packages')
    os.environ.update(MYO_RLM_CACHE_INPUT=str(a.input),MYO_RLM_CACHE_OUTPUT=str(a.output))
    os.environ['MYO_RLM_EXPORT_CARRIER']=a.export_carrier or ''
    os.environ['MYO_RLM_CARRIER_FBX']=str(a.carrier_fbx.resolve()) if a.carrier_fbx else ''
    os.environ['MYO_RLM_CACHE_RESUME']=str(a.resume_check.resolve()) if a.resume_check else ''
    os.environ['MYO_RLM_TRAIN_SMOKE']=str(int(a.train_smoke))
    script=ROOT/'integrations/unreal/scripts/rlmuscle_cache_ue.py'
    os.environ['MYO_RLM_CACHE_SCRIPT']=str(script)
    cmd=[str(ENGINE),str(project),'-nullrhi','-unattended','-Multiprocess','-NoSplash','-NoLiveCoding',
         '-NoP4','-NoSound','-NoAnalytics','-NoZen','-ddc=InstalledNoZenLocalFallback','-corelimit=6',
         '-UserDir='+str(ROOT/'.cache/unreal/rlmuscle-cache-user'),
         '-abslog='+str(a.output/'engine.log'),'-stdout','-FullStdOutLogOutput',
         '-ini:Engine:[/Script/PythonScriptPlugin.PythonScriptPluginSettings]:bRunPipInstallOnStartup=False',
         "-ExecCmds=py import runpy; runpy.run_path(__import__('os').environ['MYO_RLM_CACHE_SCRIPT'])"]
    if a.export_carrier or a.graphics:
        cmd.remove('-nullrhi');cmd+=['-d3d11','-windowed','-ResX=640','-ResY=480']
    guarded(cmd,a.output,600)
    result=a.output/'result.json'
    if not result.exists() or not json.loads(result.read_text()).get('ok'):
        raise RuntimeError('UE exited without a successful native fixture; inspect error.json/engine.log')


if __name__=='__main__':main()
