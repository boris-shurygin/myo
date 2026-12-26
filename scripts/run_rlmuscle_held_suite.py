"""Four SERIAL guarded 120deg arm equilibrations; never drive a live viewer."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from rlmuscle_stream import atomic_json

ROOT=Path(__file__).resolve().parents[1]


def reuse_snapshot(previous, folder, case, seed, step):
    """Select an actual historical checkpoint; never pretend to rerun its guard."""
    import hashlib
    import shutil
    import numpy as np
    from rlmuscle_worker import tet_jacobians
    settings=json.loads((previous/'settings.json').read_text())
    seed_meta=json.loads((seed/'result.json').read_text())
    snapshot=previous/f'checkpoint-step{step:05d}.npz'
    if settings['variant']!=case or settings['common_seed_sha256']!=seed_meta['seed_sha256']:
        raise RuntimeError('Historical snapshot profile/seed mismatch')
    if hashlib.sha256((seed/'seed.npz').read_bytes()).hexdigest()!=seed_meta['seed_sha256']:
        raise RuntimeError('Changed common seed')
    if settings['start_step']!=0 or settings['limit']<step:
        raise RuntimeError('Expected an uninterrupted historical snapshot')
    with np.load(snapshot) as data, np.load(seed/'seed.npz') as initial:
        for key in ('rest','tets','hard_ids','bones'):
            np.testing.assert_array_equal(data[key],initial[key])
        if not np.isfinite(data['positions']).all():raise RuntimeError('Nonfinite checkpoint')
        np.testing.assert_allclose(data['positions'][data['hard_ids']],
                                   initial['positions'][data['hard_ids']],rtol=0,atol=1e-7)
        quality=tet_jacobians(data['rest'],data['positions'],data['tets'])
    def find_row(path):
        for line in path.read_text(encoding='utf-8').splitlines():
            try:row=json.loads(line)
            except json.JSONDecodeError:continue
            if row.get('step')==step:return row
        raise RuntimeError(f'Missing step {step} in {path}')
    row=find_row(previous/'trajectory.jsonl');check=find_row(previous/'worker.log')
    if row['activation']!=settings['activation'] or row['angle_deg']!=120.:
        raise RuntimeError('Historical trajectory profile mismatch')
    provenance=dict(kind='reused_historical_checkpoint',source=str(snapshot.resolve()),
        state_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(),selected_step=step,
        original_limit=settings['limit'],new_limit=step,no_solver_launched_for_reuse=True)
    folder.mkdir()
    shutil.copyfile(snapshot,folder/'final-state.npz')
    for name in ('effective-config.json','solver-settings.json'):
        shutil.copyfile(previous/name,folder/name)
    atomic_json(folder/'original-settings.json',settings)
    atomic_json(folder/'settings.json',dict(settings,limit=step,snapshot_provenance=provenance))
    atomic_json(folder/'snapshot-provenance.json',provenance)
    final={k:v for k,v in row.items() if k.startswith('biceps_')}
    final.update(quality)
    result=dict(ok=True,stop_reason='step_limit',steps=step,start_step=0,
        elapsed_total_s=check['elapsed_s'],geometry_stabilized=check['criteria']['converged'],
        force_equilibrium_verified=False,angle_deg=120.,activation=settings['activation'],
        multigrid=settings['multigrid'],last_check=check['criteria'],final=final,
        common_seed_sha256=settings['common_seed_sha256'],geometry_accepted=False,
        snapshot_provenance=provenance)
    atomic_json(folder/'result.json',result)
    return dict(result=result,reused_snapshot=True,guard=None,exit_code=None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--limit',type=int,default=4000)
    parser.add_argument('--resume-suite',type=Path,help='Preserve prior reports; resume interrupted cases from verified checkpoints')
    parser.add_argument('--reuse-suite',type=Path,action='append',default=[],
                        help='Reuse saved checkpoints at the new cap; may be supplied more than once')
    args=parser.parse_args();output=args.output.resolve();seed=args.seed.resolve()
    if output.exists():raise RuntimeError('Choose a new suite directory')
    if not output.is_relative_to(ROOT/'.cache/rlmuscle') or not (seed/'seed.npz').exists():
        raise RuntimeError('Expected an owned output and verified common seed')
    if not 700<=args.limit<=40000:raise ValueError('Convergence cap must be700..40000')
    output.mkdir(parents=True)
    os.environ['PYTHONUTF8']='1'
    cases=['held120-mg0-a0','held120-mg1-a0','held120-mg0-a1','held120-mg1-a1']
    inputs={case:seed for case in cases}
    if args.resume_suite:
        prior=args.resume_suite.resolve()
        old=json.loads((prior/'suite.json').read_text())
        if Path(old['seed']).resolve()!=seed or old['limit']!=args.limit:
            raise RuntimeError('Resume suite changes seed or total cap')
        for case in cases:
            previous=prior/case
            if (previous/'checkpoint.json').exists():inputs[case]=previous
        # Obtain the not-yet-run controls before spending hours on another
        # continuation of the already persistently moving baseline.
        cases.sort(key=lambda c:inputs[c]!=seed)
    reused={}
    for prior in args.reuse_suite:
        for case in cases:
            previous=prior.resolve()/case
            if case not in reused and (previous/f'checkpoint-step{args.limit:05d}.npz').exists():
                reused[case]=reuse_snapshot(previous,output/case,case,seed,args.limit)
    report=dict(status='running',seed=str(seed),limit=args.limit,cases=reused,started_unix=time.time(),
                controller_pid=os.getpid(),accepted_teacher=False,
                resume_from=str(args.resume_suite.resolve()) if args.resume_suite else None,
                case_inputs={c:str(inputs[c]) for c in cases},case_order=cases,
                sleep_prevention='process-scoped SYSTEM_REQUIRED; display may sleep; power plan unchanged')
    atomic_json(output/'suite.json',report)
    for case in cases:
        if case in reused:continue
        folder=output/case
        cmd=[sys.executable,str(ROOT/'scripts/run_rlmuscle_experiment.py'),'--case','study','--variant',case,
             '--frames',str(args.limit),'--input',str(inputs[case]),'--output',str(folder),'--timeout-seconds','28800']
        with (output/(case+'-guard.log')).open('wb') as log:
            process=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                                     creationflags=subprocess.CREATE_NO_WINDOW)
            report.update(current=case,guard_pid=process.pid)
            atomic_json(output/'suite.json',report)
            print(json.dumps(dict(starting=case,guard_pid=process.pid)),flush=True)
            while process.poll() is None:
                if (output/'STOP').exists() and folder.exists():(folder/'STOP').touch()
                time.sleep(1)
        result=json.loads((folder/'result.json').read_text()) if (folder/'result.json').exists() else None
        guard=json.loads((folder/'summary.json').read_text()) if (folder/'summary.json').exists() else None
        report['cases'][case]=dict(result=result,guard=guard,exit_code=process.returncode)
        atomic_json(output/'suite.json',report)
        if process.returncode or not result or not result['ok']:
            report.update(status='stopped',reason='guard_or_case_stopped',finished_unix=time.time())
            atomic_json(output/'suite.json',report);return
        if (output/'STOP').exists():
            report.update(status='stopped',reason='requested_stop',finished_unix=time.time())
            atomic_json(output/'suite.json',report);return
    report.update(status='complete',current=None,finished_unix=time.time(),
        all_geometry_stabilized=all(c['result']['geometry_stabilized'] for c in report['cases'].values()))
    atomic_json(output/'suite.json',report)
    review_cmd=[sys.executable,str(ROOT/'scripts/run_rlmuscle_experiment.py'),'--case','study','--variant','held120-review',
                '--input',str(output),'--output',str(output/'review'),'--timeout-seconds','600']
    with (output/'review-guard.log').open('wb') as log:
        code=subprocess.call(review_cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                             creationflags=subprocess.CREATE_NO_WINDOW)
    report.update(review_status='passed' if code==0 else 'failed')
    atomic_json(output/'suite.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    from unreal_profile_win32 import keep_awake
    keep_awake(True,display=False)
    try:main()
    finally:keep_awake(False,display=False)
