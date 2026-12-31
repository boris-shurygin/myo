"""Read-only native coverage and switching audit of the staged nine-code frozen CALM lower."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from myo.train_vertical_ppo import write_json
from myo.vertical_calm import CLIP_TIMES, SCALES, features
from myo.vertical_calm_tempo import tempo_bank
from train_calm_staged import load as load_staged
from myo.vertical_motion_ppo import parameter_hash


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, default=Path('runs/calm_staged_normalized_extended/seed0/controller/best.zip'))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    model, env, _ = load_staged(args.controller)
    meta = json.loads(Path(str(args.controller)+'.metadata.json').read_text())
    model.policy.eval()
    before = parameter_hash(model.policy), parameter_hash(model.discriminator)
    bank = tempo_bank(0, 'train')['tasks']
    refs = np.stack([features(t, CLIP_TIMES) for t in bank])
    codes = model.policy.mlp_extractor.encoder(torch.tensor(refs)).numpy()
    cases, traces = [], {}
    started = time.monotonic()

    def reset(start):
        env.reset(seed=110000)
        env.physical.reset(start)
        env.previous = env.physical.excitation.copy()
        env.history[:] = np.array([env.physical.position, env.physical.velocity])/SCALES
        env.next_switch = 100000

    def advance(index, count, rows):
        env.condition = refs[index].copy()
        for _ in range(count):
            obs = env.observation()
            action, _ = model.predict(obs, deterministic=True)
            _, reward, failed, done, _ = env.step(action)
            rows.append([env.physical.time, env.physical.position, env.physical.velocity,
                         index, reward, *action, *env.physical.activation])
            if failed or done:
                return bool(failed)
        return False

    for start in (-.012, -.006, 0., .006, .012):
        for i in range(len(bank)):
            reset(start)
            rows = []
            failed = advance(i, 100, rows)
            a = np.asarray(rows)
            case = dict(kind='fixed', start_m=start, first=i, failed=failed,
                        samples={str(n): dict(q_m=float(a[n-1, 1]), v_m_s=float(a[n-1, 2]))
                                 for n in (5, 10, 20, 50, 100) if len(a) >= n})
            cases.append(case); traces[str(len(cases)-1)] = a
        print(f'fixed start={start:g} cases={len(cases)} elapsed={time.monotonic()-started:.1f}s', flush=True)
    # Each second command starts from a real driven state, including delayed
    # commands, activation and series elasticity. Never overwrite q/v to brake.
    for start in (-.008, 0., .008):
        for first in range(len(bank)):
            for second in range(len(bank)):
                reset(start)
                rows = []
                failed = advance(first, 20, rows)
                switch = dict(q_m=env.physical.position, v_m_s=env.physical.velocity)
                if not failed:
                    failed = advance(second, 30, rows)
                a = np.asarray(rows)
                case = dict(kind='switch', start_m=start, first=first, second=second,
                            failed=failed, switch=switch,
                            after={str(n): dict(q_m=float(a[20+n-1, 1]), v_m_s=float(a[20+n-1, 2]))
                                   for n in (5, 10, 30) if len(a) >= 20+n})
                cases.append(case); traces[str(len(cases)-1)] = a
        print(f'switch start={start:g} cases={len(cases)} elapsed={time.monotonic()-started:.1f}s', flush=True)
    assert before == (parameter_hash(model.policy), parameter_hash(model.discriminator))
    result = dict(controller_sha256=meta['checkpoint_sha256'], policy_sha256=before[0],
                  discriminator_sha256=before[1], codes=codes.tolist(), references=[asdict(t) for t in bank],
                  cases=cases, episodes=len(cases), transitions=sum(len(t) for t in traces.values()),
                  failures=sum(c['failed'] for c in cases), weights_unchanged=True,
                  elapsed_s=time.monotonic()-started,
                  protocol='mean lower; five equilibrium starts; real 400ms drive +600ms switch; no learning or forced velocity',
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write_json(args.output/'summary.json', result)
    np.savez_compressed(args.output/'traces.npz', **traces)
    env.close()


if __name__ == '__main__':
    main()
