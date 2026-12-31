"""Resume only the native-copy audit after correcting independent NumPy arithmetic."""
import json
from pathlib import Path
import time

import torch

import audit_kinematic_skills_reward as a


def main():
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    partial = json.loads((a.OUT/'partial.json').read_text())
    protocol = json.loads((a.OUT/'protocol.json').read_text())
    assert all(a.s.sha256(Path(p)) == digest for p, digest in protocol['checkpoints'].items())
    assert a.s.sha256(a.OUT/'runner_first_attempt.py') == protocol['sources']['scripts/audit_kinematic_skills_reward.py']
    correction = dict(reason='Independent timeout reconstruction used NumPy2 weak scalar promotion: one float32 ULP. Compute raw+gamma*V in double before storing float32, as native torch arithmetic does.',
        production_changed=False, physical_forks_reused=True, first_attempt_no_optimizer_updates=True,
        corrected_runner_sha256=a.s.sha256(a.__file__), recovery_sha256=a.s.sha256(__file__))
    a.write(a.OUT/'diagnostic_correction.json', correction)
    lower, identity = a.s.load_lower()
    model, env, _ = a.s.load(a.SOURCE/'best.zip', lower, identity)
    saved = json.loads((a.SOURCE/'best_evaluation.json').read_text())
    bank = a.forks(model, env, saved)
    env.close()
    result = a.native_update(lower, identity, bank)
    assert all(a.s.sha256(Path(p)) == digest for p, digest in protocol['checkpoints'].items())
    assert a.s.parameter_hash(lower.policy) == identity['policy_sha256']
    a.write(a.OUT/'results.json', dict(**partial, **result, frozen_files_unchanged=True,
        frozen_lower_unchanged=True, exact_native_mean_replays=36,
        elapsed_s=time.monotonic()-start, elapsed_scope='successful native phase only; frozen probes from first attempt'))
    print(json.dumps(result['update']), flush=True)


if __name__ == '__main__':
    main()
