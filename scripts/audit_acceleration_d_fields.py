"""Frozen conditional D reward fields; reference errors, not physical rollouts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from diagnose_acceleration_discriminator import histories, inputs, evaluate
from myo import vertical_acceleration_calm as core
from myo.train_vertical_ppo import write_json
from myo.vertical_motion_ppo import parameter_hash


@torch.no_grad()
def audit(directory):
    report = json.loads((directory/'report.json').read_text())
    errors = np.linspace(-.2, .2, 41)
    results = []
    for record in report['results']:
        path = directory/f"{record['name']}.pt"
        payload = torch.load(path, map_location='cpu', weights_only=False)
        d = core.AccelerationDiscriminator(); d.load_state_dict(payload['discriminator'])
        before = parameter_hash(d)
        codes, mode = payload['codes'], payload['mode']
        qa = evaluate(d, codes, mode, 'validation')
        strict = all(c['real_accuracy'] >= .85 and min(c['zero_accuracy'], c['reverse_accuracy']) >= .85
            and min(c['rank_zero'], c['rank_reverse']) >= .9 and c['margin'] >= .02 for c in qa['cases'])
        rows = []
        for i, skill in enumerate(core.skills()):
            phases = np.linspace(.02, skill.duration_s+.02, 65)+.0017
            ids = np.full(len(phases)*2, i)
            real = histories(ids, np.tile(phases, 2), np.repeat([.85, 1.15], len(phases)))
            if skill.family != 'coast':
                real = real[real[:, :3].square().mean(-1).sqrt() >= .2]
            ids = np.full(len(real)*len(errors), i)
            repeated = real.repeat_interleave(len(errors), dim=0)
            shifted = repeated.clone()
            shifted[:, :3] += torch.tensor(np.tile(errors, len(real))/core.ACC_SCALE, dtype=torch.float32)[:, None]
            h, z = inputs(mode, shifted, repeated, ids, codes)
            logits = torch.cat([d(h[j:j+4096], z[j:j+4096]) for j in range(0, len(h), 4096)])
            reward = (2*F.softplus(logits/20.)).reshape(len(real), len(errors)).numpy()
            near = np.stack((reward[:, 15], reward[:, 25]), -1)
            far = np.stack((reward[:, 0], reward[:, 40]), -1)
            best = errors[reward.argmax(-1)]
            rows.append(dict(skill=skill.name,
                reference_beats_005=float((reward[:, 20, None] > near).mean()),
                ordered_0_005_020=float(((reward[:, 20, None] > near) & (near > far)).mean()),
                maximum_abs_bias_median_m_s2=float(np.median(np.abs(best))),
                maximum_within_001_fraction=float((np.abs(best) <= .010001).mean())))
        # One illustrative physical error field, identical phase/rate in every arm.
        skill = core.skills()[4]
        real = histories(np.array([4]), np.array([.65*skill.duration_s]), np.array([1.]))
        repeated = real.repeat(len(errors), 1); shifted = repeated.clone()
        shifted[:, :3] += torch.tensor(errors/core.ACC_SCALE, dtype=torch.float32)[:, None]
        curve = (2*F.softplus(d(*inputs(mode, shifted, repeated, np.full(len(errors), 4), codes))/20.)).numpy()
        assert before == parameter_hash(d)
        results.append(dict(name=record['name'], selected_update=record['selected_update'],
            checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), strict_active_qa_passed=strict,
            qa=qa, cases=rows, curve_reward=curve.tolist(),
            mean_ordered=float(np.mean([r['ordered_0_005_020'] for r in rows])),
            worst_ordered=min(r['ordered_0_005_020'] for r in rows)))
    result = dict(source_report_sha256=hashlib.sha256((directory/'report.json').read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        design='selected frozen weights; same nine references, dev phases/rates; coherent acceleration biases; no physics',
        bias_m_s2=errors.tolist(), results=results)
    write_json(directory/'reward_fields.json', result)
    return result


def run(args):
    torch.set_num_threads(1)
    reports = [audit(p) for p in args.directories]
    for directory, report in zip(args.directories, reports):
        for row in report['results']:
            print(directory.name, row['name'], 'strict active QA', row['strict_active_qa_passed'],
                'mean/worst ordered', round(row['mean_ordered'], 4), round(row['worst_ordered'], 4))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories', nargs='+', type=Path)
    run(parser.parse_args())
