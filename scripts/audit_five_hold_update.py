"""One native PPO+D round on a copy; read-only parent and physical before/after."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from myo import vertical_five_skills_reference_start as c
from scripts.audit_five_hold_reward import CHECKPOINT


PROTOCOL = c.ROOT/'docs/five-hold-update-protocol.md'


@torch.no_grad()
def panel(model, dataset, lower, identity, data):
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    results = []
    try:
        for split in ('train', 'dev', 'test'):
            env = c.control.SkillEnv(dataset, lower, identity, data, split)
            env.burnin_predictor = lambda obs: model.predict(obs, deterministic=True)[0]
            for context in range(len(c.CONTEXTS[split])):
                obs, _ = env.reset(seed=0, options=dict(skill=0, context=context))
                trace = []
                while not env.done:
                    obs, reward, failed, _, info = env.step(model.predict(obs, deterministic=True)[0])
                    trace.append(c.row(env, info['target'], reward, failed))
                    if env.steps == 15:
                        observation = obs.copy()
                results.append(dict(split=split, context=context, q0_mm=env.start_q*1000,
                    observation=observation.tolist(), samples=trace, burnin=env.burnin_trace,
                    metrics=c.metrics(trace, env.start_q, 0)))
            env.close()
    finally:
        random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return results


class Capture(BaseCallback):
    def _on_rollout_start(self):
        self.rows = []

    def _on_step(self):
        i = self.locals['infos'][0]
        self.rows.append([i['q_m'], i['v_m_s'], *i['target'], i['style_reward'],
                          i['skill'], i['context'], i['episode_step'], i['reference_start']])
        return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=c.ROOT/'runs/five_hold_audit/UPDATE01')
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out/'protocol.json').exists():
        raise FileExistsError('Keep previous attempt')
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    lower, identity = c.load_lower()
    parent_sha = c.sha256(CHECKPOINT)
    model, env, meta = c.load(CHECKPOINT, lower, identity, resume=True)
    assert model.num_timesteps == 188416 and model.concentration == 81 and model.learning_rate == 7.5e-6
    data = c.read_data()
    original = dict(policy=c.parameter_hash(model.policy), D=c.parameter_hash(model.discriminator),
                    lower=c.parameter_hash(lower.policy))
    c.write(out/'protocol.json', dict(study='FIVE-HOLD-UPDATE-01', version='1.0',
        parent_sha=parent_sha, parent_contract=meta['contract'], protocol_sha=c.sha256(PROTOCOL),
        source_sha=c.sha256(Path(__file__)), initial_hashes=original))
    (out/'source.py').write_bytes(Path(__file__).read_bytes())
    (out/'protocol.md').write_bytes(PROTOCOL.read_bytes())
    before = panel(model, env.dataset, lower, identity, data)
    final = json.loads((CHECKPOINT.parent/'final.json').read_text())
    for r in before:
        saved = next(x for x in final['last'][r['split']]['cases'] if x['skill']==0 and x['context']==r['context'])
        # D is deliberately not queried in these physical observer panels.
        actual, expected = np.array(r['samples']), np.array(saved['samples'])
        np.testing.assert_array_equal(np.delete(actual, 9, axis=1), np.delete(expected, 9, axis=1))
        np.testing.assert_array_equal(r['burnin'], saved['burnin'])
    c.write(out/'before.json', before)
    native_fit = model.fit_discriminator

    def after_ppo_observer():
        arrays = {key: getattr(model.rollout_buffer, key).copy() for key in (
            'observations', 'actions', 'rewards', 'values', 'advantages', 'returns', 'log_probs', 'episode_starts')}
        np.savez_compressed(out/'rollout.npz', rows=np.array(callback.rows), **arrays)
        after = panel(model, env.dataset, lower, identity, data)
        c.write(out/'after_PPO.json', after)
        with torch.no_grad():
            fixed = []
            for r in before:
                obs = np.array(r['observation'], dtype=np.float32)
                action, _ = model.predict(obs, deterministic=True)
                target = c.physical_target(float(obs[0])*.05, action)
                fixed.append(dict(split=r['split'], context=r['context'], target=target.tolist()))
        c.write(out/'fixed_state_after.json', fixed)
        h = c.parameter_hash(model.policy)
        result = native_fit()
        assert c.parameter_hash(model.policy) == h
        return result

    model.fit_discriminator = after_ppo_observer
    fixed_before = []
    for r in before:
        obs = np.array(r['observation'], dtype=np.float32)
        action, _ = model.predict(obs, deterministic=True)
        fixed_before.append(dict(split=r['split'], context=r['context'],
            target=c.physical_target(float(obs[0])*.05, action).tolist()))
    c.write(out/'fixed_state_before.json', fixed_before)
    callback = Capture()
    initial_count = model.num_timesteps
    accepted = model.accepted_steps
    d_count = model.disc_updates
    model.learn(1024, reset_num_timesteps=False, callback=callback)
    assert model.num_timesteps-initial_count == 1024
    assert c.parameter_hash(lower.policy) == original['lower']
    assert c.sha256(CHECKPOINT) == parent_sha
    env.close()
    summary = dict(status='complete', new_transitions=1024,
        accepted_PPO_updates=model.accepted_steps-accepted, D_updates=model.disc_updates-d_count,
        policy_changed=c.parameter_hash(model.policy)!=original['policy'],
        lower_unchanged=True, parent_unchanged=True, audit=model.last_audit)
    c.write(out/'summary.json', summary)
    c.write(out/'integrity.json', {str(q.relative_to(out)): c.sha256(q) for q in out.iterdir()
                                 if q.is_file() and q.name!='integrity.json'})
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
