"""Frozen fullbank1 E: supervised reconstruction of reference q/v, no motor updates."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from myo import vertical_kinematic_skills_full_bank as runtime
from myo.kinematic_code_probe import (SCALE, OFFSETS, reference_bank, normalization, decoder,
                                      ridge_fit, ridge_predict, interpolation, metrics)

ROOT = runtime.ROOT
OUT = ROOT/'runs/kinematic_code_decode/KCD01'
PROTOCOL = ROOT/'docs/kinematic-code-decoding-protocol.md'
EXPECTED = dict(best='daa43b46fe243818e7d80246582df12ba0dd41983942368836a2b21bf861327e',
                last='6fab4bfdf086d77d8ab701c06accdff762ab534e648a26117d316586e959f3f7')


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def compact(panel):
    return {k: v for k, v in panel.items() if k != 'cases'}


def fit_head(label, features, bank, standardized):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net = decoder(features['train'].shape[1])
    mean, std = normalization(features['train'], standardized)
    inputs = {s: torch.as_tensor((x-mean)/std) for s, x in features.items()}
    target = torch.as_tensor(bank['train']['target']/SCALE)
    opt = torch.optim.RMSprop(net.parameters(), lr=3e-4, alpha=.99, eps=1e-5)
    history, best, best_score, anchor, stale, confirmations = [], None, float('inf'), float('inf'), 0, 0
    stage, stage_start, stop, began = 'A', 0, None, time.monotonic()
    for step in range(16385):
        if step:
            indices = rng.integers(len(target), size=128)
            loss = (net(inputs['train'][indices])-target[indices]).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(label)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), .5)
            opt.step()
        if step % 256:
            continue
        with torch.no_grad():
            panels = {s: metrics(net(inputs[s]).numpy()*SCALE, bank[s]) for s in ('train', 'validation')}
        score = sum(p['M']*p['total'] for p in panels.values())/sum(p['total'] for p in panels.values())
        if score < best_score:
            best, best_score, best_step = copy.deepcopy(net.state_dict()), score, step
        improved = score <= anchor*.98
        if improved:
            anchor = score
        stale = 0 if improved else stale+1
        passed = all(p['passed'] == p['total'] for p in panels.values())
        confirmations = confirmations+1 if passed else 0
        row = dict(step=step, stage=stage, lr=opt.param_groups[0]['lr'], M=score,
                   stale=stale, confirmations=confirmations, panels={s: compact(p) for s, p in panels.items()})
        history.append(row)
        if confirmations >= 2:
            stop = 'success'
        elif stage == 'A' and ((step >= 4096 and stale >= 4) or step >= 8192):
            stage, stage_start, stale = 'B', step, 0
            for group in opt.param_groups:
                group['lr'] = 3e-5
            row['next_stage'] = 'B'
        elif stage == 'B' and step-stage_start >= 4096 and stale >= 4:
            stop = 'plateau'
        elif step == 16384:
            stop = 'budget'
        if stop:
            break
    net.load_state_dict(best)
    predictions = {}
    with torch.no_grad():
        for split in bank:
            predictions[split] = net(inputs[split]).numpy()*SCALE
    artifact = dict(schema='myo.kinematic_code_readout.v1', model_state=best,
        input_order='z8' if features['train'].shape[1] == 8 else 'reference42',
        mean=mean, std=std, output_order='q_m/v_m_s at 0/20/60ms', scale=SCALE,
        offsets_frames=OFFSETS, protocol_sha256=runtime.sha256(PROTOCOL), label=label,
        origin=IDENTITIES, source_sha256={str(p.relative_to(ROOT)): runtime.sha256(p) for p in SOURCES})
    path = OUT/(label+'.pt')
    torch.save(artifact, path)
    restored = torch.load(path, weights_only=False)
    reload_net = decoder(len(mean))
    reload_net.load_state_dict(restored['model_state'])
    with torch.no_grad():
        for split in bank:
            np.testing.assert_array_equal(reload_net(inputs[split]).numpy()*SCALE, predictions[split])
    write(OUT/(label+'_learning.json'), history)
    print(json.dumps(dict(model=label, steps=step, stop=stop, best_step=best_step, M=best_score)), flush=True)
    return predictions, dict(steps=step, best_step=best_step, stop=stop, M=best_score,
        elapsed_s=time.monotonic()-began, reload_exact=True, history=history)


def main():
    global IDENTITIES, SOURCES
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    if OUT.exists():
        raise FileExistsError('Preserve the registered run')
    OUT.mkdir(parents=True)
    SOURCES = [Path(__file__).resolve(), ROOT/'src/myo/kinematic_code_probe.py', PROTOCOL]
    lower, identity = runtime.load_lower()
    lower_hash = runtime.parameter_hash(lower.policy)
    models, IDENTITIES, frozen = {}, {}, {}
    for name, expected in EXPECTED.items():
        path = ROOT/f'runs/kinematic_skills/fullbank1/{name}.zip'
        assert runtime.sha256(path) == expected
        model, env, meta = runtime.load(path, lower, identity)
        models[name] = (model, env)
        IDENTITIES[name] = dict(checkpoint=str(path), sha256=expected, metadata_sha256=runtime.sha256(str(path)+'.metadata.json'),
                                policy=meta['policy_sha256'], discriminator=meta['discriminator_sha256'], steps=model.num_timesteps)
        frozen[name] = (runtime.parameter_hash(model.policy), runtime.parameter_hash(model.discriminator))
        model.policy.eval().requires_grad_(False)
        model.discriminator.eval().requires_grad_(False)
    bank = reference_bank(models['best'][1].dataset.records)
    data_sha = models['best'][1].dataset.sha
    features, geometry = {}, {}
    for name, (model, env) in models.items():
        features[name] = {}
        for split, data in bank.items():
            x = torch.as_tensor(data['raw'])
            with torch.no_grad():
                z = model.policy.mlp_extractor.encoder(x)
                obs = torch.cat((torch.zeros((len(x), 18)), x), -1)
                torch.testing.assert_close(z, model.policy.mlp_extractor.encode(obs), rtol=0, atol=0)
            features[name][split] = z.numpy()
        geometry[name] = dict(train_channel_std=features[name]['train'].std(0).tolist(),
                              code_norm_max_error=float(np.max(abs(np.linalg.norm(features[name]['train'],axis=1)-1))))
    for split, data in bank.items():
        np.testing.assert_allclose(interpolation(data['raw'])[:, :2], data['target'][:, :2], rtol=0, atol=5e-9)
        np.savez(OUT/f'{split}_arrays.npz', **data, **{name+'_z': x[split] for name, x in features.items()})
    resolved = dict(study='KINEMATIC-CODE-DECODE-01', version='1.0', identities=IDENTITIES,
        sources={str(p.relative_to(ROOT)): runtime.sha256(p) for p in SOURCES}, dataset_sha256=data_sha,
        shapes={s: {k: list(v.shape) for k,v in d.items()} for s,d in bank.items()},
        torch=torch.__version__, head=dict(hidden=[128,128], activation='SiLU', dtype='float64', optimizer='RMSprop',
            alpha=.99, eps=1e-5, initial_lr=3e-4, next_lr=3e-5, cap=16384, batch=128),
        threads=torch.get_num_threads(), offsets_frames=OFFSETS.tolist())
    write(OUT/'protocol.json', resolved)
    (OUT/'protocol.snapshot.md').write_bytes(PROTOCOL.read_bytes())
    all_predictions, fitting = {}, {}
    for origin in ('best', 'last'):
        x = features[origin]
        constant = bank['train']['target'].mean(0)
        all_predictions[origin+'_constant'] = {s: np.tile(constant, (len(d['target']), 1)) for s,d in bank.items()}
        ridge = ridge_fit(x['train'], bank['train']['target'])
        all_predictions[origin+'_linear'] = {s: ridge_predict(ridge, a) for s,a in x.items()}
        for norm in (False, True):
            label = origin+('_norm_mlp' if norm else '_raw_mlp')
            all_predictions[label], fitting[label] = fit_head(label, x, bank, norm)
    x = {s: d['raw'].astype(np.float64) for s,d in bank.items()}
    ridge = ridge_fit(x['train'], bank['train']['target'])
    all_predictions['reference_linear'] = {s: ridge_predict(ridge, a) for s,a in x.items()}
    all_predictions['reference_interpolation'] = {s: interpolation(d['raw']) for s,d in bank.items()}
    all_predictions['reference_mlp'], fitting['reference_mlp'] = fit_head('reference_mlp', x, bank, True)
    # No test metric was used for fitting, early stopping, or model selection.
    panels = {name: {s: metrics(p, bank[s]) for s,p in data.items()} for name,data in all_predictions.items()}
    for name, data in all_predictions.items():
        np.savez(OUT/(name+'_predictions.npz'), **data)
    comparisons = []
    for origin, (model, env) in models.items():
        old = json.loads((ROOT/f'runs/kinematic_skills/fullbank1/{origin}_evaluation.json').read_text())
        for split in ('train', 'validation', 'test'):
            clips = env.dataset.records[split]
            for case in old[split]['cases']:
                index = next(i for i,c in enumerate(clips) if c['name'] == case['name'])
                indices = index*210+case['start_frame']+np.arange(len(case['samples']))
                target = bank[split]['target'][indices, 2:4]
                decoded = all_predictions[origin+'_norm_mlp'][split][indices, 2:4]
                trace = np.asarray(case['samples'])
                np.testing.assert_array_equal(trace[:, 3:5], target)
                comparisons.append(dict(origin=origin, split=split, name=case['name'], start_frame=case['start_frame'],
                    decoder_rmse_mm_mm_s=(1000*np.sqrt(np.mean((decoded-target)**2,axis=0))).tolist(),
                    actual_rmse_mm_mm_s=[case['q_rmse_mm'], case['v_rmse_mm_s']]))
    for name,(model,env) in models.items():
        assert frozen[name] == (runtime.parameter_hash(model.policy), runtime.parameter_hash(model.discriminator))
        assert runtime.sha256(IDENTITIES[name]['checkpoint']) == EXPECTED[name]
        assert runtime.sha256(IDENTITIES[name]['checkpoint']+'.metadata.json') == IDENTITIES[name]['metadata_sha256']
        assert model.num_timesteps == IDENTITIES[name]['steps']
        env.close()
    assert lower_hash == runtime.parameter_hash(lower.policy)
    write(OUT/'results.json', dict(panels=panels, fitting=fitting, geometry=geometry,
        actor_comparison=comparisons, frozen_weights_unchanged=True, controller_counters_unchanged=True,
        exact_reload=True, source_contracts_verified=True))
    fig, axes = plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for name, fit in fitting.items():
        for ax, split in zip(axes, ('train','validation')):
            ax.semilogy([p['step'] for p in fit['history']], [p['panels'][split]['M'] for p in fit['history']], label=name)
            ax.set(xlabel='Supervised updates', ylabel='Normalized MSE', title=split)
            ax.grid(alpha=.25)
    axes[0].legend(fontsize=7)
    fig.savefig(OUT/'learning.png',dpi=160);plt.close(fig)
    # One hold and one moving clip per split, current-frame reconstruction.
    fig, axes = plt.subplots(6,2,figsize=(12,14),constrained_layout=True)
    for block, split in enumerate(('train','validation','test')):
        clips = models['best'][1].dataset.records[split]
        for sub, family in enumerate(('hold','smooth_transfer')):
            i = next(i for i,c in enumerate(clips) if c['family']==family)
            ids = np.arange(i*210,(i+1)*210)
            for j,label in enumerate(('q, mm','v, mm/s')):
                ax=axes[2*block+sub,j];t=np.arange(210)*.02
                ax.plot(t,bank[split]['target'][ids,j]*1000,'k--',label='Reference')
                for name in ('best_norm_mlp','last_norm_mlp'):
                    ax.plot(t,all_predictions[name][split][ids,j]*1000,label=name)
                ax.set(title=clips[i]['name'],xlabel='Time, s',ylabel=label);ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=7)
    fig.savefig(OUT/'decoded_trajectories.png',dpi=150);plt.close(fig)
    print('COMPLETE '+json.dumps({name: {s: compact(p) for s,p in data.items()} for name,data in panels.items()}),flush=True)


if __name__ == '__main__':
    main()
