"""ACC-CODE-DECODE-01: supervised readout of frozen historical motion codes."""
import argparse
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch import nn

from myo import vertical_acceleration_native_single as native
from myo import vertical_acceleration_native_preview as preview
from myo import vertical_acceleration_short as short
from myo import vertical_acceleration_short_finite as finite
from myo.vertical_motion_ppo import parameter_hash

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / 'docs/acceleration-code-decoding-protocol.md'
OFFSETS = np.array([0., .04, .08])
SCALE = .1
SCHEMA = 'myo.acceleration_code_decoder.v1'
SOURCES = {
    'native_failed': (native, 'runs/acceleration_native_single/direct_seed0/last.zip'),
    'native_success': (preview, 'runs/acceleration_native_single/preview_direct_seed0/best.zip'),
    'nine': (finite, 'runs/acceleration_short_finite/refine_seed0/last.zip'),
}
CASES = (
    ('native_phase', 'native_failed', 'phase'),
    ('native_failed_code', 'native_failed', 'code'),
    ('native_success_code', 'native_success', 'code'),
    ('nine_phase', 'nine', 'phase'),
    ('nine_code', 'nine', 'code'),
    ('nine_onehot', 'nine', 'onehot'),
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def tensor_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def labels(bank, ids, phases, rates, is_native):
    """Mean acceleration on three physical 20-ms intervals, in SI units."""
    out = np.empty((len(ids), 3), np.float64)
    phases = np.asarray(phases, np.float64)
    rates = np.asarray(rates, np.float64)
    for i in np.unique(ids):
        selected = ids == i
        future_phase = phases[selected, None] + rates[selected, None] * OFFSETS
        fn = native.interval if is_native else short.interval
        out[selected] = fn(bank[i], future_phase, rates[selected, None])
    return out


def inputs(codes, ids, phases, rates, mode):
    result = np.zeros((len(ids), 11), np.float32)
    if mode == 'code':
        result[:, :8] = codes[ids]
    elif mode == 'onehot':
        result[np.arange(len(ids)), ids] = 1.
    elif mode != 'phase':
        raise ValueError(mode)
    result[:, 9] = phases
    result[:, 10] = rates / 10.
    return result


def make_panel(bank, is_native, split):
    tempo = {'train': (.75, 1., 1.25), 'dev': (.85, 1.15), 'test': (.9, 1.1)}[split]
    if is_native:
        tempo = (1.,)
    shift = {'train': .11, 'dev': .37, 'test': .73}[split]
    phases = (np.arange(401) + shift) / 401.
    ids, phase, rate = [], [], []
    for i, skill in enumerate(bank):
        for t in tempo:
            ids.extend([i] * len(phases)); phase.extend(phases)
            rate.extend([t / skill.duration_s] * len(phases))
    ids, phase, rate = np.array(ids), np.array(phase), np.array(rate)
    target = labels(bank, ids, phase, rate, is_native)
    return dict(ids=ids, phase=phase, rate=rate, target=target)


def scales(bank):
    return np.array([.1 if s.family == 'coast' else
        np.sqrt(np.mean((s.features().astype(np.float64) * SCALE)**2)) for s in bank])


def metrics(prediction, panel, bank):
    rows = []
    norm = scales(bank)
    for i, skill in enumerate(bank):
        mask = panel['ids'] == i
        mse = np.mean((prediction[mask] - panel['target'][mask])**2, axis=0)
        rows.append(dict(skill=skill.name, family=skill.family,
                         rms_reference_m_s2=float(norm[i]),
                         rmse_m_s2=np.sqrt(mse).tolist(),
                         nrmse=(np.sqrt(mse) / norm[i]).tolist()))
    m = float(np.mean([np.mean(np.square(r['nrmse'])) for r in rows]))
    passed = all(max(r['rmse_m_s2']) <= .005 if r['family'] == 'coast'
                 else max(r['nrmse']) <= .05 for r in rows)
    return dict(macro_normalized_mse=m, macro_nrmse=float(np.sqrt(m)),
                rmse_m_s2=np.sqrt(np.mean((prediction-panel['target'])**2, axis=0)).tolist(),
                success=passed, cases=rows)


def decoder():
    return nn.Sequential(nn.Linear(11, 128), nn.SiLU(), nn.Linear(128, 128),
                         nn.SiLU(), nn.Linear(128, 3))


def load_sources():
    result = {}
    for name, (module, relpath) in SOURCES.items():
        path = ROOT / relpath
        model, env, meta = module.load(path)
        bank = tuple(module.skills())
        with torch.no_grad():
            codes = model.policy.mlp_extractor.encoder(torch.tensor(np.stack([s.features() for s in bank]))).numpy()
        identity = dict(path=relpath, zip_sha256=sha(path), metadata_sha256=sha(str(path)+'.metadata.json'),
                        steps=model.num_timesteps, schema=meta['contract']['schema'],
                        policy_sha256=parameter_hash(model.policy),
                        encoder_sha256=parameter_hash(model.policy.mlp_extractor.encoder),
                        discriminator_sha256=parameter_hash(model.discriminator))
        model.policy.requires_grad_(False); model.discriminator.requires_grad_(False)
        result[name] = dict(model=model, env=env, bank=bank, codes=codes, identity=identity,
                            is_native=name != 'nine')
    return result


def train_case(name, source, mode, root, maximum=32768):
    started = time.monotonic()
    bank, codes, is_native = source['bank'], source['codes'], source['is_native']
    folder = root / name
    folder.mkdir()
    panels = {split: make_panel(bank, is_native, split) for split in ('train', 'dev')}
    panel_x = {k: torch.tensor(inputs(codes, p['ids'], p['phase'], p['rate'], mode)) for k, p in panels.items()}
    torch.manual_seed(0)
    net = decoder()
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-4)
    rng = np.random.default_rng(0)
    contract = dict(schema=SCHEMA, study='ACC-CODE-DECODE-01', version='1.0',
        source=source['identity'], references=[asdict(s) for s in bank],
        codes=codes.tolist(), mode=mode, seed=0, architecture=[11, 128, 128, 3], activation='silu',
        observation_order=['code_or_onehot_slots_0_to_8', 'phase_fraction', 'phase_rate_per_second/10'],
        outputs='mean interval acceleration / 0.1 m/s^2', interval_s=.02, offsets_s=OFFSETS.tolist(),
        split_sha256={k: {v: tensor_hash(a) for v, a in p.items()} for k, p in panels.items()},
        optimizer='Adam', batch=256, initial_lr=3e-4, refinement_lr=1e-4,
        stage_min_updates=8192, significant_progress=.02, patience_checks=8, check_interval=512,
        maximum_updates=maximum, input_normalization='none except explicit rate/10',
        target='historical interval, not instantaneous acceleration or future plant outcome')
    dump(folder/'contract.json', contract)

    @torch.no_grad()
    def evaluate(split):
        prediction = net(panel_x[split]).numpy().astype(np.float64)*SCALE
        return metrics(prediction, panels[split], bank)

    trace = []
    best_m = float('inf'); anchor = float('inf'); stale = confirmations = 0
    stage = stage_start = 0
    for update in range(maximum+1):
        if update % 512 == 0 or update == maximum:
            dev = evaluate('dev'); train = evaluate('train')
            m = dev['macro_normalized_mse']
            if m < best_m:
                best_m = m
                best = dict(weights=copy.deepcopy(net.state_dict()), update=update,
                            optimizer=copy.deepcopy(optimizer.state_dict()),
                            rng=copy.deepcopy(rng.bit_generator.state), torch_rng=torch.get_rng_state())
            if m < anchor*.98:
                anchor = m; stale = 0
            else:
                stale += 1
            confirmations = confirmations+1 if dev['success'] else 0
            trace.append(dict(update=update, stage=stage, lr=optimizer.param_groups[0]['lr'],
                              train=train, dev=dev, stale=stale, progress_anchor=anchor))
            dump(folder/'trace.json', trace)
            print(json.dumps(dict(case=name, update=update, stage=stage,
                train_nrmse=train['macro_nrmse'], dev_nrmse=dev['macro_nrmse'],
                success=dev['success'])), flush=True)
            if confirmations >= 2:
                stop = 'decoder_success_twice'; break
            if update >= stage_start+8192 and stale >= 8:
                if stage == 0:
                    stage = 1; stage_start = update; anchor = m; stale = 0
                    for group in optimizer.param_groups: group['lr'] = 1e-4
                    trace[-1]['transition'] = 'refinement; optimizer moments retained'
                else:
                    stop = 'decoder_plateau'; break
            if update == maximum:
                stop = 'decoder_budget'; break
        ids = rng.integers(len(bank), size=256)
        phase = rng.uniform(0., 1., 256)
        tempos = np.ones(256) if is_native else rng.choice([.75, 1., 1.25], size=256)
        rates = tempos/np.array([bank[i].duration_s for i in ids])
        x = torch.tensor(inputs(codes, ids, phase, rates, mode))
        y = torch.tensor(labels(bank, ids, phase, rates, is_native)/SCALE, dtype=torch.float32)
        optimizer.zero_grad(set_to_none=True)
        loss = (net(x)-y).square().mean()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.)
        optimizer.step()

    torch.save(dict(contract=contract, weights=net.state_dict(), update=update,
                    optimizer=optimizer.state_dict(), rng=rng.bit_generator.state,
                    torch_rng=torch.get_rng_state(), stage=stage, stage_start=stage_start,
                    best_m=best_m, progress_anchor=anchor, stale=stale, confirmations=confirmations), folder/'last.pt')
    torch.save(dict(contract=contract, **best), folder/'best.pt')
    net.load_state_dict(best['weights'])
    # Test is first constructed and evaluated only after selection is complete.
    panels['test'] = make_panel(bank, is_native, 'test')
    panel_x['test'] = torch.tensor(inputs(codes, panels['test']['ids'], panels['test']['phase'], panels['test']['rate'], mode))
    results = {split: evaluate(split) for split in panels}
    baseline = {split: metrics(np.zeros_like(p['target']), p, bank) for split, p in panels.items()}
    restored = decoder()
    saved = torch.load(folder/'best.pt', map_location='cpu', weights_only=False)
    if saved['contract'] != contract:
        raise AssertionError('Decoder contract changed on save')
    restored.load_state_dict(saved['weights'])
    arrays = {}
    with torch.no_grad():
        for split, p in panels.items():
            expected, actual = net(panel_x[split]), restored(panel_x[split])
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
            arrays.update({split+'_'+k: v for k, v in p.items()})
            arrays[split+'_prediction'] = actual.numpy()*SCALE
    if is_native:
        p = dict(ids=np.zeros(25, int), phase=np.arange(25)*.04, rate=np.full(25, 2.))
        p['target'] = labels(bank, p['ids'], p['phase'], p['rate'], True)
        with torch.no_grad(): pred = net(torch.tensor(inputs(codes, p['ids'], p['phase'], p['rate'], mode))).numpy()*SCALE
        results['native_command_grid'] = metrics(pred, p, bank)
        arrays.update({'native_grid_'+k: v for k, v in p.items()}); arrays['native_grid_prediction'] = pred
    np.savez_compressed(folder/'predictions.npz', **arrays)
    record = dict(case=name, source=source['identity'], mode=mode, updates=update,
                  best_update=best['update'], stop_reason=stop, elapsed_s=time.monotonic()-started,
                  metrics=results, zero_baseline=baseline, strict_decoder_reload=True,
                  test_split_sha256={k: tensor_hash(v) for k, v in panels['test'].items()})
    dump(folder/'result.json', record)
    return record


def run(args):
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    sources = load_sources()
    immutable = {path: sha(path) for source in sources.values() for path in
        (ROOT/source['identity']['path'], Path(str(ROOT/source['identity']['path'])+'.metadata.json'))}
    source_files = {Path(__file__).resolve(), PROTOCOL_PATH}
    for source in sources.values():
        meta = json.loads(Path(str(ROOT/source['identity']['path'])+'.metadata.json').read_text())
        for filename, digest in meta['contract']['source_hashes'].items():
            matches = list((ROOT/'src/myo').glob(filename)) + list((ROOT/'scripts').glob(filename))
            for match in matches:
                if sha(match) != digest: raise AssertionError(f'Historical source changed: {match}')
                source_files.add(match)
    immutable.update({p: sha(p) for p in source_files})
    config = dict(study='ACC-CODE-DECODE-01', version='1.0', base_protocol='PPO-MUSCLE-1.0',
                  cases=CASES, maximum_updates_per_case=args.maximum_updates,
                  physics_updates=0, ppo_updates=0, discriminator_updates=0,
                  python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                  sources={k: v['identity'] for k, v in sources.items()},
                  immutable_sha256={str(p.relative_to(ROOT)): digest for p, digest in immutable.items()})
    dump(args.output/'protocol.json', config)
    (args.output/'protocol.snapshot.md').write_bytes(PROTOCOL_PATH.read_bytes())
    (args.output/'runner.snapshot.py').write_bytes(Path(__file__).read_bytes())
    np.savez_compressed(args.output/'codes_and_references.npz', **{
        k+'_'+n: a for k, s in sources.items() for n, a in
        [('codes', s['codes']), ('references', np.stack([r.features() for r in s['bank']]))]})
    results = []
    for name, source, mode in CASES:
        results.append(train_case(name, sources[source], mode, args.output, args.maximum_updates))
        dump(args.output/'summary.partial.json', results)
    checks = {}
    for key, source in sources.items():
        original = source['identity']; model = source['model']
        checks[key] = all(original[n] == parameter_hash(obj) for n, obj in (
            ('policy_sha256', model.policy), ('encoder_sha256', model.policy.mlp_extractor.encoder),
            ('discriminator_sha256', model.discriminator)))
        source['env'].close()
    checks['files_unchanged'] = all(sha(p) == digest for p, digest in immutable.items())
    if not all(checks.values()): raise AssertionError(checks)
    dump(args.output/'summary.json', dict(protocol=config, cases=results, integrity=checks))
    print(json.dumps(dict(completed=len(results), integrity=checks)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'runs/acceleration_code_decoding/ACD01')
    parser.add_argument('--maximum-updates', type=int, default=32768)
    run(parser.parse_args())
