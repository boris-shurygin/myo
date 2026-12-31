"""CPU-only normalization audit for the current ARAP-SVD/Volume/Millard fixture.

Virtual homogeneous strains illustrate formal XPBD energies. They are not native
nodal forces, a solved single-cell experiment, or a full-rig equilibrium result.
Does not modify the source checkout or viewer parameters.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def run(args):
    settings_path = args.input / 'material-settings.json'
    settings = json.loads(settings_path.read_text(encoding='utf-8'))
    cfg = json.loads((args.input / 'effective-config.json').read_text(encoding='utf-8'))
    state_path = args.input / 'ARAP-Volume-Millard-soft100-a1.npz'
    with np.load(state_path) as state:
        rest, cells, mask = state['rest'].astype(float), state['tets'], state['tendonmask']
        hard = np.zeros(len(rest), bool)
        hard[state['hard_ids']] = True
    dm = np.transpose(rest[cells[:, :3]] - rest[cells[:, 3:4]], (0, 2, 1))
    volumes = np.linalg.det(dm) / 6
    # Native Millard divides by signed V0: only interpret positive source cells.
    assert np.all(volumes > 0)
    red = (mask[cells] == 0).all(axis=1)
    k_a = next(c['stiffness'] for c in cfg['constraints'] if c['type'] == 'tetarapsvd')
    assert settings['active_constraint_stiffness_range'] == [1., 1.]
    assert settings['active'] == 'Millard k1 sigma0=300000Pa'
    k_m, scale_m, sigma0 = 1., 1., 300000.
    bulk = settings['volume_bulk_pa']
    v0 = float(np.median(volumes[red]))
    sys.path.insert(0, str(args.source / 'src'))
    from muscle.fiber.millard import MillardCurves
    curve = MillardCurves().fl

    def ea(lam):
        return .5 * k_a * ((lam - 1)**2 + 2 * (lam**-.5 - 1)**2)

    def em(lam):
        return k_m * scale_m * v0 * sigma0 * float(curve.eval_integral(np.array([lam]))[0])

    rows = []
    for lam in (.99, .95, .9):
        fl = float(curve.eval(np.array([lam]))[0])
        ga_unit = (lam - 1) - (lam**-.5 - 1) * lam**-1.5
        ga = k_a * ga_unit
        gm = k_m * scale_m * v0 * sigma0 * fl
        for energy, derivative in ((ea, ga), (em, gm)):
            h = 1e-6
            np.testing.assert_allclose((energy(lam+h)-energy(lam-h))/(2*h),
                                       derivative, rtol=1e-6, atol=1e-8)
        # Volume energy is identically zero ALONG this J=1 virtual path.
        np.testing.assert_allclose(lam * (lam**-.5)**2, 1., atol=1e-15)
        equivalent_a = gm / abs(ga_unit)
        rows.append(dict(axial_stretch=lam, lateral_stretch=lam**-.5,
                         arap_dE_dlambda=ga, millard_dE_dlambda=gm,
                         arap_to_millard_derivative_ratio=abs(ga)/gm,
                         balancing_arap_k_at_millard_k1=equivalent_a,
                         balancing_arap_density_pa=equivalent_a/v0,
                         balancing_millard_k_at_current_arap=abs(ga)/gm))

    # Independent finite-strain energy checks against small-strain elastic moduli.
    # Density: .5*sA*||strain||^2 + .5*B*tr(strain)^2.
    density_a = k_a / v0
    def density(F):
        sv = np.linalg.svd(F, compute_uv=False)
        return .5*density_a*np.sum((sv-1)**2) + .5*bulk*(np.linalg.det(F)-1)**2
    h = 1e-4
    shear = np.eye(3)
    shear[0, 1] = h
    mu = density_a / 2
    total_bulk = bulk + density_a/3
    np.testing.assert_allclose(2*density(shear)/h**2, mu, rtol=1e-6)
    np.testing.assert_allclose(2*density(np.eye(3)*(1+h))/(3*h)**2,
                               total_bulk, rtol=1e-6)
    # Mesh refinement: 8 equal cells under identical F conserve energy only when
    # ARAP k is reduced in proportion to each cell's rest volume.
    F = np.diag([.95, .95**-.5, .95**-.5])
    deviation = np.sum((np.linalg.svd(F, compute_uv=False)-1)**2)
    whole = .5*(density_a*v0)*deviation
    refined = 8 * .5*(density_a*v0/8)*deviation
    np.testing.assert_allclose(whole, refined, rtol=1e-15)

    def percentiles(x):
        return dict(zip(('min', 'p05', 'median', 'p95', 'max'),
                        map(float, np.percentile(x, [0, 5, 50, 95, 100]))))

    report = dict(
        ok=True, cpu_only=True, solver_rerun=False, viewer_changed=False,
        source_state=dict(path=str(state_path), sha256=hashlib.sha256(state_path.read_bytes()).hexdigest()),
        source_settings_sha256=hashlib.sha256(settings_path.read_bytes()).hexdigest(),
        geometry=dict(points=len(rest), tets=len(cells), red_tets=int(red.sum()),
                      hard_points=int(hard.sum()), rest_cell_volume_m3=percentiles(volumes),
                      red_rest_cell_volume_m3=percentiles(volumes[red])),
        current=dict(arap_k=k_a, millard_k=k_m, millard_scale=scale_m,
                     sigma0_pa=sigma0, volume_bulk_pa=bulk,
                     red_arap_formal_density_pa=percentiles(k_a/volumes[red]),
                     representative_v0_m3=v0,
                     representative_volume_over_arap_energy_fixed_lateral=bulk*v0/k_a,
                     representative_small_strain_mu_pa=mu,
                     representative_small_strain_total_bulk_pa=total_bulk,
                     representative_small_strain_poisson=bulk/(2*bulk+density_a)),
        virtual_volume_preserving_strains=rows,
        checks=dict(energy_derivatives_finite_difference=True, shear_and_bulk_moduli=True,
                    volume_weighted_refinement_invariant=True, all_rest_volumes_positive=True),
        interpretation='Formal conservative XPBD energies, SI interpretation of current solver weights; NOT calibrated biological material, measured nodal Newton forces, native residual, converged FEM or a recommended live parameter change. Virtual strains have no BC/contact/tether terms. Finite iterations/contact/gradient cutoffs can prevent their formal balance being reached.',
        proposed_normalization='For a uniform chosen ARAP energy density sA [Pa], use per-tet kA=sA*abs(V0). Millard active density=kM*scaleM*sigma0*a*(1-mask)*PsiL; Volume density=.5*B*(J-1)^2. Volume preserves EACH signed rest V0 with finite compliance; it is not a maximum-volume cap.')
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'scaling.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT/'.cache/rlmuscle/bicep90-arap-volume-millard-soft1e2-01')
    parser.add_argument('--source', type=Path, default=ROOT/'data/rlmuscle-experiment/source-4958a494a2b0')
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
