"""Regressions for lost exploration and disagreement with physical actions."""
import pytest


def test_beta_physical_mean_and_sampling_stay_inside_excitation_bounds():
    torch = pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from myo.policy_beta import BetaExcitationDistribution

    torch.manual_seed(0)
    dist = BetaExcitationDistribution(2)
    # Include a tail-heavy near-relaxation state; Gaussian means used to escape
    # the physical interval here, making useful commands practically absent.
    parameters = torch.tensor([[-4.0, 0.5, 9.0, 9.0]], requires_grad=True)
    dist.proba_distribution(parameters.expand(10000, -1))
    samples = dist.sample()
    assert bool(((samples > 0) & (samples < 1)).all())
    assert float((samples[:, 0] > 0.05).float().mean()) > 0.02
    torch.testing.assert_close(samples.mean(0), dist.mode()[0], atol=0.004, rtol=0)
    assert bool(torch.isfinite(dist.log_prob(samples)).all())
    (-dist.log_prob(samples).mean()).backward()
    assert bool(torch.isfinite(parameters.grad).all())
