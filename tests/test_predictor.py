"""Causality, data separation, and deployable predictor contracts."""

from dataclasses import asdict

import numpy as np
import pytest

from myo.env import PreacherCurlConfig
from myo.predictor import fit_predictor, make_episode_samples, split_episodes
from myo.runtime import config_digest, dynamics_digest


def _metadata(config, observation_names):
    return {
        "observation_names": list(observation_names),
        "horizon_s": 0.1,
        "config_sha256": config_digest(config),
        "dynamics_sha256": dynamics_digest(),
        "config": asdict(config),
        "behavior_controller": "heuristic",
    }


def test_future_labels_do_not_change_current_inputs_or_cross_episode_end():
    observations = np.arange(18, dtype=float).reshape(6, 3)
    errors = np.column_stack((np.arange(6), -np.arange(6)))
    x, future, current = make_episode_samples(observations, errors, steps=2)
    assert len(x) == 4
    np.testing.assert_array_equal(x[0], observations[0])
    np.testing.assert_array_equal(future[0], errors[2])
    np.testing.assert_array_equal(future[-1], errors[-1])
    np.testing.assert_array_equal(current[0], errors[0])
    changed_future = errors.copy()
    changed_future[2:] += 5000
    alternative_x, alternative_y, _ = make_episode_samples(observations, changed_future, 2)
    np.testing.assert_array_equal(x, alternative_x)
    assert not np.array_equal(future, alternative_y)
    observations[:] = 0
    assert np.any(x != 0), "Returned samples must not alias a mutable rollout buffer."
    with pytest.raises(ValueError, match="short"):
        make_episode_samples(np.zeros((2, 3)), np.zeros((2, 2)), 2)


def test_validation_outliers_cannot_leak_into_feature_or_target_normalization():
    rng = np.random.default_rng(5)
    # Interleaving also catches a row-wise split instead of a whole-episode split.
    ids = np.tile(np.arange(6), 8)
    train, validation = split_episodes(ids, seed=12)
    assert np.all(train ^ validation)
    assert train.any() and validation.any()
    assert set(ids[train]).isdisjoint(ids[validation])
    x = rng.normal(size=(len(ids), 3))
    x[:, 1] = 7.0  # A constant training feature must receive a finite scale.
    y = np.column_stack((0.1 * x[:, 0], np.full(len(ids), -0.25)))
    x[validation] += 100_000
    y[validation] += 10_000
    model, report = fit_predictor(
        x, y, ids, _metadata(PreacherCurlConfig(), ["a", "b", "c"]),
        epochs=2, hidden=4, seed=12,
    )
    np.testing.assert_allclose(model.x_mean, x[train].mean(axis=0))
    np.testing.assert_allclose(model.y_mean, y[train].mean(axis=0))
    assert model.x_scale[1] == 1.0
    assert model.y_scale[1] == 1.0
    assert not np.allclose(model.x_mean, x.mean(axis=0))
    assert set(report["train_episodes"]).isdisjoint(report["validation_episodes"])
    assert report["train_samples"] + report["validation_samples"] == len(x)
    assert np.isfinite(model.predict(x)).all()
