import numpy as np
import pytest

from src.evaluate import bootstrap_interval, match_losses, score


def test_scores_by_hand():
    actual = np.array([2, 1, 0])  # home win, draw, away win
    probs = np.array([[.2, .3, .5], [.2, .5, .3], [.1, .3, .6]])
    log, brier = match_losses(actual, probs)
    np.testing.assert_allclose(log, -np.log([.5, .5, .1]))
    np.testing.assert_allclose(brier, [.04 + .09 + .25, .04 + .25 + .09, .81 + .09 + .36])
    result = score(actual, probs)
    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["draw_recall"] == 1


def test_perfect_and_uniform_predictions():
    actual = np.array([0, 1, 2])
    assert score(actual, np.eye(3))["brier"] == 0
    assert score(actual, np.full((3, 3), 1 / 3))["log_loss"] == pytest.approx(np.log(3))


def test_bootstrap_interval_contains_the_average():
    values = np.random.default_rng(1).normal(0.1, 1, 2000)
    low, high = bootstrap_interval(values)
    assert low < values.mean() < high
    assert high - low == pytest.approx(2 * 1.96 / 2000 ** 0.5, rel=0.1)
