"""Regression checks against the original scalar filters and explicit paths."""

import numpy as np
import paper_simulation as paper
from pretrends import PATTERNS, pvalues, scores


def test_preperiod_paths():
    f = paper.true_effect
    np.testing.assert_array_equal(f(12, 12, "internal_step")[:12], [0.2] * 10 + [0, 0])
    np.testing.assert_array_equal(f(12, 12, "constant_offset")[:12], [0.2] * 12)
    for name in ("gradual", "immediate", "no effect"):
        assert not f(12, 12, name)[:12].any()


def test_batch_matches_scalar_implementations():
    for n, sigma, _ in paper.CONFIGS:
        noise, se = paper.simulate_bhat(
            np.zeros(24), n, sigma, np.random.RandomState(n)
        )
        y = np.array([noise + paper.true_effect(12, 12, p) for p in PATTERNS])
        actual = scores(y[:, :12], se[:12], paper.KS)
        expected = [
            [fn(row, se, 12, paper.KS) for fn in paper.TESTS.values()] for row in y
        ]
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(actual[0], actual[-2])
        np.testing.assert_allclose(actual[0], actual[-1])


def test_shift_invariance_and_step_signal():
    se = np.linspace(0.05, 0.25, 12)
    y = np.random.default_rng(71).normal(size=(50, 12)) * se
    d = scores(y, se, paper.KS)[:, -1]
    np.testing.assert_allclose(d, scores(y + 0.2, se, paper.KS)[:, -1], atol=1e-10)
    step = paper.true_effect(12, 12, "internal_step")[:12]
    assert scores(step, se, paper.KS)[0, -1] > 0


def test_rank_includes_observed_and_counts_ties():
    null = np.arange(499)[:, None]
    obs = np.array([[475], [474], [499]])
    np.testing.assert_allclose(pvalues(obs, null).ravel(), [0.05, 0.052, 0.002])
    assert pvalues(np.zeros((1, 1)), np.zeros((499, 1))).item() == 1
