"""Check the timing of estimated changes against the state transition."""

import numpy as np
import paper_simulation as paper


def test_changes_cover_observed_intervals():
    y = np.arange(8.0) ** 2
    se = np.ones_like(y)
    np.testing.assert_array_equal(paper.true_derivative(y), [1, 3, 5, 7, 9, 11, 13])
    for name in paper.METHOD_NAMES:
        level, change = paper.apply_method(name, y, se, 4, paper.KS)
        assert len(change) == len(y) - 1
        if name == "Kalman smoother":
            expected = paper.KS.smooth(y, se)[1][:-1]
        elif name == "Kalman (piecewise)":
            left = paper.KS.smooth(y[:4], se[:4])[1]
            right = paper.KS.smooth(y[4:], se[4:])[1]
            expected = np.r_[left[:3], level[4] - level[3], right[:3]]
        else:
            expected = np.diff(level)
        np.testing.assert_allclose(change, expected)


def test_panel_truth_uses_same_reference_as_estimates():
    estimates, _, truth = paper.simulate_panel_twfe(
        12, 12, 100, 0, "anticipation", np.random.RandomState(11)
    )
    np.testing.assert_allclose(estimates, truth, atol=1e-12)
