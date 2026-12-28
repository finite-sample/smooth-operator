"""Conditional Monte Carlo tests for the independent Gaussian design."""

import numpy as np
import pandas as pd

PATTERNS = {
    "no effect": "Null",
    "small pretrend": "Small trend",
    "anticipation": "Anticipation",
    "internal_step": "Step",
    "constant_offset": "Offset",
    "gradual": "Gradual",
    "immediate": "Immediate",
}


def scores(y, se, ks):
    """Evaluate all paths at a common pre-period standard error vector."""
    y = np.atleast_2d(y)
    n = len(se)
    w = se**-2
    raw = ((y / se) ** 2).sum(axis=1)
    t = np.arange(n)
    t = t - np.average(t, weights=w)
    denom = w @ (t**2)
    slope = y @ (t * w) / denom
    residual = y - (y @ w / w.sum())[:, None] - np.outer(slope, t)
    slope_se = np.sqrt(residual**2 @ w / (n - 2) / denom)
    linear = (
        np.divide(slope, slope_se, out=np.zeros(len(y)), where=slope_se > 1e-12) ** 2
    )
    tau = np.maximum(y.var(axis=1, keepdims=True) - np.mean(se**2), 0)
    eb = ((y / se) ** 2 * (tau / (tau + se**2))).sum(axis=1)

    # For fixed SEs all paths share the same quadratic penalty. Solving the
    # joint level/slope equations once avoids 499 separate smoothing runs.
    levels, slopes = np.eye(2 * n)[::2], np.eye(2 * n)[1::2]
    dl = np.diff(levels, axis=0) - slopes[:-1]
    ds = np.diff(slopes, axis=0)
    precision = dl.T @ dl / ks.q_level + ds.T @ ds / ks.q_slope
    precision[1, 1] += 1 / (100 * ks.q_slope)
    # The initial level is centered at the first observed value.
    weights = w.copy()
    weights[0] *= 1.01
    ix = np.arange(0, 2 * n, 2)
    precision[ix, ix] += weights
    cov = np.linalg.inv(precision)
    states = (y * weights) @ cov[:, ::2].T
    terms = states**2 / np.diag(cov)
    return np.column_stack(
        [raw, linear, eb, terms[:, ::2].sum(axis=1), terms[:, 1::2].sum(axis=1)]
    )


def pvalues(observed, reference):
    """Include the observed statistic in its own rank and count ties against it."""
    return (1 + (reference[:, None, :] >= observed).sum(axis=0)) / (len(reference) + 1)


def experiment(
    configs, tests, effect, simulate, ks, pre, post, reps, seeds=(54321, 54322, 54323)
):
    """Pair paths within trials. Repeat calibration on the same observations."""
    paths = np.array([effect(pre, post, k)[:pre] for k in PATTERNS])
    rows = []
    for j, (n, sigma, label) in enumerate(configs):
        rngs = [np.random.default_rng([s, j]) for s in seeds]
        decisions = np.empty((len(seeds), reps, len(paths), len(tests)), bool)
        for i in range(reps):
            noise, se = simulate(
                np.zeros(pre + post), n, sigma, np.random.RandomState(100000 + i)
            )
            se = se[:pre]
            null = np.vstack([r.standard_normal((499, pre)) * se for r in rngs])
            stats = scores(np.vstack([noise[:pre] + paths, null]), se, ks)
            obs = stats[: len(paths)]
            refs = stats[len(paths) :].reshape(len(seeds), 499, -1)
            for b, ref in enumerate(refs):
                decisions[b, i] = pvalues(obs, ref) <= 0.05
        for b, seed in enumerate(seeds):
            for k, pattern in enumerate(PATTERNS):
                for a, test in enumerate(tests):
                    reject = decisions[b, :, k, a].astype(int)
                    diff = reject - decisions[b, :, k, 0]
                    rows.append(
                        dict(
                            n=n,
                            sigma=sigma,
                            config=label,
                            pattern=pattern,
                            test=test,
                            seed=seed,
                            rejection=reject.mean(),
                            minus_raw=diff.mean(),
                            paired_mcse=diff.std(ddof=1) / np.sqrt(reps),
                        )
                    )
    return pd.DataFrame(rows)
