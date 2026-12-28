"""
Monte Carlo Simulations for:
"Smoother Trends, Sharper Tests: Optimal Filtering of Event Study Estimates"

Produces all tables and figures for the paper:
  Table 1: Level and Derivative MSE — Kalman vs competitive baselines
  Table 2: Simulation-calibrated size and power — all tests
  Table 3: Sensitivity to process noise Q
  Figure 1: Illustrative examples (4 DGPs × level + derivative)
  Figure 2: MSE reduction summary
  Figure 3: Size and power across methods
  Figure 4: Sensitivity to Q
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pretrends import PATTERNS as TEST_PATTERNS
from pretrends import experiment
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[1]
OUT_FIG = ROOT / "figs"
OUT_TABS = ROOT / "tabs"


def true_derivative(arr):
    """One change per observed interval, indexed by its left endpoint."""
    return np.diff(arr)


# ══════════════════════════════════════════════════════════════════════════════
# KALMAN SMOOTHER
# ══════════════════════════════════════════════════════════════════════════════


class KalmanSmoother:
    """
    Local linear trend state-space model + RTS smoother.

    State: [beta_t, Delta_beta_t]
    Transition: F = [[1,1],[0,1]], process noise Q = diag(q_level, q_slope)
    Observation: beta_hat_t = [1,0] x_t + v_t, v_t ~ N(0, sigma_t^2)
    """

    def __init__(self, q_level=0.002, q_slope=0.001):
        self.F = np.array([[1.0, 1.0], [0.0, 1.0]])
        self.H = np.array([[1.0, 0.0]])
        self.Q = np.diag([q_level, q_slope])
        self.q_level = q_level
        self.q_slope = q_slope

    def marginal_log_likelihood(self, bhat, se):
        """
        Compute marginal log-likelihood for Q selection.

        log L(Q) = -0.5 * sum_t [log|S_t| + e_t^2 / S_t]

        where e_t = bhat_t - H @ x_{t|t-1} are the innovations
        and S_t = H @ P_{t|t-1} @ H' + R_t is the innovation variance.
        """
        T = len(bhat)
        F, H, Q = self.F, self.H, self.Q
        x = np.array([bhat[0], 0.0])
        P = np.diag([se[0] ** 2 * 100, Q[1, 1] * 100])

        log_lik = 0.0
        for t in range(T):
            if t > 0:
                xpr = F @ x
                Ppr = F @ P @ F.T + Q
            else:
                xpr = x.copy()
                Ppr = P.copy()

            R = se[t] ** 2
            S = (H @ Ppr @ H.T)[0, 0] + R
            e = bhat[t] - (H @ xpr)[0]

            log_lik -= 0.5 * (np.log(S) + e**2 / S)

            K = Ppr @ H.T / S
            x = xpr + K.flatten() * e
            IKH = np.eye(2) - K @ H
            P = IKH @ Ppr @ IKH.T + K @ np.array([[R]]) @ K.T

        return log_lik

    def smooth(self, bhat, se):
        T = len(bhat)
        F, H, Q = self.F, self.H, self.Q
        x = np.array([bhat[0], 0.0])
        P = np.diag([se[0] ** 2 * 100, Q[1, 1] * 100])

        xf, Pf, xp, Pp = [], [], [], []
        for t in range(T):
            if t > 0:
                xpr = F @ x
                Ppr = F @ P @ F.T + Q
            else:
                xpr = x.copy()
                Ppr = P.copy()
            xp.append(xpr.copy())
            Pp.append(Ppr.copy())
            R = np.array([[se[t] ** 2]])
            S = H @ Ppr @ H.T + R
            K = Ppr @ H.T / S[0, 0]
            x = xpr + K.flatten() * (bhat[t] - (H @ xpr)[0])
            IKH = np.eye(2) - K @ H
            P = IKH @ Ppr @ IKH.T + K @ R @ K.T
            xf.append(x.copy())
            Pf.append(P.copy())

        xs = [xf[-1].copy()]
        Ps = [Pf[-1].copy()]
        for t in range(T - 2, -1, -1):
            try:
                C = Pf[t] @ F.T @ np.linalg.inv(Pp[t + 1])
            except np.linalg.LinAlgError:
                C = Pf[t] @ F.T @ np.linalg.pinv(Pp[t + 1])
            xs.insert(0, xf[t] + C @ (xs[0] - xp[t + 1]))
            Ps.insert(0, Pf[t] + C @ (Ps[0] - Pp[t + 1]) @ C.T)

        lvl = np.array([x[0] for x in xs])
        slp = np.array([x[1] for x in xs])
        lse = np.array([np.sqrt(max(P[0, 0], 1e-12)) for P in Ps])
        sse = np.array([np.sqrt(max(P[1, 1], 1e-12)) for P in Ps])
        return lvl, slp, lse, sse, Ps

    def smooth_piecewise(self, bhat, se, T_pre):
        """
        Break the transition at treatment.

        Pre-treatment (0..T_pre-1) and post-treatment (T_pre..T-1) are smoothed
        independently so post-treatment jumps cannot leak backward into the
        pre-period and pre-treatment zeros do not attenuate the initial treatment jump.
        """
        l_pre, s_pre, lse_pre, sse_pre, Ps_pre = self.smooth(bhat[:T_pre], se[:T_pre])
        l_post, s_post, lse_post, sse_post, Ps_post = self.smooth(
            bhat[T_pre:], se[T_pre:]
        )
        return (
            np.concatenate([l_pre, l_post]),
            np.concatenate([s_pre, s_post]),
            np.concatenate([lse_pre, lse_post]),
            np.concatenate([sse_pre, sse_post]),
            Ps_pre + Ps_post,
        )


# ══════════════════════════════════════════════════════════════════════════════
# KALMAN SMOOTHER WITH FULL VCV (CORRELATED OBSERVATION NOISE)
# ══════════════════════════════════════════════════════════════════════════════


class KalmanSmootherFullVCV:
    """
    Local linear trend state-space model with correlated observation noise.

    Unlike KalmanSmoother which assumes diagonal R_t (independent observations),
    this version computes the exact Gaussian posterior E[X | bhat] and Cov(X | bhat)
    for the full 2T-dimensional state trajectory X = [x_1, ..., x_T]' given an
    arbitrary T x T observation covariance matrix R. When R = diag(se^2), this
    is algebraically identical to the RTS smoother.
    """

    def __init__(self, q_level=0.002, q_slope=0.001):
        self.F = np.array([[1.0, 1.0], [0.0, 1.0]])
        self.H = np.array([[1.0, 0.0]])
        self.Q = np.diag([q_level, q_slope])
        self.q_level = q_level
        self.q_slope = q_slope

    def smooth_vcv(self, bhat, R_full):
        """Exact Gaussian posterior smoother under arbitrary T x T covariance R_full."""
        T = len(bhat)
        F, Q = self.F, self.Q
        P0 = np.diag([R_full[0, 0] * 100, Q[1, 1] * 100])
        x0_mean = np.array([bhat[0], 0.0])

        m0 = np.zeros(2 * T)
        P_curr = P0.copy()
        cov_diag = [P_curr.copy()]
        for t in range(T):
            m0[2 * t : 2 * t + 2] = np.linalg.matrix_power(F, t) @ x0_mean
            if t > 0:
                P_curr = F @ P_curr @ F.T + Q
                cov_diag.append(P_curr.copy())

        Omega = np.zeros((2 * T, 2 * T))
        for s in range(T):
            for t in range(s, T):
                Ft = np.linalg.matrix_power(F, t - s)
                C_st = cov_diag[s] @ Ft.T
                Omega[2 * s : 2 * s + 2, 2 * t : 2 * t + 2] = C_st
                if t > s:
                    Omega[2 * t : 2 * t + 2, 2 * s : 2 * s + 2] = C_st.T

        H_big = np.zeros((T, 2 * T))
        for t in range(T):
            H_big[t, 2 * t] = 1.0

        S_big = H_big @ Omega @ H_big.T + R_full
        K_big = Omega @ H_big.T @ np.linalg.solve(S_big, np.eye(T))
        m_post = m0 + K_big @ (bhat - H_big @ m0)
        P_post = Omega - K_big @ H_big @ Omega

        lvl = m_post[0::2]
        slp = m_post[1::2]
        Ps = [P_post[2 * t : 2 * t + 2, 2 * t : 2 * t + 2] for t in range(T)]
        lse = np.array([np.sqrt(max(P[0, 0], 1e-12)) for P in Ps])
        sse = np.array([np.sqrt(max(P[1, 1], 1e-12)) for P in Ps])
        return lvl, slp, lse, sse, Ps

    def smooth(self, bhat, se, rho=0.0):
        """Smooth with AR(1) observation errors."""
        R_full = build_ar1_vcv(se, rho)
        return self.smooth_vcv(bhat, R_full)


def build_ar1_vcv(se, rho):
    """Build AR(1) correlated observation noise covariance matrix."""
    T = len(se)
    R = np.zeros((T, T))
    for s in range(T):
        for t in range(T):
            R[s, t] = se[s] * se[t] * (rho ** abs(s - t))
    return R


# ══════════════════════════════════════════════════════════════════════════════
# COMPETITIVE BASELINES
# ══════════════════════════════════════════════════════════════════════════════


def savgol_smooth(bhat, span=0.3):
    T = len(bhat)
    w = max(5, int(T * span))
    if w % 2 == 0:
        w += 1
    w = min(w, T - 2)
    if w < 5:
        return bhat.copy(), true_derivative(bhat)
    level = savgol_filter(bhat, w, 3)
    return level, true_derivative(level)


def parametric_linear(bhat, se, T_pre):
    """WLS fit of beta_t = a + b*t on pre-treatment, extrapolated."""
    T = len(bhat)
    t = np.arange(T) - T_pre
    pre_t, pre_b, pre_w = t[:T_pre], bhat[:T_pre], 1.0 / se[:T_pre] ** 2
    sw = pre_w.sum()
    swt = (pre_w * pre_t).sum()
    swtt = (pre_w * pre_t**2).sum()
    swy = (pre_w * pre_b).sum()
    swty = (pre_w * pre_t * pre_b).sum()
    denom = sw * swtt - swt**2
    if abs(denom) < 1e-15:
        return bhat.copy(), true_derivative(bhat)
    b = (sw * swty - swt * swy) / denom
    a = (swy - b * swt) / sw
    return a + b * t, np.full(T - 1, b)


def james_stein(bhat, se, T_pre):
    """James-Stein shrinkage of pre-treatment beta_hat toward zero."""
    p = T_pre
    if p <= 2:
        return bhat.copy(), true_derivative(bhat)
    sigma2 = np.mean(se[:T_pre] ** 2)
    sum_b2 = np.sum(bhat[:T_pre] ** 2)
    B = max(0, 1 - (p - 2) * sigma2 / sum_b2)
    shrunk = bhat.copy()
    shrunk[:T_pre] = B * bhat[:T_pre]
    return shrunk, true_derivative(shrunk)


def empirical_bayes(bhat, se, T_pre):
    """Normal EB: beta_t ~ N(0, tau^2), posterior mean shrinkage."""
    T = len(bhat)
    tau2_pre = max(0, np.var(bhat[:T_pre]) - np.mean(se[:T_pre] ** 2))
    tau2_all = max(0, np.var(bhat) - np.mean(se**2))
    shrunk = bhat.copy()
    for t in range(T_pre):
        w = tau2_pre / (tau2_pre + se[t] ** 2) if tau2_pre > 0 else 0
        shrunk[t] = w * bhat[t]
    for t in range(T_pre, T):
        w = tau2_all / (tau2_all + se[t] ** 2) if tau2_all > 0 else 0
        shrunk[t] = w * bhat[t]
    return shrunk, true_derivative(shrunk)


# ══════════════════════════════════════════════════════════════════════════════
# DGP
# ══════════════════════════════════════════════════════════════════════════════

PATTERNS = [
    "no effect",
    "gradual",
    "immediate",
    "fadeout",
    "anticipation",
    "sawtooth",
    "step_multiple",
]


def true_effect(T_pre, T_post, pattern):
    T = T_pre + T_post
    beta = np.zeros(T)
    t0 = T_pre
    if pattern == "gradual":
        for i in range(t0, T):
            beta[i] = 0.5 * (1 - np.exp(-0.3 * (i - t0 + 1)))
    elif pattern == "immediate":
        beta[t0:] = 0.4
    elif pattern == "fadeout":
        for i in range(t0, T):
            beta[i] = 0.5 * np.exp(-0.1 * (i - t0))
    elif pattern == "anticipation":
        for i in range(t0 - 3, t0):
            beta[i] = 0.05 * (i - (t0 - 4))
        for i in range(t0, T):
            beta[i] = 0.15 + 0.3 * (1 - np.exp(-0.3 * (i - t0 + 1)))
    elif pattern == "small pretrend":
        for i in range(t0 - 4, t0):
            beta[i] = 0.015 * (i - (t0 - 5))
        for i in range(t0, T):
            beta[i] = 0.06 + 0.3 * (1 - np.exp(-0.3 * (i - t0 + 1)))
    elif pattern == "sawtooth":
        for i in range(t0, T):
            beta[i] = 0.3 * (1 + (-1) ** (i - t0)) / 2
    elif pattern == "step_multiple":
        beta[t0 : min(t0 + 4, T)] = 0.2
        beta[min(t0 + 4, T) : min(t0 + 8, T)] = 0.4
        beta[min(t0 + 8, T) : T] = 0.1
    elif pattern == "constant_offset":
        beta[:t0] = 0.2
    elif pattern == "internal_step":
        beta[: max(0, t0 - 2)] = 0.2
    elif pattern != "no effect":
        raise ValueError(f"Unknown path {pattern}")
    return beta


def simulate_bhat(beta_true, n_units, sigma, rng):
    """
    Simulate beta_hat directly from normal distribution (idealized DGP).

    This assumes the Kalman model's structure: beta_hat ~ N(beta_true, se^2).
    For robustness, see simulate_panel_twfe which generates actual panel data.
    """
    T = len(beta_true)
    n_t = int(n_units * 0.5)
    n_c = n_units - n_t
    base_se = sigma * np.sqrt(1.0 / n_t + 1.0 / n_c)
    sc = np.ones(T)
    sc[:3] *= 1.5
    sc[-3:] *= 1.3
    sc *= (1 + 0.1 * rng.randn(T)).clip(0.5, 2.0)
    se = base_se * sc
    return beta_true + rng.randn(T) * se, se


def simulate_panel_twfe(T_pre, T_post, n_units, sigma, pattern, rng):
    """
    Generate actual panel data and run TWFE to get realistic beta_hat.

    This provides a robustness check that doesn't assume the Kalman model's
    structure. The panel has unit and time fixed effects, with treatment
    assigned to half the units at period T_pre.

    Returns:
        bhat: TWFE coefficient estimates
        se: cluster-robust standard errors
        beta_true: effect relative to the last pre-treatment period
    """
    T = T_pre + T_post
    beta_true = true_effect(T_pre, T_post, pattern)

    alpha = rng.randn(n_units) * 0.5
    gamma = rng.randn(T) * 0.3
    treated = rng.rand(n_units) < 0.5
    n_treated = treated.sum()
    n_control = n_units - n_treated

    if n_treated < 2 or n_control < 2:
        treated[: n_units // 2] = True
        treated[n_units // 2 :] = False
        n_treated = treated.sum()
        n_control = n_units - n_treated

    Y = np.zeros((n_units, T))
    for i in range(n_units):
        for t in range(T):
            D_it = 1.0 if treated[i] else 0.0
            Y[i, t] = alpha[i] + gamma[t] + beta_true[t] * D_it + rng.randn() * sigma

    ref = T_pre - 1
    bhat = np.zeros(T)
    se = np.zeros(T)

    for t in range(T):
        if t == ref:
            bhat[t] = 0.0
            se[t] = 1e-6
        else:
            dy_t = Y[treated, t] - Y[treated, ref]
            dy_c = Y[~treated, t] - Y[~treated, ref]
            bhat[t] = dy_t.mean() - dy_c.mean()
            var_t = dy_t.var(ddof=1) / n_treated if n_treated > 1 else 0.01
            var_c = dy_c.var(ddof=1) / n_control if n_control > 1 else 0.01
            se[t] = np.sqrt(var_t + var_c)

    se = np.maximum(se, 1e-6)
    return bhat, se, beta_true - beta_true[ref]


# ══════════════════════════════════════════════════════════════════════════════
# TEST STATISTICS
# ══════════════════════════════════════════════════════════════════════════════


def test_raw_wald(bhat, se, T_pre, _ks):
    return np.sum((bhat[:T_pre] / se[:T_pre]) ** 2)


def test_parametric_slope(bhat, se, T_pre, _ks):
    """t-test on the WLS slope coefficient."""
    T = len(bhat)
    t = np.arange(T) - T_pre
    pre_t, pre_b, pre_w = t[:T_pre], bhat[:T_pre], 1.0 / se[:T_pre] ** 2
    sw = pre_w.sum()
    swt = (pre_w * pre_t).sum()
    swtt = (pre_w * pre_t**2).sum()
    swy = (pre_w * pre_b).sum()
    swty = (pre_w * pre_t * pre_b).sum()
    denom = sw * swtt - swt**2
    if abs(denom) < 1e-15:
        return 0.0
    b = (sw * swty - swt * swy) / denom
    a = (swy - b * swt) / sw
    resid = pre_b - (a + b * pre_t)
    sig2 = np.sum(pre_w * resid**2) / max(T_pre - 2, 1)
    se_b = np.sqrt(sig2 / (swtt - swt**2 / sw))
    return (b / se_b) ** 2 if se_b > 1e-12 else 0.0


def test_eb_wald(bhat, se, T_pre, _ks):
    tau2 = max(0, np.var(bhat[:T_pre]) - np.mean(se[:T_pre] ** 2))
    shrunk = bhat[:T_pre].copy()
    se_post = np.zeros(T_pre)
    for t in range(T_pre):
        if tau2 > 0:
            w = tau2 / (tau2 + se[t] ** 2)
            shrunk[t] = w * bhat[t]
            se_post[t] = np.sqrt(tau2 * se[t] ** 2 / (tau2 + se[t] ** 2))
        else:
            shrunk[t] = 0.0
            se_post[t] = se[t]
    se_post = np.maximum(se_post, 1e-12)
    return np.sum((shrunk / se_post) ** 2)


def test_kalman_wald(bhat, se, T_pre, ks):
    """
    Kalman Wald test using pre-treatment periods only for smoothing.

    IMPORTANT: We smooth only pre-treatment data to avoid backward propagation
    of post-treatment signal into pre-treatment periods. Running the smoother
    on all T periods and then extracting pre-treatment values would invalidate
    the parallel trends test because the backward pass propagates post-treatment
    information into pre-treatment smoothed estimates.
    """
    lvl, _, lse, _, _ = ks.smooth(bhat[:T_pre], se[:T_pre])
    return np.sum((lvl / lse) ** 2)


def test_kalman_deriv(bhat, se, T_pre, ks):
    """
    Kalman derivative test using pre-treatment periods only for smoothing.

    See test_kalman_wald for rationale on pre-only smoothing.
    """
    _, slp, _, sse, _ = ks.smooth(bhat[:T_pre], se[:T_pre])
    return np.sum((slp / sse) ** 2)


TESTS = {
    "Raw Wald": test_raw_wald,
    "Parametric slope": test_parametric_slope,
    "EB Wald": test_eb_wald,
    "Kalman Wald": test_kalman_wald,
    "Kalman deriv": test_kalman_deriv,
}


# SIMULATION PARAMETERS
# ══════════════════════════════════════════════════════════════════════════════

T_PRE, T_POST = 12, 12
N_SIMS = 1000
KS = KalmanSmoother(0.002, 0.001)

CONFIGS = [
    (200, 1.0, "$N{=}200, \\sigma{=}1$"),
    (500, 1.0, "$N{=}500, \\sigma{=}1$"),
    (200, 2.0, "$N{=}200, \\sigma{=}2$"),
    (100, 1.0, "$N{=}100, \\sigma{=}1$"),
]

METHOD_NAMES = [
    "Raw",
    "Parametric linear",
    "James-Stein",
    "Empirical Bayes",
    "Savitzky-Golay",
    "Kalman smoother",
    "Kalman (piecewise)",
]


def apply_method(mname, bhat, se, T_pre, ks):
    if mname == "Raw":
        return bhat.copy(), true_derivative(bhat)
    elif mname == "Parametric linear":
        return parametric_linear(bhat, se, T_pre)
    elif mname == "James-Stein":
        return james_stein(bhat, se, T_pre)
    elif mname == "Empirical Bayes":
        return empirical_bayes(bhat, se, T_pre)
    elif mname == "Savitzky-Golay":
        return savgol_smooth(bhat)
    elif mname == "Kalman smoother":
        lvl, slp, _, _, _ = ks.smooth(bhat, se)
        return lvl, slp[:-1]
    elif mname == "Kalman (piecewise)":
        lvl, slp, _, _, _ = ks.smooth_piecewise(bhat, se, T_pre)
        # No state transition spans the break. Use the two endpoint levels.
        changes = slp[:-1].copy()
        changes[T_pre - 1] = lvl[T_pre] - lvl[T_pre - 1]
        return lvl, changes


# ══════════════════════════════════════════════════════════════════════════════
# TABLE 1: MSE COMPARISON
# ══════════════════════════════════════════════════════════════════════════════


def inference():
    results = experiment(
        CONFIGS, TESTS, true_effect, simulate_bhat, KS, T_PRE, T_POST, N_SIMS
    )
    results.to_csv(OUT_TABS / "table2_calibration.csv", index=False)
    primary = results[results.seed == 54321].drop(
        columns=["seed", "minus_raw", "paired_mcse"]
    )
    primary.to_csv(OUT_TABS / "table2_size_power.csv", index=False)
    write_table2_tex(primary, OUT_TABS / "table2_size_power.tex", CONFIGS)
    return primary


def write_table2_tex(df, path, configs):
    test_names = list(TESTS.keys())
    test_short = {
        "Raw Wald": "Raw Wald",
        "Parametric slope": "Param.\\ slope",
        "EB Wald": "EB Wald",
        "Kalman Wald": "Kalman Wald",
        "Kalman deriv": "Kalman deriv",
    }
    # Post-only effects duplicate the null by construction.
    pats = list(TEST_PATTERNS)[:5]
    pat_short = TEST_PATTERNS

    lines = []
    lines.append(r"\begin{tabular}{l l " + "r" * len(pats) + "}")
    lines.append(r"\toprule")
    header = (
        r"$(N, \sigma)$ & Test & " + " & ".join(pat_short[p] for p in pats) + r" \\"
    )
    lines.append(header)
    lines.append(r"\midrule")

    for ci, (n, sigma, clabel) in enumerate(configs):
        sub = df[(df["n"] == n) & (df["sigma"] == sigma)]
        for ti, tname in enumerate(test_names):
            prefix = f"$({n}, {sigma:.0f})$" if ti == 0 else ""
            vals = []
            for p in pats:
                r = sub[(sub["test"] == tname) & (sub["pattern"] == p)]
                vals.append(f"{r['rejection'].values[0]:.3f}")
            lines.append(
                f"{prefix} & {test_short[tname]} & " + " & ".join(vals) + r" \\"
            )
        if ci < len(configs) - 1:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def plot_tests(t2):
    # --- Figure 3: Size and power ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    test_colors = {
        "Raw Wald": "#999999",
        "Parametric slope": "#f28e2b",
        "EB Wald": "#b07aa1",
        "Kalman Wald": "#76b7b2",
        "Kalman deriv": "#4e79a7",
    }

    # (a) Baseline: size and power
    ax = axes[0]
    sub = t2[(t2["n"] == 200) & (t2["sigma"] == 1.0)]
    plot_patterns = list(TEST_PATTERNS)[:5]
    x = np.arange(len(plot_patterns))
    w = 0.15
    for j, tname in enumerate(TESTS):
        vals = [
            sub[(sub["test"] == tname) & (sub["pattern"] == p)]["rejection"].values[0]
            for p in plot_patterns
        ]
        ax.bar(
            x + (j - 2) * w,
            vals,
            w,
            label=tname,
            color=test_colors.get(tname, "gray"),
            alpha=0.8,
        )
    ax.axhline(0.05, color="black", ls="--", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([TEST_PATTERNS[p] for p in plot_patterns], rotation=20)
    ax.set_ylabel("Rejection Rate")
    ax.set_title("(a) $N{=}200$, $\\sigma{=}1$, nominal 5%")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.2, axis="y")

    # (b) Power vs anticipation across configs
    ax = axes[1]
    for tname in TESTS:
        vals = [
            t2[
                (t2["n"] == c[0])
                & (t2["sigma"] == c[1])
                & (t2["test"] == tname)
                & (t2["pattern"] == "anticipation")
            ]["rejection"].values[0]
            for c in CONFIGS
        ]
        ax.plot(
            range(len(CONFIGS)),
            vals,
            "o-",
            label=tname,
            color=test_colors.get(tname, "gray"),
            lw=2,
            markersize=7,
        )
    ax.set_xticks(range(len(CONFIGS)))
    ax.set_xticklabels(
        [
            "N=200\n$\\sigma$=1",
            "N=500\n$\\sigma$=1",
            "N=200\n$\\sigma$=2",
            "N=100\n$\\sigma$=1",
        ],
        fontsize=9,
    )
    ax.set_ylabel("Power (anticipation pattern)")
    ax.set_title("(b) Power across configurations")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(f"{OUT_FIG}/paper_fig3.pdf", bbox_inches="tight")
    plt.close()
    print("Saved paper_fig3.pdf")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--inference-only", action="store_true")
    args = parser.parse_args()
    OUT_TABS.mkdir(exist_ok=True)
    OUT_FIG.mkdir(exist_ok=True)
    t2 = inference()
    plot_tests(t2)
    if args.inference_only:
        raise SystemExit(0)
    print("=" * 70)
    print("TABLE 1: Level and Derivative MSE")
    print("=" * 70)

    t1_rows = []
    for n, sigma, clabel in CONFIGS:
        for pattern in PATTERNS:
            bt = true_effect(T_PRE, T_POST, pattern)
            td = true_derivative(bt)
            mse_l = {m: [] for m in METHOD_NAMES}
            mse_d = {m: [] for m in METHOD_NAMES}

            for sim in range(N_SIMS):
                rng = np.random.RandomState(sim)
                bh, se = simulate_bhat(bt, n, sigma, rng)
                for m in METHOD_NAMES:
                    lvl, drv = apply_method(m, bh, se, T_PRE, KS)
                    mse_l[m].append(np.mean((lvl - bt) ** 2))
                    mse_d[m].append(np.mean((drv - td) ** 2))

            for m in METHOD_NAMES:
                t1_rows.append(
                    {
                        "n": n,
                        "sigma": sigma,
                        "config": clabel,
                        "pattern": pattern,
                        "method": m,
                        "level_mse": np.mean(mse_l[m]),
                        "deriv_mse": np.mean(mse_d[m]),
                    }
                )

        print(f"  Config ({n}, {sigma}) done.")

    t1 = pd.DataFrame(t1_rows)
    t1.to_csv(f"{OUT_TABS}/table1_mse.csv", index=False)

    # --- Generate LaTeX for Table 1 ---
    def write_table1_tex(df, path):
        sub = df[(df["n"] == 200) & (df["sigma"] == 1.0)]
        methods = [
            "Raw",
            "Parametric linear",
            "James-Stein",
            "Empirical Bayes",
            "Savitzky-Golay",
            "Kalman smoother",
            "Kalman (piecewise)",
        ]
        short = {
            "Raw": "Raw",
            "Parametric linear": "Param.\\ lin.",
            "James-Stein": "J--S",
            "Empirical Bayes": "EB",
            "Savitzky-Golay": "S--G",
            "Kalman smoother": "Kalman",
            "Kalman (piecewise)": "Kalman (pw)",
        }
        pats = ["no effect", "gradual", "immediate", "fadeout", "anticipation"]
        pat_label = {
            "no effect": "No effect",
            "gradual": "Gradual",
            "immediate": "Immediate",
            "fadeout": "Fadeout",
            "anticipation": "Anticipation",
        }

        lines = []
        lines.append(r"\begin{tabular}{l rrrrrrr}")
        lines.append(r"\toprule")
        lines.append(r"& \multicolumn{7}{c}{Level MSE ($\times 10^3$)} \\")
        lines.append(r"\cmidrule(lr){2-8}")
        header = "Pattern & " + " & ".join(short[m] for m in methods) + r" \\"
        lines.append(header)
        lines.append(r"\midrule")
        for p in pats:
            vals = []
            for m in methods:
                r = sub[(sub["method"] == m) & (sub["pattern"] == p)]
                vals.append(f"{r['level_mse'].values[0]*1000:.2f}")
            lines.append(f"{pat_label[p]:15s} & " + " & ".join(vals) + r" \\")

        lines.append(r"\midrule")
        lines.append(r"& \multicolumn{7}{c}{Derivative MSE ($\times 10^3$)} \\")
        lines.append(r"\cmidrule(lr){2-8}")
        lines.append(header)
        lines.append(r"\midrule")
        for p in pats:
            vals = []
            for m in methods:
                r = sub[(sub["method"] == m) & (sub["pattern"] == p)]
                vals.append(f"{r['deriv_mse'].values[0]*1000:.2f}")
            lines.append(f"{pat_label[p]:15s} & " + " & ".join(vals) + r" \\")

        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")

        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")

    write_table1_tex(t1, f"{OUT_TABS}/table1_mse.tex")
    print("  Wrote table1_mse.tex")

    # Print summary for baseline
    sub = t1[(t1["n"] == 200) & (t1["sigma"] == 1.0)]
    print("\n  Baseline (N=200, sigma=1):")
    for m in METHOD_NAMES:
        row_g = sub[(sub["method"] == m) & (sub["pattern"] == "gradual")]
        print(
            f"    {m:22s}: level={row_g['level_mse'].values[0]*1000:.2f}  "
            f"deriv={row_g['deriv_mse'].values[0]*1000:.3f}"
        )

    # ══════════════════════════════════════════════════════════════════════════════
    # TABLE 2: SIZE AND POWER
    # ══════════════════════════════════════════════════════════════════════════════

    print("\n" + "=" * 70)
    print("TABLE 3: Sensitivity to Q")
    print("=" * 70)

    Q_CONFIGS = [
        (0.0005, 0.0002),
        (0.001, 0.0005),
        (0.002, 0.001),
        (0.005, 0.002),
        (0.01, 0.005),
        (0.02, 0.01),
    ]

    t3_rows = []
    for ql, qs in Q_CONFIGS:
        sm = KalmanSmoother(ql, qs)
        for pattern in ["no effect", "gradual", "anticipation"]:
            bt = true_effect(T_PRE, T_POST, pattern)
            td = true_derivative(bt)
            ml, md = [], []
            for sim in range(N_SIMS):
                rng = np.random.RandomState(sim)
                bh, se = simulate_bhat(bt, 200, 1.0, rng)
                lvl, slp, _, _, _ = sm.smooth(bh, se)
                ml.append(np.mean((lvl - bt) ** 2))
                md.append(np.mean((slp[:-1] - td) ** 2))
            t3_rows.append(
                {
                    "q_level": ql,
                    "q_slope": qs,
                    "pattern": pattern,
                    "level_mse": np.mean(ml),
                    "deriv_mse": np.mean(md),
                }
            )

    t3 = pd.DataFrame(t3_rows)
    t3.to_csv(f"{OUT_TABS}/table3_sensitivity.csv", index=False)

    # --- Generate LaTeX for Table 3 ---
    def write_table3_tex(df, path):
        lines = []
        lines.append(r"\begin{tabular}{rr rr}")
        lines.append(r"\toprule")
        lines.append(
            r"$q_\ell$ & $q_s$ & Level MSE ($\times 10^3$)"
            r" & Deriv MSE ($\times 10^3$) \\"
        )
        lines.append(r"\midrule")
        for _, row in df[df["pattern"] == "gradual"].iterrows():
            lines.append(
                f"{row['q_level']:.4f} & {row['q_slope']:.4f} & "
                f"{row['level_mse']*1000:.2f} & {row['deriv_mse']*1000:.2f}" + r" \\"
            )
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")

    write_table3_tex(t3, f"{OUT_TABS}/table3_sensitivity.tex")
    print("  Wrote table3_sensitivity.tex")
    print("  Done.")

    # ══════════════════════════════════════════════════════════════════════════════
    # TABLE 4: ROBUSTNESS TO ADVERSARIAL DGPS
    # ══════════════════════════════════════════════════════════════════════════════

    print("\n" + "=" * 70)
    print("TABLE 4: Robustness to Adversarial DGPs")
    print("=" * 70)

    ADVERSARIAL_PATTERNS = ["sawtooth", "step_multiple", "immediate"]

    t4_rows = []
    for pattern in ADVERSARIAL_PATTERNS:
        bt = true_effect(T_PRE, T_POST, pattern)
        td = true_derivative(bt)
        mse_l = {m: [] for m in METHOD_NAMES}
        mse_d = {m: [] for m in METHOD_NAMES}

        for sim in range(N_SIMS):
            rng = np.random.RandomState(sim)
            bh, se = simulate_bhat(bt, 200, 1.0, rng)
            for m in METHOD_NAMES:
                lvl, drv = apply_method(m, bh, se, T_PRE, KS)
                mse_l[m].append(np.mean((lvl - bt) ** 2))
                mse_d[m].append(np.mean((drv - td) ** 2))

        for m in METHOD_NAMES:
            t4_rows.append(
                {
                    "pattern": pattern,
                    "method": m,
                    "level_mse": np.mean(mse_l[m]),
                    "deriv_mse": np.mean(mse_d[m]),
                }
            )

        raw_mse = np.mean(mse_l["Raw"])
        kalman_mse = np.mean(mse_l["Kalman smoother"])
        reduction = 100 * (1 - kalman_mse / raw_mse)
        print(f"  {pattern:15s}: Kalman level MSE reduction = {reduction:.1f}%")

    t4 = pd.DataFrame(t4_rows)
    t4.to_csv(f"{OUT_TABS}/table4_adversarial.csv", index=False)

    def write_table4_tex(df, path):
        pats = ADVERSARIAL_PATTERNS
        pat_label = {
            "sawtooth": "Sawtooth",
            "step_multiple": "Multi-step",
            "immediate": "Immediate",
        }

        lines = []
        lines.append(r"\begin{tabular}{l rrrrrr}")
        lines.append(r"\toprule")
        lines.append(
            r"& \multicolumn{3}{c}{Level MSE ($\times 10^3$)}"
            r" & \multicolumn{3}{c}{Deriv MSE ($\times 10^3$)} \\"
        )
        lines.append(r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}")
        lines.append(
            r"Pattern & Raw & Kalman & Kalman (pw) & Raw & Kalman & Kalman (pw) \\"
        )
        lines.append(r"\midrule")
        for p in pats:
            raw_l = (
                df[(df["method"] == "Raw") & (df["pattern"] == p)]["level_mse"].values[
                    0
                ]
                * 1000
            )
            kal_l = (
                df[(df["method"] == "Kalman smoother") & (df["pattern"] == p)][
                    "level_mse"
                ].values[0]
                * 1000
            )
            kpw_l = (
                df[(df["method"] == "Kalman (piecewise)") & (df["pattern"] == p)][
                    "level_mse"
                ].values[0]
                * 1000
            )
            raw_d = (
                df[(df["method"] == "Raw") & (df["pattern"] == p)]["deriv_mse"].values[
                    0
                ]
                * 1000
            )
            kal_d = (
                df[(df["method"] == "Kalman smoother") & (df["pattern"] == p)][
                    "deriv_mse"
                ].values[0]
                * 1000
            )
            kpw_d = (
                df[(df["method"] == "Kalman (piecewise)") & (df["pattern"] == p)][
                    "deriv_mse"
                ].values[0]
                * 1000
            )
            lines.append(
                f"{pat_label[p]:12s} & {raw_l:.2f} & {kal_l:.2f}"
                f" & {kpw_l:.2f} & {raw_d:.2f} & {kal_d:.2f} & {kpw_d:.2f}" + r" \\"
            )

        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")

        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")

    write_table4_tex(t4, f"{OUT_TABS}/table4_adversarial.tex")
    print("  Wrote table4_adversarial.tex")

    # ══════════════════════════════════════════════════════════════════════════════
    # TABLE 5: DIAGONAL VS FULL VCV (CORRELATED OBSERVATION NOISE)
    # ══════════════════════════════════════════════════════════════════════════════

    print("\n" + "=" * 70)
    print("TABLE 5: Diagonal vs Full VCV under Correlated Errors")
    print("=" * 70)

    RHO_VALUES = [0.0, 0.1, 0.2, 0.3, 0.5]
    KS_FULL = KalmanSmootherFullVCV(0.002, 0.001)

    t5_rows = []
    for rho_true in RHO_VALUES:
        for pattern in ["gradual", "immediate"]:
            bt = true_effect(T_PRE, T_POST, pattern)
            mse_diag, mse_full_correct, mse_full_zero = [], [], []

            for sim in range(N_SIMS):
                rng = np.random.RandomState(sim)
                T = len(bt)
                n_units = 200
                sigma = 1.0
                n_t = int(n_units * 0.5)
                n_c = n_units - n_t
                base_se = sigma * np.sqrt(1.0 / n_t + 1.0 / n_c)
                sc = np.ones(T)
                sc[:3] *= 1.5
                sc[-3:] *= 1.3
                sc *= (1 + 0.1 * rng.randn(T)).clip(0.5, 2.0)
                se = base_se * sc

                R_true = build_ar1_vcv(se, rho_true)
                L = np.linalg.cholesky(R_true)
                bh = bt + L @ rng.randn(T)

                lvl_diag, _, _, _, _ = KS.smooth(bh, se)
                lvl_full_correct, _, _, _, _ = KS_FULL.smooth(bh, se, rho=rho_true)
                lvl_full_zero, _, _, _, _ = KS_FULL.smooth(bh, se, rho=0.0)

                mse_diag.append(np.mean((lvl_diag - bt) ** 2))
                mse_full_correct.append(np.mean((lvl_full_correct - bt) ** 2))
                mse_full_zero.append(np.mean((lvl_full_zero - bt) ** 2))

            t5_rows.append(
                {
                    "rho_true": rho_true,
                    "pattern": pattern,
                    "mse_diag": np.mean(mse_diag),
                    "mse_full_correct": np.mean(mse_full_correct),
                    "mse_full_zero": np.mean(mse_full_zero),
                }
            )

        print(f"  rho={rho_true:.1f} done.")

    t5 = pd.DataFrame(t5_rows)
    t5.to_csv(f"{OUT_TABS}/table5_correlated.csv", index=False)

    def write_table5_tex(df, path):
        lines = []
        lines.append(r"\begin{tabular}{r l rrr}")
        lines.append(r"\toprule")
        lines.append(
            r"$\rho_{\rm true}$ & Pattern & Diagonal"
            r" & Full (correct $\rho$) & Full ($\rho{=}0$) \\"
        )
        lines.append(r"\midrule")
        for rho in RHO_VALUES:
            sub = df[df["rho_true"] == rho]
            for pat in ["gradual", "immediate"]:
                row = sub[sub["pattern"] == pat]
                lines.append(
                    f"{rho:.1f} & {pat.capitalize()} & "
                    f"{row['mse_diag'].values[0]*1000:.2f} & "
                    f"{row['mse_full_correct'].values[0]*1000:.2f} & "
                    f"{row['mse_full_zero'].values[0]*1000:.2f}" + r" \\"
                )
            if rho < RHO_VALUES[-1]:
                lines.append(r"\cmidrule(lr){1-5}")
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")

    write_table5_tex(t5, f"{OUT_TABS}/table5_correlated.tex")
    print("  Wrote table5_correlated.tex")

    sub = t5[(t5["rho_true"] == 0.3) & (t5["pattern"] == "gradual")]
    print(
        f"\n  At rho=0.3 (gradual): Diagonal MSE"
        f" = {sub['mse_diag'].values[0]*1000:.2f}, "
        f"Full VCV MSE = {sub['mse_full_correct'].values[0]*1000:.2f}"
    )

    # ══════════════════════════════════════════════════════════════════════════════
    # FIGURES
    # ══════════════════════════════════════════════════════════════════════════════

    # --- Figure 1: Illustrative examples ---
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    for i, pattern in enumerate(["gradual", "immediate", "fadeout", "anticipation"]):
        rng = np.random.RandomState(42)
        bt = true_effect(T_PRE, T_POST, pattern)
        bh, se = simulate_bhat(bt, 200, 1.0, rng)
        lvl, slp, lse, sse, _ = KS.smooth(bh, se)
        lvl_pw, slp_pw = apply_method("Kalman (piecewise)", bh, se, T_PRE, KS)
        ll, ld = savgol_smooth(bh)
        t = np.arange(len(bh)) - T_PRE
        td = true_derivative(bt)

        ax = axes[0, i]
        ax.fill_between(t, bh - 1.96 * se, bh + 1.96 * se, alpha=0.12, color="gray")
        ax.scatter(t, bh, s=15, color="gray", alpha=0.5, zorder=3)
        ax.plot(t, bt, "k--", lw=2, label="True $\\beta_t$")
        ax.plot(t, ll, color="#f28e2b", lw=1.5, alpha=0.8, label="Savitzky-Golay")
        ax.plot(t, lvl, color="#4e79a7", lw=2, zorder=4, label="Kalman (RTS)")
        ax.plot(
            t,
            lvl_pw,
            color="#59a14f",
            lw=1.8,
            ls="-.",
            zorder=5,
            label="Kalman (piecewise)",
        )
        ax.fill_between(
            t, lvl - 1.96 * lse, lvl + 1.96 * lse, alpha=0.15, color="#4e79a7"
        )
        ax.axvline(0, color="red", ls=":", lw=1, alpha=0.5)
        ax.axhline(0, color="black", lw=0.3)
        ax.set_title(pattern, fontsize=12, fontweight="bold")
        if i == 0:
            ax.set_ylabel("Treatment Effect $\\beta_t$")
            ax.legend(fontsize=7)
        ax.grid(True, alpha=0.2)

        ax = axes[1, i]
        # Display each change at the date it arrives, including the jump at 0.
        t = t[1:]
        slp, sse = slp[:-1], sse[:-1]
        ax.scatter(t, true_derivative(bh), s=10, color="gray", alpha=0.4)
        ax.plot(t, td, "k--", lw=2, label="True $\\Delta\\beta_t$")
        ax.plot(t, ld, color="#f28e2b", lw=1.5, alpha=0.8, label="Savitzky-Golay")
        ax.plot(t, slp, color="#4e79a7", lw=2, zorder=4, label="Kalman slope")
        ax.plot(
            t,
            slp_pw,
            color="#59a14f",
            lw=1.8,
            ls="-.",
            zorder=5,
            label="Kalman slope (pw)",
        )
        ax.fill_between(
            t, slp - 1.96 * sse, slp + 1.96 * sse, alpha=0.15, color="#4e79a7"
        )
        ax.axvline(0, color="red", ls=":", lw=1, alpha=0.5)
        ax.axhline(0, color="black", lw=0.3)
        ax.set_xlabel("Periods relative to treatment")
        if i == 0:
            ax.set_ylabel("$\\Delta\\beta_t$")
            ax.legend(fontsize=7)
        ax.grid(True, alpha=0.2)

    plt.suptitle(
        "Figure 1: Event Study Estimates --- Raw, Savitzky-Golay, and Kalman Smoother",
        fontsize=14,
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(f"{OUT_FIG}/paper_fig1.pdf", bbox_inches="tight")
    plt.close()
    print("\nSaved paper_fig1.pdf")

    # --- Figure 2: MSE across methods ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    colors = {
        "Raw": "#999999",
        "Parametric linear": "#f28e2b",
        "James-Stein": "#59a14f",
        "Empirical Bayes": "#b07aa1",
        "Savitzky-Golay": "#edc949",
        "Kalman smoother": "#4e79a7",
        "Kalman (piecewise)": "#76b7b2",
    }

    # (a) Level MSE by method, gradual pattern, across configs
    ax = axes[0]
    base_methods = [
        "Raw",
        "James-Stein",
        "Empirical Bayes",
        "Savitzky-Golay",
        "Kalman smoother",
    ]
    x = np.arange(len(CONFIGS))
    w = 0.15
    for j, m in enumerate(base_methods):
        vals = [
            t1[
                (t1["n"] == c[0])
                & (t1["sigma"] == c[1])
                & (t1["method"] == m)
                & (t1["pattern"] == "gradual")
            ]["level_mse"].values[0]
            * 1000
            for c in CONFIGS
        ]
        ax.bar(x + (j - 2) * w, vals, w, label=m, color=colors[m], alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            "N=200\n$\\sigma$=1",
            "N=500\n$\\sigma$=1",
            "N=200\n$\\sigma$=2",
            "N=100\n$\\sigma$=1",
        ],
        fontsize=9,
    )
    ax.set_ylabel("Level MSE ($\\times 10^3$)")
    ax.set_title("(a) Level MSE: gradual pattern")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(True, alpha=0.2, axis="y")

    # (b) Derivative MSE by method, baseline
    ax = axes[1]
    sub = t1[(t1["n"] == 200) & (t1["sigma"] == 1.0) & (t1["pattern"] == "gradual")]
    mnames = base_methods
    vals = [sub[sub["method"] == m]["deriv_mse"].values[0] * 1000 for m in mnames]
    bars = ax.bar(
        range(len(mnames)), vals, color=[colors[m] for m in mnames], alpha=0.8
    )
    ax.set_xticks(range(len(mnames)))
    ax.set_xticklabels(mnames, fontsize=8, rotation=25, ha="right")
    ax.set_ylabel("Derivative MSE ($\\times 10^3$)")
    ax.set_title("(b) Derivative MSE: gradual, $N{=}200$, $\\sigma{=}1$")
    ax.grid(True, alpha=0.2, axis="y")
    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.1,
            f"{v:.2f}",
            ha="center",
            fontsize=8,
        )

    plt.tight_layout()
    plt.savefig(f"{OUT_FIG}/paper_fig2.pdf", bbox_inches="tight")
    plt.close()
    print("Saved paper_fig2.pdf")

    # --- Figure 4: Sensitivity to Q ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for k, metric in enumerate(["level_mse", "deriv_mse"]):
        ax = axes[k]
        for pat in ["no effect", "gradual", "anticipation"]:
            sub = t3[t3["pattern"] == pat]
            ax.plot(
                sub["q_level"], sub[metric] * 1000, "o-", label=pat, lw=2, markersize=6
            )
        ax.set_xlabel("$q_{\\ell}$")
        ax.set_ylabel(f"{'Level' if k == 0 else 'Derivative'} MSE ($\\times 10^3$)")
        ax.set_title(
            f"({'a' if k == 0 else 'b'}) {'Level' if k == 0 else 'Derivative'} MSE"
        )
        ax.set_xscale("log")
        ax.legend()
        ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(f"{OUT_FIG}/paper_fig4.pdf", bbox_inches="tight")
    plt.close()
    print("Saved paper_fig4.pdf")

    print("\nAll tables and figures saved.")
