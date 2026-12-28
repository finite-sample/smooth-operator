## Smooth Operator: Optimal Filtering of Event Study Estimates

Event study designs estimate period-specific treatment effects β̂\_t with estimated standard errors from two-way fixed effects regressions. We treat the β̂\_t sequence as observations from a local linear trend state-space model and apply the Rauch–Tung–Striebel (Kalman) smoother to recover the treatment effect trajectory and its derivative. The approach treats the regression standard errors as known when weighting observations.

## Key Results

MSE reductions use the gradual path at N = 200 and σ = 1. We score 24 levels and 23 changes. For the change from t to t+1 we use the slope at t, except across the piecewise break where we difference the two fitted endpoints. Figure 1 plots each change at t+1.

| Metric | Improvement |
|---|---|
| Level MSE (β̂\_t vs true β\_t) | 80% reduction vs raw estimates |
| Derivative MSE (Δβ̂\_t vs true Δβ\_t) | 98% reduction vs raw estimates |
| Anticipation at N = 200, σ = 1 | 14.7% derivative vs 10.7% raw Wald |
| Step inside the window | 27.6% derivative vs 95.4% Kalman Wald |
| Constant offset | 4.8% derivative (same as null) vs 98.9% Kalman Wald |

## Why This Works

1. **The Kalman gain adapts to local precision.** When a period's β̂\_t has a large SE (few observations, noisy outcome), the smoother trusts the trend model. When the SE is tight, it trusts the data. The unweighted Savitzky–Golay comparison uses the same weights at a given position regardless of precision.

2. **Joint estimation of level and derivative.** The state vector is \[β\_t, Δβ\_t\]. The slope describes the expected next change under the model. The initial level uses the first observation, so fixed-prior optimality and exact coverage do not follow for the implementation.

3. **Pre-treatment tests.** A common offset leaves every fitted slope unchanged. A level test can detect it when zero is meaningful.

## Repository Structure

```
ms/
  smoother_trends_sharper_tests.tex   # LaTeX source
  smoother_trends_sharper_tests.pdf   # Compiled paper (4 figures, 5 tables)

figs/
  paper_fig1.pdf                      # Fig 1: Illustrative examples (4 DGPs)
  paper_fig2.pdf                      # Fig 2: MSE reduction summary
  paper_fig3.pdf                      # Fig 3: Size and power
  paper_fig4.pdf                      # Fig 4: Sensitivity to Q

scripts/
  paper_simulation.py                 # Reproduces all tables and figures
```

## Reproducing the Paper

### Requirements

```
pip install numpy pandas scipy matplotlib scikit-learn
```

Run the regression tests with `python -m pytest scripts` after installing pytest.

### Running

```bash
python scripts/paper_simulation.py
```

Produces all five tables and four figures, including
- `tabs/table1_mse.csv`, `tabs/table2_size_power.csv`, `tabs/table3_sensitivity.csv`
- `figs/paper_fig1.pdf` through `figs/paper_fig4.pdf`

To compile the paper:

```bash
cd ms
pdflatex smoother_trends_sharper_tests.tex
bibtex smoother_trends_sharper_tests
pdflatex smoother_trends_sharper_tests.tex
pdflatex smoother_trends_sharper_tests.tex
```

## Method Summary

### State-Space Model

```
State:       x_t = [β_t, Δβ_t]'
Transition:  x_{t+1} = F x_t + w_t,   w_t ~ N(0, Q)
Observation: β̂_t = H x_t + v_t,       v_t ~ N(0, σ̂²_t)

F = [[1, 1], [0, 1]]     # local linear trend
H = [1, 0]               # observe level only
Q = diag(q_ℓ, q_s)       # process noise (tuning parameter)
R_t = σ̂²_t               # treated as known
```

### Conditional Monte Carlo inference

Run `python scripts/paper_simulation.py --inference-only` from the repository root. Each of 1,000 trials holds its pre-treatment standard errors fixed for 499 independent Gaussian null paths. A statistic rejects if at most 24 simulated values equal or exceed it. This controls size at 5% under the specified independent Gaussian model. Correlated estimates require joint draws and estimated standard errors need validation.

Table 2 and Figure 3 use seed 54321. The calibration CSV includes two more reference seeds for the same observations, differences from raw Wald and paired Monte Carlo standard errors. The legacy CSV records the superseded pooled cutoffs. Its level shift was 0.2 for ten periods and zero for two (now internal step).

## Connections to Related Work

This paper sits at the intersection of two literatures that haven't talked to each other:

**Event study / DiD methods**: Roth (2022, AER:I) shows pre-trend tests have low power. Rambachan & Roth (2023, RES) propose sensitivity analysis for bounded violations. Borusyak, Jaravel & Spiess (2024, RES) derive efficient imputation estimators. None use state-space methods.

**State-space econometrics**: Harvey (1989), Durbin & Koopman (2012) develop the Kalman filter/smoother framework. Harvey (1985) shows the HP filter is a special case. None apply it to event study coefficient sequences.

Our approach is complementary to Rambachan–Roth: they ask "how sensitive are conclusions to bounded violations?" We provide better estimates of the treatment effect trajectory. The Kalman-smoothed estimates could serve as inputs to their sensitivity framework.

## Limitations

- **Smoothness assumption.** The local linear trend model assumes β\_t evolves smoothly. For sharp, immediate treatment effects, the smoother attenuates the jump and propagates some post-treatment signal backward. MSE is still reduced (70% for levels), but researchers should be aware of this.

- **Independence across periods.** The baseline simulations assume independent coefficient errors. Even with independent clusters, subtracting a shared reference induces correlation. Table 5 studies correlated errors for estimation only. Exclude the mechanically zero reference from tests and calibrate with the joint null law.

- **Process noise Q.** The choice of Q = diag(q\_ℓ, q\_s) is a tuning parameter analogous to bandwidth in nonparametric regression. We provide recommended defaults and urge sensitivity analysis. Marginal likelihood or cross-validation selection of Q is a natural extension.

- **Power depends on the path.** Doubling the noise cuts the derivative advantage over raw Wald for anticipation from 4.0 to 0.1 percentage point.

## Origin

This project started from exploring whether the [`incline`](https://github.com/finite-sample/incline) package (Savitzky–Golay and spline smoothing for noisy time series) could improve neural network gradient estimation. That exploration led to a systematic comparison of smoothing methods (Kalman, Savitzky-Golay, local polynomial) for online vs. retrospective estimation, which revealed that the Kalman filter's adaptive noise weighting is critical for problems where the signal-to-noise ratio varies — and that applied econometrics, despite being full of such problems, barely uses it.

## License

MIT
