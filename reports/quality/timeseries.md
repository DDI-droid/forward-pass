# Quality pass: `timeseries` track

File: `content_src/timeseries.py` (id prefix `ts-`). Protocol: `QUALITY_PASS.md`. Run date: 2026-12-02/03.
Validation: `python tools/build.py content_src/rl.py content_src/causal.py content_src/timeseries.py` reports **98 items, 43 code items checked, 0 errors, 0 warnings** (timeseries: 25 items, 13 code).

## Summary

| | before | after |
|---|---|---|
| items | 19 | 25 (limit 15-25) |
| code | 10 (53%) | 13 (52%) |
| recall | 7 | 8 |
| math | 1 | 2 |
| intuition | 1 | 1 |
| puzzle | 0 | 1 |

- All 19 existing items kept with ids unchanged; none removed (no item scored below 18 and no in-track duplicate fell to N <= 2). 6 added, scoring 21-23/25.
- No factual errors found in kept items. Changes to kept items are concept relabels only.
- All 3 new code items were mutation-tested: 11 planted bugs, all caught (one weak test was found and replaced; see below).

## Counts by concept

| concept | before | after | added | relabelled |
|---|---|---|---|---|
| Point metrics | 2 | 2 | | |
| Probabilistic forecasting | 3 | 4 | ts-backtransform-bias | |
| Classical models | 5 | 5 | ts-hstep-variance | ts-exp-smoothing moved out |
| Decomposition & state space (new) | - | 3 | ts-kalman-local-level, ts-classical-decomposition | ts-exp-smoothing |
| Evaluation | 2 | 2 | | |
| Deep & foundation models (was "Foundation models") | 4 | 4 | ts-deep-forecasters | ts-chronos-tokenize, ts-foundation-models, ts-invent-chronos; ts-global-vs-local moved out |
| Forecasting at scale (new) | - | 2 | ts-hierarchical-reconcile | ts-global-vs-local |
| Binary forecasts | 3 | 3 | | |

## Sources used

| # | source | what it gave |
|---|---|---|
| F1 | FPP3 5.6, Forecasting using transformations https://otexts.com/fpp3/ftransformations.html | back-transformed forecast is the median; bias-adjusted mean formulas |
| F2 | FPP3 5.5, Prediction intervals https://otexts.com/fpp3/prediction-intervals.html | h-step sigma for mean, naive, seasonal naive and drift methods; bootstrapped intervals |
| F3 | FPP3 11.3, Forecast reconciliation https://otexts.com/fpp3/reconciliation.html | S and G matrices, OLS / WLS (variance and structural) / MinT, the trace objective and SGS = S |
| F4 | FPP3 3.4, Classical decomposition https://otexts.com/fpp3/classical-decomposition.html | the exact steps (2xm-MA, zero-sum seasonal indices) and its four known weaknesses |
| F5 | FPP3 ch. 5 exercises (via community solution indexes, e.g. https://rstudio-pubs-static.s3.amazonaws.com/867976_bddc9325f6c441c796c29f9e426fb935.html) | benchmark-method choice, residual diagnostics (already covered) |
| F6 | techinterview.org, Time-series analysis for quant interviews https://www.techinterview.org/post/3233474580/time-series-analysis-quant-interviews/ | 10 probes (ACF/PACF identification, ADF/KPSS, returns vs prices, GARCH, backtest red flags); search snippets also flagged Kalman filters as a quant interview topic |
| F7 | Zeng et al., "Are Transformers Effective for Time Series Forecasting?" https://arxiv.org/abs/2205.13504 | DLinear claims (abstract checked) |
| F8 | Nie et al., PatchTST https://arxiv.org/abs/2211.14730 | patching and channel independence (abstract checked) |
| F9 | Devinterview time-series questions https://github.com/devinterview-io/time-series-interview-questions and other prep lists from search | relevance only (lag features, drift, system design) |
| F10 | FPP3 ch. 8, Exponential smoothing (state-space form) https://otexts.com/fpp3/ets.html | state-space framing for the Kalman item |

All new link chips point at FPP3 pages, arXiv abs pages or Wikipedia, and each resolved (HTTP 200).

## Judge: existing items

| id | type | R | D | C | N | K | total | decision |
|---|---|---|---|---|---|---|---|---|
| ts-point-metrics | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| ts-seasonal-naive-mase | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| ts-pinball-wql | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| ts-crps-ensemble | code | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| ts-exp-smoothing | code | 4 | 3 | 5 | 4 | 5 | 21 | keep, relabelled |
| ts-acf | code | 4 | 2 | 5 | 4 | 5 | 20 | keep |
| ts-ar-fit | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| ts-rolling-origin | code | 5 | 2 | 5 | 4 | 5 | 21 | keep |
| ts-chronos-tokenize | code | 4 | 3 | 5 | 4 | 4 | 20 | keep, relabelled |
| ts-brier-ece | code | 4 | 2 | 5 | 3 | 5 | 19 | keep (cross-track note) |
| ts-stationarity-differencing | recall | 5 | 3 | 4 | 4 | 5 | 21 | keep |
| ts-arima-components | recall | 4 | 3 | 4 | 4 | 5 | 20 | keep |
| ts-calibration-pit | recall | 4 | 4 | 4 | 4 | 5 | 21 | keep |
| ts-global-vs-local | recall | 4 | 4 | 4 | 4 | 4 | 20 | keep, relabelled |
| ts-foundation-models | recall | 4 | 4 | 4 | 4 | 4 | 20 | keep, relabelled |
| ts-evaluation-pitfalls | recall | 5 | 4 | 4 | 4 | 5 | 22 | keep |
| ts-proper-scoring-rules | recall | 4 | 4 | 4 | 3 | 5 | 20 | keep |
| ts-brier-proper-proof | math | 4 | 3 | 5 | 3 | 5 | 20 | keep (proof twin of the recall item) |
| ts-invent-chronos | intuition | 3 | 4 | 4 | 3 | 4 | 18 | keep, relabelled (design twin of ts-chronos-tokenize; its "what it gives up" list repeats that answer, N=3) |

Pairs kept on purpose: ts-chronos-tokenize / ts-invent-chronos / ts-foundation-models (implement, invent, compare); ts-proper-scoring-rules / ts-brier-proper-proof; ts-exp-smoothing / ts-kalman-local-level (SES is the steady-state Kalman filter of the local level model; the new answer makes that link explicit).

## Judge: web candidates (33 collected, 6 added)

| # | candidate (restated) | source | R | D | C | N | K | total | verdict |
|---|---|---|---|---|---|---|---|---|---|
| T01 | Choose naive, seasonal naive or drift for each series | F5 | 3 | 2 | 3 | 2 | 4 | 14 | dup ts-seasonal-naive-mase |
| T02 | Residual diagnostics: zero mean, uncorrelated, Ljung-Box | F5 | 4 | 3 | 4 | 2 | 5 | 18 | dup ts-acf |
| T03 | Back-transformed forecast is the median; bias-adjusted mean | F1 | 4 | 4 | 5 | 5 | 5 | 23 | **add** ts-backtransform-bias |
| T04 | Choosing the Box-Cox lambda (Guerrero) | F1 | 2 | 2 | 4 | 3 | 4 | 15 | reject |
| T05 | h-step sigma for the benchmark methods | F2 | 4 | 3 | 5 | 4 | 5 | 21 | merged into T06 |
| T06 | AR(1) h-step forecast and error variance; limits | F2 + standard | 4 | 4 | 5 | 5 | 5 | 23 | **add** ts-hstep-variance |
| T07 | Bootstrapped residual intervals | F2 | 3 | 3 | 4 | 4 | 4 | 18 | folded into T06 answer |
| T08 | Reconciliation: bottom-up, OLS, WLS, MinT | F3 | 3 | 4 | 5 | 5 | 5 | 22 | **add** ts-hierarchical-reconcile |
| T09 | Bottom-up vs top-down vs middle-out | F3 | 3 | 3 | 4 | 3 | 4 | 17 | folded into T08 answer |
| T10 | Classical decomposition with a 2xm-MA | F4 | 3 | 3 | 5 | 5 | 5 | 21 | **add** ts-classical-decomposition |
| T11 | Why STL beats classical decomposition | F4 | 3 | 3 | 4 | 3 | 4 | 17 | folded into T10 answer |
| T12 | Seasonal strength measure | FPP3 4.3 | 2 | 2 | 4 | 3 | 5 | 16 | folded into T10 answer |
| T13 | Holt-Winters additive vs multiplicative | F10 | 3 | 3 | 4 | 2 | 5 | 17 | dup ts-exp-smoothing |
| T14 | ETS state space and AIC selection | F10 | 3 | 3 | 4 | 2 | 4 | 16 | dup |
| T15 | Kalman filter for the local level model; SES equivalence | F6, F10 | 4 | 4 | 5 | 5 | 5 | 23 | **add** ts-kalman-local-level |
| T16 | Read ACF/PACF to pick AR vs MA | F6 | 5 | 2 | 4 | 1 | 5 | 17 | dup ts-arima-components |
| T17 | ADF and KPSS | F6 | 5 | 2 | 4 | 1 | 5 | 17 | dup ts-stationarity-differencing |
| T18 | Why model returns rather than prices | F6 | 3 | 2 | 4 | 3 | 5 | 17 | reject (quant-specific) |
| T19 | Volatility: EWMA, GARCH(1,1) | F6 | 3 | 4 | 4 | 5 | 4 | 20 | not added (size cap; quant-specific) |
| T20 | Red flags in a backtest with Sharpe 3 | F6 | 3 | 3 | 3 | 2 | 4 | 15 | dup ts-evaluation-pitfalls |
| T21 | ML vs classical models on low signal-to-noise data | F6 | 3 | 3 | 3 | 3 | 3 | 15 | reject |
| T22 | Why DLinear beat forecasting transformers | F7 | 4 | 4 | 4 | 5 | 4 | 21 | **add** ts-deep-forecasters |
| T23 | PatchTST: patching, channel independence | F8 | 4 | 4 | 4 | 4 | 4 | 20 | merged into T22 |
| T24 | iTransformer (variates as tokens) | - | 3 | 3 | 4 | 3 | 4 | 17 | folded into T22 answer |
| T25 | Lag and rolling-window features for gradient boosting | F9 | 4 | 3 | 3 | 3 | 4 | 17 | reject (covered by ts-global-vs-local, ts-rolling-origin) |
| T26 | Monitoring forecast drift in production | F9 | 3 | 3 | 3 | 3 | 4 | 16 | reject |
| T27 | Design a sales-forecasting system | F9 | 4 | 3 | 2 | 3 | 3 | 15 | reject (too open) |
| T28 | Croston's method for intermittent demand | M5 context | 3 | 3 | 5 | 5 | 5 | 21 | not added (size cap) |
| T29 | Diebold-Mariano test for comparing forecasts | - | 3 | 4 | 4 | 5 | 4 | 20 | not added (size cap) |
| T30 | Granger causality | - | 3 | 3 | 4 | 5 | 4 | 19 | not added (size cap) |
| T31 | Forecast combinations (M4 lesson) | M4 | 3 | 3 | 4 | 3 | 4 | 17 | reject |
| T32 | Conformal prediction intervals for time series | - | 4 | 4 | 4 | 4 | 4 | 20 | xtrack (bayes owns conformal) |
| T33 | Prophet | F9 | 2 | 2 | 3 | 4 | 4 | 15 | reject |

The file is at its size limit (25), so Croston (21), Diebold-Mariano (20), GARCH (20) and Granger causality (19) were left out. Croston is the best next addition.

## Removed items

None.

## Merged items

| from | into | what moved |
|---|---|---|
| T05, T07 | ts-hstep-variance | benchmark-method sigma_h table (naive, seasonal naive, drift) and bootstrapped intervals |
| T09 | ts-hierarchical-reconcile | bottom-up's weakness vs projection methods |
| T11, T12 | ts-classical-decomposition | STL vs classical, seasonal strength |
| T23, T24 | ts-deep-forecasters | PatchTST and iTransformer |

## Added items

| id | type | concept | source | score |
|---|---|---|---|---|
| ts-kalman-local-level | code | Decomposition & state space | https://otexts.com/fpp3/ets.html | 23 |
| ts-hstep-variance | math | Classical models | https://otexts.com/fpp3/prediction-intervals.html | 23 |
| ts-backtransform-bias | puzzle | Probabilistic forecasting | https://otexts.com/fpp3/ftransformations.html | 23 |
| ts-hierarchical-reconcile | code | Forecasting at scale | https://otexts.com/fpp3/reconciliation.html | 22 |
| ts-classical-decomposition | code | Decomposition & state space | https://otexts.com/fpp3/classical-decomposition.html | 21 |
| ts-deep-forecasters | recall | Deep & foundation models | https://arxiv.org/abs/2205.13504 | 21 |

**Code-item tests** (2 visible and 3-4 hidden each). Expected values come from independent computations:
- ts-kalman-local-level: batch Gaussian conditioning (build the joint covariance of the levels and observations, condition on the non-missing observations, no recursion); the closed-form steady-state variance; a diffuse-prior check.
- ts-classical-decomposition: series built from an exact linear trend plus a zero-sum pattern (recovery must be exact), and a `np.convolve`-based reference for noisy series.
- ts-hierarchical-reconcile: hand-solved 3-node hierarchy; a 7-node hierarchy checked by whitened least squares (Cholesky of W, `lstsq`), which avoids the normal-equation formula; coherent inputs must come back unchanged under every method.

**Planted bugs** (all caught):

| item | planted bug | failing tests |
|---|---|---|
| ts-kalman-local-level | var_eta added before the first update | 0, 1, 2 |
| | gain without the observation variance | 0, 1, 2, 3 |
| | missing values not skipped (nan propagates) | 1, 2 |
| | variance not shrunk by the update | 0, 1, 2, 3 |
| ts-classical-decomposition | plain m-MA for even m | 1, 2, 4 |
| | no zero-sum normalization of the seasonal indices | 2, 3 |
| | seasons aligned to the first trend value instead of t mod m | 0-4 |
| ts-hierarchical-reconcile | bottom-up takes the top rows | 0, 4 |
| | WLS uses Lambda instead of its inverse | 2, 3 |
| | MinT uses W instead of its inverse | 3, 5 |
| | returns only the bottom level | 1-5 |

The mutation run found two test problems, both fixed before merge:
1. The zero-sum-normalization bug was at first not caught. When n is a whole number of seasonal periods, the raw seasonal averages already sum to zero, so the bug changes nothing. The two hidden cases now use series of 13 and 11 points.
2. The first hand-built MinT covariance was not symmetric. The test's Cholesky reference silently used only its lower triangle, so the reference and the solution disagreed. The covariance is now symmetric and positive definite (minimum eigenvalue 1.5), and the expected values were recomputed.

## Edited kept items

| id | change |
|---|---|
| ts-exp-smoothing | concept "Classical models" -> "Decomposition & state space" (sits with its Kalman counterpart) |
| ts-global-vs-local | concept "Foundation models" -> "Forecasting at scale" (sits with reconciliation) |
| ts-chronos-tokenize, ts-foundation-models, ts-invent-chronos | concept "Foundation models" -> "Deep & foundation models" |

Ids, wording and answers of kept items are unchanged. Fact checks found no errors: TimesFM 32/128 patches and MSE training, the Moirai mixture components, the Chronos [-15, 15] range, the N(0,1) CRPS value 0.2337, the SES / ARIMA(0,1,1) equivalence alpha = 1 + theta, and the over-differencing lag-1 ACF of -0.5.

## Concepts that were missing (now filled)

- **Decomposition** (FPP3 ch. 3): none. Now ts-classical-decomposition.
- **State-space models / Kalman filter**: none. Now ts-kalman-local-level (with missing data and the SES link).
- **Prediction-interval math**: intervals were mentioned but never derived. Now ts-hstep-variance.
- **Transformations and back-transform bias**: none. Now ts-backtransform-bias (first puzzle in the track).
- **Hierarchical forecasting**: none. Now ts-hierarchical-reconcile.
- **Deep forecasters beyond foundation models** (DLinear, PatchTST): none. Now ts-deep-forecasters.
- Still missing, by size limit: intermittent demand (Croston), forecast-comparison tests (Diebold-Mariano), volatility models.

## Cross-track duplicates

- **ml**: ts-brier-ece, ts-proper-scoring-rules and ts-calibration-pit overlap ml-calibration-platt-isotonic and ml-log-loss-clipping (reliability, ECE, proper scores). ml owns classifier calibration; the ts items are about forecasts (binary event questions, PIT for predictive distributions), so they were kept. The ml pass should avoid adding forecast-specific scoring.
- **bayes**: T32 (conformal intervals for time series) belongs to bayes (bay-split-conformal, bay-conformal-guarantee).
- **causal** (mine): Granger causality (T30) would sit between the two tracks; not added in either.
