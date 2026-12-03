# Time series & forecasting track: baselines, metrics, probabilistic scoring, classical models,
# backtesting, foundation-model tokenization, and forecast evaluation for binary questions.

ITEMS = [
    # ------------------------------------------------------------------ code
    {
        "id": "ts-point-metrics",
        "type": "code",
        "track": "timeseries",
        "concept": "Point metrics",
        "title": "MAE, RMSE, MAPE, sMAPE",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `point_metrics(y, yhat)` for 1-D arrays of actuals and forecasts. Return a dict:

- `"mae"`: $\frac1n\sum|y-\hat y|$
- `"rmse"`: $\sqrt{\frac1n\sum(y-\hat y)^2}$
- `"mape"`: $\frac{100}{n}\sum\frac{|y-\hat y|}{|y|}$; if any $y = 0$ return `float("inf")`
- `"smape"`: $\frac{200}{n}\sum\frac{|y-\hat y|}{|y|+|\hat y|}$, where a term with $|y|+|\hat y| = 0$ counts as 0

All values are floats (percent units for MAPE/sMAPE).

**Example**
```
point_metrics(np.array([100., 200.]), np.array([110., 180.]))
  -> {"mae": 15.0, "rmse": 15.8114, "mape": 10.0, "smape": 10.0251}
```""",
        "starter": "def point_metrics(y, yhat):\n    import numpy as np\n    pass\n",
        "solution": "def point_metrics(y, yhat):\n    import numpy as np\n    y = np.asarray(y, dtype=float)\n    f = np.asarray(yhat, dtype=float)\n    e = np.abs(y - f)\n    mape = float('inf') if np.any(y == 0) else float(100.0 * np.mean(e / np.abs(y)))\n    den = np.abs(y) + np.abs(f)\n    sm = np.divide(e, den, out=np.zeros_like(e), where=den > 0)\n    return {\"mae\": float(e.mean()), \"rmse\": float(np.sqrt(np.mean(e ** 2))),\n            \"mape\": mape, \"smape\": float(200.0 * sm.mean())}\n",
        "tests": [
            {"call": "point_metrics(np.array([100., 200.]), np.array([110., 180.]))", "expect": "{'mae': 15.0, 'rmse': 15.811388300841896, 'mape': 10.0, 'smape': 10.025062656641603}"},
            {"call": "[point_metrics(np.array([100.]), np.array([f]))['smape'] for f in (150., 50.)]", "expect": "[40.0, 66.66666666666667]"},
            {"call": "[point_metrics(np.array([100.]), np.array([f]))['mape'] for f in (150., 50.)]", "expect": "[50.0, 50.0]", "hidden": True},
            {"call": "point_metrics(np.array([0., 1.]), np.array([0., 2.]))", "expect": "{'mae': 0.5, 'rmse': np.sqrt(0.5), 'mape': float('inf'), 'smape': 100.0 / 3}", "hidden": True},
            {"call": "point_metrics(np.array([-2., 4., 1.]), np.array([-1., 4., 3.]))", "expect": "{'mae': 1.0, 'rmse': np.sqrt(5. / 3), 'mape': 100. * (0.5 + 0 + 2.) / 3, 'smape': 200. * (1. / 3 + 0 + 0.5) / 3}", "hidden": True},
        ],
        "answer": r"""MAE is minimized by the **median** of the predictive distribution, RMSE by the **mean**: choose the metric that matches the point forecast you report (a median forecast scored by RMSE is penalized for being the wrong functional, not for being bad). RMSE is dominated by large errors and both are scale-dependent, so they cannot be averaged across series of different scales.

MAPE is undefined at $y=0$, explodes near 0 (intermittent demand), and is asymmetric in the sense that under-forecasts are bounded at 100% while over-forecasts are unbounded, so minimizing it biases forecasts low. sMAPE was meant to fix that but is asymmetric the other way (same absolute error of 50 costs 40 when over-forecasting, 66.7 when under-forecasting), is bounded by 200, and is unstable when both values are near 0. Prefer scaled metrics (MASE, scaled CRPS / weighted quantile loss) for cross-series aggregation.""",
    },
    {
        "id": "ts-seasonal-naive-mase",
        "type": "code",
        "track": "timeseries",
        "concept": "Point metrics",
        "title": "Seasonal-naive forecast and MASE",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement two functions.

1. `seasonal_naive(y, m, h)`: forecast the next `h` values by repeating the last observed season: $\hat y_{T+k} = y_{T+k-m\lceil k/m\rceil}$. With $m=1$ this is the naive (last value) forecast. Return an array of length `h`. Assume `len(y) >= m`.
2. `mase(y_train, y_test, y_pred, m=1)`: mean absolute error on the test window divided by the in-sample MAE of the one-step seasonal-naive forecast on the training data:
$$\text{MASE} = \frac{\frac1h\sum_{k}|y_{T+k}-\hat y_{T+k}|}{\frac{1}{T-m}\sum_{t=m+1}^{T}|y_t - y_{t-m}|}.$$

**Example**
```
seasonal_naive(np.array([1., 2., 3., 4., 5., 6.]), 3, 4)   -> array([4., 5., 6., 4.])
mase(np.array([10., 20., 30., 12., 22., 32.]), np.array([14., 24.]), np.array([12., 22.]), m=3)  -> 1.0
```""",
        "starter": "def seasonal_naive(y, m, h):\n    import numpy as np\n    pass\n\n\ndef mase(y_train, y_test, y_pred, m=1):\n    import numpy as np\n    pass\n",
        "solution": "def seasonal_naive(y, m, h):\n    import numpy as np\n    y = np.asarray(y, dtype=float)\n    last = y[len(y) - m:]\n    return last[np.arange(h) % m]\n\n\ndef mase(y_train, y_test, y_pred, m=1):\n    import numpy as np\n    y_train = np.asarray(y_train, dtype=float)\n    scale = np.mean(np.abs(y_train[m:] - y_train[:-m]))\n    return float(np.mean(np.abs(np.asarray(y_test, dtype=float) - np.asarray(y_pred, dtype=float))) / scale)\n",
        "tests": [
            {"call": "seasonal_naive(np.array([1., 2., 3., 4., 5., 6.]), 3, 4)", "expect": "np.array([4., 5., 6., 4.])"},
            {"call": "mase(np.array([10., 20., 30., 12., 22., 32.]), np.array([14., 24.]), np.array([12., 22.]), m=3)", "expect": "1.0"},
            {"call": "seasonal_naive(np.array([5., 7., 9.]), 1, 3)", "expect": "np.array([9., 9., 9.])", "hidden": True},
            {"call": "mase(np.array([1., 2., 3., 4., 5., 6.]), np.array([7., 8.]), np.array([6., 6.]))", "expect": "1.5", "hidden": True},
            {"call": "seasonal_naive(np.array([0., 1., 2., 3., 4., 5., 6.]), 2, 5)", "expect": "np.array([5., 6., 5., 6., 5.])", "hidden": True},
            {"call": "(lambda y: mase(y, y[4:], y[:-4], m=4))(np.cumsum(np.random.randn(50)))", "check": "abs(out - 1.0) < 1e-12", "hidden": True},
        ],
        "answer": r"""Index arithmetic: the last season is `y[-m:]`; step $k$ (0-based) uses `last[k % m]`. Cost $O(h)$.

MASE (Hyndman and Koehler 2006) divides by the **in-sample** one-step (seasonal) naive MAE, so it is scale-free, defined even with zeros (unless the training series is constant), symmetric in over/under errors, and interpretable: below 1 means better than the in-sample naive benchmark's one-step error. Note the test forecast is multi-step while the scale is one-step, so even a good model can exceed 1 at long horizons.

Pitfalls: computing the scale on the test window (leakage, and it changes the meaning); using $m=1$ scaling for strongly seasonal data (inflated denominators make everything look good); averaging MASE across series is fine since it is scaled, but a few near-constant training series (tiny denominators) can dominate the mean, so look at medians or geometric means of ratios. Seasonal naive is the baseline every forecasting result must beat; benchmark leaderboards typically report scores relative to it.""",
    },
    {
        "id": "ts-pinball-wql",
        "type": "code",
        "track": "timeseries",
        "concept": "Probabilistic forecasting",
        "title": "Pinball loss and weighted quantile loss",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `quantile_loss(y, Q, taus)` returning a tuple `(pinball, wql)`.

- `y`: shape `(n,)` actuals. `Q`: shape `(n, K)` quantile forecasts, column $k$ for level $\tau_k$. `taus`: shape `(K,)`.
- Pinball loss with $u = y - q$: $\rho_\tau(u) = \max(\tau u,\,(\tau-1)u)$.
- `pinball`: array `(K,)`, the mean over the $n$ points of $\rho_{\tau_k}$.
- `wql`: the weighted quantile loss averaged over levels: $\frac1K\sum_k \frac{2\sum_t\rho_{\tau_k}(y_t - q_{t,k})}{\sum_t|y_t|}$ (a float).

**Example**
```
quantile_loss(np.array([10.]), np.array([[8., 10., 13.]]), np.array([0.1, 0.5, 0.9]))
  -> (array([0.2, 0. , 0.3]), 0.0333...)
```""",
        "starter": "def quantile_loss(y, Q, taus):\n    import numpy as np\n    pass\n",
        "solution": "def quantile_loss(y, Q, taus):\n    import numpy as np\n    y = np.asarray(y, dtype=float)\n    Q = np.asarray(Q, dtype=float)\n    taus = np.asarray(taus, dtype=float)\n    u = y[:, None] - Q\n    rho = np.maximum(taus * u, (taus - 1.0) * u)\n    pinball = rho.mean(axis=0)\n    wql = float(np.mean(2.0 * rho.sum(axis=0) / np.abs(y).sum()))\n    return pinball, wql\n",
        "tests": [
            {"call": "quantile_loss(np.array([10.]), np.array([[8., 10., 13.]]), np.array([0.1, 0.5, 0.9]))", "expect": "(np.array([0.2, 0., 0.3]), 1. / 30)"},
            {"call": "quantile_loss(np.array([10., 20., 0.]), np.array([[8., 10., 13.], [15., 22., 25.], [-1., 0., 2.]]), np.array([0.1, 0.5, 0.9]))", "expect": "(np.array([0.26666666666666666, 0.3333333333333333, 0.33333333333333326]), 0.062222222222222213)"},
            {"call": "(lambda y, q: (quantile_loss(y, q[:, None], np.array([0.5]))[0][0], 0.5 * np.mean(np.abs(y - q))))(np.random.randn(30), np.random.randn(30))", "check": "abs(out[0] - out[1]) < 1e-12", "hidden": True},
            {"call": "quantile_loss(np.array([5.]), np.array([[7.]]), np.array([0.9]))", "expect": "(np.array([0.2]), 0.08)", "hidden": True},
            {"call": "quantile_loss(np.array([5.]), np.array([[3.]]), np.array([0.9]))", "expect": "(np.array([1.8]), 0.72)", "hidden": True},
        ],
        "answer": r"""Broadcast $u = y[:,\text{None}] - Q$ against `taus`; $\max(\tau u, (\tau-1)u)$ handles both signs. Under-predicting a high quantile costs $\tau|u|$, over-predicting costs $(1-\tau)|u|$, so the expected loss is minimized exactly at the $\tau$-quantile of the predictive distribution: it is a proper scoring rule for quantiles. At $\tau = 0.5$ it is half the absolute error.

Link to CRPS: $\mathrm{CRPS}(F,y) = 2\int_0^1\rho_\tau\big(y - F^{-1}(\tau)\big)\,d\tau$, so averaging $2\rho$ over a grid of levels (Chronos and the GluonTS ecosystem use 0.1, ..., 0.9) approximates CRPS. Dividing by $\sum|y|$ makes it scale-free per series/dataset (WQL); it is undefined when all actuals are 0.

Pitfalls: crossing quantiles (q0.9 < q0.5) are not penalized by the loss itself; sort or enforce monotonicity. The grid ignores tails beyond 0.1/0.9, so WQL says little about extreme-event calibration.""",
    },
    {
        "id": "ts-crps-ensemble",
        "type": "code",
        "track": "timeseries",
        "concept": "Probabilistic forecasting",
        "title": "Sample-based CRPS (energy form, standard and fair)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Given $m$ samples $x_1..x_m$ from a forecast distribution and an observation $y$, implement `crps_ensemble(samples, y, fair=False)` using the energy form
$$\mathrm{CRPS} = \frac1m\sum_i|x_i - y| \;-\; \frac{1}{2D}\sum_{i}\sum_{j}|x_i - x_j|,$$
with $D = m^2$ by default and $D = m(m-1)$ when `fair=True` (requires $m\ge2$).

`samples`: 1-D array; `y`: float. Return a float. Aim for $O(m\log m)$ (a sort) rather than an $m\times m$ matrix, though both pass.

**Example**
```
crps_ensemble(np.array([0., 2.]), 1.0)             -> 0.5
crps_ensemble(np.array([0., 2.]), 1.0, fair=True)  -> 0.0
crps_ensemble(np.array([3.]), 1.0)                 -> 2.0     # point forecast: CRPS = absolute error
```""",
        "starter": "def crps_ensemble(samples, y, fair=False):\n    import numpy as np\n    pass\n",
        "solution": "def crps_ensemble(samples, y, fair=False):\n    import numpy as np\n    x = np.sort(np.asarray(samples, dtype=float))\n    m = x.size\n    term1 = np.mean(np.abs(x - y))\n    k = np.arange(1, m + 1)\n    pair_sum = 2.0 * np.sum((2 * k - m - 1) * x)   # sum over all ordered pairs |x_i - x_j|\n    D = m * (m - 1) if fair else m * m\n    return float(term1 - 0.5 * pair_sum / D)\n",
        "tests": [
            {"call": "crps_ensemble(np.array([0., 2.]), 1.0)", "expect": "0.5"},
            {"call": "crps_ensemble(np.array([3.]), 1.0)", "expect": "2.0"},
            {"call": "crps_ensemble(np.array([0., 2.]), 1.0, fair=True)", "expect": "0.0"},
            {"call": "crps_ensemble(np.array([1., 4., 2., 7.]), 3.0)", "expect": "0.75", "hidden": True},
            {"call": "crps_ensemble(np.array([1., 4., 2., 7.]), 3.0, fair=True)", "expect": "1. / 3", "hidden": True},
            {"call": "crps_ensemble(np.random.randn(2000), 0.0)", "check": "abs(out - 0.23369497725510913) < 0.02", "hidden": True},
            {"call": "(lambda s, y: (crps_ensemble(s, y), np.mean(np.abs(s - y)) - 0.5 * np.mean(np.abs(s[:, None] - s[None, :]))))(np.random.randn(37) * 3 + 1, 0.7)", "check": "abs(out[0] - out[1]) < 1e-10", "hidden": True},
        ],
        "answer": r"""The energy form follows from $\mathrm{CRPS}(F,y) = \int(F(z) - \mathbb 1\{y\le z\})^2dz = \mathbb E|X-y| - \tfrac12\mathbb E|X-X'|$ with $X, X'\sim F$ independent. The first term rewards accuracy; the second rewards spread, so CRPS trades sharpness against calibration and is strictly proper. With one sample it reduces to absolute error, which is why CRPS is "MAE for distributions" and shares its units.

Sort trick: for sorted $x_{(1)}\le\dots\le x_{(m)}$, $\sum_{i,j}|x_i - x_j| = 2\sum_k(2k-m-1)x_{(k)}$, giving $O(m\log m)$ time and $O(m)$ memory instead of an $m^2$ matrix.

$D = m^2$ gives the exact CRPS of the empirical distribution of the samples, which is biased upward as an estimate of the CRPS of the underlying forecast (the $i=j$ zero terms shrink the spread term). The fair version with $m(m-1)$ is unbiased for the true $F$, so it does not penalize small ensembles; use it when comparing ensembles of different sizes. For $\mathcal N(0,1)$ at $y=0$ the exact value is $2\varphi(0) - 1/\sqrt\pi \approx 0.2337$.""",
    },
    {
        "id": "ts-exp-smoothing",
        "type": "code",
        "track": "timeseries",
        "concept": "Decomposition & state space",
        "title": "Simple exponential smoothing and Holt's (damped) trend",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `holt_forecast(y, alpha, beta=None, h=1, phi=1.0)` returning an array of `h` forecasts made after seeing all of `y`.

**SES** (`beta is None`): $\ell_0 = y_0$; for $t = 1..n-1$: $\ell_t = \alpha y_t + (1-\alpha)\ell_{t-1}$. Every horizon forecasts $\ell_{n-1}$.

**Holt / damped trend** (`beta` given, `len(y) >= 2`): $\ell_0 = y_0$, $b_0 = y_1 - y_0$; for $t = 1..n-1$:
$$\ell_t = \alpha y_t + (1-\alpha)(\ell_{t-1} + \phi b_{t-1}),\qquad b_t = \beta(\ell_t - \ell_{t-1}) + (1-\beta)\phi b_{t-1}.$$
Forecast $k$ steps ahead: $\hat y = \ell_{n-1} + (\phi + \phi^2 + \dots + \phi^k)\,b_{n-1}$. With $\phi = 1$ this is Holt's linear trend.

**Example**
```
holt_forecast(np.array([1., 2., 3.]), 0.5, h=2)            -> array([2.25, 2.25])
holt_forecast(np.array([1., 3., 5., 7.]), 0.3, 0.2, h=3)   -> array([ 9., 11., 13.])
```""",
        "starter": "def holt_forecast(y, alpha, beta=None, h=1, phi=1.0):\n    import numpy as np\n    pass\n",
        "solution": "def holt_forecast(y, alpha, beta=None, h=1, phi=1.0):\n    import numpy as np\n    y = np.asarray(y, dtype=float)\n    if beta is None:\n        l = y[0]\n        for v in y[1:]:\n            l = alpha * v + (1 - alpha) * l\n        return np.full(h, l)\n    l, b = y[0], y[1] - y[0]\n    for v in y[1:]:\n        l_new = alpha * v + (1 - alpha) * (l + phi * b)\n        b = beta * (l_new - l) + (1 - beta) * phi * b\n        l = l_new\n    damp = np.cumsum(phi ** np.arange(1, h + 1))\n    return l + damp * b\n",
        "tests": [
            {"call": "holt_forecast(np.array([1., 2., 3.]), 0.5, h=2)", "expect": "np.array([2.25, 2.25])"},
            {"call": "holt_forecast(np.array([1., 3., 5., 7.]), 0.3, 0.2, h=3)", "expect": "np.array([9., 11., 13.])"},
            {"call": "holt_forecast(np.array([3., 5., 4., 6., 5.]), 0.3, h=1)", "expect": "np.array([4.5828])", "hidden": True},
            {"call": "holt_forecast(np.array([1., 2., 4., 8.]), 0.5, 0.5, h=2)", "expect": "np.array([8.4375, 10.5])", "hidden": True},
            {"call": "holt_forecast(np.array([1., 3., 5., 7.]), 0.3, 0.2, h=3, phi=0.5)", "expect": "np.array([5.028487, 5.1588455, 5.22402475])", "hidden": True},
            {"call": "holt_forecast(np.array([4., 9., 2., 7.]), 1.0, h=3)", "expect": "np.array([7., 7., 7.])", "hidden": True},
        ],
        "answer": r"""SES is an exponentially weighted average: $\ell_{n-1} = \sum_{j\ge0}\alpha(1-\alpha)^jy_{n-1-j}$ (plus a decaying initial term). $\alpha\to1$ gives the naive forecast, $\alpha\to0$ the long-run mean. Its forecasts are flat. SES is the optimal forecast for an ARIMA(0,1,1) (local level) process, with $\alpha = 1 + \theta$.

Holt adds a smoothed slope, so forecasts extrapolate linearly; on an exactly linear series any $\alpha, \beta$ reproduce it. Linear extrapolation over long horizons tends to overshoot, so the damped version multiplies the trend by $\phi<1$ each step: forecasts approach the asymptote $\ell + \frac{\phi}{1-\phi}b$. Damped trend is a famously strong default in forecasting competitions.

In practice $\alpha, \beta, \phi$ and the initial states are fit by minimizing one-step squared errors (or by MLE in the ETS state-space form, which also gives prediction intervals and AIC selection across error/trend/season types). Pitfalls: initialization matters for short series; update order (compute the new level before the slope, and use the old level in the slope update).""",
    },
    {
        "id": "ts-acf",
        "type": "code",
        "track": "timeseries",
        "concept": "Classical models",
        "title": "Sample autocorrelation function",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `acf(y, max_lag)` returning the sample autocorrelations $r_0..r_{K}$ (length `max_lag + 1`) with the standard estimator
$$r_k = \frac{\sum_{t=k}^{n-1}(y_t-\bar y)(y_{t-k}-\bar y)}{\sum_{t=0}^{n-1}(y_t-\bar y)^2}.$$

Note the denominator uses all $n$ terms for every lag (do **not** compute a per-lag Pearson correlation). Assume a non-constant series and `max_lag < len(y)`.

**Example**
```
acf(np.array([1., 2., 3., 4., 5.]), 3)  -> array([ 1. ,  0.4, -0.1, -0.4])
```""",
        "starter": "def acf(y, max_lag):\n    import numpy as np\n    pass\n",
        "solution": "def acf(y, max_lag):\n    import numpy as np\n    d = np.asarray(y, dtype=float)\n    d = d - d.mean()\n    den = np.dot(d, d)\n    n = d.size\n    return np.array([np.dot(d[k:], d[:n - k]) / den for k in range(max_lag + 1)])\n",
        "tests": [
            {"call": "acf(np.array([1., 2., 3., 4., 5.]), 3)", "expect": "np.array([1., 0.4, -0.1, -0.4])"},
            {"call": "acf(np.array([1., -1., 1., -1.]), 2)", "expect": "np.array([1., -0.75, 0.5])"},
            {"call": "acf(np.random.randn(5000), 3)[1:]", "check": "bool(np.all(np.abs(out) < 4 / np.sqrt(5000)))", "hidden": True},
            {"call": "(lambda e: acf(np.convolve(e, [1., 0.8])[:-1], 3))(np.random.randn(20000))", "check": "abs(out[1] - 0.8 / 1.64) < 0.03 and abs(out[2]) < 0.03 and abs(out[3]) < 0.03", "hidden": True},
            {"call": "acf(np.array([2., 0., 2., 0., 2., 0.]), 4)", "expect": "np.array([1., -5/6, 4/6, -3/6, 2/6])", "hidden": True},
        ],
        "answer": r"""Demean once, then dot products of the series with its lagged self, all divided by the lag-0 sum. $O(nK)$, or $O(n\log n)$ via FFT for all lags.

Why the full-$n$ denominator: it shrinks long lags toward 0 (biased) but guarantees the autocorrelation matrix is positive semi-definite, which Yule-Walker estimation and spectral estimates need; per-lag Pearson correlations can give an invalid (non-PSD) sequence.

Reading it: under white noise $r_k\approx\mathcal N(0, 1/n)$, so $\pm 1.96/\sqrt n$ bands; the Ljung-Box statistic $Q = n(n+2)\sum_{k=1}^h r_k^2/(n-k)$ tests residual whiteness ($\chi^2$ with $h$ minus number of fitted parameters degrees of freedom). An MA($q$) process has ACF cutting off after lag $q$ (MA(1) with $\theta = 0.8$: $r_1 = \theta/(1+\theta^2)\approx 0.49$); AR processes decay geometrically and are identified by the PACF instead. Slow linear decay from near 1 suggests a unit root: difference first. Spikes at lag $m$ show seasonality.""",
    },
    {
        "id": "ts-ar-fit",
        "type": "code",
        "track": "timeseries",
        "concept": "Classical models",
        "title": "Fit AR(p) by least squares and forecast recursively",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement two functions for an AR($p$) model with intercept, $y_t = c + \sum_{i=1}^p\phi_iy_{t-i} + \varepsilon_t$.

1. `fit_ar(y, p)`: least-squares fit using targets $y_p,\dots,y_{n-1}$ and their $p$ lags. Return `(c, phi)` with `c` a float and `phi` an array of shape `(p,)`, `phi[0]` the lag-1 coefficient.
2. `ar_forecast(y, c, phi, h)`: recursive multi-step forecast from the end of `y`, feeding predictions back in as lags. Return an array of length `h`.

**Example**
```
ar_forecast(np.array([3., 8.]), 0.0, np.array([0.5]), 3)   -> array([4., 2., 1.])
fit_ar(series generated exactly by y_t = 1 + 0.5 y_{t-1} - 0.2 y_{t-2}, 2)  -> (1.0, array([ 0.5, -0.2]))
```""",
        "starter": "def fit_ar(y, p):\n    import numpy as np\n    pass\n\n\ndef ar_forecast(y, c, phi, h):\n    import numpy as np\n    pass\n",
        "solution": "def fit_ar(y, p):\n    import numpy as np\n    y = np.asarray(y, dtype=float)\n    n = y.size\n    X = np.column_stack([np.ones(n - p)] + [y[p - i:n - i] for i in range(1, p + 1)])\n    beta = np.linalg.lstsq(X, y[p:], rcond=None)[0]\n    return float(beta[0]), beta[1:]\n\n\ndef ar_forecast(y, c, phi, h):\n    import numpy as np\n    hist = list(np.asarray(y, dtype=float))\n    phi = np.asarray(phi, dtype=float)\n    out = []\n    for _ in range(h):\n        lags = np.array(hist[::-1][:phi.size])\n        nxt = c + float(phi @ lags)\n        out.append(nxt)\n        hist.append(nxt)\n    return np.array(out)\n",
        "setup": "_ar_det = [1.0, 2.0]\nfor _k in range(10):\n    _ar_det.append(1 + 0.5 * _ar_det[-1] - 0.2 * _ar_det[-2])\n_ar_det = np.array(_ar_det)\ndef _sim_ar2(n):\n    e = np.random.randn(n)\n    z = np.zeros(n)\n    for t in range(2, n):\n        z[t] = 0.5 + 0.6 * z[t - 1] - 0.3 * z[t - 2] + e[t]\n    return z\n",
        "tests": [
            {"call": "ar_forecast(np.array([3., 8.]), 0.0, np.array([0.5]), 3)", "expect": "np.array([4., 2., 1.])"},
            {"call": "fit_ar(_ar_det, 2)", "expect": "(1.0, np.array([0.5, -0.2]))", "tol": 1e-8},
            {"call": "ar_forecast(np.array([1., 2.]), 1.0, np.array([0.5, -0.2]), 3)", "expect": "np.array([1.8, 1.5, 1.39])", "hidden": True},
            {"call": "fit_ar(_sim_ar2(5000), 2)", "check": "abs(out[0] - 0.5) < 0.1 and abs(out[1][0] - 0.6) < 0.05 and abs(out[1][1] + 0.3) < 0.05", "hidden": True},
            {"call": "ar_forecast(np.array([5., 5., 5.]), 2.0, np.array([0.6]), 200)[-1]", "expect": "5.0", "hidden": True},
            {"call": "fit_ar(np.array([1., 2., 4., 8., 16., 32.]), 1)", "expect": "(0.0, np.array([2.0]))", "tol": 1e-8, "hidden": True},
        ],
        "answer": r"""Design matrix rows $[1, y_{t-1},\dots,y_{t-p}]$ for $t=p..n-1$; `lstsq` solves the conditional least-squares problem, which is asymptotically equivalent to Gaussian MLE for stationary AR. Yule-Walker (solve the Toeplitz system of sample autocorrelations) is the alternative: guaranteed stationary fit but more biased in small samples.

Recursive forecasting feeds predictions back as inputs. For a stationary AR the forecasts converge to the unconditional mean $\mu = c/(1-\sum\phi_i)$ (5 for $c=2,\phi=0.6$), and forecast-error variance grows toward the process variance. Stationarity requires all roots of $1-\sum\phi_iz^i$ to lie outside the unit circle.

Recursive vs direct multi-step: recursive uses one model and compounds its errors; direct trains a separate model per horizon (no feedback, but more parameters and no cross-horizon coherence). The same trade-off appears in deep forecasters: autoregressive decoding (DeepAR, token-level Chronos) vs direct multi-horizon output (patch-level decoders, MQ-style heads). Order selection: PACF cut-off or AIC/BIC.""",
    },
    {
        "id": "ts-rolling-origin",
        "type": "code",
        "track": "timeseries",
        "concept": "Evaluation",
        "title": "Rolling-origin backtest splits",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `rolling_origin_splits(n, initial, horizon, step=1, window=None)` returning a list of folds `(train_start, train_end, test_start, test_end)`, all half-open index ranges into a series of length `n`.

- Fold $k = 0, 1, \dots$ has `train_end = initial + k * step`, `test_start = train_end`, `test_end = train_end + horizon`.
- Keep folds while `test_end <= n`.
- Expanding window (`window is None`): `train_start = 0`. Sliding window: `train_start = train_end - window` (assume `window <= initial`).

**Example**
```
rolling_origin_splits(10, 6, 2)  -> [(0, 6, 6, 8), (0, 7, 7, 9), (0, 8, 8, 10)]
```""",
        "starter": "def rolling_origin_splits(n, initial, horizon, step=1, window=None):\n    pass\n",
        "solution": "def rolling_origin_splits(n, initial, horizon, step=1, window=None):\n    out = []\n    end = initial\n    while end + horizon <= n:\n        start = 0 if window is None else end - window\n        out.append((start, end, end, end + horizon))\n        end += step\n    return out\n",
        "tests": [
            {"call": "rolling_origin_splits(10, 6, 2)", "expect": "[(0, 6, 6, 8), (0, 7, 7, 9), (0, 8, 8, 10)]"},
            {"call": "rolling_origin_splits(10, 6, 2, step=2)", "expect": "[(0, 6, 6, 8), (0, 8, 8, 10)]"},
            {"call": "rolling_origin_splits(10, 6, 2, window=4)", "expect": "[(2, 6, 6, 8), (3, 7, 7, 9), (4, 8, 8, 10)]", "hidden": True},
            {"call": "rolling_origin_splits(5, 4, 2)", "expect": "[]", "hidden": True},
            {"call": "len(rolling_origin_splits(100, 50, 7, step=5))", "expect": "9", "hidden": True},
            {"call": "rolling_origin_splits(8, 3, 1, step=3, window=3)", "expect": "[(0, 3, 3, 4), (3, 6, 6, 7)]", "hidden": True},
        ],
        "answer": r"""Time-series cross-validation (evaluation on a rolling forecasting origin): every test window lies strictly after its training window, mimicking how the model will be used. Average errors across folds (and report them per horizon step). Expanding windows use all history; sliding windows adapt to drift and keep training cost constant.

Choices to justify in an interview: `step` (overlapping test windows give correlated fold errors, so the effective number of folds is smaller than it looks); `horizon` equal to the deployment horizon; a **gap** between train end and test start when features or labels need time to arrive (or when targets are aggregates over future windows), to avoid leakage; refitting every fold vs only updating the state. Any preprocessing fit (scalers, feature selection, hyperparameter search) must happen inside each fold on training data only. For global/foundation models, also check that the test periods of *other* series that share the time axis are not in training, since cross-series information leaks the future too.""",
    },
    {
        "id": "ts-chronos-tokenize",
        "type": "code",
        "track": "timeseries",
        "concept": "Deep & foundation models",
        "title": "Chronos-style mean scaling and uniform bin tokenization",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement a Chronos-style tokenizer and its inverse.

`chronos_tokenize(context, n_bins, low, high)` returns `(ids, scale)`:
1. **Mean scaling**: $s = \frac1C\sum_i|x_i|$ over the context; if $s = 0$ use $s = 1$.
2. Bin centers $c$ = `np.linspace(low, high, n_bins)`; bin edges are the midpoints between consecutive centers.
3. Token id of $x_i/s$ = the number of edges $\le x_i/s$ (so values exactly on an edge go to the upper bin, values beyond the range go to the first/last bin). `ids` is an int array.

`chronos_detokenize(ids, scale, n_bins, low, high)` maps ids back to `centers[ids] * scale`.

**Example**
```
chronos_tokenize(np.array([2., 4., 6.]), 7, -3., 3.)   -> (array([4, 4, 5]), 4.0)
# scaled [0.5, 1.0, 1.5]; centers [-3..3]; edges [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
chronos_detokenize(np.array([4, 4, 5]), 4.0, 7, -3., 3.)   -> array([4., 4., 8.])
```""",
        "starter": "def chronos_tokenize(context, n_bins, low, high):\n    import numpy as np\n    pass\n\n\ndef chronos_detokenize(ids, scale, n_bins, low, high):\n    import numpy as np\n    pass\n",
        "solution": "def chronos_tokenize(context, n_bins, low, high):\n    import numpy as np\n    x = np.asarray(context, dtype=float)\n    s = float(np.mean(np.abs(x)))\n    if s == 0:\n        s = 1.0\n    c = np.linspace(low, high, n_bins)\n    edges = (c[1:] + c[:-1]) / 2.0\n    ids = np.searchsorted(edges, x / s, side='right')\n    return ids.astype(int), s\n\n\ndef chronos_detokenize(ids, scale, n_bins, low, high):\n    import numpy as np\n    c = np.linspace(low, high, n_bins)\n    return c[np.asarray(ids, dtype=int)] * scale\n",
        "tests": [
            {"call": "chronos_tokenize(np.array([2., 4., 6.]), 7, -3., 3.)", "expect": "(np.array([4, 4, 5]), 4.0)"},
            {"call": "chronos_detokenize(np.array([4, 4, 5]), 4.0, 7, -3., 3.)", "expect": "np.array([4., 4., 8.])"},
            {"call": "chronos_tokenize(np.array([1., -1., 2., -2.]), 7, -3., 3.)", "expect": "(np.array([4, 2, 4, 2]), 1.5)", "hidden": True},
            {"call": "chronos_tokenize(np.zeros(4), 5, -2., 2.)", "expect": "(np.array([2, 2, 2, 2]), 1.0)", "hidden": True},
            {"call": "chronos_tokenize(np.array([1., 1., 100.]), 7, -3., 3.)[0]", "expect": "np.array([3, 3, 6])", "hidden": True},
            {"call": "(lambda x: (lambda r: (chronos_detokenize(r[0], r[1], 4094, -15., 15.) - x, r[1]))(chronos_tokenize(x, 4094, -15., 15.)))(np.random.randn(50) * 7 + 20)", "check": "np.max(np.abs(out[0])) <= 0.5 * (30. / 4093) * out[1] + 1e-9 and abs(out[1] - 20) < 3", "hidden": True},
        ],
        "answer": r"""`np.searchsorted(edges, v, side="right")` counts edges $\le v$, which is exactly nearest-center assignment with ties going up, plus automatic clipping at both ends. Detokenizing returns bin centers, so the round-trip error is at most half a bin width times the scale (inside the range).

Chronos (Ansari et al. 2024) turns forecasting into language modeling: mean-scale the context, quantize into a fixed vocabulary of uniform bins over a fixed range (the paper uses roughly 4k bins over $[-15, 15]$, plus special tokens such as PAD/EOS), train an off-the-shelf T5-style model with plain cross-entropy, and forecast by autoregressively **sampling** tokens; the predictive distribution is categorical over bins, so it can be multimodal, and quantiles come from sample paths. Trade-offs: precision is capped by bin width times scale; values beyond $\pm 15$ scale units are clipped (a regime change after a calm context saturates); cross-entropy ignores that neighbouring bins are close; token-by-token decoding is slow for long horizons, which later patch-based, direct-quantile variants (Chronos-Bolt) address. Mean scaling (not standardization) keeps 0 at 0 and is robust for non-negative data, but a context whose mean absolute value is near 0 makes scaling unstable.""",
        "links": [{"label": "Ansari et al. 2024 (Chronos)", "url": "https://arxiv.org/abs/2403.07815"}],
    },
    {
        "id": "ts-brier-ece",
        "type": "code",
        "track": "timeseries",
        "concept": "Binary forecasts",
        "title": "Brier score and expected calibration error",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""For binary-event forecasts (e.g. "Will X happen by date D?"), implement `brier_ece(p, y, n_bins=10)` returning `(brier, ece)`.

- `p`: forecast probabilities in $[0,1]$; `y`: outcomes in $\{0,1\}$; both 1-D, same length $n$.
- `brier` $= \frac1n\sum(p_i - y_i)^2$.
- `ece`: equal-width bins on $[0,1]$; bin index $= \min(\lfloor p\cdot n_\text{bins}\rfloor, n_\text{bins}-1)$ (so $p = 1$ lands in the last bin). $\mathrm{ECE} = \sum_b\frac{n_b}{n}\,\big|\bar y_b - \bar p_b\big|$ over non-empty bins.

**Example**
```
brier_ece(np.array([0.9, 0.9, 0.1, 0.1]), np.array([1, 0, 0, 0]))  -> (0.21, 0.25)
```""",
        "starter": "def brier_ece(p, y, n_bins=10):\n    import numpy as np\n    pass\n",
        "solution": "def brier_ece(p, y, n_bins=10):\n    import numpy as np\n    p = np.asarray(p, dtype=float)\n    y = np.asarray(y, dtype=float)\n    brier = float(np.mean((p - y) ** 2))\n    b = np.minimum(np.floor(p * n_bins).astype(int), n_bins - 1)\n    ece = 0.0\n    for k in np.unique(b):\n        m = b == k\n        ece += m.mean() * abs(y[m].mean() - p[m].mean())\n    return brier, float(ece)\n",
        "tests": [
            {"call": "brier_ece(np.array([0.9, 0.9, 0.1, 0.1]), np.array([1, 0, 0, 0]))", "expect": "(0.21, 0.25)"},
            {"call": "brier_ece(np.array([0.25, 0.25, 0.25, 0.25]), np.array([1, 0, 0, 0]))", "expect": "(0.1875, 0.0)"},
            {"call": "brier_ece(np.array([0.05, 0.15, 0.62, 0.68, 0.95, 1.0]), np.array([0, 0, 1, 0, 1, 1]))", "expect": "(0.1057166666666667, 0.09166666666666669)", "hidden": True},
            {"call": "brier_ece(np.array([1.0, 0.0]), np.array([1, 0]), n_bins=5)", "expect": "(0.0, 0.0)", "hidden": True},
            {"call": "brier_ece(np.array([0.5, 0.5, 0.5, 0.5]), np.array([1, 1, 1, 1]), n_bins=2)", "expect": "(0.25, 0.5)", "hidden": True},
        ],
        "answer": r"""Brier is the mean squared error of probabilities: strictly proper, bounded in $[0,1]$, and 0.25 for an uninformative 50% forecaster. Murphy decomposition (with forecasts grouped by value): $\mathrm{BS} = \text{reliability} - \text{resolution} + \text{uncertainty}$, where reliability is a squared calibration gap, resolution rewards forecasts that separate events from non-events, and uncertainty $=\bar y(1-\bar y)$ depends only on the outcomes.

ECE measures only the calibration part (with absolute rather than squared gaps): a forecaster that always predicts the base rate has ECE $\approx 0$ and zero resolution. So use ECE as a diagnostic, never as the objective. It also depends on the binning (bin count, equal-width vs equal-mass), is biased upward for small $n$ per bin, and is not a proper score. For LLM forecasters, report Brier (or log score) for ranking, plus a reliability diagram/ECE to show over- or under-confidence; small question sets make ECE noisy, so add bootstrap intervals.""",
    },
    {
        "id": "ts-kalman-local-level",
        "type": "code",
        "track": "timeseries",
        "concept": "Decomposition & state space",
        "title": "Kalman filter for the local level model (with missing data)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Local level model: $y_t = \mu_t + \varepsilon_t$, $\varepsilon_t\sim\mathcal N(0, \sigma^2_\varepsilon)$, and $\mu_t = \mu_{t-1} + \eta_t$, $\eta_t\sim\mathcal N(0,\sigma^2_\eta)$, with prior $\mu_0\sim\mathcal N(m_0, P_0)$.

Implement `kalman_local_level(y, var_eps, var_eta, m0=0.0, P0=1e7)` returning `(m, P)`: float arrays of length $n$ with the filtered mean $\mathbb E[\mu_t\mid y_{0..t}]$ and variance $\mathrm{Var}[\mu_t\mid y_{0..t}]$.

- Predict: for $t\ge1$, $a_t = m_{t-1}$, $P^-_t = P_{t-1} + \sigma^2_\eta$. For $t=0$ use the prior: $a_0 = m_0$, $P^-_0 = P_0$ (no $\sigma^2_\eta$ added).
- Update: $K_t = P^-_t/(P^-_t + \sigma^2_\varepsilon)$, $m_t = a_t + K_t(y_t - a_t)$, $P_t = (1-K_t)P^-_t$.
- If `y[t]` is `np.nan` (missing), skip the update: $m_t = a_t$, $P_t = P^-_t$.

**Example**
```
kalman_local_level(np.array([1., 3.]), 1.0, 1.0, m0=0.0, P0=1.0)   ->  (array([0.5, 2. ]), array([0.5, 0.6]))
```""",
        "starter": "def kalman_local_level(y, var_eps, var_eta, m0=0.0, P0=1e7):\n    import numpy as np\n    pass\n",
        "solution": """def kalman_local_level(y, var_eps, var_eta, m0=0.0, P0=1e7):
    import numpy as np
    y = np.asarray(y, dtype=float)
    n = y.size
    m_out, P_out = np.empty(n), np.empty(n)
    m, P = float(m0), float(P0)
    for t in range(n):
        if t > 0:
            P = P + var_eta                      # predict: random-walk state, mean unchanged
        if not np.isnan(y[t]):
            K = P / (P + var_eps)
            m = m + K * (y[t] - m)
            P = (1.0 - K) * P
        m_out[t], P_out[t] = m, P
    return m_out, P_out
""",
        "tests": [
            {"call": "kalman_local_level(np.array([1., 3.]), 1.0, 1.0, m0=0.0, P0=1.0)", "expect": "(np.array([0.5, 2.0]), np.array([0.5, 0.6]))"},
            {"call": "kalman_local_level(np.array([1., np.nan, 3.]), 1.0, 0.5, m0=0.0, P0=1.0)", "expect": "(np.array([0.5, 0.5, 2.0]), np.array([0.5, 1.0, 0.6]))"},
            {"call": "kalman_local_level(np.array([2.0, 1.5, np.nan, 3.0, 2.5, 4.0, np.nan, np.nan, 3.5]), 0.8, 0.3, m0=1.0, P0=2.0)",
             "expect": "(np.array([1.714285714286, 1.602564102564, 1.602564102564, 2.384760112888, 2.440436394578, 3.160682817132, 3.160682817132, 3.160682817132, 3.368828737126]), np.array([0.571428571429, 0.417094017094, 0.717094017094, 0.447789275635, 0.386507019996, 0.369460492691, 0.669460492691, 0.969460492691, 0.490740653296]))",
             "tol": 1e-9, "hidden": True},
            {"call": "kalman_local_level(np.random.randn(300).cumsum(), 2.0, 0.5)[1][-1]", "expect": "0.780776406404415", "tol": 1e-9, "hidden": True},
            {"call": "kalman_local_level(np.array([7.3, 8.1]), 1.0, 0.1)[0][0]", "expect": "7.3", "tol": 1e-5, "hidden": True},
        ],
        "answer": r"""Two steps per time point: predict (the random walk keeps the mean and adds $\sigma^2_\eta$ of uncertainty) and update (a precision-weighted average of the prediction and the observation, with gain $K_t$). A missing observation is simply a prediction step, which is how state-space models handle gaps and irregular sampling natively. $O(n)$.

Facts to state: (1) $P_t$ does not depend on the data, and it converges to a steady state. With $q = \sigma^2_\eta/\sigma^2_\varepsilon$ the steady predicted variance is $\bar P = \sigma^2_\varepsilon\,(q+\sqrt{q^2+4q})/2$, the gain $K = \bar P/(\bar P+\sigma^2_\varepsilon)$, and the filtered variance $K\sigma^2_\varepsilon$ (the hidden test checks this). (2) In steady state the update is $m_t = m_{t-1} + K(y_t - m_{t-1})$: **simple exponential smoothing with $\alpha = K$**, which is why SES is optimal for this model (equivalently ARIMA(0,1,1)). (3) A huge $P_0$ is a diffuse prior: the first filtered mean is essentially $y_0$. (4) The innovations $y_t - a_t$ with variance $P^-_t+\sigma^2_\varepsilon$ give the exact Gaussian likelihood (prediction-error decomposition), which is how $\sigma^2_\varepsilon$ and $\sigma^2_\eta$ are estimated by MLE. ARIMA likelihoods are usually computed the same way (R's `arima` and statsmodels use a Kalman filter), and ETS uses the closely related single-source-of-error state-space form. (5) Smoothing ($\mathbb E[\mu_t\mid y_{0..n}]$) needs a backward pass (RTS smoother). Nonlinear or non-Gaussian versions need the extended or unscented filter, or particle filters.""",
        "source": "https://otexts.com/fpp3/ets.html",
        "links": [
            {"label": "FPP3 ch. 8 Exponential smoothing (state space)", "url": "https://otexts.com/fpp3/ets.html"},
            {"label": "Kalman filter (Wikipedia)", "url": "https://en.wikipedia.org/wiki/Kalman_filter"},
        ],
    },
    {
        "id": "ts-classical-decomposition",
        "type": "code",
        "track": "timeseries",
        "concept": "Decomposition & state space",
        "title": "Classical additive decomposition (2xm-MA trend, seasonal indices)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `classical_decompose(y, m)` returning `(trend, seasonal, remainder)`, three float arrays of length $n$ = `len(y)`, for an additive series $y_t = T_t + S_t + R_t$ with seasonal period $m$ (assume $n\ge 2m$, $m\ge2$).

1. **Trend**: odd $m$: centered $m$-term moving average. Even $m$: the centered $2\times m$-MA, weights $[\tfrac12, 1, \dots, 1, \tfrac12]/m$ over $m+1$ points. Both use $k=\lfloor m/2\rfloor$ points on each side of $t$; the first and last $k$ values are `np.nan`.
2. **Seasonal**: for each position $s = t \bmod m$ ($t$ counted from 0), average the detrended values $y_t - T_t$ over the times where the trend exists; then subtract the mean of the $m$ averages so the indices sum to zero. `seasonal[t]` is the index of position $t \bmod m$ (defined for every $t$).
3. **Remainder**: $y - T - S$ (`nan` where the trend is `nan`).

**Example** ($y_t = t + [1,-2,1]_{t \bmod 3}$, $m=3$)
```
trend     -> [nan, 1, 2, 3, 4, 5, 6, 7, nan]
seasonal  -> [1, -2, 1, 1, -2, 1, 1, -2, 1]
remainder -> [nan, 0, 0, 0, 0, 0, 0, 0, nan]
```""",
        "starter": "def classical_decompose(y, m):\n    import numpy as np\n    pass\n",
        "solution": """def classical_decompose(y, m):
    import numpy as np
    y = np.asarray(y, dtype=float)
    n = y.size
    k = m // 2
    if m % 2 == 1:
        w = np.ones(m) / m
    else:
        w = np.r_[0.5, np.ones(m - 1), 0.5] / m
    trend = np.full(n, np.nan)
    for t in range(k, n - k):
        trend[t] = w @ y[t - k:t + k + 1]
    detr = y - trend
    idx = np.array([np.nanmean(detr[s::m]) for s in range(m)])
    idx = idx - idx.mean()
    seasonal = idx[np.arange(n) % m]
    return trend, seasonal, y - trend - seasonal
""",
        "tests": [
            {"call": "classical_decompose(np.arange(9.) + np.tile([1., -2., 1.], 3), 3)",
             "expect": "(np.array([np.nan, 1, 2, 3, 4, 5, 6, 7, np.nan]), np.tile([1., -2., 1.], 3), np.array([np.nan, 0, 0, 0, 0, 0, 0, 0, np.nan]))"},
            {"call": "(lambda t: classical_decompose(10 + 0.5 * t + np.array([2., -1., 0.5, -1.5])[t % 4], 4))(np.arange(12))",
             "check": "np.all(np.isnan(out[0][[0, 1, 10, 11]])) and np.allclose(out[0][2:10], 10 + 0.5 * np.arange(2, 10)) and np.allclose(out[1], np.tile([2., -1., 0.5, -1.5], 3)) and np.allclose(out[2][2:10], 0)"},
            {"call": "classical_decompose(np.array([1., 2., 3., 4., 10., 2., 3., 4., 1., 2., 3., 4., 6.]), 4)",
             "expect": "(np.array([np.nan, np.nan, 3.625, 4.75, 4.75, 4.75, 3.625, 2.5, 2.5, 2.5, 3.125, np.nan, np.nan]), np.array([11/6, -5/3, -0.5, 1/3])[np.arange(13) % 4], np.array([np.nan, np.nan, -0.125, -13/12, 41/12, -13/12, -0.125, 7/6, -10/3, 7/6, 0.375, np.nan, np.nan]))",
             "tol": 1e-9, "hidden": True},
            {"call": "classical_decompose(np.array([2., 8., 1., 4., 9., 0., 3., 12., 2., 7., 5.]), 3)[1]",
             "expect": "np.array([-11/27, 130/27, -119/27])[np.arange(11) % 3]", "tol": 1e-9, "hidden": True},
            {"call": "(lambda t: classical_decompose(50 + 0.2 * t + 3 * np.sin(2 * np.pi * t / 12) + 2 * np.cos(4 * np.pi * t / 12), 12))(np.arange(48))",
             "check": "np.sum(np.isnan(out[0])) == 12 and np.allclose(out[0][6:42], 50 + 0.2 * np.arange(6, 42)) and np.allclose(out[1][:12], 3 * np.sin(2 * np.pi * np.arange(12) / 12) + 2 * np.cos(4 * np.pi * np.arange(12) / 12))", "hidden": True},
        ],
        "answer": r"""Why $2\times m$ for even $m$: an $m$-term average of an even number of points is centred between two time steps; averaging two consecutive $m$-MAs re-centres it, which gives the end weights of $\tfrac12$. Either filter gives weight exactly $1/m$ to each season, so a fixed seasonal pattern that sums to zero is removed completely and a linear trend passes through unchanged (the visible tests are exact for that reason). The zero-sum normalization makes the split between trend and seasonal identifiable: without it a constant could move between the two components. $O(nm)$; a cumulative sum gives $O(n)$.

Known weaknesses (the reason FPP recommends STL or X-13 instead): no trend estimate for the first and last $k$ points, which are exactly the points that matter for forecasting; rapid rises and falls get over-smoothed; the seasonal pattern is assumed identical every year; and one outlier contaminates both the moving average and its season's index. **STL** iterates LOESS smoothers of the seasonal subseries and the trend, lets the seasonal pattern evolve (seasonal window), and has a robust option that downweights outliers. For multiplicative seasonality, decompose $\log y$ or use ratios instead of differences.

Uses: seasonal adjustment, the seasonal strength measure $\max\big(0, 1-\mathrm{Var}(R)/\mathrm{Var}(S+R)\big)$, and decomposition-based forecasting (forecast the seasonally adjusted series, add back the last seasonal indices), which is also the idea behind DLinear's trend/remainder split.""",
        "source": "https://otexts.com/fpp3/classical-decomposition.html",
        "links": [{"label": "FPP3 3.4 Classical decomposition", "url": "https://otexts.com/fpp3/classical-decomposition.html"}],
    },
    {
        "id": "ts-hierarchical-reconcile",
        "type": "code",
        "track": "timeseries",
        "concept": "Forecasting at scale",
        "title": "Hierarchical forecast reconciliation: bottom-up, OLS, WLS, MinT",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Forecasts for a hierarchy (e.g. Total = A + B) made independently are not **coherent**: they do not add up. Reconciliation maps base forecasts $\hat y$ (length $n$, all series) to coherent ones $\tilde y = SG\hat y$.

Implement `reconcile(S, yhat, method="ols", W=None)` returning $\tilde y$ (shape `(n,)`).

- `S`: summing matrix `(n, m)`; its **last $m$ rows are the identity** (bottom-level series). `yhat`: `(n,)`.
- `"bottom_up"`: $G$ selects the bottom-level base forecasts.
- `"ols"`: $G = (S^\top S)^{-1}S^\top$.
- `"wls_struct"`: $\Lambda = \mathrm{diag}(S\mathbf 1)$ (number of bottom series under each node), $G = (S^\top\Lambda^{-1}S)^{-1}S^\top\Lambda^{-1}$.
- `"mint"`: given an `(n, n)` error covariance `W`, $G = (S^\top W^{-1}S)^{-1}S^\top W^{-1}$.

**Example**
```
S = np.array([[1, 1], [1, 0], [0, 1.]]);  yhat = np.array([10., 4., 5.])
reconcile(S, yhat, "bottom_up")  -> [9., 4., 5.]
reconcile(S, yhat, "ols")        -> [9.6667, 4.3333, 5.3333]
```""",
        "starter": "def reconcile(S, yhat, method=\"ols\", W=None):\n    import numpy as np\n    pass\n",
        "solution": """def reconcile(S, yhat, method="ols", W=None):
    import numpy as np
    S = np.asarray(S, dtype=float); yhat = np.asarray(yhat, dtype=float)
    n, m = S.shape
    if method == "bottom_up":
        return S @ yhat[n - m:]
    if method == "ols":
        Winv = np.eye(n)
    elif method == "wls_struct":
        Winv = np.diag(1.0 / S.sum(axis=1))
    elif method == "mint":
        Winv = np.linalg.inv(np.asarray(W, dtype=float))
    else:
        raise ValueError(method)
    G = np.linalg.solve(S.T @ Winv @ S, S.T @ Winv)
    return S @ (G @ yhat)
""",
        "setup": "_S7 = np.array([[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.]])\n_y7 = np.array([100., 48., 55., 20., 30., 26., 27.])\n_W7 = np.array([[9, 2, 2, 1, 1, 1, 1], [2, 5, 0, 1, 1, 0, 0], [2, 0, 5, 0, 0, 1, 1], [1, 1, 0, 2, 0.5, 0, 0], [1, 1, 0, 0.5, 2, 0, 0], [1, 0, 1, 0, 0, 2, 0.3], [1, 0, 1, 0, 0, 0.3, 2.]])\n",
        "tests": [
            {"call": "reconcile(np.array([[1, 1], [1, 0], [0, 1.]]), np.array([10., 4., 5.]), 'bottom_up')", "expect": "np.array([9., 4., 5.])"},
            {"call": "reconcile(np.array([[1, 1], [1, 0], [0, 1.]]), np.array([10., 4., 5.]), 'ols')", "expect": "np.array([29/3, 13/3, 16/3])"},
            {"call": "reconcile(np.array([[1, 1], [1, 0], [0, 1.]]), np.array([10., 4., 5.]), 'wls_struct')", "expect": "np.array([9.5, 4.25, 5.25])", "hidden": True},
            {"call": "[reconcile(_S7, _y7, 'ols'), reconcile(_S7, _y7, 'wls_struct'), reconcile(_S7, _y7, 'mint', _W7)]",
             "expect": "[np.array([101.285714285714, 47.809523809524, 53.476190476191, 18.904761904762, 28.904761904762, 26.238095238095, 27.238095238095]), np.array([102., 48.5, 53.5, 19.25, 29.25, 26.25, 27.25]), np.array([101.855203619909, 48.443438914027, 53.411764705882, 19.221719457014, 29.221719457014, 26.205882352941, 27.205882352941])]",
             "tol": 1e-8, "hidden": True},
            {"call": "(lambda c: [reconcile(_S7, c, meth, _W7) for meth in ('bottom_up', 'ols', 'wls_struct', 'mint')] + [c])(_S7 @ np.array([3., -1., 2.5, 4.]))",
             "check": "all(np.allclose(o, out[-1]) for o in out[:-1])", "hidden": True},
            {"call": "reconcile(_S7, _y7, 'mint', np.diag(_S7.sum(axis=1)))", "expect": "np.array([102., 48.5, 53.5, 19.25, 29.25, 26.25, 27.25])", "tol": 1e-9, "hidden": True},
        ],
        "answer": r"""Every method finds bottom-level values $\tilde b = G\hat y$ and aggregates them with $S$, so the output is coherent by construction. OLS, WLS and MinT are generalized least squares: $\tilde y$ is the projection of $\hat y$ onto the coherent subspace (the column space of $S$) in the $W^{-1}$ metric. Hence already-coherent forecasts come back unchanged ($SGS = S$, the unbiasedness condition), which a hidden test checks for every method.

- **Bottom-up** ignores the upper-level forecasts, which are often more accurate because aggregates are smoother.
- **OLS** treats all errors as equal and uncorrelated.
- **WLS structural** scales variance by the number of bottom series under each node, using structure only, no data.
- **MinT** (Wickramasuriya, Athanasopoulos, Hyndman) uses the base-forecast error covariance and minimizes the trace of the coherent forecast error variance among unbiased reconciliations. In practice $W$ is the in-sample one-step residual covariance with shrinkage, because the full sample covariance is noisy for large hierarchies.

Solve the $m\times m$ system rather than inverting, and never form an $n\times n$ inverse when $W$ is diagonal. Reconciliation is common at M5 scale (product, store and region hierarchies), and it improves accuracy because it pools information across levels. Probabilistic reconciliation reconciles sample paths, or applies $SG$ to the base forecast covariance.""",
        "source": "https://otexts.com/fpp3/reconciliation.html",
        "links": [{"label": "FPP3 11.3 Forecast reconciliation", "url": "https://otexts.com/fpp3/reconciliation.html"}],
    },
    # ------------------------------------------------------------------ recall / math / intuition
    {
        "id": "ts-stationarity-differencing",
        "type": "recall",
        "track": "timeseries",
        "concept": "Classical models",
        "title": "Stationarity, unit roots, and differencing",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Define weak stationarity. Why do classical models need it, how do you get there (differencing, transforms), how do you test for it, and what goes wrong if you over-difference or ignore a unit root?""",
        "answer": r"""**Weak stationarity**: constant mean, constant finite variance, and autocovariance $\gamma(t, t+k)$ depending only on the lag $k$. Then sample moments estimated over time are meaningful and ARMA theory (Wold decomposition) applies.

**Unit root**: a random walk $y_t = y_{t-1}+\varepsilon_t$ has variance growing like $t$ and shocks that never decay. First differencing $\Delta y_t = y_t - y_{t-1}$ makes it stationary (the "I" in ARIMA). Seasonal differencing $y_t - y_{t-m}$ removes stable seasonal patterns. Log or Box-Cox transforms stabilize variance that grows with level. Trend-stationary series (deterministic trend plus stationary noise) should be detrended rather than differenced.

**Tests**: ADF (null: unit root) and KPSS (null: stationary) have opposite nulls, so use both; ACF decaying slowly and linearly from near 1 is the visual sign.

**Failure modes**: ignoring a unit root gives spurious regression: two independent random walks regressed on each other show "significant" coefficients and high $R^2$. Over-differencing a stationary series introduces a non-invertible MA unit root (lag-1 autocorrelation near $-0.5$) and inflates forecast variance. Deep and foundation models side-step this with per-window normalization (mean scaling, instance normalization such as RevIN) rather than explicit differencing, but level shifts and trends still matter for extrapolation.""",
        "key_points": [
            "weak stationarity: constant mean and variance, autocovariance depends only on lag",
            "unit root / random walk: variance grows over time; first difference makes it stationary",
            "seasonal differencing y_t - y_{t-m}; log / Box-Cox for variance that scales with level",
            "ADF null = unit root, KPSS null = stationary; use both",
            "ignoring unit roots gives spurious regression; over-differencing creates a non-invertible MA (lag-1 ACF near -0.5)",
        ],
    },
    {
        "id": "ts-arima-components",
        "type": "recall",
        "track": "timeseries",
        "concept": "Classical models",
        "title": "ARIMA components and identification",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Explain ARIMA$(p,d,q)$ and its seasonal extension: the role of each part, how ACF/PACF guide order selection, the stationarity and invertibility conditions, and what long-horizon forecasts look like for $d = 0$ vs $d = 1$.""",
        "answer": r"""Model: $\phi(B)(1-B)^d y_t = c + \theta(B)\varepsilon_t$, with backshift $B$, AR polynomial $\phi(B) = 1-\phi_1B-\dots-\phi_pB^p$, MA polynomial $\theta(B) = 1+\theta_1B+\dots+\theta_qB^q$.
- **AR($p$)**: regression on own lags; ACF decays (geometrically or as a damped sinusoid), **PACF cuts off after lag $p$**.
- **I($d$)**: difference $d$ times to remove unit roots.
- **MA($q$)**: regression on past shocks; **ACF cuts off after lag $q$**, PACF decays.
- **Seasonal** SARIMA$(p,d,q)(P,D,Q)_m$: multiply in polynomials in $B^m$ and seasonal differences $(1-B^m)^D$.

**Conditions**: stationarity requires the roots of $\phi(z)$ outside the unit circle; invertibility (unique MA representation, shocks recoverable from data) requires the roots of $\theta(z)$ outside the unit circle.

**Fitting**: MLE via the state-space form/Kalman filter; choose orders by AICc after choosing $d$ by unit-root tests (auto.arima-style stepwise search); check residual whiteness with Ljung-Box.

**Long horizon**: with $d=0$ forecasts revert to the mean and interval width converges to the unconditional variance; with $d=1$ and no constant they go flat at a level and interval variance grows linearly in $h$; with $d=1$ plus drift they follow a linear trend. ARIMA(0,1,1) is equivalent to SES with $\alpha = 1+\theta_1$.""",
        "key_points": [
            "AR(p): PACF cuts off after p, ACF decays",
            "MA(q): ACF cuts off after q, PACF decays",
            "d = number of differences to remove unit roots; seasonal terms in B^m",
            "stationarity: AR roots outside unit circle; invertibility: MA roots outside unit circle",
            "d=0 forecasts revert to mean with bounded intervals; d=1 forecasts flat (or drift) with variance growing linearly in h",
        ],
    },
    {
        "id": "ts-calibration-pit",
        "type": "recall",
        "track": "timeseries",
        "concept": "Probabilistic forecasting",
        "title": "Probabilistic calibration and PIT histograms",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""What does it mean for a probabilistic forecast to be calibrated? Explain the PIT histogram, how to read its shapes, and why calibration alone is not enough.""",
        "answer": r"""**PIT**: for each forecast CDF $F_t$ and outcome $y_t$, compute $u_t = F_t(y_t)$. If $y_t\sim F_t$ (continuous), $u_t\sim U(0,1)$. So a calibrated forecaster has a flat PIT histogram. With samples, $u_t$ is the fraction of samples below $y_t$ (randomize ties for discrete data).

**Shapes**: U-shaped means outcomes land in the tails too often, so the forecast is too narrow (overconfident). Hump-shaped means too wide (underconfident). A slope or skew means bias: mass piled near 1 means outcomes are usually above the forecast (forecasting too low). Equivalent check for quantile forecasts: the empirical coverage of each quantile level $\tau$ should be $\tau$, and $80\%$ intervals should contain $80\%$ of outcomes.

**Not enough**: the climatological forecast (the unconditional distribution every time) is perfectly calibrated and useless. The goal is "maximize sharpness subject to calibration" (Gneiting, Balabdaoui, Raftery). Proper scores such as CRPS and log score assess both at once. A flat PIT averaged over all series and horizons can also hide offsetting miscalibration (too narrow on short horizons, too wide on long ones), so check PIT per horizon and per segment.""",
        "key_points": [
            "PIT u = F(y) is Uniform(0,1) when the forecast distribution is correct",
            "U-shaped PIT = too narrow / overconfident; hump-shaped = too wide",
            "skewed PIT indicates bias (mass near 1 = forecasts too low)",
            "quantile coverage check: empirical coverage at level tau should equal tau",
            "calibration is necessary but not sufficient: maximize sharpness subject to calibration; check per horizon",
        ],
    },
    {
        "id": "ts-global-vs-local",
        "type": "recall",
        "track": "timeseries",
        "concept": "Forecasting at scale",
        "title": "Global vs local forecasting models",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Compare local models (one model per series) with global models (one model trained across many series). When does each win, what must a global model do about scale, and how do foundation models extend the idea?""",
        "answer": r"""**Local** (ARIMA, ETS, Theta per series): few parameters, strong inductive bias, interpretable, robust on long, idiosyncratic series; cannot share information, struggle with short histories and cold start, and fitting thousands of models is operationally costly.

**Global** (DeepAR, N-BEATS, tree models on lag features, foundation models): one function $f(\text{recent window}, \text{covariates})$ shared across series. Learns common patterns (seasonal shapes, promotion effects, intermittency), handles short series and new series, and capacity can grow with the number of series. Montero-Manso and Hyndman showed global models can approximate any set of local models given enough capacity, so the question is complexity vs data, not expressivity. Evidence: the M4 winner was a hybrid (exponential smoothing with a global RNN), and M5's accuracy track was dominated by global LightGBM models.

**Scale**: series differ by orders of magnitude, so a global model must normalize per series or window (mean scaling, standardization, instance normalization) and de-normalize outputs; otherwise large series dominate the loss. Weight the loss or sample series to control which ones dominate.

**Foundation models** push globality across datasets and domains: pretrain on a large heterogeneous corpus (often plus synthetic data), then forecast zero-shot from context only. They win on breadth and cold start; strong local or fine-tuned models can still win on long, domain-specific series with rich covariates.""",
        "key_points": [
            "local: per-series models with strong inductive bias, good on long idiosyncratic series, no information sharing",
            "global: one shared model across series; learns cross-series patterns, handles short and new series",
            "global models can match local ones in expressivity; trade-off is complexity vs data (Montero-Manso & Hyndman)",
            "per-series/window scaling is required so large-scale series do not dominate",
            "foundation models extend globality across domains for zero-shot forecasting",
        ],
    },
    {
        "id": "ts-foundation-models",
        "type": "recall",
        "track": "timeseries",
        "concept": "Deep & foundation models",
        "title": "Chronos vs TimesFM vs Moirai: design choices",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Compare three time-series foundation models on input representation, architecture, output/loss, and how they handle multivariate data: Chronos, TimesFM, and Moirai.""",
        "answer": r"""**Chronos** (Amazon, 2024): values are mean-scaled and quantized into a fixed vocabulary of uniform bins, so a series becomes tokens. Architecture is a T5 encoder-decoder (sizes from tiny to large). Loss is cross-entropy over bins; forecasts are sampled autoregressively token by token, giving a nonparametric (possibly multimodal) predictive distribution. Training mixes real data with augmentations (TSMixup) and synthetic Gaussian-process series (KernelSynth). Univariate. Chronos-Bolt later moved to patches and direct multi-step quantile outputs for speed.

**TimesFM** (Google, 2024): decoder-only transformer over **patches**: input patches (length 32) embedded by a residual MLP; each output token predicts a longer patch (128), so long horizons need few autoregressive steps. Trained for point forecasts (MSE) on a large corpus including Google Trends, Wikipedia pageviews and synthetic data; random masking of the context start teaches variable context lengths. Univariate.

**Moirai** (Salesforce, 2024): masked-encoder transformer with several patch sizes (chosen by data frequency). **Any-variate attention** flattens all variates into one sequence, with rotary embeddings for time and learned biases marking same vs different variate, so it accepts any number of variates and is equivariant to their order. Output is a mixture distribution (e.g. Student-t, negative binomial, log-normal components) trained by likelihood. Pretrained on LOTSA, a large open archive.

Common thread: per-series scaling, patching or tokenization to make sequences short, and probabilistic heads evaluated by CRPS/WQL and MASE.""",
        "key_points": [
            "Chronos: mean scaling + uniform quantization into tokens, T5 encoder-decoder, cross-entropy, autoregressive sampling",
            "TimesFM: decoder-only over input patches (32) with longer output patches (128), point-forecast MSE training",
            "Moirai: masked encoder, multiple patch sizes, any-variate attention by flattening variates with variate-aware attention bias",
            "Moirai outputs a mixture distribution trained by likelihood; Chronos gives a categorical over bins",
            "Chronos and TimesFM are univariate; Moirai handles arbitrary numbers of variates",
        ],
        "links": [
            {"label": "Chronos (arXiv 2403.07815)", "url": "https://arxiv.org/abs/2403.07815"},
            {"label": "TimesFM (arXiv 2310.10688)", "url": "https://arxiv.org/abs/2310.10688"},
            {"label": "Moirai (arXiv 2402.02592)", "url": "https://arxiv.org/abs/2402.02592"},
        ],
    },
    {
        "id": "ts-evaluation-pitfalls",
        "type": "recall",
        "track": "timeseries",
        "concept": "Evaluation",
        "title": "Forecast evaluation pitfalls: leakage, horizon, aggregation",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""You are reviewing a paper claiming a new forecaster (or an LLM forecasting agent) beats baselines. List the evaluation pitfalls you would check under leakage, horizon handling, and aggregation across series/datasets.""",
        "answer": r"""**Leakage**
- Random K-fold splits or shuffling across time; scalers, imputers or feature selection fit on the full series.
- Features computed with future data (centered rolling windows, future-dated covariates; using realized weather instead of the forecast available at the time).
- Foundation models: test series or their time periods present in the pretraining corpus; for global models, other series' future values on the same calendar.
- LLM forecasters: questions resolved before the model's training cutoff (memorized outcomes) and retrieval that returns articles published after the forecast date. Requires date-restricted search and questions that resolve after the cutoff.

**Horizon**
- Errors grow with horizon; a single average hides where a model wins. Report per horizon step or bucket and match the deployment horizon.
- Recursive vs direct strategies and context length differ in fairness across models; tune baselines too.
- Rolling-origin with many origins, not a single split.

**Aggregation**
- Scale-dependent metrics (MAE, RMSE) averaged across series are dominated by the largest series; MAPE explodes near zero and rewards under-forecasting.
- Use scaled metrics (MASE, scaled CRPS/WQL), normalize per dataset by a baseline such as seasonal naive, and aggregate ratios with a geometric mean (arithmetic means of ratios are biased by outliers).
- Datasets with many series or many windows can dominate; weight by dataset, or report per-domain/frequency breakdowns, ranks, and win rates.
- Point and probabilistic claims need matching metrics (median forecast with MAE, distribution with CRPS); report uncertainty (seeds, bootstrap over series or questions).""",
        "key_points": [
            "leakage: shuffled CV, scalers fit on full data, future-dated covariates, pretraining overlap with test series",
            "LLM forecasting leakage: questions resolved before training cutoff and retrieval of post-forecast-date documents",
            "report errors per horizon and match deployment horizon, rolling origins not one split",
            "scale-dependent metrics are dominated by large series; MAPE is unstable near zero",
            "aggregate scaled scores relative to a baseline with geometric means; control dataset weighting and report uncertainty",
        ],
    },
    {
        "id": "ts-proper-scoring-rules",
        "type": "recall",
        "track": "timeseries",
        "concept": "Binary forecasts",
        "title": "Proper scoring rules: Brier, log score, CRPS",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""What is a (strictly) proper scoring rule and why does it matter for training and comparing forecasters? Compare the Brier score, log score and CRPS, including how CRPS relates to the Brier score and the pinball loss.""",
        "answer": r"""A scoring rule $S(F, y)$ (lower is better) is **proper** if, when outcomes follow $G$, the expected score $\mathbb E_{y\sim G}S(F,y)$ is minimized by reporting $F = G$; **strictly** proper if $G$ is the unique minimizer. It makes honesty optimal: a forecaster (or a model trained on the score) gains nothing by hedging or exaggerating, and comparing averages of the score ranks forecasters correctly in expectation. Improper example: absolute error on probabilities, $|p - y|$, is minimized by reporting 0 or 1, rewarding overconfidence.

**Brier** $(p-y)^2$: strictly proper, bounded, forgiving of confident errors; decomposes into reliability, resolution and uncertainty.

**Log score** $-\log p(y)$: strictly proper and local (depends only on the probability of what happened); expected excess over truth is $\mathrm{KL}(G\|F)$; unbounded, so one confident miss can dominate an average. Equals the training objective of likelihood-based models.

**CRPS** $\int(F(z)-\mathbb 1\{y\le z\})^2dz$: for real-valued outcomes. It equals the integral over thresholds $z$ of the Brier score for the binary events $\{y\le z\}$, and equals $2\int_0^1\rho_\tau(y - F^{-1}(\tau))\,d\tau$, the integrated pinball loss over quantile levels. It is in the units of $y$, reduces to MAE for point forecasts, and is defined for sample-based forecasts (energy form). Scale-dependent, so normalize before aggregating across series.""",
        "key_points": [
            "proper: expected score minimized by reporting the true distribution; strictly proper: uniquely",
            "matters: rewards honest forecasts, makes training and ranking by average score valid",
            "Brier is bounded; log score is local, unbounded, expected excess is KL divergence",
            "CRPS = integral of Brier over thresholds = integral of pinball loss over quantile levels (times 2)",
            "CRPS reduces to MAE for point forecasts; improper example |p - y| rewards 0/1 answers",
        ],
    },
    {
        "id": "ts-brier-proper-proof",
        "type": "math",
        "track": "timeseries",
        "concept": "Binary forecasts",
        "title": "Prove Brier and log score are proper; absolute score is not",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""An event happens with true probability $p$. You report $q$. Compute the expected Brier score, log score, and absolute score $|q - Y|$ as functions of $q$, find the minimizing $q$ in each case, and give the expected penalty for reporting $q\neq p$ under Brier and log score.""",
        "answer": r"""**Brier**: $\mathbb E[(q-Y)^2] = p(1-q)^2 + (1-p)q^2$. Derivative $-2p(1-q) + 2(1-p)q = 2(q-p)$, zero at $q=p$, second derivative $2>0$: unique minimum, strictly proper. Rewrite: $\mathbb E = (q-p)^2 + p(1-p)$, so the penalty for misreporting is exactly $(q-p)^2$ on top of the irreducible $p(1-p)$.

**Log score**: $\mathbb E[-\log] = -p\log q - (1-p)\log(1-q)$. Derivative $-p/q + (1-p)/(1-q) = 0 \Rightarrow q = p$; convex, so strictly proper. Penalty: $\mathrm{KL}(\mathrm{Bern}(p)\,\|\,\mathrm{Bern}(q))$, which goes to infinity as $q\to0$ or 1 when the event is possible.

**Absolute**: $\mathbb E|q-Y| = p(1-q) + (1-p)q = p + q(1-2p)$, linear in $q$. Minimized at $q=1$ if $p>1/2$ and $q=0$ if $p<1/2$: improper, it pushes a forecaster to round to certainty. (Absolute error is fine for *point* forecasts of real values, where it elicits the median, but not for probabilities.)

Both proper penalties are Bregman divergences; every proper score for binary events corresponds to a convex function in this way (Savage representation).""",
        "key_points": [
            "Brier expectation = (q - p)^2 + p(1 - p), minimized uniquely at q = p",
            "log score expectation minimized at q = p; excess penalty is KL(Bern(p) || Bern(q))",
            "absolute score expectation p + q(1 - 2p) is linear, so optimum is 0 or 1: improper",
            "strict propriety from strict convexity / unique minimizer",
        ],
    },
    {
        "id": "ts-invent-chronos",
        "type": "intuition",
        "track": "timeseries",
        "concept": "Deep & foundation models",
        "title": "Invent a language-model tokenizer for time series",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""You want to train an unmodified language-model architecture and loss (next-token cross-entropy over a finite vocabulary) on millions of time series from different domains and scales, and get probabilistic forecasts out. Design the tokenization and the forecasting procedure, then list what this design gives up.""",
        "answer": r"""**Design**
1. Make scales comparable: divide each series by a context statistic, e.g. mean absolute value $s$ (keeps 0 at 0 and signs intact; standardization also works but shifts zero).
2. Quantize: choose a fixed range (e.g. $[-15, 15]$ in scaled units) and $B$ uniform bins; each scaled value becomes the id of its nearest bin center. Reserve special tokens (padding for missing values / short contexts, end of sequence).
3. Train with ordinary next-token cross-entropy, so any LM architecture and training stack works unchanged.
4. Forecast by autoregressively sampling tokens, mapping ids back to bin centers and multiplying by $s$; many sample paths give quantiles and a full, possibly multimodal, predictive distribution without a parametric assumption.

**What it gives up**
- Precision: error up to half a bin width times $s$.
- Range: values beyond the range are clipped, so a context followed by a large regime change cannot be represented.
- Metric structure: cross-entropy treats predicting the adjacent bin as wrong as a distant one; the model must learn ordinality from data (alternatives: regression or distribution heads, label smoothing across bins).
- Speed: one token per time step, so long horizons need many decoding steps; patching and direct multi-step outputs fix this.
- Scaling fragility: a near-zero mean context or outliers distort $s$.
- No covariates or multivariate structure in the basic form.

This is essentially Chronos; patch-based decoders (TimesFM) and mixture-likelihood encoders (Moirai) take the other branches of these trade-offs.""",
        "key_points": [
            "per-series mean (absolute) scaling so different domains share one vocabulary",
            "uniform quantization over a fixed scaled range into B bins, plus special tokens",
            "train with plain next-token cross-entropy; forecast by sampling token paths and inverting the scaling",
            "loses precision (bin width), clips beyond the range, ignores ordinal distance between bins",
            "token-per-step decoding is slow for long horizons; patching / direct multi-step outputs address it",
        ],
    },
    {
        "id": "ts-hstep-variance",
        "type": "math",
        "track": "timeseries",
        "concept": "Classical models",
        "title": "h-step forecast error variance: AR(1), random walk, seasonal naive",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""For a stationary AR(1), $y_t = c + \phi y_{t-1} + \varepsilon_t$ with $\varepsilon_t\sim\mathcal N(0,\sigma^2)$ and $|\phi|<1$, derive the $h$-step point forecast and its error variance. What happens as $h\to\infty$, and as $\phi\to1$? Give the $h$-step standard deviations for the naive (random-walk) and seasonal-naive methods, and explain why intervals built this way are usually too narrow.""",
        "answer": r"""Let $\mu = c/(1-\phi)$. Iterating, $y_{T+h} - \mu = \phi^h(y_T-\mu) + \sum_{j=0}^{h-1}\phi^j\varepsilon_{T+h-j}$. So
$$\hat y_{T+h\mid T} = \mu + \phi^h(y_T - \mu),\qquad \mathrm{Var}(e_{T+h}) = \sigma^2\sum_{j=0}^{h-1}\phi^{2j} = \sigma^2\,\frac{1-\phi^{2h}}{1-\phi^2}.$$
As $h\to\infty$ the forecast reverts to the mean and the variance tends to the unconditional variance $\sigma^2/(1-\phi^2)$: intervals stop widening. In general, with MA($\infty$) weights $\psi_j$, $\mathrm{Var}(e_{T+h}) = \sigma^2\sum_{j<h}\psi_j^2$.

At $\phi=1$ (random walk) every $\psi_j = 1$ and the variance is $h\sigma^2$: the naive method's $\sigma_h = \sigma\sqrt h$, so intervals widen without bound. Seasonal naive repeats the value from one season back, so its error accumulates once per completed season: $\sigma_h = \sigma\sqrt{k+1}$ with $k = \lfloor (h-1)/m\rfloor$. The drift method adds slope uncertainty, $\sigma\sqrt{h(1+h/(T-1))}$. A 95% interval is $\hat y\pm1.96\,\sigma_h$.

Too narrow in practice because these formulas ignore parameter-estimation error, model-selection uncertainty, non-Gaussian or heteroskedastic errors, and structural breaks. Remedies: simulate future paths by bootstrapping residuals (allows asymmetric intervals), check empirical coverage per horizon on a rolling-origin backtest, and recalibrate if needed.""",
        "key_points": [
            "AR(1) h-step forecast mu + phi^h (y_T - mu): exponential reversion to the mean",
            "error variance sigma^2 (1 - phi^{2h}) / (1 - phi^2), tending to the unconditional variance sigma^2/(1 - phi^2)",
            "random walk (phi = 1): variance h sigma^2, naive sigma_h = sigma sqrt(h); seasonal naive sigma sqrt(k+1), k = floor((h-1)/m)",
            "general form: sigma^2 times the sum of squared MA(infinity) weights up to h-1",
            "intervals too narrow: ignore parameter/model uncertainty and non-Gaussian errors; bootstrap paths and check coverage per horizon",
        ],
        "source": "https://otexts.com/fpp3/prediction-intervals.html",
        "links": [{"label": "FPP3 5.5 Distributional forecasts and prediction intervals", "url": "https://otexts.com/fpp3/prediction-intervals.html"}],
    },
    {
        "id": "ts-deep-forecasters",
        "type": "recall",
        "track": "timeseries",
        "concept": "Deep & foundation models",
        "title": "Why a linear model beat forecasting transformers (DLinear, PatchTST)",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""In 2022 a one-layer linear model (DLinear) beat Informer, Autoformer and FEDformer on the standard long-horizon forecasting benchmarks. Why could that happen? What did PatchTST change to make transformers competitive again, and what lessons should you apply when someone shows you a new deep forecaster?""",
        "answer": r"""**DLinear** (Zeng et al.) splits the look-back window into a moving-average trend and a remainder, and maps each to the whole horizon with one linear layer (direct multi-step), shared across variables by default.

**Why it won**: (1) the benchmark datasets (ETT, Electricity, Traffic, Weather, Exchange, ILI) are dominated by trend and seasonality, which a linear map of the recent window captures; (2) self-attention is permutation-invariant, and positional encodings only partly restore temporal order, while a single time step carries little meaning, so point-wise attention mostly fits noise; (3) the transformers overfit and did not improve with longer look-back windows, while the linear models did; (4) earlier papers compared against weak baselines, so much of the reported gain came from direct multi-step output rather than attention.

**PatchTST** (Nie et al.): tokens are patches (e.g. 16 steps with stride 8), so a token carries local shape, the sequence is shorter, and long look-backs become affordable. Channel independence (each variable processed separately with shared weights) cuts overfitting, instance normalization (RevIN-style) handles level shifts, and masked-patch pretraining helps transfer. iTransformer goes the other way and uses each variable's whole series as one token, with attention across variables. Patching carried over to foundation models (TimesFM, Moirai).

**Lessons**: always include strong simple baselines (seasonal naive, ETS, a linear/DLinear model, gradient-boosted trees on lags); tune the look-back for every model; report scaled metrics per dataset and horizon; use several seeds and rolling origins; check normalization and split leakage. A few standard benchmarks with strong periodicity do not show that an architecture forecasts well in general.""",
        "key_points": [
            "DLinear: trend/remainder decomposition plus one linear layer from look-back to horizon (direct multi-step)",
            "benchmarks are trend/seasonality dominated; point-wise attention is permutation-invariant and overfits",
            "transformers did not benefit from longer look-backs; gains came from direct multi-step output and weak baselines",
            "PatchTST: patch tokens, channel independence, instance normalization, masked pretraining",
            "evaluate with strong simple baselines, tuned look-backs, scaled per-dataset/horizon metrics, multiple seeds",
        ],
        "source": "https://arxiv.org/abs/2205.13504",
        "links": [
            {"label": "DLinear (arXiv 2205.13504)", "url": "https://arxiv.org/abs/2205.13504"},
            {"label": "PatchTST (arXiv 2211.14730)", "url": "https://arxiv.org/abs/2211.14730"},
        ],
    },
    {
        "id": "ts-backtransform-bias",
        "type": "puzzle",
        "track": "timeseries",
        "concept": "Probabilistic forecasting",
        "title": "Back-transforming a log forecast: median vs mean",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""You model log sales. For next month the forecast distribution of **log** sales is normal with mean 4.0 and variance 0.5. Exponentiating the mean gives $e^{4}\approx 54.60$. What is the **mean** of the forecast distribution of sales itself? (2 decimals)""",
        "final_answer": "70.11",
        "accept": ["exp(4.25)", "e^4.25", "70.1"],
        "answer_tol": 0.02,
        "answer": r"""If $\log Y\sim\mathcal N(\mu,\sigma^2)$ then $\mathbb E[Y] = e^{\mu+\sigma^2/2} = e^{4.25}\approx 70.11$.

$e^{\mu} = 54.60$ is the **median**: $\exp$ is monotone, so it maps quantiles to quantiles but not means to means (Jensen: $\mathbb E[e^W] > e^{\mathbb E W}$). The gap here is 28%. FPP3's bias adjustment uses the second-order approximation $e^{\mu}(1+\sigma^2/2) = 68.25$, which is close for small $\sigma^2$ and for general Box-Cox transformations.

When it matters: (1) forecasts that will be **summed** (stores to region, days to month) must be means, because medians do not add; (2) the right functional depends on the metric: the median minimizes MAE, the mean minimizes RMSE; (3) prediction intervals need no adjustment: back-transform the endpoints, and the interval becomes asymmetric on the original scale. The adjustment grows with forecast variance, so it is largest at long horizons.""",
        "source": "https://otexts.com/fpp3/ftransformations.html",
        "links": [{"label": "FPP3 5.6 Forecasting using transformations", "url": "https://otexts.com/fpp3/ftransformations.html"}],
    },
]
