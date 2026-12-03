# Causal inference track: SCMs, do-calculus, adjustment, propensity methods, IV, DiD,
# counterfactuals, DoWhy, discovery, and causal structure for LLM forecasters.

ITEMS = [
    # ------------------------------------------------------------------ code
    {
        "id": "cau-backdoor-adjust",
        "type": "code",
        "track": "causal",
        "concept": "Adjustment",
        "title": "Backdoor adjustment from a discrete joint table",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""You observe a binary treatment $X$, binary outcome $Y$ and a discrete covariate $Z$ that satisfies the backdoor criterion. Implement `backdoor_adjust(table)`:

- `table[z, x, y]`: array of shape `(nZ, 2, 2)` holding either joint probabilities or raw counts (normalize it yourself).
- Return a dict with
  - `"p_do1"`: $P(Y{=}1\mid do(X{=}1)) = \sum_z P(Y{=}1\mid X{=}1, z)\,P(z)$
  - `"p_do0"`: same for $X=0$
  - `"ate"`: `p_do1 - p_do0`
  - `"naive"`: $P(Y{=}1\mid X{=}1) - P(Y{=}1\mid X{=}0)$ (no adjustment)

Assume positivity: every $(z, x)$ cell has positive mass.

**Example** (kidney stones: $Z$ = stone size, $X{=}1$ treatment A, $X{=}0$ treatment B)
```
t = np.array([[[36, 234], [6, 81]], [[25, 55], [71, 192]]])
backdoor_adjust(t) -> {"p_do1": 0.83255, "p_do0": 0.77888, "ate": 0.05367, "naive": -0.04571}
```""",
        "starter": "def backdoor_adjust(table):\n    import numpy as np\n    pass\n",
        "solution": "def backdoor_adjust(table):\n    import numpy as np\n    p = np.asarray(table, dtype=float)\n    p = p / p.sum()\n    pz = p.sum(axis=(1, 2))\n    py1 = p[:, :, 1] / p.sum(axis=2)          # P(Y=1 | z, x), shape (nZ, 2)\n    do = (pz[:, None] * py1).sum(axis=0)       # [do(X=0), do(X=1)]\n    px = p.sum(axis=(0, 2))\n    cond = p[:, :, 1].sum(axis=0) / px         # P(Y=1 | x)\n    return {\"p_do1\": float(do[1]), \"p_do0\": float(do[0]), \"ate\": float(do[1] - do[0]),\n            \"naive\": float(cond[1] - cond[0])}\n",
        "tests": [
            {"call": "backdoor_adjust(np.array([[[36, 234], [6, 81]], [[25, 55], [71, 192]]]))", "expect": "{'p_do1': 0.8325462173856037, 'p_do0': 0.778875, 'ate': 0.05367121738560378, 'naive': -0.045714285714285714}"},
            {"call": "backdoor_adjust(np.array([[[0.10,0.05],[0.02,0.03]],[[0.05,0.05],[0.10,0.10]],[[0.02,0.08],[0.10,0.30]]]))", "expect": "{'p_do1': 0.645, 'p_do0': 0.6166666666666667, 'ate': 0.02833333333333332, 'naive': 0.1472527472527474}"},
            {"call": "backdoor_adjust(10 * np.array([[[0.10,0.05],[0.02,0.03]],[[0.05,0.05],[0.10,0.10]],[[0.02,0.08],[0.10,0.30]]]))['ate']", "expect": "0.02833333333333332", "hidden": True},
            {"call": "backdoor_adjust(np.array([[[pz*px*(1-q), pz*px*q] for px, q in zip([0.4, 0.6], qs)] for pz, qs in zip([0.3, 0.7], [[0.2, 0.5], [0.6, 0.9]])]))", "check": "abs(out['ate'] - out['naive']) < 1e-12 and abs(out['ate'] - 0.3) < 1e-12", "hidden": True},
            {"call": "backdoor_adjust(np.array([[[1, 1], [1, 1]]]))", "expect": "{'p_do1': 0.5, 'p_do0': 0.5, 'ate': 0.0, 'naive': 0.0}", "hidden": True},
        ],
        "answer": r"""Compute $P(z)$ from the margin, $P(Y{=}1\mid x,z)$ per cell, then average the stratum-specific rates with the **population** weights $P(z)$. The naive contrast instead weights by $P(z\mid x)$: $P(y\mid x) = \sum_z P(y\mid x,z)P(z\mid x)$. They differ exactly when $Z$ and $X$ are dependent.

In the kidney-stone data (recovered/treated: A 81/87 small, 192/263 large; B 234/270 small, 55/80 large), A is better in both strata (93% vs 87% small, 73% vs 69% large) but worse overall (78% vs 83%) because A was given mostly to large stones (263 of 350), which have worse outcomes. Adjusting with $P(\text{small}) = 357/700 = 0.51$ gives $0.8325 - 0.7789$: A is better by +5.4 points. Whether to adjust is a causal question, not a statistical one: if $Z$ were a mediator (e.g. post-treatment blood pressure), the unadjusted contrast would be the right total effect.

Pitfalls: normalizing per stratum instead of globally; empty cells (positivity failure) make $P(y\mid x,z)$ undefined; with many strata use a model (outcome regression / g-formula) instead of cell means.""",
    },
    {
        "id": "cau-frontdoor-adjust",
        "type": "code",
        "track": "causal",
        "concept": "Adjustment",
        "title": "Front-door adjustment with a hidden confounder",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Graph: $U \to X$, $U\to Y$ ($U$ unobserved), $X \to M \to Y$, with no other edges. $M$ satisfies the front-door criterion. Implement `frontdoor_adjust(table)`:

- `table[x, m, y]`: joint probabilities or counts over observed binary $X$, discrete $M$ (any number of levels), binary $Y$.
- Return `np.array([P(Y=1 | do(X=0)), P(Y=1 | do(X=1))])` using
$$P(y\mid do(x)) = \sum_m P(m\mid x)\sum_{x'} P(y\mid x', m)\,P(x').$$

Assume all conditionals are defined. The test harness provides `_fd_scm(pu, px_u, pm_x, py_mu)`, which simulates the binary SCM and returns `(observed_joint, true_do_probs)`, so you can check yourself.

**Example**
```
J, truth = _fd_scm(0.3, [0.2, 0.8], [0.1, 0.7], [[0.2, 0.6], [0.5, 0.9]])
frontdoor_adjust(J)   -> array([0.35, 0.53])      # equals truth; naive P(Y|X) gives 0.27 vs 0.66
```""",
        "starter": "def frontdoor_adjust(table):\n    import numpy as np\n    pass\n",
        "solution": "def frontdoor_adjust(table):\n    import numpy as np\n    p = np.asarray(table, dtype=float)\n    p = p / p.sum()\n    px = p.sum(axis=(1, 2))                       # P(x')\n    pm_x = p.sum(axis=2) / px[:, None]            # P(m | x), shape (2, nM)\n    py_xm = p[:, :, 1] / p.sum(axis=2)            # P(y=1 | x', m), shape (2, nM)\n    inner = (py_xm * px[:, None]).sum(axis=0)     # sum_x' P(y|x',m) P(x'), shape (nM,)\n    return pm_x @ inner\n",
        "setup": "def _fd_scm(pu, px_u, pm_x, py_mu):\n    import itertools\n    J = np.zeros((2, 2, 2))\n    for u, x, m, y in itertools.product((0, 1), repeat=4):\n        pr = (pu if u else 1 - pu) * (px_u[u] if x else 1 - px_u[u]) * (pm_x[x] if m else 1 - pm_x[x]) * (py_mu[m][u] if y else 1 - py_mu[m][u])\n        J[x, m, y] += pr\n    truth = np.array([sum((pu if u else 1 - pu) * (pm_x[x] if m else 1 - pm_x[x]) * py_mu[m][u] for u in (0, 1) for m in (0, 1)) for x in (0, 1)])\n    return J, truth\n",
        "tests": [
            {"call": "frontdoor_adjust(_fd_scm(0.3, [0.2, 0.8], [0.1, 0.7], [[0.2, 0.6], [0.5, 0.9]])[0])", "expect": "np.array([0.35, 0.53])", "tol": 1e-9},
            {"call": "frontdoor_adjust(np.array([[[0.4248, 0.1332], [0.0286, 0.0334]], [[0.0624, 0.0516], [0.0658, 0.2002]]]))", "expect": "np.array([0.35, 0.53])", "tol": 1e-9},
            {"call": "(lambda r: (frontdoor_adjust(r[0] * 5000), r[1]))(_fd_scm(0.6, [0.1, 0.7], [0.3, 0.9], [[0.1, 0.4], [0.7, 0.8]]))", "check": "np.allclose(out[0], out[1], atol=1e-9)", "hidden": True},
            {"call": "(lambda r: (frontdoor_adjust(r[0]), r[1]))(_fd_scm(0.5, [0.05, 0.95], [0.2, 0.6], [[0.3, 0.3], [0.6, 0.6]]))", "check": "np.allclose(out[0], out[1], atol=1e-9) and abs(out[0][1] - out[0][0] - 0.12) < 1e-9", "hidden": True},
            {"call": "frontdoor_adjust(np.array([[[0.1, 0.1], [0.05, 0.05], [0.1, 0.0]], [[0.05, 0.05], [0.1, 0.2], [0.0, 0.2]]]))", "check": "out.shape == (2,) and np.allclose(out, [0.55, 0.5833333333333333])", "hidden": True},
        ],
        "answer": r"""Two backdoor adjustments chained: (1) $X\to M$ has no open backdoor path (the only one, $X\leftarrow U\to Y\leftarrow M$, is blocked by the collider $Y$), so $P(m\mid do(x)) = P(m\mid x)$. (2) $M\to Y$ is confounded via $M\leftarrow X\leftarrow U\to Y$, and $X$ blocks it, so $P(y\mid do(m)) = \sum_{x'}P(y\mid x',m)P(x')$. Since $X$ affects $Y$ only through $M$, compose: $P(y\mid do(x)) = \sum_m P(m\mid do(x))\,P(y\mid do(m))$.

Vectorized: `pm_x @ inner` with `inner[m]` the backdoor-adjusted effect of $m$. Note the inner sum uses the marginal $P(x')$, not $P(x'\mid m)$.

The front-door criterion needs: $M$ intercepts all directed paths $X\to Y$; no unblocked backdoor $X$ to $M$; all backdoor paths $M$ to $Y$ blocked by $X$. Classic story: smoking $\to$ tar $\to$ cancer with an unobserved genotype. It is rare in practice because full mediation with an unconfounded mediator is a strong assumption, but it shows identification is possible despite an unobserved confounder, and is a special case of do-calculus (complete via the ID algorithm). DoWhy exposes it as a front-door estimand (e.g. `frontdoor.two_stage_regression`).""",
    },
    {
        "id": "cau-ipw-ate-att",
        "type": "code",
        "track": "causal",
        "concept": "Propensity methods",
        "title": "IPW estimators: Horvitz-Thompson, Hajek, clipping, ATT",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Given outcomes `y`, binary treatment `t` and propensity scores `e` $= P(T{=}1\mid X)$ (all 1-D arrays of length $n$), implement `ipw_estimate(y, t, e, estimand="ate", normalize=False, clip=None)`:

1. If `clip` is a float $c$, first clip `e` to $[c, 1-c]$.
2. `estimand == "ate"`:
   - `normalize=False` (Horvitz-Thompson): $\frac1n\sum \frac{t_iy_i}{e_i} - \frac1n\sum\frac{(1-t_i)y_i}{1-e_i}$
   - `normalize=True` (Hajek / self-normalized): $\frac{\sum t_iy_i/e_i}{\sum t_i/e_i} - \frac{\sum (1-t_i)y_i/(1-e_i)}{\sum (1-t_i)/(1-e_i)}$
3. `estimand == "att"`: mean of $y$ over treated units minus the weighted mean of control outcomes with weights $e_i/(1-e_i)$ (self-normalized; `normalize` is ignored).

Return a float.

**Example**
```
y = np.array([3., 1., 4., 2., 5., 0.]); t = np.array([1, 1, 1, 0, 0, 0])
e = np.array([0.8, 0.5, 0.25, 0.5, 0.75, 0.2])
ipw_estimate(y, t, e)                  -> -0.375
ipw_estimate(y, t, e, normalize=True)  -> -0.3103448...
```""",
        "starter": "def ipw_estimate(y, t, e, estimand=\"ate\", normalize=False, clip=None):\n    import numpy as np\n    pass\n",
        "solution": "def ipw_estimate(y, t, e, estimand=\"ate\", normalize=False, clip=None):\n    import numpy as np\n    y = np.asarray(y, dtype=float)\n    t = np.asarray(t, dtype=float)\n    e = np.asarray(e, dtype=float)\n    if clip is not None:\n        e = np.clip(e, clip, 1.0 - clip)\n    if estimand == \"att\":\n        c = t == 0\n        w = e[c] / (1.0 - e[c])\n        return float(y[t == 1].mean() - np.sum(w * y[c]) / np.sum(w))\n    w1 = t / e\n    w0 = (1.0 - t) / (1.0 - e)\n    if normalize:\n        return float(np.sum(w1 * y) / np.sum(w1) - np.sum(w0 * y) / np.sum(w0))\n    return float(np.mean(w1 * y) - np.mean(w0 * y))\n",
        "setup": "_y = np.array([3., 1., 4., 2., 5., 0.])\n_t = np.array([1, 1, 1, 0, 0, 0])\n_e = np.array([0.8, 0.5, 0.25, 0.5, 0.75, 0.2])\n",
        "tests": [
            {"call": "ipw_estimate(_y, _t, _e)", "expect": "-0.375"},
            {"call": "ipw_estimate(_y, _t, _e, normalize=True)", "expect": "-0.31034482758620685"},
            {"call": "ipw_estimate(_y, _t, _e, estimand='att')", "expect": "-1.3333333333333335", "hidden": True},
            {"call": "ipw_estimate(_y, _t, _e, clip=0.3)", "expect": "-0.17460317460317398", "hidden": True},
            {"call": "(lambda x: (lambda e: (lambda t: ipw_estimate(2 * t + 3 * x + np.random.randn(20000), t, e, normalize=True))((np.random.rand(20000) < e).astype(float)))(1 / (1 + np.exp(-x))))(np.random.randn(20000))", "check": "abs(out - 2.0) < 0.15", "hidden": True},
            {"call": "(lambda x: (lambda e: (lambda t: (ipw_estimate((1 + x) * t + 3 * x + np.random.randn(20000), t, e, estimand='att'), (1 + x[t == 1]).mean()))((np.random.rand(20000) < e).astype(float)))(1 / (1 + np.exp(-x))))(np.random.randn(20000))", "check": "abs(out[0] - out[1]) < 0.2", "hidden": True},
        ],
        "answer": r"""Why it works: under unconfoundedness and positivity, $\mathbb E[TY/e(X)] = \mathbb E\big[\mathbb E[T\mid X]\,\mathbb E[Y(1)\mid X]/e(X)\big] = \mathbb E[Y(1)]$. Weighting builds a pseudo-population where $T$ is independent of $X$.

**HT vs Hajek**: HT is unbiased with true propensities but not invariant to shifting $y$ by a constant (weights do not sum to $n$ in-sample), so its variance can be huge. Hajek normalizes the weights per arm: slightly biased, usually much lower variance; it equals weighted least squares of $y$ on $t$ and is what "stabilized weights" ($P(T{=}t)/P(T{=}t\mid X)$) give in a weighted regression.

**Clipping/trimming**: extreme $e$ near 0 or 1 creates huge weights (practical positivity violations). Clipping trades bias for variance; trimming units outside $[c, 1-c]$ changes the estimand to the overlap population. Diagnose with propensity histograms and effective sample size $(\sum w)^2/\sum w^2$.

**ATT**: treated units represent themselves (weight 1); controls are reweighted by the odds $e/(1-e)$ to look like the treated. ATT needs only $Y(0)\perp T\mid X$ and $e(x) < 1$.

Doubly robust (AIPW) adds an outcome model and stays consistent if either model is right.""",
    },
    {
        "id": "cau-did",
        "type": "code",
        "track": "causal",
        "concept": "Quasi-experiments",
        "title": "Difference-in-differences (2x2)",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `did(y, treated, post)` for the canonical 2x2 design: `y` outcomes, `treated` in $\{0,1\}$ (group), `post` in $\{0,1\}$ (period), all 1-D arrays of the same length (repeated cross-section or panel rows). Return
$$\hat\tau = (\bar y_{T,\text{post}} - \bar y_{T,\text{pre}}) - (\bar y_{C,\text{post}} - \bar y_{C,\text{pre}}).$$

**Example**
```
y       = [10, 12, 15, 17,  8, 6, 9, 9]
treated = [ 1,  1,  1,  1,  0, 0, 0, 0]
post    = [ 0,  0,  1,  1,  0, 0, 1, 1]
did(...) -> 3.0          # (16 - 11) - (9 - 7)
```""",
        "starter": "def did(y, treated, post):\n    import numpy as np\n    pass\n",
        "solution": "def did(y, treated, post):\n    import numpy as np\n    y = np.asarray(y, dtype=float)\n    g = np.asarray(treated)\n    p = np.asarray(post)\n    m = lambda a, b: y[(g == a) & (p == b)].mean()\n    return float((m(1, 1) - m(1, 0)) - (m(0, 1) - m(0, 0)))\n",
        "tests": [
            {"call": "did(np.array([10, 12, 15, 17, 8, 6, 9, 9]), np.array([1, 1, 1, 1, 0, 0, 0, 0]), np.array([0, 0, 1, 1, 0, 0, 1, 1]))", "expect": "3.0"},
            {"call": "did(np.array([5., 7., 5., 7.]), np.array([1, 1, 0, 0]), np.array([0, 1, 0, 1]))", "expect": "0.0"},
            {"call": "did(np.array([1., 2., 3., 10., 4., 4., 4.]), np.array([0, 0, 1, 1, 1, 0, 1]), np.array([0, 1, 0, 1, 1, 0, 0]))", "expect": "4.0", "hidden": True},
            {"call": "(lambda g, p: (lambda y: (did(y, g, p), np.linalg.lstsq(np.column_stack([np.ones(200), g, p, g * p]), y, rcond=None)[0][3]))(1 + 2 * g + 0.5 * p + 1.7 * g * p + np.random.randn(200)))(np.random.randint(0, 2, 200).astype(float), np.random.randint(0, 2, 200).astype(float))", "check": "abs(out[0] - out[1]) < 1e-9", "hidden": True},
        ],
        "answer": r"""Four cell means, two differences. The same number is the OLS coefficient on `treated*post` in $y = \beta_0 + \beta_1 G + \beta_2 P + \tau\, G P + \varepsilon$ (saturated model), which also gives standard errors; cluster them at the unit/group level because outcomes are serially correlated.

**Identifying assumption: parallel trends.** Absent treatment, the treated group's mean would have moved like the control group's: $\mathbb E[Y_{\text{post}}(0) - Y_{\text{pre}}(0)\mid G=1] = \mathbb E[\cdot\mid G=0]$. It allows level differences (time-invariant confounding is differenced out) but not group-specific shocks or trends. Also needed: no anticipation, no spillovers (SUTVA), stable composition. The estimand is the **ATT** in the post period.

Checks: pre-period event-study coefficients near zero (supportive, not proof); placebo outcomes or fake treatment dates. Pitfalls: with staggered adoption and heterogeneous effects, two-way fixed-effects regressions implicitly use already-treated units as controls and can put negative weights on some effects (Goodman-Bacon decomposition); use Callaway-Sant'Anna or Sun-Abraham style estimators. Parallel trends is scale-dependent: it can hold in levels but not in logs.""",
    },
    {
        "id": "cau-2sls",
        "type": "code",
        "track": "causal",
        "concept": "Quasi-experiments",
        "title": "Two-stage least squares IV estimate",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `tsls(y, d, Z, X=None)` returning the 2SLS coefficient on the endogenous regressor $d$.

- `y`, `d`: shape `(n,)`. `Z`: instruments, shape `(n,)` or `(n, k)` with $k\ge 1$. `X`: exogenous controls `(n, p)` or `None`.
- Always include an intercept. Stage 1: regress $d$ on $[1, Z, X]$, take fitted $\hat d$. Stage 2: regress $y$ on $[1, \hat d, X]$. Return the coefficient on $\hat d$ as a float.

**Example**
```
tsls(np.array([1., 2., 4., 4.]), np.array([0., 1., 1., 1.]), np.array([0., 0., 1., 1.]))  -> 5.0
# Wald: (E[y|z=1] - E[y|z=0]) / (E[d|z=1] - E[d|z=0]) = (4 - 1.5) / (1 - 0.5)
```""",
        "starter": "def tsls(y, d, Z, X=None):\n    import numpy as np\n    pass\n",
        "solution": "def tsls(y, d, Z, X=None):\n    import numpy as np\n    y = np.asarray(y, dtype=float)\n    d = np.asarray(d, dtype=float)\n    Z = np.asarray(Z, dtype=float)\n    n = y.shape[0]\n    if Z.ndim == 1:\n        Z = Z[:, None]\n    ones = np.ones((n, 1))\n    exo = ones if X is None else np.column_stack([ones, np.asarray(X, dtype=float)])\n    Zf = np.column_stack([exo[:, :1], Z, exo[:, 1:]])\n    d_hat = Zf @ np.linalg.lstsq(Zf, d, rcond=None)[0]\n    W = np.column_stack([exo[:, :1], d_hat, exo[:, 1:]])\n    beta = np.linalg.lstsq(W, y, rcond=None)[0]\n    return float(beta[1])\n",
        "tests": [
            {"call": "tsls(np.array([1., 2., 4., 4.]), np.array([0., 1., 1., 1.]), np.array([0., 0., 1., 1.]))", "expect": "5.0"},
            {"call": "(lambda z, d, y: (tsls(y, d, z), np.cov(z, y)[0, 1] / np.cov(z, d)[0, 1]))(np.array([1., 2., 3., 4., 5.]), np.array([2., 1., 4., 3., 6.]), np.array([1., 3., 2., 5., 4.]))", "check": "abs(out[0] - out[1]) < 1e-9"},
            {"call": "(lambda z, u, e1, e2: tsls(2 * (z + u + e1) + 3 * u + e2, z + u + e1, z))(np.random.randn(20000), np.random.randn(20000), np.random.randn(20000), np.random.randn(20000))", "check": "abs(out - 2.0) < 0.1", "hidden": True},
            {"call": "(lambda X, z, u: (lambda d: (lambda y: (tsls(y, d, z, X), np.linalg.solve(np.column_stack([np.ones(300), z, X]).T @ np.column_stack([np.ones(300), d, X]), np.column_stack([np.ones(300), z, X]).T @ y)[1]))(1.5 * d + X @ np.array([1., -2.]) + u + np.random.randn(300)))(0.8 * z + X[:, 0] + u + np.random.randn(300)))(np.random.randn(300, 2), np.random.randn(300), np.random.randn(300))", "check": "abs(out[0] - out[1]) < 1e-8", "hidden": True},
            {"call": "(lambda Zi, X, u: (lambda d: (lambda y: (lambda Zf, W: (tsls(y, d, Zi, X), np.linalg.solve(W.T @ Zf @ np.linalg.solve(Zf.T @ Zf, Zf.T @ W), W.T @ Zf @ np.linalg.solve(Zf.T @ Zf, Zf.T @ y))[1]))(np.column_stack([np.ones(250), Zi, X]), np.column_stack([np.ones(250), d, X])))(-1.0 * d + 0.5 * X[:, 0] + u + np.random.randn(250)))(Zi @ np.array([0.7, -0.4]) + u + np.random.randn(250)))(np.random.randn(250, 2), np.random.randn(250, 1), np.random.randn(250))", "check": "abs(out[0] - out[1]) < 1e-8", "hidden": True},
        ],
        "answer": r"""Stage 1 keeps only the variation in $d$ driven by the instruments (and controls); stage 2 regresses $y$ on that exogenous part. Closed form: $\hat\beta = (W^\top P_Z W)^{-1}W^\top P_Z y$ with $P_Z$ the projection onto $[1, Z, X]$. Just-identified ($k=1$, no controls) it reduces to the Wald/covariance ratio $\mathrm{Cov}(z,y)/\mathrm{Cov}(z,d)$. Controls must appear in **both** stages; leaving them out of stage 1 makes $\hat d$ correlated with the stage-2 residual and biases $\hat\beta$.

Pitfalls: the naive stage-2 standard errors are wrong (they use $\hat d$ residuals), so compute residuals with the actual $d$; weak instruments (first-stage F below ~10) bias 2SLS toward OLS and make inference unreliable; adding many weak instruments makes it worse. In the simulation OLS gives ~3.0 (confounded by $u$), 2SLS ~2.0.

Assumptions: relevance, exclusion, independence; with heterogeneous effects plus monotonicity the estimand is the LATE for compliers.""",
    },
    {
        "id": "cau-d-separation",
        "type": "code",
        "track": "causal",
        "concept": "Graphs & d-separation",
        "title": "d-separation via the moralized ancestral graph",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Implement `d_separated(edges, X, Y, Z)` for a DAG.

- `edges`: list of `(u, v)` pairs meaning $u\to v$; node names are strings.
- `X`, `Y`, `Z`: lists of node names (disjoint; `Z` may be empty). Nodes may appear in the query without appearing in any edge.
- Return `True` iff $X \perp\!\!\!\perp_d Y \mid Z$.

The harness also defines two test DAGs as edge lists: `MBIAS` (X <- A -> M <- B -> Y) and `G8` (Z1->X, Z1->Z3, Z2->Z3, Z2->Y, Z3->X, Z3->Y, X->W, W->Y).

Suggested method (Lauritzen): (1) keep only $X\cup Y\cup Z$ and their ancestors; (2) moralize: connect every pair of parents of a common child, drop directions; (3) delete $Z$; (4) $X$ and $Y$ are d-separated iff disconnected.

**Example**
```
d_separated([("A","B"), ("C","B"), ("B","D")], ["A"], ["C"], [])     -> True    # collider blocks
d_separated([("A","B"), ("C","B"), ("B","D")], ["A"], ["C"], ["D"])  -> False   # conditioning on a descendant opens it
```""",
        "starter": "def d_separated(edges, X, Y, Z):\n    pass\n",
        "solution": "def d_separated(edges, X, Y, Z):\n    import itertools\n    X, Y, Z = set(X), set(Y), set(Z)\n    parents = {}\n    for u, v in edges:\n        parents.setdefault(v, set()).add(u)\n    anc, stack = set(), list(X | Y | Z)\n    while stack:\n        n = stack.pop()\n        if n not in anc:\n            anc.add(n)\n            stack.extend(parents.get(n, ()))\n    adj = {n: set() for n in anc}\n    for v in anc:\n        ps = list(parents.get(v, ()))\n        for p in ps:\n            adj[p].add(v)\n            adj[v].add(p)\n        for a, b in itertools.combinations(ps, 2):\n            adj[a].add(b)\n            adj[b].add(a)\n    seen, stack = set(), [x for x in X if x not in Z]\n    while stack:\n        n = stack.pop()\n        if n in seen:\n            continue\n        if n in Y:\n            return False\n        seen.add(n)\n        stack.extend(m for m in adj[n] if m not in Z and m not in seen)\n    return True\n",
        "setup": "G8 = [('Z1','X'),('Z1','Z3'),('Z2','Z3'),('Z2','Y'),('Z3','X'),('Z3','Y'),('X','W'),('W','Y')]\nMBIAS = [('A','X'),('A','M'),('B','M'),('B','Y')]\n",
        "tests": [
            {"call": "d_separated([('A','B'), ('C','B'), ('B','D')], ['A'], ['C'], [])", "expect": "True"},
            {"call": "d_separated([('A','B'), ('C','B'), ('B','D')], ['A'], ['C'], ['D'])", "expect": "False"},
            {"call": "[d_separated([('A','B'), ('B','C')], ['A'], ['C'], z) for z in ([], ['B'])]", "expect": "[False, True]"},
            {"call": "[d_separated(MBIAS, ['X'], ['Y'], z) for z in ([], ['M'], ['M', 'A'])]", "expect": "[True, False, True]", "hidden": True},
            {"call": "[d_separated(G8, ['Z1'], ['Y'], ['Z3', 'X']), d_separated(G8, ['Z1'], ['Y'], ['Z3', 'X', 'Z2'])]", "expect": "[False, True]", "hidden": True},
            {"call": "[d_separated(G8, ['X'], ['Y'], ['Z3', 'W']), d_separated(G8, ['X'], ['Y'], ['Z3', 'W', 'Z1']), d_separated(G8, ['X'], ['Y'], ['W', 'Z1', 'Z2'])]", "expect": "[False, True, False]", "hidden": True},
            {"call": "[d_separated([('A','B')], ['A'], ['Q'], []), d_separated([('A','B'), ('C','B'), ('B','D')], ['A', 'C'], ['D'], ['B'])]", "expect": "[True, True]", "hidden": True},
        ],
        "answer": r"""Why the moral-graph method works: restricting to the ancestral set drops colliders that are not ancestors of $Z$ (those block paths anyway); "marrying" parents encodes that conditioning on a common child (or its descendant, which is in the ancestral set) connects its parents; deleting $Z$ blocks chains and forks through observed nodes. Cost $O(|V|+|E|)$ plus the moralization, which is quadratic in in-degree.

Rules to state out loud: a path is blocked by $Z$ if it contains a chain $a\to m\to b$ or fork $a\leftarrow m\to b$ with $m\in Z$, or a collider $a\to m\leftarrow b$ with neither $m$ nor any descendant of $m$ in $Z$. The alternative algorithm is Bayes-ball / reachability (Koller and Friedman), linear time without moralizing.

Use cases: read off implied conditional independences to test a DAG against data (what DoWhy's graph refutation and the PC algorithm rely on), and check the backdoor criterion: $Z$ (no descendants of $X$) d-separates $X$ and $Y$ in the graph with $X$'s outgoing edges removed. In `G8` the minimal sets {Z3, Z1} or {Z3, Z2} work, but {Z3} alone opens $X\leftarrow Z1\to Z3\leftarrow Z2\to Y$.""",
    },
    {
        "id": "cau-ate-att-decomposition",
        "type": "code",
        "track": "causal",
        "concept": "Potential outcomes",
        "title": "ATE, ATT, ATC and the selection-bias decomposition",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""In a simulation you know both potential outcomes. Implement `effects(y0, y1, t)` (1-D arrays; `t` binary) returning a dict:

- `"ate"`: mean of $y_1 - y_0$ over all units
- `"att"`: mean of $y_1 - y_0$ over treated units
- `"atc"`: mean over control units
- `"naive"`: observed difference in means $\bar Y_{\text{obs}}\mid T{=}1 - \bar Y_{\text{obs}}\mid T{=}0$, where the observed outcome is $y_1$ if treated, else $y_0$
- `"selection_bias"`: mean of $y_0$ over treated minus mean of $y_0$ over controls

(You should find `naive == att + selection_bias` exactly.)

**Example**
```
effects(np.array([1., 2., 3., 4.]), np.array([2., 4., 3., 8.]), np.array([1, 1, 0, 0]))
  -> {"ate": 1.75, "att": 1.5, "atc": 2.0, "naive": -0.5, "selection_bias": -2.0}
```""",
        "starter": "def effects(y0, y1, t):\n    import numpy as np\n    pass\n",
        "solution": "def effects(y0, y1, t):\n    import numpy as np\n    y0 = np.asarray(y0, dtype=float)\n    y1 = np.asarray(y1, dtype=float)\n    t = np.asarray(t).astype(bool)\n    tau = y1 - y0\n    return {\n        \"ate\": float(tau.mean()),\n        \"att\": float(tau[t].mean()),\n        \"atc\": float(tau[~t].mean()),\n        \"naive\": float(y1[t].mean() - y0[~t].mean()),\n        \"selection_bias\": float(y0[t].mean() - y0[~t].mean()),\n    }\n",
        "tests": [
            {"call": "effects(np.array([1., 2., 3., 4.]), np.array([2., 4., 3., 8.]), np.array([1, 1, 0, 0]))", "expect": "{'ate': 1.75, 'att': 1.5, 'atc': 2.0, 'naive': -0.5, 'selection_bias': -2.0}"},
            {"call": "effects(np.array([0., 0., 0.]), np.array([1., 1., 1.]), np.array([0, 1, 0]))", "expect": "{'ate': 1.0, 'att': 1.0, 'atc': 1.0, 'naive': 1.0, 'selection_bias': 0.0}"},
            {"call": "effects(np.array([5., 1., 1., 0.]), np.array([5., 4., 1., 2.]), np.array([1, 0, 1, 0]))", "expect": "{'ate': 1.25, 'att': 0.0, 'atc': 2.5, 'naive': 2.5, 'selection_bias': 2.5}", "hidden": True},
            {"call": "(lambda y0, tau, t: effects(y0, y0 + tau, t))(np.random.randn(500), np.random.randn(500) + 1, np.random.randint(0, 2, 500))", "check": "abs(out['naive'] - (out['att'] + out['selection_bias'])) < 1e-12", "hidden": True},
        ],
        "answer": r"""$\mathbb E[Y\mid T{=}1] - \mathbb E[Y\mid T{=}0] = \underbrace{\mathbb E[Y_1 - Y_0\mid T{=}1]}_{\text{ATT}} + \underbrace{\mathbb E[Y_0\mid T{=}1] - \mathbb E[Y_0\mid T{=}0]}_{\text{selection bias}}$: add and subtract $\mathbb E[Y_0\mid T{=}1]$. Randomization makes the selection-bias term zero and ATT = ATE.

ATE averages over everyone; ATT over those who actually got treated (policy question: "was the program worth it for participants?"); ATC over those who did not ("should we extend it?"). They differ when effects are heterogeneous and treatment uptake correlates with the effect (people who benefit most opt in). Weighting: ATE = $p\,$ATT $+ (1-p)\,$ATC with $p = P(T{=}1)$.

Identification needs differ: ATT requires only $Y_0\perp T\mid X$ and overlap for treated units ($e(x)<1$); ATE needs both potential outcomes ignorable and $0<e(x)<1$. DiD and matching-on-treated estimate ATT; IV with heterogeneity estimates LATE, which is none of these. In real data `y0` and `y1` are never both observed: the fundamental problem of causal inference.""",
    },
    {
        "id": "cau-scm-counterfactual",
        "type": "code",
        "track": "causal",
        "concept": "SCMs & counterfactuals",
        "title": "Counterfactuals in a linear SCM (abduction, action, prediction)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""A linear additive-noise SCM over variables $0..n-1$, listed in topological order:
$$X_i = \sum_{j<i} B_{ij}X_j + U_i .$$
You observe one unit's full vector `x_obs`. Implement `scm_counterfactual(B, x_obs, intervention)`:

- `B`: `(n, n)` strictly lower-triangular weights. `x_obs`: `(n,)`. `intervention`: dict `{index: value}` (may be empty).
- Return the counterfactual vector: what this unit's variables would have been under $do(X_k = v)$ for all $(k, v)$ in `intervention`, keeping its own noise terms.

**Example**
```
B = np.array([[0., 0, 0], [2, 0, 0], [1, 3, 0]])     # X1 = 2 X0 + U1,  X2 = X0 + 3 X1 + U2
scm_counterfactual(B, np.array([1., 3., 12.]), {0: 2.0})  -> array([ 2.,  5., 19.])
```""",
        "starter": "def scm_counterfactual(B, x_obs, intervention):\n    import numpy as np\n    pass\n",
        "solution": "def scm_counterfactual(B, x_obs, intervention):\n    import numpy as np\n    B = np.asarray(B, dtype=float)\n    x_obs = np.asarray(x_obs, dtype=float)\n    U = x_obs - B @ x_obs                  # abduction\n    x = np.zeros_like(x_obs)\n    for i in range(len(x_obs)):            # action + prediction\n        x[i] = intervention[i] if i in intervention else B[i] @ x + U[i]\n    return x\n",
        "setup": "_B3 = np.array([[0., 0, 0], [2, 0, 0], [1, 3, 0]])\n",
        "tests": [
            {"call": "scm_counterfactual(_B3, np.array([1., 3., 12.]), {0: 2.0})", "expect": "np.array([2., 5., 19.])"},
            {"call": "scm_counterfactual(_B3, np.array([1., 3., 12.]), {1: 0.0})", "expect": "np.array([1., 0., 3.])"},
            {"call": "scm_counterfactual(_B3, np.array([1., 3., 12.]), {})", "expect": "np.array([1., 3., 12.])", "hidden": True},
            {"call": "scm_counterfactual(_B3, np.array([1., 3., 12.]), {0: 0.0, 2: 5.0})", "expect": "np.array([0., 1., 5.])", "hidden": True},
            {"call": "(lambda B, x: (scm_counterfactual(B, x, {2: x[2]}), x))(np.tril(np.random.randn(5, 5), -1), np.random.randn(5))", "check": "np.allclose(out[0], out[1])", "hidden": True},
            {"call": "scm_counterfactual(np.array([[0., 0, 0, 0], [0.5, 0, 0, 0], [0, -1, 0, 0], [2, 0, 1, 0]]), np.array([2., 0., 1., 3.]), {1: 4.0})", "expect": "np.array([2., 4., -3., -1.])", "hidden": True},
        ],
        "answer": r"""Pearl's three steps:
1. **Abduction**: infer this unit's exogenous noise from the evidence: $U = x_\text{obs} - Bx_\text{obs}$ (exact here because the SCM is additive and fully observed; in general you get a posterior $P(U\mid e)$).
2. **Action**: replace the structural equation of each intervened variable by the constant (graph surgery).
3. **Prediction**: propagate in topological order with the abducted $U$.

Upstream variables keep their observed values; downstream ones change. Intervening on a variable at its observed value returns the observation (consistency).

Contrast with rung 2: $\mathbb E[X_2\mid do(X_0{=}2)]$ averages over the noise *distribution* ($= 2 + 3\cdot 4 = 14$ if noises are mean zero), while the counterfactual for this unit (19) uses its own noise. Counterfactuals need the functional form: two SCMs with identical observational and interventional distributions can disagree on counterfactuals, so the DAG plus data do not determine them in general. Pitfall: recomputing from $U$ must use the **new** values of parents, not the observed ones.""",
    },
    {
        "id": "cau-aipw",
        "type": "code",
        "track": "causal",
        "concept": "Propensity methods",
        "title": "Doubly robust AIPW estimate of the ATE with its standard error",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement the augmented IPW (doubly robust) estimator, `aipw(y, t, e, mu0, mu1)`.

- All inputs are 1-D arrays of length $n$: outcomes `y`, binary treatment `t`, propensity scores `e` $=\hat P(T{=}1\mid X)$, and outcome-model predictions `mu0` $=\hat\mu_0(X)$, `mu1` $=\hat\mu_1(X)$ for every unit.
- Per-unit score:
$$\psi_i = \hat\mu_1(X_i) - \hat\mu_0(X_i) + \frac{t_i\,(y_i - \hat\mu_1(X_i))}{e_i} - \frac{(1-t_i)\,(y_i - \hat\mu_0(X_i))}{1-e_i}.$$
- Return a dict: `"ate"` $=\bar\psi$ and `"se"` $=\sqrt{\widehat{\mathrm{Var}}(\psi)/n}$ using the sample variance with `ddof=1`. Both floats.

**Example**
```
aipw(np.array([3., 1., 4., 2.]), np.array([1, 1, 0, 0]), np.array([0.5, 0.8, 0.25, 0.5]),
     np.array([1., 1., 2., 2.]), np.array([2., 2., 3., 3.]))
-> {"ate": 0.5208333, "se": 0.9897478}          # psi = [3, -0.25, -1.6667, 1]
```""",
        "starter": "def aipw(y, t, e, mu0, mu1):\n    import numpy as np\n    pass\n",
        "solution": """def aipw(y, t, e, mu0, mu1):
    import numpy as np
    y, t, e, mu0, mu1 = (np.asarray(a, dtype=float) for a in (y, t, e, mu0, mu1))
    psi = mu1 - mu0 + t * (y - mu1) / e - (1.0 - t) * (y - mu0) / (1.0 - e)
    n = psi.size
    return {"ate": float(psi.mean()), "se": float(psi.std(ddof=1) / np.sqrt(n))}
""",
        "tests": [
            {"call": "aipw(np.array([3., 1., 4., 2.]), np.array([1, 1, 0, 0]), np.array([0.5, 0.8, 0.25, 0.5]), np.array([1., 1., 2., 2.]), np.array([2., 2., 3., 3.]))",
             "expect": "{'ate': 0.5208333333333334, 'se': 0.989747793351642}", "tol": 1e-9},
            {"call": "(lambda m0, m1, t: aipw(np.where(t == 1, m1, m0), t, np.array([0.1, 0.9, 0.5, 0.3, 0.7]), m0, m1)['ate'])(np.array([1., 2., 0., 4., 3.]), np.array([2., 2., 3., 5., 3.5]), np.array([1, 0, 1, 1, 0]))",
             "expect": "1.1"},
            {"call": "aipw(np.array([2., 0.5, -1., 3., 1.5, 0.]), np.array([1, 0, 1, 0, 1, 0]), np.array([0.6, 0.3, 0.7, 0.4, 0.9, 0.2]), np.array([1., 0., 0., 2., 1., 0.5]), np.array([2.5, 1., -0.5, 2., 2., 1.]))",
             "expect": "{'ate': -0.0598545, 'se': 0.45533889}", "tol": 1e-6, "hidden": True},
            {"call": "(lambda x: (lambda e: (lambda t: aipw(2 * t + 3 * x + np.random.randn(40000), t, e, np.zeros(40000), np.zeros(40000))['ate'])((np.random.rand(40000) < e).astype(float)))(1 / (1 + np.exp(-x))))(np.random.randn(40000))",
             "check": "abs(out - 2.0) < 0.15", "hidden": True},
            {"call": "(lambda x: (lambda e: (lambda t: (aipw(2 * t + 3 * x + np.random.randn(40000), t, np.full(40000, 0.5), 3 * x, 2 + 3 * x)['ate'], (2 * t + 3 * x)[t == 1].mean() - (3 * x)[t == 0].mean()))((np.random.rand(40000) < e).astype(float)))(1 / (1 + np.exp(-x))))(np.random.randn(40000))",
             "check": "abs(out[0] - 2.0) < 0.1 and abs(out[1] - 2.0) > 1.0", "hidden": True},
        ],
        "answer": r"""Read the score as "outcome-model estimate plus an IPW-weighted correction of its residuals". If the outcome models are right, the residual terms have mean zero whatever $e$ is. If the propensities are right, the correction exactly removes the outcome model's bias, since $\mathbb E[T(Y-\hat\mu_1)/e\mid X] = \mu_1(X)-\hat\mu_1(X)$. So the estimator is consistent if **either** model is correct (double robustness); the hidden tests check both cases.

Why it is the default in modern practice: $\psi$ is the efficient influence function of the ATE, so (1) AIPW reaches the semiparametric efficiency bound when both models are right; (2) its error depends on the **product** of the two models' errors, so flexible ML nuisances converging at $n^{-1/4}$ still give $\sqrt n$-consistent, asymptotically normal estimates, provided the nuisances are **cross-fitted** (trained on other folds), which is the double/debiased ML recipe; (3) the standard error comes free from the influence function, $\mathrm{sd}(\psi)/\sqrt n$.

Pitfalls: extreme propensities still blow up the correction terms (clip or trim, and report the overlap population); in-sample nuisance fits overfit and bias the estimate; and AIPW is not guaranteed to stay inside the range of the outcome (a Hajek-normalized or TMLE variant does).""",
        "source": "https://bradyneal.github.io/Introduction_to_Causal_Inference-Dec17_2020-Neal.pdf",
        "links": [{"label": "Neal, Introduction to Causal Inference (PDF)", "url": "https://bradyneal.github.io/Introduction_to_Causal_Inference-Dec17_2020-Neal.pdf"}],
    },
    {
        "id": "cau-markov-equivalence",
        "type": "code",
        "track": "causal",
        "concept": "Causal discovery",
        "title": "Markov equivalence of two DAGs (skeleton and v-structures)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Two DAGs are **Markov equivalent** when they imply exactly the same conditional independences. Implement `markov_equivalent(edges1, edges2)` returning `True` iff the two DAGs are Markov equivalent.

- Each argument is a list of `(u, v)` pairs meaning $u\to v$, node names are strings, and both inputs are valid DAGs.
- Use the Verma-Pearl characterization: same **skeleton** (undirected adjacencies) and same set of **v-structures** $a\to c\leftarrow b$ with $a$ and $b$ **not adjacent**. A collider whose parents are adjacent ("shielded") is not a v-structure.

**Example**
```
markov_equivalent([("A","B"), ("B","C")], [("C","B"), ("B","A")])   -> True    # chain reversed
markov_equivalent([("A","B"), ("B","C")], [("A","B"), ("C","B")])   -> False   # chain vs collider
```""",
        "starter": "def markov_equivalent(edges1, edges2):\n    pass\n",
        "solution": """def markov_equivalent(edges1, edges2):
    import itertools
    def skeleton(E):
        return {frozenset(e) for e in E}
    def vstructures(E):
        adj = skeleton(E)
        parents = {}
        for u, v in E:
            parents.setdefault(v, set()).add(u)
        out = set()
        for c, ps in parents.items():
            for a, b in itertools.combinations(sorted(ps), 2):
                if frozenset((a, b)) not in adj:
                    out.add((a, c, b))
        return out
    return skeleton(edges1) == skeleton(edges2) and vstructures(edges1) == vstructures(edges2)
""",
        "tests": [
            {"call": "markov_equivalent([('A','B'), ('B','C')], [('C','B'), ('B','A')])", "expect": "True"},
            {"call": "markov_equivalent([('A','B'), ('B','C')], [('A','B'), ('C','B')])", "expect": "False"},
            {"call": "markov_equivalent([('B','A'), ('B','C')], [('A','B'), ('B','C')])", "expect": "True", "hidden": True},
            {"call": "markov_equivalent([('a','b'), ('a','c'), ('c','b')], [('b','a'), ('a','c'), ('b','c')])", "expect": "True", "hidden": True},
            {"call": "[markov_equivalent([('A','X'), ('A','M'), ('B','M'), ('B','Y')], E) for E in ([('X','A'), ('A','M'), ('B','M'), ('B','Y')], [('A','X'), ('M','A'), ('B','M'), ('B','Y')])]", "expect": "[True, False]", "hidden": True},
            {"call": "[markov_equivalent([('a','b'), ('a','c'), ('b','d'), ('c','d')], E) for E in ([('b','a'), ('a','c'), ('b','d'), ('c','d')], [('b','a'), ('c','a'), ('b','d'), ('c','d')])]", "expect": "[True, False]", "hidden": True},
            {"call": "[markov_equivalent([('a','b')], [('a','c')]), markov_equivalent([('Z1','X'), ('Z1','Z3'), ('Z2','Z3'), ('Z2','Y'), ('Z3','X'), ('Z3','Y'), ('X','W'), ('W','Y')], [('Z1','X'), ('Z1','Z3'), ('Z2','Z3'), ('Z2','Y'), ('Z3','X'), ('Z3','Y'), ('W','X'), ('W','Y')])]", "expect": "[False, False]", "hidden": True},
        ],
        "answer": r"""Skeleton: compare sets of unordered pairs. V-structures: for every node, every pair of its parents that are not adjacent forms one. Sorting the parent pair makes $(a,c,b)$ and $(b,c,a)$ the same key. $O(|E| + \sum_v \deg_{in}(v)^2)$. The expected values here were checked by brute force: enumerating every d-separation statement in both graphs.

Why it matters: observational data (with faithfulness) can identify a DAG only up to this equivalence class. The PC algorithm outputs the class as a CPDAG: edges that belong to v-structures, or are forced by Meek's rules, are directed; the rest stay undirected. $X\to Y\to Z$, $X\leftarrow Y\leftarrow Z$ and $X\leftarrow Y\to Z$ are indistinguishable; only the collider $X\to Y\leftarrow Z$ is. A two-variable graph can never be oriented from conditional independences alone.

To orient further you need more than independences: interventions (experimental data cut edges), functional assumptions (LiNGAM with non-Gaussian noise, additive-noise models), time order, or background knowledge. Pitfalls: treating shielded colliders as v-structures, and comparing directed edge sets, which calls the chain and its reversal different although no observational data can separate them.""",
        "source": "https://bradyneal.github.io/Introduction_to_Causal_Inference-Dec17_2020-Neal.pdf",
        "links": [{"label": "Neal, Introduction to Causal Inference (PDF)", "url": "https://bradyneal.github.io/Introduction_to_Causal_Inference-Dec17_2020-Neal.pdf"}],
    },
    # ------------------------------------------------------------------ recall / math / intuition / puzzle
    {
        "id": "cau-ladder",
        "type": "recall",
        "track": "causal",
        "concept": "SCMs & counterfactuals",
        "title": "Pearl's ladder of causation",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Describe Pearl's three rungs (association, intervention, counterfactual): the query type at each, a forecasting example of each, and what you need beyond data to answer it. What does the causal hierarchy theorem say?""",
        "answer": r"""**Rung 1, association** ("seeing"): $P(y\mid x)$. "Given that the Fed raised rates, how likely is a recession?" Answerable from observational data alone; this is what supervised learning (and an LLM's next-token statistics) estimates.

**Rung 2, intervention** ("doing"): $P(y\mid do(x))$. "If the Fed raises rates, how likely is a recession?" Needs a randomized experiment, or observational data plus causal assumptions (a DAG) that make it identifiable via adjustment or do-calculus.

**Rung 3, counterfactual** ("imagining"): $P(y_{x'}\mid x, y)$. "Given the Fed raised rates and a recession followed, would it have happened had they held?" Unit-level, cross-world; needs a structural causal model (mechanisms plus noise), and is generally not identifiable even from experiments (often only bounds, e.g. probability of necessity).

**Causal hierarchy theorem** (Bareinboim, Correa, Ibeling, Icard): for almost all SCMs, lower-rung information underdetermines higher-rung quantities. You cannot get interventions from observations, or counterfactuals from interventions, without assumptions. For LLM forecasters this frames a question: a model trained on text sees rung-1 data, so causal answers rest on whatever structure it implicitly assumes.""",
        "key_points": [
            "rung 1 association P(y|x): observational statistics, what predictive models learn",
            "rung 2 intervention P(y|do(x)): needs experiments or data plus causal graph assumptions",
            "rung 3 counterfactual P(y_x' | x, y): unit-level, needs a full SCM, often only bounded",
            "causal hierarchy theorem: lower rungs generically underdetermine higher rungs without assumptions",
        ],
    },
    {
        "id": "cau-do-vs-conditioning",
        "type": "math",
        "track": "causal",
        "concept": "Identification",
        "title": "do(x) vs conditioning on x",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""For the graph $Z\to X$, $Z\to Y$, $X\to Y$, write $P(y\mid x)$ and $P(y\mid do(x))$ in terms of observational quantities, explain graph surgery and the truncated factorization, and state when the two coincide.""",
        "answer": r"""Observational factorization: $P(z,x,y) = P(z)P(x\mid z)P(y\mid x,z)$.

**Conditioning**: $P(y\mid x) = \sum_z P(y\mid x,z)\,P(z\mid x)$. Seeing $X=x$ is evidence about $Z$.

**Intervening**: $do(X=x)$ deletes the mechanism for $X$ (remove arrows into $X$) and sets it to $x$. **Truncated factorization**: $P(v\mid do(x)) = \prod_{i:\,V_i\notin X}P(v_i\mid pa_i)\big|_{X=x}$. Here $P(z,y\mid do(x)) = P(z)P(y\mid x,z)$, so
$$P(y\mid do(x)) = \sum_z P(y\mid x,z)\,P(z).$$
The only difference is $P(z\mid x)$ vs $P(z)$: intervening does not change the distribution of $X$'s causes.

They coincide when there is no open backdoor path from $X$ to $Y$, e.g. $X$ randomized ($Z\not\to X$), or $Z\perp X$. Graphically, the empty set satisfying the backdoor criterion is a sufficient condition for $P(y\mid do(x)) = P(y\mid x)$ (do-calculus rule 2); it is not necessary, since the two can also coincide numerically through exact cancellation along open paths. Numeric case: in the kidney-stone data conditioning says treatment A is 4.6 points worse, intervening (adjusting for size) says 5.4 points better.""",
        "key_points": [
            "P(y|x) = sum_z P(y|x,z) P(z|x): conditioning updates beliefs about confounders",
            "do(x) removes incoming edges to X (graph surgery) and fixes its value",
            "truncated factorization: drop the factor P(x|pa_x) from the product",
            "P(y|do(x)) = sum_z P(y|x,z) P(z): confounder keeps its marginal",
            "equal when no open backdoor path (e.g. randomized X)",
        ],
    },
    {
        "id": "cau-backdoor-frontdoor-criteria",
        "type": "recall",
        "track": "causal",
        "concept": "Identification",
        "title": "Backdoor and front-door criteria",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""State the backdoor and front-door criteria precisely, their adjustment formulas, and when you would need the front-door. What generalizes both?""",
        "answer": r"""**Backdoor**: a set $Z$ satisfies it relative to $(X, Y)$ if (i) no node in $Z$ is a descendant of $X$, and (ii) $Z$ blocks every path between $X$ and $Y$ that starts with an arrow **into** $X$. Then
$$P(y\mid do(x)) = \sum_z P(y\mid x,z)P(z).$$
Condition (i) rules out conditioning on mediators and on colliders downstream of treatment.

**Front-door**: a set $M$ satisfies it if (i) $M$ intercepts every directed path from $X$ to $Y$; (ii) there is no unblocked backdoor path from $X$ to $M$; (iii) every backdoor path from $M$ to $Y$ is blocked by $X$. Then
$$P(y\mid do(x)) = \sum_m P(m\mid x)\sum_{x'}P(y\mid x',m)P(x').$$
Needed when an unobserved confounder links $X$ and $Y$ (no valid backdoor set) but the effect passes through an observed, unconfounded mediator: smoking, tar, cancer, with genotype unobserved.

**Generalization**: do-calculus (three rules for exchanging observation and intervention given d-separation in mutilated graphs). It is complete: Tian-Pearl / Shpitser-Pearl's ID algorithm identifies $P(y\mid do(x))$ whenever it is identifiable, and otherwise returns a witness (a hedge). Instrumental variables are a different, parametric or bound-based route outside nonparametric identification.""",
        "key_points": [
            "backdoor: Z has no descendants of X and blocks every path with an arrow into X",
            "backdoor formula: sum_z P(y|x,z) P(z)",
            "front-door: M intercepts all directed X->Y paths, X->M unconfounded, M->Y backdoors blocked by X",
            "front-door formula: sum_m P(m|x) sum_x' P(y|x',m) P(x'); used when X-Y confounder is unobserved",
            "do-calculus generalizes both and is complete (ID algorithm)",
        ],
    },
    {
        "id": "cau-confounder-mediator-collider",
        "type": "recall",
        "track": "causal",
        "concept": "Graphs & d-separation",
        "title": "Confounder vs mediator vs collider (and collider bias)",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Define confounder, mediator and collider with respect to an effect $X\to Y$. For each, should you adjust for it when estimating the total effect, and what goes wrong if you get it wrong? Give a concrete example of collider (selection) bias, ideally from ML or forecasting.""",
        "answer": r"""**Confounder** ($X\leftarrow C\to Y$): a common cause. Adjust; otherwise the open backdoor path mixes association with causation (omitted-variable bias).

**Mediator** ($X\to M\to Y$): on the causal path. Do **not** adjust for the total effect; adjusting removes the indirect effect (you get a controlled direct effect at best), and if $M$ and $Y$ share an unobserved cause, conditioning on $M$ opens $X\to M\leftarrow U\to Y$ and biases even the direct effect.

**Collider** ($X\to K\leftarrow Y$, or on any path $\cdot\to K\leftarrow\cdot$): a common effect. The path is blocked by default; conditioning on $K$ **or any descendant** (including selecting the sample on it) opens it and creates a spurious association. M-bias: a pre-treatment collider can be a bad control too, so "adjust for everything pre-treatment" is not always safe.

**Examples**: Berkson's paradox, where two independent diseases look negatively correlated among hospitalized patients because either one causes admission. Among published papers, novelty and rigor look negatively correlated if acceptance needs enough of either. In forecasting: evaluating only on questions that got resolved or were popular enough to be asked (selection on something related to the outcome); training a model only on data where an alert fired. Mnemonic: confounders and colliders look identical in the data; only the graph tells them apart.""",
        "key_points": [
            "confounder = common cause: adjust to block the backdoor path",
            "mediator = on the causal path: adjusting removes the indirect effect (and can open a collider path)",
            "collider = common effect: conditioning on it or its descendant opens a spurious path",
            "selection on a collider (e.g. Berkson's hospital admission) induces association",
            "M-bias: some pre-treatment variables are colliders, so the graph, not timing alone, decides",
        ],
    },
    {
        "id": "cau-identification-assumptions",
        "type": "recall",
        "track": "causal",
        "concept": "Potential outcomes",
        "title": "Identification assumptions: unconfoundedness, positivity, consistency/SUTVA",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""List the assumptions needed to identify the ATE from observational data with covariates $X$, show the resulting identification formula, and say which assumptions are testable and what to do when each is shaky.""",
        "answer": r"""1. **Consistency**: $Y = Y(T)$ for the treatment actually received; requires a well-defined intervention (no hidden versions of treatment).
2. **SUTVA**: consistency plus **no interference**: unit $i$'s outcome does not depend on others' treatments (fails with network effects, marketplaces, vaccines).
3. **Unconfoundedness / conditional exchangeability**: $(Y(0), Y(1))\perp T\mid X$; no unmeasured confounders given $X$ (equivalently, $X$ satisfies the backdoor criterion).
4. **Positivity / overlap**: $0 < P(T{=}1\mid X{=}x) < 1$ for every $x$ with $p(x) > 0$.

Then $\mathrm{ATE} = \mathbb E_X\big[\mathbb E[Y\mid T{=}1,X] - \mathbb E[Y\mid T{=}0,X]\big] = \mathbb E\big[\tfrac{TY}{e(X)} - \tfrac{(1-T)Y}{1-e(X)}\big]$.

**Testability**: unconfoundedness is untestable from the data; use domain knowledge for the DAG, negative controls, and sensitivity analysis (Rosenbaum bounds, E-values, DoWhy's simulated unobserved common cause). Positivity is checkable: inspect propensity distributions, effective sample size, extreme weights; if violated, trim or restrict to the overlap region (and say the estimand changed), or switch to ATT. Interference: redesign (cluster randomization) or model exposure mappings. Consistency: sharpen the treatment definition.""",
        "key_points": [
            "consistency: observed Y equals the potential outcome under received treatment (well-defined treatment)",
            "SUTVA: no interference between units and no hidden treatment versions",
            "unconfoundedness: potential outcomes independent of T given X; untestable, use sensitivity analysis",
            "positivity: 0 < e(x) < 1; checkable via propensity overlap, fix by trimming (changes estimand)",
            "identification: ATE = E_X[E[Y|T=1,X] - E[Y|T=0,X]] (g-formula) or the IPW form",
        ],
    },
    {
        "id": "cau-counterfactual-three-steps",
        "type": "math",
        "track": "causal",
        "concept": "SCMs & counterfactuals",
        "title": "Abduction, action, prediction on a worked example",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""SCM: $X = U_X$, $Y = 2X + U_Y$, with $U_X, U_Y$ independent, mean 0. You observe $X=1, Y=5$. Compute the counterfactual $Y_{X=0}$ for this unit using the three-step procedure, compare it with $\mathbb E[Y\mid do(X=0)]$, and explain why rung-3 needs more than the DAG.""",
        "answer": r"""**Abduction**: use the evidence to infer the exogenous terms: $U_X = 1$, $U_Y = Y - 2X = 3$. (In general, compute the posterior $P(U\mid \text{evidence})$.)

**Action**: replace $X$'s equation with $X := 0$ (submodel $M_{X=0}$).

**Prediction**: $Y_{X=0} = 2\cdot 0 + U_Y = 3$.

**Rung 2** instead averages over the prior noise: $\mathbb E[Y\mid do(X{=}0)] = 2\cdot 0 + \mathbb E[U_Y] = 0$. The counterfactual is 3 because this unit has a high idiosyncratic $U_Y$: the evidence carries information about the unit that persists across worlds.

**Why more than the DAG**: the DAG $X\to Y$ plus observational data fix $P(y\mid do(x))$ here, but different mechanisms with the same interventional distributions give different counterfactuals. Example with binary variables: $Y = X\oplus U$ with $U\sim\mathrm{Bern}(1/2)$ vs $Y = U'$ with $U'\sim\mathrm{Bern}(1/2)$ independent of $X$. Both give $P(Y{=}1\mid do(x)) = 1/2$ for every $x$, yet after observing $X{=}1, Y{=}1$, the first says $Y_{X=0} = 0$ for sure and the second says $Y_{X=0} = 1$. Hence quantities like the probability of necessity are generally only bounded from data, unless you assume monotonicity or a functional form (e.g. additive noise, as here).""",
        "key_points": [
            "abduction: infer exogenous noise from evidence (U_Y = 3)",
            "action: replace X's equation with X := 0",
            "prediction: Y_{X=0} = U_Y = 3 for this unit",
            "interventional E[Y|do(X=0)] = 0 averages over prior noise; differs from the unit-level counterfactual",
            "counterfactuals depend on functional form: SCMs with equal interventional distributions can disagree",
        ],
    },
    {
        "id": "cau-dowhy-four-steps",
        "type": "recall",
        "track": "causal",
        "concept": "DoWhy",
        "title": "DoWhy's four steps: model, identify, estimate, refute",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Walk through DoWhy's API and philosophy: what happens in each of the four steps, what objects pass between them, and why separating identification from estimation matters.""",
        "answer": r"""DoWhy (started at Microsoft Research, now part of the PyWhy ecosystem with EconML) makes causal assumptions explicit and checks them.

1. **Model**: `CausalModel(data, treatment, outcome, graph=...)` (or `common_causes=` / `instruments=`). The causal graph is the assumption set, written down rather than implicit in a regression formula.
2. **Identify**: `model.identify_effect()` uses only the graph (no data) to find an estimand: backdoor adjustment set, front-door, or instrumental variable expression. It returns an `IdentifiedEstimand`, or reports that the effect is not identifiable under the stated assumptions.
3. **Estimate**: `model.estimate_effect(estimand, method_name=...)` with a statistical method matching the estimand, e.g. `"backdoor.linear_regression"`, `"backdoor.propensity_score_matching"` / `_stratification` / `_weighting`, `"iv.instrumental_variable"`, `"frontdoor.two_stage_regression"`, or EconML estimators (double ML, causal forests) for heterogeneous effects. You choose the target (ATE / ATT / ATC).
4. **Refute**: `model.refute_estimate(estimand, estimate, method_name=...)` runs falsification and sensitivity tests: placebo treatment, random common cause, data subset, dummy outcome, bootstrap, and simulated unobserved confounding.

**Why separate**: identification is a causal question (is the quantity determined by the assumptions?), estimation is statistical (bias/variance of a method). Mixing them, as in "throw all covariates into a regression", hides bad controls (colliders, mediators) and makes it impossible to tell whether a wrong answer came from assumptions or from estimation. DoWhy also has a `gcm` module that fits a causal mechanism per node for interventions, counterfactuals and root-cause attribution.""",
        "key_points": [
            "model: CausalModel with data, treatment, outcome and an explicit causal graph",
            "identify: graph-only step returning an estimand (backdoor, front-door, IV) or non-identifiability",
            "estimate: method_name matched to the estimand, e.g. backdoor.propensity_score_weighting, iv.instrumental_variable, EconML estimators",
            "refute: robustness checks such as placebo treatment, random common cause, data subset, unobserved confounder",
            "separating identification (causal assumptions) from estimation (statistics) is the core design choice",
        ],
        "links": [{"label": "DoWhy on GitHub (py-why)", "url": "https://github.com/py-why/dowhy"}],
    },
    {
        "id": "cau-dowhy-refuters",
        "type": "recall",
        "track": "causal",
        "concept": "DoWhy",
        "title": "What each DoWhy refuter tests and what a pass looks like",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""For DoWhy's placebo-treatment, random-common-cause, data-subset, and add-unobserved-common-cause refuters: what does each do, what result do you expect if the estimate is sound, and what can none of them prove?""",
        "answer": r"""**Placebo treatment** (`placebo_treatment_refuter`): replace the treatment with a random variable (e.g. a permutation of $T$) and re-estimate. Expected: effect near 0. A large "effect" means the pipeline manufactures effects (leakage, a bug, or the estimator fitting noise).

**Random common cause** (`random_common_cause`): add an independently generated covariate as an extra confounder and re-estimate. Expected: estimate essentially unchanged. A big shift signals instability or overfitting of the adjustment model.

**Data subset** (`data_subset_refuter`): re-estimate on random subsets (e.g. 80%) many times. Expected: estimates stay close to the original, within sampling variability. Large variation signals that a few points drive the result or the estimator has high variance.

**Add unobserved common cause** (`add_unobserved_common_cause`): simulate a confounder with chosen effect strengths on $T$ and $Y$ and see how the estimate moves; it is a sensitivity analysis. A robust result survives confounding about as strong as the strongest observed confounders. Also: dummy outcome (expect ~0) and bootstrap.

**Limits**: these are falsification tests. Passing them does not prove unconfoundedness or a correct graph; the first three mostly catch estimation and implementation problems, and only sensitivity analysis speaks to unmeasured confounding, and only for the confounding strengths you simulate. Separately, a DAG implies conditional independences that can be tested against the data, which can reject (not confirm) a graph.""",
        "key_points": [
            "placebo treatment: replace T with random/permuted variable; expect effect near 0",
            "random common cause: add an independent random confounder; expect estimate unchanged",
            "data subset: re-estimate on random subsets; expect stable estimates",
            "add unobserved common cause: sensitivity analysis for how strong hidden confounding must be to change conclusions",
            "refuters can falsify but not prove validity; they do not verify unconfoundedness",
        ],
    },
    {
        "id": "cau-pc-algorithm",
        "type": "recall",
        "track": "causal",
        "concept": "Causal discovery",
        "title": "The PC algorithm",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Explain how the PC algorithm recovers causal structure from observational data: the steps, the output, and the assumptions. What can and cannot be oriented, and what breaks in practice?""",
        "answer": r"""**Skeleton**: start from the complete undirected graph. For $\ell = 0, 1, 2, \dots$: for each adjacent pair $(X, Y)$, test $X\perp Y\mid S$ for subsets $S$ of size $\ell$ of $X$'s current neighbours (excluding $Y$). If independent, delete the edge and store $S$ as $\mathrm{sepset}(X,Y)$. Stop when no node has enough neighbours. Restricting $S$ to current neighbours keeps it polynomial for sparse graphs.

**V-structures**: for each non-adjacent pair $X, Y$ with a common neighbour $Z$, orient $X\to Z\leftarrow Y$ iff $Z\notin\mathrm{sepset}(X,Y)$.

**Propagation**: apply Meek's rules (avoid new v-structures, avoid cycles) to orient more edges.

**Output**: a CPDAG representing the **Markov equivalence class**: graphs with the same skeleton and v-structures imply the same conditional independences, so edges like $X - Y$ in a chain/fork remain undirected. Observational data cannot distinguish $X\to Y\to Z$ from $X\leftarrow Y\leftarrow Z$.

**Assumptions**: causal Markov, faithfulness (no exact cancellations hiding dependence), causal sufficiency (no latent confounders; FCI relaxes this and outputs a PAG), i.i.d. data, correct CI tests.

**In practice**: CI-test errors cascade (a wrong deletion changes later sepsets and orientations), results depend on test order (PC-stable fixes this), near-faithfulness violations with finite samples, many tests at high $\ell$ have low power. Alternatives: score-based (GES), functional-form methods (LiNGAM, additive noise) that can orient within an equivalence class, continuous optimization (NOTEARS).""",
        "key_points": [
            "skeleton: remove edges using conditional independence tests with growing conditioning sets from neighbours, store sepsets",
            "orient v-structures X -> Z <- Y when Z is not in sepset(X, Y)",
            "Meek rules propagate orientations; output is a CPDAG (Markov equivalence class)",
            "assumptions: causal Markov, faithfulness, causal sufficiency (FCI handles latents)",
            "CI test errors propagate and order matters (PC-stable); functional methods like LiNGAM orient beyond the equivalence class",
        ],
    },
    {
        "id": "cau-iv-late",
        "type": "recall",
        "track": "causal",
        "concept": "Quasi-experiments",
        "title": "Instrumental variables: assumptions and LATE",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""What makes a valid instrument? What does the Wald/IV estimand identify when treatment effects are heterogeneous? Discuss weak instruments and give an example from online experimentation.""",
        "answer": r"""**Conditions** for instrument $Z$, treatment $D$, outcome $Y$:
1. **Relevance**: $Z$ shifts $D$ (testable via the first stage).
2. **Exclusion**: $Z$ affects $Y$ only through $D$ (untestable).
3. **Independence / as-if random**: $Z$ shares no unblocked cause with $Y$ (untestable in general; holds by design if $Z$ is randomized).

With a constant effect, $\beta = \mathrm{Cov}(Z,Y)/\mathrm{Cov}(Z,D)$. With **heterogeneous** effects and binary $Z, D$, add **monotonicity** (no defiers: $D_i(1)\ge D_i(0)$). Then the Wald ratio identifies the **LATE**: the average effect for **compliers**, units whose treatment status the instrument flips (Imbens and Angrist). It is not the ATE or ATT, and different instruments identify different LATEs.

**Weak instruments**: when the first stage is weak, 2SLS is biased toward OLS, its sampling distribution is far from normal, and small exclusion violations get amplified (the bias is divided by the small first-stage effect). Rule of thumb: first-stage F above ~10; use weak-IV-robust inference (Anderson-Rubin).

**Example**: an A/B test randomizes an *encouragement* (a prompt to try a feature); usage is voluntary. Assignment is the instrument, usage is the treatment. The intent-to-treat effect divided by the uptake difference is the effect of using the feature for compliers. Other classics: draft lottery for military service, Mendelian randomization.""",
        "key_points": [
            "relevance (testable), exclusion and independence (untestable) define a valid instrument",
            "constant effect: beta = Cov(Z,Y) / Cov(Z,D) (Wald ratio)",
            "heterogeneous effects plus monotonicity (no defiers): IV identifies LATE for compliers",
            "weak instruments bias 2SLS toward OLS and amplify exclusion violations; check first-stage F",
            "randomized encouragement design: ITT divided by uptake difference",
        ],
    },
    {
        "id": "cau-propensity-balancing",
        "type": "math",
        "track": "causal",
        "concept": "Propensity methods",
        "title": "Prove the propensity score is a balancing score",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Let $e(X) = P(T{=}1\mid X)$. Prove (a) $T\perp X\mid e(X)$, and (b) if $(Y(0),Y(1))\perp T\mid X$ then $(Y(0),Y(1))\perp T\mid e(X)$. Then show $\mathbb E[TY/e(X)] = \mathbb E[Y(1)]$.""",
        "answer": r"""(a) Since $T$ is binary, it suffices to show $P(T{=}1\mid X, e(X)) = P(T{=}1\mid e(X))$. Left side: $e(X)$ is a function of $X$, so it equals $P(T{=}1\mid X) = e(X)$. Right side, by the tower property:
$$P(T{=}1\mid e(X)) = \mathbb E\big[P(T{=}1\mid X)\mid e(X)\big] = \mathbb E[e(X)\mid e(X)] = e(X).$$
Equal, so given $e(X)$, $X$ carries no further information about $T$: treated and control units with the same score have the same covariate distribution (balance).

(b) With $\mathbf Y = (Y(0),Y(1))$:
$$P(T{=}1\mid \mathbf Y, e(X)) = \mathbb E\big[P(T{=}1\mid \mathbf Y, X)\mid \mathbf Y, e(X)\big] = \mathbb E\big[e(X)\mid \mathbf Y, e(X)\big] = e(X),$$
using unconfoundedness for $P(T{=}1\mid\mathbf Y, X) = e(X)$. This does not depend on $\mathbf Y$, so ignorability holds given the scalar $e(X)$.

(c) Consistency gives $TY = TY(1)$. Then $\mathbb E[TY(1)/e(X)] = \mathbb E\big[\mathbb E[T\mid X, Y(1)]\,Y(1)/e(X)\big] = \mathbb E[e(X)Y(1)/e(X)] = \mathbb E[Y(1)]$, needing $e(X) > 0$ (positivity).

Consequence: you can match, stratify or weight on one dimension instead of all of $X$. Caveat: in practice $e$ is estimated, and balance should be checked on $X$ itself (standardized mean differences), since a misspecified $e$ does not balance.""",
        "key_points": [
            "P(T=1 | X, e(X)) = e(X) because e is a function of X",
            "tower property: P(T=1 | e(X)) = E[e(X) | e(X)] = e(X), so T independent of X given e(X)",
            "unconfoundedness given X transfers to e(X) by the same tower argument",
            "E[T Y / e(X)] = E[Y(1)] using consistency, unconfoundedness and positivity",
            "practical: estimated scores must be checked for covariate balance",
        ],
    },
    {
        "id": "cau-llm-forecaster-consistency",
        "type": "intuition",
        "track": "causal",
        "concept": "Causal ML",
        "title": "Why LLM forecasters are incoherent, and how a causal model could constrain them",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""An LLM forecaster answers each question in a separate call. You find $P(A) + P(\neg A) \ne 1$ and $P(\text{event by June}) > P(\text{event by December})$. List the coherence constraints a forecaster should satisfy, explain why independent LLM queries violate them, propose how an explicit causal world model could enforce them, and say why coherence matters for accuracy (and why it is not enough).""",
        "answer": r"""**Constraints** (all follow from forecasts being one probability measure): negation $P(A)+P(\neg A)=1$; horizon monotonicity: for cumulative events, $P(\text{by } t_1)\le P(\text{by } t_2)$ when $t_1<t_2$; threshold monotonicity: $P(X>a)\ge P(X>b)$ for $a<b$; conjunction $P(A\wedge B)\le\min(P(A),P(B))$; disjunction $P(A\vee B) = P(A)+P(B)-P(A\wedge B)$; conditional consistency $P(A\wedge B) = P(A\mid B)P(B)$; paraphrase invariance.

**Why violated**: each call samples an answer conditioned on the surface form of one question, with no shared latent world state across calls; negation and quantifiers are handled unreliably; retrieval, reasoning chains and sampling noise differ per call; post-training can bias stated probabilities toward round or hedged values.

**Causal world model**: have the LLM propose an explicit model for the scenario (variables, a causal graph, mechanisms or conditional distributions, uncertainty over parameters), and answer every related question by *querying* that one model (inference or simulation), not by re-prompting. Coherence then holds by construction, because all answers are marginals of one joint distribution. Interventional and conditional questions become do-queries and conditioning on the same model, and the structure is inspectable and editable.

**Why it matters**: for a strictly proper score such as Brier, an incoherent forecast vector is strictly dominated: projecting it onto the set of coherent forecasts lowers the total Brier score in every possible outcome (de Finetti; Predd et al.). So incoherence is a guaranteed, exploitable loss (Dutch book). **But** coherence is not accuracy: a coherent model can be confidently wrong. Evaluate both: violation magnitudes on constructed question families, and Brier/log score and calibration on resolved questions.""",
        "key_points": [
            "constraints: negation sums to 1, monotonic in horizon and threshold, conjunction <= min, conditional/joint consistency",
            "independent calls share no latent world state; surface-form sensitivity, negation handling and sampling noise cause violations",
            "derive all answers from one explicit causal model (graph + mechanisms) so they are marginals of one joint distribution, coherent by construction",
            "interventional and conditional questions become do-queries / conditioning on the same model",
            "incoherent forecasts are Brier-dominated by their projection onto the coherent set (Dutch book), but coherence does not imply accuracy",
        ],
    },
    {
        "id": "cau-dml-orthogonal",
        "type": "math",
        "track": "causal",
        "concept": "Causal ML",
        "title": "Double/debiased ML: partialling out, Neyman orthogonality, cross-fitting",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Partially linear model: $Y = \theta T + g(X) + U$, $T = m(X) + V$, with $\mathbb E[U\mid X,T] = 0$ and $\mathbb E[V\mid X] = 0$. Let $\ell(X) = \mathbb E[Y\mid X]$.

(a) Show $\theta = \mathbb E[(Y-\ell(X))(T-m(X))]\,/\,\mathbb E[(T-m(X))^2]$.
(b) Show the score $\psi = \big(Y-\ell(X)-\theta(T-m(X))\big)\big(T-m(X)\big)$ is Neyman-orthogonal in $(\ell, m)$, and explain why that, plus cross-fitting, lets you plug in ML estimates of $\ell$ and $m$.
(c) Why does "fit $\hat g$ with a random forest, then regress $Y-\hat g(X)$ on $T$" fail?""",
        "answer": r"""(a) $\ell(X) = \theta m(X) + g(X)$, so $Y-\ell(X) = \theta V + U$. Multiply by $V$ and take expectations: $\mathbb E[(Y-\ell)V] = \theta\,\mathbb E[V^2] + \mathbb E[UV]$, and $\mathbb E[UV] = \mathbb E[V\,\mathbb E[U\mid X,T]] = 0$. This is Robinson's residual-on-residual regression (Frisch-Waugh-Lovell with nonparametric nuisances).

(b) Perturb $\ell\to\ell+r\delta_\ell$, $m\to m+r\delta_m$ and differentiate $\mathbb E[\psi]$ at $r=0$:
$\partial_\ell: -\mathbb E[\delta_\ell(X)V] = -\mathbb E[\delta_\ell(X)\,\mathbb E[V\mid X]] = 0$;
$\partial_m: \theta\,\mathbb E[\delta_m(X)V] - \mathbb E[(\theta V + U - \theta V)\delta_m(X)] = 0 - \mathbb E[U\delta_m(X)] = 0$.
First-order nuisance errors do not move the moment, so the bias of $\hat\theta$ is second order, roughly $\|\hat\ell-\ell\|\cdot\|\hat m-m\|$. Each nuisance may converge as slowly as $o(n^{-1/4})$ and $\hat\theta$ is still $\sqrt n$-consistent and asymptotically normal. **Cross-fitting** (fit nuisances on $K-1$ folds, form residuals on the held-out fold, average over folds) removes the bias from a unit's own noise leaking into its fitted nuisance, without Donsker-type conditions on the ML learner.

(c) That plug-in score is not orthogonal: regularization bias in $\hat g$ (and its correlation with $T$ through $m$) enters $\hat\theta$ at first order. It shrinks slower than $1/\sqrt n$, so the estimate is biased at the $\sqrt n$ scale and confidence intervals undercover. For binary $T$ with arbitrary heterogeneity, the orthogonal score for the ATE is the AIPW score.""",
        "key_points": [
            "Y - l(X) = theta V + U, so theta is the regression of outcome residuals on treatment residuals (Robinson / FWL)",
            "orthogonality: derivatives of E[psi] w.r.t. l and m vanish because E[V|X] = 0 and E[U|X,T] = 0",
            "bias is second order (product of nuisance errors), so n^{-1/4} nuisance rates still give root-n, asymptotically normal theta",
            "cross-fitting: nuisances fit on other folds remove own-observation overfitting bias",
            "naive plug-in of an ML g-hat is not orthogonal: regularization bias enters at first order, CIs undercover",
        ],
        "source": "https://bradyneal.github.io/Introduction_to_Causal_Inference-Dec17_2020-Neal.pdf",
        "links": [{"label": "Chernozhukov et al. DML (arXiv 1608.00060)", "url": "https://arxiv.org/abs/1608.00060"}],
    },
    {
        "id": "cau-meta-learners",
        "type": "recall",
        "track": "causal",
        "concept": "Causal ML",
        "title": "CATE meta-learners (S, T, X, DR, R) and how to evaluate uplift models",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""You need $\tau(x) = \mathbb E[Y(1)-Y(0)\mid X=x]$ to decide whom to treat (uplift modeling). Explain the S-, T-, X-, DR- and R-learners and when each fails. How do you evaluate a CATE model when no individual effect is ever observed?""",
        "answer": r"""**S-learner**: one model $\hat\mu(x,t)$, $\hat\tau(x) = \hat\mu(x,1)-\hat\mu(x,0)$. Regularization or tree splits can ignore $t$ when it is a weak predictor compared with $x$, which shrinks $\hat\tau$ toward 0.

**T-learner**: separate $\hat\mu_1$, $\hat\mu_0$. No information sharing; the difference of two independently regularized fits creates spurious heterogeneity, and with few treated units $\hat\mu_1$ is poor.

**X-learner** (Künzel et al.): impute individual effects, $D^1_i = Y_i-\hat\mu_0(X_i)$ for treated and $D^0_i = \hat\mu_1(X_i)-Y_i$ for controls; regress each on $X$; combine $\hat\tau = e(x)\hat\tau_0 + (1-e(x))\hat\tau_1$. Each arm's effect model is built from the other arm's outcome model, so the large arm carries the small one. It is strong under imbalance.

**DR-learner**: regress the cross-fitted AIPW pseudo-outcome on $X$; doubly robust and orthogonal. **R-learner** (Nie and Wager): minimize $\sum_i\big[(Y_i-\hat\ell(X_i)) - \tau(X_i)(T_i-\hat e(X_i))\big]^2$, the Robinson residual loss. Neural variants (TARNet, DragonNet) share a representation with one head per arm.

**Evaluation** without ground truth: on a randomized holdout, rank units by $\hat\tau$ and plot uplift/Qini curves (treated-minus-control outcome among the top $k$); estimate the policy value of "treat if $\hat\tau>0$" with IPW or AIPW; check calibration by comparing average predicted vs estimated effects in bins of $\hat\tau$; compare models by held-out R-loss or DR pseudo-outcome MSE. Semi-synthetic benchmarks (e.g. IHDP) supply known effects. Overlap is required throughout.""",
        "key_points": [
            "S-learner: single model with t as a feature; regularization can shrink the effect toward zero",
            "T-learner: separate outcome models per arm; noisy difference, poor with few treated units",
            "X-learner: impute individual effects using the other arm's model, combine with propensity weights; good under imbalance",
            "DR-learner regresses AIPW pseudo-outcomes; R-learner minimizes the Robinson residual loss",
            "evaluate with randomized holdout: uplift/Qini curves, policy value, binned calibration, held-out R-loss",
        ],
        "source": "https://bradyneal.github.io/Introduction_to_Causal_Inference-Dec17_2020-Neal.pdf",
        "links": [{"label": "Künzel et al. meta-learners (arXiv 1706.03461)", "url": "https://arxiv.org/abs/1706.03461"}],
    },
    {
        "id": "cau-invariance-shift",
        "type": "recall",
        "track": "causal",
        "concept": "Causal ML",
        "title": "Causality and distribution shift: invariance, ICP, IRM, anticausal learning",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""A classifier trained on images where cows mostly stand on grass fails on cows on a beach; a model trained on several hospitals fails at a new one. Explain the failure in causal terms. How do invariant causal prediction (ICP) and invariant risk minimization (IRM) use multiple environments, what does the evidence say about IRM, and what does the causal vs anticausal distinction predict about semi-supervised learning?""",
        "answer": r"""ERM uses every feature that predicts $Y$ in the training mix, including **spurious** ones (background, scanner or hospital markers) whose relation to $Y$ comes from the data-collection environment. Causal view: the mechanism $P(Y\mid \mathrm{Pa}(Y))$ is invariant when other parts of the system change (modularity), while $P(Y\mid\text{spurious feature})$ changes across environments, so a model that relies on it breaks under shift.

**ICP** (Peters, Bühlmann, Meinshausen 2016): with data from several environments, accept every feature subset $S$ for which the conditional distribution of $Y$ given $X_S$ (e.g. regression residuals) is the same across environments; the intersection of accepted sets is contained in the causal parents with controlled error, under its assumptions (e.g. linear models, interventions not on $Y$).

**IRM** (Arjovsky et al. 2019): learn a representation $\Phi$ such that one classifier on top is simultaneously optimal in every environment; IRMv1 penalizes the gradient of each environment's risk with respect to a fixed scalar classifier. Evidence: Rosenfeld et al. show IRMv1 can fail in nonlinear settings or with too few environments, and DomainBed (Gulrajani and Lopez-Paz) found carefully tuned ERM matches most domain-generalization methods. Practical tools: group DRO, reweighting, augmentation that breaks the spurious cue, and above all diverse environments.

**Causal vs anticausal** (Schölkopf et al. 2012): if $X$ causes $Y$, $P(X)$ carries no information about $P(Y\mid X)$ (independent mechanisms), so unlabeled $X$ should not help and covariate shift is benign; if $Y$ causes $X$ (label to image), $P(X)$ is informative about $P(Y\mid X)$, so semi-supervised learning can help and label shift is the natural shift model.""",
        "key_points": [
            "ERM exploits spurious features whose relation to Y varies across environments; causal mechanisms P(Y | parents) stay invariant",
            "ICP: accept feature sets whose conditional of Y is invariant across environments; intersection lies within the causal parents",
            "IRM: one classifier on a learned representation must be optimal in all environments (IRMv1 gradient penalty)",
            "evidence: IRMv1 can fail (nonlinear, few environments); tuned ERM is competitive (DomainBed)",
            "causal vs anticausal: unlabeled X helps only in the anticausal direction; covariate shift benign when X causes Y",
        ],
        "source": "https://arxiv.org/abs/1907.02893",
        "links": [{"label": "IRM (arXiv 1907.02893)", "url": "https://arxiv.org/abs/1907.02893"}],
    },
    {
        "id": "cau-gformula-time-varying",
        "type": "intuition",
        "track": "causal",
        "concept": "Adjustment",
        "title": "Invent the g-formula for time-varying treatments",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Two treatment decisions: $A_0$ at baseline (randomized) and $A_1$ later. In between you measure $L_1$ (say a biomarker). $A_0$ affects $L_1$; $L_1$ affects both $A_1$ (doctors treat when $L_1$ is bad) and the outcome $Y$; an unmeasured $U$ affects $L_1$ and $Y$ (not the treatments). You want $\mathbb E[Y^{a_0,a_1}]$, the mean outcome if everyone followed the plan $(a_0, a_1)$. Show why one regression of $Y$ on $(A_0, A_1, L_1)$ cannot give it, and invent an estimator that does.""",
        "answer": r"""**Why one regression fails.** $L_1$ plays three roles: a confounder for $A_1$ ($A_1\leftarrow L_1\to Y$), a mediator of $A_0$ ($A_0\to L_1\to Y$), and a collider ($A_0\to L_1\leftarrow U\to Y$). Conditioning on $L_1$ blocks part of $A_0$'s effect and opens a path through $U$; not conditioning leaves $A_1$ confounded. No adjustment set works. This is treatment-confounder feedback.

**What does hold**: sequential exchangeability. $Y^{a_0,a_1}\perp A_0$, and $Y^{a_0,a_1}\perp A_1\mid A_0, L_1$, because $U$ does not affect $A_1$. Plus positivity at each step and consistency.

**g-formula** (simulate the plan step by step): let $L_1$ respond to $a_0$ as it naturally would, then average the outcome model over that distribution:
$$\mathbb E[Y^{a_0,a_1}] = \sum_{l_1}\mathbb E[Y\mid A_0{=}a_0, L_1{=}l_1, A_1{=}a_1]\;P(L_1{=}l_1\mid A_0{=}a_0).$$
The weights are $P(l_1\mid a_0)$, not the marginal $P(l_1)$ (which would erase $A_0$'s effect through $L_1$), and not conditioning on $l_1$ (which would block it).

**Equivalent IPW / marginal structural model**: weight each unit by $1/\big[P(A_0\mid\cdot)\,P(A_1\mid A_0, L_1)\big]$ (stabilize with numerators $P(A_1\mid A_0)$). In the pseudo-population, $A_1$ no longer depends on $L_1$, so treatment is as if sequentially randomized; then fit $\mathbb E[Y^{a_0,a_1}] = \beta_0+\beta_1a_0+\beta_2a_1$ by weighted regression. G-estimation of structural nested models is the third g-method.

RL link: this is off-policy evaluation of a fixed two-step plan. The IPW weights are the per-decision importance ratios of a deterministic target policy, and the g-formula is fitted-Q evaluation.""",
        "key_points": [
            "L1 is a confounder of A1, a mediator of A0 and a collider (A0 -> L1 <- U), so no single adjustment set works",
            "identification rests on sequential exchangeability, positivity at each step, and consistency",
            "g-formula: sum_l1 E[Y | a0, l1, a1] P(l1 | a0), averaging over L1's distribution under a0",
            "equivalent IPW: weight by 1 / [P(A0) P(A1 | A0, L1)], then fit a marginal structural model",
            "same problem as off-policy evaluation of a multi-step plan in RL",
        ],
        "source": "https://www.hsph.harvard.edu/miguel-hernan/wp-content/uploads/sites/1268/2024/04/hernanrobins_WhatIf_26apr24.pdf",
    },
    {
        "id": "cau-rdd",
        "type": "recall",
        "track": "causal",
        "concept": "Quasi-experiments",
        "title": "Regression discontinuity (and when to use synthetic control)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Students scoring at least 80 on an exam get a scholarship. Explain how regression discontinuity estimates its effect on later earnings: the identifying assumption, the estimand, sharp vs fuzzy designs, estimation choices, and the validity checks. When would you use synthetic control instead?""",
        "answer": r"""**Sharp RDD**: treatment is a deterministic function of the running variable, $D = \mathbb 1[X\ge c]$. **Assumption**: $\mathbb E[Y(0)\mid X=x]$ and $\mathbb E[Y(1)\mid X=x]$ are continuous at $c$; nothing else jumps there and units cannot precisely sort around the cutoff. **Estimand**: the jump $\lim_{x\downarrow c}\mathbb E[Y\mid X=x]-\lim_{x\uparrow c}\mathbb E[Y\mid X=x] = \mathbb E[Y(1)-Y(0)\mid X=c]$, an effect for students right at 80 only. Students at 60 or 95 may respond differently.

**Fuzzy RDD**: crossing $c$ changes the probability of treatment without making it 0 or 1 (some decline the scholarship). The cutoff is then an instrument: the jump in $Y$ divided by the jump in $P(D=1)$ is a Wald ratio, the LATE for compliers at $c$.

**Estimation**: local linear regression on each side within a bandwidth, triangular kernel, MSE-optimal bandwidth with robust bias-corrected confidence intervals (Calonico-Cattaneo-Titiunik). Avoid high-order global polynomials (Gelman and Imbens): they overweight distant points and produce spurious jumps.

**Checks**: a density test at $c$ (McCrary or `rddensity`) for bunching, since students who can retake the exam to reach 80 break the design; predetermined covariates should not jump (covariate balance); placebo cutoffs should show no effect; the estimate should be stable across bandwidths and with a "donut" that drops points at $c$.

**Synthetic control** fits a different setting: one or a few treated aggregate units (a state passes a law) with a long pre-period. Weight untreated units (non-negative, summing to 1) to reproduce the treated unit's pre-treatment path, read the effect as the post-period gap, and do inference with placebo runs on each donor (ratio of post- to pre-period RMSPE). It replaces DiD's parallel-trends assumption with an explicit pre-period fit.""",
        "key_points": [
            "sharp RDD: treatment jumps deterministically at cutoff c; assumption is continuity of potential-outcome means at c",
            "estimand is the local effect at the cutoff, E[Y(1) - Y(0) | X = c]",
            "fuzzy RDD: cutoff as instrument; jump in Y / jump in treatment probability = LATE for compliers at c",
            "estimate with local linear regression, data-driven bandwidth, robust CIs; avoid high-order global polynomials",
            "checks: density/manipulation test, covariate balance, placebo cutoffs, bandwidth sensitivity; synthetic control for few treated aggregate units",
        ],
        "source": "https://mixtape.scunning.com/06-regression_discontinuity",
        "links": [{"label": "Causal Inference: The Mixtape, ch. 6", "url": "https://mixtape.scunning.com/06-regression_discontinuity"}],
    },
    {
        "id": "cau-manski-bounds",
        "type": "puzzle",
        "track": "causal",
        "concept": "Identification",
        "title": "No-assumption (Manski) bounds on the ATE",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Binary outcome $Y\in\{0,1\}$, observational data only, and you are unwilling to assume anything about confounding. You observe $P(T{=}1) = 0.4$, $P(Y{=}1\mid T{=}1) = 0.7$, $P(Y{=}1\mid T{=}0) = 0.5$. Assuming only consistency, what is the largest value the ATE $\mathbb E[Y(1) - Y(0)]$ could take (the upper end of the identified interval)?""",
        "final_answer": "0.58",
        "accept": ["0.580", "29/50"],
        "answer_tol": 1e-6,
        "answer": r"""Split each potential-outcome mean into the observed and the missing part:
$\mathbb E[Y(1)] = \pi\,\mathbb E[Y\mid T{=}1] + (1-\pi)\,\mathbb E[Y(1)\mid T{=}0]$, where the second expectation is unobserved but lies in $[0,1]$. With $\pi = 0.4$:
- $\mathbb E[Y(1)]\in[0.28,\ 0.28+0.6] = [0.28, 0.88]$
- $\mathbb E[Y(0)]\in[0.6\cdot0.5,\ 0.30+0.4] = [0.30, 0.70]$

So ATE $\in[0.28-0.70,\ 0.88-0.30] = [-0.42, 0.58]$. The upper bound is **0.58**.

The interval always has width 1 (the outcome range) and always contains 0, so without assumptions the data cannot even sign the effect. Adding assumptions narrows it: monotone treatment response ($Y(1)\ge Y(0)$ for everyone) raises the lower bound to 0; monotone treatment selection or an instrument narrows it further. This is partial identification: report the set the data and the stated assumptions allow instead of a point estimate under an untestable assumption. Sensitivity analysis is the middle ground: it asks how strong unmeasured confounding would have to be to change the conclusion (Rosenbaum bounds, E-values, DoWhy's simulated confounder).""",
        "source": "https://bradyneal.github.io/Introduction_to_Causal_Inference-Dec17_2020-Neal.pdf",
    },
]
