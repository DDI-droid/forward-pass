# Forward Pass content: track "bayes" (Bayesian & probabilistic ML: VI, MCMC, GPs, graphical models, uncertainty, calibration).

ITEMS = [
    # ------------------------------------------------------------------ code: Gaussian models & GPs
    {
        "id": "bay-blr-posterior",
        "type": "code",
        "track": "bayes",
        "concept": "Bayesian linear models & GPs",
        "title": "Bayesian linear regression: posterior and predictive",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Prior $w\sim\mathcal N(0,\alpha^{-1}I_d)$, likelihood $y_i\sim\mathcal N(w^\top x_i,\beta^{-1})$ (so $\alpha$ is the prior precision and $\beta$ the noise precision).

Implement `blr_posterior(X, y, alpha, beta, X_star)` returning a tuple `(m, S, pred_mean, pred_var)` of NumPy arrays:
$$S=(\alpha I+\beta X^\top X)^{-1},\quad m=\beta SX^\top y,\quad \text{pred\_mean}_j=x_{*j}^\top m,\quad\text{pred\_var}_j=\beta^{-1}+x_{*j}^\top Sx_{*j}.$$
`X` is `(n, d)` ($n$ may be 0), `y` is `(n,)`, `X_star` is `(k, d)`. Shapes out: `(d,)`, `(d, d)`, `(k,)`, `(k,)`. `pred_var` is the variance of a new **noisy** observation $y_*$.

**Example**
```
blr_posterior([[1.],[2.]], [1.,2.], 1.0, 1.0, [[0.],[1.]])
-> (array([0.8333]), array([[0.1667]]), array([0., 0.8333]), array([1., 1.1667]))
```""",
        "starter": "def blr_posterior(X, y, alpha, beta, X_star):\n    import numpy as np\n    pass\n",
        "solution": """def blr_posterior(X, y, alpha, beta, X_star):
    import numpy as np
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    Xs = np.asarray(X_star, float)
    d = Xs.shape[1]
    X = X.reshape(-1, d)
    A = alpha * np.eye(d) + beta * X.T @ X          # posterior precision
    S = np.linalg.inv(A)
    m = beta * S @ (X.T @ y)
    mean = Xs @ m
    var = 1.0 / beta + np.einsum('ij,jk,ik->i', Xs, S, Xs)
    return m, S, mean, var
""",
        "tests": [
            {"call": "blr_posterior([[1.],[2.]], [1.,2.], 1.0, 1.0, [[0.],[1.]])", "expect": "(np.array([5/6]), np.array([[1/6]]), np.array([0., 5/6]), np.array([1., 7/6]))"},
            {"call": "blr_posterior([[1.,0.],[1.,1.],[1.,2.],[1.,3.]], [0.9,2.1,2.9,4.2], 0.5, 4.0, [[1.,1.5],[1.,10.]])", "expect": "(np.array([0.8830877192982459, 1.0762105263157897]), np.array([[0.15859649122807018, -0.06736842105263158], [-0.06736842105263158, 0.04631578947368421]]), np.array([2.4974035087719306, 11.645192982456143]), np.array([0.3107017543859649, 3.69280701754386]))"},
            {"call": "blr_posterior(np.zeros((0, 2)), np.zeros(0), 2.0, 10.0, [[1.,1.],[0.,3.]])", "expect": "(np.array([0., 0.]), np.array([[0.5, 0.], [0., 0.5]]), np.array([0., 0.]), np.array([1.1, 4.6]))", "hidden": True},
            {"call": "blr_posterior([[1.,0.],[1.,1.],[1.,2.],[1.,3.]], [0.9,2.1,2.9,4.2], 1e-8, 1e6, [[1.,0.]])[0]", "check": "np.allclose(out, [0.92, 1.07], atol=1e-5)", "hidden": True},
        ],
        "answer": r"""**Derivation.** The log posterior is $-\frac\alpha2\lVert w\rVert^2-\frac\beta2\lVert y-Xw\rVert^2+\text{const}$, a quadratic in $w$. Completing the square gives precision $\alpha I+\beta X^\top X$ and mean $\beta SX^\top y$. The mean is the ridge solution with $\lambda=\alpha/\beta$, and a vague prior with low noise recovers least squares (last test).

**Predictive** $p(y_*\mid x_*,D)=\mathcal N(x_*^\top m,\ \beta^{-1}+x_*^\top Sx_*)$: noise (aleatoric) plus parameter uncertainty (epistemic). The second term shrinks like $1/n$ near the data and grows away from it ($x=10$ in test 2 has variance 3.69 vs 0.31 inside the data). With no data it reduces to the prior, $\beta^{-1}+\lVert x_*\rVert^2/\alpha$.

**Cost** $O(nd^2+d^3)$. Use `einsum` (or row-wise sums of $(X_*S)\odot X_*$) to get only the diagonal, not the full $k\times k$ covariance. For ill-conditioned problems, solve with a Cholesky factor instead of `inv`.

Kernelizing (replacing $x^\top x'$ by $k(x,x')$) gives GP regression with exactly the same mean/variance structure.""",
    },
    {
        "id": "bay-gp-posterior",
        "type": "code",
        "track": "bayes",
        "concept": "Bayesian linear models & GPs",
        "title": "GP regression posterior with an RBF kernel (Cholesky)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `gp_posterior(X, y, X_star, ell, sf2, sn2)` for GP regression with zero mean, RBF kernel
$$k(x,x')=\sigma_f^2\exp\!\Big(-\frac{\lVert x-x'\rVert^2}{2\ell^2}\Big)$$
(`sf2` $=\sigma_f^2$) and Gaussian noise variance `sn2` $=\sigma_n^2$.

Inputs: `X` `(n, d)`, `y` `(n,)`, `X_star` `(k, d)`. Return `(mean, var)`, each `(k,)`, for the **latent** $f(x_*)$ (no noise added):
$$\mu_*=K_*^\top(K+\sigma_n^2I)^{-1}y,\qquad \sigma_*^2=k(x_*,x_*)-K_*^\top(K+\sigma_n^2I)^{-1}K_*\ (\text{diagonal}).$$
Use a Cholesky factorization, not an explicit inverse.

**Example**
```
gp_posterior([[0.]], [1.], [[0.], [100.]], 1.0, 1.0, 0.25)
-> (array([0.8, 0. ]), array([0.2, 1. ]))
```""",
        "starter": "def gp_posterior(X, y, X_star, ell, sf2, sn2):\n    import numpy as np\n    pass\n",
        "solution": """def gp_posterior(X, y, X_star, ell, sf2, sn2):
    import numpy as np
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    Xs = np.asarray(X_star, float)
    def k(A, B):
        d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
        return sf2 * np.exp(-0.5 * d2 / ell ** 2)
    L = np.linalg.cholesky(k(X, X) + sn2 * np.eye(len(X)))
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    Ks = k(X, Xs)                          # (n, k)
    mean = Ks.T @ alpha
    v = np.linalg.solve(L, Ks)
    var = sf2 - (v ** 2).sum(axis=0)
    return mean, var
""",
        "tests": [
            {"call": "gp_posterior([[0.]], [1.], [[0.], [100.]], 1.0, 1.0, 0.25)", "expect": "(np.array([0.8, 0.0]), np.array([0.2, 1.0]))"},
            {"call": "gp_posterior(np.array([[-1.5],[-0.5],[0.3],[1.2],[2.0]]), np.sin(np.array([-1.5,-0.5,0.3,1.2,2.0])), np.array([[0.],[1.],[5.]]), 0.8, 1.5, 0.01)", "expect": "(np.array([9.075670894598025e-03, 8.332821018115376e-01, 5.160753901971678e-04]), np.array([0.0226300996969786, 0.01936071512162107, 1.499997930976988]))"},
            {"call": "gp_posterior(np.array([[0.,0.],[1.,0.],[0.,1.]]), np.array([1.,-1.,0.5]), np.array([[0.5,0.5],[1.,0.]]), 1.3, 2.0, 0.1)", "expect": "(np.array([-0.05601897973262931, -0.8372494628568268]), np.array([0.12268941790408117, 0.09041496716464459]))", "hidden": True},
            {"call": "gp_posterior(np.array([[0.],[1.],[2.]]), np.array([1.,-1.,0.5]), np.array([[0.],[1.],[2.]]), 0.7, 1.0, 1e-8)", "check": "np.allclose(out[0], [1., -1., 0.5], atol=1e-4) and np.all(np.abs(out[1]) < 1e-4)", "hidden": True},
        ],
        "answer": r"""With $L=\mathrm{chol}(K+\sigma_n^2I)$: $\alpha=L^{-\top}L^{-1}y$, $\mu_*=K_*^\top\alpha$, $v=L^{-1}K_*$, $\sigma_*^2=\sigma_f^2-\sum v^2$ column-wise. This is Algorithm 2.1 of Rasmussen & Williams. Cost: $O(n^3)$ for the factorization, then $O(n)$ per test mean and $O(n^2)$ per test variance.

What the tests show: at a training point the mean is shrunk toward the prior mean 0 ($1/(1+0.25)=0.8$) and the variance drops; far from the data the posterior reverts to the prior ($\mu=0$, $\sigma^2=\sigma_f^2$); with near-zero noise the GP interpolates. The variance never depends on $y$, only on input locations.

Pitfalls: forgetting the $-\frac12$ or the square in the kernel; adding $\sigma_n^2$ to the test variance (that is the predictive variance of $y_*$, a different quantity); inverting $K$ directly (unstable). Add a small jitter ($10^{-8}$) to the diagonal when $\sigma_n^2\approx0$. Batch the test points through one triangular solve rather than looping.""",
    },
    {
        "id": "bay-gp-log-marginal",
        "type": "code",
        "track": "bayes",
        "concept": "Bayesian linear models & GPs",
        "title": "GP log marginal likelihood",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `gp_log_marginal(X, y, ell, sf2, sn2)` returning the float
$$\log p(y\mid X)=-\tfrac12y^\top(K+\sigma_n^2I)^{-1}y-\tfrac12\log|K+\sigma_n^2I|-\tfrac n2\log2\pi$$
for the same zero-mean RBF GP as before ($k(x,x')=\sigma_f^2e^{-\lVert x-x'\rVert^2/2\ell^2}$, `X` `(n, d)`, `y` `(n,)`). Use a Cholesky factor $L$: $\log|K+\sigma_n^2I|=2\sum_i\log L_{ii}$.

**Example** (one point: $y\sim\mathcal N(0,\sigma_f^2+\sigma_n^2)$)
```
gp_log_marginal([[0.]], [1.], 1.0, 1.0, 0.25)  ->  -1.4305103088617774
```""",
        "starter": "def gp_log_marginal(X, y, ell, sf2, sn2):\n    import numpy as np\n    pass\n",
        "solution": """def gp_log_marginal(X, y, ell, sf2, sn2):
    import numpy as np
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n = len(y)
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    K = sf2 * np.exp(-0.5 * d2 / ell ** 2) + sn2 * np.eye(n)
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    return float(-0.5 * y @ alpha - np.log(np.diag(L)).sum() - 0.5 * n * np.log(2 * np.pi))
""",
        "tests": [
            {"call": "gp_log_marginal([[0.]], [1.], 1.0, 1.0, 0.25)", "expect": "-1.4305103088617774"},
            {"call": "gp_log_marginal(np.array([[-1.5],[-0.5],[0.3],[1.2],[2.0]]), np.sin(np.array([-1.5,-0.5,0.3,1.2,2.0])), 0.8, 1.5, 0.01)", "expect": "-5.407334058183093"},
            {"call": "gp_log_marginal(np.array([[0.,0.],[1.,0.],[0.,1.]]), np.array([1.,-1.,0.5]), 1.3, 2.0, 0.1)", "expect": "-4.812031915865172", "hidden": True},
            {"call": "gp_log_marginal(np.linspace(0, 5, 12)[:, None], np.sin(np.linspace(0, 5, 12)), 1.0, 1.0, 0.01) - gp_log_marginal(np.linspace(0, 5, 12)[:, None], np.sin(np.linspace(0, 5, 12)), 0.05, 1.0, 0.01)", "expect": "14.540462746898411", "hidden": True},
        ],
        "answer": r"""Three terms: **data fit** $-\frac12y^\top K_y^{-1}y$ (Mahalanobis distance of the data under the prior), **complexity penalty** $-\frac12\log|K_y|$ (flexible kernels spread probability over many datasets, so their determinant is large), and a constant. Maximizing it over $(\ell,\sigma_f^2,\sigma_n^2)$ is type-II maximum likelihood / empirical Bayes, Bayesian Occam's razor in action. The last test shows a sensible lengthscale beating a tiny one by about 14.5 nats on smooth data: the short lengthscale "explains" the data as independent points and pays for it.

Gradient for hyperparameters: $\partial_\theta\log p=\frac12\mathrm{tr}\big((\alpha\alpha^\top-K_y^{-1})\partial_\theta K_y\big)$, with $\alpha=K_y^{-1}y$.

Pitfalls: computing `np.linalg.det` directly underflows or overflows for moderate $n$; use $2\sum\log L_{ii}$ (or `slogdet`). The surface is non-convex, with local optima such as "everything is noise" (long $\ell$, large $\sigma_n$) vs "interpolate" (short $\ell$). Use restarts or sensible priors on hyperparameters. Cost $O(n^3)$.""",
    },
    {
        "id": "bay-expected-improvement",
        "type": "code",
        "track": "bayes",
        "concept": "Bayesian linear models & GPs",
        "title": "Expected improvement for Bayesian optimization",
        "difficulty": "easy",
        "priority": 2,
        "source": "https://arxiv.org/abs/1807.02811",
        "prompt": r"""In Bayesian optimization (maximization) a GP posterior gives, at each candidate $x$, $f(x)\sim\mathcal N(\mu(x),\sigma^2(x))$. With incumbent value `best` and exploration margin $\xi\ge0$, the expected improvement is
$$\mathrm{EI}(x)=\mathbb E\big[\max(f(x)-\text{best}-\xi,\,0)\big].$$
Implement `expected_improvement(mu, sigma, best, xi=0.0)` for arrays `mu`, `sigma` (shape `(k,)`, $\sigma\ge0$), returning a float array `(k,)` in closed form:
$$\mathrm{EI}=\Delta\,\Phi(\Delta/\sigma)+\sigma\,\varphi(\Delta/\sigma),\qquad\Delta=\mu-\text{best}-\xi,$$
with $\mathrm{EI}=\max(\Delta,0)$ when $\sigma=0$. NumPy has no `erf`; use `math.erf` for $\Phi(z)=\frac12(1+\mathrm{erf}(z/\sqrt2))$.

**Example**
```
expected_improvement(np.array([0.0, 0.5, 1.0]), np.array([1.0, 0.1, 0.0]), 0.4)
-> array([0.2304, 0.1083, 0.6])
```""",
        "starter": "def expected_improvement(mu, sigma, best, xi=0.0):\n    import numpy as np\n    import math\n    pass\n",
        "solution": """def expected_improvement(mu, sigma, best, xi=0.0):
    import numpy as np
    import math
    mu = np.asarray(mu, float)
    sigma = np.asarray(sigma, float)
    out = np.zeros_like(mu)
    for i in range(len(mu)):
        d = mu[i] - best - xi
        s = sigma[i]
        if s <= 0:
            out[i] = max(d, 0.0)
            continue
        z = d / s
        cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        out[i] = d * cdf + s * pdf
    return out
""",
        "tests": [
            {"call": "expected_improvement(np.array([0.0, 0.5, 1.0]), np.array([1.0, 0.1, 0.0]), 0.4)", "expect": "np.array([0.2304388369823789, 0.10833154706029445, 0.6])", "tol": 1e-8},
            {"call": "expected_improvement(np.array([0.0]), np.array([1.0]), 0.0)", "expect": "np.array([0.39894228027845796])", "tol": 1e-8},
            {"call": "expected_improvement(np.array([1.0, 0.8]), np.array([0.05, 0.6]), 1.0)", "check": "np.allclose(out, [0.0199471140139229, 0.15254166861089108], atol=1e-8) and int(np.argmax(out)) == 1", "hidden": True},
            {"call": "expected_improvement(np.array([0.2, 2.0, -1.0]), np.array([0.0, 0.5, 2.0]), 1.0, xi=0.1)", "expect": "np.array([0.0, 0.9071377919429141, 0.15136026283990628])", "tol": 1e-8, "hidden": True},
        ],
        "answer": r"""**Derivation.** With $f=\mu+\sigma Z$, the improvement is positive when $Z>-\Delta/\sigma$:
$$\mathbb E[(\Delta+\sigma Z)\mathbb 1\{Z>-\Delta/\sigma\}]=\Delta\,\Phi(\Delta/\sigma)+\sigma\,\varphi(\Delta/\sigma),$$
using $\int_{-c}^\infty z\varphi(z)\,dz=\varphi(c)$. The tests check against direct numerical integration. $O(k)$.

**Exploration vs exploitation.** EI increases in both $\Delta$ (exploit: high mean) and $\sigma$ (explore: high uncertainty). In test 3 a point whose mean is *below* the incumbent beats one sitting at it, because of its larger $\sigma$. At an already-evaluated noiseless point $\sigma=0$ and $\mu\le$ best, so EI is 0 and BO never re-samples it. $\xi>0$ demands a margin and pushes toward exploration.

**Alternatives.**
- Probability of improvement $\Phi(\Delta/\sigma)$: ignores the size of the gain and is too greedy.
- GP-UCB $\mu+\sqrt{\beta_t}\,\sigma$: has regret guarantees (Srinivas et al.).
- Thompson sampling: maximize one posterior sample.
- Knowledge gradient and entropy search: value of information.

**Practice.**
- With noisy observations, "best" should be the best posterior mean, not the best noisy $y$ (noisy EI).
- Maximize EI with multistart L-BFGS: it is cheap but multimodal.
- Batch BO needs q-EI or fantasized observations.
- The GP's hyperparameters (fit by marginal likelihood) matter more than the choice of acquisition function.

Pitfalls: dividing by $\sigma=0$; using $\Phi(\Delta)$ instead of $\Phi(\Delta/\sigma)$; flipping the sign of $\Delta$ (that is the minimization convention).""",
        "links": [{"label": "Frazier, A Tutorial on Bayesian Optimization (arXiv 1807.02811)", "url": "https://arxiv.org/abs/1807.02811"}],
    },
    # ------------------------------------------------------------------ code: MCMC
    {
        "id": "bay-mh-random-walk",
        "type": "code",
        "track": "bayes",
        "concept": "MCMC",
        "title": "Random-walk Metropolis–Hastings with given randomness",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `metropolis_hastings(log_p, x0, eps, u, step)` for a 1-D target with unnormalized log density `log_p` (a Python callable; it may return `-inf` outside the support).

For $t = 0,\dots,T-1$ (with $T$ = `len(eps)` = `len(u)`): propose $x' = x + \text{step}\cdot\varepsilon_t$ and **accept iff** $\log u_t < \log p(x') - \log p(x)$. The chain records the current state after each step (repeating it on rejection).

Return `(chain, acc_rate)`: a float NumPy array of length $T$ and the fraction of accepted proposals.

**Example** (standard normal target)
```
metropolis_hastings(lambda x: -0.5 * x * x, 0.0, [1.0, -0.5, 2.0, 0.3], [0.5, 0.9, 0.05, 0.99], 1.0)
-> (array([1. , 0.5, 0.5, 0.5]), 0.5)
```
Constraints: $u_t\in(0,1)$, $T\ge1$.""",
        "starter": "def metropolis_hastings(log_p, x0, eps, u, step):\n    import numpy as np\n    pass\n",
        "solution": """def metropolis_hastings(log_p, x0, eps, u, step):
    import numpy as np
    import math
    x = float(x0)
    lp = log_p(x)
    chain = []
    acc = 0
    for e, uu in zip(eps, u):
        prop = x + step * e
        lp_prop = log_p(prop)
        if math.log(uu) < lp_prop - lp:      # symmetric proposal: Hastings ratio is 1
            x, lp = prop, lp_prop
            acc += 1
        chain.append(x)
    return np.array(chain, dtype=float), acc / len(eps)
""",
        "tests": [
            {"call": "metropolis_hastings(lambda x: -0.5 * x * x, 0.0, [1.0, -0.5, 2.0, 0.3], [0.5, 0.9, 0.05, 0.99], 1.0)", "expect": "(np.array([1.0, 0.5, 0.5, 0.5]), 0.5)"},
            {"call": "metropolis_hastings(lambda x: -x if x >= 0 else -np.inf, 1.0, [-2.0, 0.5, -0.2, 1.0, -1.5], [0.01, 0.3, 0.7, 0.2, 0.6], 1.0)", "expect": "(np.array([1.0, 1.5, 1.3, 2.3, 0.8]), 0.8)"},
            {"call": "metropolis_hastings(lambda x: -0.5 * x * x, 2.0, [1.0, -1.0, 0.5], [0.3, 0.6, 0.9], 0.0)", "expect": "(np.array([2.0, 2.0, 2.0]), 1.0)", "hidden": True},
            {"call": "metropolis_hastings(lambda x: -0.5 * x * x, 3.0, np.random.randn(5000), np.random.rand(5000), 2.4)", "check": "abs(out[1] - 0.445) < 1e-9 and abs(out[0][1000:].mean()) < 0.15 and abs(out[0][1000:].var() - 1) < 0.15", "hidden": True},
        ],
        "answer": r"""Work in log space and compare $\log u$ with the log ratio. Only a *ratio* of target densities appears, so the normalizing constant (for a posterior, the evidence) cancels. A `-inf` proposal gives a ratio of $-\infty$ and is always rejected. With a symmetric proposal the Hastings factor $q(x\mid x')/q(x'\mid x)=1$; for an asymmetric proposal (e.g. MALA, or a log-normal walk on a positive parameter) you must add $\log q(x\mid x')-\log q(x'\mid x)$.

**Classic bug:** on rejection you must record the *current state again*. Dropping rejected steps, or recording only accepted states, biases the chain toward low-probability regions.

**Tuning:** too small a step accepts almost everything but barely moves (step 0 accepts 100%); too large rejects almost everything. For Gaussian-like targets, the optimal random-walk scale is $\approx2.4/\sqrt d$ standard deviations, giving acceptance ≈ 0.44 in 1-D (the last test lands at 0.445) and ≈ 0.234 as $d\to\infty$. The $1/\sqrt d$ shrinkage is why random-walk MH needs $O(d)$ steps per independent sample.""",
    },
    {
        "id": "bay-gibbs-bivariate",
        "type": "code",
        "track": "bayes",
        "concept": "MCMC",
        "title": "Gibbs sampler for a correlated bivariate Gaussian",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Target: $(x,y)\sim\mathcal N\!\Big(0,\begin{bmatrix}1&\rho\\\rho&1\end{bmatrix}\Big)$. Its full conditionals are $x\mid y\sim\mathcal N(\rho y,1-\rho^2)$ and $y\mid x\sim\mathcal N(\rho x,1-\rho^2)$.

Implement `gibbs_bivariate(rho, x0, y0, z)` where `z` is a `(T, 2)` array of standard-normal draws. Sweep $t$: first $x\leftarrow\rho y+\sqrt{1-\rho^2}\,z_{t,0}$, then $y\leftarrow\rho x+\sqrt{1-\rho^2}\,z_{t,1}$ **using the new $x$**. Return a `(T, 2)` float array of the state after each sweep.

**Example**
```
gibbs_bivariate(0.5, 0.0, 1.0, [[0.2, -0.1], [1.0, 0.5], [-0.3, 0.0]])
-> array([[0.6732, 0.25  ], [0.9910, 0.9285], [0.2045, 0.1022]])
```""",
        "starter": "def gibbs_bivariate(rho, x0, y0, z):\n    import numpy as np\n    pass\n",
        "solution": """def gibbs_bivariate(rho, x0, y0, z):
    import numpy as np
    z = np.asarray(z, float)
    s = np.sqrt(1.0 - rho ** 2)
    x, y = float(x0), float(y0)
    out = np.zeros((len(z), 2))
    for t in range(len(z)):
        x = rho * y + s * z[t, 0]
        y = rho * x + s * z[t, 1]
        out[t] = (x, y)
    return out
""",
        "tests": [
            {"call": "gibbs_bivariate(0.5, 0.0, 1.0, [[0.2, -0.1], [1.0, 0.5], [-0.3, 0.0]])", "expect": "np.array([[0.6732050807568877, 0.24999999999999997], [0.9910254037844386, 0.9285254037844386], [0.20445508075688773, 0.10222754037844387]])"},
            {"call": "gibbs_bivariate(0.0, 3.0, 3.0, [[0.1, 0.2], [-0.3, 0.4]])", "expect": "np.array([[0.1, 0.2], [-0.3, 0.4]])"},
            {"call": "gibbs_bivariate(0.9, 5.0, -5.0, np.random.randn(20000, 2))", "check": "abs(np.corrcoef(out[500:].T)[0, 1] - 0.9) < 0.02 and np.all(np.abs(out[500:].mean(axis=0)) < 0.1)", "hidden": True},
            {"call": "gibbs_bivariate(0.99, 0.0, 0.0, np.random.randn(20000, 2))", "check": "abs(np.corrcoef(out[1000:-1, 0], out[1001:, 0])[0, 1] - 0.99 ** 2) < 0.005", "hidden": True},
        ],
        "answer": r"""Each update draws exactly from a full conditional, so every proposal is accepted (Gibbs is MH with acceptance 1). $O(T)$.

**Mixing.** Substitute one update into the next: $x_{t+1}=\rho^2x_t+\text{noise}$, so the $x$-chain is AR(1) with coefficient $\rho^2$. Its integrated autocorrelation time is $(1+\rho^2)/(1-\rho^2)$: about 9.5 sweeps at $\rho=0.9$ and about 100 at $\rho=0.99$. The last test checks the lag-1 autocorrelation $\approx\rho^2$. Axis-aligned moves cannot travel along a narrow diagonal ridge.

**Fixes:** sample $(x,y)$ jointly (**blocking**), rotate or reparameterize to decorrelate, integrate variables out (**collapsing**), or use HMC, which follows the ridge using gradients.

Pitfall: using the *old* $x$ when updating $y$ gives a different (wrong) kernel. Conditional variance is $1-\rho^2$, so the noise scale is its square root.""",
    },
    {
        "id": "bay-hmc-leapfrog",
        "type": "code",
        "track": "bayes",
        "concept": "MCMC",
        "title": "One HMC step: leapfrog plus Metropolis correction",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `hmc_step(q0, p0, U, grad_U, eps, L, u)` for Hamiltonian Monte Carlo with identity mass matrix, $H(q,p)=U(q)+\tfrac12\lVert p\rVert^2$.

- `q0`, `p0`: 1-D arrays (position, freshly drawn momentum). `U`, `grad_U`: callables on a 1-D array.
- Leapfrog with step `eps` for `L` steps: half-step momentum $p\leftarrow p-\frac\epsilon2\nabla U(q)$; then $L$ times: $q\leftarrow q+\epsilon p$, and a full momentum step $p\leftarrow p-\epsilon\nabla U(q)$ except after the last position update, where you take a final half step instead.
- $\Delta H=H(q_L,p_L)-H(q_0,p_0)$. **Accept iff** $\log u<-\Delta H$.

Return `(q_next, accepted, dH)`: `q_next` is the proposal if accepted, else a copy of `q0` (float array); `accepted` a bool; `dH` a float.

**Example** (harmonic oscillator $U=\frac12q^2$; the exact flow for time 1 gives $q=\cos1=0.5403$)
```
hmc_step(np.array([1.0]), np.array([0.0]), U, grad_U, 0.1, 10, 0.5)
-> (array([0.53995125]), True, -0.0008855658082692064)
```
In the tests, `U` / `grad_U` are `_U1`/`_gU1` ($\frac12\lVert q\rVert^2$) and `_U2`/`_gU2` ($\frac12(q_1^2+10q_2^2)$).""",
        "starter": "def hmc_step(q0, p0, U, grad_U, eps, L, u):\n    import numpy as np\n    pass\n",
        "solution": """def hmc_step(q0, p0, U, grad_U, eps, L, u):
    import numpy as np
    import math
    q0 = np.asarray(q0, float)
    p0 = np.asarray(p0, float)
    q, p = q0.copy(), p0.copy()
    H0 = U(q) + 0.5 * np.sum(p ** 2)
    p = p - 0.5 * eps * grad_U(q)
    for i in range(L):
        q = q + eps * p
        if i < L - 1:
            p = p - eps * grad_U(q)
    p = p - 0.5 * eps * grad_U(q)
    dH = float(U(q) + 0.5 * np.sum(p ** 2) - H0)
    accepted = bool(math.log(u) < -dH)
    return (q if accepted else q0.copy()), accepted, dH
""",
        "setup": """def _U1(q):
    return 0.5 * np.sum(np.asarray(q) ** 2)

def _gU1(q):
    return np.asarray(q, float)

def _U2(q):
    return 0.5 * (q[0] ** 2 + 10.0 * q[1] ** 2)

def _gU2(q):
    return np.array([q[0], 10.0 * q[1]])
""",
        "tests": [
            {"call": "hmc_step(np.array([1.0]), np.array([0.0]), _U1, _gU1, 0.1, 10, 0.5)", "expect": "(np.array([0.5399512509335084]), True, -0.0008855658082692064)"},
            {"call": "hmc_step(np.array([1.0, 0.5]), np.array([0.3, -0.2]), _U2, _gU2, 0.2, 5, 0.3)", "expect": "(np.array([0.7928781824, -0.49350400000000005]), True, -0.00508362193137013)"},
            {"call": "hmc_step(np.array([1.0, 0.5]), np.array([0.3, -0.2]), _U2, _gU2, 0.62, 10, 0.8)", "expect": "(np.array([1.0, 0.5]), False, 0.37760804044292584)", "hidden": True},
            {"call": "hmc_step(np.array([1.0]), np.array([0.5]), _U1, _gU1, 2.1, 20, 0.5)", "check": "np.allclose(out[0], [1.0]) and not out[1] and out[2] > 1e6", "hidden": True},
            {"call": "hmc_step(np.array([1.0]), np.array([0.0]), _U1, _gU1, 0.05, 20, 0.5)[2] / hmc_step(np.array([1.0]), np.array([0.0]), _U1, _gU1, 0.1, 10, 0.5)[2]", "check": "0.2 < out < 0.3", "hidden": True},
        ],
        "answer": r"""Leapfrog = half kick, (drift, kick) repeated, with the last kick a half kick. That is $L+1$ gradient evaluations (cache the gradient across steps in production). Then a Metropolis test on the total energy.

**Why it is a valid MH proposal:** leapfrog is **reversible** (negate the momentum and you retrace the path) and **volume-preserving** (symplectic), so the proposal density ratio is 1 and only $e^{-\Delta H}$ remains in the acceptance. Leapfrog does not conserve $H$ exactly, but the error is $O(\epsilon^2)$ over a trajectory and does not drift. The last test shows halving $\epsilon$ cuts $\Delta H$ by ~4×.

**Stability:** for a quadratic with frequency $\omega$, leapfrog is stable only for $\epsilon<2/\omega$. In test 4, $\epsilon=2.1>2$ explodes and is rejected. In the anisotropic target ($\omega=\sqrt{10}$, limit $\approx0.63$), $\epsilon=0.62$ already has a large energy error. The stiffest direction sets the step size, which is why a mass matrix (preconditioning) matters.

Pitfalls: a full instead of half step at the ends (breaks reversibility, biases samples); forgetting to resample momentum between iterations; returning the proposal on rejection.""",
    },
    # ------------------------------------------------------------------ code: VI
    {
        "id": "bay-elbo-gaussian",
        "type": "code",
        "track": "bayes",
        "concept": "Variational inference",
        "title": "Closed-form ELBO for a Gaussian–Gaussian model",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Model: $z\sim\mathcal N(0,s_0^2)$, $x_i\mid z\sim\mathcal N(z,\sigma^2)$ i.i.d. for $i=1..n$. Variational family $q(z)=\mathcal N(m,v)$.

Implement `gaussian_elbo(x, prior_var, noise_var, m, v)` returning `(elbo, m_star, v_star)`:
- `elbo` $=\mathbb E_q[\log p(x\mid z)]+\mathbb E_q[\log p(z)]+\mathbb H[q]$ in closed form, using $\mathbb E_q[(x_i-z)^2]=(x_i-m)^2+v$, $\mathbb E_q[z^2]=m^2+v$, $\mathbb H[q]=\frac12\log(2\pi ev)$.
- `(m_star, v_star)`: the maximizer of the ELBO over $(m,v)$.

**Example** (one observation $x=0$ with $s_0^2=\sigma^2=1$; $q$ equals the exact posterior $\mathcal N(0,\tfrac12)$, so the ELBO equals $\log p(x)=\log\mathcal N(0;0,2)$)
```
gaussian_elbo([0.0], 1.0, 1.0, 0.0, 0.5)  ->  (-1.2655121234846454, 0.0, 0.5)
```""",
        "starter": "def gaussian_elbo(x, prior_var, noise_var, m, v):\n    import numpy as np\n    pass\n",
        "solution": """def gaussian_elbo(x, prior_var, noise_var, m, v):
    import numpy as np
    x = np.asarray(x, float)
    n = len(x)
    e_loglik = -0.5 * n * np.log(2 * np.pi * noise_var) - (np.sum((x - m) ** 2) + n * v) / (2 * noise_var)
    e_logprior = -0.5 * np.log(2 * np.pi * prior_var) - (m ** 2 + v) / (2 * prior_var)
    entropy = 0.5 * np.log(2 * np.pi * np.e * v)
    v_star = 1.0 / (1.0 / prior_var + n / noise_var)
    m_star = v_star * x.sum() / noise_var
    return float(e_loglik + e_logprior + entropy), float(m_star), float(v_star)
""",
        "tests": [
            {"call": "gaussian_elbo([0.0], 1.0, 1.0, 0.0, 0.5)", "expect": "(-1.2655121234846454, 0.0, 0.5)"},
            {"call": "gaussian_elbo([1.2, 0.8, 1.9], 2.0, 0.5, 0.0, 1.0)", "expect": "(-10.503668419054073, 1.2, 0.15384615384615385)"},
            {"call": "gaussian_elbo([1.2, 0.8, 1.9], 2.0, 0.5, 1.2, 1 / 6.5)[0]", "expect": "-4.009569507504868", "hidden": True},
            {"call": "gaussian_elbo([1.2, 0.8, 1.9], 2.0, 0.5, 1.2, 1 / 6.5)[0] - gaussian_elbo([1.2, 0.8, 1.9], 2.0, 0.5, 0.5, 0.3)[0]", "expect": "1.7335853137121722", "hidden": True},
        ],
        "answer": r"""Expand each Gaussian log density and take expectations: only $\mathbb E_q[z]=m$ and $\mathbb E_q[z^2]=m^2+v$ are needed.

**Maximizer.** $\partial_m$: $\sum_i(x_i-m)/\sigma^2-m/s_0^2=0$. $\partial_v$: $-\frac n{2\sigma^2}-\frac1{2s_0^2}+\frac1{2v}=0$. So
$$v^\star=\Big(\frac1{s_0^2}+\frac n{\sigma^2}\Big)^{-1},\qquad m^\star=v^\star\frac{\sum_ix_i}{\sigma^2},$$
exactly the conjugate posterior. The family contains the true posterior, so the bound is tight: $\mathrm{ELBO}(m^\star,v^\star)=\log p(x)$, with $p(x)=\mathcal N(0,\sigma^2I+s_0^2\mathbf 1\mathbf 1^\top)$ (test 3: $-4.0096$).

**The gap is the KL.** $\log p(x)-\mathrm{ELBO}(q)=\mathrm{KL}(q\Vert p(z\mid x))$. Test 4 checks that the ELBO difference equals $\mathrm{KL}(\mathcal N(0.5,0.3)\Vert\mathcal N(1.2,1/6.5))=1.7336$.

The $v$ terms show the trade-off: the expected log-likelihood and prior push $v\to0$ (be certain), and the entropy $\frac12\log v$ pushes $v$ up. Pitfall: forgetting the $nv$ term in the likelihood expectation. Then the optimal $v$ is the prior variance: the data stop shrinking the uncertainty.""",
    },
    {
        "id": "bay-cavi-normal-gamma",
        "type": "code",
        "track": "bayes",
        "concept": "Variational inference",
        "title": "CAVI for a Normal with unknown mean and precision",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Model (Bishop §10.1.3): $x_i\sim\mathcal N(\mu,\tau^{-1})$, $\mu\mid\tau\sim\mathcal N(\mu_0,(\lambda_0\tau)^{-1})$, $\tau\sim\mathrm{Gamma}(a_0,b_0)$ (rate $b_0$). Mean-field $q(\mu)q(\tau)$ with $q(\mu)=\mathcal N(\mu_N,\lambda_N^{-1})$, $q(\tau)=\mathrm{Gamma}(a_N,b_N)$.

Implement `cavi_normal_gamma(x, mu0, lam0, a0, b0, E_tau, iters=1)`. Starting from the given $\mathbb E[\tau]$, each iteration does:
1. update $q(\mu)$: $\ \mu_N=\dfrac{\lambda_0\mu_0+N\bar x}{\lambda_0+N},\quad\lambda_N=(\lambda_0+N)\,\mathbb E[\tau]$
2. update $q(\tau)$ with the new $q(\mu)$: $\ a_N=a_0+\dfrac{N+1}2,\quad b_N=b_0+\dfrac12\,\mathbb E_\mu\Big[\sum_i(x_i-\mu)^2+\lambda_0(\mu-\mu_0)^2\Big]$, where $\mathbb E_\mu[(c-\mu)^2]=(c-\mu_N)^2+1/\lambda_N$
3. set $\mathbb E[\tau]=a_N/b_N$.

Return floats `(mu_N, lam_N, a_N, b_N)` after `iters` iterations.

**Example**
```
cavi_normal_gamma([2.0, 2.0], 1.0, 0.5, 2.0, 3.0, 0.5)  ->  (1.8, 1.25, 3.5, 4.2)
```""",
        "starter": "def cavi_normal_gamma(x, mu0, lam0, a0, b0, E_tau, iters=1):\n    import numpy as np\n    pass\n",
        "solution": """def cavi_normal_gamma(x, mu0, lam0, a0, b0, E_tau, iters=1):
    import numpy as np
    x = np.asarray(x, float)
    N = len(x)
    xbar = x.mean()
    for _ in range(iters):
        mu_N = (lam0 * mu0 + N * xbar) / (lam0 + N)
        lam_N = (lam0 + N) * E_tau
        a_N = a0 + (N + 1) / 2
        e_sq = np.sum((x - mu_N) ** 2) + N / lam_N + lam0 * ((mu_N - mu0) ** 2 + 1 / lam_N)
        b_N = b0 + 0.5 * e_sq
        E_tau = a_N / b_N
    return float(mu_N), float(lam_N), float(a_N), float(b_N)
""",
        "tests": [
            {"call": "cavi_normal_gamma([2.0, 2.0], 1.0, 0.5, 2.0, 3.0, 0.5)", "expect": "(1.8, 1.25, 3.5, 4.2)"},
            {"call": "cavi_normal_gamma([1.0, 2.0, 0.5, 1.5, 3.0], 0.0, 1.0, 1.0, 1.0, 1.0)", "expect": "(1.3333333333333333, 6.0, 4.0, 4.416666666666667)"},
            {"call": "cavi_normal_gamma([1.0, 2.0, 0.5, 1.5, 3.0], 0.0, 1.0, 1.0, 1.0, 1.0, iters=2)", "expect": "(1.3333333333333333, 5.433962264150943, 4.0, 4.46875)", "hidden": True},
            {"call": "cavi_normal_gamma([1.0, 2.0, 0.5, 1.5, 3.0], 0.0, 1.0, 1.0, 1.0, 1.0, iters=100)", "check": "abs(out[1] - 6 * out[2] / out[3]) < 1e-9 and abs(out[1] - 5.361702127659575) < 1e-9 and abs(out[3] - 4.476190476190476) < 1e-9", "hidden": True},
        ],
        "answer": r"""**Where the updates come from.** CAVI sets $\log q^\star(\mu)=\mathbb E_{\tau}[\log p(x,\mu,\tau)]+\text{const}$. That expression is quadratic in $\mu$, with precision $(\lambda_0+N)\mathbb E[\tau]$ and mean the precision-weighted average of $\mu_0$ and $\bar x$, hence Gaussian. Likewise $\log q^\star(\tau)=\mathbb E_\mu[\log p]+\text{const}=\big(a_0-1+\frac{N+1}2\big)\log\tau-\tau\big(b_0+\frac12\mathbb E_\mu[\cdots]\big)$, hence Gamma. The $(N+1)/2$ counts $N$ data terms plus the $\tau$ inside the prior on $\mu$. $\mathbb E_\mu[(c-\mu)^2]$ adds the variance $1/\lambda_N$ to the squared error at the mean.

**Dynamics.** $\mu_N$ and $a_N$ are fixed after one step; only $\lambda_N$ and $b_N$ are coupled, through $\mathbb E[\tau]$. Each update is a coordinate ascent step on the ELBO, so the ELBO increases monotonically to a fixed point where $\lambda_N=(\lambda_0+N)a_N/b_N$ (last test).

**Mean-field cost.** The exact posterior is Normal–Gamma, where $\mu$'s spread depends on $\tau$; the factorized $q$ throws that coupling away. The usual result is under-dispersion: $q(\mu)$ is narrower than the true marginal of $\mu$, which is a Student-t. For the 5-point test data at convergence: $1/\lambda_N\approx0.187$ vs an exact marginal variance $\approx0.261$. Pitfall: updating $q(\tau)$ with the *old* $\lambda_N$ (not coordinate ascent anymore).""",
    },
    # ------------------------------------------------------------------ code: Laplace
    {
        "id": "bay-laplace-logistic",
        "type": "code",
        "track": "bayes",
        "concept": "Laplace & model evidence",
        "title": "Laplace approximation for 1-D Bayesian logistic regression",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""1-D logistic regression without bias: $p(y=1\mid x,w)=\sigma(wx)$, prior $w\sim\mathcal N(0,s^2)$ (`prior_var` $=s^2$).

Implement `laplace_logistic_1d(x, y, prior_var)` returning floats `(w_map, var, log_evidence)`:
- `w_map`: maximizer of $\log p(y\mid w)+\log p(w)$, found by **Newton's method from $w=0$** (gradient $\sum_i(y_i-p_i)x_i-w/s^2$, second derivative $-\sum_ip_i(1-p_i)x_i^2-1/s^2$); iterate until the step is $<10^{-12}$ (or 100 iterations).
- `var` $=-1/(\text{second derivative at } w_{\text{map}})$.
- `log_evidence` $\approx\log p(y\mid w_{\text{map}})+\log p(w_{\text{map}})+\frac12\log(2\pi\,\text{var})$.

Compute $\log\sigma$ stably (e.g. $\log\sigma(z)=-\mathrm{logaddexp}(0,-z)$).

**Example**
```
laplace_logistic_1d([1., 1.], [1, 0], 1.0)  ->  (0.0, 0.6666666666666666, -1.5890269151739727)
```""",
        "starter": "def laplace_logistic_1d(x, y, prior_var):\n    import numpy as np\n    pass\n",
        "solution": """def laplace_logistic_1d(x, y, prior_var):
    import numpy as np
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    w = 0.0
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-w * x))
        g = np.sum((y - p) * x) - w / prior_var
        h = -np.sum(p * (1 - p) * x ** 2) - 1.0 / prior_var
        step = g / h
        w = w - step
        if abs(step) < 1e-12:
            break
    p = 1.0 / (1.0 + np.exp(-w * x))
    h = -np.sum(p * (1 - p) * x ** 2) - 1.0 / prior_var
    var = -1.0 / h
    z = w * x
    loglik = np.sum(-y * np.logaddexp(0, -z) - (1 - y) * np.logaddexp(0, z))
    logprior = -0.5 * np.log(2 * np.pi * prior_var) - 0.5 * w ** 2 / prior_var
    return float(w), float(var), float(loglik + logprior + 0.5 * np.log(2 * np.pi * var))
""",
        "tests": [
            {"call": "laplace_logistic_1d([1., 1.], [1, 0], 1.0)", "expect": "(0.0, 0.6666666666666666, -1.5890269151739727)"},
            {"call": "laplace_logistic_1d([1., 2., -1., 0.5], [1, 1, 0, 0], 2.0)", "expect": "(0.9747258289104264, 0.7178425920766116, -2.489411766980772)"},
            {"call": "laplace_logistic_1d([0.5, -1.0, 2.0, 1.5, -0.3], [1, 0, 1, 0, 1], 4.0)", "expect": "(0.409777672051107, 0.516572639418014, -4.318013019900952)", "hidden": True},
            {"call": "laplace_logistic_1d([3.0, -2.0], [1, 0], 10.0)", "expect": "(1.4440296021661223, 2.409220705198872, -0.8831455108229038)", "hidden": True},
        ],
        "answer": r"""**Newton = IRLS.** The log posterior is strictly concave (logistic log-likelihood plus a Gaussian prior), so Newton from 0 converges quadratically here.

**Laplace.** Taylor-expand the log joint $f(w)$ at the mode: $f(w)\approx f(w^\star)-\frac{(w-w^\star)^2}{2\,\text{var}}$. So the posterior is $\approx\mathcal N(w^\star,\text{var})$ and
$$p(y)=\int e^{f(w)}dw\approx e^{f(w^\star)}\sqrt{2\pi\,\text{var}}.$$
In $d$ dimensions: $\log p(y)\approx f(w^\star)+\frac d2\log2\pi-\frac12\log|{-\nabla^2f}|$. Dropping $O(1)$ terms as $n\to\infty$ gives BIC.

**Accuracy.** Checked against numerical integration: test 1 true $-1.577$ vs Laplace $-1.589$; test 4 (separable data, a skewed one-sided posterior) true $-0.803$ vs $-0.883$. Laplace is worst for skewed or bounded posteriors and for small $n$.

**In deep learning:** Laplace on a trained net uses the GGN or KFAC Hessian approximation, often only on the last layer, plus a linearized predictive. It is cheap, post hoc, and gives usable uncertainty and evidence for hyperparameter tuning (Laplace Redux, Daxberger et al. 2021).

Pitfalls: `log(sigmoid(z))` overflows/underflows for large $|z|$; forgetting the prior term in the Hessian; reporting the curvature of the likelihood only.""",
    },
    # ------------------------------------------------------------------ code: hierarchical models
    {
        "id": "bay-hierarchical-shrinkage",
        "type": "code",
        "track": "bayes",
        "concept": "Posteriors & predictives",
        "title": "Hierarchical normal model: partial pooling and the marginal likelihood of τ",
        "difficulty": "medium",
        "priority": 3,
        "source": "https://www.cs.cmu.edu/~epxing/Class/10708-20/files/homework2.pdf",
        "prompt": r"""Group estimates $y_j\sim\mathcal N(\theta_j,\sigma_j^2)$ with known $\sigma_j$, group effects $\theta_j\sim\mathcal N(\mu,\tau^2)$, flat prior on $\mu$, and $\tau\ge0$ fixed (the eight-schools model).

Implement `hier_normal(y, sigma, tau)` returning `(mu_hat, theta_mean, log_marg)`:
- `mu_hat` $=\dfrac{\sum_jw_jy_j}{\sum_jw_j}$ with $w_j=\dfrac1{\sigma_j^2+\tau^2}$ (the posterior mean of $\mu$ given $\tau$);
- `theta_mean[j]` $=\mathbb E[\theta_j\mid y,\tau]=\dfrac{\tau^2y_j+\sigma_j^2\,\hat\mu}{\sigma_j^2+\tau^2}$ (array; also valid at $\tau=0$);
- `log_marg` $=\log p(y\mid\tau)$ with $\mu$ integrated out under the flat prior:
$$-\tfrac{J-1}2\log2\pi+\tfrac12\log V_\mu-\tfrac12\sum_j\log(\sigma_j^2+\tau^2)-\tfrac12\sum_jw_j(y_j-\hat\mu)^2,\qquad V_\mu=\Big(\sum_jw_j\Big)^{-1}.$$

**Example**
```
hier_normal([1.0, 3.0], [1.0, 1.0], 1.0)  ->  (2.0, array([1.5, 2.5]), -2.1120857137882654)
```""",
        "starter": "def hier_normal(y, sigma, tau):\n    import numpy as np\n    pass\n",
        "solution": """def hier_normal(y, sigma, tau):
    import numpy as np
    y = np.asarray(y, float)
    v = np.asarray(sigma, float) ** 2 + tau ** 2
    w = 1.0 / v
    mu = float(np.sum(w * y) / np.sum(w))
    theta = (tau ** 2 * y + (v - tau ** 2) * mu) / v      # shrink each y_j toward mu by sigma_j^2 / v_j
    J = len(y)
    log_marg = (-0.5 * (J - 1) * np.log(2 * np.pi) - 0.5 * np.log(np.sum(w))
                - 0.5 * np.sum(np.log(v)) - 0.5 * np.sum(w * (y - mu) ** 2))
    return mu, theta, float(log_marg)
""",
        "setup": """_Y8 = [28., 8., -3., 7., -1., 1., 18., 12.]
_S8 = [15., 10., 16., 11., 9., 11., 10., 18.]
""",
        "tests": [
            {"call": "hier_normal([1.0, 3.0], [1.0, 1.0], 1.0)", "expect": "(2.0, np.array([1.5, 2.5]), -2.1120857137882654)", "tol": 1e-8},
            {"call": "hier_normal(_Y8, _S8, 10.0)", "expect": "(8.126472185571574, np.array([14.241403820780322, 8.063236092785786, 5.001058650298657, 7.616756264498463, 3.0842223592889346, 4.901824137801629, 13.063236092785786, 9.040040066332994]), -28.264982712812532)", "tol": 1e-7},
            {"call": "hier_normal(_Y8, _S8, 0.0)", "check": "abs(out[0] - 7.685616724956035) < 1e-7 and np.allclose(out[1], 7.685616724956035, atol=1e-7) and abs(out[2] - (-27.35119072880912)) < 1e-7", "hidden": True},
            {"call": "hier_normal(_Y8, _S8, 5.0)", "expect": "(7.850983233901381, np.array([9.865884910511244, 7.880786587121105, 6.885593266472434, 7.705266926726489, 5.763487188169924, 6.677869666452517, 9.880786587121108, 8.148190738636242]), -27.572317138798226)", "tol": 1e-7, "hidden": True},
            {"call": "[hier_normal(_Y8, _S8, t)[2] for t in (0.0, 1.0, 2.0)]", "expect": "[-27.35119072880912, -27.35931778376079, -27.384211837039267]", "tol": 1e-7, "hidden": True},
        ],
        "answer": r"""**Shrinkage.** $\mathbb E[\theta_j\mid y,\tau]=(1-B_j)\,y_j+B_j\,\hat\mu$ with $B_j=\sigma_j^2/(\sigma_j^2+\tau^2)$. Noisy groups (large $\sigma_j$) are pulled harder toward the pooled mean. $\tau=0$ is **complete pooling** (every $\theta_j=\hat\mu$, the precision-weighted mean 7.69 for eight schools); $\tau\to\infty$ is **no pooling** ($\theta_j=y_j$). In between is **partial pooling**: at $\tau=10$ school A's 28 becomes 14.2. Expected values in the tests come from direct numerical integration over $\mu$.

**Marginal likelihood of $\tau$.** Integrating out $\theta$ gives $y_j\sim\mathcal N(\mu,\sigma_j^2+\tau^2)$, and integrating out $\mu$ gives the formula; the $\frac12\log V_\mu$ term is the Occam factor from the flat prior on $\mu$. Empirical Bayes picks $\hat\tau=\arg\max\log p(y\mid\tau)$. For eight schools it is maximized at $\tau=0$ (last test), so type-II ML says "complete pooling", even though $\tau=10$ is only about 0.9 nats worse. Plugging in a point estimate of $\tau$ throws away exactly this uncertainty. Full Bayes puts a prior on $\tau$ (e.g. half-Cauchy) and averages: the BDA recommendation.

**Connections.**
- With equal $\sigma_j$ and $J\ge3$, the empirical-Bayes version is the James–Stein estimator, which dominates the per-group MLE in total squared error.
- For MCMC, the centered form ($\theta_j$ given $\mu,\tau$) creates Neal's funnel as $\tau\to0$. Sample the non-centered form $\theta_j=\mu+\tau\eta_j$, $\eta_j\sim\mathcal N(0,1)$.
- The same structure appears in multi-task and meta-learning priors and in random-effects models.

Pitfalls: weighting by $1/\sigma_j^2$ instead of $1/(\sigma_j^2+\tau^2)$ for $\hat\mu$; shrinking toward 0 instead of $\hat\mu$; dropping the $\frac12\log V_\mu$ term (it changes $\hat\tau$).""",
        "links": [
            {"label": "CMU 10-708 S20 HW2 (hierarchical model)", "url": "https://www.cs.cmu.edu/~epxing/Class/10708-20/files/homework2.pdf"},
            {"label": "Murphy, Probabilistic ML: An Introduction", "url": "https://probml.github.io/pml-book/book1.html"},
        ],
    },
    # ------------------------------------------------------------------ code: graphical models
    {
        "id": "bay-hmm-forward-backward",
        "type": "code",
        "track": "bayes",
        "concept": "Graphical models & exact inference",
        "title": "HMM forward-backward with scaling",
        "difficulty": "medium",
        "priority": 3,
        "source": "https://probml.github.io/pml-book/book2.html",
        "prompt": r"""A hidden Markov model has $K$ states and $M$ symbols: initial distribution `pi` $(K,)$, transitions `A` $(K,K)$ with `A[i, j]` $=p(z_{t+1}=j\mid z_t=i)$, emissions `B` $(K,M)$ with `B[k, o]` $=p(x_t=o\mid z_t=k)$.

Implement `hmm_forward_backward(pi, A, B, obs)` for an observation list `obs` of $T\ge1$ ints. Return `(loglik, post)`:
- `loglik`: $\log p(x_{1:T})$ (natural log, float);
- `post`: float array $(T,K)$ with `post[t, k]` $=p(z_t=k\mid x_{1:T})$ (smoothed, not filtered).

$T$ can be several thousand, so raw forward probabilities underflow to 0: normalize each step (scaling) or work in log space.

**Example**
```
pi = [0.6, 0.4]; A = [[0.7, 0.3], [0.4, 0.6]]
B = [[0.5, 0.4, 0.1], [0.1, 0.3, 0.6]]
hmm_forward_backward(pi, A, B, [0, 1, 2])
-> (-3.3165, array([[0.8765, 0.1235], [0.6229, 0.3771], [0.2121, 0.7879]]))
```""",
        "starter": "def hmm_forward_backward(pi, A, B, obs):\n    import numpy as np\n    pass\n",
        "solution": """def hmm_forward_backward(pi, A, B, obs):
    import numpy as np
    pi = np.asarray(pi, float)
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    T, K = len(obs), len(pi)
    alpha = np.zeros((T, K))
    c = np.zeros(T)
    a = pi * B[:, obs[0]]
    c[0] = a.sum()
    alpha[0] = a / c[0]
    for t in range(1, T):
        a = (alpha[t - 1] @ A) * B[:, obs[t]]   # predict with A, then weight by the emission
        c[t] = a.sum()
        alpha[t] = a / c[t]
    beta = np.ones((T, K))
    for t in range(T - 2, -1, -1):
        beta[t] = A @ (B[:, obs[t + 1]] * beta[t + 1]) / c[t + 1]
    post = alpha * beta
    post /= post.sum(axis=1, keepdims=True)
    return float(np.log(c).sum()), post
""",
        "tests": [
            {"call": "hmm_forward_backward([0.6, 0.4], [[0.7, 0.3], [0.4, 0.6]], [[0.5, 0.4, 0.1], [0.1, 0.3, 0.6]], [0, 1, 2])", "expect": "(-3.316488653735201, np.array([[0.8765159867695701, 0.12348401323043005], [0.6229327453142228, 0.3770672546857774], [0.2121278941565601, 0.78787210584344]]))", "tol": 1e-9},
            {"call": "hmm_forward_backward([0.6, 0.4], [[0.7, 0.3], [0.4, 0.6]], [[0.5, 0.4, 0.1], [0.1, 0.3, 0.6]], [2])", "expect": "(-1.2039728043259361, np.array([[0.2, 0.8]]))", "tol": 1e-9},
            {"call": "hmm_forward_backward([0.5, 0.3, 0.2], [[0.8, 0.15, 0.05], [0.1, 0.6, 0.3], [0.25, 0.25, 0.5]], [[0.9, 0.1], [0.3, 0.7], [0.5, 0.5]], [0, 1, 1, 0, 1, 1, 1])", "expect": "(-5.39897037861094, np.array([[0.4419980264732566, 0.31424629730387127, 0.24375567622286834], [0.08731432739232753, 0.6641893180353247, 0.2484963545723445], [0.051540030478999646, 0.6261207836563089, 0.3223391858646875], [0.1550908462205749, 0.45593095404128353, 0.38897819973813746], [0.03445131312357655, 0.6655330189981625, 0.3000156678782573], [0.018153166440284835, 0.6801138397090577, 0.30173299385065466], [0.03540453676470442, 0.6189134206946758, 0.34568204254061596]]))", "tol": 1e-9, "hidden": True},
            {"call": "hmm_forward_backward([0.2, 0.5, 0.3], [[0.2, 0.5, 0.3]] * 3, [[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.3, 0.3, 0.4]], [t % 3 for t in range(4000)])", "check": "abs(out[0] - (-4473.234831787156)) < 1e-6 and out[1].shape == (4000, 3) and np.allclose(out[1][3997], [0.0930232558139535, 0.6976744186046512, 0.20930232558139533]) and np.allclose(out[1][3998], [0.06896551724137932, 0.5172413793103449, 0.41379310344827586]) and np.allclose(out[1][0], [0.5, 0.1785714285714286, 0.32142857142857145])", "hidden": True},
        ],
        "answer": r"""**Forward** (filtering): $\hat\alpha_t\propto(\hat\alpha_{t-1}A)\odot B_{:,x_t}$, with normalizer $c_t=p(x_t\mid x_{<t})$, so $\log p(x_{1:T})=\sum_t\log c_t$. **Backward**: $\hat\beta_t=A(B_{:,x_{t+1}}\odot\hat\beta_{t+1})/c_{t+1}$. **Smoothing**: $p(z_t\mid x_{1:T})\propto\hat\alpha_t\odot\hat\beta_t$. Cost $O(TK^2)$ time and $O(TK)$ memory, versus $K^T$ for summing over paths. The tests check against brute-force enumeration of all paths.

**Why it works:** the chain structure lets the sum over $z_{1:T}$ factor into messages (sum-product on a chain). Swapping $\sum$ and $\prod$ is the whole trick. Max-product with the same recursion is **Viterbi** (MAP path), and expected transition counts $\xi_t(i,j)\propto\hat\alpha_t(i)A_{ij}B_{j,x_{t+1}}\hat\beta_{t+1}(j)$ give the E-step of **Baum–Welch** (EM).

**Scaling vs log space:** both avoid underflow ($p(x_{1:4000})\approx e^{-4473}$ is 0 in float64). Scaling is cheaper (no log-sum-exp per entry) and the normalizers give the likelihood for free.

Pitfalls:
- `A @ alpha` instead of `alpha @ A`: uses $p(z_t\mid z_{t+1})$, which is wrong for asymmetric $A$.
- Returning the forward (filtered) $\hat\alpha_t$ as the posterior. Filtering is right only at $t=T$.
- Forgetting to divide $\beta$ by the same $c_{t+1}$, which mismatches the scales.

The last test uses identical rows in $A$ (the states are i.i.d.), where the answer is known in closed form. Linear-Gaussian chains replace these sums with Gaussian integrals: the Kalman filter and RTS smoother.""",
        "links": [{"label": "Murphy, Probabilistic ML: Advanced Topics", "url": "https://probml.github.io/pml-book/book2.html"}],
    },
    # ------------------------------------------------------------------ code: uncertainty
    {
        "id": "bay-bald-entropy",
        "type": "code",
        "track": "bayes",
        "concept": "Uncertainty in deep learning",
        "title": "Entropy decomposition and the BALD score",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""For classification with $M$ posterior samples or ensemble members, `probs` has shape `(M, n, K)`: `probs[m, i]` is member $m$'s class distribution for input $i$.

Implement `bald_decomposition(probs)` returning `(total, aleatoric, epistemic)`, each an `(n,)` array, in **nats**:
$$\text{total}=\mathbb H\Big[\frac1M\sum_mp_m\Big],\quad\text{aleatoric}=\frac1M\sum_m\mathbb H[p_m],\quad\text{epistemic}=\text{total}-\text{aleatoric}.$$
Use $0\log0=0$.

**Example** (two confident members that disagree)
```
bald_decomposition([[[1.0, 0.0]], [[0.0, 1.0]]])
-> (array([0.6931]), array([0.]), array([0.6931]))
```""",
        "starter": "def bald_decomposition(probs):\n    import numpy as np\n    pass\n",
        "solution": """def bald_decomposition(probs):
    import numpy as np
    P = np.asarray(probs, float)
    def ent(q):
        safe = np.where(q > 0, q, 1.0)
        return -np.sum(np.where(q > 0, q * np.log(safe), 0.0), axis=-1)
    total = ent(P.mean(axis=0))
    aleatoric = ent(P).mean(axis=0)
    return total, aleatoric, total - aleatoric
""",
        "tests": [
            {"call": "bald_decomposition([[[1.0, 0.0]], [[0.0, 1.0]]])", "expect": "(np.array([0.6931471805599453]), np.array([0.0]), np.array([0.6931471805599453]))"},
            {"call": "bald_decomposition([[[0.5, 0.5]], [[0.5, 0.5]]])", "expect": "(np.array([0.6931471805599453]), np.array([0.6931471805599453]), np.array([0.0]))"},
            {"call": "bald_decomposition([[[0.7, 0.2, 0.1], [0.9, 0.05, 0.05]], [[0.6, 0.3, 0.1], [0.1, 0.8, 0.1]], [[0.8, 0.1, 0.1], [0.3, 0.3, 0.4]]])", "expect": "(np.array([0.8018185525433374, 1.0409491462935831]), np.array([0.779598712350098, 0.7074431754809479]), np.array([0.02221984019323942, 0.3335059708126352]))", "hidden": True},
            {"call": "bald_decomposition([[[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]], [[0.0, 1.0, 0.0], [0.5, 0.5, 0.0]]])", "expect": "(np.array([0.6931471805599453, 0.6931471805599453]), np.array([0.0, 0.6931471805599453]), np.array([0.6931471805599453, 0.0]))", "hidden": True},
        ],
        "answer": r"""The **epistemic** term is the mutual information $I(y;\theta\mid x,D)=\mathbb H[\mathbb E_\theta p]-\mathbb E_\theta\mathbb H[p]$: how much observing the label would tell you about which model is right. It is $\ge0$ by concavity of entropy (Jensen). $O(MnK)$.

The two visible tests are the canonical contrast. Members that confidently **disagree** give total = epistemic = $\ln2$, zero aleatoric: more data would resolve it. Members that **agree** on 50/50 give total = aleatoric = $\ln2$, zero epistemic: inherent label noise, and more data will not help.

**BALD** (Bayesian Active Learning by Disagreement; Houlsby et al., 2011; Gal et al., 2017 with MC dropout) queries the points with the largest MI. Max-entropy acquisition would also chase noisy points that are not informative.

Pitfalls: `0*log(0)` gives `nan` (mask it); taking the entropy of each member *after* averaging; mixing nats and bits. With few members the MI estimate is biased low, and if the approximate posterior lacks diversity (all members collapse to similar functions), epistemic uncertainty is underestimated, especially far from the data.""",
    },
    # ------------------------------------------------------------------ code: calibration & conformal
    {
        "id": "bay-temperature-scaling",
        "type": "code",
        "track": "bayes",
        "concept": "Calibration & conformal",
        "title": "Fit temperature scaling by grid search",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `fit_temperature(logits, labels, grid)` for post-hoc temperature scaling of a classifier on a held-out calibration set.

- `logits`: `(n, K)` array, `labels`: `(n,)` ints, `grid`: list of positive temperatures.
- $\mathrm{NLL}(T)=\frac1n\sum_i\big[\log\sum_ke^{z_{ik}/T}-z_{iy_i}/T\big]$, computed stably (logits can be ~1000).
- Return `(T_best, nll_at_1, nll_best)`: the grid value with the lowest NLL (first one on ties), the NLL at $T=1$, and the NLL at `T_best`.

**Example** (confident logits, but only half correct: shrink confidence by taking the largest $T$)
```
fit_temperature([[10., 0.], [0., 10.], [10., 0.], [0., 10.]], [0, 1, 1, 0], [0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
-> (8.0, 5.000045398899218, 0.876929081345373)
```""",
        "starter": "def fit_temperature(logits, labels, grid):\n    import numpy as np\n    pass\n",
        "solution": """def fit_temperature(logits, labels, grid):
    import numpy as np
    Z = np.asarray(logits, float)
    y = np.asarray(labels, int)
    def nll(T):
        z = Z / T
        z = z - z.max(axis=1, keepdims=True)
        lse = np.log(np.exp(z).sum(axis=1))
        return float(np.mean(lse - z[np.arange(len(y)), y]))
    vals = [nll(T) for T in grid]
    i = int(np.argmin(vals))
    return float(grid[i]), nll(1.0), vals[i]
""",
        "setup": """def _ts_data():
    rng = np.random.default_rng(1)
    Z = rng.standard_normal((300, 4)) * 4
    y = np.argmax(Z + rng.standard_normal((300, 4)) * 4, axis=1)
    return Z, y
""",
        "tests": [
            {"call": "fit_temperature([[10., 0.], [0., 10.], [10., 0.], [0., 10.]], [0, 1, 1, 0], [0.25, 0.5, 1.0, 2.0, 4.0, 8.0])", "expect": "(8.0, 5.000045398899218, 0.876929081345373)"},
            {"call": "fit_temperature([[0.2, 0.], [0., 0.2], [0.3, 0.1]], [0, 1, 0], [0.25, 0.5, 1.0, 2.0, 4.0, 8.0])", "expect": "(0.25, 0.5981388693815918, 0.37110066594777774)"},
            {"call": "fit_temperature(*_ts_data(), [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0])", "expect": "(3.0, 1.5123837179372095, 1.0117322143842775)", "hidden": True},
            {"call": "fit_temperature([[1000., 0.], [0., 1000.]], [0, 0], [1.0, 10.0, 100.0, 1000.0])", "expect": "(1000.0, 500.0, 0.8132616875182228)", "hidden": True},
        ],
        "answer": r"""Stable log-softmax (subtract the row max), evaluate the mean NLL for each $T$, take the argmin. $O(|\text{grid}|\cdot nK)$. In practice you minimize over $\log T$ with LBFGS; the NLL is smooth and unimodal enough in $T$ that a 1-D search is fine.

**Why it works:** dividing logits by $T>1$ softens every prediction without changing the argmax, so accuracy is unchanged and only confidence moves. Overconfident nets (NLL-overfit, large logits) get $T>1$. Underconfident models (e.g. heavy label smoothing, or test 2) get $T<1$. Guo et al. (2017) found this single parameter fixes most miscalibration of modern nets, matching or beating richer methods (vector/matrix scaling, isotonic).

Fit $T$ on held-out data, never on the training set: the training NLL is already near its minimum at $T\approx1$ or below.

Limits: one global $T$ cannot fix confidence-dependent or class-dependent miscalibration, and calibration does not transfer under distribution shift. Pitfall: `np.exp(1000)` overflows without the max shift (last test).""",
    },
    {
        "id": "bay-split-conformal",
        "type": "code",
        "track": "bayes",
        "concept": "Calibration & conformal",
        "title": "Split conformal prediction intervals",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `split_conformal(y_cal, yhat_cal, yhat_test, alpha)` for regression with absolute-residual scores.

1. Scores $s_i=|y_i-\hat y_i|$ on the $n$ calibration points (the model was trained on separate data).
2. $k=\lceil(n+1)(1-\alpha)\rceil$ (guard float error, e.g. `math.ceil((n + 1) * (1 - alpha) - 1e-9)`). If $k>n$, $\hat q=\infty$; else $\hat q$ is the $k$-th smallest score.
3. Interval for each test prediction: $[\hat y-\hat q,\ \hat y+\hat q]$.

Return `(qhat, lower, upper)` with `qhat` a float and `lower`/`upper` float arrays shaped like `yhat_test`.

**Example** ($n=9$, $\alpha=0.1$: $k=9$, the largest score)
```
split_conformal(np.arange(9.), np.arange(9.) + np.array([0.5, -1.0, 0.2, 2.0, -0.1, 0.0, 1.5, -0.7, 0.3]), [10.0], 0.1)
-> (2.0, array([8.]), array([12.]))
```""",
        "starter": "def split_conformal(y_cal, yhat_cal, yhat_test, alpha):\n    import numpy as np\n    import math\n    pass\n",
        "solution": """def split_conformal(y_cal, yhat_cal, yhat_test, alpha):
    import numpy as np
    import math
    s = np.sort(np.abs(np.asarray(y_cal, float) - np.asarray(yhat_cal, float)))
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha) - 1e-9)
    q = float('inf') if k > n else float(s[k - 1])
    yt = np.asarray(yhat_test, float)
    return q, yt - q, yt + q
""",
        "setup": """def _conformal_cov():
    rng = np.random.default_rng(7)
    xc = rng.uniform(-2, 2, 1000)
    yc = xc + rng.standard_normal(1000) * 0.5
    xt = rng.uniform(-2, 2, 5000)
    yt = xt + rng.standard_normal(5000) * 0.5
    q, lo, hi = split_conformal(yc, xc, xt, 0.1)
    return q, float(np.mean((yt >= lo) & (yt <= hi)))
""",
        "tests": [
            {"call": "split_conformal(np.arange(9.), np.arange(9.) + np.array([0.5, -1.0, 0.2, 2.0, -0.1, 0.0, 1.5, -0.7, 0.3]), [10.0], 0.1)", "expect": "(2.0, np.array([8.]), np.array([12.]))"},
            {"call": "split_conformal([0., 0., 0., 0.], [1., 2., 3., 4.], [5.0, 6.0], 0.5)", "expect": "(3.0, np.array([2., 3.]), np.array([8., 9.]))"},
            {"call": "split_conformal([1, 2, 3, 4], [1.1, 2.5, 2.0, 4.0], [0.0], 0.1)", "check": "out[0] == float('inf') and out[1][0] == -float('inf') and out[2][0] == float('inf')", "hidden": True},
            {"call": "split_conformal(np.arange(19.), np.arange(19.) + np.linspace(-1, 1, 19), [0.0], 0.05)", "expect": "(1.0, np.array([-1.]), np.array([1.]))", "hidden": True},
            {"call": "_conformal_cov()", "check": "abs(out[0] - 0.8489721092059677) < 1e-9 and 0.88 <= out[1] <= 0.93", "hidden": True},
        ],
        "answer": r"""Sort the scores and take the $\lceil(n+1)(1-\alpha)\rceil$-th smallest. $O(n\log n)$, or $O(n)$ with a selection algorithm.

**Why $n+1$:** the test score is exchangeable with the $n$ calibration scores, so its rank among all $n+1$ is uniform. Using the plain $(1-\alpha)$ empirical quantile of $n$ points under-covers by up to $1/(n+1)$. With too few points for the requested level ($n=4$, $\alpha=0.1$ needs $k=5$), the only valid answer is an infinite interval.

**Guarantee:** $1-\alpha\le P(y\in C)\le1-\alpha+\frac1{n+1}$ (upper bound when there are no ties), for any model and any distribution, finite sample. The last test: 1000 calibration points, nominal 90%, empirical coverage ≈ 0.91; the width $\hat q\approx0.85$ matches the oracle $1.645\cdot0.5=0.82$ because the model is correct.

Limits: absolute-residual scores give constant-width intervals (no adaptivity to heteroscedastic noise; use CQR or normalized scores $|y-\hat y|/\hat\sigma(x)$). Coverage is marginal, not conditional on $x$. Exchangeability breaks under distribution shift. Pitfall: float error in $k$, e.g. `10 * (1 - 0.7)` is `3.0000000000000004` and its ceiling is 4, hence the epsilon guard.""",
    },
    {
        "id": "bay-conformal-sets",
        "type": "code",
        "track": "bayes",
        "concept": "Calibration & conformal",
        "title": "Conformal prediction sets for classification (LAC and APS)",
        "difficulty": "medium",
        "priority": 3,
        "source": "https://arxiv.org/abs/2107.07511",
        "prompt": r"""Implement `conformal_sets(P_cal, y_cal, P_test, alpha, method)` for split conformal classification. `P_cal` $(n,K)$ and `P_test` $(m,K)$ are predicted class probabilities, `y_cal` $(n,)$ are true labels, and `method` is `"lac"` or `"aps"`.

Score $s(p,y)$ of label $y$ for a probability vector $p$:
- `"lac"`: $s=1-p_y$;
- `"aps"`: $s=\sum_{k:\,p_k\ge p_y}p_k$ (the mass of all labels at least as likely as $y$, ties included).

Let $k=\lceil(n+1)(1-\alpha)\rceil$ (use `math.ceil((n + 1) * (1 - alpha) - 1e-9)`), and $\hat q$ = the $k$-th smallest calibration score, or $\infty$ if $k>n$. Return `(qhat, sets)` with `sets[i]` = sorted list of labels $y$ with $s(P_{\text{test},i},y)\le\hat q$.

**Example**
```
P_cal = [[0.6,0.3,0.1],[0.2,0.7,0.1],[0.3,0.3,0.4],[0.5,0.25,0.25]]; y_cal = [0,1,2,1]
conformal_sets(P_cal, y_cal, [[0.5,0.3,0.2],[0.1,0.1,0.8]], 0.2, "lac")   -> (0.75, [[0, 1], [2]])
conformal_sets(P_cal, y_cal, [[0.5,0.3,0.2],[0.15,0.2,0.65]], 0.4, "aps") -> (0.7, [[0], [2]])
```""",
        "starter": "def conformal_sets(P_cal, y_cal, P_test, alpha, method):\n    import numpy as np\n    import math\n    pass\n",
        "solution": """def conformal_sets(P_cal, y_cal, P_test, alpha, method):
    import numpy as np
    import math
    Pc = np.asarray(P_cal, float)
    Pt = np.asarray(P_test, float)
    yc = np.asarray(y_cal, int)
    def score_all(P):
        # (rows, K) matrix of scores for every candidate label
        if method == "lac":
            return 1.0 - P
        ge = P[:, None, :] >= P[:, :, None]          # ge[r, y, k] = p_k >= p_y
        return (ge * P[:, None, :]).sum(axis=2)
    cal = score_all(Pc)[np.arange(len(yc)), yc]
    n = len(cal)
    k = math.ceil((n + 1) * (1 - alpha) - 1e-9)
    q = float('inf') if k > n else float(np.sort(cal)[k - 1])
    S = score_all(Pt)
    sets = [[int(j) for j in np.nonzero(row <= q)[0]] for row in S]
    return q, sets
""",
        "setup": """def _synth():
    rng = np.random.default_rng(3)
    P = rng.dirichlet(np.full(5, 0.5), size=2500)
    y = np.array([rng.choice(5, p=p) for p in P])
    return P[:500], y[:500], P[500:], y[500:]

def _summary(method):
    Pc, yc, Pt, yt = _synth()
    q, sets = conformal_sets(Pc, yc, Pt, 0.1, method)
    cov = float(np.mean([yt[i] in sets[i] for i in range(len(yt))]))
    size = float(np.mean([len(s) for s in sets]))
    return q, cov, size, sum(len(s) == 0 for s in sets), sets[:4]
""",
        "tests": [
            {"call": "conformal_sets([[0.6,0.3,0.1],[0.2,0.7,0.1],[0.3,0.3,0.4],[0.5,0.25,0.25]], [0,1,2,1], [[0.5,0.3,0.2],[0.1,0.1,0.8]], 0.2, 'lac')", "expect": "(0.75, [[0, 1], [2]])"},
            {"call": "conformal_sets([[0.6,0.3,0.1],[0.2,0.7,0.1],[0.3,0.3,0.4],[0.5,0.25,0.25]], [0,1,2,1], [[0.5,0.3,0.2],[0.15,0.2,0.65]], 0.4, 'aps')", "expect": "(0.7, [[0], [2]])"},
            {"call": "_summary('lac')", "expect": "(0.8777048107388428, 0.8845, 2.435, 0, [[0, 1, 3], [1, 2, 3], [1, 2], [0, 2, 3]])", "tol": 1e-9, "hidden": True},
            {"call": "_summary('aps')", "expect": "(0.9733493116597083, 0.9, 2.86, 4, [[0, 1, 3], [1, 2, 3], [1, 2, 3], [0, 2, 3]])", "tol": 1e-9, "hidden": True},
            {"call": "conformal_sets([[0.6,0.3,0.1],[0.2,0.7,0.1],[0.3,0.3,0.4],[0.5,0.25,0.25]], [0,1,2,1], [[0.9,0.05,0.05]], 0.1, 'lac')", "expect": "(float('inf'), [[0, 1, 2]])", "hidden": True},
        ],
        "answer": r"""Score every calibration point at its true label, take the conformal quantile, then keep every candidate label whose score is under it. $O((n+m)K^2)$ as written (the APS tie mask), or $O((n+m)K\log K)$ with sorting.

**Guarantee.** Same as for regression: the test score is exchangeable with the calibration scores, so $P(y\in C(x))\ge1-\alpha$ marginally, for any model, even a bad one. A bad model gives large sets, not lost coverage. In the hidden synthetic test (500 calibration points, $\alpha=0.1$) LAC covers 88.5% and APS 90.0% on 2000 test points. These are within the $\mathrm{Beta}(k,n+1-k)$ spread of a single calibration draw.

**LAC vs APS.**
- **LAC** ("least ambiguous", Sadinle et al. 2019) thresholds each probability at $1-\hat q$. It has the smallest average set size (2.44 vs 2.86 here) but tends to under-cover hard inputs and over-cover easy ones.
- **APS** (Romano et al. 2020) accumulates mass in order of likelihood, so sets grow when the model is uncertain. That improves conditional coverage at the cost of larger sets.
- This deterministic APS can return an **empty set** when the top label alone has mass above $\hat q$ (4 cases above). The randomized APS of Romano et al. fixes this and makes coverage exact; RAPS adds a penalty on set size.

**Uses.** Answer sets for LLM multiple-choice QA, abstention (set size $>1$ means defer), triage. The probabilities need not be calibrated, but better-calibrated and sharper models give smaller sets.

Pitfalls: scoring the predicted class instead of the true label on the calibration set; $\lceil n(1-\alpha)\rceil$ instead of $(n+1)$; strict $>$ in the APS mass (that drops the label's own probability).""",
        "links": [{"label": "Angelopoulos & Bates, Gentle Intro to Conformal Prediction (arXiv 2107.07511)", "url": "https://arxiv.org/abs/2107.07511"}],
    },
    # ------------------------------------------------------------------ recall / math: foundations
    {
        "id": "bay-posterior-vs-predictive",
        "type": "recall",
        "track": "bayes",
        "concept": "Posteriors & predictives",
        "title": "Posterior vs posterior predictive vs plug-in",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Write Bayes' rule for parameters and the posterior predictive distribution. Why is predicting with the posterior predictive different from plugging in the MLE or MAP estimate? Illustrate with a coin that landed heads 3 times out of 3 under a uniform prior. What is the marginal likelihood used for?""",
        "answer": r"""$$p(\theta\mid D)=\frac{p(D\mid\theta)\,p(\theta)}{p(D)},\qquad p(D)=\int p(D\mid\theta)p(\theta)\,d\theta,$$
$$p(y_*\mid x_*,D)=\int p(y_*\mid x_*,\theta)\,p(\theta\mid D)\,d\theta.$$
The predictive **averages predictions over parameter uncertainty** instead of committing to one $\hat\theta$. Plug-in prediction $p(y_*\mid x_*,\hat\theta)$ ignores epistemic uncertainty, so it is overconfident, badly so with little data or far from the data. In Bayesian linear regression the predictive variance is $\sigma^2+x_*^\top Sx_*$; plug-in keeps only $\sigma^2$.

**Coin, 3/3 heads.** MLE $\hat\theta=1$, so P(next head) = 1: a probability-zero claim on tails after three flips. With a uniform Beta(1,1) prior the MAP is also 1 (the mode of Beta(4,1)). The posterior predictive is $\mathbb E[\theta\mid D]=\frac{k+1}{n+2}=\frac45$ (Laplace's rule of succession). Only the full posterior gives a sensible answer.

**Marginal likelihood** $p(D\mid\mathcal M)$: model comparison (Bayes factors), and fitting hyperparameters (type-II ML / empirical Bayes, as in GP kernels). It embodies **Bayesian Occam's razor**: a flexible model spreads its prior predictive mass over many possible datasets, so it assigns less to the one observed. Unlike the predictive, it stays sensitive to the prior even with lots of data (an improper or vague prior can make it arbitrarily small).

Also: MAP is not invariant to reparameterization (a mode of a density moves under a nonlinear change of variables); posterior expectations and predictives are.""",
        "key_points": [
            "posterior p(θ|D) ∝ p(D|θ)p(θ), normalized by the evidence p(D) = ∫ p(D|θ)p(θ)dθ",
            "posterior predictive p(y*|D) = ∫ p(y*|θ)p(θ|D)dθ averages over parameter uncertainty instead of plugging in θ̂",
            "plug-in (MLE/MAP) ignores epistemic uncertainty and is overconfident with little data: 3/3 heads gives P(head) = 1",
            "with a Beta(1,1) prior the predictive is (k+1)/(n+2) = 4/5 (rule of succession)",
            "the marginal likelihood is used for model comparison and empirical-Bayes hyperparameters and embodies Bayesian Occam's razor",
        ],
    },
    {
        "id": "bay-decision-theory",
        "type": "math",
        "track": "bayes",
        "concept": "Posteriors & predictives",
        "title": "Bayes actions: posterior mean, median, mode, and cost thresholds",
        "difficulty": "easy",
        "priority": 2,
        "source": "https://probml.github.io/pml-book/book1.html",
        "prompt": r"""A Bayes action minimizes posterior expected loss, $a^\star=\arg\min_a\mathbb E_{p(\theta\mid D)}L(\theta,a)$.
(a) Derive $a^\star$ for squared loss, absolute loss, and 0-1 loss (and its continuous limit).
(b) The posterior is $\mathrm{Exponential}(\text{rate }2)$. Give all three Bayes actions.
(c) A binary classifier outputs $p=p(y=1\mid x)$. A false negative costs $c_{FN}$, a false positive $c_{FP}$, a correct decision 0. Derive the decision threshold; evaluate it for $c_{FN}=9c_{FP}$. Add a reject option with cost $c_r$: when should the model abstain?
(d) Why does this make calibration matter, and why is MAP a questionable summary?""",
        "answer": r"""**(a)**
- *Squared:* $\frac{d}{da}\mathbb E(\theta-a)^2=2(a-\mathbb E\theta)=0\Rightarrow$ **posterior mean**.
- *Absolute:* $\frac{d}{da}\mathbb E|\theta-a|=P(\theta<a)-P(\theta>a)=0\Rightarrow$ **posterior median**.
- *0-1* ($L=\mathbb 1[\theta\ne a]$, discrete): expected loss $1-p(a\mid D)$, minimized by the **posterior mode** (MAP). For continuous $\theta$, use $L=\mathbb 1[|\theta-a|>\epsilon]$ with $\epsilon\to0$ to get the mode.

**(b)** Exponential(2): mean $=1/2$; median $=\ln2/2\approx0.347$; mode $=0$. Three losses, three answers. The mode at the boundary is a poor summary of a skewed posterior.

**(c)** Predicting 1 costs $(1-p)c_{FP}$; predicting 0 costs $p\,c_{FN}$. Predict 1 iff
$$p>\frac{c_{FP}}{c_{FP}+c_{FN}}.$$
With $c_{FN}=9c_{FP}$ the threshold is **0.1**, not 0.5. With a reject option of cost $c_r$ (and 0-1 costs), predict the most likely class if $\max_kp_k\ge1-c_r$, otherwise abstain. This is Chow's rule, the basis of selective prediction.

**(d)** Thresholds like 0.1 assume $p$ is a real probability: a miscalibrated model (e.g. overconfident) makes the expected-cost argument wrong. Calibration (temperature scaling, conformal) is what makes decision theory usable on model outputs.

MAP is the Bayes action only for 0-1 loss. It ignores posterior mass and is not invariant to reparameterization: the mode of $p(\theta)$ and of $p(\log\theta)$ are not related by the same transform, because the Jacobian moves the mode. Posterior means of functions and predictive distributions do not have this problem.

The general lesson: inference (the posterior) and decisions (the loss) are separate steps, and the same posterior can justify different actions.""",
        "key_points": [
            "squared loss → posterior mean; absolute loss → posterior median; 0-1 loss → posterior mode (MAP)",
            "for an Exponential(rate 2) posterior: mean 0.5, median ln2/2 ≈ 0.347, mode 0",
            "asymmetric costs: predict positive iff p > c_FP/(c_FP + c_FN), which is 0.1 when c_FN = 9 c_FP",
            "reject option (Chow's rule): abstain when max_k p_k < 1 − c_r",
            "thresholds assume calibrated probabilities; MAP is not reparameterization-invariant, unlike posterior expectations",
        ],
        "links": [{"label": "Murphy, Probabilistic ML: An Introduction (ch. 5)", "url": "https://probml.github.io/pml-book/book1.html"}],
    },
    {
        "id": "bay-bayes-factor-coin",
        "type": "puzzle",
        "track": "bayes",
        "concept": "Laplace & model evidence",
        "title": "Bayes factor: fair coin vs unknown bias",
        "difficulty": "easy",
        "priority": 2,
        "source": "https://www.inference.org.uk/mackay/itila/book.html",
        "prompt": r"""A coin is flipped 10 times and a particular sequence with 9 heads and 1 tail is observed. Model $M_0$: the coin is fair. Model $M_1$: the bias $\theta$ has a uniform prior on $[0,1]$. Compute the Bayes factor $p(D\mid M_1)/p(D\mid M_0)$, to two decimal places.""",
        "final_answer": "9.31",
        "accept": ["9.31", "512/55", "9.309"],
        "answer_tol": 0.006,
        "answer": r"""$p(D\mid M_0)=2^{-10}=1/1024$. $p(D\mid M_1)=\int_0^1\theta^9(1-\theta)\,d\theta=B(10,2)=\frac{9!\,1!}{11!}=\frac1{110}$. Bayes factor $=1024/110=512/55\approx9.31$, positive evidence for a biased coin.

**Occam's razor at work.** For 5 heads out of 10, $p(D\mid M_1)=B(6,6)=\frac{5!\,5!}{11!}=\frac1{2772}$, and the factor is $1024/2772\approx0.37$, favouring the fair coin. $M_1$ spreads its prior predictive over every head count ($1/11$ each for $k=0..10$), so it cannot match $M_0$'s concentrated prediction when the data look fair. That is the Bayesian Occam factor, with no explicit complexity penalty.

**Caveats.** Bayes factors depend on the prior width even with lots of data: a vaguer prior on $\theta$ under $M_1$ would always favour $M_0$ more. This is Lindley's paradox, and the reason improper priors cannot be used for model comparison. Laplace/BIC approximate $\log p(D\mid M)$ as $\log p(D\mid\hat\theta)-\frac d2\log n$ for large $n$.""",
        "links": [{"label": "MacKay, Information Theory, Inference, and Learning Algorithms (ch. 3, 28)", "url": "https://www.inference.org.uk/mackay/itila/book.html"}],
    },
    {
        "id": "bay-probit-predictive",
        "type": "math",
        "track": "bayes",
        "concept": "Laplace & model evidence",
        "title": "Probit approximation to the Bayesian logistic predictive",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://probml.github.io/pml-book/book1.html",
        "prompt": r"""After a Laplace (or any Gaussian) approximation of a logistic model, the logit at a test input is $a=w^\top x\sim\mathcal N(\mu,s^2)$, and the predictive $p(y=1\mid x)=\int\sigma(a)\,\mathcal N(a\mid\mu,s^2)\,da$ has no closed form.
(a) Approximate $\sigma(a)\approx\Phi(\lambda a)$, choosing $\lambda$ by matching slopes at 0.
(b) Show $\int\Phi(\lambda a)\,\mathcal N(a\mid\mu,s^2)\,da=\Phi\big(\mu/\sqrt{\lambda^{-2}+s^2}\big)$, and conclude $p\approx\sigma(\kappa\mu)$ with $\kappa=(1+\pi s^2/8)^{-1/2}$.
(c) Evaluate for $\mu=2$, $s^2=4$ and compare with the plug-in $\sigma(\mu)$ (exact value: 0.7752).
(d) What does this do to accuracy and to confidence, and how does it relate to temperature scaling?""",
        "answer": r"""**(a)** $\sigma'(0)=\frac14$ and $\frac{d}{da}\Phi(\lambda a)|_0=\lambda\varphi(0)=\lambda/\sqrt{2\pi}$. Setting these equal gives $\lambda=\sqrt{2\pi}/4$, i.e. $\lambda^2=\pi/8$.

**(b)** Write $\Phi(\lambda a)=P(Z\le\lambda a)$ with $Z\sim\mathcal N(0,1)$ independent of $a$. Then
$$\int\Phi(\lambda a)\,\mathcal N(a\mid\mu,s^2)\,da=P(Z/\lambda-a\le0),\qquad Z/\lambda-a\sim\mathcal N(-\mu,\lambda^{-2}+s^2),$$
so it equals $\Phi\big(\mu/\sqrt{\lambda^{-2}+s^2}\big)=\Phi\big(\lambda\mu/\sqrt{1+\lambda^2s^2}\big)\approx\sigma\big(\mu/\sqrt{1+\pi s^2/8}\big)=\sigma(\kappa\mu)$, mapping back with the same $\lambda$.

**(c)** $\kappa=(1+\pi/2)^{-1/2}=0.624$, $\sigma(1.247)=0.777$, vs plug-in $\sigma(2)=0.881$. The exact integral is 0.775: the approximation is good to 0.002, while the plug-in overstates confidence by 0.1.

**(d)** $\kappa>0$ never changes the sign of $\mu$, so the 0.5 decision boundary and accuracy are unchanged. The predictive is **moderated** toward 0.5, more where $s^2(x)$ is large, i.e. far from the data, where $x^\top\Sigma x$ grows. It acts as an **input-dependent temperature** $1/\kappa(x)$. Temperature scaling uses one global $T$, so it cannot be less confident only off-distribution. This is why last-layer Laplace with a linearized predictive improves calibration and OOD behaviour (Laplace Redux, 2021). Multiclass heuristic: $\mathrm{softmax}\big(\mu_k/\sqrt{1+\frac\pi8\Sigma_{kk}}\big)$.""",
        "key_points": [
            "match slopes at 0: σ'(0) = 1/4 = λ/√(2π), so λ² = π/8",
            "∫Φ(λa)N(a|μ,s²)da = P(Z/λ − a ≤ 0) = Φ(μ/sqrt(λ⁻² + s²)) because Z/λ − a is Gaussian",
            "mapping back gives p ≈ σ(κμ), κ = (1 + πs²/8)^{−1/2}",
            "μ = 2, s² = 4: κ ≈ 0.624, p ≈ 0.777 vs exact 0.775 and plug-in 0.881",
            "the sign of μ is unchanged (same decisions and accuracy) but confidence shrinks more where s² is large: an input-dependent temperature, unlike global temperature scaling",
        ],
        "links": [{"label": "Murphy, Probabilistic ML: An Introduction", "url": "https://probml.github.io/pml-book/book1.html"}],
    },
    # ------------------------------------------------------------------ VI
    {
        "id": "bay-vi-mean-field-underdispersion",
        "type": "math",
        "track": "bayes",
        "concept": "Variational inference",
        "title": "Reverse KL, ELBO, and mean-field under-dispersion",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Variational inference picks $q$ to minimize $\mathrm{KL}(q\Vert p(z\mid x))$.
(a) Show this is equivalent to maximizing the ELBO, and say why the forward KL $\mathrm{KL}(p\Vert q)$ is not used the same way.
(b) Target $p=\mathcal N\!\big(0,\Sigma\big)$ with $\Sigma=\begin{bmatrix}1&\rho\\\rho&1\end{bmatrix}$. Find the optimal mean-field Gaussian $q(z_1)q(z_2)$ under reverse KL and compare its variances with the true marginals (evaluate at $\rho=0.9$).
(c) What does the forward-KL factorized solution look like?""",
        "answer": r"""**(a)** For any $q$: $\log p(x)=\underbrace{\mathbb E_q[\log p(x,z)-\log q(z)]}_{\mathrm{ELBO}(q)}+\mathrm{KL}(q\Vert p(z\mid x))$. The left side does not depend on $q$, so minimizing the reverse KL is maximizing the ELBO. The ELBO needs only the **unnormalized joint** and samples from $q$. The forward KL $\mathbb E_{p(z\mid x)}[\log p/q]$ needs expectations under the intractable posterior itself.

**(b)** Mean-field coordinate optimum: $\log q_1^\star(z_1)=\mathbb E_{q_2}[\log p(z_1,z_2)]+c=-\frac12\Lambda_{11}z_1^2-\Lambda_{12}z_1\mathbb E[z_2]+c$, where $\Lambda=\Sigma^{-1}$. So $q_1=\mathcal N(\mu_1,1/\Lambda_{11})$, and the fixed point has the correct means (0). Here
$$\Lambda=\frac1{1-\rho^2}\begin{bmatrix}1&-\rho\\-\rho&1\end{bmatrix}\Rightarrow\mathrm{Var}_q(z_i)=\frac1{\Lambda_{ii}}=1-\rho^2,$$
vs the true marginal variance 1. At $\rho=0.9$: **0.19 vs 1**, about 2.3× too narrow in standard deviation. Mean-field reverse KL matches the **conditional** variance, not the marginal. It is zero-forcing: $q$ must be small wherever $p$ is small, and a factorized $q$ cannot stretch along the diagonal ridge, so it shrinks to fit inside it.

**(c)** Forward KL with factorized $q$ is minimized by **moment matching the marginals**: $q_i=\mathcal N(0,1)$. It is mass-covering and over-dispersed, putting mass off the ridge where $p$ is tiny. Expectation propagation uses local forward-KL moment matching.

Consequence: mean-field VI gives good means but overconfident marginals, the standard complaint about mean-field Bayesian neural nets.""",
        "key_points": [
            "log p(x) = ELBO(q) + KL(q ‖ p(z|x)), so minimizing reverse KL = maximizing the ELBO, which needs only the unnormalized joint and samples from q",
            "forward KL needs expectations under the intractable posterior",
            "for a Gaussian target with precision Λ, the optimal mean-field factor is q_i = N(μ_i, 1/Λ_ii) (the conditional variance)",
            "bivariate case: 1/Λ_11 = 1 − ρ² vs true marginal variance 1 (0.19 at ρ = 0.9): mean-field reverse KL is under-dispersed",
            "the forward-KL factorized solution matches the marginals (variance 1) and over-covers; reverse KL is zero-forcing / mode-seeking",
        ],
    },
    {
        "id": "bay-reparam-vs-score-variance",
        "type": "math",
        "track": "bayes",
        "concept": "Variational inference",
        "title": "Variance of reparameterization vs score-function gradients",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Let $z\sim\mathcal N(\mu,1)$ and $f(z)=z^2$, so $\frac{d}{d\mu}\mathbb E[f(z)]=2\mu$. Compute the variance of each single-sample unbiased estimator:
(a) reparameterization, $z=\mu+\varepsilon$, $\hat g=f'(z)$;
(b) score function (REINFORCE), $\hat g=f(z)\,\partial_\mu\log q(z)=z^2(z-\mu)$.
Evaluate at $\mu=0$ and $\mu=3$. Then add the baseline $b=\mathbb E[f]=\mu^2+1$ to (b) and recompute. Use $\mathbb E\varepsilon^2=1$, $\mathbb E\varepsilon^4=3$, $\mathbb E\varepsilon^6=15$.""",
        "answer": r"""**(a)** $\hat g=2(\mu+\varepsilon)$, mean $2\mu$, $\mathrm{Var}=4$, independent of $\mu$.

**(b)** $\hat g=(\mu+\varepsilon)^2\varepsilon=\mu^2\varepsilon+2\mu\varepsilon^2+\varepsilon^3$, mean $2\mu$ (odd moments vanish). Second moment, keeping even powers only:
$$\mathbb E\hat g^2=\mu^4\cdot1+4\mu^2\cdot3+15+2\mu^2\cdot3=\mu^4+18\mu^2+15,$$
where the last term is the cross term $2\cdot\mu^2\varepsilon\cdot\varepsilon^3$. So
$$\mathrm{Var}=\mu^4+14\mu^2+15:\qquad 15\ \text{at }\mu=0,\quad 222\ \text{at }\mu=3,$$
vs 4 for reparameterization: about 4× and 55× worse. The score estimator only sees *values* of $f$, so its variance scales with $f$'s magnitude (here $\sim\mu^4$).

**Baseline.** $\mathbb E[\partial_\mu\log q]=0$, so subtracting a constant keeps it unbiased: $(f-\mu^2-1)\varepsilon=2\mu\varepsilon^2+\varepsilon^3-\varepsilon$. Second moment $=12\mu^2+(15-6+1)=12\mu^2+10$, so $\mathrm{Var}=8\mu^2+10$: 10 at $\mu=0$, 82 at $\mu=3$. Much better, still far above 4.

**Takeaway.** The pathwise estimator uses $\nabla f$ and is usually far lower-variance, but needs a differentiable $f$ and a reparameterizable $q$. The score-function estimator works for discrete latents and non-differentiable rewards (RL, discrete VAEs) and needs baselines/control variates; RLOO and the group baselines in GRPO are the same idea.""",
        "key_points": [
            "reparameterized estimator 2(μ + ε) has variance 4, independent of μ",
            "score-function estimator (μ+ε)²ε has mean 2μ and variance μ⁴ + 14μ² + 15 (15 at μ = 0, 222 at μ = 3)",
            "score-function variance scales with the magnitude of f because it uses only function values, not gradients",
            "a constant baseline keeps it unbiased since E[∂ log q] = 0; with b = μ² + 1 the variance drops to 8μ² + 10, still ≫ 4",
            "reparameterization needs differentiable f and a reparameterizable q; score function handles discrete or non-differentiable cases",
        ],
    },
    {
        "id": "bay-invent-amortized-inference",
        "type": "intuition",
        "track": "bayes",
        "concept": "Variational inference",
        "title": "Invent amortized inference",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""You fit a latent-variable model with a separate variational distribution $q_{\lambda_i}(z_i)$ for every data point. With 10M points that is 10M sets of parameters, each needing many optimization steps per epoch, and every new test point needs its own inner optimization loop before you can say anything about its latent. Propose a fix. What new source of error does it introduce, and how would you reduce it?""",
        "answer": r"""**Amortize.** Learn an inference network (encoder) $q_\phi(z\mid x)=\mathcal N(\mu_\phi(x),\mathrm{diag}\,\sigma_\phi^2(x))$ that maps any $x$ directly to its variational parameters, shared across all data. Train it jointly with the generative model by maximizing $\sum_i\mathrm{ELBO}(x_i;\theta,\phi)$ with minibatch SGD and the reparameterization trick: the VAE (Kingma & Welling; Rezende et al., 2014).

Benefits: inference is one forward pass; memory is $O(|\phi|)$ instead of $O(N)$; it generalizes to unseen $x$; and the encoder shares statistical strength across similar points.

**New error: the amortization gap.** Decompose $\log p(x)-\mathrm{ELBO}=$ **approximation gap** (the best $q$ in the family vs the true posterior) $+$ **amortization gap** (the encoder's output vs the best per-point $q$). Cremer, Li & Duvenaud (2018) found the amortization gap is often the dominant one. Limited encoder capacity and a decoder that adapts to the encoder's mistakes both contribute.

**Reducing it.**
- *Semi-amortized VI*: use the encoder's output as an initialization, then take a few per-point SVI gradient steps (Kim et al., 2018), or iterative amortized inference.
- Bigger or better encoders; richer families (normalizing flows) for the approximation gap.
- Importance-weighted bounds (IWAE) to tighten the objective.

The same pattern shows up in simulation-based inference (neural posterior estimation), meta-learning (amortized task adaptation), and learned optimizers.""",
        "key_points": [
            "learn an encoder q_φ(z|x) that maps each x to its variational parameters, shared across data points",
            "train it jointly with the model by maximizing the summed ELBO with SGD and the reparameterization trick (VAE)",
            "inference becomes one forward pass, memory is O(|φ|) instead of O(N), and it generalizes to new points",
            "new error: the amortization gap (encoder output vs the per-point optimal q), on top of the family's approximation gap",
            "reduce it with semi-amortized refinement (a few per-point SVI steps from the encoder init), bigger encoders, or richer families / IWAE",
        ],
    },
    {
        "id": "bay-iwae-bound",
        "type": "math",
        "track": "bayes",
        "concept": "Variational inference",
        "title": "Importance-weighted bounds: tighter with K, but not free",
        "difficulty": "hard",
        "priority": 2,
        "source": "https://arxiv.org/abs/1509.00519",
        "prompt": r"""For a latent-variable model $p(x,z)$ and proposal $q(z\mid x)$, let $w_k=p(x,z_k)/q(z_k\mid x)$ with $z_1,\dots,z_K\sim q$ i.i.d., and
$$\mathcal L_K=\mathbb E\Big[\log\frac1K\sum_{k=1}^Kw_k\Big].$$
Show (a) $\mathcal L_1$ is the ELBO; (b) $\mathcal L_K\le\log p(x)$; (c) $\mathcal L_K\le\mathcal L_{K+1}$; (d) the gap to $\log p(x)$ is approximately $\frac{\mathrm{Var}(w)}{2Kp(x)^2}$ for large $K$. (e) Is a tighter bound always better for training an encoder?""",
        "answer": r"""**(a)** $K=1$: $\mathbb E_q[\log p(x,z)-\log q(z\mid x)]$, the ELBO.

**(b)** $\mathbb E_q[w]=\int p(x,z)\,dz=p(x)$, so each average $\bar w_K=\frac1K\sum_kw_k$ is unbiased for $p(x)$. By Jensen, $\mathbb E\log\bar w_K\le\log\mathbb E\bar w_K=\log p(x)$.

**(c)** (Burda et al.) Pick a uniformly random subset $I$ of size $K$ from $K+1$ samples. Then $\bar w_{K+1}=\mathbb E_I\big[\frac1K\sum_{i\in I}w_i\big]$, and by Jensen
$$\mathcal L_{K+1}=\mathbb E\log\mathbb E_I\Big[\tfrac1K\textstyle\sum_{i\in I}w_i\Big]\ge\mathbb E\,\mathbb E_I\log\Big[\tfrac1K\textstyle\sum_{i\in I}w_i\Big]=\mathcal L_K.$$
If the weights are bounded, the strong law gives $\bar w_K\to p(x)$, so $\mathcal L_K\to\log p(x)$.

**(d)** Delta method: $\log\bar w\approx\log p+\frac{\bar w-p}p-\frac{(\bar w-p)^2}{2p^2}$, so $\mathbb E\log\bar w\approx\log p-\frac{\mathrm{Var}(w)}{2Kp^2}$. The gap shrinks like $1/K$, scaled by the relative variance of the importance weights, a $\chi^2$-type divergence between $q$ and the posterior. Heavy-tailed weights from a poor $q$ make convergence slow. IWAE can also be read as ordinary VI with an implicit, richer proposal (Cremer et al. 2017).

**(e) No.** Rainforth et al. (2018) showed the signal-to-noise ratio of the standard **inference-network** gradient estimator *decreases* like $1/\sqrt K$ as $K$ grows (the gradient's expectation shrinks faster than its noise), while the generative network's SNR improves like $\sqrt K$. Large-$K$ IWAE learns a better decoder and a worse encoder. Fixes: different $K$ per network (PIWAE, MIWAE, CIWAE), or **doubly reparameterized gradients** (DReG, Tucker et al. 2019), whose SNR does not degrade.""",
        "key_points": [
            "L_1 is the ELBO; E_q[w] = p(x), so Jensen gives L_K ≤ log p(x)",
            "monotonicity: the (K+1)-sample mean is the average of K-subset means, and Jensen gives L_{K+1} ≥ L_K; L_K → log p(x) as K → ∞ for bounded weights",
            "gap ≈ Var(w)/(2K p(x)²): it shrinks like 1/K, scaled by the relative variance of the importance weights",
            "tighter is not always better: the inference-network gradient's SNR decays like 1/√K while the decoder's improves (Rainforth et al. 2018)",
            "fixes: separate K per network (PIWAE/MIWAE/CIWAE) or doubly reparameterized gradients (DReG)",
        ],
        "links": [
            {"label": "Burda et al., IWAE (arXiv 1509.00519)", "url": "https://arxiv.org/abs/1509.00519"},
            {"label": "Rainforth et al. (arXiv 1802.04537)", "url": "https://arxiv.org/abs/1802.04537"},
        ],
    },
    {
        "id": "bay-vi-vs-mcmc",
        "type": "recall",
        "track": "bayes",
        "concept": "Variational inference",
        "title": "VI vs MCMC: when to use which",
        "difficulty": "medium",
        "priority": 3,
        "source": "https://arxiv.org/abs/1601.00670",
        "prompt": r"""You need a posterior for a Bayesian model. When would you use MCMC and when variational inference? Compare them on (a) what error remains as you spend more compute, (b) speed and scaling to large data, (c) how you check whether the result can be trusted, and (d) what each tends to get wrong about the posterior. Name ways to combine them.""",
        "answer": r"""**(a) Error.** MCMC is **asymptotically exact**: the Monte Carlo error of an average shrinks like $\mathrm{sd}/\sqrt{\mathrm{ESS}}$ as the chain runs longer. VI solves an optimization problem over a family $\mathcal Q$, and its error is floored by the family. More compute only finds the best $q\in\mathcal Q$, which is still $\mathrm{KL}(q\Vert p)>0$ away unless $\mathcal Q$ contains the posterior.

**(b) Speed and scale.** VI is usually much faster and turns inference into SGD: stochastic VI with minibatches and natural gradients (Hoffman et al. 2013), amortized encoders, GPU-friendly reparameterized gradients. MCMC is sequential, and gradient-based samplers (HMC/NUTS) need full-data gradients per step. Minibatch SG-MCMC scales but is biased without a Metropolis correction.

**(c) Checking.**
- *MCMC:* $\hat R$, bulk/tail ESS and divergences detect most mixing failures, but not a mode that no chain visited.
- *VI:* a converged ELBO says nothing about how close $q$ is to the posterior. Use the PSIS diagnostic (Yao et al. 2018): fit a generalized Pareto to the importance ratios $p/q$; $\hat k>0.7$ means $q$ is unreliable, and smaller $\hat k$ lets importance sampling correct $q$.
- *Both:* simulation-based calibration.

**(d) Failure modes.** Reverse-KL VI is mode-seeking and **under-dispersed**: mean-field matches conditional, not marginal, variances, ignores correlations and picks one mode. Means are usually fine; tails and uncertainty are too narrow. MCMC struggles with multimodality and bad geometry (funnels), and with cost per effective sample.

**When.**
- *MCMC:* moderate data, scientific inference, when calibrated uncertainty and tails matter (Stan-style workflows).
- *VI:* huge data or models, inference inside a learning system (VAEs), many repeated inferences (amortization), quick model exploration, or a large-scale ELBO as an approximate evidence.

**Hybrids.**
- VI to initialize MCMC or estimate its mass matrix.
- MCMC steps inside the variational family (Salimans et al. 2015).
- Richer $q$: flows, importance-weighted bounds.
- Importance-reweighting $q$ (PSIS).
- SGLD and SGHMC as scalable samplers.""",
        "key_points": [
            "MCMC is asymptotically exact (error ~ sd/√ESS shrinks with compute); VI's error is floored by the variational family's approximation gap",
            "VI is faster and scales via stochastic/natural-gradient VI and amortization; MCMC is sequential and needs full-data gradients (SG-MCMC is biased without MH)",
            "MCMC has convergence diagnostics (R̂, ESS, divergences); a converged ELBO does not certify q, so use PSIS k̂ (> 0.7 unreliable) or simulation-based calibration",
            "reverse-KL VI is mode-seeking and under-dispersed (good means, too-narrow uncertainty); MCMC struggles with multimodality and bad geometry",
            "choose MCMC when calibrated uncertainty matters at moderate scale, VI for large data/models or amortized inference; hybrids include VI-initialized MCMC, MCMC inside VI, and importance reweighting",
        ],
        "links": [
            {"label": "Blei et al., VI: A Review for Statisticians (arXiv 1601.00670)", "url": "https://arxiv.org/abs/1601.00670"},
            {"label": "Yao et al., Yes, but Did It Work? (arXiv 1802.02538)", "url": "https://arxiv.org/abs/1802.02538"},
        ],
    },
    # ------------------------------------------------------------------ MCMC theory
    {
        "id": "bay-mh-detailed-balance",
        "type": "math",
        "track": "bayes",
        "concept": "MCMC",
        "title": "Derive the Metropolis–Hastings acceptance rule",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Show that detailed balance implies $\pi$ is a stationary distribution of a Markov kernel. Then derive the Metropolis–Hastings acceptance probability for a proposal $q(x'\mid x)$ from detailed balance. Explain why the normalizing constant of $\pi$ is not needed, and what else is required for the chain to converge to $\pi$.""",
        "answer": r"""**Detailed balance:** $\pi(x)T(x\to x')=\pi(x')T(x'\to x)$ for all $x,x'$. Sum (or integrate) over $x$:
$$\sum_x\pi(x)T(x\to x')=\pi(x')\sum_xT(x'\to x)=\pi(x').$$
So $\pi T=\pi$: $\pi$ is stationary. The chain is reversible (it looks the same run backward).

**MH.** For $x'\ne x$, $T(x\to x')=q(x'\mid x)A(x,x')$. Detailed balance requires
$$\frac{A(x,x')}{A(x',x)}=\frac{\pi(x')q(x\mid x')}{\pi(x)q(x'\mid x)}=:r(x,x').$$
Choose $A(x,x')=\min(1,r)$. If $r<1$ then $A(x,x')=r$ and $A(x',x)=\min(1,1/r)=1$, so the ratio is $r$ (and symmetrically for $r\ge1$). This is the largest acceptance satisfying the constraint; by Peskun ordering, larger off-diagonal transitions give lower asymptotic variance than alternatives like Barker's $r/(1+r)$. The rejected mass stays at $x$, which does not affect balance.

**Normalizer.** $\pi$ appears only as a ratio $\pi(x')/\pi(x)$, so $\pi=\tilde\pi/Z$ works with $Z$ unknown. That is exactly the posterior situation: $p(\theta\mid D)\propto p(D\mid\theta)p(\theta)$ without the evidence. The factor $q(x\mid x')/q(x'\mid x)$ is the Hastings correction for asymmetric proposals.

**Convergence also needs ergodicity:** **irreducibility** (every region of positive mass is reachable) and **aperiodicity** (rejections usually guarantee it). Then the distribution converges to $\pi$ and ergodic averages converge to expectations. Detailed balance is sufficient but not necessary: non-reversible samplers (lifted MH, underdamped Langevin) satisfy only global balance $\pi T=\pi$ and often mix faster.""",
        "key_points": [
            "detailed balance π(x)T(x→x') = π(x')T(x'→x); summing over x gives Σ_x π(x)T(x→x') = π(x'), so π is stationary",
            "with T = q·A, detailed balance requires A(x,x')/A(x',x) = π(x')q(x|x') / (π(x)q(x'|x))",
            "A = min(1, r) satisfies it with the largest acceptance; the q ratio is the Hastings correction for asymmetric proposals",
            "π enters only as a ratio, so its normalizing constant (the evidence) cancels",
            "convergence also needs irreducibility and aperiodicity (ergodicity); detailed balance is sufficient, not necessary",
        ],
    },
    {
        "id": "bay-gibbs-as-mh",
        "type": "math",
        "track": "bayes",
        "concept": "MCMC",
        "title": "Gibbs sampling is MH with acceptance 1",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Show that a Gibbs update of coordinate $i$ (draw $x_i'\sim\pi(x_i\mid x_{-i})$, keep $x_{-i}$) is a Metropolis–Hastings move whose acceptance probability is always 1. What does Gibbs require, when does it mix badly (quantify for a bivariate Gaussian with correlation $\rho$), and what are the standard fixes?""",
        "answer": r"""Proposal: $q(x'\mid x)=\pi(x_i'\mid x_{-i})$ with $x'_{-i}=x_{-i}$. Write $\pi(x)=\pi(x_i\mid x_{-i})\pi(x_{-i})$. The MH ratio is
$$\frac{\pi(x')q(x\mid x')}{\pi(x)q(x'\mid x)}=\frac{\pi(x_i'\mid x_{-i})\pi(x_{-i})\cdot\pi(x_i\mid x_{-i})}{\pi(x_i\mid x_{-i})\pi(x_{-i})\cdot\pi(x_i'\mid x_{-i})}=1,$$
so every proposal is accepted. Each coordinate update leaves $\pi$ invariant. A systematic sweep is a composition of such kernels: $\pi$-invariant though not itself reversible. Random-scan Gibbs is reversible.

**Requires** tractable full conditionals that are easy to sample, typically from conjugacy (Gaussian/linear models, mixtures with conjugate priors, LDA) or data augmentation (e.g. Pólya–Gamma for logistic regression).

**Bad mixing under correlation.** For a standard bivariate Gaussian, $x_{t+1}=\rho^2x_t+\sqrt{1-\rho^4}\,\eta$: an AR(1) chain with coefficient $\rho^2$, so the integrated autocorrelation time is
$$\tau=\frac{1+\rho^2}{1-\rho^2}\approx100\ \text{sweeps at }\rho=0.99.$$
Axis-aligned moves of size $\sqrt{1-\rho^2}$ crawl along a long diagonal ridge. Gibbs also struggles with multimodality (it cannot jump between separated modes) and with funnel-shaped hierarchical posteriors.

**Fixes:** **blocking** (sample correlated variables jointly), **collapsing** (integrate parameters out analytically, as in collapsed Gibbs for LDA), **reparameterization** (decorrelate; non-centered parameterizations for hierarchical models), auxiliary variables / parameter expansion, or switching to gradient-based samplers (HMC/NUTS).""",
        "key_points": [
            "the Gibbs proposal is the full conditional π(x_i'|x_{-i}) with x_{-i} unchanged",
            "in the MH ratio π(x')q(x|x') / (π(x)q(x'|x)) all factors cancel, so acceptance = 1",
            "it needs tractable full conditionals (conjugacy or data augmentation); each update leaves π invariant",
            "strong correlation kills mixing: the bivariate Gaussian chain is AR(1) with coefficient ρ², autocorrelation time (1+ρ²)/(1−ρ²) ≈ 100 at ρ = 0.99",
            "fixes: blocking, collapsing, reparameterization, or HMC",
        ],
    },
    {
        "id": "bay-invent-hmc",
        "type": "intuition",
        "track": "bayes",
        "concept": "MCMC",
        "title": "Invent Hamiltonian Monte Carlo",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Random-walk Metropolis in $d$ dimensions must shrink its step like $d^{-1/2}$ to keep a reasonable acceptance rate, so it diffuses slowly and needs $O(d)$ steps per independent sample. You can compute $\nabla\log\pi$. Propose a sampler that makes long, directed moves while keeping high acceptance. Explain why its acceptance stays high, how it scales with $d$, and its failure modes.""",
        "answer": r"""**Hamiltonian Monte Carlo.** Add an auxiliary momentum $p\sim\mathcal N(0,M)$ and sample the joint $\propto e^{-H(q,p)}$, $H=U(q)+\frac12p^\top M^{-1}p$ with $U=-\log\pi$; the $q$-marginal is $\pi$. Each iteration: (1) resample $p$; (2) simulate Hamiltonian dynamics $\dot q=M^{-1}p$, $\dot p=-\nabla U$ for $L$ leapfrog steps of size $\epsilon$; (3) accept the endpoint with probability $\min(1,e^{-\Delta H})$.

**Why acceptance stays high.** Exact Hamiltonian flow **conserves $H$** (acceptance would be 1), **preserves volume** (no Jacobian term), and is **reversible** (flip the momentum and you retrace the path), so it is a valid MH proposal. The leapfrog integrator is symplectic: it keeps exact volume preservation and reversibility, so the MH correction is exact. It conserves a nearby "shadow" Hamiltonian, so the energy error stays $O(\epsilon^2)$ and bounded rather than drifting over long trajectories. The gradient bends the path along the typical set, giving distant proposals that are still accepted.

**Scaling.** For product-form targets, keeping acceptance $O(1)$ needs $\epsilon\sim d^{-1/4}$ for HMC (optimal acceptance ≈ 0.65), vs $d^{-1/3}$ for MALA (≈ 0.574) and $d^{-1/2}$ for random-walk Metropolis (≈ 0.234).

**Failure modes.**
- Tuning $\epsilon$ and $L$: NUTS picks the trajectory length adaptively (stop at a U-turn); dual averaging tunes $\epsilon$; a warmup-estimated mass matrix preconditions.
- High curvature (Neal's funnel in hierarchical models) causes **divergences**, biased sampling. Fix by reparameterizing (non-centered).
- Multimodality: energy barriers trap trajectories.
- No discrete parameters; non-smooth $U$ breaks the integrator; each iteration costs $L$ gradients.""",
        "key_points": [
            "add momentum p ~ N(0, M) and sample exp(−H) with H = U(q) + ½pᵀM⁻¹p, U = −log π; resample p every iteration",
            "simulate Hamiltonian dynamics with the leapfrog integrator, then accept with min(1, exp(−ΔH))",
            "exact dynamics conserve energy, preserve volume and are reversible; leapfrog keeps volume preservation and reversibility with O(ε²) bounded energy error, so acceptance stays high",
            "gradients produce long directed moves; step size scales like d^{−1/4} vs d^{−1/2} for random walk (optimal acceptance ≈ 0.65 vs 0.234)",
            "failure modes: tuning ε and L (NUTS), divergences in high curvature such as funnels (reparameterize), multimodality, no discrete parameters",
        ],
    },
    {
        "id": "bay-langevin-sgld",
        "type": "recall",
        "track": "bayes",
        "concept": "MCMC",
        "title": "Langevin dynamics, MALA and SGLD",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""What is the Langevin diffusion for a target $\pi$, and why is $\pi$ its stationary distribution? How do ULA and MALA discretize it? What is stochastic gradient Langevin dynamics (Welling & Teh, 2011), why does it turn into a sampler as the step size shrinks, and what is the catch in practice?""",
        "answer": r"""**Langevin diffusion:** $d\theta_t=\nabla\log\pi(\theta_t)\,dt+\sqrt2\,dW_t$. Its Fokker–Planck equation can be written $\partial_t\rho=\nabla\cdot\big(\rho\,\nabla\log(\rho/\pi)\big)$, which vanishes at $\rho=\pi$. Equivalently it is the Wasserstein gradient flow of $\mathrm{KL}(\rho\Vert\pi)$, which converges exponentially fast for strongly log-concave $\pi$.

**ULA** (Euler–Maruyama): $\theta'=\theta+\epsilon\nabla\log\pi(\theta)+\sqrt{2\epsilon}\,\xi$. It is **biased**: the stationary distribution is not $\pi$, with an error that grows with $\epsilon$. **MALA** uses the ULA step as a proposal and adds an MH correction (with the asymmetric Gaussian proposal density), which makes it exact. Its step can scale like $d^{-1/3}$.

**SGLD:**
$$\theta_{t+1}=\theta_t+\frac{\epsilon_t}2\Big(\nabla\log p(\theta_t)+\frac Nn\sum_{i\in B_t}\nabla\log p(x_i\mid\theta_t)\Big)+\eta_t,\quad\eta_t\sim\mathcal N(0,\epsilon_t),$$
with a minibatch gradient, no MH step, and $\sum\epsilon_t=\infty$, $\sum\epsilon_t^2<\infty$. The injected noise has variance $\epsilon_t$, while the minibatch gradient noise enters as $(\epsilon_t/2)^2\times$ its variance $=O(\epsilon_t^2)$. As $\epsilon_t\to0$ the injected noise dominates and the update approaches the exact Langevin discretization, so the iterates move from SGD-like optimization early on to posterior sampling later.

**Catch.** Decreasing steps make mixing painfully slow; constant steps are biased (discretization error plus extra variance from minibatch noise, with no MH correction). Fixes and variants: preconditioned SGLD (RMSprop-style), SGHMC (momentum with friction to cancel gradient noise), cyclical step sizes. In Bayesian deep learning the **cold posterior effect** appears: sampling $p(\theta\mid D)^{1/T}$ with $T<1$ predicts better than the true posterior (Wenzel et al., 2020), implicating priors, data augmentation and likelihood misspecification.""",
        "key_points": [
            "Langevin SDE dθ = ∇log π(θ)dt + √2 dW has π as its stationary distribution (Fokker–Planck; Wasserstein gradient flow of KL)",
            "ULA (Euler–Maruyama) is biased at finite step size; MALA adds an MH correction and is exact",
            "SGLD: θ += (ε/2)(∇log p(θ) + (N/n)Σ_batch ∇log p(x_i|θ)) + N(0, ε), no MH step, decreasing step sizes",
            "injected noise has variance ε while minibatch gradient noise is O(ε²), so as ε → 0 it moves from optimization to sampling",
            "catch: decreasing steps mix slowly, constant steps are biased; variants include preconditioned SGLD and SGHMC; cold-posterior effect in BNNs",
        ],
    },
    {
        "id": "bay-mcmc-diagnostics",
        "type": "recall",
        "track": "bayes",
        "concept": "MCMC",
        "title": "MCMC diagnostics: R-hat, ESS, divergences",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""How do you decide whether an MCMC run is trustworthy? Define (split) $\hat R$ and effective sample size, explain how to get a Monte Carlo standard error, list other diagnostics including HMC-specific ones, and say what no diagnostic can detect.""",
        "answer": r"""**Setup.** Run several chains (≥ 4) from overdispersed starting points and discard warmup.

**$\hat R$** compares between-chain variance $B$ and within-chain variance $W$ for $n$ draws per chain:
$$\widehat{\mathrm{var}}^+=\frac{n-1}nW+\frac1nB,\qquad\hat R=\sqrt{\widehat{\mathrm{var}}^+/W}.$$
It is ≈ 1 when the chains agree. **Split-$\hat R$** halves each chain, so a trend within one chain also shows up. The current recommendation is rank-normalized split-$\hat R$ $<1.01$ (Vehtari et al., 2021; the old threshold was 1.1).

**ESS:** autocorrelated draws carry less information,
$$\mathrm{ESS}=\frac{N}{1+2\sum_{t\ge1}\rho_t}=\frac N\tau,$$
with the autocorrelation sum truncated adaptively (Geyer's initial positive sequence). **MCSE** of a posterior mean $=\mathrm{sd}/\sqrt{\mathrm{ESS}}$. Report bulk-ESS (center) and tail-ESS (quantiles and intervals), and aim for a few hundred or more.

**Other checks:** trace and rank plots, autocorrelation plots. For HMC/NUTS: **divergent transitions** (the integrator failed in a high-curvature region, so samples there are biased; reparameterize, don't ignore them), low **E-BFMI** (momentum resampling explores energy poorly, often heavy tails), and hitting the **maximum tree depth** (trajectories too short or a badly scaled mass matrix).

**What none of this detects:** a mode that no chain visited. All chains stuck in the same mode agree perfectly and pass. Diagnostics are necessary, not sufficient. Complement them with **simulation-based calibration** (fit synthetic data drawn from the prior and check that posterior ranks of the true parameters are uniform) and with posterior predictive checks for model fit.""",
        "key_points": [
            "run multiple chains from overdispersed starting points",
            "R̂ = sqrt(var⁺/W) compares between- and within-chain variance; split, rank-normalized R̂ should be < 1.01",
            "ESS = N / (1 + 2 Σ_t ρ_t) with truncated autocorrelations; MCSE = sd/√ESS; check bulk and tail ESS",
            "HMC-specific: divergent transitions, low E-BFMI, hitting the maximum tree depth",
            "diagnostics cannot detect modes no chain visited; complement with simulation-based calibration",
        ],
    },
    # ------------------------------------------------------------------ GPs
    {
        "id": "bay-gp-kernels",
        "type": "recall",
        "track": "bayes",
        "concept": "Bayesian linear models & GPs",
        "title": "GPs as priors over functions: choosing kernels",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""What does it mean that a Gaussian process is a distribution over functions? How does the kernel encode prior assumptions? Compare RBF, Matérn, periodic and linear kernels; explain lengthscale, amplitude and ARD; say how to build new kernels; and state the connection to infinitely wide neural networks.""",
        "answer": r"""$f\sim\mathcal{GP}(m,k)$ means every finite set of evaluations $(f(x_1),\dots,f(x_n))$ is jointly Gaussian with mean $m(x_i)$ and covariance $K_{ij}=k(x_i,x_j)$. The kernel must be positive semidefinite. Drawing prior samples shows your hypothesis space.

**The kernel is the prior:** smoothness, how fast correlation decays (lengthscale $\ell$: wiggliness), vertical scale (amplitude $\sigma_f^2$), periodicity, stationarity ($k$ depends only on $x-x'$).
- **RBF** $\sigma_f^2e^{-r^2/2\ell^2}$: infinitely differentiable samples, often unrealistically smooth.
- **Matérn-$\nu$**: samples are $\lceil\nu\rceil-1$ times differentiable. $\nu=\frac12$ is the exponential kernel (Ornstein–Uhlenbeck, rough paths); $\frac32$ and $\frac52$ are common defaults; $\nu\to\infty$ gives RBF.
- **Periodic** $\exp(-2\sin^2(\pi|x-x'|/p)/\ell^2)$: exactly repeating structure.
- **Linear** $\sigma^2x^\top x'$: Bayesian linear regression (non-stationary); polynomial kernels similarly.

**ARD:** one lengthscale per input dimension. A large $\ell_d$ makes the function flat along that dimension, effectively switching the feature off (automatic relevance determination).

**Building kernels:** valid kernels are closed under sums (additive structure, e.g. trend + seasonality), products (locally periodic = periodic × RBF), positive scaling, and input warping. Hyperparameters are set by maximizing the marginal likelihood.

**Neural nets:** a one-hidden-layer network with i.i.d. priors on weights converges to a GP as width $\to\infty$ (CLT; Neal, 1996). Deep versions give NNGP kernels (Lee et al., 2018). The NTK describes gradient-descent training in the same limit.""",
        "key_points": [
            "any finite set of function values is jointly Gaussian with covariance K_ij = k(x_i, x_j); the kernel must be positive semidefinite",
            "the kernel encodes the prior: smoothness, lengthscale (correlation distance), amplitude, periodicity, stationarity",
            "RBF gives infinitely smooth samples; Matérn ν controls differentiability (ν = 1/2 is rough OU; 3/2, 5/2 common); linear kernel = Bayesian linear regression",
            "ARD: one lengthscale per input dimension; long lengthscales switch irrelevant features off",
            "kernels compose by sums and products; infinitely wide networks with iid priors are GPs (Neal; NNGP)",
        ],
    },
    {
        "id": "bay-gp-scaling-sparse",
        "type": "recall",
        "track": "bayes",
        "concept": "Bayesian linear models & GPs",
        "title": "Scaling GPs: inducing points and beyond",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Exact GP regression costs $O(n^3)$ time and $O(n^2)$ memory. Where does that come from? Describe the main scalable approximations: inducing-point methods (SoR/DTC, FITC, Titsias' variational bound, SVGP) and structure-exploiting or iterative methods.""",
        "answer": r"""**Cost.** Solves and the log-determinant need a Cholesky factorization of the $n\times n$ matrix $K+\sigma^2I$: $O(n^3)$ time and $O(n^2)$ memory. Afterwards each prediction costs $O(n)$ for the mean and $O(n^2)$ for the variance.

**Inducing points.** Choose $m\ll n$ pseudo-inputs $Z$ with $u=f(Z)$ and route all dependence through $u$. This gives the Nyström low-rank form $Q_{nn}=K_{nm}K_{mm}^{-1}K_{mn}$ and $O(nm^2)$ cost.
- **SoR/DTC** replace the prior covariance by $Q_{nn}$. Cheap, but the predictive variance collapses toward 0 far from the inducing points.
- **FITC** keeps the exact diagonal, $Q_{nn}+\mathrm{diag}(K_{nn}-Q_{nn})$. Better variances, but it can overfit and underestimate the noise.
- **Titsias (2009), VFE**: treat $Z$ as variational parameters and maximize the collapsed bound
$$\log\mathcal N(y\mid0,Q_{nn}+\sigma^2I)-\frac1{2\sigma^2}\mathrm{tr}(K_{nn}-Q_{nn}).$$
The trace term penalizes inducing points that explain the prior poorly, so adding inducing points never hurts and optimizing $Z$ does not overfit.
- **SVGP** (Hensman et al., 2013): keep an explicit $q(u)=\mathcal N(\mathbf m,S)$. The bound then **factorizes over data points**, enabling minibatch SGD at $O(m^3)$ per step and non-Gaussian likelihoods (classification, counts).

**Structure and iteration.**
- **Random Fourier features** (Bochner: a stationary kernel is the Fourier transform of a spectral density): an explicit $D$-dimensional feature map, then Bayesian linear regression in $O(nD^2)$.
- **KISS-GP / SKI**: interpolate onto a grid and exploit Toeplitz/Kronecker structure.
- **Conjugate gradients + Lanczos** for solves and log-dets using only matrix-vector products on GPUs (GPyTorch's BBMM), which makes exact GPs feasible on ~$10^6$ points.""",
        "key_points": [
            "cost comes from the Cholesky of the n×n matrix K + σ²I (O(n³)) for solves and the log-det, plus O(n²) memory",
            "inducing points: m ≪ n pseudo-inputs give the low-rank Nyström form K_nm K_mm⁻¹ K_mn and O(nm²) cost",
            "DTC/SoR degrade variances; FITC fixes the diagonal but can overfit; Titsias' VFE bound adds a trace penalty and treats Z variationally",
            "SVGP keeps an explicit q(u), so the bound factorizes over data points: minibatch training, O(m³) per step, non-Gaussian likelihoods",
            "alternatives: random Fourier features (Bochner), grid/structured interpolation (KISS-GP), CG + Lanczos with GPU matvecs (GPyTorch)",
        ],
    },
    # ------------------------------------------------------------------ uncertainty
    {
        "id": "bay-bnn-practical",
        "type": "recall",
        "track": "bayes",
        "concept": "Uncertainty in deep learning",
        "title": "Bayesian neural nets: why hard, what works",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Why is exact Bayesian inference over neural-network weights hard? Compare practical approximations: mean-field VI (Bayes by Backprop), MC dropout, Laplace (including last-layer), SWAG, SG-MCMC and deep ensembles. Which tends to work best under dataset shift, and why do people argue ensembles are "approximately Bayesian"?""",
        "answer": r"""**Why hard.**
- The posterior lives in $10^6$–$10^{11}$ dimensions and is highly **multimodal**: many functionally different modes plus symmetries (permutations, rescalings). Gaussian approximations capture one mode locally.
- Each likelihood evaluation touches the whole dataset, so exact MCMC is prohibitively expensive. Full-batch HMC on ResNets was done only as a reference experiment with enormous compute (Izmailov et al., 2021).
- **Priors** in weight space are poorly understood. Tempered "cold" posteriors often predict better than the Bayes posterior (Wenzel et al., 2020), pointing at misspecified priors/likelihoods and data augmentation.

**Approximations.**
- **Mean-field VI** (Blundell et al., 2015): Gaussian per weight, 2× parameters. Under-dispersed (see the reverse-KL item), often underfits, hard to scale.
- **MC dropout** (Gal & Ghahramani, 2016): keep dropout on at test and average passes. Nearly free, but the uncertainty is tied to the dropout rate and is often poorly calibrated.
- **Laplace**: Gaussian at the MAP with a GGN/KFAC Hessian. Last-layer Laplace with a linearized predictive is cheap and post hoc (Laplace Redux, 2021).
- **SWAG** (Maddox et al., 2019): a Gaussian fitted to SGD iterates (mean plus low-rank-plus-diagonal covariance).
- **SG-MCMC** (SGLD, SGHMC, cyclical schedules): asymptotically exact in principle, slow mixing and step-size bias in practice.
- **Deep ensembles** (Lakshminarayanan et al., 2017): $M$ nets from independent random inits. Large-scale benchmarks under shift (Ovadia et al., 2019) found them the best or near-best in accuracy and calibration, at $M\times$ the cost.

**Why ensembles look Bayesian.** Independent inits land in **different modes** that make different functional predictions, while VI/Laplace/SWAG explore around one mode (Fort et al., 2019, loss-landscape view). For the predictive (Bayesian model averaging), covering several modes matters more than approximating one mode precisely (Wilson & Izmailov, 2020). MultiSWAG combines the two.""",
        "key_points": [
            "the weight posterior is very high-dimensional and multimodal with symmetries, and every likelihood evaluation needs the whole dataset",
            "weight-space priors are poorly understood; tempered (cold) posteriors often predict better (Wenzel et al.)",
            "single-mode approximations: mean-field VI (under-dispersed, underfits), MC dropout (cheap, crude), Laplace / last-layer Laplace (post hoc), SWAG",
            "deep ensembles give the best or near-best accuracy and calibration under dataset shift (Ovadia et al.), at M× cost",
            "ensembles capture several functionally different modes, which matters more for the predictive than approximating one mode well",
        ],
    },
    {
        "id": "bay-epistemic-aleatoric",
        "type": "recall",
        "track": "bayes",
        "concept": "Uncertainty in deep learning",
        "title": "Epistemic vs aleatoric uncertainty",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Define epistemic and aleatoric uncertainty. Give the variance decomposition for regression and the entropy decomposition for classification. What does each term respond to (more data, out-of-distribution inputs, label noise)? Where is the decomposition used, and where does it break?""",
        "answer": r"""**Aleatoric:** inherent randomness of $y$ given $x$ (label noise, class overlap, sensor noise). It is irreducible: more data will not shrink it. It is modeled by the likelihood: heteroscedastic heads predicting $\sigma^2(x)$, or the softmax distribution itself.

**Epistemic:** uncertainty about the model or parameters because data are limited. It shrinks as data accumulate and should be large away from the training distribution. It lives in the posterior over $\theta$ (or the spread of an ensemble).

**Regression** (law of total variance over $\theta$):
$$\mathrm{Var}(y\mid x,D)=\underbrace{\mathbb E_\theta[\sigma^2_\theta(x)]}_{\text{aleatoric}}+\underbrace{\mathrm{Var}_\theta[\mu_\theta(x)]}_{\text{epistemic}}.$$
For a deep ensemble of $M$ Gaussian heads (Lakshminarayanan et al., 2017) this is exactly the variance of the uniform mixture: average the members' variances (not their standard deviations) and add the $1/M$ population variance of their means. With $M=1$ the epistemic term is 0 by construction.
**Classification:**
$$\mathbb H\big[\mathbb E_\theta p(y\mid x,\theta)\big]=\underbrace{\mathbb E_\theta\mathbb H[p(y\mid x,\theta)]}_{\text{aleatoric}}+\underbrace{I(y;\theta\mid x,D)}_{\text{epistemic (BALD)}}.$$

**Responses.** More data lowers epistemic. Out-of-distribution inputs should raise epistemic. Label noise raises aleatoric.

**Uses.** Active learning (BALD queries points where models disagree, not points that are merely noisy), OOD detection, exploration (Thompson sampling, UCB in bandits and Bayesian optimization), selective prediction and abstention.

**Where it breaks.**
- It is only as good as the approximate posterior. If ensemble members or dropout masks collapse to similar functions off-data (feature collapse maps OOD inputs onto in-distribution features), epistemic uncertainty is underestimated exactly where it matters. Distance-aware methods (e.g. spectral-normalized GP heads) target this.
- Aleatoric estimates are unreliable OOD too: a heteroscedastic head extrapolates arbitrarily.
- The split is model-relative: change what counts as $\theta$ (or the model class) and the terms move.""",
        "key_points": [
            "aleatoric = irreducible noise in y given x; epistemic = uncertainty about the model from limited data, which shrinks with more data",
            "regression: total variance = E_θ[σ²_θ(x)] (aleatoric) + Var_θ[μ_θ(x)] (epistemic), by the law of total variance",
            "classification: H[E_θ p] = E_θ H[p] (aleatoric) + I(y; θ | x, D) (epistemic, the BALD score)",
            "epistemic should rise out of distribution and fall with more data; aleatoric rises with label noise",
            "uses: active learning, OOD detection, exploration; breaks when the approximate posterior lacks diversity off-data, and the split is model-relative",
        ],
    },
    # ------------------------------------------------------------------ conformal
    {
        "id": "bay-conformal-guarantee",
        "type": "math",
        "track": "bayes",
        "concept": "Calibration & conformal",
        "title": "Prove the split conformal coverage guarantee",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Calibration scores $s_1,\dots,s_n$ and a test score $s_{n+1}$ are exchangeable (the model was fit on separate data). Let $\hat q$ be the $k$-th smallest calibration score with $k=\lceil(n+1)(1-\alpha)\rceil$, and $C(x)=\{y: s(x,y)\le\hat q\}$. Prove $P(Y_{n+1}\in C(X_{n+1}))\ge1-\alpha$ and give the upper bound when there are no ties. What exactly is guaranteed and what is not? How is the method extended under distribution shift?""",
        "answer": r"""**Proof.** By exchangeability, every ordering of $(s_1,\dots,s_{n+1})$ is equally likely, so the **rank of $s_{n+1}$** among all $n+1$ scores is uniform on $\{1,\dots,n+1\}$ (break ties conservatively). Coverage means $s_{n+1}\le\hat q=s_{(k)}$, the $k$-th smallest calibration score. That holds exactly when $s_{n+1}$ is among the $k$ smallest of the $n+1$ values. Hence
$$P(Y_{n+1}\in C)\ge\frac k{n+1}=\frac{\lceil(n+1)(1-\alpha)\rceil}{n+1}\ge1-\alpha.$$
With continuous scores (no ties) the first inequality is an equality, so $P\le1-\alpha+\frac1{n+1}$. Example: $n=24$, $\alpha=0.1$ gives $k=\lceil22.5\rceil=23$ and coverage exactly $23/25=0.92$; it equals $1-\alpha$ only when $(n+1)(1-\alpha)$ is an integer ($n=19$, $99$, ...). If $k>n$ there are not enough points, and $\hat q=\infty$ is the only valid choice.

**What is guaranteed:** finite-sample, distribution-free, **marginal** coverage, averaged over the calibration draw and the test point, for any model. A bad model gives wide sets, not wrong coverage.

**What is not:**
- **Conditional** coverage $P(Y\in C\mid X=x)\ge1-\alpha$ for every $x$ (impossible distribution-free with finite data). Approximations: conformalized quantile regression (CQR), normalized scores, Mondrian / group-conditional calibration.
- Coverage for your particular calibration set. Conditional on it, coverage is a random variable distributed $\mathrm{Beta}(k,\,n+1-k)$, which concentrates as $n$ grows.

**Shift:**
- **Covariate shift:** weighted conformal, reweighting calibration scores by the likelihood ratio $dP_{\text{test}}/dP_{\text{train}}(x)$ (Tibshirani et al., 2019).
- **Online drift:** adaptive conformal inference adjusts $\alpha_t$ from observed miscoverage (Gibbs & Candès, 2021).
- **Classification:** scores like $1-\hat p_y(x)$ or APS give prediction sets, which are used for LLM answer sets and factuality filtering.""",
        "key_points": [
            "exchangeability makes the rank of the test score among all n+1 scores uniform",
            "coverage holds iff the test score is among the k smallest of the n+1 scores (s_test ≤ k-th smallest calibration score), k = ⌈(n+1)(1−α)⌉",
            "so P(coverage) ≥ k/(n+1) ≥ 1−α, and ≤ 1−α + 1/(n+1) without ties; k > n forces an infinite interval",
            "the guarantee is marginal, finite-sample and distribution-free for any model, not conditional on x",
            "covariate shift: weighted conformal with likelihood ratios; online drift: adaptive conformal inference",
        ],
    },
    # ------------------------------------------------------------------ graphical models
    {
        "id": "bay-invent-message-passing",
        "type": "intuition",
        "track": "bayes",
        "concept": "Graphical models & exact inference",
        "title": "Invent message passing (and see where it breaks)",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://cs.cmu.edu/~epxing/Class/10708-16/lecture.html",
        "prompt": r"""Discrete variables $x_1-x_2-\cdots-x_n$, each with $K$ states, form a chain: $p(x)\propto\prod_i\psi_i(x_i)\prod_i\psi_{i,i+1}(x_i,x_{i+1})$. Computing one marginal $p(x_n)$ by summing the joint costs $K^n$. Propose an algorithm that computes **all** $n$ marginals in $O(nK^2)$. Then say what it becomes on trees, what controls its cost on general graphs, what people do on graphs with cycles, and what it is when every factor is Gaussian.""",
        "answer": r"""**Push sums inside products** (distributive law). Eliminate $x_1$ first: $m_{1\to2}(x_2)=\sum_{x_1}\psi_1(x_1)\psi_{12}(x_1,x_2)$, then
$$m_{i\to i+1}(x_{i+1})=\sum_{x_i}\psi_i(x_i)\,\psi_{i,i+1}(x_i,x_{i+1})\,m_{i-1\to i}(x_i).$$
Each message is a $K$-vector costing $K^2$. One left-to-right pass gives $p(x_n)$. Adding a right-to-left pass gives every marginal at once, $p(x_i)\propto\psi_i(x_i)\,m_{\to i}(x_i)\,m_{\leftarrow i}(x_i)$, for $2(n-1)K^2$ total: forward-backward. Replace $\sum$ by $\max$ and you get Viterbi (the MAP configuration).

**Trees: belief propagation** (sum-product). Collect messages to a root, then distribute them back out. Two passes give exact marginals for every node.

**General graphs: variable elimination.** Eliminating a variable creates a factor over all its neighbours. Cost is exponential in the largest clique formed, $O(nK^{w+1})$, where $w$ is the treewidth of the elimination ordering. Finding the best ordering is NP-hard, and exact marginal inference is #P-hard in general. The **junction tree** algorithm runs BP over clusters of variables. Grids and dense models have large treewidth.

**Cycles in practice: loopy BP.** Iterate the same local message updates anyway. No convergence or exactness guarantee, but its fixed points are stationary points of the Bethe free energy (Yedidia, Freeman & Weiss), and it works very well for error-correcting codes. Alternatives are variational methods (mean field, which is CAVI) and MCMC.

**Gaussian factors.** Messages stay Gaussian (mean and covariance), so sums become integrals in closed form. On a linear-Gaussian chain this is the **Kalman filter** (forward) and **RTS smoother** (backward), at $O(nd^3)$.""",
        "key_points": [
            "distributive law: eliminate variables one at a time, passing K-vector messages m_{i→i+1}(x_{i+1}) = Σ_{x_i} ψ_i ψ_{i,i+1} m_{i−1→i}, O(K²) each",
            "a forward and a backward pass give all marginals as products of incoming messages (forward-backward); max instead of sum gives Viterbi",
            "on trees, two-pass sum-product belief propagation is exact",
            "on general graphs variable elimination costs exponential in treewidth (largest clique); exact inference is #P-hard; junction tree does BP over clusters",
            "with cycles, loopy BP iterates local updates without guarantees (fixed points = Bethe free energy stationary points); Gaussian messages on a chain = Kalman filter / RTS smoother",
        ],
        "links": [{"label": "CMU 10-708 lectures (2016)", "url": "https://cs.cmu.edu/~epxing/Class/10708-16/lecture.html"}],
    },
]
