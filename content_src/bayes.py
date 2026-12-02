# Forward Pass content: track "bayes" (Bayesian & probabilistic ML: VI, MCMC, GPs, uncertainty, calibration).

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
    # ------------------------------------------------------------------ code: uncertainty
    {
        "id": "bay-ensemble-variance",
        "type": "code",
        "track": "bayes",
        "concept": "Uncertainty in deep learning",
        "title": "Deep-ensemble regression: aleatoric vs epistemic variance",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""An ensemble of $M$ Gaussian regressors predicts, for each of $n$ inputs, a mean $\mu_m(x)$ and variance $\sigma_m^2(x)$. The ensemble prediction is the uniform mixture.

Implement `ensemble_regression(mus, sigma2s)` (both shape `(M, n)`) returning `(mean, aleatoric, epistemic, total)`, each an `(n,)` array:
$$\text{mean}=\frac1M\sum_m\mu_m,\quad\text{aleatoric}=\frac1M\sum_m\sigma_m^2,\quad\text{epistemic}=\frac1M\sum_m(\mu_m-\text{mean})^2,\quad\text{total}=\text{aleatoric}+\text{epistemic}.$$

**Example**
```
ensemble_regression([[1.0, 0.0], [3.0, 0.0]], [[0.5, 1.0], [1.5, 3.0]])
-> (array([2., 0.]), array([1., 2.]), array([1., 0.]), array([2., 2.]))
```""",
        "starter": "def ensemble_regression(mus, sigma2s):\n    import numpy as np\n    pass\n",
        "solution": """def ensemble_regression(mus, sigma2s):
    import numpy as np
    mus = np.asarray(mus, float)
    s2 = np.asarray(sigma2s, float)
    mean = mus.mean(axis=0)
    aleatoric = s2.mean(axis=0)
    epistemic = mus.var(axis=0)          # population variance (ddof=0)
    return mean, aleatoric, epistemic, aleatoric + epistemic
""",
        "tests": [
            {"call": "ensemble_regression([[1.0, 0.0], [3.0, 0.0]], [[0.5, 1.0], [1.5, 3.0]])", "expect": "(np.array([2., 0.]), np.array([1., 2.]), np.array([1., 0.]), np.array([2., 2.]))"},
            {"call": "ensemble_regression([[1.0, 2.0]], [[0.3, 0.4]])", "expect": "(np.array([1., 2.]), np.array([0.3, 0.4]), np.array([0., 0.]), np.array([0.3, 0.4]))"},
            {"call": "ensemble_regression([[0.2, 1.0, -1.0], [0.4, 1.5, 1.0], [0.0, 0.5, 0.0]], [[0.1, 0.2, 0.3], [0.1, 0.4, 0.3], [0.4, 0.3, 0.3]])", "expect": "(np.array([0.2, 1.0, 0.0]), np.array([0.2, 0.3, 0.3]), np.array([0.02666666666666667, 0.16666666666666666, 0.6666666666666666]), np.array([0.2266666666666667, 0.4666666666666667, 0.9666666666666666]))", "hidden": True},
        ],
        "answer": r"""It is the **law of total variance** with the member index $m$ as the latent variable: $\mathrm{Var}(y)=\mathbb E_m[\mathrm{Var}(y\mid m)]+\mathrm{Var}_m(\mathbb E[y\mid m])$. The first term is the average predicted noise (aleatoric); the second is disagreement between members (epistemic). The total is exactly the variance of the uniform Gaussian mixture. $O(Mn)$.

Pitfalls: using `ddof=1` (the mixture variance uses $1/M$); averaging standard deviations instead of variances; reporting only the mean of the $\sigma_m^2$, which ignores disagreement and is overconfident off-distribution.

Deep ensembles (Lakshminarayanan et al., 2017) train each member with a Gaussian NLL head from a different random init. Members agree near the training data and disagree away from it, so the epistemic term flags out-of-distribution inputs, though there is no guarantee members disagree everywhere they should. For a single member ($M=1$) epistemic is 0 by construction, which is the core problem with single-model uncertainty.""",
    },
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
With continuous scores (no ties) the first inequality is an equality, so $P\le1-\alpha+\frac1{n+1}$. If $k>n$ there are not enough points, and $\hat q=\infty$ is the only valid choice.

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
    {
        "id": "bay-conformal-puzzle",
        "type": "puzzle",
        "track": "bayes",
        "concept": "Calibration & conformal",
        "title": "Exact coverage of split conformal",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Split conformal regression with $n=24$ calibration points, continuous scores (no ties), and target miscoverage $\alpha=0.1$. You use the $\lceil(n+1)(1-\alpha)\rceil$-th smallest calibration score as the threshold. What is the exact marginal coverage probability?""",
        "final_answer": "0.92",
        "accept": ["0.92", "23/25", "92%"],
        "answer_tol": 1e-9,
        "answer": r"""$k=\lceil25\times0.9\rceil=\lceil22.5\rceil=23$. The test score's rank among the 25 scores is uniform, and coverage means it lands in the bottom 23, so coverage $=23/25=0.92$.

That is above the nominal 0.90 because $k$ is rounded up. The guarantee $1-\alpha\le\text{coverage}\le1-\alpha+\frac1{n+1}=0.94$ holds. Coverage is exactly $1-\alpha$ only when $(n+1)(1-\alpha)$ is an integer, e.g. $n=19$ or $n=99$ at $\alpha=0.1$.""",
    },
]
