# Classical ML track for Forward Pass. See CONTENT_SPEC.md.
# Concepts: Linear models, Regularization, Generalization, Kernels & SVMs, Decision trees,
# Ensembles & boosting, Clustering & latent variables, Dimensionality reduction, Nearest neighbors & Bayes,
# Metrics & calibration, Validation & data, Features & imperfect data.

ITEMS = [
    # ------------------------------------------------------------------ Linear models (code)
    {
        "id": "ml-linreg-normal-equation",
        "type": "code",
        "track": "ml",
        "concept": "Linear models",
        "title": "Linear regression via the normal equations",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `fit_linear_regression(X, y)` that fits ordinary least squares **with an intercept**:

$$\min_{w,b}\ \|Xw + b\mathbf 1 - y\|_2^2$$

- `X`: float array `(n, d)`, `y`: float array `(n,)`.
- Return `(w, b)`: `w` a float array of shape `(d,)`, `b` a Python float.
- You may assume the augmented design $[X\ \mathbf 1]$ has full column rank. Do not use explicit matrix inverses if you can avoid them.

**Example**
```
fit_linear_regression(np.array([[1.],[2.],[3.]]), np.array([2.,4.,6.]))  ->  (array([2.]), 0.0)
```""",
        "starter": "def fit_linear_regression(X, y):\n    import numpy as np\n    pass\n",
        "solution": """def fit_linear_regression(X, y):
    import numpy as np
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    A = np.hstack([X, np.ones((X.shape[0], 1))])
    theta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return theta[:-1], float(theta[-1])
""",
        "setup": """_rs = np.random.RandomState(7)
_LR_X = _rs.randn(40, 3)
_LR_y = _LR_X @ np.array([0.5, -1.0, 2.0]) + 1.5 + 0.3 * _rs.randn(40)
""",
        "tests": [
            {"call": "fit_linear_regression(np.array([[1.],[2.],[3.]]), np.array([2.,4.,6.]))", "expect": "(np.array([2.]), 0.0)"},
            {"call": "fit_linear_regression(np.array([[0.,1.],[1.,0.],[1.,1.],[2.,1.]]), np.array([-0.5,3.5,2.5,5.5]))", "expect": "(np.array([3.,-1.]), 0.5)"},
            {"call": "(lambda X: fit_linear_regression(X, X @ np.array([1., -2., 0.5]) + 3.0))(np.random.randn(20, 3))", "check": "np.allclose(out[0], [1., -2., 0.5]) and abs(out[1] - 3.0) < 1e-8", "hidden": True},
            {"call": "fit_linear_regression(_LR_X, _LR_y)", "check": "np.allclose(_LR_X.T @ (_LR_y - _LR_X @ out[0] - out[1]), 0, atol=1e-8) and abs(np.sum(_LR_y - _LR_X @ out[0] - out[1])) < 1e-8", "hidden": True},
            {"call": "fit_linear_regression(_LR_X, _LR_y)", "check": "np.shape(out[0]) == (3,) and np.ndim(out[1]) == 0", "hidden": True},
        ],
        "answer": r"""Append a column of ones and solve $\min_\theta \|A\theta - y\|^2$ with $A=[X\ \mathbf 1]$. Optimality: $A^\top(A\theta - y)=0$, i.e. the residual is orthogonal to every column (so residuals also sum to zero because of the ones column).

- `np.linalg.lstsq` (SVD/QR) is preferred over `solve(A.T@A, A.T@y)`: forming $A^\top A$ squares the condition number. Never call `inv`.
- Cost: $O(nd^2 + d^3)$. For huge $d$ or streaming data use GD/SGD or conjugate gradients.
- Equivalent route: center $X$ and $y$, solve for $w$, then $b=\bar y - \bar x^\top w$.
- Rank-deficient $X$: `lstsq` returns the minimum-norm solution, which is also what GD from zero converges to.""",
        "hints": ["Absorb the bias by appending a column of ones.", "The residual must be orthogonal to every column of the augmented design."],
    },
    {
        "id": "ml-linreg-gradient-descent",
        "type": "code",
        "track": "ml",
        "concept": "Linear models",
        "title": "Linear regression by batch gradient descent",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `linreg_gd(X, y, lr, n_iters)` that minimizes

$$L(w,b) = \frac{1}{2n}\sum_{i=1}^n (x_i^\top w + b - y_i)^2$$

with full-batch gradient descent.

- Start from `w = zeros(d)`, `b = 0.0`.
- Each iteration: compute residuals $r = Xw + b - y$ **once**, then update simultaneously
  $w \leftarrow w - \text{lr}\cdot X^\top r / n$, $b \leftarrow b - \text{lr}\cdot \bar r$.
- Return `(w, b)` after exactly `n_iters` iterations (`w` array `(d,)`, `b` float). `n_iters` may be 0.

**Example** (one step, $r=[-1,-2]$, $\nabla_w = -2.5$, $\nabla_b=-1.5$)
```
linreg_gd(np.array([[1.],[2.]]), np.array([1.,2.]), 0.1, 1)  ->  (array([0.25]), 0.15)
```""",
        "starter": "def linreg_gd(X, y, lr, n_iters):\n    import numpy as np\n    pass\n",
        "solution": """def linreg_gd(X, y, lr, n_iters):
    import numpy as np
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    for _ in range(n_iters):
        r = X @ w + b - y
        gw = X.T @ r / n
        gb = r.mean()
        w = w - lr * gw
        b = b - lr * gb
    return w, float(b)
""",
        "tests": [
            {"call": "linreg_gd(np.array([[1.],[2.]]), np.array([1.,2.]), 0.1, 1)", "expect": "(np.array([0.25]), 0.15)"},
            {"call": "linreg_gd(np.array([[1.],[2.]]), np.array([1.,2.]), 0.1, 2)", "expect": "(np.array([0.415]), 0.2475)"},
            {"call": "linreg_gd(np.array([[1.,2.],[3.,4.],[5.,6.]]), np.array([1.,2.,3.]), 0.01, 0)", "expect": "(np.array([0.,0.]), 0.0)", "hidden": True},
            {"call": "(lambda X: linreg_gd(X, X @ np.array([2., -1.]) + 0.5, 0.1, 3000))(np.random.randn(50, 2))", "check": "np.allclose(out[0], [2., -1.], atol=1e-4) and abs(out[1] - 0.5) < 1e-4", "hidden": True},
        ],
        "answer": r"""Gradient of the $\frac{1}{2n}$-scaled MSE is $\nabla_w = X^\top r/n$, $\nabla_b = \bar r$ with $r = Xw+b-y$. Compute $r$ once per iteration so $w$ and $b$ are updated from the same point (a sequential update is a different algorithm).

- Convergence needs $\text{lr} < 2/\lambda_{\max}(A^\top A/n)$ for the augmented design $A$; the rate is governed by the condition number, which is why feature standardization speeds GD up dramatically.
- Cost $O(nd)$ per iteration versus $O(nd^2+d^3)$ for the closed form; GD/SGD wins when $d$ is large or data streams.
- From zero init on an underdetermined problem GD converges to the minimum-norm interpolant (implicit regularization).""",
    },
    {
        "id": "ml-ridge-closed-form",
        "type": "code",
        "track": "ml",
        "concept": "Regularization",
        "title": "Ridge regression with an unpenalized intercept",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `ridge_fit(X, y, lam)` solving

$$\min_{w,b}\ \|y - Xw - b\mathbf 1\|_2^2 + \lambda\|w\|_2^2$$

The intercept $b$ is **not** penalized. Note: no $1/n$ factor.

- `X`: `(n, d)` floats, `y`: `(n,)`, `lam` $\ge 0$.
- Return `(w, b)` with `w` shape `(d,)`, `b` a float. For `lam = 0` you may assume the centered $X$ has full column rank.

**Example** ($x$ centered is $[-1,0,1]$, so $w = 2/(2+1)$)
```
ridge_fit(np.array([[1.],[2.],[3.]]), np.array([1.,2.,3.]), 1.0)  ->  (array([0.6667]), 0.6667)
```""",
        "starter": "def ridge_fit(X, y, lam):\n    import numpy as np\n    pass\n",
        "solution": """def ridge_fit(X, y, lam):
    import numpy as np
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    xm = X.mean(axis=0)
    ym = y.mean()
    Xc = X - xm
    yc = y - ym
    d = X.shape[1]
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(d), Xc.T @ yc)
    b = ym - xm @ w
    return w, float(b)
""",
        "setup": """_rs = np.random.RandomState(5)
_RX = _rs.randn(30, 4) * np.array([1., 3., 0.5, 2.]) + np.array([2., -1., 0., 5.])
_Ry = _RX @ np.array([1., 0.5, -2., 0.3]) + 4.0 + _rs.randn(30)
""",
        "tests": [
            {"call": "ridge_fit(np.array([[1.],[2.],[3.]]), np.array([1.,2.,3.]), 1.0)", "expect": "(np.array([2/3]), 2/3)"},
            {"call": "ridge_fit(np.array([[0.,1.],[1.,0.],[1.,1.],[2.,1.]]), np.array([-0.5,3.5,2.5,5.5]), 0.0)", "expect": "(np.array([3.,-1.]), 0.5)"},
            {"call": "ridge_fit(_RX, _Ry, 2.5)", "check": "np.allclose(_RX.T @ (_Ry - _RX @ out[0] - out[1]), 2.5 * out[0], atol=1e-8) and abs(np.sum(_Ry - _RX @ out[0] - out[1])) < 1e-8", "hidden": True},
            {"call": "ridge_fit(_RX, _Ry, 1e12)", "check": "np.allclose(out[0], 0, atol=1e-8) and abs(out[1] - _Ry.mean()) < 1e-6", "hidden": True},
            {"call": "(lambda a, c: bool(np.allclose(a[0], c[0]) and abs(c[1] - a[1] - 100.0) < 1e-8))(ridge_fit(_RX, _Ry, 3.0), ridge_fit(_RX, _Ry + 100.0, 3.0))", "expect": "True", "hidden": True},
        ],
        "answer": r"""Setting $\partial/\partial b = 0$ gives $b = \bar y - \bar x^\top w$; substituting reduces the problem to ridge on centered data: $w = (X_c^\top X_c + \lambda I)^{-1}X_c^\top y_c$.

- Why not just append a ones column and add $\lambda I$? That penalizes $b$, so predictions would depend on where the origin of $y$ is (shifting $y$ by a constant would not shift predictions by that constant). The hidden test checks this.
- $X_c^\top X_c + \lambda I$ is SPD for $\lambda>0$: use `solve`/Cholesky, never `inv`. For $d \gg n$ use the dual form $w = X_c^\top(X_cX_c^\top+\lambda I)^{-1}y_c$, $O(n^2 d + n^3)$.
- Standardize features first in practice; ridge is not scale-equivariant.
- $\lambda\to\infty$: $w\to 0$, $b\to\bar y$.""",
    },
    {
        "id": "ml-lasso-coordinate-descent",
        "type": "code",
        "track": "ml",
        "concept": "Regularization",
        "title": "Lasso by cyclic coordinate descent",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Implement `lasso_cd(X, y, lam, n_sweeps)` minimizing (no intercept)

$$\frac{1}{2n}\|y - Xw\|_2^2 + \lambda\|w\|_1$$

by cyclic coordinate descent.

- Start at `w = zeros(d)`. One sweep updates $j = 0, 1, \dots, d-1$ in order, each using the latest values of the other coordinates.
- Exact coordinate minimizer: with $z_j = \frac1n\|x_j\|^2$ and $\rho_j = \frac1n x_j^\top\big(y - \sum_{k\ne j} x_k w_k\big)$,
  $w_j \leftarrow S(\rho_j, \lambda)/z_j$, where $S(a,\lambda) = \operatorname{sign}(a)\max(|a|-\lambda, 0)$.
- If a column is all zeros ($z_j = 0$), set $w_j = 0$.
- Return `w` (shape `(d,)`) after `n_sweeps` sweeps. Keep it $O(nd)$ per sweep (maintain the residual).

**Example** ($X = I_2$, so $z_j = 1/2$, $\rho = [1.5, -0.25]$)
```
lasso_cd(np.eye(2), np.array([3., -0.5]), 1.0, 1)  ->  array([1., 0.])
```""",
        "starter": "def lasso_cd(X, y, lam, n_sweeps):\n    import numpy as np\n    pass\n",
        "solution": """def lasso_cd(X, y, lam, n_sweeps):
    import numpy as np
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, d = X.shape
    w = np.zeros(d)
    r = y.copy()
    z = (X ** 2).sum(axis=0) / n
    for _ in range(n_sweeps):
        for j in range(d):
            if z[j] == 0.0:
                w[j] = 0.0
                continue
            rho = X[:, j] @ r / n + z[j] * w[j]
            new = np.sign(rho) * max(abs(rho) - lam, 0.0) / z[j]
            r += X[:, j] * (w[j] - new)
            w[j] = new
    return w
""",
        "setup": """_rs = np.random.RandomState(2)
_LX = _rs.randn(60, 6)
_Ly = _LX @ np.array([2., 0., -1.5, 0., 0., 0.3]) + 0.5 * _rs.randn(60)
""",
        "tests": [
            {"call": "lasso_cd(np.eye(2), np.array([3., -0.5]), 1.0, 1)", "expect": "np.array([1., 0.])"},
            {"call": "lasso_cd(np.array([[1.,2.],[2.,1.],[0.,1.]]), np.array([3.,1.,2.]), 0.2, 1)", "expect": "np.array([0.88, 0.81333333333])"},
            {"call": "lasso_cd(np.array([[1.,2.],[2.,1.],[0.,1.]]), np.array([3.,1.,2.]), 0.2, 2)", "expect": "np.array([0.22933333333, 1.24711111111])", "hidden": True},
            {"call": "lasso_cd(_LX, _Ly, 0.1, 2000)", "check": "np.all(np.abs(_LX.T @ (_Ly - _LX @ out) / 60) <= 0.1 + 1e-6) and np.allclose((_LX.T @ (_Ly - _LX @ out) / 60)[out != 0], 0.1 * np.sign(out[out != 0]), atol=1e-6) and np.sum(out != 0) < 6", "hidden": True},
            {"call": "lasso_cd(_LX, _Ly, 1e6, 3)", "expect": "np.zeros(6)", "hidden": True},
            {"call": "lasso_cd(np.array([[1.,0.],[2.,0.]]), np.array([1.,2.]), 0.0, 5)", "expect": "np.array([1., 0.])", "hidden": True},
        ],
        "answer": r"""The coordinate subproblem is a 1-D quadratic plus $\lambda|w_j|$: $\frac{z_j}{2}w_j^2 - \rho_j w_j + \lambda|w_j|$. Its subgradient condition $0 \in z_j w_j - \rho_j + \lambda\,\partial|w_j|$ gives soft-thresholding $w_j = S(\rho_j,\lambda)/z_j$: exact zero whenever $|\rho_j|\le\lambda$.

- Maintain $r = y - Xw$; then $\rho_j = x_j^\top r/n + z_j w_j$ and after the update $r \mathrel{+}= x_j(w_j^{\text{old}} - w_j^{\text{new}})$: $O(n)$ per coordinate, $O(nd)$ per sweep.
- Converges to the global optimum (convex, separable non-smooth part; Tseng 2001). Check with KKT: $\frac1n x_j^\top r = \lambda\,\mathrm{sign}(w_j)$ if $w_j\neq0$, $|\frac1n x_j^\top r|\le\lambda$ otherwise.
- $\lambda_{\max} = \max_j|x_j^\top y|/n$ zeros everything; glmnet runs a path from $\lambda_{\max}$ down with warm starts and active-set screening.
- Pitfall: forgetting to add back $x_j w_j$ when forming $\rho_j$.""",
        "hints": ["Minimize over one coordinate with the others fixed: it is a 1-D quadratic plus lam*|w_j|.", "Keep the residual r = y - Xw up to date instead of recomputing Xw."],
    },
    {
        "id": "ml-logistic-regression-gd",
        "type": "code",
        "track": "ml",
        "concept": "Linear models",
        "title": "Logistic regression: GD fit and stable predict_proba",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement two functions.

`predict_proba(X, w, b)`: return $\sigma(Xw + b)$ as an array `(n,)`. It must not overflow or produce `nan` for logits like $\pm 1000$.

`logreg_fit(X, y, lr, n_iters)`: minimize the mean binary cross-entropy
$$L = -\frac1n\sum_i \big[y_i\log p_i + (1-y_i)\log(1-p_i)\big],\quad p_i = \sigma(x_i^\top w + b)$$
by full-batch gradient descent from `w = zeros(d)`, `b = 0.0`, updating $w$ and $b$ simultaneously each iteration with step `lr`. Return `(w, b)` (`w` array `(d,)`, `b` float). `y` has entries in $\{0, 1\}$.

**Example** (at zero init all $p_i = 0.5$, so $\nabla_w = \frac12(0.5\cdot1 - 0.5\cdot2) = -0.25$, $\nabla_b = 0$)
```
logreg_fit(np.array([[1.],[2.]]), np.array([0.,1.]), 1.0, 1)  ->  (array([0.25]), 0.0)
predict_proba(np.array([[0.],[1.]]), np.array([2.]), -2.0)   ->  array([0.1192, 0.5])
```""",
        "starter": "def predict_proba(X, w, b):\n    import numpy as np\n    pass\n\n\ndef logreg_fit(X, y, lr, n_iters):\n    import numpy as np\n    pass\n",
        "solution": """def predict_proba(X, w, b):
    import numpy as np
    z = np.asarray(X, dtype=float) @ np.asarray(w, dtype=float) + b
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def logreg_fit(X, y, lr, n_iters):
    import numpy as np
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    for _ in range(n_iters):
        g = predict_proba(X, w, b) - y
        w = w - lr * (X.T @ g) / n
        b = b - lr * g.mean()
    return w, float(b)
""",
        "setup": """_rs = np.random.RandomState(3)
_GX = _rs.randn(60, 2)
_Gy = (_GX @ np.array([1.5, -1.0]) + 0.3 + _rs.randn(60) > 0).astype(float)
""",
        "tests": [
            {"call": "logreg_fit(np.array([[1.],[2.]]), np.array([0.,1.]), 1.0, 1)", "expect": "(np.array([0.25]), 0.0)"},
            {"call": "predict_proba(np.array([[0.],[1.]]), np.array([2.]), -2.0)", "expect": "np.array([0.11920292202211755, 0.5])"},
            {"call": "predict_proba(np.array([[1000.],[-1000.],[0.]]), np.array([1.]), 0.0)", "check": "np.all(np.isfinite(out)) and np.allclose(out, [1., 0., 0.5])", "hidden": True},
            {"call": "logreg_fit(np.array([[1.,0.],[0.,1.],[1.,1.]]), np.array([1.,0.,1.]), 0.5, 2)", "expect": "(np.array([0.3126078330380673, -0.013832964376423507]), 0.14247095214261013)", "hidden": True},
            {"call": "logreg_fit(_GX, _Gy, 1.0, 3000)", "expect": "(np.array([2.7787046, -2.14133496]), 0.11634629)", "tol": 1e-5, "hidden": True},
        ],
        "answer": r"""Gradient: $\nabla_w L = X^\top(p - y)/n$, $\nabla_b L = \overline{p - y}$ (the sigmoid derivative cancels against the log, same as softmax-CE).

- Stable sigmoid: for $z\ge0$ use $1/(1+e^{-z})$, for $z<0$ use $e^{z}/(1+e^{z})$, so `exp` only sees non-positive arguments. For the loss itself use $\log(1+e^{z}) - yz$ via `logaddexp(0, z)`, never `log(sigmoid)`.
- The loss is convex (Hessian $X^\top \mathrm{diag}(p(1-p))X/n \succeq 0$); Newton/IRLS converges in a handful of iterations for small $d$.
- On linearly separable data there is no finite minimizer: $\|w\|\to\infty$ while GD's direction converges to the max-margin separator. Add L2 regularization or early stopping.
- Cost $O(nd)$ per iteration.""",
    },
    {
        "id": "ml-softmax-regression-step",
        "type": "code",
        "track": "ml",
        "concept": "Linear models",
        "title": "Softmax regression: loss and one gradient step",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `softmax_regression_step(W, b, X, y, lr)` for multinomial logistic regression.

- `W`: `(d, K)`, `b`: `(K,)`, `X`: `(n, d)`, `y`: int array `(n,)` with labels in `0..K-1`.
- Logits $Z = XW + b$, $P = \mathrm{softmax}(Z)$ row-wise, loss $L = -\frac1n\sum_i \log P_{i,y_i}$.
- Return `(W_new, b_new, loss)` where `loss` is $L$ at the **input** parameters (a float) and $W_\text{new} = W - \text{lr}\,\nabla_W L$, $b_\text{new} = b - \text{lr}\,\nabla_b L$.
- Must be numerically stable for logits of magnitude 1000.

**Example**
```
softmax_regression_step(np.zeros((2,2)), np.zeros(2), np.eye(2), np.array([0,1]), 1.0)
  ->  (array([[ 0.25, -0.25], [-0.25,  0.25]]), array([0., 0.]), 0.6931...)
```""",
        "starter": "def softmax_regression_step(W, b, X, y, lr):\n    import numpy as np\n    pass\n",
        "solution": """def softmax_regression_step(W, b, X, y, lr):
    import numpy as np
    W = np.asarray(W, dtype=float)
    b = np.asarray(b, dtype=float)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    n = X.shape[0]
    Z = X @ W + b
    Z = Z - Z.max(axis=1, keepdims=True)
    logP = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
    P = np.exp(logP)
    loss = -logP[np.arange(n), y].mean()
    G = P.copy()
    G[np.arange(n), y] -= 1.0
    G /= n
    return W - lr * (X.T @ G), b - lr * G.sum(axis=0), float(loss)
""",
        "setup": """def _sm_loss(W, b, X, y):
    Z = X @ W + b
    Z = Z - Z.max(axis=1, keepdims=True)
    return float(np.mean(np.log(np.exp(Z).sum(axis=1)) - Z[np.arange(len(y)), y]))

def _sm_numgrad(W, b, X, y, h=1e-6):
    gW = np.zeros_like(W)
    for i in range(W.shape[0]):
        for j in range(W.shape[1]):
            E = np.zeros_like(W); E[i, j] = h
            gW[i, j] = (_sm_loss(W + E, b, X, y) - _sm_loss(W - E, b, X, y)) / (2 * h)
    gb = np.zeros_like(b)
    for j in range(b.shape[0]):
        e = np.zeros_like(b); e[j] = h
        gb[j] = (_sm_loss(W, b + e, X, y) - _sm_loss(W, b - e, X, y)) / (2 * h)
    return gW, gb

_rs = np.random.RandomState(4)
_SW = _rs.randn(3, 4)
_Sb = _rs.randn(4)
_SX = _rs.randn(10, 3)
_Sy = _rs.randint(0, 4, 10)
""",
        "tests": [
            {"call": "softmax_regression_step(np.zeros((2,2)), np.zeros(2), np.eye(2), np.array([0,1]), 1.0)", "expect": "(np.array([[0.25,-0.25],[-0.25,0.25]]), np.array([0.,0.]), math.log(2))"},
            {"call": "softmax_regression_step(np.zeros((2,3)), np.zeros(3), np.array([[1.,2.]]), np.array([2]), 0.3)", "expect": "(np.array([[-0.1,-0.1,0.2],[-0.2,-0.2,0.4]]), np.array([-0.1,-0.1,0.2]), math.log(3))"},
            {"call": "softmax_regression_step(np.array([[1000., -1000.]]), np.zeros(2), np.array([[1.]]), np.array([1]), 0.1)", "expect": "(np.array([[999.9, -999.9]]), np.array([-0.1, 0.1]), 2000.0)", "hidden": True},
            {"call": "softmax_regression_step(_SW, _Sb, _SX, _Sy, 0.5)", "check": "np.allclose((_SW - out[0]) / 0.5, _sm_numgrad(_SW, _Sb, _SX, _Sy)[0], atol=1e-6) and np.allclose((_Sb - out[1]) / 0.5, _sm_numgrad(_SW, _Sb, _SX, _Sy)[1], atol=1e-6) and abs(out[2] - _sm_loss(_SW, _Sb, _SX, _Sy)) < 1e-9", "hidden": True},
        ],
        "answer": r"""$\nabla_Z L = (P - Y)/n$ with $Y$ one-hot, so $\nabla_W L = X^\top(P-Y)/n$ and $\nabla_b L = \mathbf 1^\top(P-Y)/n$.

- Stability: subtract the row max before exponentiating and compute $\log P$ as $Z - \mathrm{logsumexp}(Z)$; taking `log(softmax(Z))` gives $\log 0 = -\infty$ for logits like $\pm1000$ (the true loss there is exactly 2000).
- Index the correct-class log-prob with `logP[np.arange(n), y]` instead of building a one-hot matrix when $K$ is large.
- Softmax is over-parameterized (adding a constant vector to every column of $W$ leaves $P$ unchanged), so the unregularized optimum is not unique; L2 fixes it. With $K=2$ it reduces to logistic regression on $w_1 - w_0$.
- Cost $O(ndK)$ per step.""",
    },
    # ------------------------------------------------------------------ Nearest neighbors & Bayes (code)
    {
        "id": "ml-knn-classify",
        "type": "code",
        "track": "ml",
        "concept": "Nearest neighbors & Bayes",
        "title": "k-NN classification with explicit tie rules",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `knn_predict(X_train, y_train, X_test, k)` returning an int array of predicted labels, shape `(m,)`.

- Distance: Euclidean.
- Neighbors: the `k` training points with the smallest distance; **distance ties are broken by lower training index** (a stable sort).
- Vote: majority label among the `k` neighbors. **Vote ties** go to the tied label whose member appears **earliest in the neighbor order** (i.e. the tied class containing the nearest neighbor).
- `1 <= k <= n_train`. Labels are arbitrary ints.

**Example**
```
knn_predict(np.array([[0.],[1.],[2.],[3.]]), np.array([0,0,1,1]), np.array([[0.4],[2.6]]), 3)  ->  array([0, 1])
knn_predict(np.array([[0.],[1.]]), np.array([1,0]), np.array([[0.4]]), 2)                      ->  array([1])   # 1-1 vote tie, nearest is label 1
```""",
        "starter": "def knn_predict(X_train, y_train, X_test, k):\n    import numpy as np\n    pass\n",
        "solution": """def knn_predict(X_train, y_train, X_test, k):
    import numpy as np
    Xtr = np.asarray(X_train, dtype=float)
    Xte = np.asarray(X_test, dtype=float)
    ytr = np.asarray(y_train)
    preds = []
    for x in Xte:
        d2 = ((Xtr - x) ** 2).sum(axis=1)
        nbr = np.argsort(d2, kind="stable")[:k]
        labels = ytr[nbr].tolist()
        counts = {}
        for lab in labels:
            counts[lab] = counts.get(lab, 0) + 1
        top = max(counts.values())
        for lab in labels:
            if counts[lab] == top:
                preds.append(lab)
                break
    return np.array(preds, dtype=int)
""",
        "tests": [
            {"call": "knn_predict(np.array([[0.],[1.],[2.],[3.]]), np.array([0,0,1,1]), np.array([[0.4],[2.6]]), 3)", "expect": "np.array([0, 1])"},
            {"call": "knn_predict(np.array([[0.],[1.]]), np.array([1,0]), np.array([[0.4]]), 2)", "expect": "np.array([1])"},
            {"call": "knn_predict(np.array([[-1.],[1.]]), np.array([5,3]), np.array([[0.]]), 1)", "expect": "np.array([5])", "hidden": True},
            {"call": "knn_predict(np.array([[1.,0.],[0.,2.],[-2.,0.],[0.,-3.],[5.,5.]]), np.array([7,3,7,3,3]), np.array([[0.,0.]]), 4)", "expect": "np.array([7])", "hidden": True},
            {"call": "[int(knn_predict(np.array([[1.,0.],[0.,2.],[-2.,0.],[0.,-3.],[5.,5.]]), np.array([7,3,7,3,3]), np.array([[0.,0.]]), k)[0]) for k in (1, 2, 3, 5)]", "expect": "[7, 7, 7, 3]", "hidden": True},
            {"call": "knn_predict(np.random.randn(15, 3), np.arange(15) % 4, np.random.randn(15, 3), 1)", "check": "out.shape == (15,) and set(out.tolist()) <= {0, 1, 2, 3}", "hidden": True},
        ],
        "answer": r"""Brute force: for each query compute squared distances to all training points ($O(nd)$), take the $k$ smallest with a stable sort (or `argpartition` + sort for $O(n + k\log k)$), then vote.

- Squared distance gives the same ordering as Euclidean and avoids the `sqrt`.
- Tie rules matter for reproducibility: "class of the nearest tied neighbor" is a common, sensible rule (equivalent to falling back to smaller $k$); "smallest label" is arbitrary. Using odd $k$ avoids ties only for 2 classes.
- Total $O(mnd)$; for large $n$ use KD-trees/ball trees (low $d$) or approximate NN (HNSW, IVF-PQ) in high $d$.
- k-NN is scale-sensitive (standardize), suffers from distance concentration in high dimension, and small $k$ = low bias/high variance. 1-NN's asymptotic error is at most twice the Bayes error (Cover–Hart).""",
    },
    {
        "id": "ml-gaussian-naive-bayes",
        "type": "code",
        "track": "ml",
        "concept": "Nearest neighbors & Bayes",
        "title": "Gaussian naive Bayes fit and predict",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `gnb_predict(X_train, y_train, X_test, var_eps=1e-9)` returning predicted labels `(m,)`.

- Classes: the sorted unique values of `y_train` (return the label values, not indices).
- Prior $\pi_c$ = fraction of training rows in class $c$.
- Per class and feature: mean $\mu_{cj}$ and **population** variance $\sigma^2_{cj}$ (divide by $n_c$), then add `var_eps` to every variance.
- Predict $\arg\max_c\ \log\pi_c + \sum_j \log\mathcal N(x_j;\mu_{cj},\sigma^2_{cj})$, computed in log space. **Ties go to the smaller class label.**

**Example** (class 0 at $\{-1,1\}$ has variance 1, class 1 at $\{-3,3\}$ has variance 9)
```
gnb_predict(np.array([[-1.],[1.],[-3.],[3.]]), np.array([0,0,1,1]), np.array([[0.],[2.],[5.]]))  ->  array([0, 1, 1])
```""",
        "starter": "def gnb_predict(X_train, y_train, X_test, var_eps=1e-9):\n    import numpy as np\n    pass\n",
        "solution": """def gnb_predict(X_train, y_train, X_test, var_eps=1e-9):
    import numpy as np
    X = np.asarray(X_train, dtype=float)
    y = np.asarray(y_train)
    Xt = np.asarray(X_test, dtype=float)
    classes = np.unique(y)
    scores = []
    for c in classes:
        Xc = X[y == c]
        mu = Xc.mean(axis=0)
        var = Xc.var(axis=0) + var_eps
        ll = -0.5 * np.log(2 * np.pi * var).sum() - (((Xt - mu) ** 2) / (2 * var)).sum(axis=1)
        scores.append(np.log(len(Xc) / len(X)) + ll)
    S = np.stack(scores, axis=1)
    return classes[np.argmax(S, axis=1)]
""",
        "setup": """_rs = np.random.RandomState(11)
_NXtr = np.round(_rs.randn(30, 3) * 2, 2)
_Nytr = _rs.randint(0, 3, 30)
_NXte = np.round(_rs.randn(8, 3) * 2, 2)
_NXtr[_Nytr == 1] += 1.5
_NXtr[_Nytr == 2] -= 1.0
""",
        "tests": [
            {"call": "gnb_predict(np.array([[-1.],[1.],[-3.],[3.]]), np.array([0,0,1,1]), np.array([[0.],[2.],[5.]]))", "expect": "np.array([0, 1, 1])"},
            {"call": "gnb_predict(np.array([[0.],[2.],[10.],[12.]]), np.array([0,0,1,1]), np.array([[6.],[1.],[11.5]]))", "expect": "np.array([0, 0, 1])"},
            {"call": "gnb_predict(np.array([[0.],[2.],[10.],[12.],[10.],[12.]]), np.array([3,3,7,7,7,7]), np.array([[5.9],[6.0]]))", "expect": "np.array([3, 7])", "hidden": True},
            {"call": "gnb_predict(_NXtr, _Nytr, _NXte)", "expect": "np.array([2, 1, 1, 2, 2, 1, 2, 2])", "hidden": True},
            {"call": "gnb_predict(np.array([[0.,5.],[0.,7.],[1.,5.],[1.,7.]]), np.array([0,0,1,1]), np.array([[0.,6.],[1.,6.]]))", "check": "np.all(np.isfinite(out)) and out.tolist() == [0, 1]", "hidden": True},
        ],
        "answer": r"""Naive Bayes assumes features are conditionally independent given the class, so the class-conditional log-density is a sum of 1-D Gaussian log-densities. Fit is closed form (counts, means, variances): $O(nd)$; prediction $O(mdK)$.

- Work in log space: products of many densities underflow.
- `var_eps` prevents division by zero when a feature is constant within a class (the last hidden test: feature 0 is constant per class, so it decides the label with a near-zero variance).
- With equal variances the prior shifts the boundary: for classes with means 1 and 11 (variance 1) the log-likelihood gap is $60-10x$, so a 2:1 prior for the right class moves the boundary from 6 to $6-\ln 2/10\approx5.93$.
- Per-class variances give quadratic boundaries; with a shared variance the log-odds are linear (a diagonal LDA). NB's probabilities are badly calibrated when features are correlated (evidence is double counted), even when its argmax is fine.""",
    },
    # ------------------------------------------------------------------ Clustering & latent variables (code)
    {
        "id": "ml-kmeans-lloyd",
        "type": "code",
        "track": "ml",
        "concept": "Clustering & latent variables",
        "title": "k-means (Lloyd) from given centroids",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `kmeans(X, init_centroids, n_iters)` returning `(centroids, labels)`.

- `X`: `(n, d)`, `init_centroids`: `(k, d)` floats. Do not modify the input array.
- One iteration = **assign** each point to the nearest centroid (squared Euclidean; ties go to the **lowest centroid index**), then **update** each centroid to the mean of its assigned points. A centroid with no assigned points **keeps its previous value**.
- Run exactly `n_iters` iterations. `labels` (int array `(n,)`) is the assignment of every point to the **final** centroids.

**Example** (after one iteration $c_0 = 0$, $c_1 = (1+10+11)/3$)
```
kmeans(np.array([[0.],[1.],[10.],[11.]]), np.array([[0.],[1.]]), 1)
  ->  (array([[0.], [7.3333]]), array([0, 0, 1, 1]))
```""",
        "starter": "def kmeans(X, init_centroids, n_iters):\n    import numpy as np\n    pass\n",
        "solution": """def kmeans(X, init_centroids, n_iters):
    import numpy as np
    X = np.asarray(X, dtype=float)
    C = np.array(init_centroids, dtype=float)

    def assign(C):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        return np.argmin(d, axis=1)

    for _ in range(n_iters):
        lab = assign(C)
        for j in range(C.shape[0]):
            m = lab == j
            if m.any():
                C[j] = X[m].mean(axis=0)
    return C, assign(C)
""",
        "tests": [
            {"call": "kmeans(np.array([[0.],[1.],[10.],[11.]]), np.array([[0.],[1.]]), 1)", "expect": "(np.array([[0.],[22/3]]), np.array([0,0,1,1]))"},
            {"call": "kmeans(np.array([[0.],[1.],[10.],[11.]]), np.array([[0.],[1.]]), 2)", "expect": "(np.array([[0.5],[10.5]]), np.array([0,0,1,1]))"},
            {"call": "kmeans(np.array([[0.],[1.]]), np.array([[0.],[50.],[1.]]), 3)", "expect": "(np.array([[0.],[50.],[1.]]), np.array([0,2]))", "hidden": True},
            {"call": "kmeans(np.array([[1.]]), np.array([[0.],[2.]]), 1)", "expect": "(np.array([[1.],[2.]]), np.array([0]))", "hidden": True},
            {"call": "kmeans(np.array([[0.,0.],[0.,1.],[1.,0.],[5.,5.],[5.,6.],[6.,5.],[9.,0.]]), np.array([[0.,0.],[5.,5.]]), 10)", "expect": "(np.array([[1/3,1/3],[6.25,4.]]), np.array([0,0,0,1,1,1,1]))", "hidden": True},
            {"call": "(lambda C0: (kmeans(np.array([[0.],[4.]]), C0, 2), C0))(np.array([[1.],[3.]]))", "check": "np.allclose(out[1], [[1.],[3.]]) and np.allclose(out[0][0], [[0.],[4.]])", "hidden": True},
        ],
        "answer": r"""Lloyd's algorithm alternates two exact block minimizations of $J = \sum_i\|x_i - \mu_{c(i)}\|^2$: the assignment step minimizes over labels, the mean step over centroids. So $J$ never increases and the algorithm stops at a fixed point (local optimum) in finitely many steps.

- Vectorize distances with broadcasting `((X[:,None]-C[None])**2).sum(-1)` ($O(nkd)$ memory) or $\|x\|^2 - 2x^\top c + \|c\|^2$ (faster, small cancellation error).
- `np.argmin` returns the first minimum, giving the lowest-index tie rule.
- Empty clusters: keeping the old centroid is one convention; sklearn instead relocates it to the point farthest from its centroid.
- Copy the initial centroids (`np.array(..., dtype=float)`): updating the caller's array in place is a classic bug (last hidden test).
- Quality depends heavily on init: use k-means++ and several restarts.""",
    },
    {
        "id": "ml-gmm-em-step",
        "type": "code",
        "track": "ml",
        "concept": "Clustering & latent variables",
        "title": "One EM step for a 1-D Gaussian mixture",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `gmm_em_step(x, pi, mu, var)` for a $K$-component 1-D Gaussian mixture.

- `x`: `(n,)`; `pi`, `mu`, `var`: `(K,)` with mixing weights, means and variances.
- **E-step:** responsibilities $r_{ik} \propto \pi_k\,\mathcal N(x_i;\mu_k,\sigma^2_k)$, normalized over $k$. Compute in log space (log-sum-exp) so points far from every component do not give `0/0`.
- **M-step:** $N_k=\sum_i r_{ik}$, $\pi_k = N_k/n$, $\mu_k=\sum_i r_{ik}x_i/N_k$, $\sigma^2_k=\sum_i r_{ik}(x_i-\mu_k^{\text{new}})^2/N_k$ (no variance floor).
- Return `(pi_new, mu_new, var_new, loglik)` where `loglik` $=\sum_i\log\sum_k\pi_k\mathcal N(x_i;\mu_k,\sigma^2_k)$ is the log-likelihood under the **input** parameters (a float).

**Example** (one component: the M-step is just the sample mean and population variance)
```
gmm_em_step(np.array([1.,2.,3.,6.]), np.array([1.]), np.array([0.]), np.array([1.]))
  ->  (array([1.]), array([3.]), array([3.5]), -28.6758)
```""",
        "starter": "def gmm_em_step(x, pi, mu, var):\n    import numpy as np\n    pass\n",
        "solution": """def gmm_em_step(x, pi, mu, var):
    import numpy as np
    x = np.asarray(x, dtype=float)
    pi = np.asarray(pi, dtype=float)
    mu = np.asarray(mu, dtype=float)
    var = np.asarray(var, dtype=float)
    logp = (np.log(pi)[None, :] - 0.5 * np.log(2 * np.pi * var)[None, :]
            - (x[:, None] - mu[None, :]) ** 2 / (2 * var[None, :]))
    m = logp.max(axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(logp - m).sum(axis=1))
    R = np.exp(logp - lse[:, None])
    Nk = R.sum(axis=0)
    pi_new = Nk / len(x)
    mu_new = (R * x[:, None]).sum(axis=0) / Nk
    var_new = (R * (x[:, None] - mu_new[None, :]) ** 2).sum(axis=0) / Nk
    return pi_new, mu_new, var_new, float(lse.sum())
""",
        "setup": """_rs = np.random.RandomState(9)
_Gx = np.concatenate([_rs.randn(40) * 0.7 - 2.0, _rs.randn(60) * 1.2 + 1.5])
""",
        "tests": [
            {"call": "gmm_em_step(np.array([1.,2.,3.,6.]), np.array([1.]), np.array([0.]), np.array([1.]))", "expect": "(np.array([1.]), np.array([3.]), np.array([3.5]), -2*math.log(2*math.pi) - 25.0)"},
            {"call": "gmm_em_step(np.array([-1.,1.]), np.array([.5,.5]), np.array([-1.,1.]), np.array([1.,1.]))", "expect": "(np.array([0.5,0.5]), np.array([-math.tanh(1), math.tanh(1)]), np.array([1 - math.tanh(1)**2] * 2), 2*math.log(0.5*(1 + math.exp(-2))/math.sqrt(2*math.pi)))"},
            {"call": "gmm_em_step(np.array([-2.1,-1.7,-0.4,0.3,1.2,2.5,3.1,3.3]), np.array([0.3,0.3,0.4]), np.array([-2.,0.,3.]), np.array([0.5,1.,0.8]))", "expect": "(np.array([0.23573526559892108, 0.35638566516874187, 0.407879069232337]), np.array([-1.815863997560469, 0.17014844074197466, 2.800890760772115]), np.array([0.17579596314079105, 0.7841447307876227, 0.39024276639932737]), -15.494240681181374)", "hidden": True},
            {"call": "gmm_em_step(np.array([100., -100.]), np.array([.5,.5]), np.array([0.,1.]), np.array([1.,1.]))", "check": "all(np.all(np.isfinite(a)) for a in out[:3]) and np.isfinite(out[3]) and np.allclose(out[1], [-100., 100.]) and np.allclose(out[0], [0.5, 0.5])", "hidden": True},
            {"call": "(lambda a: gmm_em_step(_Gx, *a[:3])[3] >= a[3] - 1e-9)(gmm_em_step(_Gx, np.array([0.3, 0.3, 0.4]), np.array([-1., 0., 1.]), np.array([1., 1., 1.])))", "expect": "True", "hidden": True},
        ],
        "answer": r"""E-step computes the posterior over the latent component; M-step is a weighted MLE with soft counts $N_k$. Note the variance update uses the **new** mean.

- Log space: $\log r_{ik} = \ell_{ik} - \mathrm{logsumexp}_k\,\ell_{ik}$ with $\ell_{ik} = \log\pi_k + \log\mathcal N(x_i;\mu_k,\sigma_k^2)$. The same log-sum-exp gives the log-likelihood for free.
- EM never decreases the log-likelihood (hidden test checks it): the E-step makes the ELBO tight, the M-step raises it.
- Degeneracy: if a component collapses onto one point, $\sigma_k^2\to0$ and the likelihood $\to\infty$. Real implementations add a variance floor or a prior (MAP-EM) and use several restarts (often k-means init).
- Cost $O(nK)$ per step; in $d$ dims, $O(nKd^2)$ plus covariance factorizations.""",
    },
    {
        "id": "ml-hmm-viterbi",
        "type": "code",
        "track": "ml",
        "concept": "Clustering & latent variables",
        "title": "HMM: Viterbi path and forward log-likelihood",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""A discrete hidden Markov model has $K$ states and $M$ symbols: initial distribution $\pi$, transitions $A_{ij}=P(z_{t+1}=j\mid z_t=i)$ and emissions $B_{ik}=P(o_t=k\mid z_t=i)$, all strictly positive.

Implement `hmm_decode(log_pi, log_A, log_B, obs)` returning `(path, path_logp, loglik)`:

- `log_pi` `(K,)`, `log_A` `(K, K)`, `log_B` `(K, M)` are natural logs; `obs` is a list of $T\ge1$ ints in `0..M-1`.
- `path`: the most likely state sequence $\arg\max_z p(z, o)$ as a list of $T$ ints (Viterbi). You may assume it is unique.
- `path_logp`: $\log p(\text{path}, o)$ as a float.
- `loglik`: $\log p(o) = \log\sum_z p(z, o)$ as a float (forward algorithm).
- Work in log space: sequences can be thousands of steps long. Cost $O(TK^2)$.

**Example** (greedy per-step decoding would start in state 0, but the best path is 1,1)
```
hmm_decode(np.log([.5,.5]), np.log([[.9,.1],[.2,.8]]), np.log([[.8,.2],[.3,.7]]), [0, 1])
  ->  ([1, 1], log 0.084, log 0.19)
```""",
        "starter": "def hmm_decode(log_pi, log_A, log_B, obs):\n    import numpy as np\n    pass\n",
        "solution": """def hmm_decode(log_pi, log_A, log_B, obs):
    import numpy as np
    log_pi = np.asarray(log_pi, dtype=float)
    log_A = np.asarray(log_A, dtype=float)
    log_B = np.asarray(log_B, dtype=float)
    obs = [int(o) for o in obs]
    T, K = len(obs), len(log_pi)
    delta = log_pi + log_B[:, obs[0]]
    alpha = delta.copy()
    back = np.zeros((T, K), dtype=int)
    for t in range(1, T):
        s = delta[:, None] + log_A
        back[t] = np.argmax(s, axis=0)
        delta = s[back[t], np.arange(K)] + log_B[:, obs[t]]
        a = alpha[:, None] + log_A
        m = a.max(axis=0)
        alpha = m + np.log(np.exp(a - m).sum(axis=0)) + log_B[:, obs[t]]
    last = int(np.argmax(delta))
    path = [last]
    for t in range(T - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    path.reverse()
    m = alpha.max()
    return path, float(delta[last]), float(m + np.log(np.exp(alpha - m).sum()))
""",
        "setup": """def _hmm_brute(pi, A, B, obs):
    K = len(pi)
    best, bp, tot = -1.0, None, 0.0
    for z in itertools.product(range(K), repeat=len(obs)):
        p = pi[z[0]] * B[z[0], obs[0]]
        for t in range(1, len(obs)):
            p *= A[z[t - 1], z[t]] * B[z[t], obs[t]]
        tot += p
        if p > best:
            best, bp = p, list(z)
    return bp, math.log(best), math.log(tot)

def _path_logp(lpi, lA, lB, obs, z):
    s = lpi[z[0]] + lB[z[0], obs[0]]
    for t in range(1, len(obs)):
        s += lA[z[t - 1], z[t]] + lB[z[t], obs[t]]
    return float(s)

_rs = np.random.RandomState(41)
_Hpi = _rs.dirichlet(np.ones(3))
_HA = _rs.dirichlet(np.ones(3), size=3)
_HB = _rs.dirichlet(np.ones(4), size=3)
_Hobs = [int(o) for o in _rs.randint(0, 4, 7)]
_Hpi2 = np.array([0.7, 0.2, 0.1])
_HA2 = np.array([[0.6, 0.3, 0.1], [0.05, 0.15, 0.8], [0.5, 0.05, 0.45]])
_HB2 = np.array([[0.7, 0.3], [0.4, 0.6], [0.1, 0.9]])
_Hobs2 = [0, 1, 1, 0, 1, 1]
_Lobs = [int(o) for o in _rs.randint(0, 4, 600)]
""",
        "tests": [
            {"call": "hmm_decode(np.log([.5,.5]), np.log([[.9,.1],[.2,.8]]), np.log([[.8,.2],[.3,.7]]), [0, 1])", "expect": "([1, 1], math.log(0.084), math.log(0.19))"},
            {"call": "hmm_decode(np.log([.6,.4]), np.log([[.5,.5],[.5,.5]]), np.log([[.1,.9],[.8,.2]]), [0])", "expect": "([1], math.log(0.32), math.log(0.38))"},
            {"call": "hmm_decode(np.log(_Hpi), np.log(_HA), np.log(_HB), _Hobs)", "check": "(lambda b: list(out[0]) == b[0] and abs(out[1] - b[1]) < 1e-9 and abs(out[2] - b[2]) < 1e-9)(_hmm_brute(_Hpi, _HA, _HB, _Hobs))", "hidden": True},
            {"call": "hmm_decode(np.log(_Hpi2), np.log(_HA2), np.log(_HB2), _Hobs2)", "check": "(lambda b: list(out[0]) == b[0] and abs(out[1] - b[1]) < 1e-9 and abs(out[2] - b[2]) < 1e-9)(_hmm_brute(_Hpi2, _HA2, _HB2, _Hobs2))", "hidden": True},
            {"call": "hmm_decode(np.log(_Hpi), np.log(_HA), np.log(_HB), _Lobs)", "check": "len(out[0]) == 600 and math.isfinite(out[1]) and math.isfinite(out[2]) and out[1] < out[2] < 0 and abs(out[1] - _path_logp(np.log(_Hpi), np.log(_HA), np.log(_HB), _Lobs, out[0])) < 1e-6", "hidden": True},
        ],
        "answer": r"""Both algorithms are the same dynamic program over the trellis; Viterbi uses max where the forward algorithm uses sum.

- Forward: $\alpha_1(j)=\pi_jB_{j,o_1}$, $\alpha_{t+1}(j) = B_{j,o_{t+1}}\sum_i\alpha_t(i)A_{ij}$, $p(o)=\sum_j\alpha_T(j)$. In logs the sum is a log-sum-exp.
- Viterbi: $\delta_{t+1}(j)=\log B_{j,o_{t+1}}+\max_i[\delta_t(i)+\log A_{ij}]$, store the argmax $i$ as a backpointer, then trace back from $\arg\max_j\delta_T(j)$.
- Cost $O(TK^2)$ time instead of $K^T$ paths; $O(TK)$ memory for backpointers. Probabilities underflow after a few hundred steps, so stay in log space (or rescale $\alpha$ each step, which also yields $\log p(o)$ as the sum of log scale factors).
- Viterbi (best joint path) differs from posterior (max-marginal) decoding, which takes $\arg\max_j p(z_t=j\mid o)$ from forward-backward. In the example the marginals pick states $(0, 1)$, a path with probability only $0.028$, while Viterbi picks $(1,1)$ with $0.084$. Max-marginal paths can even be impossible when some $A_{ij}=0$.
- Training: Baum–Welch is EM. The E-step runs forward-backward to get state and transition posteriors, the M-step renormalizes expected counts. The same trellis DP appears in CTC, CRFs and speech decoding.
- Pitfalls: indexing $A$ as to-from instead of from-to, or using max in the forward pass.""",
        "hints": ["delta_t(j) = best log-prob of any path ending in state j at time t.", "Replace max by log-sum-exp to get the forward algorithm."],
        "source": "https://web.stanford.edu/~jurafsky/slp3/A.pdf",
        "links": [{"label": "Jurafsky & Martin, SLP3 Appendix A: HMMs", "url": "https://web.stanford.edu/~jurafsky/slp3/A.pdf"}],
    },
    # ------------------------------------------------------------------ Dimensionality reduction (code)
    {
        "id": "ml-pca-svd",
        "type": "code",
        "track": "ml",
        "concept": "Dimensionality reduction",
        "title": "PCA via SVD with a sign convention",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `pca(X, k)` returning `(components, explained_variance, Z)`.

- Center `X` (`(n, d)`) by its column means; take the SVD of the centered matrix.
- `components`: `(k, d)`, the top-`k` right singular vectors as rows (unit norm, decreasing singular value).
- **Sign convention:** flip each component so that its entry with the largest absolute value is **positive** (if several entries tie, use the first index, as `np.argmax` does).
- `explained_variance`: `(k,)`, $s_j^2/(n-1)$ (sample variance along each component).
- `Z`: `(n, k)` scores, the centered data projected on the (sign-fixed) components.

**Example**
```
pca(np.array([[1.,1.],[2.,2.],[3.,3.]]), 1)
  ->  (array([[0.7071, 0.7071]]), array([2.]), array([[-1.4142], [0.], [1.4142]]))
```""",
        "starter": "def pca(X, k):\n    import numpy as np\n    pass\n",
        "solution": """def pca(X, k):
    import numpy as np
    X = np.asarray(X, dtype=float)
    Xc = X - X.mean(axis=0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    comps = Vt[:k].copy()
    for i in range(k):
        j = np.argmax(np.abs(comps[i]))
        if comps[i, j] < 0:
            comps[i] = -comps[i]
    ev = S[:k] ** 2 / (X.shape[0] - 1)
    Z = Xc @ comps.T
    return comps, ev, Z
""",
        "setup": """_rs = np.random.RandomState(6)
_PX = _rs.randn(50, 5) @ _rs.randn(5, 5) + np.array([1., -2., 3., 0., 5.])
""",
        "tests": [
            {"call": "pca(np.array([[1.,1.],[2.,2.],[3.,3.]]), 1)", "expect": "(np.array([[2**-0.5, 2**-0.5]]), np.array([2.]), np.array([[-2**0.5],[0.],[2**0.5]]))"},
            {"call": "pca(np.array([[2.,0.],[-2.,0.],[0.,1.],[0.,-1.]]), 2)", "expect": "(np.array([[1.,0.],[0.,1.]]), np.array([8/3, 2/3]), np.array([[2.,0.],[-2.,0.],[0.,1.],[0.,-1.]]))"},
            {"call": "pca(np.array([[0.,-3.],[0.,3.],[1.,0.],[-1.,0.]]), 2)", "expect": "(np.array([[0.,1.],[1.,0.]]), np.array([6., 2/3]), np.array([[-3.,0.],[3.,0.],[0.,1.],[0.,-1.]]))", "hidden": True},
            {"call": "pca(_PX, 3)", "check": "np.allclose(out[1], np.sort(np.linalg.eigvalsh(np.cov(_PX.T)))[::-1][:3]) and np.allclose(out[0] @ out[0].T, np.eye(3)) and all(r[np.argmax(np.abs(r))] > 0 for r in out[0])", "hidden": True},
            {"call": "pca(_PX, 3)", "check": "out[2].shape == (50, 3) and np.allclose(out[2], (_PX - _PX.mean(0)) @ out[0].T) and np.allclose(out[2].var(axis=0, ddof=1), out[1])", "hidden": True},
        ],
        "answer": r"""With centered $X_c = USV^\top$, the covariance is $V\,\frac{S^2}{n-1}V^\top$: right singular vectors are the principal directions, eigenvalues are $s_j^2/(n-1)$, and scores are $X_cV_k = U_kS_k$.

- SVD of $X_c$ is preferred to `eigh(X_c.T @ X_c)`: forming the Gram matrix squares the condition number and loses small components.
- Singular vectors are only defined up to sign (and up to rotation within repeated singular values), so outputs need a convention for reproducibility; sklearn uses a similar max-abs-positive rule (`svd_flip`).
- Forgetting to center makes the first component point at the mean.
- Cost $O(nd\min(n,d))$; for top-$k$ on big data use randomized SVD or Lanczos.
- $n-1$ vs $n$ only rescales variances; directions are unchanged.""",
    },
    # ------------------------------------------------------------------ Decision trees and ensembles (code)
    {
        "id": "ml-decision-stump-split",
        "type": "code",
        "track": "ml",
        "concept": "Decision trees",
        "title": "Best split threshold with Gini or entropy",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `best_split(x, y, criterion="gini")` for one numeric feature, returning `(threshold, impurity)`.

- `x`: float `(n,)` (not necessarily sorted), `y`: int class labels `(n,)` (any number of classes).
- Candidate thresholds: midpoints between consecutive **distinct** sorted values of `x`. A split sends `x <= t` left and `x > t` right.
- Score = weighted child impurity $\frac{n_L}{n}I(L) + \frac{n_R}{n}I(R)$ with Gini $I = 1-\sum_c p_c^2$ or entropy $I = -\sum_c p_c\log_2 p_c$ (`criterion="entropy"`).
- Return the threshold with the minimum score and that score. **Ties** (scores within `1e-12`) go to the **smallest threshold**.
- If `x` has fewer than 2 distinct values, return `(None, I(y))`.

**Example**
```
best_split(np.array([1.,2.,3.,4.]), np.array([0,1,1,0]))  ->  (1.5, 0.3333)   # 1.5 and 3.5 tie at 1/3
```""",
        "starter": "def best_split(x, y, criterion=\"gini\"):\n    import numpy as np\n    pass\n",
        "solution": """def best_split(x, y, criterion="gini"):
    import numpy as np
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    classes = np.unique(y)

    def impurity(lab):
        if len(lab) == 0:
            return 0.0
        p = np.array([(lab == c).mean() for c in classes])
        p = p[p > 0]
        if criterion == "gini":
            return float(1.0 - (p ** 2).sum())
        return float(-(p * np.log2(p)).sum())

    xs = np.unique(x)
    if len(xs) < 2:
        return None, impurity(y)
    n = len(y)
    best_t, best_v = None, np.inf
    for a, b in zip(xs[:-1], xs[1:]):
        t = (a + b) / 2
        L = y[x <= t]
        R = y[x > t]
        v = len(L) / n * impurity(L) + len(R) / n * impurity(R)
        if v < best_v - 1e-12:
            best_t, best_v = float(t), v
    return best_t, float(best_v)
""",
        "tests": [
            {"call": "best_split(np.array([1.,2.,3.,4.]), np.array([0,0,1,1]))", "expect": "(2.5, 0.0)"},
            {"call": "best_split(np.array([1.,2.,3.,4.]), np.array([0,1,1,0]))", "expect": "(1.5, 1/3)"},
            {"call": "best_split(np.array([1.,2.,3.,4.,5.,6.]), np.array([0,0,1,0,1,1]), 'entropy')", "expect": "(2.5, (2/3)*(-(0.25*math.log2(0.25) + 0.75*math.log2(0.75))))", "hidden": True},
            {"call": "best_split(np.array([1.,2.,3.,4.,5.,6.]), np.array([0,0,1,0,1,1]))", "expect": "(2.5, 0.25)", "hidden": True},
            {"call": "best_split(np.array([5.,1.,4.,2.,3.,6.]), np.array([2,0,2,0,1,1]))", "expect": "(2.5, 1/3)", "hidden": True},
            {"call": "best_split(np.array([3.,3.,3.,3.]), np.array([0,1,0,1]))", "expect": "(None, 0.5)", "hidden": True},
        ],
        "answer": r"""Sort once, then sweep thresholds left to right while moving one point at a time from the right child to the left, updating class counts: $O(n\log n + nK)$ per feature. The reference loops naively ($O(n^2)$) for clarity.

- Only midpoints between distinct values matter: any threshold in the same gap gives the same partition.
- Gini vs entropy: both concave, zero on pure nodes, and almost always pick the same split; Gini is cheaper (no logs), entropy slightly favors balanced splits. Misclassification rate is a poor splitting criterion: it is not strictly concave, so a split that clearly purifies the children can show zero decrease.
- Impurity decrease is biased toward features with many distinct values; trees control this with depth, min-samples-leaf and cost-complexity pruning.
- Floating ties: two splits with equal counts can differ in the last bit, so compare with a tolerance.""",
    },
    {
        "id": "ml-xgboost-split-gain",
        "type": "code",
        "track": "ml",
        "concept": "Decision trees",
        "title": "XGBoost split gain and leaf weights",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Gradient-boosted trees with a second-order loss approximation score a leaf holding examples $I$ by $G=\sum_{i\in I}g_i$, $H=\sum_{i\in I}h_i$ (first and second derivatives of the loss at the current predictions). The optimal leaf weight is $w^*=-G/(H+\lambda)$ and splitting a node into $L, R$ has gain
$$\text{gain} = \tfrac12\Big[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\Big]-\gamma.$$

Implement `xgb_best_split(x, g, h, lam, gamma)` for one numeric feature, returning `(threshold, gain, w_left, w_right)` (floats, threshold may be `None`).

- `x`, `g`, `h`: `(n,)` floats, $h_i > 0$; `x` is unsorted and may repeat.
- Candidate thresholds: midpoints between consecutive **distinct** sorted `x` values; left is `x <= t`.
- Return the candidate with the largest gain, ties (within `1e-12`) to the **smallest** threshold, with its two leaf weights.
- A split is accepted only if its gain is $> 10^{-12}$. Otherwise (or if `x` has one distinct value) return `(None, 0.0, w, w)` with $w = -G/(H+\lambda)$ of the whole node.

**Example** (squared loss at $F=0$: $g = -y$, $h=1$; $y=[1,1,3,3]$)
```
xgb_best_split(np.array([1.,2.,3.,4.]), np.array([-1.,-1.,-3.,-3.]), np.ones(4), 1.0, 0.0)
  ->  (2.5, 0.26667, 0.66667, 2.0)          # gain = 4/15; leaves shrink 1 and 3 toward 0
xgb_best_split(np.array([1.,2.,3.,4.]), np.array([-1.,-1.,-3.,-3.]), np.ones(4), 1.0, 0.5)
  ->  (None, 0.0, 1.6, 1.6)
```""",
        "starter": "def xgb_best_split(x, g, h, lam, gamma):\n    import numpy as np\n    pass\n",
        "solution": """def xgb_best_split(x, g, h, lam, gamma):
    import numpy as np
    x = np.asarray(x, dtype=float)
    g = np.asarray(g, dtype=float)
    h = np.asarray(h, dtype=float)
    G, H = g.sum(), h.sum()
    w_root = -G / (H + lam)
    xs = np.unique(x)
    best_t, best_gain, best_w = None, 0.0, (w_root, w_root)
    for a, b in zip(xs[:-1], xs[1:]):
        t = (a + b) / 2
        m = x <= t
        GL, HL = g[m].sum(), h[m].sum()
        GR, HR = G - GL, H - HL
        gain = 0.5 * (GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam) - G ** 2 / (H + lam)) - gamma
        if gain > best_gain + 1e-12:
            best_t, best_gain, best_w = float(t), gain, (-GL / (HL + lam), -GR / (HR + lam))
    return best_t, float(best_gain), float(best_w[0]), float(best_w[1])
""",
        "setup": """def _leaf_opt(g, h, lam):
    # minimize sum(g) w + 0.5 (sum(h) + lam) w^2 by ternary search (independent of the closed form)
    f = lambda w: g.sum() * w + 0.5 * (h.sum() + lam) * w * w
    lo, hi = -1e3, 1e3
    for _ in range(300):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if f(m1) < f(m2):
            hi = m2
        else:
            lo = m1
    w = (lo + hi) / 2
    return w, f(w)

def _xgb_brute(x, g, h, lam, gamma):
    root = _leaf_opt(g, h, lam)[1]
    xs = sorted(set(x.tolist()))
    best = (None, 0.0, None, None)
    for a, b in zip(xs[:-1], xs[1:]):
        t = (a + b) / 2
        m = x <= t
        (wl, ol), (wr, orr) = _leaf_opt(g[m], h[m], lam), _leaf_opt(g[~m], h[~m], lam)
        gain = root - ol - orr - gamma
        if gain > best[1] + 1e-9:
            best = (t, gain, wl, wr)
    return best

def _sse_split(x, r):
    xs = sorted(set(x.tolist()))
    best = (None, np.inf)
    for a, b in zip(xs[:-1], xs[1:]):
        t = (a + b) / 2
        m = x <= t
        s = ((r[m] - r[m].mean()) ** 2).sum() + ((r[~m] - r[~m].mean()) ** 2).sum()
        if s < best[1] - 1e-12:
            best = (t, s)
    return best

_rs = np.random.RandomState(51)
_Xx = np.round(_rs.randn(40), 1)
_Xy = (_Xx + 0.7 * _rs.randn(40) > 0.2).astype(float)
_Xp = np.full(40, 0.5)
_Xg = _Xp - _Xy
_Xh = _Xp * (1 - _Xp)
_Rx = np.round(_rs.rand(30) * 10, 0)
_Rr = np.sin(_Rx) + 0.3 * _rs.randn(30)
""",
        "tests": [
            {"call": "xgb_best_split(np.array([1.,2.,3.,4.]), np.array([-1.,-1.,-3.,-3.]), np.ones(4), 1.0, 0.0)", "expect": "(2.5, 4/15, 2/3, 2.0)"},
            {"call": "xgb_best_split(np.array([1.,2.,3.,4.]), np.array([-1.,-1.,-3.,-3.]), np.ones(4), 1.0, 0.5)", "expect": "(None, 0.0, 1.6, 1.6)"},
            {"call": "xgb_best_split(_Xx, _Xg, _Xh, 1.0, 0.1)", "check": "(lambda b: out[0] == b[0] and abs(out[1] - b[1]) < 1e-6 and abs(out[2] - b[2]) < 1e-6 and abs(out[3] - b[3]) < 1e-6)(_xgb_brute(_Xx, _Xg, _Xh, 1.0, 0.1))", "hidden": True},
            {"call": "xgb_best_split(_Rx, -_Rr, np.ones(30), 0.0, 0.0)", "check": "(lambda b: out[0] == b[0] and abs(out[1] - 0.5 * (((_Rr - _Rr.mean()) ** 2).sum() - b[1])) < 1e-9)(_sse_split(_Rx, _Rr))", "hidden": True},
            {"call": "xgb_best_split(np.array([3.,1.,2.,3.,1.]), np.array([0.5,-1.,0.2,0.4,-0.8]), np.array([1.,2.,1.,1.,2.]), 2.0, 0.0)", "check": "(lambda b: out[0] == b[0] and abs(out[1] - b[1]) < 1e-6)(_xgb_brute(np.array([3.,1.,2.,3.,1.]), np.array([0.5,-1.,0.2,0.4,-0.8]), np.array([1.,2.,1.,1.,2.]), 2.0, 0.0))", "hidden": True},
            {"call": "xgb_best_split(np.array([2.,2.,2.]), np.array([1.,-2.,4.]), np.array([1.,1.,1.]), 1.0, 0.0)", "expect": "(None, 0.0, -0.75, -0.75)", "hidden": True},
        ],
        "answer": r"""Expand the loss to second order around the current predictions: $\sum_i [g_if(x_i) + \frac12 h_if(x_i)^2] + \gamma T + \frac\lambda2\sum_j w_j^2$. A tree is constant on each leaf, so the objective separates into per-leaf quadratics $G_jw_j + \frac12(H_j+\lambda)w_j^2$, minimized at $w_j^*=-G_j/(H_j+\lambda)$ with value $-\frac12 G_j^2/(H_j+\lambda)$. The gain is the objective of the parent minus that of the two children, minus $\gamma$ for the extra leaf.

- $\lambda$ shrinks leaf values toward 0 (above: mean residuals 1 and 3 become $2/3$ and $2$). It matters most for leaves with little curvature mass $H$, such as small or confidently-predicted leaves under log loss.
- $\gamma$ is a minimum gain per split: pre-pruning by the same complexity penalty as cost-complexity pruning's $\alpha|T|$.
- With $h_i=1$, $\lambda=0$ (squared loss) the gain is half the reduction in residual sum of squares, so it picks the ordinary regression-tree split (hidden test). For log loss, $g=p-y$ and $h=p(1-p)$; `min_child_weight` is a floor on $H$.
- Split finding: sort once and sweep prefix sums of $g,h$, $O(n)$ per feature after sorting. Histogram methods (LightGBM, XGBoost `hist`) bucket each feature into about 256 bins, so a sweep costs $O(\#\text{bins})$.
- Pitfalls: dropping $\lambda$ from the parent term, forgetting the $\frac12$, or the sign of $w^*$.""",
        "hints": ["Each leaf contributes a 1-D quadratic G w + (H + lam) w^2 / 2.", "Sweep thresholds left to right, accumulating G_L and H_L."],
        "source": "https://xgboost.readthedocs.io/en/stable/tutorials/model.html",
        "links": [{"label": "XGBoost: Introduction to boosted trees", "url": "https://xgboost.readthedocs.io/en/stable/tutorials/model.html"}, {"label": "Chen & Guestrin 2016 (arXiv)", "url": "https://arxiv.org/abs/1603.02754"}],
    },
    {
        "id": "ml-adaboost-round",
        "type": "code",
        "track": "ml",
        "concept": "Ensembles & boosting",
        "title": "One round of AdaBoost",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `adaboost_round(H, y, w)` returning `(j, alpha, w_new)`.

- `H`: `(m, n)` predictions in $\{-1,+1\}$ of $m$ candidate weak learners on $n$ examples; `y`: `(n,)` in $\{-1,+1\}$; `w`: `(n,)` nonnegative weights summing to 1.
- Choose $j = \arg\min_j \varepsilon_j$, $\varepsilon_j = \sum_i w_i\,[H_{ji}\ne y_i]$ (ties: lowest $j$). Return `j` as an int.
- Clip $\varepsilon$ to $[10^{-10},\,1-10^{-10}]$, then $\alpha = \frac12\ln\frac{1-\varepsilon}{\varepsilon}$ (float).
- $w^{\text{new}}_i \propto w_i\exp(-\alpha\,y_iH_{ji})$, renormalized to sum to 1.

**Example** ($\varepsilon=0.2$, $\alpha=\ln 2$; correct points shrink by $\tfrac12$, the mistake doubles)
```
adaboost_round(np.array([[1,-1,1],[1,1,-1]]), np.array([1,1,1]), np.array([0.5,0.3,0.2]))
  ->  (1, 0.6931, array([0.3125, 0.1875, 0.5]))
```""",
        "starter": "def adaboost_round(H, y, w):\n    import numpy as np\n    pass\n",
        "solution": """def adaboost_round(H, y, w):
    import numpy as np
    H = np.asarray(H, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    errs = ((H != y[None, :]) * w[None, :]).sum(axis=1)
    j = int(np.argmin(errs))
    eps = float(np.clip(errs[j], 1e-10, 1 - 1e-10))
    alpha = 0.5 * np.log((1 - eps) / eps)
    w_new = w * np.exp(-alpha * y * H[j])
    w_new = w_new / w_new.sum()
    return j, float(alpha), w_new
""",
        "setup": """_rs = np.random.RandomState(8)
_AH = np.where(_rs.rand(5, 20) < 0.5, -1, 1)
_Ay = np.where(_rs.rand(20) < 0.5, -1, 1)
_Aw = _rs.dirichlet(np.ones(20))
""",
        "tests": [
            {"call": "adaboost_round(np.array([[1,-1,1],[1,1,-1]]), np.array([1,1,1]), np.array([0.5,0.3,0.2]))", "expect": "(1, math.log(2), np.array([0.3125,0.1875,0.5]))"},
            {"call": "adaboost_round(np.array([[1,1,1,-1],[1,-1,1,1]]), np.array([1,1,1,1]), np.full(4, 0.25))", "expect": "(0, 0.5*math.log(3), np.array([1/6,1/6,1/6,1/2]))"},
            {"call": "adaboost_round(np.array([[1,-1]]), np.array([1,-1]), np.array([0.5,0.5]))", "expect": "(0, 0.5*math.log((1-1e-10)/1e-10), np.array([0.5,0.5]))", "hidden": True},
            {"call": "adaboost_round(_AH, _Ay, _Aw)", "check": "abs(np.sum(out[2] * (_AH[out[0]] != _Ay)) - 0.5) < 1e-9 and abs(out[2].sum() - 1) < 1e-12 and out[0] == int(np.argmin(((_AH != _Ay) * _Aw).sum(axis=1)))", "hidden": True},
            {"call": "type(adaboost_round(_AH, _Ay, _Aw)[0]).__name__", "expect": "'int'", "hidden": True},
        ],
        "answer": r"""$\alpha$ is the exact line search for the exponential loss: with normalized weights the loss along the new learner is $(1-\varepsilon)e^{-\alpha} + \varepsilon e^{\alpha}$, minimized at $\alpha = \frac12\ln\frac{1-\varepsilon}{\varepsilon}$.

- The update multiplies correct points by $\sqrt{\varepsilon/(1-\varepsilon)}$ and mistakes by $\sqrt{(1-\varepsilon)/\varepsilon}$, so under $w^{\text{new}}$ the chosen learner has weighted error **exactly 1/2** (hidden test). The next learner is forced to be different.
- Clipping avoids $\alpha=\infty$ for a perfect learner; a learner with $\varepsilon>1/2$ gets negative $\alpha$ (its flipped version is useful).
- Training error $\le\prod_m 2\sqrt{\varepsilon_m(1-\varepsilon_m)}$, which decays exponentially if every $\varepsilon_m\le\frac12-\gamma$.
- Exponential weights make AdaBoost sensitive to label noise and outliers.""",
    },
    {
        "id": "ml-gradient-boosting-stumps",
        "type": "code",
        "track": "ml",
        "concept": "Ensembles & boosting",
        "title": "Gradient boosting with regression stumps",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Implement `gbm_stumps(x, y, n_rounds, lr)` for squared loss on a single feature, returning the training predictions `F` (`(n,)` floats) after `n_rounds` rounds.

- Init $F_0 = \bar y$ for every point.
- Each round: residuals $r = y - F$; fit a regression stump to $(x, r)$; set $F \leftarrow F + \text{lr}\cdot h(x)$.
- Stump: thresholds are midpoints between consecutive **distinct** sorted `x` values; left is `x <= t`, right is `x > t`; each leaf predicts the **mean residual** of its points; pick the threshold minimizing the total squared error $\sum(r - h)^2$. **Ties** (within `1e-12`) go to the **smallest threshold**. If `x` has one distinct value, the stump predicts $\bar r$ everywhere.

**Example**
```
gbm_stumps(np.array([1.,2.,3.,4.]), np.array([1.,1.,3.,3.]), 3, 0.5)  ->  array([1.125, 1.125, 2.875, 2.875])
```
(residuals $\mp1$ are halved each round: $2 \to 1.5 \to 1.25 \to 1.125$.)""",
        "starter": "def gbm_stumps(x, y, n_rounds, lr):\n    import numpy as np\n    pass\n",
        "solution": """def gbm_stumps(x, y, n_rounds, lr):
    import numpy as np
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    F = np.full(len(y), y.mean())
    xs = np.unique(x)
    for _ in range(n_rounds):
        r = y - F
        if len(xs) < 2:
            F = F + lr * r.mean()
            continue
        best = None
        for a, b in zip(xs[:-1], xs[1:]):
            t = (a + b) / 2
            m = x <= t
            vl, vr = r[m].mean(), r[~m].mean()
            sse = ((r[m] - vl) ** 2).sum() + ((r[~m] - vr) ** 2).sum()
            if best is None or sse < best[0] - 1e-12:
                best = (sse, m, vl, vr)
        _, m, vl, vr = best
        F = F + lr * np.where(m, vl, vr)
    return F
""",
        "tests": [
            {"call": "gbm_stumps(np.array([1.,2.,3.,4.]), np.array([1.,1.,3.,3.]), 1, 1.0)", "expect": "np.array([1.,1.,3.,3.])"},
            {"call": "gbm_stumps(np.array([1.,2.,3.,4.]), np.array([1.,1.,3.,3.]), 3, 0.5)", "expect": "np.array([1.125,1.125,2.875,2.875])"},
            {"call": "gbm_stumps(np.array([1.,2.,3.,4.,5.]), np.array([1.,2.,4.,4.,10.]), 3, 1.0)", "expect": "np.array([1.7083333333333333, 1.7083333333333333, 3.791666666666667, 3.791666666666667, 10.0])", "hidden": True},
            {"call": "gbm_stumps(np.array([1.,2.,3.,4.,5.]), np.array([1.,2.,4.,4.,10.]), 3, 0.5)", "expect": "np.array([2.2072916666666664, 2.2072916666666664, 3.8531250000000004, 3.8531250000000004, 8.879166666666666])", "hidden": True},
            {"call": "gbm_stumps(np.array([3.,1.,2.,5.,4.]), np.array([4.,1.,2.,10.,4.]), 2, 0.5)", "expect": "np.array([4.133333333333334, 2.4875, 2.4875, 7.758333333333333, 4.133333333333334])", "hidden": True},
            {"call": "gbm_stumps(np.array([1.,2.,3.]), np.array([3.,6.,9.]), 0, 0.1)", "expect": "np.array([6.,6.,6.])", "hidden": True},
        ],
        "answer": r"""For $L=\frac12(y-F)^2$ the negative gradient w.r.t. $F(x_i)$ is the residual $y_i - F(x_i)$, so each round fits the residuals with the best weak learner (functional gradient descent), and leaf means are the exact line search for squared loss.

- Per round: $O(n^2)$ naive, $O(n\log n)$ with a sorted prefix-sum sweep (SSE $= \sum r^2 - n_L\bar r_L^2 - n_R\bar r_R^2$).
- `lr` (shrinkage) $<1$ needs more rounds but generalizes better; tune rounds by early stopping on validation loss.
- Training MSE is non-increasing for $\text{lr}\in(0,1]$ because each stump's fit reduces the residual sum of squares.
- Other losses change only the pseudo-residuals and leaf values (e.g. log loss: $r = y - p$, Newton leaf $-\sum g/\sum h$ as in XGBoost).
- Pitfall: recomputing $F$ from scratch instead of accumulating, or forgetting $F_0=\bar y$.""",
    },
    # ------------------------------------------------------------------ Kernels & SVMs (code)
    {
        "id": "ml-pegasos-svm",
        "type": "code",
        "track": "ml",
        "concept": "Kernels & SVMs",
        "title": "Pegasos: SGD for the linear SVM",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Pegasos minimizes $\frac{\lambda}{2}\|w\|^2 + \frac1n\sum_i\max(0, 1 - y_iw^\top x_i)$ (no bias) by stochastic subgradient steps.

Implement `pegasos(X, y, lam, idx)` returning `w` (`(d,)`).

- `X`: `(n, d)`, `y`: `(n,)` in $\{-1,+1\}$, `idx`: sequence of sample indices; step $t = 1, 2, \dots, T$ uses sample $i = $ `idx[t-1]`.
- $w_1 = 0$, $\eta_t = 1/(\lambda t)$. Using the margin at the **current** $w_t$:
  - if $y_i w_t^\top x_i < 1$: $w_{t+1} = (1-\eta_t\lambda)w_t + \eta_t y_i x_i$
  - else: $w_{t+1} = (1-\eta_t\lambda)w_t$
- No projection step. Return $w_{T+1}$ (zeros if `idx` is empty). A margin of exactly 1 is **not** a violation.

**Example**
```
pegasos(np.array([[1.,0.],[0.,1.]]), np.array([1.,-1.]), 0.5, [0])        ->  array([2., 0.])
pegasos(np.array([[1.,0.],[0.,1.]]), np.array([1.,-1.]), 0.5, [0, 1, 0])  ->  array([0.6667, -0.6667])
```""",
        "starter": "def pegasos(X, y, lam, idx):\n    import numpy as np\n    pass\n",
        "solution": """def pegasos(X, y, lam, idx):
    import numpy as np
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.zeros(X.shape[1])
    for t, i in enumerate(idx, start=1):
        eta = 1.0 / (lam * t)
        violated = y[i] * (w @ X[i]) < 1
        w = (1 - eta * lam) * w
        if violated:
            w = w + eta * y[i] * X[i]
    return w
""",
        "tests": [
            {"call": "pegasos(np.array([[1.,0.],[0.,1.]]), np.array([1.,-1.]), 0.5, [0])", "expect": "np.array([2., 0.])"},
            {"call": "pegasos(np.array([[1.,0.],[0.,1.]]), np.array([1.,-1.]), 0.5, [0, 1, 0])", "expect": "np.array([2/3, -2/3])"},
            {"call": "pegasos(np.array([[1.,0.],[0.,1.]]), np.array([1.,-1.]), 0.5, [0, 1])", "expect": "np.array([1., -1.])", "hidden": True},
            {"call": "pegasos(np.array([[1.,2.],[-1.,0.5],[2.,-1.],[0.,-2.]]), np.array([1.,-1.,1.,-1.]), 0.1, [0,1,2,3,1,0,3,2])", "expect": "np.array([2.5, 1.875])", "hidden": True},
            {"call": "pegasos(np.array([[1.,2.]]), np.array([1.]), 0.1, [])", "expect": "np.array([0., 0.])", "hidden": True},
        ],
        "answer": r"""The per-sample objective $\frac\lambda2\|w\|^2 + \max(0,1-y_iw^\top x_i)$ has subgradient $\lambda w - \mathbb 1[y_iw^\top x_i<1]\,y_ix_i$; Pegasos takes a step $\eta_t = 1/(\lambda t)$ along it. Check the margin **before** shrinking $w$.

- The objective is $\lambda$-strongly convex, so $\eta_t=1/(\lambda t)$ gives $\tilde O(1/(\lambda T))$ convergence in expectation, independent of $n$; at $t=1$ the shrink factor is 0, so $w_2 = \eta_1 y_ix_i$ when violated.
- The optional projection onto the ball $\|w\|\le 1/\sqrt\lambda$ (which contains the optimum) tightens the analysis.
- Hinge loss is non-differentiable at margin 1; any subgradient works, and the convention here takes 0.
- Practical: average the iterates, add a bias by appending a constant feature (which then gets regularized), store $w$ as scale $\times$ vector to make the shrink $O(1)$ for sparse $x$.""",
    },
    {
        "id": "ml-rbf-kernel-matrix",
        "type": "code",
        "track": "ml",
        "concept": "Kernels & SVMs",
        "title": "Vectorized RBF kernel matrix",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `rbf_kernel(X, Z, gamma)` returning the `(n, m)` matrix $K_{ij} = \exp(-\gamma\|x_i - z_j\|^2)$ for `X` `(n, d)` and `Z` `(m, d)`.

- Fully vectorized (no Python loops over points).
- Must be robust to floating-point cancellation: every entry must satisfy $0 \le K_{ij} \le 1$, even when the points have huge coordinates.

**Example**
```
rbf_kernel(np.array([[0.,0.],[1.,1.]]), np.array([[0.,0.],[1.,0.],[3.,4.]]), 0.5)
  ->  [[1, e^-0.5, e^-12.5],
       [e^-1, e^-0.5, e^-6.5]]
```""",
        "starter": "def rbf_kernel(X, Z, gamma):\n    import numpy as np\n    pass\n",
        "solution": """def rbf_kernel(X, Z, gamma):
    import numpy as np
    X = np.asarray(X, dtype=float)
    Z = np.asarray(Z, dtype=float)
    sq = (X ** 2).sum(axis=1)[:, None] + (Z ** 2).sum(axis=1)[None, :] - 2.0 * X @ Z.T
    return np.exp(-gamma * np.maximum(sq, 0.0))
""",
        "setup": """_rs = np.random.RandomState(12)
_KX = _rs.randn(25, 4)
""",
        "tests": [
            {"call": "rbf_kernel(np.array([[0.,0.],[1.,1.]]), np.array([[0.,0.],[1.,0.],[3.,4.]]), 0.5)", "expect": "np.exp(np.array([[0., -0.5, -12.5], [-1., -0.5, -6.5]]))"},
            {"call": "rbf_kernel(np.zeros((3, 2)), np.ones((2, 2)), 0.0)", "expect": "np.ones((3, 2))"},
            {"call": "rbf_kernel(_KX, _KX, 0.3)", "check": "np.allclose(out, out.T) and np.allclose(np.diag(out), 1) and np.linalg.eigvalsh(out).min() > -1e-10", "hidden": True},
            {"call": "rbf_kernel(_KX + 1e4, _KX + 1e4, 0.3)", "check": "np.all(out <= 1.0) and np.all(out >= 0.0) and np.allclose(out, np.exp(-0.3 * ((_KX[:, None, :] - _KX[None, :, :]) ** 2).sum(-1)), atol=1e-5)", "hidden": True},
        ],
        "answer": r"""Use $\|x-z\|^2 = \|x\|^2 + \|z\|^2 - 2x^\top z$: one matrix multiply, $O(nmd)$ time and $O(nm)$ memory, versus the $O(nmd)$-memory broadcast `X[:,None]-Z[None]`.

- Cancellation: for large-norm points the expansion can produce tiny negative squared distances, so clamp at 0 (otherwise $K_{ii}$ can exceed 1 and the Gram matrix can lose PSD-ness). Centering both sets by the same vector first also helps.
- $\gamma = 1/(2\ell^2)$; median heuristic: set $\ell$ to the median pairwise distance.
- The RBF kernel is PSD (Bochner: Fourier transform of a Gaussian), universal, and corresponds to an infinite-dimensional feature map. Large $\gamma$ $\to K\approx I$ (memorization); small $\gamma$ $\to$ nearly constant/low-rank $K$.
- Random Fourier features approximate it with $z(x)=\sqrt{2/D}\cos(\Omega x + b)$, $\Omega\sim\mathcal N(0, 2\gamma I)$.""",
    },
    {
        "id": "ml-kernel-perceptron",
        "type": "code",
        "track": "ml",
        "concept": "Kernels & SVMs",
        "title": "Kernel perceptron in dual form",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `kernel_perceptron(K, y, n_epochs)` for the dual (kernelized) perceptron without a bias term.

- `K`: `(n, n)` Gram matrix $K_{ij} = k(x_i, x_j)$; `y`: `(n,)` labels in $\{-1, +1\}$ (floats); `n_epochs` $\ge 0$.
- Keep integer mistake counts $\alpha_j$, starting at 0. The score of example $i$ is $f(x_i) = \sum_j \alpha_j\, y_j\, K_{ji}$.
- One epoch visits $i = 0, 1, \dots, n-1$ in order. If $y_i f(x_i) \le 0$ (a score of exactly 0 counts as a mistake), set $\alpha_i \leftarrow \alpha_i + 1$ immediately, so later examples in the same epoch see the update.
- Run exactly `n_epochs` epochs and return $\alpha$ as an int array `(n,)`.

**Example** (linear kernel on $x = 1, 2, -1$: only the first example is ever a mistake)
```
kernel_perceptron(np.array([[1.,2.,-1.],[2.,4.,-2.],[-1.,-2.,1.]]), np.array([1.,1.,-1.]), 1)  ->  array([1, 0, 0])
```""",
        "starter": "def kernel_perceptron(K, y, n_epochs):\n    import numpy as np\n    pass\n",
        "solution": """def kernel_perceptron(K, y, n_epochs):
    import numpy as np
    K = np.asarray(K, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    alpha = np.zeros(n, dtype=int)
    for _ in range(n_epochs):
        for i in range(n):
            f = np.sum(alpha * y * K[:, i])
            if y[i] * f <= 0:
                alpha[i] += 1
    return alpha
""",
        "setup": """def _primal_perceptron(X, y, n_epochs):
    w = np.zeros(X.shape[1])
    cnt = np.zeros(len(y), dtype=int)
    for _ in range(n_epochs):
        for i in range(len(y)):
            if y[i] * (w @ X[i]) <= 0:
                w = w + y[i] * X[i]
                cnt[i] += 1
    return cnt

_rs = np.random.RandomState(31)
_PX = _rs.randn(60, 3)
_Pu = np.array([2., -1., 0.5]) / np.linalg.norm([2., -1., 0.5])
_PX = _PX[np.abs(_PX @ _Pu) > 0.3]
_Py = np.sign(_PX @ _Pu)
_PR = float(np.max(np.linalg.norm(_PX, axis=1)))
_Pg = float(np.min(_Py * (_PX @ _Pu)))
_ang = _rs.rand(80) * 2 * np.pi
_rad = np.where(np.arange(80) < 40, 1.0, 3.0) + 0.1 * _rs.randn(80)
_RX = np.c_[_rad * np.cos(_ang), _rad * np.sin(_ang)]
_Ry = np.where(np.arange(80) < 40, 1.0, -1.0)
_RK = np.exp(-0.5 * ((_RX[:, None, :] - _RX[None, :, :]) ** 2).sum(-1))
""",
        "tests": [
            {"call": "kernel_perceptron(np.array([[1.,2.,-1.],[2.,4.,-2.],[-1.,-2.,1.]]), np.array([1.,1.,-1.]), 1)", "expect": "np.array([1, 0, 0])"},
            {"call": "kernel_perceptron(8 * np.eye(4) + 1, np.array([1.,-1.,-1.,1.]), 2)", "expect": "np.array([1, 1, 1, 1])"},
            {"call": "kernel_perceptron(_PX @ _PX.T, _Py, 50)", "check": "np.array_equal(np.asarray(out), _primal_perceptron(_PX, _Py, 50))", "hidden": True},
            {"call": "kernel_perceptron(_PX @ _PX.T, _Py, 50)", "check": "0 < np.sum(out) <= (_PR / _Pg) ** 2", "hidden": True},
            {"call": "kernel_perceptron(_RK, _Ry, 30)", "check": "np.all(_Ry * ((np.asarray(out) * _Ry) @ _RK) > 0) and np.all(np.asarray(out) >= 0)", "hidden": True},
            {"call": "kernel_perceptron(np.eye(3), np.array([1.,-1.,1.]), 0)", "expect": "np.array([0, 0, 0])", "hidden": True},
            {"call": "kernel_perceptron(np.array([[13.,-9.,-9.],[-9.,10.,3.],[-9.,3.,9.]]), np.array([1.,-1.,1.]), 5)", "expect": "np.array([3, 0, 4])", "hidden": True},
        ],
        "answer": r"""From $w_0=0$ every perceptron update adds $y_i\phi(x_i)$, so $w = \sum_j \alpha_j y_j\phi(x_j)$ with $\alpha_j$ the number of mistakes on example $j$. Scores need only inner products, $w^\top\phi(x_i) = \sum_j\alpha_jy_jk(x_j,x_i)$, so the algorithm runs in the feature space of any PSD kernel without ever forming $\phi$.

- Cost: $O(n)$ per score with a precomputed Gram matrix, so $O(n^2)$ per epoch and $O(n^2)$ memory. Prediction on a new point sums over the examples with $\alpha_j>0$ (the "support set").
- With a linear kernel it reproduces the primal perceptron exactly (hidden test). The second example is XOR: $(1+x^\top z)^2$ contains the $x_1x_2$ feature, so it separates after one pass.
- Convergence: if the data are separable with margin $\gamma$ in feature space and $k(x,x)\le R^2$, the total number of mistakes $\sum_j\alpha_j\le(R/\gamma)^2$, independent of $n$ and of the (possibly infinite) feature dimension.
- A bias can be added by using $k(x,z)+c$ (a constant feature). Averaged/voted perceptrons generalize better and handle non-separable data, where the plain algorithm never stops making mistakes.
- Pitfalls: treating $f=0$ as correct (the algorithm then never starts from $\alpha=0$), or dropping the $y_j$ factor in the score.""",
        "hints": ["Write w as a weighted sum of the training feature vectors.", "Only inner products phi(x_j)^T phi(x_i) = K[j, i] are ever needed."],
        "source": "https://cs229.stanford.edu/summer2019/ps2.pdf",
        "links": [{"label": "CS229 PS2: kernelizing the perceptron", "url": "https://cs229.stanford.edu/summer2019/ps2.pdf"}],
    },
    # ------------------------------------------------------------------ Metrics & calibration (code)
    {
        "id": "ml-precision-recall-f1",
        "type": "code",
        "track": "ml",
        "concept": "Metrics & calibration",
        "title": "Precision, recall, F1 (binary and macro)",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `prf1(y_true, y_pred, average="binary")` returning a tuple of floats `(precision, recall, f1)`.

- `average="binary"`: metrics for the positive label `1`.
- `average="macro"`: compute per-class precision, recall and F1 for every label in the **union** of `y_true` and `y_pred`, then return the unweighted mean of each (macro-F1 is the mean of per-class F1s, **not** the harmonic mean of macro precision and macro recall).
- Any 0/0 (no predicted positives, no actual positives, or $P+R=0$) is defined as `0.0`.

**Example**
```
prf1(np.array([1,0,1,1,0]), np.array([1,1,0,1,0]))           ->  (0.6667, 0.6667, 0.6667)
prf1(np.array([0,0,0,1]), np.array([0,1,1,1]), "macro")       ->  (0.6667, 0.6667, 0.5)
```""",
        "starter": "def prf1(y_true, y_pred, average=\"binary\"):\n    import numpy as np\n    pass\n",
        "solution": """def prf1(y_true, y_pred, average="binary"):
    import numpy as np
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)

    def one(c):
        tp = int(np.sum((yp == c) & (yt == c)))
        fp = int(np.sum((yp == c) & (yt != c)))
        fn = int(np.sum((yp != c) & (yt == c)))
        p = tp / (tp + fp) if tp + fp > 0 else 0.0
        r = tp / (tp + fn) if tp + fn > 0 else 0.0
        f = 2 * p * r / (p + r) if p + r > 0 else 0.0
        return p, r, f

    if average == "binary":
        return tuple(float(v) for v in one(1))
    res = np.array([one(c) for c in np.union1d(yt, yp)])
    return tuple(float(v) for v in res.mean(axis=0))
""",
        "tests": [
            {"call": "prf1(np.array([1,0,1,1,0]), np.array([1,1,0,1,0]))", "expect": "(2/3, 2/3, 2/3)"},
            {"call": "prf1(np.array([0,0,0,1]), np.array([0,1,1,1]), 'macro')", "expect": "(2/3, 2/3, 0.5)"},
            {"call": "prf1(np.array([1,1,0]), np.array([0,0,0]))", "expect": "(0.0, 0.0, 0.0)", "hidden": True},
            {"call": "prf1(np.array([1,1,1,1,0]), np.array([1,0,0,0,0]))", "expect": "(1.0, 0.25, 0.4)", "hidden": True},
            {"call": "prf1(np.array([0,0,1]), np.array([0,2,1]), 'macro')", "expect": "(2/3, 0.5, 5/9)", "hidden": True},
            {"call": "prf1(np.array([0,1,2,2]), np.array([0,2,2,1]), 'macro')", "expect": "(0.5, 0.5, 0.5)", "hidden": True},
        ],
        "answer": r"""$P = \frac{TP}{TP+FP}$, $R=\frac{TP}{TP+FN}$, $F_1 = \frac{2PR}{P+R} = \frac{2TP}{2TP+FP+FN}$ (TN never appears, which is why F1 suits rare positives).

- Macro averages per-class scores equally (rare classes count as much as common ones); micro pools TP/FP/FN over classes and for single-label multiclass equals accuracy; weighted macro weights by support.
- Two "macro-F1" definitions exist; mean of per-class F1 (used here and by sklearn) vs. harmonic mean of macro P and R can differ a lot (0.5 vs 0.667 in the example).
- Including labels that appear only in predictions matters: a spurious class contributes P=R=F=0 (hidden test).
- F1 is threshold-dependent and ignores calibration; $F_\beta$ weights recall $\beta$ times as much as precision.""",
    },
    {
        "id": "ml-roc-auc-mann-whitney",
        "type": "code",
        "track": "ml",
        "concept": "Metrics & calibration",
        "title": "ROC-AUC via ranks (Mann-Whitney) with ties",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `roc_auc(y_true, scores)` returning a float.

- `y_true`: `(n,)` in $\{0,1\}$; `scores`: `(n,)` floats (higher = more positive).
- AUC $= P(s^+ > s^-) + \tfrac12 P(s^+ = s^-)$ over all positive-negative pairs. Compute it in $O(n\log n)$ via ranks: give tied scores their **average rank** (1-based), let $R^+$ be the rank sum of positives, then
  $$\mathrm{AUC} = \frac{R^+ - n^+(n^++1)/2}{n^+ n^-}$$
- If either class is absent return `float('nan')`.

**Example** (positives 0.9, 0.6, 0.4; negatives 0.7, 0.4, 0.2: 6.5 of 9 pairs won)
```
roc_auc(np.array([1,1,1,0,0,0]), np.array([.9,.6,.4,.7,.4,.2]))  ->  0.7222   # 13/18
```""",
        "starter": "def roc_auc(y_true, scores):\n    import numpy as np\n    pass\n",
        "solution": """def roc_auc(y_true, scores):
    import numpy as np
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=float)
    n_pos = int((y == 1).sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    R = ranks[y == 1].sum()
    return float((R - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
""",
        "setup": """_rs = np.random.RandomState(13)
_Ay = (_rs.rand(1500) < 0.3).astype(int)
_As = np.round(_rs.randn(1500) + 0.8 * _Ay, 1)
_Apos = _As[_Ay == 1]
_Aneg = _As[_Ay == 0]
_Abrute = float(((_Apos[:, None] > _Aneg[None, :]).sum() + 0.5 * (_Apos[:, None] == _Aneg[None, :]).sum()) / (len(_Apos) * len(_Aneg)))
""",
        "tests": [
            {"call": "roc_auc(np.array([0,0,1,1]), np.array([.1,.2,.8,.9]))", "expect": "1.0"},
            {"call": "roc_auc(np.array([1,1,1,0,0,0]), np.array([.9,.6,.4,.7,.4,.2]))", "expect": "13/18"},
            {"call": "roc_auc(np.array([0,1,0,1]), np.array([.5,.5,.5,.5]))", "expect": "0.5", "hidden": True},
            {"call": "roc_auc(np.array([1,1,0,0]), np.array([.1,.2,.8,.9]))", "expect": "0.0", "hidden": True},
            {"call": "roc_auc(np.array([1,1,1]), np.array([.1,.2,.3]))", "check": "isinstance(out, float) and math.isnan(out)", "hidden": True},
            {"call": "roc_auc(_Ay, _As)", "check": "abs(out - _Abrute) < 1e-12", "hidden": True},
        ],
        "answer": r"""Sum of positive ranks counts, for each positive, how many items sit below it; subtracting $n^+(n^++1)/2$ removes positive-vs-positive comparisons, leaving the Mann–Whitney $U$ = number of (pos, neg) pairs ordered correctly. Average ranks give exactly $\tfrac12$ credit per tied pair, which matches the trapezoidal ROC area.

- Cost $O(n\log n)$ for the sort, versus $O(n^+n^-)$ for the pairwise definition.
- Tie handling is the usual bug: `argsort().argsort()` ranks break ties by position, which inflates or deflates AUC depending on data order.
- AUC is invariant to any strictly increasing transform of scores (so blind to calibration) and to class prior.
- Equivalent to the area under the ROC step curve swept over all thresholds; $2\,\mathrm{AUC}-1$ is the Gini coefficient / Somers' D.""",
    },
    {
        "id": "ml-log-loss-clipping",
        "type": "code",
        "track": "ml",
        "concept": "Metrics & calibration",
        "title": "Log loss with clipping (binary and multiclass)",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `log_loss(y, p, eps=1e-15)` returning the mean negative log-likelihood as a float.

- If `p` is 1-D, it holds $P(y_i=1)$ and `y` has entries in $\{0,1\}$: loss $= -\frac1n\sum_i[y_i\log p_i + (1-y_i)\log(1-p_i)]$.
- If `p` is 2-D `(n, K)`, row $i$ holds class probabilities and `y` holds int labels in `0..K-1`: loss $= -\frac1n\sum_i\log p_{i,y_i}$.
- First clip probabilities to $[\varepsilon, 1-\varepsilon]$ (no renormalization), so the result is always finite.

**Example**
```
log_loss(np.array([1,0]), np.array([0.9,0.1]))  ->  0.10536   # -log 0.9
log_loss(np.array([0,1]), np.array([1.0,0.0]))  ->  34.539    # about -log 1e-15, finite
```""",
        "starter": "def log_loss(y, p, eps=1e-15):\n    import numpy as np\n    pass\n",
        "solution": """def log_loss(y, p, eps=1e-15):
    import numpy as np
    y = np.asarray(y)
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    if p.ndim == 1:
        y = y.astype(float)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return float(-np.mean(np.log(p[np.arange(len(y)), y.astype(int)])))
""",
        "tests": [
            {"call": "log_loss(np.array([1,0]), np.array([0.9,0.1]))", "expect": "-math.log(0.9)"},
            {"call": "log_loss(np.array([0,1]), np.array([1.0,0.0]))", "expect": "-(math.log(1e-15) + math.log(1 - (1 - 1e-15))) / 2", "tol": 1e-3},
            {"call": "log_loss(np.array([0,2]), np.array([[0.7,0.2,0.1],[0.1,0.1,0.8]]))", "expect": "-(math.log(0.7) + math.log(0.8)) / 2", "hidden": True},
            {"call": "log_loss(np.array([1,0]), np.array([1.0,0.0]))", "check": "math.isfinite(out) and 0 <= out < 1e-6", "hidden": True},
            {"call": "log_loss(np.array([1]), np.array([[1.0, 0.0]]))", "expect": "-math.log(1e-15)", "hidden": True},
            {"call": "log_loss(np.array([1,1,0,0]), np.array([0.5,0.5,0.5,0.5]))", "expect": "math.log(2)", "hidden": True},
        ],
        "answer": r"""Log loss is the negative log-likelihood of a Bernoulli/categorical model and a **strictly proper** scoring rule: its expectation is minimized only by reporting the true probabilities, so it rewards calibration and sharpness together.

- Clipping bounds the penalty for a confident mistake at $-\log\varepsilon\approx 34.5$; without it one wrong 0/1 prediction makes the mean infinite.
- In training code never compute $\log(\sigma(z))$: use logits with `logaddexp`/log-softmax, which is exact and needs no clipping.
- Reference points: predicting the base rate $\pi$ gives the entropy $H(\pi)$; $\ln 2\approx0.693$ for an uninformative binary predictor on balanced data.
- Unlike accuracy it is sensitive to overconfidence; unlike Brier score it is unbounded, punishing confident errors heavily.""",
    },
    # ------------------------------------------------------------------ Validation & data (code)
    {
        "id": "ml-stratified-kfold",
        "type": "code",
        "track": "ml",
        "concept": "Validation & data",
        "title": "Deterministic stratified k-fold split",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `stratified_kfold(y, k)` returning a list of `k` pairs `(train_idx, test_idx)` (sorted int arrays), one per fold `0..k-1`.

Deterministic rule: order all indices by `(label, index)` ascending (a stable sort on `y`), then assign the $i$-th index in this order to fold $i \bmod k$. Fold $f$'s test set is everything assigned to $f$; its train set is everything else.

This deals each class round-robin across folds, continuing the counter across classes so remainders spread out.

**Example** (sorted order is `[1,3,5,6,0,2,4]`)
```
stratified_kfold(np.array([1,0,1,0,1,0,0]), 3)
  ->  [([0,2,3,5], [1,4,6]), ([1,2,4,5,6], [0,3]), ([0,1,3,4,6], [2,5])]
```""",
        "starter": "def stratified_kfold(y, k):\n    import numpy as np\n    pass\n",
        "solution": """def stratified_kfold(y, k):
    import numpy as np
    y = np.asarray(y)
    order = np.argsort(y, kind="stable")
    fold = np.empty(len(y), dtype=int)
    fold[order] = np.arange(len(y)) % k
    out = []
    for f in range(k):
        test = np.where(fold == f)[0]
        train = np.where(fold != f)[0]
        out.append((train, test))
    return out
""",
        "setup": """_rs = np.random.RandomState(14)
_Ky = _rs.randint(0, 3, 53)

def _kfold_ok(folds, y, k):
    n = len(y)
    tests = [np.asarray(t) for _, t in folds]
    if len(folds) != k or sorted(np.concatenate(tests).tolist()) != list(range(n)):
        return False
    for tr, te in folds:
        if sorted(np.concatenate([np.asarray(tr), np.asarray(te)]).tolist()) != list(range(n)):
            return False
    for c in np.unique(y):
        cnt = [int(np.sum(y[np.asarray(t)] == c)) for t in tests]
        if max(cnt) - min(cnt) > 1:
            return False
    return True
""",
        "tests": [
            {"call": "stratified_kfold(np.array([1,0,1,0,1,0,0]), 3)", "expect": "[(np.array([0,2,3,5]), np.array([1,4,6])), (np.array([1,2,4,5,6]), np.array([0,3])), (np.array([0,1,3,4,6]), np.array([2,5]))]"},
            {"call": "stratified_kfold(np.array([0,0,0,0,1,1]), 2)", "expect": "[(np.array([1,3,5]), np.array([0,2,4])), (np.array([0,2,4]), np.array([1,3,5]))]"},
            {"call": "stratified_kfold(_Ky, 5)", "check": "_kfold_ok(out, _Ky, 5)", "hidden": True},
            {"call": "stratified_kfold(np.array([0,1,0]), 3)", "expect": "[(np.array([1,2]), np.array([0])), (np.array([0,1]), np.array([2])), (np.array([0,2]), np.array([1]))]", "hidden": True},
            {"call": "stratified_kfold(_Ky, 4)", "check": "all(np.issubdtype(np.asarray(te).dtype, np.integer) and np.all(np.diff(np.asarray(te)) > 0) for _, te in out)", "hidden": True},
        ],
        "answer": r"""A stable argsort by label groups classes while preserving index order; `fold[order] = arange(n) % k` deals them out. Each class's count per fold differs by at most 1, so every fold mirrors the class proportions. $O(n\log n)$.

- Stratify for classification, especially with rare classes, so no fold lacks a class and variance across folds shrinks.
- Real pipelines shuffle within class first (with a seed); without shuffling, any ordering in the data (by time, by source) leaks into fold structure.
- Stratification does not handle groups (patients, users) or time; use GroupKFold / StratifiedGroupKFold or forward-chaining splits there.
- Use the split only for indices; fit every preprocessing step inside each training fold.""",
    },
    {
        "id": "ml-standardize-train-stats",
        "type": "code",
        "track": "ml",
        "concept": "Validation & data",
        "title": "Standardize with training statistics only",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `standardize(X_train, X_test)` returning `(Z_train, Z_test, mean, std)`.

- `mean`, `std`: per-feature statistics of **`X_train` only** (`std` is the population std, `ddof=0`).
- Any feature with `std == 0` uses a scale of `1.0` instead (and the returned `std` holds 1.0 there).
- `Z = (X - mean) / std` for both sets, using the training statistics.

**Example** (feature 1 is constant on train, so its scale is 1)
```
standardize(np.array([[1.,10.],[3.,10.]]), np.array([[2.,0.],[5.,10.]]))
  ->  (array([[-1.,0.],[1.,0.]]), array([[0.,-10.],[3.,0.]]), array([2.,10.]), array([1.,1.]))
```""",
        "starter": "def standardize(X_train, X_test):\n    import numpy as np\n    pass\n",
        "solution": """def standardize(X_train, X_test):
    import numpy as np
    Xtr = np.asarray(X_train, dtype=float)
    Xte = np.asarray(X_test, dtype=float)
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    return (Xtr - mu) / sd, (Xte - mu) / sd, mu, sd
""",
        "setup": """_rs = np.random.RandomState(15)
_SXtr = _rs.randn(40, 3) * np.array([2., 0.5, 10.]) + np.array([1., -3., 50.])
_SXte = _rs.randn(10, 3) * 5 + 7
""",
        "tests": [
            {"call": "standardize(np.array([[1.,10.],[3.,10.]]), np.array([[2.,0.],[5.,10.]]))", "expect": "(np.array([[-1.,0.],[1.,0.]]), np.array([[0.,-10.],[3.,0.]]), np.array([2.,10.]), np.array([1.,1.]))"},
            {"call": "standardize(_SXtr, _SXte)[0]", "check": "np.allclose(out.mean(axis=0), 0) and np.allclose(out.std(axis=0), 1)"},
            {"call": "standardize(_SXtr, _SXte)[1]", "check": "np.allclose(out, (_SXte - _SXtr.mean(0)) / _SXtr.std(0))", "hidden": True},
            {"call": "standardize(np.array([[5.],[5.],[5.]]), np.array([[6.]]))", "expect": "(np.zeros((3,1)), np.array([[1.]]), np.array([5.]), np.array([1.]))", "hidden": True},
        ],
        "answer": r"""Fit statistics on the training data and apply them unchanged to validation/test data, exactly as you would at deployment, where the test distribution is unknown. Computing the mean/std on all data (or on the test set separately) leaks test information and makes the evaluation optimistic, and separately standardizing test data silently changes the model's input mapping.

- Inside cross-validation, refit the scaler within each training fold (use a pipeline).
- Guard zero variance; otherwise you divide by zero and get `nan`/`inf`.
- Matters for any scale-sensitive method: k-NN, k-means, SVM/RBF, PCA, penalized regression, GD conditioning. Trees are invariant.
- `ddof=0` vs `ddof=1` is a convention; be consistent between fit and transform.""",
    },
    {
        "id": "ml-loocv-ridge-shortcut",
        "type": "code",
        "track": "ml",
        "concept": "Validation & data",
        "title": "Leave-one-out CV for ridge in one fit",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `ridge_loocv(X, y, lam)` that returns the leave-one-out cross-validation error of ridge regression (no intercept)
$$\hat w = (X^\top X + \lambda I)^{-1}X^\top y$$
**without refitting $n$ times.**

- `X`: `(n, d)` floats, `y`: `(n,)`, `lam` $\ge 0$. Assume $X^\top X+\lambda I$ is invertible and every leverage $H_{ii} < 1$, where $H = X(X^\top X+\lambda I)^{-1}X^\top$.
- The leave-one-out residual of point $i$ is $r_i = y_i - x_i^\top \hat w_{(-i)}$, where $\hat w_{(-i)}$ is the ridge fit (same $\lambda$) on all points except $i$.
- Return `(cv, r)`: `r` the `(n,)` array of leave-one-out residuals and `cv` $=\frac1n\sum_i r_i^2$ as a float.
- Target cost: one $d\times d$ factorization, $O(nd^2 + d^3)$.

**Example** ($H_{ii} = x_i^2/15$, $\hat w = 11/15$, training residuals $4/15, 8/15, -3/15$)
```
ridge_loocv(np.array([[1.],[2.],[3.]]), np.array([1.,2.,2.]), 1.0)
  ->  (0.28685, array([0.2857, 0.7273, -0.5]))      # r = [2/7, 8/11, -1/2]
```""",
        "starter": "def ridge_loocv(X, y, lam):\n    import numpy as np\n    pass\n",
        "solution": """def ridge_loocv(X, y, lam):
    import numpy as np
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    d = X.shape[1]
    A = X.T @ X + lam * np.eye(d)
    w = np.linalg.solve(A, X.T @ y)
    h = np.einsum("ij,ji->i", X, np.linalg.solve(A, X.T))
    r = (y - X @ w) / (1.0 - h)
    return float(np.mean(r ** 2)), r
""",
        "setup": """def _loo_brute(X, y, lam):
    n, d = X.shape
    r = np.empty(n)
    for i in range(n):
        m = np.arange(n) != i
        w = np.linalg.solve(X[m].T @ X[m] + lam * np.eye(d), X[m].T @ y[m])
        r[i] = y[i] - X[i] @ w
    return float(np.mean(r ** 2)), r

_rs = np.random.RandomState(21)
_CX = _rs.randn(40, 5)
_Cy = _CX @ np.array([1., -2., 0., 0.5, 3.]) + _rs.randn(40)
_CX2 = _rs.randn(12, 30)
_Cy2 = _rs.randn(12)
""",
        "tests": [
            {"call": "ridge_loocv(np.array([[1.],[2.],[3.]]), np.array([1.,2.,2.]), 1.0)", "expect": "(((2/7)**2 + (8/11)**2 + 0.25) / 3, np.array([2/7, 8/11, -0.5]))"},
            {"call": "ridge_loocv(_CX, _Cy, 0.0)", "check": "abs(out[0] - _loo_brute(_CX, _Cy, 0.0)[0]) < 1e-9 and np.allclose(out[1], _loo_brute(_CX, _Cy, 0.0)[1], atol=1e-9)"},
            {"call": "ridge_loocv(_CX, _Cy, 5.0)", "check": "abs(out[0] - _loo_brute(_CX, _Cy, 5.0)[0]) < 1e-9 and np.allclose(out[1], _loo_brute(_CX, _Cy, 5.0)[1], atol=1e-9)", "hidden": True},
            {"call": "ridge_loocv(_CX2, _Cy2, 2.0)", "check": "abs(out[0] - _loo_brute(_CX2, _Cy2, 2.0)[0]) < 1e-8 and np.allclose(out[1], _loo_brute(_CX2, _Cy2, 2.0)[1], atol=1e-8)", "hidden": True},
            {"call": "ridge_loocv(_CX, _Cy, 1.0)", "check": "isinstance(out[0], float) and np.shape(out[1]) == (40,)", "hidden": True},
        ],
        "answer": r"""Removing point $i$ is a rank-one downdate of $A = X^\top X+\lambda I$. By Sherman–Morrison, $\hat w_{(-i)} = \hat w - A^{-1}x_i\,e_i/(1-H_{ii})$ with $e_i = y_i - x_i^\top\hat w$, so
$$r_i = y_i - x_i^\top\hat w_{(-i)} = \frac{e_i}{1-H_{ii}},\qquad H_{ii} = x_i^\top A^{-1}x_i.$$
One fit gives every leave-one-out residual. High-leverage points ($H_{ii}\to1$) have tiny training residuals but large LOO residuals.

- Compute only $\mathrm{diag}(H)$: `einsum("ij,ji->i", X, solve(A, X.T))`, never the $n\times n$ matrix. Cost $O(nd^2+d^3)$ instead of $n$ refits.
- The same identity holds for any linear smoother that refits "self-consistently" (OLS, ridge, kernel ridge with $H=K(K+\lambda I)^{-1}$, smoothing splines). It does not hold exactly for the lasso or trees. With an unpenalized intercept, use the augmented design with the intercept left out of the penalty.
- **GCV** replaces each $H_{ii}$ by the average $\mathrm{tr}(H)/n$ (the effective degrees of freedom over $n$): rotation-invariant and cheaper (ESL §7.10).
- Choosing $k$ in $k$-fold CV: large $k$ (LOO) has low pessimistic bias, since each fit uses $n-1$ points, but costs more for non-linear models and can have higher variance, because the $n$ fits are nearly identical and their errors highly correlated. $k=5$ or $10$ is the usual compromise. For accuracy, each LOO fold scores 0 or 1, but the average over $n$ folds is still a valid estimate.
- Pitfall: dividing by $1+H_{ii}$, or returning the training residuals $e_i$.""",
        "hints": ["Removing one row is a rank-one change of X^T X + lam I: use Sherman-Morrison.", "You only need the diagonal of the hat matrix."],
        "source": "https://hastie.su.domains/ElemStatLearn/",
        "links": [{"label": "ESL (Hastie, Tibshirani, Friedman), §7.10", "url": "https://hastie.su.domains/ElemStatLearn/"}, {"label": "Raschka: the k in k-fold CV", "url": "https://sebastianraschka.com/books/ml-q-and-ai-chapters/ch28/"}],
    },
    # ================================================================== Recall / math / intuition
    {
        "id": "ml-least-squares-gaussian-mle",
        "type": "math",
        "track": "ml",
        "concept": "Linear models",
        "title": "Least squares as Gaussian MLE, ridge as MAP",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Assume $y_i = w^\top x_i + \varepsilon_i$ with $\varepsilon_i \sim \mathcal N(0,\sigma^2)$ i.i.d. Show that the MLE of $w$ is ordinary least squares and give the MLE of $\sigma^2$. Then add the prior $w\sim\mathcal N(0,\tau^2 I)$ and show the MAP estimate is ridge regression. What is $\lambda$? What changes with Laplace noise or a Laplace prior?""",
        "answer": r"""Log-likelihood: $\ell(w,\sigma^2) = -\frac n2\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\|y - Xw\|^2$. For any $\sigma^2$, maximizing over $w$ means minimizing $\|y-Xw\|^2$, so $\hat w = (X^\top X)^{-1}X^\top y$. Setting $\partial\ell/\partial\sigma^2=0$: $\hat\sigma^2 = \frac1n\|y-X\hat w\|^2$ (biased; $\mathrm{RSS}/(n-p)$ is unbiased).

MAP: $\log p(w\mid y) = -\frac{1}{2\sigma^2}\|y-Xw\|^2 - \frac{1}{2\tau^2}\|w\|^2 + c$. Multiply by $-2\sigma^2$: minimize $\|y-Xw\|^2 + \frac{\sigma^2}{\tau^2}\|w\|^2$, i.e. ridge with $\lambda = \sigma^2/\tau^2$: noisier data or a tighter prior means more shrinkage. With a Gaussian prior the full posterior is Gaussian, covariance $(X^\top X/\sigma^2 + I/\tau^2)^{-1}$, and its mean equals the mode.

Laplace prior gives L1 (lasso) as MAP. Laplace noise gives absolute loss (median regression, robust to outliers). Gauss–Markov: OLS is BLUE without normality; $\mathrm{Cov}(\hat w)=\sigma^2(X^\top X)^{-1}$.""",
        "key_points": [
            "Gaussian log-likelihood is -||y - Xw||^2/(2 sigma^2) + const, so the MLE is the OLS solution (X^T X)^{-1} X^T y",
            "MLE of sigma^2 is RSS/n (biased); RSS/(n-p) is unbiased",
            "Gaussian prior N(0, tau^2 I) adds -||w||^2/(2 tau^2), so MAP = ridge",
            "lambda = sigma^2 / tau^2",
            "Laplace prior gives lasso; Laplace noise gives absolute (L1) loss / median regression",
        ],
    },
    {
        "id": "ml-logistic-loss-convexity",
        "type": "math",
        "track": "ml",
        "concept": "Linear models",
        "title": "Logistic loss: gradient, Hessian, convexity, separability",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""For logistic regression with $p_i=\sigma(w^\top x_i)$, $y_i\in\{0,1\}$ and mean negative log-likelihood $L(w)$, derive $\nabla L$ and $\nabla^2 L$ and show $L$ is convex. What happens to the MLE on linearly separable data? Why is squared error on $\sigma(w^\top x)$ a worse objective?""",
        "answer": r"""With $z_i = w^\top x_i$: $\ell_i = -y_i\log\sigma(z_i) - (1-y_i)\log(1-\sigma(z_i)) = \log(1+e^{z_i}) - y_iz_i$. So $\partial\ell_i/\partial z_i = \sigma(z_i) - y_i$ and
$$\nabla L = \tfrac1n X^\top(p-y),\qquad \nabla^2 L = \tfrac1n X^\top S X,\ S=\mathrm{diag}(p_i(1-p_i)).$$
For any $v$, $v^\top\nabla^2L\,v = \frac1n\sum_i p_i(1-p_i)(v^\top x_i)^2\ge0$: convex, strictly if $X$ has full column rank. Newton's method on it is IRLS (weighted least squares with weights $p(1-p)$).

Separable data: some $w$ classifies every point with positive margin; scaling $w\to cw$, $c\to\infty$, drives every $\ell_i\to0$, so the infimum 0 is not attained and $\|w\|$ diverges. GD's direction converges to the hard-margin SVM solution (Soudry et al., 2018). Fix with L2 or early stopping.

Squared error $(\sigma(z)-y)^2$ is non-convex in $w$, and its gradient carries a factor $\sigma'(z)$, which vanishes when the model is confidently wrong. Cross-entropy cancels that factor.""",
        "key_points": [
            "per-example loss log(1+e^z) - y z, with derivative sigma(z) - y; gradient X^T (p - y)/n",
            "Hessian X^T diag(p(1-p)) X / n is PSD, so the loss is convex (strictly if X has full column rank)",
            "Newton's method on the logistic loss is IRLS",
            "separable data: loss goes to 0 only as ||w|| -> infinity, so no finite MLE; GD direction converges to max-margin; regularize",
            "squared error on the sigmoid is non-convex and its gradient has a sigma'(z) factor that vanishes when confidently wrong",
        ],
    },
    {
        "id": "ml-glm-exponential-family",
        "type": "math",
        "track": "ml",
        "concept": "Linear models",
        "title": "GLMs: Poisson regression and why every GLM has the same gradient",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""A generalized linear model assumes $p(y;\eta) = b(y)\exp\big(\eta\,T(y) - a(\eta)\big)$ with natural parameter $\eta = \theta^\top x$ and prediction $\mu = \mathbb E[T(y)\mid x]$.

(a) Write the Poisson distribution in this form: give $b(y)$, $\eta$, $T(y)$, $a(\eta)$ and the canonical response function $\mu = g(\eta)$.
(b) For $T(y) = y$, show that the gradient of the negative log-likelihood is $\sum_i(\mu_i - y_i)x_i$ and that the NLL is convex in $\theta$.
(c) Which models do the Gaussian and Bernoulli cases give, and what single update rule do they all share?""",
        "answer": r"""(a) $p(y;\lambda)=\frac{e^{-\lambda}\lambda^y}{y!}=\frac{1}{y!}\exp(y\log\lambda-\lambda)$. So $b(y)=1/y!$, $T(y)=y$, $\eta=\log\lambda$, $a(\eta)=e^\eta$. The canonical response is $\mu=a'(\eta)=e^{\eta}$: Poisson regression predicts $\lambda=\exp(\theta^\top x)$ (log link), so effects are multiplicative and predictions stay positive.

(b) Two identities follow from differentiating $\int p(y;\eta)\,dy = 1$ under the integral: $a'(\eta)=\mathbb E[T(y)]$ and $a''(\eta)=\mathrm{Var}[T(y)]$. The NLL is $\ell(\theta)=\sum_i[a(\theta^\top x_i)-y_i\theta^\top x_i-\log b(y_i)]$, so
$$\nabla\ell=\sum_i\big(a'(\eta_i)-y_i\big)x_i=\sum_i(\mu_i-y_i)x_i,\qquad \nabla^2\ell=\sum_i a''(\eta_i)\,x_ix_i^\top\succeq0,$$
because $a''$ is a variance. The NLL is therefore convex (strictly so if the $x_i$ span $\mathbb R^d$), and Newton's method is IRLS with weights $a''(\eta_i)$.

(c) Gaussian with unit variance: $\eta=\mu$, $a=\eta^2/2$, giving linear regression. Bernoulli: $\eta=\log\frac{\phi}{1-\phi}$, $a=\log(1+e^\eta)$, $\mu=\sigma(\eta)$, giving logistic regression. All share the SGD step $\theta\leftarrow\theta+\alpha(y_i-\mu_i)x_i$: target minus prediction, times input.

Practice: count data with variance above the mean (overdispersion) need negative binomial or quasi-Poisson. Exposure (time at risk) enters as an offset, $\eta=\theta^\top x+\log t$. Ordered categories need ordinal regression, not Poisson.""",
        "key_points": [
            "Poisson: p(y) = (1/y!) exp(y log lambda - lambda), so eta = log lambda, T(y) = y, a(eta) = e^eta, b(y) = 1/y!",
            "canonical response mu = a'(eta) = exp(theta^T x) (log link)",
            "a'(eta) = E[T(y)], which gives the NLL gradient sum_i (mu_i - y_i) x_i",
            "Hessian sum_i a''(eta_i) x_i x_i^T with a''(eta) = Var[T(y)] >= 0, so the NLL is convex; Newton = IRLS",
            "Gaussian gives linear regression and Bernoulli gives logistic regression, all with the update theta += alpha (y - mu) x",
        ],
        "source": "https://cs229.stanford.edu/summer2019/ps1.pdf",
        "links": [{"label": "CS229 PS1: Poisson regression, GLM convexity", "url": "https://cs229.stanford.edu/summer2019/ps1.pdf"}],
    },
    {
        "id": "ml-perceptron-mistake-bound",
        "type": "math",
        "track": "ml",
        "concept": "Linear models",
        "title": "Perceptron convergence: the (R/γ)² mistake bound",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""The perceptron (no bias) starts at $w_0=0$ and, whenever $y_i w^\top x_i\le 0$, updates $w\leftarrow w+y_ix_i$. Suppose $\|x_i\|\le R$ for all $i$, and some unit vector $u$ satisfies $y_i u^\top x_i\ge\gamma>0$ for all $i$. Prove that the perceptron makes at most $(R/\gamma)^2$ mistakes, in any order and over any number of passes. What does the bound not depend on, and what happens when the data are not separable?""",
        "answer": r"""Let $w_k$ be the weights after $k$ mistakes.

1. **Alignment grows linearly.** A mistake on $(x_i,y_i)$ gives $u^\top w_{k+1}=u^\top w_k+y_iu^\top x_i\ge u^\top w_k+\gamma$, so $u^\top w_k\ge k\gamma$.
2. **Norm grows at most like $\sqrt k$.** $\|w_{k+1}\|^2=\|w_k\|^2+2y_iw_k^\top x_i+\|x_i\|^2\le\|w_k\|^2+R^2$, because $y_iw_k^\top x_i\le0$ on a mistake. So $\|w_k\|^2\le kR^2$.
3. **Combine with Cauchy–Schwarz:** $k\gamma\le u^\top w_k\le\|w_k\|\le\sqrt k\,R$, so $k\le R^2/\gamma^2$.

The bound does not depend on the number of examples, the dimension (so it holds for the kernel perceptron in an infinite-dimensional feature space, with $R^2\ge k(x,x)$), the order of presentation, or a learning rate (from $w_0=0$ any step size only rescales $w$). It is invariant to rescaling the data, since $R$ and $\gamma$ scale together. Only the normalized margin $\gamma/R$ matters, the same quantity behind margin-based generalization bounds.

Non-separable data: the perceptron never converges and cycles. Freund & Schapire (1999) bound the mistakes by $((R+D)/\gamma)^2$, where $D$ is the total hinge shortfall $\sqrt{\sum_i\max(0,\gamma-y_iu^\top x_i)^2}$. In practice use the averaged or voted perceptron, which also generalizes better. The perceptron is SGD with step 1 on the loss $\max(0,-y\,w^\top x)$. A bias is handled by appending a constant feature, which increases $R$.""",
        "key_points": [
            "each mistake increases u^T w by at least gamma, so u^T w_k >= k gamma",
            "each mistake increases ||w||^2 by at most R^2 because y w^T x <= 0 on a mistake, so ||w_k||^2 <= k R^2",
            "Cauchy-Schwarz: k gamma <= ||w_k|| <= sqrt(k) R, hence k <= (R/gamma)^2",
            "the bound is independent of n, the dimension (so it kernelizes) and data order, and invariant to rescaling x",
            "non-separable data: no convergence; averaged/voted perceptron and the Freund-Schapire bound with hinge shortfall",
        ],
        "source": "https://www.cs.cmu.edu/~mgormley/courses/10601-s25/handout/exam1_practice_solutions.pdf",
        "links": [{"label": "CMU 10-601 practice problems (perceptron)", "url": "https://www.cs.cmu.edu/~mgormley/courses/10601-s25/handout/exam1_practice_solutions.pdf"}],
    },
    {
        "id": "ml-lda-vs-logistic",
        "type": "recall",
        "track": "ml",
        "concept": "Nearest neighbors & Bayes",
        "title": "LDA vs logistic regression",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Compare linear discriminant analysis (LDA) and logistic regression. Show why LDA yields a linear decision boundary, explain the relationship between their assumptions, and say when you would prefer each.""",
        "answer": r"""LDA is **generative**: $x\mid y=k\sim\mathcal N(\mu_k,\Sigma)$ with a **shared** covariance and priors $\pi_k$. The quadratic terms $x^\top\Sigma^{-1}x$ cancel in the log-ratio, so
$$\log\frac{p(y=1\mid x)}{p(y=0\mid x)} = w^\top x + b,\quad w=\Sigma^{-1}(\mu_1-\mu_0),\ b = -\tfrac12(\mu_1^\top\Sigma^{-1}\mu_1-\mu_0^\top\Sigma^{-1}\mu_0)+\log\tfrac{\pi_1}{\pi_0}.$$
So LDA implies a logistic posterior. Logistic regression is **discriminative**: it fits $p(y\mid x)$ directly by conditional likelihood, assuming only linear log-odds, which also holds for many other class-conditionals (any exponential family with shared dispersion). LDA's assumption is strictly stronger.

Trade-offs: if the Gaussian assumption holds, LDA is more statistically efficient (it also uses $p(x)$), has a closed form, handles perfectly separable data without diverging, and works with unlabeled data. Under misspecification (heavy tails, outliers, categorical features) LR is more robust and is asymptotically better. Ng & Jordan (2002), for naive Bayes vs LR: the generative model approaches its (higher) asymptotic error with far fewer samples, so generative can win at small $n$ and discriminative at large $n$. Unequal covariances give QDA (quadratic boundary). Fisher's LDA also doubles as supervised dimensionality reduction.""",
        "key_points": [
            "LDA models p(x|y) as Gaussians with a shared covariance; logistic regression models p(y|x) directly",
            "shared covariance cancels quadratic terms, so LDA's log-odds are linear with w = Sigma^{-1}(mu1 - mu0)",
            "LDA implies a logistic posterior but not conversely: LR's assumption is weaker",
            "LDA is more efficient when its assumption holds or n is small; LR is more robust to misspecification and better asymptotically",
            "LDA stays stable on separable data where the LR MLE diverges; unequal covariances give QDA",
        ],
    },
    {
        "id": "ml-naive-bayes-assumptions",
        "type": "recall",
        "track": "ml",
        "concept": "Nearest neighbors & Bayes",
        "title": "Naive Bayes: the assumption, smoothing, and when it breaks",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""What exactly is "naive" about naive Bayes? Why does it often classify well even though the assumption is false, and when does that break? Explain Laplace (add-$\alpha$) smoothing, Bernoulli vs multinomial event models for text, and how naive Bayes relates to logistic regression.""",
        "answer": r"""**Assumption.** Features are conditionally independent given the class: $p(x\mid y)=\prod_jp(x_j\mid y)$. This needs $O(Kd)$ parameters instead of exponentially many, and fitting is one pass of counting (closed-form MLE).

**Why it still classifies well.** A classifier needs only the argmax (the sign of the log-odds) to be right. Dependence mostly distorts the *magnitude* of the posterior: correlated evidence is counted several times, so probabilities are pushed toward 0 or 1 and badly calibrated, while the ranking often survives (Domingos & Pazzani, 1997). It breaks when many correlated features push in the same direction and outvote a few independent ones. A feature duplicated $k$ times gets $k$ votes, which can flip decisions.

**Laplace smoothing.** The MLE $\hat p(w\mid y)=\mathrm{count}(w,y)/\mathrm{total}(y)$ is zero for a word never seen with class $y$. One such word then sets $\log p=-\infty$ and vetoes the class whatever the other evidence. Add-$\alpha$ smoothing gives $(\mathrm{count}(w,y)+\alpha)/(\mathrm{total}(y)+\alpha|V|)$; $\alpha=1$ is Laplace. It is the posterior mean under a symmetric Dirichlet($\alpha$) prior. Always compute in log space.

**Event models.** Bernoulli NB models presence or absence of every vocabulary word, so absent words contribute $\log(1-p)$. Multinomial NB models word counts, and only words that occur contribute. Multinomial usually wins on longer documents (McCallum & Nigam, 1998).

**vs logistic regression.** For Bernoulli and multinomial features (and Gaussians with shared variances) the NB log-odds are linear in $x$: the same hypothesis class as LR. NB fits it by joint likelihood, LR by conditional likelihood. Ng & Jordan (2002): NB approaches its (higher) asymptotic error with $O(\log d)$ examples, LR needs $O(d)$. So NB is a strong small-data baseline (text), and LR wins with enough data.""",
        "key_points": [
            "assumes features are conditionally independent given the class: p(x|y) = prod_j p(x_j|y), fit by counting",
            "classification needs only the argmax: dependence mostly distorts probabilities (overconfident, poorly calibrated); duplicated or correlated evidence is counted repeatedly and can flip decisions",
            "add-alpha smoothing (count + alpha)/(total + alpha|V|) stops an unseen word from zeroing a class; it is a Dirichlet-prior estimate",
            "Bernoulli NB models presence/absence of every vocabulary word; multinomial NB models counts and only present words contribute",
            "NB and LR share a linear log-odds form; NB fits joint likelihood, LR conditional; NB converges faster (small n), LR has lower asymptotic error (Ng & Jordan)",
        ],
        "source": "https://huyenchip.com/ml-interviews-book/contents/8.1.2-questions.html",
        "links": [{"label": "Chip Huyen, ML interviews 8.1.2", "url": "https://huyenchip.com/ml-interviews-book/contents/8.1.2-questions.html"}],
    },
    {
        "id": "ml-ridge-svd-shrinkage",
        "type": "math",
        "track": "ml",
        "concept": "Regularization",
        "title": "Ridge in the SVD basis and effective degrees of freedom",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Let $X = USV^\top$ be the thin SVD with singular values $s_j$. Express the ridge estimate $\hat w_\lambda = (X^\top X+\lambda I)^{-1}X^\top y$ and its fitted values in this basis. Interpret what ridge does to each direction, compare with principal-components regression, and define the effective degrees of freedom.""",
        "answer": r"""$X^\top X + \lambda I = V(S^2+\lambda I)V^\top$ on the row space (the orthogonal complement contributes nothing because $X^\top y$ lies in the row space). Hence
$$\hat w_\lambda = V\,\mathrm{diag}\!\Big(\frac{s_j}{s_j^2+\lambda}\Big)U^\top y,\qquad \hat y = X\hat w_\lambda = \sum_j u_j\,\frac{s_j^2}{s_j^2+\lambda}\,u_j^\top y.$$
OLS keeps each coordinate $u_j^\top y$ with factor 1; ridge multiplies it by $s_j^2/(s_j^2+\lambda)\in(0,1)$. Directions with small singular values (low variance in the inputs, where the OLS estimate has variance $\propto 1/s_j^2$) are shrunk the most. PCR uses a hard 0/1 filter (keep the top $k$), so ridge is its smooth version.

Effective dof: $\mathrm{df}(\lambda) = \mathrm{tr}\,H_\lambda = \mathrm{tr}\,X(X^\top X+\lambda I)^{-1}X^\top = \sum_j \frac{s_j^2}{s_j^2+\lambda}$, decreasing from $\mathrm{rank}(X)$ at $\lambda=0$ to 0 as $\lambda\to\infty$. The condition number improves from $s_{\max}^2/s_{\min}^2$ to $(s_{\max}^2+\lambda)/(s_{\min}^2+\lambda)$. Ridge shrinks but never zeros a coefficient.""",
        "key_points": [
            "w_lambda = V diag(s_j/(s_j^2 + lambda)) U^T y",
            "fitted values shrink each u_j component by s_j^2/(s_j^2 + lambda)",
            "small-singular-value (low-variance) directions are shrunk most; ridge is a smooth version of PCR's hard cutoff",
            "effective dof = tr(H) = sum_j s_j^2/(s_j^2 + lambda), from rank(X) to 0",
            "lambda improves conditioning; ridge never sets coefficients exactly to zero",
        ],
    },
    {
        "id": "ml-l1-vs-l2",
        "type": "recall",
        "track": "ml",
        "concept": "Regularization",
        "title": "L1 vs L2: sparsity, priors, correlated features",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Compare L1 and L2 regularization for linear models. Why does L1 give exactly sparse solutions (give a geometric and an analytic argument)? What priors do they correspond to? How does each behave with strongly correlated features?""",
        "answer": r"""**Geometry.** In constrained form, minimize the loss subject to $\|w\|_1\le t$ or $\|w\|_2\le t$. Elliptical loss contours generically first touch the L1 ball (a cross-polytope) at a vertex or low-dimensional face, where some coordinates are 0. The L2 ball is smooth, so the tangent point generically has all coordinates nonzero.

**Analytic.** For an orthonormal design, lasso gives soft-thresholding $\hat w_j=\mathrm{sign}(z_j)(|z_j|-\lambda)_+$ (exact zeros) while ridge gives $z_j/(1+\lambda)$ (proportional shrinkage). Subgradient view: $\partial|w_j|$ at 0 is $[-1,1]$, so $w_j=0$ is optimal whenever $|x_j^\top r|/n\le\lambda$. The L2 gradient $2\lambda w_j$ vanishes at 0, so it exerts no pull toward exactly zero.

**Bayes.** L2 is MAP under a Gaussian prior, L1 under a Laplace prior. Sparsity is a property of the MAP mode; the Laplace posterior mean is not sparse.

**Correlated features.** Ridge spreads weight evenly across a correlated group (grouping effect, stable). Lasso tends to pick one member arbitrarily, unstable across resamples, and selects at most $n$ features when $p>n$. The elastic net fixes both. L1 is non-smooth, so it is solved by coordinate descent or proximal methods.""",
        "key_points": [
            "the L1 ball has corners on the axes, and loss contours generically touch it there, giving exact zeros; the L2 ball is smooth",
            "orthonormal design: lasso soft-thresholds sign(z)(|z| - lambda)_+, ridge scales z/(1+lambda)",
            "subgradient of |w| at 0 is [-1, 1], so w_j = 0 is optimal when |x_j^T r|/n <= lambda",
            "L2 = Gaussian-prior MAP, L1 = Laplace-prior MAP (sparsity holds for the mode, not the posterior mean)",
            "correlated features: ridge spreads weight across the group, lasso picks one arbitrarily (unstable) and selects at most n features when p > n",
        ],
    },
    {
        "id": "ml-invent-elastic-net",
        "type": "intuition",
        "track": "ml",
        "concept": "Regularization",
        "title": "Invent the elastic net",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""You run the lasso on genomics data with $p = 20{,}000$ genes and $n = 200$ samples, and genes come in tightly correlated groups. Two problems: (1) the selected set changes almost completely across bootstrap resamples, and (2) the model can never select more than 200 genes. Propose a minimal change to the penalty that fixes both, and explain why it works.""",
        "answer": r"""Add a ridge term: the **elastic net**
$$\min_w \tfrac{1}{2n}\|y-Xw\|^2 + \lambda_1\|w\|_1 + \tfrac{\lambda_2}{2}\|w\|_2^2.$$

- **Uniqueness and stability.** The L2 term makes the objective strictly convex, so the solution is unique even when $p\gg n$ or columns are collinear. Lasso's arbitrariness among correlated features comes from a flat set of equally good solutions.
- **Grouping effect.** For two features with correlation $\rho$, the elastic net bounds the coefficient gap by a quantity $\propto\sqrt{2(1-\rho)}/\lambda_2$ (Zou & Hastie, 2005). Identical features get identical weights, so correlated genes enter and leave together instead of one random representative. Selection becomes stable across resamples.
- **More than $n$ features.** The problem is a lasso on augmented data $X^* \propto [X;\ \sqrt{\lambda_2}\,I]$, $y^*=[y;0]$, which has $n+p$ rows and full column rank, so up to $p$ features can be active.
- **Sparsity kept.** The L1 part still produces exact zeros via soft-thresholding: $w_j = S(\rho_j,\lambda_1)/(z_j+\lambda_2)$ in coordinate descent.

Practice: parameterize as $\lambda[\alpha\|w\|_1 + \frac{1-\alpha}{2}\|w\|^2]$ and tune both by CV. The "naive" version double-shrinks, which Zou & Hastie correct by rescaling by $(1+\lambda_2)$. If groups are known in advance, group lasso is the alternative.""",
        "key_points": [
            "add an L2 penalty to the L1 penalty (elastic net)",
            "the L2 term makes the objective strictly convex, so the solution is unique",
            "grouping effect: correlated features get similar coefficients and enter or leave together, so selection is stable",
            "equivalent to a lasso on augmented data [X; sqrt(lambda2) I] with n+p rows, so it can select more than n features",
            "the L1 part still gives exact zeros (soft-threshold divided by z_j + lambda2)",
        ],
    },
    {
        "id": "ml-bias-variance-derivation",
        "type": "math",
        "track": "ml",
        "concept": "Generalization",
        "title": "Derive the bias-variance decomposition",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Let $y = f(x)+\varepsilon$ with $\mathbb E\varepsilon = 0$, $\mathrm{Var}\,\varepsilon=\sigma^2$, and let $\hat f_D$ be trained on a random dataset $D$ independent of the test noise. Derive the decomposition of $\mathbb E_{D,\varepsilon}[(y-\hat f_D(x))^2]$ at a fixed $x$, showing exactly why each cross term vanishes. Does an analogous additive decomposition hold for 0-1 loss?""",
        "answer": r"""Let $\bar f(x) = \mathbb E_D[\hat f_D(x)]$. Write
$$y - \hat f_D = \varepsilon + (f - \bar f) + (\bar f - \hat f_D).$$
Square and take expectations:
- $\mathbb E\varepsilon^2 = \sigma^2$ (noise);
- $(f-\bar f)^2$ is deterministic: **bias**$^2$;
- $\mathbb E_D(\bar f - \hat f_D)^2$: **variance**.

Cross terms: $\mathbb E[\varepsilon\,(f-\bar f)] = 0$ and $\mathbb E[\varepsilon(\bar f-\hat f_D)]=\mathbb E\varepsilon\cdot\mathbb E(\bar f-\hat f_D) = 0$, because the test noise is zero-mean and independent of $D$. And $\mathbb E_D[(f-\bar f)(\bar f-\hat f_D)] = (f-\bar f)\,\mathbb E_D[\bar f-\hat f_D] = 0$ by definition of $\bar f$. So
$$\mathbb E[(y-\hat f_D)^2] = \sigma^2 + (f-\bar f)^2 + \mathrm{Var}_D[\hat f_D].$$
Average over $x$ for the global version. Examples: larger ridge $\lambda$ or larger $k$ in k-NN raises bias and lowers variance (k-NN variance $\approx\sigma^2/k$). Bagging lowers variance, not bias.

0-1 loss: there is no clean additive decomposition. In the definitions of Domingos (2000) and others, bias and variance interact: where the main prediction is wrong (biased), variance can *reduce* error. The U-shaped tradeoff is also not the whole story (double descent).""",
        "key_points": [
            "define f_bar(x) = E_D[f_hat_D(x)] and split y - f_hat = eps + (f - f_bar) + (f_bar - f_hat_D)",
            "result: sigma^2 + (f - f_bar)^2 + E_D[(f_hat_D - f_bar)^2] (noise + bias^2 + variance)",
            "noise cross terms vanish because test noise is zero-mean and independent of D",
            "the bias-variance cross term vanishes because E_D[f_bar - f_hat_D] = 0",
            "sigma^2 is irreducible; no clean additive decomposition for 0-1 loss (variance can reduce error when biased)",
        ],
    },
    {
        "id": "ml-curse-of-dimensionality",
        "type": "recall",
        "track": "ml",
        "concept": "Generalization",
        "title": "Curse of dimensionality, concretely",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Give three or four concrete, quantitative manifestations of the curse of dimensionality and their consequences for nearest-neighbor and kernel methods. Why do ML methods still work on high-dimensional data like images?""",
        "answer": r"""1. **Volume lives in the shell.** The fraction of a unit ball's volume within radius $1-\epsilon$ is $(1-\epsilon)^d\to0$. A standard Gaussian in $\mathbb R^d$ concentrates on a thin shell of radius $\approx\sqrt d$ with $O(1)$ thickness, so "typical" points are nowhere near the mode.
2. **Distances concentrate.** For i.i.d. coordinates, $\|x-x'\|\approx\sqrt{2d}\,\sigma$ with relative spread $O(1/\sqrt d)$, so the nearest and farthest neighbors become almost equidistant. k-NN and RBF kernels with a global bandwidth lose contrast. Random vectors are nearly orthogonal (cosine $\sim1/\sqrt d$).
3. **Neighborhoods are not local.** Capturing a fraction $r$ of uniform data in $[0,1]^d$ needs a subcube of edge $r^{1/d}$: 1% of the data in $d=10$ needs edge $0.63$, so "local" averages use most of each feature's range.
4. **Sample complexity.** Covering the space at resolution $\epsilon$ needs $\sim\epsilon^{-d}$ points; minimax rates for $s$-smooth regression are $n^{-2s/(2s+d)}$, which slow drastically with $d$.

Why ML still works: real data has low **intrinsic** dimension (manifolds) and strong structure (smoothness, invariances, compositionality), and models encode that structure: linear models, convolutions, learned representations, regularization. Parametric models' complexity grows with parameters, not exponentially in $d$.""",
        "key_points": [
            "volume concentrates in a thin outer shell ((1-eps)^d -> 0); Gaussian mass sits near radius sqrt(d)",
            "distances concentrate: relative spread of pairwise distances is O(1/sqrt(d)), so nearest neighbors are barely nearer",
            "a neighborhood capturing fraction r of uniform data needs edge r^(1/d) (0.63 for 1% in d=10)",
            "samples needed grow like eps^(-d); nonparametric rates n^(-2s/(2s+d)) slow with d",
            "mitigated by low intrinsic dimension and structural assumptions (manifolds, smoothness, invariances)",
        ],
    },
    {
        "id": "ml-double-descent",
        "type": "math",
        "track": "ml",
        "concept": "Generalization",
        "title": "Double descent in min-norm least squares",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Isotropic linear regression: $x\sim\mathcal N(0,I_p)$, $y=x^\top\beta+\varepsilon$ with $\varepsilon\sim\mathcal N(0,\sigma^2)$, and $n$ training points. Fit ordinary least squares when $p<n$ and the minimum-norm interpolant $\hat w=X^+y$ when $p>n$. Derive the expected excess test risk $\mathbb E\|\hat w-\beta\|^2$ as bias plus variance on each side of $p=n$. Explain why it blows up at $p\approx n$ and why it descends again, and say what label noise, ridge and misspecification do to the curve. (The deep-net, epoch-wise picture is in the dl track.)""",
        "answer": r"""For isotropic $x$ the excess risk of any $\hat w$ is $\mathbb E[(x^\top(\hat w-\beta))^2]=\mathbb E\|\hat w-\beta\|^2$.

**Under-parameterized** ($p<n-1$). $\hat w=\beta+(X^\top X)^{-1}X^\top\varepsilon$ is unbiased. Its variance is $\sigma^2\,\mathbb E\,\mathrm{tr}(X^\top X)^{-1}=\sigma^2\frac{p}{n-p-1}$, using the inverse-Wishart mean $\mathbb E(X^\top X)^{-1}=I/(n-p-1)$.

**Over-parameterized** ($p>n+1$). $\hat w=X^\top(XX^\top)^{-1}(X\beta+\varepsilon)=P\beta+X^\top(XX^\top)^{-1}\varepsilon$, where $P$ projects onto the row space of $X$, a uniformly random $n$-dimensional subspace.
- Bias: $\mathbb E\|(I-P)\beta\|^2=\|\beta\|^2(1-n/p)$, the part of $\beta$ the data never see.
- Variance: $\sigma^2\,\mathbb E\,\mathrm{tr}(XX^\top)^{-1}=\sigma^2\frac{n}{p-n-1}$.

As $n\to\infty$ with $\gamma=p/n$ fixed, the risk is $\sigma^2\frac{\gamma}{1-\gamma}$ for $\gamma<1$ and $\|\beta\|^2(1-\frac1\gamma)+\frac{\sigma^2}{\gamma-1}$ for $\gamma>1$ (Hastie, Montanari, Rosset & Tibshirani, 2019).

**Peak.** Both variance terms diverge as $p\to n$. The smallest singular value of $X$ goes to 0, and the unique interpolant must fit the noise through those near-singular directions, so its norm explodes.

**Second descent.** Past the threshold, the min-norm solution (what GD from zero converges to) spreads the noise over $p$ dimensions. The variance falls like $1/(\gamma-1)$ while the bias rises toward $\|\beta\|^2$.

**What moves the curve.** The peak scales with $\sigma^2$: more label noise makes it worse, and at $\sigma=0$ there is no peak. Optimally tuned ridge removes the peak and makes the risk monotone in $p$ and $n$ (Nakkiran et al., 2020). In this well-specified model the second descent never beats the best under-parameterized risk. When the model sees only some of the relevant features (misspecification, as in the weak-features model of Belkin, Hsu & Xu, 2019), each added feature also removes bias from omitted ones, and the global minimum can lie past the threshold. Lesson: parameter count is a poor complexity measure; the norm of the fitted solution matters.""",
        "key_points": [
            "p < n: OLS is unbiased with variance sigma^2 p/(n - p - 1) (inverse-Wishart mean)",
            "p > n: the min-norm interpolant X^+ y has bias ||beta||^2 (1 - n/p) (the part of beta outside the row space) and variance sigma^2 n/(p - n - 1)",
            "both variances diverge at p ~ n because the smallest singular value of X goes to 0 and the interpolant fits noise through near-singular directions",
            "past the threshold the min-norm solution (GD from zero) spreads the noise over p dimensions, so variance falls like 1/(gamma - 1) while bias rises",
            "the peak grows with label noise and vanishes with optimally tuned ridge; whether the over-parameterized regime wins depends on misspecification (weak-features model)",
        ],
        "source": "https://arxiv.org/abs/1903.08560",
        "links": [{"label": "Hastie et al. 2019: ridgeless least squares", "url": "https://arxiv.org/abs/1903.08560"}, {"label": "Belkin, Hsu & Xu 2019: weak features", "url": "https://arxiv.org/abs/1903.07571"}],
    },
    {
        "id": "ml-svm-margin-dual",
        "type": "math",
        "track": "ml",
        "concept": "Kernels & SVMs",
        "title": "Hard-margin SVM: margin, dual, support vectors",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""For separable data $(x_i,y_i)$, $y_i\in\{\pm1\}$: (a) show that under the canonical scaling $\min_i y_i(w^\top x_i+b)=1$ the geometric margin is $1/\|w\|$; (b) derive the dual of $\min\frac12\|w\|^2$ s.t. $y_i(w^\top x_i+b)\ge1$; (c) identify the support vectors and show where the kernel trick enters. How does the soft-margin (hinge loss, parameter $C$) dual differ?""",
        "answer": r"""(a) The distance from $x_i$ to $\{w^\top x+b=0\}$ is $|w^\top x_i+b|/\|w\|$. Rescaling $(w,b)$ does not move the hyperplane, so fix the closest point's functional margin at 1. The margin is $1/\|w\|$ (width $2/\|w\|$), and maximizing it means minimizing $\frac12\|w\|^2$.

(b) Lagrangian $\mathcal L = \frac12\|w\|^2-\sum_i\alpha_i[y_i(w^\top x_i+b)-1]$, $\alpha_i\ge0$. Stationarity: $w=\sum_i\alpha_iy_ix_i$ and $\sum_i\alpha_iy_i=0$. Substituting:
$$\max_{\alpha\ge0}\ \sum_i\alpha_i-\tfrac12\sum_{i,j}\alpha_i\alpha_jy_iy_j\,x_i^\top x_j\quad\text{s.t. }\sum_i\alpha_iy_i=0.$$
Strong duality holds (convex QP, Slater's condition).

(c) Complementary slackness, $\alpha_i[y_i f(x_i)-1]=0$, means $\alpha_i>0$ only for points exactly on the margin: the **support vectors**. $w$ depends only on them. Data enter only through $x_i^\top x_j$ and $f(x)=\sum_i\alpha_iy_i\,x_i^\top x+b$, so substituting $k(x_i,x_j)$ gives a nonlinear SVM with the same QP.

Soft margin: add slacks $\xi_i\ge0$ and the penalty $C\sum\xi_i$. The dual is identical except for the **box constraint** $0\le\alpha_i\le C$. $\alpha_i=C$ marks margin violators, $0<\alpha_i<C$ marks points exactly on the margin (used to compute $b$), and $\alpha_i=0$ marks the rest.""",
        "key_points": [
            "distance is |w^T x + b|/||w||; canonical scaling gives margin 1/||w||, so maximizing the margin = minimizing ||w||^2/2",
            "stationarity gives w = sum_i alpha_i y_i x_i and sum_i alpha_i y_i = 0",
            "dual: maximize sum alpha_i - 1/2 sum_ij alpha_i alpha_j y_i y_j x_i^T x_j with alpha_i >= 0",
            "complementary slackness: alpha_i > 0 only for points on the margin (support vectors)",
            "data appear only via inner products, so a kernel k(x_i, x_j) can be substituted",
            "soft margin: same dual with box constraint 0 <= alpha_i <= C",
        ],
    },
    {
        "id": "ml-soft-margin-svm",
        "type": "recall",
        "track": "ml",
        "concept": "Kernels & SVMs",
        "title": "Soft-margin SVM: hinge loss, C, support vectors, SVM vs logistic regression",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Write the soft-margin SVM primal with slack variables and show it is the same as L2-regularized hinge loss. What does $C$ control, and what happens as $C\to0$ and $C\to\infty$? Classify training points by their dual variables, explain why the leave-one-out error is at most $\#\text{SV}/n$, and compare the SVM with logistic regression.""",
        "answer": r"""**Primal.** $\min_{w,b,\xi}\ \frac12\|w\|^2+C\sum_i\xi_i$ s.t. $y_i(w^\top x_i+b)\ge1-\xi_i$, $\xi_i\ge0$. For fixed $(w,b)$ the best slack is $\xi_i=\max(0,1-y_if(x_i))$, so the problem is $\min\sum_i\max(0,1-y_if(x_i))+\frac{1}{2C}\|w\|^2$: hinge loss with L2 penalty, $\lambda=1/(nC)$ in the averaged form that Pegasos uses.

**$C$.** Large $C$ makes margin violations expensive: on separable data it approaches the hard margin, with lower bias, higher variance and sensitivity to outliers and label noise. Small $C$ widens the margin, puts more points inside it (more support vectors) and regularizes more; as $C\to0$, $w\to0$. Tune $C$ (and the kernel width) on a log grid by cross-validation.

**Dual variables** ($0\le\alpha_i\le C$, from the KKT conditions):
- $\alpha_i=0$: $y_if(x_i)\ge1$, outside the margin; deleting the point changes nothing.
- $0<\alpha_i<C$: $y_if(x_i)=1$, exactly on the margin; these determine $b$.
- $\alpha_i=C$: $y_if(x_i)\le1$, inside the margin or misclassified ($\xi_i>0$).

**LOO bound.** If a left-out point is not a support vector, retraining without it gives the same solution (its constraint was inactive), and it was classified correctly with margin at least 1. So leave-one-out errors can only occur at support vectors: $\text{LOO error}\le\#\text{SV}/n$. A sparse solution is evidence of good generalization.

**vs logistic regression.** Both are L2-regularized linear (or kernel) models with convex surrogates of the 0-1 loss. Hinge is exactly zero beyond margin 1, which gives a sparse dual and cheap kernel prediction. Its population minimizer is $\mathrm{sign}(2p-1)$, so SVM scores are not probabilities and need Platt scaling. Log loss is never zero, so every point contributes; its minimizer is the log-odds, giving probability estimates and a natural softmax multiclass extension. In practice their accuracy is usually similar. Variant: the squared hinge (L2-SVM) makes the $\xi\ge0$ constraint redundant, and its dual replaces $K$ by $K+I/C$ with no upper bound on $\alpha$.""",
        "key_points": [
            "at the optimum xi_i = max(0, 1 - y_i f(x_i)), so soft-margin SVM = hinge loss + (1/2C)||w||^2 (lambda ~ 1/C)",
            "large C: fewer violations, approaches hard margin, higher variance and outlier sensitivity; small C: wider margin, more support vectors, more regularization",
            "alpha_i = 0 outside the margin; 0 < alpha_i < C exactly on the margin (determines b); alpha_i = C inside the margin or misclassified",
            "removing a non-support vector leaves the solution unchanged, so LOO error <= #SV / n",
            "vs logistic regression: hinge is zero beyond margin 1 (sparse dual, minimizer sign(2p-1), no probabilities without Platt); log loss uses every point and estimates the log-odds",
        ],
        "source": "https://www.cs.cmu.edu/~aarti/Class/10701/exams/midterm2010f_sol.pdf",
        "links": [{"label": "CMU 10-701 F10 midterm (SVM questions)", "url": "https://www.cs.cmu.edu/~aarti/Class/10701/exams/midterm2010f_sol.pdf"}],
    },
    {
        "id": "ml-invent-kernel-trick",
        "type": "intuition",
        "track": "ml",
        "concept": "Kernels & SVMs",
        "title": "Invent the kernel trick",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Your linear classifier fails on 2-D data whose classes are separated by a circle. Adding all monomials of degree $\le3$ as features works, but for $d=1000$ raw features that feature map has about $1.7\times10^8$ dimensions. Propose a way to get the benefit of such a feature map without ever constructing it. What property of the learning algorithm makes this possible, what condition must the replacement function satisfy, and what does it cost?""",
        "answer": r"""Many algorithms (SVM dual, ridge, perceptron, PCA, k-means) touch data only through **inner products**. By the representer theorem their solution lies in the span of the mapped training points, $w=\sum_i\alpha_i\phi(x_i)$, so a prediction is $\sum_i\alpha_i\langle\phi(x_i),\phi(x)\rangle$. You therefore never need $\phi$ itself, only $k(x,z)=\langle\phi(x),\phi(z)\rangle$ computed cheaply in input space.

Example: $(x^\top z+c)^3$ equals the inner product of a (scaled) map onto all monomials of degree $\le3$, at $O(d)$ cost instead of $O(d^3)$. For the circle, degree 2 suffices: $x_1^2+x_2^2$ is in the feature space.

Validity: $k$ must be symmetric positive semidefinite, meaning every Gram matrix is PSD (Mercer/Moore–Aronszajn). Then a feature space, the RKHS, is guaranteed to exist, possibly infinite-dimensional (RBF). Non-PSD "kernels" break convexity of the SVM dual.

Cost moves from feature dimension to sample size: $O(n^2)$ memory for the Gram matrix, $O(n^2)$–$O(n^3)$ training, and prediction is a sum over training points or support vectors. At scale use Nyström or random Fourier features to get back to an explicit low-dimensional map.""",
        "key_points": [
            "the algorithm only needs inner products between examples (dual form / representer theorem: w = sum alpha_i phi(x_i))",
            "replace <phi(x), phi(z)> by a kernel computed in input space, e.g. (x^T z + c)^3 in O(d)",
            "the kernel must be symmetric PSD (Mercer), which guarantees a feature space exists, possibly infinite (RBF)",
            "cost moves to n: O(n^2) Gram matrix, up to O(n^3) training, predictions sum over training/support points",
            "scalable approximations: Nystrom, random Fourier features",
        ],
    },
    {
        "id": "ml-kernel-closure",
        "type": "math",
        "track": "ml",
        "concept": "Kernels & SVMs",
        "title": "Which functions are valid kernels? Closure rules and the RBF proof",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Let $k_1,k_2$ be valid (positive semidefinite) kernels on $\mathbb R^d$, $a>0$, $f:\mathbb R^d\to\mathbb R$ any function, $\varphi:\mathbb R^d\to\mathbb R^p$ any map and $k_3$ a kernel on $\mathbb R^p$. Which of these are necessarily valid kernels: $k_1+k_2$; $k_1-k_2$; $a k_1$; $-a k_1$; $k_1k_2$; $f(x)f(z)$; $k_3(\varphi(x),\varphi(z))$; $p(k_1)$ for a polynomial $p$ with nonnegative coefficients; $\exp(k_1)$? Justify each, then use the rules to prove that $\exp(-\gamma\|x-z\|^2)$ is a valid kernel.""",
        "answer": r"""Criterion (Mercer, finite form): $k$ is valid iff every Gram matrix $K_{ij}=k(x_i,x_j)$ is symmetric PSD.

- **$k_1+k_2$: valid.** $v^\top(K_1+K_2)v\ge0$.
- **$k_1-k_2$: not necessarily.** Take $k_2=2k_1$: on a single point with $k_1(x,x)>0$ the $1\times1$ Gram matrix is negative.
- **$ak_1$: valid. $-ak_1$: not valid** (negative diagonal).
- **$k_1k_2$: valid** by the Schur product theorem. Write $K_1=\sum_a\lambda_au_au_a^\top$, $K_2=\sum_b\mu_bv_bv_b^\top$. Then $K_1\circ K_2=\sum_{a,b}\lambda_a\mu_b(u_a\circ v_b)(u_a\circ v_b)^\top\succeq0$. Equivalently, the feature map is the tensor product $\phi_1\otimes\phi_2$.
- **$f(x)f(z)$: valid**, the Gram matrix is $ff^\top$ (rank one). Feature map: $x\mapsto f(x)$.
- **$k_3(\varphi(x),\varphi(z))$: valid**: its Gram matrix is $k_3$'s Gram matrix on the points $\varphi(x_i)$.
- **$p(k_1)$: valid**: powers by repeated products, nonnegative combinations, and a constant $c\ge0$ is a kernel ($c\mathbf 1\mathbf 1^\top$).
- **$\exp(k_1)$: valid**: the limit of its Taylor polynomials, which have positive coefficients, and the PSD cone is closed.

**RBF:** $\exp(-\gamma\|x-z\|^2)=e^{-\gamma\|x\|^2}e^{-\gamma\|z\|^2}\exp(2\gamma\,x^\top z)$. The first two factors are $f(x)f(z)$ and the last is $\exp$ of a scaled linear kernel, so the product is valid. Its feature space is infinite-dimensional.

Counterexample worth knowing: the "sigmoid kernel" $\tanh(a\,x^\top z+c)$ is not PSD for all parameters, so the SVM dual can become non-convex. Symmetric similarity scores that are not PSD can be repaired by clipping negative eigenvalues of the Gram matrix.""",
        "key_points": [
            "a kernel is valid iff every Gram matrix is symmetric PSD; sums, positive scalings and limits preserve this",
            "differences and negative scalings fail: a single point gives a negative 1x1 Gram matrix",
            "products are valid by the Schur product theorem (equivalently, tensor-product features)",
            "f(x)f(z) is valid (rank-one Gram), composition k3(phi(x), phi(z)) is valid, so are polynomials with nonnegative coefficients and exp(k)",
            "RBF = exp(-gamma||x||^2) exp(-gamma||z||^2) exp(2 gamma x^T z), a product of valid kernels",
        ],
        "source": "https://cs229.stanford.edu/summer2019/ps2.pdf",
        "links": [{"label": "CS229 PS2: constructing kernels", "url": "https://cs229.stanford.edu/summer2019/ps2.pdf"}],
    },
    {
        "id": "ml-kernel-ridge-vs-gp",
        "type": "recall",
        "track": "ml",
        "concept": "Kernels & SVMs",
        "title": "Kernel ridge regression vs Gaussian process regression",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Show the relationship between kernel ridge regression and the posterior mean of Gaussian process regression. What does the GP give you that KRR does not, and how are hyperparameters chosen in each?""",
        "answer": r"""**KRR:** $\min_f\sum_i(y_i-f(x_i))^2+\lambda\|f\|_{\mathcal H}^2$. By the representer theorem $f=\sum_i\alpha_ik(x_i,\cdot)$ with $\alpha=(K+\lambda I)^{-1}y$, so $\hat f(x_*)=k_*^\top(K+\lambda I)^{-1}y$.

**GP:** prior $f\sim\mathcal{GP}(0,k)$, $y=f+\varepsilon$, $\varepsilon\sim\mathcal N(0,\sigma^2)$. The posterior is Gaussian with
$$\mu(x_*)=k_*^\top(K+\sigma^2I)^{-1}y,\qquad s^2(x_*)=k(x_*,x_*)-k_*^\top(K+\sigma^2I)^{-1}k_*.$$
So the KRR prediction equals the GP posterior mean when $\lambda=\sigma^2$. This is the kernelized version of "ridge = Bayesian linear regression MAP".

The GP adds (1) **predictive uncertainty**, which depends only on the input locations, not on $y$, and grows away from the data (the basis of Bayesian optimization and active learning), and (2) the **marginal likelihood** $\log p(y)=-\frac12y^\top(K+\sigma^2I)^{-1}y-\frac12\log|K+\sigma^2I|-\frac n2\log2\pi$, a data-fit term plus a complexity penalty. You optimize it by gradient for lengthscales and noise. KRR tunes $\lambda$ and the bandwidth by cross-validation.

Both cost $O(n^3)$ time and $O(n^2)$ memory (Cholesky); sparse/inducing-point GPs and Nyström fix this. Subtlety: with an infinite-dimensional RKHS, GP sample paths almost surely do *not* lie in the RKHS, even though the posterior mean does.""",
        "key_points": [
            "KRR prediction k*^T (K + lambda I)^{-1} y equals the GP posterior mean k*^T (K + sigma^2 I)^{-1} y when lambda = sigma^2",
            "the GP also gives predictive variance k(x*,x*) - k*^T (K + sigma^2 I)^{-1} k*, which does not depend on the y values",
            "GP hyperparameters are set by maximizing the marginal likelihood (data fit + log-det complexity); KRR uses cross-validation",
            "both cost O(n^3) time and O(n^2) memory",
            "KRR is the regularized/MAP view, the GP is the full Bayesian posterior (GP samples are not in the RKHS)",
        ],
    },
    {
        "id": "ml-tree-pruning",
        "type": "recall",
        "track": "ml",
        "concept": "Decision trees",
        "title": "Decision-tree pruning: stopping rules vs cost-complexity pruning",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""A decision tree grown greedily until every leaf is pure overfits. Compare pre-pruning (stopping rules) with post-pruning. Define cost-complexity (weakest-link) pruning precisely, including the effective $\alpha$ of a node, and say how the final $\alpha$ is chosen. Why can stopping early miss a tree that post-pruning would find?""",
        "answer": r"""**Growing.** CART/ID3 greedily pick the split with the largest impurity decrease and recurse. Grown to purity, the tree has zero training error and leaves holding single points: low bias, very high variance.

**Pre-pruning** stops growth with rules: max depth, min samples per leaf or split, a minimum impurity decrease, or a significance test. It is cheap but myopic. A split with no immediate gain can enable very good splits below it. With XOR labels neither feature alone reduces impurity, so a gain threshold stops at the root, while the depth-2 tree is perfect.

**Post-pruning** grows a large tree $T_0$ and cuts it back.
- *Reduced-error pruning:* replace a subtree by a leaf whenever that does not increase error on a held-out validation set.
- *Cost-complexity pruning* (CART; ESL §9.2): minimize $R_\alpha(T)=R(T)+\alpha|\tilde T|$, where $R$ is training error (or total weighted impurity, as in scikit-learn) and $|\tilde T|$ is the number of leaves. For an internal node $t$ with subtree $T_t$,
$$\alpha_{\text{eff}}(t)=\frac{R(t)-R(T_t)}{|\tilde T_t|-1},$$
the value of $\alpha$ at which collapsing $t$ into a leaf costs the same as keeping its subtree. Repeatedly collapse the node with the smallest $\alpha_{\text{eff}}$ (the weakest link) and recompute. This gives a nested sequence $T_0\supset T_1\supset\dots\supset\{\text{root}\}$ with increasing breakpoints, and for every $\alpha$ the optimal subtree is in the sequence. Choose $\alpha$ by $K$-fold CV, often with the one-standard-error rule. In scikit-learn this is `ccp_alpha` and `cost_complexity_pruning_path`.

**In ensembles.** Random forests usually keep deep, unpruned trees because averaging removes their variance. Boosting uses shallow trees plus a per-leaf penalty ($\gamma$ in XGBoost), which is the same $\alpha|\tilde T|$ complexity term.""",
        "key_points": [
            "fully grown trees have zero training error and high variance; pre-pruning uses stopping rules (depth, min leaf size, min gain)",
            "pre-pruning is myopic: a split with no immediate gain (XOR) can enable good later splits",
            "cost-complexity criterion R(T) + alpha * (number of leaves); effective alpha of node t = (R(t) - R(T_t)) / (leaves(T_t) - 1)",
            "weakest-link pruning repeatedly collapses the node with the smallest effective alpha, giving a nested sequence of subtrees",
            "choose alpha by cross-validation (often the 1-SE rule); boosting's per-leaf penalty gamma plays the same role",
        ],
        "source": "https://scikit-learn.org/stable/modules/tree.html#minimal-cost-complexity-pruning",
        "links": [{"label": "scikit-learn: minimal cost-complexity pruning", "url": "https://scikit-learn.org/stable/modules/tree.html#minimal-cost-complexity-pruning"}],
    },
    {
        "id": "ml-bagging-vs-boosting",
        "type": "recall",
        "track": "ml",
        "concept": "Ensembles & boosting",
        "title": "Bagging vs boosting",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Compare bagging and boosting: what each primarily reduces (bias or variance) and why, which base learners suit each, how each can overfit, and how each is parallelized and regularized.""",
        "answer": r"""**Bagging** trains $B$ models independently on bootstrap resamples and averages (regression) or votes (classification). For identically distributed predictors with variance $\sigma^2$ and pairwise correlation $\rho$, the average has variance $\rho\sigma^2+\frac{1-\rho}{B}\sigma^2$, so it cuts **variance** while leaving bias essentially unchanged. It suits low-bias, high-variance, unstable learners such as deep trees. More trees never hurt (error plateaus at $\rho\sigma^2$). Out-of-bag points (~36.8% per model) give a free validation estimate. Embarrassingly parallel.

**Boosting** trains sequentially: each learner focuses on what the current ensemble gets wrong (reweighted examples in AdaBoost, negative-gradient pseudo-residuals in gradient boosting) and is added with a step size. This is forward stagewise additive modeling that minimizes a loss (exponential loss for AdaBoost). Combining weak, high-bias learners (stumps, shallow trees) mainly reduces **bias**, and can reduce variance too. It can overfit with too many rounds and is sensitive to label noise and outliers (exponential loss puts huge weight on them). Regularize with shrinkage (learning rate), row/feature subsampling, depth and leaf constraints, and early stopping. It is sequential across rounds; parallelism comes only within a tree (split finding).

Rule of thumb: tuned gradient boosting usually wins on tabular data; random forests are the robust low-tuning baseline.""",
        "key_points": [
            "bagging: bootstrap + average reduces variance, leaving bias roughly unchanged; suits low-bias, high-variance learners (deep trees)",
            "variance of an average of B correlated learners is rho sigma^2 + (1 - rho) sigma^2 / B",
            "boosting: sequential, each learner fits the current ensemble's errors/negative gradients, which mainly reduces bias with weak learners",
            "boosting can overfit with many rounds and is sensitive to label noise; regularize with shrinkage, subsampling, early stopping",
            "bagging is parallel, doesn't overfit as B grows, and gives free OOB estimates",
        ],
    },
    {
        "id": "ml-invent-random-forest",
        "type": "intuition",
        "track": "ml",
        "concept": "Ensembles & boosting",
        "title": "Invent random-forest feature subsampling",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""You bag 500 deep decision trees. Test error stopped improving after about 50 trees, and nearly every tree splits first on the same two dominant features. Explain quantitatively why adding trees stopped helping, propose a change to how each tree is grown that helps further, and describe the trade-off and how you would tune it.""",
        "answer": r"""For $B$ identically distributed trees with variance $\sigma^2$ and pairwise correlation $\rho$, the ensemble variance is
$$\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2 \xrightarrow{B\to\infty} \rho\sigma^2.$$
After ~50 trees the second term is negligible, and the floor $\rho\sigma^2$ is high because bootstrap resamples still share the dominant features, so the trees make similar splits and correlated errors.

Fix: **decorrelate** the trees by restricting each split to a random subset of $m$ of the $p$ features (default heuristics: $m\approx\sqrt p$ for classification, $p/3$ for regression). The dominant features are often unavailable, so trees explore different structures, and $\rho$ drops. This is the random forest (Breiman, 2001).

Trade-off: smaller $m$ lowers $\rho$ but makes each tree individually worse (higher bias and variance $\sigma^2$). If only a few of many features are relevant, a very small $m$ mostly offers noise features and hurts. Tune $m$ (mtry) and min-leaf size with the out-of-bag error, which is free. Extra-Trees push further by also randomizing thresholds. Caveat: impurity-based feature importances from forests are biased toward high-cardinality features; prefer permutation importance.""",
        "key_points": [
            "ensemble variance rho sigma^2 + (1 - rho) sigma^2 / B plateaus at rho sigma^2: correlation limits the gain",
            "bootstrapped trees stay correlated because they share dominant splits",
            "consider a random subset of m features at each split (about sqrt(p) for classification, p/3 for regression) to decorrelate trees",
            "trade-off: smaller m lowers rho but makes each tree weaker (higher bias/variance)",
            "tune m with out-of-bag error; extra-trees randomize thresholds too",
        ],
    },
    {
        "id": "ml-invent-gradient-boosting",
        "type": "intuition",
        "track": "ml",
        "concept": "Ensembles & boosting",
        "title": "Invent gradient boosting",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""You can only fit small regression trees with squared error, but you want to minimize an arbitrary differentiable loss $L(y,F(x))$ (log loss, Huber, ...) with an additive model $F=F_0+\sum_m\nu h_m$. Propose a generic stagewise algorithm. What does each tree fit, how are leaf values set, what is the role of $\nu$, and what does it reduce to for squared loss?""",
        "answer": r"""Do **gradient descent in function space**, treating the predictions $F(x_i)$ as the parameters.

1. $F_0=\arg\min_c\sum_iL(y_i,c)$ (the mean for squared loss, the log-odds of the base rate for log loss).
2. At stage $m$ compute **pseudo-residuals** $r_i=-\partial L(y_i,F)/\partial F\big|_{F_{m-1}(x_i)}$, the negative gradient of the empirical loss with respect to each prediction.
3. Fit a small regression tree $h_m$ to $(x_i,r_i)$ by squared error. This projects the gradient onto what a tree can represent and generalizes it to unseen $x$.
4. Set each leaf's value by line search, $\gamma_j=\arg\min_\gamma\sum_{x_i\in R_j}L(y_i,F_{m-1}(x_i)+\gamma)$, or by a Newton step $-\sum g_i/(\sum h_i+\lambda)$ as in XGBoost/LightGBM.
5. Update $F_m=F_{m-1}+\nu\,h_m$.

Squared loss $\frac12(y-F)^2$: the pseudo-residuals are the ordinary residuals $y-F$, i.e. "fit the residuals". Log loss: $r=y-p$. AdaBoost is the exponential-loss special case.

$\nu\in(0,1]$ is **shrinkage**. Smaller steps need more rounds but generalize better, like a small learning rate plus early stopping. Add row/column subsampling (stochastic GB) and depth limits, and choose the number of rounds on a validation set.""",
        "key_points": [
            "treat the predictions F(x_i) as parameters and take gradient steps in function space",
            "each tree fits pseudo-residuals r_i = -dL/dF evaluated at the current predictions",
            "leaf values by per-leaf line search or a Newton step (sum g / (sum h + lambda)); F_0 is the best constant",
            "for squared loss the pseudo-residuals are ordinary residuals y - F; for log loss y - p",
            "shrinkage nu trades more rounds for better generalization; choose rounds by early stopping",
        ],
    },
    {
        "id": "ml-adaboost-exponential-loss",
        "type": "math",
        "track": "ml",
        "concept": "Ensembles & boosting",
        "title": "AdaBoost's alpha from exponential loss",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""View AdaBoost as forward stagewise additive modeling with exponential loss $\sum_ie^{-y_iF(x_i)}$, $y_i\in\{\pm1\}$. Given $F_{m-1}$ and a weak learner $h\in\{\pm1\}$, derive the optimal step $\alpha$ and the weight update. What is the new weighted error of $h_m$, and what does this imply for the training error?""",
        "answer": r"""Let $w_i\propto e^{-y_iF_{m-1}(x_i)}$, normalized to sum to 1. Then
$$\sum_iw_ie^{-\alpha y_ih(x_i)}=e^{-\alpha}\!\!\sum_{\text{correct}}\!w_i+e^{\alpha}\!\!\sum_{\text{wrong}}\!w_i=(1-\varepsilon)e^{-\alpha}+\varepsilon e^{\alpha},$$
with $\varepsilon$ the weighted error. For any fixed $\alpha>0$ this is minimized over $h$ by minimizing $\varepsilon$. Setting the derivative to zero gives $e^{2\alpha}=(1-\varepsilon)/\varepsilon$, so
$$\alpha=\tfrac12\ln\frac{1-\varepsilon}{\varepsilon}.$$
The new weights are $w_i\leftarrow w_ie^{-\alpha y_ih(x_i)}/Z$: correct points are scaled by $\sqrt{\varepsilon/(1-\varepsilon)}$, mistakes by $\sqrt{(1-\varepsilon)/\varepsilon}$, and $Z=2\sqrt{\varepsilon(1-\varepsilon)}$.

New weighted error of $h_m$: $\varepsilon\sqrt{(1-\varepsilon)/\varepsilon}\,/\,Z = \sqrt{\varepsilon(1-\varepsilon)}/(2\sqrt{\varepsilon(1-\varepsilon)})=\tfrac12$. The last learner is at chance under the new weights.

Training error: since $\mathbb 1[yF\le0]\le e^{-yF}$, the error is $\le\prod_mZ_m=\prod_m\sqrt{1-4\gamma_m^2}\le\exp(-2\sum_m\gamma_m^2)$ with $\varepsilon_m=\frac12-\gamma_m$. That is exponential decay under the weak-learning assumption. The population minimizer of exponential loss is $F^*(x)=\frac12\log\frac{p(x)}{1-p(x)}$, half the log-odds, so AdaBoost scores can be turned into probabilities.""",
        "key_points": [
            "with normalized weights w_i proportional to exp(-y_i F_{m-1}(x_i)), the loss in alpha is (1 - eps) e^{-alpha} + eps e^{alpha}",
            "setting the derivative to zero gives alpha = 1/2 ln((1 - eps)/eps)",
            "weights update as w_i exp(-alpha y_i h(x_i)) and renormalize; normalizer Z = 2 sqrt(eps(1 - eps))",
            "under the new weights the chosen learner has weighted error exactly 1/2",
            "training error <= prod Z_m <= exp(-2 sum gamma_m^2); exponential-loss minimizer is half the log-odds",
        ],
    },
    {
        "id": "ml-em-elbo-coordinate-ascent",
        "type": "math",
        "track": "ml",
        "concept": "Clustering & latent variables",
        "title": "EM as coordinate ascent on the ELBO",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""For a latent-variable model $p_\theta(x,z)$, show that for any distribution $q(z)$, $\log p_\theta(x)=\mathcal L(q,\theta)+\mathrm{KL}(q\,\|\,p_\theta(z\mid x))$, where $\mathcal L$ is the ELBO. Use this to show EM is coordinate ascent on $\mathcal L$ and that the log-likelihood never decreases. Where can EM fail?""",
        "answer": r"""Since $p_\theta(x)=p_\theta(x,z)/p_\theta(z\mid x)$ for every $z$,
$$\log p_\theta(x)=\mathbb E_q\Big[\log\tfrac{p_\theta(x,z)}{q(z)}\Big]+\mathbb E_q\Big[\log\tfrac{q(z)}{p_\theta(z\mid x)}\Big]=\mathcal L(q,\theta)+\mathrm{KL}(q\|p_\theta(z\mid x)).$$
KL $\ge0$, so $\mathcal L\le\log p_\theta(x)$.

- **E-step** (maximize $\mathcal L$ over $q$ with $\theta_t$ fixed): $\log p_{\theta_t}(x)$ does not depend on $q$, so maximizing $\mathcal L$ means minimizing the KL. That gives $q_{t+1}=p_{\theta_t}(z\mid x)$, and the bound becomes tight: $\mathcal L(q_{t+1},\theta_t)=\log p_{\theta_t}(x)$.
- **M-step** (maximize over $\theta$ with $q$ fixed): $\mathcal L=\mathbb E_q[\log p_\theta(x,z)]+H(q)$, so maximize the expected complete-data log-likelihood. This is often closed form (weighted MLE).

Monotonicity: $\log p_{\theta_{t+1}}(x)\ge\mathcal L(q_{t+1},\theta_{t+1})\ge\mathcal L(q_{t+1},\theta_t)=\log p_{\theta_t}(x)$. Generalized EM only needs the M-step to improve, not maximize.

Failures: EM converges only to a stationary point (local max or saddle), so it is init-sensitive and needs restarts. Convergence is linear and slow when the latent variables carry a lot of missing information. In GMMs the likelihood is unbounded (a component collapsing on one point with $\sigma\to0$), so the MLE does not exist; use a variance floor or prior. If $q$ is restricted to a tractable family (variational EM), the E-step no longer closes the gap, and you only increase a bound.""",
        "key_points": [
            "log p(x) = ELBO(q, theta) + KL(q || p_theta(z|x)), with ELBO = E_q[log p_theta(x,z) - log q(z)] <= log p(x)",
            "E-step sets q to the posterior p_theta_t(z|x), making the KL zero and the bound tight",
            "M-step maximizes the expected complete-data log-likelihood E_q[log p_theta(x,z)] over theta",
            "chain: log p_{t+1} >= ELBO(q_{t+1}, theta_{t+1}) >= ELBO(q_{t+1}, theta_t) = log p_t, so it is monotone",
            "converges only to a local optimum/stationary point; GMM likelihood is unbounded as a variance -> 0 (needs a floor or prior)",
        ],
    },
    {
        "id": "ml-kmeans-objective-plusplus",
        "type": "recall",
        "track": "ml",
        "concept": "Clustering & latent variables",
        "title": "k-means objective, convergence, and k-means++",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""State the k-means objective. Why does Lloyd's algorithm converge, and to what? Describe k-means++ seeding and its guarantee. What implicit assumptions about clusters does k-means make, and how does it relate to Gaussian mixtures?""",
        "answer": r"""Objective (inertia / within-cluster SS): $J(c,\mu)=\sum_i\|x_i-\mu_{c(i)}\|^2$. Lloyd alternates the **assignment** step, which is optimal for $c$ given $\mu$, and the **mean** step, where the mean minimizes squared distance for a given $c$. Each step can only lower $J$, and there are finitely many partitions, so it reaches a fixed point (local minimum) in finitely many steps. That fixed point can be arbitrarily worse than optimal. The worst case can take exponentially many iterations, though it is fast in practice. Exact minimization is NP-hard, even for $k=2$ in general dimension. Each iteration costs $O(nkd)$.

**k-means++**: pick the first center uniformly at random. Pick each subsequent center with probability $\propto D(x)^2$, the squared distance to the nearest center chosen so far. This alone gives $\mathbb E[J]\le8(\ln k+2)\,\mathrm{OPT}$, i.e. $O(\log k)$-competitive (Arthur & Vassilvitskii, 2007), before any Lloyd iterations. Use several restarts and keep the best $J$.

Assumptions: k-means is the hard-assignment, $\sigma\to0$ limit of EM for a GMM with equal mixing weights and shared isotropic covariance $\sigma^2I$. So it prefers convex, spherical clusters of similar spread. It is sensitive to feature scaling and to outliers (means), and $k$ must be chosen (elbow, silhouette, gap statistic). Non-convex shapes need spectral clustering or DBSCAN. Mini-batch k-means scales it.""",
        "key_points": [
            "objective: sum of squared distances from points to their assigned centroids (within-cluster SS)",
            "Lloyd's assignment and mean steps each cannot increase J, so it converges in finitely many steps to a local minimum",
            "k-means++ picks each new center with probability proportional to D(x)^2, the squared distance to the nearest chosen center",
            "k-means++ guarantees E[J] <= 8(ln k + 2) OPT, i.e. O(log k)-competitive",
            "k-means is the hard-assignment limit of an isotropic equal-variance GMM: assumes spherical, similar-size clusters; scale- and outlier-sensitive",
        ],
    },
    {
        "id": "ml-pca-variance-reconstruction",
        "type": "math",
        "track": "ml",
        "concept": "Dimensionality reduction",
        "title": "PCA: max variance = min reconstruction error",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Let $X\in\mathbb R^{n\times d}$ be centered with covariance $C=X^\top X/n$. Show that the unit vector maximizing projected variance is the top eigenvector of $C$, and that the orthonormal $W\in\mathbb R^{d\times k}$ minimizing $\sum_i\|x_i-WW^\top x_i\|^2$ spans the top-$k$ eigenvectors. Give the minimal error and connect both to the SVD of $X$.""",
        "answer": r"""**Max variance.** The variance of the projections onto a unit vector $u$ is $\frac1n\sum_i(u^\top x_i)^2=u^\top Cu$. Maximizing with the Lagrangian $u^\top Cu-\lambda(u^\top u-1)$ gives $Cu=\lambda u$, and the objective value is $\lambda$, so choose the eigenvector with the largest eigenvalue. Repeating under orthogonality constraints gives the next eigenvectors.

**Min reconstruction.** For $W^\top W=I$, $WW^\top$ is an orthogonal projection, so by Pythagoras $\|x-WW^\top x\|^2=\|x\|^2-\|W^\top x\|^2$. Then $\sum_i\|W^\top x_i\|^2=n\,\mathrm{tr}(W^\top CW)$, so minimizing reconstruction error is the same as maximizing $\mathrm{tr}(W^\top CW)$ subject to $W^\top W=I$. By Ky Fan's theorem the maximum is $\sum_{j\le k}\lambda_j$, attained by the top-$k$ eigenvectors (unique up to rotation within the subspace). The minimal error is $n\sum_{j>k}\lambda_j$.

**SVD.** With $X=USV^\top$, $C=V\frac{S^2}{n}V^\top$: the principal directions are the columns of $V$, $\lambda_j=s_j^2/n$, and the scores are $XV_k=U_kS_k$. Eckart–Young: $U_kS_kV_k^\top$ is the best rank-$k$ approximation in Frobenius norm, with error $\sum_{j>k}s_j^2$, consistent with the above.

Practice: center first (otherwise PC1 chases the mean), standardize if units differ, and use the SVD of $X$ rather than forming $X^\top X$, which squares the condition number.""",
        "key_points": [
            "projected variance along unit u is u^T C u; the Lagrange condition Cu = lambda u means pick the top eigenvector",
            "for orthonormal W, ||x - W W^T x||^2 = ||x||^2 - ||W^T x||^2, so min reconstruction = max tr(W^T C W)",
            "optimum is the top-k eigenvectors (Ky Fan); minimal error n * sum_{j>k} lambda_j = sum_{j>k} s_j^2",
            "with X = U S V^T: directions are columns of V, eigenvalues s_j^2/n, scores U_k S_k",
            "Eckart-Young: truncated SVD is the best rank-k approximation; center first and prefer SVD over forming X^T X",
        ],
    },
    {
        "id": "ml-tsne-umap",
        "type": "recall",
        "track": "ml",
        "concept": "Dimensionality reduction",
        "title": "PCA vs t-SNE vs UMAP: what a 2-D embedding plot can tell you",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Compare PCA, t-SNE and UMAP: the objective each optimizes and what structure each preserves. What can and can't you conclude from a 2-D t-SNE or UMAP plot of learned embeddings? What do perplexity and initialization do?""",
        "answer": r"""**PCA** is a linear projection that maximizes retained variance (equivalently, the best rank-$k$ reconstruction). It preserves large-scale, global geometry and has an out-of-sample map and interpretable directions. It can crush nonlinear manifolds, so local neighborhoods are mixed.

**t-SNE** (van der Maaten & Hinton, 2008) builds high-dimensional affinities $p_{j\mid i}\propto\exp(-\|x_i-x_j\|^2/2\sigma_i^2)$. Each $\sigma_i$ is set by binary search so the conditional distribution has a target **perplexity**, an effective number of neighbors (typically 5–50); the affinities are then symmetrized. Low-dimensional affinities use a Student-t kernel, $q_{ij}\propto(1+\|y_i-y_j\|^2)^{-1}$, and the layout minimizes $\mathrm{KL}(P\|Q)$. That KL heavily penalizes placing true neighbors far apart, but barely penalizes placing distant points close, so the method preserves local neighborhoods, not global distances. The heavy tail solves the **crowding problem**: there is not enough room in 2-D for all moderately distant points, and the tail lets dissimilar points sit far apart. Exact cost is $O(n^2)$; Barnes–Hut and FFT approximations are near $O(n\log n)$.

**UMAP** (McInnes et al., 2018) builds a weighted kNN graph and optimizes a fuzzy cross-entropy with attractive and repulsive terms, using SGD with negative sampling. It is faster, scales to millions of points and can embed new points.

**Reading the plot.** Local neighborhoods (which points cluster together) are meaningful. Cluster sizes are not, because the adaptive bandwidths equalize density. Distances between clusters and the global arrangement are not reliable. Low perplexity can show clusters in pure noise, and continuous structure can be torn into islands. Run several perplexities and seeds, verify any claim in the original space, and never compute downstream statistics on the 2-D coordinates.

**Initialization.** UMAP's apparently better global structure comes mostly from its spectral (Laplacian eigenmap) initialization; t-SNE initialized with PCA preserves global structure comparably (Kobak & Linderman, 2021).""",
        "key_points": [
            "PCA is a linear projection maximizing variance: preserves global structure, not nonlinear local neighborhoods",
            "t-SNE matches Gaussian neighbor affinities (per-point bandwidth set by perplexity) to Student-t affinities by minimizing KL(P||Q), which preserves local neighborhoods",
            "the heavy-tailed Student-t kernel addresses the crowding problem",
            "cluster sizes, between-cluster distances and global layout are not meaningful; low perplexity can make noise look clustered",
            "UMAP optimizes a fuzzy kNN-graph cross-entropy with negative sampling (faster, can embed new points); its global-structure advantage mostly comes from initialization",
        ],
        "source": "https://distill.pub/2016/misread-tsne/",
        "links": [{"label": "Distill: How to use t-SNE effectively", "url": "https://distill.pub/2016/misread-tsne/"}, {"label": "UMAP (arXiv)", "url": "https://arxiv.org/abs/1802.03426"}],
    },
    {
        "id": "ml-auc-meaning",
        "type": "recall",
        "track": "ml",
        "concept": "Metrics & calibration",
        "title": "What ROC-AUC actually measures",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""What exactly does ROC-AUC measure? Give its probabilistic interpretation, how ties are handled, which transformations of the scores leave it unchanged, and situations where a high AUC is misleading.""",
        "answer": r"""The ROC curve plots TPR against FPR as the threshold sweeps over all values. Its area equals
$$\mathrm{AUC}=P\big(s(X^+)>s(X^-)\big)+\tfrac12P\big(s(X^+)=s(X^-)\big)$$
for an independent random positive and random negative. In other words, it is the fraction of (pos, neg) pairs ranked correctly: the normalized Mann–Whitney $U$, $\mathrm{AUC}=(R^+-n^+(n^++1)/2)/(n^+n^-)$ with average ranks for ties. Half credit for ties corresponds to the trapezoidal (diagonal) segment of the ROC. Gini $=2\,\mathrm{AUC}-1$.

Invariances: any strictly increasing transform of the scores leaves AUC unchanged, so it says **nothing about calibration**. It is also insensitive to the class prior, because TPR and FPR are each conditioned on the true class.

Misleading cases:
1. **Heavy imbalance.** $\mathrm{FPR}=FP/N$ with huge $N$, so many false positives barely move the curve. AUC 0.98 can coexist with 10% precision at every useful threshold. Use PR-AUC or precision@k.
2. **Only part of the curve matters**, e.g. screening at FPR < 1%. Use partial AUC or TPR at a fixed FPR.
3. **Decisions need probabilities** (costs, expected value). AUC ignores calibration; also check log loss or Brier.
4. **Pooled populations.** A high pooled AUC can come from separating subgroups with different base rates, not from ranking within the group you will deploy on.""",
        "key_points": [
            "AUC = P(score of a random positive > score of a random negative), ties counted as 1/2",
            "equals the normalized Mann-Whitney U: (R+ - n+(n+ + 1)/2)/(n+ n-) with average ranks",
            "invariant to strictly monotone transforms of scores, so it says nothing about calibration",
            "prior-insensitive: under heavy imbalance a high AUC can coexist with poor precision",
            "integrates over all thresholds although usually only an operating region matters (partial AUC, precision@k)",
        ],
    },
    {
        "id": "ml-pr-vs-roc-imbalance",
        "type": "recall",
        "track": "ml",
        "concept": "Metrics & calibration",
        "title": "PR vs ROC curves under class imbalance",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Positives are 1% of the data. Explain why ROC curves can look excellent while the classifier is nearly useless, using a formula linking precision to TPR, FPR and prevalence. When should you report PR curves / average precision instead, and what are the random baselines for each?""",
        "answer": r"""TPR $=TP/P$ and FPR $=FP/N$ are each conditioned on the true class, so the ROC curve does not depend on prevalence $\pi$. Precision mixes the two classes:
$$\text{precision}=\frac{\mathrm{TPR}\cdot\pi}{\mathrm{TPR}\cdot\pi+\mathrm{FPR}\cdot(1-\pi)}.$$
With $\pi=0.01$, TPR $=0.9$ and FPR $=0.05$, an ROC point that looks excellent, precision is $0.009/(0.009+0.0495)\approx15\%$: roughly 5.5 false alarms per true hit. Because $N\gg P$, a small FPR is still a large *number* of false positives, and that is what precision exposes.

Baselines: a random classifier has ROC-AUC 0.5 regardless of $\pi$, while its PR curve is flat at precision $=\pi$, so PR-AUC (average precision) $\approx\pi$. A PR-AUC of 0.3 at $\pi=0.01$ is a 30× lift.

Use PR / AP when positives are rare and you care about the quality of what you flag (retrieval, fraud, alerts, screening queues). Use ROC when both classes matter symmetrically or when you compare across datasets with different prevalence, since ROC is prior-invariant and PR is not comparable across different $\pi$.

Details: for a fixed dataset, one curve dominates another in ROC space iff it dominates in PR space (Davis & Goadrich, 2006), but area rankings can differ. Do not linearly interpolate PR points; use step-wise average precision.""",
        "key_points": [
            "ROC axes TPR and FPR are each conditioned on the true class, so ROC is invariant to prevalence",
            "precision = TPR*pi / (TPR*pi + FPR*(1 - pi)) depends on prevalence; with rare positives a small FPR still means many false positives",
            "worked example: pi = 1%, TPR 0.9, FPR 0.05 gives precision of about 15%",
            "random baselines: ROC-AUC 0.5, PR-AUC about equal to the prevalence pi",
            "use PR/AP when positives are rare and precision of flagged items matters; ROC dominance iff PR dominance, but area rankings can differ",
        ],
    },
    {
        "id": "ml-calibration-platt-isotonic",
        "type": "recall",
        "track": "ml",
        "concept": "Metrics & calibration",
        "title": "Calibration: measuring and fixing it",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""What does it mean for a probabilistic classifier to be calibrated? How do you measure calibration (reliability diagram, ECE, proper scoring rules), and how do Platt scaling, temperature scaling and isotonic regression fix it? When would you pick each, and what commonly causes miscalibration?""",
        "answer": r"""**Definition.** A classifier is calibrated if $P(Y=1\mid\hat p(X)=p)=p$ for all $p$: among cases scored 0.8, 80% are positive. For multiclass, the usual (top-label) version is $P(\text{correct}\mid\text{confidence}=p)=p$.

**Measuring.** A *reliability diagram* bins predictions (equal-width or equal-mass) and plots the mean predicted probability against the empirical frequency; the diagonal is perfect calibration. $\mathrm{ECE}=\sum_b\frac{n_b}{n}|\mathrm{acc}_b-\mathrm{conf}_b|$ is bin-dependent and biased with few samples, and a constant base-rate predictor has ECE $\approx0$. So also report *proper scoring rules*, log loss and Brier score, which reward calibration and sharpness together (Brier = calibration − resolution + uncertainty).

**Fixing** (post hoc, fit on a held-out calibration set, never the training set):
- **Platt scaling**: logistic regression on the scores, $\sigma(as+b)$. Two parameters, low variance, assumes a sigmoid-shaped distortion. Classic for SVMs and boosted trees.
- **Temperature scaling**: $\mathrm{softmax}(z/T)$ with a single $T$. It keeps the argmax, so accuracy is unchanged. It is the standard fix for overconfident modern nets (Guo et al., 2017).
- **Isotonic regression**: a monotone step function fit by pool-adjacent-violators. It fixes any monotone distortion but has high variance and overfits small calibration sets; use it with thousands of points.

All are monotone, so ranking (AUC) is essentially preserved, though isotonic creates ties.

**Causes.** Overfitting NLL with large models, label smoothing and mixup interplay, class reweighting or resampling (which shifts the implied prior and needs a prior-shift correction), and distribution shift (calibration does not transfer).""",
        "key_points": [
            "calibrated means P(Y=1 | p_hat = p) = p; a reliability diagram plots per-bin mean confidence vs empirical accuracy",
            "ECE = sum_b (n_b/n)|acc_b - conf_b| is bin-sensitive, so also report proper scoring rules (log loss, Brier)",
            "Platt scaling fits sigmoid(a*s + b) on held-out scores; temperature scaling divides logits by one T and keeps the argmax",
            "isotonic regression is a monotone nonparametric (PAV) fit: more flexible but needs more calibration data (overfits small sets)",
            "fit calibrators on held-out data; resampling/class weights and distribution shift cause miscalibration",
        ],
    },
    {
        "id": "ml-class-imbalance",
        "type": "recall",
        "track": "ml",
        "concept": "Validation & data",
        "title": "Handling class imbalance properly",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""You must build a fraud classifier with 0.2% positives. Walk through how you would handle the imbalance: metrics, thresholds, reweighting vs resampling (including SMOTE), and the side effects of each on predicted probabilities and evaluation.""",
        "answer": r"""**Is imbalance actually the problem?** A well-specified model trained with a proper loss estimates $P(y\mid x)$ fine under imbalance. What usually breaks is the **metric** and the **threshold**.

- **Metrics**: accuracy is useless (99.8% by predicting "no fraud"). Use PR-AUC / average precision, recall at a fixed precision (or alerts per day), and expected cost.
- **Threshold moving** on calibrated probabilities is often the simplest and best fix. The cost-optimal threshold is $t^*=\frac{c_{FP}}{c_{FP}+c_{FN}}$, not 0.5.
- **Class weights / cost-sensitive loss**: up-weight positives. In expectation this is equivalent to resampling, and it keeps all the data.
- **Resampling**: random undersampling of the majority is fast but discards data (mitigate by bagging over several undersamples, as in balanced RF or EasyEnsemble). Oversampling by duplication risks overfitting the duplicates. **SMOTE** interpolates between minority neighbors; it can create noisy points in overlap regions and rarely beats tuned weights with strong learners like GBMs.
- **Leakage rule**: resample only inside training folds, after splitting. Never resample before CV, or synthetic copies of test points leak into training.
- **Side effect**: reweighting or resampling shifts predicted probabilities toward the minority. Correct with the prior-shift odds adjustment $\mathrm{odds}'=\mathrm{odds}\cdot\frac{\pi/(1-\pi)}{\pi_s/(1-\pi_s)}$, or recalibrate on untouched validation data.
- **Also**: use stratified splits, focal loss (down-weights easy negatives), anomaly-detection framing when positives are extremely rare or novel, and above all more labeled positives.""",
        "key_points": [
            "accuracy is misleading; evaluate with PR-AUC/average precision, recall at fixed precision, or expected cost",
            "threshold moving on calibrated probabilities; cost-optimal threshold is c_FP/(c_FP + c_FN)",
            "class weights are equivalent in expectation to resampling; undersampling discards data, oversampling risks overfitting, SMOTE interpolates minority neighbors",
            "resampling must be done only inside training folds, after the split",
            "reweighting/resampling distorts predicted probabilities; correct with a prior-shift odds adjustment or recalibration",
        ],
    },
    {
        "id": "ml-leakage-cv-pitfalls",
        "type": "recall",
        "track": "ml",
        "concept": "Validation & data",
        "title": "Data leakage and cross-validation pitfalls",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""List the most common forms of data leakage in model evaluation and how to prevent each. What changes for time series and for grouped data (e.g. several samples per patient)? How should you report performance after hyperparameter tuning?""",
        "answer": r"""Leakage means information that would not be available at prediction time influences training or model selection.

1. **Preprocessing fitted on all data before splitting**: scaling, imputation, PCA, target encoding, resampling, and especially **feature selection**. Selecting the top genes on all data with $p\gg n$ gives high CV accuracy even on random labels (ESL §7.10.2, "the wrong way to do CV"). Fix: put every fitted step in a pipeline refit inside each training fold.
2. **Target leakage**: features that are consequences of the label or recorded after the prediction time (e.g. "antibiotics prescribed" predicting infection, account-closed flags), or target encodings computed with the row's own label. Fix: audit feature timestamps and use out-of-fold encodings.
3. **Duplicates and groups**: near-duplicate rows, or the same patient/user/device in both train and test, let the model memorize identities. Fix: GroupKFold (whole groups in one fold) and deduplicate across splits.
4. **Time series**: random K-fold trains on the future to predict the past and exploits autocorrelation. Fix: forward-chaining / rolling-origin splits with a **gap (embargo)** at least as long as the feature lookback and label horizon, and features built only from past data (no centered windows, no full-series normalization).
5. **Selection on the test set**: reporting the best CV score among many configurations is optimistically biased. Fix: **nested CV** (inner loop tunes, outer loop estimates) or a held-out test set touched once.

Report the outer-fold mean ± spread, and remember that fold scores are correlated, so naive standard errors are too small.""",
        "key_points": [
            "fit every data-dependent step (scaling, imputation, feature selection, resampling) inside training folds only, via a pipeline",
            "feature selection on the full data before CV can give high CV accuracy even with random labels",
            "target leakage: features available only after or because of the label; target encoding must be out-of-fold",
            "grouped data: keep each group (patient/user) in one fold (GroupKFold) and remove cross-split duplicates",
            "time series: forward-chaining/rolling-origin splits with a gap (embargo), never random K-fold",
            "the reported score after tuning must come from nested CV or an untouched test set",
        ],
    },
    {
        "id": "ml-learning-curves",
        "type": "recall",
        "track": "ml",
        "concept": "Validation & data",
        "title": "Diagnose bias vs variance with learning curves",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Your classifier has 1% training error and 12% validation error; humans get about 2%. Diagnose it. Which curves would you plot, what do high-bias and high-variance learning curves look like, and which fixes target each? What changes if the validation data come from a different distribution than the training data?""",
        "answer": r"""**Diagnosis.** Use human error (2%) as a proxy for the Bayes error. Training error (1%) is already at or below it, so avoidable bias is not the problem. The 11-point gap between training and validation error is **variance**: the model is overfitting.

**Learning curve** (training and validation error against training-set size $n$):
- *High variance:* training error low, validation error much higher, and the gap still shrinking as $n$ grows. More data will help.
- *High bias:* both curves plateau close together at an error well above the target. More data will not help.
Also plot error against capacity or regularization strength (a validation curve), and training/validation loss against epochs: a validation loss that turns upward marks the early-stopping point.

**Fixes.**
- Variance: more data or augmentation, stronger regularization (L2, dropout, early stopping), fewer or better features, a simpler model, bagging or ensembling.
- Bias: a bigger model, richer features, less regularization, longer training or a better optimizer, boosting.
- Caveat: for over-parameterized deep nets, making the model bigger can also lower variance (double descent), so "shrink the model" is not automatic.

**Distribution mismatch.** Hold out a *train-dev* set from the training distribution. Then:
- train $\to$ train-dev gap = variance;
- train-dev $\to$ dev gap = data mismatch (fix with more representative data or domain adaptation);
- dev $\to$ test gap = overfitting to the dev set through repeated model selection (get a fresh dev set).""",
        "key_points": [
            "compare training error to a Bayes-error proxy (human level): train near human with a large train/validation gap means high variance",
            "learning curve vs n: high variance = large gap with validation error still falling (more data helps); high bias = both errors plateau high and close (more data won't help)",
            "variance fixes: more data/augmentation, regularization, early stopping, simpler model, bagging; bias fixes: more capacity/features, less regularization, longer training",
            "a train-dev split separates variance (train vs train-dev) from data mismatch (train-dev vs dev)",
            "a dev-vs-test gap means overfitting to the dev set through repeated selection",
        ],
        "source": "https://huyenchip.com/ml-interviews-book/contents/7.3-objective-functions,-metrics,-and-evaluation.html",
        "links": [{"label": "Chip Huyen, ML interviews 7.3", "url": "https://huyenchip.com/ml-interviews-book/contents/7.3-objective-functions,-metrics,-and-evaluation.html"}],
    },
    {
        "id": "ml-feature-selection",
        "type": "recall",
        "track": "ml",
        "concept": "Features & imperfect data",
        "title": "Feature selection: filter, wrapper, embedded, and the traps",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Why select features at all? Compare filter, wrapper and embedded methods, with examples, costs and failure modes. How do correlated features and the evaluation protocol trip people up?""",
        "answer": r"""**Why.** With many features relative to $n$, irrelevant ones add variance: test error can rise while training error falls. Fewer features also mean cheaper training and serving, cheaper data collection, interpretability, and fewer fragile or leaky inputs. Unlike PCA, selection keeps original features rather than building new ones.

**Filter methods** score each feature on its own: correlation or F-test, $\chi^2$, mutual information, variance thresholds. They cost $O(nd)$ and are model-agnostic. But they are univariate: they miss interactions (with XOR labels each feature alone has zero mutual information with the label), and they keep redundant copies; mRMR adds a redundancy penalty. For $p\gg n$, univariate screening (SIS) before a penalized model is standard.

**Wrapper methods** search subsets using model performance: forward or backward stepwise, recursive feature elimination (refit, drop the least important), best subset (combinatorial; feasible for moderate $p$ with mixed-integer solvers). They capture interactions and what the model actually uses, but they are expensive and high-variance: the search itself overfits whatever data scores it.

**Embedded methods** select during training: lasso or elastic net (exact zeros), tree and boosting importances, sparsity-inducing priors. They are cheap, but the lasso picks one feature of a correlated group arbitrarily (unstable across resamples), and impurity-based (MDI) importances are biased toward high-cardinality and continuous features because they are computed on training data.

**Correlated features.** Permutation importance of one feature in a correlated group understates the group, because the model leans on the others, and permuting creates unrealistic rows. Use grouped permutation, drop-column importance, or **stability selection** (Meinshausen & Bühlmann, 2010): rerun the lasso on subsamples and keep features selected often.

**Protocol.** Selection is part of training. Selecting on all the data and then cross-validating gives optimistic, sometimes absurd, estimates (ESL §7.10.2: high CV accuracy on random labels). Put it inside each training fold, or use nested CV.""",
        "key_points": [
            "filter methods score features individually (correlation, chi2, mutual information): fast but miss interactions (XOR) and keep redundant features",
            "wrapper methods (forward/backward stepwise, RFE, best subset) search subsets by model performance: capture interactions but are expensive and overfit the selection",
            "embedded methods select during training (lasso/elastic net zeros, tree importances)",
            "correlated features: lasso picks one arbitrarily; permutation importance understates a correlated group; MDI is biased toward high-cardinality features",
            "selection must happen inside each training fold (or nested CV), otherwise the CV estimate is optimistically biased",
            "stability selection or grouped/drop-column importance give more robust selections",
        ],
        "source": "https://huyenchip.com/ml-interviews-book/contents/8.1.2-questions.html",
        "links": [{"label": "Chip Huyen, ML interviews 8.1.2", "url": "https://huyenchip.com/ml-interviews-book/contents/8.1.2-questions.html"}],
    },
    {
        "id": "ml-missing-data",
        "type": "recall",
        "track": "ml",
        "concept": "Features & imperfect data",
        "title": "Missing data: MCAR, MAR, MNAR and what to do about each",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Two of your 20 features are missing in more than 30% of rows. Explain MCAR, MAR and MNAR, what each implies for dropping rows and for imputation, and how you would handle the missing values in practice, including for tree models, without biasing the evaluation.""",
        "answer": r"""**Mechanisms** (Rubin, 1976), with $M$ the missingness indicator:
- **MCAR**: $M$ is independent of all data (a sensor drops readings at random).
- **MAR**: $M$ depends only on observed variables (older patients skip a questionnaire, and age is recorded).
- **MNAR**: $M$ depends on the missing value itself (high earners withhold income). This cannot be tested or fixed from the observed data alone; it needs assumptions or a sensitivity analysis.

**Dropping rows** (complete-case analysis) is unbiased under MCAR and wastes data; with 30% missing in two features it can discard half the rows. Under MAR it generally biases estimates. One useful exception: a regression of $y$ on $x$ stays consistent if missingness depends only on the covariates, not on $y$.

**Imputation.**
- Mean or median: keeps $n$, but shrinks the feature's variance (by the observed fraction, under MCAR), attenuates its correlations and distorts its distribution.
- Model-based: regression, kNN, or MICE (chained equations), which uses all features.
- Any single imputation treats guesses as data and understates uncertainty. For inference, use multiple imputation and combine with Rubin's rules.

**Missingness indicators.** Add a binary "was missing" column. Missingness is often predictive in itself, especially under MNAR (a lab test that was never ordered). For prediction, imputation plus indicator is a strong default.

**Trees.** XGBoost and LightGBM learn a default direction for missing values at each split. CART uses surrogate splits, and scikit-learn trees send NaNs to whichever child scores better.

**Evaluation and serving.** Fit imputers inside each training fold (pipeline). Check that missingness rates and causes are the same in production: a feature that is missing more often at serving time, or missing for a different reason, silently shifts the input distribution. Before dropping a 30%-missing feature, check whether its missingness correlates with the label.""",
        "key_points": [
            "MCAR: missingness independent of all data; MAR: depends only on observed variables; MNAR: depends on the unobserved value itself (not testable from the data)",
            "complete-case analysis is unbiased in general only under MCAR and wastes data",
            "mean imputation shrinks variance and attenuates correlations; single imputation understates uncertainty (multiple imputation / MICE for inference)",
            "add a missingness indicator: missingness itself can be predictive, especially under MNAR",
            "gradient-boosted trees learn a default direction for missing values (CART uses surrogate splits)",
            "fit imputers inside training folds and keep missingness patterns consistent between training and serving",
        ],
        "source": "https://huyenchip.com/ml-interviews-book/contents/7.2-sampling-and-creating-training-data.html",
        "links": [{"label": "Chip Huyen, ML interviews 7.2", "url": "https://huyenchip.com/ml-interviews-book/contents/7.2-sampling-and-creating-training-data.html"}],
    },
    {
        "id": "ml-invent-pu-learning",
        "type": "intuition",
        "track": "ml",
        "concept": "Features & imperfect data",
        "title": "Invent positive-unlabeled learning",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""You maintain a database of proteins known to take part in membrane signalling. Every recorded protein is a true positive, but many true positives are not yet recorded, and you have no confirmed negatives, only a large pool of unrecorded proteins. Assume each true positive was recorded with the same unknown probability $c$, independent of its features $x$. Using only $x$ and the recorded/unrecorded flag, propose a way to estimate calibrated $P(\text{true positive}\mid x)$, and say how you would estimate $c$. When does your method break?""",
        "answer": r"""Let $t$ be the true label and $s=1$ if the protein is recorded. The assumption ("selected completely at random", Elkan & Noto, 2008) is $P(s=1\mid t=1,x)=c$ and $P(s=1\mid t=0,x)=0$.

**Key identity.** $P(s=1\mid x)=P(s=1\mid t=1,x)\,P(t=1\mid x)=c\,P(t=1\mid x)$. So:
1. Train an ordinary probabilistic classifier $g(x)\approx P(s=1\mid x)$ on recorded vs unrecorded, treating unrecorded as negative.
2. Output $P(t=1\mid x)=g(x)/c$, clipped to $[0,1]$.

The ranking is already correct without $c$, because dividing by a constant is monotone, so top-$k$ retrieval of candidate proteins needs no correction. Only probabilities and thresholds need $c$.

**Estimating $c$.** On a held-out set of recorded positives, $c\approx$ the average of $g(x)$. For a recorded protein $t=1$, so $g(x)=c\,P(t=1\mid x)=c$ wherever positives are unambiguous. If positive and negative regions overlap, $P(t=1\mid x)<1$ there and this estimate is biased low. Equivalently, $c=P(s=1)/\pi$ when the class prior $\pi=P(t=1)$ is known.

**Where it breaks.** If selection depends on $x$ (well-studied protein families get recorded more often), the constant-$c$ assumption fails and $g/c$ is distorted: the selected-at-random-given-$x$ (SAR) setting needs a model of the selection propensity. $g$ must be calibrated: a regularized logistic regression is fine, an overconfident model is not. With a known prior $\pi$, the risk-based alternative trains directly: $\pi\,\mathbb E_P[\ell(f,+)]+\mathbb E_U[\ell(f,-)]-\pi\,\mathbb E_P[\ell(f,-)]$, where nnPU (Kiryo et al., 2017) clips the negative-class part at zero to stop flexible models from overfitting.""",
        "key_points": [
            "assume labeled positives are selected completely at random: P(s=1 | t=1, x) = c constant, and negatives are never labeled",
            "then P(s=1 | x) = c * P(t=1 | x): train a labeled-vs-unlabeled classifier and divide its probability by c",
            "ranking by the labeled-vs-unlabeled classifier is already correct; c matters only for probabilities and thresholds",
            "estimate c as the average predicted P(s=1|x) over held-out labeled positives (or c = P(s=1)/pi with a known prior)",
            "breaks if selection depends on x or the classifier is miscalibrated; with a known prior, unbiased / non-negative PU risk (nnPU) is an alternative",
        ],
        "source": "https://cs229.stanford.edu/summer2019/ps1.pdf",
        "links": [{"label": "CS229 PS1: incomplete, positive-only labels", "url": "https://cs229.stanford.edu/summer2019/ps1.pdf"}, {"label": "nnPU (Kiryo et al. 2017)", "url": "https://arxiv.org/abs/1703.00593"}],
    },
    # ================================================================== Puzzles
    {
        "id": "ml-puzzle-oob-fraction",
        "type": "puzzle",
        "track": "ml",
        "concept": "Ensembles & boosting",
        "title": "Out-of-bag fraction of a bootstrap sample",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""A bootstrap sample draws $n$ points with replacement from a dataset of $n$ points. As $n\to\infty$, what fraction of the original points does **not** appear in a given bootstrap sample? Give a decimal to three places.""",
        "final_answer": "0.368",
        "accept": ["1/e", "e^-1", "e^{-1}", "exp(-1)", "0.3679", "0.37"],
        "answer_tol": 2e-3,
        "answer": r"""A specific point is missed by one draw with probability $1-\frac1n$, and by all $n$ independent draws with probability $(1-\frac1n)^n\to e^{-1}\approx0.368$. So about 36.8% of points are out-of-bag for each tree and about 63.2% appear at least once. Already at $n=10$ the probability is $0.9^{10}\approx0.349$.

This is why bagging gives a free validation estimate: each point is OOB for about a third of the trees, and its OOB prediction averages only those. It also underlies the .632 bootstrap estimator of prediction error.""",
    },
    {
        "id": "ml-puzzle-vc-rectangles",
        "type": "puzzle",
        "track": "ml",
        "concept": "Generalization",
        "title": "VC dimension of axis-aligned rectangles",
        "difficulty": "medium",
        "priority": 1,
        "prompt": r"""Hypotheses are axis-aligned rectangles in $\mathbb R^2$: points inside are labeled $+$, outside $-$. What is the VC dimension of this class?""",
        "final_answer": "4",
        "accept": ["4", "four"],
        "answer": r"""**4 points can be shattered.** Place them in a diamond: $(0,1),(0,-1),(1,0),(-1,0)$. For any subset $S$ to label $+$, take the bounding box of $S$ (empty labeling: a tiny rectangle elsewhere). Since each point is the unique extreme in its direction, the bounding box of $S$ contains no point outside $S$.

**No 5 points can be shattered.** Among any 5 points, choose one point attaining each of min $x$, max $x$, min $y$, max $y$; that is at most 4 points. Label these $+$ and some remaining point $-$. Any axis-aligned rectangle containing the $+$ points contains their bounding box, which contains every point, including the $-$ one. So this labeling is impossible.

Hence VC $=4$. In general, axis-aligned boxes in $\mathbb R^d$ have VC dimension $2d$.

Related facts (VC theory itself lives in the theory track): halfspaces in $\mathbb R^d$ have VC dimension $d+1$. Any $d+1$ affinely independent points can be shattered, while Radon's theorem splits any $d+2$ points into two groups with intersecting convex hulls, a labeling no hyperplane realizes. VC dimension is not parameter count: $\mathrm{sign}(\sin(\omega x))$ has one parameter and infinite VC dimension.""",
    },
    {
        "id": "ml-puzzle-f1-random-baseline",
        "type": "puzzle",
        "track": "ml",
        "concept": "Metrics & calibration",
        "title": "F1 of a coin-flip classifier at 1% prevalence",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""1% of examples are positive. A classifier ignores its input and predicts "positive" with probability $1/2$, independently for each example. On a very large test set, what F1 score does it get for the positive class? Give four decimals.""",
        "final_answer": "0.0196",
        "accept": ["1/51", "0.0196", "0.01961", "0.019608"],
        "answer_tol": 1e-4,
        "answer": r"""Predictions are independent of labels, so precision equals the prevalence, $P=0.01$, and recall equals the positive-prediction rate, $R=0.5$:
$$F_1=\frac{2PR}{P+R}=\frac{2\cdot0.01\cdot0.5}{0.51}=\frac{1}{51}\approx0.0196.$$

In general, a random classifier that flags a fraction $q$ of examples has $F_1=2\pi q/(\pi+q)$ for prevalence $\pi$, which increases with $q$. The best trivial F1 comes from predicting everything positive: $2\pi/(1+\pi)\approx0.0198$. So the chance-level F1 under imbalance is about $2\pi$, not 0.5, the same lesson as PR-AUC's baseline of $\pi$. For the majority class, the same coin flip gets $F_1=2(0.99)(0.5)/1.49\approx0.664$, which is why "macro" vs "positive-class" F1 must be stated.""",
        "source": "https://huyenchip.com/ml-interviews-book/contents/7.3-objective-functions,-metrics,-and-evaluation.html",
    },
    {
        "id": "ml-puzzle-nb-duplicate-feature",
        "type": "puzzle",
        "track": "ml",
        "concept": "Nearest neighbors & Bayes",
        "title": "Naive Bayes with a duplicated feature",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Binary label $Y$ with $P(Y=1)=0.25$ and one binary feature $X$ with $P(X=1\mid Y=1)=0.8$, $P(X=1\mid Y=0)=0.4$. A data bug copies $X$ into a second column $X_2=X$. Naive Bayes is trained on $(X, X_2)$ with infinite data, so it learns the true marginals $P(Y)$, $P(X\mid Y)$, $P(X_2\mid Y)$ exactly. What is its test error rate?""",
        "final_answer": "0.35",
        "accept": ["0.35", "7/20", "35%"],
        "answer_tol": 1e-3,
        "answer": r"""**One feature (the Bayes classifier).** For $X=1$: $P(X{=}1,Y{=}1)=0.25\cdot0.8=0.20$ vs $P(X{=}1,Y{=}0)=0.75\cdot0.4=0.30$, so predict 0. For $X=0$: $0.05$ vs $0.45$, predict 0. It always predicts 0, with error $P(Y=1)=0.25$, which is the Bayes error.

**With the copy**, NB multiplies the evidence twice. For $X=X_2=1$: $0.25\cdot0.8^2=0.16$ vs $0.75\cdot0.4^2=0.12$, so it now predicts 1. For $X=X_2=0$: $0.25\cdot0.2^2=0.01$ vs $0.75\cdot0.6^2=0.27$, predict 0. The error becomes
$$P(X{=}1,Y{=}0)+P(X{=}0,Y{=}1)=0.30+0.05=0.35.$$

Double counting the likelihood ratio ($2^2=4$ instead of $2$) overrides the 3:1 prior. Logistic regression would not suffer this: it would split one weight across the two identical columns and keep the same decision rule, error 0.25. Correlated features hurt NB's decisions, not just its calibration.""",
        "source": "https://www.cs.cmu.edu/~tom/10701_sp11/midterm_sol.pdf",
    },
    {
        "id": "ml-puzzle-ccp-alpha",
        "type": "puzzle",
        "track": "ml",
        "concept": "Decision trees",
        "title": "Weakest-link pruning: when does the tree collapse to its root?",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""A classification tree has these training error rates $R(\cdot)$ (fraction of all training points misclassified if that node were a leaf):

- root $t_1$: $R=0.40$, children $t_2$ and $t_3$;
- $t_2$: $R=0.15$, children are leaves $t_4$ ($0.05$) and $t_5$ ($0.06$);
- $t_3$: $R=0.20$, children are leaf $t_6$ ($0.02$) and node $t_7$;
- $t_7$: $R=0.10$, children are leaves $t_8$ ($0.03$) and $t_9$ ($0.04$).

Cost-complexity pruning minimizes $R(T)+\alpha\cdot(\text{number of leaves})$. What is the smallest $\alpha$ at which the optimal subtree is the root alone?""",
        "final_answer": "0.065",
        "accept": ["0.065", "13/200"],
        "answer_tol": 1e-4,
        "answer": r"""Effective $\alpha$ of a node: $(R(t)-R(T_t))/(|\text{leaves}(T_t)|-1)$. Prune the smallest, then recompute.

- Full tree: $\alpha(t_2)=(0.15-0.11)/1=0.04$, $\alpha(t_7)=(0.10-0.07)/1=0.03$, $\alpha(t_3)=(0.20-0.09)/2=0.055$, $\alpha(t_1)=(0.40-0.20)/4=0.05$. Weakest link: **$t_7$ at 0.03**.
- After collapsing $t_7$: $\alpha(t_3)=(0.20-0.12)/1=0.08$, $\alpha(t_1)=(0.40-0.23)/3\approx0.057$, $\alpha(t_2)=0.04$. Prune **$t_2$ at 0.04**.
- Now leaves are $t_2,t_6,t_7$ with $R=0.27$: $\alpha(t_1)=(0.40-0.27)/2=0.065$ and $\alpha(t_3)=0.08$. The root is the weakest link: **collapse to the root at 0.065**.

Check directly: the root ($0.40+\alpha$) beats the best competitor, the 3-leaf tree $\{t_2,t_6,t_7\}$ ($0.27+3\alpha$), exactly when $\alpha\ge0.065$. All other subtrees lose earlier. The tempting answer $0.05$ (the root's effective $\alpha$ in the full tree) is wrong: effective $\alpha$ values change as the tree is pruned, and $t_3$'s value even exceeds the root's at the end, so $t_3$ is never pruned on its own.""",
        "source": "https://scikit-learn.org/stable/modules/tree.html#minimal-cost-complexity-pruning",
    },
    {
        "id": "ml-puzzle-mean-imputation",
        "type": "puzzle",
        "track": "ml",
        "concept": "Features & imperfect data",
        "title": "Correlation after mean imputation",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""A feature $x$ and the target $y$ have correlation $0.5$. In a very large dataset, 36% of the $x$ values are missing completely at random, and each missing value is replaced by the mean of the observed $x$ values. What correlation between the imputed feature and $y$ do you expect?""",
        "final_answer": "0.4",
        "accept": ["0.4", "2/5", "0.40"],
        "answer_tol": 1e-3,
        "answer": r"""Let $m=0.36$ be the missing fraction and $\tilde x$ the imputed feature. Imputed entries sit exactly at the mean, so they contribute nothing to deviations. Under MCAR the observed rows are a random subset:
- $\mathrm{Var}(\tilde x)=(1-m)\,\mathrm{Var}(x)$;
- $\mathrm{Cov}(\tilde x,y)=(1-m)\,\mathrm{Cov}(x,y)$.

Hence
$$\rho(\tilde x,y)=\frac{(1-m)\mathrm{Cov}(x,y)}{\sqrt{(1-m)\mathrm{Var}(x)}\,\sigma_y}=\sqrt{1-m}\;\rho=0.8\times0.5=0.4.$$

Side notes: the slope of $y$ on $\tilde x$ alone, $\mathrm{Cov}/\mathrm{Var}$, is unchanged here, but the slope of $\tilde x$ on $y$ shrinks by $1-m$. With other correlated covariates in the model, coefficients become biased too. Mean imputation also understates uncertainty, which is why multiple imputation or a missingness indicator is preferred.""",
        "source": "https://huyenchip.com/ml-interviews-book/contents/7.2-sampling-and-creating-training-data.html",
    },
]
