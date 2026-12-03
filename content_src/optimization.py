# Forward Pass content: track "optimization" (convexity, rates, acceleration, stochastic/adaptive methods,
# projection/proximal, duality/LP, second-order, non-convex landscapes, online learning).

_RAISES = r"""
def _raises(fn, exc=Exception):
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False
"""

ITEMS = [
    # ------------------------------------------------------------------ code
    {
        "id": "opt-gd-quadratic-iters",
        "type": "code",
        "track": "optimization",
        "concept": "Gradient descent & rates",
        "title": "GD with step 1/L on a quadratic: iterations to tolerance",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `gd_quadratic(A, b, x0, tol, max_iter=100000) -> (x, k)` that minimizes
$$f(x) = \tfrac12 x^\top A x - b^\top x,\qquad \nabla f(x) = Ax - b$$
for a symmetric positive definite `A` (shape `(n, n)`) by gradient descent with the fixed step $1/L$, where $L = \lambda_{\max}(A)$.

- Check the stopping rule **before** every step (including at `x0`): stop once $\|\nabla f(x)\|_2 \le$ `tol`, or after `max_iter` steps.
- Return the final iterate `x` (float array, shape `(n,)`) and `k`, the number of gradient steps taken (int).

**Example**
```
gd_quadratic(np.eye(2), np.ones(2), np.zeros(2), 1e-8)              ->  (array([1., 1.]), 1)
gd_quadratic(np.diag([1., 10.]), np.ones(2), np.zeros(2), 1e-6)[1]   ->  132
```
In the second call the stiff coordinate ($\lambda = 10 = L$) is solved in one step; the residual of the other shrinks by exactly $1 - 1/\kappa = 0.9$ per step, and $0.9^k \le 10^{-6}$ first holds at $k = 132$.""",
        "starter": "def gd_quadratic(A, b, x0, tol, max_iter=100000):\n    import numpy as np\n    pass\n",
        "solution": '''def gd_quadratic(A, b, x0, tol, max_iter=100000):
    import numpy as np
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    x = np.array(x0, dtype=float)
    L = np.linalg.eigvalsh(A).max()
    k = 0
    g = A @ x - b
    while np.linalg.norm(g) > tol and k < max_iter:
        x = x - g / L
        g = A @ x - b
        k += 1
    return x, k
''',
        "setup": '''
def _gd_rand():
    M = np.random.randn(6, 6)
    A = M @ M.T + 0.5 * np.eye(6)
    b = np.random.randn(6)
    x, k = gd_quadratic(A, b, np.zeros(6), 1e-8)
    ev = np.linalg.eigvalsh(A)
    bound = (ev[-1] / ev[0]) * np.log(np.linalg.norm(b) / 1e-8) + 1
    return bool(np.linalg.norm(A @ x - b) <= 1e-8 and 0 < k <= bound)
''',
        "tests": [
            {"call": "gd_quadratic(np.eye(2), np.ones(2), np.zeros(2), 1e-8)", "expect": "(np.array([1., 1.]), 1)"},
            {"call": "gd_quadratic(np.diag([1., 10.]), np.ones(2), np.zeros(2), 1e-6)[1]", "expect": "132"},
            {"call": "gd_quadratic(np.diag([2., 4., 8.]), np.array([2., 4., 8.]), np.zeros(3), 1e-3)", "check": "out[1] == 27 and np.allclose(out[0], 1.0, atol=1e-3)", "hidden": True},
            {"call": "gd_quadratic(np.diag([1., 2.]), np.array([1., 2.]), np.array([1., 1.]), 1e-9)", "expect": "(np.array([1., 1.]), 0)", "hidden": True},
            {"call": "gd_quadratic(np.diag([1., 100.]), np.ones(2), np.zeros(2), 1e-12, max_iter=5)[1]", "expect": "5", "hidden": True},
            {"call": "_gd_rand()", "expect": "True", "hidden": True},
        ],
        "answer": r"""The error $e = x - x^*$ evolves as $e^+ = (I - A/L)e$. In the eigenbasis each component is multiplied by $1 - \lambda_i/L \in [0, 1 - 1/\kappa]$ per step, so the residual $\|Ax - b\|$ shrinks by at least $1 - 1/\kappa$ per step and
$$k \le \kappa\log(r_0/\text{tol}) + 1 = O(\kappa\log(1/\epsilon)).$$
Directions with $\lambda = L$ are solved in one step. The low-curvature directions dominate the count: for $\kappa = 100$ and a $10^{-6}$ error reduction, $0.99^k \le 10^{-6}$ first holds at $k = 1375 \approx \kappa\ln 10^6$. The step $2/(L+\mu)$ needs about 691, and Polyak momentum or CG (factor $9/11$) about 69.

**Cost:** one matvec ($O(n^2)$) per step, plus a one-off `eigvalsh` ($O(n^3)$). At scale you estimate $L$ by power iteration or use backtracking.

**Pitfalls:**
- Check the stopping rule before stepping, so that $k = 0$ when $x_0$ is already optimal.
- Use `eigvalsh` (symmetric matrix, real eigenvalues), not `eigvals`.
- The step $2/(\mu + L)$ gives the better contraction $(\kappa-1)/(\kappa+1)$.
- For large $\kappa$, use CG or momentum, which depend on $\sqrt\kappa$.""",
    },
    {
        "id": "opt-armijo-backtracking",
        "type": "code",
        "track": "optimization",
        "concept": "Gradient descent & rates",
        "title": "Backtracking line search (Armijo condition)",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement backtracking line search with the Armijo (sufficient-decrease) condition:

`backtrack(f, grad, x, d, alpha0=1.0, rho=0.5, c=1e-4, max_iter=60) -> float`

- `f(x)` returns a float, `grad(x)` returns an array, and `x` and `d` are 1-D arrays.
- If $\nabla f(x)^\top d \ge 0$ (`d` is not a descent direction), raise `ValueError`.
- Try $\alpha = \alpha_0, \alpha_0\rho, \alpha_0\rho^2, \dots$ and return the first $\alpha$ with
$$f(x + \alpha d) \le f(x) + c\,\alpha\,\nabla f(x)^\top d.$$
- If `max_iter` trials are all rejected, return $\alpha_0\rho^{\text{max\_iter}}$.

**Example** with $f(x) = \|x\|^2$, $x = [1]$, $d = -\nabla f(x) = [-2]$:
```
backtrack(f, grad, x, d)          ->  0.5    # alpha = 1 lands at f = 1 (rejected); alpha = 0.5 lands at 0
backtrack(f, grad, x, d, c=0.6)   ->  0.25   # here accepted iff alpha <= 1 - c = 0.4
```""",
        "starter": "def backtrack(f, grad, x, d, alpha0=1.0, rho=0.5, c=1e-4, max_iter=60):\n    import numpy as np\n    pass\n",
        "solution": '''def backtrack(f, grad, x, d, alpha0=1.0, rho=0.5, c=1e-4, max_iter=60):
    import numpy as np
    x = np.asarray(x, dtype=float)
    d = np.asarray(d, dtype=float)
    fx = f(x)
    slope = float(np.dot(grad(x), d))
    if slope >= 0:
        raise ValueError("d is not a descent direction")
    a = alpha0
    for _ in range(max_iter):
        if f(x + a * d) <= fx + c * a * slope:
            return a
        a *= rho
    return a
''',
        "setup": _RAISES + '''
_sq = lambda x: float(np.dot(x, x))
_sqg = lambda x: 2.0 * np.asarray(x, dtype=float)
_rf = lambda x: (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2
_rg = lambda x: np.array([-2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0] ** 2), 200 * (x[1] - x[0] ** 2)])
_QA = np.array([[3., 1.], [1., 2.]])
_Qb = np.array([1., 1.])
_qf = lambda x: float(0.5 * x @ _QA @ x - _Qb @ x)
_qg = lambda x: _QA @ x - _Qb
_x0r = np.array([-1.2, 1.0])
_xq = np.array([2., -1.])
''',
        "tests": [
            {"call": "backtrack(_sq, _sqg, np.array([1.]), np.array([-2.]))", "expect": "0.5"},
            {"call": "backtrack(_sq, _sqg, np.array([1.]), np.array([-2.]), c=0.6)", "expect": "0.25"},
            {"call": "backtrack(_rf, _rg, _x0r, -_rg(_x0r))", "expect": "0.0009765625", "tol": 1e-12, "hidden": True},
            {"call": "backtrack(_rf, _rg, _x0r, -_rg(_x0r), rho=0.1)", "expect": "1e-3", "tol": 1e-12, "hidden": True},
            {"call": "backtrack(_qf, _qg, _xq, -np.linalg.solve(_QA, _qg(_xq)), c=0.25)", "expect": "1.0", "hidden": True},
            {"call": "_raises(lambda: backtrack(_sq, _sqg, np.array([1.]), np.array([1.])), ValueError)", "expect": "True", "hidden": True},
        ],
        "answer": r"""Armijo asks for a fixed fraction $c$ of the decrease the linear model predicts. Since $f(x + \alpha d) = f(x) + \alpha\nabla f^\top d + o(\alpha)$ and $c < 1$, small enough $\alpha$ always passes, so backtracking terminates for any descent direction.

**Why it works for GD:** for $L$-smooth $f$ and $d = -\nabla f$, the descent lemma gives $f(x - \alpha g) \le f(x) - \alpha(1 - L\alpha/2)\|g\|^2$. So every $\alpha \le 2(1-c)/L$ is accepted, and the returned step satisfies $\alpha \ge \min(\alpha_0,\ 2\rho(1-c)/L)$. You get the $1/L$-type rate without knowing $L$.

**Newton and quasi-Newton:** start from $\alpha_0 = 1$, so the full step is accepted near the solution and fast local convergence is kept. On a quadratic the Newton step is accepted whenever $c \le 1/2$ (hidden test).

**Wolfe conditions:** they add a curvature condition $\nabla f(x + \alpha d)^\top d \ge c_2\nabla f(x)^\top d$ with $c < c_2 < 1$, which rules out tiny steps. BFGS needs it to guarantee $y^\top s > 0$.

**Pitfalls:**
- Evaluate $f(x)$ and the slope once, outside the loop.
- Reject non-descent directions.
- $c$ is typically $10^{-4}$.""",
    },
    {
        "id": "opt-heavy-ball-vs-nesterov",
        "type": "code",
        "track": "optimization",
        "concept": "Momentum & acceleration",
        "title": "Heavy-ball vs Nesterov iterates on an ill-conditioned quadratic",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""On $f(x) = \tfrac12 x^\top A x$ ($A$ symmetric PSD, $\nabla f(x) = Ax$) implement

`momentum_iterates(A, x0, lr, beta, n, method="heavy_ball") -> ndarray of shape (n+1, d)`

returning $x_0, x_1, \dots, x_n$, with the convention $x_{-1} = x_0$ (zero initial velocity):

- `"heavy_ball"` (Polyak): $x_{k+1} = x_k - \eta\nabla f(x_k) + \beta(x_k - x_{k-1})$
- `"nesterov"`: $y_k = x_k + \beta(x_k - x_{k-1})$, then $x_{k+1} = y_k - \eta\nabla f(y_k)$
- any other `method` raises `ValueError`.

**Example** with `A=[[1.]]`, `x0=[1.]`, `lr=0.5`, `beta=0.5`, `n=3`:
```
heavy_ball -> [[1.], [0.5], [0.], [-0.25]]
nesterov   -> [[1.], [0.5], [0.125], [-0.03125]]
```""",
        "starter": "def momentum_iterates(A, x0, lr, beta, n, method=\"heavy_ball\"):\n    import numpy as np\n    pass\n",
        "solution": '''def momentum_iterates(A, x0, lr, beta, n, method="heavy_ball"):
    import numpy as np
    if method not in ("heavy_ball", "nesterov"):
        raise ValueError(method)
    A = np.asarray(A, dtype=float)
    x_prev = np.array(x0, dtype=float)
    x = x_prev.copy()
    out = [x.copy()]
    for _ in range(n):
        if method == "heavy_ball":
            x_new = x - lr * (A @ x) + beta * (x - x_prev)
        else:
            y = x + beta * (x - x_prev)
            x_new = y - lr * (A @ y)
        x_prev, x = x, x_new
        out.append(x.copy())
    return np.array(out)
''',
        "setup": _RAISES + '''
def _mom_ill():
    A = np.diag([1., 100.])
    x0 = np.array([1., 1.])
    L, mu = 100., 1.
    lr_hb = 4 / (np.sqrt(L) + np.sqrt(mu)) ** 2
    b_hb = ((np.sqrt(L) - np.sqrt(mu)) / (np.sqrt(L) + np.sqrt(mu))) ** 2
    hb = momentum_iterates(A, x0, lr_hb, b_hb, 100)
    gd = momentum_iterates(A, x0, 1 / L, 0.0, 100)
    k = np.sqrt(L / mu)
    nag = momentum_iterates(A, x0, 1 / L, (k - 1) / (k + 1), 100, "nesterov")
    return [float(np.linalg.norm(hb[-1])), float(np.linalg.norm(gd[-1])), float(np.linalg.norm(nag[-1])), hb.shape]

def _mom_stable_range():
    A = np.diag([1., 100.])
    x0 = np.array([1., 1.])
    gd = momentum_iterates(A, x0, 0.025, 0.0, 50)
    hb = momentum_iterates(A, x0, 0.025, 0.5, 50)
    return [float(np.linalg.norm(gd[-1])), float(np.linalg.norm(hb[-1]))]

def _mom_beta0():
    A = np.diag([1., 3.])
    x0 = np.array([1., -2.])
    a = momentum_iterates(A, x0, 0.1, 0.0, 6)
    b = momentum_iterates(A, x0, 0.1, 0.0, 6, "nesterov")
    ref = np.array([[(1 - 0.1) ** k, -2 * (1 - 0.3) ** k] for k in range(7)])
    return bool(np.allclose(a, b) and np.allclose(a, ref))
''',
        "tests": [
            {"call": "momentum_iterates([[1.]], [1.], 0.5, 0.5, 3)", "expect": "np.array([[1.], [0.5], [0.], [-0.25]])"},
            {"call": "momentum_iterates([[1.]], [1.], 0.5, 0.5, 3, 'nesterov')", "expect": "np.array([[1.], [0.5], [0.125], [-0.03125]])"},
            {"call": "_mom_beta0()", "expect": "True", "hidden": True},
            {"call": "_mom_ill()", "check": "out[0] < 1e-5 and out[1] > 0.3 and out[2] < 1e-3 and tuple(out[3]) == (101, 2)", "hidden": True},
            {"call": "_mom_stable_range()", "check": "out[0] > 1e3 and out[1] < 0.1", "hidden": True},
            {"call": "_raises(lambda: momentum_iterates([[1.]], [1.], 0.1, 0.5, 2, 'adam'), ValueError)", "expect": "True", "hidden": True},
        ],
        "answer": r"""**Per-eigendirection dynamics.** On a quadratic, each eigendirection $\lambda$ follows a 2×2 linear recurrence. For heavy ball the characteristic polynomial is $z^2 - (1 + \beta - \eta\lambda)z + \beta$.

**Polyak's tuning.** With $\eta = 4/(\sqrt L + \sqrt\mu)^2$ and $\beta = \big(\tfrac{\sqrt\kappa - 1}{\sqrt\kappa + 1}\big)^2$, every root has modulus $\sqrt\beta = \tfrac{\sqrt\kappa-1}{\sqrt\kappa+1}$. That means $O(\sqrt\kappa\log\frac1\epsilon)$ iterations instead of GD's $O(\kappa\log\frac1\epsilon)$. On the $\kappa = 100$ test, the error after 100 steps is $\sim 10^{-7}$ vs 0.37 for GD.

**Larger stable step.** Momentum widens the stable range to $0 < \eta\lambda < 2(1+\beta)$. In the hidden test, $\eta = 0.025 > 2/L$ makes GD diverge while heavy ball with $\beta = 0.5$ converges.

**Nesterov** takes the gradient at the look-ahead point. With $\eta = 1/L$ and $\beta = \tfrac{\sqrt\kappa-1}{\sqrt\kappa+1}$ it contracts like $1 - 1/\sqrt\kappa$. Unlike heavy ball, it provably accelerates on **every** smooth strongly convex function. Heavy ball with Polyak's parameters can cycle on non-quadratic ones (Lessard et al. 2016).

Neither method decreases $f$ monotonically. Cost: one matvec per step.

**Pitfalls:**
- Start with $x_{-1} = x_0$.
- In Nesterov, the momentum term uses the previous $x$, not the previous $y$.""",
    },
    {
        "id": "opt-project-simplex",
        "type": "code",
        "track": "optimization",
        "concept": "Projection & constraints",
        "title": "Exact Euclidean projection onto the simplex",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `project_simplex(v, z=1.0)` that returns
$$\Pi(v) = \arg\min_{x}\ \|x - v\|_2^2\quad\text{s.t.}\quad x \ge 0,\ \textstyle\sum_i x_i = z$$
for a 1-D float array `v` (length $n \ge 1$) and $z > 0$. Use the exact sort-based algorithm ($O(n\log n)$), not an iterative solver.

**Example**
```
project_simplex(np.array([0.4, 0.3, 0.9, -0.2]))  ->  array([0.2, 0.1, 0.7, 0. ])
project_simplex(np.array([0.5, 0.5]))             ->  array([0.5, 0.5])
```""",
        "starter": "def project_simplex(v, z=1.0):\n    import numpy as np\n    pass\n",
        "solution": '''def project_simplex(v, z=1.0):
    import numpy as np
    v = np.asarray(v, dtype=float)
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - z
    j = np.arange(1, len(v) + 1)
    rho = np.nonzero(u - css / j > 0)[0][-1]
    theta = css[rho] / (rho + 1)
    return np.maximum(v - theta, 0.0)
''',
        "setup": '''
def _simplex_check():
    v = np.random.randn(8) * 2
    x = project_simplex(v)
    ok = bool(np.all(x >= 0) and abs(x.sum() - 1) < 1e-9)
    supp = x > 0
    theta = np.mean(v[supp] - x[supp])
    ok = ok and bool(np.allclose(x, np.maximum(v - theta, 0)))
    Y = np.random.dirichlet(np.ones(8), size=2000)
    ok = ok and bool(np.all(np.linalg.norm(Y - v, axis=1) >= np.linalg.norm(x - v) - 1e-12))
    return ok
''',
        "tests": [
            {"call": "project_simplex(np.array([0.4, 0.3, 0.9, -0.2]))", "expect": "np.array([0.2, 0.1, 0.7, 0.])"},
            {"call": "project_simplex(np.array([0.5, 0.5]))", "expect": "np.array([0.5, 0.5])"},
            {"call": "project_simplex(np.array([2., 1., 0.]))", "expect": "np.array([1., 0., 0.])", "hidden": True},
            {"call": "project_simplex(np.array([-1., -1.]))", "expect": "np.array([0.5, 0.5])", "hidden": True},
            {"call": "project_simplex(np.array([3., 1., 0.]), 2.0)", "expect": "np.array([2., 0., 0.])", "hidden": True},
            {"call": "project_simplex(np.array([5.]))", "expect": "np.array([1.])", "hidden": True},
            {"call": "_simplex_check()", "expect": "True", "hidden": True},
        ],
        "answer": r"""**KKT.** For $\min\tfrac12\|x - v\|^2$ s.t. $\mathbf 1^\top x = z$, $x \ge 0$, the solution is $x_i = \max(v_i - \theta, 0)$. The shift $\theta$ solves the monotone 1-D equation $\sum_i\max(v_i - \theta, 0) = z$.

**Algorithm.**
1. Sort descending into $u$.
2. The support is the top $\rho$ entries, with $\rho = \max\{j : u_j - (\sum_{i\le j}u_i - z)/j > 0\}$. The condition holds on a prefix, so take its last index.
3. Set $\theta = (\sum_{i\le\rho}u_i - z)/\rho$.

Cost $O(n\log n)$. A pivoting variant runs in expected $O(n)$ (Duchi et al. 2008).

**Pitfalls:**
- Off-by-one in $\rho$: $j$ is 1-indexed.
- Do not assume the input is already normalized.
- Points already on the simplex must come back unchanged.

**Uses:**
- Projected gradient on mixture or attention weights.
- **Sparsemax** is exactly this projection applied to the logits.
- Projection onto the $\ell_1$ ball (apply it to $|v|$).
- Probability-constrained QPs.""",
    },
    {
        "id": "opt-project-norm-balls",
        "type": "code",
        "track": "optimization",
        "concept": "Projection & constraints",
        "title": "Projection onto L2, L-infinity and L1 balls",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `project_ball(v, r, norm)` that returns the Euclidean projection of the 1-D array `v` onto $\{x : \|x\|_p \le r\}$, with $r > 0$ and `norm` in `"l2"`, `"linf"`, `"l1"`.

- Points already inside the ball are returned unchanged (as a float array).
- For `"l1"`, reduce the problem to a projection of $|v|$ onto the simplex of radius $r$, implemented inside your function.
- Any other `norm` raises `ValueError`.

**Example**
```
project_ball(np.array([3., 4.]), 1, "l2")         ->  array([0.6, 0.8])
project_ball(np.array([3., -4., 0.5]), 1, "linf") ->  array([ 1. , -1. ,  0.5])
project_ball(np.array([2., -2., 1.]), 3, "l1")    ->  array([ 1.3333, -1.3333,  0.3333])
```""",
        "starter": "def project_ball(v, r, norm=\"l2\"):\n    import numpy as np\n    pass\n",
        "solution": '''def project_ball(v, r, norm="l2"):
    import numpy as np
    v = np.asarray(v, dtype=float)
    if norm == "l2":
        n = np.linalg.norm(v)
        return v.copy() if n <= r else v * (r / n)
    if norm == "linf":
        return np.clip(v, -r, r)
    if norm == "l1":
        a = np.abs(v)
        if a.sum() <= r:
            return v.copy()
        u = np.sort(a)[::-1]
        css = np.cumsum(u) - r
        j = np.arange(1, len(a) + 1)
        k = np.nonzero(u - css / j > 0)[0][-1]
        theta = css[k] / (k + 1)
        return np.sign(v) * np.maximum(a - theta, 0.0)
    raise ValueError(norm)
''',
        "setup": _RAISES + '''
def _l1_kkt():
    v = np.random.randn(12) * 3
    r = 2.5
    x = project_ball(v, r, "l1")
    ok = abs(np.abs(x).sum() - r) < 1e-9
    supp = np.abs(x) > 1e-12
    theta = np.mean(np.abs(v[supp]) - np.abs(x[supp]))
    ok = ok and theta >= 0 and np.allclose(np.abs(v[supp]) - np.abs(x[supp]), theta)
    ok = ok and np.all(np.abs(v[~supp]) <= theta + 1e-9)
    ok = ok and np.all(np.sign(x[supp]) == np.sign(v[supp]))
    return bool(ok)
''',
        "tests": [
            {"call": "project_ball(np.array([3., 4.]), 1, 'l2')", "expect": "np.array([0.6, 0.8])"},
            {"call": "project_ball(np.array([2., -2., 1.]), 3, 'l1')", "expect": "np.array([4/3, -4/3, 1/3])"},
            {"call": "project_ball(np.array([3., -4., 0.5]), 1, 'linf')", "expect": "np.array([1., -1., 0.5])", "hidden": True},
            {"call": "project_ball(np.array([3., 4.]), 10, 'l2')", "expect": "np.array([3., 4.])", "hidden": True},
            {"call": "project_ball(np.array([0.5, -0.2]), 1, 'l1')", "expect": "np.array([0.5, -0.2])", "hidden": True},
            {"call": "project_ball(np.array([3., -1.]), 2, 'l1')", "expect": "np.array([2., 0.])", "hidden": True},
            {"call": "_l1_kkt()", "expect": "True", "hidden": True},
            {"call": "_raises(lambda: project_ball(np.array([1.]), 1, 'l3'), ValueError)", "expect": "True", "hidden": True},
        ],
        "answer": r"""**The three projections.**
- **$\ell_2$:** scale radially, $v\cdot\min(1, r/\|v\|)$.
- **$\ell_\infty$:** the constraint is separable, so clip each coordinate to $[-r, r]$.
- **$\ell_1$:** by sign symmetry the projection keeps signs, and $|x|$ is the simplex projection of $|v|$ (when $\|v\|_1 > r$). So $x = \mathrm{sign}(v)\odot\max(|v| - \theta, 0)$: soft-thresholding with a data-dependent $\theta$. This is why $\ell_1$ constraints produce exact zeros.

Cost: $O(n)$, $O(n)$ and $O(n\log n)$.

**Moreau decomposition** ties these to proximal operators: $v = \mathrm{prox}_h(v) + \mathrm{prox}_{h^*}(v)$. With $h = r\|\cdot\|_1$, the conjugate $h^*$ is the indicator of the $\ell_\infty$ ball of radius $r$, so
$$\mathrm{softthresh}(v, r) = v - \mathrm{clip}(v, -r, r).$$
Projections are proximal operators of indicator functions, which is how projected GD becomes a special case of proximal gradient.

**Pitfalls:**
- Test "inside the ball" first; otherwise the $\ell_1$ branch shrinks points that are already feasible.
- In the $\ell_2$ branch, avoid dividing by zero when $v = 0$.
- Return copies, not views of the input.""",
    },
    {
        "id": "opt-ista-fista-lasso",
        "type": "code",
        "track": "optimization",
        "concept": "Nonsmooth & proximal",
        "title": "Soft-thresholding, ISTA and FISTA for the lasso",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Lasso objective: $F(w) = \tfrac12\|Xw - y\|_2^2 + \lambda\|w\|_1$. Implement:

1. `soft_threshold(v, t)`: elementwise $\mathrm{sign}(v)\max(|v| - t, 0)$, the prox of $t\|\cdot\|_1$.
2. `lasso_prox_grad(X, y, lam, n_iter, accelerated=False) -> w` (shape `(d,)`): exactly `n_iter` proximal-gradient steps from $w_0 = 0$ with step $1/L$, where $L = \lambda_{\max}(X^\top X)$.

- **ISTA:** $w_k = S\big(w_{k-1} - X^\top(Xw_{k-1} - y)/L,\ \lambda/L\big)$.
- **FISTA** (Beck-Teboulle): $z_1 = w_0$, $t_1 = 1$. For $k = 1..n$:
  - $w_k = S\big(z_k - X^\top(Xz_k - y)/L,\ \lambda/L\big)$
  - $t_{k+1} = \tfrac{1 + \sqrt{1 + 4t_k^2}}{2}$
  - $z_{k+1} = w_k + \tfrac{t_k - 1}{t_{k+1}}(w_k - w_{k-1})$

**Example**
```
soft_threshold(np.array([3., -0.5, -2., 0.]), 1.)  ->  [2., 0., -1., 0.]
X = [[1, 1], [0, 1]], y = [2, 1], lam = 0.5, n_iter = 3:
  ISTA  -> [0.55321559, 0.96711096]
  FISTA -> [0.55065436, 0.96869388]
```""",
        "starter": "def soft_threshold(v, t):\n    import numpy as np\n    pass\n\n\ndef lasso_prox_grad(X, y, lam, n_iter, accelerated=False):\n    import numpy as np\n    pass\n",
        "solution": '''def soft_threshold(v, t):
    import numpy as np
    v = np.asarray(v, dtype=float)
    return np.sign(v) * np.maximum(np.abs(v) - t, 0.0)


def lasso_prox_grad(X, y, lam, n_iter, accelerated=False):
    import numpy as np
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    L = np.linalg.eigvalsh(X.T @ X).max()
    w = np.zeros(X.shape[1])
    z = w.copy()
    t = 1.0
    for _ in range(n_iter):
        w_new = soft_threshold(z - X.T @ (X @ z - y) / L, lam / L)
        if accelerated:
            t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
            z = w_new + ((t - 1) / t_new) * (w_new - w)
            t = t_new
        else:
            z = w_new
        w = w_new
    return w
''',
        "setup": '''
_LX = np.array([[1., 1.], [0., 1.]])
_Ly = np.array([2., 1.])

def _lasso_F(X, y, lam, w):
    return 0.5 * np.sum((X @ w - y) ** 2) + lam * np.abs(w).sum()

def _lasso_kkt():
    X = np.random.randn(30, 8)
    wt = np.array([2., -1.5, 0, 0, 1., 0, 0, 0])
    y = X @ wt + 0.1 * np.random.randn(30)
    lam = 3.0
    res = []
    for w in (lasso_prox_grad(X, y, lam, 2000), lasso_prox_grad(X, y, lam, 500, True)):
        c = X.T @ (y - X @ w)
        nz = np.abs(w) > 1e-10
        res.append(bool(np.all(np.abs(c[nz] - lam * np.sign(w[nz])) < 1e-6) and np.all(np.abs(c[~nz]) <= lam + 1e-6) and nz.sum() >= 3))
    return res

def _lasso_ill():
    X = np.random.randn(40, 10) @ np.diag(np.logspace(0, -2, 10))
    y = np.random.randn(40)
    lam = 0.05
    fi = _lasso_F(X, y, lam, lasso_prox_grad(X, y, lam, 200))
    ff = _lasso_F(X, y, lam, lasso_prox_grad(X, y, lam, 200, True))
    return [fi, ff]
''',
        "tests": [
            {"call": "soft_threshold(np.array([3., -0.5, -2., 0.]), 1.)", "expect": "np.array([2., 0., -1., 0.])"},
            {"call": "lasso_prox_grad(_LX, _Ly, 0.5, 3)", "expect": "np.array([0.55321559, 0.96711096])", "tol": 1e-7},
            {"call": "lasso_prox_grad(_LX, _Ly, 0.5, 3, True)", "expect": "np.array([0.55065436, 0.96869388])", "tol": 1e-7, "hidden": True},
            {"call": "lasso_prox_grad(_LX, _Ly, 0.5, 6, True)", "expect": "np.array([0.51825107, 0.98872022])", "tol": 1e-7, "hidden": True},
            {"call": "lasso_prox_grad(np.eye(3), np.array([3., -0.5, -2.]), 1., 1)", "expect": "np.array([2., 0., -1.])", "hidden": True},
            {"call": "_lasso_kkt()", "expect": "[True, True]", "hidden": True},
            {"call": "_lasso_ill()", "check": "out[1] < out[0] - 0.05", "hidden": True},
        ],
        "answer": r"""**Idea.** Linearize only the smooth part and keep the $\ell_1$ term exact. The resulting subproblem is solved in closed form by soft-thresholding with threshold $\lambda/L$.

**Rates.** Step $1/L$ makes the quadratic model an upper bound, so ISTA is monotone with $F(w_k) - F^* \le L\|w_0 - w^*\|^2/(2k)$. FISTA adds Nesterov extrapolation and gets $2L\|w_0 - w^*\|^2/(k+1)^2$, but it is **not monotone**. On well-conditioned data ISTA can be ahead early; on the ill-conditioned hidden test FISTA wins clearly. The first momentum coefficient is $(t_1 - 1)/t_2 = 0$, so the first two FISTA iterates equal ISTA's.

**Optimality certificate.** On the support, $X^\top(y - Xw) = \lambda\,\mathrm{sign}(w_j)$; off it, $|X^\top(y - Xw)|_j \le \lambda$. If $\lambda \ge \|X^\top y\|_\infty$, then $w^* = 0$.

**Cost:** two matvecs per iteration, $O(nd)$.

**Pitfalls:**
- The threshold is $\lambda/L$, not $\lambda$.
- Keep $w_{k-1}$ for the momentum term.
- Compute $L$ once (power iteration if $X$ is large).
- Adaptive restart (reset $t$ when $F$ increases) restores monotonicity and gives linear rates under strong convexity.

The lasso by coordinate descent is a separate item in the ML track.""",
    },
    {
        "id": "opt-frank-wolfe-simplex",
        "type": "code",
        "track": "optimization",
        "concept": "Projection & constraints",
        "title": "Frank-Wolfe on the simplex with the duality-gap certificate",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Minimize $f(x) = \tfrac12 x^\top Qx + c^\top x$ over the probability simplex $\Delta = \{x \ge 0, \sum_i x_i = 1\}$, with $Q$ symmetric PSD and $x_0 \in \Delta$, using Frank-Wolfe (conditional gradient):

`frank_wolfe_simplex(Q, c, x0, n_iter) -> (x, gaps)`

For $k = 0, \dots, n_{\text{iter}} - 1$:
1. $g = Qx + c$.
2. $s = e_i$ with $i = \arg\min_i g_i$ (lowest index on ties).
3. $\text{gap}_k = g^\top(x - s)$, computed **before** the update.
4. $\gamma = 2/(k+2)$, then $x \leftarrow x + \gamma(s - x)$.

Return the final `x` (float array) and `gaps` (list of `n_iter` floats).

**Example** with `Q = I`, `c = -[0.2, 0.5, 0.3]`, `x0 = [1, 0, 0]`, `n_iter = 4`:
```
x    -> [0.3, 0.5, 0.2]
gaps -> [1.3, 0.8, 0.38888889, 0.43888889]
```""",
        "starter": "def frank_wolfe_simplex(Q, c, x0, n_iter):\n    import numpy as np\n    pass\n",
        "solution": '''def frank_wolfe_simplex(Q, c, x0, n_iter):
    import numpy as np
    Q = np.asarray(Q, dtype=float)
    c = np.asarray(c, dtype=float)
    x = np.array(x0, dtype=float)
    gaps = []
    for k in range(n_iter):
        g = Q @ x + c
        i = int(np.argmin(g))
        s = np.zeros_like(x)
        s[i] = 1.0
        gaps.append(float(g @ (x - s)))
        gamma = 2.0 / (k + 2)
        x = x + gamma * (s - x)
    return x, gaps
''',
        "setup": '''
_fwp = np.array([0.2, 0.5, 0.3])

def _fw_gap_bounds():
    ok = True
    x_prev = np.array([1., 0., 0.])
    for K in range(1, 40):
        x, gaps = frank_wolfe_simplex(np.eye(3), -_fwp, np.array([1., 0., 0.]), K)
        sub_prev = 0.5 * np.sum((x_prev - _fwp) ** 2)
        ok = ok and gaps[-1] >= sub_prev - 1e-12
        x_prev = x
    return bool(ok)

def _fw_rate():
    out = []
    for K in (10, 100):
        x, _ = frank_wolfe_simplex(np.eye(3), -_fwp, np.array([1., 0., 0.]), K)
        out.append(bool(0.5 * np.sum((x - _fwp) ** 2) <= 4.0 / (K + 2) and abs(x.sum() - 1) < 1e-12 and np.all(x >= 0)))
    return out

def _fw_sparse():
    M = np.random.randn(20, 20)
    x0 = np.zeros(20)
    x0[0] = 1.0
    x, _ = frank_wolfe_simplex(M @ M.T, np.random.randn(20), x0, 5)
    return int(np.count_nonzero(x))
''',
        "tests": [
            {"call": "frank_wolfe_simplex(np.eye(3), -np.array([0.2, 0.5, 0.3]), np.array([1., 0., 0.]), 4)", "expect": "(np.array([0.3, 0.5, 0.2]), [1.3, 0.8, 0.38888889, 0.43888889])", "tol": 1e-7},
            {"call": "frank_wolfe_simplex(np.zeros((3, 3)), np.array([3., 1., 2.]), np.ones(3) / 3, 3)", "expect": "(np.array([0., 1., 0.]), [1.0, 0.0, 0.0])"},
            {"call": "_fw_gap_bounds()", "expect": "True", "hidden": True},
            {"call": "_fw_rate()", "expect": "[True, True]", "hidden": True},
            {"call": "_fw_sparse()", "check": "out <= 6", "hidden": True},
        ],
        "answer": r"""**Projection-free.** Frank-Wolfe only needs a linear minimization oracle (LMO). On the simplex the LMO is the smallest gradient coordinate ($O(n)$), so no projection is ever computed. Every iterate is a convex combination of $x_0$ and at most $k$ vertices, so it is sparse (at most $k+1$ nonzeros starting from a vertex). Since $\gamma_0 = 1$, $x_0$ is discarded after the first step.

**Rate.** $f(x_k) - f^* \le 2LD^2/(k+2)$, with $L = \lambda_{\max}(Q)$ and $D$ the diameter ($\sqrt2$ for the simplex).

**Certificate.** By convexity, $f^* \ge f(x) + \min_{s\in\Delta}\nabla f(x)^\top(s - x)$, so the FW gap $g^\top(x - s) \ge f(x) - f^*$. It is a free stopping criterion. It is not monotone: note the bump 0.389 → 0.439 in the example.

**Cost:** one matvec per step here.

**Pitfalls:**
- Index $\gamma_k = 2/(k+2)$ from $k = 0$.
- Compute the gap before moving.
- When the optimum lies on a face, vanilla FW zig-zags at $O(1/k)$. Away-step and pairwise FW converge linearly on polytopes.""",
    },
    {
        "id": "opt-conjugate-gradient",
        "type": "code",
        "track": "optimization",
        "concept": "Newton, quasi-Newton & CG",
        "title": "Conjugate gradient for SPD systems",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `conjugate_gradient(A, b, x0=None, tol=1e-10, max_iter=None) -> (x, k)` that solves $Ax = b$ for a symmetric positive definite `A` (shape `(n, n)`).

- `x0=None` means start from zeros. `max_iter=None` means $10n$.
- Check before every iteration: stop as soon as $\|r\|_2 = \|b - Ax\|_2 \le$ `tol` (so `k = 0` if `x0` already solves the system), or after `max_iter` iterations.
- Use the standard recurrences, with one matrix-vector product per iteration. Do **not** call `np.linalg.solve`.
- Return the solution and `k`, the number of iterations performed.

**Example**
```
conjugate_gradient(np.diag([1., 2., 3.]), np.ones(3))  ->  (array([1., 0.5, 0.33333333]), 3)
```""",
        "starter": "def conjugate_gradient(A, b, x0=None, tol=1e-10, max_iter=None):\n    import numpy as np\n    pass\n",
        "solution": '''def conjugate_gradient(A, b, x0=None, tol=1e-10, max_iter=None):
    import numpy as np
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(b)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    if max_iter is None:
        max_iter = 10 * n
    r = b - A @ x
    p = r.copy()
    rs = float(r @ r)
    k = 0
    while np.sqrt(rs) > tol and k < max_iter:
        Ap = A @ p
        alpha = rs / float(p @ Ap)
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = float(r @ r)
        p = r + (rs_new / rs) * p
        rs = rs_new
        k += 1
    return x, k
''',
        "setup": '''
def _cg_lowrank():
    U = np.random.randn(50, 3)
    A = 2 * np.eye(50) + U @ U.T
    b = np.random.randn(50)
    x, k = conjugate_gradient(A, b)
    return [k, float(np.linalg.norm(A @ x - b))]

def _cg_rand():
    M = np.random.randn(30, 30)
    A = M @ M.T + np.eye(30)
    b = np.random.randn(30)
    x, k = conjugate_gradient(A, b)
    xs = np.linalg.solve(A, b)
    x2, k2 = conjugate_gradient(A, b, x0=xs)
    _, k3 = conjugate_gradient(A, b, max_iter=3)
    return [bool(np.linalg.norm(A @ x - b) <= 1e-8), k <= 300, k2, k3]
''',
        "tests": [
            {"call": "conjugate_gradient(np.diag([1., 2., 3.]), np.ones(3))", "expect": "(np.array([1., 0.5, 1/3]), 3)"},
            {"call": "_cg_lowrank()", "check": "out[0] <= 4 and out[1] < 1e-8"},
            {"call": "_cg_rand()", "expect": "[True, True, 0, 3]", "hidden": True},
            {"call": "conjugate_gradient(np.array([[4.]]), np.array([2.]))", "expect": "(np.array([0.5]), 1)", "hidden": True},
            {"call": "conjugate_gradient(np.array([[2., 1.], [1., 3.]]), np.array([1., 2.]), x0=np.array([5., -5.]))", "check": "out[1] <= 2 and np.allclose(out[0], [0.2, 0.6])", "hidden": True},
        ],
        "answer": r"""**Recurrences.**
- Start with $r_0 = b - Ax_0$ and $p_0 = r_0$.
- $\alpha = r^\top r / p^\top Ap$, then $x \mathrel{+}= \alpha p$ and $r \mathrel{-}= \alpha Ap$.
- $\beta = r_{\text{new}}^\top r_{\text{new}} / r^\top r$, then $p = r_{\text{new}} + \beta p$.

**Why it terminates.** The directions are $A$-conjugate and the residuals mutually orthogonal, so $x_k$ minimizes the $A$-norm error over $x_0 + \mathcal K_k(A, r_0)$. In exact arithmetic CG finishes in at most (number of distinct eigenvalues) steps. $2I + UU^\top$ with $U$ of rank 3 has 4 distinct eigenvalues, hence $\le 4$ iterations even for $n = 50$.

**Rate.** $\|e_k\|_A \le 2\big(\tfrac{\sqrt\kappa-1}{\sqrt\kappa+1}\big)^k\|e_0\|_A$.

**Cost.** One matvec plus $O(n)$ work per iteration, and $O(n)$ memory. CG only needs the map $v \mapsto Av$, which is why Hessian-free optimization and TRPO run it on Hessian- or Fisher-vector products.

**Pitfalls:**
- In floating point, conjugacy is gradually lost, so iterations can exceed $n$ (hence the $10n$ default).
- In practice use a relative tolerance $\|r\| \le \epsilon\|b\|$.
- $A$ must be SPD. If it is indefinite, $p^\top Ap$ can be $\le 0$; use MINRES instead.""",
    },
    {
        "id": "opt-bfgs-inverse-update",
        "type": "code",
        "track": "optimization",
        "concept": "Newton, quasi-Newton & CG",
        "title": "One BFGS update of the inverse Hessian",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Given the current inverse-Hessian approximation $H$ ($n \times n$, symmetric positive definite), the step $s = x_{k+1} - x_k$ and the gradient change $y = \nabla f_{k+1} - \nabla f_k$, implement

`bfgs_inverse_update(H, s, y) -> H_new`
$$H_{\text{new}} = (I - \rho\,s y^\top)\,H\,(I - \rho\,y s^\top) + \rho\,s s^\top,\qquad \rho = \frac{1}{y^\top s}.$$
If $y^\top s \le 10^{-12}$ (the curvature condition fails), skip the update and return a copy of `H`.

**Example**
```
bfgs_inverse_update(np.eye(2), np.array([1., 0.]), np.array([2., 1.]))
  -> [[ 0.75, -0.5 ],
      [-0.5 ,  1.  ]]        # and H_new @ y == s
```""",
        "starter": "def bfgs_inverse_update(H, s, y):\n    import numpy as np\n    pass\n",
        "solution": '''def bfgs_inverse_update(H, s, y):
    import numpy as np
    H = np.asarray(H, dtype=float)
    s = np.asarray(s, dtype=float)
    y = np.asarray(y, dtype=float)
    sy = float(s @ y)
    if sy <= 1e-12:
        return H.copy()
    rho = 1.0 / sy
    Hy = H @ y
    return (H - rho * (np.outer(Hy, s) + np.outer(s, Hy))
            + (rho * rho * float(y @ Hy) + rho) * np.outer(s, s))
''',
        "setup": '''
def _bfgs_props():
    M = np.random.randn(4, 4)
    B = M @ M.T + np.eye(4)
    H = np.linalg.inv(B)
    s = np.random.randn(4)
    A = np.random.randn(4, 4)
    A = A @ A.T + np.eye(4)
    y = A @ s
    Hn = bfgs_inverse_update(H, s, y)
    Bn = B - np.outer(B @ s, B @ s) / (s @ B @ s) + np.outer(y, y) / (y @ s)
    return [bool(np.allclose(Hn @ y, s)), bool(np.allclose(Hn, Hn.T)),
            bool(np.linalg.eigvalsh(Hn).min() > 0), bool(np.allclose(Hn, np.linalg.inv(Bn)))]
''',
        "tests": [
            {"call": "bfgs_inverse_update(np.eye(2), np.array([1., 0.]), np.array([2., 1.]))", "expect": "np.array([[0.75, -0.5], [-0.5, 1.]])"},
            {"call": "bfgs_inverse_update(np.array([[1.]]), np.array([1.]), np.array([2.]))", "expect": "np.array([[0.5]])"},
            {"call": "bfgs_inverse_update(np.eye(2), np.array([1., 0.]), np.array([-1., 1.]))", "expect": "np.eye(2)", "hidden": True},
            {"call": "_bfgs_props()", "expect": "[True, True, True, True]", "hidden": True},
        ],
        "answer": r"""**Secant condition.** The update enforces $H_{\text{new}}y = s$: the new inverse-Hessian model reproduces the observed gradient change. Among symmetric matrices satisfying the secant condition, BFGS is the closest to $H$ in a weighted Frobenius norm. It is a rank-2 update.

**Positive definiteness.** If $H \succ 0$ and $y^\top s > 0$, then $v^\top H_{\text{new}}v = (Vv)^\top H(Vv) + \rho(s^\top v)^2 > 0$. A Wolfe line search guarantees $y^\top s > 0$ for any $f$; strong convexity makes it automatic.

**Relation to the $B$-form.** $H_{\text{new}}$ is the Sherman-Morrison-Woodbury inverse of $B_{\text{new}} = B - \frac{Bss^\top B}{s^\top Bs} + \frac{yy^\top}{y^\top s}$ (checked in a hidden test). DFP is the dual update, with the roles of $(s, y)$ and $(H, B)$ swapped.

**Cost.** Expand to $H - \rho(Hy\,s^\top + s\,y^\top H) + (\rho^2 y^\top Hy + \rho)ss^\top$, which is $O(n^2)$. Two explicit matrix products would cost $O(n^3)$.

**Convergence.** On a quadratic with exact line search, BFGS terminates in $n$ steps with $H_n = A^{-1}$. In general it is locally superlinear.

**Pitfall:** skip or damp the update (Powell damping) when $y^\top s \le 0$, which happens on nonconvex problems.""",
    },
    {
        "id": "opt-lbfgs-two-loop",
        "type": "code",
        "track": "optimization",
        "concept": "Newton, quasi-Newton & CG",
        "title": "L-BFGS two-loop recursion",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Implement `lbfgs_direction(g, s_list, y_list) -> d`, returning $d = -H_k g$.

- $H_k$ is the BFGS inverse-Hessian approximation obtained by applying the stored pairs $(s_i, y_i)$, oldest first, to $H_0 = \gamma I$.
- $\gamma = s^\top y / y^\top y$, computed from the **newest** pair.
- Use the two-loop recursion: $O(md)$ time, and never form a $d\times d$ matrix.
- Empty lists return $-g$. You may assume $y_i^\top s_i > 0$.

`g` is a 1-D array. `s_list` and `y_list` are equal-length lists of 1-D arrays, oldest first.

**Example**
```
lbfgs_direction(np.array([1., 2.]), [np.array([1., 0.])], [np.array([2., 1.])])  ->  [-0.2, -0.6]
# gamma = 2/5; H_1 = [[0.6, -0.2], [-0.2, 0.4]]
```""",
        "starter": "def lbfgs_direction(g, s_list, y_list):\n    import numpy as np\n    pass\n",
        "solution": '''def lbfgs_direction(g, s_list, y_list):
    import numpy as np
    q = np.array(g, dtype=float)
    m = len(s_list)
    if m == 0:
        return -q
    S = [np.asarray(s, dtype=float) for s in s_list]
    Y = [np.asarray(y, dtype=float) for y in y_list]
    rhos = [1.0 / float(Y[i] @ S[i]) for i in range(m)]
    alphas = [0.0] * m
    for i in range(m - 1, -1, -1):
        alphas[i] = rhos[i] * float(S[i] @ q)
        q = q - alphas[i] * Y[i]
    gamma = float(S[-1] @ Y[-1]) / float(Y[-1] @ Y[-1])
    r = gamma * q
    for i in range(m):
        beta = rhos[i] * float(Y[i] @ r)
        r = r + (alphas[i] - beta) * S[i]
    return -r
''',
        "setup": '''
def _bfgs_dense_dir(g, S, Y):
    gamma = S[-1] @ Y[-1] / (Y[-1] @ Y[-1])
    H = gamma * np.eye(len(g))
    for s, y in zip(S, Y):
        rho = 1.0 / (y @ s)
        V = np.eye(len(g)) - rho * np.outer(s, y)
        H = V @ H @ V.T + rho * np.outer(s, s)
    return -H @ g

def _lbfgs_pairs(d, m):
    A = np.random.randn(d, d)
    A = A @ A.T + np.eye(d)
    S = [np.random.randn(d) for _ in range(m)]
    Y = [A @ s for s in S]
    return A, S, Y

def _lbfgs_secant():
    A, S, Y = _lbfgs_pairs(5, 3)
    return bool(np.allclose(lbfgs_direction(Y[-1], S, Y), -S[-1]))

def _lbfgs_dense():
    A, S, Y = _lbfgs_pairs(5, 3)
    g = np.random.randn(5)
    return bool(np.allclose(lbfgs_direction(g, S, Y), _bfgs_dense_dir(g, S, Y)))

def _lbfgs_conjugate_newton():
    A = np.random.randn(4, 4)
    A = A @ A.T + np.eye(4)
    P = []
    for r in np.random.randn(4, 4):
        for p in P:
            r = r - (p @ A @ r) / (p @ A @ p) * p
        P.append(r)
    Y = [A @ p for p in P]
    g = np.random.randn(4)
    return bool(np.allclose(lbfgs_direction(g, P, Y), -np.linalg.solve(A, g)))
''',
        "tests": [
            {"call": "lbfgs_direction(np.array([1., 2.]), [np.array([1., 0.])], [np.array([2., 1.])])", "expect": "np.array([-0.2, -0.6])"},
            {"call": "lbfgs_direction(np.array([1., -3.]), [], [])", "expect": "np.array([-1., 3.])"},
            {"call": "_lbfgs_secant()", "expect": "True", "hidden": True},
            {"call": "_lbfgs_dense()", "expect": "True", "hidden": True},
            {"call": "_lbfgs_conjugate_newton()", "expect": "True", "hidden": True},
        ],
        "answer": r"""**Two-loop recursion.**
1. Set $q = g$. For $i$ from newest to oldest: $\alpha_i = \rho_i s_i^\top q$, then $q \mathrel{-}= \alpha_i y_i$.
2. Set $r = \gamma q$.
3. For $i$ from oldest to newest: $\beta = \rho_i y_i^\top r$, then $r \mathrel{+}= (\alpha_i - \beta)s_i$.
4. Return $-r$.

This is the product of the $m$ BFGS factors $V_i = I - \rho_i y_i s_i^\top$ applied to a vector, unrolled. It costs about $4md$ flops and $O(md)$ memory, with $m \approx 5$–$20$, versus $O(d^2)$ for full BFGS.

**Initial scaling.** $\gamma = s^\top y / y^\top y$ matches $H_0$ to the most recent curvature estimate, so the unit step $\alpha = 1$ is usually accepted by the line search.

**Properties checked by the tests:**
- The secant condition holds on the newest pair: $H_k y_{k-1} = s_{k-1}$.
- The result equals dense BFGS with the same $H_0$.
- With $d$ mutually $A$-conjugate pairs on a quadratic, it reproduces the Newton direction $-A^{-1}g$ exactly.

**Pitfalls:**
- Loop order: newest to oldest first, then oldest to newest.
- Reuse each $\alpha_i$ in the second loop.
- Drop pairs with $y^\top s \le 0$.

L-BFGS degrades with noisy minibatch gradients, because $s$ and $y$ then come from different batches. It is a full-batch or large-batch method: classical ML, small fine-tuning problems, PINNs, style transfer.""",
    },
    {
        "id": "opt-newton-logistic",
        "type": "code",
        "track": "optimization",
        "concept": "Newton, quasi-Newton & CG",
        "title": "Newton's method (IRLS) for regularized logistic regression",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""L2-regularized logistic regression with labels $y_i \in \{0, 1\}$:
$$L(w) = \sum_i\big[\log(1 + e^{x_i^\top w}) - y_i x_i^\top w\big] + \tfrac{\lambda}{2}\|w\|^2.$$

Implement `newton_logistic(X, y, lam, n_iter) -> w` (shape `(d,)`):
- Start at $w = 0$ and take exactly `n_iter` pure Newton steps $w \leftarrow w - H^{-1}\nabla L$, with no line search.
- $\nabla L = X^\top(p - y) + \lambda w$ and $H = X^\top SX + \lambda I$, where $S = \mathrm{diag}(p_i(1-p_i))$ and $p = \sigma(Xw)$.
- Use `np.linalg.solve`, not an explicit inverse. $\lambda > 0$.

**Example** with `X = [[1.], [-1.]]`, `y = [1., 0.]`, `lam = 1`, one step: the gradient at 0 is $-1$ and $H = 0.5 + 1 = 1.5$, so
```
newton_logistic(X, y, 1.0, 1)  ->  array([0.66666667])
```""",
        "starter": "def newton_logistic(X, y, lam, n_iter):\n    import numpy as np\n    pass\n",
        "solution": '''def newton_logistic(X, y, lam, n_iter):
    import numpy as np
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    d = X.shape[1]
    w = np.zeros(d)
    for _ in range(n_iter):
        p = 0.5 * (1 + np.tanh(0.5 * (X @ w)))
        g = X.T @ (p - y) + lam * w
        H = (X * (p * (1 - p))[:, None]).T @ X + lam * np.eye(d)
        w = w - np.linalg.solve(H, g)
    return w
''',
        "setup": '''
def _logit_grad(X, y, lam, w):
    p = 1 / (1 + np.exp(-X @ w))
    return X.T @ (p - y) + lam * w

def _logit_data():
    X = np.random.randn(100, 3)
    wt = np.array([1., -2., 0.5])
    y = (np.random.rand(100) < 1 / (1 + np.exp(-X @ wt))).astype(float)
    return X, y

def _newton_converged():
    X, y = _logit_data()
    w = newton_logistic(X, y, 0.1, 6)
    return float(np.linalg.norm(_logit_grad(X, y, 0.1, w)))

def _newton_quadratic():
    X, y = _logit_data()
    gn = [float(np.linalg.norm(_logit_grad(X, y, 0.1, newton_logistic(X, y, 0.1, k)))) for k in (2, 3, 4)]
    return bool(gn[1] <= gn[0] ** 2 and gn[2] <= gn[1] ** 2 and gn[2] < 1e-4)

_sepX = np.array([[1., 2.], [2., 1.], [-1., -2.], [-2., -1.]])
_sepy = np.array([1., 1., 0., 0.])
''',
        "tests": [
            {"call": "newton_logistic(np.array([[1.], [-1.]]), np.array([1., 0.]), 1.0, 1)", "expect": "np.array([2/3])"},
            {"call": "newton_logistic(_sepX, _sepy, 0.01, 10)", "expect": "np.array([1.91472055, 1.91472055])", "tol": 1e-7},
            {"call": "_newton_converged()", "check": "out < 1e-9", "hidden": True},
            {"call": "_newton_quadratic()", "expect": "True", "hidden": True},
            {"call": "newton_logistic(_sepX, _sepy, 0.5, 0)", "expect": "np.zeros(2)", "hidden": True},
        ],
        "answer": r"""**Newton is IRLS.** Each step solves a weighted least-squares problem with weights $p_i(1-p_i)$.

**Why $\lambda > 0$ matters.** $L$ is $\lambda$-strongly convex, so the minimizer exists and is unique even on separable data. Without $\lambda$, the MLE on separable data runs off to infinity, the weights $p(1-p) \to 0$ and the Hessian becomes singular.

**Quadratic convergence.** Near the optimum the number of correct digits doubles each step. On the hidden data the gradient norm goes 4.7 → 0.57 → 1.2e-2 → 5e-6 → 1e-12. Unlike GD, Newton is affine-invariant: with $\lambda = 0$, rescaling features does not change its predictions (the ridge term breaks this slightly).

**Cost.** $O(nd^2 + d^3)$ per step versus $O(nd)$ for GD, so Newton wins for $d$ up to a few thousand. Beyond that, use L-BFGS, or Newton-CG with Hessian-vector products $X^\top(S(Xv)) + \lambda v$.

**Pitfalls:**
- Compute the sigmoid stably, e.g. $\sigma(z) = \tfrac12(1 + \tanh(z/2))$.
- Never build $\mathrm{diag}(S)$ as an $n\times n$ matrix.
- Pure Newton can overshoot from far away when regularization is weak. Damped Newton (backtracking) gives global convergence, and self-concordance theory gives a $\kappa$-free iteration bound.""",
    },
    {
        "id": "opt-coordinate-descent-quadratic",
        "type": "code",
        "track": "optimization",
        "concept": "Gradient descent & rates",
        "title": "Cyclic coordinate descent on a quadratic (Gauss-Seidel)",
        "difficulty": "easy",
        "priority": 1,
        "prompt": r"""Implement `cd_quadratic(A, b, x0, n_sweeps) -> x` minimizing $f(x) = \tfrac12 x^\top Ax - b^\top x$ ($A$ symmetric positive definite) by cyclic **exact** coordinate minimization.

- In each sweep, for $i = 0, \dots, n-1$ in order, set $x_i$ to the minimizer of $f$ along coordinate $i$, holding the other coordinates at their latest values.
- Return a float copy after `n_sweeps` sweeps; `n_sweeps = 0` returns a copy of `x0`.
- Do not modify `x0` in place.

**Example** with `A = [[2, 1], [1, 2]]`, `b = [1, 1]`, `x0 = [0, 0]` (the solution is $[1/3, 1/3]$):
```
cd_quadratic(A, b, x0, 1)  ->  [0.5,   0.25  ]
cd_quadratic(A, b, x0, 2)  ->  [0.375, 0.3125]
```""",
        "starter": "def cd_quadratic(A, b, x0, n_sweeps):\n    import numpy as np\n    pass\n",
        "solution": '''def cd_quadratic(A, b, x0, n_sweeps):
    import numpy as np
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    x = np.array(x0, dtype=float)
    for _ in range(n_sweeps):
        for i in range(len(x)):
            x[i] = (b[i] - A[i] @ x + A[i, i] * x[i]) / A[i, i]
    return x
''',
        "setup": '''
_cdA = np.array([[2., 1.], [1., 2.]])
_cdb = np.array([1., 1.])

def _cd_rand():
    M = np.random.randn(6, 6)
    A = M @ M.T + np.eye(6)
    b = np.random.randn(6)
    x = cd_quadratic(A, b, np.zeros(6), 500)
    f = lambda z: 0.5 * z @ A @ z - b @ z
    fs = [f(cd_quadratic(A, b, np.ones(6), k)) for k in range(10)]
    return [bool(np.linalg.norm(A @ x - b) < 1e-10), bool(np.all(np.diff(fs) <= 1e-12))]

def _cd_no_mutation():
    x0 = np.array([5., 5.])
    out = cd_quadratic(_cdA, _cdb, x0, 3)
    return bool(np.array_equal(x0, [5., 5.]) and not np.array_equal(out, x0))
''',
        "tests": [
            {"call": "cd_quadratic(_cdA, _cdb, np.zeros(2), 1)", "expect": "np.array([0.5, 0.25])"},
            {"call": "cd_quadratic(_cdA, _cdb, np.zeros(2), 2)", "expect": "np.array([0.375, 0.3125])"},
            {"call": "cd_quadratic(np.diag([2., 4.]), np.array([2., 2.]), np.array([5., 5.]), 1)", "expect": "np.array([1., 0.5])", "hidden": True},
            {"call": "_cd_rand()", "expect": "[True, True]", "hidden": True},
            {"call": "_cd_no_mutation()", "expect": "True", "hidden": True},
            {"call": "cd_quadratic(_cdA, _cdb, np.array([1., 2.]), 0)", "expect": "np.array([1., 2.])", "hidden": True},
        ],
        "answer": r"""**Coordinate update.** Setting $\partial f/\partial x_i = (Ax)_i - b_i = 0$ gives $x_i = (b_i - \sum_{j\ne i}A_{ij}x_j)/A_{ii}$. One sweep is exactly one Gauss-Seidel iteration for $Ax = b$. It converges for every SPD $A$, and $f$ decreases monotonically. Jacobi (simultaneous updates) can diverge when $A$ is SPD but not diagonally dominant.

**Rate.** Randomized CD with steps $1/L_i$ ($L_i = A_{ii}$) satisfies $\mathbb E[f_k - f^*] \le (1 - \mu/(nL_{\max}))^k(f_0 - f^*)$ (Nesterov 2012). Since $L_{\max} \le L \le nL_{\max}$, an epoch of $n$ coordinate steps is never much worse than a GD step and can be up to $n\times$ better when curvature is concentrated in a few coordinates.

**Cost.** Each update is $O(n)$ dense, or $O(\text{nnz of the row})$ sparse; a sweep costs about one matvec.

**When CD wins:** when coordinate updates are cheap and closed-form, as in the lasso (glmnet), the SVM dual / SDCA, and ALS for matrix factorization.

**Pitfalls:**
- Copy `x0`.
- Update in place (Gauss-Seidel), not from a stale vector.
- CD can stall on nonsmooth **non-separable** terms such as $|x_1 - x_2|$; separable nonsmooth terms like the $\ell_1$ norm are fine.""",
    },
    {
        "id": "opt-exponentiated-gradient",
        "type": "code",
        "track": "optimization",
        "concept": "Online learning & mirror descent",
        "title": "Exponentiated gradient (Hedge) on the simplex, stable",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Online mirror descent with the entropy mirror map (exponentiated gradient, also called Hedge).

`exponentiated_gradient(grads, x0, eta) -> ndarray of shape (T+1, n)`

- `grads`: a `(T, n)` array of loss-gradient vectors, one revealed per round. `x0`: a point in the interior of the simplex.
- The output rows are $x_0, x_1, \dots, x_T$, where $x_{t+1,i} \propto x_{t,i}\exp(-\eta g_{t,i})$, normalized to sum to 1.
- It must be numerically stable when $\eta\sum_t g$ is large: no overflow and no NaN. Keep cumulative log-weights and subtract their max before exponentiating.

**Example**
```
exponentiated_gradient(np.array([[1., 0.]]), np.array([0.5, 0.5]), 1.0)
  -> [[0.5, 0.5], [0.26894142, 0.73105858]]
```""",
        "starter": "def exponentiated_gradient(grads, x0, eta):\n    import numpy as np\n    pass\n",
        "solution": '''def exponentiated_gradient(grads, x0, eta):
    import numpy as np
    G = np.asarray(grads, dtype=float)
    x0 = np.asarray(x0, dtype=float)
    logw = np.log(x0)
    out = [x0 / x0.sum()]
    for g in G:
        logw = logw - eta * g
        logw = logw - logw.max()
        w = np.exp(logw)
        out.append(w / w.sum())
    return np.array(out)
''',
        "setup": '''
def _eg_closed_form():
    G = np.random.randn(7, 4)
    x0 = np.array([0.1, 0.2, 0.3, 0.4])
    P = exponentiated_gradient(G, x0, 0.3)
    ref = x0 * np.exp(-0.3 * G.sum(0))
    ref = ref / ref.sum()
    return bool(P.shape == (8, 4) and np.allclose(P[-1], ref) and np.allclose(P.sum(1), 1))

def _eg_regret():
    T, n, eta = 500, 10, 0.1
    Lm = np.random.rand(T, n)
    P = exponentiated_gradient(Lm, np.ones(n) / n, eta)
    regret = np.sum(P[:-1] * Lm) - Lm.sum(0).min()
    return bool(regret <= np.log(n) / eta + eta * T / 8)
''',
        "tests": [
            {"call": "exponentiated_gradient(np.array([[1., 0.]]), np.array([0.5, 0.5]), 1.0)", "expect": "np.array([[0.5, 0.5], [0.26894142, 0.73105858]])", "tol": 1e-7},
            {"call": "_eg_closed_form()", "expect": "True"},
            {"call": "exponentiated_gradient(np.array([[1., -1.]] * 3), np.array([0.5, 0.5]), 1000.0)", "expect": "np.array([[0.5, 0.5], [0., 1.], [0., 1.], [0., 1.]])", "hidden": True},
            {"call": "_eg_regret()", "expect": "True", "hidden": True},
        ],
        "answer": r"""**Mirror descent view.** With the negative entropy $\psi(x) = \sum_i x_i\log x_i$, the mirror map is $\nabla\psi(x) = 1 + \log x$. The step in mirror space is $\log x \leftarrow \log x - \eta g$, and the KL (Bregman) projection back onto the simplex is just normalization.

**Closed form.** Unrolled, $x_T \propto x_0\odot\exp(-\eta\sum_t g_t)$: a softmax of cumulative negative losses. That is follow-the-regularized-leader with an entropy regularizer.

**Regret.** For losses in $[0,1]$, regret $\le \frac{\ln n}{\eta} + \frac{\eta T}{8}$. Choosing $\eta = \sqrt{8\ln n/T}$ gives $\sqrt{(T\ln n)/2}$, logarithmic in $n$. Euclidean projected OGD gets $\sqrt n$-type dependence on the same problem.

**Cost:** $O(n)$ per round.

**Pitfalls:**
- `exp` overflows unless you work in log space.
- Zero entries in $x_0$ stay zero forever; start in the interior.
- Very large $\eta$ turns Hedge into follow-the-leader, which has linear regret on adversarial sequences.

**Applications:**
- AdaBoost's sample weights.
- Multiplicative weights for zero-sum games and approximate LP solving.
- Online portfolio selection.
- Domain-weight updates in DoReMi-style data mixing.""",
    },
    {
        "id": "opt-adagrad-rmsprop",
        "type": "code",
        "track": "optimization",
        "concept": "Stochastic & adaptive methods",
        "title": "AdaGrad and RMSProp steps",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement both updates with PyTorch semantics: no weight decay, no momentum, non-centered. All operations are elementwise, and inputs must not be modified in place.

`adagrad_step(w, g, G, lr, eps=1e-10) -> (w_new, G_new)`
$$G_{\text{new}} = G + g^2,\qquad w_{\text{new}} = w - \eta\,\frac{g}{\sqrt{G_{\text{new}}} + \epsilon}$$

`rmsprop_step(w, g, v, lr, alpha=0.99, eps=1e-8) -> (w_new, v_new)`
$$v_{\text{new}} = \alpha v + (1-\alpha)g^2,\qquad w_{\text{new}} = w - \eta\,\frac{g}{\sqrt{v_{\text{new}}} + \epsilon}$$

**Example**
```
adagrad_step(np.array([1., 1.]), np.array([3., -0.01]), np.zeros(2), 0.1)
  -> (array([0.9, 1.1]), array([9.e+00, 1.e-04]))
rmsprop_step(np.array([1., 1.]), np.array([3., -0.01]), np.zeros(2), 0.01)
  -> (array([0.9, 1.099999]), array([9.e-02, 1.e-06]))
```""",
        "starter": "def adagrad_step(w, g, G, lr, eps=1e-10):\n    import numpy as np\n    pass\n\n\ndef rmsprop_step(w, g, v, lr, alpha=0.99, eps=1e-8):\n    import numpy as np\n    pass\n",
        "solution": '''def adagrad_step(w, g, G, lr, eps=1e-10):
    import numpy as np
    G_new = G + g * g
    return w - lr * g / (np.sqrt(G_new) + eps), G_new


def rmsprop_step(w, g, v, lr, alpha=0.99, eps=1e-8):
    import numpy as np
    v_new = alpha * v + (1 - alpha) * g * g
    return w - lr * g / (np.sqrt(v_new) + eps), v_new
''',
        "setup": '''
def _ada_two():
    w, G = np.array([1.]), np.zeros(1)
    w, G = adagrad_step(w, np.array([3.]), G, 1.0)
    w, G = adagrad_step(w, np.array([4.]), G, 1.0)
    return w, G

def _rms_two():
    w, v = np.array([0.]), np.zeros(1)
    w, v = rmsprop_step(w, np.array([2.]), v, 0.1, 0.9)
    w, v = rmsprop_step(w, np.array([2.]), v, 0.1, 0.9)
    return w, v

def _ada_decay():
    w, G = np.array([0.]), np.zeros(1)
    for _ in range(100):
        w, G = adagrad_step(w, np.array([1.]), G, 0.5, eps=0.0)
    return float(w[0])

def _no_mutation():
    w, g, G, v = np.array([1., 2.]), np.array([0.5, -1.]), np.array([1., 1.]), np.array([1., 1.])
    adagrad_step(w, g, G, 0.1)
    rmsprop_step(w, g, v, 0.1)
    return bool(np.array_equal(w, [1., 2.]) and np.array_equal(G, [1., 1.]) and np.array_equal(v, [1., 1.]))
''',
        "tests": [
            {"call": "adagrad_step(np.array([1., 1.]), np.array([3., -0.01]), np.zeros(2), 0.1)", "expect": "(np.array([0.9, 1.1]), np.array([9., 1e-4]))", "tol": 1e-8},
            {"call": "rmsprop_step(np.array([1., 1.]), np.array([3., -0.01]), np.zeros(2), 0.01)", "expect": "(np.array([0.9, 1.099999]), np.array([0.09, 1e-6]))", "tol": 1e-8},
            {"call": "_ada_two()", "expect": "(np.array([-0.8]), np.array([25.]))", "hidden": True},
            {"call": "_rms_two()", "expect": "(np.array([-0.5456435]), np.array([0.76]))", "tol": 1e-7, "hidden": True},
            {"call": "_ada_decay()", "expect": "-0.5 * sum(1 / np.sqrt(t) for t in range(1, 101))", "tol": 1e-9, "hidden": True},
            {"call": "_no_mutation()", "expect": "True", "hidden": True},
        ],
        "answer": r"""Both are **diagonal preconditioners**.

**AdaGrad** divides by the root of the *sum* of squared gradients. With a persistent unit gradient the $t$-th step is exactly $\eta/\sqrt t$ (hidden test). This suits sparse features, since rare coordinates keep large steps, and gives regret $O(\sum_i\|g_{1:T,i}\|_2)$ in online convex optimization. But the monotone accumulator makes steps vanish, which hurts long nonconvex training.

**RMSProp** replaces the sum with an EMA (time constant $1/(1-\alpha) = 100$ steps), so the step stays about $\eta\,g/\mathrm{RMS}(g)$.

**First steps are scale-free:**
- AdaGrad's first step is exactly $\eta\,\mathrm{sign}(g)$.
- RMSProp's first step has magnitude $\eta/\sqrt{1-\alpha} = 10\eta$ for $\alpha = 0.99$, because $v$ starts at 0 with no bias correction. Adam's bias correction fixes this.

**Pitfalls:**
- Placement of $\epsilon$: PyTorch adds it outside the square root, while some other implementations put it inside. It matters when $|g|$ is tiny.
- Do not update state in place on arrays the caller still uses.
- Each method stores one extra state per parameter.""",
    },
    {
        "id": "opt-sgd-decaying-step",
        "type": "code",
        "track": "optimization",
        "concept": "Stochastic & adaptive methods",
        "title": "SGD with 1/(mu t) steps vs constant steps",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Strongly convex stochastic objective: $f(x) = \mathbb E_z\big[\tfrac{\mu}{2}\|x - z\|^2\big]$, minimized at $\mathbb E[z]$.

Process the samples $z_t$ (the rows of `Z`, shape `(T, d)`) in order:
$$x_{t+1} = x_t - \eta_t\,\mu(x_t - z_t),\qquad t = 0, \dots, T-1.$$

`sgd_mean(Z, x0, mu, lr=None) -> x_T` (float array of shape `(d,)`):
- `lr=None`: decaying step $\eta_t = 1/(\mu(t+1))$.
- otherwise: constant step $\eta_t = $ `lr`.

**Example**
```
sgd_mean(np.array([[1.], [3.]]), np.array([10.]), 1.0)          ->  [2.]     # 10 -> 1 -> 2
sgd_mean(np.array([[1.], [3.]]), np.array([0.]), 1.0, lr=0.5)   ->  [1.75]   # 0 -> 0.5 -> 1.75
```""",
        "starter": "def sgd_mean(Z, x0, mu, lr=None):\n    import numpy as np\n    pass\n",
        "solution": '''def sgd_mean(Z, x0, mu, lr=None):
    import numpy as np
    Z = np.asarray(Z, dtype=float)
    x = np.array(x0, dtype=float)
    for t, z in enumerate(Z):
        eta = 1.0 / (mu * (t + 1)) if lr is None else lr
        x = x - eta * mu * (x - z)
    return x
''',
        "setup": '''
def _sgd_running_mean():
    Z = np.random.randn(1000, 2) + np.array([3., -1.])
    return bool(np.allclose(sgd_mean(Z, np.array([100., 100.]), 2.0), Z.mean(0), atol=1e-9))

def _sgd_floor():
    Z = np.random.randn(1000, 2) + np.array([3., -1.])
    ec = np.linalg.norm(sgd_mean(Z, np.zeros(2), 1.0, lr=0.5) - [3., -1.])
    ed = np.linalg.norm(sgd_mean(Z, np.zeros(2), 1.0) - [3., -1.])
    return [float(ed), float(ec)]
''',
        "tests": [
            {"call": "sgd_mean(np.array([[1.], [3.]]), np.array([10.]), 1.0)", "expect": "np.array([2.])"},
            {"call": "sgd_mean(np.array([[1.], [3.]]), np.array([0.]), 1.0, lr=0.5)", "expect": "np.array([1.75])"},
            {"call": "_sgd_running_mean()", "expect": "True", "hidden": True},
            {"call": "sgd_mean(np.array([[1.], [2.], [4.]]), np.array([5.]), 2.0, lr=0.3)", "expect": "np.array([3.296])", "hidden": True},
            {"call": "_sgd_floor()", "check": "out[0] < 0.1 < out[1]", "hidden": True},
        ],
        "answer": r"""**Decaying step.** With $\eta_t = 1/(\mu(t+1))$ the recursion is $x_{t+1} = \tfrac{t}{t+1}x_t + \tfrac{1}{t+1}z_t$: the **running mean**, which forgets $x_0$ after one step. Its error variance is $\sigma^2/T$ per coordinate, so $f(x_T) - f^* = O(\sigma^2/(\mu T))$. That is the minimax-optimal $O(1/T)$ rate for strongly convex stochastic optimization, and here it is exactly the sample mean.

**Constant step.** You get an EMA. The bias decays as $(1 - \eta\mu)^T$, but the variance plateaus at $\frac{\eta\mu}{2 - \eta\mu}\sigma^2$ per coordinate: $\sigma^2/3$ for $\eta\mu = 0.5$ in the hidden test.

**Robbins-Monro.** Converging to $x^*$ needs $\sum_t\eta_t = \infty$ (to travel any distance) and $\sum_t\eta_t^2 < \infty$ (to average out the noise).

**Pitfalls:**
- $1/(\mu t)$ with $t$ starting at 0 divides by zero.
- The $1/(\mu t)$ schedule is fragile: if the $\mu$ you plug in is too large (steps too small), the rate degrades to a slow polynomial (Nemirovski et al. 2009).
- A robust alternative: steps $\propto 1/\sqrt t$ (or constant) plus Polyak-Ruppert iterate averaging, which recovers the optimal rate.""",
    },
    {
        "id": "opt-hinge-l1-subgradient",
        "type": "code",
        "track": "optimization",
        "concept": "Nonsmooth & proximal",
        "title": "Subgradient of hinge loss + L1 penalty",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Objective (labels $y_i \in \{-1, +1\}$):
$$f(w) = \frac1n\sum_{i=1}^n\max(0,\ 1 - y_i x_i^\top w) + \lambda\|w\|_1.$$

Implement `svm_l1_subgrad(w, X, y, lam) -> g` (shape `(d,)`, vectorized), returning an element of $\partial f(w)$ under these conventions:
- hinge term $i$ contributes $-y_i x_i/n$ if its margin $y_i x_i^\top w < 1$ **strictly**, and 0 otherwise;
- the $\ell_1$ term contributes $\lambda\,\mathrm{sign}(w_j)$, with $\mathrm{sign}(0) = 0$.

**Example** with `X = [[1, 2], [-1, 0.5], [2, -1]]`, `y = [1, -1, 1]`, `lam = 0.1`:
```
svm_l1_subgrad([0, 0], X, y, 0.1)    ->  [-1.33333333, -0.16666667]
svm_l1_subgrad([0.5, 0], X, y, 0.1)  ->  [-0.56666667, -0.5]   # margins 0.5, 0.5, 1.0
```""",
        "starter": "def svm_l1_subgrad(w, X, y, lam):\n    import numpy as np\n    pass\n",
        "solution": '''def svm_l1_subgrad(w, X, y, lam):
    import numpy as np
    w = np.asarray(w, dtype=float)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n = X.shape[0]
    active = y * (X @ w) < 1
    g_hinge = -(X[active] * y[active][:, None]).sum(axis=0) / n
    return g_hinge + lam * np.sign(w)
''',
        "setup": '''
_hX = np.array([[1., 2.], [-1., 0.5], [2., -1.]])
_hy = np.array([1., -1., 1.])

def _hobj(w, X, y, lam):
    return np.maximum(0, 1 - y * (X @ w)).mean() + lam * np.abs(w).sum()

def _h_fd():
    X = np.random.randn(20, 4)
    y = np.sign(np.random.randn(20))
    w = np.random.randn(4) * 0.3
    g = svm_l1_subgrad(w, X, y, 0.05)
    h = 1e-6
    fd = np.array([(_hobj(w + h * e, X, y, 0.05) - _hobj(w - h * e, X, y, 0.05)) / (2 * h) for e in np.eye(4)])
    return float(np.abs(g - fd).max())

def _h_subgrad_ineq():
    w = np.array([0.5, 0.])
    g = svm_l1_subgrad(w, _hX, _hy, 0.1)
    f0 = _hobj(w, _hX, _hy, 0.1)
    U = np.random.randn(200, 2) * 3
    return bool(all(_hobj(u, _hX, _hy, 0.1) >= f0 + g @ (u - w) - 1e-12 for u in U))
''',
        "tests": [
            {"call": "svm_l1_subgrad(np.zeros(2), _hX, _hy, 0.1)", "expect": "np.array([-4/3, -1/6])"},
            {"call": "svm_l1_subgrad(np.array([0.5, 0.]), _hX, _hy, 0.1)", "expect": "np.array([-0.56666667, -0.5])", "tol": 1e-7},
            {"call": "svm_l1_subgrad(np.array([0.3, -0.2]), _hX, _hy, 0.1)", "expect": "np.array([-1.23333333, -0.26666667])", "tol": 1e-7, "hidden": True},
            {"call": "_h_fd()", "check": "out < 1e-6", "hidden": True},
            {"call": "_h_subgrad_ineq()", "expect": "True", "hidden": True},
        ],
        "answer": r"""**Building the subgradient.** For a sum of convex terms, add a subgradient of each term. For a max of pieces, any convex combination of the active pieces' gradients is a subgradient. At the kink (margin exactly 1), both $0$ and $-y_ix_i/n$ are valid, and so is anything in between. $\mathrm{sign}(0) = 0$ picks $0 \in [-1, 1] = \partial|w_j|$. The hidden test checks the defining inequality $f(u) \ge f(w) + g^\top(u - w)$ at such a kink.

**The subgradient method** $w \leftarrow w - \eta_t g$:
- It is **not a descent method**: $-g$ need not be a descent direction, and $f$ can go up. Track the best iterate or the average.
- With $\eta_t \propto 1/\sqrt t$, its rate is $O(GD/\sqrt T)$, optimal for nonsmooth Lipschitz convex functions.
- It never produces exact zeros. Proximal gradient handles the $\ell_1$ part exactly, gets $O(1/T)$ when the rest is smooth, and yields sparse iterates.

Pegasos is this method with $1/(\lambda t)$ steps on the L2-regularized SVM.

**Pitfalls:**
- The boundary convention ($< 1$ vs $\le 1$).
- Forgetting the $1/n$.
- `np.sign` already returns 0 at 0.""",
    },
    {
        "id": "opt-qp-dual-ascent",
        "type": "code",
        "track": "optimization",
        "concept": "Duality, KKT & LP",
        "title": "Dual function of a QP and projected dual ascent",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Primal QP: $\min_x \tfrac12 x^\top Qx + c^\top x$ s.t. $Ax \le b$, with $Q \succ 0$ ($n$ variables, $m$ constraints). Implement:

1. `qp_dual(Q, c, A, b, lam) -> (g, x)`: for $\lambda \ge 0$ (shape `(m,)`), return the dual function value $g(\lambda) = \min_x L(x, \lambda)$ as a float, and the Lagrangian minimizer $x(\lambda)$.
2. `dual_ascent(Q, c, A, b, step, n_iter) -> (lam, x)`: projected gradient ascent on the dual starting from $\lambda = 0$, using $\lambda \leftarrow \max(0,\ \lambda + \text{step}\cdot\nabla g(\lambda))$ with $\nabla g(\lambda) = Ax(\lambda) - b$, repeated `n_iter` times. Return the final $\lambda$ and $x(\lambda)$.

Use `np.linalg.solve`, not an explicit inverse.

**Example**: $\min\tfrac12x^2$ s.t. $x \ge 1$, i.e. `Q=[[1]]`, `c=[0]`, `A=[[-1]]`, `b=[-1]`. Here $g(\lambda) = \lambda - \lambda^2/2$ and $p^* = 0.5$.
```
qp_dual(Q, c, A, b, np.array([1.]))    ->  (0.5,   array([1.]))
qp_dual(Q, c, A, b, np.array([0.5]))   ->  (0.375, array([0.5]))
```""",
        "starter": "def qp_dual(Q, c, A, b, lam):\n    import numpy as np\n    pass\n\n\ndef dual_ascent(Q, c, A, b, step, n_iter):\n    import numpy as np\n    pass\n",
        "solution": '''def qp_dual(Q, c, A, b, lam):
    import numpy as np
    Q = np.asarray(Q, dtype=float)
    c = np.asarray(c, dtype=float)
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    lam = np.asarray(lam, dtype=float)
    r = c + A.T @ lam
    x = -np.linalg.solve(Q, r)
    return float(0.5 * r @ x - b @ lam), x


def dual_ascent(Q, c, A, b, step, n_iter):
    import numpy as np
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    lam = np.zeros(len(b))
    for _ in range(n_iter):
        _, x = qp_dual(Q, c, A, b, lam)
        lam = np.maximum(0.0, lam + step * (A @ x - b))
    _, x = qp_dual(Q, c, A, b, lam)
    return lam, x
''',
        "setup": '''
_q1 = (np.array([[1.]]), np.array([0.]), np.array([[-1.]]), np.array([-1.]))
_q2 = (np.eye(2), np.array([-1., -1.]), np.array([[1., 1.]]), np.array([1.]))

def _qp_rand():
    M = np.random.randn(4, 4)
    Q = M @ M.T + np.eye(4)
    c = np.random.randn(4)
    A = np.random.randn(6, 4)
    xf = np.random.randn(4)
    b = A @ xf + np.random.rand(6)
    return Q, c, A, b, xf

def _qp_weak():
    Q, c, A, b, xf = _qp_rand()
    fx = 0.5 * xf @ Q @ xf + c @ xf
    return bool(all(qp_dual(Q, c, A, b, np.random.rand(6) * 3)[0] <= fx for _ in range(50)))

def _qp_strong():
    Q, c, A, b, xf = _qp_rand()
    Lg = np.linalg.eigvalsh(A @ np.linalg.solve(Q, A.T)).max()
    lam, x = dual_ascent(Q, c, A, b, 1 / Lg, 5000)
    gap = 0.5 * x @ Q @ x + c @ x - qp_dual(Q, c, A, b, lam)[0]
    viol = A @ x - b
    return [bool(abs(gap) < 1e-8), bool(viol.max() < 1e-6), bool(np.abs(lam * viol).max() < 1e-6), bool(lam.min() >= 0)]
''',
        "tests": [
            {"call": "qp_dual(*_q1, np.array([1.]))", "expect": "(0.5, np.array([1.]))"},
            {"call": "qp_dual(*_q1, np.array([0.5]))", "expect": "(0.375, np.array([0.5]))"},
            {"call": "qp_dual(*_q2, np.array([0.5]))", "expect": "(-0.75, np.array([0.5, 0.5]))", "hidden": True},
            {"call": "dual_ascent(*_q1, 0.5, 50)", "expect": "(np.array([1.]), np.array([1.]))", "hidden": True},
            {"call": "dual_ascent(_q2[0], _q2[1], _q2[2], np.array([5.]), 0.4, 100)", "expect": "(np.array([0.]), np.array([1., 1.]))", "hidden": True},
            {"call": "_qp_weak()", "expect": "True", "hidden": True},
            {"call": "_qp_strong()", "expect": "[True, True, True, True]", "hidden": True},
        ],
        "answer": r"""**Dual function.** $L(x,\lambda) = \tfrac12x^\top Qx + c^\top x + \lambda^\top(Ax - b)$ is strictly convex in $x$. Setting $\nabla_xL = 0$ gives $x(\lambda) = -Q^{-1}(c + A^\top\lambda)$, and
$$g(\lambda) = -\tfrac12(c + A^\top\lambda)^\top Q^{-1}(c + A^\top\lambda) - b^\top\lambda,$$
which is concave.

**Weak duality.** For any feasible $\tilde x$ and any $\lambda \ge 0$: $g(\lambda) \le L(\tilde x, \lambda) \le f(\tilde x)$, because $\lambda^\top(A\tilde x - b) \le 0$.

**Dual ascent.** By Danskin, $\nabla g(\lambda) = Ax(\lambda) - b$, the constraint violation. Dual ascent raises the "price" of violated constraints and lowers slack ones to 0. $\nabla g$ is $\lambda_{\max}(AQ^{-1}A^\top)$-Lipschitz, so a step of at most 1/(that constant) converges.

**Strong duality.** Linear constraints plus feasibility give strong duality. At convergence the gap $f(x) - g(\lambda) \to 0$ and $\lambda_i(Ax - b)_i = 0$ (complementary slackness).

**Cost:** factor $Q$ once (Cholesky), then $O(n^2 + mn)$ per iteration.

**Pitfalls:**
- Keep the sign convention $Ax - b \le 0$.
- Don't forget the projection $\max(0,\cdot)$.
- $x(\lambda)$ is infeasible until convergence.

This price-coordination view underlies dual decomposition, ADMM and the SVM dual.""",
    },
    {
        "id": "opt-lp-kkt-certificate",
        "type": "code",
        "track": "optimization",
        "concept": "Duality, KKT & LP",
        "title": "Certify LP optimality from a primal-dual pair (KKT check)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Standard-form LP: $\min c^\top x$ s.t. $Ax = b$, $x \ge 0$. Its dual is $\max b^\top\nu$ s.t. $A^\top\nu \le c$. Given a candidate primal $x$ and dual $\nu$, certify optimality **without solving the LP**.

`lp_kkt_check(c, A, b, x, nu, tol=1e-8) -> dict` with these keys (all booleans must be Python `bool`):
- `"primal_feasible"`: $\max|Ax - b| \le$ tol and $\min x \ge -$tol
- `"dual_feasible"`: every reduced cost $s = c - A^\top\nu$ satisfies $s \ge -$tol
- `"comp_slack"`: $\max_i|x_is_i| \le$ tol
- `"optimal"`: all three of the above
- `"gap"`: $c^\top x - b^\top\nu$ (float)

**Example** with `c=[1, 2]`, `A=[[1, 1]]`, `b=[1]`:
```
x=[1,0], nu=[1] -> {'primal_feasible': True, 'dual_feasible': True, 'comp_slack': True,  'optimal': True,  'gap': 0.0}
x=[0,1], nu=[1] -> {'primal_feasible': True, 'dual_feasible': True, 'comp_slack': False, 'optimal': False, 'gap': 1.0}
```""",
        "starter": "def lp_kkt_check(c, A, b, x, nu, tol=1e-8):\n    import numpy as np\n    pass\n",
        "solution": '''def lp_kkt_check(c, A, b, x, nu, tol=1e-8):
    import numpy as np
    c = np.asarray(c, dtype=float)
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    x = np.asarray(x, dtype=float)
    nu = np.asarray(nu, dtype=float)
    s = c - A.T @ nu
    primal = bool(np.all(np.abs(A @ x - b) <= tol) and np.all(x >= -tol))
    dual = bool(np.all(s >= -tol))
    comp = bool(np.all(np.abs(x * s) <= tol))
    return {"primal_feasible": primal, "dual_feasible": dual, "comp_slack": comp,
            "optimal": primal and dual and comp, "gap": float(c @ x - b @ nu)}
''',
        "setup": '''
_lc = np.array([1., 2.])
_lA = np.array([[1., 1.]])
_lb = np.array([1.])
_c2 = np.array([-1., -2., 0., 0.])
_A2 = np.array([[1., 1., 1., 0.], [1., 3., 0., 1.]])
_b2 = np.array([4., 6.])
''',
        "tests": [
            {"call": "lp_kkt_check(_lc, _lA, _lb, np.array([1., 0.]), np.array([1.]))", "expect": "{'primal_feasible': True, 'dual_feasible': True, 'comp_slack': True, 'optimal': True, 'gap': 0.0}"},
            {"call": "lp_kkt_check(_lc, _lA, _lb, np.array([0., 1.]), np.array([1.]))", "expect": "{'primal_feasible': True, 'dual_feasible': True, 'comp_slack': False, 'optimal': False, 'gap': 1.0}"},
            {"call": "lp_kkt_check(_lc, _lA, _lb, np.array([1., 0.]), np.array([2.]))", "expect": "{'primal_feasible': True, 'dual_feasible': False, 'comp_slack': False, 'optimal': False, 'gap': -1.0}", "hidden": True},
            {"call": "lp_kkt_check(_lc, _lA, _lb, np.array([0.5, 0.]), np.array([1.]))", "expect": "{'primal_feasible': False, 'dual_feasible': True, 'comp_slack': True, 'optimal': False, 'gap': -0.5}", "hidden": True},
            {"call": "lp_kkt_check(_c2, _A2, _b2, np.array([3., 1., 0., 0.]), np.array([-0.5, -0.5]))", "check": "out['optimal'] is True and abs(out['gap']) < 1e-12", "hidden": True},
            {"call": "lp_kkt_check(_c2, _A2, _b2, np.array([0., 2., 2., 0.]), np.array([0., -2/3]))", "check": "out['primal_feasible'] and out['comp_slack'] and not out['dual_feasible'] and not out['optimal'] and abs(out['gap']) < 1e-12 and type(out['optimal']) is bool", "hidden": True},
        ],
        "answer": r"""**Optimality conditions.** For an LP, the KKT conditions (primal feasibility, dual feasibility, complementary slackness) are necessary and sufficient. No constraint qualification is needed.

**Key identity.** If $Ax = b$, then $c^\top x - b^\top\nu = (c - A^\top\nu)^\top x = s^\top x$. With $x, s \ge 0$, complementary slackness is equivalent to a zero gap, and weak duality ($c^\top x \ge b^\top\nu$) holds for every feasible pair.

**Why dual feasibility matters.** The last hidden test is a simplex vertex with gap 0 that is still not optimal. A simplex basis always satisfies CS (basic variables have zero reduced cost), so the gap is 0 by construction. The basis is optimal only when every reduced cost is $\ge 0$. Here $x_1$'s reduced cost is $-1/3$, which tells the simplex method to pivot $x_1$ into the basis. That vertex has objective $-4$; the optimum is $-5$ at $(3, 1)$.

**Solvers** report exactly these three residuals. Interior-point methods instead drive $x_is_i = \tau \to 0$ along the central path.

**Cost:** $O(mn)$.

**Pitfalls:**
- Compare with tolerances, not exact equality.
- $s$ has one reduced cost per variable.
- Multipliers of equality constraints ($\nu$) are free in sign.""",
    },
    {
        "id": "opt-admm-lasso",
        "type": "code",
        "track": "optimization",
        "concept": "Nonsmooth & proximal",
        "title": "ADMM for the lasso (scaled form)",
        "difficulty": "medium",
        "priority": 3,
        "source": "https://www.stat.cmu.edu/~ryantibs/convexopt/lectures/admm.pdf",
        "prompt": r"""Solve the lasso $\min_\beta \tfrac12\|y - X\beta\|_2^2 + \lambda\|\beta\|_1$ with ADMM by splitting it as
$$\min_{\beta,\alpha}\ \tfrac12\|y - X\beta\|_2^2 + \lambda\|\alpha\|_1\quad\text{s.t.}\quad \beta - \alpha = 0 .$$

Implement `admm_lasso(X, y, lam, rho, n_iter) -> (beta, alpha)` using the **scaled** form with $\alpha_0 = w_0 = 0$ and, for $k = 1..n_{\text{iter}}$:
1. $\beta_k = (X^\top X + \rho I)^{-1}\big(X^\top y + \rho(\alpha_{k-1} - w_{k-1})\big)$
2. $\alpha_k = S_{\lambda/\rho}(\beta_k + w_{k-1})$, where $S_t(v) = \mathrm{sign}(v)\max(|v| - t, 0)$
3. $w_k = w_{k-1} + \beta_k - \alpha_k$

- `X`: `(n, p)`, `y`: `(n,)`, `lam >= 0`, `rho > 0`. Return the final $\beta$ and $\alpha$ as float arrays of shape `(p,)`.
- Factor $X^\top X + \rho I$ once (Cholesky or a cached solve), not once per iteration.

**Example** with $X = I_2$, $y = [3, 0.5]$, $\lambda = 1$, $\rho = 2$:
```
admm_lasso(np.eye(2), np.array([3., .5]), 1., 2., 1)  ->  (array([1., 0.16666667]), array([0.5, 0.]))
admm_lasso(np.eye(2), np.array([3., .5]), 1., 2., 2)  ->  (array([1., 0.05555556]), array([1., 0.]))
```
(The exact lasso solution here is $S_1(y) = [2, 0]$; ADMM approaches it over more iterations.)""",
        "starter": "def admm_lasso(X, y, lam, rho, n_iter):\n    import numpy as np\n    pass\n",
        "solution": '''def admm_lasso(X, y, lam, rho, n_iter):
    import numpy as np
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    p = X.shape[1]
    Lc = np.linalg.cholesky(X.T @ X + rho * np.eye(p))
    Xty = X.T @ y
    alpha = np.zeros(p)
    w = np.zeros(p)
    beta = np.zeros(p)
    t = lam / rho
    for _ in range(n_iter):
        rhs = Xty + rho * (alpha - w)
        beta = np.linalg.solve(Lc.T, np.linalg.solve(Lc, rhs))
        v = beta + w
        alpha = np.sign(v) * np.maximum(np.abs(v) - t, 0.0)
        w = w + beta - alpha
    return beta, alpha
''',
        "setup": '''
def _admm_kkt():
    X = np.random.randn(40, 8)
    bt = np.array([2., -1.5, 0, 0, 1., 0, 0, 0])
    y = X @ bt + 0.1 * np.random.randn(40)
    lam = 4.0
    out = []
    for rho in (1.0, 20.0):
        b, a = admm_lasso(X, y, lam, rho, 3000)
        c = X.T @ (y - X @ a)
        nz = np.abs(a) > 1e-10
        out.append(bool(np.linalg.norm(b - a) < 1e-6 and np.all(np.abs(c[nz] - lam * np.sign(a[nz])) < 1e-5)
                        and np.all(np.abs(c[~nz]) <= lam + 1e-5) and 2 <= nz.sum() <= 6))
    return out

def _admm_zero():
    X = np.random.randn(20, 5)
    y = np.random.randn(20)
    lam = 1.01 * np.abs(X.T @ y).max()
    b, a = admm_lasso(X, y, lam, 3.0, 400)
    return bool(np.all(a == 0.0) and np.linalg.norm(b) < 1e-6)
''',
        "tests": [
            {"call": "admm_lasso(np.eye(2), np.array([3., .5]), 1., 2., 1)", "expect": "(np.array([1., 1/6]), np.array([0.5, 0.]))", "tol": 1e-9},
            {"call": "admm_lasso(np.eye(2), np.array([3., .5]), 1., 2., 2)", "expect": "(np.array([1., 1/18]), np.array([1., 0.]))", "tol": 1e-9},
            {"call": "admm_lasso(np.array([[1., 2.], [0., 1.], [1., -1.]]), np.array([1., 2., .5]), 0.4, 1.5, 3)", "expect": "(np.array([0.273854533772, 0.460183771539]), np.array([0.273854533772, 0.460183771539]))", "tol": 1e-9, "hidden": True},
            {"call": "admm_lasso(np.eye(3), np.array([3., -.5, -2.]), 1., 1., 300)[1]", "expect": "np.array([2., 0., -1.])", "tol": 1e-8, "hidden": True},
            {"call": "_admm_kkt()", "expect": "[True, True]", "hidden": True},
            {"call": "_admm_zero()", "expect": "True", "hidden": True},
        ],
        "answer": r"""**Why split.** The lasso mixes a smooth quadratic with a nonsmooth separable term. ADMM gives each its own copy of the variable and alternates: a ridge-like linear solve for $\beta$ (the quadratic sees $\tfrac\rho2\|\beta - \alpha + w\|^2$), a prox step (soft-thresholding at $\lambda/\rho$) for $\alpha$, and a dual update $w \mathrel{+}= \beta - \alpha$ that accumulates the constraint violation. In the scaled form $w = u/\rho$ is the scaled multiplier.

**Cost.** One Cholesky of $X^\top X + \rho I$ ($O(np^2 + p^3)$, or $O(n^2p)$ via the Woodbury identity when $p \gg n$), then two triangular solves plus $O(p)$ per iteration.

**Convergence.** For closed convex $f, g$ and any $\rho > 0$, ADMM converges (residuals $\beta - \alpha \to 0$, objective to $F^*$) at an $O(1/k)$ ergodic rate. It reaches modest accuracy in tens of iterations but high accuracy slowly. $\rho$ trades primal against dual residual; adaptive rules raise $\rho$ when $\|\beta - \alpha\|$ dominates and lower it when $\rho\|\alpha_k - \alpha_{k-1}\|$ dominates (rescale $w$ when $\rho$ changes).

**Certificates.** At convergence $\alpha$ satisfies the lasso KKT conditions; $\alpha$ is exactly sparse while $\beta$ is only approximately so, which is why you report $\alpha$.

**Why ADMM rather than ISTA.** ADMM shines when the split decouples hard structure: generalized lasso / total variation ($\|D\beta\|_1$, whose prox is not closed-form), consensus over data shards (each worker solves its own subproblem, then averaging), and constraints handled through cheap projections.

**Pitfalls:**
- The threshold is $\lambda/\rho$, not $\lambda$ (only equal when $\rho = 1$).
- Use $\alpha_{k-1} - w_{k-1}$ in the $\beta$ step and $\beta_k + w_{k-1}$ in the $\alpha$ step.
- Refactorizing every iteration wastes $O(p^3)$ per step.""",
        "links": [
            {"label": "CMU 10-725 ADMM lecture", "url": "https://www.stat.cmu.edu/~ryantibs/convexopt/lectures/admm.pdf"},
            {"label": "Boyd et al. 2011, ADMM monograph", "url": "https://stanford.edu/~boyd/papers/admm_distr_stats.html"},
        ],
    },
    {
        "id": "opt-water-filling",
        "type": "code",
        "track": "optimization",
        "concept": "Duality, KKT & LP",
        "title": "Water-filling from the KKT conditions",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://web.stanford.edu/~boyd/cvxbook/",
        "prompt": r"""Allocate a total budget $P > 0$ across $n$ channels with noise levels $\alpha_i > 0$:
$$\max_x\ \sum_{i=1}^n \log(\alpha_i + x_i)\quad\text{s.t.}\quad x \ge 0,\ \ \textstyle\sum_i x_i = P .$$

Implement `water_fill(alpha, P) -> (x, level)` returning the optimal allocation (float array, shape `(n,)`) and the water level $w$ such that $x_i = \max(0,\ w - \alpha_i)$.

- Derive the form of the solution from the KKT conditions, then compute $w$ **exactly** (sort-based, $O(n\log n)$); do not call a generic solver.
- `alpha` is a 1-D array (any order).

**Example**
```
water_fill(np.array([0.5, 1., 2.]), 1.)  ->  (array([0.75, 0.25, 0.  ]), 1.25)
water_fill(np.array([0.5, 1., 2.]), 3.)  ->  (array([1.6667, 1.1667, 0.1667]), 2.1667)
```""",
        "starter": "def water_fill(alpha, P):\n    import numpy as np\n    pass\n",
        "solution": '''def water_fill(alpha, P):
    import numpy as np
    a = np.asarray(alpha, dtype=float)
    s = np.sort(a)
    n = len(s)
    csum = np.cumsum(s)
    level = None
    for k in range(1, n + 1):
        w = (P + csum[k - 1]) / k
        if w > s[k - 1] and (k == n or w <= s[k]):
            level = w
            break
    x = np.maximum(level - a, 0.0)
    return x, float(level)
''',
        "setup": '''
def _wf_bisect(a, P):
    lo, hi = a.min(), a.max() + P
    for _ in range(200):
        m = (lo + hi) / 2
        if np.maximum(m - a, 0).sum() > P:
            hi = m
        else:
            lo = m
    return lo

def _wf_rand():
    ok = True
    for _ in range(20):
        a = np.random.rand(7) * 3 + 0.1
        P = np.random.rand() * 4 + 0.05
        x, w = water_fill(a, P)
        nu = 1.0 / w
        lam = nu - 1.0 / (a + x)
        ok = ok and abs(x.sum() - P) < 1e-9 and np.all(x >= 0) and abs(w - _wf_bisect(a, P)) < 1e-9
        ok = ok and np.all(lam >= -1e-12) and np.all(np.abs(lam * x) < 1e-12)
    return bool(ok)

def _wf_better():
    a = np.random.rand(6) + 0.2
    P = 2.0
    x, _ = water_fill(a, P)
    obj = lambda z: np.sum(np.log(a + z))
    Z = np.random.dirichlet(np.ones(6), size=3000) * P
    return bool(np.all([obj(z) <= obj(x) + 1e-12 for z in Z]))
''',
        "tests": [
            {"call": "water_fill(np.array([0.5, 1., 2.]), 1.)", "expect": "(np.array([0.75, 0.25, 0.]), 1.25)", "tol": 1e-12},
            {"call": "water_fill(np.array([0.5, 1., 2.]), 3.)", "expect": "(np.array([5/3, 7/6, 1/6]), 13/6)", "tol": 1e-12},
            {"call": "water_fill(np.array([2., 0.3, 1.1, 0.8]), 0.9)", "expect": "(np.array([0., 0.7, 0., 0.2]), 1.0)", "tol": 1e-12, "hidden": True},
            {"call": "water_fill(np.array([1., 1.]), 2.)", "expect": "(np.array([1., 1.]), 2.0)", "tol": 1e-12, "hidden": True},
            {"call": "water_fill(np.array([3.]), 2.)", "expect": "(np.array([2.]), 5.0)", "tol": 1e-12, "hidden": True},
            {"call": "_wf_rand()", "expect": "True", "hidden": True},
            {"call": "_wf_better()", "expect": "True", "hidden": True},
        ],
        "answer": r"""**KKT.** Minimize $-\sum\log(\alpha_i + x_i)$ with multipliers $\lambda \ge 0$ for $x \ge 0$ and $\nu$ for the budget:
- stationarity: $-\frac{1}{\alpha_i + x_i} - \lambda_i + \nu = 0$;
- complementary slackness: $\lambda_ix_i = 0$.

If $x_i > 0$ then $\lambda_i = 0$ and $x_i = 1/\nu - \alpha_i$. If $x_i = 0$ then $\lambda_i = \nu - 1/\alpha_i \ge 0$, i.e. $\alpha_i \ge 1/\nu$. So $x_i = \max(0, w - \alpha_i)$ with water level $w = 1/\nu$: pour $P$ units of water over a floor of heights $\alpha_i$.

**Finding $w$.** $\sum_i\max(0, w - \alpha_i)$ is increasing and piecewise linear in $w$. Sort $\alpha$ ascending; if the $k$ lowest channels are active, $w = (P + \sum_{i\le k}\alpha_i)/k$, valid when $\alpha_{(k)} < w \le \alpha_{(k+1)}$. Scanning $k$ upward, the lower bound holds automatically, so the first $k$ that passes the upper check is the answer. Cost $O(n\log n)$; bisection on $w$ also works.

**Reading the duals.** $\nu = 1/w$ is the marginal value of budget: $dp^*/dP = \nu$. Channels with noise above the level get nothing.

**Same pattern elsewhere:** simplex projection ($x_i = \max(0, v_i - \theta)$), sparsemax, optimal bit allocation, and reverse water-filling in rate-distortion. It is the canonical example of solving a problem by guessing the active set from KKT and fixing one scalar dual variable.

**Pitfalls:** taking cumulative sums of the unsorted `alpha`; forgetting to clip negative allocations; off-by-one in $k$ (ties $w = \alpha_{(k+1)}$ give $x = 0$ either way).""",
        "links": [{"label": "Boyd & Vandenberghe, Convex Optimization (Sec. 5.5.3)", "url": "https://web.stanford.edu/~boyd/cvxbook/"}],
    },
    {
        "id": "opt-gda-extragradient",
        "type": "code",
        "track": "optimization",
        "concept": "Minimax & bilevel",
        "title": "GDA vs extragradient vs optimism on a bilinear game",
        "difficulty": "medium",
        "priority": 3,
        "source": "https://arxiv.org/abs/1901.08511",
        "prompt": r"""Saddle-point problem $\min_x\max_y f(x, y) = x^\top Ay$, with $\nabla_xf = Ay$ and $\nabla_yf = A^\top x$; the unique saddle point is $(0, 0)$ when $A$ is square and invertible.

Implement `minimax_iterates(A, x0, y0, lr, n, method) -> ndarray of shape (n+1, m+k)`, whose row $t$ is the concatenation $[x_t, y_t]$ ($x \in \mathbb R^m$, $y \in \mathbb R^k$), for step $\eta$ = `lr`:
- `"gda"` (simultaneous): $x^+ = x - \eta Ay$, $y^+ = y + \eta A^\top x$.
- `"alt"` (alternating): $x^+ = x - \eta Ay$, then $y^+ = y + \eta A^\top x^+$.
- `"eg"` (extragradient): $\hat x = x - \eta Ay$, $\hat y = y + \eta A^\top x$; then $x^+ = x - \eta A\hat y$, $y^+ = y + \eta A^\top\hat x$.
- `"ogda"` (optimistic): $x^+ = x - 2\eta Ay_t + \eta Ay_{t-1}$, $y^+ = y + 2\eta A^\top x_t - \eta A^\top x_{t-1}$, with $(x_{-1}, y_{-1}) = (x_0, y_0)$.
- any other `method` raises `ValueError`.

**Example** with `A=[[1.]]`, `x0=[1.]`, `y0=[0.]`, `lr=0.5`, `n=2`:
```
gda  -> [[1, 0], [1, 0.5],  [0.75, 1.0]]      # |z|^2: 1 -> 1.25 -> 1.5625
eg   -> [[1, 0], [0.75, 0.5], [0.3125, 0.75]] # |z|^2: 1 -> 0.8125 -> 0.6602
```""",
        "starter": "def minimax_iterates(A, x0, y0, lr, n, method):\n    import numpy as np\n    pass\n",
        "solution": '''def minimax_iterates(A, x0, y0, lr, n, method):
    import numpy as np
    if method not in ("gda", "alt", "eg", "ogda"):
        raise ValueError(method)
    A = np.asarray(A, dtype=float)
    x = np.array(x0, dtype=float)
    y = np.array(y0, dtype=float)
    xp, yp = x.copy(), y.copy()
    out = [np.concatenate([x, y])]
    for _ in range(n):
        if method == "gda":
            xn, yn = x - lr * (A @ y), y + lr * (A.T @ x)
        elif method == "alt":
            xn = x - lr * (A @ y)
            yn = y + lr * (A.T @ xn)
        elif method == "eg":
            xh, yh = x - lr * (A @ y), y + lr * (A.T @ x)
            xn, yn = x - lr * (A @ yh), y + lr * (A.T @ xh)
        else:
            xn = x - 2 * lr * (A @ y) + lr * (A @ yp)
            yn = y + 2 * lr * (A.T @ x) - lr * (A.T @ xp)
        xp, yp = x, y
        x, y = xn, yn
        out.append(np.concatenate([x, y]))
    return np.array(out)
''',
        "setup": _RAISES + '''
def _mm_norms(method, lr=0.2, n=1500):
    A = np.array([[1., 0.5], [0., 1.]])
    Z = minimax_iterates(A, np.array([1., 0.]), np.array([0., 1.]), lr, n, method)
    return np.linalg.norm(Z, axis=1)

def _mm_gda_growth():
    Z = minimax_iterates(np.array([[2.]]), np.array([1.]), np.array([1.]), 0.3, 10, "gda")
    r = np.linalg.norm(Z, axis=1)
    return bool(np.allclose(r[1:] / r[:-1], np.sqrt(1 + 0.36)))

def _mm_compare():
    g, a, e, o = (_mm_norms(m) for m in ("gda", "alt", "eg", "ogda"))
    return [bool(g[-1] > 50), bool(0.2 < a[-1] < 5 and a.max() < 10), bool(e[-1] < 1e-3), bool(o[-1] < 1e-3)]
''',
        "tests": [
            {"call": "minimax_iterates([[1.]], [1.], [0.], 0.5, 2, 'gda')", "expect": "np.array([[1., 0.], [1., 0.5], [0.75, 1.]])"},
            {"call": "minimax_iterates([[1.]], [1.], [0.], 0.5, 2, 'eg')", "expect": "np.array([[1., 0.], [0.75, 0.5], [0.3125, 0.75]])"},
            {"call": "minimax_iterates([[1.]], [1.], [0.], 0.5, 2, 'alt')", "expect": "np.array([[1., 0.], [1., 0.5], [0.75, 0.875]])", "hidden": True},
            {"call": "minimax_iterates([[1.]], [1.], [0.], 0.5, 2, 'ogda')", "expect": "np.array([[1., 0.], [1., 0.5], [0.5, 1.]])", "hidden": True},
            {"call": "minimax_iterates(np.array([[1., 2.], [0., 1.]]), np.array([1., 0.]), np.array([0., 1.]), 0.2, 3, 'eg')[-1]", "expect": "np.array([-0.527616, -0.71712, -0.02144, 0.662784])", "tol": 1e-9, "hidden": True},
            {"call": "minimax_iterates(np.array([[1., 2.], [0., 1.]]), np.array([1., 0.]), np.array([0., 1.]), 0.2, 3, 'ogda')[-1]", "expect": "np.array([-0.816, -0.84, 0.04, 0.816])", "tol": 1e-9, "hidden": True},
            {"call": "_mm_gda_growth()", "expect": "True", "hidden": True},
            {"call": "_mm_compare()", "expect": "[True, True, True, True]", "hidden": True},
            {"call": "_raises(lambda: minimax_iterates([[1.]], [1.], [0.], 0.1, 2, 'adam'), ValueError)", "expect": "True", "hidden": True},
        ],
        "answer": r"""**The vector field rotates.** Stack $z = (x, y)$; the update direction is $F(z) = (Ay, -A^\top x)$, i.e. $z^+ = z - \eta Jz$ with $J = \begin{psmallmatrix}0 & A\\ -A^\top & 0\end{psmallmatrix}$, which is skew-symmetric. Its eigenvalues are $\pm i\sigma_j(A)$: pure rotation, no contraction.

**GDA diverges.** $I - \eta J$ has eigenvalues $1 \mp i\eta\sigma_j$ of modulus $\sqrt{1 + \eta^2\sigma_j^2} > 1$, so $\|z\|$ grows geometrically for every step size (hidden test: ratio exactly $\sqrt{1 + 0.36}$). Alternating updates are a symplectic-like map: they cycle on a bounded orbit but do not converge.

**Extragradient converges.** $z^+ = z - \eta J(z - \eta Jz) = (I - \eta J + \eta^2J^2)z$. Since $J^2 = -\mathrm{diag}(AA^\top, A^\top A)$, the eigenvalues are $1 - \eta^2\sigma^2 \mp i\eta\sigma$ with modulus$^2$ $= 1 - \eta^2\sigma^2 + \eta^4\sigma^4 < 1$ for $\eta\sigma < 1$: linear convergence. The look-ahead approximates the implicit proximal-point step $z^+ = (I + \eta J)^{-1}z$, which is always contractive.

**Optimism** (OGDA) reuses the previous gradient as the look-ahead, $z^+ = z - 2\eta Jz_t + \eta Jz_{t-1}$: one gradient per step instead of two, same qualitative fix (Daskalakis et al. 2018; Mokhtari et al. 2020 analyze both as approximate proximal point).

**Why ML cares.** GAN training, adversarial training, robust optimization and Lagrangian methods are min-max problems; rotational dynamics, not just curvature, cause cycling. Practical remedies: optimistic Adam, extragradient, two-timescale step sizes, consensus or gradient-penalty regularization, and iterate averaging (alternating GDA's orbit stays bounded, so its time-average converges to the saddle on bilinear games; simultaneous GDA diverges, so its average does not).

**Pitfalls:** EG must evaluate the second gradient at the look-ahead point but step from the **original** $z$; OGDA needs $z_{-1} = z_0$.""",
        "links": [
            {"label": "Mokhtari et al. 2019 (EG and OGDA as proximal point)", "url": "https://arxiv.org/abs/1901.08511"},
            {"label": "Daskalakis et al. 2017 (Training GANs with Optimism)", "url": "https://arxiv.org/abs/1711.00141"},
        ],
    },
    {
        "id": "opt-sinkhorn",
        "type": "code",
        "track": "optimization",
        "concept": "Duality, KKT & LP",
        "title": "Entropic optimal transport by Sinkhorn iterations (log domain)",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://arxiv.org/abs/1306.0895",
        "prompt": r"""Entropy-regularized optimal transport between histograms $a \in \Delta_n$ and $b \in \Delta_m$ with cost $C \in \mathbb R^{n\times m}$:
$$\min_{P \ge 0}\ \langle C, P\rangle - \varepsilon H(P)\quad\text{s.t.}\quad P\mathbf 1 = a,\ P^\top\mathbf 1 = b,\qquad H(P) = -\textstyle\sum_{ij}P_{ij}(\log P_{ij} - 1).$$
The solution has the form $P = \mathrm{diag}(u)\,K\,\mathrm{diag}(v)$ with $K = e^{-C/\varepsilon}$.

Implement `sinkhorn(C, a, b, eps, n_iter) -> P` starting from $u = v = \mathbf 1$ and repeating `n_iter` times, **in this order**:
$$u \leftarrow a \oslash (Kv),\qquad v \leftarrow b \oslash (K^\top u).$$
- It must stay finite and accurate for small `eps` (e.g. `1e-3` with costs of order 1), where $e^{-C/\varepsilon}$ underflows. Work with $f = \varepsilon\log u$, $g = \varepsilon\log v$ and log-sum-exp.
- `a`, `b` are strictly positive and sum to 1. Return `P` with shape `(n, m)`.

**Example**
```
sinkhorn(np.array([[0., 1.], [1., 0.]]), np.array([.5, .5]), np.array([.5, .5]), 1.0, 1)
  -> [[0.36552929, 0.13447071],
      [0.13447071, 0.36552929]]
```""",
        "starter": "def sinkhorn(C, a, b, eps, n_iter):\n    import numpy as np\n    pass\n",
        "solution": '''def sinkhorn(C, a, b, eps, n_iter):
    import numpy as np
    C = np.asarray(C, dtype=float)
    la = np.log(np.asarray(a, dtype=float))
    lb = np.log(np.asarray(b, dtype=float))
    f = np.zeros(C.shape[0])
    g = np.zeros(C.shape[1])

    def lse(M, axis):
        mx = M.max(axis=axis, keepdims=True)
        return (mx + np.log(np.exp(M - mx).sum(axis=axis, keepdims=True))).squeeze(axis)

    for _ in range(n_iter):
        f = eps * la - eps * lse((g[None, :] - C) / eps, axis=1)
        g = eps * lb - eps * lse((f[:, None] - C) / eps, axis=0)
    return np.exp((f[:, None] + g[None, :] - C) / eps)
''',
        "setup": '''
import itertools as _it
_C3 = np.array([[0., 1., 2.], [1., 0., 1.], [2., 1., 0.]])
_a3 = np.array([.2, .5, .3])
_b3 = np.array([.4, .4, .2])

def _sk_marginals():
    P = sinkhorn(_C3, _a3, _b3, 0.5, 300)
    P1 = sinkhorn(_C3, _a3, _b3, 0.5, 1)
    return [bool(np.allclose(P.sum(1), _a3, atol=1e-10)), bool(np.allclose(P.sum(0), _b3, atol=1e-12)),
            bool(np.allclose(P1.sum(0), _b3, atol=1e-12)), bool(not np.allclose(P1.sum(1), _a3, atol=1e-3))]

def _sk_small_eps():
    rng = np.random.default_rng(3)
    X = rng.random((4, 2)); Y = rng.random((4, 2))
    C = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
    u = np.full(4, 0.25)
    P = sinkhorn(C, u, u, 1e-3, 3000)
    best = min(sum(C[i, s[i]] for i in range(4)) / 4 for s in _it.permutations(range(4)))
    return bool(np.all(np.isfinite(P)) and abs((P * C).sum() - best) < 1e-3 and np.allclose(P.sum(0), u, atol=1e-9))

def _sk_shift():
    rng = np.random.default_rng(7)
    C = rng.random((3, 4))
    a = np.array([.3, .3, .4]); b = np.array([.1, .2, .3, .4])
    P1 = sinkhorn(C, a, b, 1e-3, 400)
    P2 = sinkhorn(C + 5.0, a, b, 1e-3, 400)
    return bool(np.all(np.isfinite(P2)) and np.allclose(P1, P2, atol=1e-8))
''',
        "tests": [
            {"call": "sinkhorn(np.array([[0., 1.], [1., 0.]]), np.array([.5, .5]), np.array([.5, .5]), 1.0, 1)", "expect": "np.array([[0.365529289315, 0.134470710685], [0.134470710685, 0.365529289315]])", "tol": 1e-9},
            {"call": "sinkhorn(_C3, _a3, _b3, 0.5, 1)", "expect": "np.array([[0.29970333615608646, 0.020756100543492147, 0.002006648676437881], [0.09206277672573787, 0.3481097486412697, 0.033654393073613495], [0.008233887118175683, 0.031134150815238223, 0.16433895824994862]])", "tol": 1e-9},
            {"call": "sinkhorn(_C3, _a3, _b3, 0.5, 200)", "expect": "np.array([[0.19298176436332673, 0.006714864819412214, 0.0003033708172610714], [0.16747108008367748, 0.3181549981188244, 0.014373921797498109], [0.039547155552995795, 0.07513013706176336, 0.18532270738524081]])", "tol": 1e-9, "hidden": True},
            {"call": "_sk_marginals()", "expect": "[True, True, True, True]", "hidden": True},
            {"call": "_sk_small_eps()", "expect": "True", "hidden": True},
            {"call": "_sk_shift()", "expect": "True", "hidden": True},
        ],
        "answer": r"""**Why the scaling form.** The Lagrangian of the entropic problem with duals $f, g$ is minimized at $P_{ij} = e^{(f_i + g_j - C_{ij})/\varepsilon}$, i.e. $P = \mathrm{diag}(u)K\mathrm{diag}(v)$. Sinkhorn alternately rescales rows to match $a$ and columns to match $b$: this is exact block-coordinate ascent on the (smooth, concave) dual, equivalently alternating KL (Bregman) projections onto the two marginal constraints. After each $v$-update the column sums are exact; the row error shrinks linearly.

**Log domain.** $u = e^{f/\varepsilon}$ and $Kv$ underflow when $\varepsilon \ll C$. The updates become soft-min steps
$$f_i = \varepsilon\log a_i - \varepsilon\,\mathrm{LSE}_j\big((g_j - C_{ij})/\varepsilon\big),$$
and symmetrically for $g$; log-sum-exp with max subtraction keeps everything finite (hidden test at $\varepsilon = 10^{-3}$).

**Trade-offs.**
- Each iteration is two matrix-vector products: $O(nm)$, GPU-friendly and differentiable, versus $O(n^3\log n)$ for exact network-simplex OT.
- $\varepsilon \to 0$ recovers the LP solution (a permutation for uniform weights, hidden test), but convergence slows like $1/\varepsilon$; $\varepsilon$-scaling (anneal) helps.
- Large $\varepsilon$ blurs the plan toward $ab^\top$ (independent coupling).

**Where it appears in ML:** Wasserstein losses, SwAV/DINOv2-style balanced cluster assignment (Sinkhorn-Knopp), balanced token-to-expert routing, OT-based domain adaptation, and differentiable sorting/matching.

**Pitfalls:** updating $v$ with $K u$ instead of $K^\top u$; normalizing $P$ at the end (hides an unconverged row marginal); running in the plain domain for small $\varepsilon$.""",
        "links": [
            {"label": "Cuturi 2013 (Sinkhorn distances)", "url": "https://arxiv.org/abs/1306.0895"},
            {"label": "Peyre & Cuturi, Computational Optimal Transport", "url": "https://arxiv.org/abs/1803.00567"},
        ],
    },
    {
        "id": "opt-svt-matrix-completion",
        "type": "code",
        "track": "optimization",
        "concept": "Nonsmooth & proximal",
        "title": "Singular value thresholding and soft-impute",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://www.stat.cmu.edu/~ryantibs/convexopt/homework/homework6.pdf",
        "prompt": r"""The proximal operator of the nuclear norm $\tau\|B\|_* = \tau\sum_i\sigma_i(B)$ is singular value thresholding. Implement:

1. `svt(Y, tau) -> B`: $\mathrm{prox}_{\tau\|\cdot\|_*}(Y) = U\,\mathrm{diag}\big(\max(\sigma_i - \tau, 0)\big)V^\top$ for $Y = U\Sigma V^\top$ (thin SVD).
2. `soft_impute(Y, mask, lam, n_iter) -> B`: proximal gradient with step 1 on
$$\min_B\ \tfrac12\|P_\Omega(B - Y)\|_F^2 + \lambda\|B\|_*,$$
where `mask` is a boolean array (True = observed, the set $\Omega$). Start from $B = 0$ and repeat `n_iter` times:
$$B \leftarrow \mathrm{svt}\big(P_\Omega(Y) + P_{\Omega^\perp}(B),\ \lambda\big),$$
i.e. fill the unobserved entries with the current estimate, keep observed entries from $Y$, then shrink singular values. Values of `Y` outside the mask must not affect the result.

**Example**
```
svt(np.array([[3., 0.], [0., 1.]]), 2.)    ->  [[1., 0.], [0., 0.]]
svt(np.array([[2., 1.], [1., 2.], [0., 1.]]), 1.)
  ->  [[1.03747948, 0.95389486], [0.89172984, 1.16180952], [0.24866007, 0.45657473]]
```""",
        "starter": "def svt(Y, tau):\n    import numpy as np\n    pass\n\n\ndef soft_impute(Y, mask, lam, n_iter):\n    import numpy as np\n    pass\n",
        "solution": '''def svt(Y, tau):
    import numpy as np
    U, s, Vt = np.linalg.svd(np.asarray(Y, dtype=float), full_matrices=False)
    return (U * np.maximum(s - tau, 0.0)) @ Vt


def soft_impute(Y, mask, lam, n_iter):
    import numpy as np
    Y = np.asarray(Y, dtype=float)
    M = np.asarray(mask, dtype=bool)
    B = np.zeros_like(Y)
    Yo = np.where(M, Y, 0.0)
    for _ in range(n_iter):
        B = svt(Yo + np.where(M, 0.0, B), lam)
    return B
''',
        "setup": '''
def _svt_prox_check():
    Y = np.random.randn(5, 4)
    tau = 0.8
    B = svt(Y, tau)
    obj = lambda Z: 0.5 * np.sum((Z - Y) ** 2) + tau * np.linalg.svd(Z, compute_uv=False).sum()
    f0 = obj(B)
    return bool(all(obj(B + 0.05 * np.random.randn(5, 4)) >= f0 - 1e-12 for _ in range(300)))

def _si_recover():
    rng = np.random.default_rng(0)
    L = rng.standard_normal((30, 2)) @ rng.standard_normal((2, 20))
    M = rng.random((30, 20)) < 0.6
    Yn = np.where(M, L, 1e6)
    B = soft_impute(Yn, M, 0.05, 1500)
    rel = np.linalg.norm((B - L)[~M]) / np.linalg.norm(L[~M])
    s = np.linalg.svd(B, compute_uv=False)
    return [bool(rel < 0.05), bool(s[2] < 1e-6 * s[0])]

def _si_fixed_point():
    Y = np.random.randn(6, 5)
    M = np.random.rand(6, 5) < 0.7
    B = soft_impute(Y, M, 0.5, 800)
    B2 = svt(np.where(M, Y, B), 0.5)
    return bool(np.allclose(B, B2, atol=1e-8))
''',
        "tests": [
            {"call": "svt(np.array([[3., 0.], [0., 1.]]), 2.)", "expect": "np.array([[1., 0.], [0., 0.]])", "tol": 1e-12},
            {"call": "svt(np.array([[2., 1.], [1., 2.], [0., 1.]]), 1.)", "expect": "np.array([[1.0374794836959356, 0.9538948564129205], [0.8917298400464988, 1.1618095164287794], [0.24866006546568725, 0.4565747254815461]])", "tol": 1e-9},
            {"call": "svt(np.array([[0.5, 0.], [0., -0.2]]), 1.)", "expect": "np.zeros((2, 2))", "tol": 1e-12, "hidden": True},
            {"call": "soft_impute(np.array([[2., 1.], [1., 2.], [0., 1.]]), np.ones((3, 2), dtype=bool), 1., 1)", "expect": "np.array([[1.0374794836959356, 0.9538948564129205], [0.8917298400464988, 1.1618095164287794], [0.24866006546568725, 0.4565747254815461]])", "tol": 1e-9, "hidden": True},
            {"call": "_svt_prox_check()", "expect": "True", "hidden": True},
            {"call": "_si_recover()", "expect": "[True, True]", "hidden": True},
            {"call": "_si_fixed_point()", "expect": "True", "hidden": True},
        ],
        "answer": r"""**Why SVT is the prox.** The nuclear norm is unitarily invariant, so the prox acts on singular values only (von Neumann's trace inequality): $\mathrm{prox}_{\tau\|\cdot\|_*}(Y) = U\,S_\tau(\Sigma)\,V^\top$, the matrix analogue of soft-thresholding. Singular values below $\tau$ become exactly zero, so the output is low rank, just as the $\ell_1$ prox gives exact zeros. (Projection onto the nuclear-norm ball is the analogue of $\ell_1$-ball projection: project $\sigma$ onto the simplex-type set.)

**Soft-impute is proximal gradient.** The smooth part $\tfrac12\|P_\Omega(B - Y)\|^2$ has gradient $P_\Omega(B - Y)$ and is 1-smooth, so a unit step gives $B - P_\Omega(B - Y) = P_\Omega(Y) + P_{\Omega^\perp}(B)$, followed by the prox. The usual $O(1/k)$ rate applies; FISTA-style momentum accelerates it. The fixed point satisfies $B = \mathrm{svt}(P_\Omega Y + P_{\Omega^\perp}B, \lambda)$ (hidden test).

**Why the nuclear norm.** It is the convex envelope of rank on the spectral-norm unit ball, so it is the tightest convex surrogate. With incoherent low-rank matrices and enough uniformly random observations ($\sim nr\,\mathrm{polylog}\,n$), the convex program recovers the matrix exactly (Candès-Recht).

**Cost.** One SVD per iteration, $O(mn\min(m, n))$; at scale use truncated/randomized SVD (the iterate is low rank plus sparse), or switch to factored $B = UV^\top$ with ALS (nonconvex, cheaper; the recsys track has ALS). Frank-Wolfe on the nuclear-norm ball needs only the top singular pair per step.

**Pitfalls:** thresholding entries instead of singular values (that is the $\ell_1$ prox); forgetting to clip at 0; letting unobserved entries of $Y$ leak in.""",
        "links": [{"label": "CMU 10-725 Homework 6 (nuclear norm, matrix completion)", "url": "https://www.stat.cmu.edu/~ryantibs/convexopt/homework/homework6.pdf"}],
    },
    # ------------------------------------------------------------------ recall / math / intuition
    {
        "id": "opt-smooth-strongly-convex",
        "type": "recall",
        "track": "optimization",
        "concept": "Convexity & smoothness",
        "title": "L-smoothness, mu-strong convexity and the condition number",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Define $L$-smoothness and $\mu$-strong convexity for a differentiable $f$, giving the equivalent first- and second-order forms. What does each buy you for gradient descent, and what is the condition number for a quadratic?""",
        "answer": r"""**$L$-smooth.** $\|\nabla f(x) - \nabla f(y)\| \le L\|x - y\|$. This implies the **quadratic upper bound**
$$f(y) \le f(x) + \nabla f(x)^\top(y - x) + \tfrac L2\|y - x\|^2.$$
For $C^2$ functions it means $-LI \preceq \nabla^2 f \preceq LI$ (just $\nabla^2f \preceq LI$ if $f$ is convex).

**What smoothness buys.** Minimizing the upper bound gives step $1/L$ and the **descent lemma**: $f(x^+) \le f(x) - \tfrac1{2L}\|\nabla f(x)\|^2$. Any step $\eta < 2/L$ still decreases $f$.

**$\mu$-strongly convex.** Any of these equivalent forms:
- $f(y) \ge f(x) + \nabla f(x)^\top(y - x) + \tfrac\mu2\|y - x\|^2$;
- $f - \tfrac\mu2\|x\|^2$ is convex;
- $\nabla^2f \succeq \mu I$;
- $(\nabla f(x) - \nabla f(y))^\top(x - y) \ge \mu\|x - y\|^2$.

**What strong convexity buys.** A unique minimizer; the **PL inequality** $\|\nabla f\|^2 \ge 2\mu(f - f^*)$; and quadratic growth $f - f^* \ge \tfrac\mu2\|x - x^*\|^2$. Combined with the descent lemma: $f(x_{k+1}) - f^* \le (1 - \mu/L)(f(x_k) - f^*)$.

**Condition number.** $\kappa = L/\mu \ge 1$. For $\tfrac12x^\top Ax$, $L = \lambda_{\max}(A)$ and $\mu = \lambda_{\min}(A)$.

Also useful: for convex $L$-smooth $f$, co-coercivity holds: $(\nabla f(x) - \nabla f(y))^\top(x - y) \ge \tfrac1L\|\nabla f(x) - \nabla f(y)\|^2$.""",
        "key_points": [
            "L-smooth: gradient is L-Lipschitz, equivalently the quadratic upper bound f(y) ≤ f(x) + ∇f(x)ᵀ(y−x) + (L/2)||y−x||² (Hessian ⪯ LI)",
            "μ-strongly convex: f(y) ≥ f(x) + ∇f(x)ᵀ(y−x) + (μ/2)||y−x||², equivalently Hessian ⪰ μI or f − (μ/2)||x||² convex",
            "descent lemma: step 1/L decreases f by at least ||∇f||²/(2L); any step below 2/L decreases f",
            "strong convexity gives a unique minimizer and ||∇f||² ≥ 2μ(f − f*), hence linear rate (1 − μ/L)",
            "κ = L/μ; for a quadratic L = λ_max(A), μ = λ_min(A)",
        ],
    },
    {
        "id": "opt-which-convex",
        "type": "math",
        "track": "optimization",
        "concept": "Convexity & smoothness",
        "title": "Which of these functions are convex?",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Say whether each function is convex on the stated domain, and justify each with one rule (Hessian, composition, pointwise supremum, perspective, ...):

(a) $\log\sum_i e^{x_i}$ on $\mathbb R^n$  (b) $\|Ax - b\|_2$  (c) $xy$ on $\mathbb R^2$  (d) $-\log\det X$ on positive definite matrices  (e) $\lambda_{\max}(X)$ on symmetric matrices  (f) $x^3$ on $\mathbb R$  (g) $\|x\|^2/t$ on $t > 0$  (h) $\min_i(a_i^\top x + b_i)$""",
        "answer": r"""**(a) Convex.** The Hessian is $\mathrm{diag}(p) - pp^\top$ with $p = \mathrm{softmax}(x)$. That is the covariance of a categorical distribution, so it is PSD. Equivalently, $\mathrm{LSE}(x) = \sup_{p\in\Delta}\,p^\top x + H(p)$, a supremum of affine functions.

**(b) Convex.** A norm composed with an affine map.

**(c) Not convex.** The Hessian $\begin{psmallmatrix}0&1\\1&0\end{psmallmatrix}$ has eigenvalues $\pm1$, so $xy$ is a saddle.

**(d) Convex.** Restrict to a line $X + tV$: $-\log\det X - \sum_i\log(1 + t\lambda_i)$, where $\lambda_i$ are the eigenvalues of $X^{-1/2}VX^{-1/2}$. Each $-\log(1 + t\lambda_i)$ is convex in $t$.

**(e) Convex.** $\lambda_{\max}(X) = \sup_{\|v\|=1}v^\top Xv$ is a supremum of functions linear in $X$.

**(f) Not convex.** $f'' = 6x < 0$ for $x < 0$. It is convex only on $x \ge 0$.

**(g) Convex.** It is the perspective $t\,g(x/t)$ of $g = \|\cdot\|^2$ (quadratic-over-linear).

**(h) Concave, not convex** (unless there is only one piece). A minimum of affine functions is concave; a pointwise maximum would be convex.

**Rules to cite:** nonnegative sums; precomposition with an affine map; pointwise supremum; $h(g(x))$ with $h$ convex and nondecreasing and $g$ convex; perspective; partial minimization of a jointly convex function over a convex set.""",
        "key_points": [
            "(a) log-sum-exp convex: Hessian diag(p) − ppᵀ ⪰ 0 (or sup of affine via conjugate)",
            "(b), (d), (e), (g) convex: norm∘affine; −log det via restriction to a line; λ_max as sup of linear functions; perspective of ||x||²",
            "(c) xy not convex: Hessian [[0,1],[1,0]] is indefinite (eigenvalues ±1)",
            "(f) x³ not convex on R since f'' = 6x < 0 for x < 0",
            "(h) min of affine functions is concave, not convex (max of affine would be convex)",
        ],
    },
    {
        "id": "opt-gd-rate-proof",
        "type": "math",
        "track": "optimization",
        "concept": "Gradient descent & rates",
        "title": "Prove the O(1/k) rate of GD on smooth convex functions",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Let $f$ be convex and $L$-smooth with minimizer $x^*$. Run GD with $\eta = 1/L$. Prove
$$f(x_k) - f^* \le \frac{L\|x_0 - x^*\|^2}{2k}.$$
Then state what changes when $f$ is also $\mu$-strongly convex, and give the iteration counts for accuracy $\epsilon$.""",
        "answer": r"""Write $g_t = \nabla f(x_t)$.

1. **Descent lemma.** $f(x_{t+1}) \le f(x_t) - \tfrac1{2L}\|g_t\|^2$, so $f(x_t)$ is nonincreasing.
2. **Convexity.** $f(x_t) \le f^* + g_t^\top(x_t - x^*)$.
3. **Combine and complete the square** (using $x_{t+1} = x_t - g_t/L$):
$$f(x_{t+1}) - f^* \le g_t^\top(x_t - x^*) - \tfrac1{2L}\|g_t\|^2 = \tfrac L2\big(\|x_t - x^*\|^2 - \|x_{t+1} - x^*\|^2\big).$$
4. **Telescope** over $t = 0..k-1$: $\sum_{t=1}^{k}(f(x_t) - f^*) \le \tfrac L2\|x_0 - x^*\|^2$. Since the terms are nonincreasing, $k(f(x_k) - f^*)$ is at most this sum. ∎

So $O(LR^2/\epsilon)$ iterations suffice, with $R = \|x_0 - x^*\|$. The distance to $x^*$ is also nonincreasing.

**Strongly convex case.**
- In function value (via PL): $f(x_k) - f^* \le (1 - \mu/L)^k(f(x_0) - f^*)$.
- In distance: $\|x_k - x^*\|^2 \le (1 - \mu/L)^k\|x_0 - x^*\|^2$.
- Total: $O(\kappa\log\tfrac1\epsilon)$ iterations.
- With $\eta = 2/(\mu + L)$, the distance contracts by $\tfrac{\kappa-1}{\kappa+1}$ per step.

**Lower bounds** for first-order methods are $\Omega(1/k^2)$ and $\Omega(\sqrt\kappa\log\tfrac1\epsilon)$, so plain GD is not optimal; Nesterov's method closes the gap.""",
        "key_points": [
            "descent lemma: f(x_{t+1}) ≤ f(x_t) − ||∇f(x_t)||²/(2L), so f values are monotone",
            "convexity plus completing the square gives f(x_{t+1}) − f* ≤ (L/2)(||x_t − x*||² − ||x_{t+1} − x*||²)",
            "telescoping and monotonicity give f(x_k) − f* ≤ L||x_0 − x*||²/(2k), i.e. O(1/ε) iterations",
            "μ-strongly convex: linear rate (1 − μ/L)^k, O(κ log(1/ε)) iterations",
            "GD is not optimal: lower bounds are Ω(1/k²) and Ω(√κ log(1/ε)), achieved by Nesterov",
        ],
    },
    {
        "id": "opt-acceleration-lower-bounds",
        "type": "recall",
        "track": "optimization",
        "concept": "Momentum & acceleration",
        "title": "First-order lower bounds and Nesterov acceleration",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""What are the lower bounds for first-order methods on smooth convex and smooth strongly convex problems, and which method attains them? What does Nesterov's method do differently from GD and from heavy-ball momentum, and what are its practical caveats?""",
        "answer": r"""**Oracle model.** A first-order method picks $x_k \in x_0 + \mathrm{span}\{\nabla f(x_0), \dots, \nabla f(x_{k-1})\}$.

**Lower bounds.** Nesterov's worst-case "chain" quadratic shows:
- smooth convex: $f(x_k) - f^* \ge \frac{3L\|x_0 - x^*\|^2}{32(k+1)^2}$ for $k \le (d-1)/2$;
- smooth $\mu$-strongly convex: $\|x_k - x^*\| \ge \big(\tfrac{\sqrt\kappa-1}{\sqrt\kappa+1}\big)^k\|x_0 - x^*\|$.

**Upper bounds.** GD gets $O(1/k)$ and $O(\kappa\log\frac1\epsilon)$. **Nesterov's accelerated gradient** gets $\frac{2L\|x_0 - x^*\|^2}{(k+1)^2}$ and $(1 - 1/\sqrt\kappa)^k$, i.e. $O(\sqrt\kappa\log\frac1\epsilon)$. That is optimal up to constants.

**Mechanism.** Extrapolate, $y_k = x_k + \beta_k(x_k - x_{k-1})$, and take the gradient step at $y_k$. Use $\beta_k \approx \frac{k-1}{k+2}$ in the convex case and $\frac{\sqrt\kappa-1}{\sqrt\kappa+1}$ in the strongly convex case. The method is not monotone; it is analyzed with estimate sequences or a Lyapunov function. Its continuous-time limit is $\ddot X + \frac3t\dot X + \nabla f(X) = 0$ (Su, Boyd, Candès).

**Heavy ball** reaches the $\sqrt\kappa$ rate on quadratics, but with those parameters it can fail to converge on some smooth strongly convex functions (Lessard, Recht, Packard 2016). Evaluating the gradient at the look-ahead point is what makes Nesterov's method robust.

**Caveats:**
- Acceleration amplifies gradient errors. With stochastic gradients the advantage disappears in the variance-dominated regime.
- It needs $\mu$ (or restarts) to get the linear rate.
- On quadratics, CG beats it without any tuning.""",
        "key_points": [
            "first-order oracle model: iterates lie in x_0 + span of past gradients",
            "lower bounds: Ω(L||x_0 − x*||²/k²) for smooth convex and ((√κ−1)/(√κ+1))^k, i.e. Ω(√κ log(1/ε)), for strongly convex",
            "Nesterov AGD attains them: O(1/k²) and (1 − 1/√κ)^k, versus GD's O(1/k) and O(κ log(1/ε))",
            "mechanism: gradient evaluated at an extrapolated point y_k = x_k + β_k(x_k − x_{k−1}); not monotone",
            "heavy ball matches √κ on quadratics but can fail on general strongly convex functions",
            "acceleration is fragile to gradient noise; benefit shrinks in the stochastic, variance-dominated regime",
        ],
    },
    {
        "id": "opt-sgd-rates-step-decay",
        "type": "math",
        "track": "optimization",
        "concept": "Stochastic & adaptive methods",
        "title": "SGD rates and why noise forces decaying steps",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""SGD uses unbiased gradients with variance $\sigma^2$. Why does constant-step SGD not converge to $x^*$ on a strongly convex problem, and how big is the plateau? State the rates for convex Lipschitz problems and for $\mu$-strongly convex problems with suitable step schedules, the Robbins-Monro conditions, and what changes under interpolation.""",
        "answer": r"""**Constant step: a noise ball.** For $L$-smooth, $\mu$-strongly convex $f$ with $\eta \lesssim 1/L$:
$$\mathbb E\|x_{k+1} - x^*\|^2 \le (1 - \eta\mu)\,\mathbb E\|x_k - x^*\|^2 + \eta^2\sigma^2.$$
The bias contracts linearly, but the error settles at $\approx \eta\sigma^2/\mu$. The exact 1-D quadratic value is $\frac{\eta\sigma^2}{\mu(2 - \eta\mu)}$. The plateau scales with $\eta$, so you must anneal $\eta$.

**Robbins-Monro conditions:** $\sum_k\eta_k = \infty$ (you can travel any distance) and $\sum_k\eta_k^2 < \infty$ (accumulated noise stays finite).

**Rates:**
- **Convex, $\mathbb E\|g\|^2 \le G^2$:** with $\eta = D/(G\sqrt T)$ and iterate averaging, $\mathbb E f(\bar x_T) - f^* \le DG/\sqrt T$. This $O(1/\sqrt T)$ is optimal for stochastic first-order methods.
- **$\mu$-strongly convex:** with $\eta_k = 1/(\mu k)$, or $\eta_k = 2/(\mu(k+1))$ with weighted averaging, the rate is $O(G^2/(\mu T))$. This matches the statistical lower bound $\Omega(\sigma^2/(\mu T))$; you cannot beat the sample mean. Polyak-Ruppert averaging of larger steps also attains it, and more robustly.

**SGD vs GD.** One SGD step costs $O(1)$ versus $O(n)$ for a full gradient. So SGD wins when the target accuracy is near statistical error (Bottou-Bousquet).

**Interpolation.** If every $f_i$ is minimized at $x^*$, the noise vanishes at the optimum. Constant-step SGD then converges **linearly** (Ma, Bassily, Belkin 2018), which matches what we see in overparameterized nets.""",
        "key_points": [
            "constant step: E||x−x*||² contracts as (1−ημ) plus an η²σ² noise term, plateauing at ~ησ²/μ",
            "Robbins–Monro: Σ η_k = ∞ and Σ η_k² < ∞",
            "convex Lipschitz: η ∝ 1/√T with averaging gives O(DG/√T), optimal for stochastic first-order methods",
            "strongly convex: η_k ~ 1/(μk) (with averaging) gives O(1/(μT)), matching the statistical lower bound",
            "under interpolation (zero gradient noise at x*), constant-step SGD converges linearly",
        ],
    },
    {
        "id": "opt-invent-variance-reduction",
        "type": "intuition",
        "track": "optimization",
        "concept": "Stochastic & adaptive methods",
        "title": "Invent variance reduction (SVRG / SAGA)",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Finite sum $f = \frac1n\sum_i f_i$, each $f_i$ $L$-smooth, $f$ $\mu$-strongly convex. GD needs $O(n\kappa\log\frac1\epsilon)$ gradient evaluations. SGD's per-step cost is $O(1)$, but its gradient variance forces decaying steps and a sublinear rate. Design a gradient estimator that is unbiased, cheap, and whose variance vanishes as $x \to x^*$, so that constant steps give linear convergence. What total complexity do you get, and does it help deep learning?""",
        "answer": r"""**Idea: a control variate.** Subtract a correlated quantity with known mean.

**SVRG.**
- Every epoch, store a snapshot $\tilde x$ and its full gradient $\nabla f(\tilde x)$ (cost $n$).
- Inner steps use $v = \nabla f_i(x) - \nabla f_i(\tilde x) + \nabla f(\tilde x)$.
- $\mathbb E_i[v] = \nabla f(x)$, so it is unbiased.
- $\mathbb E\|v - \nabla f(x)\|^2 \le \mathbb E\|\nabla f_i(x) - \nabla f_i(\tilde x)\|^2 \le L^2\|x - \tilde x\|^2$. This vanishes as both $x$ and $\tilde x$ approach $x^*$, unlike SGD's variance, which stays $\sigma^2_* > 0$ at the optimum.

So a constant step $\sim 1/L$ gives linear convergence. With epochs of length $\sim\kappa$, the total is $O((n + \kappa)\log\frac1\epsilon)$ gradient evaluations, versus $O(n\kappa\log\frac1\epsilon)$ for GD.

**SAGA.** Keep a table $\alpha_j$ of the last gradient seen for each sample. Use $v = \nabla f_j(x) - \alpha_j + \frac1n\sum_i\alpha_i$, then update $\alpha_j$. There are no snapshot epochs, at the cost of $O(nd)$ memory ($O(n)$ for linear models, where you store a scalar). SAG is the biased predecessor. Katyusha adds acceleration: $O((n + \sqrt{n\kappa})\log\frac1\epsilon)$.

**Deep learning:** it rarely helps (Defazio & Bottou 2019). Snapshots go stale quickly in nonconvex training, data augmentation and BatchNorm break the finite-sum structure, and a full pass for a snapshot is expensive. Momentum-style variance reduction (STORM) is the nonconvex-theory analogue.""",
        "key_points": [
            "control variate: v = ∇f_i(x) − ∇f_i(x̃) + ∇f(x̃) is unbiased",
            "variance bounded by L²||x − x̃||², which vanishes near the optimum (unlike SGD's)",
            "allows constant steps and linear convergence: O((n + κ) log(1/ε)) vs GD's O(nκ log(1/ε))",
            "SAGA stores per-sample gradients instead of periodic full-gradient snapshots",
            "little benefit in deep learning (stale snapshots, augmentation, BN, nonconvexity)",
        ],
    },
    {
        "id": "opt-adaptive-preconditioning",
        "type": "recall",
        "track": "optimization",
        "concept": "Stochastic & adaptive methods",
        "title": "AdaGrad/Adam as preconditioning: what matrix, why the square root",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""View AdaGrad, RMSProp and Adam as preconditioned gradient methods. What matrix do they approximate, where does the square root come from, and how do Adam's $v_t$, the Fisher and the Hessian relate (and differ)?""",
        "answer": r"""**General form.** A preconditioned step is $x \leftarrow x - \eta P^{-1}m$.

**Full-matrix AdaGrad** uses $P_t = (\sum_s g_sg_s^\top)^{1/2}$. The square root is not a heuristic. In online convex optimization, the preconditioner $S \succ 0$ with $\mathrm{tr}(S) \le c$ that minimizes $\sum_tg_t^\top S^{-1}g_t$ is $S \propto (\sum_tg_tg_t^\top)^{1/2}$, and the regret bound follows from that choice. The diagonal version, $P = \mathrm{diag}(\sqrt{\sum g^2})$, gives regret $O(D_\infty\sum_i\|g_{1:T,i}\|_2)$, which beats $\sqrt{dT}$ for sparse gradients.

**RMSProp** replaces the sum with an EMA, so steps do not decay to 0. **Adam** adds momentum and bias correction.

**What $v$ is.** $v \approx \mathrm{diag}\,\mathbb E[gg^\top]$, the uncentered second moment of minibatch gradients, which is the diagonal of the **empirical Fisher**.
- The true Fisher samples labels from the model.
- For NLL with exponential-family outputs (e.g. softmax cross-entropy), the Fisher equals the Gauss-Newton matrix, which approximates the Hessian near a good fit.
- The empirical Fisher can differ badly from the Hessian: it is large wherever gradient noise is large, not where curvature is (Kunstner et al. 2019).

**Adam is not Newton.** It uses $F^{1/2}$, not $F$. The square root makes the update invariant to rescaling the gradient ($g \to cg$ leaves the step unchanged): each coordinate moves about $\eta$, close to sign descent. $\epsilon$ acts as damping.

**Structured versions:** Shampoo and K-FAC keep Kronecker factors instead of a diagonal.""",
        "key_points": [
            "update is x ← x − η P⁻¹ m with P built from past squared gradients",
            "full-matrix AdaGrad uses P = (Σ g gᵀ)^{1/2}; the square root is the regret-optimal choice under a trace constraint",
            "RMSProp/Adam replace AdaGrad's sum with an EMA so steps don't vanish; Adam adds momentum and bias correction",
            "v estimates the diagonal of the empirical Fisher (uncentered gradient second moment), not the Hessian",
            "the square root (F^{1/2}, not F) makes steps invariant to gradient scale (≈ sign descent), so Adam is not a Newton approximation",
        ],
    },
    {
        "id": "opt-adam-nonconvergence",
        "type": "recall",
        "track": "optimization",
        "concept": "Stochastic & adaptive methods",
        "title": "Adam's non-convergence counterexample and AMSGrad",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Reddi, Kale & Kumar (2018) showed that Adam can fail to converge even on a convex online problem. Sketch the counterexample, identify which quantity in the AdaGrad-style proof breaks, describe AMSGrad's fix, and say whether this matters in practice.""",
        "answer": r"""**Counterexample.** Online linear losses on $x \in [-1, 1]$: $f_t(x) = Cx$ when $t \bmod 3 = 1$, and $f_t(x) = -x$ otherwise, with $C > 2$. Each period of three rounds has total gradient $C - 2 > 0$, so the best fixed point is $x = -1$.

**What goes wrong.** Take Adam with $\beta_1 = 0$ and $\beta_2 = 1/(1 + C^2)$ (an RMSProp-like short memory).
- The rare large gradient $C$ inflates $v$, so its step is normalized down to $O(\eta)$.
- $v$ then decays quickly, so the two frequent $-1$ gradients get relatively large steps.
- The net drift is toward $x = +1$, the worst point, which gives nonzero average regret.

**The broken quantity.** The AdaGrad/OGD regret proof needs non-increasing effective step sizes per coordinate, i.e. $\Gamma_t = \frac{\sqrt{v_t}}{\eta_t} - \frac{\sqrt{v_{t-1}}}{\eta_{t-1}} \succeq 0$. The EMA in Adam/RMSProp lets $v_t$ drop, so $\Gamma_t$ can be indefinite. Information from rare, informative large gradients is forgotten too fast.

**AMSGrad.** Use $\hat v_t = \max(\hat v_{t-1}, v_t)$ in the denominator. Effective steps then never increase, and the $O(\sqrt T)$ regret bound is restored for convex problems.

**Practice:**
- The counterexample needs $\beta_2$ small relative to the problem. Later analysis (Zhang et al. 2022) shows that for $\beta_2$ close enough to 1 (problem-dependent) and $\beta_1 < \sqrt{\beta_2}$, unmodified Adam converges to a neighborhood of stationary points.
- AMSGrad rarely helps in deep learning.
- Practitioners handle the related instability with larger $\beta_2$, warmup, clipping, or a larger $\epsilon$.""",
        "key_points": [
            "counterexample: f_t(x) = Cx every third step, −x otherwise, on [−1, 1] (C > 2); optimum x = −1 but Adam drifts to +1",
            "rare large gradients are forgotten quickly by the EMA of squared gradients while frequent small ones get large normalized steps",
            "the proof needs non-increasing effective step sizes (Γ_t = √v_t/η_t − √v_{t−1}/η_{t−1} ⪰ 0), which Adam violates",
            "AMSGrad uses v̂_t = max(v̂_{t−1}, v_t), restoring O(√T) regret",
            "in practice: with β2 close enough to 1 Adam converges (to a neighborhood); AMSGrad rarely helps deep nets",
        ],
        "links": [{"label": "Reddi et al. 2018 (OpenReview)", "url": "https://openreview.net/forum?id=ryQu7f-RZ"}],
    },
    {
        "id": "opt-lagrange-duality",
        "type": "recall",
        "track": "optimization",
        "concept": "Duality, KKT & LP",
        "title": "Lagrangian duality: weak, strong, Slater",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Define the Lagrange dual function and the dual problem for $\min f_0(x)$ s.t. $f_i(x) \le 0$, $h_j(x) = 0$. Prove weak duality. When does strong duality hold? Give a convex example where Slater fails, and two reasons duality is useful in ML.""",
        "answer": r"""**Definitions.** $L(x, \lambda, \nu) = f_0(x) + \sum_i\lambda_if_i(x) + \sum_j\nu_jh_j(x)$, and $g(\lambda, \nu) = \inf_xL(x, \lambda, \nu)$. The dual function $g$ is **concave even if the primal is not convex**, because it is a pointwise infimum of functions affine in $(\lambda, \nu)$. The dual problem is $\max_{\lambda\ge0,\nu}g$.

**Weak duality.** For feasible $\tilde x$ and $\lambda \ge 0$: $g(\lambda, \nu) \le L(\tilde x, \lambda, \nu) \le f_0(\tilde x)$, since $\lambda_if_i(\tilde x) \le 0$ and $h_j(\tilde x) = 0$. Hence $d^* \le p^*$, always. Any dual-feasible point is a lower bound, i.e. a certificate.

**Strong duality.**
- **Convex problem + Slater** (a strictly feasible point, $f_i(x) < 0$ for the non-affine constraints) gives $p^* = d^*$, with the dual optimum attained when $p^*$ is finite.
- For LPs (affine constraints), feasibility suffices.
- **Without Slater:** $\min x$ s.t. $x^2 \le 0$ has $p^* = 0$, and $g(\lambda) = -1/(4\lambda)$, so $d^* = 0$ but it is never attained.
- **Nonconvex problems:** the gap can be positive (e.g. integer programs, where it is called the relaxation gap).

**Saddle-point view.** Strong duality with attainment holds iff $(x^*, \lambda^*, \nu^*)$ is a saddle point of $L$. For differentiable convex problems this is iff the KKT conditions hold.

**Uses in ML:**
- The SVM dual exposes kernels and support vectors.
- The duality gap is a stopping criterion (SDCA, lasso solvers).
- Minimax formulations: GANs, adversarial robustness.
- Constrained RL / RLHF: a KL or cost constraint becomes a Lagrange multiplier such as $\beta$, updated by dual ascent.""",
        "key_points": [
            "dual function g(λ,ν) = inf_x L(x,λ,ν) is concave regardless of primal convexity",
            "weak duality: g(λ,ν) ≤ L(x̃,λ,ν) ≤ f_0(x̃) for feasible x̃ and λ ≥ 0, so d* ≤ p*",
            "strong duality for convex problems under Slater (strictly feasible point); LPs only need feasibility",
            "counterexample without Slater: min x s.t. x² ≤ 0 has dual optimum not attained; nonconvex problems can have a positive gap",
            "uses: SVM dual/kernels, duality gap as certificate, Lagrangian multipliers for constrained RL / KL-constrained RLHF",
        ],
    },
    {
        "id": "opt-lp-qp-duals",
        "type": "math",
        "track": "optimization",
        "concept": "Duality, KKT & LP",
        "title": "Derive the duals of a standard-form LP and an inequality QP",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""(a) Derive the Lagrange dual of $\min c^\top x$ s.t. $Ax = b$, $x \ge 0$, and write the complementary slackness conditions.
(b) Derive the dual of $\min\tfrac12x^\top Qx + c^\top x$ s.t. $Ax \le b$, with $Q \succ 0$. What is the gradient of the dual function, and why are such duals convenient?""",
        "answer": r"""**(a) LP.**
- Lagrangian: $L = c^\top x + \nu^\top(b - Ax) - s^\top x$, with multiplier $s \ge 0$ for $x \ge 0$.
- $L$ is linear in $x$, so $\inf_xL$ is $-\infty$ unless $c - A^\top\nu - s = 0$, in which case it equals $b^\top\nu$.
- Dual: $\max_\nu b^\top\nu$ s.t. $A^\top\nu \le c$, with $s = c - A^\top\nu \ge 0$ the reduced costs.
- For any primal-dual feasible pair, the gap is $c^\top x - b^\top\nu = s^\top x \ge 0$.
- Optimality iff **complementary slackness** holds: $x_is_i = 0$ for all $i$. A positive variable must have zero reduced cost.
- LP strong duality holds whenever either problem has a finite optimum.

**(b) QP.**
- Lagrangian: $L = \tfrac12x^\top Qx + c^\top x + \lambda^\top(Ax - b)$, with $\lambda \ge 0$.
- Stationarity: $Qx + c + A^\top\lambda = 0$, so $x(\lambda) = -Q^{-1}(c + A^\top\lambda)$.
- Dual function: $g(\lambda) = -\tfrac12(c + A^\top\lambda)^\top Q^{-1}(c + A^\top\lambda) - b^\top\lambda$.
- Dual problem: $\max_{\lambda\ge0}g(\lambda)$.
- $\nabla g(\lambda) = Ax(\lambda) - b$, the primal constraint violation (Danskin).

**Why convenient.**
- The dual is a concave QP with **only nonnegativity constraints**. Projection is a clip, so projected gradient, coordinate ascent or SMO apply directly. The SVM dual is the example, with box constraints $0 \le \alpha_i \le C$ plus one equality constraint.
- Data enters only through $AQ^{-1}A^\top$, i.e. inner products, which is what enables kernels.
- Affine constraints plus feasibility give zero duality gap.""",
        "key_points": [
            "LP dual: max bᵀν s.t. Aᵀν ≤ c, from requiring c − Aᵀν − s = 0 for a finite infimum",
            "LP gap for feasible pairs equals sᵀx ≥ 0; complementary slackness x_i s_i = 0",
            "QP: x(λ) = −Q⁻¹(c + Aᵀλ), g(λ) = −½(c+Aᵀλ)ᵀQ⁻¹(c+Aᵀλ) − bᵀλ, maximize over λ ≥ 0",
            "∇g(λ) = Ax(λ) − b, the constraint violation",
            "dual has only simple (nonnegativity/box) constraints and data enters through inner products (kernels, SVM)",
        ],
    },
    {
        "id": "opt-simplex-vs-interior-point",
        "type": "recall",
        "track": "optimization",
        "concept": "Duality, KKT & LP",
        "title": "Simplex method vs interior-point methods",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Compare the simplex method and interior-point methods for linear (and quadratic) programming: geometry, worst-case and typical complexity, the kind of solution each returns, and warm-starting. Why is an LP optimum attained at a vertex?""",
        "answer": r"""**Why vertices.** A polyhedron with at least one vertex is the convex hull of its vertices plus its recession cone. If a linear objective is bounded below on it, its minimum is attained at a vertex, i.e. a basic feasible solution with $m$ basic variables.

**Simplex.**
- Walks along edges between adjacent vertices.
- Each pivot brings in a variable with negative reduced cost $s_j = c_j - A_j^\top\nu < 0$; a ratio test picks the variable that leaves.
- Primal feasibility and complementary slackness hold throughout. Optimality is reached when all reduced costs are $\ge 0$ (dual feasibility).
- Worst case is exponential (Klee-Minty cube); typical is $O(m)$ pivots; smoothed complexity is polynomial (Spielman-Teng).
- Returns an **exact vertex and basis**.
- Warm-starts superbly: after adding a cut, run dual simplex. That is why MIP branch-and-bound relies on it.
- Degeneracy can cause cycling; Bland's rule prevents it.

**Interior-point (primal-dual path-following).**
- Applies Newton steps to perturbed KKT conditions $Ax = b$, $A^\top\nu + s = c$, $x_is_i = \tau$, and drives $\tau \to 0$ along the central path.
- $O(\sqrt n\log\frac1\epsilon)$ iterations, so polynomial time (Karmarkar 1984); in practice 20–60 iterations almost regardless of size.
- Each iteration is a large linear solve (sparse Cholesky).
- Returns an approximate **interior** point of the optimal face. Getting a vertex needs a "crossover" step.
- Warm-starts poorly.

The ellipsoid method (Khachiyan 1979) is polynomial but impractical. QP has the same trade-off: active-set methods are the simplex analogue, plus IPMs.

**Rule of thumb:**
- Large, sparse, one-shot problems: IPM.
- Many re-solves or MIP: simplex.
- Huge instances: first-order methods (PDLP).""",
        "key_points": [
            "bounded LP over a polyhedron with a vertex attains its optimum at a vertex (basic feasible solution)",
            "simplex pivots along edges using reduced costs; optimal when all reduced costs ≥ 0",
            "simplex is exponential worst case (Klee–Minty) but fast in practice; exact vertex and excellent warm starts (MIP)",
            "IPM follows the central path with Newton steps on perturbed KKT (x_i s_i = τ → 0); O(√n log(1/ε)) iterations, polynomial",
            "IPM iterations are expensive linear solves, return interior approximate solutions (crossover needed), warm-start poorly",
        ],
    },
    {
        "id": "opt-penalty-barrier-auglag",
        "type": "recall",
        "track": "optimization",
        "concept": "Projection & constraints",
        "title": "Penalty vs barrier vs augmented Lagrangian",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Compare quadratic penalty, exact $\ell_1$ penalty, augmented Lagrangian (method of multipliers), and log-barrier methods for constrained optimization. Which have feasible iterates, which need a parameter sent to infinity, and what conditioning problems arise? How are constraints usually handled in deep learning?""",
        "answer": r"""**Quadratic penalty.** Minimize $f + \tfrac\rho2\sum_jh_j^2 + \tfrac\rho2\sum_i\max(0, g_i)^2$.
- Exterior method: iterates are infeasible.
- Exact only as $\rho \to \infty$; the constraint violation is $O(1/\rho)$.
- The Hessian gains eigenvalues of order $\rho$, so conditioning degrades. Multiplier estimates are $\lambda \approx \rho\,h(x_\rho)$.

**Exact $\ell_1$ penalty.** Minimize $f + \rho\sum|h_j| + \rho\sum\max(0, g_i)$.
- Exact for any finite $\rho > \|\lambda^*\|_\infty$ (the dual norm of the multipliers).
- But the objective is nonsmooth.

**Augmented Lagrangian.** $L_\rho = f + \lambda^\top h + \tfrac\rho2\|h\|^2$. Minimize over $x$, then update $\lambda \leftarrow \lambda + \rho h(x)$.
- Converges with **finite** $\rho$ and better conditioning.
- ADMM is its split version: alternate over blocks, then do the dual update. It suits distributed and structured problems.

**Log barrier.** Minimize $t f - \sum_i\log(-g_i)$.
- Interior method: iterates are **strictly feasible**, and you need a strictly feasible start (phase I).
- Path-following: increase $t$ by a factor each round and warm-start Newton.
- The central-path point $x^*(t)$ is $m/t$-suboptimal, because $\lambda_i = -1/(t g_i)$ is dual feasible with duality gap exactly $m/t$.
- Ill-conditioned near the boundary, but Newton plus path-following handles it (IPMs).

**Deep learning** usually avoids all four:
- **Reparameterize:** softmax for the simplex, exp/softplus for positivity, orthogonal parameterizations.
- **Project:** weight clipping, max-norm.
- **Penalize:** e.g. a KL penalty.
- **Lagrangian with a learned multiplier** updated by dual ascent: constrained RL, adaptive KL coefficient in RLHF.""",
        "key_points": [
            "quadratic penalty: infeasible iterates, exact only as ρ → ∞, Hessian conditioning grows with ρ",
            "exact ℓ1 penalty is exact for finite ρ > ||λ*||_∞ but nonsmooth",
            "augmented Lagrangian: multiplier update λ ← λ + ρ h(x) converges with finite ρ; ADMM is the split version",
            "log barrier: strictly feasible iterates, t → ∞ along the central path, suboptimality (duality gap) m/t",
            "deep learning mostly uses reparameterization, projection, penalties, or learned Lagrange multipliers",
        ],
    },
    {
        "id": "opt-invent-frank-wolfe",
        "type": "intuition",
        "track": "optimization",
        "concept": "Projection & constraints",
        "title": "Invent a projection-free method (Frank-Wolfe)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""You must minimize a smooth convex $f$ over a convex compact set $C$ where Euclidean projection is expensive but linear optimization over $C$ is cheap. Example: the nuclear-norm ball, where projection needs a full SVD; others are polytopes and flow polytopes. Invent a method that never projects. Give its rate, a built-in optimality certificate, and a structural property of its iterates.""",
        "answer": r"""**Conditional gradient (Frank-Wolfe).**
1. Minimize the linearization over $C$: $s_k = \arg\min_{s\in C}\nabla f(x_k)^\top s$. This is a linear minimization oracle (LMO) call.
2. Move toward $s_k$: $x_{k+1} = x_k + \gamma_k(s_k - x_k)$, with $\gamma_k = 2/(k+2)$ or a line search.

Iterates are convex combinations of points of $C$, so they stay feasible without any projection.

**Rate.** $f(x_k) - f^* \le \frac{2LD^2}{k+2}$, where $D$ is the diameter of $C$. In general this $O(1/k)$ cannot be improved for methods that touch $C$ only through an LMO.

**Certificate.** The FW gap $\nabla f(x_k)^\top(x_k - s_k) \ge f(x_k) - f^*$, by convexity: $f^* \ge f(x_k) + \min_s\nabla f(x_k)^\top(s - x_k)$. You get it for free each iteration.

**Sparsity.** After $k$ steps the iterate is a combination of at most $k+1$ atoms.
- On the simplex: at most $k+1$ nonzeros.
- On the nuclear-norm ball of radius $\tau$: the LMO is $-\tau u_1v_1^\top$ (top singular pair of the gradient, from a few power or Lanczos iterations), so iterates have rank $\le k+1$ instead of needing a full SVD.

**Limits and fixes.** It zig-zags when the solution lies on a face. Away-step and pairwise variants converge linearly on polytopes.

**Uses:** matrix completion, structured SVMs (block-coordinate FW), optimal transport, $\ell_p$-constrained adversarial attacks, sparse approximation.""",
        "key_points": [
            "LMO step s_k = argmin_{s∈C} ∇f(x_k)ᵀs, then convex combination x_{k+1} = x_k + γ_k(s_k − x_k), γ_k = 2/(k+2)",
            "iterates remain feasible without projection",
            "rate O(LD²/k), not improvable in general for LMO-based methods",
            "FW gap ∇f(x_k)ᵀ(x_k − s_k) upper-bounds f(x_k) − f*, a free stopping certificate",
            "iterates are sparse / low-rank (combination of ≤ k+1 atoms); nuclear-norm LMO needs only the top singular pair",
        ],
    },
    {
        "id": "opt-invent-proximal-gradient",
        "type": "intuition",
        "track": "optimization",
        "concept": "Nonsmooth & proximal",
        "title": "Invent proximal gradient for smooth + nonsmooth objectives",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Minimize $F(x) = f(x) + g(x)$ with $f$ convex and $L$-smooth, and $g$ convex but nonsmooth (e.g. $\lambda\|x\|_1$, or the indicator of a convex set). The subgradient method gets only $O(1/\sqrt k)$ and never produces exact zeros. Propose a method that keeps gradient descent's $O(1/k)$ rate. What is the "prox" for $\ell_1$ and for an indicator, what is its fixed point, and how do you accelerate it?""",
        "answer": r"""**Derivation.** A GD step minimizes a quadratic upper model of $f$. Linearize only $f$ and keep $g$ exact:
$$x^+ = \arg\min_z\ g(z) + \tfrac L2\big\|z - (x - \tfrac1L\nabla f(x))\big\|^2 = \mathrm{prox}_{g/L}\big(x - \tfrac1L\nabla f(x)\big),$$
where $\mathrm{prox}_{tg}(v) = \arg\min_z g(z) + \frac1{2t}\|z - v\|^2$.

**Rate.** The model still upper-bounds $F$, so the GD proof carries over unchanged: $F(x_k) - F^* \le \frac{L\|x_0 - x^*\|^2}{2k}$. Linear convergence holds if $f$ is strongly convex.

**Common proxes:**
- $\lambda\|\cdot\|_1$: soft-thresholding $\mathrm{sign}(v)\max(|v| - t\lambda, 0)$. Gives exact zeros (ISTA).
- Indicator $I_C$: Euclidean projection, i.e. projected gradient.
- Nuclear norm: soft-threshold the singular values.
- Group lasso: block soft-thresholding.

**Fixed point.** $x = \mathrm{prox}_{\eta g}(x - \eta\nabla f(x))$ iff $0 \in \nabla f(x) + \partial g(x)$, which is exactly optimality.

**Acceleration.** FISTA puts Nesterov momentum on the prox-gradient map and gets $O(1/k^2)$.

**Requirement:** the prox must be cheap (separable or closed form). The Moreau envelope $g_t$ is a $1/t$-smooth approximation of $g$ with gradient $(v - \mathrm{prox}_{tg}(v))/t$. This links proximal methods to smoothing and to proximal-point and ADMM methods.""",
        "key_points": [
            "linearize only the smooth part: x⁺ = prox_{g/L}(x − ∇f(x)/L), with prox_{tg}(v) = argmin g(z) + ||z − v||²/(2t)",
            "keeps GD's O(1/k) rate since the model upper-bounds F (linear if f strongly convex)",
            "prox of λ||·||₁ is soft-thresholding (exact zeros); prox of an indicator is projection",
            "fixed points satisfy 0 ∈ ∇f(x) + ∂g(x), the optimality condition",
            "FISTA (Nesterov momentum) accelerates to O(1/k²)",
        ],
    },
    {
        "id": "opt-newton-quasi-natural",
        "type": "recall",
        "track": "optimization",
        "concept": "Newton, quasi-Newton & CG",
        "title": "Newton vs quasi-Newton vs natural gradient",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Compare Newton's method, quasi-Newton methods (BFGS / L-BFGS) and the natural gradient: what curvature each uses, its invariances, its convergence, its per-step cost, and why none of them is used as-is to train large neural networks.""",
        "answer": r"""**Newton.** $\Delta = -H^{-1}g$ minimizes the local quadratic model.
- **Affine-invariant**: reparameterizing $x = Ay$ gives the same iterates.
- Local **quadratic** convergence near a nondegenerate minimum. Globally it needs damping, a line search or a trust region; with self-concordance, damped Newton has a $\kappa$-free iteration bound.
- On nonconvex problems with indefinite $H$, Newton is attracted to saddles. Fixes: Levenberg-Marquardt ($H + \lambda I$), trust region, saddle-free $|H|^{-1}$.
- Cost: $O(d^2)$ memory and $O(d^3)$ per solve.

**Quasi-Newton.** Builds an approximation of $H^{-1}$ from pairs $(s, y)$ that satisfy the secant condition $H_{k+1}y_k = s_k$.
- BFGS stays positive definite as long as $y^\top s > 0$ (guaranteed by Wolfe line searches) and is locally **superlinear**. Cost $O(d^2)$.
- L-BFGS keeps the last $m$ pairs and costs $O(md)$.
- Both are hurt by minibatch noise, because $s$ and $y$ come from different batches.

**Natural gradient.** $F^{-1}g$, with Fisher $F = \mathbb E_{y\sim p_\theta}[\nabla\log p\,\nabla\log p^\top]$.
- It is steepest descent when distance is measured by KL, since $\mathrm{KL}(p_\theta\|p_{\theta+\Delta}) \approx \tfrac12\Delta^\top F\Delta$. Hence it is invariant to smooth reparameterization, to first order.
- For NLL with exponential-family outputs in natural parameters, $F$ equals the generalized Gauss-Newton matrix: always PSD, unlike $H$.
- The *empirical* Fisher (computed with the data labels) is a different object and often a poor substitute.

**At $d \sim 10^9$** none is usable as-is, since $d^2$ storage alone is impossible. Workarounds:
- Hessian-free / Newton-CG using Hessian-vector products (Pearlmutter trick, $O(d)$ each).
- Kronecker factorizations: K-FAC, Shampoo.
- Diagonal approximations: Adam-style.""",
        "key_points": [
            "Newton: −H⁻¹g, affine invariant, local quadratic convergence, O(d³) per step, attracted to saddles if H is indefinite",
            "quasi-Newton: secant condition H y = s, BFGS rank-2 update stays PD if yᵀs > 0 (Wolfe), superlinear; L-BFGS O(md)",
            "natural gradient: F⁻¹g with Fisher F, steepest descent under KL (KL ≈ ½ΔᵀFΔ), reparameterization invariant",
            "Fisher equals Gauss–Newton for exponential-family NLL (PSD); empirical Fisher differs",
            "at scale use Hessian-vector products + CG, Kronecker factorizations (K-FAC/Shampoo), or diagonal approximations",
        ],
    },
    {
        "id": "opt-kfac-shampoo",
        "type": "recall",
        "track": "optimization",
        "concept": "Newton, quasi-Newton & CG",
        "title": "K-FAC and Shampoo: Kronecker-factored preconditioning",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""For a linear layer $y = Wx$ with $W \in \mathbb R^{d_{out}\times d_{in}}$, explain K-FAC and Shampoo. What Kronecker structure does each assume, what is the update, what does it cost, and how are the two related (and related to Muon)?""",
        "answer": r"""**Setup.** The gradient is $\nabla_W = \delta x^\top$, where $\delta = \partial\ell/\partial y$. Vectorizing (column-major), $\mathrm{vec}(\nabla_W) = x \otimes \delta$.

**K-FAC (Martens & Grosse 2015).**
- The layer's Fisher block is $\mathbb E[(x\otimes\delta)(x\otimes\delta)^\top] = \mathbb E[xx^\top\otimes\delta\delta^\top]$.
- Assume activations and backpropagated gradients are independent: $F \approx A\otimes G$, with $A = \mathbb E[xx^\top]$ and $G = \mathbb E[\delta\delta^\top]$. For the true Fisher, $\delta$ is computed with labels sampled from the model.
- Since $(A\otimes G)^{-1} = A^{-1}\otimes G^{-1}$, the update is $\Delta W = -\eta\,(G + \lambda I)^{-1}\nabla_W(A + \lambda I)^{-1}$ (with damping $\lambda$).
- Cost: invert $d_{in}\times d_{in}$ and $d_{out}\times d_{out}$ matrices, amortized over many steps, instead of a $(d_{in}d_{out})^2$ matrix.

**Shampoo (Gupta, Koren, Singer 2018).**
- Approximates full-matrix AdaGrad with $L = \sum G_tG_t^\top$ and $R = \sum G_t^\top G_t$.
- Update: $\Delta W = -\eta\,L^{-1/4}GR^{-1/4}$.
- Why the $1/4$: $L^{1/2}\otimes R^{1/2}$ upper-bounds the full AdaGrad statistic $\sum\mathrm{vec}(G)\mathrm{vec}(G)^\top$ (up to a rank factor). AdaGrad takes a square root of that, and the square root of a Kronecker product splits into fourth roots of each factor.
- Needs matrix roots (eigendecompositions or Newton iterations) computed infrequently. In practice the step size is "grafted" from Adam.
- Distributed Shampoo won the external-tuning track of the 2024 AlgoPerf benchmark. SOAP runs Adam in Shampoo's eigenbasis.

**How they relate.**
- Both use per-layer Kronecker factors of second-moment statistics.
- K-FAC takes inverses (exponent $-1$, a natural-gradient / second-order method). Shampoo takes $-1/4$ powers (AdaGrad-style).
- Shampoo with no accumulation (a single $G = U\Sigma V^\top$) gives $(GG^\top)^{-1/4}G(G^\top G)^{-1/4} = UV^\top$, which is Muon's orthogonalized update.""",
        "key_points": [
            "layer gradient vec(∇W) = x ⊗ δ, so its Fisher block is E[xxᵀ ⊗ δδᵀ]",
            "K-FAC approximates it as A ⊗ G (independence of activations and backprop grads); update G⁻¹ ∇W A⁻¹ with damping",
            "cost: invert d_in×d_in and d_out×d_out factors instead of a (d_in d_out)² matrix",
            "Shampoo: L = ΣGGᵀ, R = ΣGᵀG, update L^{-1/4} G R^{-1/4}, a Kronecker approximation of full-matrix AdaGrad",
            "K-FAC uses inverse (second-order/natural gradient); Shampoo uses −1/4 roots; Shampoo without accumulation equals UVᵀ (Muon)",
        ],
    },
    {
        "id": "opt-cg-krylov",
        "type": "recall",
        "track": "optimization",
        "concept": "Newton, quasi-Newton & CG",
        "title": "Conjugate gradient: what it minimizes and how fast",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""For SPD $A$, what does conjugate gradient minimize at step $k$, why does it terminate in at most $n$ steps, what is its rate in terms of $\kappa$, and how does eigenvalue clustering change the picture? Where does CG appear in ML?""",
        "answer": r"""**What it minimizes.** CG minimizes $\phi(x) = \tfrac12x^\top Ax - b^\top x$, equivalently the $A$-norm error $\|x - x^*\|_A$, over the growing Krylov space
$$x_0 + \mathcal K_k(A, r_0) = x_0 + \mathrm{span}\{r_0, Ar_0, \dots, A^{k-1}r_0\}.$$
The search directions are $A$-conjugate ($p_i^\top Ap_j = 0$), so each exact line search never undoes earlier progress. Each step costs one matvec plus a few vectors of memory.

**Polynomial view.** $e_k = P_k(A)e_0$, where $P_k$ is the optimal degree-$k$ polynomial with $P_k(0) = 1$. Hence
$$\|e_k\|_A \le \min_{P_k}\max_{\lambda\in\mathrm{spec}(A)}|P_k(\lambda)|\ \|e_0\|_A.$$

**Termination.** A polynomial vanishing on every eigenvalue exists once $k \ge$ (number of distinct eigenvalues). So CG finishes in at most $n$ steps in exact arithmetic.

**Rate.** Chebyshev polynomials give $\|e_k\|_A \le 2\big(\tfrac{\sqrt\kappa-1}{\sqrt\kappa+1}\big)^k\|e_0\|_A$, i.e. $O(\sqrt\kappa\log\frac1\epsilon)$ iterations. That matches optimally tuned momentum, with no parameters to tune.

**Clustering.** A few tight clusters plus outliers converge in about (number of clusters + number of outliers) steps. Preconditioning aims for exactly that spectrum. Example: $A = I + UU^\top$ with $U \in \mathbb R^{1000\times3}$ has only 4 distinct eigenvalues, so CG is exact after at most 4 iterations regardless of $n$.

**Floating point.** Orthogonality is gradually lost and termination is no longer exact.

**ML uses** (all rely on matrix-vector products only):
- Hessian-free optimization (Martens 2010) with Gauss-Newton-vector products.
- TRPO's natural-gradient step with Fisher-vector products.
- Large-scale GP inference (e.g. GPyTorch).
- Inverse-Hessian-vector products for influence functions and implicit differentiation.
- Truncated Newton-CG.""",
        "key_points": [
            "CG minimizes the A-norm error (equivalently ½xᵀAx − bᵀx) over x_0 + Krylov space K_k(A, r_0)",
            "A-conjugate directions; one matvec per iteration, O(n) memory",
            "terminates in at most (#distinct eigenvalues) ≤ n steps in exact arithmetic",
            "rate 2((√κ−1)/(√κ+1))^k, i.e. O(√κ log(1/ε)), with no tuning",
            "clustered spectra converge in ~#clusters steps; used in Hessian-free, TRPO, GP inference via matrix-vector products",
        ],
    },
    {
        "id": "opt-nonconvex-stationary-rates",
        "type": "math",
        "track": "optimization",
        "concept": "Non-convex landscapes",
        "title": "Finding stationary points: GD O(1/eps^2), SGD O(1/eps^4)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Let $f$ be $L$-smooth (not necessarily convex) and bounded below by $f^*$. Show that GD with $\eta = 1/L$ finds a point with $\|\nabla f\| \le \epsilon$ within $O(L(f(x_0) - f^*)/\epsilon^2)$ iterations. What are the corresponding rates for SGD and for second-order stationary points? What does this guarantee *not* say?""",
        "answer": r"""**Proof.**
1. The descent lemma needs only smoothness, not convexity: $f(x_{t+1}) \le f(x_t) - \tfrac1{2L}\|\nabla f(x_t)\|^2$.
2. Summing over $t = 0..k-1$: $\sum_t\|\nabla f(x_t)\|^2 \le 2L(f(x_0) - f^*)$.
3. Hence $\min_{t<k}\|\nabla f(x_t)\|^2 \le \frac{2L\Delta}{k}$, with $\Delta = f(x_0) - f^*$.
4. So $k \ge 2L\Delta/\epsilon^2$ iterations suffice. ∎

The rate on the gradient norm is $O(1/\sqrt k)$. This $\Omega(\epsilon^{-2})$ is optimal for deterministic first-order methods in high dimension (Carmon et al. 2017).

**SGD** with variance $\sigma^2$ and $\eta \sim \min(1/L, 1/(\sigma\sqrt k))$ gives $\mathbb E\min_t\|\nabla f\|^2 = O\big(\sqrt{L\Delta\sigma^2/k} + L\Delta/k\big)$. That is $O(\epsilon^{-4})$ iterations (Ghadimi & Lan 2013), which is optimal for bounded-variance oracles (Arjevani et al. 2019). Variance-reduced methods (SPIDER, STORM) reach $O(\epsilon^{-3})$ under mean-squared smoothness.

**Second-order stationary points** ($\|\nabla f\| \le \epsilon$ and $\lambda_{\min}(\nabla^2f) \ge -\sqrt{\rho\epsilon}$):
- Perturbed GD needs $\tilde O(\epsilon^{-2})$, only polylog$(d)$ worse than first-order (Jin et al. 2017).
- Cubic-regularized Newton needs $O(\epsilon^{-3/2})$.

**What it does not say:**
- Nothing about global optimality.
- The point may be a saddle or even a local maximum (for a first-order point).
- It is about the best iterate, not the last.
- In deep learning the gradient norm often does not go to zero at all (edge of stability), yet the loss still decreases.""",
        "key_points": [
            "descent lemma holds without convexity: f(x_{t+1}) ≤ f(x_t) − ||∇f(x_t)||²/(2L)",
            "summing gives min_t ||∇f(x_t)||² ≤ 2L(f(x_0) − f*)/k, so O(LΔ/ε²) iterations",
            "SGD needs O(ε⁻⁴) iterations for ε-stationarity (optimal for bounded-variance oracles); VR gets ε⁻³",
            "perturbed GD finds ε-second-order stationary points in Õ(ε⁻²) with only polylog(d) overhead",
            "guarantee is only stationarity of the best iterate: could be a saddle, says nothing about global optimality",
        ],
    },
    {
        "id": "opt-saddle-points",
        "type": "recall",
        "track": "optimization",
        "concept": "Non-convex landscapes",
        "title": "Saddle points in high dimension and how to escape them",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Why are saddle points, rather than bad local minima, often considered the main obstacle in high-dimensional non-convex optimization? Does gradient descent get stuck at them? What does it take to escape efficiently, and how does Newton's method behave near a saddle?""",
        "answer": r"""**Why saddles dominate.** A critical point is a minimum only if all $d$ Hessian eigenvalues are positive. For random-like high-dimensional functions, critical points at high loss are overwhelmingly saddles, and the fraction of negative eigenvalues (the index) grows with the loss (Bray-Dean; Dauphin et al. 2014). Empirically, local minima of large nets have loss close to the global minimum.

**Strict saddle:** $\lambda_{\min}(\nabla^2f) < 0$.

**GD from random initialization converges to a strict saddle with probability 0** (stable-manifold argument, Lee et al. 2016). But:
- It can still **take exponential time** to escape when it passes near a chain of saddles (Du et al. 2017).
- Near a saddle, the component along the negative direction grows like $(1 + \eta|\lambda|)^t$. Starting from a tiny component, escape takes $\sim\log(1/\text{component})/(\eta|\lambda|)$ steps: plateaus.

**Escaping efficiently.**
- **Perturbed GD**: add isotropic noise when $\|\nabla f\|$ is small. It reaches an $\epsilon$-second-order stationary point in $\tilde O(\epsilon^{-2})$ iterations, only polylog$(d)$ worse than finding a first-order point (Jin et al. 2017).
- SGD noise helps similarly, provided it has a component along the negative-curvature direction.

**Newton near a saddle.** The step $-H^{-1}g$ divides by $\lambda < 0$ along negative directions, so it moves *toward* the saddle: Newton is attracted to any critical point. Fixes:
- Saddle-free Newton, which uses $|H|^{-1}$.
- Trust-region or cubic regularization (Nesterov-Polyak; $O(\epsilon^{-3/2})$ to a second-order point).
- Negative-curvature directions from Hessian-vector products plus Lanczos.

**Benign landscapes.** For matrix sensing/completion, phase retrieval and deep *linear* nets: no spurious local minima + strict saddles, so GD reaches the global minimum.""",
        "key_points": [
            "in high dimension most critical points at high loss are saddles (index grows with loss); local minima tend to be near-global in value",
            "GD from random init converges to strict saddles with probability zero (Lee et al.), but escape can take exponentially long",
            "escape along a negative eigendirection grows like (1 + η|λ|)^t, producing plateaus",
            "perturbed GD / SGD noise reaches ε-second-order stationary points in Õ(ε⁻²) with polylog(d) dependence",
            "Newton is attracted to saddles; fixes: saddle-free Newton |H|⁻¹, trust region, cubic regularization",
        ],
    },
    {
        "id": "opt-pl-condition",
        "type": "math",
        "track": "optimization",
        "concept": "Non-convex landscapes",
        "title": "PL condition: linear convergence without convexity",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""State the Polyak-Łojasiewicz (PL) inequality. Prove that GD with $\eta = 1/L$ converges linearly on an $L$-smooth PL function, with no convexity assumption. Give a non-convex PL example, and explain why PL (rather than convexity) is the right lens for overparameterized networks.""",
        "answer": r"""**PL($\mu$).** $\tfrac12\|\nabla f(x)\|^2 \ge \mu(f(x) - f^*)$ for all $x$.

**Proof.** The descent lemma plus PL give
$$f(x_{k+1}) \le f(x_k) - \tfrac1{2L}\|\nabla f(x_k)\|^2 \le f(x_k) - \tfrac\mu L(f(x_k) - f^*),$$
so $f(x_{k+1}) - f^* \le (1 - \mu/L)(f(x_k) - f^*)$. ∎ This is the same linear rate as strong convexity.

**What PL implies and allows.**
- Every stationary point is a global minimizer.
- Minimizers may be non-unique and non-isolated.
- The function may be non-convex, e.g. $f(x) = x^2 + 3\sin^2x$ (Karimi, Nutini, Schmidt 2016).
- Rank-deficient least squares $\tfrac12\|Ax - b\|^2$ is PL with $\mu = $ the smallest nonzero eigenvalue of $A^\top A$, but it is not strongly convex.
- Strong convexity ⇒ PL ⇒ quadratic growth.

**Overparameterized nets.** Take the square loss $\mathcal L(w) = \tfrac12\|F(w) - y\|^2$ with Jacobian $J$ and tangent kernel $K = JJ^\top$ ($n\times n$):
$$\|\nabla\mathcal L\|^2 = (F - y)^\top K(F - y) \ge 2\lambda_{\min}(K)\,\mathcal L.$$
If the width is large relative to $n$, $K$ stays well-conditioned in a ball around initialization. Then PL holds there with $f^* = 0$ ("PL*"), and GD converges linearly to an interpolating global minimum (Liu, Zhu, Belkin).

**Why not convexity.** The set of interpolating solutions is a curved manifold. It cannot be the minimizer set of a convex function, which must be convex. So the loss is not convex even locally around its minima, yet PL holds.""",
        "key_points": [
            "PL: ½||∇f(x)||² ≥ μ(f(x) − f*) for all x",
            "descent lemma + PL gives f(x_{k+1}) − f* ≤ (1 − μ/L)(f(x_k) − f*): linear rate without convexity",
            "PL implies every stationary point is global but allows non-unique minimizers and non-convexity (e.g. x² + 3 sin² x)",
            "square loss: ||∇L||² ≥ 2 λ_min(JJᵀ) L, so a well-conditioned tangent kernel (wide nets) gives PL near init",
            "solution sets of overparameterized models are curved manifolds, so the loss is not locally convex but satisfies PL",
        ],
    },
    {
        "id": "opt-mirror-descent",
        "type": "recall",
        "track": "optimization",
        "concept": "Online learning & mirror descent",
        "title": "Mirror descent, Bregman divergences and the simplex",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""What is mirror descent? Define the Bregman divergence, give the update, show that the negative-entropy mirror map on the simplex yields exponentiated gradient, and explain quantitatively why this beats projected gradient descent on the simplex in high dimension.""",
        "answer": r"""**Setup.** Pick a mirror map $\psi$ that is 1-strongly convex with respect to some norm $\|\cdot\|$. Its Bregman divergence is
$$D_\psi(x, y) = \psi(x) - \psi(y) - \nabla\psi(y)^\top(x - y).$$

**Update.** $x_{t+1} = \arg\min_{x\in C}\ \eta g_t^\top x + D_\psi(x, x_t)$. Equivalently: take a gradient step in the dual (mirror) space, $\nabla\psi(\tilde x) = \nabla\psi(x_t) - \eta g_t$, then Bregman-project $\tilde x$ back onto $C$. With $\psi = \tfrac12\|x\|_2^2$ this is projected GD.

**Entropy on the simplex.** With $\psi(x) = \sum_ix_i\log x_i$:
- $D_\psi = \mathrm{KL}(x\|y)$ and $\nabla\psi = 1 + \log x$.
- The update becomes $x_{t+1,i} \propto x_{t,i}e^{-\eta g_{t,i}}$: exponentiated gradient / Hedge. The KL projection is just normalization.

**Why it wins.** The regret bound is $\frac{R^2}{\eta} + \frac\eta2\sum_t\|g_t\|_*^2$, where $R^2 = \max D_\psi$ and $\|\cdot\|_*$ is the dual norm.
- **Entropy:** strongly convex w.r.t. $\|\cdot\|_1$ (Pinsker), so the dual norm is $\ell_\infty$ and $R^2 = \log n$. Regret $\le G_\infty\sqrt{2T\log n}$.
- **Euclidean:** $R^2 = O(1)$ but $\|g\|_2$ can be $\sqrt n\,G_\infty$. Regret $O(G_\infty\sqrt{nT})$.

That is an exponential improvement in the dimension dependence: $\sqrt{\log n}$ instead of $\sqrt n$. In general, match the geometry, choosing $\psi$ so that the gradients are small in the dual norm and the domain is small in $D_\psi$.

**Connections:**
- FTRL with the same regularizer gives identical iterates for linear losses.
- Natural gradient is a local version, using the Hessian of $\psi$ as the metric.
- Multiplicative weights, AdaBoost and DoReMi domain weighting are all mirror descent on a simplex.""",
        "key_points": [
            "Bregman divergence D_ψ(x,y) = ψ(x) − ψ(y) − ∇ψ(y)ᵀ(x − y)",
            "update: gradient step in the mirror space ∇ψ(x̃) = ∇ψ(x_t) − ηg_t, then Bregman projection (ψ = ½||x||² gives projected GD)",
            "negative entropy gives KL divergence and the multiplicative update x_i ∝ x_i exp(−ηg_i)",
            "regret G_∞√(2T log n) with entropy vs O(G_∞√(nT)) Euclidean: log n instead of n dependence",
            "choose ψ to match geometry: strong convexity w.r.t. ||·||₁ pairs with ℓ∞-bounded gradients",
        ],
    },
    {
        "id": "opt-ogd-regret",
        "type": "math",
        "track": "optimization",
        "concept": "Online learning & mirror descent",
        "title": "Online gradient descent: O(sqrt T) regret and online-to-batch",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Online convex optimization: at each round $t$ you pick $x_t \in K$ (diameter $D$), then observe a convex $f_t$ with $\|\nabla f_t\| \le G$. Define regret and derive the $O(\sqrt T)$ bound for projected online gradient descent. Which step size achieves it, what do you get under strong convexity, and how does a regret bound turn into a stochastic optimization guarantee?""",
        "answer": r"""**Regret.** $R_T = \sum_tf_t(x_t) - \min_{x\in K}\sum_tf_t(x)$.

**OGD:** $x_{t+1} = \Pi_K(x_t - \eta g_t)$.

**Derivation.**
1. Projection is nonexpansive, so $\|x_{t+1} - x^*\|^2 \le \|x_t - x^*\|^2 - 2\eta g_t^\top(x_t - x^*) + \eta^2G^2$.
2. Convexity gives $f_t(x_t) - f_t(x^*) \le g_t^\top(x_t - x^*) \le \frac{\|x_t - x^*\|^2 - \|x_{t+1} - x^*\|^2}{2\eta} + \frac{\eta G^2}2$.
3. Telescoping: $R_T \le \frac{D^2}{2\eta} + \frac{\eta G^2T}{2}$.
4. With $\eta = \frac{D}{G\sqrt T}$: $R_T \le DG\sqrt T$.

**Anytime version.** $\eta_t = \frac{D}{G\sqrt t}$ gives $R_T \le \tfrac32DG\sqrt T$ without knowing $T$. A matching $\Omega(DG\sqrt T)$ lower bound comes from random linear losses.

**Strong convexity.** If each $f_t$ is $\mu$-strongly convex, $\eta_t = \frac1{\mu t}$ gives $R_T \le \frac{G^2}{2\mu}(1 + \log T)$.

**Online-to-batch.** Let $f_t(x) = \ell(x; z_t)$ with $z_t$ iid and $F = \mathbb E\ell$. The average iterate $\bar x = \frac1T\sum_tx_t$ satisfies
$$\mathbb E F(\bar x) - F^* \le \frac{\mathbb E R_T}{T} = O\Big(\frac{DG}{\sqrt T}\Big).$$
That is exactly SGD's rate: SGD is OGD on sampled losses. The strongly convex bound similarly gives $O(\log T/T)$, and suffix or weighted averaging removes the log.

**Related methods:**
- AdaGrad: OGD with data-dependent per-coordinate steps.
- Hedge/EG: mirror descent, $O(\sqrt{T\log n})$ on the simplex.""",
        "key_points": [
            "regret R_T = Σ f_t(x_t) − min_x Σ f_t(x)",
            "nonexpansive projection + convexity give R_T ≤ D²/(2η) + ηG²T/2",
            "η = D/(G√T) gives R_T ≤ DG√T (anytime η_t = D/(G√t) gives (3/2)DG√T); Ω(√T) is unavoidable",
            "μ-strongly convex losses with η_t = 1/(μt) give O((G²/μ) log T) regret",
            "online-to-batch: averaged iterate has excess risk ≤ E[R_T]/T = O(1/√T), recovering SGD's rate",
        ],
    },
    {
        "id": "opt-fenchel-conjugate",
        "type": "math",
        "track": "optimization",
        "concept": "Convexity & smoothness",
        "title": "Convex conjugates and Fenchel duality",
        "difficulty": "hard",
        "priority": 2,
        "source": "https://www.stat.cmu.edu/~ryantibs/convexopt/homework/homework3.pdf",
        "prompt": r"""The convex conjugate is $f^*(y) = \sup_x\ y^\top x - f(x)$.

(a) Compute $f^*$ for $f(x) = \tfrac12\|x\|_2^2$, for a norm $f(x) = \|x\|$, and for log-sum-exp $f(x) = \log\sum_ie^{x_i}$.

(b) State the Fenchel-Young inequality, when it is tight, and what $f^{**}$ is.

(c) Derive the Fenchel dual of $\min_x f(x) + g(Ax)$, and say why it is useful.""",
        "answer": r"""**(a)**
- $\tfrac12\|x\|^2$: the sup is at $x = y$, so $f^* = \tfrac12\|y\|^2$ (self-conjugate).
- Norm: $\sup_x y^\top x - \|x\|$ is 0 if $\|y\|_* \le 1$ and $+\infty$ otherwise, so $f^*$ is the **indicator of the dual-norm unit ball** (e.g. $\ell_1 \leftrightarrow \ell_\infty$ ball).
- Log-sum-exp: stationarity gives $y = \mathrm{softmax}(x)$, so $y$ must lie in the simplex, and $f^*(y) = \sum_iy_i\log y_i$ on $\Delta$ ($+\infty$ elsewhere): the **negative entropy**. Conversely $\mathrm{LSE}(x) = \max_{p\in\Delta}p^\top x + H(p)$, the variational form behind softmax and log-partition functions.

**(b) Fenchel-Young:** $f(x) + f^*(y) \ge x^\top y$ for all $x, y$, with equality iff $y \in \partial f(x)$ (iff $x \in \partial f^*(y)$ for closed convex $f$). So $\nabla f^* = (\nabla f)^{-1}$: conjugation inverts gradient maps. $f^*$ is always convex and closed (a sup of affine functions), and $f^{**}$ is the closed convex hull of $f$, equal to $f$ iff $f$ is closed and convex. Also: $f$ is $\mu$-strongly convex iff $f^*$ is $1/\mu$-smooth.

**(c) Fenchel dual.** Write $\min_{x,z} f(x) + g(z)$ s.t. $Ax = z$, Lagrangian $f(x) + g(z) + y^\top(z - Ax)$. Minimizing over $x$ gives $-f^*(A^\top y)$; over $z$ gives $-g^*(-y)$. Dual: $\max_y\ -f^*(A^\top y) - g^*(-y)$ (equivalently $\max_u -f^*(-A^\top u) - g^*(u)$ with $u = -y$). Strong duality holds under a relative-interior (Slater-type) condition.

**Why useful:** the lasso dual becomes a projection onto $\{u : \|X^\top u\|_\infty \le \lambda\}$ (screening rules, duality-gap certificates); smooth duals of strongly convex primals enable dual (accelerated) gradient and SDCA; Moreau decomposition $v = \mathrm{prox}_f(v) + \mathrm{prox}_{f^*}(v)$; and variational forms of $f$-divergences (f-GAN) and of log-partition functions come straight from conjugates.""",
        "key_points": [
            "conjugate of ½||x||² is ½||y||²; conjugate of a norm is the indicator of the dual-norm unit ball",
            "conjugate of log-sum-exp is negative entropy on the simplex (LSE(x) = max_p pᵀx + H(p))",
            "Fenchel-Young f(x) + f*(y) ≥ xᵀy, tight iff y ∈ ∂f(x); ∇f* = (∇f)⁻¹",
            "f* is always convex; f** = f iff f is closed convex; μ-strongly convex f ⇔ (1/μ)-smooth f*",
            "Fenchel dual of min f(x) + g(Ax) is max −f*(Aᵀy) − g*(−y); used for lasso duals, gap certificates, SDCA, f-divergence variational forms",
        ],
        "links": [{"label": "CMU 10-725 Homework 3 (conjugates)", "url": "https://www.stat.cmu.edu/~ryantibs/convexopt/homework/homework3.pdf"}],
    },
    {
        "id": "opt-zeroth-order",
        "type": "recall",
        "track": "optimization",
        "concept": "Stochastic & adaptive methods",
        "title": "Zeroth-order optimization: two-point estimators, ES and MeZO",
        "difficulty": "hard",
        "priority": 2,
        "source": "https://arxiv.org/abs/2305.17333",
        "prompt": r"""You can only evaluate $f(x)$, not $\nabla f$ (black-box model, non-differentiable simulator, or no memory for backprop). Derive a gradient estimator from two function evaluations along a random direction. What does it estimate exactly, how does its variance scale with dimension $d$, and how does that change the iteration count versus SGD? How do evolution strategies and MeZO use it, and why can MeZO fine-tune billion-parameter LMs despite large $d$?""",
        "answer": r"""**Estimator.** With $u \sim \mathcal N(0, I_d)$ and smoothing $\mu > 0$:
$$\hat g = \frac{f(x + \mu u) - f(x - \mu u)}{2\mu}\,u .$$
It is an **unbiased** estimator of $\nabla f_\mu(x)$, the gradient of the Gaussian-smoothed $f_\mu(x) = \mathbb E_u f(x + \mu u)$ (Stein's identity), and $\nabla f_\mu \to \nabla f$ as $\mu \to 0$ with bias $O(\mu)$-$O(\mu^2)$ for smooth $f$. Antithetic ($\pm u$) pairs cancel the even-order terms and lower variance.

**Variance.** For small $\mu$, $\hat g \approx (u^\top\nabla f)u$, so $\mathbb E\|\hat g\|^2 \approx (d + 2)\|\nabla f\|^2$. Each step's useful signal is a 1-D projection, so the step size must shrink by $\sim d$, and iteration complexity is about **$d$ times** that of first-order methods (Nesterov & Spokoiny: e.g. $O(dL R^2/\epsilon)$ for smooth convex).

**Evolution strategies** (Salimans et al. 2017): average many antithetic perturbations in parallel, often with fitness rank-shaping; communication is only scalars and seeds, so it scales across thousands of CPUs and is robust to non-smooth, long-horizon rewards.

**MeZO** (Malladi et al. 2023): SPSA on LM fine-tuning with one perturbation per step. Regenerating $u$ from a random seed perturbs weights in place, so memory equals inference (no activations or optimizer state). Why it works despite $d \sim 10^9$: the slowdown is governed by the **effective rank** of the loss Hessian, not $d$; pretrained models fine-tuned with prompts have low local effective rank, so progress is much faster than the worst-case $d$ factor.

**Trade-offs:** many more steps than backprop; sensitive to $\mu$ and noise in $f$; useless when $f$ is cheap to differentiate. Good for black-box attacks, RL with non-differentiable dynamics, hardware loops, memory-bound fine-tuning.""",
        "key_points": [
            "two-point estimator (f(x+μu) − f(x−μu))/(2μ) · u with Gaussian u",
            "unbiased for the gradient of the Gaussian-smoothed function f_μ (bias O(μ) to f's gradient)",
            "E||ĝ||² ≈ (d+2)||∇f||², so iteration complexity is roughly d times first-order",
            "ES: many antithetic perturbations in parallel, only scalars/seeds communicated, robust to nonsmooth rewards",
            "MeZO: in-place perturbation via seeds gives inference-level memory; works because rate depends on Hessian effective rank, not d",
        ],
        "links": [
            {"label": "Malladi et al. 2023 (MeZO)", "url": "https://arxiv.org/abs/2305.17333"},
            {"label": "Salimans et al. 2017 (Evolution strategies)", "url": "https://arxiv.org/abs/1703.03864"},
        ],
    },
    {
        "id": "opt-minimax-games",
        "type": "recall",
        "track": "optimization",
        "concept": "Minimax & bilevel",
        "title": "Min-max optimization: saddle points, Danskin, and why GDA cycles",
        "difficulty": "hard",
        "priority": 2,
        "source": "https://arxiv.org/abs/1901.08511",
        "prompt": r"""GANs, adversarial training and Lagrangian methods are all min-max problems $\min_x\max_y f(x, y)$. What is a saddle point and when does one exist (state the minimax theorem)? How do you get a gradient of $\phi(x) = \max_y f(x, y)$ (Danskin), and what does adversarial training do with it? Why can simultaneous gradient descent-ascent fail even on convex-concave problems, and what fixes it?""",
        "answer": r"""**Saddle point.** $(x^*, y^*)$ with $f(x^*, y) \le f(x^*, y^*) \le f(x, y^*)$ for all $x, y$; then $\min_x\max_y f = \max_y\min_x f$. Weak duality $\max_y\min_x f \le \min_x\max_y f$ always holds.

**Minimax theorem** (von Neumann, Sion). If $f$ is convex in $x$, concave in $y$, and the sets are convex with one compact, the two values are equal. Lagrangian strong duality is the special case $f = L(x, \lambda)$.

**Danskin.** If $f(\cdot, y)$ is differentiable and the inner max is attained at a unique $y^*(x)$, then $\nabla\phi(x) = \nabla_xf(x, y^*(x))$: you do not differentiate through the argmax. With several maximizers, $\partial\phi$ is the convex hull of those gradients. **Adversarial training** (Madry et al.) uses exactly this: approximate $y^*$ (the perturbation) with a few PGD steps, then take a gradient step in $x$ at that point. It is only valid if the inner problem is solved well.

**Why GDA fails.** On $f = xy$ the joint field is a rotation; simultaneous GDA spirals outward with factor $\sqrt{1 + \eta^2}$ per step for any $\eta$. Convex-concave is not enough; you need strong convexity-concavity or a method that handles rotation. In nonconvex-nonconcave problems GDA can also converge to points that are not local min-max, and there may be no saddle point at all (local minimax, Jin et al. 2020, is the right notion).

**Fixes:**
- Extragradient / optimistic GDA (approximate proximal point): linear convergence on bilinear games.
- Two-timescale GDA: inner player much faster, approximating $\max_y$ (Danskin view).
- Averaging iterates: with decaying steps on bounded convex-concave problems the ergodic average converges at $O(1/\sqrt T)$ even when the last iterate cycles.
- Regularization: gradient penalties or consensus optimization in GANs, strongly concave inner terms (KL penalties).""",
        "key_points": [
            "saddle point: f(x*, y) ≤ f(x*, y*) ≤ f(x, y*); max-min ≤ min-max always (weak duality)",
            "minimax theorem (von Neumann/Sion): convex-concave with convex sets (one compact) gives equality",
            "Danskin: ∇φ(x) = ∇_x f(x, y*(x)) at the maximizer; adversarial training = PGD inner max then outer gradient",
            "simultaneous GDA on bilinear f = xy rotates and diverges (|z| grows by √(1+η²)) even though f is convex-concave",
            "fixes: extragradient/optimism (proximal-point approximation), two-timescale steps, iterate averaging, regularization",
        ],
        "links": [{"label": "Mokhtari et al. 2019", "url": "https://arxiv.org/abs/1901.08511"}],
    },
    {
        "id": "opt-implicit-differentiation",
        "type": "math",
        "track": "optimization",
        "concept": "Minimax & bilevel",
        "title": "Differentiate through an argmin with the implicit function theorem",
        "difficulty": "hard",
        "priority": 3,
        "source": "https://implicit-layers-tutorial.org/implicit_functions/",
        "prompt": r"""Bilevel problem: $w^*(\lambda) = \arg\min_w g(w, \lambda)$ (training) and you want $\frac{d}{d\lambda}F(w^*(\lambda))$ (validation loss) to tune $\lambda$.

(a) Using $\nabla_wg(w^*(\lambda), \lambda) = 0$, derive $\frac{dw^*}{d\lambda}$ and the hypergradient. How do you compute it with one linear solve instead of forming a Jacobian?

(b) Apply it to ridge regression $g = \tfrac12\|Xw - y\|^2 + \tfrac\lambda2\|w\|^2$.

(c) Compare with unrolling the inner optimizer. Where else is this trick used?""",
        "answer": r"""**(a)** Differentiate the optimality condition in $\lambda$:
$$\nabla^2_{ww}g\,\frac{dw^*}{d\lambda} + \nabla^2_{w\lambda}g = 0\ \Rightarrow\ \frac{dw^*}{d\lambda} = -\big[\nabla^2_{ww}g\big]^{-1}\nabla^2_{w\lambda}g,$$
valid when the Hessian is invertible at $w^*$ (implicit function theorem). The hypergradient is
$$\frac{dF}{d\lambda} = -\nabla_wF^\top\big[\nabla^2_{ww}g\big]^{-1}\nabla^2_{w\lambda}g\ \ (+\ \partial_\lambda F\ \text{if } F \text{ depends on } \lambda).$$
**Adjoint trick:** solve $H v = \nabla_wF$ once (CG with Hessian-vector products), then $dF/d\lambda = -v^\top\nabla^2_{w\lambda}g$. One solve serves any number of hyperparameters; you never form $dw^*/d\lambda$.

**(b) Ridge.** $\nabla_wg = X^\top(Xw - y) + \lambda w$, $H = X^\top X + \lambda I$, $\nabla^2_{w\lambda}g = w$. So
$$\frac{dw^*}{d\lambda} = -(X^\top X + \lambda I)^{-1}w^*,$$
which matches differentiating the closed form $w^* = (X^\top X + \lambda I)^{-1}X^\top y$ directly ($dA^{-1} = -A^{-1}\,dA\,A^{-1}$).

**(c) Unrolling** backpropagates through $T$ optimizer steps: exact for the truncated procedure, but memory $O(T)$ and gradients that can explode or vanish over long horizons; truncation biases them. **Implicit** differentiation uses only the solution: $O(1)$ memory in $T$, independent of the solver, but it assumes the inner problem is solved accurately and the Hessian is well-conditioned; approximate inverses use CG or a truncated Neumann series $\sum_k(I - \eta H)^k$ (Lorraine et al. 2020, millions of hyperparameters).

**Uses:** hyperparameter optimization, implicit MAML, deep equilibrium models (differentiate the fixed point $z = f(z, x)$ via $(I - \partial_zf)^{-1}$), OptNet/differentiable convex layers (differentiate the KKT system), and influence functions ($-H^{-1}\nabla\ell$).""",
        "key_points": [
            "differentiate ∇_w g(w*(λ), λ) = 0: dw*/dλ = −[∇²_ww g]⁻¹ ∇²_wλ g (needs invertible Hessian)",
            "hypergradient via one adjoint solve H v = ∇_w F (CG with Hessian-vector products), then −vᵀ∇²_wλ g",
            "ridge: dw*/dλ = −(XᵀX + λI)⁻¹ w*, consistent with differentiating the closed form",
            "unrolling costs O(T) memory and can explode/vanish; implicit needs only the solution but assumes accurate inner solve",
            "used in hyperparameter optimization (Neumann approximation), iMAML, DEQs, OptNet, influence functions",
        ],
        "links": [
            {"label": "Deep Implicit Layers tutorial, ch. 2", "url": "https://implicit-layers-tutorial.org/implicit_functions/"},
            {"label": "Lorraine et al. 2019 (implicit hyperparameter gradients)", "url": "https://arxiv.org/abs/1911.02590"},
        ],
    },
    # ------------------------------------------------------------------ puzzles
    {
        "id": "opt-puzzle-optimal-step-rate",
        "type": "puzzle",
        "track": "optimization",
        "concept": "Gradient descent & rates",
        "title": "Best constant step on eigenvalues {2, 18}: contraction factor",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Gradient descent with a constant step $\eta$ on $f(x) = \tfrac12x^\top Ax$, where $A$ has eigenvalues exactly $\{2, 18\}$. With the step $\eta$ that minimizes the worst-case per-step contraction of $\|x - x^*\|$, what is that contraction factor?""",
        "final_answer": "0.8",
        "accept": ["0.8", "4/5"],
        "answer_tol": 1e-9,
        "answer": r"""**Per-eigendirection factor.** Each direction scales by $|1 - \eta\lambda|$, so the worst-case factor is $\max(|1 - 2\eta|, |1 - 18\eta|)$.

**Balance the two ends.** The max is minimized when $1 - 2\eta = 18\eta - 1$, i.e.
$$\eta^* = \frac{2}{\mu + L} = \frac{2}{20} = 0.1.$$

**Contraction.** $\rho^* = |1 - 0.2| = |1 - 1.8| = 0.8 = \frac{L - \mu}{L + \mu} = \frac{\kappa - 1}{\kappa + 1}$, with $\kappa = 9$.

**Comparison.** The step $1/L$ would give only $1 - 1/9 \approx 0.889$. Heavy ball with Polyak's tuning gets $\frac{\sqrt\kappa - 1}{\sqrt\kappa + 1} = 0.5$.""",
    },
    {
        "id": "opt-puzzle-heavy-ball-rate",
        "type": "puzzle",
        "track": "optimization",
        "concept": "Momentum & acceleration",
        "title": "Polyak heavy-ball rate on eigenvalues {2, 18}",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Same quadratic as before: $A$ has eigenvalues $\{2, 18\}$. Run Polyak's heavy ball $x_{k+1} = x_k - \alpha Ax_k + \beta(x_k - x_{k-1})$ with the classical optimal parameters $\alpha = 4/(\sqrt L + \sqrt\mu)^2$ and $\beta = \big(\frac{\sqrt L - \sqrt\mu}{\sqrt L + \sqrt\mu}\big)^2$. What is the asymptotic per-step contraction factor (the spectral radius of the iteration)?""",
        "final_answer": "0.5",
        "accept": ["0.5", "1/2"],
        "answer_tol": 1e-9,
        "answer": r"""**Parameters.** $\sqrt L = 3\sqrt2$ and $\sqrt\mu = \sqrt2$, so $\alpha = 4/(4\sqrt2)^2 = 4/32 = 0.125$ and $\beta = (2\sqrt2/4\sqrt2)^2 = 0.25$.

**Iteration matrix.** For each eigenvalue $\lambda$, the 2×2 iteration matrix has characteristic polynomial $z^2 - (1 + \beta - \alpha\lambda)z + \beta$.
- $\lambda = 2$: $1.25 - 0.25 = 1$, so $z^2 - z + 0.25 = (z - 0.5)^2$.
- $\lambda = 18$: $1.25 - 2.25 = -1$, so $(z + 0.5)^2$.

**Spectral radius.** $\sqrt\beta = 0.5 = \frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}$ with $\kappa = 9$.

**Comparison.** Plain GD with its optimal step gets only 0.8. To shrink the error by $10^6$, GD needs about 62 steps and heavy ball about 20. The roots are double roots, so there is an extra polynomial factor $k\cdot0.5^k$ that does not change the asymptotic rate.""",
    },
    {
        "id": "opt-puzzle-agd-iterations",
        "type": "puzzle",
        "track": "optimization",
        "concept": "Momentum & acceleration",
        "title": "Iterations for Nesterov's bound to reach 0.01",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""$f$ is convex and $L$-smooth with $L = 10$, and $\|x_0 - x^*\| = 1$. Nesterov's accelerated gradient guarantees
$$f(x_k) - f^* \le \frac{2L\|x_0 - x^*\|^2}{(k+1)^2}.$$
What is the smallest $k$ for which this bound guarantees $f(x_k) - f^* \le 0.01$? (For comparison, GD's bound $L\|x_0 - x^*\|^2/(2k)$ needs $k = 500$.)""",
        "final_answer": "44",
        "accept": ["44"],
        "answer_tol": 0.5,
        "answer": r"""**Condition.** We need $\frac{20}{(k+1)^2} \le 0.01$, i.e. $(k+1)^2 \ge 2000$, i.e. $k + 1 \ge 44.72$.

**Check.**
- $k = 43$: $20/44^2 = 0.01033$, which fails.
- $k = 44$: $20/45^2 = 0.00988$, which passes.

So $k = $ **44**.

**Comparison.** GD needs $10/(2k) \le 0.01$, i.e. $k \ge 500$. In general accelerated methods need $O(\sqrt{LR^2/\epsilon})$ iterations versus $O(LR^2/\epsilon)$, and the gap widens as $\epsilon$ shrinks.""",
    },
    {
        "id": "opt-puzzle-barrier-centering",
        "type": "puzzle",
        "track": "optimization",
        "concept": "Projection & constraints",
        "title": "Barrier method: how many outer updates for a 1e-6 gap?",
        "difficulty": "medium",
        "priority": 1,
        "prompt": r"""A log-barrier method for a convex problem with $m = 50$ inequality constraints centers exactly at barrier parameters $t_k = 10^k$, for $k = 0, 1, 2, \dots$. Each center $x^*(t)$ comes with a dual-feasible point whose duality gap is exactly $m/t$. What is the smallest $k$ whose center is guaranteed to be within $10^{-6}$ of optimal?""",
        "final_answer": "8",
        "accept": ["8"],
        "answer_tol": 0.5,
        "answer": r"""**Why the gap is $m/t$.** On the central path, $\lambda_i = -1/(t f_i(x^*(t)))$ is dual feasible, and $g(\lambda) = f_0(x^*(t)) - m/t$. So the suboptimality is at most $m/t$.

**Solve.** We need $50/10^k \le 10^{-6}$, i.e. $10^k \ge 5\times10^7$, i.e. $k \ge 7.7$.
- $k = 7$: gap $5\times10^{-6}$, which fails.
- $k = 8$: gap $5\times10^{-7}$, which passes.

So $k = $ **8**, i.e. 9 centerings counting $k = 0$.

**General count.** The number of outer iterations is $\lceil\log(m/(t_0\epsilon))/\log\mu\rceil$ for growth factor $\mu$. Each centering takes a handful of Newton steps when warm-started.""",
    },
    {
        "id": "opt-puzzle-sgd-noise-floor",
        "type": "puzzle",
        "track": "optimization",
        "concept": "Stochastic & adaptive methods",
        "title": "Stationary variance of constant-step SGD",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""SGD on $f(x) = \tfrac\mu2x^2$ with noisy gradients $\mu x_t + \xi_t$, where the $\xi_t$ are iid with mean 0 and variance $\sigma^2$:
$$x_{t+1} = x_t - \eta(\mu x_t + \xi_t).$$
With $\eta = 0.1$, $\mu = 1$ and $\sigma^2 = 1$, what is $\lim_{t\to\infty}\mathbb E[x_t^2]$?""",
        "final_answer": "1/19",
        "accept": ["1/19", "0.0526", "0.05263", "0.052631"],
        "answer_tol": 1e-4,
        "answer": r"""**Recursion.** Write $x_{t+1} = (1 - \eta\mu)x_t - \eta\xi_t$, with $\xi_t$ independent of $x_t$. Then
$$\mathbb E x_{t+1}^2 = (1 - \eta\mu)^2\,\mathbb E x_t^2 + \eta^2\sigma^2.$$

**Fixed point.**
$$\mathbb E x_\infty^2 = \frac{\eta^2\sigma^2}{1 - (1 - \eta\mu)^2} = \frac{\eta\sigma^2}{\mu(2 - \eta\mu)} = \frac{0.1}{1.9} = \frac1{19} \approx 0.0526.$$

**Interpretation.** The plateau is proportional to $\eta$ (about $\eta\sigma^2/(2\mu)$ for small $\eta$). The excess loss $\frac\mu2\mathbb E x^2 = 1/38$ never goes to 0 with a constant step. Halving $\eta$ roughly halves the floor, which is why step decay, or the LR cooldown in WSD schedules, produces a sudden loss drop. Driving it to 0 needs $\eta_t \to 0$ or iterate averaging.""",
    },
    {
        "id": "opt-puzzle-newton-divergence",
        "type": "puzzle",
        "track": "optimization",
        "concept": "Newton, quasi-Newton & CG",
        "title": "When does pure Newton diverge on log(e^x + e^-x)?",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://web.stanford.edu/~boyd/cvxbook/",
        "prompt": r"""Minimize the smooth, strictly convex $f(x) = \log(e^x + e^{-x})$ (minimizer $x^* = 0$) with **pure** Newton's method, step size 1 and no line search. Pure Newton converges to 0 exactly when $|x_0| < c$ and fails for $|x_0| > c$. Find $c$ to three decimal places.""",
        "final_answer": "1.089",
        "accept": ["1.089", "1.0887", "1.08866"],
        "answer_tol": 0.001,
        "answer": r"""**Newton map.** $f'(x) = \tanh x$ and $f''(x) = 1/\cosh^2x$, so
$$x^+ = x - \frac{f'(x)}{f''(x)} = x - \sinh x\cosh x = x - \tfrac12\sinh 2x .$$

**Threshold.** The map is odd, and $|x^+| < |x|$ iff $\tfrac12\sinh 2|x| - |x| < |x|$, i.e. $\sinh 2|x| < 4|x|$. With $u = 2|x|$ this is $\sinh u < 2u$, which holds for $0 < u < u^* \approx 2.17732$. So $c = u^*/2 \approx$ **1.0887**.
- For $|x_0| < c$, $|x_k|$ decreases monotonically and near 0 $x^+ \approx -\tfrac23x^3$ (even faster than quadratic, because $f'''(0) = 0$).
- At $|x_0| = c$ the iterates flip between $\pm c$ forever.
- For $|x_0| > c$, $|x_k|$ grows (e.g. $x_0 = 1.1$: $-1.129, 1.234, -1.695, \dots$) and explodes.

**Lesson.** Newton's quadratic convergence is only local. Here $f''$ decays like $4e^{-2|x|}$, so far from 0 the quadratic model is far too flat and the step overshoots. Damped Newton (backtracking) converges globally on strongly convex functions with Lipschitz Hessian, and for self-concordant functions the damped phase takes at most $(f(x_0) - f^*)/\gamma$ steps before the pure phase.""",
        "links": [{"label": "Boyd & Vandenberghe, Ch. 9 (pure Newton exercise)", "url": "https://web.stanford.edu/~boyd/cvxbook/"}],
    },
]
