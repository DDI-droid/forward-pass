# Forward Pass content: track "math" (linear algebra, matrix calculus, optimization).

_RAISES = r"""
def raises(fn, exc=Exception):
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False
"""

_SRC_18065 = "https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/pages/assignments/"

ITEMS = [
    # ------------------------------------------------------------------ code
    {
        "id": "math-matmul-loops",
        "type": "code",
        "track": "math",
        "concept": "Matrix basics",
        "title": "Matrix multiply by hand",
        "difficulty": "easy",
        "priority": 1,
        "prompt": r"""Implement `matmul(A, B)` with explicit Python loops. Do **not** use `@`, `np.dot`, `np.matmul`, `np.einsum` or `np.tensordot`.

- `A`: array-like of shape `(m, k)`.
- `B`: array-like of shape `(k, n)`, **or** 1-D of shape `(k,)` (matrix-vector product).
- Return a float `np.ndarray` of shape `(m, n)`, or `(m,)` when `B` is 1-D.
- Raise `ValueError` if the inner dimensions differ.

$$C_{ij} = \sum_{p=1}^{k} A_{ip} B_{pj}$$

**Example**
```
matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]])  ->  array([[19., 22.], [43., 50.]])
matmul([[1, 2, 3]], [1, 0, -1])             ->  array([-2.])
```""",
        "starter": "def matmul(A, B):\n    import numpy as np\n    pass\n",
        "solution": r"""def matmul(A, B):
    import numpy as np
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    vec = B.ndim == 1
    if vec:
        B = B[:, None]
    m, k = A.shape
    k2, n = B.shape
    if k != k2:
        raise ValueError("inner dimensions differ")
    C = np.zeros((m, n))
    for i in range(m):
        for p in range(k):          # i-p-j order: inner loop streams a row of B
            a = A[i, p]
            for j in range(n):
                C[i, j] += a * B[p, j]
    return C[:, 0] if vec else C
""",
        "setup": _RAISES,
        "tests": [
            {"call": "matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]])", "expect": "np.array([[19., 22.], [43., 50.]])"},
            {"call": "matmul([[1, 2, 3]], [1, 0, -1])", "expect": "np.array([-2.])"},
            {"call": "matmul(np.arange(6).reshape(2, 3), np.arange(12).reshape(3, 4))",
             "expect": "np.arange(6).reshape(2, 3) @ np.arange(12).reshape(3, 4)", "hidden": True},
            {"call": "raises(lambda: matmul(np.ones((2, 3)), np.ones((2, 3))), ValueError)", "expect": "True", "hidden": True},
            {"call": "(lambda A, B: (matmul(A, B), A @ B))(np.random.randn(5, 7), np.random.randn(7, 3))",
             "check": "out[0].shape == (5, 3) and np.allclose(out[0], out[1])", "hidden": True},
            {"call": "matmul(np.eye(3), np.array([4., 5., 6.]))", "expect": "np.array([4., 5., 6.])", "hidden": True},
        ],
        "answer": r"""Triple loop, $mnk$ multiply-adds ($2mnk$ FLOPs). Loop order matters for cache: with row-major storage the `i-p-j` order makes the inner loop walk a contiguous row of `B` and of `C`; `i-j-p` strides down a column of `B`. Real BLAS tiles the matrices into blocks that fit in L1/L2/registers and uses SIMD FMAs, reaching near-peak FLOPs.

Arithmetic intensity is the interview point: matmul does $O(n^3)$ work on $O(n^2)$ data, so it is compute-bound; matrix-vector does $O(n^2)$ work on $O(n^2)$ data, so it is memory-bandwidth-bound. That is why LLM prefill (matmul) saturates compute while batch-1 decode (matvec against the weights) is bandwidth-bound, and why batching decode requests helps.

Strassen is $O(n^{2.81})$ but rarely used: worse constants, extra memory, weaker numerical stability.""",
    },
    {
        "id": "math-inverse-gauss-jordan",
        "type": "code",
        "track": "math",
        "concept": "Linear systems",
        "title": "Gauss-Jordan inverse with singularity detection",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `inverse(A, eps=1e-10)` using Gauss-Jordan elimination on the augmented matrix $[A \mid I]$ with partial pivoting. No `np.linalg`.

- `A`: array-like `(n, n)`. Return the inverse as a float `np.ndarray (n, n)`.
- Return `None` if `A` is (numerically) singular: when the largest available pivot in a column satisfies $|\text{pivot}| \le \varepsilon \cdot \max(1, \max_{ij}|A_{ij}|)$.

**Example**
```
inverse([[4, 7], [2, 6]])  ->  array([[ 0.6, -0.7], [-0.2,  0.4]])
inverse([[1, 2], [2, 4]])  ->  None
```""",
        "starter": "def inverse(A, eps=1e-10):\n    import numpy as np\n    pass\n",
        "solution": r"""def inverse(A, eps=1e-10):
    import numpy as np
    A = np.array(A, dtype=float)
    n = A.shape[0]
    M = np.hstack([A, np.eye(n)])
    thresh = eps * max(1.0, float(np.abs(A).max()))
    for c in range(n):
        p = c + int(np.argmax(np.abs(M[c:, c])))
        if abs(M[p, c]) <= thresh:
            return None
        if p != c:
            M[[c, p]] = M[[p, c]]
        M[c] /= M[c, c]
        for r in range(n):
            if r != c:
                M[r] -= M[r, c] * M[c]
    return M[:, n:]
""",
        "tests": [
            {"call": "inverse([[4, 7], [2, 6]])", "expect": "np.array([[0.6, -0.7], [-0.2, 0.4]])", "tol": 1e-9},
            {"call": "inverse([[1, 2], [2, 4]])", "expect": "None"},
            {"call": "inverse([[0, 1], [1, 0]])", "expect": "np.array([[0., 1.], [1., 0.]])", "hidden": True},
            {"call": "inverse([[1, 2, 3], [4, 5, 6], [7, 8, 9]])", "expect": "None", "hidden": True},
            {"call": "(lambda A: (A, inverse(A)))(np.random.randn(6, 6) + 6 * np.eye(6))",
             "check": "out[1] is not None and np.allclose(out[1] @ out[0], np.eye(6), atol=1e-9)", "hidden": True},
            {"call": "inverse([[2.0]])", "expect": "np.array([[0.5]])", "hidden": True},
        ],
        "answer": r"""Augment $[A\mid I]$, and for each column pick the largest pivot, swap it up, scale the row so the pivot is 1, and eliminate that column from **every other** row (above and below). When the left block is $I$, the right block is $A^{-1}$. Cost $\approx 2n^3$ FLOPs.

Pitfalls:
- Without pivoting, `[[0,1],[1,0]]` fails, and tiny pivots blow up round-off.
- An absolute threshold is scale-dependent; use one relative to $\|A\|$. Even then, pivot size is only a heuristic for rank; the robust test is the smallest singular value / condition number.
- `[[1,2,3],[4,5,6],[7,8,9]]` produces a last pivot around $10^{-16}$, not exactly 0, so an `== 0` check misses it.

In practice you almost never form $A^{-1}$: to compute $A^{-1}b$, factor once ($LU$ or Cholesky) and solve. It is cheaper (about $\tfrac23 n^3$ to factor, then $O(n^2)$ per right-hand side) and more accurate.""",
    },
    {
        "id": "math-lu-solve",
        "type": "code",
        "track": "math",
        "concept": "Linear systems",
        "title": "Solve Ax = b with PA = LU",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `lu_solve(A, b)`: factor $PA = LU$ with partial pivoting, then solve $Ly = Pb$ (forward substitution) and $Ux = y$ (back substitution). No `np.linalg`.

- `A`: `(n, n)` nonsingular; `b`: `(n,)` or `(n, k)` (several right-hand sides).
- Return `x` with the same shape as `b`, as floats.
- If an exact zero pivot appears (singular `A`), raise `np.linalg.LinAlgError`.

**Example**
```
lu_solve([[2, 1], [1, 3]], [3, 5])  ->  array([0.8, 1.4])
lu_solve([[0, 2], [3, 1]], [4, 5])  ->  array([1., 2.])    # zero in the corner
```
A hidden test uses `A = [[1e-20, 1], [1, 1]]`: it has an exact answer near `[1, 1]` that elimination **without** pivoting gets badly wrong.""",
        "starter": "def lu_solve(A, b):\n    import numpy as np\n    pass\n",
        "solution": r"""def lu_solve(A, b):
    import numpy as np
    LU = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = LU.shape[0]
    perm = np.arange(n)
    for c in range(n):
        p = c + int(np.argmax(np.abs(LU[c:, c])))
        if LU[p, c] == 0.0:
            raise np.linalg.LinAlgError("singular matrix")
        if p != c:
            LU[[c, p]] = LU[[p, c]]
            perm[[c, p]] = perm[[p, c]]
        LU[c + 1:, c] /= LU[c, c]                       # multipliers = column of L
        LU[c + 1:, c + 1:] -= np.outer(LU[c + 1:, c], LU[c, c + 1:])
    y = b[perm].copy()
    for i in range(n):                                  # L y = P b, unit diagonal
        y[i] = y[i] - LU[i, :i] @ y[:i]
    x = y
    for i in range(n - 1, -1, -1):                      # U x = y
        x[i] = (x[i] - LU[i, i + 1:] @ x[i + 1:]) / LU[i, i]
    return x
""",
        "setup": _RAISES,
        "tests": [
            {"call": "lu_solve([[2, 1], [1, 3]], [3, 5])", "expect": "np.array([0.8, 1.4])", "tol": 1e-9},
            {"call": "lu_solve([[0, 2], [3, 1]], [4, 5])", "expect": "np.array([1., 2.])", "tol": 1e-9},
            {"call": "lu_solve([[1e-20, 1], [1, 1]], [1, 2])", "expect": "np.array([1., 1.])", "tol": 1e-9, "hidden": True},
            {"call": "(lambda A, B: (A, B, lu_solve(A, B)))(np.random.randn(5, 5) + 5 * np.eye(5), np.random.randn(5, 3))",
             "check": "out[2].shape == (5, 3) and np.allclose(out[0] @ out[2], out[1])", "hidden": True},
            {"call": "raises(lambda: lu_solve([[1, 2], [2, 4]], [1, 1]), np.linalg.LinAlgError)", "expect": "True", "hidden": True},
            {"call": "(lambda A, b: (A, b, lu_solve(A, b)))(np.random.randn(8, 8), np.random.randn(8))",
             "check": "np.allclose(out[0] @ out[2], out[1], atol=1e-8)", "hidden": True},
        ],
        "answer": r"""Elimination stores the multipliers in the strict lower triangle (that is $L$, unit diagonal) and leaves $U$ in the upper triangle; record the row permutation. Then two triangular solves, $O(n^2)$ each. Factoring is $\tfrac23 n^3$ and is reused for every right-hand side, which is why "factor once, solve many" beats forming $A^{-1}$.

Why pivot: with $A = \begin{bmatrix}10^{-20} & 1\\ 1 & 1\end{bmatrix}$ the multiplier is $10^{20}$, $U_{22} = 1 - 10^{20}$ rounds to $-10^{20}$, the solve gives $x_2 = 1$ exactly and then $x_1 = (1 - x_2)/10^{-20} = 0$ instead of $\approx 1$. Swapping rows keeps all multipliers $|l_{ij}| \le 1$, which makes the algorithm backward stable in practice (growth factor can be $2^{n-1}$ in contrived cases, essentially never seen).

The determinant comes for free: $\det A = (-1)^{\#\text{swaps}}\prod_iU_{ii}$, in $\tfrac23n^3$ FLOPs (cofactor expansion is $O(n!)$). A product of $n$ pivots overflows or underflows quickly, so use `slogdet` ($\sum_i\log|U_{ii}|$ plus a sign). Gaussian and GP log-likelihoods, and $\log|\det J|$ in normalizing flows, all work in log space. $\det$ is also a poor test for near-singularity: $\det(0.1I_{100}) = 10^{-100}$ for a perfectly conditioned matrix. Use singular values or the condition number instead.

Related: SPD matrices use Cholesky ($\tfrac13 n^3$, no pivoting); least squares uses QR rather than the normal equations, which square the condition number.""",
    },
    {
        "id": "math-cholesky-pd",
        "type": "code",
        "track": "math",
        "concept": "Decompositions",
        "title": "Cholesky factorization as a PD test",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `cholesky(A, eps=1e-12)` returning lower-triangular `L` with $LL^\top = A$ and positive diagonal, or `None` if `A` is not symmetric positive definite. No `np.linalg`.

- `A`: array-like `(n, n)`. If `A` is not symmetric (`np.allclose(A, A.T)` fails), return `None`.
- Column by column: $L_{jj} = \sqrt{A_{jj} - \sum_{k<j} L_{jk}^2}$, and $L_{ij} = \big(A_{ij} - \sum_{k<j} L_{ik}L_{jk}\big)/L_{jj}$ for $i > j$.
- If the quantity under the square root is `<= eps`, return `None` (not strictly PD).

**Example**
```
cholesky([[4, 2], [2, 3]])  ->  array([[2., 0.], [1., 1.41421356]])
cholesky([[1, 2], [2, 1]])  ->  None      # eigenvalues 3 and -1
```""",
        "starter": "def cholesky(A, eps=1e-12):\n    import numpy as np\n    pass\n",
        "solution": r"""def cholesky(A, eps=1e-12):
    import numpy as np
    A = np.array(A, dtype=float)
    n = A.shape[0]
    if not np.allclose(A, A.T):
        return None
    L = np.zeros_like(A)
    for j in range(n):
        d = A[j, j] - L[j, :j] @ L[j, :j]
        if d <= eps:
            return None
        L[j, j] = np.sqrt(d)
        L[j + 1:, j] = (A[j + 1:, j] - L[j + 1:, :j] @ L[j, :j]) / L[j, j]
    return L
""",
        "tests": [
            {"call": "cholesky([[4, 2], [2, 3]])", "expect": "np.array([[2., 0.], [1., np.sqrt(2.)]])", "tol": 1e-9},
            {"call": "cholesky([[1, 2], [2, 1]])", "expect": "None"},
            {"call": "cholesky([[1, 1], [1, 1]])", "expect": "None", "hidden": True},
            {"call": "cholesky([[2, 1], [0, 2]])", "expect": "None", "hidden": True},
            {"call": "(lambda B: (lambda A: (cholesky(A), np.linalg.cholesky(A)))(B @ B.T + 5 * np.eye(5)))(np.random.randn(5, 5))",
             "check": "out[0] is not None and np.allclose(out[0], out[1])", "hidden": True},
            {"call": "cholesky([[9.0]])", "expect": "np.array([[3.0]])", "hidden": True},
        ],
        "answer": r"""Cholesky is LU specialised to SPD matrices: $\tfrac13 n^3$ FLOPs (half of LU), no pivoting needed, and it succeeds **iff** $A$ is symmetric positive definite, so it is the cheapest PD test (much cheaper than an eigendecomposition). A non-positive pivot means some leading principal minor is $\le 0$.

Where it shows up:
- Sampling $x \sim \mathcal N(\mu, \Sigma)$: $x = \mu + Lz$, $z \sim \mathcal N(0, I)$.
- GP / Gaussian likelihoods: $\log\det\Sigma = 2\sum_i \log L_{ii}$ and $\Sigma^{-1}y$ via two triangular solves.
- Covariances that are PSD on paper but fail numerically: add jitter $\epsilon I$ (e.g. $10^{-6}$) to the diagonal.
- Second-order optimizers (Shampoo, K-FAC, natural gradient) solve with damped curvature matrices via Cholesky.

The `[[1,1],[1,1]]` case is PSD but singular: the second pivot is exactly 0, so it is rejected as not *strictly* PD.""",
    },
    {
        "id": "math-power-iteration",
        "type": "code",
        "track": "math",
        "concept": "Eigen & SVD",
        "title": "Power iteration for the dominant eigenpair",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `power_iteration(A, num_iters=1000, tol=1e-10)` for a real **symmetric** matrix whose eigenvalue of largest magnitude is unique.

- Start from $v_0 = \mathbf 1/\sqrt n$. Repeat $w = Av$, normalize to unit length.
- **Sign-normalize** every iterate so its largest-magnitude entry is positive (otherwise $v$ can flip sign each step when $\lambda < 0$).
- Stop when $\|v_{t+1} - v_t\| < $ `tol` or after `num_iters` steps.
- Return `(lam, v)`: `lam` is the Rayleigh quotient $v^\top A v$ (a float, may be negative), `v` the unit-norm, sign-normalized eigenvector.

**Example**
```
power_iteration(np.array([[2., 1.], [1., 2.]]))  ->  (3.0, array([0.70710678, 0.70710678]))
power_iteration(np.diag([1., -4.]))            ->  (-4.0, array([0., 1.]))
```""",
        "starter": "def power_iteration(A, num_iters=1000, tol=1e-10):\n    import numpy as np\n    pass\n",
        "solution": r"""def power_iteration(A, num_iters=1000, tol=1e-10):
    import numpy as np
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    v = np.ones(n) / np.sqrt(n)
    for _ in range(num_iters):
        w = A @ v
        nrm = np.linalg.norm(w)
        if nrm == 0:
            return 0.0, v
        w = w / nrm
        if w[np.argmax(np.abs(w))] < 0:
            w = -w
        done = np.linalg.norm(w - v) < tol
        v = w
        if done:
            break
    return float(v @ A @ v), v
""",
        "setup": r"""
def sym_with_eigs(eigs, seed=1):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((len(eigs), len(eigs))))
    return Q @ np.diag(eigs) @ Q.T
""",
        "tests": [
            {"call": "power_iteration(np.array([[2., 1.], [1., 2.]]))", "expect": "(3.0, np.array([1., 1.]) / np.sqrt(2))", "tol": 1e-6},
            {"call": "power_iteration(np.diag([1., 5., 2.]))", "check": "abs(out[0] - 5) < 1e-8 and np.allclose(out[1], [0, 1, 0], atol=1e-6)"},
            {"call": "power_iteration(np.diag([1., -4.]))", "check": "abs(out[0] + 4) < 1e-8 and np.allclose(out[1], [0, 1], atol=1e-6)", "hidden": True},
            {"call": "(lambda A: (A, power_iteration(A)))(sym_with_eigs([10., 5., 3., 2., 1., 0.5]))",
             "check": "abs(out[1][0] - 10) < 1e-8 and abs(np.linalg.norm(out[1][1]) - 1) < 1e-9 and np.linalg.norm(out[0] @ out[1][1] - out[1][0] * out[1][1]) < 1e-6 and out[1][1][np.argmax(np.abs(out[1][1]))] > 0",
             "hidden": True},
            {"call": "(lambda A: (A, power_iteration(A)))(sym_with_eigs([-7., 3., 2., 1.], seed=4))",
             "check": "abs(out[1][0] + 7) < 1e-8 and np.linalg.norm(out[0] @ out[1][1] + 7 * out[1][1]) < 1e-6", "hidden": True},
        ],
        "answer": r"""Write $v_0 = \sum_i c_i u_i$. Then $A^t v_0 = \sum_i c_i \lambda_i^t u_i$, and after normalizing the error relative to $u_1$ decays like $|\lambda_2/\lambda_1|^t$. For symmetric $A$ the Rayleigh quotient error is the square of the vector error, so $\lambda$ converges twice as fast. Use the Rayleigh quotient, not $\|Av\|$, which loses the sign of a negative dominant eigenvalue.

Failure modes: $c_1 = 0$ (start orthogonal to $u_1$; round-off usually rescues it); $|\lambda_1| = |\lambda_2|$ (e.g. $\pm\lambda$) gives no convergence; a small gap makes it slow.

Extensions: deflation or block/subspace (orthogonal) iteration for top-$k$; Lanczos / Krylov methods for speed; inverse iteration $(A - \sigma I)^{-1}$ for eigenvalues near a shift $\sigma$.

ML uses: one power-iteration step per training step estimates $\sigma_{\max}(W)$ for spectral normalization (applied to $W^\top W$); PageRank is power iteration on a stochastic matrix; top principal component; estimating Hessian sharpness via Hessian-vector products.""",
    },
    {
        "id": "math-qr-mgs",
        "type": "code",
        "track": "math",
        "concept": "Decompositions",
        "title": "QR via modified Gram-Schmidt",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `qr_mgs(A)` returning `(Q, R)` with $A = QR$, using **modified** Gram-Schmidt.

- `A`: array-like `(m, n)` with `m >= n` and full column rank.
- `Q`: `(m, n)` with orthonormal columns. `R`: `(n, n)` upper triangular with **positive** diagonal (this makes the factorization unique).
- Modified GS: after normalizing column $j$ into $q_j$, immediately remove the $q_j$ component from all remaining columns $j+1..n-1$ (rather than projecting the original column $a_j$ onto all earlier $q$'s at once).

**Example**
```
qr_mgs([[3., 1.], [4., 2.]])
->  (array([[0.6, -0.8], [0.8, 0.6]]), array([[5., 2.2], [0., 0.4]]))
```
A hidden test uses the ill-conditioned $7\times7$ Hilbert matrix and requires $\|Q^\top Q - I\|_{\max} < 10^{-6}$. Classical Gram-Schmidt fails it.""",
        "starter": "def qr_mgs(A):\n    import numpy as np\n    pass\n",
        "solution": r"""def qr_mgs(A):
    import numpy as np
    V = np.array(A, dtype=float)
    m, n = V.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    for j in range(n):
        R[j, j] = np.linalg.norm(V[:, j])
        Q[:, j] = V[:, j] / R[j, j]
        for k in range(j + 1, n):
            R[j, k] = Q[:, j] @ V[:, k]
            V[:, k] -= R[j, k] * Q[:, j]
    return Q, R
""",
        "setup": r"""
def qr_ok(A, out, orth_tol=1e-9):
    Q, R = out
    A = np.asarray(A, dtype=float)
    n = A.shape[1]
    return (Q.shape == A.shape and R.shape == (n, n)
            and np.abs(Q.T @ Q - np.eye(n)).max() < orth_tol
            and np.allclose(Q @ R, A) and np.allclose(R, np.triu(R)) and bool(np.all(np.diag(R) > 0)))

def hilbert(n):
    i = np.arange(n)
    return 1.0 / (i[:, None] + i[None, :] + 1)
""",
        "tests": [
            {"call": "qr_mgs([[3., 1.], [4., 2.]])", "expect": "(np.array([[0.6, -0.8], [0.8, 0.6]]), np.array([[5., 2.2], [0., 0.4]]))", "tol": 1e-9},
            {"call": "(lambda A: (A, qr_mgs(A)))(np.array([[1., 1.], [1., 0.], [0., 1.]]))", "check": "qr_ok(out[0], out[1])"},
            {"call": "(lambda A: (A, qr_mgs(A)))(np.random.randn(8, 4))", "check": "qr_ok(out[0], out[1])", "hidden": True},
            {"call": "(lambda A: (A, qr_mgs(A)))(hilbert(7))", "check": "qr_ok(out[0], out[1], orth_tol=1e-6)", "hidden": True},
            {"call": "(lambda A: (A, qr_mgs(A)))(-np.eye(3))", "check": "qr_ok(out[0], out[1])", "hidden": True},
        ],
        "answer": r"""Gram-Schmidt builds $q_j$ by removing from $a_j$ its components along $q_1..q_{j-1}$; the removed coefficients are $R_{ij}$, the norm of what remains is $R_{jj} > 0$. Cost $2mn^2$.

Classical vs modified: mathematically identical, numerically not. CGS computes every $R_{ij} = q_i^\top a_j$ from the original column, so rounding errors in earlier $q$'s are never corrected and orthogonality degrades like $\varepsilon\,\kappa(A)^2$ (on Hilbert(7), $\kappa \approx 5\times10^8$, CGS ends with $\max|Q^\top Q - I| \approx 0.6$). MGS projects the *current* residual, giving loss $\approx \varepsilon\,\kappa(A)$ ($\sim10^{-9}$ here). Householder reflections (what LAPACK uses) give $O(\varepsilon)$ regardless of $\kappa$; "CGS2" (orthogonalize twice) also fixes CGS.

Uses: least squares via $Rx = Q^\top b$ avoids the squared conditioning of $A^\top A$; the QR algorithm for eigenvalues; orthogonal initialization (QR of a Gaussian matrix with the sign fix $\mathrm{diag}(R) > 0$ gives a Haar-uniform orthogonal matrix; without the sign fix it is biased).""",
    },
    {
        "id": "math-low-rank-svd",
        "type": "code",
        "track": "math",
        "concept": "Eigen & SVD",
        "title": "Best rank-k approximation (Eckart-Young)",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `low_rank(A, k)` returning `(A_k, err)`: the best rank-`k` approximation of `A` in Frobenius norm and the error $\|A - A_k\|_F$. You may use `np.linalg.svd`.

- `A`: array-like `(m, n)`; `k >= 0`. If `k >= min(m, n)`, return `A` itself (as float) and error 0.
- Compute `err` from the singular values (not by forming `A - A_k`).

**Example**
```
low_rank([[3., 0.], [0., 1.]], 1)  ->  (array([[3., 0.], [0., 0.]]), 1.0)
```""",
        "starter": "def low_rank(A, k):\n    import numpy as np\n    pass\n",
        "solution": r"""def low_rank(A, k):
    import numpy as np
    A = np.asarray(A, dtype=float)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    k = min(k, len(s))
    Ak = (U[:, :k] * s[:k]) @ Vt[:k]
    err = float(np.sqrt(np.sum(s[k:] ** 2)))
    return Ak, err
""",
        "tests": [
            {"call": "low_rank([[3., 0.], [0., 1.]], 1)", "expect": "(np.array([[3., 0.], [0., 0.]]), 1.0)", "tol": 1e-9},
            {"call": "low_rank(np.outer([1., 2., 3.], [1., -1.]), 1)", "check": "np.allclose(out[0], np.outer([1., 2., 3.], [1., -1.])) and abs(out[1]) < 1e-9"},
            {"call": "(lambda A: (A, low_rank(A, 2)))(np.random.randn(6, 4))",
             "check": "np.linalg.matrix_rank(out[1][0]) == 2 and abs(out[1][1] - np.linalg.norm(out[0] - out[1][0])) < 1e-9 and abs(np.linalg.norm(out[0] - out[1][0], 2) - np.linalg.svd(out[0], compute_uv=False)[2]) < 1e-9",
             "hidden": True},
            {"call": "(lambda A: (A, low_rank(A, 5)))(np.random.randn(3, 3))", "check": "np.allclose(out[1][0], out[0]) and abs(out[1][1]) < 1e-12", "hidden": True},
            {"call": "low_rank(np.ones((2, 3)), 0)", "expect": "(np.zeros((2, 3)), np.sqrt(6.))", "hidden": True},
        ],
        "answer": r"""Eckart-Young-Mirsky: truncating the SVD $A = \sum_i \sigma_i u_i v_i^\top$ to the top $k$ terms is optimal in every unitarily invariant norm, with $\|A - A_k\|_F = \sqrt{\sum_{i>k}\sigma_i^2}$ and $\|A - A_k\|_2 = \sigma_{k+1}$. The minimizer is unique iff $\sigma_k > \sigma_{k+1}$. Storage drops from $mn$ to $k(m+n+1)$.

Connections an interviewer will probe:
- PCA = truncated SVD of the centered data matrix; "variance explained" is $\sum_{i\le k}\sigma_i^2 / \sum_i \sigma_i^2$.
- LoRA parameterizes the update $\Delta W = BA$ with rank $r$; the motivating hypothesis is that fine-tuning updates have low intrinsic rank. SVD of a full fine-tune delta tells you how much a rank-$r$ adapter could capture.
- Full SVD is $O(mn\min(m,n))$; randomized SVD (random projection + QR + small SVD) gets top-$k$ in $O(mnk)$.
- Post-hoc compression of trained weight matrices by truncated SVD rests on the same theorem: the error is exactly the discarded spectrum.""",
    },
    {
        "id": "math-projection-colspace",
        "type": "code",
        "track": "math",
        "concept": "Least squares & projections",
        "title": "Orthogonal projection onto a column space",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `project(A, b, rtol=1e-10)` returning `(p, P)`: the orthogonal projector `P` onto the column space of `A` and the projection `p = P b`.

- `A`: `(m, n)`, **possibly rank-deficient** (so $A(A^\top A)^{-1}A^\top$ may not exist). `b`: `(m,)`.
- Build an orthonormal basis of $\mathrm{col}(A)$ (e.g. from the SVD, keeping singular values `> rtol * max singular value`), then $P = U_rU_r^\top$.

**Example**
```
project([[1.], [1.]], [2., 0.])  ->  (array([1., 1.]), array([[0.5, 0.5], [0.5, 0.5]]))
```""",
        "starter": "def project(A, b, rtol=1e-10):\n    import numpy as np\n    pass\n",
        "solution": r"""def project(A, b, rtol=1e-10):
    import numpy as np
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    r = int(np.sum(s > rtol * s.max())) if s.size and s.max() > 0 else 0
    Ur = U[:, :r]
    P = Ur @ Ur.T
    return P @ b, P
""",
        "tests": [
            {"call": "project([[1.], [1.]], [2., 0.])", "expect": "(np.array([1., 1.]), np.array([[0.5, 0.5], [0.5, 0.5]]))", "tol": 1e-9},
            {"call": "project([[1., 0.], [0., 1.], [0., 0.]], [1., 2., 3.])", "expect": "(np.array([1., 2., 0.]), np.diag([1., 1., 0.]))", "tol": 1e-9},
            {"call": "project([[1., 2.], [2., 4.], [3., 6.]], [1., 0., 0.])",
             "expect": "(np.array([1., 2., 3.]) / 14, np.outer([1., 2., 3.], [1., 2., 3.]) / 14)", "tol": 1e-9, "hidden": True},
            {"call": "(lambda A, b: (A, b, project(A, b)))(np.random.randn(6, 3), np.random.randn(6))",
             "check": "np.allclose(out[2][1] @ out[2][1], out[2][1]) and np.allclose(out[2][1], out[2][1].T) and np.allclose(out[0].T @ (out[1] - out[2][0]), 0) and abs(np.trace(out[2][1]) - 3) < 1e-9",
             "hidden": True},
            {"call": "(lambda A: (A, project(A, A[:, 0] - 2 * A[:, 1])))(np.random.randn(5, 2))",
             "check": "np.allclose(out[1][0], out[0][:, 0] - 2 * out[0][:, 1])", "hidden": True},
        ],
        "answer": r"""For full column rank, $P = A(A^\top A)^{-1}A^\top$, derived from requiring the residual $b - A\hat x$ to be orthogonal to every column: $A^\top(b - A\hat x) = 0$ (the normal equations). In general $P = AA^+ = U_rU_r^\top$, which also handles rank deficiency (duplicate or collinear features), where $A^\top A$ is singular.

Properties to quote: $P^2 = P$ (idempotent), $P^\top = P$ (orthogonal projector), eigenvalues in $\{0, 1\}$, $\mathrm{tr}(P) = \mathrm{rank}(A)$, and $I - P$ projects onto $\mathrm{null}(A^\top)$.

Numerics: forming $A^\top A$ squares the condition number; QR ($P = QQ^\top$) or SVD avoids it.

ML: in linear regression $P$ is the hat matrix $H$; $H_{ii}$ is the leverage of point $i$, $\sum_i H_{ii} = d$ (degrees of freedom), and leave-one-out residuals have the closed form $e_i/(1 - H_{ii})$. Removing a concept direction from embeddings (e.g. linear concept erasure) is applying $I - P$.""",
    },
    {
        "id": "math-softmax-jacobian",
        "type": "code",
        "track": "math",
        "concept": "Matrix calculus",
        "title": "Softmax Jacobian",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `softmax_jacobian(z)` returning $J = \partial\,\mathrm{softmax}(z)/\partial z$, i.e. $J_{ij} = \partial p_i/\partial z_j$.

- `z`: `(n,)` or batched `(B, n)`. Return `(n, n)` or `(B, n, n)`.
- Must be numerically stable: `z = [1000., 1000.]` gives finite values.

**Example**
```
softmax_jacobian(np.array([0., 0.]))  ->  array([[ 0.25, -0.25], [-0.25,  0.25]])
```""",
        "starter": "def softmax_jacobian(z):\n    import numpy as np\n    pass\n",
        "solution": r"""def softmax_jacobian(z):
    import numpy as np
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    p = e / e.sum(axis=-1, keepdims=True)
    n = z.shape[-1]
    return p[..., :, None] * np.eye(n) - p[..., :, None] * p[..., None, :]
""",
        "setup": r"""
def fd_softmax_jac(z, h=1e-6):
    z = np.asarray(z, dtype=float)
    def sm(v):
        e = np.exp(v - v.max())
        return e / e.sum()
    cols = [(sm(z + h * np.eye(len(z))[j]) - sm(z - h * np.eye(len(z))[j])) / (2 * h) for j in range(len(z))]
    return np.stack(cols, axis=1)
""",
        "tests": [
            {"call": "softmax_jacobian(np.array([0., 0.]))", "expect": "np.array([[0.25, -0.25], [-0.25, 0.25]])"},
            {"call": "softmax_jacobian(np.array([1000., 1000.]))", "expect": "np.array([[0.25, -0.25], [-0.25, 0.25]])"},
            {"call": "softmax_jacobian(np.array([0.3, -1.2, 2.0]))", "expect": "fd_softmax_jac([0.3, -1.2, 2.0])", "tol": 1e-8, "hidden": True},
            {"call": "softmax_jacobian(np.random.randn(3, 4))",
             "check": "out.shape == (3, 4, 4) and np.allclose(out.sum(axis=-1), 0) and np.allclose(out, np.transpose(out, (0, 2, 1)))", "hidden": True},
            {"call": "(lambda z: (softmax_jacobian(z[1]), softmax_jacobian(z)[1]))(np.random.randn(2, 5))", "check": "np.allclose(out[0], out[1])", "hidden": True},
        ],
        "answer": r"""$p_i = e^{z_i}/\sum_k e^{z_k}$ gives $\partial p_i/\partial z_j = p_i(\delta_{ij} - p_j)$, i.e. $J = \mathrm{diag}(p) - pp^\top$.

Structure: symmetric PSD, rows and columns sum to 0 ($J\mathbf 1 = 0$, reflecting invariance to adding a constant to all logits), rank $n-1$, eigenvalues in $[0, \tfrac12]$. It is the covariance of the one-hot vector under $p$, and the Hessian of log-sum-exp.

Never materialize it in backprop: the VJP is $J^\top g = p \odot (g - \langle p, g\rangle)$, $O(n)$ instead of $O(n^2)$ (a 128k vocabulary would need $1.6\times10^{10}$ entries). Fused with cross-entropy the gradient collapses to $p - y$.

Saturation: when $p$ is nearly one-hot, $J \approx 0$, so gradients through softmax vanish. This is why attention scales logits by $1/\sqrt{d_k}$, and why very low temperatures or huge logits stall learning.""",
    },
    {
        "id": "math-newton-1d",
        "type": "code",
        "track": "math",
        "concept": "Optimization",
        "title": "Newton's method in 1-D",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `newton(f, df, x0, tol=1e-12, max_iter=100)` to find a root of `f` with Newton's method: $x_{t+1} = x_t - f(x_t)/f'(x_t)$.

- Return the root as a float once the step satisfies $|\Delta x| < \text{tol}\cdot\max(1, |x|)$.
- Raise `ValueError` if `df(x)` is exactly 0 at some iterate.
- Raise `RuntimeError` if not converged after `max_iter` steps.

**Example**
```
newton(lambda x: x*x - 2, lambda x: 2*x, 1.0)                        ->  1.4142135623730951
newton(lambda x: math.cos(x) - x, lambda x: -math.sin(x) - 1, 1.0)  ->  0.7390851332151607
```
(Minimization is the same routine applied to $f'$ with derivative $f''$.)""",
        "starter": "def newton(f, df, x0, tol=1e-12, max_iter=100):\n    pass\n",
        "solution": r"""def newton(f, df, x0, tol=1e-12, max_iter=100):
    x = float(x0)
    for _ in range(max_iter):
        d = df(x)
        if d == 0:
            raise ValueError("zero derivative")
        step = f(x) / d
        x -= step
        if abs(step) < tol * max(1.0, abs(x)):
            return x
    raise RuntimeError("did not converge")
""",
        "setup": _RAISES,
        "tests": [
            {"call": "newton(lambda x: x*x - 2, lambda x: 2*x, 1.0)", "expect": "math.sqrt(2)", "tol": 1e-12},
            {"call": "newton(lambda x: math.cos(x) - x, lambda x: -math.sin(x) - 1, 1.0)", "expect": "0.7390851332151607", "tol": 1e-12},
            {"call": "newton(lambda x: x**3 - 2*x - 5, lambda x: 3*x**2 - 2, 2.0)", "expect": "2.0945514815423265", "tol": 1e-12, "hidden": True},
            {"call": "newton(lambda x: 4*x**3 - 9*x**2, lambda x: 12*x**2 - 18*x, 3.0)", "expect": "2.25", "tol": 1e-10, "hidden": True},
            {"call": "raises(lambda: newton(lambda x: x*x - 1, lambda x: 2*x, 0.0), ValueError)", "expect": "True", "hidden": True},
            {"call": "raises(lambda: newton(lambda x: x*x + 1, lambda x: 2*x, 0.5), RuntimeError)", "expect": "True", "hidden": True},
        ],
        "answer": r"""Linearize: $f(x + \Delta) \approx f(x) + f'(x)\Delta = 0 \Rightarrow \Delta = -f/f'$. Near a simple root the error squares each step, $e_{t+1} \approx \frac{f''}{2f'}e_t^2$ (digits double), but convergence is only linear at a multiple root (fix: step $m f/f'$), and from a bad start it can diverge or cycle ($x^2 + 1$ has no real root and the iterates wander chaotically). Robust versions bracket the root and fall back to bisection (Brent), or damp the step with a line search.

For optimization, apply it to $f'$: $x \leftarrow x - f'(x)/f''(x)$. It finds any stationary point, including maxima; in $d$ dimensions the step solves $H\Delta = -g$ ($O(d^3)$), is affine-invariant (no learning rate, immune to bad conditioning), and is attracted to saddles when $H$ is indefinite. That cost and saddle behaviour are why deep learning uses approximations: quasi-Newton (L-BFGS), Gauss-Newton / K-FAC, Shampoo, diagonal preconditioners (Adam), with damping $H + \lambda I$.""",
    },
    {
        "id": "math-procrustes",
        "type": "code",
        "track": "math",
        "concept": "Eigen & SVD",
        "title": "Orthogonal Procrustes: best rotation between two point sets",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `procrustes(A, B, allow_reflection=True)` returning `(R, err)`: the orthogonal $d\times d$ matrix $R$ that minimizes $\|AR - B\|_F$, and that minimum.

- `A`, `B`: array-like `(n, d)`; row $i$ of `A` should map to row $i$ of `B`. Both are already centered (no translation or scaling to fit).
- `allow_reflection=False`: $R$ must be a proper rotation, $\det R = +1$ (the Kabsch problem).
- `err` $= \|AR - B\|_F$ as a Python `float`. You may use `np.linalg.svd`.

**Example**
```
procrustes(np.eye(2), [[1., 2.], [2., 1.]])                          ->  (array([[0., 1.], [1., 0.]]), 2.0)
procrustes(np.eye(2), [[1., 2.], [2., 1.]], allow_reflection=False)  ->  (array([[1., 0.], [0., 1.]]), 2.8284271247461903)
```""",
        "starter": "def procrustes(A, B, allow_reflection=True):\n    import numpy as np\n    pass\n",
        "solution": r"""def procrustes(A, B, allow_reflection=True):
    import numpy as np
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    U, s, Vt = np.linalg.svd(A.T @ B)
    if not allow_reflection and np.linalg.det(U @ Vt) < 0:
        U = U.copy()
        U[:, -1] = -U[:, -1]          # give up the direction with the smallest singular value
    R = U @ Vt
    return R, float(np.linalg.norm(A @ R - B))
""",
        "setup": r"""
def rand_orth(d, seed):
    Q, R = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, d)))
    return Q * np.sign(np.diag(R))

def rand_rot(d, seed):
    Q = rand_orth(d, seed)
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q

def rot2(t):
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])

def grid_best_rotation_err(A, B, k=60000):
    # brute force over 2-D rotations: independent of any SVD
    t = np.linspace(0, 2 * np.pi, k, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    a0, a1 = A[:, 0][:, None], A[:, 1][:, None]
    r0 = a0 * c + a1 * s - B[:, 0][:, None]
    r1 = -a0 * s + a1 * c - B[:, 1][:, None]
    return float(np.sqrt((r0 ** 2 + r1 ** 2).sum(0).min()))

def is_orth(R):
    return np.allclose(R.T @ R, np.eye(R.shape[0]), atol=1e-9)
""",
        "tests": [
            {"call": "procrustes(np.eye(2), [[1., 2.], [2., 1.]])", "expect": "(np.array([[0., 1.], [1., 0.]]), 2.0)", "tol": 1e-9},
            {"call": "procrustes(np.eye(2), [[1., 2.], [2., 1.]], allow_reflection=False)", "expect": "(np.eye(2), np.sqrt(8.))", "tol": 1e-9},
            {"call": "procrustes([[1., 0.], [0., 1.], [1., 1.]], [[0., 1.], [-1., 0.], [-1., 1.]])",
             "expect": "(np.array([[0., 1.], [-1., 0.]]), 0.0)", "tol": 1e-9, "hidden": True},
            {"call": "(lambda A, R0: (procrustes(A, A @ R0 + 1e-3 * np.random.randn(50, 5)), R0))(np.random.randn(50, 5), rand_orth(5, 3))",
             "check": "is_orth(out[0][0]) and np.allclose(out[0][0], out[1], atol=1e-2)", "hidden": True},
            {"call": "(lambda A: (lambda B: (procrustes(A, B, allow_reflection=False), grid_best_rotation_err(A, B), A, B))(A @ np.diag([1., -1.]) @ rot2(0.7) + 0.3 * np.random.randn(30, 2)))(np.random.randn(30, 2) * [3., 1.])",
             "check": "abs(np.linalg.det(out[0][0]) - 1) < 1e-9 and is_orth(out[0][0]) and out[1] - 1e-6 <= out[0][1] <= out[1] + 1e-9 and abs(out[0][1] - np.linalg.norm(out[2] @ out[0][0] - out[3])) < 1e-9",
             "hidden": True},
            {"call": "(lambda A: (lambda B: (procrustes(A, B), procrustes(A, B, allow_reflection=False)))(A @ np.diag([1., 1., -1.]) @ rand_rot(3, 8)))(np.random.randn(40, 3))",
             "check": "out[0][1] < 1e-9 and np.linalg.det(out[0][0]) < 0 and np.linalg.det(out[1][0]) > 0 and out[1][1] > 1e-3", "hidden": True},
        ],
        "answer": r"""For orthogonal $R$, $\|AR\|_F = \|A\|_F$, so
$$\|AR - B\|_F^2 = \|A\|_F^2 + \|B\|_F^2 - 2\,\mathrm{tr}(R^\top M),\qquad M = A^\top B = U\Sigma V^\top.$$
Maximize $\mathrm{tr}(R^\top U\Sigma V^\top) = \mathrm{tr}(Z^\top\Sigma) = \sum_i\sigma_iZ_{ii}$ with $Z = U^\top RV$ orthogonal. Since $|Z_{ii}| \le 1$, the optimum is $Z = I$, i.e. $R = UV^\top$: the orthogonal **polar factor** of $M$, which is unique when $M$ is nonsingular.

**Rotations only (Kabsch).** If $\det(UV^\top) = -1$, the best $Z$ with $\det = +1$ is $\mathrm{diag}(1,\dots,1,-1)$, which sacrifices the smallest $\sigma_d$. So $R = U\,\mathrm{diag}(1,\dots,1,-1)\,V^\top$. Flipping any other column costs more.

Cost: $O(nd^2)$ to form $M$, plus a $d\times d$ SVD.

**Pitfalls:** writing $M = B^\top A$ returns $R^\top$; forgetting to center (translation) or to fit a scale when needed (the optimal scale is $s = \mathrm{tr}\,\Sigma/\|A\|_F^2$); assuming the unconstrained answer is a rotation.

**Where it shows up:**
- Aligning embedding spaces: cross-lingual word embeddings (orthogonal maps, MUSE's Procrustes refinement), and comparing the representations of two models or seeds, which are often equal only up to rotation.
- Kabsch alignment before computing RMSD between molecular structures; the inner step of ICP point-cloud registration.
- The closest orthogonal matrix to a given matrix is this same polar factor. Muon's Newton-Schulz iteration approximates it for the gradient matrix without an SVD.""",
        "links": [{"label": "Orthogonal Procrustes problem", "url": "https://en.wikipedia.org/wiki/Orthogonal_Procrustes_problem"}],
        "source": _SRC_18065,
    },
    {
        "id": "math-hutchinson-trace",
        "type": "code",
        "track": "math",
        "concept": "Structured & randomized methods",
        "title": "Hutchinson's stochastic trace estimator",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""You can touch an $n\times n$ matrix $A$ only through `matvec(v)` $= Av$ (think: a Hessian-vector product). Implement `hutchinson(matvec, n, m, seed=0)` returning `(est, stderr)` for $\mathrm{tr}(A)$, following this exact procedure:

1. `rng = np.random.default_rng(seed)`
2. `Z = 2.0 * rng.integers(0, 2, size=(m, n)) - 1.0` (row $i$ is a Rademacher probe $z_i \in \{\pm1\}^n$)
3. $s_i = z_i^\top\,\texttt{matvec}(z_i)$
4. `est` = mean of the $s_i$; `stderr` = `std(s, ddof=1) / sqrt(m)`. Return floats. Assume `m >= 2`.

Call `matvec` exactly `m` times (a test counts the calls).

**Example**
```
hutchinson(lambda v: np.array([1., 2., 3.]) * v, 3, 5)  ->  (6.0, 0.0)    # diagonal A: every probe is exact
```""",
        "starter": "def hutchinson(matvec, n, m, seed=0):\n    import numpy as np\n    pass\n",
        "solution": r"""def hutchinson(matvec, n, m, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    Z = 2.0 * rng.integers(0, 2, size=(m, n)) - 1.0
    s = np.array([z @ np.asarray(matvec(z), dtype=float) for z in Z])
    return float(s.mean()), float(s.std(ddof=1) / np.sqrt(m))
""",
        "setup": r"""
class Counter:
    def __init__(self, A):
        self.A = np.asarray(A, dtype=float)
        self.calls = 0
    def __call__(self, v):
        self.calls += 1
        return self.A @ v

def ref_draws(A, m, seed=0):
    # same probes, evaluated with an explicit matrix and einsum
    A = np.asarray(A, dtype=float)
    Z = 2.0 * np.random.default_rng(seed).integers(0, 2, size=(m, A.shape[0])) - 1.0
    s = np.einsum('mi,ij,mj->m', Z, A, Z)
    return float(s.mean()), float(s.std(ddof=1) / np.sqrt(m))

def hutch_var(A):
    # exact single-probe variance for Rademacher probes: sum_{i<j} (A_ij + A_ji)^2
    A = np.asarray(A, dtype=float)
    return float((np.triu(A + A.T, 1) ** 2).sum())

def sym(n, seed):
    G = np.random.default_rng(seed).standard_normal((n, n))
    return (G + G.T) / 2
""",
        "tests": [
            {"call": "hutchinson(lambda v: np.array([1., 2., 3.]) * v, 3, 5)", "expect": "(6.0, 0.0)", "tol": 1e-12},
            {"call": "hutchinson(lambda v: np.array([[2., 1.], [1., 3.]]) @ v, 2, 8)", "expect": "ref_draws([[2., 1.], [1., 3.]], 8)", "tol": 1e-12},
            {"call": "(lambda c: (hutchinson(c, 40, 25, seed=3), c.calls))(Counter(sym(40, 1)))", "check": "out[1] == 25", "hidden": True},
            {"call": "(lambda A: (hutchinson(lambda v: A @ v, 6, 50, seed=4), ref_draws(A, 50, seed=4)))(sym(6, 9))",
             "check": "np.allclose(out[0], out[1], atol=1e-12)", "hidden": True},
            {"call": "(lambda A: (hutchinson(lambda v: A @ v, 30, 4000, seed=7), np.trace(A), hutch_var(A)))(sym(30, 2))",
             "check": "abs(out[0][0] - out[1]) < 4 * math.sqrt(out[2] / 4000) and abs(out[0][1] / math.sqrt(out[2] / 4000) - 1) < 0.1",
             "hidden": True},
            {"call": "(lambda A: (hutchinson(lambda v: A @ v, 20, 3000, seed=11), np.trace(A), hutch_var(A)))(np.random.default_rng(5).standard_normal((20, 20)))",
             "check": "abs(out[0][0] - out[1]) < 4 * math.sqrt(out[2] / 3000) and abs(out[0][1] / math.sqrt(out[2] / 3000) - 1) < 0.1",
             "hidden": True},
        ],
        "answer": r"""**Unbiased:** $\mathbb E[z^\top Az] = \sum_{ij}A_{ij}\mathbb E[z_iz_j] = \sum_iA_{ii}$, for any probe with $\mathbb E[zz^\top] = I$.

**Variance:** for Rademacher probes $z_i^2 = 1$ exactly, so the diagonal adds no noise:
$$\mathrm{Var}(z^\top Az) = \sum_{i<j}(A_{ij} + A_{ji})^2 = 2\big(\|A\|_F^2 - \textstyle\sum_iA_{ii}^2\big)\ \text{for symmetric } A.$$
Gaussian probes give $2\|A\|_F^2$. Among probes with independent entries, Rademacher has the minimum variance. With $m$ probes the standard error is about $\|A\|_F/\sqrt m$. For PSD $A$, $\|A\|_F \le \mathrm{tr}A$, so relative error $\epsilon$ needs $m = O(1/\epsilon^2)$ probes: $2/(\delta\epsilon^2)$ by Chebyshev, $O(\log(1/\delta)/\epsilon^2)$ by Hanson-Wright.

**Hutch++** spends part of the budget on a randomized low-rank sketch of the top eigenspace, takes that part's trace exactly, and runs Hutchinson on the remainder. That needs only $O(1/\epsilon)$ matvecs for PSD matrices.

**ML uses:**
- Trace of the Hessian (curvature monitoring, PyHessian) from Hessian-vector products, never forming $H$.
- Divergence $\mathrm{tr}(\partial f/\partial x)$ in continuous normalizing flows: FFJORD's log-density uses exactly this estimator with vector-Jacobian products. Sliced score matching uses the same random-projection idea.
- $\log\det K = \mathrm{tr}\log K$ for GP marginal likelihoods (stochastic Lanczos quadrature in GPyTorch).
- Triangle counting: $\mathrm{tr}(B^3)/6$ for an adjacency matrix $B$.

The same "sample proportional to importance" logic gives randomized matrix multiplication: sample column-row pairs with probability $\propto\|a_k\|\|b_k\|$.""",
        "links": [
            {"label": "Hutch++ (Meyer et al., 2020)", "url": "https://arxiv.org/abs/2010.09649"},
            {"label": "FFJORD (Grathwohl et al., 2018)", "url": "https://arxiv.org/abs/1810.01367"},
        ],
        "source": "https://people.cs.umass.edu/~cmusco/CS614S24/slides/lecture12/lecture12Compressed.pdf",
    },
    {
        "id": "math-kron-matvec",
        "type": "code",
        "track": "math",
        "concept": "Structured & randomized methods",
        "title": "Kronecker matvec and solve without forming A ⊗ B",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `kron_matvec(A, B, x, solve=False)`.

- `A`: `(p, q)`, `B`: `(r, s)`, `x`: length `q * s`. Return $(A\otimes B)\,x$ as a 1-D float array of length `p * r`, using NumPy's `np.kron` convention: entry $((i,k),(j,l))$ of $A\otimes B$ is $A_{ij}B_{kl}$, with row index $i\cdot r + k$ and column index $j\cdot s + l$.
- `solve=True`: `A` and `B` are square and invertible; return $y$ with $(A\otimes B)\,y = x$.
- Never form $A\otimes B$: a hidden test uses $300\times300$ factors, whose Kronecker product has $8.1\times10^9$ entries.

**Example**
```
kron_matvec([[1., 2.], [3., 4.]], [[0., 1.], [1., 0.]], [1., 2., 3., 4.])  ->  array([10.,  7., 22., 15.])
```""",
        "starter": "def kron_matvec(A, B, x, solve=False):\n    import numpy as np\n    pass\n",
        "solution": r"""def kron_matvec(A, B, x, solve=False):
    import numpy as np
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    X = np.asarray(x, dtype=float).reshape(A.shape[1], B.shape[1])   # row-major: x = vec_r(X)
    if solve:
        Y = np.linalg.solve(A, X)              # A^{-1} X
        Y = np.linalg.solve(B, Y.T).T          # (A^{-1} X) B^{-T}
    else:
        Y = A @ X @ B.T
    return Y.ravel()
""",
        "tests": [
            {"call": "kron_matvec([[1., 2.], [3., 4.]], [[0., 1.], [1., 0.]], [1., 2., 3., 4.])", "expect": "np.array([10., 7., 22., 15.])", "tol": 1e-12},
            {"call": "(lambda A, B, x: (kron_matvec(A, B, x), np.kron(A, B) @ x))(np.random.randn(3, 2), np.random.randn(4, 5), np.random.randn(10))",
             "check": "out[0].shape == (12,) and np.allclose(out[0], out[1])"},
            {"call": "(lambda A, B, x: (kron_matvec(A, B, x, solve=True), np.linalg.solve(np.kron(A, B), x)))(np.random.randn(3, 3) + 3 * np.eye(3), np.random.randn(4, 4) + 4 * np.eye(4), np.random.randn(12))",
             "check": "np.allclose(out[0], out[1])", "hidden": True},
            {"call": "(lambda d, B, x: (kron_matvec(np.diag(d), B, x), np.concatenate([d[i] * (B @ x[300 * i:300 * (i + 1)]) for i in range(300)])))(np.arange(1., 301.), np.random.randn(300, 300), np.random.randn(90000))",
             "check": "np.allclose(out[0], out[1])", "hidden": True},
            {"call": "(lambda d, B, x: (lambda y: np.abs(np.concatenate([d[i] * (B @ y[200 * i:200 * (i + 1)]) for i in range(200)]) - x).max())(kron_matvec(np.diag(d), B, x, solve=True)))(np.arange(1., 201.), np.random.randn(200, 200) + 20 * np.eye(200), np.random.randn(40000))",
             "check": "out < 1e-8", "hidden": True},
            {"call": "(lambda A, B, x: (kron_matvec(A, B, x), np.kron(A, B) @ x))(np.random.randn(1, 4), np.random.randn(3, 1), np.random.randn(4))",
             "check": "out[0].shape == (3,) and np.allclose(out[0], out[1])", "hidden": True},
        ],
        "answer": r"""Reshape $x$ row-major into $X\in\mathbb R^{q\times s}$. Then
$$\big((A\otimes B)x\big)_{ik} = \sum_{j,l}A_{ij}B_{kl}X_{jl} = (AXB^\top)_{ik},$$
so $(A\otimes B)\,x = \mathrm{vec}_{\text{row}}(AXB^\top)$. Cost $O(pqs + prs)$ instead of $O(pqrs)$ time and memory for the dense product. (In the column-major convention of most textbooks this is $(B^\top\otimes A)\,\mathrm{vec}(X) = \mathrm{vec}(AXB)$. Know which one your library uses.)

**Solve:** $(A\otimes B)^{-1} = A^{-1}\otimes B^{-1}$, so $Y = A^{-1}XB^{-\top}$: two small solves, $O(p^3 + r^3)$ plus the products, instead of $O(p^3r^3)$.

**Other identities to quote:** $(A\otimes B)(C\otimes D) = AC\otimes BD$; $(A\otimes B)^\top = A^\top\otimes B^\top$; the eigenvalues of $A\otimes B$ are all products $\lambda_i\mu_j$; $\det(A\otimes B) = \det(A)^r\det(B)^p$ for $A$ of size $p\times p$ and $B$ of size $r\times r$.

**ML uses:**
- **K-FAC** approximates a linear layer's Fisher block as $A\otimes G$ (input-activation and output-gradient second moments), so the natural-gradient step is $G^{-1}\,\nabla_W\,A^{-1}$: two small inverses per layer instead of one huge one.
- **Shampoo** preconditions with Kronecker factors in the same way, $L^{-1/4}GR^{-1/4}$.
- **GPs on grids:** a separable kernel $K = K_1\otimes K_2$ is eigendecomposed factor by factor.
- Separable 2-D filters, and Kronecker-factored adapters and layers.""",
        "links": [
            {"label": "Kronecker product: matrix equations", "url": "https://en.wikipedia.org/wiki/Kronecker_product"},
            {"label": "K-FAC (Martens & Grosse, 2015)", "url": "https://arxiv.org/abs/1503.05671"},
        ],
        "source": "https://en.wikipedia.org/wiki/Kronecker_product",
    },
    {
        "id": "math-sherman-morrison-solve",
        "type": "code",
        "track": "math",
        "concept": "Linear systems",
        "title": "Rank-one updated system in two solves (Sherman-Morrison)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""You already have a fast solver for $Ax = r$ (factored, diagonal, banded...), given as a callable `solve_A(r)`. Implement `rank1_solve(solve_A, u, v, b)` returning $y$ with
$$(A + uv^\top)\,y = b.$$

- `u`, `v`, `b`: 1-D arrays of length $n$. Return a float array of length $n$.
- Call `solve_A` **at most twice** (a test counts the calls), and never form $A$ or $A + uv^\top$ (a hidden test has $n = 10^6$).
- Raise `ValueError` if $A + uv^\top$ is singular, i.e. $|1 + v^\top A^{-1}u| < 10^{-12}$.

**Example**
```
rank1_solve(lambda r: np.asarray(r) / np.array([2., 3.]), [1., 0.], [0., 1.], [1., 1.])
->  array([0.33333333, 0.33333333])        # A = diag(2, 3), A + uv^T = [[2, 1], [0, 3]]
```""",
        "starter": "def rank1_solve(solve_A, u, v, b):\n    import numpy as np\n    pass\n",
        "solution": r"""def rank1_solve(solve_A, u, v, b):
    import numpy as np
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    b = np.asarray(b, dtype=float)
    x = np.asarray(solve_A(b), dtype=float)     # A^{-1} b
    z = np.asarray(solve_A(u), dtype=float)     # A^{-1} u
    denom = 1.0 + v @ z
    if abs(denom) < 1e-12:
        raise ValueError("A + u v^T is singular")
    return x - z * ((v @ x) / denom)
""",
        "setup": _RAISES + r"""
class CountingSolver:
    def __init__(self, A):
        self.A = np.asarray(A, dtype=float)
        self.calls = 0
    def __call__(self, r):
        self.calls += 1
        return np.linalg.solve(self.A, r)
""",
        "tests": [
            {"call": "rank1_solve(lambda r: np.asarray(r) / np.array([2., 3.]), [1., 0.], [0., 1.], [1., 1.])", "expect": "np.array([1 / 3, 1 / 3])", "tol": 1e-12},
            {"call": "raises(lambda: rank1_solve(lambda r: np.asarray(r, dtype=float), [1., 0.], [-1., 0.], [1., 1.]), ValueError)", "expect": "True"},
            {"call": "(lambda A, u, v, b: (lambda S: (rank1_solve(S, u, v, b), S.calls, np.linalg.solve(A + np.outer(u, v), b)))(CountingSolver(A)))(np.random.randn(60, 60) + 8 * np.eye(60), np.random.randn(60), np.random.randn(60), np.random.randn(60))",
             "check": "out[1] <= 2 and np.allclose(out[0], out[2])", "hidden": True},
            {"call": "(lambda d, u, v, b: (lambda y: np.abs(d * y + u * (v @ y) - b).max())(rank1_solve(lambda r: np.asarray(r) / d, u, v, b)))(np.random.rand(1000000) + 1.0, np.random.rand(1000000), np.random.rand(1000000) / 1000000, np.random.randn(1000000))",
             "check": "out < 1e-8", "hidden": True},
            {"call": "raises(lambda: rank1_solve(lambda r: np.asarray(r, dtype=float), [1., 1., 0.], [-0.5, -0.5, 0.], [1., 2., 3.]), ValueError)", "expect": "True", "hidden": True},
            {"call": "rank1_solve(CountingSolver([[2., 1.], [1., 3.]]), [1., 2.], [0., 1.], [1., 0.])",
             "expect": "np.linalg.solve(np.array([[2., 1.], [1., 3.]]) + np.outer([1., 2.], [0., 1.]), np.array([1., 0.]))", "tol": 1e-12, "hidden": True},
        ],
        "answer": r"""**Derivation.** Let $x = A^{-1}b$ and $z = A^{-1}u$, and try $y = x - \alpha z$:
$$(A + uv^\top)(x - \alpha z) = b + u\,(v^\top x) - \alpha u - \alpha u\,(v^\top z) = b \iff \alpha = \frac{v^\top x}{1 + v^\top z}.$$
This is the Sherman-Morrison formula $(A + uv^\top)^{-1} = A^{-1} - \dfrac{A^{-1}uv^\top A^{-1}}{1 + v^\top A^{-1}u}$ applied to $b$. It is valid iff $1 + v^\top A^{-1}u \ne 0$: by the matrix determinant lemma, $\det(A + uv^\top) = \det A\,(1 + v^\top A^{-1}u)$.

**Cost:** two solves with the existing factorization plus $O(n)$, instead of a fresh $O(n^3)$ factorization.

**Woodbury** generalizes to rank $k$: $(A + UCV^\top)^{-1} = A^{-1} - A^{-1}U(C^{-1} + V^\top A^{-1}U)^{-1}V^\top A^{-1}$, which costs one $k\times k$ solve.

**Numerics:** if $1 + v^\top z \approx 0$ the update is nearly singular and cancellation destroys accuracy. Chains of many rank-one updates accumulate error, so refactor periodically.

**ML uses:**
- Recursive least squares / online ridge: $P \leftarrow P - \dfrac{Pxx^\top P}{1 + x^\top Px}$ keeps $(X^\top X + \lambda I)^{-1}$ current per sample. LinUCB does exactly this.
- The BFGS inverse-Hessian update is a rank-two Woodbury update.
- Leave-one-out for ridge and kernel methods: deleting a point is a rank-one downdate, which gives the closed form $e_i/(1 - H_{ii})$.
- Low-rank-plus-diagonal covariances (factor models, inducing-point GPs) become $O(nk^2)$ via Woodbury.""",
        "links": [{"label": "Sherman-Morrison formula", "url": "https://en.wikipedia.org/wiki/Sherman%E2%80%93Morrison_formula"}],
        "source": _SRC_18065,
    },
    # ------------------------------------------------------------------ recall / math
    {
        "id": "math-svd-vs-eig",
        "type": "recall",
        "track": "math",
        "concept": "Eigen & SVD",
        "title": "SVD vs eigendecomposition",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Compare the eigendecomposition and the SVD: existence, orthogonality, and how they relate for a general real matrix $A$. When do they coincide, and when can eigenvalues badly misrepresent how much $A$ stretches vectors?""",
        "answer": r"""**Eigendecomposition** $A = V\Lambda V^{-1}$ needs a square, diagonalizable $A$; $V$ need not be orthogonal and $\Lambda$ can be complex. The spectral theorem upgrades it for symmetric (more generally normal) matrices: $A = Q\Lambda Q^\top$ with orthonormal $Q$ and real $\Lambda$.

**SVD** $A = U\Sigma V^\top$ exists for every $m\times n$ matrix, with orthonormal $U, V$ and $\sigma_i \ge 0$.

**Link:** $A^\top A = V\Sigma^2V^\top$ and $AA^\top = U\Sigma^2U^\top$: right/left singular vectors are eigenvectors of $A^\top A$ / $AA^\top$, and $\sigma_i^2$ are their eigenvalues (computing the SVD this way squares the condition number).

**Coincide** for symmetric PSD $A$. For symmetric indefinite $A$, $\sigma_i = |\lambda_i|$ (flip the sign of one singular vector). For normal $A$, $\sigma_i = |\lambda_i|$.

**Non-normal danger:** $\begin{bmatrix}0&1\\0&0\end{bmatrix}$ has eigenvalues 0 but $\sigma_{\max} = 1$. In general $\rho(A) \le \|A\|_2 = \sigma_{\max}$: the spectral radius governs $\|A^t\|$ asymptotically, while singular values govern one-step (and transient) growth. This matters for RNN / linear-recurrence stability and Jacobian products in deep nets. Numerical rank should be read from singular values, not eigenvalues.""",
        "key_points": [
            "eigendecomposition needs a square diagonalizable matrix; eigenvectors need not be orthogonal and eigenvalues can be complex",
            "SVD exists for any m×n matrix, with orthonormal U and V and nonnegative singular values",
            "right singular vectors are eigenvectors of AᵀA with eigenvalues σ_i² (left ones: AAᵀ)",
            "they coincide for symmetric PSD matrices; for symmetric/normal matrices σ_i = |λ_i|",
            "for non-normal matrices eigenvalues can understate stretching (e.g. [[0,1],[0,0]] has λ=0, σ=1); spectral radius ≤ spectral norm",
        ],
    },
    {
        "id": "math-rank-nullity",
        "type": "math",
        "track": "math",
        "concept": "Matrix basics",
        "title": "Four subspaces of a 5x8 rank-3 matrix",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""$A \in \mathbb R^{5\times 8}$ has rank 3. Give the dimensions of its four fundamental subspaces, the size and rank of $A^\top A$ (with a one-line proof), and describe the solution set of $Ax = b$.""",
        "answer": r"""- Column space $\mathrm{col}(A) \subset \mathbb R^5$: dim 3. Row space $\mathrm{row}(A) \subset \mathbb R^8$: dim 3.
- Null space: rank-nullity (rank + nullity = number of columns) gives $\dim\mathrm{null}(A) = 8 - 3 = 5$.
- Left null space $\mathrm{null}(A^\top) \subset \mathbb R^5$: $5 - 3 = 2$.
- $\mathrm{row}(A) \perp \mathrm{null}(A)$ and $\mathrm{col}(A) \perp \mathrm{null}(A^\top)$.

$A^\top A$ is $8\times8$ with rank 3, so singular. Proof: $A^\top Ax = 0 \Rightarrow x^\top A^\top A x = \|Ax\|^2 = 0 \Rightarrow Ax = 0$, so the null spaces agree and the ranks are equal.

$Ax = b$: solvable iff $b \in \mathrm{col}(A)$, a 3-dim subspace of $\mathbb R^5$ (a generic $b$ is not in it). If solvable, solutions are $x_p + \mathrm{null}(A)$, a 5-dim affine set. If not, least squares has a 5-dim affine set of minimizers; the minimum-norm one is $A^+b$, which lies in $\mathrm{row}(A)$.""",
        "key_points": [
            "col(A) has dim 3 in R^5 and row(A) has dim 3 in R^8",
            "null(A) has dim 8 − 3 = 5 by rank–nullity (rank + nullity = number of columns)",
            "left null space null(Aᵀ) has dim 5 − 3 = 2",
            "AᵀA is 8×8 with rank 3, because AᵀAx = 0 implies ‖Ax‖² = 0 so the null spaces agree",
            "Ax = b is solvable only if b ∈ col(A); then the solutions are x_p + null(A), a 5-dim affine set (min-norm solution A⁺b)",
        ],
    },
    {
        "id": "math-matrix-calculus-identities",
        "type": "math",
        "track": "math",
        "concept": "Matrix calculus",
        "title": "Core matrix-calculus identities",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Using the convention that $\partial f/\partial X$ has the same shape as $X$, derive:
(a) $\nabla_x (x^\top A x)$ for a general square $A$, and its Hessian;
(b) $\partial\,\mathrm{tr}(AX)/\partial X$;
(c) $\partial\,\mathrm{tr}(X^\top A X)/\partial X$;
(d) $\partial \log\det X/\partial X$ for invertible $X$.""",
        "answer": r"""Recipe: compute the differential, massage it into $df = \mathrm{tr}(G^\top dX)$, and read off $\partial f/\partial X = G$.

(a) $f = \sum_{ij} x_i A_{ij} x_j$, so $\partial f/\partial x_k = \sum_j A_{kj}x_j + \sum_i x_i A_{ik}$, i.e. $\nabla f = (A + A^\top)x$ ($= 2Ax$ if $A$ symmetric). Hessian $A + A^\top$. Only the symmetric part of $A$ matters in a quadratic form.

(b) $\mathrm{tr}(AX) = \sum_{ij} A_{ij}X_{ji}$, so $\partial/\partial X_{ji} = A_{ij}$: the gradient is $A^\top$.

(c) $d\,\mathrm{tr}(X^\top A X) = \mathrm{tr}(dX^\top AX) + \mathrm{tr}(X^\top A\,dX) = \mathrm{tr}(X^\top A^\top dX) + \mathrm{tr}(X^\top A\,dX)$, so the gradient is $(A + A^\top)X$.

(d) $d\log\det X = \mathrm{tr}(X^{-1}dX)$ (Jacobi's formula), so the gradient is $X^{-\top}$ ($= X^{-1}$ for symmetric $X$). This gives the Gaussian MLE for $\Sigma$ and the log-det terms in flows.

Sanity checks: shapes must match $X$, and (a) reduces to $2ax$ in 1-D.""",
        "key_points": [
            "∇ₓ xᵀAx = (A + Aᵀ)x, which is 2Ax for symmetric A",
            "Hessian of xᵀAx is A + Aᵀ",
            "∂ tr(AX)/∂X = Aᵀ",
            "∂ tr(XᵀAX)/∂X = (A + Aᵀ)X",
            "∂ log det X/∂X = X⁻ᵀ, from d log det X = tr(X⁻¹ dX)",
            "general recipe: write df = tr(Gᵀ dX) and read off the gradient G",
        ],
    },
    {
        "id": "math-ridge-closed-form",
        "type": "math",
        "track": "math",
        "concept": "Least squares & projections",
        "title": "Primal vs dual ridge: the push-through and Woodbury identities",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""For $X \in \mathbb R^{n\times d}$, $y \in \mathbb R^n$ and $L(w) = \|Xw - y\|^2 + \lambda\|w\|^2$ with $\lambda > 0$: derive the minimizer. Then prove the push-through identity $(X^\top X + \lambda I_d)^{-1}X^\top = X^\top(XX^\top + \lambda I_n)^{-1}$ and use it to write $w^*$ as a combination of the training points. When is each form cheaper, what does each tend to as $\lambda \to 0^+$ (for $n > d$ and for $n < d$), and how does the Woodbury identity generalize the trick?""",
        "answer": r"""**Primal.** $\nabla L = 2X^\top(Xw - y) + 2\lambda w = 0$ gives $w^* = (X^\top X + \lambda I_d)^{-1}X^\top y$. It is unique because the Hessian $2(X^\top X + \lambda I)$ is PD.

**Push-through.** Both sides of $X^\top(XX^\top + \lambda I_n) = (X^\top X + \lambda I_d)X^\top$ equal $X^\top XX^\top + \lambda X^\top$. Multiply on the left by $(X^\top X + \lambda I_d)^{-1}$ and on the right by $(XX^\top + \lambda I_n)^{-1}$:
$$w^* = X^\top\alpha,\qquad \alpha = (XX^\top + \lambda I_n)^{-1}y.$$
So $w^*$ lies in the row space of $X$ (the representer theorem). Predictions are $f(x) = \sum_i\alpha_i\langle x, x_i\rangle = k(x)^\top(K + \lambda I)^{-1}y$. Replace the inner products with a kernel and this is kernel ridge regression.

**Cost.** Primal $O(nd^2 + d^3)$, dual $O(n^2d + n^3)$: solve whichever system is smaller. When both $n$ and $d$ are large, use CG, random features or Nyström.

**$\lambda \to 0^+$:**
- $n > d$, full column rank: the primal form tends to OLS, $(X^\top X)^{-1}X^\top y$.
- $n < d$, full row rank: the dual form tends to $X^\top(XX^\top)^{-1}y = X^+y$, the minimum-norm interpolant (the solution gradient descent from 0 finds).
- In general the limit is $X^+y$.

**Woodbury:** $(A + UCV)^{-1} = A^{-1} - A^{-1}U(C^{-1} + VA^{-1}U)^{-1}VA^{-1}$. With $A = \lambda I_d$, $U = X^\top$, $C = I$, $V = X$, the $d\times d$ inverse becomes an $n\times n$ one: $(X^\top X + \lambda I)^{-1} = \tfrac1\lambda\big[I - X^\top(XX^\top + \lambda I)^{-1}X\big]$. The same move gives cheap Bayesian linear regression and GP posteriors, and inverses of low-rank-plus-diagonal covariances. (The SVD shrinkage view of ridge is in the ML track.)""",
        "key_points": [
            "w* = (XᵀX + λI)⁻¹Xᵀy from the normal equations; unique for λ > 0",
            "push-through proof: Xᵀ(XXᵀ + λI) = (XᵀX + λI)Xᵀ, then multiply by both inverses",
            "dual form w* = Xᵀ(XXᵀ + λI)⁻¹y: w is a combination of training points and predictions need only inner products (kernel ridge)",
            "solve the smaller system: O(nd² + d³) primal vs O(n²d + n³) dual",
            "λ → 0⁺ gives OLS when n > d and the min-norm interpolant X⁺y when n < d",
            "Woodbury turns a d×d inverse into an n×n one (low-rank-plus-diagonal, GP / Bayesian linear regression)",
        ],
    },
    {
        "id": "math-vjp-jacobian-transpose",
        "type": "recall",
        "track": "math",
        "concept": "Matrix calculus",
        "title": "Backprop multiplies by the Jacobian transpose",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Let $y = f(x)$ with $f:\mathbb R^n \to \mathbb R^m$ and a scalar loss $L(y)$. How do you get $\nabla_x L$ from $\nabla_y L$? Why is it the Jacobian **transpose** and not an inverse? Why does reverse mode beat forward mode for training, and what does it cost?""",
        "answer": r"""Chain rule: $\frac{\partial L}{\partial x_j} = \sum_i \frac{\partial L}{\partial y_i}\frac{\partial y_i}{\partial x_j}$, i.e. $\nabla_x L = J^\top \nabla_y L$ with $J = \partial y/\partial x \in \mathbb R^{m\times n}$. This is a vector-Jacobian product (VJP).

Why transpose: the gradient must map from output space $\mathbb R^m$ back to input space $\mathbb R^n$, and $J^\top$ is exactly that linear map (the adjoint). $J^{-1}$ need not exist ($m \ne n$, or singular) and would answer a different question: which input change produces a given output change.

For a composition $f_K\circ\cdots\circ f_1$: $\nabla_x L = J_1^\top J_2^\top\cdots J_K^\top \nabla L$, evaluated right to left as a chain of VJPs, never forming a Jacobian. Examples: $y = Wx$ gives $\nabla_x = W^\top g$ and $\nabla_W = g x^\top$; elementwise $\sigma$ gives $g\odot\sigma'(x)$.

Reverse mode: one backward pass (a small constant times the forward cost) yields the full gradient w.r.t. all parameters, because the output is a scalar. Forward mode (JVP, $Jv$) yields one directional derivative per pass, so $n$ passes. Rule: reverse when outputs $\ll$ inputs, forward when inputs $\ll$ outputs.

Cost of reverse mode: storing forward activations (memory). Gradient checkpointing trades recompute for memory.""",
        "key_points": [
            "∇ₓL = Jᵀ ∇_yL with J = ∂y/∂x of shape m×n (a vector–Jacobian product)",
            "the transpose maps the upstream gradient from output space R^m back to input space R^n; an inverse need not exist and answers a different question",
            "for a chain of layers the gradient is J_1ᵀ…J_Kᵀ g, evaluated right to left as VJPs without forming any Jacobian",
            "reverse mode needs one backward pass for a scalar loss regardless of parameter count; forward mode (JVP) needs one pass per input direction",
            "reverse mode must store forward activations (memory); gradient checkpointing trades compute for memory",
            "examples: y = Wx gives ∇ₓ = Wᵀg and ∇_W = g xᵀ; elementwise ops give g ⊙ σ'(x)",
        ],
    },
    {
        "id": "math-maxent-lagrange",
        "type": "math",
        "track": "math",
        "concept": "Optimization",
        "title": "Max entropy with a mean constraint gives softmax",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Among distributions $p$ over $K$ states with energies $E_1,\dots,E_K$, find the one of maximum entropy subject to $\sum_i p_iE_i = \mu$. Use Lagrange multipliers. Interpret the multiplier and justify that the stationary point is the global maximum.""",
        "answer": r"""Lagrangian:
$$\mathcal L = -\sum_i p_i\log p_i + \alpha\Big(\sum_i p_i - 1\Big) - \beta\Big(\sum_i p_iE_i - \mu\Big).$$
Stationarity: $-\log p_i - 1 + \alpha - \beta E_i = 0 \Rightarrow p_i = \frac{e^{-\beta E_i}}{Z(\beta)}$, $Z = \sum_j e^{-\beta E_j}$.

So the answer is the Boltzmann (Gibbs) distribution, i.e. a softmax with logits $-\beta E$. Normalization fixes $\alpha$; $\beta$ is chosen to satisfy the constraint. Since $-\frac{d\log Z}{d\beta} = \mathbb E_p[E]$ and $\frac{d}{d\beta}\mathbb E_p[E] = -\mathrm{Var}_p(E) < 0$, the mean energy is strictly monotone in $\beta$, so $\beta$ is unique for any attainable $\mu$.

$\beta$ is an inverse temperature: $\beta \to 0$ gives uniform (max entropy), $\beta \to \infty$ puts all mass on the minimum-energy state. Positivity constraints never bind because $-\log p$ blows up at 0.

Global optimality: entropy is strictly concave and the constraints are linear, so any stationary point is the unique global maximum.

Connections: exponential families are exactly the max-entropy distributions under moment constraints; the entropy-regularized RL policy $\pi(a|s) \propto \exp(Q(s,a)/\tau)$ and the KL-regularized RLHF optimum $\pi \propto \pi_{\text{ref}}e^{r/\beta}$ come from the same calculation.""",
        "key_points": [
            "Lagrangian with multipliers for normalization and for the mean-energy constraint",
            "stationarity gives −log p_i − 1 + α − βE_i = 0, so p_i = exp(−βE_i)/Z (Boltzmann/softmax)",
            "β is set by the constraint; mean energy is monotone in β (derivative −Var(E)), so it is unique",
            "β acts as inverse temperature: β→0 gives uniform, β→∞ concentrates on the minimum-energy state",
            "entropy is concave and the constraints are linear, so the stationary point is the global maximum",
        ],
    },
    {
        "id": "math-kkt-conditions",
        "type": "recall",
        "track": "math",
        "concept": "Optimization",
        "title": "KKT conditions and complementary slackness",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""State the KKT conditions for $\min f(x)$ s.t. $g_i(x) \le 0$, $h_j(x) = 0$. When are they necessary, and when sufficient? Illustrate complementary slackness with a standard ML model.""",
        "answer": r"""With Lagrangian $\mathcal L = f + \sum_i\mu_ig_i + \sum_j\lambda_jh_j$:
1. **Stationarity:** $\nabla f(x) + \sum_i\mu_i\nabla g_i(x) + \sum_j\lambda_j\nabla h_j(x) = 0$.
2. **Primal feasibility:** $g_i(x) \le 0$, $h_j(x) = 0$.
3. **Dual feasibility:** $\mu_i \ge 0$.
4. **Complementary slackness:** $\mu_ig_i(x) = 0$: a constraint that is not tight has zero multiplier.

Geometry: $-\nabla f$ lies in the cone spanned by the normals of the active constraints (plus the span of equality normals).

**Necessary** at a local minimum only under a constraint qualification (LICQ: active gradients linearly independent; for convex problems, Slater: a strictly feasible point exists). **Sufficient** for convex problems ($f, g_i$ convex, $h_j$ affine): any KKT point is a global minimum, and with Slater strong duality holds, so KKT $\Leftrightarrow$ optimal.

**SVM:** $\alpha_i\big(y_i(w^\top x_i + b) - 1 + \xi_i\big) = 0$, so $\alpha_i > 0$ only for points on or inside the margin: the support vectors. Hence $w = \sum_i\alpha_iy_ix_i$ is sparse in the data. Other instances: projection onto the simplex, water-filling, $\ell_1$ soft-thresholding, trust-region steps.""",
        "key_points": [
            "stationarity: ∇f + Σμ_i∇g_i + Σλ_j∇h_j = 0",
            "primal feasibility plus dual feasibility μ_i ≥ 0",
            "complementary slackness μ_i g_i(x) = 0, so inactive constraints have zero multiplier",
            "necessary at a local optimum only under a constraint qualification (LICQ, or Slater for convex problems)",
            "sufficient for convex problems; with Slater, strong duality holds and KKT is equivalent to optimality",
            "SVM: α_i > 0 only for points on or violating the margin, i.e. the support vectors",
        ],
    },
    {
        "id": "math-convexity-jensen",
        "type": "recall",
        "track": "math",
        "concept": "Optimization",
        "title": "Convexity, Jensen, KL >= 0 and the ELBO",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Give three equivalent characterizations of convexity for a twice-differentiable $f$. State Jensen's inequality and use it to show (a) $\mathrm{KL}(p\|q) \ge 0$ and (b) the ELBO lower-bounds $\log p(x)$. Is a neural network's training loss convex in its parameters?""",
        "answer": r"""Convexity (equivalent for twice-differentiable $f$ on a convex domain):
- chord above graph: $f(\theta x + (1-\theta)y) \le \theta f(x) + (1-\theta)f(y)$;
- tangent below graph: $f(y) \ge f(x) + \nabla f(x)^\top(y - x)$;
- Hessian PSD everywhere: $\nabla^2 f \succeq 0$.
Consequence: every local minimum is global; strict/strong convexity gives uniqueness.

Jensen: $f(\mathbb E[X]) \le \mathbb E[f(X)]$ for convex $f$ (reversed for concave, e.g. $\log$).

(a) $\mathrm{KL}(p\|q) = \mathbb E_p[-\log\frac{q}{p}] \ge -\log\mathbb E_p[\frac{q}{p}] = -\log\sum_x q(x) \ge 0$, with equality iff $p = q$.

(b) $\log p(x) = \log\mathbb E_{q(z)}\big[\frac{p(x,z)}{q(z)}\big] \ge \mathbb E_q[\log p(x,z) - \log q(z)] = \mathrm{ELBO}$; the gap is exactly $\mathrm{KL}(q(z)\|p(z|x))$.

Neural nets: the loss is convex in the logits (log-sum-exp, cross-entropy) and logistic regression is convex in $w$, but deep nets are non-convex in parameters. Simple witness: permuting hidden units gives two distinct minimizers $\theta_1, \theta_2$ with identical loss. Convexity would force every point on the segment between them to be a minimizer too, but the average $\tfrac12(\theta_1 + \theta_2)$ mixes unrelated units and generally has higher loss.""",
        "key_points": [
            "convex iff chord above graph, iff f(y) ≥ f(x) + ∇f(x)ᵀ(y − x), iff Hessian PSD everywhere",
            "Jensen: f(E[X]) ≤ E[f(X)] for convex f (reversed for concave functions like log)",
            "KL ≥ 0 via Jensen on −log: E_p[−log(q/p)] ≥ −log E_p[q/p] = 0",
            "log p(x) = log E_q[p(x,z)/q(z)] ≥ E_q[log p(x,z) − log q(z)] (the ELBO), with gap KL(q‖p(z|x))",
            "convexity makes every local minimum global",
            "NN losses are non-convex in parameters, e.g. hidden-unit permutation symmetry gives separated equivalent minima",
        ],
    },
    {
        "id": "math-min-norm-implicit-bias",
        "type": "math",
        "track": "math",
        "concept": "Least squares & projections",
        "title": "GD on underdetermined least squares finds the min-norm solution",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""$X \in \mathbb R^{n\times d}$ with $n < d$ and rank $n$. Run gradient descent on $\|Xw - y\|^2$ from $w_0 = 0$ with a small enough step. Infinitely many $w$ interpolate the data: which one does GD converge to, why, and what is its closed form? What changes if $w_0 \ne 0$?""",
        "answer": r"""The gradient $2X^\top(Xw - y)$ always lies in $\mathrm{row}(X) = \mathrm{col}(X^\top)$. Starting from $w_0 = 0$, every iterate stays in $\mathrm{row}(X)$.

The interpolating set is $w_p + \mathrm{null}(X)$, and $\mathrm{null}(X) \perp \mathrm{row}(X)$. Exactly one interpolant lies in the row space, and by Pythagoras it has the smallest norm (any other interpolant adds an orthogonal null-space component). So GD converges to the **minimum-$\ell_2$-norm** solution
$$w^\dagger = X^\top(XX^\top)^{-1}y = X^+y.$$
(Convergence needs $\eta < 1/\sigma_{\max}^2(X)$ for this loss; the Hessian is $2X^\top X$.)

If $w_0 \ne 0$, the null-space component of $w_0$ is never touched by any gradient, so GD converges to $X^+y + P_{\mathrm{null}(X)}w_0$: the interpolant closest to the initialization.

The same $w^\dagger$ is the $\lambda \to 0^+$ limit of ridge. This is the simplest example of the implicit bias of an optimizer: nothing in the loss prefers small norm, the algorithm does. It underlies the analysis of benign overfitting and double descent in linear models and the kernel (NTK) regime (min-RKHS-norm interpolant). For logistic loss on separable data, GD instead converges in direction to the max-margin (hard-margin SVM) solution.""",
        "key_points": [
            "the gradient 2Xᵀ(Xw − y) lies in the row space of X, so iterates from w₀ = 0 stay in row(X)",
            "interpolants form w_p + null(X), and null(X) is orthogonal to row(X)",
            "the unique interpolant in row(X) is the minimum-ℓ2-norm one: w = Xᵀ(XXᵀ)⁻¹y = X⁺y",
            "from nonzero w₀ the null-space component of w₀ is preserved (closest interpolant to the init)",
            "it equals the ridge solution as λ → 0⁺; an example of an optimizer's implicit bias",
        ],
    },
    {
        "id": "math-condition-number",
        "type": "math",
        "track": "math",
        "concept": "Linear systems",
        "title": "Condition number: how many digits does a solve lose?",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Define the 2-norm condition number $\kappa(A)$ and express it with singular values. For $Ax = b$ with a perturbation $\delta b$, bound $\|\delta x\|/\|x\|$ and say when the bound is attained. Why does least squares through the normal equations $A^\top Ax = A^\top b$ lose about twice as many digits as QR? With $\kappa(A) = 10^6$, roughly how many correct digits does each approach leave in float64, and in float32? Is $\det A$ a good test of near-singularity?""",
        "answer": r"""$\kappa(A) = \|A\|_2\|A^{-1}\|_2 = \sigma_{\max}/\sigma_{\min}$ (for a tall matrix with full column rank, $\sigma_1/\sigma_n$).

**Perturbation bound.** $A(x + \delta x) = b + \delta b$ gives $\delta x = A^{-1}\delta b$, so $\|\delta x\| \le \|\delta b\|/\sigma_{\min}$. Also $\|b\| \le \sigma_{\max}\|x\|$. Together:
$$\frac{\|\delta x\|}{\|x\|} \le \kappa(A)\,\frac{\|\delta b\|}{\|b\|}.$$
Equality holds when $b$ lies along the top left singular vector $u_1$ and $\delta b$ along $u_n$. Perturbing $A$ gives the same factor to first order.

**Digits.** A backward-stable algorithm (LU with pivoting, Cholesky, Householder QR) returns the exact solution of a problem perturbed by $\sim\varepsilon_{\text{mach}}$. The forward error is therefore $\sim\kappa\,\varepsilon_{\text{mach}}$: you lose about $\log_{10}\kappa$ digits.

**Normal equations.** $\kappa(A^\top A) = \kappa(A)^2$, so the error is $\sim\kappa^2\varepsilon$ no matter how carefully you solve. QR or SVD works on $A$ directly: error $\sim\kappa\varepsilon$, plus a $\kappa^2\varepsilon\tan\theta$ term only when the residual is large.

With $\kappa = 10^6$:
- float64 ($\varepsilon \approx 1.1\times10^{-16}$): QR keeps about 10 digits, normal equations about 4.
- float32 ($\varepsilon \approx 6\times10^{-8}$): QR keeps about 1 digit; normal equations give garbage, since $\kappa^2 = 10^{12} \gg 1/\varepsilon$.

**Determinant: no.** $\det(0.1I_{100}) = 10^{-100}$ but $\kappa = 1$, while $\begin{psmallmatrix}1 & 10^{10}\\ 0 & 1\end{psmallmatrix}$ has $\det = 1$ and $\kappa \approx 10^{20}$. Use singular values.

**ML relevance:**
- Hilbert(7) has $\kappa \approx 4.8\times10^8$.
- GP kernel matrices with near-duplicate inputs are ill-conditioned; add jitter $\epsilon I$.
- Ridge improves $\kappa$ to $(\sigma_{\max}^2 + \lambda)/(\sigma_{\min}^2 + \lambda)$, and feature standardization helps too.
- bf16 keeps only 2-3 significant decimal digits ($\varepsilon = 2^{-8}$), so solves, inverses and Cholesky factorizations should run in fp32 or fp64.
- For optimization, the Hessian's $\kappa$ sets gradient-descent speed (optimization track).""",
        "key_points": [
            "κ(A) = ‖A‖₂‖A⁻¹‖₂ = σ_max/σ_min",
            "‖δx‖/‖x‖ ≤ κ(A)·‖δb‖/‖b‖, attained with b along u₁ and δb along u_n",
            "backward-stable solvers give forward error ~ κ·ε_mach, i.e. lose about log₁₀ κ digits",
            "normal equations square the condition number: κ(AᵀA) = κ(A)², so error ~ κ²ε versus ~κε for QR/SVD",
            "κ = 1e6: float64 keeps ~10 digits with QR vs ~4 with normal equations; float32 keeps ~1 with QR and nothing with normal equations",
            "det is a bad singularity test (scales like cⁿ); use singular values / κ",
        ],
        "links": [{"label": "Condition number", "url": "https://en.wikipedia.org/wiki/Condition_number"}],
        "source": _SRC_18065,
    },
    {
        "id": "math-psd-closure",
        "type": "recall",
        "track": "math",
        "concept": "Decompositions",
        "title": "Positive semidefinite matrices: tests and closure rules",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Give equivalent tests for a symmetric matrix to be positive semidefinite (PSD). If $A$ and $B$ are PSD, which of these are always PSD: $A + B$, $AB$, the Hadamard product $A\circ B$, $C^\top AC$ for any $C$, $A^{-1}$ (if invertible)? How does a Schur complement test PSD-ness of a block matrix? Why do these rules matter for kernels and covariances, and why is $nI - \mathbf 1\mathbf 1^\top$ PSD?""",
        "answer": r"""**Tests** (symmetric $S$), all equivalent:
- $x^\top Sx \ge 0$ for all $x$;
- every eigenvalue is $\ge 0$;
- $S = B^\top B$ for some $B$ (a Gram matrix; take $B = S^{1/2}$);
- every **principal** minor is $\ge 0$.

For strict PD it is enough that the **leading** principal minors are $> 0$ (Sylvester). For PSD the leading ones are not enough: $\mathrm{diag}(0, -1)$ passes them. In practice, Cholesky is the cheapest PD test.

**Closure:**
- $A + B$ and $\alpha A$ ($\alpha \ge 0$): yes, add the quadratic forms.
- $C^\top AC$: yes, since $x^\top C^\top ACx = (Cx)^\top A(Cx) \ge 0$. So $\mathrm{Cov}(Cx) = C\Sigma C^\top$ is PSD.
- $AB$: generally not even symmetric, so not PSD. Its eigenvalues are still real and $\ge 0$, because for $A \succ 0$ it is similar to $A^{1/2}BA^{1/2}$.
- $A\circ B$: yes, by the **Schur product theorem** ($A\circ B$ is a principal submatrix of $A\otimes B$, which is PSD).
- $A^{-1}$ for $A \succ 0$: yes, with eigenvalues $1/\lambda_i$.

**Schur complement:** for $A \succ 0$, $\begin{psmallmatrix}A & B\\ B^\top & C\end{psmallmatrix} \succeq 0 \iff C - B^\top A^{-1}B \succeq 0$. This is also the Gaussian conditional covariance.

**Kernels:** a valid kernel must give a PSD Gram matrix on every point set. Valid kernels are closed under sums, positive scaling, products (Schur) and limits. Hence:
- the polynomial kernel $(x^\top y + c)^d$ is valid;
- $\exp(k)$ is valid (a power series with nonnegative coefficients);
- the RBF kernel factors as $f(x)\,e^{x^\top y/\sigma^2}f(y)$ with $f(x) = e^{-\|x\|^2/2\sigma^2}$, so it is valid.

**$nI - \mathbf 1\mathbf 1^\top$:** $\mathbf 1\mathbf 1^\top$ has eigenvalues $n$ (on $\mathbf 1$) and $0$ ($n-1$ times), so $nI - \mathbf 1\mathbf 1^\top$ has eigenvalues $0$ and $n$. Equivalently $x^\top(nI - \mathbf 1\mathbf 1^\top)x = n\sum_i x_i^2 - (\sum_i x_i)^2 \ge 0$ is Cauchy-Schwarz. It is $n$ times the centering matrix.

**Numerics:** floating-point "PSD" matrices have eigenvalues like $-10^{-12}$. Repair them by clipping eigenvalues or adding jitter $\epsilon I$.""",
        "key_points": [
            "PSD ⇔ xᵀSx ≥ 0 ∀x ⇔ all eigenvalues ≥ 0 ⇔ S = BᵀB (Gram); leading minors suffice only for strict PD",
            "A + B and CᵀAC are PSD (so covariances CΣCᵀ are PSD)",
            "AB is generally not symmetric, hence not PSD, though its eigenvalues are nonnegative",
            "Hadamard product A∘B is PSD (Schur product theorem), which makes products of kernels valid kernels",
            "block matrix with A ≻ 0 is PSD iff the Schur complement C − BᵀA⁻¹B is PSD",
            "nI − 11ᵀ has eigenvalues 0 and n (n−1 times), so it is PSD (Cauchy–Schwarz / centering matrix)",
        ],
        "links": [{"label": "Schur product theorem", "url": "https://en.wikipedia.org/wiki/Schur_product_theorem"}],
        "source": _SRC_18065,
    },
    {
        "id": "math-norms-lipschitz",
        "type": "math",
        "track": "math",
        "concept": "Matrix basics",
        "title": "Matrix norms and the Lipschitz constant of a network",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""For $A\in\mathbb R^{m\times n}$ with singular values $\sigma_i$ and rank $r$, express the spectral norm $\|A\|_2$, the Frobenius norm and the nuclear norm through the $\sigma_i$, and prove $\|A\|_2 \le \|A\|_F \le \sqrt r\,\|A\|_2$. Show that both norms are submultiplicative. Bound the Lipschitz constant of $f(x) = W_3\,\phi(W_2\,\phi(W_1x))$ for a 1-Lipschitz activation $\phi$, explain how spectral normalization enforces a bound, and say why the bound is usually loose.""",
        "answer": r"""**Norms via singular values:**
- $\|A\|_2 = \max_{\|x\|=1}\|Ax\| = \sigma_1$;
- $\|A\|_F = \sqrt{\sum_{ij}A_{ij}^2} = \sqrt{\mathrm{tr}A^\top A} = \sqrt{\sum_i\sigma_i^2}$;
- $\|A\|_* = \sum_i\sigma_i$, the convex surrogate for rank and the dual of the spectral norm.

All three are unitarily invariant. Since $\sigma_1^2 \le \sum_{i\le r}\sigma_i^2 \le r\sigma_1^2$, we get $\|A\|_2 \le \|A\|_F \le \sqrt r\,\|A\|_2$.

**Submultiplicativity:**
- Spectral: $\|ABx\| \le \|A\|_2\|Bx\| \le \|A\|_2\|B\|_2\|x\|$.
- Frobenius: Cauchy-Schwarz on row $i$ of $A$ and column $j$ of $B$ gives $|(AB)_{ij}|^2 \le \|a_i\|^2\|b_j\|^2$. Summing over $i, j$ gives $\|AB\|_F \le \|A\|_F\|B\|_F$.

**Lipschitz bound.** $\mathrm{Lip}(g\circ h) \le \mathrm{Lip}(g)\,\mathrm{Lip}(h)$, a linear map has $\mathrm{Lip} = \|W\|_2$, and ReLU, tanh and GELU-like activations are (about) 1-Lipschitz. So
$$\mathrm{Lip}(f) \le \|W_3\|_2\,\|W_2\|_2\,\|W_1\|_2.$$

**Spectral normalization** (Miyato et al., 2018) divides each $W$ by an estimate of $\sigma_1(W)$, obtained from one power-iteration step per training step with a persistent vector $u$. Each layer becomes about 1-Lipschitz, so the whole net does. Uses:
- GAN discriminators (the Lipschitz constraint of WGAN-style critics);
- certified $\ell_2$ robustness, since margin divided by Lipschitz constant gives a certified radius;
- invertible ResNets, which need $\mathrm{Lip}(g) < 1$ in every residual branch.

**Why loose:**
- The top singular directions of consecutive layers rarely align, and ReLU masks shrink the active Jacobian, so $\|J_f(x)\|_2$ at real inputs is far below the product.
- Computing the exact Lipschitz constant of a ReLU network is NP-hard.

Frobenius control (what weight decay does) is a looser surrogate for the spectral norm, by up to $\sqrt r$. A convolution's operator norm is not the kernel's norm; for circular convolutions it is $\max_k|\hat c_k|$ over the Fourier coefficients.""",
        "key_points": [
            "‖A‖₂ = σ₁, ‖A‖_F = √(Σσᵢ²) = √tr(AᵀA), nuclear norm = Σσᵢ",
            "σ₁² ≤ Σσᵢ² ≤ rσ₁² gives ‖A‖₂ ≤ ‖A‖_F ≤ √r‖A‖₂",
            "‖AB‖_F ≤ ‖A‖_F‖B‖_F by Cauchy–Schwarz on rows×columns; ‖AB‖₂ ≤ ‖A‖₂‖B‖₂",
            "Lip(W₃φW₂φW₁) ≤ ‖W₃‖₂‖W₂‖₂‖W₁‖₂ for 1-Lipschitz φ (composition multiplies Lipschitz constants)",
            "spectral normalization divides W by σ₁ estimated with one power-iteration step per update (GANs, certified robustness, invertible ResNets)",
            "the product bound is loose because singular directions don't align and activations shrink the Jacobian; exact Lipschitz constant of ReLU nets is NP-hard",
        ],
        "links": [{"label": "Spectral normalization (Miyato et al., 2018)", "url": "https://arxiv.org/abs/1802.05957"}],
        "source": _SRC_18065,
    },
    {
        "id": "math-circulant-dft",
        "type": "math",
        "track": "math",
        "concept": "Structured & randomized methods",
        "title": "Circulant matrices, convolution and the DFT",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Let $P$ be the $n\times n$ cyclic shift ($Pe_k = e_{k+1 \bmod n}$) and $C = c_0I + c_1P + \dots + c_{n-1}P^{n-1}$ a circulant matrix. Find the eigenvalues and eigenvectors of $P$ and of $C$, and show that $Cx$ is the circular convolution $c \circledast x$. What does this give for the cost of $Cx$ and $C^{-1}x$, and for whether circulants commute? Find the eigenvalues of the $4\times4$ matrix $I + P + P^2 + P^3$. How does this connect to convolution layers and long convolutions in sequence models?""",
        "answer": r"""**Shift.** $(Px)_j = x_{j-1}$. Take Fourier vectors $(f_k)_j = \omega^{jk}$ with $\omega = e^{2\pi i/n}$. Then $(Pf_k)_j = \omega^{(j-1)k} = \omega^{-k}(f_k)_j$, so $P$ has eigenvalues $\omega^{-k}$, the $n$-th roots of unity, consistent with $P^n = I$.

**Circulant.** $C = \sum_mc_mP^m$ has the same eigenvectors, with eigenvalues
$$\lambda_k = \sum_mc_m\omega^{-mk} = \hat c_k,$$
the DFT of the first column $c$. So $C = F^{-1}\mathrm{diag}(\hat c)F$: every circulant is diagonalized by the same Fourier basis, and hence **all circulants commute**.

**Convolution.** $(Cx)_j = \sum_mc_mx_{j-m \bmod n} = (c\circledast x)_j$, and in the Fourier basis this is $\hat c\odot\hat x$ (the convolution theorem).

**Cost:** $Cx$ in $O(n\log n)$ by FFT. $C^{-1}x = \mathrm{IFFT}(\hat x/\hat c)$, which exists iff no $\hat c_k = 0$. The spectral norm is $\max_k|\hat c_k|$.

**Example.** $c = (1,1,1,1)$ gives $\hat c_0 = 4$ and $\hat c_k = 0$ for $k = 1, 2, 3$, so the eigenvalues are $\{4, 0, 0, 0\}$. Indeed $I + P + P^2 + P^3 = \mathbf 1\mathbf 1^\top$, which has rank 1.

**Convolution in ML:**
- A linear (non-circular) convolution is a Toeplitz matrix. Zero-pad to length $\ge n + k - 1$ and it embeds in a circulant, so FFT convolution is exact.
- CNN layers are block-Toeplitz. Translation equivariance means commuting with shifts, and the matrices that commute with $P$ are exactly the circulants (polynomials in $P$, because $P$ has distinct eigenvalues).
- Long-convolution sequence models (S4's convolutional mode, H3, Hyena) apply length-$L$ filters in $O(L\log L)$ via FFT. FNet replaces attention with Fourier transforms.""",
        "key_points": [
            "the cyclic shift P has the n-th roots of unity as eigenvalues with Fourier vectors as eigenvectors",
            "a circulant C = Σc_mP^m has the same eigenvectors and eigenvalues equal to the DFT of its first column c",
            "Cx is circular convolution c ⊛ x, which is elementwise multiplication ĉ ⊙ x̂ in the Fourier domain",
            "Cx and C⁻¹x cost O(n log n) via FFT; all circulants commute (shared Fourier eigenbasis)",
            "I + P + P² + P³ = 11ᵀ with eigenvalues 4, 0, 0, 0",
            "linear convolution is Toeplitz and embeds in a zero-padded circulant; long convolutions (S4/Hyena) and FNet use the FFT",
        ],
        "links": [{"label": "Circulant matrix", "url": "https://en.wikipedia.org/wiki/Circulant_matrix"}],
        "source": _SRC_18065,
    },
    {
        "id": "math-puzzle-tridiagonal-det",
        "type": "puzzle",
        "track": "math",
        "concept": "Eigen & SVD",
        "title": "Determinant of a tridiagonal matrix via a recurrence",
        "difficulty": "medium",
        "priority": 1,
        "prompt": r"""$A_n$ is the $n\times n$ tridiagonal matrix with 3 on the main diagonal, 2 on the diagonal above it and 1 on the diagonal below it. What is $\det(A_{10})$?""",
        "final_answer": "2047",
        "accept": ["2047", "2047.0", "2^11 - 1"],
        "answer_tol": 1e-6,
        "answer": r"""Expand along the first row. The $(1,1)$ cofactor is $D_{n-1}$. The $(1,2)$ entry 2 pairs with a minor whose first column holds only the subdiagonal 1, which leaves $D_{n-2}$. So
$$D_n = 3D_{n-1} - 2\cdot1\cdot D_{n-2},\qquad D_1 = 3,\ D_2 = 7.$$
Write it as $\begin{psmallmatrix}D_n\\ D_{n-1}\end{psmallmatrix} = \begin{psmallmatrix}3 & -2\\ 1 & 0\end{psmallmatrix}\begin{psmallmatrix}D_{n-1}\\ D_{n-2}\end{psmallmatrix}$. The companion matrix has characteristic polynomial $\lambda^2 - 3\lambda + 2$, with roots 1 and 2. Hence $D_n = \alpha2^n + \beta$, and the initial values give $D_n = 2^{n+1} - 1$. So $D_{10} = 2047$ ($D_3 = 15$, $D_5 = 63$).

Notes:
- Only the product of the off-diagonals (here $2\cdot1$) matters.
- The eigenvalues of a tridiagonal Toeplitz matrix are $a + 2\sqrt{bc}\cos\frac{k\pi}{n+1}$, and their product is the same $2^{n+1} - 1$.
- The general lesson: a linear recurrence grows like the top eigenvalue of its companion matrix. This is the same logic as Fibonacci, linear RNNs and SSM state transitions.""",
        "links": [{"label": "MIT 18.06 Fall 2006 exams", "url": "https://web.mit.edu/18.06/www/Fall06/examsF06.html"}],
        "source": "https://web.mit.edu/18.06/www/Fall06/final-sols-1806-F06.pdf",
    },
]
