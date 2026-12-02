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
        "id": "math-det-elimination",
        "type": "code",
        "track": "math",
        "concept": "Linear systems",
        "title": "Determinant by Gaussian elimination",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `det(A)` for a square matrix using Gaussian elimination with **partial pivoting** in $O(n^3)$ (no `np.linalg`).

- `A`: array-like `(n, n)`, `n >= 1`. Return a Python `float`.
- Each row swap flips the sign; the determinant is $\pm\prod_i U_{ii}$.
- If the best available pivot in a column has absolute value `< 1e-12`, return `0.0`.

**Example**
```
det([[1, 2], [3, 4]])  ->  -2.0
det([[0, 1], [1, 0]])  ->  -1.0     # needs a row swap
```""",
        "starter": "def det(A):\n    import numpy as np\n    pass\n",
        "solution": r"""def det(A):
    import numpy as np
    U = np.array(A, dtype=float)
    n = U.shape[0]
    sign, d = 1.0, 1.0
    for c in range(n):
        p = c + int(np.argmax(np.abs(U[c:, c])))
        if abs(U[p, c]) < 1e-12:
            return 0.0
        if p != c:
            U[[c, p]] = U[[p, c]]
            sign = -sign
        d *= U[c, c]
        U[c + 1:, c:] -= np.outer(U[c + 1:, c] / U[c, c], U[c, c:])
    return float(sign * d)
""",
        "tests": [
            {"call": "det([[1, 2], [3, 4]])", "expect": "-2.0"},
            {"call": "det([[0, 1], [1, 0]])", "expect": "-1.0"},
            {"call": "det([[2, 4], [1, 2]])", "expect": "0.0", "tol": 1e-9},
            {"call": "det([[5]])", "expect": "5.0", "hidden": True},
            {"call": "det([[1, 2, 3], [4, 5, 6], [7, 8, 10]])", "expect": "-3.0", "tol": 1e-9, "hidden": True},
            {"call": "(lambda A: (det(A), np.linalg.det(A)))(np.random.randn(6, 6))",
             "check": "abs(out[0] - out[1]) < 1e-9 * max(1.0, abs(out[1]))", "hidden": True},
            {"call": "det([[0, 0, 2], [0, 3, 0], [4, 0, 0]])", "expect": "-24.0", "hidden": True},
        ],
        "answer": r"""Reduce to upper-triangular $U$ with row swaps: $PA = LU$, so $\det A = (-1)^{\#\text{swaps}}\prod_i U_{ii}$ (L has unit diagonal). Cost $\tfrac{2}{3}n^3$ FLOPs; cofactor expansion is $O(n!)$ and never used.

Partial pivoting (largest-magnitude pivot in the column) is needed both for zero pivots (`[[0,1],[1,0]]`) and for stability: small pivots create huge multipliers that amplify round-off.

Practical points:
- Products of $n$ diagonal entries overflow or underflow quickly; use `slogdet` ($\sum \log|U_{ii}|$ plus a sign). Gaussian log-likelihoods, GP marginal likelihoods and normalizing flows ($\log|\det J|$) all work in log space; flows design triangular Jacobians so this is $O(n)$.
- $\det$ is a poor test for near-singularity: $\det(0.1 I_{100}) = 10^{-100}$ for a perfectly conditioned matrix. Use singular values or the condition number instead.""",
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
        "id": "math-finite-diff-grad",
        "type": "code",
        "track": "math",
        "concept": "Matrix calculus",
        "title": "Gradient check with central differences",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `num_grad(f, x, h=1e-5)`: the central-difference gradient of a scalar function.

$$\frac{\partial f}{\partial x_i} \approx \frac{f(x + h e_i) - f(x - h e_i)}{2h}$$

- `f`: callable taking an array shaped like `x` and returning a scalar.
- `x`: array of **any shape** (vector, matrix, ...), possibly of integer dtype.
- Return a float array with the same shape as `x`.
- Do not modify the caller's `x`.

**Example**
```
num_grad(lambda x: float(np.sum(x ** 2)), np.array([1., -2., 3.]))  ->  array([ 2., -4.,  6.])
```""",
        "starter": "def num_grad(f, x, h=1e-5):\n    import numpy as np\n    pass\n",
        "solution": r"""def num_grad(f, x, h=1e-5):
    import numpy as np
    x = np.array(x, dtype=float)          # copy: never touch the caller's array, avoid int truncation
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + h
        fp = f(x)
        x[i] = old - h
        fm = f(x)
        x[i] = old
        g[i] = (fp - fm) / (2 * h)
    return g
""",
        "tests": [
            {"call": "num_grad(lambda x: float(np.sum(x ** 2)), np.array([1., -2., 3.]))", "expect": "np.array([2., -4., 6.])", "tol": 1e-6},
            {"call": "num_grad(lambda x: float(x @ x), np.array([1, 2]))", "expect": "np.array([2., 4.])", "tol": 1e-6},
            {"call": "num_grad(lambda W: float(np.sum(np.sin(W))), np.arange(6.).reshape(2, 3) / 3)", "expect": "np.cos(np.arange(6.).reshape(2, 3) / 3)", "tol": 1e-7, "hidden": True},
            {"call": "num_grad(lambda z: float(np.log(np.sum(np.exp(z)))), np.array([0.5, -1., 2.]))",
             "expect": "np.exp([0.5, -1., 2.]) / np.exp([0.5, -1., 2.]).sum()", "tol": 1e-7, "hidden": True},
            {"call": "(lambda x0: (lambda before: (num_grad(lambda x: float((x ** 3).sum()), x0), before, x0))(x0.copy()))(np.array([1., -2., 0.5]))",
             "check": "np.allclose(out[0], 3 * out[1] ** 2, atol=1e-6) and np.array_equal(out[1], out[2])", "hidden": True},
        ],
        "answer": r"""Taylor: $f(x \pm h) = f \pm hf' + \tfrac{h^2}{2}f'' \pm \tfrac{h^3}{6}f''' + \dots$, so the central difference has truncation error $O(h^2)$ (forward difference: $O(h)$). Round-off error is $\sim \varepsilon |f| / h$; balancing gives $h \approx \varepsilon^{1/3} \approx 10^{-5}$ in float64 (forward: $\varepsilon^{1/2} \approx 10^{-8}$). Always gradient-check in float64.

Compare with the relative error $\frac{|g_a - g_n|}{\max(|g_a| + |g_n|, \text{tiny})}$: $\sim10^{-7}$ is good, $>10^{-3}$ is a bug.

Pitfalls: non-differentiable points (ReLU at 0, max, abs) give spurious mismatches; randomness (dropout) must be fixed; batch-dependent layers (BatchNorm) couple examples; integer inputs silently truncate $x + h$; forgetting to restore $x_i$.

Cost is $2n$ function evaluations, so for big models check a random subset of coordinates or a random direction: $\frac{f(x + hv) - f(x - hv)}{2h} \approx \nabla f^\top v$. The complex-step trick $\mathrm{Im}\,f(x + ih)/h$ has no cancellation error and allows $h = 10^{-20}$.""",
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
        "title": "Least-squares and ridge gradients, primal and dual",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""For $X \in \mathbb R^{n\times d}$, $y \in \mathbb R^n$ and $L(w) = \|Xw - y\|^2 + \lambda\|w\|^2$: derive $\nabla L$, the closed-form minimizer, and an equivalent form that inverts an $n\times n$ matrix instead of $d\times d$. When is the minimizer unique, and what does ridge do in the SVD basis of $X$?""",
        "answer": r"""$\nabla L = 2X^\top(Xw - y) + 2\lambda w$. Setting it to zero gives the normal equations $(X^\top X + \lambda I)w = X^\top y$, so
$$w^* = (X^\top X + \lambda I_d)^{-1}X^\top y.$$
Push-through identity $(X^\top X + \lambda I)^{-1}X^\top = X^\top(XX^\top + \lambda I)^{-1}$ gives
$$w^* = X^\top(XX^\top + \lambda I_n)^{-1}y = X^\top\alpha,$$
the dual / kernel-ridge form: predictions are $k(x)^\top(K + \lambda I)^{-1}y$ with $K = XX^\top$. Cost $O(nd^2 + d^3)$ vs $O(n^2d + n^3)$: use whichever of $n, d$ is smaller.

Uniqueness: the Hessian is $2(X^\top X + \lambda I)$, PD for any $\lambda > 0$, so the minimizer is always unique; for $\lambda = 0$ it requires full column rank ($n \ge d$, rank $d$).

SVD $X = \sum_i \sigma_i u_i v_i^\top$: $w^* = \sum_i \frac{\sigma_i}{\sigma_i^2 + \lambda}(u_i^\top y)v_i$. Ridge shrinks directions with small $\sigma_i$ (low variance, noisy) the most, and improves the Hessian condition number to $(\sigma_{\max}^2 + \lambda)/(\sigma_{\min}^2 + \lambda)$. As $\lambda \to 0^+$ it converges to the min-norm solution $X^+y$.""",
        "key_points": [
            "gradient is 2Xᵀ(Xw − y) + 2λw",
            "normal equations (XᵀX + λI)w = Xᵀy, so w* = (XᵀX + λI)⁻¹Xᵀy",
            "push-through identity gives w* = Xᵀ(XXᵀ + λI)⁻¹y, an n×n solve (kernel ridge / dual form)",
            "unique for any λ > 0 since the Hessian 2(XᵀX + λI) is PD; for λ = 0 requires full column rank",
            "in the SVD basis each component is scaled by σ_i/(σ_i² + λ), shrinking small-σ directions most",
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
        "id": "math-gd-conditioning",
        "type": "math",
        "track": "math",
        "concept": "Optimization",
        "title": "Gradient descent rate on a quadratic",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Gradient descent with constant step $\eta$ on $f(x) = \tfrac12x^\top Hx$, $H \succ 0$ with eigenvalues $\mu = \lambda_{\min} \le \dots \le \lambda_{\max} = L$. Derive the error dynamics, the range of $\eta$ that converges, the optimal constant $\eta$, and the resulting rate and iteration count in terms of $\kappa = L/\mu$. What does momentum change?""",
        "answer": r"""$x_{t+1} = x_t - \eta Hx_t = (I - \eta H)x_t$. In the eigenbasis of $H$ each coordinate evolves independently: $c_i^{(t)} = (1 - \eta\lambda_i)^t c_i^{(0)}$.

Convergence iff $|1 - \eta\lambda_i| < 1$ for all $i$ $\Leftrightarrow 0 < \eta < 2/L$. The largest curvature caps the step size.

Rate $= \max_i|1 - \eta\lambda_i| = \max(|1 - \eta\mu|, |1 - \eta L|)$, minimized when $1 - \eta\mu = \eta L - 1$:
$$\eta^* = \frac{2}{L + \mu},\qquad \rho^* = \frac{L - \mu}{L + \mu} = \frac{\kappa - 1}{\kappa + 1}.$$
Since $\log(1/\rho^*) \approx 2/\kappa$, reaching error $\epsilon$ takes $\approx \frac{\kappa}{2}\log\frac1\epsilon = O(\kappa\log\frac1\epsilon)$ steps. With $\eta = 1/L$ the rate is $1 - 1/\kappa$. The slow directions are the low-curvature ones.

Momentum (heavy ball with tuned $\eta, \beta$) achieves $\frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}$, i.e. $O(\sqrt\kappa\log\frac1\epsilon)$, optimal for first-order methods on quadratics; Nesterov gets $1 - 1/\sqrt\kappa$ on general strongly convex smooth functions.

Takeaways: preconditioning (Newton, Adam's diagonal scaling, Shampoo) aims to shrink the effective $\kappa$; normalization layers improve conditioning. In neural-net training, full-batch GD drives the sharpness $\lambda_{\max}$ up to about $2/\eta$ and then hovers there ("edge of stability").""",
        "key_points": [
            "error evolves as e_{t+1} = (I − ηH)e_t, so each eigendirection scales by (1 − ηλ_i) per step",
            "converges iff 0 < η < 2/L",
            "optimal constant step η* = 2/(L + μ) gives contraction (κ − 1)/(κ + 1) per step",
            "iterations to reach accuracy ε scale as O(κ log(1/ε))",
            "momentum improves the dependence to √κ: rate (√κ − 1)/(√κ + 1)",
            "large-curvature directions cap the step size while small-curvature ones converge slowly; preconditioning reduces κ",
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
]
