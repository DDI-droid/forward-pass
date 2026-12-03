# Forward Pass content: track "theory" (learning theory + information theory).

ITEMS = [
    # ------------------------------------------------------------------ code
    {
        "id": "thy-rademacher-finite",
        "type": "code",
        "track": "theory",
        "concept": "Rademacher & uniform convergence",
        "title": "Empirical Rademacher complexity of a finite class",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `empirical_rademacher(H, sigmas)`.

- `H`: array-like of shape `(k, m)`. Row $j$ is hypothesis $h_j$ evaluated on the fixed sample $S = (x_1,\dots,x_m)$ (real values, often $\pm 1$).
- `sigmas`: array-like of shape `(T, m)` with entries $\pm 1$: $T$ fixed Monte Carlo draws of the Rademacher signs.

Return a tuple `(estimate, massart)` of floats:
$$\text{estimate} = \frac1T\sum_{t=1}^T \max_{j}\ \frac1m\sum_{i=1}^m \sigma_{ti}\,H_{ji},
\qquad
\text{massart} = \frac{\max_j \lVert H_j\rVert_2\,\sqrt{2\ln k}}{m}.$$
The first is a Monte Carlo estimate of $\hat{\mathfrak R}_S(\mathcal H)=\mathbb E_\sigma \sup_h \frac1m\sum_i\sigma_i h(x_i)$ (no absolute value). The second is Massart's finite-class upper bound on it. With few draws the estimate can exceed the bound, which only bounds the expectation.

**Example**
```
H = [[1,1],[1,-1],[-1,1],[-1,-1]]          # all labelings of 2 points
empirical_rademacher(H, H)  ->  (1.0, 1.1774100225154747)
```
Constraints: $k, T \ge 1$, $m \ge 1$.""",
        "starter": "def empirical_rademacher(H, sigmas):\n    import numpy as np\n    pass\n",
        "solution": """def empirical_rademacher(H, sigmas):
    import numpy as np
    import math
    H = np.asarray(H, dtype=float)
    S = np.asarray(sigmas, dtype=float)
    m = H.shape[1]
    corr = S @ H.T / m                      # (T, k): correlation of each h with each sign draw
    est = float(corr.max(axis=1).mean())    # sup over h per draw, then average over draws
    norm = float(np.sqrt((H ** 2).sum(axis=1)).max())
    massart = norm * math.sqrt(2 * math.log(H.shape[0])) / m
    return est, massart
""",
        "tests": [
            {"call": "empirical_rademacher([[1,1],[1,-1],[-1,1],[-1,-1]], [[1,1],[1,-1],[-1,1],[-1,-1]])", "expect": "(1.0, 1.1774100225154747)"},
            {"call": "empirical_rademacher([[1,1,1]], [[1,-1,1],[-1,-1,1]])", "expect": "(0.0, 0.0)"},
            {"call": "empirical_rademacher([[1,-1,1,1],[-1,1,-1,-1]], [[1,1,1,1],[1,-1,1,-1],[-1,-1,1,1],[1,-1,-1,1],[-1,1,-1,-1]])", "expect": "(0.6, 0.5887050112577373)", "hidden": True},
            {"call": "empirical_rademacher([[0.5,-0.5,1.0],[1.0,1.0,-1.0],[0.0,0.2,0.0]], [[1,-1,1],[-1,-1,1],[1,1,1],[-1,1,-1]])", "expect": "(0.41666666666666663, 0.8558085022044398)", "hidden": True},
            {"call": "empirical_rademacher(np.array([[1 if p >= t else -1 for p in range(6)] for t in range(7)]), np.random.choice([-1, 1], size=(500, 6)))", "expect": "(0.51, 0.8053798584219566)", "hidden": True},
        ],
        "answer": r"""Compute the $(T,k)$ correlation matrix $\Sigma H^\top/m$, take the max over hypotheses for each sign draw, then average over draws. Cost $O(Tkm)$.

Pitfalls: averaging over draws *before* taking the max gives $\max_h \mathbb E[\cdot]\approx 0$, not $\mathbb E\max$; forgetting the $1/m$; using $\ln$ of $m$ instead of $\ln k$ in Massart.

Reading the numbers: a class that realizes every labeling scores 1 (it can fit pure noise, so any bound is vacuous); a single hypothesis scores 0 in expectation. For a $\pm1$-valued class, $\lVert h\rVert_2 = \sqrt m$, so Massart gives $\sqrt{2\ln|\mathcal H|/m}$, the familiar finite-class rate. Plugged into the Rademacher bound for $[0,1]$ losses: with probability $1-\delta$, $L(h)\le\hat L(h)+2\hat{\mathfrak R}_S(\ell\circ\mathcal H)+3\sqrt{\ln(2/\delta)/(2m)}$ for all $h$. Because $\hat{\mathfrak R}_S$ is computed on the actual sample, it adapts to the data, unlike VC bounds.""",
    },
    {
        "id": "thy-vc-dichotomies",
        "type": "code",
        "track": "theory",
        "concept": "VC dimension",
        "title": "Count dichotomies: thresholds and intervals",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `dichotomies(points, cls)` that counts how many distinct labelings in $\{0,1\}^m$ a 1-D hypothesis class realizes on the given points (the growth function on this sample) and whether it shatters them.

- `points`: list of $m$ floats (may repeat; order matters for the label vector).
- `cls`:
  - `"threshold"`: $h_t(x) = \mathbb 1[x \ge t]$, $t \in \mathbb R\cup\{\pm\infty\}$
  - `"two_sided"`: $h_t$ or its complement $\mathbb 1[x < t]$
  - `"interval"`: $h_{a,b}(x) = \mathbb 1[a \le x \le b]$, including the empty interval
- Return `(count, shattered)` where `shattered = (count == 2**m)`.

**Example**
```
dichotomies([1, 2, 3], "interval")  ->  (7, False)    # only (1,0,1) is impossible
dichotomies([1, 2], "interval")     ->  (4, True)
```
Constraints: $0 \le m \le 12$.""",
        "starter": "def dichotomies(points, cls):\n    import numpy as np\n    pass\n",
        "solution": """def dichotomies(points, cls):
    import numpy as np
    x = np.asarray(points, dtype=float)
    u = np.unique(x)
    labs = set()
    if cls in ("threshold", "two_sided"):
        for t in list(u) + [np.inf]:
            lab = tuple(int(v) for v in (x >= t))
            labs.add(lab)
            if cls == "two_sided":
                labs.add(tuple(1 - v for v in lab))
    elif cls == "interval":
        labs.add(tuple(0 for _ in x))
        for i in range(len(u)):
            for j in range(i, len(u)):
                labs.add(tuple(int(v) for v in ((x >= u[i]) & (x <= u[j]))))
    else:
        raise ValueError(cls)
    count = len(labs)
    return count, count == 2 ** len(x)
""",
        "tests": [
            {"call": "dichotomies([1, 2, 3], 'interval')", "expect": "(7, False)"},
            {"call": "dichotomies([1, 2], 'interval')", "expect": "(4, True)"},
            {"call": "dichotomies([1, 2, 3, 4], 'threshold')", "expect": "(5, False)"},
            {"call": "dichotomies([0.3], 'threshold')", "expect": "(2, True)", "hidden": True},
            {"call": "dichotomies([1, 2], 'two_sided')", "expect": "(4, True)", "hidden": True},
            {"call": "dichotomies([1, 2, 3], 'two_sided')", "expect": "(6, False)", "hidden": True},
            {"call": "dichotomies([5, 1, 3, 2, 4], 'interval')", "expect": "(16, False)", "hidden": True},
            {"call": "(dichotomies([2, 2], 'threshold'), dichotomies([1, 1, 2], 'interval'))", "expect": "((2, False), (4, False))", "hidden": True},
        ],
        "answer": r"""Only finitely many parameters matter: a threshold is equivalent to one placed at a distinct data value or at $+\infty$; an interval is equivalent to one with endpoints at distinct data values, or empty. Enumerate those, collect label tuples in a set. $O(m^3)$ for intervals, trivial at this size.

What the counts show (distinct points):
- thresholds: $m+1$, so VC $=1$ (2 points: $(1,0)$ impossible);
- two-sided thresholds: $2m$, VC $=2$;
- intervals: $1 + m(m+1)/2 = \sum_{i=0}^{2}\binom mi$, VC $=2$ (3 points: $(1,0,1)$ impossible).

Intervals hit **Sauer–Shelah** with equality: $\Pi_{\mathcal H}(m)\le\sum_{i\le d}\binom mi = O(m^d)$. Once $m > d$ the growth function is polynomial, not $2^m$, which is what makes the VC bound work.

Pitfalls: shattering is a property of a specific point set (duplicate points can never be shattered when $m\ge2$); VC dimension is the largest $m$ for which *some* set is shattered.""",
    },
    {
        "id": "thy-pac-sample-sizes",
        "type": "code",
        "track": "theory",
        "concept": "PAC learning",
        "title": "PAC sample sizes for a finite class",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `pac_sample_sizes(H_size, eps, delta)` returning a tuple of two ints `(m_realizable, m_agnostic)`:

- `m_realizable`: smallest integer $m$ with $m \ge \dfrac{\ln|\mathcal H| + \ln(1/\delta)}{\epsilon}$ (any consistent learner has error $\le\epsilon$ w.p. $\ge 1-\delta$).
- `m_agnostic`: smallest integer $m$ with $m \ge \dfrac{\ln(2|\mathcal H|/\delta)}{2\epsilon^2}$ (Hoeffding + union bound: $|\hat L(h) - L(h)| \le \epsilon$ for all $h$ simultaneously, losses in $[0,1]$).

`H_size` is a positive Python int and can be astronomically large (e.g. `2**2000` for "all programs of 2000 bits"), so do not convert it to float.

**Example**
```
pac_sample_sizes(1000, 0.05, 0.01)  ->  (231, 2442)
```""",
        "starter": "def pac_sample_sizes(H_size, eps, delta):\n    import math\n    pass\n",
        "solution": """def pac_sample_sizes(H_size, eps, delta):
    import math
    lnH = math.log(H_size)          # math.log handles huge ints exactly enough
    m_r = math.ceil((lnH + math.log(1 / delta)) / eps)
    m_a = math.ceil((math.log(2) + lnH + math.log(1 / delta)) / (2 * eps ** 2))
    return int(m_r), int(m_a)
""",
        "tests": [
            {"call": "pac_sample_sizes(1000, 0.05, 0.01)", "expect": "(231, 2442)"},
            {"call": "pac_sample_sizes(1, 0.1, 0.05)", "expect": "(30, 185)"},
            {"call": "pac_sample_sizes(2**64, 0.01, 1e-3)", "expect": "(5127, 259812)", "hidden": True},
            {"call": "pac_sample_sizes(10**6, 0.02, 0.1)", "expect": "(806, 21015)", "hidden": True},
            {"call": "pac_sample_sizes(2**2000, 0.1, 0.01)", "expect": "(13909, 69580)", "hidden": True},
        ],
        "answer": r"""Direct formulas; the only trap is overflow: `2*H_size/delta` turns a huge int into a float and overflows, so split the log: $\ln 2 + \ln|\mathcal H| + \ln(1/\delta)$.

Things to say out loud:
- **$1/\epsilon$ vs $1/\epsilon^2$.** In the realizable case you only rule out hypotheses that look perfect, a one-sided tail $(1-\epsilon)^m\le e^{-\epsilon m}$. Agnostically you must estimate every error to $\pm\epsilon$, and a Bernoulli mean with variance bounded away from 0 needs $1/\epsilon^2$ samples. In the example that is $231$ vs $2442$.
- **ERM excess risk.** Uniform convergence at $\epsilon$ gives $L(\hat h)\le L(h^*)+2\epsilon$, so use $\epsilon/2$ to get excess $\epsilon$.
- **Bits.** A class described by $b$ bits has $\ln|\mathcal H| = b\ln 2$: sample size grows linearly in description length, logarithmically in $|\mathcal H|$ (Occam).
- $\delta$ enters only as $\ln(1/\delta)$, so high confidence is cheap.""",
    },
    {
        "id": "thy-mi-joint-table",
        "type": "code",
        "track": "theory",
        "concept": "Entropy & mutual information",
        "title": "Entropies and mutual information from a joint table",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `info_quantities(P)` for a joint pmf table `P` of shape `(nx, ny)` with `P[i, j] = p(X=i, Y=j)` (entries $\ge 0$, sum 1, zeros allowed with $0\log 0 = 0$).

Return a dict with float values, all in **bits**:
`{"H_X", "H_Y", "H_XY", "H_X_given_Y", "H_Y_given_X", "I"}`
where $H(X\mid Y) = -\sum_{x,y}p(x,y)\log_2 p(x\mid y)$ and $I(X;Y) = \sum_{x,y}p(x,y)\log_2\frac{p(x,y)}{p(x)p(y)}$.
The chain rule $H(X,Y) = H(Y) + H(X\mid Y)$ and $I = H(X) - H(X\mid Y)$ must hold.

**Example**
```
info_quantities([[0.5, 0.0], [0.0, 0.5]])
-> {'H_X': 1.0, 'H_Y': 1.0, 'H_XY': 1.0, 'H_X_given_Y': 0.0, 'H_Y_given_X': 0.0, 'I': 1.0}
```""",
        "starter": "def info_quantities(P):\n    import numpy as np\n    pass\n",
        "solution": """def info_quantities(P):
    import numpy as np
    P = np.asarray(P, dtype=float)
    def H(p):
        p = np.asarray(p).ravel()
        p = p[p > 0]
        return float(-(p * np.log2(p)).sum())
    HX, HY, HXY = H(P.sum(axis=1)), H(P.sum(axis=0)), H(P)
    return {"H_X": HX, "H_Y": HY, "H_XY": HXY,
            "H_X_given_Y": HXY - HY, "H_Y_given_X": HXY - HX,
            "I": HX + HY - HXY}
""",
        "tests": [
            {"call": "info_quantities([[0.5, 0.0], [0.0, 0.5]])", "expect": "{'H_X': 1.0, 'H_Y': 1.0, 'H_XY': 1.0, 'H_X_given_Y': 0.0, 'H_Y_given_X': 0.0, 'I': 1.0}"},
            {"call": "info_quantities([[0.25, 0.25], [0.25, 0.25]])", "expect": "{'H_X': 1.0, 'H_Y': 1.0, 'H_XY': 2.0, 'H_X_given_Y': 1.0, 'H_Y_given_X': 1.0, 'I': 0.0}"},
            {"call": "info_quantities([[0.5, 0.25], [0.0, 0.25]])", "expect": "{'H_X': 0.8112781244591328, 'H_Y': 1.0, 'H_XY': 1.5, 'H_X_given_Y': 0.5, 'H_Y_given_X': 0.6887218755408672, 'I': 0.31127812445913294}", "hidden": True},
            {"call": "info_quantities(np.array([[0.1, 0.2], [0.3, 0.0], [0.15, 0.25]]))", "expect": "{'H_X': 1.5709505944546684, 'H_Y': 0.9927744539878083, 'H_XY': 2.228212945841001, 'H_X_given_Y': 1.2354384918531929, 'H_Y_given_X': 0.6572623513863327, 'I': 0.33551210260147535}", "hidden": True},
        ],
        "answer": r"""Marginalize (row sums for $X$, column sums for $Y$), compute three entropies with the $0\log0=0$ mask, and get everything else from identities: $H(X\mid Y)=H(X,Y)-H(Y)$, $I = H(X)+H(Y)-H(X,Y)$. $O(n_xn_y)$.

Pitfalls: `np.log2(0)` gives `-inf` and `0*-inf = nan`, so mask zeros; computing $I$ directly as a KL sum also works but needs the same masking. A tiny negative $I$ (like $-10^{-17}$) is float noise, not a bug.

Sanity facts the tests exercise: independence gives $I=0$ and $H(X,Y)=H(X)+H(Y)$; a deterministic relation gives $H(X\mid Y)=0$ and $I=H(X)$; $H(X\mid Y)\ne H(Y\mid X)$ in general while $I$ is symmetric.""",
    },
    {
        "id": "thy-conditional-mi-xor",
        "type": "code",
        "track": "theory",
        "concept": "Entropy & mutual information",
        "title": "Mutual vs conditional mutual information (XOR)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `mi_and_cmi(P)` for a joint pmf `P` of shape `(nx, ny, nz)` with `P[x, y, z] = p(x, y, z)` (zeros allowed). Return the tuple of floats, in bits,
$$\big(I(X;Y),\ I(X;Y\mid Z)\big),\qquad I(X;Y\mid Z) = H(X,Z) + H(Y,Z) - H(X,Y,Z) - H(Z).$$

**Example** (X, Y independent fair bits, Z = X xor Y)
```
P = np.zeros((2, 2, 2))
for a in range(2):
    for b in range(2):
        P[a, b, a ^ b] = 0.25
mi_and_cmi(P)  ->  (0.0, 1.0)
```
Conditioning on Z *created* a bit of dependence.""",
        "starter": "def mi_and_cmi(P):\n    import numpy as np\n    pass\n",
        "solution": """def mi_and_cmi(P):
    import numpy as np
    P = np.asarray(P, dtype=float)
    def H(p):
        p = np.asarray(p).ravel()
        p = p[p > 0]
        return float(-(p * np.log2(p)).sum())
    Pxy, Pxz, Pyz, Pz = P.sum(2), P.sum(1), P.sum(0), P.sum((0, 1))
    I_xy = H(Pxy.sum(1)) + H(Pxy.sum(0)) - H(Pxy)
    I_xy_z = H(Pxz) + H(Pyz) - H(P) - H(Pz)
    return I_xy, I_xy_z
""",
        "setup": """def _xor_table():
    import numpy as np
    P = np.zeros((2, 2, 2))
    for a in range(2):
        for b in range(2):
            P[a, b, a ^ b] = 0.25
    return P

def _noisy_common_cause():
    import numpy as np
    P = np.zeros((2, 2, 2))
    for z in range(2):
        for a in range(2):
            for b in range(2):
                P[a, b, z] = 0.5 * (0.9 if a == z else 0.1) * (0.9 if b == z else 0.1)
    return P
""",
        "tests": [
            {"call": "mi_and_cmi(_xor_table())", "expect": "(0.0, 1.0)"},
            {"call": "mi_and_cmi([[[0.5, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.5]]])", "expect": "(1.0, 0.0)"},
            {"call": "mi_and_cmi(_noisy_common_cause())", "expect": "(0.31992295427172035, 0.0)", "hidden": True},
            {"call": "mi_and_cmi([[[0.019, 0.051], [0.173, 0.126], [0.02, 0.094]], [[0.104, 0.035], [0.159, 0.025], [0.085, 0.109]]])", "expect": "(0.051014982208497095, 0.09321097990906047)", "hidden": True},
        ],
        "answer": r"""Marginalize to the needed pairs and use entropy identities; $O(n_xn_yn_z)$. Equivalent form: $I(X;Y\mid Z)=\sum_z p(z)\,I(X;Y\mid Z=z)$.

The point of the item: **conditioning can raise or lower MI**, and there is no inequality between $I(X;Y)$ and $I(X;Y\mid Z)$.
- *Collider* (XOR): $X\perp Y$ but $X\not\perp Y\mid Z$, so $0 \to 1$ bit. Same structure as explaining away / selection bias in causal graphs.
- *Common cause* ($X\leftarrow Z\rightarrow Y$, noisy copies): $X, Y$ are dependent ($1-h(0.18)\approx0.32$ bits) but independent given $Z$, so $I(X;Y\mid Z)=0$.
- Copy ($X=Y=Z$): $1 \to 0$.

The chain rule $I(X;Y,Z)=I(X;Z)+I(X;Y\mid Z)$ always holds, which is what the data-processing inequality is built from.""",
    },
    {
        "id": "thy-dpi-markov-chain",
        "type": "code",
        "track": "theory",
        "concept": "Data processing & bottlenecks",
        "title": "Data-processing inequality on a channel cascade",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""A Markov chain $X \to Y \to Z$ is given by an input pmf `px` (length $a$) and two channel (row-stochastic) matrices: `A` of shape `(a, b)` with `A[x, y] = p(y|x)` and `B` of shape `(b, c)` with `B[y, z] = p(z|y)`.

Implement `dpi_chain(px, A, B)` returning the floats `(I(X;Y), I(X;Z))` in bits. The data-processing inequality guarantees the second is $\le$ the first.

Hint: $p(x,y) = p(x)A_{xy}$ and $p(z\mid x) = (AB)_{xz}$.

**Example** (binary symmetric channels, crossover 0.1 then 0.2, uniform input)
```
bsc = lambda p: [[1-p, p], [p, 1-p]]
dpi_chain([0.5, 0.5], bsc(0.1), bsc(0.2))  ->  (0.5310044064107189, 0.1732536275073823)
```
(The cascade is a BSC with crossover $0.1\cdot0.8+0.9\cdot0.2 = 0.26$, so $I(X;Z) = 1-h(0.26)$.)""",
        "starter": "def dpi_chain(px, A, B):\n    import numpy as np\n    pass\n",
        "solution": """def dpi_chain(px, A, B):
    import numpy as np
    px = np.asarray(px, float)
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    def mi(J):
        prod = J.sum(1, keepdims=True) @ J.sum(0, keepdims=True)
        m = J > 0
        return float((J[m] * np.log2(J[m] / prod[m])).sum())
    return mi(px[:, None] * A), mi(px[:, None] * (A @ B))
""",
        "tests": [
            {"call": "dpi_chain([0.5, 0.5], [[0.9, 0.1], [0.1, 0.9]], [[0.8, 0.2], [0.2, 0.8]])", "expect": "(0.5310044064107189, 0.1732536275073823)"},
            {"call": "dpi_chain([0.3, 0.7], [[0.9, 0.1], [0.1, 0.9]], [[1, 0], [0, 1]])", "expect": "(0.45582311138374887, 0.45582311138374887)"},
            {"call": "dpi_chain([0.3, 0.7], [[0.9, 0.1], [0.1, 0.9]], [[0.4, 0.6], [0.4, 0.6]])", "expect": "(0.45582311138374887, 0.0)", "hidden": True},
            {"call": "dpi_chain([0.2, 0.5, 0.3], [[0.9, 0.1], [0.5, 0.5], [0.2, 0.8]], [[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])", "expect": "(0.18933389456874483, 0.07343249390948543)", "hidden": True},
            {"call": "dpi_chain([0.25, 0.25, 0.5], np.eye(3), [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])", "check": "abs(out[0] - 1.5) < 1e-9 and abs(out[1] - 1.0) < 1e-9", "hidden": True},
        ],
        "answer": r"""Build the two joints $p(x,y)=p(x)A$ and $p(x,z)=p(x)(AB)$ (marginalizing $Y$ is a matrix product because $Z\perp X\mid Y$), then compute MI as $\sum J\log_2\frac{J}{p(\cdot)p(\cdot)}$ over nonzero cells. $O(abc)$.

Why $I(X;Z)\le I(X;Y)$: expand $I(X;Y,Z)$ both ways; the Markov property kills $I(X;Z\mid Y)$, leaving $I(X;Z)=I(X;Y)-I(X;Y\mid Z)$. Equality cases in the tests: an identity second channel (invertible processing) loses nothing; a channel with identical rows makes $Z$ independent of everything (0 bits). The last test merges two symbols of $Y$ and loses the information that distinguished them.

Interpretation for networks: each layer is a channel. Depth cannot add information about the input or label; it can only make it easier to read out.""",
    },
    {
        "id": "thy-huffman-vs-entropy",
        "type": "code",
        "track": "theory",
        "concept": "Coding & compression",
        "title": "Huffman code lengths vs entropy",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `huffman(p)` for a pmf `p` (list of $n\ge2$ strictly positive floats summing to 1). Build a binary Huffman code (repeatedly merge the two least probable nodes) and return
`(lengths, L, H)`:
- `lengths`: list of ints, codeword length of symbol $i$ (same order as `p`);
- `L` $=\sum_i p_i\,\ell_i$, the expected length in bits;
- `H` $=-\sum_i p_i\log_2 p_i$.

Ties can give different (equally optimal) length vectors, so the tests check $L$, $H$ and that the lengths satisfy Kraft with equality, $\sum_i 2^{-\ell_i}=1$.

**Example**
```
huffman([0.5, 0.25, 0.125, 0.125])  ->  ([1, 2, 3, 3], 1.75, 1.75)
```""",
        "starter": "def huffman(p):\n    import heapq, math\n    pass\n",
        "solution": """def huffman(p):
    import heapq, math
    n = len(p)
    lengths = [0] * n
    heap = [(pi, i, [i]) for i, pi in enumerate(p)]
    heapq.heapify(heap)
    nxt = n
    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        for s in a[2] + b[2]:
            lengths[s] += 1          # every symbol under the merged node gets one bit deeper
        heapq.heappush(heap, (a[0] + b[0], nxt, a[2] + b[2]))
        nxt += 1
    L = sum(pi * l for pi, l in zip(p, lengths))
    H = -sum(pi * math.log2(pi) for pi in p if pi > 0)
    return lengths, L, H
""",
        "tests": [
            {"call": "huffman([0.5, 0.25, 0.125, 0.125])", "expect": "([1, 2, 3, 3], 1.75, 1.75)"},
            {"call": "huffman([0.4, 0.2, 0.2, 0.1, 0.1])", "check": "abs(out[1] - 2.2) < 1e-9 and abs(out[2] - 2.1219280948873624) < 1e-9 and abs(sum(2.0 ** -l for l in out[0]) - 1) < 1e-12"},
            {"call": "huffman([0.9, 0.1])", "expect": "([1, 1], 1.0, 0.4689955935892812)", "hidden": True},
            {"call": "huffman([0.25, 0.25, 0.25, 0.25])", "expect": "([2, 2, 2, 2], 2.0, 2.0)", "hidden": True},
            {"call": "huffman([0.3, 0.3, 0.2, 0.1, 0.05, 0.05])", "check": "abs(out[1] - 2.3) < 1e-9 and abs(out[2] - 2.2709505944546686) < 1e-9 and abs(sum(2.0 ** -l for l in out[0]) - 1) < 1e-12 and out[2] <= out[1] < out[2] + 1", "hidden": True},
        ],
        "answer": r"""Min-heap of `(prob, tiebreak_id, symbols)`; each merge adds one bit to every symbol in both subtrees. $O(n\log n)$. The integer tiebreak id stops Python from comparing the symbol lists on equal probabilities.

Theory to state: Huffman is optimal among symbol-by-symbol prefix codes, and $H \le L < H+1$. $L=H$ exactly iff all $p_i$ are dyadic ($2^{-k}$), as in the first test. The up-to-1-bit overhead is worst for skewed sources: $[0.9,0.1]$ costs 1 bit for 0.47 bits of entropy. Fixes: code blocks of $k$ symbols (overhead $<1/k$ per symbol) or use **arithmetic coding**, which pays $<2$ bits for the whole sequence. That is how an LM's cross-entropy becomes a real file size.

Kraft: every prefix code satisfies $\sum 2^{-\ell_i}\le1$; Huffman trees are full binary trees, so equality holds.""",
    },
    {
        "id": "thy-mdl-markov-order",
        "type": "code",
        "track": "theory",
        "concept": "Coding & compression",
        "title": "Two-part MDL: choose a Markov order",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Select the order $k\in\{0,\dots,K\}$ of a binary Markov chain for a sequence `x` (list of 0/1, length $n$) by two-part MDL. For each $k$:

- **Data bits**: the first $k$ symbols cost 1 bit each. Each later symbol $x_i$ ($i\ge k$) has context $c = (x_{i-k},\dots,x_{i-1})$. With counts $n_{c,0}, n_{c,1}$ over positions $i \ge k$ and $n_c = n_{c,0}+n_{c,1}$, the cost at maximum likelihood is
$$D_k = k + \sum_c\sum_{s\in\{0,1\}} -n_{c,s}\log_2\frac{n_{c,s}}{n_c}\qquad(0\log0 = 0).$$
- **Model bits**: $M_k = 2^k\cdot\tfrac12\log_2 n$ (each of the $2^k$ parameters costs $\tfrac12\log_2 n$ bits).

Implement `mdl_markov_order(x, K)` returning `(best_k, totals)` where `totals[k]` $= D_k + M_k$ (floats) and `best_k` minimizes it (smallest $k$ on ties).

**Example**
```
mdl_markov_order([0, 1] * 10, 2)
-> (1, [22.16096404744368, 5.321928094887363, 10.643856189774725])
```
Order 0 sees a fair coin (20 bits). Order 1 predicts perfectly and pays $2\cdot\frac12\log_2 20$ for its parameters.""",
        "starter": "def mdl_markov_order(x, K):\n    import math\n    pass\n",
        "solution": """def mdl_markov_order(x, K):
    import math
    x = [int(v) for v in x]
    n = len(x)
    totals = []
    for k in range(K + 1):
        counts = {}
        for i in range(k, n):
            c = tuple(x[i - k:i])
            n0, n1 = counts.get(c, (0, 0))
            counts[c] = (n0 + (x[i] == 0), n1 + (x[i] == 1))
        data = float(k)
        for n0, n1 in counts.values():
            t = n0 + n1
            for cnt in (n0, n1):
                if cnt > 0:
                    data -= cnt * math.log2(cnt / t)
        model = (2 ** k) * 0.5 * math.log2(n)
        totals.append(data + model)
    best = min(range(K + 1), key=lambda k: (totals[k], k))
    return best, totals
""",
        "tests": [
            {"call": "mdl_markov_order([0, 1] * 10, 2)", "expect": "(1, [22.16096404744368, 5.321928094887363, 10.643856189774725])"},
            {"call": "mdl_markov_order([0] * 16, 2)", "expect": "(0, [2.0, 5.0, 10.0])"},
            {"call": "mdl_markov_order([0, 0, 1, 1] * 6, 3)", "expect": "(2, [26.292481250360577, 28.519294826967673, 11.169925001442312, 21.339850002884624])", "hidden": True},
            {"call": "mdl_markov_order([0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 1], 2)", "expect": "(0, [18.0, 19.532068975639483, 23.509775004326936])", "hidden": True},
        ],
        "answer": r"""Count transitions per context, sum the per-context empirical entropies times counts, add the raw bits for the first $k$ symbols and the parameter cost. $O(nK)$.

**Why $\tfrac12\log_2 n$ per parameter:** a parameter estimated from $n$ points is only known to precision $\sim1/\sqrt n$, so sending it to that precision costs $\log_2\sqrt n$ bits; finer precision would not shorten the data code enough to pay for itself. Two-part MDL with this cost is BIC, $-\log p(x\mid\hat\theta)+\frac d2\log n$, an asymptotic approximation to the Bayesian marginal likelihood (Laplace).

The tests show the trade-off: the constant sequence is best at order 0 (more parameters only add cost); period 4 needs order 2; a short irregular sequence picks order 0 because 16 points cannot pay for extra parameters.

Pitfalls: counting contexts over different position ranges for different $k$ (then the totals are not comparable codes for the same data); forgetting $0\log 0=0$. Refined MDL uses normalized ML or prequential codes instead of the crude $\frac12\log n$.""",
    },
    {
        "id": "thy-tail-bounds",
        "type": "code",
        "track": "theory",
        "concept": "Concentration",
        "title": "Chebyshev, Hoeffding, Bernstein and Chernoff on a Bernoulli mean",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://tselilschramm.org/mltheory/ma.pdf",
        "prompt": r"""Let $S\sim\mathrm{Binomial}(n,p)$ and $\bar X=S/n$. For a deviation $t>0$ with $p+t\le1$, implement `tail_bounds(n, p, t)` returning a tuple of five floats bounding (or computing) $P(\bar X-p\ge t)$:

1. `exact`: $\sum_{k\ge k_0}\binom nk p^k(1-p)^{n-k}$ with $k_0=\lceil n(p+t)\rceil$ (guard float error, e.g. `math.ceil(n * (p + t) - 1e-9)`).
2. `chebyshev`: $\min\big(1,\ \frac{p(1-p)}{nt^2}\big)$.
3. `hoeffding`: $e^{-2nt^2}$.
4. `bernstein`: $\exp\!\Big(-\dfrac{nt^2}{2p(1-p)+2t/3}\Big)$ (summands satisfy $X_i-p\le1$).
5. `chernoff_kl`: $e^{-n\,\mathrm{KL}(p+t\,\Vert\,p)}$ with the Bernoulli KL in nats, $\mathrm{KL}(q\Vert p)=q\ln\frac qp+(1-q)\ln\frac{1-q}{1-p}$ and $0\ln0=0$.

$n$ can be up to 5000, so `math.comb(n, k) * p**k` overflows a float; work in log space (`math.lgamma`).

**Example**
```
tail_bounds(100, 0.5, 0.1)
-> (0.02844..., 0.25, 0.13533..., 0.17123..., 0.13351...)
```
Constraints: $1\le n\le5000$, $0<p<1$, $0<t\le1-p$.""",
        "starter": "def tail_bounds(n, p, t):\n    import math\n    pass\n",
        "solution": """def tail_bounds(n, p, t):
    import math
    q = p + t
    k0 = max(0, math.ceil(n * q - 1e-9))
    lp, l1p = math.log(p), math.log1p(-p)
    lfn = math.lgamma(n + 1)
    exact = 0.0
    for k in range(k0, n + 1):
        exact += math.exp(lfn - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * lp + (n - k) * l1p)
    var = p * (1 - p)
    cheb = min(1.0, var / (n * t * t))
    hoeff = math.exp(-2 * n * t * t)
    bern = math.exp(-n * t * t / (2 * var + 2 * t / 3))
    kl = q * math.log(q / p)
    if q < 1:
        kl += (1 - q) * math.log((1 - q) / (1 - p))
    chern = math.exp(-n * kl)
    return min(exact, 1.0), cheb, hoeff, bern, chern
""",
        "tests": [
            {"call": "tail_bounds(100, 0.5, 0.1)", "expect": "(0.028443966820490395, 0.25, 0.1353352832366127, 0.17123714294478817, 0.1335136772513175)", "tol": 1e-9},
            {"call": "tail_bounds(1000, 0.01, 0.01)", "expect": "(0.0032883597877274664, 0.099, 0.8187307530779818, 0.022860664987168308, 0.01996809405617013)", "tol": 1e-9},
            {"call": "tail_bounds(5, 0.5, 0.5)", "expect": "(0.03125, 0.2, 0.0820849986238988, 0.2231301601484298, 0.03125)", "tol": 1e-9, "hidden": True},
            {"call": "tail_bounds(10, 0.1, 0.2)", "expect": "(0.0701908264, 0.225, 0.44932896411722156, 0.2789854233226987, 0.21510352222045503)", "tol": 1e-9, "hidden": True},
            {"call": "tail_bounds(20, 0.3, 0.15)", "expect": "(0.11333146287697841, 0.4666666666666667, 0.40656965974059917, 0.42088964086133857, 0.3692049577859134)", "tol": 1e-9, "hidden": True},
            {"call": "tail_bounds(4000, 0.5, 0.02)", "check": "abs(out[0] - 0.005963623393591034) < 1e-9 and abs(out[4] - 0.040727412806136946) < 1e-9 and out[0] <= out[4] <= out[2]", "hidden": True},
        ],
        "answer": r"""Sum the binomial upper tail with log-space terms, then evaluate four closed forms. $O(n)$.

**What the numbers say** (exact vs bounds):
- Fair coin, $n=100$, $t=0.1$: exact 0.028; Chernoff-KL 0.134, Hoeffding 0.135, Bernstein 0.171, Chebyshev 0.25. With variance $1/4$, Hoeffding is nearly the best exponential bound.
- Rare event, $n=1000$, $p=0.01$, $t=0.01$: exact 0.0033; Chernoff-KL 0.020, Bernstein 0.023, Chebyshev 0.099, **Hoeffding 0.82**. Hoeffding only knows the range $[0,1]$ and acts as if the variance were $1/4$; Bernstein uses $p(1-p)\approx0.01$ and is 35× tighter.

**Ordering.** Chernoff-KL is the optimized Chernoff bound for a Bernoulli sum, so it is the tightest of the exponential bounds; Pinsker ($\mathrm{KL}\ge2t^2$) shows it is always $\le$ Hoeffding. Bernstein is a variance-aware relaxation of the same Chernoff bound. All exponential bounds miss the true tail by a polynomial prefactor of order $1/\sqrt n$, which the exact sum shows.

**Why it matters.** Generalization and evaluation bounds built on Hoeffding pay $1/t^2$ even when losses are rare. Variance-sensitive (Bernstein / KL) versions give the "fast rate" when error rates are small: the PAC-Bayes-kl and realizable bounds are this effect.

Pitfalls: `math.comb(4000, 2080) * 0.5**4000` overflows; the KL arguments in the wrong order ($\mathrm{KL}(p\Vert p+t)$ is a different, looser number); $\lceil n(p+t)\rceil$ without the float guard skips a term when $n(p+t)$ is an integer.""",
        "links": [{"label": "CS229M/STATS214 notes (Ma), ch. 3", "url": "https://tselilschramm.org/mltheory/ma.pdf"}],
    },
    # ------------------------------------------------------------------ concentration, PAC / VC / Rademacher
    {
        "id": "thy-hoeffding-chernoff",
        "type": "math",
        "track": "theory",
        "concept": "Concentration",
        "title": "Prove Hoeffding via Chernoff; when Bernstein wins",
        "difficulty": "medium",
        "priority": 3,
        "source": "https://lowrank.github.io/rtg-mfdl/lectures/03-learning-theory/PRACTICE/",
        "prompt": r"""Let $X_1,\dots,X_n$ be independent with $X_i\in[a_i,b_i]$ and $S=\sum_iX_i$.
(a) Using the Chernoff method and Hoeffding's lemma ($\mathbb E e^{\lambda(X-\mathbb EX)}\le e^{\lambda^2(b-a)^2/8}$ for $X\in[a,b]$), prove $P(S-\mathbb ES\ge s)\le\exp\!\big(-2s^2/\sum_i(b_i-a_i)^2\big)$. Sketch why the lemma holds.
(b) What is a sub-Gaussian variable, and how does Hoeffding fit that picture?
(c) You want to estimate a rare failure rate $p\approx0.01$ to within $\pm0.005$ with probability $0.95$. Compare the sample sizes from Chebyshev, Hoeffding and Bernstein, and explain the ranking.""",
        "answer": r"""**(a) Chernoff.** For any $\lambda>0$, Markov on $e^{\lambda(S-\mathbb ES)}$ and independence give
$$P(S-\mathbb ES\ge s)\le e^{-\lambda s}\prod_i\mathbb Ee^{\lambda(X_i-\mathbb EX_i)}\le\exp\Big(-\lambda s+\frac{\lambda^2}8\sum_i(b_i-a_i)^2\Big).$$
Minimizing over $\lambda$ ($\lambda^\star=4s/\sum_i(b_i-a_i)^2$) gives $\exp(-2s^2/\sum_i(b_i-a_i)^2)$. For $[0,1]$ variables and $s=nt$: $P(\bar X-\mu\ge t)\le e^{-2nt^2}$.

**Lemma sketch.** WLOG $\mathbb EX=0$. Convexity: $e^{\lambda x}\le\frac{b-x}{b-a}e^{\lambda a}+\frac{x-a}{b-a}e^{\lambda b}$. Taking expectations gives $e^{\phi(h)}$ with $h=\lambda(b-a)$ and $\phi(h)=-hq+\ln(1-q+qe^h)$, $q=-a/(b-a)$. Then $\phi(0)=\phi'(0)=0$ and $\phi''\le\frac14$ (it is a Bernoulli variance), so Taylor gives $\phi(h)\le h^2/8$.

**(b) Sub-Gaussian** with variance proxy $\sigma^2$: $\mathbb Ee^{\lambda(X-\mathbb EX)}\le e^{\lambda^2\sigma^2/2}$ for all $\lambda$, which implies tails $\le e^{-t^2/2\sigma^2}$. Proxies add over independent sums. Hoeffding's lemma says a $[a,b]$ variable is sub-Gaussian with $\sigma^2=(b-a)^2/4$: the worst case for its range, whatever its actual variance.

**(c)** $\sigma^2=p(1-p)=0.0099$, $\epsilon=0.005$, $\delta=0.05$ (two-sided):
- Chebyshev: $n\ge\sigma^2/(\delta\epsilon^2)=7{,}920$.
- Hoeffding: $n\ge\ln(2/\delta)/(2\epsilon^2)\approx73{,}800$.
- Bernstein, $P(|\bar X-p|\ge\epsilon)\le2\exp\!\big(-\frac{n\epsilon^2}{2\sigma^2+2\epsilon/3}\big)$: $n\approx3{,}400$.
- CLT reference: $1.96^2\sigma^2/\epsilon^2\approx1{,}500$.

Hoeffding is worst because it assumes variance $1/4$, 25× the truth. Chebyshev uses the variance but has a $1/\delta$ tail. Bernstein uses both the variance and an exponential tail, so it wins whenever $\sigma^2\ll$ range$^2$. Its $2\epsilon/3$ term takes over for tiny $\sigma^2$, giving a $1/\epsilon$ "fast rate" instead of $1/\epsilon^2$.""",
        "key_points": [
            "Chernoff: P(S − ES ≥ s) ≤ e^{−λs} Π E e^{λ(X_i − EX_i)} by Markov on the exponential and independence",
            "Hoeffding's lemma bounds each factor by exp(λ²(b_i − a_i)²/8); optimizing λ = 4s/Σ(b_i − a_i)² gives exp(−2s²/Σ(b_i − a_i)²), i.e. e^{−2nt²} for [0,1] means",
            "the lemma follows from convexity of e^{λx} on [a,b] plus a second-order bound ≤ 1/4 on the log-MGF",
            "sub-Gaussian: MGF ≤ exp(λ²σ²/2); bounded variables have proxy (b − a)²/4 regardless of their true variance, and proxies add",
            "for p = 0.01, ±0.005, δ = 0.05: Hoeffding ≈ 74k samples, Chebyshev ≈ 7.9k, Bernstein ≈ 3.4k, because Bernstein uses the small variance with an exponential tail",
        ],
        "links": [{"label": "CS229M/STATS214 notes (Ma), ch. 3", "url": "https://tselilschramm.org/mltheory/ma.pdf"}],
    },
    {
        "id": "thy-pac-realizable-bound",
        "type": "math",
        "track": "theory",
        "concept": "PAC learning",
        "title": "Derive the realizable finite-class PAC bound",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Finite hypothesis class $\mathcal H$, realizable setting (some $h^\star\in\mathcal H$ has zero true error), and a learner that outputs any $h$ consistent with $m$ i.i.d. samples. Derive how many samples guarantee true error $\le\epsilon$ with probability $\ge1-\delta$. What does the result say about a class whose members can each be written in $b$ bits?""",
        "answer": r"""Call $h$ **bad** if $L(h) > \epsilon$. A fixed bad $h$ agrees with one random example with probability $< 1-\epsilon$, so it is consistent with all $m$ i.i.d. examples with probability
$$(1-\epsilon)^m \le e^{-\epsilon m}.$$
The learner fails only if *some* bad hypothesis is consistent. There are at most $|\mathcal H|$ of them, so by the union bound
$$P(\text{fail}) \le |\mathcal H|\,e^{-\epsilon m} \le \delta \iff m \ge \frac1\epsilon\Big(\ln|\mathcal H| + \ln\frac1\delta\Big).$$
Equivalently, with probability $1-\delta$ every consistent $h$ has $L(h)\le(\ln|\mathcal H|+\ln(1/\delta))/m$.

Remarks:
- **Rate $1/\epsilon$**, not $1/\epsilon^2$: only zero-training-error hypotheses must be ruled out, a one-sided tail with no variance term.
- **Logarithmic in $|\mathcal H|$**: a $b$-bit class has $|\mathcal H|\le2^b$, so $m \approx (b\ln2+\ln(1/\delta))/\epsilon$. Sample complexity is linear in description length, Occam's razor in quantitative form.
- It is distribution-free and holds for any consistent learner. Infinite classes need the growth function or VC dimension in place of $|\mathcal H|$.""",
        "key_points": [
            "a fixed hypothesis with error > ε is consistent with m iid samples with probability ≤ (1−ε)^m ≤ e^{−εm}",
            "union bound over at most |H| bad hypotheses gives failure probability ≤ |H| e^{−εm}",
            "setting that ≤ δ gives m ≥ (1/ε)(ln|H| + ln(1/δ))",
            "the rate is 1/ε (not 1/ε²) because only zero-empirical-error hypotheses matter in the realizable case",
            "dependence on |H| is logarithmic: a b-bit class needs m ≈ (b ln2 + ln(1/δ))/ε",
        ],
    },
    {
        "id": "thy-agnostic-bound",
        "type": "math",
        "track": "theory",
        "concept": "PAC learning",
        "title": "Agnostic finite-class bound and the 1/ε² rate",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Drop realizability: labels may be noisy and the best $h^\star\in\mathcal H$ (finite) has error $L^\star>0$. Derive a sample size so that ERM returns $\hat h$ with $L(\hat h)\le L^\star+\epsilon$ with probability $\ge1-\delta$ (0-1 loss). Why does the rate degrade from $1/\epsilon$ to $1/\epsilon^2$, and when can you get a faster rate back?""",
        "answer": r"""**Uniform convergence.** For one $h$, Hoeffding on the $[0,1]$ losses gives $P(|\hat L(h)-L(h)|>t)\le2e^{-2mt^2}$. A union bound over $\mathcal H$:
$$P\big(\exists h: |\hat L(h)-L(h)|>t\big)\le 2|\mathcal H|e^{-2mt^2}\le\delta \iff m\ge\frac{\ln(2|\mathcal H|/\delta)}{2t^2}.$$
**ERM.** On that event, $L(\hat h)\le\hat L(\hat h)+t\le\hat L(h^\star)+t\le L(h^\star)+2t$. Take $t=\epsilon/2$:
$$m\ge\frac{2\ln(2|\mathcal H|/\delta)}{\epsilon^2}.$$
Bound form: for all $h$, $L(h)\le\hat L(h)+\sqrt{(\ln|\mathcal H|+\ln(2/\delta))/(2m)}$.

**Why $1/\epsilon^2$.** We must now estimate error rates near $L^\star>0$. The loss is Bernoulli with variance $L(1-L)$, bounded away from 0, so the estimation error is $\sim\sqrt{L(1-L)/m}$ (CLT). The realizable case only distinguishes $L=0$ from $L>\epsilon$, where the variance is itself $O(\epsilon)$.

**Fast rates.** Bernstein's inequality gives excess risk $\lesssim\sqrt{L^\star\ln|\mathcal H|/m}+\ln|\mathcal H|/m$, which is $\sim1/m$ when $L^\star$ is small. Low-noise conditions (Massart, Tsybakov), where the variance of the excess loss is controlled by its mean, also interpolate toward $1/m$. Local Rademacher complexity is the general tool.""",
        "key_points": [
            "Hoeffding: P(|L̂(h) − L(h)| > t) ≤ 2 exp(−2mt²) for a [0,1]-bounded loss",
            "union bound over H: uniform convergence at t needs m ≥ ln(2|H|/δ)/(2t²)",
            "ERM satisfies L(ĥ) ≤ L(h*) + 2t, so excess ε needs t = ε/2, i.e. m ≥ 2 ln(2|H|/δ)/ε²",
            "1/ε² comes from estimating a Bernoulli mean whose variance L(1−L) is bounded away from 0",
            "fast ~1/m rates return when L* is small (Bernstein) or under low-noise (Massart/Tsybakov) conditions",
        ],
    },
    {
        "id": "thy-fundamental-theorem",
        "type": "recall",
        "track": "theory",
        "concept": "VC dimension",
        "title": "Fundamental theorem of PAC learning and symmetrization",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""State the fundamental theorem of statistical learning for binary classification: which properties are equivalent to PAC learnability, and what are the realizable and agnostic sample complexities? Sketch why the growth function, not $|\mathcal H|$, controls infinite classes (symmetrization / ghost sample), and where Sauer's lemma enters.""",
        "answer": r"""**Theorem** (binary labels, 0-1 loss). These are equivalent: (1) $\mathcal H$ has the uniform convergence property; (2) ERM is an agnostic PAC learner for $\mathcal H$; (3) $\mathcal H$ is (agnostic) PAC learnable; (4) $d=\mathrm{VC}(\mathcal H)<\infty$. Rates: realizable $\Theta\big((d+\ln\frac1\delta)/\epsilon\big)$ (ERM gets this up to a $\ln\frac1\epsilon$ factor; Hanneke 2016 removed it with a non-ERM learner); agnostic $\Theta\big((d+\ln\frac1\delta)/\epsilon^2\big)$.

**Symmetrization.** The true risk is an expectation over infinitely many points, so draw a ghost sample $S'$ of size $m$. For $m\gtrsim1/\epsilon^2$,
$$P\big(\sup_h|L(h)-\hat L_S(h)|>\epsilon\big)\le2P\big(\sup_h|\hat L_{S'}(h)-\hat L_S(h)|>\epsilon/2\big).$$
The right side depends only on how $\mathcal H$ labels the $2m$ points, at most $\Pi_{\mathcal H}(2m)$ patterns. Randomly swapping points between $S$ and $S'$ and applying Hoeffding plus a union bound over these patterns gives the VC inequality $\le4\,\Pi_{\mathcal H}(2m)\,e^{-m\epsilon^2/8}$.

**Sauer–Shelah:** $\Pi_{\mathcal H}(m)\le\sum_{i\le d}\binom mi\le(em/d)^d$, polynomial in $m$, so the exponential wins: gap $\sim\sqrt{(d\ln(m/d)+\ln(1/\delta))/m}$.

**Converse:** if $d=\infty$, a shattered set of size $2m$ exists for every $m$, and the no-free-lunch argument gives a distribution on which every learner fails.""",
        "key_points": [
            "PAC learnable ⇔ uniform convergence ⇔ ERM is a successful learner ⇔ finite VC dimension d (binary, 0-1 loss)",
            "sample complexity Θ((d + ln(1/δ))/ε) realizable and Θ((d + ln(1/δ))/ε²) agnostic",
            "symmetrization: compare against a ghost sample so only labelings on 2m points matter",
            "union bound over the growth function Π_H(2m) instead of |H|",
            "Sauer–Shelah: Π_H(m) ≤ Σ_{i≤d} C(m,i) ≤ (em/d)^d, polynomial, so the exponential tail dominates",
            "infinite VC means shattered sets of every size, so no-free-lunch applies and H is not learnable",
        ],
    },
    {
        "id": "thy-rademacher-bound",
        "type": "math",
        "track": "theory",
        "concept": "Rademacher & uniform convergence",
        "title": "Rademacher bound and norm-bounded linear classes",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Define empirical Rademacher complexity. State the Rademacher generalization bound for $[0,1]$-valued function classes and name the two tools in its proof. Then bound $\hat{\mathfrak R}_S$ for linear predictors $\{x\mapsto w^\top x: \lVert w\rVert_2\le B\}$ on data with $\lVert x_i\rVert_2\le X$, and explain why the result is dimension-free.""",
        "answer": r"""$$\hat{\mathfrak R}_S(\mathcal F)=\mathbb E_\sigma\Big[\sup_{f\in\mathcal F}\frac1m\sum_{i=1}^m\sigma_if(z_i)\Big],\qquad\sigma_i\ \text{i.i.d. uniform on }\{\pm1\}$$
measures how well $\mathcal F$ can correlate with random noise *on this sample*; $\mathfrak R_m=\mathbb E_S\hat{\mathfrak R}_S$.

**Bound.** With probability $\ge1-\delta$, for all $f\in\mathcal F$: $\mathbb Ef\le\hat{\mathbb E}_Sf+2\mathfrak R_m(\mathcal F)+\sqrt{\ln(1/\delta)/(2m)}$. With the empirical $\hat{\mathfrak R}_S$ the last term becomes $3\sqrt{\ln(2/\delta)/(2m)}$.

**Data-dependent.** If the inputs all lie on a line, the class realizes few patterns on them and $\hat{\mathfrak R}_S$ is small even when the VC dimension is huge. For a $\pm1$-valued class, Massart's lemma plus Sauer–Shelah give $\hat{\mathfrak R}_S\le\sqrt{2d\ln(em/d)/m}$, recovering the VC rate as a worst case.

**Proof.** (1) *McDiarmid*: $\Phi(S)=\sup_f(\mathbb Ef-\hat{\mathbb E}_Sf)$ changes by at most $1/m$ when one point changes, so it concentrates around its mean. (2) *Symmetrization*: introduce a ghost sample $S'$; since $z_i, z_i'$ are exchangeable, swapping them is the same as multiplying by a random sign, so $\mathbb E\Phi\le2\mathfrak R_m$.

**Linear class.**
$$\sup_{\lVert w\rVert\le B}\frac1m w^\top\sum_i\sigma_ix_i=\frac Bm\Big\lVert\sum_i\sigma_ix_i\Big\rVert,\qquad\mathbb E\Big\lVert\sum_i\sigma_ix_i\Big\rVert\le\sqrt{\mathbb E\Big\lVert\sum_i\sigma_ix_i\Big\rVert^2}=\sqrt{\sum_i\lVert x_i\rVert^2}.$$
(Jensen, then the cross terms vanish because $\mathbb E\sigma_i\sigma_j=0$.) So $\hat{\mathfrak R}_S\le BX/\sqrt m$, with no dimension: capacity is controlled by the norm, not the parameter count. That is how kernel SVMs in infinite-dimensional spaces generalize. Talagrand's contraction lemma pushes a Lipschitz loss through (the ramp/margin loss is $1/\rho$-Lipschitz), giving margin bounds $L_{0\text{-}1}\le\hat L_\rho+2BX/(\rho\sqrt m)+\dots$ and, with layerwise norms, the spectrally normalized bounds for deep nets.""",
        "key_points": [
            "R̂_S(F) = E_σ sup_f (1/m) Σ σ_i f(z_i): correlation with random ±1 signs on the actual sample",
            "bound: E f ≤ Ê_S f + 2R_m(F) + sqrt(ln(1/δ)/(2m)) for [0,1]-valued F (3·sqrt(ln(2/δ)/2m) with the empirical R̂_S)",
            "proof = McDiarmid (bounded differences 1/m) + symmetrization with a ghost sample and random signs",
            "linear class: the sup equals (B/m)‖Σσ_i x_i‖ and Jensen gives R̂_S ≤ BX/√m, independent of dimension",
            "Talagrand contraction passes a Lipschitz loss (margin loss, 1/ρ) through, giving margin bounds",
            "data-dependent: Massart + Sauer recover the VC rate sqrt(2d ln(em/d)/m), but R̂_S is much smaller when the sample is structured",
        ],
    },
    {
        "id": "thy-two-layer-rademacher",
        "type": "math",
        "track": "theory",
        "concept": "Rademacher & uniform convergence",
        "title": "Width-independent Rademacher bound for two-layer ReLU nets",
        "difficulty": "hard",
        "priority": 2,
        "source": "https://lowrank.github.io/rtg-mfdl/lectures/03-learning-theory/PRACTICE/",
        "prompt": r"""Consider two-layer ReLU networks $f(x)=\sum_{j=1}^wa_j\,\mathrm{relu}(w_j^\top x)$ with $\lVert a\rVert_1\le B_1$ and $\lVert w_j\rVert_2\le B_2$ for every $j$, on data with $\lVert x_i\rVert_2\le X$. Show that the empirical Rademacher complexity satisfies $\hat{\mathfrak R}_S\le2B_1B_2X/\sqrt n$, whatever the width $w$. Name each tool you use. What does the result say about overparameterized networks and weight decay, and what is the catch?""",
        "answer": r"""**Step 1, outer layer (Hölder).** With $g_j=\frac1n\sum_i\sigma_i\,\mathrm{relu}(w_j^\top x_i)$, the supremum of $\sum_ja_jg_j$ over $\lVert a\rVert_1\le B_1$ is $B_1\max_j|g_j|$. So
$$\hat{\mathfrak R}_S\le B_1\,\mathbb E_\sigma\sup_{\lVert w\rVert\le B_2}\Big|\frac1n\sum_i\sigma_i\,\mathrm{relu}(w^\top x_i)\Big|.$$
**Step 2, contraction (Ledoux–Talagrand).** relu is 1-Lipschitz with $\mathrm{relu}(0)=0$; with the absolute value this costs a factor 2:
$$\le2B_1\,\mathbb E_\sigma\sup_{\lVert w\rVert\le B_2}\Big|\frac1n\sum_i\sigma_iw^\top x_i\Big|.$$
**Step 3, linear class (Cauchy–Schwarz, Jensen).** The supremum is $\frac{B_2}n\lVert\sum_i\sigma_ix_i\rVert$, and $\mathbb E\lVert\sum_i\sigma_ix_i\rVert\le\sqrt{\sum_i\lVert x_i\rVert^2}\le X\sqrt n$. Result: $\hat{\mathfrak R}_S\le2B_1B_2X/\sqrt n$.

**Meaning.** Capacity is set by norms, not the number of units: you can add hidden units forever at fixed $B_1B_2$. By positive homogeneity ($a_j\,\mathrm{relu}(w_j^\top x)=(ca_j)\,\mathrm{relu}(w_j^\top x/c)$) the right quantity is the path norm $\sum_j|a_j|\lVert w_j\rVert$. Weight decay on both layers controls it, since $\frac12(a_j^2+\lVert w_j\rVert^2)\ge|a_j|\lVert w_j\rVert$, with equality at the balanced rescaling. With a margin loss this gives generalization bounds that do not grow with width, one theoretical account of why overparameterized two-layer nets need not overfit.

**Catch.** For deep nets the analogous bounds multiply per-layer norms (e.g. products of spectral norms, Bartlett et al. 2017). These are numerically huge for trained networks, so the bounds stay loose, even though they correctly rank real-label vs random-label training.""",
        "key_points": [
            "Hölder / ℓ1–ℓ∞ duality: sup over ‖a‖₁ ≤ B₁ of Σ a_j g_j = B₁ max_j |g_j|, reducing to a single hidden unit",
            "Ledoux–Talagrand contraction for the 1-Lipschitz relu with relu(0) = 0 removes the nonlinearity at a factor 2 (absolute-value version)",
            "the linear class gives (B₂/n) E‖Σ σ_i x_i‖ ≤ B₂X/√n by Cauchy–Schwarz and Jensen, so R̂_S ≤ 2B₁B₂X/√n",
            "the bound is independent of width: capacity is controlled by the path norm Σ|a_j|‖w_j‖, which weight decay on both layers controls (AM–GM)",
            "catch: deep versions multiply per-layer norms, which are huge for trained nets, so the bounds stay loose",
        ],
        "links": [{"label": "CS229M/STATS214 notes (Ma), §5.3", "url": "https://tselilschramm.org/mltheory/ma.pdf"}],
    },
    {
        "id": "thy-invent-occam-bound",
        "type": "intuition",
        "track": "theory",
        "concept": "PAC learning",
        "title": "Invent the Occam (description-length) bound",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""The finite-class bound charges $\ln|\mathcal H|$ to every hypothesis. Suppose hypotheses are programs in a fixed prefix-free language, $\mathcal H$ is countably infinite, and you want short programs to need fewer samples than long ones. Propose a bound that holds simultaneously for all $h$ and depends on each program's length $|d(h)|$ in bits. What principle does it formalize, and what must be fixed in advance?""",
        "answer": r"""Use a **weighted union bound**. Give hypothesis $h$ its own failure budget $\delta_h=\delta\,2^{-|d(h)|}$. Kraft's inequality for prefix-free codes gives $\sum_h2^{-|d(h)|}\le1$, so $\sum_h\delta_h\le\delta$. Apply Hoeffding to each $h$ at confidence $\delta_h$; with probability $\ge1-\delta$, simultaneously for all $h$:
$$L(h)\le\hat L(h)+\sqrt{\frac{|d(h)|\ln2+\ln(1/\delta)}{2m}}$$
(realizable version: consistent $h$ has $L(h)\le(|d(h)|\ln2+\ln(1/\delta))/m$).

So $\ln|\mathcal H|$ is replaced by **each hypothesis's own description length**. It works for infinite classes, and a short consistent program generalizes after few samples. Minimizing the right-hand side over $h$ is **structural risk minimization / MDL**: trade training error against bits, which is Occam's razor with a guarantee.

What must be fixed: the language (equivalently a prior $P(h)=2^{-|d(h)|}$) must be chosen **before** seeing the data, or the union bound is invalid. In general any prior $w$ gives a $\ln(1/w(h))$ penalty. This is the PAC-Bayes bound with a point-mass posterior ($\mathrm{KL}(\delta_h\Vert P)=\ln\frac1{P(h)}$), and PAC-Bayes generalizes it to posteriors spread over many hypotheses.""",
        "key_points": [
            "allocate failure probability δ·2^{−|d(h)|} to each hypothesis; Kraft's inequality makes the total ≤ δ",
            "per-hypothesis Hoeffding then gives, for all h at once, L(h) ≤ L̂(h) + sqrt((|d(h)| ln2 + ln(1/δ))/(2m))",
            "ln|H| is replaced by the hypothesis's own description length, so countably infinite classes are fine",
            "minimizing the bound is structural risk minimization / MDL: Occam's razor with a guarantee",
            "the language (prior) must be fixed before seeing data; it is PAC-Bayes with prior 2^{−|d(h)|} and a point-mass posterior",
        ],
    },
    {
        "id": "thy-no-free-lunch",
        "type": "recall",
        "track": "theory",
        "concept": "PAC learning",
        "title": "No free lunch and the need for inductive bias",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""State a no-free-lunch theorem for learning (Shalev-Shwartz & Ben-David style) and the "averaged over all targets" version. What does it imply about inductive bias, how does it connect to infinite VC dimension, and why doesn't it contradict deep learning working?""",
        "answer": r"""**Statement.** For any learner $A$ for binary classification on domain $\mathcal X$, and any $m<|\mathcal X|/2$, there is a distribution $D$ that is realizable by some $f$ ($L_D(f)=0$) such that, with probability $\ge1/7$ over $S\sim D^m$, $L_D(A(S))\ge1/8$.

**Proof idea.** Fix $C\subset\mathcal X$ with $|C|=2m$ and consider all $2^{2m}$ labelings of $C$ as targets, with $D$ uniform on $C$. The sample shows at most half of $C$. On the unseen points the labels are unconstrained, so averaged over targets the learner is right half the time there. Hence some target forces large error.

**Averaged version** (Wolpert): averaged uniformly over all target functions, every learner has the same off-training-set error, 1/2. No algorithm is better than another without assumptions.

**Implications.**
- Learning requires **inductive bias**: a restricted $\mathcal H$, a prior, or an algorithmic preference. "Learn any function" is impossible.
- If $\mathrm{VC}(\mathcal H)=\infty$, there are shattered sets of every size, so the construction lives inside $\mathcal H$ and $\mathcal H$ is not PAC learnable (the converse half of the fundamental theorem).

**Deep learning.** Real targets are not uniform over all functions. Architectures (locality, weight sharing, attention) and SGD's implicit bias toward simple, low-norm functions encode priors that match natural data. NFL is a statement about worst-case or uniform-average targets: comparisons between learners only mean something relative to a distribution of tasks.""",
        "key_points": [
            "for any learner and m < |X|/2 there is a realizable distribution where it has error ≥ 1/8 with probability ≥ 1/7",
            "proof: on 2m points the unseen half can carry any labels; averaging over all labelings forces error",
            "averaged uniformly over all target functions, all learners have equal off-training-set error",
            "implication: learning needs inductive bias (restricted H, prior, or algorithmic bias)",
            "infinite VC dimension means shattered sets of every size, so NFL applies inside H and it is not PAC learnable",
            "no contradiction with deep learning: real tasks are far from uniform; architectures and SGD encode matching priors",
        ],
    },
    # ------------------------------------------------------------------ stability
    {
        "id": "thy-ridge-stability",
        "type": "math",
        "track": "theory",
        "concept": "Stability",
        "title": "Uniform stability of regularized ERM",
        "difficulty": "hard",
        "priority": 2,
        "source": "https://lowrank.github.io/rtg-mfdl/lectures/03-learning-theory/PRACTICE/",
        "prompt": r"""Let $A(S)=\arg\min_w F_S(w)$ with $F_S(w)=\frac1n\sum_{i=1}^n\ell(w,z_i)+\lambda\lVert w\rVert^2$, where $\ell(\cdot,z)$ is convex and $\rho$-Lipschitz. Let $S^{(i)}$ be $S$ with $z_i$ replaced by an independent $z'$.
(a) Show $\mathbb E_S\big[L_D(A(S))-L_S(A(S))\big]=\mathbb E\big[\ell(A(S^{(i)}),z_i)-\ell(A(S),z_i)\big]$.
(b) Prove $|\ell(A(S^{(i)}),z)-\ell(A(S),z)|\le\frac{2\rho^2}{\lambda n}$ for every $z$.
(c) Combine with the regularization bias to choose $\lambda$ and state the resulting rate for $\lVert w^\star\rVert\le B$. What happens to the argument as $\lambda\to0$ (e.g. ridge regression with $d>n$)?""",
        "answer": r"""**(a)** $z_i$ is independent of $S^{(i)}$, so $\mathbb E\,\ell(A(S^{(i)}),z_i)=\mathbb E\,L_D(A(S))$ (relabel $S^{(i)}$ as $S$). Averaging over $i$, $\mathbb E\,\ell(A(S),z_i)=\mathbb E\,L_S(A(S))$. Subtract. The generalization gap is exactly the average change in the loss on a point when it is swapped out of the training set.

**(b)** $F_S$ is $2\lambda$-strongly convex and $u=A(S)$ minimizes it, so $F_S(v)-F_S(u)\ge\lambda\lVert v-u\rVert^2$ for $v=A(S^{(i)})$. Write
$$F_S(v)-F_S(u)=F_{S^{(i)}}(v)-F_{S^{(i)}}(u)+\frac{\ell(v,z_i)-\ell(u,z_i)}n+\frac{\ell(u,z')-\ell(v,z')}n.$$
The first difference is $\le0$ because $v$ minimizes $F_{S^{(i)}}$; each loss difference is $\le\rho\lVert v-u\rVert$. Hence $\lambda\lVert v-u\rVert^2\le\frac{2\rho}n\lVert v-u\rVert$, so $\lVert v-u\rVert\le\frac{2\rho}{\lambda n}$ and the loss changes by at most $\frac{2\rho^2}{\lambda n}$: **uniform stability $\beta=2\rho^2/(\lambda n)$**.

**(c)** For any $w^\star$: $\mathbb EL_D(A(S))\le\mathbb EL_S(A(S))+\beta\le L_D(w^\star)+\lambda\lVert w^\star\rVert^2+\frac{2\rho^2}{\lambda n}$. With $\lVert w^\star\rVert\le B$, $\lambda=\frac{\rho}{B}\sqrt{2/n}$ gives excess risk $\le\rho B\sqrt{8/n}$: the same $1/\sqrt n$ rate as a Rademacher bound, with no reference to a hypothesis class.

**$\lambda\to0$.** The strong-convexity modulus vanishes and $\beta=O(1/(\lambda n))$ blows up. For ridge with $d>n$, $\lambda\to0$ gives the min-norm interpolant, and swapping one point can move the solution a lot (the smallest singular value of $X$ controls it). Stability, not class size, is what regularization buys. For high-probability statements, Bousquet & Elisseeff's bound adds $O\big((n\beta+M)\sqrt{\ln(1/\delta)/n}\big)$, so it needs $\beta=o(1/\sqrt n)$; Feldman & Vondrák (2019) removed most of that requirement up to log factors.""",
        "key_points": [
            "the expected generalization gap equals the expected change in loss on z_i when z_i is replaced (z_i is a fresh test point for A(S^(i)))",
            "λ‖w‖² makes F_S 2λ-strongly convex: F_S(v) − F_S(u) ≥ λ‖v − u‖² at the minimizer u",
            "comparing F_S and F_{S^(i)} leaves only the two swapped loss terms, each ≤ ρ‖v − u‖/n, so ‖v − u‖ ≤ 2ρ/(λn)",
            "uniform stability β = 2ρ²/(λn); excess risk ≤ λB² + 2ρ²/(λn), optimized to ρB·sqrt(8/n)",
            "as λ → 0 (min-norm interpolation, d > n) the stability bound blows up: regularization buys stability",
        ],
        "links": [{"label": "Bousquet & Elisseeff, Stability and Generalization (JMLR 2002)", "url": "https://www.jmlr.org/papers/v2/bousquet02a.html"}],
    },
    {
        "id": "thy-invent-stability",
        "type": "intuition",
        "track": "theory",
        "concept": "Stability",
        "title": "Invent algorithmic stability (and apply it to SGD)",
        "difficulty": "hard",
        "priority": 3,
        "source": "https://arxiv.org/abs/1509.01240",
        "prompt": r"""Uniform-convergence bounds fail for deep nets: the class can fit any labeling, so any bound that only looks at $\mathcal H$ is vacuous. Propose a property of the **learning algorithm** (not of $\mathcal H$) that implies a small expected generalization gap, and show why it does. Give one algorithm that has the property and one that does not. Then apply the idea to SGD: what would it predict about the number of epochs and the step sizes?""",
        "answer": r"""**Property: stability.** An algorithm $A$ is $\beta$-uniformly stable if replacing any single training example changes the loss of the output on every point by at most $\beta$: $\sup_z|\ell(A(S),z)-\ell(A(S^{(i)}),z)|\le\beta$.

**Why it controls the gap.** $z_i$ is an unseen test point for $A(S^{(i)})$, so $\mathbb E[L_D(A(S))-L_S(A(S))]=\mathbb E[\ell(A(S^{(i)}),z_i)-\ell(A(S),z_i)]\le\beta$. Overfitting *is* sensitivity to individual examples, and no complexity of $\mathcal H$ enters. McDiarmid gives a high-probability version (Bousquet & Elisseeff, 2002).

**Examples.**
- *Stable:* regularized ERM with a $\lambda$-strongly convex objective and $\rho$-Lipschitz loss, $\beta=O(\rho^2/(\lambda n))$.
- *Unstable:* a memorizer, e.g. 1-nearest-neighbour or ERM that interpolates noisy labels. Swapping $z_i$ flips the prediction at $x_i$, so the loss change is $O(1)$.

**SGD** (Hardt, Recht & Singer, 2016). Run SGD on $S$ and $S^{(i)}$ with the same sample order. For a convex, $\gamma$-smooth, $L$-Lipschitz loss and steps $\alpha_t\le2/\gamma$, a gradient step on a *shared* example is non-expansive, so the two trajectories separate only on steps that touch the differing example (probability $1/n$), each adding at most $2\alpha_tL$. Result:
$$\epsilon_{\text{stab}}\le\frac{2L^2}n\sum_{t=1}^T\alpha_t.$$
**Predictions:** train faster, generalize better. Fewer passes, smaller cumulative step size and early stopping all improve stability. In the non-convex case the bound grows polynomially in $T$, so long training on hard (e.g. random-label) data gives large bounds, consistent with Zhang et al.

**Limits.** For nets trained to convergence over many epochs $\sum\alpha_t$ is large and the bounds are loose. Stability also connects to differential privacy (DP implies stability) and to the characterization of learnability in general learning settings, where uniform convergence fails but stability still works (Shalev-Shwartz et al., 2010).""",
        "key_points": [
            "define uniform stability: replacing one training example changes the output's loss on any point by at most β",
            "the expected generalization gap equals the expected loss change on a swapped-out point, so it is ≤ β; no hypothesis-class complexity appears",
            "regularized ERM with a strongly convex objective is stable (β ~ ρ²/(λn)); memorizers such as 1-NN or noisy-label interpolation are not",
            "SGD (Hardt–Recht–Singer): convex γ-smooth L-Lipschitz losses with α_t ≤ 2/γ give ε_stab ≤ (2L²/n) Σ_t α_t, since trajectories only diverge on steps using the differing example",
            "prediction: fewer epochs / smaller total step size / early stopping generalize better; bounds become loose for long non-convex training",
        ],
        "links": [{"label": "Hardt, Recht & Singer (arXiv 1509.01240)", "url": "https://arxiv.org/abs/1509.01240"}],
    },
    # ------------------------------------------------------------------ deep learning generalization
    {
        "id": "thy-rethinking-generalization",
        "type": "recall",
        "track": "theory",
        "concept": "Generalization in deep learning",
        "title": "Random labels and the failure of uniform convergence",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Zhang et al. (2017), "Understanding deep learning requires rethinking generalization": what were the experiments, what did they show, and what does it imply for uniform-convergence bounds such as VC or Rademacher bounds of the hypothesis class? What stronger negative result did Nagarajan & Kolter (2019) add?""",
        "answer": r"""**Experiments.** Standard architectures (Inception-style, AlexNet-style, MLPs) on CIFAR-10 and ImageNet, trained with SGD and unchanged hyperparameters, reach ~100% training accuracy on (i) **completely random labels**, (ii) partially corrupted labels, and (iii) random pixels / Gaussian-noise inputs. Training takes only a small constant factor longer, and test accuracy on random labels is chance. **Explicit regularization** (weight decay, dropout, augmentation) improves test error somewhat but is neither necessary nor sufficient: unregularized nets still generalize well on real labels. They also prove a depth-2 ReLU net with $2n+d$ weights can represent any labeling of $n$ points in $\mathbb R^d$.

**Implication.** The same architecture and algorithm on the same inputs can realize essentially any labeling, so the empirical Rademacher complexity of the effectively reachable class is $\approx1$. Any bound that depends only on the hypothesis class (VC, class-level Rademacher, uniform convergence over $\mathcal H$) must be vacuous. Generalization on real data has to come from the interaction of the **data distribution** with the **algorithm** (implicit bias, stability, the solution found).

**Nagarajan & Kolter (2019)**, "Uniform convergence may be unable to explain generalization in deep learning": even uniform convergence restricted to the hypotheses the algorithm actually outputs on typical training sets can be nearly vacuous. They build overparameterized settings (including linear classifiers and nets trained by GD) where test error is small but every such two-sided bound is close to 1. They also observed that norm-based bounds can *grow* with training-set size. Responses: PAC-Bayes and compression bounds on the learned solution, algorithmic stability, implicit-bias and benign-overfitting analyses.""",
        "key_points": [
            "standard nets trained with SGD fit completely random labels (and random pixels) to ~100% train accuracy with the same hyperparameters, only somewhat slower",
            "explicit regularization (weight decay, dropout, augmentation) is neither necessary nor sufficient for good generalization on real labels",
            "since the class + algorithm can fit any labeling, its Rademacher complexity on the data is ~1 and class-only bounds are vacuous",
            "generalization must come from the data distribution and the algorithm's implicit bias, not capacity alone",
            "Nagarajan & Kolter: even uniform convergence over only the hypotheses the algorithm outputs can be vacuous",
        ],
        "links": [
            {"label": "Zhang et al. 2016 (arXiv 1611.03530)", "url": "https://arxiv.org/abs/1611.03530"},
            {"label": "Nagarajan & Kolter (arXiv 1902.04742)", "url": "https://arxiv.org/abs/1902.04742"},
        ],
    },
    {
        "id": "thy-implicit-bias-max-margin",
        "type": "math",
        "track": "theory",
        "concept": "Generalization in deep learning",
        "title": "Implicit bias: GD on separable logistic regression",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Linearly separable data $\{(x_i,y_i)\}$, logistic loss $L(w)=\sum_i\log(1+e^{-y_iw^\top x_i})$, gradient descent with a small step from any initialization. The loss has no finite minimizer. What happens to $\lVert w_t\rVert$ and to $w_t/\lVert w_t\rVert$? State the result, sketch why, give the convergence rate, and contrast with GD on underdetermined least squares. How does the answer change with the optimizer's geometry and for deep homogeneous networks?""",
        "answer": r"""**Result** (Soudry et al., 2018). $L(w_t)\to0$, $\lVert w_t\rVert\to\infty$ like $\log t$, and the direction converges to the **$\ell_2$ max-margin** separator:
$$\frac{w_t}{\lVert w_t\rVert}\to\frac{\hat w}{\lVert\hat w\rVert},\qquad\hat w=\arg\min\lVert w\rVert^2\ \text{s.t.}\ y_iw^\top x_i\ge1,$$
the hard-margin SVM, even though nothing in the loss asks for a margin.

**Why.** $-\nabla L=\sum_iy_ix_i\,\sigma(-y_iw^\top x_i)\approx\sum_iy_ix_ie^{-y_iw^\top x_i}$ once margins are large. The weights are exponential in the margins, so as $\lVert w\rVert$ grows the gradient is dominated by the points with the **smallest margin**. Asymptotically $w_t\approx\hat w\log t+\rho_t$ with $\rho_t$ bounded, and the accumulated update is a nonnegative combination of support vectors only. That is exactly the SVM KKT condition $\hat w=\sum_i\alpha_iy_ix_i$, $\alpha_i\ge0$, $\alpha_i>0$ only where the margin is tight. The exponential tail of the loss is essential.

**Rate.** The direction converges only as $O(1/\log t)$, so the margin keeps improving long after training error hits 0. That is one argument for training past zero error.

**Contrast.** Underdetermined least squares has minimizers. GD from $w_0=0$ stays in the row space and converges (linearly) to the min-$\ell_2$-norm interpolant $X^+y$; from $w_0\ne0$, to the interpolant closest to $w_0$.

**Geometry.** Steepest descent with respect to a norm $\lVert\cdot\rVert$ converges to the max-margin solution in that norm (Gunasekar et al., 2018); sign-descent / Adam-like updates bias toward $\ell_\infty$ margin. Homogeneous nets (e.g. bias-free ReLU) trained by gradient flow on logistic loss converge in direction to a KKT point of the parameter-space max-margin problem (Lyu & Li 2020; Ji & Telgarsky 2020), not necessarily the global max margin.""",
        "key_points": [
            "the loss goes to 0 only as ‖w_t‖ → ∞ (growing like log t), so the question is the direction",
            "w_t/‖w_t‖ converges to the L2 max-margin (hard-margin SVM) solution (Soudry et al. 2018)",
            "the exponential tail makes the gradient dominated by minimum-margin points, matching the SVM KKT conditions (w ∝ Σ α_i y_i x_i over support vectors)",
            "directional convergence is slow, O(1/log t), so the margin keeps improving after training error is 0",
            "underdetermined least squares from w0 = 0 instead converges to the min-ℓ2-norm interpolant X⁺y",
            "the bias depends on geometry: steepest descent in a norm gives that norm's max margin; homogeneous nets converge to KKT points of a margin problem",
        ],
        "links": [{"label": "Soudry et al. (arXiv 1710.10345)", "url": "https://arxiv.org/abs/1710.10345"}],
    },
    {
        "id": "thy-ntk-lazy-regime",
        "type": "recall",
        "track": "theory",
        "concept": "Generalization in deep learning",
        "title": "NTK, lazy training, and feature learning",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""What is the neural tangent kernel? Under what scaling does training a very wide network reduce to kernel regression with a fixed kernel, and why? What did Chizat & Bach's "lazy training" add? Why is the NTK picture widely believed *not* to explain deep learning's success, and what is the alternative infinite-width regime?""",
        "answer": r"""**NTK.** For $f(x;\theta)$, $\Theta(x,x')=\nabla_\theta f(x;\theta)^\top\nabla_\theta f(x';\theta)$. Under gradient flow on squared loss, the function evolves as $\dot f_t(X)=-\eta\,\Theta_t(X,X)\,(f_t(X)-y)$: function-space GD with a time-varying kernel.

**Infinite width** (Jacot et al., 2018). In the NTK parameterization (standard-normal weights, each layer's output scaled by $1/\sqrt{\text{width}}$), as width $\to\infty$ the kernel at init converges to a deterministic $\Theta^\infty$ and **stays constant** during training. Each weight moves $O(1/\sqrt{\text{width}})$; the function moves $O(1)$ because many weights move together, but the Jacobian (the features) does not change. The network then behaves like its linearization around init. With squared loss it converges to
$$f_\infty(x)=f_0(x)+\Theta(x,X)\Theta(X,X)^{-1}(y-f_0(X)),$$
kernel regression (the min-RKHS-norm interpolant). Global-convergence proofs for overparameterized nets follow from $\Theta(X,X)\succ0$.

**Lazy training** (Chizat & Bach, 2019). Laziness is not special to width: any model rescaled as $\alpha f$ with large $\alpha$ fits the data with tiny parameter changes, so the linearization holds. It is a consequence of the scaling choice.

**Why it isn't the explanation.** In the lazy regime features never change: no representation learning, no feature reuse or transfer. Infinite-width NTK and CNTK kernels underperform well-trained finite nets. Empirically the empirical NTK changes a lot early in training and aligns with the task.

**Alternative.** The mean-field / maximal-update (μP) parameterization, with output scaled like $1/\text{width}$, keeps feature updates $O(1)$ as width $\to\infty$: the **feature-learning limit** (Yang & Hu, 2021). It is also what makes hyperparameters transfer across widths.""",
        "key_points": [
            "NTK Θ(x,x') = ⟨∇_θ f(x), ∇_θ f(x')⟩; under gradient flow on squared loss, df/dt = −η Θ (f − y)",
            "in NTK parameterization the kernel becomes deterministic at init and constant during training as width → ∞ (weights move O(1/√width))",
            "training then equals kernel regression with Θ (the linearized model), which gives global convergence proofs",
            "lazy training (Chizat & Bach): any model with a large output scale is lazy; it is a scaling choice, not inherent to width",
            "in the lazy regime features do not change, so no representation learning, and NTK kernels underperform trained nets",
            "the alternative is the mean-field / μP feature-learning limit, where features move O(1) at infinite width",
        ],
    },
    {
        "id": "thy-pac-bayes-flat-minima",
        "type": "recall",
        "track": "theory",
        "concept": "Generalization in deep learning",
        "title": "PAC-Bayes bounds and flat minima",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""State a McAllester-style PAC-Bayes bound. Explain how it connects flat minima to generalization (what $Q$ and $P$ you would choose for a trained network), and how Dziugaite & Roy (2017) obtained a non-vacuous bound for a real neural network. What are the weaknesses of the flat-minima story?""",
        "answer": r"""**Bound.** Fix a prior $P$ over hypotheses before seeing data. With probability $\ge1-\delta$, **for all** posteriors $Q$ simultaneously:
$$\mathbb E_{h\sim Q}L(h)\le\mathbb E_{h\sim Q}\hat L(h)+\sqrt{\frac{\mathrm{KL}(Q\Vert P)+\ln(2\sqrt m/\delta)}{2m}}.$$
$\mathrm{KL}(Q\Vert P)$ plays the role of $\ln|\mathcal H|$: a point mass on $h$ in a finite class with uniform $P$ recovers the Occam bound. The bound concerns the **stochastic** (Gibbs) classifier that samples $h\sim Q$.

**Flat minima.** Take $Q=\mathcal N(w^\star,\sigma^2I)$ around the trained weights and $P=\mathcal N(w_0,\sigma_0^2I)$ centered at the init. Then
$$\mathrm{KL}=\frac{\lVert w^\star-w_0\rVert^2}{2\sigma_0^2}+\frac d2\Big(\frac{\sigma^2}{\sigma_0^2}-1-\ln\frac{\sigma^2}{\sigma_0^2}\Big).$$
If the training loss stays low under perturbations of size $\sigma$ (a **flat** minimum), you can take $\sigma$ large, which keeps the empirical term small and the KL small. A sharp minimum forces a tiny $\sigma$ and a large KL. Flatness is "few bits needed to specify the weights": compression.

**Dziugaite & Roy (2017)** optimized the bound directly over $Q$ (mean and per-parameter variances), starting from the SGD solution, on binary MNIST with stochastic multilayer nets. They got non-vacuous error bounds (around 0.2) where VC-style bounds were vacuous, and the bound became vacuous on random labels, as it should.

**Weaknesses.** It bounds the stochastic net, not the deterministic one. Sharpness is not reparameterization-invariant: rescaling ReLU layers by $\alpha$ and $1/\alpha$ leaves the function unchanged but makes a minimum arbitrarily sharp (Dinh et al., 2017). The distance from init $\lVert w^\star-w_0\rVert$ often dominates the bound. Large-scale studies (Jiang et al., 2019) find some sharpness-based PAC-Bayes measures correlate well with generalization, but correlation is not explanation.""",
        "key_points": [
            "E_Q L ≤ E_Q L̂ + sqrt((KL(Q‖P) + ln(2√m/δ))/(2m)), with the prior P fixed before the data and the bound holding for all Q at once",
            "KL(Q‖P) acts as a description length; a point mass on a finite class recovers the ln|H| Occam bound",
            "flat minimum ⇒ a wide Gaussian Q around w* keeps training loss low with small KL to a prior centered at init ⇒ tighter bound",
            "Dziugaite & Roy optimized the bound over Gaussian Q starting from SGD weights and got non-vacuous bounds on MNIST",
            "caveats: it bounds the stochastic classifier; sharpness is not reparameterization-invariant (Dinh et al.); distance from init dominates",
        ],
        "links": [{"label": "Dziugaite & Roy (arXiv 1703.11008)", "url": "https://arxiv.org/abs/1703.11008"}],
    },
    # ------------------------------------------------------------------ expressivity
    {
        "id": "thy-universal-approximation",
        "type": "recall",
        "track": "theory",
        "concept": "Expressivity & approximation",
        "title": "Universal approximation, Barron, and depth separation",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://arxiv.org/abs/1602.04485",
        "prompt": r"""State the universal approximation theorem for one-hidden-layer networks precisely: which functions, in which norm, on what domain, for which activations. List what it does *not* say. Then explain what Barron's theorem adds and what depth-separation results (Telgarsky 2016; Eldan & Shamir 2016) show.""",
        "answer": r"""**UAT** (Cybenko 1989 for sigmoids; Hornik 1991; Leshno et al. 1993 for any continuous non-polynomial activation): for every continuous $f$ on a **compact** $K\subset\mathbb R^d$ and every $\epsilon>0$ there is a **finite** width $w$ and a network $\sum_{j=1}^wa_j\sigma(w_j^\top x+b_j)$ within $\epsilon$ of $f$ **uniformly on $K$**. One hidden layer is dense in $C(K)$. A polynomial activation fails, because the network is then a polynomial of bounded degree.

**What it does not say.**
- *How wide.* For generic $s$-smooth functions the width needed scales like $\epsilon^{-d/s}$: the curse of dimensionality.
- *Learnability.* Nothing about whether gradient descent finds the weights, or how many samples are needed.
- *Off $K$.* Nothing about extrapolation outside the compact domain.

**Barron (1993).** If $C_f=\int\lVert\omega\rVert\,|\hat f(\omega)|\,d\omega<\infty$, a width-$k$ sigmoidal network achieves squared $L_2(\mu)$ error $\le(2rC_f)^2/k$ on a ball of radius $r$. The rate $1/k$ does not depend on $d$: for this function class, shallow networks escape the curse that linear combinations of fixed basis functions suffer.

**Depth separation.**
- *Telgarsky (2016):* there are functions computed by networks with $\Theta(k^3)$ layers of constant width that networks with $O(k)$ layers cannot approximate unless they have $\Omega(2^k)$ nodes. Mechanism: composing the tent map $k$ times gives $2^k$ linear pieces, while a ReLU net's piece count grows only polynomially in width for fixed depth.
- *Eldan & Shamir (2016):* an essentially radial function on $\mathbb R^d$ that a small 3-layer net computes but any 2-layer net needs width exponential in $d$ to approximate to constant accuracy.

**Takeaway.** Expressivity is cheap. What matters is efficiency, meaning how many units for which function class, plus optimization and generalization. Depth buys compositional structure exponentially more cheaply than width.""",
        "key_points": [
            "one hidden layer with a continuous non-polynomial activation is dense in C(K) under the sup norm on compact K: finite width suffices for any ε",
            "it says nothing about the width needed (can be exponential in d), about optimization or sample complexity, or about behavior outside K",
            "Barron: functions with finite ∫‖ω‖|f̂(ω)|dω are approximated by width-k nets with squared L2 error O(C_f²/k), independent of dimension",
            "Telgarsky: Θ(k³)-layer constant-width ReLU nets need Ω(2^k) nodes at depth O(k); composed tent maps create 2^k linear pieces",
            "Eldan & Shamir: a 3-layer net computes a function that 2-layer nets need width exponential in d to approximate",
        ],
        "links": [
            {"label": "Telgarsky, Benefits of depth (arXiv 1602.04485)", "url": "https://arxiv.org/abs/1602.04485"},
            {"label": "Eldan & Shamir, The Power of Depth (arXiv 1512.03965)", "url": "https://arxiv.org/abs/1512.03965"},
        ],
    },
    {
        "id": "thy-sawtooth-depth-puzzle",
        "type": "puzzle",
        "track": "theory",
        "concept": "Expressivity & approximation",
        "title": "Width a shallow ReLU net needs for a 10-fold tent map",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://arxiv.org/abs/1602.04485",
        "prompt": r"""The tent map $t(x)=2\,\mathrm{relu}(x)-4\,\mathrm{relu}(x-\tfrac12)$ maps $[0,1]$ onto $[0,1]$. Let $f_k=t\circ t\circ\cdots\circ t$ ($k$ times): a ReLU network of depth $k$ with 2 units per layer computes it.

A one-hidden-layer ReLU network with $w$ hidden units, $g(x)=\sum_{j=1}^wa_j\,\mathrm{relu}(w_jx+b_j)+c$, is piecewise linear on $\mathbb R$ with at most $w+1$ linear pieces. For $k=10$, what is the smallest $w$ that this piece-counting argument allows for a one-hidden-layer network to equal $f_{10}$ on $[0,1]$?""",
        "final_answer": "1023",
        "accept": ["1023", "2^10-1", "2^10 - 1"],
        "answer_tol": 0.5,
        "answer": r"""$t$ is $2x$ on $[0,\frac12]$ and $2-2x$ on $[\frac12,1]$: each half is mapped linearly onto all of $[0,1]$. So composing with $t$ once more splits every linear piece of $f_{k-1}$ into two, and $f_k$ is a sawtooth with $2^k$ linear pieces ($2^{k-1}$ teeth). $f_{10}$ has $1024$ pieces, so $g$ needs $w+1\ge1024$, i.e. $w\ge1023$ hidden units, versus 20 units for the depth-10 network.

Each hidden unit contributes one breakpoint, which is where the $w+1$ comes from. More generally, a ReLU network of width $w$ and depth $L$ has at most $(O(w))^L$ pieces in 1-D. Telgarsky turns this counting into an approximation lower bound: a shallow network with few pieces cannot even approximate the highly oscillating $f_k$ in $L_1$. Depth multiplies pieces; width only adds them.""",
    },
    # ------------------------------------------------------------------ lower bounds
    {
        "id": "thy-statistical-vs-computational",
        "type": "recall",
        "track": "theory",
        "concept": "Lower bounds",
        "title": "Sample complexity vs computational hardness",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Statistical and computational complexity of learning can come apart. Give (a) a class that is learnable from few samples but believed hard to learn efficiently, (b) an example where improper learning is efficient while proper learning is NP-hard, (c) what this means for gradient-based learning of sparse parities, and (d) one statistical-computational gap outside classification.""",
        "answer": r"""Finite VC dimension (or $\ln|\mathcal H|=\mathrm{poly}(n)$) makes ERM statistically sufficient, but says nothing about the time to find the ERM.

**(a) Parities.** $f_S(x)=\bigoplus_{i\in S}x_i$ on $\{0,1\}^n$: $|\mathcal H|=2^n$, VC $=n$. Noiseless, Gaussian elimination learns them in polynomial time. With random label noise (**LPN**), $O(n/\epsilon^2)$ samples suffice statistically, but the best known algorithms take $2^{O(n/\log n)}$ time (Blum–Kalai–Wasserman). LPN hardness is a standard cryptographic assumption. Likewise, intersections of halfspaces and small-depth circuits are hard to learn under cryptographic assumptions.

**(b) Proper vs improper.** Properly learning 3-term DNF (outputting a 3-term DNF) is NP-hard (unless RP = NP). But every 3-term DNF can be rewritten as a 3-CNF, and 3-CNFs are efficiently PAC-learnable, so learning with a *larger* hypothesis class is easy (Pitt & Valiant). The output representation matters.

**(c) Sparse $k$-parities.** About $k\log n$ samples suffice statistically. Statistical-query algorithms need $n^{\Omega(k)}$ queries, and noisy or minibatch gradient methods behave like SQ algorithms, so GD needs roughly $n^{k}$ compute. Barak et al. (2022) show SGD on neural nets does learn sparse parities near this limit, with "hidden progress" behind a flat loss curve. Intermediate supervision (e.g. chain-of-thought-like decompositions) can break the problem into easy steps.

**(d) Planted clique / sparse PCA.** A planted clique in $G(n,1/2)$ is detectable information-theoretically once its size exceeds $\approx2\log_2n$, but polynomial-time algorithms are only known for size $\Omega(\sqrt n)$. Sparse PCA has an analogous gap, with reductions from planted clique.""",
        "key_points": [
            "statistical learnability (finite VC, ln|H| bounds) says nothing about running time; ERM can be intractable",
            "learning parity with noise: O(n/ε²) samples suffice but the best known algorithms are ~2^{n/log n} (BKW); hardness is a cryptographic assumption",
            "sparse k-parities have SQ lower bounds n^{Ω(k)}; gradient methods behave like SQ algorithms, so need ~n^k compute despite O(k log n) samples",
            "3-term DNF: proper learning is NP-hard but improper learning via 3-CNF is efficient",
            "statistical-computational gaps elsewhere: planted clique detectable at ~2 log n but poly-time only at ~√n",
        ],
    },
    {
        "id": "thy-fano-inequality",
        "type": "math",
        "track": "theory",
        "concept": "Lower bounds",
        "title": "Fano's inequality and minimax lower bounds",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""State Fano's inequality for estimating $X\in\mathcal X$ ($|\mathcal X|=K$) from $Y$, prove it, and derive the weak form $P_e\ge(H(X\mid Y)-1)/\log_2K$. Then explain how it is used (a) to show reliable classification is impossible when $I(X;Y)$ is small, and (b) to prove minimax lower bounds for estimation ("Fano's method").""",
        "answer": r"""**Statement.** For any estimator $\hat X=g(Y)$ with $P_e=P(\hat X\ne X)$:
$$H(X\mid Y)\le h(P_e)+P_e\log(K-1).$$
**Proof.** Let $E=\mathbb 1[\hat X\ne X]$ and expand $H(E,X\mid\hat X)$ two ways. First, $H(X\mid\hat X)+H(E\mid X,\hat X)=H(X\mid\hat X)$, since $E$ is a function of $(X,\hat X)$. Second, $H(E\mid\hat X)+H(X\mid E,\hat X)\le h(P_e)+P_e\log(K-1)$: if $E=0$ then $X=\hat X$; if $E=1$, $X$ is one of the $K-1$ other values. Finally, data processing gives $H(X\mid Y)\le H(X\mid\hat X)$.

**Weak form.** $h(P_e)\le1$ bit and $\log(K-1)\le\log K$ give $P_e\ge\dfrac{H(X\mid Y)-1}{\log_2K}$.

**(a)** For $X$ uniform, $H(X\mid Y)=\log_2K-I(X;Y)$, so
$$P_e\ge1-\frac{I(X;Y)+1}{\log_2K}.$$
If the observation carries far fewer bits than $\log_2K$, the error is near 1. This is the converse of the channel coding theorem: transmitting at rate above capacity forces error bounded away from 0.

**(b) Fano's method.** Pick a packing $\theta_1,\dots,\theta_K$ of the parameter space with pairwise separation $2\delta$. Let nature pick $J$ uniformly and generate data from $P_{\theta_J}$. Any estimator within $\delta$ of the truth identifies $J$, so
$$\inf_{\hat\theta}\sup_\theta P(d(\hat\theta,\theta)\ge\delta)\ge1-\frac{I(J;\text{data})+\log2}{\log K}\quad(\text{nats}),$$
with $I(J;\text{data})\le n\max_{j,k}\mathrm{KL}(P_{\theta_j}\Vert P_{\theta_k})$. Choosing $\delta$ to balance $nKL\sim\delta^2n$ against $\log K\sim d$ yields rates like $\Omega(\sigma^2d/n)$ squared error for $d$-dimensional Gaussian mean estimation, and $\Omega(d/\epsilon)$-type sample-complexity lower bounds in learning.""",
        "key_points": [
            "Fano: H(X|Y) ≤ h(P_e) + P_e log(K−1) for any estimator of X (K values) from Y",
            "proof: expand H(E, X | X̂) two ways with the error indicator E, then data processing H(X|Y) ≤ H(X|X̂)",
            "weak form P_e ≥ (H(X|Y) − 1)/log2 K, using h(P_e) ≤ 1 bit",
            "for uniform X, P_e ≥ 1 − (I(X;Y) + 1)/log2 K: few bits of information force high error (channel-coding converse)",
            "Fano's method: a 2δ-separated packing plus I ≤ n·max KL gives minimax lower bounds such as Ω(d/n)",
        ],
    },
    {
        "id": "thy-fano-puzzle",
        "type": "puzzle",
        "track": "theory",
        "concept": "Lower bounds",
        "title": "Fano lower bound on a 5-way classifier",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""A label $X$ takes 5 values. From features $Y$ you know $H(X\mid Y)=1.5$ bits. Using Fano's inequality $H(X\mid Y)\le h(P_e)+P_e\log_2(K-1)$ with the crude bound $h(P_e)\le1$ bit, what is the smallest error probability any classifier $g(Y)$ could have?""",
        "final_answer": "0.25",
        "accept": ["0.25", "1/4", "25%"],
        "answer_tol": 1e-9,
        "answer": r"""$1.5\le1+P_e\log_2(5-1)=1+2P_e\Rightarrow P_e\ge0.25$.

So no classifier can beat 25% error, whatever its architecture. The bound is crude (we replaced $h(P_e)$ by 1). Solving the full inequality $1.5\le h(P_e)+2P_e$ numerically gives a larger bound, about 0.31.""",
    },
    {
        "id": "thy-le-cam-coin",
        "type": "math",
        "track": "theory",
        "concept": "Lower bounds",
        "title": "Le Cam's two-point method: why 1/ε² coin flips",
        "difficulty": "medium",
        "priority": 3,
        "source": "https://web.stanford.edu/class/stats311/lecture-notes.pdf",
        "prompt": r"""A coin has bias $\frac12+\epsilon$ or $\frac12-\epsilon$, each with prior probability $\frac12$, and you see $n$ flips.
(a) Show that the smallest possible average error of any test is $\frac12\big(1-\mathrm{TV}(P_+^n,P_-^n)\big)$.
(b) Use Pinsker's inequality and the additivity of KL over i.i.d. samples to show that $n=\Omega(1/\epsilon^2)$ flips are needed to get error below $1/4$.
(c) Turn this into a minimax lower bound for estimating a Bernoulli mean under squared error, and compare with the sample mean.
(d) Why bound TV through KL (or Hellinger) instead of computing it directly?""",
        "answer": r"""**(a)** A test is a set $A$ (say "$+$" on $A$). Its average error is $\frac12[P_+(A^c)+P_-(A)]=\frac12[1-(P_+(A)-P_-(A))]\ge\frac12(1-\mathrm{TV})$, since $\mathrm{TV}=\sup_A(P_+(A)-P_-(A))$. Equality holds for the likelihood-ratio test $A=\{p_+>p_-\}$.

**(b)** $\mathrm{KL}(P_+^n\Vert P_-^n)=n\,\mathrm{KL}(\mathrm{Bern}(\tfrac12+\epsilon)\Vert\mathrm{Bern}(\tfrac12-\epsilon))=n\cdot2\epsilon\ln\frac{1+2\epsilon}{1-2\epsilon}\approx8n\epsilon^2$ (at most $9n\epsilon^2$ for $\epsilon\le\frac14$). Pinsker: $\mathrm{TV}\le\sqrt{\mathrm{KL}/2}\le\epsilon\sqrt{4.5n}$. If $n\le1/(18\epsilon^2)$ then $\mathrm{TV}\le\frac12$ and every test errs with probability $\ge\frac14$. Distinguishing an $\epsilon$ edge takes $\Theta(1/\epsilon^2)$ samples; the majority vote achieves it.

**(c) Estimation to testing.** If $\hat p$ were within $\epsilon$ of the truth under both coins, thresholding $\hat p$ at $\frac12$ would test perfectly. So $\max_\pm P(|\hat p-p|\ge\epsilon)\ge\frac12(1-\mathrm{TV})$ and
$$\inf_{\hat p}\max_{p}\mathbb E(\hat p-p)^2\ge\epsilon^2\cdot\tfrac12(1-\mathrm{TV}).$$
Choosing $\epsilon\asymp1/\sqrt n$ keeps TV $\le\frac12$ and gives $\Omega(1/n)$. The sample mean has risk $p(1-p)/n\le\frac1{4n}$, so the rate is optimal up to constants.

**(d)** TV does not tensorize: $\mathrm{TV}(P^n,Q^n)$ has no simple formula in terms of $\mathrm{TV}(P,Q)$. KL adds ($n\cdot\mathrm{KL}$) and the Hellinger affinity multiplies, so they turn an $n$-sample question into a one-sample computation.

**Uses.** The same two-point construction gives the $\Omega(1/\epsilon^2)$ agnostic PAC lower bound, says that detecting a 1-point accuracy difference between two models needs on the order of $10^4$ eval examples, and underlies bandit regret lower bounds. Fano's method is the multi-hypothesis version.""",
        "key_points": [
            "best test error under a uniform prior is ½(1 − TV(P₊ⁿ, P₋ⁿ)), achieved by the likelihood-ratio test",
            "KL tensorizes: KL(P₊ⁿ‖P₋ⁿ) = n·2ε ln((1+2ε)/(1−2ε)) ≈ 8nε²",
            "Pinsker TV ≤ sqrt(KL/2) ≈ 2ε√n, so n ≲ 1/ε² leaves error bounded away from 0: Θ(1/ε²) samples are needed",
            "estimation reduces to testing: separation 2ε and ε ~ 1/√n give a minimax squared-error lower bound Ω(1/n), matched by the sample mean's p(1−p)/n",
            "TV is bounded via KL or Hellinger because those tensorize over i.i.d. samples and TV does not",
        ],
        "links": [{"label": "Duchi, Lecture Notes on Statistics and Information Theory (§8.3)", "url": "https://web.stanford.edu/class/stats311/lecture-notes.pdf"}],
    },
    # ------------------------------------------------------------------ information theory
    {
        "id": "thy-entropy-mi-properties",
        "type": "recall",
        "track": "theory",
        "concept": "Entropy & mutual information",
        "title": "Entropy and mutual information: definitions and properties",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Define entropy, conditional entropy and mutual information for discrete variables, and list their key properties: ranges, when each is zero or maximal, chain rules, and what conditioning does. What changes for differential entropy?""",
        "answer": r"""**Entropy** $H(X)=-\sum_xp(x)\log p(x)\in[0,\log|\mathcal X|]$: 0 iff $X$ is deterministic, $\log|\mathcal X|$ iff uniform; concave in $p$. It is the minimal expected code length (bits with $\log_2$).

**Conditional entropy** $H(X\mid Y)=\sum_yp(y)H(X\mid Y=y)=H(X,Y)-H(Y)$. Conditioning reduces entropy *on average*, $H(X\mid Y)\le H(X)$, with equality iff independent; a particular $H(X\mid Y=y)$ can exceed $H(X)$. Chain rule: $H(X_1,\dots,X_n)=\sum_iH(X_i\mid X_{<i})\le\sum_iH(X_i)$. This is exactly the autoregressive LM factorization.

**Mutual information**
$$I(X;Y)=H(X)-H(X\mid Y)=H(X)+H(Y)-H(X,Y)=\mathrm{KL}\big(p(x,y)\Vert p(x)p(y)\big)\ge0.$$
Symmetric, 0 iff independent, $I(X;X)=H(X)$, invariant under separate bijections of $X$ and $Y$. Chain rule: $I(X;Y,Z)=I(X;Y)+I(X;Z\mid Y)$. Conditioning can **increase or decrease** MI. XOR: $I(X;Y)=0$ but $I(X;Y\mid X\oplus Y)=1$ bit.

**Differential entropy** $h(X)=-\int f\log f$ can be negative ($h(\mathrm{U}[0,a])=\log a$) and is not invariant under reparameterization ($h(aX)=h(X)+\log|a|$). For a fixed variance the Gaussian maximizes it, $\tfrac12\log(2\pi e\sigma^2)$. MI between continuous variables remains nonnegative and reparameterization-invariant (the Jacobians cancel), and is the limit of the MI of discretizations. Entropy is not: it diverges as the bins shrink.""",
        "key_points": [
            "H(X) = −Σ p log p lies between 0 (deterministic) and log|X| (uniform), and is concave",
            "H(X|Y) = H(X,Y) − H(Y) ≤ H(X) on average; chain rule H(X1..Xn) = Σ H(Xi | X<i)",
            "I(X;Y) = H(X) − H(X|Y) = KL(p(x,y) ‖ p(x)p(y)) ≥ 0, symmetric, zero iff independent",
            "conditioning can increase MI (XOR: I(X;Y) = 0 but I(X;Y|Z) = 1 bit)",
            "differential entropy can be negative and shifts by log|a| under scaling; MI stays invariant; the Gaussian maximizes h at fixed variance",
        ],
    },
    {
        "id": "thy-bsc-capacity-puzzle",
        "type": "puzzle",
        "track": "theory",
        "concept": "Entropy & mutual information",
        "title": "Capacity of a binary symmetric channel",
        "difficulty": "easy",
        "priority": 1,
        "prompt": r"""A binary symmetric channel flips each bit independently with probability $0.11$. What is its capacity in bits per channel use, to 2 decimal places?""",
        "final_answer": "0.5",
        "accept": ["0.5", "0.50", "1/2"],
        "answer_tol": 0.006,
        "answer": r"""$C=\max_{p(x)}I(X;Y)=1-h(0.11)$, achieved by a uniform input. $h(0.11)=-0.11\log_20.11-0.89\log_20.89\approx0.350+0.150=0.4999$, so $C\approx0.50$ bits per use. Even 11% noise halves the rate.

$I(X;Y)=H(Y)-H(Y\mid X)$, where $H(Y\mid X)=h(p)$ regardless of the input and $H(Y)\le1$, with equality for uniform input.""",
    },
    {
        "id": "thy-infonce-mi-bound",
        "type": "math",
        "track": "theory",
        "concept": "Entropy & mutual information",
        "title": "InfoNCE is a mutual-information lower bound capped at log K",
        "difficulty": "hard",
        "priority": 3,
        "source": "https://arxiv.org/abs/1905.06922",
        "prompt": r"""Draw $(x,y_1)\sim p(x,y)$ and negatives $y_2,\dots,y_K\sim p(y)$ i.i.d. For a critic $f(x,y)$ define
$$I_{\text{NCE}}(f)=\mathbb E\Big[\log\frac{e^{f(x,y_1)}}{\frac1K\sum_{k=1}^Ke^{f(x,y_k)}}\Big].$$
(a) Show $I_{\text{NCE}}(f)\le\log K$ for every critic.
(b) Show $I_{\text{NCE}}(f)\le I(X;Y)$. Hint: treat it as identifying which of the $K$ candidates is the positive.
(c) What do (a) and (b) imply for estimating a large MI, and how do the DV/MINE and NWJ bounds trade this off?
(d) What is the fundamental limit on certifying large MI from samples?""",
        "answer": r"""**(a)** $e^{f(x,y_1)}$ is one of the $K$ terms in the denominator sum, so the ratio inside the log is $\le K$ for every sample. Hence $I_{\text{NCE}}\le\log K$.

**(b)** Put the positive at a uniformly random index $J$. Then $q_f(J\mid x,y_{1:K})=e^{f(x,y_J)}/\sum_ke^{f(x,y_k)}$ is a classifier for $J$, and $I_{\text{NCE}}=\log K+\mathbb E\log q_f(J\mid\cdot)$. Cross-entropy is at least the conditional entropy: $-\mathbb E\log q_f\ge H(J\mid X,Y_{1:K})=\log K-I(J;X,Y_{1:K})$. So $I_{\text{NCE}}\le I(J;X,Y_{1:K})$. The $Y$'s alone are i.i.d. $p(y)$ whatever $J$ is, so $I(J;X,Y_{1:K})=I(J;X\mid Y_{1:K})\le I(X;J,Y_{1:K})=I(X;Y_J)=I(X;Y)$. The bound is tight as $K\to\infty$ with the optimal critic $f=\log p(y\mid x)+c(x)$.

**(c)** InfoNCE has low variance but is **capped at $\log K$**: with a batch of 1024 it can never report more than $\ln1024\approx6.9$ nats (10 bits), so it is badly biased when the true MI is large, and certifying $I$ nats needs $K\gtrsim e^I$. The **DV** bound $I\ge\mathbb E_p[T]-\log\mathbb E_{p(x)p(y)}e^T$ (used by MINE) and the **NWJ** bound $I\ge\mathbb E_p[f]-e^{-1}\mathbb E_{p(x)p(y)}e^f$ are not capped, but their estimators average $e^{T}$ under the product of marginals, and that term's variance grows roughly like $e^{I}$. MINE also has biased minibatch gradients because of the log of an expectation. Poole et al. (2019) unify these as one family and interpolate the bias–variance trade-off.

**(d)** McAllester & Stratos (2020): any distribution-free, high-confidence lower bound on MI computed from $N$ samples is at most $O(\ln N)$. Large MI cannot be certified from data. In representation learning these bounds work as training objectives, not estimators, and their success depends on the critic and encoder inductive biases more than on MI itself (Tschannen et al., 2020).""",
        "key_points": [
            "the positive's exponentiated score is one of the K summands, so each log-ratio is ≤ log K and I_NCE ≤ log K for any critic",
            "InfoNCE is log K minus the cross-entropy of identifying the positive index J; cross-entropy ≥ H(J | data) gives I_NCE ≤ I(J; X, Y_1:K) ≤ I(X;Y)",
            "consequence: estimates saturate at log K (≈ 6.9 nats for K = 1024), so certifying I nats needs K ≳ e^I",
            "DV/MINE and NWJ bounds are not capped but their estimators have variance growing roughly like e^I (bias–variance trade-off, Poole et al.)",
            "McAllester & Stratos: any distribution-free high-confidence MI lower bound from N samples is O(ln N)",
        ],
        "links": [
            {"label": "Poole et al., On Variational Bounds of MI (arXiv 1905.06922)", "url": "https://arxiv.org/abs/1905.06922"},
            {"label": "McAllester & Stratos (arXiv 1811.04251)", "url": "https://arxiv.org/abs/1811.04251"},
        ],
    },
    {
        "id": "thy-data-processing-inequality",
        "type": "math",
        "track": "theory",
        "concept": "Data processing & bottlenecks",
        "title": "Prove the data-processing inequality",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Prove that if $X\to Y\to Z$ is a Markov chain then $I(X;Z)\le I(X;Y)$. When does equality hold? Give two consequences for machine learning.""",
        "answer": r"""Expand $I(X;Y,Z)$ with the chain rule in both orders:
$$I(X;Y,Z)=I(X;Z)+I(X;Y\mid Z)=I(X;Y)+I(X;Z\mid Y).$$
The Markov property says $X\perp Z\mid Y$, so $I(X;Z\mid Y)=0$. Therefore
$$I(X;Z)=I(X;Y)-I(X;Y\mid Z)\le I(X;Y),$$
because conditional MI is nonnegative.

**Equality** iff $I(X;Y\mid Z)=0$, i.e. $X\to Z\to Y$ is also Markov: $Z$ is a **sufficient statistic** of $Y$ for $X$. Invertible processing is a special case.

**Consequences.**
1. *Representations.* For a network with layers $T_1,T_2,\dots$ we have $Y_{\text{label}}\to X\to T_1\to T_2\to\cdots$. Each layer can only lose information about the input and the label: $I(Y;T_{l+1})\le I(Y;T_l)\le I(Y;X)$. Depth helps by making information **usable** (e.g. linearly decodable, the idea behind "usable information"), not by creating it.
2. *Sufficient statistics and lower bounds.* $T(Y)$ preserves everything about a parameter iff $I(\theta;T(Y))=I(\theta;Y)$. DPI is the step in Fano's inequality that turns $H(X\mid\hat X)$ into $H(X\mid Y)$, and it is why post-processing cannot weaken differential privacy.
3. *Contrastive learning.* InfoNCE lower-bounds $I(V_1;V_2)$ between augmented views, and any encoder output satisfies $I(f(V_1);f(V_2))\le I(V_1;V_2)$.""",
        "key_points": [
            "expand I(X; Y,Z) by the chain rule in both orders: I(X;Z) + I(X;Y|Z) = I(X;Y) + I(X;Z|Y)",
            "the Markov property X ⊥ Z | Y gives I(X;Z|Y) = 0",
            "hence I(X;Z) = I(X;Y) − I(X;Y|Z) ≤ I(X;Y) because conditional MI ≥ 0",
            "equality iff I(X;Y|Z) = 0, i.e. Z is a sufficient statistic of Y for X",
            "consequence: network layers cannot increase information about the input or label (Y → X → T1 → T2); processing only makes it more usable",
        ],
    },
    {
        "id": "thy-information-bottleneck",
        "type": "recall",
        "track": "theory",
        "concept": "Data processing & bottlenecks",
        "title": "Information bottleneck and its critiques",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""State the information bottleneck objective. What did Shwartz-Ziv & Tishby (2017) claim about the training dynamics of deep networks? What are the main critiques (Saxe et al. 2018, and the problem with deterministic networks)? What survives in practice?""",
        "answer": r"""**IB** (Tishby, Pereira, Bialek, 1999). Given $Y\to X\to T$, find a stochastic encoder $p(t\mid x)$ minimizing
$$I(X;T)-\beta\,I(T;Y):$$
compress $X$ as much as possible while keeping information about $Y$. As $\beta\to\infty$ this approaches a minimal sufficient statistic.

**Claim** (Shwartz-Ziv & Tishby, 2017). Plot each layer in the information plane $(I(X;T_l),I(T_l;Y))$ during SGD. There is a short **fitting** phase (both rise), then a long **compression** phase where $I(X;T_l)$ falls. They attributed compression to the diffusion-like noise of SGD and argued it drives generalization, with layers ending near the IB bound.

**Critiques.**
- *Saxe et al. (ICLR 2018):* compression appears with saturating $\tanh$ units but not with ReLU networks, where it comes from binning saturated activations. Networks generalize without compressing, and compression also occurs with full-batch GD, so it is not caused by SGD noise.
- *Deterministic networks:* if $T=f(X)$ is deterministic and (almost everywhere) injective with continuous $X$, then $I(X;T)$ is infinite. With discrete $X$ it equals $H(X)$ and is constant. The plotted values are properties of the binning or density estimator, not the network (Goldfeld et al., 2019; Amjad & Geiger). Compression becomes well-defined only when noise is added, and then it tracks clustering of representations.

**What survives.** The **variational IB** (Alemi et al., 2017): a stochastic encoder $q(z\mid x)$ with the bound $I(X;Z)\le\mathbb E_x\mathrm{KL}(q(z\mid x)\Vert r(z))$ is a useful regularizer (the same objective shape as a β-VAE) and helps robustness. IB remains a good conceptual lens for "minimal sufficient representations", but not an established explanation of why deep nets generalize.""",
        "key_points": [
            "IB objective: minimize I(X;T) − β I(T;Y) over stochastic encoders p(t|x), with Y → X → T",
            "claim: SGD shows a fitting phase then a long compression phase where I(X;T) falls, and compression drives generalization",
            "Saxe et al.: compression appears with saturating tanh but not ReLU, also happens with full-batch GD, and is not needed for generalization",
            "for deterministic nets with continuous inputs I(X;T) is infinite (or constant), so measured values reflect the binning estimator",
            "what survives: variational IB (stochastic encoder, KL upper bound on I(X;Z)) as a regularizer, and IB as a conceptual lens",
        ],
    },
    {
        "id": "thy-compression-prediction",
        "type": "recall",
        "track": "theory",
        "concept": "Coding & compression",
        "title": "Prediction is compression: LMs as compressors",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Explain precisely why a probabilistic model is a compressor and vice versa. With arithmetic coding, what is the code length of a sequence under a model $q$, and what is the expected cost when data come from $p$? How does perplexity fit in, and why do LM loss curves plateau above zero? What did "Language Modeling Is Compression" (Delétang et al., 2023) show? How do you account for the size of the model itself?""",
        "answer": r"""**Codes ⇔ distributions.** Kraft: the lengths $\ell(x)$ of any prefix code satisfy $\sum_x2^{-\ell(x)}\le1$, so $q(x)=2^{-\ell(x)}$ is a (sub)distribution. Conversely, any $q$ yields a prefix code with $\ell(x)=\lceil-\log_2q(x)\rceil$.

**Arithmetic coding** with an autoregressive model encodes a whole sequence in
$$\ell(x_{1:n})\le-\log_2q(x_{1:n})+2=\sum_t-\log_2q(x_t\mid x_{<t})+2\ \text{bits}:$$
the summed per-token log loss, with no per-symbol rounding overhead. If data come from $p$:
$$\mathbb E_p[-\log_2q(X)]=H(p)+\mathrm{KL}(p\Vert q).$$
Cross-entropy loss is literally bits per symbol, entropy is the floor, and KL is the redundancy you pay for a wrong model. Minimizing log loss and minimizing compressed size are the same objective.

**Perplexity** $=\exp(\text{mean NLL in nats})=2^{\text{bits/token}}$, an effective branching factor: a uniform model over $V$ tokens scores exactly $V$, and $\mathrm{PPL}\ge e^{H(p)}$ with equality iff $q=p$. Text has positive entropy, so the loss plateaus at an irreducible floor (the $E$ in $L(N,D)=E+A/N^\alpha+B/D^\beta$); only the KL part can be trained away. Per-token perplexity depends on the tokenizer, so compare models in bits per byte.

**Delétang et al.** used pretrained LMs as arithmetic-coding compressors. Chinchilla-70B, trained mainly on text, compressed ImageNet patches to 43.4% and LibriSpeech audio to 16.4% of raw size, beating PNG (58.5%) and FLAC (30.3%), using only in-context prediction. Caveat: this ignores the model's size.

**Counting the model.**
- *Two-part code*: $L(\text{model})+L(\text{data}\mid\text{model})$. Huge for an LLM unless the dataset is larger still. This is the MDL/Occam view and gives an "optimal model size for a given dataset".
- *Prequential (online) code*: encode $x_t$ with the model trained on $x_{<t}$. The decoder reruns the same deterministic training, so parameters are never sent. The total is $\sum_t-\log q_t(x_t)$, the **area under the one-pass training loss curve** (Blier & Ollivier, 2018). This is why faster-learning models literally compress their training data better.""",
        "key_points": [
            "Kraft: prefix-code lengths define a distribution 2^{−ℓ}, and any model q gives code lengths ≈ −log2 q(x)",
            "arithmetic coding with an autoregressive model encodes x_{1:n} in ≈ −log2 q(x_{1:n}) + 2 bits, i.e. the summed per-token log loss",
            "expected code length under p is H(p) + KL(p‖q): cross-entropy is bits per symbol and KL is the redundancy",
            "perplexity = exp(mean NLL) ≥ e^{H(p)} (uniform model: V); the entropy is the irreducible loss floor (E in scaling laws); compare tokenizers in bits per byte",
            "Delétang et al.: Chinchilla-70B as an arithmetic coder beats PNG/FLAC on image patches and audio, ignoring model size",
            "count the model with a two-part code L(model) + L(data|model), or a prequential code = sum of online losses (area under the one-pass training curve) with no parameter cost",
        ],
        "links": [{"label": "Language Modeling Is Compression (arXiv 2309.10668)", "url": "https://arxiv.org/abs/2309.10668"}],
    },
]
