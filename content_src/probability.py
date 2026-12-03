# Forward Pass content: track "probability" (estimators, sampling, Monte Carlo, info theory, puzzles).

ITEMS = [
    # ------------------------------------------------------------------ code
    {
        "id": "prob-categorical-inverse-cdf",
        "type": "code",
        "track": "probability",
        "concept": "Sampling",
        "title": "Categorical sampling by inverse CDF",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `sample_categorical(probs, u)`: turn given uniforms into categorical samples by inverting the CDF (no `np.random` inside; the output is a deterministic function of `u`).

- `probs`: `(K,)` nonnegative, sums to 1 up to round-off, may contain zeros.
- `u`: `(N,)` floats in $[0, 1)$.
- Return an integer `np.ndarray (N,)`: for each $u$, the index $i$ with $c_{i-1} \le u < c_i$, where $c = \mathrm{cumsum}(\text{probs})$ and $c_{-1} = 0$.
- Never return an index whose probability is 0, even when round-off makes $c_{K-1}$ slightly less than 1 and $u \ge c_{K-1}$ (map such $u$ to the last index with positive probability).

**Example**
```
sample_categorical([0.2, 0.5, 0.3], np.array([0.05, 0.2, 0.65, 0.71]))  ->  array([0, 1, 1, 2])
```""",
        "starter": "def sample_categorical(probs, u):\n    import numpy as np\n    pass\n",
        "solution": r"""def sample_categorical(probs, u):
    import numpy as np
    probs = np.asarray(probs, dtype=float)
    cdf = np.cumsum(probs)
    idx = np.searchsorted(cdf, np.asarray(u, dtype=float), side="right")
    last = int(np.flatnonzero(probs > 0)[-1])
    return np.minimum(idx, last)
""",
        "tests": [
            {"call": "sample_categorical([0.2, 0.5, 0.3], np.array([0.05, 0.19, 0.2, 0.65, 0.71, 0.99]))", "expect": "np.array([0, 0, 1, 1, 2, 2])"},
            {"call": "sample_categorical([0.0, 0.5, 0.0, 0.5], np.array([0.0, 0.3, 0.5, 0.9]))", "expect": "np.array([1, 1, 3, 3])"},
            {"call": "sample_categorical(np.full(10, 0.1), np.array([np.nextafter(1.0, 0.0)]))", "expect": "np.array([9])", "hidden": True},
            {"call": "sample_categorical(np.r_[np.full(10, 0.1), 0.0], np.array([np.nextafter(1.0, 0.0)]))", "expect": "np.array([9])", "hidden": True},
            {"call": "sample_categorical([0.1, 0.6, 0.3], np.random.rand(200000))",
             "check": "np.allclose(np.bincount(out, minlength=3) / 200000, [0.1, 0.6, 0.3], atol=0.01)", "hidden": True},
            {"call": "sample_categorical([0.5, 0.5], np.random.rand(5))", "check": "out.shape == (5,) and np.issubdtype(out.dtype, np.integer)", "hidden": True},
        ],
        "answer": r"""$P(c_{i-1} \le U < c_i) = c_i - c_{i-1} = p_i$ for $U \sim \mathrm{Unif}[0,1)$, so binary-searching the CDF (`searchsorted(..., side="right")`) is exact. Cost $O(K)$ setup plus $O(\log K)$ per sample. `side="right"` is what skips zero-probability bins (a zero-width interval $[c, c)$ is empty).

Pitfalls: round-off in `cumsum` (sum of ten 0.1's is $1 - 2^{-53}$) can push the index to $K$; clamp to the last positive-probability index. In float32 on large vocabularies the drift is much worse, so normalize the CDF by its last entry.

Alternatives: Walker/Vose alias method gives $O(1)$ per sample after $O(K)$ setup (good for many draws from a fixed distribution); Gumbel-max samples via $\arg\max(\text{logits} + g)$ with no normalization. In LLM decoding, top-$p$ is sort, cumsum, truncate, renormalize, then exactly this inversion.""",
    },
    {
        "id": "prob-reservoir-sampling",
        "type": "code",
        "track": "probability",
        "concept": "Sampling",
        "title": "Reservoir sampling (Algorithm R)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `reservoir_sample(stream, k, rand_int)`: a uniform random sample of `k` items from a stream of unknown length, in one pass with $O(k)$ memory.

- `stream`: any iterable (may be a generator; do not call `len`).
- `rand_int(hi)`: returns a uniform integer in $\{0, \dots, hi\}$ **inclusive**. Use it as your only randomness.
- Algorithm R, 0-based index `i`: the first `k` items fill the reservoir in order. For each later item `i >= k`, call `rand_int(i)` **exactly once** to get `j`; if `j < k`, replace slot `j` with the item.
- Return the reservoir as a list (fewer than `k` items if the stream is shorter).

**Example**
```
# draws returned by rand_int for i = 2, 3, 4, 5 are 0, 3, 1, 4
reservoir_sample(list("abcdef"), 2, rand_int)  ->  ['c', 'e']
```
(`scripted([...])` in the tests builds such a `rand_int` from a fixed list of draws.)""",
        "starter": "def reservoir_sample(stream, k, rand_int):\n    pass\n",
        "solution": r"""def reservoir_sample(stream, k, rand_int):
    res = []
    for i, x in enumerate(stream):
        if i < k:
            res.append(x)
        else:
            j = rand_int(i)
            if j < k:
                res[j] = x
    return res
""",
        "setup": r"""
def scripted(values):
    it = iter(values)
    def rand_int(hi):
        v = next(it)
        assert 0 <= v <= hi, "scripted draw %d is outside [0, %d]: pass the 0-based index i" % (v, hi)
        return v
    return rand_int

def res_freq(fn, n, k, trials=20000):
    r = random.Random(123)
    counts = np.zeros(n)
    for _ in range(trials):
        out = fn(iter(range(n)), k, lambda hi: r.randint(0, hi))
        counts[list(out)] += 1
    return counts / trials
""",
        "tests": [
            {"call": "reservoir_sample(list('abcdef'), 2, scripted([0, 3, 1, 4]))", "expect": "['c', 'e']"},
            {"call": "reservoir_sample([1, 2], 5, scripted([]))", "expect": "[1, 2]"},
            {"call": "reservoir_sample(iter(range(6)), 3, scripted([1, 4, 0]))", "expect": "[5, 3, 2]", "hidden": True},
            {"call": "reservoir_sample(iter(range(5)), 5, scripted([]))", "expect": "[0, 1, 2, 3, 4]", "hidden": True},
            {"call": "res_freq(reservoir_sample, 10, 3)", "check": "np.allclose(out, 0.3, atol=0.025)", "hidden": True},
        ],
        "answer": r"""Invariant: after $n \ge k$ items, each item is in the reservoir with probability $k/n$. Induction: item $n+1$ enters with probability $k/(n+1)$; an item already inside survives step $n+1$ unless the newcomer enters **and** picks its slot, probability $\frac{k}{n+1}\cdot\frac1k$, so it stays with $\frac{k}{n}\big(1 - \frac{1}{n+1}\big) = \frac{k}{n+1}$. (In fact every $k$-subset is equally likely.)

Cost: $O(n)$ time, $O(k)$ memory, one random draw per item. Algorithm L skips ahead with geometric jumps and needs only $O(k(1 + \log(n/k)))$ draws.

Variants: weighted sampling without replacement (Efraimidis-Spirakis: key $u^{1/w_i}$, keep the $k$ largest, which is a heap of size $k$); distributed streams: sample per shard and merge by keys. Classic off-by-one bug: drawing from $\{0..i-1\}$ instead of $\{0..i\}$, which lets late items in too often and breaks uniformity.""",
    },
    {
        "id": "prob-welford-online-variance",
        "type": "code",
        "track": "probability",
        "concept": "Estimation",
        "title": "Welford's online mean and variance",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `welford(xs)` returning `(mean, var)` in **one pass** with $O(1)$ memory, where `var` is the unbiased sample variance (divide by $n-1$).

- `xs`: any iterable of numbers (may be a generator).
- If there are fewer than 2 values, `var` is `0.0`; if empty, return `(0.0, 0.0)`.
- Must be accurate when values have a huge common offset: the naive $\frac{1}{n-1}\big(\sum x^2 - n\bar x^2\big)$ fails catastrophically on `1e9 + [4, 7, 13, 16]`.

Update per value: $\delta = x - \bar x$, $\bar x \mathrel{+}= \delta/n$, $M_2 \mathrel{+}= \delta\,(x - \bar x_{\text{new}})$.

**Example**
```
welford([2, 4, 4, 4, 5, 5, 7, 9])  ->  (5.0, 4.571428571428571)
```""",
        "starter": "def welford(xs):\n    pass\n",
        "solution": r"""def welford(xs):
    n, mean, m2 = 0, 0.0, 0.0
    for x in xs:
        n += 1
        d = x - mean
        mean += d / n
        m2 += d * (x - mean)
    var = m2 / (n - 1) if n > 1 else 0.0
    return float(mean), float(var)
""",
        "tests": [
            {"call": "welford([2, 4, 4, 4, 5, 5, 7, 9])", "expect": "(5.0, 32 / 7)"},
            {"call": "welford(iter([1e9 + 4, 1e9 + 7, 1e9 + 13, 1e9 + 16]))", "expect": "(1e9 + 10, 30.0)", "tol": 1e-9},
            {"call": "welford([3.5])", "expect": "(3.5, 0.0)", "hidden": True},
            {"call": "welford([])", "expect": "(0.0, 0.0)", "hidden": True},
            {"call": "(lambda x: (welford(v for v in x), x))(np.random.randn(10000) * 3 + 1e6)",
             "check": "abs(out[0][0] - out[1].mean()) < 1e-6 and abs(out[0][1] - out[1].var(ddof=1)) < 1e-6 * out[1].var(ddof=1)", "hidden": True},
        ],
        "answer": r"""Track $n$, the running mean and $M_2 = \sum(x_i - \bar x_n)^2$. Each update only involves deviations from the current mean, so there is no subtraction of two huge, nearly equal numbers. The textbook one-pass formula $\sum x^2 - n\bar x^2$ subtracts two numbers around $4\times10^{18}$ whose float64 spacing is 512, so the variance of $\{1e9+4, \dots\}$ (true value 30) comes out as garbage, possibly negative.

Note the update uses the *old* mean in $\delta$ and the *new* mean in $(x - \bar x_{\text{new}})$; that product is the exact increment of $M_2$.

$O(1)$ memory, one pass, works on streams. Used for running feature normalization, reward/advantage normalization in RL (observation and return running stats), BatchNorm-style running statistics, and logging metrics. For parallel or sharded data, combine partial $(n, \bar x, M_2)$ with Chan's merge formula.""",
    },
    {
        "id": "prob-chan-merge-stats",
        "type": "code",
        "track": "probability",
        "concept": "Estimation",
        "title": "Merging running statistics across shards",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `merge_stats(a, b)` that combines two partial summaries of disjoint data sets into the summary of their union (Chan et al.'s parallel update).

- A summary is a tuple `(n, mean, M2)` where $M_2 = \sum_i (x_i - \bar x)^2$ over that part. An empty part is `(0, 0.0, 0.0)`.
- Return the merged `(n, mean, M2)`. With $\delta = \bar x_b - \bar x_a$ and $n = n_a + n_b$:

$$\bar x = \bar x_a + \delta\frac{n_b}{n},\qquad M_2 = M_{2,a} + M_{2,b} + \delta^2\frac{n_an_b}{n}$$

**Example**
```
merge_stats((3, 2.0, 2.0), (2, 4.5, 0.5))  ->  (5, 3.0, 10.0)     # [1,2,3] and [4,5]
```""",
        "starter": "def merge_stats(a, b):\n    pass\n",
        "solution": r"""def merge_stats(a, b):
    na, ma, m2a = a
    nb, mb, m2b = b
    n = na + nb
    if n == 0:
        return (0, 0.0, 0.0)
    d = mb - ma
    mean = ma + d * nb / n
    m2 = m2a + m2b + d * d * na * nb / n
    return (n, float(mean), float(m2))
""",
        "setup": r"""
def stats(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return (0, 0.0, 0.0)
    return (x.size, float(x.mean()), float(((x - x.mean()) ** 2).sum()))
""",
        "tests": [
            {"call": "merge_stats((3, 2.0, 2.0), (2, 4.5, 0.5))", "expect": "(5, 3.0, 10.0)"},
            {"call": "merge_stats((0, 0.0, 0.0), (3, 2.0, 2.0))", "expect": "(3, 2.0, 2.0)"},
            {"call": "merge_stats((4, 1.5, 5.0), (0, 0.0, 0.0))", "expect": "(4, 1.5, 5.0)", "hidden": True},
            {"call": "(lambda x: (functools.reduce(merge_stats, [stats(c) for c in np.array_split(x, 10)]), stats(x)))(np.random.randn(1003) * 2 + 1e8)",
             "check": "out[0][0] == out[1][0] and abs(out[0][1] - out[1][1]) < 1e-6 and abs(out[0][2] - out[1][2]) < 1e-6 * out[1][2]", "hidden": True},
            {"call": "merge_stats(stats([1.0]), stats([3.0]))", "expect": "(2, 2.0, 2.0)", "hidden": True},
        ],
        "answer": r"""Decompose the union's sum of squares around the global mean: each part contributes its own $M_2$ plus a between-group term $n_a(\bar x_a - \bar x)^2 + n_b(\bar x_b - \bar x)^2 = \delta^2\frac{n_an_b}{n}$ (the law of total variance in sum-of-squares form). Welford's single-value update is the special case $n_b = 1$, $M_{2,b} = 0$.

The merge is associative and commutative, so it works as a tree reduction (all-reduce across GPUs or workers, map-reduce over shards) with the same numerical robustness as Welford. Combining the parts' $\sum x$ and $\sum x^2$ instead is cheaper to write but loses precision when the mean is large relative to the spread.

Numerical note: the $\delta$-form mean update is ideal when one part is small (e.g. $n_b = 1$), but when $n_a \approx n_b$ and both are large the rounding error in $\delta$ is not scaled down, and the weighted average $\bar x = (n_a\bar x_a + n_b\bar x_b)/n$ is the more accurate choice for the mean.""",
    },
    {
        "id": "prob-gaussian-mle",
        "type": "code",
        "track": "probability",
        "concept": "Gaussians",
        "title": "Multivariate Gaussian MLE and its log-likelihood",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `gaussian_mle(X)` returning `(mu, Sigma, avg_ll)` for data $X \in \mathbb R^{n\times d}$ (rows are iid samples, $n > d$, data not degenerate):

- `mu`: `(d,)` MLE mean.
- `Sigma`: `(d, d)` MLE covariance (divide by $n$, not $n-1$).
- `avg_ll`: the average log-likelihood $\frac1n\sum_i \log\mathcal N(x_i;\mu,\Sigma)$ at the MLE, as a float. Use `slogdet`, and simplify: at the MLE the Mahalanobis term has a closed form.

**Example**
```
gaussian_mle(np.array([[0.], [2.]]))  ->  (array([1.]), array([[1.]]), -1.4189385332046727)
```""",
        "starter": "def gaussian_mle(X):\n    import numpy as np\n    pass\n",
        "solution": r"""def gaussian_mle(X):
    import numpy as np
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    mu = X.mean(axis=0)
    Xc = X - mu
    S = Xc.T @ Xc / n
    _, logdet = np.linalg.slogdet(S)
    # (1/n) sum_i (x_i - mu)^T S^{-1} (x_i - mu) = tr(S^{-1} S) = d at the MLE
    avg_ll = -0.5 * (d * np.log(2 * np.pi) + logdet + d)
    return mu, S, float(avg_ll)
""",
        "setup": r"""
def direct_avg_ll(X, mu, S):
    X = np.asarray(X, dtype=float)
    d = X.shape[1]
    Si = np.linalg.inv(S)
    q = np.einsum('ni,ij,nj->n', X - mu, Si, X - mu)
    return float(np.mean(-0.5 * (d * np.log(2 * np.pi) + np.log(np.linalg.det(S)) + q)))
""",
        "tests": [
            {"call": "gaussian_mle(np.array([[0.], [2.]]))", "expect": "(np.array([1.]), np.array([[1.]]), -0.5 * (np.log(2 * np.pi) + 1))"},
            {"call": "gaussian_mle(np.array([[0., 0.], [2., 0.], [0., 2.], [2., 2.]]))", "expect": "(np.array([1., 1.]), np.eye(2), -(np.log(2 * np.pi) + 1))"},
            {"call": "(lambda X: (X, gaussian_mle(X)))(np.random.randn(500, 3) @ np.array([[2., 0., 0.], [0.5, 1., 0.], [0., -0.3, 0.7]]) + np.array([1., -2., 3.]))",
             "check": "np.allclose(out[1][0], out[0].mean(0)) and np.allclose(out[1][1], np.cov(out[0].T, bias=True)) and abs(out[1][2] - direct_avg_ll(out[0], out[1][0], out[1][1])) < 1e-9",
             "hidden": True},
            {"call": "gaussian_mle(np.array([[1., 2.], [3., 4.], [5., 0.]]))[1]", "expect": "np.cov(np.array([[1., 2.], [3., 4.], [5., 0.]]).T, bias=True)", "hidden": True},
        ],
        "answer": r"""Log-likelihood $\ell = -\frac n2\log\det(2\pi\Sigma) - \frac12\sum_i(x_i - \mu)^\top\Sigma^{-1}(x_i - \mu)$. Setting $\nabla_\mu = \Sigma^{-1}\sum_i(x_i - \mu) = 0$ gives $\hat\mu = \bar x$. With the identities $\partial\log\det\Sigma/\partial\Sigma = \Sigma^{-1}$ and $\partial\,\mathrm{tr}(\Sigma^{-1}S)/\partial\Sigma = -\Sigma^{-1}S\Sigma^{-1}$ (for symmetric $\Sigma$), $\nabla_\Sigma = 0$ gives $\hat\Sigma = S = \frac1n\sum_i(x_i - \bar x)(x_i - \bar x)^\top$.

At the MLE the average Mahalanobis term is $\mathrm{tr}(\hat\Sigma^{-1}S) = d$, so $\bar\ell = -\frac12\big(d\log 2\pi + \log\det\hat\Sigma + d\big)$: the fit quality is entirely in $\log\det\hat\Sigma$ (a smaller generalized variance means a higher likelihood).

Notes: $\hat\Sigma$ is biased by $(n-1)/n$; it is singular when $n \le d$ (likelihood unbounded), the regime where you shrink (Ledoit-Wolf, $\hat\Sigma + \lambda I$). Use `slogdet` and Cholesky solves, never `det` and `inv`, in high dimension.""",
    },
    {
        "id": "prob-beta-binomial-update",
        "type": "code",
        "track": "probability",
        "concept": "Bayesian inference",
        "title": "Beta-Binomial posterior and predictive",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `beta_update(a, b, data)` for a Beta$(a, b)$ prior on a coin's heads probability $\theta$ and observed flips `data` (a sequence of 0/1, possibly empty).

Return a tuple of floats `(a_post, b_post, post_mean, p_next_two)`:
- the posterior parameters,
- the posterior mean of $\theta$,
- the posterior predictive probability that the **next two** flips are both heads, $\mathbb E[\theta^2 \mid \text{data}]$.

**Example**
```
beta_update(1, 1, [1, 1, 0])  ->  (3.0, 2.0, 0.6, 0.4)
```""",
        "starter": "def beta_update(a, b, data):\n    import numpy as np\n    pass\n",
        "solution": r"""def beta_update(a, b, data):
    import numpy as np
    data = np.asarray(data, dtype=float).ravel()
    k = float(data.sum())
    n = data.size
    a2, b2 = a + k, b + n - k
    s = a2 + b2
    return float(a2), float(b2), float(a2 / s), float(a2 * (a2 + 1) / (s * (s + 1)))
""",
        "tests": [
            {"call": "beta_update(1, 1, [1, 1, 0])", "expect": "(3.0, 2.0, 0.6, 0.4)"},
            {"call": "beta_update(2, 5, [])", "expect": "(2.0, 5.0, 2 / 7, 2 * 3 / (7 * 8))"},
            {"call": "beta_update(0.5, 0.5, [1] * 10)", "expect": "(10.5, 0.5, 10.5 / 11, 10.5 * 11.5 / (11 * 12))", "hidden": True},
            {"call": "beta_update(2, 2, np.r_[np.ones(700), np.zeros(300)])", "expect": "(702.0, 302.0, 702 / 1004, 702 * 703 / (1004 * 1005))", "hidden": True},
        ],
        "answer": r"""Bernoulli likelihood $\theta^k(1-\theta)^{n-k}$ times prior $\theta^{a-1}(1-\theta)^{b-1}$ is $\propto \theta^{a+k-1}(1-\theta)^{b+n-k-1}$, so the posterior is Beta$(a + k,\ b + n - k)$: $a, b$ act as pseudo-counts.

Posterior mean $\frac{a + k}{a + b + n}$ is a convex combination of the prior mean $\frac{a}{a+b}$ and the MLE $\frac kn$, with weight $\frac{n}{a+b+n}$ on the data (shrinkage). $a = b = 1$ gives Laplace's rule of succession $\frac{k+1}{n+2}$.

Predictive for two more heads: $\mathbb E[\theta^2] = \frac{a'(a'+1)}{(a'+b')(a'+b'+1)}$, which is larger than $(\mathbb E\theta)^2$: the two future flips are positively correlated through the unknown $\theta$ (exchangeable, not independent). Plugging in the point estimate would understate it.

Uses: Thompson sampling for bandits (sample $\theta$ from each arm's Beta posterior, play the argmax), smoothing of click-through or pass@k rates with few trials, and Bayesian A/B tests.""",
    },
    {
        "id": "prob-entropy-ce-kl",
        "type": "code",
        "track": "probability",
        "concept": "Information theory",
        "title": "Entropy, cross-entropy and KL for discrete distributions",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `info_measures(p, q)` returning `(H, CE, KL)` in nats for discrete distributions on the same support:

$$H(p) = -\sum_i p_i\log p_i,\quad H(p, q) = -\sum_i p_i\log q_i,\quad \mathrm{KL}(p\|q) = \sum_i p_i\log\frac{p_i}{q_i}$$

- Convention $0\log 0 = 0$ (terms with $p_i = 0$ contribute nothing, whatever $q_i$ is).
- If some $p_i > 0$ has $q_i = 0$, `CE` and `KL` are `float('inf')`.
- Return plain floats.

**Example**
```
info_measures([0.5, 0.5, 0.0], [0.25, 0.25, 0.5])  ->  (0.6931..., 1.3862..., 0.6931...)
```""",
        "starter": "def info_measures(p, q):\n    import numpy as np\n    pass\n",
        "solution": r"""def info_measures(p, q):
    import numpy as np
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    m = p > 0
    H = float(-np.sum(p[m] * np.log(p[m])))
    if np.any(q[m] == 0):
        return H, float("inf"), float("inf")
    CE = float(-np.sum(p[m] * np.log(q[m])))
    KL = float(np.sum(p[m] * (np.log(p[m]) - np.log(q[m]))))
    return H, CE, KL
""",
        "tests": [
            {"call": "info_measures([0.25] * 4, [0.25] * 4)", "expect": "(np.log(4), np.log(4), 0.0)"},
            {"call": "info_measures([0.5, 0.5, 0.0], [0.25, 0.25, 0.5])", "expect": "(np.log(2), np.log(4), np.log(2))"},
            {"call": "info_measures([1.0, 0.0], [0.5, 0.5])", "expect": "(0.0, np.log(2), np.log(2))", "hidden": True},
            {"call": "info_measures([0.5, 0.5], [1.0, 0.0])", "expect": "(np.log(2), float('inf'), float('inf'))", "hidden": True},
            {"call": "info_measures(np.random.dirichlet(np.ones(6)), np.random.dirichlet(np.ones(6)))",
             "check": "out[2] > 0 and abs(out[1] - out[0] - out[2]) < 1e-12 and all(isinstance(v, float) for v in out)", "hidden": True},
        ],
        "answer": r"""Identity: $H(p, q) = H(p) + \mathrm{KL}(p\|q)$. Since $H(p)$ does not depend on the model $q$, minimizing cross-entropy (the LM training loss) is minimizing forward KL from the data distribution, i.e. maximum likelihood. Perplexity is $e^{H(p,q)}$ per token.

Edge cases are the content of the question: $0\log 0 = 0$ by continuity; $p_i > 0, q_i = 0$ makes KL infinite (forward KL forbids $q$ from missing support, hence label smoothing and probability floors); $p_i = 0, q_i > 0$ costs nothing in $\mathrm{KL}(p\|q)$. KL $\ge 0$ by Jensen, is asymmetric, and does not satisfy the triangle inequality.

Numerics: compute from logits with `log_softmax` (log-sum-exp) rather than taking `log` of probabilities that may underflow to 0. In bits divide by $\ln 2$.""",
    },
    {
        "id": "prob-bootstrap-ci",
        "type": "code",
        "track": "probability",
        "concept": "Estimation",
        "title": "Percentile bootstrap CI for a mean",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `bootstrap_ci(x, B=2000, alpha=0.05, seed=0)` returning the percentile bootstrap confidence interval `(lo, hi)` for the mean of `x`. Follow this exact procedure so results are reproducible:

1. `rng = np.random.default_rng(seed)`
2. `idx = rng.integers(0, n, size=(B, n))` (one row of resampled indices per replicate)
3. replicate means `m = x[idx].mean(axis=1)`
4. `lo, hi = np.quantile(m, [alpha / 2, 1 - alpha / 2])`, returned as floats.

**Example**
```
bootstrap_ci([2.1, 3.4, 1.9, 5.6, 4.4, 3.3, 2.8, 4.9, 3.7, 3.0])  ->  (2.83975, 4.25)
bootstrap_ci([5.0] * 7)                                         ->  (5.0, 5.0)
```""",
        "starter": "def bootstrap_ci(x, B=2000, alpha=0.05, seed=0):\n    import numpy as np\n    pass\n",
        "solution": r"""def bootstrap_ci(x, B=2000, alpha=0.05, seed=0):
    import numpy as np
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)
""",
        "tests": [
            {"call": "bootstrap_ci([2.1, 3.4, 1.9, 5.6, 4.4, 3.3, 2.8, 4.9, 3.7, 3.0])", "expect": "(2.83975, 4.25)", "tol": 1e-9},
            {"call": "bootstrap_ci([5.0] * 7)", "expect": "(5.0, 5.0)"},
            {"call": "(lambda x: (bootstrap_ci(x, seed=1), bootstrap_ci(x, seed=1), bootstrap_ci(x, seed=2)))(np.random.randn(30))",
             "check": "out[0] == out[1] and out[0] != out[2] and out[0][0] < out[0][1]", "hidden": True},
            {"call": "(lambda x: (x, bootstrap_ci(x)))(np.random.randn(400) * 2 + 7)",
             "check": "out[1][0] < out[0].mean() < out[1][1] and abs((out[1][1] - out[1][0]) / (2 * 1.96 * out[0].std(ddof=1) / 20) - 1) < 0.15", "hidden": True},
            {"call": "bootstrap_ci([1.0, 2.0, 3.0, 4.0], B=500, alpha=0.5, seed=3)", "check": "1.0 <= out[0] <= 2.5 <= out[1] <= 4.0", "hidden": True},
        ],
        "answer": r"""Resample $n$ points with replacement $B$ times, recompute the statistic, and take empirical quantiles: the bootstrap distribution of $\hat\theta^* - \hat\theta$ stands in for the sampling distribution of $\hat\theta - \theta$. For a mean the width matches the CLT interval $\pm 1.96\,s/\sqrt n$ (slightly narrower, since the bootstrap variance uses $1/n$).

Know the caveats: percentile intervals can under-cover for small $n$ or skewed statistics (BCa or the studentized bootstrap fix this); the bootstrap fails for extremes such as the max and for heavy-tailed data; resample at the level of independence (whole prompts or documents, a block bootstrap for time series), not correlated sub-items.

ML use: error bars on benchmark scores. For comparing two models on the same eval set, use a **paired** bootstrap (resample item indices once and apply them to both models), which is far tighter than two independent intervals. Vectorize the indices as `(B, n)`; $B \approx 1000\text{-}10000$.""",
    },
    {
        "id": "prob-mc-integration",
        "type": "code",
        "track": "probability",
        "concept": "Monte Carlo",
        "title": "Monte Carlo integration with a standard error",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `mc_integrate(f, a, b, n, seed=0)` returning `(estimate, stderr)` for $\int_a^b f(x)\,dx$.

- Draw `x = np.random.default_rng(seed).uniform(a, b, size=n)`. `f` is vectorized (array in, array out).
- Each sample's contribution is $v_i = (b - a)f(x_i)$; the estimate is the sample mean of the $v_i$, the standard error is `std(v, ddof=1) / sqrt(n)`.

**Example**
```
mc_integrate(lambda x: x**2, 0.0, 1.0, 100000)  ->  (0.333..., 0.000943...)   # true value 1/3
mc_integrate(lambda x: np.full_like(x, 2.0), 2.0, 5.0, 1000)  ->  (6.0, 0.0)
```""",
        "starter": "def mc_integrate(f, a, b, n, seed=0):\n    import numpy as np\n    pass\n",
        "solution": r"""def mc_integrate(f, a, b, n, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    x = rng.uniform(a, b, size=n)
    v = (b - a) * np.asarray(f(x), dtype=float)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(n))
""",
        "tests": [
            {"call": "mc_integrate(lambda x: x**2, 0.0, 1.0, 100000)",
             "check": "abs(out[0] - 1/3) < 4 * out[1] and abs(out[1] - math.sqrt(4/45) / math.sqrt(100000)) < 5e-5"},
            {"call": "mc_integrate(lambda x: np.full_like(x, 2.0), 2.0, 5.0, 1000)", "expect": "(6.0, 0.0)"},
            {"call": "mc_integrate(np.sin, 0.0, math.pi, 50000, seed=7)",
             "check": "abs(out[0] - 2) < 4 * out[1] and abs(out[1] - math.sqrt(math.pi**2 / 2 - 4) / math.sqrt(50000)) < 2e-4", "hidden": True},
            {"call": "(mc_integrate(np.exp, 0.0, 1.0, 10000, seed=1)[1], mc_integrate(np.exp, 0.0, 1.0, 40000, seed=1)[1])",
             "check": "abs(out[0] / out[1] - 2) < 0.1", "hidden": True},
            {"call": "(mc_integrate(np.cos, -1.0, 1.0, 5000, seed=3), mc_integrate(np.cos, -1.0, 1.0, 5000, seed=3))", "check": "out[0] == out[1]", "hidden": True},
        ],
        "answer": r"""$\int_a^b f = (b-a)\,\mathbb E_{U\sim\mathrm{Unif}(a,b)}[f(U)]$, so the sample mean of $v_i$ is unbiased with standard error $\sigma_v/\sqrt n$ regardless of dimension: the reason Monte Carlo beats grids in high dimension (a grid needs $O(\epsilon^{-d})$ points). Halving the error costs $4\times$ the samples.

For $f(x) = x^2$ on $[0,1]$, $\mathrm{Var}(U^2) = \frac15 - \frac19 = \frac4{45}$, so SE $\approx 0.298/\sqrt n$.

Variance reduction (the follow-up question): antithetic pairs $(U, 1 - U)$ for monotone $f$; control variates $f - c(g - \mathbb E g)$ with $c^* = \mathrm{Cov}(f,g)/\mathrm{Var}(g)$ (baselines in policy gradients are exactly this); stratification; importance sampling; quasi-Monte Carlo (Sobol) for smooth low-dimensional integrands, error close to $O(1/n)$.

Report the SE (or a CI) with every Monte Carlo number, including RL returns and sampled eval metrics.""",
    },
    {
        "id": "prob-importance-sampling",
        "type": "code",
        "track": "probability",
        "concept": "Monte Carlo",
        "title": "Importance sampling with effective sample size",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `importance_estimate(f, logp, logq, xs, self_normalized=False)` returning `(estimate, ess)` for $\mathbb E_p[f(X)]$ using samples `xs` drawn from a proposal $q$.

- `f`, `logp`, `logq`: vectorized callables. Log weights $\log w_i = \log p(x_i) - \log q(x_i)$.
- `self_normalized=False`: `logp`, `logq` are normalized densities; estimate $\frac1n\sum_i w_if(x_i)$.
- `self_normalized=True`: `logp` may be **unnormalized** (arbitrary additive constant, e.g. $-1000$); estimate $\sum_i w_if(x_i)/\sum_i w_i$. Must not produce `nan` from underflow: shift the log weights by their max before exponentiating.
- `ess` $= (\sum_i w_i)^2/\sum_i w_i^2$ (scale-invariant; compute it from shifted weights).

**Example**
```
importance_estimate(lambda x: x, lambda x: -x**2/2, lambda x: -x**2/2, np.array([1., 2., 3., 4.]))
->  (2.5, 4.0)          # p == q: all weights 1, ESS = n
```
A test estimates the tail probability $P(X > 4)$ for $X \sim \mathcal N(0, 1)$ (about $3.17\times10^{-5}$) from samples of $q = \mathcal N(4, 1)$.""",
        "starter": "def importance_estimate(f, logp, logq, xs, self_normalized=False):\n    import numpy as np\n    pass\n",
        "solution": r"""def importance_estimate(f, logp, logq, xs, self_normalized=False):
    import numpy as np
    xs = np.asarray(xs, dtype=float)
    logw = np.asarray(logp(xs), dtype=float) - np.asarray(logq(xs), dtype=float)
    fx = np.asarray(f(xs), dtype=float)
    w = np.exp(logw - logw.max())               # scaled weights, max = 1
    ess = float(w.sum() ** 2 / np.sum(w ** 2))
    if self_normalized:
        est = float(np.sum(w * fx) / np.sum(w))
    else:
        est = float(np.mean(np.exp(logw) * fx))
    return est, ess
""",
        "setup": r"""
LOG_SQRT_2PI = 0.5 * np.log(2 * np.pi)
TAIL4 = 0.5 * math.erfc(4 / math.sqrt(2))
""",
        "tests": [
            {"call": "importance_estimate(lambda x: x, lambda x: -x**2/2, lambda x: -x**2/2, np.array([1., 2., 3., 4.]))", "expect": "(2.5, 4.0)"},
            {"call": "importance_estimate(lambda x: (x > 4).astype(float), lambda x: -x**2/2 - LOG_SQRT_2PI, lambda x: -(x - 4)**2/2 - LOG_SQRT_2PI, np.random.default_rng(0).normal(4, 1, 100000))",
             "check": "abs(out[0] / TAIL4 - 1) < 0.05"},
            {"call": "importance_estimate(lambda x: x, lambda x: -(x - 1)**2/2 - 1000, lambda x: -(x / 2)**2/2, np.random.default_rng(1).normal(0, 2, 50000), self_normalized=True)",
             "check": "abs(out[0] - 1) < 0.05 and 0 < out[1] < 50000", "hidden": True},
            {"call": "importance_estimate(lambda x: x, lambda x: np.where(x == 0, 0.0, -50.0), lambda x: np.zeros_like(x), np.array([0., 1., 2.]), self_normalized=True)",
             "check": "abs(out[0]) < 1e-12 and abs(out[1] - 1) < 1e-12", "hidden": True},
            {"call": "importance_estimate(lambda x: x**2, lambda x: -x**2/2 - LOG_SQRT_2PI, lambda x: -(x/1.5)**2/2 - np.log(1.5) - LOG_SQRT_2PI, np.random.default_rng(2).normal(0, 1.5, 100000))",
             "check": "abs(out[0] - 1) < 0.05 and out[1] < 100000", "hidden": True},
        ],
        "answer": r"""$\mathbb E_p[f] = \mathbb E_q[w f]$ with $w = p/q$, valid when $q > 0$ wherever $pf \ne 0$. The plain estimator is unbiased but needs normalized densities. The self-normalized one works with unnormalized $p$ (posteriors, energy models, a new policy against an old one) at the cost of $O(1/n)$ bias; it is consistent.

Numerics: work in log space and subtract $\max_i\log w_i$ before `exp`; the shift cancels in the ratio and in the ESS. With logp offset by $-1000$, unshifted weights underflow to 0 and give $0/0$.

ESS $= (\sum w)^2/\sum w^2 \in [1, n]$ measures weight degeneracy: $n$ when all weights are equal, $\approx 1$ when one sample dominates. A low ESS means the estimate is driven by a few points and its apparent SE is unreliable.

Variance depends on the proposal's tails: $q$ must be heavier-tailed than $p$, or $\mathbb E_q[w^2]$ can be infinite (for $p = \mathcal N(0,1)$, $q = \mathcal N(0, s^2)$ this happens when $s^2 \le \tfrac12$). In RL, off-policy ratios $\pi/\mu$ are importance weights, which is why PPO clips them and V-trace/Retrace truncate them.""",
    },
    {
        "id": "prob-gumbel-max",
        "type": "code",
        "track": "probability",
        "concept": "Sampling",
        "title": "Gumbel-max sampling from logits",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `gumbel_max_sample(logits, u)`: sample from $\mathrm{softmax}(\text{logits})$ using the Gumbel-max trick with the supplied uniforms (deterministic given `u`).

- `logits`: `(K,)`, entries may be `-np.inf` (masked out; never sampled).
- `u`: `(N, K)` uniforms in $(0, 1)$. Gumbel noise $g = -\log(-\log u)$.
- Return integer `np.ndarray (N,)`: $\arg\max_k(\text{logits}_k + g_{nk})$ for each row.

**Example**
```
gumbel_max_sample(np.zeros(3), np.array([[0.1, 0.9, 0.5], [0.99, 0.2, 0.3]]))  ->  array([1, 0])
```""",
        "starter": "def gumbel_max_sample(logits, u):\n    import numpy as np\n    pass\n",
        "solution": r"""def gumbel_max_sample(logits, u):
    import numpy as np
    logits = np.asarray(logits, dtype=float)
    g = -np.log(-np.log(np.asarray(u, dtype=float)))
    return np.argmax(logits + g, axis=-1)
""",
        "tests": [
            {"call": "gumbel_max_sample(np.zeros(3), np.array([[0.1, 0.9, 0.5], [0.99, 0.2, 0.3]]))", "expect": "np.array([1, 0])"},
            {"call": "gumbel_max_sample(np.array([0., -np.inf, 0.]), np.array([[0.5, 0.999999, 0.4]]))", "expect": "np.array([0])"},
            {"call": "gumbel_max_sample(np.log([0.2, 0.5, 0.3]) + 7.0, np.random.rand(200000, 3))",
             "check": "np.allclose(np.bincount(out, minlength=3) / 200000, [0.2, 0.5, 0.3], atol=0.01)", "hidden": True},
            {"call": "gumbel_max_sample(np.array([1., 2.]), np.random.rand(4, 2))", "check": "out.shape == (4,) and np.issubdtype(out.dtype, np.integer)", "hidden": True},
            {"call": "gumbel_max_sample(np.array([-np.inf, 3., -np.inf]), np.random.rand(1000, 3))", "check": "bool(np.all(out == 1))", "hidden": True},
        ],
        "answer": r"""If $g_k$ are iid standard Gumbel, $P\big(\arg\max_k(\ell_k + g_k) = i\big) = \frac{e^{\ell_i}}{\sum_k e^{\ell_k}}$. Proof sketch: $\ell_k + g_k$ is Gumbel with location $\ell_k$, CDF $\exp(-e^{-(x - \ell_k)})$; integrating the density of the $i$-th term times the CDFs of the others gives the softmax. Corollaries: the max itself is Gumbel with location $\log\sum_k e^{\ell_k}$, and the method needs no normalization (shift-invariant, works directly on logits, masks via $-\infty$).

Extensions interviewers ask about:
- **Gumbel-top-$k$**: the $k$ largest perturbed logits are a sample of $k$ items **without replacement** (basis of stochastic beam search).
- **Gumbel-softmax / Concrete**: replace argmax by $\mathrm{softmax}((\ell + g)/\tau)$ for a differentiable relaxation; straight-through variants use the hard sample forward and the soft gradient backward. Biased, with variance growing as $\tau \to 0$.
- Temperature sampling is $\arg\max(\ell/T + g)$.""",
        "links": [{"label": "Gumbel-Softmax (Jang et al., 2016)", "url": "https://arxiv.org/abs/1611.01144"}],
    },
    {
        "id": "prob-alias-method",
        "type": "code",
        "track": "probability",
        "concept": "Sampling",
        "title": "Alias method: O(1) categorical sampling (Vose)",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Implement `alias_tables(probs)` (Vose's alias method) returning `(prob, alias)`: a float array and an int array, both of length $K$.

Sampling from the tables is then $O(1)$: draw a column $i$ uniformly from $\{0,\dots,K-1\}$ and $u \sim U(0,1)$; output $i$ if $u <$ `prob[i]`, else `alias[i]`.

- `probs`: length $K \ge 1$, nonnegative, sums to 1 up to round-off; may contain zeros.
- Every `prob[i]` must lie in $[0, 1]$ and every `alias[i]` must be a valid index (even where `prob[i] == 1` and the alias is never used).
- The tables must represent `probs` exactly: for every $k$,
$$\frac1K\Big(\texttt{prob}[k] + \sum_{i:\ \texttt{alias}[i] = k}(1 - \texttt{prob}[i])\Big) = \texttt{probs}[k].$$
  Any valid table passes; the tests check the distribution the tables imply.

Vose: scale $q = K\cdot$`probs`; put indices with $q < 1$ in `small`, the rest in `large`. While both are nonempty, pop $s$ from small and $l$ from large, set `prob[s]` $= q_s$, `alias[s]` $= l$, then $q_l \leftarrow (q_l + q_s) - 1$ and push $l$ onto small if $q_l < 1$, else onto large. Whatever is left in either list gets `prob` $= 1$.

**Example**
```
prob, alias = alias_tables([0.5, 0.3, 0.2])
# one valid answer: prob = [1. , 0.9, 0.6], alias = [0, 0, 0]
```""",
        "starter": "def alias_tables(probs):\n    import numpy as np\n    pass\n",
        "solution": r"""def alias_tables(probs):
    import numpy as np
    p = np.asarray(probs, dtype=float)
    K = p.size
    q = p * K
    prob = np.ones(K)
    alias = np.arange(K)
    small = [i for i in range(K) if q[i] < 1.0]
    large = [i for i in range(K) if q[i] >= 1.0]
    while small and large:
        s = small.pop()
        l = large.pop()
        prob[s] = q[s]
        alias[s] = l
        q[l] = (q[l] + q[s]) - 1.0
        (small if q[l] < 1.0 else large).append(l)
    for i in small + large:          # leftovers: exactly 1 up to round-off
        prob[i] = 1.0
    return prob, alias
""",
        "setup": r"""
def implied(prob, alias):
    prob = np.asarray(prob, dtype=float)
    alias = np.asarray(alias)
    out = prob.copy()
    np.add.at(out, alias, 1.0 - prob)
    return out / prob.size

def valid(prob, alias):
    prob = np.asarray(prob, dtype=float)
    alias = np.asarray(alias)
    return (prob.shape == alias.shape and np.issubdtype(alias.dtype, np.integer)
            and bool(np.all(prob >= -1e-12)) and bool(np.all(prob <= 1 + 1e-12))
            and bool(np.all((alias >= 0) & (alias < prob.size))))

def draw(prob, alias, n, seed=0):
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(prob), size=n)
    u = rng.random(n)
    return np.where(u < np.asarray(prob)[i], i, np.asarray(alias)[i])
""",
        "tests": [
            {"call": "(lambda t: (valid(*t), implied(*t)))(alias_tables([0.5, 0.3, 0.2]))",
             "check": "out[0] and np.allclose(out[1], [0.5, 0.3, 0.2], rtol=0, atol=1e-12)"},
            {"call": "(lambda t: (valid(*t), implied(*t), t[0]))(alias_tables([0.25] * 4))",
             "check": "out[0] and np.allclose(out[1], 0.25, rtol=0, atol=1e-12) and np.allclose(out[2], 1.0)"},
            {"call": "(lambda t: (valid(*t), implied(*t)))(alias_tables([0.0, 0.5, 0.0, 0.5]))",
             "check": "out[0] and np.allclose(out[1], [0.0, 0.5, 0.0, 0.5], rtol=0, atol=1e-12)", "hidden": True},
            {"call": "(lambda p: (lambda t: (valid(*t), implied(*t), p))(alias_tables(p)))(np.random.dirichlet(np.ones(1000) * 0.3))",
             "check": "out[0] and np.allclose(out[1], out[2], rtol=0, atol=1e-12)", "hidden": True},
            {"call": "(lambda t: (valid(*t), float(t[0][0]), int(t[1][0])))(alias_tables([1.0]))", "expect": "(True, 1.0, 0)", "hidden": True},
            {"call": "(lambda p: (np.bincount(draw(*alias_tables(p), 400000), minlength=5) / 400000, p))(np.array([0.05, 0.4, 0.15, 0.3, 0.1]))",
             "check": "np.allclose(out[0], out[1], atol=0.005)", "hidden": True},
            {"call": "(lambda p: (lambda t: (valid(*t), implied(*t), p))(alias_tables(p)))(np.r_[np.full(7, 0.1), 0.3, np.zeros(5)])",
             "check": "out[0] and np.allclose(out[1], out[2], rtol=0, atol=1e-12)", "hidden": True},
        ],
        "answer": r"""**Why it works.** After scaling, the average $q$ is exactly 1. Each column of the table holds mass $1/K$, split between at most two outcomes: its own index, with share `prob[i]`, and one donor, with the rest. Pairing a small $q_s$ with a large $q_l$ fills column $s$ and charges the deficit $1 - q_s$ to $l$. The invariant "the remaining $q$'s sum to the number of remaining columns" guarantees that whenever one list is nonempty, so is the other (up to round-off). That is why leftovers are set to exactly 1.

**Cost:** $O(K)$ setup and $O(1)$ per sample (one integer, one uniform), compared with $O(\log K)$ per sample for inverse-CDF binary search.

**Numerics:** update $q_l \leftarrow (q_l + q_s) - 1$ rather than $q_l - (1 - q_s)$ (Vose's stable form), and clamp leftovers to 1. Do not assume `small` empties first. Zero-probability outcomes stay at implied mass 0 because nothing ever aliases to them (they are never "large").

**When to use it:** many draws from a fixed distribution:
- negative sampling from a unigram$^{0.75}$ distribution (word2vec uses a giant lookup table instead, the memory-hungry alternative);
- node2vec / DeepWalk per-edge transition tables;
- LightLDA-style samplers.

If the distribution changes every step (LM decoding logits), rebuilding costs $O(K)$ each time, so use inverse-CDF or Gumbel-max instead.""",
        "links": [{"label": "Darts, Dice, and Coins (K. Schwarz)", "url": "https://www.keithschwarz.com/darts-dice-coins/"}],
        "source": "https://www.keithschwarz.com/darts-dice-coins/",
    },
    {
        "id": "prob-markov-hitting-times",
        "type": "code",
        "track": "probability",
        "concept": "Markov chains & martingales",
        "title": "Absorbing Markov chains: hitting times and absorption probabilities",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `hitting_times(P, targets)` returning `(h, B)` for a finite Markov chain.

- `P`: `(n, n)` row-stochastic matrix. `targets`: list of distinct state indices, the target set $T$ (their rows of `P` are ignored).
- `h`: float array `(n,)`, where `h[i]` is the expected number of steps to first reach $T$ from $i$ (0 for $i \in T$).
- `B`: float array `(n, len(targets))`, where `B[i, j]` is the probability that the first target state reached from $i$ is `targets[j]`. Row `targets[j]` is the one-hot $e_j$.
- Assume $T$ is reached with probability 1 from every state. Use a linear solve (first-step analysis), not simulation.

For $i \notin T$: $h_i = 1 + \sum_jP_{ij}h_j$ and $B_i = \sum_jP_{ij}B_j$.

**Example** (fair gambler's ruin on $0..10$)
```
h, B = hitting_times(P_ruin, [0, 10])
h[3], B[3]  ->  21.0, array([0.7, 0.3])
```""",
        "starter": "def hitting_times(P, targets):\n    import numpy as np\n    pass\n",
        "solution": r"""def hitting_times(P, targets):
    import numpy as np
    P = np.asarray(P, dtype=float)
    n = P.shape[0]
    T = list(targets)
    tset = set(T)
    S = [i for i in range(n) if i not in tset]
    h = np.zeros(n)
    B = np.zeros((n, len(T)))
    for j, t in enumerate(T):
        B[t, j] = 1.0
    if S:
        M = np.eye(len(S)) - P[np.ix_(S, S)]          # I - Q
        h[S] = np.linalg.solve(M, np.ones(len(S)))      # N 1
        B[S] = np.linalg.solve(M, P[np.ix_(S, T)])      # N R
    return h, B
""",
        "setup": r"""
def ruin_chain(N, p=0.5):
    P = np.zeros((N + 1, N + 1))
    for i in range(1, N):
        P[i, i + 1] = p
        P[i, i - 1] = 1 - p
    P[0, 0] = P[N, N] = 1.0
    return P

def hth_chain():
    # states: 0 = no progress, 1 = 'H', 2 = 'HT', 3 = 'HTH' seen
    P = np.zeros((4, 4))
    P[0, 0] = P[0, 1] = 0.5
    P[1, 1] = P[1, 2] = 0.5
    P[2, 0] = P[2, 3] = 0.5
    P[3, 3] = 1.0
    return P

def cube_chain():
    P = np.zeros((8, 8))
    for i in range(8):
        for b in range(3):
            P[i, i ^ (1 << b)] = 1 / 3
    return P

def knight_chain():
    mv = [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)]
    P = np.zeros((64, 64))
    for r in range(8):
        for c in range(8):
            nb = [(r + a) * 8 + c + b for a, b in mv if 0 <= r + a < 8 and 0 <= c + b < 8]
            P[r * 8 + c, nb] = 1 / len(nb)
    return P
""",
        "tests": [
            {"call": "(lambda hB: (hB[0][3], hB[1][3]))(hitting_times(ruin_chain(10), [0, 10]))", "expect": "(21.0, np.array([0.7, 0.3]))", "tol": 1e-9},
            {"call": "hitting_times(hth_chain(), [3])[0][0]", "expect": "10.0", "tol": 1e-9},
            {"call": "hitting_times(ruin_chain(10), [10, 0])",
             "check": "np.allclose(out[0], [i * (10 - i) for i in range(11)]) and np.allclose(out[1][:, 0], np.arange(11) / 10) and np.allclose(out[1][:, 1], 1 - np.arange(11) / 10)",
             "hidden": True},
            {"call": "hitting_times(cube_chain(), [7])[0][0]", "expect": "10.0", "tol": 1e-9, "hidden": True},
            {"call": "(lambda P: 1 + P[0] @ hitting_times(P, [0])[0])(knight_chain())", "expect": "168.0", "tol": 1e-6, "hidden": True},
            {"call": "(lambda hB: (hB[0][2], hB[1][2, 1]))(hitting_times(ruin_chain(5, 0.6), [0, 5]))",
             "expect": "(lambda r, PN: ((5 * PN - 2) / 0.2, PN))(0.4 / 0.6, (1 - (0.4 / 0.6) ** 2) / (1 - (0.4 / 0.6) ** 5))", "tol": 1e-9, "hidden": True},
            {"call": "hitting_times(hth_chain(), [3])[1]", "expect": "np.ones((4, 1))", "tol": 1e-9, "hidden": True},
        ],
        "answer": r"""**Structure.** Order the states as transient $S$ and targets $T$: $P = \begin{psmallmatrix}Q & R\\ \cdot & \cdot\end{psmallmatrix}$. First-step analysis gives $h_S = \mathbf 1 + Qh_S$ and $B_S = R + QB_S$, so
$$h_S = N\mathbf 1,\qquad B_S = NR,\qquad N = (I - Q)^{-1} = \sum_{t\ge0}Q^t.$$
$N_{ij}$ is the expected number of visits to $j$ starting from $i$ (the fundamental matrix). $I - Q$ is invertible iff $T$ is reached almost surely from every state of $S$.

**Cost:** one $|S|\times|S|$ factorization shared by both solves; sparse solvers for big chains.

**Return times:** $\mathbb E[\text{return to } i] = 1 + \sum_jP_{ij}h_j$ with $T = \{i\}$, which equals $1/\pi_i$ (Kac) for an irreducible chain. For a random walk on a graph $\pi_i = \deg(i)/2|E|$: a knight returns to its corner in $336/2 = 168$ moves on average.

**Pitfalls:**
- Reaching $T$ with probability 1 does not make the expected time finite. A symmetric walk from 0 hits $+N$ surely but takes infinite expected time, and so does waiting for "5 more heads than tails". Truncating such a chain to make the solve work silently changes the answer.
- Getting the transpose wrong: $h$ solves $(I - Q)h = \mathbf 1$, not $(I - Q)^\top h = \mathbf 1$.
- Target order must match the columns of `B`.

**Connections:**
- Every "expected flips until a pattern" puzzle is this solve, with states = longest matched prefix.
- In RL, $h$ is the value function of an episodic MDP with reward 1 per step and $\gamma = 1$: the policy-evaluation linear system $(I - \gamma P^\pi)V = r$.""",
        "links": [{"label": "Absorbing Markov chain", "url": "https://en.wikipedia.org/wiki/Absorbing_Markov_chain"}],
        "source": "https://www.techinterview.org/post/3233474561/random-walks-stopping-times-quant-interviews/",
    },
    # ------------------------------------------------------------------ recall / math
    {
        "id": "prob-mle-vs-map",
        "type": "recall",
        "track": "probability",
        "concept": "Estimation",
        "title": "MLE vs MAP vs posterior mean: losses, invariance, priors",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Contrast the MLE, the MAP estimate and the posterior mean. Under which loss is each of the posterior mean, median and mode (MAP) the Bayes-optimal point estimate? Which estimators are invariant under a reparameterization $\phi = g(\theta)$, and why? What do Gaussian and Laplace priors become as penalties, and when does the prior stop mattering?""",
        "answer": r"""MLE: $\arg\max_\theta\log p(D\mid\theta)$. MAP: $\arg\max_\theta\log p(D\mid\theta) + \log p(\theta)$, the posterior mode. Posterior mean: $\mathbb E[\theta\mid D]$.

**Bayes estimators** minimize posterior expected loss:
- squared loss $\to$ posterior mean;
- absolute loss $\to$ posterior median;
- 0-1 loss (the limit of a shrinking window, for continuous $\theta$) $\to$ posterior mode.

So MAP is optimal only for an all-or-nothing loss, and it ignores posterior spread.

**Invariance:**
- The MLE is functionally invariant: the MLE of $g(\theta)$ is $g(\hat\theta)$, because the likelihood is a function of $\theta$, not a density over it.
- MAP is not invariant, since the posterior density of $\phi$ picks up a Jacobian $|d\theta/d\phi|$ that moves the mode. Example: a Beta$(a,b)$ posterior on a coin's $p$ has mode $\frac{a-1}{a+b-2}$, but the same posterior written in $\mathrm{logit}(p)$ gains a factor $p(1-p)$, and its mode sits at $p = \frac{a}{a+b}$.
- The posterior median is invariant under monotone $g$ (quantiles map through).
- The posterior mean is not invariant unless $g$ is affine, since $\mathbb E[g(\theta)] \ne g(\mathbb E\theta)$ by Jensen.

**Priors as penalties:**
- A Gaussian prior $\mathcal N(0, \tau^2I)$ gives an L2 penalty. With Gaussian noise $\sigma^2$ this is ridge with $\lambda = \sigma^2/\tau^2$ (derived in the ML track), and it is the usual reading of weight decay. With adaptive optimizers, an L2 term is not the same as decoupled AdamW decay.
- A Laplace prior gives L1 (lasso). Its MAP is exactly sparse, but its posterior mean is never exactly sparse: sparsity belongs to the mode, not to the posterior.

**When the prior washes out:** in a fixed-dimension regular model the likelihood dominates as $n \to \infty$. By Bernstein-von Mises the posterior is approximately $\mathcal N(\hat\theta_{\text{MLE}}, I(\theta)^{-1}/n)$, so MLE, MAP and posterior mean agree up to $O(1/n)$. In high dimensions ($d \gtrsim n$, overparameterized nets) the prior or regularizer never stops mattering. There the mode is also atypical: most posterior mass lies in a shell away from it.""",
        "key_points": [
            "MLE maximizes log p(D|θ); MAP maximizes log p(D|θ) + log p(θ) (posterior mode); posterior mean is E[θ|D]",
            "squared loss → posterior mean, absolute loss → posterior median, 0-1 loss → posterior mode (MAP)",
            "MLE is invariant to reparameterization (g(θ̂)); MAP is not, because the Jacobian moves the density's mode",
            "posterior median is invariant under monotone maps; posterior mean is not unless g is affine",
            "Gaussian prior ↔ L2 / ridge (λ = σ²/τ²); Laplace prior ↔ L1 with sparse MAP but non-sparse posterior mean",
            "fixed dimension, n → ∞: posterior ≈ N(θ̂_MLE, I⁻¹/n) (Bernstein–von Mises) and the prior washes out; not in high dimensions",
        ],
    },
    {
        "id": "prob-variance-estimator-bias",
        "type": "math",
        "track": "probability",
        "concept": "Estimation",
        "title": "Why n-1? Bias and MSE of variance estimators",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""For iid $X_1,\dots,X_n$ with mean $\mu$ and variance $\sigma^2$, show $\mathbb E\big[\frac1n\sum_i(X_i - \bar X)^2\big] = \frac{n-1}{n}\sigma^2$. For Gaussian data, which divisor $c$ in $\frac1c\sum_i(X_i - \bar X)^2$ minimizes MSE? Is $s = \sqrt{s^2}$ (with $n-1$) unbiased for $\sigma$?""",
        "answer": r"""Decompose around the true mean: $\sum_i(X_i - \bar X)^2 = \sum_i(X_i - \mu)^2 - n(\bar X - \mu)^2$. Taking expectations, $n\sigma^2 - n\cdot\frac{\sigma^2}{n} = (n-1)\sigma^2$. So the $1/n$ (MLE) estimator has bias $-\sigma^2/n$; dividing by $n-1$ (Bessel's correction) is unbiased. Intuition: $\bar X$ is fitted to the same data, so residuals are systematically smaller than deviations from $\mu$; one degree of freedom is used up.

MSE for Gaussian data: $S = \sum(X_i - \bar X)^2 \sim \sigma^2\chi^2_{k}$ with $k = n-1$, mean $k$, variance $2k$. Then
$$\mathrm{MSE}(c) = \sigma^4\Big[\frac{2k + k^2}{c^2} - \frac{2k}{c} + 1\Big],$$
minimized at $c = k + 2 = n + 1$. So the unbiased estimator is not MSE-optimal; shrinking toward zero trades a little bias for less variance. Ranking: $n+1$ < $n$ < $n-1$ in MSE.

$s$ is biased low: $\sqrt{\cdot}$ is concave, so by Jensen $\mathbb E[s] \le \sqrt{\mathbb E[s^2]} = \sigma$ (strict unless degenerate).""",
        "key_points": [
            "Σ(X_i − X̄)² = Σ(X_i − μ)² − n(X̄ − μ)², whose expectation is nσ² − σ² = (n − 1)σ²",
            "dividing by n is biased by a factor (n−1)/n; dividing by n−1 (Bessel) is unbiased",
            "the bias comes from estimating the mean from the same data (one degree of freedom used)",
            "for Gaussian data the MSE-optimal divisor is n + 1, so unbiased is not MSE-optimal",
            "s = √s² is still biased low for σ by Jensen (square root is concave)",
        ],
    },
    {
        "id": "prob-clt-error-bars",
        "type": "recall",
        "track": "probability",
        "concept": "Limit theorems & moments",
        "title": "CLT: statement, rate, failure modes, eval error bars",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""State the central limit theorem precisely, including assumptions and the convergence rate. When does it fail? What does it imply for the error bar on a model's accuracy over an eval set of 500 questions at 80% accuracy, and what can make that error bar wrong?""",
        "answer": r"""**CLT:** $X_i$ iid with mean $\mu$ and finite variance $\sigma^2 > 0$. Then $\sqrt n(\bar X_n - \mu)/\sigma \xrightarrow{d} \mathcal N(0, 1)$. (Lindeberg-Feller relaxes identical distribution; mixing conditions relax independence.)

**Rate (Berry-Esseen):** $\sup_x|F_n(x) - \Phi(x)| \le C\frac{\mathbb E|X - \mu|^3}{\sigma^3\sqrt n}$: error $O(1/\sqrt n)$, worse for skewed variables.

**Failures:** infinite variance (Cauchy: the sample mean is Cauchy for every $n$; heavy tails with index $\alpha < 2$ give non-Gaussian $\alpha$-stable limits under $n^{1/\alpha}$ scaling); strong dependence (long-memory series; need the long-run variance); small $n$ with heavy skew or rare events.

**Eval error bar:** $\widehat{\mathrm{SE}} = \sqrt{\hat p(1 - \hat p)/n} = \sqrt{0.8\cdot0.2/500} \approx 0.018$, so the 95% CI is about $\pm 3.5$ points. Two models 2 points apart on this set are not distinguishable from this alone.

**What breaks it:** clustered items (several questions per passage or template) need clustered SEs, which are larger; comparing two models on the same items should use the paired difference (much smaller SE); sampling temperature adds within-item variance (average several samples per item); near 0% or 100%, or small $n$, use Wilson intervals.""",
        "key_points": [
            "iid with finite variance: √n(X̄ − μ)/σ converges in distribution to N(0,1)",
            "Berry–Esseen: CDF error is O(1/√n), with a constant growing with E|X−μ|³/σ³ (skewness)",
            "fails without finite variance (e.g. Cauchy mean stays Cauchy) or under strong dependence",
            "SE = √(p(1−p)/n); for n = 500, p = 0.8 that is ≈ 1.8 points, 95% CI ≈ ±3.5 points",
            "clustered items need clustered SEs, and model comparisons on shared items should use paired differences",
        ],
    },
    {
        "id": "prob-total-variance",
        "type": "math",
        "track": "probability",
        "concept": "Limit theorems & moments",
        "title": "Laws of total expectation and variance: random sums",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""State the laws of total expectation and total variance. Then compute $\mathbb E[S]$ and $\mathrm{Var}(S)$ for $S = \sum_{i=1}^N X_i$, where $N \sim \mathrm{Poisson}(\lambda)$ is independent of the iid $X_i$ with mean $m$ and variance $s^2$. Give one ML use of the variance decomposition.""",
        "answer": r"""Tower property: $\mathbb E[Y] = \mathbb E\big[\mathbb E[Y\mid Z]\big]$.
Total variance: $\mathrm{Var}(Y) = \mathbb E\big[\mathrm{Var}(Y\mid Z)\big] + \mathrm{Var}\big(\mathbb E[Y\mid Z]\big)$ (within-group plus between-group).

Random sum, condition on $N$: $\mathbb E[S\mid N] = Nm$, $\mathrm{Var}(S\mid N) = Ns^2$. Hence
$$\mathbb E[S] = \mathbb E[N]m = \lambda m,$$
$$\mathrm{Var}(S) = \mathbb E[N]s^2 + \mathrm{Var}(N)m^2 = \lambda s^2 + \lambda m^2 = \lambda\,\mathbb E[X^2].$$
(The general formula $\mathbb E[N]s^2 + \mathrm{Var}(N)m^2$ holds for any independent count $N$; the Poisson case uses $\mathrm{Var}(N) = \mathbb E[N] = \lambda$.)

ML uses:
- **Uncertainty decomposition** for ensembles / Bayesian NNs: predictive variance $= \mathbb E_\theta[\mathrm{Var}(y\mid x,\theta)]$ (aleatoric) $+ \mathrm{Var}_\theta(\mathbb E[y\mid x,\theta])$ (epistemic, disagreement between members).
- **Rao-Blackwellization:** replacing an estimator $Y$ with $\mathbb E[Y\mid Z]$ removes the first term, so it never increases variance (used in REINFORCE variants, expected SARSA, analytic marginalization of discrete variables).
- Gradient noise from minibatch sampling splits into between-example and within-example (e.g. dropout) parts.""",
        "key_points": [
            "E[Y] = E[E[Y|Z]] (tower property)",
            "Var(Y) = E[Var(Y|Z)] + Var(E[Y|Z])",
            "E[S] = E[N]·m = λm",
            "Var(S) = E[N]s² + Var(N)m² = λ(s² + m²)",
            "the same split gives aleatoric (E[Var]) vs epistemic (Var[E]) uncertainty, and justifies Rao–Blackwellization",
        ],
    },
    {
        "id": "prob-forward-vs-reverse-kl",
        "type": "recall",
        "track": "probability",
        "concept": "Information theory",
        "title": "Forward vs reverse KL",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""You fit a single Gaussian $q$ to a bimodal $p$ by minimizing either $\mathrm{KL}(p\|q)$ or $\mathrm{KL}(q\|p)$. What does each produce and why? Which KL does maximum-likelihood training minimize, which does variational inference minimize, and which is the KL penalty in RLHF?""",
        "answer": r"""**Forward** $\mathrm{KL}(p\|q) = \mathbb E_p[\log p - \log q]$: the expectation is under $p$, and the cost explodes where $p > 0$ but $q \approx 0$. So $q$ must cover all of $p$'s mass: **mode-covering / mean-seeking**. For a Gaussian $q$ the optimum is moment matching (match $p$'s mean and covariance), which puts a broad Gaussian over both modes, with much of its mass in the low-density gap.

**Reverse** $\mathrm{KL}(q\|p) = \mathbb E_q[\log q - \log p]$: the expectation is under $q$, so $q$ is punished for putting mass where $p \approx 0$ and not punished for ignoring parts of $p$. It is **mode-seeking / zero-forcing**: $q$ locks onto one mode and underestimates the variance.

Where they appear:
- **MLE / cross-entropy** training minimizes forward $\mathrm{KL}(p_{\text{data}}\|p_\theta)$ (only needs samples from $p_{\text{data}}$). Hence models spread mass broadly, including over implausible outputs.
- **Variational inference** maximizes the ELBO, i.e. minimizes reverse $\mathrm{KL}(q\|p(z\mid x))$ (only needs the unnormalized posterior), hence overconfident posteriors.
- **RLHF**: maximize $\mathbb E_\pi[r] - \beta\,\mathrm{KL}(\pi\|\pi_{\text{ref}})$, a reverse KL; the optimum is $\pi^* \propto \pi_{\text{ref}}\exp(r/\beta)$. Mode-seeking pressure is one reason RL-tuned models lose diversity.
Symmetric alternatives: Jensen-Shannon (original GAN objective).""",
        "key_points": [
            "forward KL(p‖q) heavily penalizes q ≈ 0 where p > 0, so q covers all modes (mode-covering / mean-seeking)",
            "for a Gaussian q, minimizing forward KL matches p's mean and covariance (moment matching)",
            "reverse KL(q‖p) penalizes q placing mass where p ≈ 0, so q locks onto one mode and underestimates variance (mode-seeking)",
            "MLE / cross-entropy training minimizes forward KL(p_data‖p_model)",
            "variational inference minimizes reverse KL(q‖p(z|x)) via the ELBO",
            "the RLHF penalty β·KL(π‖π_ref) is a reverse KL, with optimum π ∝ π_ref·exp(r/β)",
        ],
    },
    {
        "id": "prob-bayes-base-rate",
        "type": "math",
        "track": "probability",
        "concept": "Bayesian inference",
        "title": "Base rates: a jailbreak detector's precision",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""A jailbreak detector flags 99% of true jailbreaks and wrongly flags 5% of benign prompts. 1% of traffic is jailbreaks. Given a flag, what is the probability the prompt is a jailbreak? Which single improvement would raise it most, and what happens if you require two independent detectors of this quality to both fire?""",
        "answer": r"""Bayes:
$$P(J\mid F) = \frac{0.99\cdot0.01}{0.99\cdot0.01 + 0.05\cdot0.99} = \frac{0.0099}{0.0594} = \frac16 \approx 0.167.$$
Odds form: prior odds $1:99$, likelihood ratio $0.99/0.05 = 19.8$, posterior odds $19.8/99 = 0.2$, so $P = 0.2/1.2 = 1/6$.

At 1% prevalence the 5% false-positive rate applied to 99% of traffic swamps the true positives: five of every six flags are false alarms.

What helps: the false-positive rate dominates. Cutting it to 0.5% gives $0.0099/(0.0099 + 0.00495) = 2/3$. Raising sensitivity from 99% to 100% barely changes anything. Raising the prior (pre-filtering to a riskier sub-population) also helps.

Two independent detectors that both fire multiply the odds by 19.8 again: $0.2\times19.8 = 3.96$, so $P \approx 3.96/4.96 \approx 0.80$ (independence of errors is the strong assumption).

Lesson for evaluation: at low prevalence, report precision / PR curves, not just ROC-AUC or accuracy.""",
        "key_points": [
            "Bayes: P(J|F) = P(F|J)P(J) / [P(F|J)P(J) + P(F|¬J)P(¬J)]",
            "numbers: 0.0099 / (0.0099 + 0.0495) = 1/6 ≈ 0.167",
            "odds form: prior odds 1:99 times likelihood ratio 19.8 gives posterior odds 0.2",
            "false positives dominate at low prevalence; lowering FPR (e.g. to 0.5% gives ≈ 0.67) helps far more than raising sensitivity",
            "a second independent detector multiplies the odds again, giving ≈ 0.80",
        ],
    },
    {
        "id": "prob-conjugate-priors",
        "type": "recall",
        "track": "probability",
        "concept": "Bayesian inference",
        "title": "Conjugate priors and why they exist",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""What is a conjugate prior? Give the posterior updates for Beta-Bernoulli, Dirichlet-Categorical, Gamma-Poisson and Normal-Normal (known variance), and explain why exponential families always have conjugate priors.""",
        "answer": r"""A prior family is **conjugate** to a likelihood if the posterior stays in the same family; the update is then just a change of hyperparameters.

- **Beta-Bernoulli:** Beta$(a, b)$ + $k$ successes in $n$ trials gives Beta$(a + k,\ b + n - k)$.
- **Dirichlet-Categorical:** Dir$(\alpha)$ + counts $c$ gives Dir$(\alpha + c)$. The posterior mean with $\alpha = \mathbf 1$ is add-one (Laplace) smoothing.
- **Gamma-Poisson:** Gamma$(\alpha, \beta)$ (rate $\beta$) + counts $x_1..x_n$ gives Gamma$(\alpha + \sum x_i,\ \beta + n)$.
- **Normal-Normal**, known $\sigma^2$: prior $\mu \sim \mathcal N(\mu_0, \tau_0^2)$, data $x_i \sim \mathcal N(\mu, \sigma^2)$. Precisions add, $\frac1{\tau_n^2} = \frac1{\tau_0^2} + \frac n{\sigma^2}$, and the mean is the precision-weighted average $\tau_n^2\big(\frac{\mu_0}{\tau_0^2} + \frac{\sum x_i}{\sigma^2}\big)$.

**Why:** an exponential family $p(x\mid\theta) = h(x)\exp(\eta(\theta)^\top T(x) - A(\theta))$ has likelihood $\exp(\eta^\top\sum_i T(x_i) - nA(\theta))$. A prior of the same shape, $p(\theta) \propto \exp(\eta(\theta)^\top\chi - \nu A(\theta))$, is conjugate: the update is $\chi \leftarrow \chi + \sum_i T(x_i)$, $\nu \leftarrow \nu + n$. Hyperparameters are pseudo-observations of the sufficient statistics.

Payoffs: closed-form posteriors and marginal likelihoods, cheap online updates (Thompson sampling, smoothing of rates), and the building blocks of variational / Gibbs updates in conjugate-exponential models.""",
        "key_points": [
            "conjugate prior: the posterior is in the same family as the prior",
            "Beta(a,b) with k successes in n → Beta(a+k, b+n−k); Dirichlet(α) with counts c → Dirichlet(α+c)",
            "Gamma(α, β) with Poisson data → Gamma(α + Σx_i, β + n)",
            "Normal–Normal with known σ²: precisions add (1/τ_n² = 1/τ_0² + n/σ²) and the mean is precision-weighted",
            "exponential families have conjugate priors whose hyperparameters add the sufficient statistics and the count n",
            "hyperparameters act as pseudo-counts (e.g. add-one / Laplace smoothing)",
        ],
    },
    {
        "id": "prob-is-variance-blowup",
        "type": "math",
        "track": "probability",
        "concept": "Monte Carlo",
        "title": "Importance sampling variance and light-tailed proposals",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Importance sampling estimates $I = \mathbb E_p[f]$ by $\hat I = \frac1n\sum_i w(x_i)f(x_i)$, $x_i \sim q$, $w = p/q$. Derive $\mathrm{Var}(\hat I)$ and the variance-minimizing proposal. For $p = \mathcal N(0, 1)$ and $q = \mathcal N(0, s^2)$, compute $\mathbb E_q[w^2]$ and find for which $s$ it is infinite. What happens in $d$ dimensions?""",
        "answer": r"""Unbiased: $\mathbb E_q[wf] = \int pf = I$. Variance:
$$\mathrm{Var}(\hat I) = \frac1n\Big(\mathbb E_q[w^2f^2] - I^2\Big) = \frac1n\Big(\int\frac{p^2f^2}{q} - I^2\Big).$$
By Cauchy-Schwarz the minimizer is $q^* \propto |f|\,p$; for $f \ge 0$, $q^* = fp/I$ gives zero variance, but it requires knowing $I$. Practical lesson: put proposal mass where $|f|p$ is large.

Gaussian case: $\frac{p^2}{q} = \frac{s}{\sqrt{2\pi}}\exp\big(-x^2(1 - \tfrac{1}{2s^2})\big)$. This is integrable iff $1 - \frac1{2s^2} > 0$, i.e. $s^2 > \tfrac12$, giving
$$\mathbb E_q[w^2] = \frac{s^2}{\sqrt{2s^2 - 1}}\quad(= 1 \text{ at } s = 1,\ \to\infty \text{ as } s^2 \downarrow \tfrac12).$$
A proposal with lighter tails than $p$ yields heavy-tailed weights: rare samples in $p$'s tails get enormous weights, and the empirical variance looks fine until one appears.

In $d$ dimensions with product distributions, $\mathbb E_q[w^2] = \big(s^2/\sqrt{2s^2 - 1}\big)^d$, exponential in $d$ even for mild mismatch (weight degeneracy; ESS collapses).

Diagnostics: ESS $= (\sum w)^2/\sum w^2$; Pareto $\hat k$ of the weight tail (PSIS). Fixes: heavier-tailed or mixture proposals, defensive mixtures with $p$, truncation or clipping (biased but bounded variance: PPO's ratio clipping, V-trace).""",
        "key_points": [
            "Î is unbiased with Var = (1/n)(E_q[w²f²] − I²) = (1/n)(∫p²f²/q − I²)",
            "variance-minimizing proposal q* ∝ |f|·p (zero variance for f ≥ 0, but it needs the unknown I)",
            "for p = N(0,1), q = N(0,s²): E_q[w²] = s²/√(2s² − 1), finite only when s² > 1/2",
            "lighter-tailed proposals than p give heavy-tailed or infinite-variance weights; in d dims the factor is raised to the power d",
            "diagnose with effective sample size (Σw)²/Σw² or Pareto-k̂; clipping/truncation (PPO, V-trace) trades bias for bounded variance",
        ],
    },
    {
        "id": "prob-gaussian-kl",
        "type": "math",
        "track": "probability",
        "concept": "Information theory",
        "title": "KL between Gaussians and the VAE KL term",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Derive $\mathrm{KL}\big(\mathcal N(\mu_1, \sigma_1^2)\,\|\,\mathcal N(\mu_2, \sigma_2^2)\big)$. Specialize it to the VAE term $\mathrm{KL}\big(\mathcal N(\mu, \mathrm{diag}\,\sigma^2)\,\|\,\mathcal N(0, I)\big)$ and state the multivariate formula.""",
        "answer": r"""With $p = \mathcal N(\mu_1, \sigma_1^2)$, $q = \mathcal N(\mu_2, \sigma_2^2)$:
$$\mathrm{KL} = \mathbb E_p\Big[\log\frac{\sigma_2}{\sigma_1} - \frac{(x - \mu_1)^2}{2\sigma_1^2} + \frac{(x - \mu_2)^2}{2\sigma_2^2}\Big].$$
Use $\mathbb E_p[(x - \mu_1)^2] = \sigma_1^2$ and $\mathbb E_p[(x - \mu_2)^2] = \sigma_1^2 + (\mu_1 - \mu_2)^2$:
$$\mathrm{KL} = \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac12.$$
VAE ($\mu_2 = 0$, $\sigma_2 = 1$), summed over latent dimensions $j$:
$$\tfrac12\sum_j\big(\mu_j^2 + \sigma_j^2 - 1 - \log\sigma_j^2\big),$$
which is why encoders output $\log\sigma^2$ (unconstrained and stable).

Multivariate, dimension $k$:
$$\mathrm{KL} = \tfrac12\Big[\mathrm{tr}(\Sigma_2^{-1}\Sigma_1) + (\mu_2 - \mu_1)^\top\Sigma_2^{-1}(\mu_2 - \mu_1) - k + \log\frac{\det\Sigma_2}{\det\Sigma_1}\Big].$$
Checks: zero iff the Gaussians are equal; asymmetric (swap the roles and the variance terms change); the mean term is a Mahalanobis distance under the second distribution's covariance.""",
        "key_points": [
            "KL = log(σ₂/σ₁) + (σ₁² + (μ₁ − μ₂)²)/(2σ₂²) − 1/2",
            "uses E_p[(x − μ₂)²] = σ₁² + (μ₁ − μ₂)²",
            "VAE term per latent dim: ½(μ² + σ² − 1 − log σ²), summed over dims",
            "multivariate: ½[tr(Σ₂⁻¹Σ₁) + (μ₂−μ₁)ᵀΣ₂⁻¹(μ₂−μ₁) − k + log det Σ₂ − log det Σ₁]",
            "KL is asymmetric and zero only when the two Gaussians are identical",
        ],
    },
    {
        "id": "prob-conditional-gaussian",
        "type": "math",
        "track": "probability",
        "concept": "Gaussians",
        "title": "Conditioning a bivariate Gaussian",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""$(X, Y)$ is jointly Gaussian with means $\mu_x, \mu_y$, standard deviations $\sigma_x, \sigma_y$ and correlation $\rho$. Derive $\mathbb E[Y\mid X = x]$ and $\mathrm{Var}(Y\mid X = x)$. State the multivariate version and one place it is used in ML.""",
        "answer": r"""Write $Y = \mu_y + \beta(X - \mu_x) + \varepsilon$ with $\beta = \frac{\mathrm{Cov}(X, Y)}{\mathrm{Var}(X)} = \rho\frac{\sigma_y}{\sigma_x}$. By construction $\mathrm{Cov}(X, \varepsilon) = 0$, and since $(X, \varepsilon)$ is jointly Gaussian, uncorrelated implies independent. Therefore
$$\mathbb E[Y\mid X = x] = \mu_y + \rho\frac{\sigma_y}{\sigma_x}(x - \mu_x),\qquad \mathrm{Var}(Y\mid X = x) = \mathrm{Var}(\varepsilon) = \sigma_y^2(1 - \rho^2).$$
The conditional mean is linear in $x$ (regression toward the mean when $|\rho| < 1$); the conditional variance does not depend on $x$.

Multivariate, partitioning $(a, b)$:
$$\mu_{a\mid b} = \mu_a + \Sigma_{ab}\Sigma_{bb}^{-1}(x_b - \mu_b),\qquad \Sigma_{a\mid b} = \Sigma_{aa} - \Sigma_{ab}\Sigma_{bb}^{-1}\Sigma_{ba}$$
(the Schur complement). In precision form, the conditional precision is just the $\Lambda_{aa}$ block.

Uses: **Gaussian-process regression** (posterior mean $k_*^\top(K + \sigma^2I)^{-1}y$, variance $k_{**} - k_*^\top(K + \sigma^2I)^{-1}k_*$); the Kalman filter update; Gaussian imputation of missing features; it also says the Bayes-optimal regressor under joint Gaussianity is linear.""",
        "key_points": [
            "decompose Y = μ_y + β(X − μ_x) + ε with β = ρσ_y/σ_x and ε independent of X (uncorrelated + jointly Gaussian)",
            "E[Y|X=x] = μ_y + ρ(σ_y/σ_x)(x − μ_x)",
            "Var(Y|X=x) = σ_y²(1 − ρ²), independent of x",
            "multivariate: μ_a + Σ_abΣ_bb⁻¹(x_b − μ_b), covariance Σ_aa − Σ_abΣ_bb⁻¹Σ_ba (Schur complement)",
            "used for the GP regression posterior and the Kalman filter update",
        ],
    },
    {
        "id": "prob-concentration-sample-size",
        "type": "math",
        "track": "probability",
        "concept": "Limit theorems & moments",
        "title": "Markov, Chebyshev, Hoeffding: how many eval questions?",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""State Markov's, Chebyshev's and Hoeffding's inequalities and show how each follows from the one before. You want a model's accuracy $p$ from $n$ iid test questions with $P(|\hat p - p| \ge 0.01) \le 0.05$. How large must $n$ be according to Chebyshev, to Hoeffding, and to the CLT approximation (worst case $p = 1/2$)? When is each the right tool?""",
        "answer": r"""**Markov:** for $X \ge 0$, $P(X \ge a) \le \mathbb E[X]/a$. Proof: $\mathbb 1\{X \ge a\} \le X/a$; take expectations.

**Chebyshev:** apply Markov to $(X - \mu)^2$: $P(|X - \mu| \ge t) \le \sigma^2/t^2$.

**Chernoff / Hoeffding:** apply Markov to $e^{\lambda(X - \mu)}$ and optimize over $\lambda$. Hoeffding's lemma bounds the MGF of a variable in $[a,b]$ by $e^{\lambda^2(b-a)^2/8}$. For the mean of $n$ iid variables in $[0,1]$ this gives
$$P(|\bar X - \mu| \ge t) \le 2e^{-2nt^2}.$$

**Numbers** ($\epsilon = 0.01$, $\delta = 0.05$):
- Chebyshev, with $\mathrm{Var}(\hat p) = p(1-p)/n \le 1/(4n)$: need $\frac{1}{4n\epsilon^2} \le \delta$, so $n \ge \frac{1}{4\cdot10^{-4}\cdot0.05} = 50{,}000$.
- Hoeffding: need $2e^{-2n\epsilon^2} \le \delta$, so $n \ge \frac{\ln(2/\delta)}{2\epsilon^2} = \frac{\ln 40}{2\times10^{-4}} \approx 18{,}445$.
- CLT: $n \approx z_{0.975}^2\,p(1-p)/\epsilon^2 = 1.96^2\cdot0.25/10^{-4} \approx 9{,}604$.

**Which to use:**
- Chebyshev pays $1/\delta$, Hoeffding only $\log(1/\delta)$. That matters under a union bound: checking $k$ models or prompts at once costs a factor $\log k$ in $n$. This is exactly the finite-class PAC bound (theory track).
- The CLT figure is an approximation, not a guarantee. It is fine for large $n$ and $p$ away from 0 and 1.
- Hoeffding ignores the variance. When $p$ is near 0 or 1, use Bernstein, relative Chernoff bounds or Wilson intervals, which are much tighter.
- For heavy tails with only finite variance, median-of-means recovers the $\log(1/\delta)$ dependence.
- Markov is the tool for nonnegative quantities with a known mean, such as the probability that a hash bucket or a queue exceeds $k$ times its average.""",
        "key_points": [
            "Markov: P(X ≥ a) ≤ E[X]/a for X ≥ 0 (indicator ≤ X/a)",
            "Chebyshev: Markov applied to (X − μ)² gives P(|X − μ| ≥ t) ≤ σ²/t²",
            "Hoeffding: Markov on e^{λ(X−μ)} plus Hoeffding's lemma gives P(|X̄ − μ| ≥ t) ≤ 2exp(−2nt²) for [0,1] variables",
            "for ±0.01 at 95%: Chebyshev n = 50,000; Hoeffding n ≈ 18,445; CLT n ≈ 9,604",
            "Chebyshev scales as 1/δ, Hoeffding as log(1/δ), which is what makes union bounds over many hypotheses cheap",
            "CLT is an approximation, not a bound; with p near 0 or 1 use variance-aware bounds (Bernstein) or Wilson intervals",
        ],
        "links": [{"label": "Hoeffding's inequality", "url": "https://en.wikipedia.org/wiki/Hoeffding%27s_inequality"}],
        "source": "https://web.stanford.edu/class/archive/cs/cs109/cs109.1212/lectureNotes/LN28_bounds.pdf",
    },
    {
        "id": "prob-fisher-cramer-rao",
        "type": "math",
        "track": "probability",
        "concept": "Estimation",
        "title": "Fisher information, Cramér-Rao, and an MLE that beats 1/√n",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Define the score and the Fisher information, and show that $I(\theta) = \mathrm{Var}[\partial_\theta\log p(X;\theta)] = -\mathbb E[\partial_\theta^2\log p(X;\theta)]$. Compute $I(p)$ for one Bernoulli($p$) observation, state the Cramér-Rao bound, and check whether $\hat p = \bar X$ attains it. What is the MLE's asymptotic distribution? Finally, for $X_i \sim \mathrm{Uniform}(0, \theta)$: what is the MLE, how fast does it converge, and why does the Cramér-Rao bound not apply?""",
        "answer": r"""**Score:** $s(\theta) = \partial_\theta\log p(X;\theta)$. Its mean is zero: $\mathbb E[s] = \int\partial_\theta p = \partial_\theta\int p = 0$. That step needs differentiation under the integral, so the support must not depend on $\theta$.

**Fisher information:** $I(\theta) = \mathbb E[s^2] = \mathrm{Var}(s)$. Differentiating $\int s\,p = 0$ once more gives $\mathbb E[\partial^2\log p] + \mathbb E[s^2] = 0$, so $I = -\mathbb E[\partial^2\log p]$, the expected curvature of the log-likelihood. For $n$ iid observations it is $nI$.

**Bernoulli:** $\log p = x\log p + (1-x)\log(1-p)$, so $-\partial^2 = \frac{x}{p^2} + \frac{1-x}{(1-p)^2}$, with expectation
$$I(p) = \frac1p + \frac1{1-p} = \frac{1}{p(1-p)}.$$

**Cramér-Rao bound:** any unbiased $T$ has $\mathrm{Var}(T) \ge 1/(nI(\theta))$. Proof: unbiasedness gives $\mathrm{Cov}(T, s) = 1$, then apply Cauchy-Schwarz. Here $\mathrm{Var}(\bar X) = p(1-p)/n = 1/(nI)$, so the sample mean is efficient (an exponential family with sufficient statistic $T$).

**MLE asymptotics** (regular models): $\sqrt n(\hat\theta - \theta) \to \mathcal N(0, I(\theta)^{-1})$. The MLE is consistent and asymptotically efficient, and the observed information (the Hessian of the NLL) gives Wald intervals and the Laplace approximation's precision.

**Uniform$(0,\theta)$:** the MLE is $\max_iX_i$. The support depends on $\theta$, and the score is $-1/\theta$ on the support, so $\mathbb E[s] \ne 0$ and the regularity conditions fail. The error is $O_p(1/n)$, not $1/\sqrt n$: $\mathrm{MSE} = \frac{2\theta^2}{(n+1)(n+2)}$, and the unbiased $\frac{n+1}{n}\max$ has variance $\frac{\theta^2}{n(n+2)}$. Non-regular models like this one, where the support moves with $\theta$, can converge faster than $1/\sqrt n$.

**ML links:**
- $F = \mathbb E[ss^\top]$ is the metric of the natural gradient, and K-FAC approximates it.
- EWC weights its anchor by the diagonal Fisher.
- The "empirical Fisher", which uses observed labels instead of model samples, is not the Fisher.
- Coarsening data (thresholding or censoring) can only lower Fisher information.""",
        "key_points": [
            "score s = ∂_θ log p has mean 0 (requires support independent of θ); I(θ) = E[s²] = −E[∂² log p]",
            "Bernoulli: I(p) = 1/p + 1/(1−p) = 1/(p(1−p))",
            "Cramér–Rao: Var(T) ≥ 1/(nI) for unbiased T, via Cov(T, s) = 1 and Cauchy–Schwarz; X̄ attains it for Bernoulli",
            "regular MLE: √n(θ̂ − θ) → N(0, I(θ)⁻¹), asymptotically efficient",
            "Uniform(0,θ): MLE = max X_i, error O(1/n) (MSE 2θ²/((n+1)(n+2))); CRB fails because the support depends on θ",
            "Fisher = E[ssᵀ] underlies natural gradient / K-FAC and EWC; the empirical Fisher is not the Fisher",
        ],
        "links": [{"label": "Cramér-Rao bound", "url": "https://en.wikipedia.org/wiki/Cram%C3%A9r%E2%80%93Rao_bound"}],
        "source": "https://ocw.mit.edu/courses/18-650-statistics-for-applications-fall-2016/b6bf22e01213547707d09e588819e94f_MIT18_650F16_PSet4.pdf",
    },
    {
        "id": "prob-change-of-variables",
        "type": "math",
        "track": "probability",
        "concept": "Sampling",
        "title": "Change of variables: densities under transformations",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""$X$ has density $p_X$ and $Y = g(X)$ for a smooth bijection $g$. Derive $p_Y$. Use it to show (a) $-\log U \sim \mathrm{Exp}(1)$ for $U \sim \mathrm{Unif}(0,1)$ and why inverse-transform sampling works in general; (b) the density, mean, median and mode of $Y = e^X$ for $X \sim \mathcal N(\mu, \sigma^2)$; (c) the multivariate formula. Why do normalizing flows insist on triangular Jacobians, and why does a density's mode move under reparameterization while its median does not?""",
        "answer": r"""**1-D:** for increasing $g$, $P(Y \le y) = P(X \le g^{-1}(y))$. Differentiating, and handling decreasing $g$ the same way,
$$p_Y(y) = p_X\big(g^{-1}(y)\big)\left|\frac{d g^{-1}(y)}{dy}\right|.$$
Probability mass is conserved: $p_Y|dy| = p_X|dx|$.

**(a)** $Y = -\log U$: $U = e^{-Y}$ and $|dU/dY| = e^{-y}$, so $p_Y(y) = e^{-y}$ for $y > 0$. **Inverse transform:** for any CDF $F$, $P(F^{-1}(U) \le x) = P(U \le F(x)) = F(x)$. So Exp($\lambda$) is $-\log(U)/\lambda$, and Gumbel noise $-\log(-\log U)$ is the same trick.

**(b) Log-normal:** with $x = \log y$, $p_Y(y) = \frac{1}{y\sigma\sqrt{2\pi}}\exp\!\big(-\frac{(\log y - \mu)^2}{2\sigma^2}\big)$ for $y > 0$. The three centres differ:
- mean $e^{\mu + \sigma^2/2}$ (from the Gaussian MGF);
- median $e^\mu$ (quantiles pass through monotone maps);
- mode $e^{\mu - \sigma^2}$ (the $1/y$ Jacobian factor shifts it).

**(c) Multivariate:** $p_Y(y) = p_X(x)\,|\det J_g(x)|^{-1}$ with $x = g^{-1}(y)$. For an affine map $y = Ax + b$: $p_Y(y) = p_X(A^{-1}(y - b))/|\det A|$, so Gaussians map to Gaussians with covariance $A\Sigma A^\top$. Box-Muller is the polar version: $R = \sqrt{-2\log U_1}$ and $\Theta = 2\pi U_2$ give two iid $\mathcal N(0,1)$.

**Flows:** $\log p_X(x) = \log p_Z(f(x)) + \log|\det\partial f/\partial x|$. A dense $d\times d$ determinant costs $O(d^3)$ per sample. Coupling and autoregressive layers (RealNVP, MAF) make the Jacobian triangular, so $\log|\det| = \sum\log|\text{diagonal}|$ costs $O(d)$. Glow's $1\times1$ convolution needs only a $c\times c$ determinant, LU-parameterized. Details belong to the generative track.

**Mode vs median:** the Jacobian factor reshapes the density, so its argmax moves. This is why MAP estimates depend on the parameterization. Quantiles are preserved by monotone maps, and expectations need the whole distribution ($\mathbb E[e^X] \ne e^{\mathbb E X}$).""",
        "key_points": [
            "p_Y(y) = p_X(g⁻¹(y))·|dg⁻¹/dy| (probability mass is conserved)",
            "−log U ~ Exp(1); inverse transform: F⁻¹(U) has CDF F because P(U ≤ F(x)) = F(x)",
            "log-normal: mean e^{μ+σ²/2}, median e^μ, mode e^{μ−σ²}",
            "multivariate: p_Y(y) = p_X(x)/|det J_g(x)|; affine maps send N(μ,Σ) to N(Aμ+b, AΣAᵀ)",
            "flows use triangular Jacobians (coupling/autoregressive) so log|det J| is a sum of diagonal logs, O(d) instead of O(d³)",
            "modes move under reparameterization (Jacobian factor) while medians/quantiles are preserved by monotone maps",
        ],
        "links": [{"label": "Mathematics for Machine Learning (book)", "url": "https://mml-book.github.io/"}],
        "source": "https://mml-book.github.io/",
    },
    # ------------------------------------------------------------------ puzzles
    {
        "id": "prob-hth-flips",
        "type": "puzzle",
        "track": "probability",
        "concept": "Expectation",
        "title": "Expected tosses until HTH",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Toss a fair coin until the three most recent tosses read H, T, H. What is the expected number of tosses?""",
        "final_answer": "10",
        "accept": ["10", "10.0"],
        "answer_tol": 1e-9,
        "answer": r"""Track the longest suffix that is a prefix of HTH: states $\varnothing$, H, HT. Let $E_s$ be the expected remaining tosses.
- $E_\varnothing = 1 + \tfrac12E_H + \tfrac12E_\varnothing$
- $E_H = 1 + \tfrac12E_H + \tfrac12E_{HT}$ (another H keeps the suffix H)
- $E_{HT} = 1 + \tfrac12\cdot0 + \tfrac12E_\varnothing$ (T gives HTT, no useful suffix)

From these, $E_\varnothing = 2 + E_H$, $E_H = 2 + E_{HT}$, $E_{HT} = 1 + \tfrac12E_\varnothing$, so $E_\varnothing = 5 + \tfrac12E_\varnothing$, giving $E_\varnothing = 10$.

Shortcut (gambler martingale / "ABRACADABRA"): sum $2^{\ell}$ over every length $\ell$ at which the pattern's prefix equals its suffix. HTH overlaps itself at $\ell = 3$ and $\ell = 1$: $8 + 2 = 10$. HHT has only the full overlap: 8. Self-overlap delays a pattern.

The same method works for any alphabet: replace $2^\ell$ by $1/P(\text{prefix of length } \ell)$. Two sixes in a row on a die: "66" overlaps at lengths 2 and 1, so $6^2 + 6 = 42$ rolls (states $E_0 = 1 + \frac16E_1 + \frac56E_0$, $E_1 = 1 + \frac56E_0$ give the same). For $k$ consecutive successes of probability $p$: $\frac{p^{-k} - 1}{1 - p}$.""",
    },
    {
        "id": "prob-coupon-die",
        "type": "puzzle",
        "track": "probability",
        "concept": "Expectation",
        "title": "Rolls until every face appears",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Roll a fair six-sided die until every face has appeared at least once. What is the expected number of rolls? Give the exact value.""",
        "final_answer": "147/10",
        "accept": ["14.7", "147/10"],
        "answer_tol": 1e-9,
        "answer": r"""Split the process into phases: after seeing $i$ distinct faces, each roll is new with probability $\frac{6-i}{6}$, so the phase lasts a geometric number of rolls with mean $\frac{6}{6-i}$. By linearity,
$$\mathbb E[T] = \sum_{i=0}^{5}\frac{6}{6-i} = 6\Big(1 + \tfrac12 + \tfrac13 + \tfrac14 + \tfrac15 + \tfrac16\Big) = 6\cdot\frac{49}{20} = \frac{147}{10} = 14.7.$$
In general $nH_n \approx n\ln n + 0.577n$. The last coupon dominates: the final phase alone averages $n$ draws. (Relevant to "how many samples until every class/token/expert is seen".)""",
    },
    {
        "id": "prob-reroll-die-game",
        "type": "puzzle",
        "track": "probability",
        "concept": "Expectation",
        "title": "Die game with one optional reroll",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""You roll a fair die and are paid its face value in dollars, but after seeing the first roll you may choose to roll once more instead, in which case you are paid the second roll (no further rerolls). With optimal play, what is your expected payoff?""",
        "final_answer": "17/4",
        "accept": ["4.25", "17/4"],
        "answer_tol": 1e-9,
        "answer": r"""Backward induction. A reroll is worth $\mathbb E[\text{die}] = 3.5$, so keep the first roll iff it beats 3.5, i.e. keep 4, 5, 6 and reroll 1, 2, 3:
$$\mathbb E = \frac{4 + 5 + 6}{6} + \frac36\cdot3.5 = 2.5 + 1.75 = 4.25.$$
With two optional rerolls the continuation value is 4.25, so keep only 5 or 6: $\frac{11}{6} + \frac46\cdot\frac{17}{4} = \frac{14}{3} \approx 4.67$. This is the simplest optimal-stopping / Bellman backup: threshold = value of continuing.""",
    },
    {
        "id": "prob-max-two-uniforms",
        "type": "puzzle",
        "track": "probability",
        "concept": "Geometric probability",
        "title": "Expected maximum of two uniforms",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""$U_1, U_2$ are independent and uniform on $[0, 1]$. What is $\mathbb E[\max(U_1, U_2)]$?""",
        "final_answer": "2/3",
        "accept": ["0.6667", "2/3"],
        "answer_tol": 1e-3,
        "answer": r"""$P(\max \le x) = x^2$, so the density is $2x$ and $\mathbb E[\max] = \int_0^1 2x^2\,dx = \frac23$. Alternatively $\mathbb E[\max] = \int_0^1 P(\max > x)\,dx = \int_0^1(1 - x^2)\,dx = \frac23$.

General: the max of $n$ iid uniforms has mean $\frac{n}{n+1}$ and the min $\frac{1}{n+1}$; the $n$ points split $[0,1]$ into $n+1$ gaps of equal expected length. Also $\mathbb E|U_1 - U_2| = \frac13$.""",
    },
    {
        "id": "prob-broken-stick-triangle",
        "type": "puzzle",
        "track": "probability",
        "concept": "Geometric probability",
        "title": "Broken stick forms a triangle",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""A stick of length 1 is cut at two points chosen independently and uniformly along its length. What is the probability that the three pieces can form a triangle?""",
        "final_answer": "1/4",
        "accept": ["0.25", "1/4"],
        "answer_tol": 1e-9,
        "answer": r"""Three lengths summing to 1 form a triangle iff each is $< \tfrac12$ (triangle inequality: $a < b + c = 1 - a$).

At most one piece can be $\ge \frac12$, so the bad events are disjoint, and by symmetry (the three spacings are exchangeable) each has the same probability. The left piece is $\min(X, Y) \ge \frac12$ iff both cuts land in the right half: $\frac14$. Hence $P(\text{no triangle}) = 3\cdot\frac14 = \frac34$ and $P(\text{triangle}) = \frac14$.

Geometric check: in the unit square with $x < y$ the conditions $x < \frac12$, $y - x < \frac12$, $y > \frac12$ cut out a triangle of area $\frac18$; doubling for $x > y$ gives $\frac14$.""",
    },
    {
        "id": "prob-broken-stick-longest",
        "type": "puzzle",
        "track": "probability",
        "concept": "Geometric probability",
        "title": "Expected longest piece of a broken stick",
        "difficulty": "hard",
        "priority": 1,
        "prompt": r"""A stick of length 1 is cut at two independent uniform points into three pieces. What is the expected length of the longest piece? Give the exact value.""",
        "final_answer": "11/18",
        "accept": ["11/18", "0.6111"],
        "answer_tol": 1e-3,
        "answer": r"""The three pieces $(S_1, S_2, S_3)$ are uniform on the simplex (Dirichlet(1,1,1)), which has the representation $S_i = E_i/\sum_j E_j$ with $E_i$ iid Exp(1), and $S$ is independent of $\sum_j E_j$.

Hence $\mathbb E[\max_i E_i] = \mathbb E[\max_i S_i]\cdot\mathbb E[\sum_j E_j] = 3\,\mathbb E[\max_i S_i]$. The max of 3 iid Exp(1) is a sum of independent exponential gaps (memorylessness) with mean $\frac13 + \frac12 + 1 = \frac{11}{6}$. So
$$\mathbb E[\text{longest}] = \frac{11/6}{3} = \frac{11}{18} \approx 0.611.$$
In general, for $n$ pieces the longest has mean $\frac1n H_n$ and the shortest $\frac{1}{n^2}$.""",
    },
    {
        "id": "prob-airplane-seat",
        "type": "puzzle",
        "track": "probability",
        "concept": "Conditional probability",
        "title": "Last passenger gets their seat",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""100 passengers board a 100-seat plane one at a time, each with an assigned seat. The first passenger ignores their ticket and sits in a uniformly random seat. Every later passenger sits in their own seat if it is free, and otherwise in a uniformly random free seat. What is the probability that the last passenger sits in their own seat?""",
        "final_answer": "1/2",
        "accept": ["0.5", "1/2"],
        "answer_tol": 1e-9,
        "answer": r"""Only two seats matter: the first passenger's seat (#1) and the last passenger's seat (#100). Whenever someone chooses randomly (the first passenger or a displaced one), seats #1 and #100 are both still free (if either had been taken, nobody would be displaced any more) and are equally likely to be picked. Choosing #1 ends the disruption (everyone else finds their own seat, last passenger wins); choosing #100 dooms the last passenger; choosing any other seat just passes the decision to a later displaced passenger.

So the outcome is decided by a fair choice between #1 and #100: probability $\frac12$, for any $n \ge 2$. More generally passenger $k \ge 2$ gets their own seat with probability $1 - \frac{1}{n - k + 2}$.""",
    },
    {
        "id": "prob-fixed-points",
        "type": "puzzle",
        "track": "probability",
        "concept": "Expectation",
        "title": "Expected fixed points of a random permutation",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""$n$ letters are put into $n$ addressed envelopes uniformly at random (one per envelope). What is the expected number of letters in their correct envelope?""",
        "final_answer": "1",
        "accept": ["1", "1.0"],
        "answer_tol": 1e-9,
        "answer": r"""Let $I_k$ indicate that letter $k$ is in its envelope; $P(I_k = 1) = \frac1n$. Linearity of expectation needs no independence: $\mathbb E[\sum_k I_k] = n\cdot\frac1n = 1$, for every $n$.

Bonus: the variance is also 1 (for $n \ge 2$), since $\mathrm{Cov}(I_j, I_k) = \frac{1}{n(n-1)} - \frac1{n^2}$, and the count converges to Poisson(1); in particular $P(\text{no fixed point}) \to e^{-1}$.""",
    },
    {
        "id": "prob-derangement-limit",
        "type": "puzzle",
        "track": "probability",
        "concept": "Combinatorics",
        "title": "Probability of no fixed point as n grows",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""As $n \to \infty$, what is the probability that a uniformly random permutation of $n$ items has no fixed point? Give the exact limit or a decimal to 4 places.""",
        "final_answer": "0.3679",
        "accept": ["1/e", "e^-1", "exp(-1)", "e^(-1)", "0.3679", "0.368"],
        "answer_tol": 1e-3,
        "answer": r"""Inclusion-exclusion over the events $A_k = \{k \text{ fixed}\}$: $P(\bigcap_{i\in S}A_i) = \frac{(n - |S|)!}{n!}$, so
$$P(\text{no fixed point}) = \sum_{j=0}^{n}(-1)^j\binom nj\frac{(n-j)!}{n!} = \sum_{j=0}^{n}\frac{(-1)^j}{j!} \to e^{-1} \approx 0.3679.$$
Convergence is very fast (alternating series, error below $\frac1{(n+1)!}$): already $0.375$ at $n = 4$ and $0.3667$ at $n = 5$. Equivalently, the number of derangements $D_n$ is the nearest integer to $n!/e$. Consistent with the fixed-point count tending to Poisson(1).""",
    },
    {
        "id": "prob-monty-hall",
        "type": "puzzle",
        "track": "probability",
        "concept": "Conditional probability",
        "title": "Monty Hall: probability of winning by switching",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""A car is behind one of three doors, goats behind the others. You pick door 1. The host, who knows where the car is, always opens an unpicked door with a goat, choosing uniformly at random when both unpicked doors hide goats. He opens door 3. What is your probability of winning if you switch to door 2?""",
        "final_answer": "2/3",
        "accept": ["0.6667", "2/3"],
        "answer_tol": 1e-3,
        "answer": r"""Bayes on the car's location $C$ given "host opens 3":
- $C = 1$: host opens 3 with probability $\frac12$;
- $C = 2$: host must open 3, probability 1;
- $C = 3$: probability 0.

$P(C = 2\mid\text{opens }3) = \frac{\frac13\cdot1}{\frac13\cdot\frac12 + \frac13\cdot1} = \frac23$.

Intuition: switching wins exactly when your first pick was wrong, probability $\frac23$. The host's knowledge matters: if he opened a random unpicked door and merely happened to show a goat, the answer would be $\frac12$. If he always prefers door 3 when he has a choice, opening door 3 is less informative and switching wins with probability $\frac12$ (it is $1$ if he opens door 2 instead).

Same logic, different costume (Bertrand's box): three boxes hold gold-gold, silver-silver and gold-silver coins. You draw a random coin from a random box and it is gold. The other coin is gold with probability $\frac23$, not $\frac12$, because the gold-gold box is twice as likely to produce a gold draw. In both puzzles, hypotheses that make the observation more likely gain weight in proportion to the likelihood.""",
    },
    {
        "id": "prob-birthday-23",
        "type": "puzzle",
        "track": "probability",
        "concept": "Combinatorics",
        "title": "Birthday problem with 23 people",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""23 people have birthdays that are independent and uniform over 365 days (ignore leap years). What is the probability that at least two share a birthday? Give 4 decimal places.""",
        "final_answer": "0.5073",
        "accept": ["0.5073", "0.507"],
        "answer_tol": 1e-3,
        "answer": r"""$P(\text{all distinct}) = \prod_{k=0}^{22}\frac{365 - k}{365} \approx 0.4927$, so $P(\text{shared}) \approx 0.5073$.

Approximation: there are $\binom{23}{2} = 253$ pairs, each colliding with probability $\frac1{365}$, so $P(\text{none}) \approx e^{-253/365} = e^{-0.693} \approx 0.5$ (and $253/365 \approx \ln 2$, which is why 23 is the threshold).

Rule of thumb: collisions become likely after about $\sqrt{2N\ln 2} \approx 1.18\sqrt N$ draws from $N$ values. For hashing and dedup: with 32-bit hashes a collision becomes more likely than not after roughly 77k items; with 64-bit hashes, after about 5 billion.

Why intuition fails here: people scale linearly ("23 is only 6% of 365"), but what matters is the number of pairs, which grows quadratically. The opposite mistake is the de Méré error: "at least one six in 4 rolls" has probability $1 - (5/6)^4 \approx 0.518$, but "a double six in 24 rolls of two dice" is only $1 - (35/36)^{24} \approx 0.491$, even though $4/6 = 24/36$. The rule $n\cdot p$ is the union bound, the first-order approximation of $1 - (1 - p)^n$, and it overstates the probability.""",
    },
    {
        "id": "prob-acute-triangle-circle",
        "type": "puzzle",
        "track": "probability",
        "concept": "Geometric probability",
        "title": "Random triangle on a circle is acute",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Three points are chosen independently and uniformly on a circle. What is the probability that the triangle they form is acute?""",
        "final_answer": "1/4",
        "accept": ["0.25", "1/4"],
        "answer_tol": 1e-9,
        "answer": r"""By the inscribed angle theorem, the angle at a vertex is half the arc opposite it, so the triangle is obtuse (or right) iff some arc between consecutive points is at least a semicircle, i.e. iff all three points lie in some closed semicircle. Equivalently, it is acute iff it contains the centre.

$P(\text{all } n \text{ points in some semicircle}) = \frac{n}{2^{n-1}}$: for each point, the probability that the other $n - 1$ lie in the semicircle clockwise from it is $2^{-(n-1)}$, and these $n$ events are disjoint. For $n = 3$ that is $\frac34$, so $P(\text{acute}) = \frac14$.""",
    },
    {
        "id": "prob-gamblers-ruin",
        "type": "puzzle",
        "track": "probability",
        "concept": "Markov chains & martingales",
        "title": "Gambler's ruin with a fair coin",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""You start with 3 chips and repeatedly bet 1 chip on a fair coin flip (win or lose 1 chip each time), stopping when you have 10 chips or none. What is the probability that you reach 10 chips?""",
        "final_answer": "3/10",
        "accept": ["0.3", "3/10"],
        "answer_tol": 1e-9,
        "answer": r"""Your bankroll is a martingale and the stopping time is bounded in expectation, so by optional stopping $\mathbb E[X_T] = X_0$: $10p + 0\cdot(1 - p) = 3$, giving $p = \frac{3}{10}$.

Equivalently $p_i = \frac12p_{i+1} + \frac12p_{i-1}$ with $p_0 = 0$, $p_{10} = 1$ forces $p_i$ to be linear: $p_i = i/10$.

Extras: the expected duration is $i(N - i) = 3\cdot7 = 21$ flips (from the martingale $X_t^2 - t$). With a biased coin ($p \ne q$), $P(\text{reach } N) = \frac{1 - (q/p)^i}{1 - (q/p)^N}$.""",
    },
    {
        "id": "prob-ants-triangle",
        "type": "puzzle",
        "track": "probability",
        "concept": "Combinatorics",
        "title": "Ants on a triangle",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""An ant stands on each vertex of a triangle. Simultaneously, each ant picks one of its two edges uniformly at random and walks along it at the same constant speed. What is the probability that at least two ants collide?""",
        "final_answer": "3/4",
        "accept": ["0.75", "3/4"],
        "answer_tol": 1e-9,
        "answer": r"""There are $2^3 = 8$ equally likely direction choices. No collision happens only if all ants move the same way around the triangle: all clockwise or all counter-clockwise, 2 outcomes. Any other choice puts two ants on the same edge heading toward each other.

$P(\text{collision}) = 1 - \frac{2}{8} = \frac34$. For an $n$-gon: $1 - 2^{1-n}$.""",
    },
    {
        "id": "prob-six-given-all-even",
        "type": "puzzle",
        "track": "probability",
        "concept": "Conditional probability",
        "title": "Rolls until a six, given every roll was even",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Roll a fair die until the first 6 appears. Condition on the event that every roll in the sequence (including the final 6) was even. What is the expected number of rolls?""",
        "final_answer": "3/2",
        "accept": ["1.5", "3/2"],
        "answer_tol": 1e-9,
        "answer": r"""Tempting but wrong: "the die effectively shows only 2, 4, 6, so the answer is 3." Conditioning on all-even does not turn the die into a 3-sided one; it heavily favours short sequences, because every extra roll is another chance to see an odd number.

Direct computation: $P(T = k, \text{all even}) = (\frac13)^{k-1}\cdot\frac16$ (each of the first $k-1$ rolls is 2 or 4, then a 6). Normalizing, $T$ given all-even is geometric with $P(T = k) \propto (\frac13)^{k-1}$, so $\mathbb E[T] = \frac{1}{1 - 1/3} = \frac32$.

Cleaner view: let $\tau$ be the first roll in $\{1, 3, 5, 6\}$; $\tau$ is geometric with success probability $\frac23$, and which of the four values stops it is independent of $\tau$. The event "all even" is exactly "it stopped on a 6", which is independent of $\tau$, so $\mathbb E[T\mid\text{all even}] = \mathbb E[\tau] = \frac32$.""",
    },
    {
        "id": "prob-polya-urn",
        "type": "puzzle",
        "track": "probability",
        "concept": "Markov chains & martingales",
        "title": "Polya urn: colour of the tenth draw",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""An urn starts with 2 red balls and 1 blue ball. Repeatedly draw a ball uniformly at random, then put it back together with one extra ball of the same colour. What is the probability that the 10th draw is red?""",
        "final_answer": "2/3",
        "accept": ["0.6667", "2/3"],
        "answer_tol": 1e-3,
        "answer": r"""The red fraction $R_t/N_t$ is a martingale: after a draw, $\mathbb E[\text{new fraction}] = \frac{R}{N}\cdot\frac{R+1}{N+1} + \frac{N-R}{N}\cdot\frac{R}{N+1} = \frac{R}{N}$. The probability that draw $t+1$ is red equals $\mathbb E[R_t/N_t] = R_0/N_0 = \frac23$ for every $t$.

Deeper view (de Finetti): the Polya urn is exactly a Beta-Bernoulli model. The draw sequence is exchangeable and equals "sample $\theta \sim \mathrm{Beta}(2, 1)$, then draw iid Bernoulli($\theta$)". Every draw has marginal $\mathbb E[\theta] = \frac23$, the red fraction converges almost surely to a random limit with that Beta law, and the conditional probability after observing draws is the Beta posterior mean (rich-get-richer = Bayesian updating).""",
    },
    {
        "id": "prob-expected-runs",
        "type": "puzzle",
        "track": "probability",
        "concept": "Expectation",
        "title": "Expected number of runs in coin flips",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Flip a fair coin 10 times. A run is a maximal block of consecutive equal outcomes (for example, HHTHH has 3 runs). What is the expected number of runs?""",
        "final_answer": "11/2",
        "accept": ["5.5", "11/2"],
        "answer_tol": 1e-9,
        "answer": r"""Runs $= 1 + \#\{i \in 2..n : X_i \ne X_{i-1}\}$. Each change indicator has probability $\frac12$, so by linearity $\mathbb E[\text{runs}] = 1 + \frac{n-1}{2} = 1 + \frac92 = 5.5$.

With bias $p$: $1 + 2(n-1)p(1-p)$. The Wald-Wolfowitz runs test compares the observed count with this expectation to detect non-randomness (too few runs means clustering, too many means alternation).""",
    },
    {
        "id": "prob-uniform-sum-exceeds-one",
        "type": "puzzle",
        "track": "probability",
        "concept": "Expectation",
        "title": "Uniform draws until the sum exceeds 1",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Draw independent uniform $[0, 1]$ numbers until their running sum exceeds 1. What is the expected number of draws? (Exact value or 4 decimals.)""",
        "final_answer": "2.71828",
        "accept": ["e", "2.718", "2.7183"],
        "answer_tol": 1e-3,
        "answer": r"""Let $N$ be the number of draws. $N > n$ iff $U_1 + \dots + U_n \le 1$, whose probability is the volume of the corner simplex $\{u \ge 0, \sum u_i \le 1\}$, namely $\frac{1}{n!}$. Using $\mathbb E[N] = \sum_{n\ge0}P(N > n)$:
$$\mathbb E[N] = \sum_{n=0}^{\infty}\frac{1}{n!} = e \approx 2.71828.$$
(The $n = 0$ and $n = 1$ terms are both 1 since at least two draws are always needed.) The tail-sum formula $\mathbb E[N] = \sum P(N > n)$ is the key tool.""",
    },
    {
        "id": "prob-first-ace",
        "type": "puzzle",
        "track": "probability",
        "concept": "Expectation",
        "title": "Position of the first ace",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""A standard 52-card deck is shuffled uniformly and cards are turned over one at a time. What is the expected position of the first ace? Give the exact value.""",
        "final_answer": "53/5",
        "accept": ["10.6", "53/5"],
        "answer_tol": 1e-9,
        "answer": r"""The 4 aces cut the 48 non-aces into 5 gaps (before the first ace, between aces, after the last). By symmetry each non-ace is equally likely to fall into any of the 5 gaps, so each gap has expected size $\frac{48}{5}$. The first ace's position is (cards in the first gap) $+ 1$:
$$\mathbb E = \frac{48}{5} + 1 = \frac{53}{5} = 10.6.$$
General: with $k$ special cards among $n$, the first one appears at $\frac{n+1}{k+1}$ on average. The same gap argument gives order-statistic means for uniforms.""",
    },
    {
        "id": "prob-penney-hhh-thh",
        "type": "puzzle",
        "track": "probability",
        "concept": "Markov chains & martingales",
        "title": "Which comes first, HHH or THH?",
        "difficulty": "medium",
        "priority": 1,
        "prompt": r"""Flip a fair coin until either HHH or THH appears as three consecutive flips. What is the probability that THH appears first?""",
        "final_answer": "7/8",
        "accept": ["0.875", "7/8"],
        "answer_tol": 1e-9,
        "answer": r"""Suppose HHH first appears ending at flip $t > 3$. Flip $t - 3$ cannot be H (then HHH would have appeared one step earlier), so it is T, and flips $t-3, t-2, t-1$ read THH: THH came first. So HHH can only win if the very first three flips are HHH, probability $\frac18$. Therefore THH wins with probability $\frac78$.

This is Penney's game: whatever triple the first player picks, the second can pick one that wins with probability at least $\frac23$, so "beats" is non-transitive. Expected waiting times do not settle races: here HHH waits 14 flips on average and THH 8, but in the race THTH (mean wait 20) beats HTHH (mean wait 18) with probability $\frac{9}{14}$.""",
    },
    {
        "id": "prob-knight-return-time",
        "type": "puzzle",
        "track": "probability",
        "concept": "Markov chains & martingales",
        "title": "Random knight: expected return time to the corner",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""A knight starts in a corner of an empty $8\times8$ chessboard. Each move it jumps to one of its legal destination squares, chosen uniformly at random. What is the expected number of moves until it first returns to the starting corner?""",
        "final_answer": "168",
        "accept": ["168", "168.0"],
        "answer_tol": 1e-6,
        "answer": r"""The knight performs a simple random walk on an undirected graph: squares are nodes and knight moves are edges.

**Stationary distribution:** $\pi_v = \deg(v)/\sum_u\deg(u)$. Check detailed balance: $\pi_uP_{uv} = \frac{\deg u}{D}\cdot\frac{1}{\deg u} = \frac1D = \pi_vP_{vu}$ for every edge.

**Degrees:** summing the knight's move counts over all 64 squares gives $D = 336$, i.e. 168 edges. A corner has degree 2, so $\pi_{\text{corner}} = 2/336 = 1/168$.

**Kac's lemma:** for an irreducible chain the expected return time to $v$ is $1/\pi_v$. So the answer is $168$.

For any connected graph, $\mathbb E[\text{return to } v] = 2|E|/\deg(v)$. The same argument gives 64 for a rook (every square has degree 14) and 140 for a king in a corner (total degree 420, corner degree 3). Brute-force first-step analysis (63 linear equations) confirms 168.""",
        "source": "https://www.johndcook.com/blog/2012/05/08/a-knights-random-walk/",
    },
    {
        "id": "prob-equicorrelation-min",
        "type": "puzzle",
        "track": "probability",
        "concept": "Limit theorems & moments",
        "title": "Most negative common correlation of five variables",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Five random variables each have variance 1, and every pair has the same correlation $\rho$. What is the smallest possible value of $\rho$?""",
        "final_answer": "-1/4",
        "accept": ["-0.25", "-1/4"],
        "answer_tol": 1e-9,
        "answer": r"""The correlation matrix is $C = (1 - \rho)I + \rho\mathbf 1\mathbf 1^\top$. Its eigenvalues are $1 + (n-1)\rho$ (eigenvector $\mathbf 1$) and $1 - \rho$ ($n-1$ times). A correlation matrix must be PSD, so
$$-\frac{1}{n-1} \le \rho \le 1 \quad\Rightarrow\quad \rho_{\min} = -\tfrac14 \text{ for } n = 5.$$
One-line version: $\mathrm{Var}(\sum_iX_i) = n + n(n-1)\rho \ge 0$.

The bound is attained by $X_i = Z_i - \bar Z$ for iid $Z_i$, rescaled to unit variance. Their sum is identically 0, and each pair has correlation $-1/(n-1)$.

**Why it matters:** many quantities cannot all be strongly negatively correlated with one another. With positive correlation, $\mathrm{Var}(\bar X) = \rho + (1-\rho)/n \to \rho$, so averaging $n$ ensemble members with correlated errors cannot push variance below $\rho\sigma^2$. This is why random forests decorrelate trees with feature subsampling.""",
        "source": "https://honglizhaobob.github.io/math-problems/problems/2025-10-10-04-equicorrelation-matrix",
    },
    {
        "id": "prob-inspection-paradox",
        "type": "puzzle",
        "track": "probability",
        "concept": "Poisson processes",
        "title": "Inspection paradox: the gap you land in",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Buses arrive at a stop as a Poisson process, on average one every 10 minutes, and have been running all day. You arrive at a uniformly random time. What is the expected length, in minutes, of the gap between the bus that came just before you and the next bus?""",
        "final_answer": "20",
        "accept": ["20", "20.0"],
        "answer_tol": 1e-6,
        "answer": r"""**Size-biased sampling.** A random time lands in a gap with probability proportional to the gap's length. The gap you see therefore has density $\ell f(\ell)/\mathbb E[G]$ and mean
$$\frac{\mathbb E[G^2]}{\mathbb E[G]} = \frac{2\cdot10^2}{10} = 20 \text{ minutes},$$
using $\mathbb E[G^2] = 2\mu^2$ for exponential gaps.

**Memoryless view:** the time until the next bus is Exp(mean 10), and by time-reversibility the time since the last bus is also Exp(mean 10). They sum to 20. So the expected wait is 10, not the naive 5.

**General formula:** $\mathbb E[\text{wait}] = \mathbb E[G^2]/(2\mathbb E[G]) = (\mu^2 + \sigma^2)/(2\mu)$, so schedule variance directly costs waiting time. Perfectly regular buses give a gap of 10 and a wait of 5.

**Where it bites in ML:**
- Pick a random token and look at its document: the length you see is size-biased, $\mathbb E[L^2]/\mathbb E[L]$, which is larger than the mean document length.
- Per-token and per-sequence loss averages differ for the same reason (one source of the token-level vs sequence-level normalization debates in RL fine-tuning).
- The same mechanism explains why your friends have more friends than you (the friendship paradox) and why the class an average student sits in is larger than the average class.""",
        "links": [{"label": "The Waiting Time Paradox (J. VanderPlas)", "url": "https://jakevdp.github.io/blog/2018/09/13/waiting-time-paradox/"}],
        "source": "https://jakevdp.github.io/blog/2018/09/13/waiting-time-paradox/",
    },
    {
        "id": "prob-exponential-race",
        "type": "puzzle",
        "track": "probability",
        "concept": "Poisson processes",
        "title": "Two busy tellers: probability you leave last",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""A bank has two tellers. When you arrive both are busy, each with one customer, and nobody else is waiting. Service times are independent exponentials: teller A takes 2 minutes on average, teller B 1 minute, and that includes you at whichever teller frees up first. What is the probability that you are the last of the three customers to leave?""",
        "final_answer": "4/9",
        "accept": ["0.4444", "0.444", "4/9"],
        "answer_tol": 1e-3,
        "answer": r"""Rates: $\lambda_A = 1/2$ and $\lambda_B = 1$ per minute.

**Memorylessness:** however long the two current customers have already been served, their remaining times are fresh exponentials. The minimum of independent exponentials is exponential with the summed rate, and $P(i \text{ finishes first}) = \lambda_i/\sum_j\lambda_j$.

- A frees first, probability $\frac{1/2}{3/2} = \frac13$. You start at A (rate 1/2) against B's customer (rate 1), and you are last if B's customer finishes first: probability $\frac{1}{3/2} = \frac23$.
- B frees first, probability $\frac23$. You start at B (rate 1) against A's customer (rate 1/2), and you are last with probability $\frac{1/2}{3/2} = \frac13$.

$$P(\text{last}) = \tfrac13\cdot\tfrac23 + \tfrac23\cdot\tfrac13 = \tfrac49.$$

In general $P = 2\lambda_A\lambda_B/(\lambda_A + \lambda_B)^2$. With equal rates it is $\frac12$ by pure symmetry: once you start, you and the remaining customer are interchangeable.

Your expected time in the bank is $\frac{1}{3/2} + \big(\frac13\cdot2 + \frac23\cdot1\big) = \frac23 + \frac43 = 2$ minutes.

With deterministic or heavy-tailed service times the answer would depend on how long each customer had already been served. Memorylessness is what makes these races, and Poisson-process arguments in general, tractable.""",
        "source": "https://www2.isye.gatech.edu/~sman/courses/6761/hw6f12solns.pdf",
    },
    {
        "id": "prob-russian-roulette",
        "type": "puzzle",
        "track": "probability",
        "concept": "Conditional probability",
        "title": "Revolver with two adjacent bullets: spin again?",
        "difficulty": "easy",
        "priority": 1,
        "prompt": r"""A six-chamber revolver holds two bullets in adjacent chambers. The cylinder is spun, the trigger is pulled, and it clicks on an empty chamber. The gun will be fired once more. Before that you may either spin the cylinder again or let it advance to the next chamber. Choosing optimally, what is your probability of surviving the second shot?""",
        "final_answer": "3/4",
        "accept": ["0.75", "3/4"],
        "answer_tol": 1e-9,
        "answer": r"""Label the chambers $1..6$ in firing order, with bullets in 1 and 2.

**No spin.** The click says we were at one of the empty chambers 3, 4, 5, 6, each equally likely. The next chambers are 4, 5, 6 and 1, and only the last is loaded. So $P(\text{bang}) = \frac14$ and $P(\text{survive}) = \frac34$.

**Spin.** The click is forgotten: $P(\text{survive}) = \frac46 = \frac23$.

Don't spin: $\frac34 > \frac23$.

The adjacency is what makes the click informative. Among the empty chambers, only one is followed by a bullet. With the bullets in chambers 1 and 3 instead, two of the four empty chambers (2 and 6) are followed by a bullet. Not spinning then survives with probability $\frac12$, so you should spin. Conditioning on an observation changes the distribution over hidden states, and the structure of the problem decides by how much.""",
        "links": [{"label": "Brainstellar: rolling the bullet", "url": "https://brainstellar.com/puzzles/1"}],
        "source": "https://brainstellar.com/puzzles/1",
    },
    {
        "id": "prob-ballot-problem",
        "type": "puzzle",
        "track": "probability",
        "concept": "Combinatorics",
        "title": "Ballot problem: ahead throughout the count",
        "difficulty": "hard",
        "priority": 1,
        "prompt": r"""Candidate A receives 6 votes and candidate B receives 4. The 10 ballots are counted in a uniformly random order. What is the probability that A is strictly ahead of B after every single ballot is counted?""",
        "final_answer": "1/5",
        "accept": ["0.2", "1/5"],
        "answer_tol": 1e-9,
        "answer": r"""**Bertrand's ballot theorem:** $P = \frac{a - b}{a + b} = \frac{2}{10} = \frac15$.

**Reflection proof.** There are $\binom{10}{4} = 210$ equally likely orders. Every bad order (one with a tie or B ahead at some point) falls into one of two groups:
- It starts with a B. There are $\binom93 = 84$ such orders (the other 9 ballots hold 6 A's and 3 B's).
- It starts with an A and later hits a tie. Swap A and B on every ballot up to the first tie. The result starts with a B and still ends at $+2$. Conversely, every order starting with B must reach 0 before ending at $+2$, so the map can be undone. So this group also has 84 orders.

Good orders: $210 - 84 - 84 = 42$, and $42/210 = \frac15$.

The same reflection principle gives the maximum of a simple random walk, $P(\max_{k\le n}S_k \ge M) = 2P(S_n \ge M) - P(S_n = M)$. It also gives the Catalan numbers, which count paths that never go below zero.""",
        "links": [{"label": "Bertrand's ballot theorem", "url": "https://en.wikipedia.org/wiki/Bertrand%27s_ballot_theorem"}],
        "source": "https://en.wikipedia.org/wiki/Bertrand%27s_ballot_theorem",
    },
]
