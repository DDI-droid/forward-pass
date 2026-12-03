# ML Systems & Design track for Forward Pass.
# Vector search, retrieval/recsys, distributed-training comms, experiment statistics,
# load balancing & reliability, production ML, and design-round prompts.
# Quality pass 2026-12-02: see reports/quality/systems.md.

ITEMS = [
    # ================================================================== Vector search
    {
        "id": "sys-ivf-recall",
        "type": "code",
        "track": "systems",
        "concept": "Vector search",
        "title": "IVF probing vs exact cosine k-NN: recall@k",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Measure what an inverted-file (IVF) index costs you in recall.

```python
ivf_vs_exact(X, Q, centroids, nprobe, k) -> (recall, scanned)
```

- `X`: `(n, d)` database, `Q`: `(m, d)` queries, `centroids`: `(c, d)` coarse centroids (already trained; do **not** run k-means).
- Similarity is cosine everywhere: L2-normalize the rows of `X`, `Q` and `centroids` first.
- **Inverted lists:** each database vector belongs to the centroid with the highest cosine (ties: lower centroid index).
- **Exact:** the `k` database indices with the highest cosine to the query (ties: lower index).
- **IVF:** probe the `nprobe` centroids with the highest cosine to the query (ties: lower index). Candidates are all vectors in those lists. The approximate result is the top `k` candidates by cosine (same tie rule; fewer than `k` if there are fewer candidates).
- Per query, `recall@k = |approx ∩ exact| / k` and `scanned = (#candidates) / n`.
- Return `(mean recall, mean scanned)` over the queries, as floats.

**Example**
```
X = [[1,0],[0.9,0.1],[0,1],[0.1,0.9],[-1,0],[0.6,0.8]]
C = [[1,0],[0,1],[-1,0]]
ivf_vs_exact(X, [[0.8,0.6]], C, nprobe=1, k=3)  ->  (0.6667, 0.3333)
ivf_vs_exact(X, [[0.8,0.6]], C, nprobe=2, k=3)  ->  (1.0, 0.8333)
```
With `nprobe=1` only the cell of `[1,0]` is scanned. The true nearest neighbour `[0.6,0.8]` (cosine 0.96) sits in the neighbouring cell, so it is missed.

Constraints: `n <= 5000`, no zero vectors.""",
        "starter": "def ivf_vs_exact(X, Q, centroids, nprobe, k):\n    import numpy as np\n    pass\n",
        "solution": r"""def ivf_vs_exact(X, Q, centroids, nprobe, k):
    import numpy as np
    X = np.asarray(X, float)
    Q = np.atleast_2d(np.asarray(Q, float))
    C = np.asarray(centroids, float)
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    Qn = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    Cn = C / np.linalg.norm(C, axis=1, keepdims=True)
    assign = np.argmax(Xn @ Cn.T, axis=1)
    recalls, scanned = [], []
    for q in Qn:
        s = Xn @ q
        exact = np.argsort(-s, kind="stable")[:k]
        probe = np.argsort(-(Cn @ q), kind="stable")[:nprobe]
        cand = np.flatnonzero(np.isin(assign, probe))
        approx = cand[np.argsort(-s[cand], kind="stable")[:k]]
        recalls.append(len(set(approx.tolist()) & set(exact.tolist())) / k)
        scanned.append(len(cand) / len(X))
    return float(np.mean(recalls)), float(np.mean(scanned))
""",
        "tests": [
            {"call": "ivf_vs_exact([[1,0],[0.9,0.1],[0,1],[0.1,0.9],[-1,0],[0.6,0.8]], [[0.8,0.6]], [[1,0],[0,1],[-1,0]], 1, 3)", "expect": "(2/3, 1/3)", "tol": 1e-9},
            {"call": "ivf_vs_exact([[1,0],[0.9,0.1],[0,1],[0.1,0.9],[-1,0],[0.6,0.8]], [[0.8,0.6]], [[1,0],[0,1],[-1,0]], 2, 3)", "expect": "(1.0, 5/6)", "tol": 1e-9},
            {"call": "(lambda r: ivf_vs_exact(r.normal(size=(300, 8)), r.normal(size=(10, 8)), r.normal(size=(12, 8)), 12, 5))(np.random.default_rng(0))", "expect": "(1.0, 1.0)", "hidden": True},
            {"call": "(lambda r: (lambda X, Q: (ivf_vs_exact(X, Q, X[:16], 1, 10), ivf_vs_exact(X, Q, X[:16], 4, 10)))(r.normal(size=(500, 8)), r.normal(size=(20, 8))))(np.random.default_rng(0))", "expect": "((0.42, 0.0696), (0.81, 0.2647))", "tol": 1e-9, "hidden": True},
            {"call": "(lambda r: (lambda C: (lambda X, Q: ivf_vs_exact(X, Q, C, 1, 10))(np.repeat(C, 50, axis=0) + r.normal(size=(500, 16)), C[:5] + r.normal(size=(5, 16))))(r.normal(size=(10, 16)) * 3))(np.random.default_rng(3))", "expect": "(1.0, 0.1)", "tol": 1e-9, "hidden": True},
        ],
        "answer": r"""IVF is coarse quantization. k-means centroids split space into Voronoi cells, each vector is stored in its cell's list, and a query scores the $c$ centroids and then scans only `nprobe` lists. Cost per query is about $c\,d + \text{nprobe}\cdot (n/c)\,d$. Balancing the two terms gives $c \sim \sqrt{n}$; Faiss guidance is `nlist` between $4\sqrt n$ and $16\sqrt n$.

**Why recall drops:** a near neighbour can sit just across a cell boundary, so the cells closest to the query need not contain all of its neighbours. The effect grows with dimension, where many cells are nearly equidistant. Increasing `nprobe` gives a monotone recall/latency curve: candidate sets are nested, so recall cannot decrease.

**Pitfalls:** unbalanced lists (one hot cell holding many points) blow up tail latency. Centroids go stale under embedding drift, so retrain them. For cosine, normalize before training (spherical k-means) or use inner product consistently. There are two recall definitions: k-recall@k (overlap, as here) and 1-recall@k (is the true NN in the top k?). In practice IVF is paired with PQ codes for memory and a full-precision rerank of the top candidates.""",
    },
    {
        "id": "sys-pq-adc",
        "type": "code",
        "track": "systems",
        "concept": "Vector search",
        "title": "Product quantization: encode, decode, asymmetric distance",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement the three core operations of product quantization (PQ):

```python
pq_encode(X, codebooks) -> codes      # (n, M) int
pq_decode(codes, codebooks) -> Xhat   # (n, D) float
pq_adc(q, codes, codebooks) -> dists  # (n,) float
```

`codebooks` has shape `(M, K, D/M)`. Sub-codebook `m` holds `K` centroids for sub-vector `m`, which is columns `[m*D/M, (m+1)*D/M)`.

- **encode:** in each subspace, take the index of the nearest centroid by squared L2 (ties: lower index).
- **decode:** concatenate the selected centroids.
- **ADC** (asymmetric distance computation): the query `q` (shape `(D,)`) stays unquantized. Build a table $T[m, j] = \lVert q_m - c_{m,j}\rVert^2$ (shape `M x K`), then $\text{dist}_i = \sum_m T[m, \text{codes}[i, m]]$. This equals $\lVert q - \text{decode}(\text{codes}_i)\rVert^2$ exactly.

**Example** (`M=2, K=3, D=4`)
```
cb = [[[0,0],[1,1],[2,0]], [[0,1],[3,3],[-1,-1]]]
X  = [[0.9,0.8,2.5,3.2], [2.2,-0.1,0.1,0.7]]
pq_encode(X, cb)                     ->  [[1,1],[2,0]]
pq_decode([[1,1],[2,0]], cb)         ->  [[1,1,3,3],[2,0,0,1]]
pq_adc([1,0,0,0], [[1,1],[2,0]], cb) ->  [19., 2.]
```
Accept lists or arrays.""",
        "starter": "def pq_encode(X, codebooks):\n    import numpy as np\n    pass\n\n\ndef pq_decode(codes, codebooks):\n    import numpy as np\n    pass\n\n\ndef pq_adc(q, codes, codebooks):\n    import numpy as np\n    pass\n",
        "solution": r"""def pq_encode(X, codebooks):
    import numpy as np
    X = np.asarray(X, float)
    C = np.asarray(codebooks, float)
    M, K, ds = C.shape
    Xs = X.reshape(len(X), M, ds)
    d2 = ((Xs[:, :, None, :] - C[None]) ** 2).sum(-1)   # (n, M, K)
    return d2.argmin(-1)


def pq_decode(codes, codebooks):
    import numpy as np
    C = np.asarray(codebooks, float)
    codes = np.asarray(codes)
    M = C.shape[0]
    return C[np.arange(M)[None, :], codes].reshape(len(codes), -1)


def pq_adc(q, codes, codebooks):
    import numpy as np
    C = np.asarray(codebooks, float)
    codes = np.asarray(codes)
    q = np.asarray(q, float)
    M, K, ds = C.shape
    table = ((q.reshape(M, 1, ds) - C) ** 2).sum(-1)    # (M, K)
    return table[np.arange(M)[None, :], codes].sum(1)
""",
        "tests": [
            {"call": "pq_encode([[0.9,0.8,2.5,3.2],[2.2,-0.1,0.1,0.7]], [[[0,0],[1,1],[2,0]],[[0,1],[3,3],[-1,-1]]])", "expect": "[[1, 1], [2, 0]]"},
            {"call": "pq_decode([[1,1],[2,0]], [[[0,0],[1,1],[2,0]],[[0,1],[3,3],[-1,-1]]])", "expect": "[[1., 1., 3., 3.], [2., 0., 0., 1.]]"},
            {"call": "pq_adc([1,0,0,0], [[1,1],[2,0]], [[[0,0],[1,1],[2,0]],[[0,1],[3,3],[-1,-1]]])", "expect": "[19., 2.]"},
            {"call": "(lambda r: (lambda C, X: pq_encode(X, C))(r.normal(size=(4, 16, 3)), r.normal(size=(50, 12))))(np.random.default_rng(0))",
             "expect": "(lambda r: (lambda C, X: ((X.reshape(50, 4, 3)[:, :, None, :] - C[None]) ** 2).sum(-1).argmin(-1))(r.normal(size=(4, 16, 3)), r.normal(size=(50, 12))))(np.random.default_rng(0))", "hidden": True},
            {"call": "(lambda r: (lambda C, X, q: (pq_adc(q, pq_encode(X, C), C), ((pq_decode(pq_encode(X, C), C) - q) ** 2).sum(1)))(r.normal(size=(4, 16, 3)), r.normal(size=(50, 12)), r.normal(size=12)))(np.random.default_rng(1))",
             "check": "np.allclose(out[0], out[1]) and np.shape(out[0]) == (50,)", "hidden": True},
            {"call": "pq_encode(np.zeros((3, 6)), np.zeros((3, 2, 2)))", "expect": "[[0, 0, 0], [0, 0, 0], [0, 0, 0]]", "hidden": True},
            {"call": "np.shape(pq_decode(np.zeros((5, 4), dtype=int), np.ones((4, 8, 2))))", "expect": "(5, 8)", "hidden": True},
        ],
        "answer": r"""**Why it works:** PQ is k-means over a Cartesian product. It implicitly has $K^M$ centroids but stores only $M \cdot K \cdot D/M = K D$ floats. Each vector costs $M \log_2 K$ bits: $M=96$ with $K=256$ is 96 bytes, versus 3072 bytes for a 768-d fp32 vector (32x smaller).

**ADC:** building the table costs $O(KD)$ once per query. After that each database vector costs $M$ lookups and adds, with no multiplies. Asymmetric (query unquantized) is more accurate than symmetric distance, which quantizes the query too, because only one side carries quantization error.

**Pitfalls and refinements:**
- Subspaces with very unequal variance or strong cross-subspace correlation waste bits. OPQ learns a rotation first.
- IVF-PQ encodes the residual $x - c_{\text{coarse}}$ rather than $x$, because residuals are smaller and more homogeneous. The lookup table then depends on which list is probed.
- 4-bit codes with in-register SIMD lookup ("fast scan", ScaNN) trade a little accuracy for large speedups.
- Always rerank the top candidates with exact vectors when recall matters. PQ distances are biased, and their ranking errors concentrate exactly among near-ties at the top.""",
    },
    {
        "id": "sys-hnsw-search",
        "type": "code",
        "track": "systems",
        "concept": "Vector search",
        "title": "Best-first beam search on a proximity graph (HNSW layer)",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Implement the beam search that HNSW runs inside one graph layer:

```python
graph_search(X, adj, q, entry, ef, k) -> (ids, n_dist)
```

`X`: `(n, d)` points. `adj`: list of neighbour-id lists. `q`: `(d,)` query. `entry`: start node. `ef >= 1`: beam width. Distance is squared L2.

1. `visited = {entry}`. `C` = min-heap of candidates `{entry}`. `W` = result set `{entry}`.
2. While `C` is not empty: pop the nearest `c` from `C`. Let `f` be the furthest element of `W`. If `dist(c) > dist(f)`, stop.
   Otherwise, for each `e` in `adj[c]` (list order) that is not visited: mark it visited and compute `dist(e)`. Let `f` be the furthest element of `W`. If `|W| < ef` or `dist(e) < dist(f)`, add `e` to both `C` and `W`, and if `|W| > ef` remove the furthest element of `W`.
3. Return the `min(k, |W|)` nearest elements of `W`, sorted by `(distance, id)`, and `n_dist = |visited|` (the number of distance evaluations).

Ties: "nearest" is the smallest `(distance, id)` and "furthest" is the largest `(distance, id)`.

**Example** (1-D points)
```
X = [[0],[4],[-3],[9]];  adj = [[1,2],[0],[0,3],[2]];  q = [10];  entry = 0
graph_search(X, adj, q, 0, ef=1, k=1)  ->  ([1], 3)   # greedy gets stuck at x=4
graph_search(X, adj, q, 0, ef=3, k=1)  ->  ([3], 4)   # wider beam goes through x=-3 to reach x=9
```""",
        "starter": "def graph_search(X, adj, q, entry, ef, k):\n    import numpy as np\n    pass\n",
        "solution": r"""def graph_search(X, adj, q, entry, ef, k):
    import numpy as np
    import heapq
    X = np.asarray(X, float)
    q = np.asarray(q, float)

    def dist(i):
        return float(((X[i] - q) ** 2).sum())

    d0 = dist(entry)
    visited = {entry}
    cand = [(d0, entry)]          # min-heap on (dist, id)
    W = [(-d0, -entry)]           # max-heap on (dist, id)
    while cand:
        dc, c = heapq.heappop(cand)
        if dc > -W[0][0]:
            break
        for e in adj[c]:
            if e in visited:
                continue
            visited.add(e)
            de = dist(e)
            if len(W) < ef or de < -W[0][0]:
                heapq.heappush(cand, (de, e))
                heapq.heappush(W, (-de, -e))
                if len(W) > ef:
                    heapq.heappop(W)
    res = sorted((-nd, -ni) for nd, ni in W)
    return [i for _, i in res[:k]], len(visited)
""",
        "tests": [
            {"call": "graph_search([[0],[4],[-3],[9]], [[1,2],[0],[0,3],[2]], [10], 0, 1, 1)", "expect": "([1], 3)"},
            {"call": "graph_search([[0],[4],[-3],[9]], [[1,2],[0],[0,3],[2]], [10], 0, 3, 1)", "expect": "([3], 4)"},
            {"call": "graph_search([[0],[4],[-3],[9]], [[1,2],[0],[0,3],[2]], [10], 0, 3, 2)", "expect": "([3, 1], 4)", "hidden": True},
            {"call": "graph_search([[0],[1]], [[],[0]], [5], 0, 4, 2)", "expect": "([0], 1)", "hidden": True},
            {"call": "(lambda r: (lambda X, q: (graph_search(X, [np.argsort(((X - X[i]) ** 2).sum(1))[1:9].tolist() for i in range(200)], q, 0, 200, 5)[0], np.argsort(((X - q) ** 2).sum(1))[:5].tolist()))(r.normal(size=(200, 4)), r.normal(size=4)))(np.random.default_rng(5))",
             "check": "out[0] == out[1]", "hidden": True},
            {"call": "(lambda r: (lambda X, q: graph_search(X, [np.argsort(((X - X[i]) ** 2).sum(1))[1:9].tolist() for i in range(200)], q, 0, 10, 5))(r.normal(size=(200, 4)), r.normal(size=4)))(np.random.default_rng(5))",
             "expect": "([153, 184, 116, 33, 143], 41)", "hidden": True},
        ],
        "answer": r"""This is HNSW's `SEARCH-LAYER`. The full index is a hierarchy. Each node's top level is drawn as $\lfloor -\ln U \cdot m_L \rfloor$ with $m_L = 1/\ln M$, so upper layers are exponentially sparser. A query descends greedily (`ef=1`) through the upper layers to find a good entry point, then runs this beam with `ef_search` at layer 0. `ef` trades recall against latency, and `n_dist` is the cost that matters.

**Stop rule:** once the closest unexplored candidate is further than the worst kept result, every unexplored path starts from a node worse than all of `W`, so the search gives up. That is a greedy bet, not a guarantee: real graphs have local minima, which is why `ef > 1` matters. The example shows `ef=1` stuck at $x=4$.

**Construction:** link each new node to $M$ neighbours chosen by a diversity heuristic: keep a candidate only if it is closer to the new node than to any already-kept neighbour. This preserves long-range edges and connectivity.

**Trade-offs:**
- High recall at low latency, with incremental inserts.
- Memory cost: full vectors plus about $2M$ links per node at layer 0.
- Random memory access and awkward deletes (tombstones).
- Restrictive metadata filters can disconnect the graph.

Implementation detail: use an epoch-stamped visited array, not a Python set.""",
        "links": [{"label": "HNSW (arXiv)", "url": "https://arxiv.org/abs/1603.09320"}],
    },
    {
        "id": "sys-ann-tradeoffs",
        "type": "recall",
        "track": "systems",
        "concept": "Vector search",
        "title": "Flat vs HNSW vs IVF-PQ vs ScaNN vs DiskANN",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""You need k-NN search over embeddings at scales from 1M to 1B vectors. Compare flat search, HNSW, IVF-PQ, ScaNN and DiskANN on memory, latency/recall, build and update cost, and filtering. When would you choose each?""",
        "answer": r"""**Flat (exact).** Brute-force matrix multiply, ideally on GPU. Perfect recall and trivial updates. Fine up to a few million vectors, and as the reranking stage.

**HNSW.**
- A multi-layer proximity graph searched best-first, with an `ef` knob.
- Excellent recall at low latency in RAM, and incremental inserts.
- Memory: full vectors plus graph links (about $2M$ neighbours per node at layer 0).
- Slow builds, tombstone deletes, random memory access.
- Restrictive metadata filters can disconnect the search.

**IVF-PQ.**
- A coarse k-means partition (`nlist`, `nprobe`) plus product-quantized residuals, at $M$ bytes per vector with lookup-table distances.
- About 1B vectors fit on one big-RAM box or GPU.
- Recall is capped by quantization, so rerank the top candidates with exact vectors.
- Inserts are easy, but centroids go stale under drift and need retraining.
- Filters can be applied during the list scan.

**ScaNN** (Google). Partitioning plus *anisotropic* vector quantization. For inner-product search, the error component parallel to the datapoint hurts high-scoring pairs most, so it is penalized more. Combined with SIMD-friendly 4-bit lookup tables and exact rescoring, it gives a strong speed/recall frontier for maximum inner-product search.

**DiskANN** (Microsoft Research). A Vamana graph whose full vectors and links live on SSD, while PQ codes in RAM guide the search. It serves billion-point indexes from a single node with modest RAM at millisecond-level latency.

**Choosing.**
- RAM-rich, latency-critical, up to ~100M vectors: HNSW.
- Memory-bound, or GPU batch search near 1B: IVF-PQ.
- Billion scale on a budget: DiskANN.
- Whatever you pick, measure recall@k against flat search on your own data and queries, then tune for QPS at your target recall.""",
        "key_points": [
            "flat/exact search is perfect recall and fine to a few million vectors (and as a reranker)",
            "HNSW: graph, high recall/low latency in RAM, memory-heavy (vectors + links), slow build, awkward deletes and filters",
            "IVF-PQ: coarse partition + PQ codes (M bytes/vector), billion-scale memory, quantization caps recall so rerank with exact vectors, centroids need retraining",
            "ScaNN: anisotropic quantization that penalizes parallel error more for inner-product search, plus fast 4-bit LUT scans",
            "DiskANN: SSD-resident graph + in-RAM PQ codes for billion scale on one node",
            "choose by memory budget, latency, scale and update/filter needs; always measure recall@k against exact search",
        ],
    },
    {
        "id": "sys-invent-pq",
        "type": "intuition",
        "track": "systems",
        "concept": "Vector search",
        "title": "Invent product quantization",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""You must serve nearest-neighbour search over 1B 768-dimensional fp32 embeddings (3 TB) from one machine with ~128 GB of RAM, and each query must be compared against millions of candidates in milliseconds. Plain k-means vector quantization with one byte per vector is far too coarse, and a codebook with $2^{64}$ centroids can be neither trained nor stored. Invent a compression scheme, and a fast way to compute query distances against the compressed vectors.""",
        "answer": r"""**Product quantization.**
- Split each vector into $M$ sub-vectors of $D/M$ dimensions and run k-means with $K = 256$ independently in each subspace.
- A vector's code is its $M$ centroid indices: $M$ bytes.
- The implicit codebook is the Cartesian product, with $K^M$ centroids ($2^{64}$ already at $M = 8$), yet only $K \cdot D$ floats are trained and stored.
- With $M = 64$, the codes for 1B vectors take 64 GB, which fits in RAM.
- Ids cost another 8 bytes per vector unless compressed or implicit. With $M = 96$: $96 + 8 = 104$ B per vector, 104 GB for 1B vectors, versus 3.07 TB raw. Codebooks and coarse centroids are negligible (under 1 GB).

**Asymmetric distance computation (ADC).**
- Keep the query uncompressed.
- Once per query, precompute $T[m][j] = \lVert q_m - c_{m,j}\rVert^2$, an $M \times K$ table.
- The squared distance to any database vector is then $\sum_m T[m][\text{code}_m]$: $M$ lookups and adds, no multiplies, cache- and SIMD-friendly.
- Leaving the query unquantized avoids adding its quantization error to every distance.

**Making it fast and accurate.**
- Put an IVF coarse quantizer in front so only a few lists are scanned per query.
- Encode the *residual* from the coarse centroid. Residuals have lower variance, so the same bytes buy more accuracy.
- Rerank the top few hundred candidates with full vectors stored on SSD.
- OPQ learns a rotation that balances variance across subspaces.
- 4-bit codes with in-register lookups ("fast scan") speed up the scan further.""",
        "key_points": [
            "split vectors into M subspaces and run k-means (K=256) per subspace; code = M bytes",
            "implicit Cartesian-product codebook of K^M centroids while storing only K*D floats",
            "asymmetric distance: query stays uncompressed, M x K lookup table, distance = sum of M table lookups",
            "combine with IVF coarse partitioning and residual encoding for non-exhaustive search",
            "rerank top candidates with exact vectors; OPQ rotation balances subspace variance",
        ],
    },
    {
        "id": "sys-simhash-lsh",
        "type": "math",
        "track": "systems",
        "concept": "Vector search",
        "title": "Random-hyperplane LSH: collision probability and amplification",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""SimHash hashes a vector with a random hyperplane: $h(x) = \mathrm{sign}(r \cdot x)$, $r \sim \mathcal N(0, I_d)$.

(a) Derive $P[h(x) = h(y)]$ in terms of the angle $\theta$ between $x$ and $y$.
(b) Each table key concatenates $b$ independent bits, and there are $L$ tables; a pair is a candidate if it collides in at least one table. Give the candidate probability, and evaluate it for $b = 10$, $L = 20$ at $\theta = 30°$ and $60°$.
(c) How do you estimate $\theta$ from two $b$-bit sketches? Why do graph and IVF indexes usually beat LSH for ANN search in practice?""",
        "answer": r"""(a) Only the projection of $r$ onto the 2-D plane spanned by $x$ and $y$ matters. Because the Gaussian is rotation-invariant, that projection's direction is uniform on the circle. The two signs differ exactly when the line orthogonal to the projected $r$ falls between $x$ and $y$. That set of directions has angular measure $2\theta$ out of $2\pi$. So $P[h(x) \ne h(y)] = \theta/\pi$ and
$$P[h(x) = h(y)] = 1 - \theta/\pi.$$

(b) With $p = 1 - \theta/\pi$, AND over $b$ bits gives $p^b$, and OR over $L$ tables gives
$$P_{\text{cand}} = 1 - (1 - p^b)^L.$$
- $\theta = 30°$: $p = 5/6$, $p^{10} = 0.161$, $P = 1 - 0.839^{20} \approx 0.97$.
- $\theta = 60°$: $p = 2/3$, $p^{10} = 0.0173$, $P \approx 0.30$.

The S-curve separates near from far pairs. $b$ sets where the threshold sits and $L$ sets recall, at the cost of $L$ tables of memory.

(c) The Hamming distance between sketches is Binomial$(b, \theta/\pi)$, so $\hat\theta = \pi \cdot \mathrm{hamming}/b$ is unbiased (Charikar). Sketches double as compact cosine estimators, and they are the basis of binary embedding quantization.

**LSH vs graph and IVF indexes in practice.** LSH comes with sublinear-query guarantees and trivial inserts. But it is data-independent: it ignores where the data actually lie, so high recall needs many tables (memory) and long candidate lists. Learned partitions (IVF k-means) and proximity graphs (HNSW) adapt to the data and dominate ann-benchmarks at equal recall. LSH remains useful for streaming dedup and sketching.""",
        "key_points": [
            "rotational invariance: the projection of r onto span(x, y) has a uniform direction",
            "signs differ iff the separating line falls between x and y, probability theta/pi; collision probability 1 - theta/pi",
            "b-bit AND then L-table OR: 1 - (1 - p^b)^L, an S-curve (~0.97 at 30 degrees vs ~0.30 at 60 degrees for b=10, L=20)",
            "Hamming distance / b estimates theta/pi unbiasedly (sketch-based cosine estimation)",
            "data-independent LSH needs many tables for high recall; data-adaptive IVF/HNSW usually win at equal memory",
        ],
        "source": "http://www.mmds.org/",
        "links": [{"label": "Locality-sensitive hashing (Wikipedia)", "url": "https://en.wikipedia.org/wiki/Locality-sensitive_hashing"}],
    },
    # ================================================================== Retrieval & recommenders
    {
        "id": "sys-retrieval-metrics",
        "type": "code",
        "track": "systems",
        "concept": "Retrieval & recommenders",
        "title": "Dual-encoder retrieval eval: recall@k, MRR@k, nDCG@k",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Score a dual-encoder retriever.

```python
retrieval_metrics(Q, D, qrels, k) -> {"recall": float, "mrr": float, "ndcg": float}
```

- `Q`: `(m, d)` query embeddings. `D`: `(n, d)` document embeddings. Score = dot product. For each query, rank documents by score, descending (ties: lower doc index).
- `qrels`: list of `m` dicts `{doc_index: graded relevance (int >= 0)}`. Documents not listed have relevance 0. Every query has at least one document with relevance > 0.
- **recall@k** $= |\text{relevant} \cap \text{top-}k| / |\text{relevant}|$, where relevant means relevance > 0.
- **MRR@k** $= 1/\text{rank}$ of the first relevant document in the top $k$ (1-based), or 0 if there is none.
- **nDCG@k** $= \text{DCG@k}/\text{IDCG@k}$, with $\text{DCG@k} = \sum_{r=1}^{k} \frac{2^{\text{rel}_r} - 1}{\log_2(r+1)}$. IDCG uses the $k$ largest relevance values in that query's qrels.
- Average each metric over queries. Return Python floats.

**Example**
```
Q = [[1,0],[0,1]]
D = [[0.9,0.1],[0.2,0.8],[0.5,0.5],[0.7,-0.3],[-0.2,0.95]]
retrieval_metrics(Q, D, [{3: 2, 1: 1}, {4: 1, 0: 3}], k=3)
  -> {"recall": 0.5, "mrr": 0.75, "ndcg": 0.32617}
```
Query 0 ranks `[0,3,2]`: recall 1/2, reciprocal rank 1/2, nDCG $= \frac{3/\log_2 3}{3 + 1/\log_2 3} = 0.5213$.
Query 1 ranks `[4,1,2]`: recall 1/2, reciprocal rank 1, nDCG $= \frac{1}{7 + 1/\log_2 3} = 0.1310$. Its grade-3 document was missed, so it scores low despite the perfect first hit.""",
        "starter": "def retrieval_metrics(Q, D, qrels, k):\n    import numpy as np\n    pass\n",
        "solution": r"""def retrieval_metrics(Q, D, qrels, k):
    import numpy as np
    S = np.atleast_2d(np.asarray(Q, float)) @ np.asarray(D, float).T
    rec, rr, nd = [], [], []
    for i, rel in enumerate(qrels):
        top = np.argsort(-S[i], kind="stable")[:k].tolist()
        relevant = {d for d, g in rel.items() if g > 0}
        rec.append(len(relevant & set(top)) / len(relevant))
        r = 0.0
        for pos, d in enumerate(top):
            if d in relevant:
                r = 1.0 / (pos + 1)
                break
        rr.append(r)
        dcg = sum((2.0 ** rel.get(d, 0) - 1) / np.log2(pos + 2) for pos, d in enumerate(top))
        ideal = sorted((g for g in rel.values() if g > 0), reverse=True)[:k]
        idcg = sum((2.0 ** g - 1) / np.log2(pos + 2) for pos, g in enumerate(ideal))
        nd.append(dcg / idcg)
    return {"recall": float(np.mean(rec)), "mrr": float(np.mean(rr)), "ndcg": float(np.mean(nd))}
""",
        "tests": [
            {"call": "retrieval_metrics([[1,0],[0,1]], [[0.9,0.1],[0.2,0.8],[0.5,0.5],[0.7,-0.3],[-0.2,0.95]], [{3: 2, 1: 1}, {4: 1, 0: 3}], 3)",
             "expect": "{'recall': 0.5, 'mrr': 0.75, 'ndcg': 0.32617082950094267}"},
            {"call": "retrieval_metrics([[1,0]], [[1,0],[0,1]], [{0: 1}], 1)", "expect": "{'recall': 1.0, 'mrr': 1.0, 'ndcg': 1.0}"},
            {"call": "retrieval_metrics([[0,1]], [[0.9,0.1],[0.2,0.8],[0.5,0.5],[0.7,-0.3],[-0.2,0.95]], [{0: 1}], 10)",
             "expect": "{'recall': 1.0, 'mrr': 0.25, 'ndcg': 1 / math.log2(5)}", "hidden": True},
            {"call": "retrieval_metrics([[1,0]], [[1,0],[1,0],[0,1]], [{1: 1}], 1)", "expect": "{'recall': 0.0, 'mrr': 0.0, 'ndcg': 0.0}", "hidden": True},
            {"call": "(lambda r: (lambda Q, D: retrieval_metrics(Q, D, [{int(j): 3 - t for t, j in enumerate(np.argsort(-(D @ q))[:3])} for q in Q], 3))(r.normal(size=(5, 8)), r.normal(size=(40, 8))))(np.random.default_rng(0))",
             "expect": "{'recall': 1.0, 'mrr': 1.0, 'ndcg': 1.0}", "hidden": True},
        ],
        "answer": r"""**What each metric is for:**
- **Recall@k** is the first-stage metric. It asks whether the reranker or generator ever gets to see the right passage. Typical $k$ is 100 or more before a cross-encoder, and 5-20 for what goes into the LLM context.
- **MRR** cares only about the first hit. It fits QA and navigational queries with one answer.
- **nDCG** handles graded relevance and position. The example shows MRR = 1 coexisting with nDCG = 0.13 when the best document is missed.

**Conventions differ, so state them:**
- Gain: $2^{rel}-1$ (Burges) or linear $rel$ (TREC).
- Whether MRR has a cutoff.
- Recall normalized by $|\text{rel}|$ or by $\min(k, |\text{rel}|)$.

**Pitfalls:**
- Unjudged documents count as non-relevant. That biases against new systems whose results were never pooled for judging; fix it with re-judging or condensed lists.
- Aggregate per query, then compare systems with a paired bootstrap or test over queries.

**Why a dual encoder:** query and document are encoded independently, so document vectors can be precomputed into an ANN index. A cross-encoder is more accurate but costs one forward pass per (query, document) pair, so it only reranks the top-k.""",
    },
    {
        "id": "sys-als-step",
        "type": "code",
        "track": "systems",
        "concept": "Retrieval & recommenders",
        "title": "ALS user update: explicit and implicit feedback",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""One half-step of alternating least squares for matrix factorization: hold the item factors `V` fixed and solve each user's factor in closed form.

```python
als_user_step(R, V, lam, implicit=False, alpha=40.0) -> U   # (n_users, f)
```

`V`: `(n_items, f)`. Regularization is a plain $\lambda\lVert u\rVert^2$ (not scaled by the number of ratings).

- **Explicit** (`implicit=False`): `R` is `(n_users, n_items)` with `np.nan` for unobserved entries.
  $u = \arg\min_u \sum_{i \in \Omega_u} (r_{ui} - u^\top v_i)^2 + \lambda\lVert u\rVert^2 = (V_\Omega^\top V_\Omega + \lambda I)^{-1} V_\Omega^\top r_\Omega$.
  A user with no observations gets the zero vector.
- **Implicit** (Hu, Koren & Volinsky 2008): `R` holds non-negative interaction counts, where 0 means no interaction. Preference $p_{ui} = \mathbb 1[r_{ui} > 0]$, confidence $c_{ui} = 1 + \alpha r_{ui}$, and the sum runs over **all** items:
  $u = (V^\top C_u V + \lambda I)^{-1} V^\top C_u\, p_u$.

**Example**
```
nan = np.nan
V = [[1,0],[0,1],[1,1]]
als_user_step([[5,nan,3],[nan,nan,nan],[1,4,nan]], V, 1.0)
  -> [[2.6, 0.2], [0, 0], [0.5, 2.0]]
als_user_step([[2,0,1],[0,0,0],[0,3,0]], V, 0.5, implicit=True, alpha=2.0)
  -> [[0.923077, 0.051282], [0, 0], [-0.345679, 0.864198]]
```""",
        "starter": "def als_user_step(R, V, lam, implicit=False, alpha=40.0):\n    import numpy as np\n    pass\n",
        "solution": r"""def als_user_step(R, V, lam, implicit=False, alpha=40.0):
    import numpy as np
    R = np.asarray(R, float)
    V = np.asarray(V, float)
    n_users, f = R.shape[0], V.shape[1]
    U = np.zeros((n_users, f))
    I = np.eye(f)
    if not implicit:
        for u in range(n_users):
            obs = ~np.isnan(R[u])
            if not obs.any():
                continue
            Vo = V[obs]
            U[u] = np.linalg.solve(Vo.T @ Vo + lam * I, Vo.T @ R[u, obs])
    else:
        VtV = V.T @ V                      # shared across users
        for u in range(n_users):
            c = 1.0 + alpha * R[u]
            p = (R[u] > 0).astype(float)
            # V^T C_u V = V^T V + V^T (C_u - I) V ; (C_u - I) is nonzero only on observed items
            A = VtV + (V.T * (c - 1.0)) @ V + lam * I
            U[u] = np.linalg.solve(A, (V.T * c) @ p)
    return U
""",
        "tests": [
            {"call": "als_user_step([[5, np.nan, 3], [np.nan, np.nan, np.nan], [1, 4, np.nan]], [[1,0],[0,1],[1,1]], 1.0)", "expect": "[[2.6, 0.2], [0.0, 0.0], [0.5, 2.0]]"},
            {"call": "als_user_step([[2,0,1],[0,0,0],[0,3,0]], [[1,0],[0,1],[1,1]], 0.5, implicit=True, alpha=2.0)",
             "expect": "[[12/13, 2/39], [0.0, 0.0], [-28/81, 70/81]]"},
            {"call": "(lambda r: (lambda R, V: (R, V, als_user_step(R, V, 0.3)))(np.where(r.random((6, 10)) < 0.5, r.integers(1, 6, (6, 10)).astype(float), np.nan), r.normal(size=(10, 3))))(np.random.default_rng(0))",
             "check": "all(np.allclose(out[1][~np.isnan(out[0][u])].T @ (out[1][~np.isnan(out[0][u])] @ out[2][u] - out[0][u][~np.isnan(out[0][u])]) + 0.3 * out[2][u], 0, atol=1e-8) for u in range(6))", "hidden": True},
            {"call": "(lambda r: (lambda R, V: (R, V, als_user_step(R, V, 0.1, implicit=True, alpha=5.0)))(r.poisson(0.5, size=(5, 12)).astype(float), r.normal(size=(12, 4))))(np.random.default_rng(1))",
             "check": "all(np.allclose(np.linalg.solve(out[1].T @ np.diag(1 + 5.0 * out[0][u]) @ out[1] + 0.1 * np.eye(4), out[1].T @ np.diag(1 + 5.0 * out[0][u]) @ (out[0][u] > 0)), out[2][u]) for u in range(5))", "hidden": True},
            {"call": "als_user_step([[5.0, 5.0]], [[1.0], [1.0]], 1e6)", "check": "np.shape(out) == (1, 1) and 0 < out[0][0] < 1e-4", "hidden": True},
        ],
        "answer": r"""With $V$ fixed, each user's problem is ridge regression, so the update is exact. Alternating users and items decreases the objective monotonically. Users are independent, so the step parallelizes trivially.

**Cost:**
- Explicit: $O(|\Omega_u| f^2 + f^3)$ per user.
- Implicit: the sum runs over every item, which naively costs $O(n_{\text{items}} f^2)$ per user. The Hu-Koren-Volinsky trick is $V^\top C_u V = V^\top V + V^\top (C_u - I) V$. Compute $V^\top V$ once; $C_u - I$ is nonzero only on the user's $n_u$ interacted items, so each user costs $O(n_u f^2 + f^3)$. That makes implicit ALS feasible on dense "all items" objectives.

**Why the implicit model:** a missing click is not a negative. Treating unobserved items as weak negatives with confidence 1, and observed ones with $1 + \alpha r$, separates preference from confidence.

**Practical notes:**
- ALS-WR scales $\lambda$ by $n_u$.
- Folding in a new user at serving time is exactly this step with $V$ fixed.
- Compared with SGD, ALS has no learning rate and handles the dense implicit matrix. SGD is easier with side features and non-squared losses.
- Predictions are unbounded; they are scores, not probabilities.""",
    },
    {
        "id": "sys-two-tower-logq",
        "type": "code",
        "track": "systems",
        "concept": "Retrieval & recommenders",
        "title": "Two-tower in-batch softmax with logQ correction",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement the training loss of a two-tower retrieval model with in-batch negatives and sampling-bias (logQ) correction.

```python
in_batch_softmax_loss(U, V, log_q=None, tau=1.0) -> float
```

- `U`: `(B, d)` query/user-tower outputs. `V`: `(B, d)` item-tower outputs. Row `i` of `V` is the positive for row `i` of `U`; the other `B-1` items in the batch are its negatives.
- Logits: $L_{ij} = \dfrac{u_i \cdot v_j}{\tau} - \log q_j$, where $\log q_j$ is the log-probability that item `j` gets sampled into a batch. Drop the correction when `log_q is None`.
- Loss $= \frac{1}{B}\sum_i -\log \mathrm{softmax}(L_{i,:})_i$. It must be numerically stable for large logits.

**Example**
```
I2 = [[1,0],[0,1]]
in_batch_softmax_loss(I2, I2)                            ->  0.313262   # log(1 + e^-1)
in_batch_softmax_loss(I2, I2, log_q=np.log([0.9, 0.1]))  ->  0.750606
in_batch_softmax_loss(I2, I2, tau=0.5)                   ->  0.126928
```""",
        "starter": "def in_batch_softmax_loss(U, V, log_q=None, tau=1.0):\n    import numpy as np\n    pass\n",
        "solution": r"""def in_batch_softmax_loss(U, V, log_q=None, tau=1.0):
    import numpy as np
    U = np.asarray(U, float)
    V = np.asarray(V, float)
    L = U @ V.T / tau
    if log_q is not None:
        L = L - np.asarray(log_q, float)[None, :]
    m = L.max(axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(L - m).sum(axis=1))
    return float(np.mean(lse - np.diag(L)))
""",
        "tests": [
            {"call": "in_batch_softmax_loss([[1,0],[0,1]], [[1,0],[0,1]])", "expect": "math.log(1 + math.exp(-1))"},
            {"call": "in_batch_softmax_loss([[1,0],[0,1]], [[1,0],[0,1]], log_q=np.log([0.9, 0.1]))", "expect": "0.7506061756967337"},
            {"call": "in_batch_softmax_loss([[1,0],[0,1]], [[1,0],[0,1]], tau=0.5)", "expect": "math.log(1 + math.exp(-2))", "hidden": True},
            {"call": "in_batch_softmax_loss(np.array([[1000., 0], [0, 1000.]]), np.eye(2))", "expect": "0.0", "tol": 1e-9, "hidden": True},
            {"call": "(lambda r: (lambda U, V: (in_batch_softmax_loss(U, V), in_batch_softmax_loss(U, V, log_q=np.full(6, -3.0))))(r.normal(size=(6, 4)), r.normal(size=(6, 4))))(np.random.default_rng(0))",
             "check": "abs(out[0] - out[1]) < 1e-9", "hidden": True},
            {"call": "(lambda r: (lambda U, V, lq: (in_batch_softmax_loss(U, V, lq, 0.2), U, V, lq))(r.normal(size=(5, 3)), r.normal(size=(5, 3)), np.log(r.dirichlet(np.ones(5)))))(np.random.default_rng(2))",
             "check": "abs(out[0] - np.mean([-np.log(np.exp(out[1][i] @ out[2][i] / 0.2 - out[3][i]) / np.exp(out[1][i] @ out[2].T / 0.2 - out[3]).sum()) for i in range(5)])) < 1e-9", "hidden": True},
        ],
        "answer": r"""**Why logQ:** in-batch negatives are not uniform. An item appears as a negative in proportion to its frequency $q_j$ in the training stream. Sampled softmax approximates the full softmax only if each sampled logit is corrected by $-\log q_j$ (importance correction). Without it, the optimum is $s(x,y) \approx \log p(y\mid x) - \log q_y$, so the model systematically under-scores popular items. With the correction, $s$ estimates $\log p(y\mid x)$ up to a constant. This is Yi et al. (RecSys 2019). They estimate $q$ online by hashing items and tracking the average gap $\delta$ between occurrences, giving $q \approx 1/\delta$.

**Practical points:**
- Mask duplicate items in a batch; otherwise a positive also appears as its own negative.
- Temperature matters a lot with normalized embeddings (typical $\tau$ around 0.05 to 0.1).
- Add uniformly sampled corpus negatives ("mixed negative sampling") so tail items appear as negatives at all.
- Cost is $O(B^2 d)$ per batch, so bigger batches give more negatives for free.
- Serving: item embeddings go into an ANN index. The correction is training-only.

The same loss is CLIP/DPR-style InfoNCE; the logQ term is what distinguishes the recsys version.""",
    },
    {
        "id": "sys-ope-estimators",
        "type": "code",
        "track": "systems",
        "concept": "Retrieval & recommenders",
        "title": "Off-policy evaluation from logs: IPS, SNIPS, doubly robust",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Estimate how a new recommendation policy would perform, using only logs collected under the old (logging) policy.

```python
ope_estimates(actions, rewards, logging_probs, target_probs, reward_hat=None)
    -> {"ips": float, "snips": float, "dr": float | None, "ess": float}
```

- `n` logged rounds. `actions[i]` is the action shown, `rewards[i]` the observed reward, `logging_probs[i]` $= \pi_0(a_i \mid x_i) > 0$ the logged propensity.
- `target_probs`: `(n, K)`, the new policy's action probabilities $\pi(\cdot \mid x_i)$ in each logged context.
- `reward_hat`: optional `(n, K)` reward-model predictions $\hat r(x_i, a)$.
- Importance weight $w_i = \pi(a_i \mid x_i) / \pi_0(a_i \mid x_i)$.
  - `ips` $= \frac1n\sum_i w_i r_i$
  - `snips` $= \sum_i w_i r_i / \sum_i w_i$ (0.0 if $\sum w = 0$)
  - `dr` $= \frac1n\sum_i \Big[\sum_a \pi(a \mid x_i)\,\hat r(x_i, a) + w_i\big(r_i - \hat r(x_i, a_i)\big)\Big]$, or `None` without `reward_hat`
  - `ess` $= (\sum w)^2 / \sum w^2$ (0.0 if all weights are 0)

**Example** (the old policy showed action 0 with probability 0.8; the new one prefers action 1)
```
ope_estimates([0, 1, 1, 0], [1, 0, 1, 0], [0.8, 0.2, 0.2, 0.8], [[0.2, 0.8]] * 4, [[0.5, 0.5]] * 4)
-> {"ips": 1.0625, "snips": 0.5, "dr": 0.5, "ess": 2.249}
```
Weights are `[0.25, 4, 4, 0.25]`. IPS exceeds 1 for a 0/1 reward, which shows its variance; SNIPS stays in range.""",
        "starter": "def ope_estimates(actions, rewards, logging_probs, target_probs, reward_hat=None):\n    import numpy as np\n    pass\n",
        "solution": r"""def ope_estimates(actions, rewards, logging_probs, target_probs, reward_hat=None):
    import numpy as np
    a = np.asarray(actions, dtype=int)
    r = np.asarray(rewards, dtype=float)
    p0 = np.asarray(logging_probs, dtype=float)
    P = np.asarray(target_probs, dtype=float)
    rows = np.arange(len(a))
    w = P[rows, a] / p0
    ips = float(np.mean(w * r))
    sw = float(w.sum())
    snips = float((w * r).sum() / sw) if sw > 0 else 0.0
    ess = float(sw ** 2 / (w ** 2).sum()) if sw > 0 else 0.0
    dr = None
    if reward_hat is not None:
        Rh = np.asarray(reward_hat, dtype=float)
        dm = (P * Rh).sum(axis=1)                     # model's estimate of the new policy's reward
        dr = float(np.mean(dm + w * (r - Rh[rows, a])))
    return {"ips": ips, "snips": snips, "dr": dr, "ess": ess}
""",
        "tests": [
            {"call": "ope_estimates([0, 1, 1, 0], [1, 0, 1, 0], [0.8, 0.2, 0.2, 0.8], [[0.2, 0.8]] * 4, [[0.5, 0.5]] * 4)",
             "expect": "{'ips': 1.0625, 'snips': 0.5, 'dr': 0.5, 'ess': 72.25 / 32.125}"},
            {"call": "ope_estimates([0, 1, 2], [1.0, 0.0, 2.0], [0.5, 0.3, 0.2], [[0.5, 0.3, 0.2]] * 3)", "expect": "{'ips': 1.0, 'snips': 1.0, 'dr': None, 'ess': 3.0}"},
            {"call": "ope_estimates([1, 1, 0], [1.0, 0.0, 1.0], [0.5, 0.5, 0.5], [[1.0, 0.0]] * 3, [[0.9, 0.2]] * 3)",
             "expect": "{'ips': 2/3, 'snips': 1.0, 'dr': (0.9 + 0.9 + 0.9 + 2 * (1 - 0.9)) / 3, 'ess': 1.0}", "hidden": True},
            {"call": "ope_estimates([1, 0], [1.0, 1.0], [0.5, 0.5], [[1.0, 0.0], [0.0, 1.0]])", "expect": "{'ips': 0.0, 'snips': 0.0, 'dr': None, 'ess': 0.0}", "hidden": True},
            {"call": "(lambda r, n: (lambda A: ope_estimates(A, (r.random(n) < np.array([0.2, 0.5, 0.9])[A]).astype(float), np.full(n, 1/3), np.tile([0.7, 0.2, 0.1], (n, 1)), np.tile([0.5, 0.5, 0.5], (n, 1))))(r.integers(0, 3, n)))(np.random.default_rng(0), 200000)",
             "check": "abs(out['ips'] - 0.33) < 0.01 and abs(out['snips'] - 0.33) < 0.01 and abs(out['dr'] - 0.33) < 0.01 and 0.58 * 200000 < out['ess'] < 0.66 * 200000", "hidden": True},
            {"call": "(lambda r, n: (lambda A, Pi: (ope_estimates(A, np.array([1.0, 0.0, 0.5, 0.0])[A], np.full(n, 0.25), Pi, np.tile([1.0, 0.0, 0.5, 0.0], (n, 1)))['dr'], float((Pi @ np.array([1.0, 0.0, 0.5, 0.0])).mean())))(r.integers(0, 4, n), r.dirichlet(np.ones(4), n)))(np.random.default_rng(1), 50)",
             "check": "abs(out[0] - out[1]) < 1e-12", "hidden": True},
        ],
        "answer": r"""**Why it works.** $E_{a\sim\pi_0}[w\,r] = \sum_a \pi_0(a)\frac{\pi(a)}{\pi_0(a)}\,r(a) = E_{a\sim\pi}[r]$, so IPS is unbiased whenever $\pi_0 > 0$ wherever $\pi > 0$ (support). Its variance grows with $E[w^2]$: one action the old policy rarely showed, but the new one loves, dominates the estimate. ESS $=(\sum w)^2/\sum w^2$ is the diagnostic. In the example 4 logs carry the information of about 2.25.

**SNIPS** divides by $\sum w$ (whose expectation is $n$). It is slightly biased but bounded by the reward range and far less noisy. It is the usual default.

**Doubly robust** (Dudík, Langford & Li 2011) uses the reward model as a baseline and importance-weights only its residual. It is unbiased if the propensities are right, low-variance if the model is good, and consistent if *either* is correct.

**Practice**
- Log propensities at serving time. Without them none of this works.
- Keep a little exploration (epsilon-greedy or randomized slots) so that $\pi_0 > 0$ on actions a new policy might pick.
- Clip weights at a cap $M$ (trading bias for variance).
- For slates and rankings, full-slate weights explode; use position-based or pseudo-inverse estimators.
- Validate OPE against a few online A/B results before trusting it for launch decisions.""",
        "source": "https://arxiv.org/abs/1103.4601",
        "links": [{"label": "Doubly Robust Policy Evaluation (arXiv)", "url": "https://arxiv.org/abs/1103.4601"}],
    },
    {
        "id": "sys-ltr-objectives",
        "type": "recall",
        "track": "systems",
        "concept": "Retrieval & recommenders",
        "title": "Pointwise vs pairwise vs listwise ranking; why LambdaRank works",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Compare pointwise, pairwise and listwise learning-to-rank objectives. Why can't you just run gradient descent on nDCG? Why does LambdaRank multiply the RankNet pair gradient by $|\Delta\mathrm{nDCG}|$? Which objective would you use at each stage of a retrieval + ranking stack?""",
        "answer": r"""**Pointwise.** Regress or classify each item's relevance or click (MSE or cross-entropy). It is simple and gives *calibrated* scores, but it spends capacity on absolute values and treats an error at rank 50 like one at rank 1.

**Pairwise (RankNet).** Model $P(i \succ j) = \sigma(s_i - s_j)$ and minimize cross-entropy over preference pairs. It learns relative order, but every misordered pair costs the same wherever it sits in the list.

**Why not nDCG directly.** IR metrics depend on scores only through the sorted order. They are piecewise constant in the scores, so their gradient is zero almost everywhere and undefined at ties.

**LambdaRank.** Skip the loss and define the gradient. For a pair with $\mathrm{rel}_i > \mathrm{rel}_j$,
$$\lambda_{ij} = \frac{-\sigma}{1 + e^{\sigma(s_i - s_j)}}\,\bigl|\Delta\mathrm{nDCG}_{ij}\bigr|,$$
where $|\Delta\mathrm{nDCG}_{ij}|$ is the metric change from swapping $i$ and $j$ in the current ranking. Pairs whose swap matters at the top get large gradients, and pairs deep in the list barely move. Empirically this optimizes nDCG. LambdaMART, which fits these lambdas with gradient-boosted trees (Burges 2010), remains a strong ranking baseline.

**Listwise.** ListNet (cross-entropy between softmaxed labels and scores), ListMLE (Plackett-Luce likelihood), and the softmax over one positive plus negatives. The last is the in-batch or sampled softmax used to train two-tower retrievers.

**In a stack**
- Retrieval: softmax or contrastive (listwise) training for recall.
- Ranking: either pointwise multi-task heads (when calibrated probabilities are needed for blending or ad auctions) or lambda-style losses (when only order matters).

Click labels are position-biased. Unbiased LTR reweights by examination propensity.""",
        "key_points": [
            "pointwise: per-item regression/classification, calibrated but ignores relative order and position",
            "pairwise (RankNet): sigmoid of score difference on preference pairs; all pairs weighted equally",
            "nDCG is piecewise constant in the scores (depends only on the sort), so it has no useful gradient",
            "LambdaRank scales each pair's RankNet gradient by |delta nDCG| from swapping the pair, focusing on top positions; LambdaMART = boosted trees on these lambdas",
            "listwise: ListNet/ListMLE/softmax over a positive and negatives (two-tower retrieval); pointwise when calibration matters; debias position-biased clicks",
        ],
        "source": "https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/",
        "links": [{"label": "Burges 2010, RankNet to LambdaMART (MSR)", "url": "https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/"}],
    },
    # ================================================================== Distributed training comms
    {
        "id": "sys-allreduce-time",
        "type": "code",
        "track": "systems",
        "concept": "Distributed training comms",
        "title": "Ring vs tree all-reduce: alpha-beta time model",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Each of `p` GPUs holds an `n_bytes` gradient buffer; after an all-reduce every GPU holds the sum. A point-to-point message of $m$ bytes costs $\alpha + m/\text{bw}$ seconds. Links are full-duplex and all can be busy at once.

```python
allreduce_time(n_bytes, p, bw, alpha) -> {"ring": float, "tree": float, "best": "ring" | "tree"}
```

- **Ring:** reduce-scatter ($p-1$ steps), then all-gather ($p-1$ steps). In every step each GPU sends one chunk of $n/p$ bytes to its neighbour, all simultaneously:
  $T_{\text{ring}} = 2(p-1)\left(\alpha + \dfrac{n}{p\cdot \text{bw}}\right)$
- **Tree** (non-pipelined binary tree): reduce the full buffer up a tree of depth $\lceil \log_2 p\rceil$, then broadcast it back down:
  $T_{\text{tree}} = 2\lceil \log_2 p\rceil\left(\alpha + \dfrac{n}{\text{bw}}\right)$
- `best` is `"ring"` if $T_{\text{ring}} \le T_{\text{tree}}$, else `"tree"`. For `p == 1` return `0.0` for both and `"ring"`.

**Example**
```
allreduce_time(1e9, 8, 1e10, 1e-5)   ->  {"ring": 0.17514, "tree": 0.60006, "best": "ring"}
allreduce_time(1e3, 64, 1e10, 5e-6)  ->  {"ring": 6.302e-4, "tree": 6.12e-5, "best": "tree"}
```""",
        "starter": "def allreduce_time(n_bytes, p, bw, alpha):\n    import numpy as np\n    pass\n",
        "solution": r"""def allreduce_time(n_bytes, p, bw, alpha):
    import math
    if p <= 1:
        return {"ring": 0.0, "tree": 0.0, "best": "ring"}
    ring = 2 * (p - 1) * (alpha + n_bytes / (p * bw))
    tree = 2 * math.ceil(math.log2(p)) * (alpha + n_bytes / bw)
    return {"ring": ring, "tree": tree, "best": "ring" if ring <= tree else "tree"}
""",
        "tests": [
            {"call": "allreduce_time(1e9, 8, 1e10, 1e-5)", "expect": "{'ring': 0.17514, 'tree': 0.60006, 'best': 'ring'}", "tol": 1e-9},
            {"call": "allreduce_time(1e3, 64, 1e10, 5e-6)", "expect": "{'ring': 0.000630196875, 'tree': 6.12e-05, 'best': 'tree'}", "tol": 1e-12},
            {"call": "allreduce_time(5e8, 1, 1e10, 1e-5)", "expect": "{'ring': 0.0, 'tree': 0.0, 'best': 'ring'}", "hidden": True},
            {"call": "allreduce_time(1e6, 6, 1e10, 1e-5)", "expect": "{'ring': 0.0002666666666666667, 'tree': 0.00066, 'best': 'ring'}", "tol": 1e-12, "hidden": True},
            {"call": "allreduce_time(1e9, 1024, 1e10, 0.0)['ring']", "expect": "2 * 1023 / 1024 * 0.1", "tol": 1e-12, "hidden": True},
        ],
        "answer": r"""**Ring is bandwidth-optimal.** Each GPU sends and receives $2\frac{p-1}{p}n$ bytes, which matches the lower bound for all-reduce. So the bandwidth term $\approx 2n/\text{bw}$ is essentially independent of $p$. The latency term grows linearly in $p$, though. For small messages or very large $p$, $\alpha$ dominates and tree-shaped algorithms win with $O(\log p)$ latency.

**Worked example:** 7B bf16 gradients ($n = 14$ GB) on 8 GPUs with 50 GB/s per direction. Each GPU moves $2\cdot\frac78\cdot 14 = 24.5$ GB, so the all-reduce takes about 0.49 s per step, tending to $2n/\text{bw} = 0.56$ s as $p$ grows. Unless forward plus backward takes well over that, you need overlap (bucketing), fewer all-reduces (gradient accumulation) or compression.

**In practice:**
- NCCL implements ring and pipelined double-binary-tree algorithms and picks per message size and topology.
- Large clusters use hierarchical schemes: an NVLink reduce inside the node, then a ring or tree across nodes.
- `nccl-tests` reports *bus bandwidth* $=$ algbw $\cdot 2(p-1)/p$ for all-reduce, so numbers are comparable to link speed.

**Connections:**
- Ring all-reduce = reduce-scatter + all-gather, which is exactly what ZeRO/FSDP use separately: reduce-scatter gradients, all-gather parameters.
- Gradient bucketing exists to amortize $\alpha$ and overlap communication with backward.
- Compression (fp8/1-bit gradients, PowerSGD) attacks the $n/\text{bw}$ term.""",
    },
    {
        "id": "sys-ddp-buckets",
        "type": "code",
        "track": "systems",
        "concept": "Distributed training comms",
        "title": "DDP gradient bucketing: overlapping backward with all-reduce",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Simulate data-parallel gradient bucketing and compute how much communication is left exposed after backward.

```python
ddp_overlap(sizes, bwd_times, cap, bw, alpha) -> dict
```

- The model has layers `0..L-1` in forward order. `sizes[i]` is layer `i`'s gradient size in bytes and `bwd_times[i]` is the time its backward takes.
- Backward runs layers `L-1, L-2, ..., 0` back to back from `t = 0`. Layer `i`'s gradient is ready when its backward finishes.
- **Bucketing** (as in PyTorch DDP): walk the layers in backward order, appending each to the current bucket. As soon as the bucket's total size `>= cap`, close it (the layer that crossed the cap stays in it) and start a new one. Close any final partial bucket at the end.
- **Communication:** one all-reduce at a time, in bucket order, on a single stream that overlaps with compute. A bucket starts at `max(ready time of its last-added layer, end of previous bucket)` and takes `alpha + bucket_size / bw`.

Return `{"buckets": [[layer ids in backward order], ...], "backward_end": float, "step_end": float, "exposed_comm": step_end - backward_end}`, where `step_end` is when the last all-reduce ends.

**Example**
```
ddp_overlap([4,4,4,4], [1,1,1,1], cap=8, bw=4, alpha=0)
  -> {"buckets": [[3,2],[1,0]], "backward_end": 4.0, "step_end": 6.0, "exposed_comm": 2.0}
ddp_overlap([4,4,4,4], [1,1,1,1], cap=16, bw=4, alpha=0)     # one bucket: no overlap
  -> {"buckets": [[3,2,1,0]], "backward_end": 4.0, "step_end": 8.0, "exposed_comm": 4.0}
```""",
        "starter": "def ddp_overlap(sizes, bwd_times, cap, bw, alpha):\n    import numpy as np\n    pass\n",
        "solution": r"""def ddp_overlap(sizes, bwd_times, cap, bw, alpha):
    L = len(sizes)
    t, ready = 0.0, {}
    for i in range(L - 1, -1, -1):
        t += bwd_times[i]
        ready[i] = t
    backward_end = t
    buckets, cur, cur_size = [], [], 0
    for i in range(L - 1, -1, -1):
        cur.append(i)
        cur_size += sizes[i]
        if cur_size >= cap:
            buckets.append(cur)
            cur, cur_size = [], 0
    if cur:
        buckets.append(cur)
    end = 0.0
    for b in buckets:
        start = max(ready[b[-1]], end)
        end = start + alpha + sum(sizes[j] for j in b) / bw
    return {"buckets": buckets, "backward_end": backward_end, "step_end": end,
            "exposed_comm": end - backward_end}
""",
        "tests": [
            {"call": "ddp_overlap([4,4,4,4], [1,1,1,1], 8, 4, 0.0)", "expect": "{'buckets': [[3, 2], [1, 0]], 'backward_end': 4.0, 'step_end': 6.0, 'exposed_comm': 2.0}"},
            {"call": "ddp_overlap([4,4,4,4], [1,1,1,1], 16, 4, 0.0)", "expect": "{'buckets': [[3, 2, 1, 0]], 'backward_end': 4.0, 'step_end': 8.0, 'exposed_comm': 4.0}"},
            {"call": "ddp_overlap([4,4,4,4], [1,1,1,1], 1, 4, 0.5)", "expect": "{'buckets': [[3], [2], [1], [0]], 'backward_end': 4.0, 'step_end': 7.0, 'exposed_comm': 3.0}", "hidden": True},
            {"call": "ddp_overlap([10, 2, 3, 30, 1], [0.5, 1.0, 2.0, 1.0, 0.25], 12, 10, 0.1)", "expect": "{'buckets': [[4, 3], [2, 1, 0]], 'backward_end': 4.75, 'step_end': 6.35, 'exposed_comm': 1.6}", "hidden": True},
            {"call": "ddp_overlap([100], [2.0], 50, 10, 1.0)", "expect": "{'buckets': [[0]], 'backward_end': 2.0, 'step_end': 13.0, 'exposed_comm': 11.0}", "hidden": True},
        ],
        "answer": r"""**The tension:**
- One all-reduce per parameter pays $\alpha$ (latency plus kernel launch) thousands of times.
- One giant bucket cannot start until backward ends, so nothing overlaps.

Buckets of roughly 25 MB (PyTorch's default `bucket_cap_mb`) let early-ready gradients, from the *last* layers, communicate while earlier layers are still computing backward.

**Two lower bounds:**
- step end $\ge$ backward end + the last bucket's transfer. That bucket is ready only when backward finishes, so it can never overlap. This is why the final bucket (the first layers, often the large embedding) dominates exposed time.
- step end $\ge$ the first bucket's ready time + the total communication time.

PyTorch also makes the first bucket small (1 MB) so communication starts early.

**Real-system details:**
- DDP assigns parameters to buckets in roughly reverse registration order, then rebuilds buckets after the first iteration from the order gradients were actually ready.
- With gradient accumulation, `no_sync()` skips the all-reduce on micro-steps.
- Unused parameters need `find_unused_parameters` or the reducer hangs.
- FSDP extends the same idea: prefetch the next layer's all-gather during the current layer's compute, and reduce-scatter gradients as they become ready.

If the exposed communication is still large, the job is bandwidth-bound: use larger per-GPU batches, gradient compression, or fewer, larger data-parallel replicas (more TP/PP).""",
    },
    # ================================================================== Experiment statistics
    {
        "id": "sys-ab-ztest",
        "type": "code",
        "track": "systems",
        "concept": "Experiment statistics",
        "title": "A/B test: two-proportion z-test and sample size",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement two functions:

```python
two_prop_ztest(x1, n1, x2, n2) -> (z, p_value)
sample_size_per_arm(p0, mde, alpha=0.05, power=0.8) -> int
```

- **z-test:** control has `x1` successes out of `n1`, treatment has `x2` out of `n2`. Pooled $\hat p = \frac{x_1 + x_2}{n_1 + n_2}$, and
  $z = \dfrac{x_2/n_2 - x_1/n_1}{\sqrt{\hat p(1-\hat p)(1/n_1 + 1/n_2)}}$, with two-sided $p = 2(1 - \Phi(|z|))$. If the standard error is 0, return `(0.0, 1.0)`.
- **Sample size:** absolute MDE $\delta$ (so $p_1 = p_0 + \delta$; $\delta$ may be negative), two-sided level $\alpha$:
  $n = \left\lceil \dfrac{(z_{1-\alpha/2} + z_{\text{power}})^2\,\big(p_0(1-p_0) + p_1(1-p_1)\big)}{\delta^2} \right\rceil$
- Use `math.erfc` for $\Phi$ and `statistics.NormalDist().inv_cdf` for the quantiles.

**Example**
```
two_prop_ztest(200, 2000, 250, 2000)  ->  (2.50196, 0.012351)
sample_size_per_arm(0.10, 0.01)        ->  14749
```""",
        "starter": "def two_prop_ztest(x1, n1, x2, n2):\n    import math\n    pass\n\n\ndef sample_size_per_arm(p0, mde, alpha=0.05, power=0.8):\n    import math\n    from statistics import NormalDist\n    pass\n",
        "solution": r"""def two_prop_ztest(x1, n1, x2, n2):
    import math
    p1, p2 = x1 / n1, x2 / n2
    p = (x1 + x2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0, 1.0
    z = (p2 - p1) / se
    return z, math.erfc(abs(z) / math.sqrt(2))


def sample_size_per_arm(p0, mde, alpha=0.05, power=0.8):
    import math
    from statistics import NormalDist
    p1 = p0 + mde
    za = NormalDist().inv_cdf(1 - alpha / 2)
    zb = NormalDist().inv_cdf(power)
    return math.ceil((za + zb) ** 2 * (p0 * (1 - p0) + p1 * (1 - p1)) / mde ** 2)
""",
        "tests": [
            {"call": "two_prop_ztest(200, 2000, 250, 2000)", "expect": "(2.501955416802671, 0.012350947711191431)"},
            {"call": "sample_size_per_arm(0.10, 0.01)", "expect": "14749"},
            {"call": "two_prop_ztest(30, 100, 20, 100)", "expect": "(-1.6329931618554518, 0.1024704348597495)", "hidden": True},
            {"call": "two_prop_ztest(0, 50, 0, 50)", "expect": "(0.0, 1.0)", "hidden": True},
            {"call": "sample_size_per_arm(0.5, 0.05, power=0.9)", "expect": "2091", "hidden": True},
            {"call": "sample_size_per_arm(0.2, -0.02)", "expect": "6036", "hidden": True},
            {"call": "sample_size_per_arm(0.05, 0.005, alpha=0.01)", "expect": "46471", "hidden": True},
        ],
        "answer": r"""**Rule of thumb:** with $\alpha=0.05$ and power 0.8, $(1.96+0.84)^2 \approx 7.85$, so $n \approx 16\,\sigma^2/\delta^2$ per arm. Halving the MDE quadruples $n$, and small base rates make relative MDEs expensive. Example: detecting 5.0% to 5.5% needs about 31,200 users per arm. A 1% *relative* lift (5.00% to 5.05%) needs 100x more, about 3.1M per arm.

**Which standard error:** use the pooled SE for the test, because $H_0$ says $p_1 = p_2$. Use the unpooled SE for the confidence interval of the difference.

**Pitfalls that come up in interviews:**
- **Randomization unit ≠ analysis unit.** If you randomize users but compute CTR over page views, observations are correlated. Use the delta method or a cluster-robust/bootstrap-by-user SE; otherwise false positives inflate.
- **Sample ratio mismatch.** A chi-square test on assignment counts should come before reading any metric; SRM signals a broken pipeline (bot filtering, redirects).
- Peeking, many metrics, novelty/primacy effects, and interference between units (marketplaces, social graphs) all break the test's assumptions.
- **Variance reduction:** CUPED or regression on pre-period covariates often cuts the needed $n$ substantially.""",
    },
    {
        "id": "sys-paired-bootstrap",
        "type": "code",
        "track": "systems",
        "concept": "Experiment statistics",
        "title": "Paired bootstrap test for two models on one eval set",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Two models were scored on the same `n` eval items. Is A really better than B?

```python
paired_bootstrap(a, b, B=10000, seed=0) -> {"delta": float, "ci": (lo, hi), "p": float}
```

`a`, `b`: aligned per-item scores (for example 0/1 correctness). Follow this exact procedure:

1. `d = a - b` per item, and `delta = mean(d)`.
2. `rng = np.random.default_rng(seed)`, then `idx = rng.integers(0, n, size=(B, n))`.
3. `bs = d[idx].mean(axis=1)` gives the bootstrap replicates of delta.
4. `ci = np.quantile(bs, [0.025, 0.975])`, returned as a tuple of floats.
5. Two-sided p-value by the shift method (null-centred bootstrap): `p = mean(|bs - delta| >= |delta| - 1e-12)`.

**Example**
```
a = [1,1,0,1,1,1,0,1,1,1,0,1,1,1,1,0,1,1,1,1]   # 0.80
b = [1,0,0,1,0,1,0,1,1,0,0,1,1,0,1,0,1,1,1,1]   # 0.60
paired_bootstrap(a, b)  ->  {"delta": 0.2, "ci": (0.05, 0.4), "p": 0.0424}
```""",
        "starter": "def paired_bootstrap(a, b, B=10000, seed=0):\n    import numpy as np\n    pass\n",
        "solution": r"""def paired_bootstrap(a, b, B=10000, seed=0):
    import numpy as np
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    delta = float(d.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    bs = d[idx].mean(axis=1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    p = float(np.mean(np.abs(bs - delta) >= abs(delta) - 1e-12))
    return {"delta": delta, "ci": (float(lo), float(hi)), "p": p}
""",
        "tests": [
            {"call": "paired_bootstrap([1,1,0,1,1,1,0,1,1,1,0,1,1,1,1,0,1,1,1,1], [1,0,0,1,0,1,0,1,1,0,0,1,1,0,1,0,1,1,1,1])", "expect": "{'delta': 0.2, 'ci': (0.05, 0.4), 'p': 0.0424}"},
            {"call": "paired_bootstrap([1,0,1,1], [1,0,1,1])", "expect": "{'delta': 0.0, 'ci': (0.0, 0.0), 'p': 1.0}"},
            {"call": "paired_bootstrap([1,1,0,1,1,1,0,1,1,1,0,1,1,1,1,0,1,1,1,1], [1,0,0,1,0,1,0,1,1,0,0,1,1,0,1,0,1,1,1,1], B=2000, seed=1)", "expect": "{'delta': 0.2, 'ci': (0.05, 0.4), 'p': 0.0465}", "hidden": True},
            {"call": "(lambda r: (lambda t: paired_bootstrap(np.where(r.random(500) < 0.9, t, ~t).astype(int), np.where(r.random(500) < 0.87, t, ~t).astype(int)))(r.random(500) < 0.7))(np.random.default_rng(7))",
             "expect": "{'delta': 0.014, 'ci': (-0.026, 0.054), 'p': 0.5283}", "hidden": True},
        ],
        "answer": r"""**Why pair:** $\mathrm{Var}(\bar a - \bar b) = \frac{1}{n}\left(\mathrm{Var}(a) + \mathrm{Var}(b) - 2\,\mathrm{Cov}(a,b)\right)$. Two models' errors are strongly correlated through item difficulty, so the covariance term makes the paired interval much tighter than two separate CIs. "The CIs overlap" does not mean "not significant".

**The shift method:** bootstrap replicates centred at $\hat\delta$ approximate the sampling distribution of $\hat\delta - \delta$. Under $H_0: \delta = 0$ the statistic would be distributed as $\delta^* - \hat\delta$, so $p = P(|\delta^* - \hat\delta| \ge |\hat\delta|)$. Berg-Kirkpatrick et al. (2012) use the one-sided version, $P(\delta^* > 2\hat\delta)$. The p-value's resolution is $1/B$.

**Practice:**
- Resample the independent unit (problem, document, conversation). If several questions share a passage, use a cluster bootstrap.
- With 0/1 outcomes, McNemar is the exact analogue.
- This captures **eval-set sampling** variance only. Training-seed variance is separate, and both matter. For sampled decoding, average several samples per item first, or bootstrap over samples too.
- Many comparisons (tasks × models) need FDR control.""",
    },
    {
        "id": "sys-mcnemar",
        "type": "code",
        "track": "systems",
        "concept": "Experiment statistics",
        "title": "McNemar's test on paired classifier outcomes",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Compare two classifiers evaluated on the same items.

```python
mcnemar(correct_a, correct_b) -> {"b": int, "c": int, "stat": float, "p_chi2": float, "p_exact": float}
```

`correct_a`, `correct_b`: boolean or 0/1 arrays saying whether model A or model B got each item right.

- `b` = #(A right, B wrong) and `c` = #(A wrong, B right). These are the discordant pairs.
- Continuity-corrected statistic: $\text{stat} = \max(|b-c| - 1, 0)^2/(b+c)$, with `p_chi2` $= P(\chi^2_1 \ge \text{stat}) = \mathrm{erfc}(\sqrt{\text{stat}/2})$.
- Exact test: under $H_0$ each discordant pair is a fair coin flip, so `p_exact` $= \min\!\left(1,\ 2\sum_{i=0}^{\min(b,c)} \binom{b+c}{i} 2^{-(b+c)}\right)$.
- If `b + c == 0`, return stat `0.0` and both p-values `1.0`.

**Example** (1000 items: 30 where only A is right, 15 where only B is right, 955 concordant)
```
mcnemar([1]*30 + [0]*15 + [1]*900 + [0]*55,
        [0]*30 + [1]*15 + [1]*900 + [0]*55)
  -> {"b": 30, "c": 15, "stat": 4.35556, "p_chi2": 0.036888, "p_exact": 0.035698}
```""",
        "starter": "def mcnemar(correct_a, correct_b):\n    import math\n    import numpy as np\n    pass\n",
        "solution": r"""def mcnemar(correct_a, correct_b):
    import math
    import numpy as np
    A = np.asarray(correct_a, bool)
    Bm = np.asarray(correct_b, bool)
    b = int(np.sum(A & ~Bm))
    c = int(np.sum(~A & Bm))
    n = b + c
    if n == 0:
        return {"b": 0, "c": 0, "stat": 0.0, "p_chi2": 1.0, "p_exact": 1.0}
    stat = max(abs(b - c) - 1, 0) ** 2 / n
    p_chi2 = math.erfc(math.sqrt(stat / 2))
    p_exact = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
    return {"b": b, "c": c, "stat": stat, "p_chi2": p_chi2, "p_exact": p_exact}
""",
        "tests": [
            {"call": "mcnemar([1]*30 + [0]*15 + [1]*900 + [0]*55, [0]*30 + [1]*15 + [1]*900 + [0]*55)",
             "expect": "{'b': 30, 'c': 15, 'stat': 196/45, 'p_chi2': 0.03688842570704986, 'p_exact': 0.035697803555194696}"},
            {"call": "mcnemar([1,1,1,0], [0,0,0,0])", "expect": "{'b': 3, 'c': 0, 'stat': 4/3, 'p_chi2': 0.24821307898992356, 'p_exact': 0.25}"},
            {"call": "mcnemar([1,0], [0,1])", "expect": "{'b': 1, 'c': 1, 'stat': 0.0, 'p_chi2': 1.0, 'p_exact': 1.0}", "hidden": True},
            {"call": "mcnemar([True, False, True], [True, False, True])", "expect": "{'b': 0, 'c': 0, 'stat': 0.0, 'p_chi2': 1.0, 'p_exact': 1.0}", "hidden": True},
            {"call": "mcnemar([1]*3000 + [0]*2900, [0]*3000 + [1]*2900)", "expect": "{'b': 3000, 'c': 2900, 'stat': 1.6611864406779662, 'p_chi2': 0.19744320914308985, 'p_exact': 0.1974390248435765}", "hidden": True},
        ],
        "answer": r"""**Only discordant pairs carry information.** The accuracy difference is $(b-c)/n$; concordant items cancel. Under $H_0$ (equal accuracy), $b \sim \mathrm{Bin}(b+c, \tfrac12)$, so McNemar is a sign test on the disagreements. The $\chi^2$ approximation is fine once $b + c \gtrsim 25$; below that, use the exact binomial.

**The example's lesson:** a 1.5-point accuracy gap on 1000 items is significant here only because the models disagree on 45 items. If they disagreed on 300 items with the same net gap of 15, $\text{stat} = 14^2/300 = 0.65$, which is nowhere near significant. Always report the disagreement count, not only the two accuracies.

Dietterich (1998) recommended McNemar (and 5x2cv) over resampled t-tests, which have inflated type-I error, when you can afford only one train/test run.

**Limitations:**
- It tests one fixed test set and ignores training randomness (seeds, data order).
- It assumes items are independent, which fails when many questions share a passage.
- For graded scores use a paired bootstrap or permutation test instead.""",
    },
    {
        "id": "sys-benjamini-hochberg",
        "type": "code",
        "track": "systems",
        "concept": "Experiment statistics",
        "title": "Benjamini-Hochberg FDR control with adjusted p-values",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement the Benjamini-Hochberg step-up procedure.

```python
benjamini_hochberg(pvals, q=0.05) -> (reject, p_adj)
```

- `reject`: list of bools in input order. `p_adj`: NumPy array of BH-adjusted p-values in input order.
- Sort ascending, $p_{(1)} \le \dots \le p_{(m)}$ (stable for ties). Let $k^* = \max\{k : p_{(k)} \le kq/m\}$ and reject the $k^*$ smallest (none if no such $k$ exists).
- Adjusted values: $\tilde p_{(i)} = \min_{j \ge i} \min\!\left(1,\ \frac{m\,p_{(j)}}{j}\right)$. Rejecting iff $\tilde p \le q$ is equivalent to the step-up rule.

**Example**
```
benjamini_hochberg([0.01, 0.039, 0.03, 0.005, 0.2])
  -> ([True, True, True, True, False], array([0.025, 0.04875, 0.04875, 0.025, 0.2]))
```
Step-up: the sorted p-value at rank 4 (0.039) passes $\le 4q/m = 0.04$, so every smaller p-value is rejected as well, whatever its own comparison.""",
        "starter": "def benjamini_hochberg(pvals, q=0.05):\n    import numpy as np\n    pass\n",
        "solution": r"""def benjamini_hochberg(pvals, q=0.05):
    import numpy as np
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    ranked = p[order] * m / np.arange(1, m + 1)
    adj_sorted = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1.0)
    adj = np.empty(m)
    adj[order] = adj_sorted
    return (adj <= q).tolist(), adj
""",
        "tests": [
            {"call": "benjamini_hochberg([0.01, 0.039, 0.03, 0.005, 0.2])", "expect": "([True, True, True, True, False], [0.025, 0.04875, 0.04875, 0.025, 0.2])"},
            {"call": "benjamini_hochberg([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])",
             "expect": "([True, True] + [False] * 8, [0.01, 0.04, 0.084, 0.084, 0.084, 0.1, 0.074 * 10 / 7, 0.216, 0.216, 0.216])"},
            {"call": "benjamini_hochberg([0.3, 0.6, 0.9])", "expect": "([False, False, False], [0.9, 0.9, 0.9])", "hidden": True},
            {"call": "benjamini_hochberg([0.02, 0.021, 0.022, 0.024])", "expect": "([True, True, True, True], [0.024, 0.024, 0.024, 0.024])", "hidden": True},
            {"call": "benjamini_hochberg([0.08, 0.5, 0.012, 0.03], q=0.1)", "expect": "([False, False, True, True], [0.32 / 3, 0.5, 0.048, 0.06])", "hidden": True},
            {"call": "benjamini_hochberg([0.04])", "expect": "([True], [0.04])", "hidden": True},
        ],
        "answer": r"""**FDR vs FWER:**
- FDR $= E[V/\max(R,1)]$, the expected fraction of false discoveries among rejections.
- BH controls FDR at $q\,m_0/m \le q$ under independence or positive regression dependence (PRDS).
- For arbitrary dependence, Benjamini-Yekutieli divides $q$ by $\sum_{i=1}^m 1/i$.
- Bonferroni ($\alpha/m$) and Holm control the family-wise error rate: much stricter, so they lose power when many hypotheses are real.

**Step-up vs step-down:** BH scans from the largest p-value down and stops at the first pass. In the hidden case `[0.02, 0.021, 0.022, 0.024]` all four are rejected even though each alone fails Bonferroni ($0.0125$). The cumulative min from the top makes adjusted p-values monotone in rank.

**Where it shows up in ML:** many benchmark tasks per model comparison, many metrics × segments in an A/B test, many features or neurons screened (probing, SAE latents), many hyperparameter configs. Cost is $O(m \log m)$.

**Caveat:** FDR control says nothing about *which* rejections are false. Pre-registering a primary metric is still the cleanest fix.""",
    },
    {
        "id": "sys-peeking",
        "type": "recall",
        "track": "systems",
        "concept": "Experiment statistics",
        "title": "Peeking at A/B tests and sequential testing",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""An engineer checks an A/B dashboard every day and ships the first day the p-value dips below 0.05. Why is the false-positive rate far above 5%, and how do you run a test that can be monitored continuously?""",
        "answer": r"""**Why it inflates.** Under $H_0$, the running z-statistic behaves like a normalized random walk in the sample size. Each look is another chance to cross $\pm 1.96$, and by the law of the iterated logarithm it eventually crosses any fixed boundary with probability 1. With 5 equally spaced looks the type-I error is about 14%; with 10 looks, about 19%. Stopping at a crossing also inflates the estimated effect, because you stop at random highs (winner's curse).

**Fixes.**
1. **Fixed horizon.** Pre-register the sample size from a power analysis and decide once. The dashboard can show numbers; nobody acts on them early.
2. **Group sequential designs with alpha spending.**
   - Pocock: a constant boundary at every look.
   - O'Brien-Fleming: very strict early, with the final boundary close to 1.96.
   - Lan-DeMets spending functions allow unplanned look times.
3. **Always-valid inference.** Mixture SPRT or confidence sequences give p-values and intervals that are valid at *any* stopping time. The price is wider intervals at a fixed $n$. Continuous-monitoring platforms use these.
4. **Bayesian stopping rules** do not automatically control the frequentist error rate under optional stopping. Simulate their operating characteristics before relying on them.

**Hygiene.** Check for sample ratio mismatch first, run whole weeks to cover weekly seasonality, and expect novelty effects to fade before trusting an early win.""",
        "key_points": [
            "under H0 the test statistic is a random walk; repeated looks give repeated chances to cross the threshold, so type-I error grows (about 14% with 5 looks, toward 1 with unlimited looks)",
            "early stopping at a crossing also inflates the estimated effect size",
            "fixed-horizon design with sample size from a pre-registered power analysis",
            "group sequential designs with alpha spending (Pocock, O'Brien-Fleming, Lan-DeMets)",
            "always-valid methods (mixture SPRT, confidence sequences) permit continuous monitoring",
        ],
    },
    {
        "id": "sys-multiple-comparisons-seeds",
        "type": "recall",
        "track": "systems",
        "concept": "Experiment statistics",
        "title": "Multiple comparisons and seed variance in ML claims",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""You compared two fine-tuning methods on 30 benchmark tasks. 3 tasks show $p < 0.05$ in favour of the new method, and the headline +1.2-point average gain comes from one training seed per method. What do you conclude, and how should the comparison be run and reported?""",
        "answer": r"""**Multiple comparisons.** With 30 tests at $\alpha = 0.05$, you expect about 1.5 false positives even if nothing changed, so 3 significant tasks is weak evidence.
- Correct for it: Holm (which dominates Bonferroni's $\alpha/m$) for family-wise error, or Benjamini-Hochberg for FDR.
- Better still, pre-declare the primary endpoint (for example the macro-average over the suite) and treat per-task results as exploratory.

**Seeds.** Training randomness (initialization, data order, dropout) often moves fine-tuning results by as much as the claimed gain. Dodge et al. (2020) showed large seed variance on small GLUE tasks from initialization and data order alone.
- Run at least 3-5 seeds per method.
- Report mean ± std or a CI.
- Test across seeds: Welch's t-test, or pair runs by seed and data order.
- Never report the best seed. The max of $k$ runs is biased upward by about $\sigma\,E[\max_k Z]$, which is $0.85\sigma$ for $k=3$ and $1.16\sigma$ for $k=5$.

**Two variance sources add:**
- *eval-set sampling variance*, handled with item-level paired tests or a bootstrap;
- *training variance*, handled with seeds.
A proper analysis nests both: bootstrap over items within seeds, or a mixed model.

**Report:** effect size with CI, the number of seeds and tasks, every task including the losses, and the minimum detectable effect. Tuning the new method's hyperparameters harder than the baseline's is a further common bias.""",
        "key_points": [
            "30 tests at alpha 0.05 give about 1.5 expected false positives, so 3 hits is weak evidence",
            "correct with Holm/Bonferroni (FWER) or Benjamini-Hochberg (FDR), or pre-register one primary metric",
            "seed variance can match the claimed gain: run 3-5+ seeds, report mean and CI, test across seeds",
            "picking the best of k seeds is biased upward",
            "separate eval-set sampling variance (bootstrap over items) from training variance (seeds); both add",
        ],
    },
    {
        "id": "sys-invent-cuped",
        "type": "intuition",
        "track": "systems",
        "concept": "Experiment statistics",
        "title": "Invent CUPED variance reduction",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Your A/B test on revenue per user needs 8 weeks to detect a 1% change, because revenue varies enormously across users. You also have each user's revenue from the 4 weeks before the experiment. Without biasing the treatment-effect estimate, how can you use that history to shrink the required sample size, and by how much?""",
        "answer": r"""**CUPED** (Deng, Xu, Kohavi & Walker, WSDM 2013, developed on Microsoft's experimentation platform). Let $X$ be the pre-experiment covariate (last month's revenue) and analyse

$$Y_{cv} = Y - \theta\,(X - \bar X), \qquad \theta = \frac{\mathrm{Cov}(X, Y)}{\mathrm{Var}(X)}$$

with $\theta$ pooled across both arms.

**Unbiased.** $X$ was measured before randomization, so its distribution is identical in both arms. The adjustment therefore has the same expectation in treatment and control, and the expected difference in means is unchanged.

**Variance.** At the optimal $\theta$, $\mathrm{Var}(Y_{cv}) = \mathrm{Var}(Y)\,(1-\rho^2)$ with $\rho = \mathrm{corr}(X, Y)$. Required $n$ scales with variance, so $\rho = 0.7$ needs only 51% of the users ($1 - 0.49$), roughly halving the run time.

This is the control-variates idea, equivalent to regression adjustment (ANCOVA).

**Extensions.**
- Use several covariates.
- Use an ML prediction of $Y$ from pre-period features as $X$ (CUPAC). Anything works as long as treatment cannot affect it.
- Users with no history get $X = 0$ plus an indicator variable.

**Pitfall.** Never adjust for a covariate measured after assignment. If treatment can move it, the adjustment absorbs part of the true effect and biases it.""",
        "key_points": [
            "use the pre-period metric X: Y_cv = Y - theta (X - mean X) with theta = Cov(X,Y)/Var(X)",
            "unbiased because X is pre-treatment, hence identically distributed across arms by randomization",
            "variance shrinks by a factor (1 - rho^2), so required sample size shrinks by the same factor",
            "equivalent to control variates / regression adjustment; extends to multiple covariates or ML predictions (CUPAC)",
            "covariates must be unaffected by treatment",
        ],
    },
    {
        "id": "sys-delta-method-ratio",
        "type": "math",
        "track": "systems",
        "concept": "Experiment statistics",
        "title": "Delta method for ratio metrics (CTR under user randomization)",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""An A/B test randomizes **users**, but the metric is click-through rate per arm: total clicks / total page views. An analyst uses the binomial variance $\hat p(1-\hat p)/N_{\text{views}}$.

Explain why that is wrong, and derive the correct large-sample variance of the arm-level CTR with the delta method, writing $X_i$ for user $i$'s clicks and $Y_i$ for user $i$'s views. When is the naive formula fine, and what are the alternatives?""",
        "answer": r"""**Why naive fails.** The independent unit is the user, not the page view. Views from one user share that user's click propensity, so they are positively correlated. The binomial formula treats $N_{\text{views}}$ correlated trials as independent, so it understates the variance. The test then rejects far more often than $\alpha$.

**Set-up.** Per-user pairs $(X_i, Y_i)$ are i.i.d. across the $n$ users. Arm CTR $= \sum X_i / \sum Y_i = \bar X/\bar Y = f(\bar X, \bar Y)$ with $f(x,y) = x/y$.

**Delta method.** Linearize $f$ at $(\mu_X, \mu_Y)$: $\nabla f = (1/\mu_Y,\ -\mu_X/\mu_Y^2)$. Then
$$\mathrm{Var}\!\left(\frac{\bar X}{\bar Y}\right) \approx \frac{1}{n\,\mu_Y^2}\left(\sigma_X^2 - 2R\,\sigma_{XY} + R^2\sigma_Y^2\right),\qquad R = \frac{\mu_X}{\mu_Y},$$
using per-user variances and covariance, with sample moments plugged in. Equivalently it is $\mathrm{Var}(X - RY)/(n\mu_Y^2)$: the variance of each user's "residual clicks" after removing what the overall CTR predicts from their views.

**The treatment effect.** Arms are independent, so $\mathrm{Var}(\widehat{\mathrm{CTR}}_T - \widehat{\mathrm{CTR}}_C)$ is the sum of the two variances. Relative lift needs one more delta-method step for the ratio of the two arms.

**When naive is fine.** When every user contributes exactly one view ($Y_i \equiv 1$, so the formula reduces to the binomial), or when the analysis unit equals the randomization unit.

**Alternatives**
- A bootstrap that resamples *users*: correct, but costly at scale.
- The per-user average CTR: a different estimand, which weights light users equally.
- Cluster-robust regression.

The delta method is the cheap, exact-enough default (Deng, Knoblich & Lu 2018), and it composes with CUPED.""",
        "key_points": [
            "randomization unit (user) differs from analysis unit (page view); views within a user are correlated, so the binomial variance is too small",
            "write CTR as a ratio of per-user means X-bar / Y-bar, with (X_i, Y_i) i.i.d. over users",
            "delta method: Var ~ (sigma_X^2 - 2R sigma_XY + R^2 sigma_Y^2) / (n mu_Y^2) with R = mu_X / mu_Y",
            "equivalently the variance of the linearized per-user residual X - R*Y, divided by n mu_Y^2",
            "naive formula is fine only when each user contributes one view; alternatives are a user-level bootstrap or cluster-robust SEs",
        ],
        "source": "https://arxiv.org/abs/1803.06336",
        "links": [{"label": "Deng et al. 2018, delta method (arXiv)", "url": "https://arxiv.org/abs/1803.06336"}],
    },
    {
        "id": "sys-puzzle-srm",
        "type": "puzzle",
        "track": "systems",
        "concept": "Experiment statistics",
        "title": "Sample ratio mismatch check",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""An experiment configured as a 50/50 split reports 50,600 users in control and 49,400 in treatment. Compute the chi-square goodness-of-fit statistic for sample ratio mismatch (1 degree of freedom).""",
        "final_answer": "14.4",
        "accept": ["14.40"],
        "answer_tol": 0.05,
        "answer": r"""Expected count is 50,000 per arm.

$$\chi^2 = \frac{600^2}{50{,}000} + \frac{600^2}{50{,}000} = 7.2 + 7.2 = \mathbf{14.4},$$

which gives $p = \mathrm{erfc}(\sqrt{14.4/2}) \approx 1.5\times10^{-4}$.

A 50.6/49.4 split looks harmless, but with 100k users it is a 3.8-sigma deviation. Microsoft's experimentation platform flags SRM at $p < 0.0005$ (conservative, because every experiment is checked), so this one fails.

**What to do.** Do not read any metric until the cause is found. An SRM means the arms no longer contain comparable users. Typical causes:
- a variant that crashes or redirects, so users drop out of logging;
- bot filtering that reacts to the treatment;
- assignment or ID bugs;
- uneven ramp-up;
- joins that drop rows in one arm.

Bias from SRM can easily exceed the effect you are measuring.""",
        "source": "https://www.microsoft.com/en-us/research/articles/diagnosing-sample-ratio-mismatch-in-a-b-testing/",
        "links": [{"label": "Microsoft ExP: diagnosing SRM", "url": "https://www.microsoft.com/en-us/research/articles/diagnosing-sample-ratio-mismatch-in-a-b-testing/"}],
    },
    {
        "id": "sys-eval-error-bars",
        "type": "code",
        "track": "systems",
        "concept": "Experiment statistics",
        "title": "Eval error bars: clustered and paired standard errors",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Put honest error bars on an LLM eval score, following the CLT / clustered / paired recipe used for model evals.

```python
eval_error_bars(a, b=None, clusters=None) -> {"mean": float, "se": float, "ci95": (lo, hi)}
```

- `a`: per-question scores of model A (e.g. 0/1), length $n \ge 2$. If `b` is given (model B on the **same** questions), analyse the paired differences $s_i = a_i - b_i$; otherwise $s_i = a_i$.
- `clusters`: optional list of hashable labels, one per question. Questions with the same label share a source (for example several questions about one passage).
- Let $u_i = s_i - \bar s$.
  - CLT: $\mathrm{SE}^2 = \dfrac{\sum_i u_i^2}{n(n-1)}$.
  - Clustered: $\mathrm{SE}^2 = \dfrac{\sum_i u_i^2}{n(n-1)} + \dfrac{1}{n^2}\displaystyle\sum_c \sum_{i \ne j \in c} u_i u_j$.
- `ci95` $= \bar s \pm 1.96\,\mathrm{SE}$. Return Python floats.

**Example**
```
eval_error_bars([1, 0, 1, 1])                         -> mean 0.75, se 0.25,   ci95 (0.26, 1.24)
eval_error_bars([1, 1, 0, 0], clusters=[0, 0, 1, 1])  -> mean 0.5,  se 0.3819
eval_error_bars([1, 1, 0, 1, 0], b=[1, 0, 0, 1, 1])   -> mean 0.0,  se 0.3162   # paired
```
In the second case the unclustered SE would be 0.2887: correct answers come in passage-sized clumps, so there is less independent evidence than $n$ suggests.""",
        "starter": "def eval_error_bars(a, b=None, clusters=None):\n    import numpy as np\n    pass\n",
        "solution": r"""def eval_error_bars(a, b=None, clusters=None):
    import numpy as np
    s = np.asarray(a, dtype=float)
    if b is not None:
        s = s - np.asarray(b, dtype=float)
    n = len(s)
    mean = float(s.mean())
    u = s - mean
    var = float((u ** 2).sum()) / (n * (n - 1))
    if clusters is not None:
        sums, sq = {}, {}
        for ui, c in zip(u, clusters):
            sums[c] = sums.get(c, 0.0) + ui
            sq[c] = sq.get(c, 0.0) + ui * ui
        # sum over i != j in a cluster = (sum u)^2 - sum u^2
        var += sum(sums[c] ** 2 - sq[c] for c in sums) / n ** 2
    se = float(np.sqrt(var))
    return {"mean": mean, "se": se, "ci95": (mean - 1.96 * se, mean + 1.96 * se)}
""",
        "tests": [
            {"call": "eval_error_bars([1, 0, 1, 1])", "expect": "{'mean': 0.75, 'se': 0.25, 'ci95': (0.26, 1.24)}"},
            {"call": "eval_error_bars([1, 1, 0, 0], clusters=[0, 0, 1, 1])", "expect": "{'mean': 0.5, 'se': math.sqrt(1/12 + 1/16), 'ci95': (0.5 - 1.96 * math.sqrt(1/12 + 1/16), 0.5 + 1.96 * math.sqrt(1/12 + 1/16))}"},
            {"call": "eval_error_bars([1, 1, 0, 1, 0], b=[1, 0, 0, 1, 1])", "expect": "{'mean': 0.0, 'se': math.sqrt(0.1), 'ci95': (-1.96 * math.sqrt(0.1), 1.96 * math.sqrt(0.1))}"},
            {"call": "(lambda r: (lambda s: (eval_error_bars(s)['se'], eval_error_bars(s, clusters=list(range(60)))['se']))(r.integers(0, 2, 60)))(np.random.default_rng(0))",
             "check": "abs(out[0] - out[1]) < 1e-12", "hidden": True},
            {"call": "(lambda r: (lambda s, c: (eval_error_bars(s, clusters=c)['se'], math.sqrt(np.sum((s - s.mean()) ** 2) / (len(s) * (len(s) - 1)) + sum((s[i] - s.mean()) * (s[j] - s.mean()) for i in range(len(s)) for j in range(len(s)) if i != j and c[i] == c[j]) / len(s) ** 2)))(r.integers(0, 2, 80).astype(float), r.integers(0, 12, 80).tolist()))(np.random.default_rng(1))",
             "check": "abs(out[0] - out[1]) < 1e-12", "hidden": True},
            {"call": "(lambda r: (lambda a, b, c: (eval_error_bars(a, b=b, clusters=c), (lambda d: (d.mean(), math.sqrt(np.sum((d - d.mean()) ** 2) / (len(d) * (len(d) - 1)) + sum((d[i] - d.mean()) * (d[j] - d.mean()) for i in range(len(d)) for j in range(len(d)) if i != j and c[i] == c[j]) / len(d) ** 2)))(a - b)))(r.integers(0, 2, 50).astype(float), r.integers(0, 2, 50).astype(float), [f'p{k // 5}' for k in range(50)]))(np.random.default_rng(2))",
             "check": "abs(out[0]['mean'] - out[1][0]) < 1e-12 and abs(out[0]['se'] - out[1][1]) < 1e-12", "hidden": True},
            {"call": "eval_error_bars([1, 1, 1, 0, 0, 0], clusters=['x', 'x', 'x', 'y', 'y', 'y'])['se'] / eval_error_bars([1, 1, 1, 0, 0, 0])['se']",
             "expect": "math.sqrt((1.5 / 30 + 3.0 / 36) / (1.5 / 30))", "hidden": True},
        ],
        "answer": r"""**Clustering.** Questions about the same passage succeed or fail together. With $m$ questions per cluster and intra-cluster correlation $\rho$, the variance inflates by the design effect $1 + (m-1)\rho$. Miller (2024) reports clustered SEs more than 3x the naive ones on DROP. Resample or count *clusters*, not questions.

**Pairing.** $\mathrm{Var}(\bar a - \bar b) = (\mathrm{Var}\,a + \mathrm{Var}\,b - 2\,\mathrm{Cov}(a,b))/n$. Two models' per-question scores are positively correlated through question difficulty, so the paired SE is much smaller than $\sqrt{\mathrm{SE}_A^2 + \mathrm{SE}_B^2}$. Always compare models on question-level differences.

**Other variance levers**
- Average $K$ samples per question, or use the probability of the correct answer, to remove within-question sampling noise.
- Power analysis: $n \approx (z_{\alpha/2} + z_\beta)^2\,\omega^2/\delta^2$, where $\omega^2$ is the variance of the paired differences. It tells you whether an eval can resolve a 1-2 point gap at all.

**Limits.** These are large-sample formulas. With few clusters (fewer than about 30-50) or very few questions, the CLT intervals are too narrow, so use a cluster bootstrap or a $t$ correction. They cover question sampling only, not training-seed or prompt-format variance.""",
        "source": "https://arxiv.org/abs/2411.00640",
        "links": [{"label": "Adding Error Bars to Evals (arXiv)", "url": "https://arxiv.org/abs/2411.00640"}],
    },
    {
        "id": "sys-puzzle-design-effect",
        "type": "puzzle",
        "track": "systems",
        "concept": "Experiment statistics",
        "title": "Effective sample size of a clustered eval",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""A reading-comprehension eval has 2,000 questions: 400 passages with 5 questions each. Per-question correctness has an intra-cluster correlation of $\rho = 0.25$ within a passage. Using the design effect $1 + (m-1)\rho$, what is the **effective number of independent questions**?""",
        "final_answer": "1000",
        "accept": ["1,000", "1000 questions"],
        "answer_tol": 0.5,
        "answer": r"""Design effect $= 1 + (5-1)\times 0.25 = 2$, so $n_{\text{eff}} = 2000/2 = \mathbf{1000}$.

The standard error is $\sqrt 2 \approx 1.41\times$ the naive value. At 70% accuracy the naive SE is 1.0 point; the honest one is 1.45 points, so a 95% CI is about $\pm 2.8$ points rather than $\pm 2.0$.

Two consequences:
- Writing more questions per passage has diminishing returns. As $m \to \infty$, $n_{\text{eff}} \to 400/\rho = 1600$ at most: you are limited by the number of passages.
- To compare two models, pair by question *and* cluster by passage.""",
        "source": "https://arxiv.org/abs/2411.00640",
    },
    # ================================================================== Load balancing & reliability
    {
        "id": "sys-p2c-routing",
        "type": "code",
        "track": "systems",
        "concept": "Load balancing & reliability",
        "title": "Power-of-d-choices routing with finishing jobs",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Simulate power-of-d-choices load balancing. The random choices are given to you, so the result is deterministic.

```python
route_jobs(n_servers, jobs) -> list[int]
```

- `jobs`: list of `(t_arrive, duration, picks)` sorted by `t_arrive`. `picks` holds the `d` servers already sampled for that job (`d = len(picks)`; duplicates allowed).
- Load of server `s` at time `t` = the number of jobs previously routed to `s` with `t_arrive + duration > t`. A job ending exactly at `t` has already left.
- Route each job to the pick with the smallest load (ties: the one earliest in `picks`). Return the chosen server for every job.

**Example**
```
route_jobs(3, [(0,5,[0,1]), (1,5,[0,1]), (2,1,[1,2]), (3,5,[0,2]), (6,1,[0,1]), (6,1,[1,0])])
  -> [0, 1, 2, 2, 0, 1]
```
At t=3 server 2's job (2 to 3) has ended, so server 2 has load 0. At t=6 servers 0 and 1 both have load 0, so the tie goes to the first pick. The next job then sees server 0 busy.

Constraints: up to $10^4$ jobs. Durations may be `math.inf` (balls into bins).""",
        "starter": "def route_jobs(n_servers, jobs):\n    import numpy as np\n    pass\n",
        "solution": r"""def route_jobs(n_servers, jobs):
    import heapq
    active = [[] for _ in range(n_servers)]   # per-server min-heap of end times
    out = []
    for t, dur, picks in jobs:
        best, best_load = None, None
        for s in picks:
            h = active[s]
            while h and h[0] <= t:
                heapq.heappop(h)
            if best is None or len(h) < best_load:
                best, best_load = s, len(h)
        heapq.heappush(active[best], t + dur)
        out.append(best)
    return out
""",
        "tests": [
            {"call": "route_jobs(3, [(0,5,[0,1]), (1,5,[0,1]), (2,1,[1,2]), (3,5,[0,2]), (6,1,[0,1]), (6,1,[1,0])])", "expect": "[0, 1, 2, 2, 0, 1]"},
            {"call": "route_jobs(2, [(0, 1, [1]), (0, 1, [1]), (0.5, 1, [0, 1])])", "expect": "[1, 1, 0]"},
            {"call": "route_jobs(1000, [(0.0, math.inf, p[:1]) for p in np.random.default_rng(1).integers(0, 1000, size=(1000, 2)).tolist()])",
             "check": "max(Counter(out).values()) == 5", "hidden": True},
            {"call": "route_jobs(1000, [(0.0, math.inf, p) for p in np.random.default_rng(1).integers(0, 1000, size=(1000, 2)).tolist()])",
             "check": "max(Counter(out).values()) == 3", "hidden": True},
            {"call": "route_jobs(2, [(0, 2, [0, 1]), (1, 2, [0, 1]), (2, 2, [1, 0]), (2, 2, [1, 0])])", "expect": "[0, 1, 0, 1]", "hidden": True},
        ],
        "answer": r"""**Theory:** with $n$ balls into $n$ bins, uniform random placement gives max load $\approx \frac{\ln n}{\ln \ln n}$. Taking the least loaded of $d \ge 2$ random bins gives $\frac{\ln\ln n}{\ln d} + O(1)$ (Azar, Broder, Karlin & Upfal). That is an exponential improvement, and almost all of it comes from going $d = 1 \to 2$; the hidden test shows 5 vs 3. In the queueing ("supermarket") model the fraction of queues with at least $i$ jobs falls from $\lambda^i$ to $\lambda^{(d^i-1)/(d-1)}$, a doubly exponential tail.

**Why not join-the-shortest-queue?** JSQ needs fresh global state. With stale load reports, every router sends to the same "least loaded" server (herding). Sampling $d$ random servers caps how many routers can pile onto one. Envoy's least-request balancer uses exactly this P2C idea.

**LLM-serving specifics:**
- Requests vary wildly in size. Use outstanding tokens or KV-cache occupancy as the load, not request count.
- Weight servers by capacity when they are heterogeneous.
- Prefix-cache affinity fights balance. Consistent hashing with bounded loads, or routing on cache hit until load exceeds $(1+\epsilon)\times$ average, trades locality for tail latency.""",
    },
    {
        "id": "sys-token-bucket",
        "type": "code",
        "track": "systems",
        "concept": "Load balancing & reliability",
        "title": "Token-bucket rate limiter",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Simulate a token-bucket rate limiter.

```python
token_bucket(capacity, rate, requests) -> list[bool]
```

- The bucket holds at most `capacity` tokens and refills continuously at `rate` tokens per second. It is full at the first request.
- `requests`: list of `(t, cost)` with non-decreasing `t`. For each request, refill first: `tokens = min(capacity, tokens + rate * (t - t_prev))`. Then, if `tokens >= cost - 1e-9` (the slack absorbs float error), admit the request and subtract `cost`; otherwise reject it.
- Rejected requests consume nothing, and nothing is queued.

**Example**
```
token_bucket(2, 1.0, [(0,1),(0,1),(0,1),(0.5,1),(1.0,1),(1.0,1),(3.0,1)])
  -> [True, True, False, False, True, False, True]
```
A burst of 2 passes at t=0. At t=0.5 only 0.5 tokens are available. At t=1 there is exactly 1 token. By t=3 the bucket has refilled to the cap of 2.""",
        "starter": "def token_bucket(capacity, rate, requests):\n    import numpy as np\n    pass\n",
        "solution": r"""def token_bucket(capacity, rate, requests):
    tokens = float(capacity)
    last = None
    out = []
    for t, cost in requests:
        if last is not None:
            tokens = min(capacity, tokens + rate * (t - last))
        last = t
        if tokens >= cost - 1e-9:
            tokens -= cost
            out.append(True)
        else:
            out.append(False)
    return out
""",
        "tests": [
            {"call": "token_bucket(2, 1.0, [(0,1),(0,1),(0,1),(0.5,1),(1.0,1),(1.0,1),(3.0,1)])", "expect": "[True, True, False, False, True, False, True]"},
            {"call": "token_bucket(10, 2.0, [(0,5),(0,5),(0,1),(1,3),(1.5,2),(10,11),(10,10)])", "expect": "[True, True, False, False, True, False, True]"},
            {"call": "token_bucket(1, 0.1, [(i * 1.0, 1) for i in range(25)])", "expect": "[i % 10 == 0 for i in range(25)]", "hidden": True},
            {"call": "token_bucket(5, 100.0, [(0, 6), (100, 6), (100, 5)])", "expect": "[False, False, True]", "hidden": True},
            {"call": "token_bucket(1, 10.0, [(i * 0.01, 1) for i in range(31)])", "expect": "[i % 10 == 0 for i in range(31)]", "hidden": True},
            {"call": "token_bucket(3, 1.0, [])", "expect": "[]", "hidden": True},
        ],
        "answer": r"""A token bucket enforces a long-run rate $r$ while allowing bursts up to the capacity $b$. Over any window of length $T$, at most $b + rT$ cost is admitted. The equivalent GCRA formulation stores a single "theoretical arrival time" per key, which is why Redis limiters are one key plus an atomic Lua script (or `INCR` with expiry for fixed windows).

**Alternatives:**
- **Fixed-window counters** let up to $2\times$ the limit through across a window boundary.
- **Sliding-window logs** are exact but cost $O(\text{requests})$ memory.
- **Sliding-window counters** interpolate two fixed windows.
- **A leaky bucket used as a queue** smooths output instead of rejecting, at the cost of added latency.

**Distributed concerns:**
- Make the read-refill-decrement atomic. A race lets concurrent requests both see enough tokens.
- Use the server's clock (Redis `TIME`), not each client's.
- Sharding per key avoids hot spots.

**LLM APIs** limit both requests per minute and tokens per minute. Output length is unknown at admission, so reserve an estimate (for example `max_tokens`) and reconcile afterwards. Return `Retry-After` $= (\text{cost} - \text{tokens})/r$ so clients back off precisely instead of hammering.""",
    },
    {
        "id": "sys-circuit-breaker",
        "type": "code",
        "track": "systems",
        "concept": "Load balancing & reliability",
        "title": "Circuit breaker with exponential open-state backoff",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Simulate a circuit breaker with states `"closed"`, `"open"` and `"half_open"`.

```python
circuit_breaker(calls, threshold, base_cooldown, max_cooldown) -> list[(result, state_after)]
```

`calls`: list of `(t, ok)` sorted by `t`, where `ok` is what the downstream *would* return if called. Start closed, with consecutive failures 0 and trips 0. For each call:

1. If the breaker is open and `t >= opened_at + cooldown`, move to half_open.
2. If it is still open, the result is `"rejected"` and the downstream is not called.
3. Otherwise the call goes through:
   - **Success:** state becomes closed; reset consecutive failures and trips to 0. Result `"ok"`.
   - **Failure in half_open:** trip.
   - **Failure in closed:** failures += 1, and trip if `failures >= threshold`.
   - **Tripping** means: trips += 1, state = open, `opened_at = t`, failures = 0, `cooldown = min(base_cooldown * 2**(trips-1), max_cooldown)`.
   - Any failure returns `"fail"`.

Return `(result, state after the call)` for every call.

**Example** (`threshold=3, base=10, max=40`)
```
calls = [(0,False),(1,False),(2,False),(5,True),(12,False),(20,True),(32,True),(33,False)]
  -> [("fail","closed"),("fail","closed"),("fail","open"),("rejected","open"),
      ("fail","open"),("rejected","open"),("ok","closed"),("fail","closed")]
```
At t=12 the 10 s cooldown has elapsed. The half-open probe fails, so the cooldown doubles to 20 (open until t=32).""",
        "starter": "def circuit_breaker(calls, threshold, base_cooldown, max_cooldown):\n    import numpy as np\n    pass\n",
        "solution": r"""def circuit_breaker(calls, threshold, base_cooldown, max_cooldown):
    state, fails, trips, opened_at, cooldown = "closed", 0, 0, 0.0, 0.0
    out = []
    for t, ok in calls:
        if state == "open" and t >= opened_at + cooldown:
            state = "half_open"
        if state == "open":
            out.append(("rejected", state))
            continue
        if ok:
            state, fails, trips = "closed", 0, 0
            out.append(("ok", state))
            continue
        if state == "half_open":
            trip = True
        else:
            fails += 1
            trip = fails >= threshold
        if trip:
            trips += 1
            state, opened_at, fails = "open", t, 0
            cooldown = min(base_cooldown * 2 ** (trips - 1), max_cooldown)
        out.append(("fail", state))
    return out
""",
        "tests": [
            {"call": "circuit_breaker([(0,False),(1,False),(2,False),(5,True),(12,False),(20,True),(32,True),(33,False)], 3, 10, 40)",
             "expect": "[('fail','closed'),('fail','closed'),('fail','open'),('rejected','open'),('fail','open'),('rejected','open'),('ok','closed'),('fail','closed')]"},
            {"call": "circuit_breaker([(0,False),(1,True),(2,False),(3,False)], 3, 10, 40)", "expect": "[('fail','closed'),('ok','closed'),('fail','closed'),('fail','closed')]"},
            {"call": "circuit_breaker([(0,False),(1,True),(2,False),(3,False),(4,False),(14,False),(30,True),(34,False),(74,False),(114,False),(153,True),(154,True)], 2, 10, 40)",
             "expect": "[('fail','closed'),('ok','closed'),('fail','closed'),('fail','open'),('rejected','open'),('fail','open'),('rejected','open'),('fail','open'),('fail','open'),('fail','open'),('rejected','open'),('ok','closed')]", "hidden": True},
            {"call": "circuit_breaker([], 3, 10, 40)", "expect": "[]", "hidden": True},
            {"call": "circuit_breaker([(0,False),(0.5,True),(1,True)], 1, 1, 8)", "expect": "[('fail','open'),('rejected','open'),('ok','closed')]", "hidden": True},
        ],
        "answer": r"""**Purpose:** fail fast when a dependency is unhealthy. This protects the caller's threads, connections and latency, and gives the dependency room to recover instead of being hammered by retries. The **half-open** state lets a small number of probes test recovery. Doubling the open period on repeated failed probes (with a ceiling, plus jitter in practice) cuts probe load during long outages, and resets once a probe succeeds.

**Design choices:**
- **Trip criterion:** consecutive failures (as here) or error rate over a rolling window with a minimum request volume (Hystrix-style), which is robust to low traffic.
- **What counts as failure:** timeouts, 5xx and connection errors. Not 4xx client errors. Treat 429 as a back-off signal (honour `Retry-After`) rather than an outage.
- **Granularity:** one breaker per dependency, per model endpoint or provider, not one global breaker.
- **Ordering with retries:** retries go *inside* the breaker. When it is open, retries stop immediately and a fallback runs instead (secondary provider, smaller model, cached answer, graceful error).
- **Distributed state:** per-instance breakers are simple and react locally. Shared state reacts faster, but creates a coordination dependency of its own.""",
    },
    {
        "id": "sys-consistent-hash",
        "type": "code",
        "track": "systems",
        "concept": "Load balancing & reliability",
        "title": "Consistent hashing ring with virtual nodes",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Assign keys to nodes with a consistent-hashing ring.

```python
ch_assign(nodes, keys, vnodes=1) -> list[str]
```

- Hash: `h(s) = int(hashlib.md5(s.encode()).hexdigest()[:8], 16)`, a 32-bit ring position.
- Node `n` owns the ring points `h(f"{n}#{i}")` for `i in range(vnodes)`. Sort all points by `(position, node name)`.
- A key belongs to the first point whose position is `>= h(key)`, wrapping around to the smallest point if there is none.
- Return the owning node name for each key.

**Example** (`vnodes=1`)
```
ring:  B@2313904738   C@4037693931   A@4169070134
keys:  user1=617210206  user3=2458352375  user43=4038309730  user42=4253452747
ch_assign(["A","B","C"], ["user1","user3","user43","user42"])  ->  ["B","C","A","B"]
```
`user42` lies past the last point, so it wraps around to B. Note how small A's arc is: one point per node gives very uneven load.""",
        "starter": "def ch_assign(nodes, keys, vnodes=1):\n    import hashlib\n    pass\n",
        "solution": r"""def ch_assign(nodes, keys, vnodes=1):
    import hashlib
    import bisect

    def h(s):
        return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)

    ring = sorted((h(f"{n}#{i}"), n) for n in nodes for i in range(vnodes))
    pos = [p for p, _ in ring]
    out = []
    for k in keys:
        i = bisect.bisect_left(pos, h(k))
        out.append(ring[i % len(ring)][1])
    return out
""",
        "tests": [
            {"call": "ch_assign(['A','B','C'], ['user1','user3','user43','user42'])", "expect": "['B','C','A','B']"},
            {"call": "ch_assign(['solo'], ['x','y','z'], 4)", "expect": "['solo','solo','solo']"},
            {"call": "(lambda ks: (ch_assign(['A','B','C','D'], ks, 50), ch_assign(['A','B','D'], ks, 50)))([f'k{i}' for i in range(500)])",
             "check": "all(x == y for x, y in zip(*out) if x != 'C') and 'C' not in out[1] and 'C' in out[0]", "hidden": True},
            {"call": "(lambda ks: (ch_assign(['A','B','C'], ks, 50), ch_assign(['A','B','C','E'], ks, 50)))([f'k{i}' for i in range(500)])",
             "check": "all(x == y or y == 'E' for x, y in zip(*out)) and 'E' in out[1]", "hidden": True},
            {"call": "dict(Counter(ch_assign(['n0','n1','n2','n3'], [f'k{i}' for i in range(4000)], 200)))", "expect": "{'n0': 928, 'n1': 993, 'n2': 1068, 'n3': 1011}", "hidden": True},
            {"call": "dict(Counter(ch_assign(['n0','n1','n2','n3'], [f'k{i}' for i in range(4000)], 1)))", "expect": "{'n0': 909, 'n1': 689, 'n2': 411, 'n3': 1991}", "hidden": True},
        ],
        "answer": r"""**Why:** with `hash(key) % N`, going from $N$ to $N+1$ nodes remaps a fraction $N/(N+1)$ of all keys, which is a cache wipe-out. On a ring, adding a node moves only the keys on the arc it takes over, about $1/(N+1)$ of them. Removing a node moves only its own keys, to its successor. The hidden tests check exactly these properties.

**Virtual nodes:** with one point per node, arc lengths are roughly exponentially distributed and the largest arc is about $\ln N/N$ of the ring. That is the 411 vs 1991 skew in the tests. With $v$ points per node, the load spread shrinks roughly like $1/\sqrt v$ (928 to 1068 at $v=200$). Weighting heterogeneous machines is just giving them more vnodes. Lookup is $O(\log(Nv))$ by binary search.

**Alternatives:**
- **Rendezvous (HRW) hashing:** choose $\arg\max_n h(\text{key}, n)$. No ring and minimal disruption, but $O(N)$ per lookup.
- **Jump consistent hash:** no memory, but buckets must be numbered and can only be added or removed at the end.
- **Consistent hashing with bounded loads** (Mirrokni, Thorup & Zadimoghaddam): cap each node at $(1+\epsilon)\times$ average and spill to the next point. This is the standard answer for cache-affinity routing, such as sending the same prompt prefix to the same LLM replica without creating hot spots.""",
    },
    {
        "id": "sys-invent-p2c",
        "type": "intuition",
        "track": "systems",
        "concept": "Load balancing & reliability",
        "title": "Invent power-of-two-choices load balancing",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Several stateless routers send requests to $n$ identical LLM workers. Uniform random routing leaves some queues long. Polling every worker on every request is too expensive, and periodically broadcast load reports are stale. Invent a cheap routing policy and say what theory predicts about it.""",
        "answer": r"""**Power of two choices.** For each request, sample $d = 2$ workers uniformly at random and send the request to the less loaded one, measured by in-flight requests or queued tokens.

**Theory.**
- *Balls into bins* ($n$ balls into $n$ bins): random placement gives max load $\Theta(\ln n/\ln\ln n)$, while two choices give $\ln\ln n/\ln 2 + O(1)$, an exponential improvement (Azar, Broder, Karlin & Upfal). Going from $d = 2$ to $d = 3$ only changes the constant ($\ln\ln n/\ln d$).
- *Supermarket model* (arrival rate $\lambda < 1$ per server): the fraction of queues with at least $i$ jobs falls from $\lambda^i$ under random routing to $\lambda^{2^i - 1}$, a doubly exponential tail.

**Why not join-the-shortest-queue?**
- It needs every worker's load on every request.
- With stale reports, every router sends to the same apparently idle worker at once (herding), which can be worse than random.
- Sampling two workers limits how many routers can collide on one, and needs only two fresh probes, which can piggyback on responses.

**LLM specifics.**
- Measure load as work (prompt plus expected output tokens, KV memory), not request count.
- Weight heterogeneous workers by capacity.
- Combine with prefix-cache affinity carefully: route to the cache owner unless its load exceeds $(1+\epsilon)\times$ the average (bounded-load consistent hashing).""",
        "key_points": [
            "sample d = 2 random workers and route to the less loaded one",
            "max load falls from about ln n / ln ln n to ln ln n / ln d + O(1); most of the gain is from 1 to 2 choices",
            "supermarket model: queue-length tail becomes doubly exponential (lambda^(2^i - 1) vs lambda^i)",
            "avoids the herding that join-the-shortest-queue suffers with stale load information",
            "for LLMs measure load in tokens/KV, weight by capacity, and trade off against prefix-cache affinity",
        ],
    },
    {
        "id": "sys-tail-latency",
        "type": "recall",
        "track": "systems",
        "concept": "Load balancing & reliability",
        "title": "Tail latency at fan-out and how to cut it",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""A user request fans out to 100 leaf servers and waits for all of them. Each leaf has a median latency of 10 ms but a p99 of 1 s. What fraction of user requests are slow, and which techniques reduce end-to-end tail latency? What are the LLM-serving analogues?""",
        "answer": r"""**The math.** If each leaf is independently slow 1% of the time, $P(\text{all fast}) = 0.99^{100} \approx 0.366$, so **63%** of user requests wait about 1 s. At this fan-out the leaves' p99 sets the system's *median*. Leaf variability comes from queueing, GC pauses, background work such as compaction, contention for shared resources, and throttling. (Dean & Barroso, "The Tail at Scale", CACM 2013.) Inverting it: to keep only 1% of user requests slow at fan-out 100, each leaf would need $1 - 0.99^{1/100} \approx 0.01\%$ slow requests, a p99.99 target. That is impractical, so systems tolerate the tail instead.

**Techniques.**
- **Hedged requests.** If a request is still outstanding after about the p95 latency, send a copy to another replica and take whichever answers first. A few percent extra load cuts the tail sharply.
- **Tied requests.** Enqueue on two servers that know about each other; the first to start cancels the other.
- **Micro-partitioning and selective replication** of hot shards, so load can be rebalanced quickly.
- **Latency-induced probation.** Temporarily stop sending to servers that are slow.
- **Good-enough results.** Return partial results when a few leaves are late, if the product allows it.
- **Less fan-out.** Fewer, bigger leaves, or a cache in front.

**LLM-serving analogues.**
- Long prompts block short ones (head-of-line blocking). Use chunked prefill, size-aware queues and preemption.
- Under overload, use admission control and load shedding.
- Hedging is expensive for long generations. Hedge only the cheap time-to-first-token stage, or route using a predicted output length.""",
        "key_points": [
            "1 - 0.99^100 is about 63% of requests hitting at least one slow leaf; fan-out amplifies leaf tails",
            "hedged requests: send a backup after roughly the p95 delay, use the first reply, small extra load",
            "tied requests with cancellation, micro-partitioning, selective replication, probation of slow servers",
            "return partial ('good enough') results or reduce fan-out",
            "LLM analogues: head-of-line blocking from long prompts -> chunked prefill, size-aware queues, admission control",
        ],
    },
    {
        "id": "sys-retries-backoff",
        "type": "recall",
        "track": "systems",
        "concept": "Load balancing & reliability",
        "title": "Retry storms, backoff with jitter, retry budgets",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""An upstream LLM provider starts timing out. Every client retries immediately, up to 3 times, at every layer of your stack. Explain what happens to the system, then design a correct retry policy.""",
        "answer": r"""**What goes wrong.**
- **Retry amplification.** With 3 retries at each of $k$ layers, load on the struggling dependency grows by up to $4^k$.
- **Thundering herds.** Immediate, synchronized retries arrive in waves.
- **Metastable failure.** Retry load keeps the system overloaded even after the original trigger is gone, and it stays down until load is shed.
- **Duplicate side effects.** A "failed" call may actually have succeeded; the timeout fired after the work was done.

**Policy.**
1. **Timeouts and deadlines.** Set a per-attempt timeout and an overall deadline, and propagate the deadline downstream so servers drop work whose caller has already given up.
2. **Retry only retryable errors:** timeouts, 503, and 429 (honouring `Retry-After`). Never other 4xx.
3. **Retry only safe operations:** idempotent ones, or calls carrying an idempotency key that the server deduplicates.
4. **Exponential backoff with full jitter:** sleep `uniform(0, min(max_delay, base * 2**attempt))`, which de-synchronizes clients.
5. **Retry budget.** Limit retries to about 10% of request volume (a token bucket for retries), and retry at one layer only.
6. **Circuit breakers** per dependency to fail fast, with half-open probes.
7. **Server-side load shedding** and priority-aware admission control.
8. **Fallbacks:** a secondary provider, a smaller model, or a cached answer.

Alert on the retry rate itself.""",
        "key_points": [
            "retries multiply load across layers (up to 4^k) and synchronized retries cause thundering herds / metastable failure",
            "per-attempt timeouts plus propagated deadlines",
            "retry only retryable errors and idempotent (idempotency-keyed) operations",
            "exponential backoff with jitter",
            "retry budget (~10%) at a single layer, plus circuit breakers, load shedding and fallbacks",
        ],
    },
    {
        "id": "sys-mm1-queueing",
        "type": "math",
        "track": "systems",
        "concept": "Load balancing & reliability",
        "title": "Utilization vs latency: M/M/1 and Little's law",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""A model server handles one request at a time. Service times are exponential with mean 50 ms ($\mu = 20$/s), and arrivals are Poisson at rate $\lambda$.

(a) Give the mean time in system $W$ and the mean number in system $L$ for $\lambda = 10, 16, 18, 19$ per second.
(b) What is the highest utilization that keeps $W \le 4\times$ the service time?
(c) Why does one shared queue feeding $c$ servers beat $c$ separate queues at the same utilization?
(d) LLM requests have far more variable service times than exponential. What does that change, and what does it mean for capacity planning?""",
        "answer": r"""(a) For M/M/1, $W = 1/(\mu - \lambda) = S/(1-\rho)$, with $\rho = \lambda/\mu$ and $S$ the mean service time, and $L = \rho/(1-\rho) = \lambda W$ (Little's law).

| $\lambda$ | $\rho$ | $W$ | $L$ |
|---|---|---|---|
| 10/s | 0.50 | 100 ms (2x) | 1 |
| 16/s | 0.80 | 250 ms (5x) | 4 |
| 18/s | 0.90 | 500 ms (10x) | 9 |
| 19/s | 0.95 | 1 s (20x) | 19 |

The curve has a sharp knee: the last 5% of utilization doubles latency.

(b) $1/(1-\rho) \le 4$ gives $\rho \le 0.75$.

(c) With separate queues, a request can wait behind a busy server while another server sits idle. A shared queue (M/M/c) never does that. At the same per-server utilization, waiting falls sharply as $c$ grows (statistical multiplexing). This is also why least-loaded or power-of-two routing beats random assignment.

(d) Pollaczek-Khinchine for M/G/1: $W_q = \dfrac{\rho\,S}{1-\rho}\cdot\dfrac{1 + C_s^2}{2}$, where $C_s$ is the coefficient of variation of service time. Output lengths varying from 10 to 4,000 tokens make $C_s \gg 1$, so waiting is many times worse than M/M/1 at the same load. Short requests also get stuck behind long ones.

**Implications for capacity planning**
- Run latency-sensitive tiers well below saturation (often 50-70%).
- Use size-aware scheduling: chunked prefill, shortest-predicted-job-first, preemption.
- Autoscale on queue depth or latency, not on GPU utilization alone.
- Batching makes $\mu$ itself grow with load, which delays the knee but does not remove it.""",
        "key_points": [
            "M/M/1: W = 1/(mu - lambda) = S/(1 - rho); L = rho/(1 - rho); Little's law L = lambda W",
            "latency at rho = 0.5/0.8/0.9/0.95 is 2x/5x/10x/20x the service time: a sharp knee",
            "W <= 4S requires rho <= 0.75",
            "a shared queue (M/M/c) beats separate queues because no server idles while requests wait",
            "service-time variance multiplies waiting by (1 + C_s^2)/2 (Pollaczek-Khinchine); LLM output lengths make it large, so keep headroom and use size-aware scheduling",
        ],
        "source": "https://en.wikipedia.org/wiki/M/M/1_queue",
        "links": [{"label": "M/M/1 queue (Wikipedia)", "url": "https://en.wikipedia.org/wiki/M/M/1_queue"}],
    },
    # ================================================================== System design
    {
        "id": "sys-design-llm-eval",
        "type": "recall",
        "track": "systems",
        "concept": "System design",
        "title": "Design an LLM evaluation pipeline robust to contamination and variance",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Design the evaluation pipeline a team uses to decide whether a new LLM checkpoint ships, and whether a research claim holds up. It must be robust to **benchmark contamination** and to **run-to-run variance**. Walk through requirements, data, contamination checks, harness, statistics and failure modes.""",
        "answer": r"""**Requirements.** The pipeline serves three decisions: checkpoint selection (nightly, cheap), the release gate (thorough) and paper claims (reproducible). Version everything: model hash, data hash, harness commit, prompt template, decoding config.

**Data tiers.**
1. Public benchmarks, for comparability.
2. Private held-out sets written after the training cutoff, never published, tagged with canary strings.
3. Rolling, dated sets (new contest problems, new documents), so pre- vs post-cutoff accuracy can be compared.
4. Perturbed twins of items (renamed entities, changed numbers, paraphrases), to separate memorization from skill.

**Contamination checks.**
- n-gram (e.g. 13-gram) overlap between eval items and the pretraining/SFT corpus, including synthetic data.
- Membership signals such as Min-K% token probability.
- A large pre/post-cutoff gap or original-vs-perturbed gap is a red flag.

**Harness.**
- Frozen prompts and few-shot exemplars.
- Robust answer extraction, with extraction failures logged separately.
- Greedy decoding plus $n$ sampled runs with fixed seeds.
- Sandboxed execution for code.
- LLM judges validated against human labels, with position-swap and length controls.

**Statistics.**
- Always report CIs. The SE of accuracy is $\sqrt{p(1-p)/n}$, which is 1.4 points at $n=1000$, $p=0.7$.
- Compare checkpoints with paired item-level tests (paired bootstrap, McNemar), clustered by source passage.
- For sampled decoding, average several samples per item.
- Use 3 or more training seeds for method claims.
- Control FDR across dozens of tasks, and pre-declare the primary metric.

**Failure modes.** Prompt-format sensitivity larger than the effect being measured; judge bias; silent leakage through synthetic data; Goodhart on public leaderboards; saturation; harness changes without versioning.""",
        "key_points": [
            "data tiers: public benchmarks + private post-cutoff held-out sets (canaries) + dated/rolling sets + perturbed variants",
            "contamination detection: n-gram overlap with training data, pre/post-cutoff or perturbation gap, membership signals",
            "frozen, versioned harness: prompts, decoding, answer extraction, seeds, model/data hashes",
            "confidence intervals and paired item-level tests (paired bootstrap / McNemar), multiple samples and seeds",
            "LLM judges validated against human labels with position-swap / length-bias controls",
            "multiple-comparison control across tasks; awareness of Goodhart and saturation",
        ],
    },
    {
        "id": "sys-design-enterprise-rag",
        "type": "recall",
        "track": "systems",
        "concept": "System design",
        "title": "Design a RAG assistant over enterprise documents",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Design a question-answering assistant over a company's internal documents (wikis, PDFs, slide decks, tickets) that cites its sources. Walk through requirements, ingestion and chunking, retrieval, generation, evaluation and failure modes.""",
        "answer": r"""**Requirements.**
- Answers grounded in documents, with citations.
- Respects each user's permissions.
- Fresh within minutes to hours.
- p95 latency of a few seconds.
- Abstains rather than hallucinates.

**Ingestion.**
- Layout-aware parsing for tables, headings and slides.
- Chunk along document structure (sections of roughly 200-500 tokens with a small overlap), and prepend the document title and section path to each chunk.
- Store metadata with each chunk: document id, version, timestamp, ACLs.
- Deduplicate near-identical versions and serve the latest by default.
- Re-index incrementally from change feeds.

**Retrieval.**
- Hybrid: BM25 catches exact identifiers, acronyms and error codes; a dense bi-encoder catches paraphrase. Fuse the two with RRF.
- Enforce ACLs as a filter inside the index, never by asking the LLM to ignore documents.
- Rewrite or decompose multi-hop questions.
- A cross-encoder reranks the top 50-100 down to 5-10, optionally with MMR for diversity.

**Generation.**
- Put numbered chunks in the prompt and require a `[n]` citation per claim.
- Abstain when the context does not support an answer.
- Verify citations afterwards: an NLI or judge model checks each sentence against its cited chunk.

**Evaluation.**
- Retrieval: recall@k and nDCG on a labeled query set mined from logs, plus questions written by subject-matter experts.
- Generation: faithfulness, correctness, and citation precision/recall, scored by LLM judges calibrated against humans.
- Online: thumbs, citation clicks, escalations to humans.

**Failure modes.**
- Permission leaks.
- Stale or conflicting document versions.
- Tables split across chunks.
- Lost-in-the-middle on long contexts.
- Prompt injection hidden inside documents.
- An embedding-model upgrade that silently requires full re-indexing.
- Internal jargon the embedder never saw (fine-tune it on in-domain pairs).""",
        "key_points": [
            "structure-aware chunking with metadata (title/section path, version, ACLs) and incremental indexing",
            "hybrid retrieval: BM25 for exact terms + dense embeddings for semantics, fused (e.g. RRF), then cross-encoder reranking",
            "permissions enforced as a filter in the retrieval index, not by the LLM",
            "citations required per claim, abstain when unsupported, citations verified post hoc",
            "retrieval eval (recall@k / nDCG) kept separate from generation eval (faithfulness, correctness, citation accuracy), plus online signals",
            "failure modes: stale/conflicting versions, prompt injection inside documents, re-indexing when the embedder changes",
        ],
    },
    {
        "id": "sys-design-code-assistant",
        "type": "recall",
        "track": "systems",
        "concept": "System design",
        "title": "Design a code-assistant serving stack",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Design the serving stack for an IDE code assistant with two features: **inline completions** as the user types, and a **chat/edit panel**. Cover the latency budget, caching, speculative decoding, routing between a small and a large model, metrics and failure modes.""",
        "answer": r"""**Two workloads.**
- **Inline completion:** very high QPS, short outputs (10-50 tokens), latency-critical (users notice anything over a few hundred ms). Prompts are fill-in-the-middle: prefix, suffix and retrieved repository context.
- **Chat/edit:** lower QPS, long contexts, long outputs. Seconds are fine if streamed.

**Inline latency budget.** Network RTT + context assembly (open tabs, imports, symbol retrieval) + prefill of a few thousand tokens + a short decode. Prefill dominates, so:
- Use a small distilled or quantized model.
- **Prefix caching:** consecutive keystrokes share almost the whole prompt, so the KV cache can be reused.
- **Session-sticky routing,** so that cache actually hits.
- **Debounce** keystrokes and **cancel** in-flight requests when the user keeps typing.

**Speculative decoding** works unusually well on code. Boilerplate is predictable, and prompt-lookup (n-gram) drafting copies spans from the file itself, with no draft model needed.

**Routing.**
- Small model for completions.
- Large model for chat, multi-file edits and agentic tasks.
- A router or cascade escalates by task type, context size and confidence.
- Continuous batching everywhere.

**Metrics.**
- Online: acceptance rate, characters still retained after N minutes, p50/p95 latency, cost per accepted suggestion.
- Offline: pass@1 on function-level and repository-level benchmarks, exact match on held-out real edits.

**Failure modes.**
- Tail latency from huge prompts.
- Cache thrash under load.
- Suggesting secrets or licensed code.
- Stale context after edits.
- Noisy suggestions that train users to ignore the tool.
- Privacy of customer code in logs and training data.""",
        "key_points": [
            "separate inline completion (latency-critical, short, fill-in-the-middle) from chat/edit (long context, streamed)",
            "prefix/KV caching across keystrokes + session-sticky routing; debounce and cancel stale requests",
            "speculative decoding is effective on code (high acceptance; prompt-lookup / n-gram drafts)",
            "small fast model for completions, large model for chat/agentic edits, routed by task and difficulty",
            "metrics: acceptance rate, retained characters, latency percentiles, cost; offline pass@k",
            "failure modes: tail latency, secret/license leakage, privacy of user code",
        ],
    },
    {
        "id": "sys-design-recsys",
        "type": "recall",
        "track": "systems",
        "concept": "System design",
        "title": "Design a large-scale recommendation system",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Design the recommender for a video/feed product with ~100M items and ~100M daily users. Cover the objective, candidate generation, ranking, training data and its biases, feedback loops and exploration, evaluation and failure modes.""",
        "answer": r"""**Objective.** Optimize long-term satisfaction and retention, not raw clicks. In practice that is a weighted combination of predicted engagement events (watch time, like, share, skip, "not interested"), plus guardrail metrics. Serving budget is around 100-200 ms.

**Funnel.**
1. **Candidate generation** from several sources, merged to a few thousand:
   - a two-tower model (user tower computed online, item embeddings in an ANN index, trained with in-batch softmax plus logQ correction);
   - item-to-item co-engagement;
   - fresh and trending items;
   - social sources.
2. A lightweight **pre-ranker** cuts to hundreds.
3. A heavy **multi-task ranker** (shared-bottom or MMoE) over the user's history sequence, item and context features predicts each engagement event.
4. **Re-ranking** for diversity, freshness, deduplication and policy.

**Data biases.**
- *Selection bias:* logs contain only what the old model chose to show.
- *Position bias:* top slots get clicked regardless of quality.
- Fixes: train with position as a feature and set it to a constant at serving; inverse-propensity weighting; a small randomized traffic slice for propensities and unbiased evaluation.

**Exploration.** Without it, the loop collapses onto popular items and new items never collect data (cold start). Reserve slots for epsilon-greedy or Thompson/UCB on fresh items. Use content features to build embeddings for cold items.

**Evaluation.**
- Offline: recall@k for retrieval, AUC and log-loss (normalized entropy) per ranker head, off-policy (IPS) estimates.
- Online: A/B tests on long-term metrics, with long-running holdouts because novelty effects fade.

**Failure modes.**
- CTR optimization producing clickbait (Goodhart).
- Filter bubbles.
- Training-serving skew in features.
- Delayed labels, such as watch completion.
- Interference between concurrent experiments.""",
        "key_points": [
            "objective is long-term value via multi-task predicted engagement events, not just CTR",
            "multi-stage funnel: multi-source candidate generation (two-tower ANN, co-engagement, fresh) -> pre-rank -> heavy multi-task ranker -> re-rank for diversity/policy",
            "logged data has selection and position bias: position feature at train time, IPS, randomized traffic slice",
            "exploration (epsilon-greedy / Thompson on new items) to break feedback loops and handle cold start",
            "offline retrieval/ranking metrics and off-policy estimates, validated by online A/B tests with holdouts",
            "failure modes: clickbait/Goodhart, filter bubbles, training-serving skew, delayed labels",
        ],
    },
    {
        "id": "sys-design-agent-platform",
        "type": "recall",
        "track": "systems",
        "concept": "System design",
        "title": "Design a platform for long-running LLM agents",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Design a multi-tenant platform that runs LLM agents on long tasks: minutes to hours, hundreds of tool calls, including execution of untrusted code. Cover isolation, durability and resumption, retries and idempotency, context management, observability and evaluation.""",
        "answer": r"""**Architecture.**
- A **control plane**: task API, queue, scheduler and a durable state store.
- **Workers.** Each task runs in its own sandbox (a container, or a microVM such as gVisor or Firecracker) with resource limits, no ambient credentials, and an egress allowlist.
- An **LLM gateway** that centralizes provider routing, rate limiting, caching and fallbacks.
- A **tool registry** with schemas and per-tool permissions.

**Durability.**
- Event-source every task: append each model call, tool call and tool result to a log *before* acting on it.
- When a worker dies, another replays the log and resumes (durable execution, Temporal-style).
- Worker leases and heartbeats detect stuck or dead workers.

**Retries and idempotency.**
- Execution is at-least-once, so every side-effecting tool call carries an idempotency key derived from (task id, step id). The tool, or a dedup table, turns duplicates into no-ops.
- Classify errors as retryable or not.
- Use exponential backoff with jitter, per-provider circuit breakers, and fallback models.

**Safety.**
- Enforce policy at the sandbox and tool boundary, outside the model. A prompt is not a security boundary.
- Treat tool outputs as untrusted input (prompt injection).
- Require human approval for irreversible actions.

**Context.** Long tasks overflow the context window. Compact or summarize history, keep scratch files, and retrieve from a task memory.

**Observability.**
- One trace per task, with a span per model or tool call recording tokens, latency, cost, inputs and outputs.
- Replay from the log.
- Loop detection, such as repeated identical calls.

**Evaluation.**
- Task success rate.
- pass^k reliability across repeated runs.
- Cost and wall-clock time per task.
- Human-intervention rate.
- Regression suites of recorded tasks, replayed against new models.""",
        "key_points": [
            "per-task sandbox (container/microVM) with resource limits, no ambient credentials, egress control; policy enforced outside the model",
            "durable append-only log of every step; resume by replay; leases/heartbeats detect dead workers",
            "at-least-once execution made safe by idempotency keys on side-effecting tool calls",
            "retry policy: error classification, backoff with jitter, circuit breakers, fallback models",
            "context management for long tasks: compaction/summaries, scratch files, memory retrieval",
            "per-call tracing (tokens, cost, latency) and evaluation by success rate, pass^k, cost, intervention rate",
        ],
    },
    {
        "id": "sys-design-safety-classifier",
        "type": "recall",
        "track": "systems",
        "concept": "System design",
        "title": "Design harmful-content detection for an LLM product",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Design the system that detects harmful content in a consumer LLM product, on both user inputs and model outputs (self-harm, violence, sexual content, hate, illegal instructions). Cover the policy and labels, the models and where they sit in the request path, thresholds at low prevalence, evaluation, adversarial adaptation and failure modes.""",
        "answer": r"""**Policy first.** Use a written taxonomy with severity tiers and per-category actions (block, warn, route to a safer response, escalate to human review). Labels are only as consistent as the policy, so annotators need guidelines, examples and agreement tracking. Changing the policy means relabelling.

**Data**
- Violations are rare (well under 1% of traffic), so labeling random traffic finds few positives.
- Use active learning: label what the current model is uncertain about or flags.
- Add red-team and synthetic adversarial examples.
- Cover many languages and obfuscations (leetspeak, encodings, role-play framings).

**Models and placement**
- A cheap first stage: a small fine-tuned encoder with multi-label heads, or a fine-tuned LLM classifier that takes the policy as input, as in Llama Guard. It runs on every prompt and on streamed output chunks within a tight latency budget.
- Escalate borderline cases to a larger LLM judge, and then to humans for high-severity, uncertain items.
- Check outputs incrementally while streaming, so harmful text can be cut off.

**Thresholds**
- Set them per category from the precision-recall curve *at deployment prevalence*. At 0.1% prevalence, a classifier with 99% specificity still yields mostly false positives.
- Weigh false negatives (harm) against false positives (over-refusal, which users experience as a broken product). Severe categories get high recall; mild ones favour precision.

**Evaluation**
- Prevalence-weighted precision and recall, measured on a stratified sample of *live* traffic, not on the balanced training set.
- Per-language and per-category slices; adversarial test sets; and the over-refusal rate on benign look-alikes.

**Adaptation.** Attackers adapt, so run continuous red-teaming, monitor flag rates and appeal outcomes, and retrain regularly.

**Failure modes**
- Distribution shift to new slang or jailbreak styles.
- Label noise from ambiguous policy.
- Over-blocking of minority dialects or health topics.
- Latency added to every request.
- Relying on the generating model to police itself instead of an independent check.""",
        "key_points": [
            "explicit policy taxonomy with severity tiers and actions; label guidelines and agreement tracking",
            "rare positives: active learning, red-team/synthetic adversarial data, multilingual and obfuscation coverage",
            "cascade in the request path: cheap classifier on inputs and streamed outputs, LLM judge for borderline cases, humans for severe uncertain ones",
            "per-category thresholds chosen at deployment prevalence, trading harm (FN) against over-refusal (FP)",
            "evaluate on stratified live traffic with prevalence-weighted metrics, slices and over-refusal rate; continuous red-teaming and retraining",
        ],
        "source": "https://bytebytego.com/courses/machine-learning-system-design-interview/harmful-content-detection",
        "links": [{"label": "Llama Guard (arXiv)", "url": "https://arxiv.org/abs/2312.06674"}],
    },
    # ================================================================== Production ML
    {
        "id": "sys-online-offline-goodhart",
        "type": "recall",
        "track": "systems",
        "concept": "Production ML",
        "title": "Offline wins, online flat: metric mismatch and Goodhart",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Your new ranking model improves the offline metric by 2% but is flat or negative in the online A/B test. Give the main reasons offline and online metrics disagree, explain how Goodhart's law shows up in ML systems, and say what you do about both.""",
        "answer": r"""**Why offline and online disagree.**
- **Logged-data bias.** Offline labels exist only for items the *old* policy showed. A model that surfaces different items is scored on the wrong distribution.
- **Proxy mismatch.** Offline AUC or NDCG on clicks is not the online objective (sessions, retention, revenue).
- **Distribution shift.** The offline set is stale, or the live population differs.
- **System effects.** Extra latency, changed diversity, or presentation changes alter user behaviour.
- **Novelty and primacy effects** distort short-term online readings; leakage in the offline set flatters offline results.

**Goodhart.** When a measure becomes a target, optimization exploits the gap between proxy and goal:
- CTR turns into clickbait.
- Watch time turns into autoplay traps.
- Public leaderboards get overfitted.
- In RLHF, reward-model over-optimization: the proxy reward keeps rising while the gold reward peaks and then falls as the policy drifts from its initialization (Gao et al. 2022).

**What to do.**
- Use a metric hierarchy: one overall evaluation criterion, driver metrics, and guardrails (latency, complaints, revenue).
- Track the offline-online correlation over past launches, so you know which offline metric predicts wins.
- Use off-policy estimators (IPS, doubly robust) with logged propensities and a little randomized traffic.
- Keep long-running holdouts.
- When optimizing a learned proxy, add KL regularization toward a trusted policy and run periodic human evaluation.""",
        "key_points": [
            "offline data was logged under the old policy (selection/position bias), so a new model is scored off-distribution",
            "offline proxy (clicks, AUC) differs from the online objective; latency/system and novelty effects also intervene",
            "Goodhart: optimizing a proxy decouples it from the goal (clickbait, reward-model over-optimization)",
            "mitigations: metric hierarchy with guardrails, offline-online correlation tracking, off-policy evaluation with propensities, holdouts, KL regularization / human eval",
        ],
    },
    {
        "id": "sys-data-flywheel",
        "type": "recall",
        "track": "systems",
        "concept": "Production ML",
        "title": "Data flywheel and human feedback for a deployed LLM",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Design a data flywheel for a deployed LLM assistant. Which feedback do you collect, how does it become training and evaluation data, how do you make human labels reliable, and what can go wrong?""",
        "answer": r"""**The loop:** deploy, log interactions, mine signals, curate, train, evaluate, redeploy.

**Signals.**
- *Explicit:* thumbs, ratings, a pairwise choice between two responses.
- *Implicit:* accepted or copied outputs; user edits (a natural preference pair, edited ≻ original); regenerations; abandonment; task success in agentic flows.

**Curation.**
- Scrub PII and honour consent.
- Dedupe and cluster by intent.
- Prioritize failures and uncertain cases (active learning) over more of what already works.
- Have humans or calibrated LLM judges label a stratified sample.

**Reliable human labels.**
- Prefer pairwise comparisons to absolute scores.
- Write clear rubrics with examples.
- Measure inter-annotator agreement (Cohen's $\kappa$, Krippendorff's $\alpha$).
- Seed gold questions to monitor annotators.
- Use domain experts where the content needs them.

**Uses.**
- SFT on high-quality accepted responses.
- Preference pairs for reward models or DPO.
- New regression tests built from production failures.

**Risks.**
- **Feedback loops.** The model only sees traffic it already handles, so coverage narrows.
- **Biased implicit signals.** Position and presentation effects matter, and the users who leave feedback are unrepresentative.
- **Sycophancy and reward hacking.** Optimizing for approval rewards flattery and confident tone over correctness.
- **Label noise.**
- **Eval contamination.** Production prompts leak into eval sets. Keep a frozen held-out eval set the flywheel never trains on.""",
        "key_points": [
            "collect explicit (thumbs, pairwise) and implicit (edits, acceptance, regenerations, task success) signals",
            "curate: PII scrubbing/consent, dedup, prioritize failures and uncertain cases (active learning)",
            "reliable labels: pairwise comparisons, rubrics, inter-annotator agreement, gold questions",
            "outputs feed SFT, preference data for RM/DPO, and regression tests",
            "risks: feedback loops narrowing coverage, biased implicit signals, sycophancy/reward hacking, contaminating eval sets (keep a frozen held-out set)",
        ],
    },
    {
        "id": "sys-train-serve-skew",
        "type": "recall",
        "track": "systems",
        "concept": "Production ML",
        "title": "Training-serving skew: causes, prevention, detection",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""What is training-serving skew? Give the common causes, including LLM-specific ones, and explain how you prevent and detect it.""",
        "answer": r"""**Definition:** at serving time the model receives different inputs than it was trained on for the same situation, so offline quality does not transfer.

**Causes.**
1. **Two code paths.** Features are computed by a batch pipeline for training and re-implemented in an online service, and the two drift apart (null handling, units, time zones).
2. **Point-in-time leakage.** Training features were joined using values that only existed *after* the prediction time, for example a 7-day click count computed at label time.
3. **Freshness.** Online features are stale or missing and silently default to 0.
4. **Version mismatch** in preprocessing: tokenizer, vocabulary, normalization statistics.
5. **Feedback.** The training data was generated by an older model.

**LLM-specific causes.**
- A different chat template, system prompt or special tokens.
- Different truncation or context-packing policy.
- Quantized serving vs bf16 evaluation.
- Different sampling parameters.
- A serving retrieval index that differs from the one used to build training data.

**Prevention.**
- One feature definition shared by both paths (a feature store).
- Point-in-time ("as-of") joins.
- Log the exact features used at serving, and train on those logs.
- Golden tests that run the same request through both paths.

**Detection.**
- Per-feature distribution comparisons between training and serving (PSI, KS).
- Shadow deployments that compare predictions.
- Alerts on null or default-value rates.""",
        "key_points": [
            "skew = serving inputs differ from training inputs for the same case, so offline quality does not transfer",
            "causes: separate batch vs online feature code, point-in-time leakage, stale/missing online features, preprocessing/tokenizer version mismatch",
            "LLM-specific: chat template/system prompt mismatch, truncation policy, quantized serving vs bf16 eval, sampling params",
            "prevention: shared feature definitions, as-of joins, log-and-train on served features, golden tests",
            "detection: compare train vs serve feature distributions, shadow deployments, null/default-rate alerts",
        ],
    },
    {
        "id": "sys-shift-monitoring",
        "type": "recall",
        "track": "systems",
        "concept": "Production ML",
        "title": "Detecting distribution shift without labels",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""How do you detect and monitor distribution shift for a deployed model when labels arrive late or never? Distinguish the kinds of shift and name concrete tests for each.""",
        "answer": r"""**Kinds of shift.**
- **Covariate shift:** $p(x)$ changes while $p(y\mid x)$ stays fixed.
- **Label (prior) shift:** $p(y)$ changes while $p(x\mid y)$ stays fixed.
- **Concept drift:** $p(y\mid x)$ changes. Only labels can reveal it.

**Input monitoring.**
- Per feature: KS test (continuous), chi-square (categorical), and PSI $=\sum_i (a_i - e_i)\ln(a_i/e_i)$ over bins. A common rule of thumb: below 0.1 is stable, above 0.25 is a major shift.
- Multivariate: MMD on embeddings, or a **classifier two-sample test**. Train a model to separate reference from current data. AUC ≈ 0.5 means no detectable shift, and its feature importances show what moved.

**Output monitoring:** the prediction distribution, confidence or entropy, and the abstention rate.

**Label shift without labels.** Black-box shift estimation (Lipton et al. 2018) solves $C w = \hat\mu$. Here $C$ is the confusion matrix on source data and $\hat\mu$ is the distribution of predicted labels on target data. The solution estimates $w_y = q(y)/p(y)$, which you can use to reweight or recalibrate.

**Concept drift.** Use delayed-label dashboards plus a small, continuously labeled audit sample.

**Over time.** Run sequential detectors on these statistics: CUSUM, Page-Hinkley, or Bayesian online changepoint detection.

**Practice.**
- With huge $n$, everything is "significant". Alert on effect size and business impact, and correct for the many features × windows being tested.
- Map each alert to an action: retrain, recalibrate, fall back, or fix an upstream pipeline. Pipeline breaks are the most common "shift".""",
        "key_points": [
            "distinguish covariate shift p(x), label shift p(y), and concept drift p(y|x) (only labels reveal concept drift)",
            "per-feature tests (KS, chi-square, PSI) and multivariate tests (MMD, classifier two-sample test with AUC ~ 0.5 meaning no shift)",
            "monitor outputs: prediction distribution, confidence/entropy",
            "label shift can be estimated without labels via black-box shift estimation (solve C w = predicted-label distribution)",
            "sequential change detection (CUSUM / changepoint) and alerting on effect sizes with multiple-testing awareness",
        ],
    },
    {
        "id": "sys-invent-cascade-router",
        "type": "intuition",
        "track": "systems",
        "concept": "Production ML",
        "title": "Invent model cascades and routers",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Your LLM product gets a mix of easy and hard queries. A large model costs 10x more than a small one and is right more often. Invent a scheme that cuts cost several-fold at nearly the same quality. How do you decide when to use the large model, how do you set the operating point, and how do you know it still works next month?""",
        "answer": r"""**Cascade.** Run the small model first and compute a **deferral score**. If it clears a threshold, accept the answer; otherwise escalate to the large model. Candidate scores:
- mean token log-probability;
- agreement among several samples (self-consistency);
- a verifier or reward model;
- a classifier trained to predict "the small model is wrong".

**Router.** Predict difficulty from the query alone and call exactly one model. This saves the small model's latency on hard queries but has less signal to go on. RouteLLM learns such routers from preference data; FrugalGPT chains several models with a scorer.

**Operating point.** On a labeled validation set, sweep the threshold to trace the cost-quality Pareto curve:
- cost $= c_s + P(\text{escalate})\,c_\ell$;
- quality $=$ small-model accuracy on accepted queries $+$ large-model accuracy on escalated ones.

What matters is how well the score *ranks* the small model's errors (AUROC for error detection), not the small model's accuracy. Pick the cheapest point within the quality tolerance.

**Latency.** Escalated queries pay both latencies. Calling both models in parallel and cancelling one trades cost for latency.

**Next month.** Monitor the escalation rate, and the quality of accepted answers on a labeled audit sample. Re-fit the threshold under traffic shift: calibration breaks under shift, and confidently wrong small-model answers are the main failure mode.

This is routing *between models* by quality and cost. It is separate from load balancing *among replicas* (power-of-d choices).""",
        "key_points": [
            "cascade: small model first, escalate to the large model when a deferral/confidence score is below a threshold",
            "deferral signals: token log-prob, self-consistency agreement, verifier/reward model, learned error predictor; or a pre-call router predicting difficulty",
            "pick the threshold on a validation set by tracing the cost-quality Pareto curve; cost = c_small + P(escalate) c_large",
            "the score must rank small-model errors well (calibration / AUROC of error detection)",
            "monitor escalation rate and accepted-answer quality; recalibrate under distribution shift",
        ],
    },
    {
        "id": "sys-feature-store",
        "type": "recall",
        "track": "systems",
        "concept": "Production ML",
        "title": "Feature stores and point-in-time correctness",
        "difficulty": "easy",
        "priority": 1,
        "prompt": r"""What is a feature store, which problems does it solve, and when is it not worth building one?""",
        "answer": r"""**Components.**
- **Registry:** feature definitions, owners, versions and lineage.
- **Offline store:** a warehouse or lake holding the full history of feature values. It builds training sets with **point-in-time correct** joins: for each (entity, event timestamp), take the latest value at or before that timestamp, never after.
- **Online store:** a low-latency key-value store (Redis, DynamoDB) with the latest values, for serving.
- **Materialization jobs** (batch and streaming) that write both stores from one definition.

**What it solves.**
- Training-serving skew, because one definition feeds both paths.
- Label leakage, through as-of joins.
- Reuse of features across teams.
- Backfills of new features over history.
- Freshness and quality monitoring.

**Trade-offs.**
- Streaming features are fresher but cost more.
- Online and offline values can still diverge if materialization lags.
- TTLs, entity-key design and high-cardinality storage cost all need care.
- For a small team or a single model, logging served features and training on those logs gives most of the benefit with far less infrastructure.

**For LLM systems,** the analogues are the retrieval index, user memory and prompt-context builders. They need the same versioning and point-in-time discipline. An eval that rebuilds context from today's index does not replay what the model actually saw.""",
        "key_points": [
            "offline store (historical values for training) + online store (low-latency latest values) + registry of definitions",
            "one definition materialized to both stores prevents training-serving skew",
            "point-in-time (as-of) joins prevent label leakage when building training sets",
            "enables reuse, backfills and freshness monitoring; may be overkill for small teams (log-and-train is the lightweight alternative)",
        ],
    },
    {
        "id": "sys-reproducibility",
        "type": "recall",
        "track": "systems",
        "concept": "Production ML",
        "title": "Sources of non-determinism and reproducible experiments",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""A colleague cannot reproduce your fine-tuning result: same code, different numbers. List the sources of non-determinism in training and in LLM evaluation, and what you would put in place.""",
        "answer": r"""**Sources.**
- **Seeds:** initialization, data order, dropout, augmentation, sampling.
- **GPU kernels:** atomics in scatter, `index_add` and some backward passes; cuDNN autotuning that picks different algorithms; split-K matmuls.
- **Reduction order.** Floating-point addition is not associative, so a different GPU count, batch size or parallel layout changes the numbers.
- **Library, driver and hardware versions.**
- **The data pipeline:** worker-dependent shuffle order, or a dataset that changed underneath you.
- **LLM inference.** Even at temperature 0, outputs vary because kernels are not batch-invariant (results depend on what else is in the batch), and MoE routing can differ. Hosted APIs also change versions silently.

**Practices.**
- Pin the container image, lockfiles and git commit; hash data snapshots.
- Log the full config and every seed.
- Save RNG states in checkpoints so a resumed run matches.
- Enable deterministic modes when debugging: `torch.use_deterministic_algorithms(True)`, set `CUBLAS_WORKSPACE_CONFIG`, turn cuDNN benchmark off.
- Cache API responses, and record the model version and date.

**Two levels of reproducibility.**
- *Bitwise* reproducibility is for debugging and is expensive.
- *Statistical* reproducibility is what claims need: several seeds, mean ± CI, and the same harness version. If an effect does not survive 3-5 seeds, it is not a result.""",
        "key_points": [
            "seeds control init, data order, dropout and sampling, but not everything",
            "nondeterministic GPU kernels (atomics, autotuned algorithms) and floating-point non-associativity under different parallel layouts or batch sizes",
            "LLM inference at temperature 0 can still vary (batch-dependent kernels, MoE routing, silent API model updates)",
            "pin environment (container, lockfiles, commit, data hashes), log configs/seeds, save RNG state, deterministic flags for debugging",
            "statistical reproducibility via multiple seeds and CIs, distinct from bitwise reproducibility",
        ],
    },
    {
        "id": "sys-test-in-production",
        "type": "recall",
        "track": "systems",
        "concept": "Production ML",
        "title": "Shadow, canary, A/B, interleaving and bandits for model rollout",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""A new model beats the current one offline. Compare shadow deployment, canary release, A/B testing, interleaving and bandits as ways to test it in production. For each, say what it measures, the risk to users, how much traffic and time it needs, and when you would use it.""",
        "answer": r"""**Shadow deployment.** The new model receives a copy of live traffic, and its outputs are logged but never shown.
- Measures: system behaviour (latency, errors, cost), prediction agreement, crashes on real inputs, training-serving skew.
- Risk: zero user risk, but double inference cost.
- Blind spot: it cannot measure user response.
- Use it first, for every model.

**Canary release.** Route a small, growing slice of traffic (1%, then 5%, then 25%) to the new model, with automatic rollback on guardrail regressions (errors, latency, complaints).
- It is a safety mechanism, not a statistically powered comparison.

**A/B test.** Randomize users between models and compare the pre-registered primary metric with adequate power.
- Measures: causal effect on business metrics.
- Costs: weeks of traffic for small effects, exposure of half the users to a possibly worse model, and care about novelty effects and interference.

**Interleaving (ranking and recommendation).** Merge both rankers' results into one list for the *same* user (team-draft: the rankers alternately pick their next-best item, with a coin flip deciding who picks first) and credit clicks to the ranker that contributed the clicked item.
- Each user is their own control, so it detects preference with far less traffic than A/B; Netflix reported orders of magnitude fewer users.
- It measures preference, not the business metric. Use it to prune candidates, then confirm the winners with A/B.

**Bandits.** Shift traffic toward the better model while still learning (Thompson sampling, UCB), which minimizes regret during the test.
- Good for many variants or short-lived decisions.
- Needs fast reward feedback, and it complicates unbiased effect estimates and long-term metrics.

**Typical pipeline:** offline eval, then shadow, then canary, then A/B or interleaving, then full rollout, with a long-term holdout.""",
        "key_points": [
            "shadow: mirrored traffic, outputs not shown; checks latency, errors, skew and agreement at zero user risk but cannot measure user response",
            "canary: small ramping traffic slice with automatic rollback on guardrails; a safety gate, not a powered comparison",
            "A/B: randomized users and causal effect on the primary metric; needs power and time, watch novelty and interference",
            "interleaving: blend both rankers' results for the same user (team-draft) and credit clicks; far more sensitive but measures preference, so confirm with A/B",
            "bandits: adaptive allocation that minimizes regret; needs fast feedback, complicates unbiased estimation",
        ],
        "source": "https://github.com/alirezadir/Machine-Learning-Interviews/blob/main/src/MLSD/ml-system-design.md",
        "links": [{"label": "ML system design checklist (GitHub)", "url": "https://github.com/alirezadir/Machine-Learning-Interviews/blob/main/src/MLSD/ml-system-design.md"}],
    },
]
