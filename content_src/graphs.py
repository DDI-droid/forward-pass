# Graphs & GNNs track: spectral view, message passing, expressivity, PageRank, label propagation.

ITEMS = [
    # ------------------------------------------------------------------ code
    {
        "id": "gnn-sym-norm-adj",
        "type": "code",
        "track": "graphs",
        "concept": "Spectral view",
        "title": "Symmetric normalized adjacency with self-loops",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `sym_norm_adj(A)` returning the GCN propagation matrix
$$\hat A = \tilde D^{-1/2}\,\tilde A\,\tilde D^{-1/2},\qquad \tilde A = A + I,\quad \tilde D_{ii} = \sum_j \tilde A_{ij}.$$

- `A`: symmetric `(N, N)` array with zero diagonal (entries 0/1 or non-negative weights).
- Return a float `(N, N)` array. Isolated nodes must work (they get $\tilde D_{ii} = 1$).

**Example**
```
sym_norm_adj(np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]]))
  -> [[1. , 0. , 0. ],
      [0. , 0.5, 0.5],
      [0. , 0.5, 0.5]]
```""",
        "starter": "def sym_norm_adj(A):\n    import numpy as np\n    pass\n",
        "solution": "def sym_norm_adj(A):\n    import numpy as np\n    A = np.asarray(A, dtype=float)\n    At = A + np.eye(A.shape[0])\n    dinv = 1.0 / np.sqrt(At.sum(axis=1))\n    return dinv[:, None] * At * dinv[None, :]\n",
        "tests": [
            {"call": "sym_norm_adj(np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]]))", "expect": "np.array([[1., 0., 0.], [0., 0.5, 0.5], [0., 0.5, 0.5]])"},
            {"call": "sym_norm_adj(np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]))", "expect": "np.array([[0.5, 1/np.sqrt(6), 0.], [1/np.sqrt(6), 1/3, 1/np.sqrt(6)], [0., 1/np.sqrt(6), 0.5]])"},
            {"call": "sym_norm_adj(np.array([[0., 2.], [2., 0.]]))", "expect": "np.array([[1/3, 2/3], [2/3, 1/3]])", "hidden": True},
            {"call": "(lambda M: sym_norm_adj(np.triu(M, 1) + np.triu(M, 1).T))((np.random.rand(7, 7) < 0.4).astype(float))", "check": "np.allclose(out, out.T) and abs(np.linalg.eigvalsh(out).max() - 1) < 1e-9 and np.linalg.eigvalsh(out).min() > -1", "hidden": True},
        ],
        "answer": r"""Row and column scaling by $\tilde d^{-1/2}$ via broadcasting; never form the dense diagonal inverse in real code, use sparse ops ($O(|E|)$).

Why this form: $\hat A_{ij} = \tilde A_{ij}/\sqrt{\tilde d_i\tilde d_j}$ is symmetric (unlike the random-walk $\tilde D^{-1}\tilde A$), its eigenvalues lie in $(-1, 1]$ with top eigenvector $\propto \tilde D^{1/2}\mathbf 1$, so repeated multiplication neither explodes nor vanishes. Self-loops keep each node's own features in the average and shrink the spectrum away from $-1$, making the filter low-pass (Kipf and Welling's "renormalization trick"). Without them, $I + D^{-1/2}AD^{-1/2}$ has eigenvalues in $[0, 2]$, unstable when stacked. Isolated nodes would divide by zero without the self-loop.""",
        "links": [{"label": "Kipf & Welling 2016 (GCN)", "url": "https://arxiv.org/abs/1609.02907"}],
    },
    {
        "id": "gnn-gcn-layer",
        "type": "code",
        "track": "graphs",
        "concept": "Message passing",
        "title": "GCN layer forward pass",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement one graph convolution layer
$$H = \mathrm{ReLU}\big(\hat A X W + b\big),\qquad \hat A = \tilde D^{-1/2}(A + I)\tilde D^{-1/2}.$$

Signature: `gcn_layer(A, X, W, b=None, relu=True)`.
- `A`: `(N, N)` symmetric adjacency, zero diagonal. `X`: `(N, F)`. `W`: `(F, F_out)`. `b`: `(F_out,)` or `None`.
- If `relu` is False, return the pre-activation. Return `(N, F_out)`.

**Example**
```
gcn_layer(np.array([[0, 1], [1, 0]]), np.array([[1.], [3.]]), np.array([[1., -1.]]))
  -> [[2., 0.],
      [2., 0.]]      # A_hat = [[.5,.5],[.5,.5]], A_hat X = [[2],[2]]
```""",
        "starter": "def gcn_layer(A, X, W, b=None, relu=True):\n    import numpy as np\n    pass\n",
        "solution": "def gcn_layer(A, X, W, b=None, relu=True):\n    import numpy as np\n    A = np.asarray(A, dtype=float)\n    At = A + np.eye(A.shape[0])\n    dinv = 1.0 / np.sqrt(At.sum(axis=1))\n    Ah = dinv[:, None] * At * dinv[None, :]\n    H = Ah @ np.asarray(X, dtype=float) @ np.asarray(W, dtype=float)\n    if b is not None:\n        H = H + np.asarray(b, dtype=float)\n    return np.maximum(H, 0.0) if relu else H\n",
        "tests": [
            {"call": "gcn_layer(np.array([[0, 1], [1, 0]]), np.array([[1.], [3.]]), np.array([[1., -1.]]))", "expect": "np.array([[2., 0.], [2., 0.]])"},
            {"call": "gcn_layer(np.array([[0,1,1,0],[1,0,1,0],[1,1,0,1],[0,0,1,0]]), np.array([[1.,0.],[0.,1.],[1.,1.],[2.,-1.]]), np.array([[1.,-1.,0.5],[0.5,2.,-1.]]))", "expect": "np.array([[0.9330127018922194, 0.6220084679281462, 0.0], [0.9330127018922194, 0.6220084679281462, 0.0], [1.33834278778213, 0.0, 0.437769213889141], [1.2803300858899105, 0.0, 0.8232233047033631]])"},
            {"call": "gcn_layer(np.array([[0,1,1,0],[1,0,1,0],[1,1,0,1],[0,0,1,0]]), np.array([[1.,0.],[0.,1.],[1.,1.],[2.,-1.]]), np.array([[1.,-1.,0.5],[0.5,2.,-1.]]), b=np.array([0.1,-0.2,0.3]))", "expect": "np.array([[1.0330127018922195, 0.4220084679281462, 0.0], [1.0330127018922195, 0.4220084679281462, 0.0], [1.43834278778213, 0.0, 0.737769213889141], [1.3803300858899106, 0.0, 1.123223304703363]])", "hidden": True},
            {"call": "gcn_layer(np.array([[0,1,1,0],[1,0,1,0],[1,1,0,1],[0,0,1,0]]), np.array([[1.,0.],[0.,1.],[1.,1.],[2.,-1.]]), np.array([[1.,-1.,0.5],[0.5,2.,-1.]]), relu=False)", "expect": "np.array([[0.9330127018922194, 0.6220084679281462, -0.3110042339640731], [0.9330127018922194, 0.6220084679281462, -0.3110042339640731], [1.33834278778213, -0.875538427778282, 0.437769213889141], [1.2803300858899105, -1.6464466094067263, 0.8232233047033631]])", "hidden": True},
            {"call": "gcn_layer(np.zeros((3, 3)), np.array([[1., 2.], [3., 4.], [-5., 6.]]), np.eye(2))", "expect": "np.array([[1., 2.], [3., 4.], [0., 6.]])", "hidden": True},
        ],
        "answer": r"""Compute $\hat A$ once (it is fixed per graph), then $\hat A (XW)$. Order matters for cost: if $F_\text{out} < F$, multiply $XW$ first so the sparse propagation runs on the narrower matrix: $O(|E|\,F_\text{out} + N F F_\text{out})$.

Interpretation: each node takes a degree-normalized weighted mean of itself and its neighbours (weights $1/\sqrt{\tilde d_i\tilde d_j}$), then a shared linear map and nonlinearity. One layer = 1-hop receptive field; $k$ layers = $k$ hops. It is transductive in the original paper (full-graph $\hat A$), but the layer itself applies to any graph. Spectrally it is a fixed first-order low-pass filter, which is why deep stacks over-smooth. With no edges it reduces to an MLP on each node (last test).""",
        "links": [{"label": "Kipf & Welling 2016 (GCN)", "url": "https://arxiv.org/abs/1609.02907"}],
    },
    {
        "id": "gnn-sage-mean",
        "type": "code",
        "track": "graphs",
        "concept": "Message passing",
        "title": "GraphSAGE mean aggregator layer",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement a GraphSAGE layer with the mean aggregator:
$$m_v = \frac{1}{|N(v)|}\sum_{u\in N(v)} x_u,\qquad h_v = \mathrm{ReLU}\big(x_v W_\text{self} + m_v W_\text{neigh}\big),\qquad h_v \leftarrow \frac{h_v}{\|h_v\|_2}.$$

Signature: `sage_mean(A, X, W_self, W_neigh)`.
- `A`: `(N, N)` 0/1 adjacency, zero diagonal (row $v$ lists $N(v)$). `X`: `(N, F)`. `W_self`, `W_neigh`: `(F, F_out)`.
- A node with no neighbours uses $m_v = 0$. A row whose $h_v$ is all zeros stays all zeros (no division by zero).
- Return `(N, F_out)`.

**Example**
```
sage_mean(np.array([[0, 1], [1, 0]]), np.array([[3., 0.], [0., 4.]]), np.eye(2), np.zeros((2, 2)))
  -> [[1., 0.],
      [0., 1.]]
```""",
        "starter": "def sage_mean(A, X, W_self, W_neigh):\n    import numpy as np\n    pass\n",
        "solution": "def sage_mean(A, X, W_self, W_neigh):\n    import numpy as np\n    A = np.asarray(A, dtype=float)\n    X = np.asarray(X, dtype=float)\n    deg = A.sum(axis=1, keepdims=True)\n    M = np.divide(A @ X, deg, out=np.zeros_like(A @ X), where=deg > 0)\n    H = np.maximum(X @ W_self + M @ W_neigh, 0.0)\n    nrm = np.linalg.norm(H, axis=1, keepdims=True)\n    return np.divide(H, nrm, out=np.zeros_like(H), where=nrm > 0)\n",
        "tests": [
            {"call": "sage_mean(np.array([[0, 1], [1, 0]]), np.array([[3., 0.], [0., 4.]]), np.eye(2), np.zeros((2, 2)))", "expect": "np.array([[1., 0.], [0., 1.]])"},
            {"call": "sage_mean(np.array([[0,1,1,0],[1,0,0,0],[1,0,0,0],[0,0,0,0]]), np.array([[1.,2.],[3.,0.],[-1.,1.],[0.5,0.5]]), np.eye(2), np.array([[0.5,-1.],[1.,0.5]]))", "expect": "np.array([[0.847998304005088, 0.52999894000318], [1.0, 0.0], [0.8320502943378437, 0.5547001962252291], [0.7071067811865475, 0.7071067811865475]])"},
            {"call": "sage_mean(np.array([[0, 1], [1, 0]]), np.array([[-1., -1.], [-2., -2.]]), np.eye(2), np.eye(2))", "expect": "np.array([[0., 0.], [0., 0.]])", "hidden": True},
            {"call": "sage_mean(np.array([[0,1,1],[1,0,0],[1,0,0]]), np.array([[0.],[2.],[4.]]), np.zeros((1, 1)), np.array([[1.]]))", "expect": "np.array([[1.], [0.], [0.]])", "hidden": True},
            {"call": "sage_mean((lambda M: np.triu(M, 1) + np.triu(M, 1).T)((np.random.rand(6, 6) < 0.5).astype(float)), np.random.randn(6, 3), np.random.randn(3, 4), np.random.randn(3, 4))", "check": "out.shape == (6, 4) and bool(np.all(out >= 0)) and bool(np.all((np.abs(np.linalg.norm(out, axis=1) - 1) < 1e-9) | (np.linalg.norm(out, axis=1) == 0)))", "hidden": True},
        ],
        "answer": r"""`A @ X` sums neighbour features; divide by degree with a guarded division. Separate self and neighbour weights equal the paper's $W[x_v \,\|\, m_v]$ (concatenation), which lets the layer treat "me" and "my neighbourhood" differently, unlike GCN's single weight on a mixed average. Cost $O(|E|F + NFF_\text{out})$.

GraphSAGE is **inductive**: weights are shared functions of local neighbourhoods, so they apply to unseen nodes and graphs. At scale it samples a fixed number of neighbours per layer (e.g. 25 then 10) to bound the cost of the exponentially growing receptive field, trading variance for speed. Mean aggregation keeps only the neighbour feature *distribution*, not multiplicities, so it is strictly weaker than sum (GIN) for distinguishing structure; max-pool and LSTM aggregators were alternatives in the paper. L2-normalizing outputs stabilizes unsupervised (random-walk) training.""",
        "links": [{"label": "Hamilton et al. 2017 (GraphSAGE)", "url": "https://arxiv.org/abs/1706.02216"}],
    },
    {
        "id": "gnn-gat-coefficients",
        "type": "code",
        "track": "graphs",
        "concept": "Message passing",
        "title": "GAT attention coefficients for one node",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""For a single-head GAT layer, compute the attention coefficients of node $i$:
$$z = HW,\qquad e_{ij} = \mathrm{LeakyReLU}\big(a^\top [z_i \,\|\, z_j]\big),\qquad \alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k\in N(i)\cup\{i\}}\exp(e_{ik})}.$$

Signature: `gat_attention(H, W, a, A, i, slope=0.2)`.
- `H`: `(N, F)`, `W`: `(F, F')`, `a`: `(2F',)` (first half multiplies $z_i$, second half $z_j$), `A`: `(N, N)` 0/1 adjacency, `i`: node index.
- Neighbourhood is $N(i)\cup\{i\}$ (always include the self-loop). LeakyReLU uses negative slope `slope`.
- Return a length-`N` array: $\alpha_{ij}$ for $j$ in the neighbourhood, 0 elsewhere. Use a stable softmax.

**Example**
```
gat_attention(np.eye(2), np.eye(2), np.array([0., 0., 1., 0.]), np.array([[0, 1], [1, 0]]), 0)
  -> array([0.73105858, 0.26894142])    # e_00 = 1, e_01 = 0
```""",
        "starter": "def gat_attention(H, W, a, A, i, slope=0.2):\n    import numpy as np\n    pass\n",
        "solution": "def gat_attention(H, W, a, A, i, slope=0.2):\n    import numpy as np\n    z = np.asarray(H, dtype=float) @ np.asarray(W, dtype=float)\n    a = np.asarray(a, dtype=float)\n    Fp = z.shape[1]\n    mask = np.asarray(A)[i] != 0\n    mask = mask.copy()\n    mask[i] = True\n    e = z[i] @ a[:Fp] + z @ a[Fp:]\n    e = np.where(e > 0, e, slope * e)\n    e = np.where(mask, e, -np.inf)\n    e = e - e[mask].max()\n    w = np.where(mask, np.exp(e), 0.0)\n    return w / w.sum()\n",
        "tests": [
            {"call": "gat_attention(np.eye(2), np.eye(2), np.array([0., 0., 1., 0.]), np.array([[0, 1], [1, 0]]), 0)", "expect": "np.array([0.7310585786300049, 0.2689414213699951])"},
            {"call": "gat_attention(np.array([[1.,0.],[0.,1.],[1.,1.],[-1.,2.]]), np.array([[1.,0.5],[-0.5,1.]]), np.array([1.,-1.,0.5,2.]), np.array([[0,1,1,0],[1,0,0,1],[1,0,0,1],[0,1,1,0]]), 0)", "expect": "np.array([0.12439933636299548, 0.15973190970917378, 0.7158687539278308, 0.0])"},
            {"call": "gat_attention(np.array([[1.,0.],[0.,1.],[1.,1.],[-1.,2.]]), np.array([[1.,0.5],[-0.5,1.]]), np.array([1.,-1.,0.5,2.]), np.array([[0,1,1,0],[1,0,0,1],[1,0,0,1],[0,1,1,0]]), 3)", "expect": "np.array([0.0, 0.29401993697389367, 0.3968854015271517, 0.30909466149895465])", "hidden": True},
            {"call": "gat_attention(np.eye(3), np.eye(3), np.ones(6), np.zeros((3, 3)), 1)", "expect": "np.array([0., 1., 0.])", "hidden": True},
            {"call": "gat_attention(np.array([[1.], [2.], [3.]]), np.array([[1.]]), np.array([0., 1000.]), np.ones((3, 3)) - np.eye(3), 0)", "check": "np.all(np.isfinite(out)) and abs(out.sum() - 1) < 1e-9 and out[2] > 0.999", "hidden": True},
        ],
        "answer": r"""Because $a^\top[z_i\|z_j] = a_1^\top z_i + a_2^\top z_j$, all scores for node $i$ come from two vectorized products; mask non-neighbours with $-\infty$ before a max-subtracted softmax. A full layer then outputs $h_i' = \sigma(\sum_j \alpha_{ij} z_j)$, usually with $K$ heads concatenated (averaged in the last layer). Cost $O(|E|F')$ per head.

The scoring is "static" attention: with LeakyReLU applied after the linear sum, and LeakyReLU is strictly increasing, so the ranking of keys $j$ (by $a_2^\top z_j$) is the same for every query $i$, so GAT cannot express query-dependent rankings; GATv2 fixes this by applying the nonlinearity before $a$: $a^\top\mathrm{LeakyReLU}(W[h_i\|h_j])$. Unlike GCN's fixed $1/\sqrt{d_id_j}$ weights, $\alpha$ is learned and data-dependent, but softmax normalization still makes the aggregation a weighted mean, so it loses neighbourhood-size information (not more expressive than 1-WL).""",
        "links": [{"label": "Velickovic et al. 2017 (GAT)", "url": "https://arxiv.org/abs/1710.10903"}],
    },
    {
        "id": "gnn-pagerank",
        "type": "code",
        "track": "graphs",
        "concept": "Graph algorithms",
        "title": "PageRank by power iteration with dangling nodes",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `pagerank(A, d=0.85, tol=1e-12, max_iter=10000)` for a directed graph.

- `A[i, j] > 0` is an edge $i\to j$ with weight `A[i, j]`; a surfer at $i$ follows an out-edge with probability proportional to its weight.
- **Dangling nodes** (no out-edges) jump to a uniformly random node.
- With probability $1-d$ the surfer teleports uniformly.
- Iterate $r \leftarrow \frac{1-d}{N}\mathbf 1 + d\,\big(P^\top r + \frac{\sum_{k\in\text{dangling}} r_k}{N}\mathbf 1\big)$ from $r = \mathbf 1/N$ until the L1 change is below `tol`.

Return `r` as a length-`N` array summing to 1.

**Example**
```
pagerank(np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]]))  -> array([1/3, 1/3, 1/3])   # a directed cycle
```""",
        "starter": "def pagerank(A, d=0.85, tol=1e-12, max_iter=10000):\n    import numpy as np\n    pass\n",
        "solution": "def pagerank(A, d=0.85, tol=1e-12, max_iter=10000):\n    import numpy as np\n    A = np.asarray(A, dtype=float)\n    N = A.shape[0]\n    out = A.sum(axis=1)\n    dang = out == 0\n    P = np.divide(A, out[:, None], out=np.zeros_like(A), where=out[:, None] > 0)\n    r = np.full(N, 1.0 / N)\n    for _ in range(max_iter):\n        new = (1 - d) / N + d * (P.T @ r + r[dang].sum() / N)\n        if np.abs(new - r).sum() < tol:\n            r = new\n            break\n        r = new\n    return r / r.sum()\n",
        "tests": [
            {"call": "pagerank(np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]]))", "expect": "np.array([1/3, 1/3, 1/3])"},
            {"call": "pagerank(np.array([[0, 1, 1], [0, 0, 1], [1, 0, 0]]))", "expect": "np.array([0.38778971170152626, 0.2148106274731487, 0.397399660825325])", "tol": 1e-8},
            {"call": "pagerank(np.array([[0,1,1,0],[0,0,1,0],[0,0,0,0],[1,0,0,0]]))", "expect": "np.array([0.2329736409215052, 0.22494549518704793, 0.41614916609603864, 0.12593169779540822])", "tol": 1e-8, "hidden": True},
            {"call": "pagerank(np.array([[0, 1, 1], [0, 0, 1], [1, 0, 0]]), d=0.5)", "expect": "np.array([0.358974358974359, 0.2564102564102564, 0.38461538461538464])", "tol": 1e-8, "hidden": True},
            {"call": "pagerank(np.zeros((4, 4)))", "expect": "np.full(4, 0.25)", "hidden": True},
            {"call": "pagerank(np.array([[0., 3., 1.], [0., 0., 1.], [1., 0., 0.]]))", "check": "abs(out.sum() - 1) < 1e-9 and np.allclose(out, 0.05 + 0.85 * np.array([[0., .75, .25], [0., 0., 1.], [1., 0., 0.]]).T @ out, atol=1e-9)", "hidden": True},
        ],
        "answer": r"""PageRank is the stationary distribution of the Google matrix $G = dP' + \frac{1-d}{N}\mathbf 1\mathbf 1^\top$, where $P'$ is $P$ with dangling rows replaced by uniform rows. Teleportation makes the chain irreducible and aperiodic, so the stationary distribution is unique, and power iteration converges geometrically at rate $d$ (the second eigenvalue of $G$ has modulus $\le d$): about $\log(\text{tol})/\log d$ iterations, each $O(|E|)$ with sparse $P$.

Pitfalls: forgetting dangling mass makes $\sum r$ leak below 1 every step (renormalizing at the end hides a wrong answer only partially); row-normalize before transposing; division by zero on dangling rows. Equivalent closed form: $r = \frac{1-d}{N}(I - dP'^\top)^{-1}\mathbf 1$. Personalized PageRank replaces the uniform teleport with a seed distribution; APPNP uses exactly this propagation ($Z \leftarrow (1-\alpha)\hat AZ + \alpha H$) to get large receptive fields in GNNs without over-smoothing.""",
    },
    {
        "id": "gnn-laplacian-energy",
        "type": "code",
        "track": "graphs",
        "concept": "Spectral view",
        "title": "Graph Laplacian and its quadratic form",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `laplacian_energy(A, X)` returning `(L, energy)` where $L = D - A$ is the combinatorial Laplacian of the undirected weighted graph `A` and
$$\text{energy} = \mathrm{tr}(X^\top L X) = \sum_{\{i,j\}\in E} w_{ij}\,\|x_i - x_j\|^2 .$$

- `A`: symmetric `(N, N)` non-negative weights, zero diagonal.
- `X`: either a length-`N` vector or an `(N, F)` matrix. Return `energy` as a float.

**Example**
```
laplacian_energy(np.array([[0,1,0],[1,0,1],[0,1,0]]), np.array([1., 2., 4.]))
  -> (array([[ 1., -1.,  0.], [-1.,  2., -1.], [ 0., -1.,  1.]]), 5.0)   # (2-1)^2 + (4-2)^2
```""",
        "starter": "def laplacian_energy(A, X):\n    import numpy as np\n    pass\n",
        "solution": "def laplacian_energy(A, X):\n    import numpy as np\n    A = np.asarray(A, dtype=float)\n    L = np.diag(A.sum(axis=1)) - A\n    X = np.asarray(X, dtype=float)\n    if X.ndim == 1:\n        X = X[:, None]\n    return L, float(np.trace(X.T @ L @ X))\n",
        "tests": [
            {"call": "laplacian_energy(np.array([[0,1,0],[1,0,1],[0,1,0]]), np.array([1., 2., 4.]))", "expect": "(np.array([[1., -1., 0.], [-1., 2., -1.], [0., -1., 1.]]), 5.0)"},
            {"call": "laplacian_energy(np.array([[0., 2.], [2., 0.]]), np.array([1., 3.]))[1]", "expect": "8.0"},
            {"call": "laplacian_energy(np.array([[0,1,0],[1,0,1],[0,1,0]]), np.array([[1., 0.], [2., 1.], [4., 1.]]))[1]", "expect": "6.0", "hidden": True},
            {"call": "laplacian_energy(np.array([[0,1,0,0],[1,0,0,0],[0,0,0,1],[0,0,1,0]]), np.array([5., 5., -2., -2.]))[1]", "expect": "0.0", "hidden": True},
            {"call": "(lambda W, x: (laplacian_energy(W, x)[1], sum(W[i, j] * (x[i] - x[j]) ** 2 for i in range(6) for j in range(i + 1, 6))))((lambda M: np.triu(M, 1) + np.triu(M, 1).T)(np.random.rand(6, 6)), np.random.randn(6))", "check": "abs(out[0] - out[1]) < 1e-9", "hidden": True},
        ],
        "answer": r"""$x^\top Lx = \sum_i d_i x_i^2 - \sum_{i,j} w_{ij}x_ix_j = \tfrac12\sum_{i,j}w_{ij}(x_i - x_j)^2$, so $L$ is PSD and the quadratic form (Dirichlet energy) measures how non-smooth a signal is over the graph. Consequences interviewers probe:
- $L\mathbf 1 = 0$; the multiplicity of eigenvalue 0 equals the number of connected components (indicator vectors span the null space; last test is zero energy on a per-component constant signal).
- Eigenvectors with small eigenvalues are smooth "low frequencies" (the Fiedler vector, for $\lambda_2$, gives spectral partitioning; $\lambda_2$ is the algebraic connectivity).
- Normalized versions: $L_\text{sym} = I - D^{-1/2}AD^{-1/2}$ with spectrum in $[0,2]$.
- GCN propagation is a low-pass filter; over-smoothing is Dirichlet energy of the features decaying to 0 with depth; Laplacian regularization $\lambda\,\mathrm{tr}(F^\top LF)$ is the classic semi-supervised smoothness prior.""",
    },
    {
        "id": "gnn-label-propagation",
        "type": "code",
        "track": "graphs",
        "concept": "Graph algorithms",
        "title": "Label propagation with clamping",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement iterative label propagation (Zhu and Ghahramani style).

Signature: `label_propagation(A, labels, n_classes, n_iter)`.
- `A`: `(N, N)` symmetric non-negative adjacency. `labels`: int array length `N`, class id for labeled nodes and `-1` for unlabeled.
- Initialize $F \in \mathbb R^{N\times C}$: one-hot rows for labeled nodes, zeros for unlabeled.
- Repeat `n_iter` times, **synchronously**: $F \leftarrow D^{-1}AF$ (each node takes the weighted mean of its neighbours' previous rows; a node with degree 0 gets a zero row), then reset labeled rows to their one-hot labels.
- Return $F$ as `(N, C)`.

**Example** (path 0-1-2-3-4, ends labeled 0 and 1; the harness provides its adjacency as `A_path5`)
```
label_propagation(A_path5, np.array([0, -1, -1, -1, 1]), 2, 1)
  -> [[1, 0], [.5, 0], [0, 0], [0, .5], [0, 1]]
```""",
        "starter": "def label_propagation(A, labels, n_classes, n_iter):\n    import numpy as np\n    pass\n",
        "solution": "def label_propagation(A, labels, n_classes, n_iter):\n    import numpy as np\n    A = np.asarray(A, dtype=float)\n    labels = np.asarray(labels)\n    N = A.shape[0]\n    lab = labels >= 0\n    Y = np.zeros((N, n_classes))\n    Y[np.where(lab)[0], labels[lab]] = 1.0\n    deg = A.sum(axis=1, keepdims=True)\n    F = Y.copy()\n    for _ in range(n_iter):\n        AF = A @ F\n        F = np.divide(AF, deg, out=np.zeros_like(AF), where=deg > 0)\n        F[lab] = Y[lab]\n    return F\n",
        "setup": "A_path5 = np.diag(np.ones(4), 1) + np.diag(np.ones(4), -1)\n",
        "tests": [
            {"call": "label_propagation(A_path5, np.array([0, -1, -1, -1, 1]), 2, 1)", "expect": "np.array([[1., 0.], [.5, 0.], [0., 0.], [0., .5], [0., 1.]])"},
            {"call": "label_propagation(A_path5, np.array([0, -1, -1, -1, 1]), 2, 2)", "expect": "np.array([[1., 0.], [.5, 0.], [.25, .25], [0., .5], [0., 1.]])"},
            {"call": "label_propagation(A_path5, np.array([0, -1, -1, -1, 1]), 2, 500)", "expect": "np.array([[1., 0.], [.75, .25], [.5, .5], [.25, .75], [0., 1.]])", "tol": 1e-9, "hidden": True},
            {"call": "label_propagation(np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 0.]]), np.array([2, -1, -1]), 3, 3)", "expect": "np.array([[0., 0., 1.], [0., 0., 1.], [0., 0., 0.]])", "hidden": True},
            {"call": "label_propagation(np.array([[0., 3., 1.], [3., 0., 0.], [1., 0., 0.]]), np.array([-1, 0, 1]), 2, 1)", "expect": "np.array([[.75, .25], [1., 0.], [0., 1.]])", "hidden": True},
        ],
        "answer": r"""Each sweep is one step of a random walk averaged backwards: unlabeled scores become the weighted mean of neighbour scores while labeled nodes are clamped. The fixed point is the **harmonic solution**: $F_U = (D_{UU} - A_{UU})^{-1}A_{UL}Y_L = L_{UU}^{-1}A_{UL}Y_L$, the minimizer of the Dirichlet energy $\mathrm{tr}(F^\top LF)$ with labeled rows fixed; $F_{u,c}$ is the probability that a random walk from $u$ first hits a labeled node of class $c$ (hence the linear interpolation on the path). Iterations cost $O(|E|C)$; convergence is geometric at the spectral radius of $D_{UU}^{-1}A_{UU}$ (< 1 if every component has a labeled node).

Pitfalls: update synchronously (use the old $F$); clamp after every step; unlabeled components without labels stay zero. The Zhou et al. variant $F \leftarrow \alpha SF + (1-\alpha)Y$ with $S$ = symmetric normalized adjacency softly anchors labels instead. Label propagation over GNN outputs ("Correct and Smooth") is a strong cheap baseline.""",
    },
    {
        "id": "gnn-wl-test",
        "type": "code",
        "track": "graphs",
        "concept": "Expressivity",
        "title": "1-WL color refinement test",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Implement the 1-dimensional Weisfeiler-Lehman test: `wl_distinguishes(A1, A2)` returns `True` if color refinement proves the two undirected graphs non-isomorphic, else `False`.

Algorithm (run on both graphs **jointly**, so colors mean the same thing in both):
1. Every node starts with the same color.
2. Each round, a node's new color is an id for the pair (old color, sorted multiset of neighbours' old colors); use one shared table of ids for both graphs.
3. If the color histograms (multiset of colors) of the two graphs differ at any round, including round 0, return `True`.
4. If a round does not increase the total number of distinct colors, the partition is stable: return `False`.

Inputs are `(N1, N1)` and `(N2, N2)` 0/1 symmetric adjacency matrices, zero diagonal. The test harness provides `_adj(n, edges)` (builds an adjacency matrix) and the graphs `two_triangles`, `cycle6`, `star4`, `path4`.

**Example**
```
wl_distinguishes(two_triangles, cycle6)  -> False   # both 2-regular on 6 nodes
wl_distinguishes(star4, path4)          -> True    # degree histograms differ
```""",
        "starter": "def wl_distinguishes(A1, A2):\n    import numpy as np\n    pass\n",
        "solution": "def wl_distinguishes(A1, A2):\n    import numpy as np\n    graphs = [np.asarray(A1), np.asarray(A2)]\n    nbrs = [[list(np.nonzero(A[i])[0]) for i in range(A.shape[0])] for A in graphs]\n    cols = [[0] * A.shape[0] for A in graphs]\n    n_colors = 1\n    while True:\n        if sorted(cols[0]) != sorted(cols[1]):\n            return True\n        sigs = [[(c[i], tuple(sorted(c[j] for j in nb[i]))) for i in range(len(c))] for c, nb in zip(cols, nbrs)]\n        table = {s: k for k, s in enumerate(sorted(set(sigs[0]) | set(sigs[1])))}\n        if len(table) == n_colors:\n            return False\n        n_colors = len(table)\n        cols = [[table[s] for s in sg] for sg in sigs]\n",
        "setup": "def _adj(n, edges):\n    A = np.zeros((n, n), dtype=int)\n    for u, v in edges:\n        A[u, v] = A[v, u] = 1\n    return A\ntwo_triangles = _adj(6, [(0,1),(1,2),(2,0),(3,4),(4,5),(5,3)])\ncycle6 = _adj(6, [(0,1),(1,2),(2,3),(3,4),(4,5),(5,0)])\nstar4 = _adj(4, [(0,1),(0,2),(0,3)])\npath4 = _adj(4, [(0,1),(1,2),(2,3)])\n",
        "tests": [
            {"call": "wl_distinguishes(two_triangles, cycle6)", "expect": "False"},
            {"call": "wl_distinguishes(star4, path4)", "expect": "True"},
            {"call": "wl_distinguishes(_adj(6, [(0,1),(1,2),(2,3),(3,4),(4,5)]), _adj(6, [(0,1),(1,2),(2,0),(3,4),(4,5)]))", "expect": "True", "hidden": True},
            {"call": "wl_distinguishes(_adj(6, [(a, b) for a in range(3) for b in range(3, 6)]), _adj(6, [(0,1),(1,2),(2,0),(3,4),(4,5),(5,3),(0,3),(1,4),(2,5)]))", "expect": "False", "hidden": True},
            {"call": "wl_distinguishes(path4, _adj(4, [(2,0),(0,3),(3,1)]))", "expect": "False", "hidden": True},
            {"call": "wl_distinguishes(_adj(3, [(0,1),(1,2)]), _adj(4, [(0,1),(1,2)]))", "expect": "True", "hidden": True},
        ],
        "answer": r"""Hash (own color, sorted neighbour colors) through one shared dictionary; sorting the signatures before numbering makes ids canonical. Each round refines the partition, so if the count of color classes does not grow it never will: at most $N_1+N_2$ rounds, each $O(|E|\log d)$.

1-WL is sound but incomplete: `True` proves non-isomorphism, `False` proves nothing. It cannot separate regular graphs with equal size and degree (two triangles vs $C_6$; $K_{3,3}$ vs the triangular prism), so it cannot count triangles or detect cycles in general. Message-passing GNNs are at most this powerful (their layer is a learned, relaxed version of this hash); GIN matches it by using injective sum aggregation plus an MLP. Going further needs higher-order $k$-WL / $k$-GNNs, subgraph GNNs, or positional/structural encodings. The P6 vs triangle-plus-P3 test shows why multiple rounds matter: identical degree histograms, split only at round 2.""",
        "links": [{"label": "Xu et al. 2018 (GIN, How Powerful are GNNs?)", "url": "https://arxiv.org/abs/1810.00826"}],
    },
    # ------------------------------------------------------------------ recall / math / puzzle
    {
        "id": "gnn-spectral-vs-spatial",
        "type": "recall",
        "track": "graphs",
        "concept": "Spectral view",
        "title": "Spectral vs spatial GNNs",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Contrast spectral and spatial (message-passing) graph neural networks. What are the practical problems with true spectral filters, and how did ChebNet and GCN bridge the two views?""",
        "answer": r"""**Spectral**: with $L = U\Lambda U^\top$ (normalized Laplacian), the graph Fourier transform is $U^\top x$ and a convolution is $g_\theta \star x = U\,g_\theta(\Lambda)\,U^\top x$. Problems: eigendecomposition costs $O(N^3)$ and each filter application $O(N^2)$; a free filter has $N$ parameters and is not spatially localized; filters are defined in one graph's eigenbasis, so they do not transfer across graphs, and the basis is ambiguous under repeated eigenvalues.

**Bridge**: make $g_\theta$ a polynomial in $L$. ChebNet uses a $K$-order Chebyshev expansion $\sum_k\theta_kT_k(\tilde L)$: exactly $K$-hop localized, $O(K|E|)$, no eigendecomposition. GCN truncates to first order, ties the two coefficients, and adds self-loops with renormalization, giving $\hat AXW$.

**Spatial / message passing**: $h_v' = \phi\big(h_v, \bigoplus_{u\in N(v)}\psi(h_v, h_u, e_{uv})\big)$ with a permutation-invariant aggregator. It is inductive (works on new graphs and nodes), handles edge features and attention, and scales with neighbour sampling. Polynomial spectral filters are a special case. The spectral view is still the main analysis tool (low-pass filtering, over-smoothing, positional encodings from eigenvectors).""",
        "key_points": [
            "spectral convolution: U g(Lambda) U^T x in the Laplacian eigenbasis",
            "costs O(N^3) eigendecomposition, filters not localized, basis-dependent so they do not transfer across graphs",
            "ChebNet: K-order polynomial in L gives K-hop localized filters in O(K|E|) without eigendecomposition",
            "GCN = first-order truncation with tied weights and self-loop renormalization",
            "spatial message passing: permutation-invariant neighbour aggregation, inductive, polynomial filters are a special case",
        ],
    },
    {
        "id": "gnn-gcn-from-chebyshev",
        "type": "math",
        "track": "graphs",
        "concept": "Spectral view",
        "title": "Derive the GCN rule from a first-order spectral filter",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Starting from a first-order Chebyshev filter $g\star x \approx \theta_0 x + \theta_1 \tilde L x$ with $\tilde L = \frac{2}{\lambda_\max}L_\text{sym} - I$, derive the GCN propagation rule $\tilde D^{-1/2}\tilde A\tilde D^{-1/2}XW$. State each approximation and why the renormalization trick is needed.""",
        "answer": r"""1. $L_\text{sym} = I - D^{-1/2}AD^{-1/2}$ has spectrum in $[0, 2]$; approximate $\lambda_\max \approx 2$, so $\tilde L = L_\text{sym} - I = -D^{-1/2}AD^{-1/2}$.
2. Filter: $\theta_0 x - \theta_1 D^{-1/2}AD^{-1/2}x$.
3. Tie parameters $\theta = \theta_0 = -\theta_1$ (fewer parameters, less overfitting): $\theta\,(I + D^{-1/2}AD^{-1/2})x$.
4. $I + D^{-1/2}AD^{-1/2}$ has eigenvalues in $[0,2]$; stacking layers multiplies by it repeatedly, so components with eigenvalue near 2 explode and those near 0 vanish (numerical instability, exploding/vanishing gradients). **Renormalization**: replace it by $\tilde D^{-1/2}\tilde A\tilde D^{-1/2}$ with $\tilde A = A + I$, whose spectrum is in $(-1, 1]$.
5. Generalize to $F$ input channels and $F'$ filters: $H' = \sigma(\hat A H W)$, $W \in \mathbb R^{F\times F'}$.

Since $\hat A = I - \tilde L_\text{sym}$ for the augmented graph, the frequency response is exactly $1 - \tilde\lambda$: a low-pass filter, and adding self-loops shrinks the largest eigenvalue, which is why SGC-style $\hat A^K X$ works as a feature smoother.""",
        "key_points": [
            "approximate lambda_max = 2 so L-tilde = -D^{-1/2} A D^{-1/2}",
            "tie theta_0 = -theta_1 to get theta (I + D^{-1/2} A D^{-1/2})",
            "I + D^{-1/2} A D^{-1/2} has eigenvalues in [0, 2], unstable when stacked",
            "renormalization trick: use D-tilde^{-1/2}(A + I)D-tilde^{-1/2}, spectrum in (-1, 1]",
            "multi-channel form H' = sigma(A_hat H W); acts as a low-pass filter",
        ],
    },
    {
        "id": "gnn-oversmoothing",
        "type": "recall",
        "track": "graphs",
        "concept": "Depth pathologies",
        "title": "Over-smoothing: mechanism and fixes",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Why do deep GCNs often perform worse than 2-layer ones? Explain over-smoothing precisely (what do features converge to?) and list remedies.""",
        "answer": r"""Each GCN layer multiplies by $\hat A = \tilde D^{-1/2}\tilde A\tilde D^{-1/2}$. For a connected graph (self-loops make it aperiodic), $\hat A$ has a single eigenvalue 1 with eigenvector $u \propto \tilde D^{1/2}\mathbf 1$ and all others have $|\lambda| < 1$. So $\hat A^k X \to u\,u^\top X$: every node's feature becomes $\sqrt{\tilde d_i}$ times the **same** vector, keeping only degree information; node classes become inseparable. Equivalently the Dirichlet energy $\mathrm{tr}(H^\top \tilde L H)$ decays geometrically. With weights and ReLUs the same collapse happens exponentially fast unless weight norms grow to compensate (Oono and Suzuki; Cai and Wang).

It is distinct from overfitting and from vanishing gradients, though deep GNNs suffer those too, and from over-squashing (a bottleneck problem).

**Remedies**: keep message passing shallow and decouple propagation from depth (SGC, APPNP with personalized-PageRank propagation that mixes in the initial features each step); residual or initial-residual connections and identity mapping (GCNII); jumping-knowledge (combine all layers' outputs); normalization that keeps pairwise distances (PairNorm); DropEdge; gating or attention that can down-weight neighbours. On heterophilous graphs, low-pass smoothing itself hurts, so use separate self/neighbour weights or signed/high-pass filters.""",
        "key_points": [
            "repeated multiplication by A_hat converges to its top eigenvector, proportional to D-tilde^{1/2} 1",
            "node features become identical up to degree scaling, so classes are inseparable",
            "Dirichlet energy of features decays geometrically with depth (low-pass filtering)",
            "distinct from over-squashing and overfitting",
            "fixes: residual / initial residual (APPNP, GCNII), jumping knowledge, PairNorm, DropEdge, decoupled propagation",
        ],
    },
    {
        "id": "gnn-oversquashing",
        "type": "recall",
        "track": "graphs",
        "concept": "Depth pathologies",
        "title": "Over-squashing vs over-smoothing",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""What is over-squashing in message-passing GNNs, how does it differ from over-smoothing, how can it be measured, and how is it mitigated?""",
        "answer": r"""**Over-squashing**: a task needs information from nodes $r$ hops away, so you need $r$ layers, but the $r$-hop receptive field can grow exponentially (trees, small-world graphs) and all of it must pass through fixed-size node vectors and through few bottleneck edges. Long-range signals get compressed and lost (Alon and Yahav 2021), so GNNs underfit long-range tasks even when training error should be zero.

**Measurement**: the sensitivity $\|\partial h_v^{(r)}/\partial x_u\|$ is bounded by weight-norm factors times $(\hat A^{r})_{vu}$ (Topping et al. 2022), which is tiny when $u$ and $v$ are linked only through a bottleneck. Topping et al. relate bottleneck edges to negative (balanced Forman) Ricci curvature; later work ties it to commute time / effective resistance.

**Differences from over-smoothing**: over-smoothing = representations become too similar (a depth/low-pass problem, happens even on well-connected graphs). Over-squashing = information from far nodes cannot get in (a topology/bottleneck problem). Fixes for one can hurt the other: adding edges improves flow but speeds smoothing.

**Mitigation**: graph rewiring (curvature-based SDRF, expander or spectral-gap-increasing rewiring), a fully adjacent last layer, virtual/master nodes, wider hidden states, and global attention (graph transformers), which removes the bottleneck at $O(N^2)$ cost.""",
        "key_points": [
            "exponentially growing receptive field compressed into fixed-size vectors through bottleneck edges",
            "hurts long-range tasks; distinct from over-smoothing (representations collapsing)",
            "Jacobian sensitivity |dh_v/dx_u| bounded by (A_hat^r)_vu, small across bottlenecks",
            "bottlenecks linked to negative curvature (Topping et al.) / high effective resistance",
            "fixes: rewiring (curvature-based, expanders), fully adjacent layer, virtual nodes, graph transformers",
        ],
        "links": [{"label": "Alon & Yahav 2020 (bottleneck of GNNs)", "url": "https://arxiv.org/abs/2006.05205"}],
    },
    {
        "id": "gnn-wl-gin-expressivity",
        "type": "recall",
        "track": "graphs",
        "concept": "Expressivity",
        "title": "WL test, GIN, and why sum aggregation",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""How expressive are message-passing GNNs at distinguishing graphs? Explain the link to the 1-WL test, why GIN uses sum aggregation with an MLP, and give an example where mean and max aggregation fail. How can you go beyond 1-WL?""",
        "answer": r"""A message-passing layer maps (own state, multiset of neighbour states) to a new state, exactly like a WL refinement round, so MPNNs can distinguish at most the graphs 1-WL distinguishes (Xu et al.; Morris et al. 2019). They reach that bound if aggregation and update are **injective on multisets** and the readout is injective too.

**Sum** over (countable) features can be injective with a suitable encoding, and an MLP can approximate the needed functions, giving GIN: $h_v^{k} = \mathrm{MLP}\big((1+\epsilon)h_v^{k-1} + \sum_{u\in N(v)}h_u^{k-1}\big)$, with graph readout by summing node states (concatenated across layers). **Mean** sees only the distribution of neighbour features: $\{a,b\}$ and $\{a,a,b,b\}$ collide. **Max** sees only the set: $\{a,b\}$ and $\{a,a,b\}$ collide. (GCN's degree-normalized mean and GAT's softmax-weighted mean inherit these failures.)

Limits of 1-WL: it fails on regular graphs of equal size and degree (two triangles vs a 6-cycle) and cannot count triangles or longer cycles, which matter for molecules. **Beyond**: higher-order $k$-WL / $k$-GNNs ($O(N^k)$), subgraph GNNs (bags of node-deleted or ego subgraphs), random node identifiers, and positional/structural encodings (Laplacian eigenvectors, random-walk or substructure counts).""",
        "key_points": [
            "MPNNs are at most as powerful as 1-WL at distinguishing non-isomorphic graphs",
            "they match 1-WL when aggregation, update and readout are injective on multisets",
            "GIN: MLP((1+eps) h_v + sum of neighbours), sum readout",
            "mean loses multiplicities ({a,b} vs {a,a,b,b}); max keeps only the set",
            "1-WL fails on equal-degree regular graphs and cannot count cycles; go beyond via k-WL, subgraph GNNs, or positional/structural encodings",
        ],
        "links": [{"label": "Xu et al. 2018 (GIN)", "url": "https://arxiv.org/abs/1810.00826"}],
    },
    {
        "id": "gnn-link-prediction",
        "type": "recall",
        "track": "graphs",
        "concept": "Link prediction",
        "title": "Link prediction with negative sampling, done right",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Describe a GNN link-prediction pipeline: encoder, decoder, loss with negative sampling, how to split edges without leakage, how to evaluate, and a known expressivity problem of node-embedding decoders.""",
        "answer": r"""**Model**: a GNN encodes nodes $z_u$; a decoder scores pairs, $s(u,v) = z_u^\top z_v$, or an MLP on $z_u\odot z_v$, or relation-specific (DistMult) for knowledge graphs.

**Loss**: positives are observed edges; negatives are sampled non-edges (uniformly, or by corrupting one endpoint, optionally degree-weighted or "hard" nearby nodes). BCE: $-\log\sigma(s_{uv}) - \sum_{k=1}^{K}\log\sigma(-s_{uv_k})$. Negative sampling turns an $O(N^2)$ problem into $O(|E|K)$.

**Splits and leakage**: hold out validation/test edges and **remove them from the message-passing graph**; otherwise the target edge is an input. During training, also split train edges into message-passing edges and supervision edges, or the model learns to detect the edge itself. Respect time for temporal graphs (no future edges).

**Evaluation**: AUC against random negatives is inflated because random pairs are easy; use ranking metrics (MRR, Hits@K) against many or hard negatives.

**Expressivity**: node-wise embeddings give automorphic nodes identical $z$, so $s(u,v) = s(u,v')$ even when only one link is plausible. Labeling tricks (SEAL's distance labels on the enclosing subgraph) or pairwise features (common neighbours, Adamic-Adar) fix this; such heuristics are strong baselines.""",
        "key_points": [
            "GNN encoder + pairwise decoder (dot product or MLP)",
            "BCE on positive edges plus K sampled negative non-edges (uniform, corrupted endpoint, or hard negatives)",
            "remove held-out edges from the message-passing graph; split train edges into message vs supervision edges",
            "random-negative AUC is inflated; use MRR / Hits@K with many or hard negatives",
            "automorphic nodes get identical embeddings, so use labeling tricks (SEAL) or pairwise heuristics like common neighbours",
        ],
    },
    {
        "id": "gnn-graph-transformers",
        "type": "recall",
        "track": "graphs",
        "concept": "Graph transformers",
        "title": "Graph transformers and positional encodings",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""A transformer over the node set ignores the graph unless structure is injected. What positional and structural encodings are used, what is tricky about Laplacian eigenvector PEs, and why use a graph transformer at all?""",
        "answer": r"""Full self-attention over nodes is permutation-equivariant but structure-blind; it sees a set.

**Laplacian eigenvector PEs**: use the $k$ eigenvectors of the smallest non-trivial eigenvalues of $L$ as node coordinates (the graph analogue of sinusoidal PEs). Problems: **sign ambiguity** ($v$ and $-v$ are both eigenvectors; handled by random sign flips during training or sign-invariant nets like SignNet), **basis ambiguity** when eigenvalues repeat (any rotation within the eigenspace is valid; BasisNet), instability to small graph changes, and $O(N^3)$ cost for exact eigendecomposition.

**Random-walk structural encodings**: $p_i = [(RW)_{ii}, (RW^2)_{ii}, \dots, (RW^K)_{ii}]$ with $RW = D^{-1}A$, the return probabilities; sign-free and they capture local cycles.

**Attention biases**: Graphormer adds a learned bias $b_{\phi(i,j)}$ indexed by shortest-path distance to attention logits (spatial encoding), degree embeddings to inputs (centrality encoding), and edge-feature encodings along shortest paths.

**Why**: global attention gives every node a one-hop path to every other, avoiding over-squashing and capturing long-range interactions; with PEs it can exceed 1-WL. Costs: $O(N^2)$ attention (use sparse/linear attention or hybrid layers like GPS, which run local message passing and global attention in parallel each layer), and weaker inductive bias on small datasets.""",
        "key_points": [
            "plain attention over nodes is a set model; structure must be injected",
            "Laplacian eigenvector PEs suffer sign ambiguity and basis ambiguity (repeated eigenvalues); fixes: random sign flips, SignNet/BasisNet",
            "random-walk PEs: diagonal return probabilities of powers of D^-1 A, sign-free",
            "Graphormer: shortest-path-distance attention bias, degree (centrality) encoding, edge encodings",
            "benefit: global receptive field avoids over-squashing; cost O(N^2), hybrids like GPS combine MPNN + attention",
        ],
        "links": [{"label": "Ying et al. 2021 (Graphormer)", "url": "https://arxiv.org/abs/2106.05234"}],
    },
    {
        "id": "gnn-trace-a3-triangles",
        "type": "puzzle",
        "track": "graphs",
        "concept": "Spectral view",
        "title": "Closed walks in the diamond graph",
        "difficulty": "easy",
        "priority": 1,
        "prompt": r"""The diamond graph is $K_4$ with one edge removed (4 nodes, 5 edges). Let $A$ be its adjacency matrix. What is $\mathrm{tr}(A^3)$?""",
        "final_answer": "12",
        "accept": ["12", "12.0"],
        "answer": r"""$(A^3)_{ii}$ counts closed walks of length 3 from $i$; each is a triangle traversed from a starting vertex in a direction. A triangle contributes $3\text{ starting nodes}\times 2\text{ directions} = 6$ to the trace, so $\mathrm{tr}(A^3) = 6\times\#\text{triangles}$. Removing one edge from $K_4$ (4 triangles) destroys the two triangles containing that edge, leaving 2. So $\mathrm{tr}(A^3) = 12$. Equivalently $\sum_i \lambda_i^3$. This is a quantity 1-WL-bounded GNNs cannot compute in general.""",
    },
]
