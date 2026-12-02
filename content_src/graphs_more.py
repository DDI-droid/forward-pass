# Graphs & GNNs track, expansion: node embeddings, knowledge graphs, heterogeneous graphs, GIN/readout,
# edge features, scalability, symmetry, algorithmic reasoning. Complements content_src/graphs.py.

ITEMS = [
    # ================================================================== code
    {
        "id": "gnn2-walk-skipgram",
        "type": "code",
        "track": "graphs",
        "concept": "Node embeddings",
        "title": "DeepWalk random walk and skip-gram pairs",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Generate one DeepWalk-style uniform random walk, made deterministic by a list of provided choices, and extract the skip-gram (center, context) training pairs from it.

Signature: `walk_skipgram(adj, start, length, choices, window)`
- `adj`: list of neighbour lists, `adj[u]` in any order (possibly directed, possibly empty).
- Walk: `walk[0] = start`. At step `t = 0, 1, ..., length-2`, let `nb = sorted(adj[walk[-1]])`. If `nb` is empty, stop early; otherwise append `nb[choices[t] % len(nb)]`. The walk has at most `length` nodes.
- Pairs: for each position `i` and each `j` with `1 <= |i - j| <= window` and `0 <= j < len(walk)`, emit `(walk[i], walk[j])`, ordered by `i`, then by `j` ascending. Repeated nodes give repeated or self pairs; keep them.
- Return `(walk, pairs)`: a list of ints and a list of 2-tuples.

**Example**
```
walk_skipgram([[1, 2], [0, 2], [0, 1, 3], [2]], 0, 4, [1, 0, 2], 1)
  -> ([0, 2, 0, 1], [(0, 2), (2, 0), (2, 0), (0, 2), (0, 1), (1, 0)])
```""",
        "starter": "def walk_skipgram(adj, start, length, choices, window):\n    pass\n",
        "solution": """def walk_skipgram(adj, start, length, choices, window):
    walk = [start]
    for t in range(length - 1):
        nb = sorted(adj[walk[-1]])
        if not nb:
            break
        walk.append(nb[choices[t] % len(nb)])
    pairs = []
    for i in range(len(walk)):
        for j in range(max(0, i - window), min(len(walk), i + window + 1)):
            if j != i:
                pairs.append((walk[i], walk[j]))
    return walk, pairs
""",
        "tests": [
            {"call": "walk_skipgram([[1, 2], [0, 2], [0, 1, 3], [2]], 0, 4, [1, 0, 2], 1)", "expect": "([0, 2, 0, 1], [(0, 2), (2, 0), (2, 0), (0, 2), (0, 1), (1, 0)])"},
            {"call": "walk_skipgram([[1], [2], []], 0, 5, [0, 0, 0, 0], 2)", "expect": "([0, 1, 2], [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)])"},
            {"call": "walk_skipgram([[1], [0]], 0, 3, [5, 7], 5)", "expect": "([0, 1, 0], [(0, 1), (0, 0), (1, 0), (1, 0), (0, 0), (0, 1)])", "hidden": True},
            {"call": "walk_skipgram([[1], [0]], 1, 1, [], 3)", "expect": "([1], [])", "hidden": True},
            {"call": "walk_skipgram([[4, 2, 1], [3, 0], [4, 3, 0], [2, 1], [2, 0]], 3, 7, [2, 5, 1, 0, 4, 3], 2)", "expect": "([3, 1, 3, 2, 0, 2, 0], [(3, 1), (3, 3), (1, 3), (1, 3), (1, 2), (3, 3), (3, 1), (3, 2), (3, 0), (2, 1), (2, 3), (2, 0), (2, 2), (0, 3), (0, 2), (0, 2), (0, 0), (2, 2), (2, 0), (2, 0), (0, 0), (0, 2)])", "hidden": True},
        ],
        "answer": r"""Sort each neighbour list so the choice indices are well defined, walk until the length is reached or a dead end, then slide a window over the walk. Cost $O(\text{length}\cdot\deg\log\deg + \text{length}\cdot\text{window})$; pre-sort adjacency once in real code.

**DeepWalk** (Perozzi et al., 2014) treats truncated random walks as sentences and nodes as words, then trains skip-gram: maximize $\log\sigma(z_u^\top z'_v) + \sum_{k}\log\sigma(-z_u^\top z'_{n_k})$ over (center, context) pairs, with negatives $n_k$ drawn from a degree-based noise distribution (DeepWalk originally used hierarchical softmax). Nodes that co-occur within a window on short walks end up with similar embeddings.

This is implicit matrix factorization: Qiu et al. (2018, NetMF) show DeepWalk with negative sampling approximately factorizes a log-transformed, window-averaged random-walk matrix $\log\big(\frac{\mathrm{vol}(G)}{bT}\sum_{r=1}^{T}(D^{-1}A)^rD^{-1}\big)$. The window size $T$ sets how far "similar" reaches.

Pitfalls:
- Index `choices[t]`, not `choices[len(walk)]`.
- Keep repeated pairs: frequency is the training signal.
- Directed graphs can dead-end, so stop the walk early.""",
    },
    {
        "id": "gnn2-node2vec-probs",
        "type": "code",
        "track": "graphs",
        "concept": "Node embeddings",
        "title": "node2vec second-order transition probabilities",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""A node2vec walk has just moved along edge $t \to v$. The unnormalized weight of stepping next to a neighbour $x$ of $v$ is $\alpha_{pq}(t, x)\cdot w_{vx}$, where
$$\alpha_{pq}(t,x) = \begin{cases} 1/p & x = t \quad(\text{return})\\ 1 & x \text{ is a neighbour of } t \quad(d_{tx} = 1)\\ 1/q & \text{otherwise} \quad(d_{tx} = 2).\end{cases}$$

Signature: `node2vec_probs(A, t, v, p, q)`
- `A`: `(N, N)` symmetric non-negative weighted adjacency, zero diagonal; $w_{vx} = A[v, x]$ and $x$ is a neighbour of $v$ iff $A[v, x] > 0$. Assume $A[t, v] > 0$.
- Return a length-`N` float array of transition probabilities from $v$ (0 for non-neighbours of $v$), summing to 1.

**Example** (edges 0-1, 1-2, 1-3, 0-2; walk came from 0 to 1)
```
node2vec_probs(np.array([[0,1,1,0],[1,0,1,1],[1,1,0,0],[0,1,0,0]]), 0, 1, 2.0, 0.5)
  -> array([1/7, 0, 2/7, 4/7])     # weights 1/p = 0.5 (back to 0), 1 (node 2 touches 0), 1/q = 2 (node 3)
```""",
        "starter": "def node2vec_probs(A, t, v, p, q):\n    import numpy as np\n    pass\n",
        "solution": """def node2vec_probs(A, t, v, p, q):
    import numpy as np
    A = np.asarray(A, dtype=float)
    N = A.shape[0]
    w = np.zeros(N)
    for x in range(N):
        if A[v, x] > 0:
            if x == t:
                a = 1.0 / p
            elif A[t, x] > 0:
                a = 1.0
            else:
                a = 1.0 / q
            w[x] = a * A[v, x]
    return w / w.sum()
""",
        "tests": [
            {"call": "node2vec_probs(np.array([[0,1,1,0],[1,0,1,1],[1,1,0,0],[0,1,0,0]]), 0, 1, 2.0, 0.5)", "expect": "np.array([1/7, 0., 2/7, 4/7])"},
            {"call": "node2vec_probs(np.array([[0,1,1,0],[1,0,1,1],[1,1,0,0],[0,1,0,0]]), 0, 1, 1.0, 1.0)", "expect": "np.array([1/3, 0., 1/3, 1/3])"},
            {"call": "node2vec_probs(np.array([[0,1,1,0],[1,0,1,3],[1,1,0,0],[0,3,0,0]]), 0, 1, 2.0, 0.5)", "expect": "np.array([0.5/7.5, 0., 1/7.5, 6/7.5])", "hidden": True},
            {"call": "node2vec_probs(np.array([[0, 1], [1, 0]]), 0, 1, 3.0, 0.2)", "expect": "np.array([1., 0.])", "hidden": True},
            {"call": "node2vec_probs(np.array([[0,1,1,0],[1,0,1,1],[1,1,0,0],[0,1,0,0]]), 0, 1, 1.0, 100.0)", "expect": "np.array([1/2.01, 0., 1/2.01, 0.01/2.01])", "hidden": True},
            {"call": "node2vec_probs(np.array([[0,1,0,0,0],[1,0,1,1,1],[0,1,0,1,0],[0,1,1,0,0],[0,1,0,0,0]]), 2, 1, 0.5, 4.0)", "expect": "np.array([0.07142857142857142, 0.0, 0.5714285714285714, 0.2857142857142857, 0.07142857142857142])", "hidden": True},
        ],
        "answer": r"""Classify each neighbour $x$ of $v$ by its distance from $t$: it is $t$ itself, adjacent to $t$, or two hops away. Multiply the matching factor by the edge weight and normalize. $O(N)$ per step with a dense row, or $O(\deg v)$ with adjacency sets. Check $x = t$ **before** checking adjacency to $t$.

**Meaning of $p$ and $q$:**
- **Return parameter $p$:** low $p$ makes the walk backtrack and stay local; high $p$ discourages revisiting.
- **In-out parameter $q$:** $q > 1$ keeps the walk near $t$ (**BFS-like**), giving embeddings that reflect local structure and **structural equivalence** (roles such as hubs or bridges). $q < 1$ pushes the walk outward (**DFS-like**), giving embeddings that reflect **homophily** and community membership.
- $p = q = 1$ recovers DeepWalk (second visible test).

**Implementation.** Transitions depend on the previous node, so the walk is a Markov chain on **edges**. node2vec precomputes alias tables per directed edge $(t, v)$ for $O(1)$ sampling, at $O(\sum_v \deg(v)^2)$ memory. That is the method's scaling bottleneck on high-degree graphs; rejection sampling avoids it.""",
        "links": [{"label": "Grover & Leskovec 2016 (node2vec)", "url": "https://arxiv.org/abs/1607.00653"}],
    },
    {
        "id": "gnn2-transe-margin",
        "type": "code",
        "track": "graphs",
        "concept": "Knowledge graphs",
        "title": "TransE distances and margin ranking loss",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""TransE models a triple (head, relation, tail) as a translation, $e_h + r \approx e_t$, scoring it by the distance $d(h, r, t) = \|e_h + r - e_t\|_p$ (lower = more plausible). Training uses a margin ranking loss over positive triples paired with corrupted (negative) triples:
$$\mathcal L = \frac1n\sum_{i=1}^n \max\big(0,\ \gamma + d(\text{pos}_i) - d(\text{neg}_i)\big).$$

Signature: `transe_scores(E, R, pos, neg, margin, norm=2)`
- `E`: `(n_entities, k)`, `R`: `(n_relations, k)`. `pos`, `neg`: equal-length lists of `(h, r, t)` index triples; `neg[i]` is paired with `pos[i]`. `norm` is 1 or 2.
- Return `(d_pos, d_neg, loss)`: two float arrays and a float.

**Example**
```
transe_scores(np.array([[0., 0.], [1., 0.], [1., 1.]]), np.array([[1., 0.], [0., 1.]]),
              [(0, 0, 1), (1, 1, 2)], [(0, 0, 2), (2, 1, 0)], 1.5)
  -> (array([0., 0.]), array([1., 2.23606798]), 0.25)     # mean(max(0, 1.5 - 1), max(0, 1.5 - sqrt 5))
```""",
        "starter": "def transe_scores(E, R, pos, neg, margin, norm=2):\n    import numpy as np\n    pass\n",
        "solution": """def transe_scores(E, R, pos, neg, margin, norm=2):
    import numpy as np
    E = np.asarray(E, dtype=float)
    R = np.asarray(R, dtype=float)

    def dist(trips):
        T = np.asarray(trips, dtype=int).reshape(-1, 3)
        return np.linalg.norm(E[T[:, 0]] + R[T[:, 1]] - E[T[:, 2]], ord=norm, axis=1)

    dp, dn = dist(pos), dist(neg)
    return dp, dn, float(np.mean(np.maximum(0.0, margin + dp - dn)))
""",
        "tests": [
            {"call": "transe_scores(np.array([[0., 0.], [1., 0.], [1., 1.]]), np.array([[1., 0.], [0., 1.]]), [(0, 0, 1), (1, 1, 2)], [(0, 0, 2), (2, 1, 0)], 1.5)", "expect": "(np.array([0., 0.]), np.array([1., np.sqrt(5)]), 0.25)"},
            {"call": "transe_scores(np.array([[0., 0.], [1., 0.], [1., 1.]]), np.array([[1., 0.], [0., 1.]]), [(0, 0, 1), (1, 1, 2)], [(0, 0, 2), (2, 1, 0)], 1.5, norm=1)", "expect": "(np.array([0., 0.]), np.array([1., 3.]), 0.25)"},
            {"call": "transe_scores(np.random.randn(5, 3), np.random.randn(2, 3), [(0, 0, 1), (2, 1, 3), (4, 0, 0)], [(0, 0, 3), (2, 1, 4), (1, 0, 0)], 1.0)", "expect": "(np.array([1.756903731452786, 4.35250048190462, 1.5726859412142766]), np.array([2.5244643038280095, 3.336612970745057, 3.7547265412624595]), 0.7494423129281133)", "hidden": True},
            {"call": "transe_scores(np.array([[0., 0.], [3., 4.]]), np.array([[0., 0.]]), [(0, 0, 1)], [(0, 0, 0)], 0.0)", "expect": "(np.array([5.]), np.array([0.]), 5.0)", "hidden": True},
            {"call": "transe_scores(np.random.randn(6, 4), np.random.randn(3, 4), [(1, 2, 3), (5, 0, 4)], [(1, 2, 0), (2, 0, 4)], 2.0, norm=1)", "expect": "(np.array([3.785479483988023, 3.0452832260372817]), np.array([6.754974814216848, 3.7555166173584786]), 0.6448833043394016)", "hidden": True},
        ],
        "answer": r"""Gather head, relation and tail rows with fancy indexing and take a row-wise norm; the hinge is elementwise. Cost $O(nk)$.

**What the loss does.** Positives are pushed to distance below that of their corrupted partner by at least $\gamma$. Once the margin is met the pair gives no gradient, which is why hard negatives matter. Negatives replace the head or the tail with a random entity. Bordes et al. also renormalize entity embeddings to unit norm each step; otherwise the loss can be reduced by inflating norms.

**What translation can and cannot express:**
- **Antisymmetry and inversion:** yes ($r_2 = -r_1$).
- **Composition:** yes ($r_3 = r_1 + r_2$).
- **Symmetric relations:** $h + r = t$ and $t + r = h$ force $r = 0$ and $h = t$.
- **1-to-N relations:** all tails of $(h, r)$ collapse to the same point.

TransH and TransR project entities per relation, and RotatE replaces translation with rotation in $\mathbb C^k$.

**Evaluation.** Rank the true tail against all entities, in the **filtered** setting (remove other known true triples from the candidates), and report MRR and Hits@k.""",
        "links": [{"label": "Sun et al. 2019 (RotatE)", "url": "https://arxiv.org/abs/1902.10197"}],
    },
    {
        "id": "gnn2-rgcn-layer",
        "type": "code",
        "track": "graphs",
        "concept": "Heterogeneous graphs",
        "title": "R-GCN relation-specific aggregation",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement one R-GCN layer (Schlichtkrull et al.) for a multi-relational directed graph:
$$h_i' = \mathrm{ReLU}\Big(h_iW_0 + \sum_{r}\sum_{j\in N_i^r}\frac{1}{c_{i,r}}\,h_jW_r\Big),\qquad c_{i,r} = |N_i^r|,$$
where $N_i^r$ is the set of nodes with an edge of relation $r$ **into** node $i$.

Signature: `rgcn_layer(X, edges, W_rel, W_self, relu=True)`
- `X`: `(N, F)`. `edges`: list of `(src, rel, dst)` tuples, a message from `src` to `dst` (no duplicate tuples). `W_rel`: `(R, F, F_out)`. `W_self`: `(F, F_out)`.
- If `relu` is False, return the pre-activation. Return `(N, F_out)`.

**Example**
```
rgcn_layer(np.array([[1.], [3.], [5.]]), [(0, 0, 2), (1, 0, 2), (1, 1, 0)],
           np.array([[[1.]], [[10.]]]), np.array([[0.5]]))
  -> [[30.5],     # 0.5*1 + 10*3        (relation 1 from node 1)
      [ 1.5],     # self only
      [ 4.5]]     # 0.5*5 + mean(1, 3)  (relation 0 from nodes 0 and 1)
```""",
        "starter": "def rgcn_layer(X, edges, W_rel, W_self, relu=True):\n    import numpy as np\n    pass\n",
        "solution": """def rgcn_layer(X, edges, W_rel, W_self, relu=True):
    import numpy as np
    X = np.asarray(X, dtype=float)
    W_rel = np.asarray(W_rel, dtype=float)
    N = X.shape[0]
    out = X @ np.asarray(W_self, dtype=float)
    for r in range(W_rel.shape[0]):
        M = np.zeros((N, N))
        for s, rr, d in edges:
            if rr == r:
                M[d, s] += 1.0
        cnt = M.sum(axis=1, keepdims=True)
        M = np.divide(M, cnt, out=np.zeros_like(M), where=cnt > 0)
        out = out + M @ X @ W_rel[r]
    return np.maximum(out, 0.0) if relu else out
""",
        "tests": [
            {"call": "rgcn_layer(np.array([[1.], [3.], [5.]]), [(0, 0, 2), (1, 0, 2), (1, 1, 0)], np.array([[[1.]], [[10.]]]), np.array([[0.5]]))", "expect": "np.array([[30.5], [1.5], [4.5]])"},
            {"call": "rgcn_layer(np.random.randn(5, 3), [(0, 0, 1), (2, 0, 1), (3, 1, 1), (4, 1, 0), (1, 0, 4), (2, 1, 4)], np.random.randn(2, 3, 2), np.random.randn(3, 2))", "expect": "np.array([[0.3894804337556038, 2.851347978334948], [0.054918353903720574, 6.289126728961071], [0.0, 1.5244595939086083], [0.6847460097091354, 0.0], [2.2869006067558253, 7.692048736648331]])"},
            {"call": "rgcn_layer(np.random.randn(5, 3), [(0, 0, 1), (2, 0, 1), (3, 1, 1), (4, 1, 0), (1, 0, 4), (2, 1, 4)], np.random.randn(2, 3, 2), np.random.randn(3, 2), relu=False)", "expect": "np.array([[0.3894804337556038, 2.851347978334948], [0.054918353903720574, 6.289126728961071], [-0.43927275032193325, 1.5244595939086083], [0.6847460097091354, -0.6394072628803643], [2.2869006067558253, 7.692048736648331]])", "hidden": True},
            {"call": "(lambda a, V: rgcn_layer(np.eye(4), [(0, 0, 1), (1, 1, 2), (2, 2, 3), (3, 0, 0)], np.einsum('rb,bfo->rfo', a, V), np.zeros((4, 3)), relu=False))(np.random.randn(3, 2), np.random.randn(2, 4, 3))", "expect": "np.array([[0.5137160131159912, 3.2489863455258545, 0.22606458696248138], [1.8012819993352889, -0.6087746050939883, -1.2036807353486307], [1.866557815457912, 2.0780901136292145, -0.23975982637068105], [-0.7968989023664674, 1.648554552289718, 0.7842215400728691]])", "hidden": True},
            {"call": "rgcn_layer(np.array([[1., -2.], [0.5, 1.]]), [], np.random.randn(3, 2, 2), np.eye(2))", "expect": "np.array([[1., 0.], [0.5, 1.]])", "hidden": True},
        ],
        "answer": r"""Build one row-normalized incoming-adjacency matrix per relation, aggregate $\tilde A_r X$, transform with $W_r$, and add the self term. With sparse matrices the cost is $O(|E|F + RNFF_\text{out})$. Order $\tilde A_r(XW_r)$ when $F_\text{out} < F$.

**Why relation-specific weights.** In a knowledge graph, "born in" and "works for" should transform neighbour information differently, and a single shared $W$ would blur them. Normalizing per relation stops dense relations from swamping rare ones. Add inverse relations (and a self-loop) explicitly so information flows both ways along each edge.

**Parameter explosion.** With $R$ relations there are $R\,F\,F_\text{out}$ weights, and rare relations overfit. R-GCN therefore uses:
- **Basis decomposition** $W_r = \sum_b a_{rb}V_b$ (hidden test): $B$ shared bases plus $R\times B$ coefficients.
- **Block-diagonal** $W_r$.

**Uses.** R-GCN serves as an entity-classification model, and as the encoder for link prediction with a DistMult decoder $s(h, r, t) = \langle e_h, w_r, e_t\rangle$.

**Pitfalls.** Getting the edge direction wrong (aggregate *incoming* edges); dividing by zero for nodes with no edges of a relation.""",
        "links": [{"label": "Schlichtkrull et al. 2017 (R-GCN)", "url": "https://arxiv.org/abs/1703.06103"}],
    },
    {
        "id": "gnn2-gin-readout",
        "type": "code",
        "track": "graphs",
        "concept": "Expressivity",
        "title": "GIN layer on a batch of graphs with sum/mean/max readout",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Apply one GIN layer to a mini-batch of graphs stored as one block-diagonal graph, then pool node states into one vector per graph.

$$h_v = \mathrm{MLP}\Big((1+\epsilon)\,x_v + \sum_{u\in N(v)}x_u\Big),\qquad \mathrm{MLP}(z) = \mathrm{ReLU}(zW_1 + b_1)\,W_2 + b_2 .$$

Signature: `gin_readout(A, X, batch, eps, W1, b1, W2, b2, mode="sum")`
- `A`: `(N, N)` symmetric 0/1 adjacency of the whole batch (no edges between graphs). `X`: `(N, F)`.
- `batch`: length-`N` int array; node `v` belongs to graph `batch[v]`. Graph ids are `0..G-1` and each appears at least once.
- `mode`: `"sum"`, `"mean"` or `"max"` (elementwise over the graph's nodes).
- Return `(H, out)`: node states `(N, F_out)` and graph embeddings `(G, F_out)`.

The harness provides `_adj(n, edges)` and `_perm_check(mode)` (a hidden permutation test).

**Example** (graph 0 = one edge; graph 1 = two disjoint edges; all features 1)
```
gin_readout(_adj(6, [(0, 1), (2, 3), (4, 5)]), np.ones((6, 1)), np.array([0, 0, 1, 1, 1, 1]),
            0.0, np.array([[1.]]), np.zeros(1), np.array([[1.]]), np.zeros(1), mode="sum")
  -> (H = 2 for every node, out = [[4.], [8.]])     # mean or max would give [[2.], [2.]]
```""",
        "starter": "def gin_readout(A, X, batch, eps, W1, b1, W2, b2, mode=\"sum\"):\n    import numpy as np\n    pass\n",
        "solution": """def gin_readout(A, X, batch, eps, W1, b1, W2, b2, mode="sum"):
    import numpy as np
    A = np.asarray(A, dtype=float)
    X = np.asarray(X, dtype=float)
    batch = np.asarray(batch)
    Z = (1.0 + eps) * X + A @ X
    H = np.maximum(Z @ np.asarray(W1, dtype=float) + b1, 0.0) @ np.asarray(W2, dtype=float) + b2
    G = int(batch.max()) + 1
    out = np.zeros((G, H.shape[1]))
    for g in range(G):
        Hg = H[batch == g]
        if mode == "sum":
            out[g] = Hg.sum(axis=0)
        elif mode == "mean":
            out[g] = Hg.mean(axis=0)
        else:
            out[g] = Hg.max(axis=0)
    return H, out
""",
        "setup": """def _adj(n, edges):
    A = np.zeros((n, n))
    for u, v in edges:
        A[u, v] = A[v, u] = 1.0
    return A

def _perm_check(mode):
    rng = np.random.default_rng(5)
    A = _adj(7, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 6), (6, 3), (3, 5)])
    X = rng.standard_normal((7, 3))
    batch = np.array([0, 0, 0, 1, 1, 1, 1])
    P = (rng.standard_normal((3, 4)), rng.standard_normal(4), rng.standard_normal((4, 2)), rng.standard_normal(2))
    perm = rng.permutation(7)
    H1, G1 = gin_readout(A, X, batch, 0.1, *P, mode=mode)
    H2, G2 = gin_readout(A[perm][:, perm], X[perm], batch[perm], 0.1, *P, mode=mode)
    return bool(np.allclose(H1[perm], H2) and np.allclose(G1, G2))
""",
        "tests": [
            {"call": "gin_readout(_adj(6, [(0, 1), (2, 3), (4, 5)]), np.ones((6, 1)), np.array([0, 0, 1, 1, 1, 1]), 0.0, np.array([[1.]]), np.zeros(1), np.array([[1.]]), np.zeros(1), mode='sum')", "expect": "(np.full((6, 1), 2.), np.array([[4.], [8.]]))"},
            {"call": "gin_readout(_adj(6, [(0, 1), (2, 3), (4, 5)]), np.ones((6, 1)), np.array([0, 0, 1, 1, 1, 1]), 0.0, np.array([[1.]]), np.zeros(1), np.array([[1.]]), np.zeros(1), mode='mean')", "expect": "(np.full((6, 1), 2.), np.array([[2.], [2.]]))"},
            {"call": "_perm_check('sum')", "expect": "True", "hidden": True},
            {"call": "_perm_check('max')", "expect": "True", "hidden": True},
            {"call": "gin_readout(_adj(5, [(0, 1), (1, 2), (3, 4)]), np.random.randn(5, 2), np.array([0, 0, 0, 1, 1]), 0.5, np.random.randn(2, 3), np.random.randn(3), np.random.randn(3, 2), np.random.randn(2), mode='max')", "expect": "(np.array([[-2.319241466460733, 8.609199567993643], [-1.92829162284439, 12.421393013389352], [-2.151498074745099, 7.299708164790561], [-2.760911027399995, 0.3761866202627992], [-2.9165267274677023, -0.7686079871243963]]), np.array([[-1.92829162284439, 12.421393013389352], [-2.760911027399995, 0.3761866202627992]]))", "hidden": True},
            {"call": "gin_readout(_adj(4, [(0, 1), (0, 2), (0, 3)]), np.array([[1.], [0.], [0.], [0.]]), np.zeros(4, dtype=int), 0.25, np.array([[1., -1.]]), np.array([0., 0.5]), np.array([[2.], [1.]]), np.array([-1.]), mode='mean')", "expect": "(np.array([[1.5], [1.0], [1.0], [1.0]]), np.array([[1.125]]))", "hidden": True},
        ],
        "answer": r"""$(1+\epsilon)X + AX$ gives every node's pre-MLP input in one sparse multiply. Apply the two-layer MLP row-wise, then pool per graph id (in practice with `scatter_add` / `segment_sum`). Cost $O(|E|F + NFF_h + NF_hF_\text{out})$.

**Why sum, and why the MLP** (Xu et al., 2019):
- A message-passing GNN can be as powerful as 1-WL only if its neighbourhood aggregation and its readout are **injective on multisets**.
- Sum over a countable feature space can be injective; mean and max cannot. Mean sees only the distribution of features, and max sees only the set.
- The visible tests show this at the readout level: a 2-node and a 4-node graph with identical local structure get the same mean or max embedding but different sums.
- The MLP (a universal approximator) is needed to model the injective function on top of the sum. A single linear layer plus ReLU, as in GCN, is not enough.
- $\epsilon$ (learnable or fixed) separates the centre node from its neighbours, so $\{x_v\}\cup\{x_u\}$ is not confused with a different split.

**Symmetry.** The layer is permutation-equivariant (node states permute with the nodes) and the readout is invariant (hidden tests). GIN also concatenates readouts from every layer to use features at all depths.

**Practical notes.** Sum readouts grow with graph size, so add normalization (batch norm or layer norm). Mean is often better when graph size is irrelevant or a confounder.""",
        "links": [{"label": "Xu et al. 2018 (GIN)", "url": "https://arxiv.org/abs/1810.00826"}],
    },
    {
        "id": "gnn2-edge-mp",
        "type": "code",
        "track": "graphs",
        "concept": "Message passing",
        "title": "Message passing with edge features (scatter-add)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement one message-passing layer that uses edge features:
$$m_{j\to i} = \mathrm{ReLU}\big([h_j \,\|\, e_{ji}]\,W_\text{msg}\big),\qquad a_i = \sum_{(j\to i)\in E} m_{j\to i},\qquad h_i' = \mathrm{ReLU}\big([h_i \,\|\, a_i]\,W_\text{upd}\big).$$

Signature: `edge_mp_layer(X, edge_index, E, W_msg, W_upd)`
- `X`: `(N, F)`. `edge_index`: int array `(2, M)` in PyG style: row 0 = source $j$, row 1 = target $i$; parallel edges and self-loops may occur. `E`: `(M, F_e)` features of edge `k`.
- `W_msg`: `(F + F_e, F_m)`, `W_upd`: `(F + F_m, F_out)`. A node with no incoming edges has $a_i = 0$.
- Return `(N, F_out)`.

**Example** (one edge 0 → 1 with feature 3)
```
edge_mp_layer(np.array([[1.], [2.]]), np.array([[0], [1]]), np.array([[3.]]),
              np.array([[1.], [1.]]), np.array([[1.], [1.]]))
  -> [[1.], [6.]]       # message relu(1 + 3) = 4 reaches node 1: relu(2 + 4) = 6
```""",
        "starter": "def edge_mp_layer(X, edge_index, E, W_msg, W_upd):\n    import numpy as np\n    pass\n",
        "solution": """def edge_mp_layer(X, edge_index, E, W_msg, W_upd):
    import numpy as np
    X = np.asarray(X, dtype=float)
    ei = np.asarray(edge_index, dtype=int)
    E = np.asarray(E, dtype=float)
    W_msg = np.asarray(W_msg, dtype=float)
    src, dst = ei[0], ei[1]
    msg = np.maximum(np.concatenate([X[src], E], axis=1) @ W_msg, 0.0)
    agg = np.zeros((X.shape[0], W_msg.shape[1]))
    np.add.at(agg, dst, msg)
    return np.maximum(np.concatenate([X, agg], axis=1) @ np.asarray(W_upd, dtype=float), 0.0)
""",
        "tests": [
            {"call": "edge_mp_layer(np.array([[1.], [2.]]), np.array([[0], [1]]), np.array([[3.]]), np.array([[1.], [1.]]), np.array([[1.], [1.]]))", "expect": "np.array([[1.], [6.]])"},
            {"call": "edge_mp_layer(np.array([[1.], [2.]]), np.array([[0, 0], [1, 1]]), np.array([[3.], [1.]]), np.array([[1.], [1.]]), np.array([[1.], [1.]]))", "expect": "np.array([[1.], [8.]])"},
            {"call": "edge_mp_layer(np.random.randn(4, 3), np.array([[0, 1, 2, 3, 0, 2], [1, 2, 3, 0, 2, 2]]), np.random.randn(6, 2), np.random.randn(5, 4), np.random.randn(7, 3))", "expect": "np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 3.147310521529461], [0.0, 0.2437526300202387, 0.018701948837310835]])", "hidden": True},
            {"call": "edge_mp_layer(np.array([[1., -1.], [2., 0.5]]), np.zeros((2, 0), dtype=int), np.zeros((0, 1)), np.random.randn(3, 2), np.array([[1., 0.], [0., 1.], [5., 5.], [7., 7.]]))", "expect": "np.array([[1., 0.], [2., 0.5]])", "hidden": True},
            {"call": "edge_mp_layer(np.random.randn(5, 2), np.array([[4, 4, 4, 1], [0, 0, 0, 0]]), np.random.randn(4, 3), np.random.randn(5, 3), np.random.randn(5, 2))", "expect": "np.array([[2.2518722483838465, 0.0], [0.4993866514644542, 0.0], [2.5409478849557083, 0.30137232598931396], [1.1881228681840368, 0.0], [0.0, 0.0]])", "hidden": True},
        ],
        "answer": r"""Gather source features with `X[src]`, concatenate the edge features, apply the message MLP to all $M$ edges at once, then **scatter-add** into the targets. Cost $O(M(F + F_e)F_m + N(F + F_m)F_\text{out})$, linear in edges.

**The classic bug.** `agg[dst] += msg` silently drops all but one message per target when `dst` repeats, because NumPy buffered fancy assignment writes each index once. Use `np.add.at` (or `torch.index_add_` / `scatter_add`). The parallel-edge visible test catches this.

**Why messages depend on the edge.** In GCN and GraphSAGE a message depends only on $h_j$. Molecules (bond types), knowledge graphs (relations), meshes and physical simulations (relative positions) need $m_{j\to i} = \psi(h_i, h_j, e_{ji})$. This is the MPNN framework (Gilmer et al., 2017), which also covers GCN, GAT, GIN and interaction networks. Edge states can themselves be updated each layer, as in Graph Networks (Battaglia et al.), and a sum aggregator keeps the layer permutation-invariant over each node's incoming edges.

**Direction.** For undirected graphs, store both directions as two edges.""",
        "links": [{"label": "Gilmer et al. 2017 (MPNN)", "url": "https://arxiv.org/abs/1704.01212"}],
    },
    {
        "id": "gnn2-neighbor-sampling",
        "type": "code",
        "track": "graphs",
        "concept": "Scalability",
        "title": "Neighbor-sampling frontier sizes for a mini-batch",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Count what a GraphSAGE-style sampler touches for one mini-batch, using deterministic sampling: a node sampled at hop $\ell$ keeps only the first $\min(s_\ell, \deg)$ neighbours of its **sorted** neighbour list.

Signature: `sample_counts(adj, seeds, fanouts)`
- `adj`: list of neighbour lists (any order). `seeds`: target node ids (duplicates possible). `fanouts`: `[s_1, ..., s_L]`.
- $F_0$ = set of distinct seeds. For hop $\ell = 1..L$: $F_\ell = \bigcup_{u\in F_{\ell-1}}\text{first}_{s_\ell}(u)$, and each kept neighbour counts as one sampled edge.
- Return `(sizes, n_unique, n_edges)`: `sizes = [|F_0|, ..., |F_L|]`, `n_unique` = number of distinct nodes in $\bigcup_\ell F_\ell$ (all features you must load), `n_edges` = total sampled edges over all hops.

**Example**
```
sample_counts([[1, 2, 3], [0, 4], [0], [0], [1]], [0], [2, 2])
  -> ([1, 2, 2], 4, 5)
# F0 = {0}; hop 1: 0 -> {1, 2} (2 edges); hop 2: 1 -> {0, 4}, 2 -> {0} (3 edges); nodes {0, 1, 2, 4}
```""",
        "starter": "def sample_counts(adj, seeds, fanouts):\n    pass\n",
        "solution": """def sample_counts(adj, seeds, fanouts):
    frontier = sorted(set(seeds))
    seen = set(frontier)
    sizes = [len(frontier)]
    n_edges = 0
    for s in fanouts:
        nxt = set()
        for u in frontier:
            nb = sorted(adj[u])[:s]
            n_edges += len(nb)
            nxt.update(nb)
        frontier = sorted(nxt)
        sizes.append(len(frontier))
        seen |= nxt
    return sizes, len(seen), n_edges
""",
        "tests": [
            {"call": "sample_counts([[1, 2, 3], [0, 4], [0], [0], [1]], [0], [2, 2])", "expect": "([1, 2, 2], 4, 5)"},
            {"call": "sample_counts([[1, 2, 3], [0, 4], [0], [0], [1]], [4], [5, 5, 5])", "expect": "([1, 1, 2, 3], 5, 7)"},
            {"call": "sample_counts([[1, 2, 3], [0, 4], [0], [0], [1]], [0, 0, 1], [1])", "expect": "([2, 2], 2, 2)", "hidden": True},
            {"call": "sample_counts([[1], [0]], [1, 0], [])", "expect": "([2], 2, 0)", "hidden": True},
            {"call": "sample_counts([[3, 1, 2], [4, 0], [0], [0], [1]], [0], [2])", "expect": "([1, 2], 3, 2)", "hidden": True},
            {"call": "(lambda M: sample_counts([list(np.nonzero(r)[0]) for r in M], [0, 5], [3, 2]))((lambda R: np.triu(R, 1) + np.triu(R, 1).T)((np.random.rand(12, 12) < 0.3).astype(int)))", "expect": "([2, 3, 4], 7, 9)", "hidden": True},
        ],
        "answer": r"""A breadth-first expansion that keeps the frontier as a set, so nodes reached twice in the same hop are expanded once. Cost $O(\sum_\ell |F_{\ell-1}|\,s_\ell)$ after pre-sorting the adjacency.

**Why this matters.** Without sampling, an $L$-layer GNN's output for $B$ targets depends on their whole $L$-hop neighbourhood, which can approach the full graph ("neighbor explosion"). With fanouts $s_\ell$ the computation tree has at most $B\prod_{k\le\ell}s_k$ nodes at hop $\ell$:
- $B = 1024$, fanouts $(25, 10)$: up to $1024 + 25{,}600 + 256{,}000$ nodes.
- Real counts are lower because frontiers overlap. Deduplication (this function) is what real samplers exploit.
- The feature-loading volume, `n_unique`, usually dominates wall-clock time, not FLOPs.

**Trade-offs:**
- Sampling turns mean aggregation into an unbiased but noisy estimate, so variance grows as fanouts shrink.
- Use larger fanouts at hops closer to the targets: errors there propagate less.
- At inference, compute layer by layer over all nodes with full neighbourhoods instead of sampling per target.
- Alternatives that avoid exponential growth: layer-wise sampling (FastGCN, LADIES), subgraph sampling (Cluster-GCN, GraphSAINT), and precomputed propagation (SGC, SIGN).""",
        "links": [{"label": "Hamilton et al. 2017 (GraphSAGE)", "url": "https://arxiv.org/abs/1706.02216"}],
    },
    # ================================================================== recall / math / intuition / puzzle
    {
        "id": "gnn2-shallow-vs-gnn",
        "type": "recall",
        "track": "graphs",
        "concept": "Node embeddings",
        "title": "Shallow node embeddings vs GNN encoders",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Compare shallow node embeddings (DeepWalk, node2vec, LINE, matrix factorization) with GNN encoders. Cover parameterization, training objective, transductive vs inductive use, node features, what each can distinguish, and when shallow embeddings are still the right choice.""",
        "answer": r"""**Shallow embeddings.**
- The encoder is a lookup table $Z\in\mathbb R^{N\times d}$: one free vector per node, no parameter sharing, $O(Nd)$ parameters.
- They are trained without labels so that nodes co-occurring on short random walks score high, $\sigma(z_u^\top z_v)$, via skip-gram with negative sampling. DeepWalk uses uniform walks, node2vec biased second-order walks, LINE first- and second-order proximity.
- This is implicit factorization of a random-walk co-occurrence matrix (NetMF).
- **Transductive:** a new node needs retraining or an extra optimization step, and a new graph needs everything retrained.
- They ignore node features unless you concatenate them afterwards.

**GNN encoders.**
- Each embedding is a shared function of the node's features and its $k$-hop neighbourhood, and the parameter count is independent of $N$.
- **Inductive:** they apply to unseen nodes and graphs (GraphSAGE), use features natively, and train end-to-end with supervised, random-walk or contrastive losses.
- **Limit:** they are bounded by 1-WL and blind to node identity. Two structurally identical (automorphic) nodes with equal features get identical embeddings even if they are far apart. Shallow embeddings separate them by position.

**When shallow still wins:**
- Featureless graphs with a fixed node set, such as user and item IDs in recommendation, where ID embeddings are the backbone.
- Proximity-based link prediction.
- As positional features fed into a GNN.
- When you need cheap unsupervised pretraining.

Choose a GNN when you need features, inductiveness, or end-to-end task supervision.""",
        "key_points": [
            "shallow: embedding lookup table, O(Nd) params, no sharing; trained by skip-gram with negative sampling on random-walk co-occurrence",
            "shallow embeddings are implicit matrix factorization of random-walk co-occurrence (NetMF)",
            "shallow is transductive and ignores features; GNNs are shared functions of features + neighbourhood, inductive",
            "GNNs are 1-WL bounded and give automorphic nodes identical embeddings; shallow embeddings encode position/identity",
            "shallow still good for featureless fixed node sets (recsys IDs), proximity link prediction, positional features",
        ],
    },
    {
        "id": "gnn2-node2vec-pq",
        "type": "recall",
        "track": "graphs",
        "concept": "Node embeddings",
        "title": "node2vec: what p and q do",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""In node2vec, what do the return parameter $p$ and the in-out parameter $q$ control? Which settings give BFS-like vs DFS-like walks, and which notion of node similarity does each capture? What does the second-order walk cost?""",
        "answer": r"""After moving $t\to v$, node2vec weights each neighbour $x$ of $v$ by $\alpha\cdot w_{vx}$:
- $\alpha = 1/p$ if $x = t$ (return);
- $\alpha = 1$ if $x$ is adjacent to $t$ (stays at distance 1 from $t$);
- $\alpha = 1/q$ if $x$ is two hops from $t$ (moves outward).

**$p$** controls backtracking. A small $p$ keeps the walk local; a large $p$ discourages revisiting and reduces redundant samples.

**$q$** controls how far the walk explores:
- **$q > 1$, BFS-like.** The walk stays near $t$ and samples the local neighbourhood thoroughly. Embeddings capture **structural equivalence**: nodes with similar roles (hubs, bridges, periphery) look alike even if far apart.
- **$q < 1$, DFS-like.** The walk moves outward and covers a larger region. Embeddings capture **homophily**: nodes in the same community look alike.

In the paper's Les Misérables example, $q = 0.5$ coloured communities and $q = 2$ coloured structural roles.

$p = q = 1$ recovers DeepWalk. Because the walk itself is the inductive bias, tuning $p$ and $q$ on validation data is how you choose between these notions of similarity.

**Cost.** The walk is a Markov chain on directed edges, since transitions depend on the previous node. Alias tables per edge give $O(1)$ sampling but $O(\sum_v\deg(v)^2)$ preprocessing and memory, which is a problem on graphs with high-degree hubs. Rejection sampling avoids the tables.

**Caveat.** Windowed co-occurrence still mixes in proximity. For pure role similarity, methods such as struc2vec compare degree sequences across neighbourhoods directly.""",
        "key_points": [
            "weights after t->v: 1/p to return to t, 1 to neighbours of t, 1/q to nodes two hops from t",
            "p controls backtracking (low p = local, high p = less revisiting)",
            "q > 1: BFS-like, local, captures structural equivalence (roles)",
            "q < 1: DFS-like, outward, captures homophily (communities); p = q = 1 is DeepWalk",
            "second-order walk = Markov chain on edges; alias tables cost O(sum deg^2) memory",
        ],
        "links": [{"label": "Grover & Leskovec 2016 (node2vec)", "url": "https://arxiv.org/abs/1607.00653"}],
    },
    {
        "id": "gnn2-kg-embeddings",
        "type": "recall",
        "track": "graphs",
        "concept": "Knowledge graphs",
        "title": "TransE vs DistMult vs ComplEx vs RotatE: relation patterns",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Compare TransE, DistMult, ComplEx and RotatE: give each scoring function and say which relation patterns (symmetry, antisymmetry, inversion, composition) each can model, and why. How are KG embeddings trained and evaluated, and what leakage problem affected the early benchmarks?""",
        "answer": r"""**Relation patterns:**

| model | score | sym | antisym | inversion | composition |
|---|---|---|---|---|---|
| TransE | $-\|h + r - t\|$ | no | yes | yes | yes |
| DistMult | $\langle h, r, t\rangle$ | yes | no | no | no |
| ComplEx | $\mathrm{Re}\langle h, r, \bar t\rangle$ | yes | yes | yes | no |
| RotatE | $-\|h\circ r - t\|,\ |r_i| = 1$ | yes | yes | yes | yes |

**Why:**
- **TransE.** Symmetry would need $h + r = t$ and $t + r = h$, so $r = 0$. Inversion is $r_2 = -r_1$ and composition is $r_3 = r_1 + r_2$. 1-to-N relations collapse all tails to one point.
- **DistMult.** The trilinear product is symmetric in $h$ and $t$ by construction, so it cannot tell "parent of" from "child of".
- **ComplEx.** Conjugating the tail breaks that symmetry: a real $r$ gives symmetric relations, an imaginary one antisymmetric. Inversion is $r_2 = \bar r_1$. Composition is not expressible.
- **RotatE.** Each relation is an elementwise rotation in $\mathbb C^k$. Symmetry is $r_i = \pm1$, inversion is $\bar r$, composition is $r_3 = r_1\circ r_2$.

**Training.** Corrupt the head or tail of true triples to get negatives. Use a margin ranking loss or a logistic loss; RotatE uses self-adversarial negative sampling, which weights negatives by their current score. Add N3 or L2 regularization, plus reciprocal relations for the bilinear models.

**Evaluation.** Rank the true entity against all entities in the **filtered** setting (remove other known true triples) and report MRR and Hits@1/3/10.

**Leakage.** FB15k and WN18 contained near-duplicate inverse relations in test, so trivial rules scored well. FB15k-237 and WN18RR removed them.""",
        "key_points": [
            "TransE -||h + r - t||: antisymmetry, inversion, composition; not symmetry (forces r = 0); struggles with 1-to-N",
            "DistMult <h, r, t> symmetric by construction: models only symmetric relations",
            "ComplEx Re<h, r, conj(t)>: symmetry, antisymmetry, inversion, but not composition",
            "RotatE t = h o r with |r_i| = 1 (complex rotation): all four patterns",
            "train with corrupted-triple negatives (self-adversarial in RotatE); filtered MRR/Hits@k; FB15k/WN18 inverse leakage -> FB15k-237/WN18RR",
        ],
        "links": [{"label": "Sun et al. 2019 (RotatE)", "url": "https://arxiv.org/abs/1902.10197"}],
    },
    {
        "id": "gnn2-heterogeneous",
        "type": "recall",
        "track": "graphs",
        "concept": "Heterogeneous graphs",
        "title": "Heterogeneous graphs: metapaths, R-GCN, HAN, HGT",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""How do GNNs handle heterogeneous graphs with multiple node and edge types? Explain metapaths, and the approaches of R-GCN, metapath2vec/HAN and HGT at a high level. What practical pitfalls come up?""",
        "answer": r"""A **heterogeneous graph** has typed nodes and edges: author–writes–paper–cites–paper–published-in–venue. The types carry meaning that a homogeneous GNN would blur.

**Relation-specific parameters (R-GCN).** Each relation gets its own weight matrix, with per-relation normalization and a self-loop. Basis or block-diagonal decomposition limits the parameter count. The simplest practical baseline is a typed message-passing layer: separate weights per edge type, then sum over types. This is what "to_hetero"-style conversions do.

**Metapaths.** A typed path schema, such as Author–Paper–Author (co-authorship) or Author–Paper–Venue–Paper–Author (same venue), defines derived neighbour sets that each carry a specific meaning.
- **metapath2vec** runs random walks that follow a metapath, then uses a heterogeneous skip-gram.
- **HAN** applies node-level attention within each metapath-based neighbourhood, then **semantic-level** attention to weight the metapaths.
- Both need hand-chosen metapaths, which takes domain knowledge and grows combinatorially.

**HGT** (Heterogeneous Graph Transformer). Attention whose query/key/value projections depend on node type, with relation-dependent attention and message matrices. Stacking layers learns soft metapaths implicitly, with no manual metapaths. It adds relative temporal encoding for dynamic graphs and a type-aware sampler (HGSampling) for scale.

**Pitfalls:**
- Types differ in feature dimension, or have no features at all: use per-type input projections or learned ID embeddings.
- Dominant relations swamp rare ones: normalize per relation.
- Rare relations overfit: share parameters.
- Messages only flow along stored directions, so add **reverse edges** explicitly.
- In link prediction, leave the target edge's reverse edge in the message graph and you leak the answer.""",
        "key_points": [
            "heterogeneous = typed nodes/edges; R-GCN uses per-relation weights with per-relation normalization (+ basis/block decomposition)",
            "metapath = typed path schema (e.g. APA) defining semantic neighbour sets; metapath2vec = metapath-guided walks + skip-gram",
            "HAN: node-level attention within metapath neighbourhoods + semantic-level attention over metapaths; needs hand-chosen metapaths",
            "HGT: type-dependent Q/K/V and relation-dependent attention; learns implicit metapaths, temporal encoding, HGSampling",
            "pitfalls: differing/missing features per type, relation imbalance, add reverse edges, reverse-edge leakage in link prediction",
        ],
    },
    {
        "id": "gnn2-invent-basis-decomp",
        "type": "intuition",
        "track": "graphs",
        "concept": "Heterogeneous graphs",
        "title": "Invent R-GCN basis decomposition",
        "difficulty": "medium",
        "priority": 1,
        "prompt": r"""You train an R-GCN on a knowledge graph with 1,000 relation types and 200-dimensional hidden states. Each relation has its own $200\times200$ weight matrix. Many relations have only a handful of edges, and the model overfits badly. Propose a parameterization that fixes this, give its parameter count, and discuss the trade-offs and alternatives.""",
        "answer": r"""**Problem.** $1000\times 200^2 = 40\text{M}$ weights per layer, and a rare relation's matrix is fit from a few edges. Relations need to **share statistical strength**.

**Basis decomposition.** Let every relation's matrix be a combination of $B$ shared bases:
$$W_r = \sum_{b=1}^B a_{rb}\,V_b .$$
Parameters: $B\cdot d^2 + R\cdot B$. With $B = 30$ that is $1.2\text{M} + 30\text{k}$, instead of 40M. Rare relations only learn 30 coefficients and reuse bases shaped by frequent relations. This is a low-rank factorization of the $R\times d\times d$ weight tensor along the relation mode. Compute efficiently by transforming once per basis ($XV_b$) and mixing with $a_{rb}$.

**Block-diagonal decomposition.** $W_r = \mathrm{diag}(Q_{r1},\dots,Q_{rk})$ with small blocks, giving $R\,d^2/k$ parameters. It assumes the latent features group into independent blocks, which is a sparsity prior rather than sharing.

**Alternatives:**
- Diagonal $W_r$ (DistMult-style): only $d$ parameters per relation.
- Relation embeddings composed with entity embeddings: CompGCN uses $\phi(h, r)$ = subtraction, multiplication or circular correlation, with weights shared per edge direction.
- A hypernetwork that generates $W_r$ from a relation embedding.

**Trade-offs.**
- Too few bases make relations indistinguishable; too many reintroduce overfitting.
- Block-diagonal loses interactions across blocks.
- All of these are inductive biases that work when relations are related (e.g. "born in" and "lives in"). Tune $B$ on validation MRR.""",
        "key_points": [
            "per-relation full matrices = R d^2 parameters; rare relations overfit, need parameter sharing",
            "basis decomposition W_r = sum_b a_rb V_b: B d^2 + R B parameters, rare relations reuse shared bases",
            "block-diagonal decomposition: R d^2/k parameters, assumes independent feature blocks",
            "alternatives: diagonal W_r (DistMult), CompGCN relation-entity composition, hypernetworks",
            "trade-off: too few bases blur relations, too many overfit; tune B",
        ],
    },
    {
        "id": "gnn2-scalability",
        "type": "recall",
        "track": "graphs",
        "concept": "Scalability",
        "title": "Scaling GNN training: sampling, clustering, precomputation",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Full-batch GCN training does not fit on a 100M-node graph. Explain neighbor explosion, then compare node-wise sampling (GraphSAGE), layer-wise sampling (FastGCN), subgraph methods (Cluster-GCN, GraphSAINT), historical embeddings, and precomputation (SGC/SIGN). What does each trade away?""",
        "answer": r"""**The problem.**
- *Full-batch* needs every layer's activations for all $N$ nodes ($O(LNF)$ memory) and gives one update per epoch.
- *Naive mini-batching* fails because an $L$-layer output depends on the whole $L$-hop neighbourhood, which grows like $\bar d^L$ and quickly approaches the whole graph (**neighbor explosion**).

**Options:**
1. **Node-wise sampling** (GraphSAGE). Sample $s_\ell$ neighbours per node per layer, costing $O(B\prod_\ell s_\ell)$. Aggregation becomes a noisy (for mean, unbiased) estimate. Still exponential in $L$, and redundant across overlapping neighbourhoods.
2. **Layer-wise sampling** (FastGCN, LADIES). Sample a fixed number of nodes per layer with importance weights, so cost is linear in $L$. FastGCN's independent per-layer samples can leave sparse or disconnected links between layers; LADIES conditions each layer's sample on the layer above.
3. **Subgraph methods.**
   - *Cluster-GCN* partitions the graph with METIS and trains on the union of a few random clusters, keeping all edges inside the batch. Memory is linear, but between-cluster edges are dropped (bias); mixing several clusters per batch restores some.
   - *GraphSAINT* samples subgraphs (node, edge or random-walk samplers) and uses normalization coefficients so that aggregation and loss are unbiased.
4. **Historical embeddings** (VR-GCN, GNNAutoScale). Cache embeddings of out-of-batch neighbours from earlier iterations. Exact message passing at the cost of staleness, plus CPU memory for the cache.
5. **Precomputation** (SGC, SIGN). Compute $\hat A^kX$ once for several $k$ (sparse multiplies, done offline), then train an MLP on the concatenated features. Trivially scalable, but the propagation is fixed and linear: no learned or nonlinear message passing.

**Systems reality.** Feature loading from CPU to GPU usually dominates, so caching hot nodes and partition-aware distribution matter as much as the algorithm. For inference, compute layer by layer over all nodes instead of sampling per target.""",
        "key_points": [
            "neighbor explosion: L-hop receptive field grows ~d^L; full-batch needs O(L N F) activations",
            "node-wise sampling (GraphSAGE): fanout per layer, cost B prod s_l, variance, still exponential in L",
            "layer-wise sampling (FastGCN/LADIES): fixed nodes per layer via importance sampling; sparse inter-layer connectivity",
            "Cluster-GCN: METIS partitions, batch = union of clusters, drops inter-cluster edges; GraphSAINT: subgraph sampling with unbiasing normalization",
            "historical embeddings (GNNAutoScale) trade staleness; SGC/SIGN precompute A^k X then MLP (no learned propagation)",
        ],
    },
    {
        "id": "gnn2-equivariance",
        "type": "math",
        "track": "graphs",
        "concept": "Message passing",
        "title": "Prove permutation equivariance and invariance",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Let $P$ be a permutation matrix relabelling the nodes, so a graph $(A, X)$ becomes $(PAP^\top, PX)$.

(a) Define permutation invariance and equivariance for functions of $(A, X)$.

(b) Prove that the layer $F(A, X) = \phi\big(X,\ A\,\psi(X)\big)$, with $\phi$ and $\psi$ applied row-wise, is permutation-equivariant, and that a sum readout $\mathbf 1^\top F(A, X)$ is invariant.

(c) Why should node-level models be equivariant and graph-level models invariant, and what breaks equivariance?""",
        "answer": r"""**(a)** $f$ is **invariant** if $f(PAP^\top, PX) = f(A, X)$; graph-level outputs should not depend on labelling. $F$ is **equivariant** if $F(PAP^\top, PX) = P\,F(A, X)$; node outputs permute along with the nodes.

**(b)** Row-wise maps commute with row permutations: $\psi(PX) = P\psi(X)$. Then
$$(PAP^\top)\,\psi(PX) = PAP^\top P\,\psi(X) = PA\,\psi(X),$$
using $P^\top P = I$ (permutation matrices are orthogonal). So
$$F(PAP^\top, PX) = \phi\big(PX,\ PA\psi(X)\big) = P\,\phi\big(X,\ A\psi(X)\big) = P\,F(A, X),$$
again because $\phi$ acts row-wise on rows that are permuted together.

A composition of equivariant layers is equivariant, since each layer passes $P$ through. For the readout, $\mathbf 1^\top P = \mathbf 1^\top$ (every column of $P$ has a single 1), so $\mathbf 1^\top P F = \mathbf 1^\top F$: invariant. Mean and max readouts are invariant too, because they are symmetric functions of the multiset of rows.

**(c)** Node indices are arbitrary. A model that is not equivariant (or invariant) would give different answers for the same graph under its $N!$ labellings, wasting capacity and data on learning a symmetry that should be built in. Equivariance is the graph analogue of translation equivariance in CNNs.

**What breaks it:**
- Ordered aggregation: concatenating neighbours in index order, or an LSTM over neighbours. GraphSAGE's LSTM aggregator fed random neighbour orders as a workaround.
- Positional encodings that depend on node index.
- Unique random node IDs. These break equivariance for a single draw but restore it in distribution, and they buy expressivity beyond 1-WL.

Laplacian eigenvector encodings are equivariant only up to sign and basis choice, hence SignNet and BasisNet.""",
        "key_points": [
            "invariance f(PAP^T, PX) = f(A, X); equivariance F(PAP^T, PX) = P F(A, X)",
            "row-wise maps commute with P: psi(PX) = P psi(X)",
            "(PAP^T)(P psi(X)) = P A psi(X) since P^T P = I, so the layer is equivariant; compositions stay equivariant",
            "sum readout invariant because 1^T P = 1^T (mean/max are symmetric functions too)",
            "labels are arbitrary (N! orderings); ordered/LSTM aggregation or index-based features break equivariance; random IDs trade it for expressivity",
        ],
    },
    {
        "id": "gnn2-algorithmic-reasoning",
        "type": "recall",
        "track": "graphs",
        "concept": "Algorithmic reasoning",
        "title": "GNNs for algorithmic reasoning and combinatorial optimization",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Why are GNNs a natural fit for learning algorithms and combinatorial optimization? Explain algorithmic alignment, the encode-process-decode setup of neural algorithmic reasoning (CLRS), and give concrete examples of GNNs used to build or guide combinatorial optimization solvers. What are the open problems?""",
        "answer": r"""**Algorithmic alignment** (Xu et al., 2020, "What can neural networks reason about?"). A network learns a reasoning task with fewer samples when its computation graph mirrors the algorithm's structure, so each module only has to learn a simple step. Message passing mirrors dynamic programming: Bellman-Ford's update $d_v \leftarrow \min_u (d_u + w_{uv})$ is one round of message passing with min aggregation. GNNs therefore learn shortest paths far more sample-efficiently than MLPs, and max or min aggregators extrapolate better than sum.

**Neural algorithmic reasoning** (Veličković and colleagues):
- **Encode-process-decode:** encode inputs into latents, run a processor GNN (often max-aggregation MPNNs with gating) for one step per algorithm step, and decode outputs.
- **Hints:** supervise the intermediate algorithm states at every step.
- **CLRS-30** covers 30 textbook algorithms (sorting, searching, graph algorithms, dynamic programming, geometry, strings). It trains on small instances and tests on much larger ones, so the score measures **size generalization**.
- Goal: a pretrained processor that executes algorithms robustly in latent space and plugs into real-world pipelines whose inputs do not fit an algorithm's preconditions.

**Combinatorial optimization:**
- **Learned greedy heuristics** (Khalil et al., 2017): structure2vec embeddings plus Q-learning pick nodes one at a time for vertex cover, max-cut and TSP.
- **Constructive policies** (Kool et al., 2019): an attention encoder-decoder builds routing solutions, trained with REINFORCE using a greedy-rollout baseline.
- **Inside exact solvers** (Gasse et al., 2019): encode a MILP as a bipartite variable–constraint graph and imitate strong branching with a GNN for branch-and-bound variable selection. The solver stays exact while getting faster.

**Open problems.** Generalizing to larger or shifted instance distributions; error accumulating over long rollouts; strong classical baselines (Concorde, LKH, Gurobi) that often still win at equal time budgets; evaluation at fixed compute.

**Contrast with program search.** LLM-guided evolutionary search such as FunSearch outputs *programs*, e.g. new bin-packing heuristics, rather than learned executors. GNNs then serve as fast learned components or surrogates inside such searches.""",
        "key_points": [
            "algorithmic alignment: sample efficiency when network structure mirrors the algorithm; message passing ~ DP (Bellman-Ford = min-aggregation step)",
            "max/min aggregation suits algorithmic tasks and extrapolates better",
            "neural algorithmic reasoning: encode-process-decode, processor GNN per step, hint supervision; CLRS-30 tests size generalization",
            "CO examples: S2V-DQN greedy heuristics (Khalil et al.), attention model + REINFORCE for routing (Kool et al.), GNN imitating strong branching in MILP B&B (Gasse et al.)",
            "open problems: OOD/size generalization, error accumulation, strong classical baselines at equal time",
        ],
    },
    {
        "id": "gnn2-fanout-puzzle",
        "type": "puzzle",
        "track": "graphs",
        "concept": "Scalability",
        "title": "Worst-case nodes in a 2-hop sampled mini-batch",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""A 2-layer GraphSAGE model is trained with mini-batches of 512 target nodes and fanouts $(25, 10)$: 25 sampled neighbours per target at hop 1, then 10 per hop-1 node at hop 2. Ignoring overlaps (worst case, every sampled node distinct), how many nodes' input features must be loaded for one mini-batch, targets included?""",
        "final_answer": "141312",
        "accept": ["141312", "141,312"],
        "answer": r"""Count the computation tree:
- hop 0: $512$ targets;
- hop 1: $512\times25 = 12{,}800$;
- hop 2: $12{,}800\times10 = 128{,}000$.

Total $= 512(1 + 25 + 250) = 512\times276 = 141{,}312$ nodes (and $140{,}800$ sampled edges).

**Why it matters:**
- Even modest fanouts multiply. A third layer with fanout 10 would push the total to about 1.4M nodes per batch, which is the neighbor-explosion problem.
- Real graphs overlap heavily, so deduplicated counts are smaller. Feature fetching usually still dominates the step time.
- This is why deep GNNs at scale use layer-wise or subgraph sampling, or precomputed propagation, rather than per-node fanouts at every layer.""",
    },
]
