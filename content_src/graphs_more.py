# Graphs & GNNs track, expansion: node embeddings, knowledge graphs, heterogeneous graphs, GIN/readout,
# edge features, scalability, symmetry, algorithmic reasoning. Complements content_src/graphs.py.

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

_ADJ = r"""
def _adj(n, edges, w=None):
    A = np.zeros((n, n))
    for k, (u, v) in enumerate(edges):
        A[u, v] = A[v, u] = 1.0 if w is None else w[k]
    return A
"""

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
- In the paper's Les Misérables example, $q = 0.5$ coloured communities and $q = 2$ coloured structural roles. Windowed co-occurrence still mixes in proximity, so for pure role similarity methods like struc2vec compare degree sequences across neighbourhoods directly.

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
- Scale check: 1,000 relations with $200\times200$ matrices is 40M weights per layer; $B = 30$ bases cost $30\cdot200^2 + 1000\cdot30 \approx 1.23$M, and a rare relation fits only 30 coefficients. Too few bases blur relations, too many overfit again; tune $B$ on validation MRR. CompGCN instead composes entity and relation embeddings (subtraction, multiplication, circular correlation) with shared weights.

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
- $B = 1024$, fanouts $(25, 10)$: up to $1024 + 25{,}600 + 256{,}000$ nodes. With $B = 512$: $512(1 + 25 + 250) = 141{,}312$ nodes and $140{,}800$ sampled edges; a third hop with fanout 10 pushes it to about 1.4M.
- Real counts are lower because frontiers overlap. Deduplication (this function) is what real samplers exploit.
- The feature-loading volume, `n_unique`, usually dominates wall-clock time, not FLOPs.

**Trade-offs:**
- Sampling turns mean aggregation into an unbiased but noisy estimate, so variance grows as fanouts shrink.
- Use larger fanouts at hops closer to the targets: errors there propagate less.
- At inference, compute layer by layer over all nodes with full neighbourhoods instead of sampling per target.
- Alternatives that avoid exponential growth: layer-wise sampling (FastGCN, LADIES), subgraph sampling (Cluster-GCN, GraphSAINT), and precomputed propagation (SGC, SIGN).""",
        "links": [{"label": "Hamilton et al. 2017 (GraphSAGE)", "url": "https://arxiv.org/abs/1706.02216"}],
    },
    {
        "id": "gnn2-link-heuristics",
        "type": "code",
        "track": "graphs",
        "concept": "Link prediction",
        "title": "Link-prediction heuristics: common neighbours to Katz",
        "difficulty": "medium",
        "priority": 3,
        "source": "https://www.cs.mcgill.ca/~wlh/grl_book/files/GRL_Book.pdf",
        "prompt": r"""Score candidate links with classic neighbourhood-overlap heuristics.

Signature: `link_scores(A, pairs, method, beta=0.1) -> ndarray`
- `A`: `(N, N)` symmetric 0/1 adjacency, zero diagonal. `pairs`: list of `(u, v)` with `u != v`. Return one float score per pair.
- With $\Gamma(u)$ the neighbour set and $d_w = |\Gamma(w)|$:
  - `"cn"`: $|\Gamma(u)\cap\Gamma(v)|$
  - `"jaccard"`: $|\Gamma(u)\cap\Gamma(v)| / |\Gamma(u)\cup\Gamma(v)|$ (0 if the union is empty)
  - `"adamic_adar"`: $\sum_{w\in\Gamma(u)\cap\Gamma(v)} 1/\log d_w$
  - `"resource_allocation"`: $\sum_{w\in\Gamma(u)\cap\Gamma(v)} 1/d_w$
  - `"katz"`: $S = \sum_{\ell\ge1}\beta^\ell A^\ell = (I - \beta A)^{-1} - I$, score $S_{uv}$. Raise `ValueError` if $\beta \ge 1/\lambda_{\max}(A)$ (the series diverges).
- Any other `method` raises `ValueError`.

**Example** (edges 0-1, 0-2, 1-2, 1-3, 2-3, 3-4; the harness provides it as `G5`):
```
link_scores(G5, [(0, 3), (0, 4), (1, 2)], "cn")           ->  [2., 0., 2.]
link_scores(G5, [(0, 3), (0, 4), (1, 2)], "adamic_adar")  ->  [1.82047845, 0., 2.35293427]
```""",
        "starter": "def link_scores(A, pairs, method, beta=0.1):\n    import numpy as np\n    pass\n",
        "solution": '''def link_scores(A, pairs, method, beta=0.1):
    import numpy as np
    A = np.asarray(A, dtype=float)
    N = A.shape[0]
    deg = A.sum(axis=1)
    if method == "katz":
        lmax = np.linalg.eigvalsh(A).max()
        if beta * lmax >= 1:
            raise ValueError("beta must be < 1/lambda_max")
        S = np.linalg.inv(np.eye(N) - beta * A) - np.eye(N)
        return np.array([S[u, v] for u, v in pairs], dtype=float)
    if method not in ("cn", "jaccard", "adamic_adar", "resource_allocation"):
        raise ValueError(method)
    out = []
    for u, v in pairs:
        nu, nv = A[u] > 0, A[v] > 0
        common = np.nonzero(nu & nv)[0]
        if method == "cn":
            s = float(len(common))
        elif method == "jaccard":
            union = int(np.sum(nu | nv))
            s = len(common) / union if union else 0.0
        elif method == "adamic_adar":
            s = float(np.sum(1.0 / np.log(deg[common])))
        else:
            s = float(np.sum(1.0 / deg[common]))
        out.append(s)
    return np.array(out, dtype=float)
''',
        "setup": _RAISES + _ADJ + '''
G5 = _adj(5, [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (3, 4)])
_P4 = [(0, 3), (0, 4), (1, 2), (2, 4)]

def _katz_series(A, b, L=300):
    S = np.zeros_like(A); P = np.eye(len(A))
    for _ in range(L):
        P = b * (P @ A); S = S + P
    return S

def _katz_rand():
    M = (np.random.rand(9, 9) < 0.35).astype(float)
    A = np.triu(M, 1); A = A + A.T
    b = 0.5 / max(np.linalg.eigvalsh(A).max(), 1e-9)
    pr = [(i, j) for i in range(9) for j in range(9) if i != j]
    S = _katz_series(A, b)
    return bool(np.allclose(link_scores(A, pr, "katz", beta=b), [S[i, j] for i, j in pr]))
''',
        "tests": [
            {"call": "link_scores(G5, [(0, 3), (0, 4), (1, 2)], 'cn')", "expect": "np.array([2., 0., 2.])"},
            {"call": "link_scores(G5, [(0, 3), (0, 4), (1, 2)], 'adamic_adar')", "expect": "np.array([1.8204784532536746, 0., 2.352934267515801])", "tol": 1e-9},
            {"call": "link_scores(G5, _P4, 'jaccard')", "expect": "np.array([2/3, 0., 0.5, 1/3])", "tol": 1e-12, "hidden": True},
            {"call": "link_scores(G5, _P4, 'resource_allocation')", "expect": "np.array([2/3, 0., 5/6, 1/3])", "tol": 1e-12, "hidden": True},
            {"call": "link_scores(G5, _P4, 'katz', beta=0.25)", "expect": "np.array([0.27118644067796593, 0.06779661016949148, 0.616949152542373, 0.13559322033898297])", "tol": 1e-9, "hidden": True},
            {"call": "_katz_rand()", "expect": "True", "hidden": True},
            {"call": "link_scores(np.zeros((3, 3)), [(0, 1)], 'jaccard')", "expect": "np.array([0.])", "hidden": True},
            {"call": "[_raises(lambda: link_scores(G5, [(0, 3)], 'katz', beta=0.4), ValueError), _raises(lambda: link_scores(G5, [(0, 3)], 'pagerank'), ValueError)]", "expect": "[True, True]", "hidden": True},
        ],
        "answer": r"""**Mechanics.** Boolean neighbour masks give $\Gamma(u)\cap\Gamma(v)$ in $O(N)$ per pair ($O(d_u + d_v)$ with sorted adjacency lists). Katz needs one $N\times N$ solve (or a truncated power series / a few sparse matvecs per source node in practice).

**What each one assumes.**
- **Common neighbours**: triadic closure; biased toward hubs.
- **Jaccard**: normalizes by neighbourhood size.
- **Adamic-Adar / resource allocation**: a shared neighbour is stronger evidence if it is *rare*; a hub that knows everyone says little. RA ($1/d_w$) discounts hubs more than AA ($1/\log d_w$) and is often the best of the local scores. The common neighbours always have $d_w \ge 2$, so $\log d_w > 0$.
- **Katz**: counts all paths, with length-$\ell$ paths down-weighted by $\beta^\ell$. Converges only for $\beta < 1/\lambda_{\max}$; it is still strongly degree-biased ($S_{uv}$ grows with $d_ud_v$), which normalized variants (Leicht-Holme-Newman, which divides by the expected path count under a configuration model) correct.

**Why they matter for GNNs.** These scores are **pairwise** features: a node-wise GNN encoder with a dot-product decoder cannot compute "number of common neighbours" in general (automorphic nodes get identical embeddings). That is why heuristics are strong baselines on OGB link-prediction benchmarks, and why SEAL (labeling tricks on the enclosing subgraph), NBFNet and Neo-GNN/BUDDY-style models inject such structure explicitly.

**Pitfalls:** compute the heuristics on the training graph only (the held-out edge must not be in `A`); Jaccard with empty neighbourhoods; Katz with $\beta$ beyond the radius of convergence silently gives garbage from the matrix inverse (negative or huge scores).""",
        "links": [
            {"label": "Hamilton, Graph Representation Learning (ch. 2)", "url": "https://www.cs.mcgill.ca/~wlh/grl_book/"},
        ],
    },
    {
        "id": "gnn2-rw-structural-enc",
        "type": "code",
        "track": "graphs",
        "concept": "Graph transformers",
        "title": "Random-walk structural encodings (RWSE)",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://arxiv.org/abs/2110.07875",
        "prompt": r"""Random-walk structural encodings give each node the return probabilities of a random walk:
$$p_i = \big[(RW)_{ii},\ (RW^2)_{ii},\ \dots,\ (RW^K)_{ii}\big],\qquad RW = D^{-1}A .$$

Signature: `rwse(A, K) -> ndarray of shape (N, K)`
- `A`: `(N, N)` symmetric non-negative weighted adjacency, zero diagonal; the walk moves $i\to j$ with probability $A_{ij}/\sum_kA_{ik}$.
- Column $k-1$ holds $(RW^k)_{ii}$ for $k = 1..K$. Isolated nodes get an all-zero row (no NaN).

**Example** (two disjoint triangles vs a 6-cycle; 1-WL cannot tell these graphs apart)
```
rwse(two_triangles, 3)[0]  ->  [0., 0.5, 0.25]
rwse(cycle6, 3)[0]         ->  [0., 0.5, 0.  ]
```""",
        "starter": "def rwse(A, K):\n    import numpy as np\n    pass\n",
        "solution": '''def rwse(A, K):
    import numpy as np
    A = np.asarray(A, dtype=float)
    N = A.shape[0]
    deg = A.sum(axis=1, keepdims=True)
    P = np.divide(A, deg, out=np.zeros_like(A), where=deg > 0)
    out = np.zeros((N, K))
    M = np.eye(N)
    for k in range(K):
        M = M @ P
        out[:, k] = np.diag(M)
    return out
''',
        "setup": _ADJ + '''
import itertools as _it
two_triangles = _adj(6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])
cycle6 = _adj(6, [(i, (i + 1) % 6) for i in range(6)])

def _rw_brute(A, K):
    n = len(A); out = np.zeros((n, K))
    for i in range(n):
        if A[i].sum() == 0:
            continue
        for k in range(1, K + 1):
            tot = 0.0
            for path in _it.product(range(n), repeat=k - 1):
                seq = (i,) + path + (i,); p = 1.0
                for a, b in zip(seq[:-1], seq[1:]):
                    p *= A[a, b] / A[a].sum()
                tot += p
            out[i, k - 1] = tot
    return out

def _rw_rand():
    W = np.random.rand(5, 5) * (np.random.rand(5, 5) < 0.6)
    A = np.triu(W, 1); A = A + A.T
    return bool(np.allclose(rwse(A, 4), _rw_brute(A, 4)))

def _rw_perm():
    A = _adj(7, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (4, 5), (5, 6)])
    p = np.random.permutation(7)
    return bool(np.allclose(rwse(A, 5)[p], rwse(A[p][:, p], 5)))
''',
        "tests": [
            {"call": "rwse(two_triangles, 3)[0]", "expect": "np.array([0., 0.5, 0.25])"},
            {"call": "rwse(cycle6, 3)[0]", "expect": "np.array([0., 0.5, 0.])"},
            {"call": "rwse(_adj(5, [(0, 1), (0, 2), (0, 3)]), 4)", "expect": "np.array([[0., 1., 0., 1.], [0., 1/3, 0., 1/3], [0., 1/3, 0., 1/3], [0., 1/3, 0., 1/3], [0., 0., 0., 0.]])", "tol": 1e-12, "hidden": True},
            {"call": "rwse(_adj(4, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)], [1., 2., 1., 3., 0.5]), 3)", "expect": "np.array([[0.0, 0.58994708994709, 0.08994708994708994], [0.0, 0.455026455026455, 0.042328042328042326], [0.0, 0.46825396825396826, 0.08994708994708994], [0.0, 0.5714285714285714, 0.047619047619047616]])", "tol": 1e-9, "hidden": True},
            {"call": "_rw_rand()", "expect": "True", "hidden": True},
            {"call": "_rw_perm()", "expect": "True", "hidden": True},
        ],
        "answer": r"""**Computation.** Row-normalize $A$, take powers by repeated multiplication and read the diagonals: $O(KN^3)$ dense, or $O(K|E|)$ per node with sparse walks / sampling. $(RW^k)_{ii}$ is the probability that a $k$-step walk from $i$ returns to $i$. Note $\mathrm{diag}\big((D^{-1/2}AD^{-1/2})^k\big)$ is identical (a diagonal similarity transform does not change diagonals), so either normalization works.

**What it encodes.** Odd-$k$ entries are nonzero only if $i$ lies on an odd cycle: $k = 3$ detects triangles, $k = 2$ reflects degree structure ($\sum_j 1/(d_id_j)$ over neighbours). In the example, two triangles and $C_6$ are both 2-regular on 6 nodes, so 1-WL (and any plain MPNN) gives every node the same colour, but RWSE separates them at $k = 3$.

**Why it is popular as a PE.** Unlike Laplacian eigenvectors, RWSE has **no sign or basis ambiguity**: it is a permutation-equivariant function of the graph (hidden test), stable, and cheap for small $K$ (typically 16-20). It is a *structural* encoding: automorphic or structurally identical nodes get the same vector, so it does not give absolute position the way LapPE does. GPS and LSPE (Dwivedi et al.) use RWSE as the default encoding for molecular benchmarks.

**Pitfalls:** dividing by zero degree; off-by-one (including $k = 0$, which is all ones); counting walks with $A^k$ instead of probabilities (scale then depends on degree).""",
        "links": [
            {"label": "Dwivedi et al. 2021 (LSPE, RWSE)", "url": "https://arxiv.org/abs/2110.07875"},
            {"label": "Rampasek et al. 2022 (GPS recipe)", "url": "https://arxiv.org/abs/2205.12454"},
        ],
    },
    {
        "id": "gnn2-spectral-bipartition",
        "type": "code",
        "track": "graphs",
        "concept": "Graph algorithms",
        "title": "Spectral bipartition and normalized cut",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://courses.cs.washington.edu/courses/cse547/21sp/homeworks/hw3.pdf",
        "prompt": r"""Split a connected weighted graph into two clusters with normalized spectral clustering.

Signature: `spectral_bipartition(A) -> (labels, ncut)`
1. $L_\text{sym} = I - D^{-1/2}AD^{-1/2}$ ($D$ = weighted degrees; all degrees are positive).
2. Take the eigenvector $v$ of the **second-smallest** eigenvalue of $L_\text{sym}$ and set $y = D^{-1/2}v$.
3. `labels[i] = 1` if $y_i > 0$ else 0; then flip all labels if needed so that `labels[0] == 0`.
4. Return the int array `labels` and the normalized cut of that split as a float:
$$\mathrm{NCut}(S, \bar S) = \frac{\mathrm{cut}(S, \bar S)}{\mathrm{vol}(S)} + \frac{\mathrm{cut}(S, \bar S)}{\mathrm{vol}(\bar S)},\qquad \mathrm{vol}(S) = \sum_{i\in S}d_i .$$

**Example** (two triangles joined by the edge 2-3; the harness provides `barbell`)
```
spectral_bipartition(barbell)  ->  (array([0, 0, 0, 1, 1, 1]), 0.2857142857)   # 1/7 + 1/7
```""",
        "starter": "def spectral_bipartition(A):\n    import numpy as np\n    pass\n",
        "solution": '''def spectral_bipartition(A):
    import numpy as np
    A = np.asarray(A, dtype=float)
    d = A.sum(axis=1)
    dis = 1.0 / np.sqrt(d)
    L = np.eye(len(d)) - dis[:, None] * A * dis[None, :]
    w, V = np.linalg.eigh(L)
    y = dis * V[:, 1]
    labels = (y > 0).astype(int)
    if labels[0] == 1:
        labels = 1 - labels
    S = labels == 0
    cut = A[S][:, ~S].sum()
    ncut = cut / d[S].sum() + cut / d[~S].sum()
    return labels, float(ncut)
''',
        "setup": _ADJ + '''
import itertools as _it
barbell = _adj(6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (2, 3)])
_G7 = np.array([[0, 2, 2, 1, 1, 0, 0], [2, 0, 3, 2, 3, 2, 2], [2, 3, 0, 2, 2, 3, 1], [1, 2, 2, 0, 3, 2, 0], [1, 3, 2, 3, 0, 3, 0], [0, 2, 3, 2, 3, 0, 0], [0, 2, 1, 0, 0, 0, 0]], dtype=float)

def _rw_split(A):
    P = A / A.sum(1, keepdims=True)
    w, V = np.linalg.eig(P)
    f = V[:, np.argsort(-w.real)[1]].real
    lab = (f > 0).astype(int)
    return 1 - lab if lab[0] else lab

def _ncut_brute(A):
    n = len(A); d = A.sum(1); best = 1e9
    for r in range(1, n):
        for c in _it.combinations(range(n), r):
            S = np.zeros(n, bool); S[list(c)] = True
            cut = A[S][:, ~S].sum()
            best = min(best, cut / d[S].sum() + cut / d[~S].sum())
    return best

def _blocks():
    rng = np.random.default_rng(1)
    B = np.zeros((8, 8))
    for i in range(8):
        for j in range(i + 1, 8):
            same = (i < 4) == (j < 4)
            B[i, j] = B[j, i] = rng.uniform(0.6, 1.0) if same else (rng.uniform(0, 0.15) if rng.random() < 0.5 else 0.0)
    p = rng.permutation(8)
    return B[p][:, p]

def _sb_blocks():
    A = _blocks()
    lab, nc = spectral_bipartition(A)
    S = lab == 0; d = A.sum(1); cut = A[S][:, ~S].sum()
    return [lab.tolist(), bool(abs(nc - _ncut_brute(A)) < 1e-12), bool(abs(nc - (cut / d[S].sum() + cut / d[~S].sum())) < 1e-12)]
''',
        "tests": [
            {"call": "spectral_bipartition(barbell)", "expect": "(np.array([0, 0, 0, 1, 1, 1]), 2/7)", "tol": 1e-12},
            {"call": "spectral_bipartition(_adj(6, [(i, i + 1) for i in range(5)]))", "expect": "(np.array([0, 0, 0, 1, 1, 1]), 0.4)", "tol": 1e-12},
            {"call": "_sb_blocks()", "expect": "[[0, 1, 1, 1, 1, 0, 0, 0], True, True]", "hidden": True},
            {"call": "spectral_bipartition(_adj(5, [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2)], [5., 5., 5., 0.2, 5., 5.]))[0]", "expect": "np.array([0, 0, 0, 1, 1])", "hidden": True},
            {"call": "spectral_bipartition(_adj(4, [(0, 1), (1, 2), (2, 3), (3, 0)], [1., 9., 1., 9.]))", "expect": "(np.array([0, 1, 1, 0]), 0.2)", "tol": 1e-12, "hidden": True},
            {"call": "[spectral_bipartition(_G7)[0].tolist(), _rw_split(_G7).tolist()]", "expect": "[[0, 0, 0, 1, 1, 1, 0], [0, 0, 0, 1, 1, 1, 0]]", "hidden": True},
        ],
        "answer": r"""**Why the second eigenvector.** For an indicator-like vector $f$, $f^\top Lf = \tfrac12\sum_{ij}A_{ij}(f_i - f_j)^2$ counts cut weight. Minimizing NCut exactly is NP-hard; relaxing the discrete indicator to real $f$ with $f^\top D\mathbf 1 = 0$ and $f^\top Df = \mathrm{vol}(V)$ gives the generalized eigenproblem $Lf = \lambda Df$. With $f = D^{-1/2}v$ this is $L_\text{sym}v = \lambda v$; the smallest eigenvector ($v \propto D^{1/2}\mathbf 1$, eigenvalue 0) is the trivial constant split, so the answer is the second one (the Fiedler direction). Rounding by sign gives the partition (the positive rescale $D^{-1/2}$ never changes a sign, so it matters only for the next step); sweeping thresholds over sorted $y$ and keeping the best NCut is a common refinement.

**Guarantee and failure modes.** Cheeger's inequality ties the spectral gap to the best conductance: $\lambda_2/2 \le \phi(G) \le \sqrt{2\lambda_2}$, so a small $\lambda_2$ certifies a bottleneck. The relaxation can be far from optimal on adversarial graphs (e.g. long paths with attached structures, "cockroach" graphs). Unnormalized $L$ relaxes RatioCut ($|S|$ instead of $\mathrm{vol}(S)$) and tends to cut off small sets when degrees vary.

**Cost.** One sparse eigensolve (Lanczos/LOBPCG) for the bottom eigenvectors, near-linear in $|E|$ per iteration. For $k$ clusters, embed with the bottom $k$ eigenvectors (row-normalized) and run k-means (Ng-Jordan-Weiss).

**Connections:** the same low-frequency eigenvectors are Laplacian positional encodings for graph transformers; GCN propagation is a low-pass filter on this spectrum; label propagation and PageRank are smooth functions over the same geometry.

**Pitfalls:** taking eigenvector 0; using `eig` instead of `eigh` (unsorted, complex); forgetting the canonical sign flip; using $|S|$ in the NCut denominator.""",
        "links": [
            {"label": "UW CSE547 HW3 (spectral clustering)", "url": "https://courses.cs.washington.edu/courses/cse547/21sp/homeworks/hw3.pdf"},
            {"label": "Hamilton, Graph Representation Learning (sec. 2.3)", "url": "https://www.cs.mcgill.ca/~wlh/grl_book/"},
        ],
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
        "id": "gnn2-heterophily",
        "type": "recall",
        "track": "graphs",
        "concept": "Failure modes",
        "title": "Heterophily: when neighbour averaging hurts",
        "difficulty": "medium",
        "priority": 3,
        "source": "https://arxiv.org/abs/2006.11468",
        "prompt": r"""Define edge homophily. Why do GCN-style models degrade on heterophilous graphs, and is low homophily always harmful? Describe designs that cope (H2GCN's three, and signed or learned-polynomial filters), and the main evaluation caveat of the classic heterophily benchmarks.""",
        "answer": r"""**Homophily.** Edge homophily $h = |\{(u, v)\in E : y_u = y_v\}|/|E|$; node homophily averages each node's same-label neighbour fraction; class-adjusted variants correct for imbalance (with $C$ balanced classes, random edges already give $h \approx 1/C$). Citation graphs like Cora have $h \approx 0.8$; WebKB (Texas, Wisconsin, Cornell), Actor, Chameleon and Squirrel are around 0.1-0.3.

**Why GCN degrades.** Its layer averages a node with its neighbours (self-loops included): a fixed **low-pass** filter. When most neighbours carry other labels, the average pulls a node's representation toward other classes and washes out its own features; on several heterophilous benchmarks a plain MLP beats GCN.

**Not always harmful** (Ma et al. 2022): what matters is whether the neighbour label *distribution* is informative and consistent per class. In a bipartite "class A links only to class B" graph, aggregation is very informative despite $h = 0$; the bad case is when neighbourhoods are random mixtures.

**Designs that cope:**
- H2GCN: (1) separate ego and neighbour embeddings (no self-loop mixing; concatenate $h_v$ with the aggregate), (2) use higher-order neighbourhoods (2-hop neighbours are often same-label, e.g. in bipartite-like graphs), (3) combine intermediate representations from all layers.
- Learned or signed filters: GPR-GNN learns polynomial coefficients that can be negative (high-pass), FAGCN uses signed attention, so the model can *subtract* neighbours.
- LINKX-style models: MLPs on adjacency rows plus features, cheap and strong.

**Evaluation caveat** (Platonov et al. 2023): Squirrel and Chameleon contain many duplicate nodes, so train/test leak; the WebKB sets have a few hundred nodes and huge variance. On cleaned, larger heterophilous datasets, standard GNNs with separate ego/neighbour weights and residuals are competitive with specialized models.""",
        "key_points": [
            "edge homophily h = fraction of edges joining same-label nodes (Cora ≈ 0.8; WebKB/Chameleon/Squirrel ≈ 0.1-0.3)",
            "GCN is a low-pass filter averaging self with mostly other-label neighbours, washing out own features; MLP can beat it",
            "low homophily is not always harmful: consistent per-class neighbour distributions (e.g. bipartite) remain informative",
            "H2GCN: separate ego/neighbour embeddings, higher-order (2-hop) neighbourhoods, combine intermediate layers",
            "signed/learned filters (GPR-GNN, FAGCN) allow high-pass behaviour",
            "benchmark caveat: duplicates leak in Squirrel/Chameleon, tiny WebKB sets; on cleaned data standard GNNs with residuals are competitive",
        ],
        "links": [
            {"label": "Zhu et al. 2020 (H2GCN)", "url": "https://arxiv.org/abs/2006.11468"},
            {"label": "Platonov et al. 2023 (heterophily evaluation)", "url": "https://arxiv.org/abs/2302.11640"},
            {"label": "Ma et al. 2021 (Is homophily a necessity?)", "url": "https://arxiv.org/abs/2106.06134"},
        ],
    },
    {
        "id": "gnn2-graph-ssl",
        "type": "recall",
        "track": "graphs",
        "concept": "Node embeddings",
        "title": "Self-supervised GNN pretraining: GAE, DGI, GRACE, GraphCL",
        "difficulty": "hard",
        "priority": 2,
        "source": "https://www.cs.mcgill.ca/~wlh/grl_book/files/GRL_Book.pdf",
        "prompt": r"""How do you pretrain a GNN encoder without labels? Compare edge reconstruction (GAE/VGAE), Deep Graph Infomax, and augmentation-based contrastive learning at the node level (GRACE) and graph level (GraphCL): the objective, what the positives and negatives are, and the main pitfalls.""",
        "answer": r"""**Reconstruction (GAE / VGAE, Kipf & Welling 2016).** A GCN encoder gives $z_v$; an inner-product decoder $\sigma(z_u^\top z_v)$ reconstructs $A$ with BCE over edges and sampled non-edges; VGAE makes $z_v$ Gaussian (reparameterized) and adds a KL term. It is natural for link prediction but weak for node classification: a GNN already smooths over neighbours, so "predict my neighbours" adds little beyond proximity.

**Deep Graph Infomax (Veličković et al. 2019).** Maximize mutual information between each node's local embedding $h_i$ and a global summary $s = \sigma(\tfrac1N\sum_ih_i)$, using a bilinear discriminator $D(h_i, s) = \sigma(h_i^\top Ws)$ and BCE. Negatives come from a **corrupted graph**: same adjacency, row-shuffled features, encoded by the same GNN. The encoder must make node embeddings that "belong" to their graph.

**GRACE (node level).** Two views by edge dropping and feature masking; InfoNCE where the positive for node $v$ in view 1 is node $v$ in view 2, and negatives are all other nodes in both views ($O(N^2)$ similarities, so subsample at scale).

**GraphCL (graph level).** Augmentations: node dropping, edge perturbation, attribute masking, subgraph sampling; NT-Xent over graph readouts with in-batch negatives. Its finding: the best augmentation is dataset-dependent.

**Negative-free variants:** BGRL and other bootstrap methods (online/target networks) avoid the $O(N^2)$ negatives.

**Pitfalls:**
- Augmentations can change semantics: perturbing a molecule's bonds changes the molecule, so "invariance" may be invariance to the label.
- Randomly initialized GNNs are already a strong baseline under linear probing (the DGI paper reports it), so gains must be measured against it.
- Transductive leakage: pretraining on the full graph including test nodes' features is standard but must be stated.
- Pretraining on unrelated graph domains can hurt (negative transfer).""",
        "key_points": [
            "GAE/VGAE: GCN encoder + inner-product decoder reconstructing A (VGAE adds Gaussian latents and KL); good for links, weak for node classification",
            "DGI: discriminator between (node embedding, global summary) pairs; negatives from a corrupted graph with row-shuffled features",
            "GRACE: two augmented views (edge dropping, feature masking), same node across views is the positive, all other nodes negatives",
            "GraphCL: graph-level contrast with node dropping, edge perturbation, attribute masking, subgraph sampling; best augmentation is dataset-dependent",
            "pitfalls: label-changing augmentations (molecules), random-init encoder is a strong baseline, O(N²) negatives (BGRL avoids them)",
        ],
        "links": [
            {"label": "Velickovic et al. 2018 (Deep Graph Infomax)", "url": "https://arxiv.org/abs/1809.10341"},
            {"label": "Zhu et al. 2020 (GRACE)", "url": "https://arxiv.org/abs/2006.04131"},
            {"label": "You et al. 2020 (GraphCL)", "url": "https://arxiv.org/abs/2010.13902"},
            {"label": "Kipf & Welling 2016 (VGAE)", "url": "https://arxiv.org/abs/1611.07308"},
        ],
    },
    {
        "id": "gnn2-egnn-equivariance",
        "type": "math",
        "track": "graphs",
        "concept": "Message passing",
        "title": "E(n)-equivariant message passing (EGNN) for 3D graphs",
        "difficulty": "hard",
        "priority": 2,
        "source": "https://arxiv.org/abs/2102.09844",
        "prompt": r"""Nodes carry invariant features $h_i$ and 3D coordinates $x_i$ (atoms in a molecule). The EGNN layer is
$$m_{ij} = \phi_e\big(h_i, h_j, \|x_i - x_j\|^2\big),\quad x_i' = x_i + C\sum_{j\ne i}(x_i - x_j)\,\phi_x(m_{ij}),\quad h_i' = \phi_h\Big(h_i, \sum_{j\ne i}m_{ij}\Big),$$
with arbitrary MLPs $\phi_e, \phi_x, \phi_h$ and a constant $C$.

(a) Prove that for any orthogonal $Q$ and translation $t$, transforming the input by $x_i \mapsto Qx_i + t$ gives $h_i' \mapsto h_i'$ (invariant) and $x_i' \mapsto Qx_i' + t$ (equivariant).

(b) Why not just feed raw coordinates to an MLP or a standard GNN? Compare with invariant models (SchNet, DimeNet) and with spherical-harmonic tensor networks, and name one limitation of E(n) symmetry for chemistry.""",
        "answer": r"""**(a)** Distances are invariant: $\|(Qx_i + t) - (Qx_j + t)\|^2 = \|Q(x_i - x_j)\|^2 = \|x_i - x_j\|^2$ since $Q^\top Q = I$. So every $m_{ij}$ is unchanged, hence $\sum_jm_{ij}$ and $h_i'$ are **invariant**. For coordinates,
$$(Qx_i + t) + C\sum_j\big(Q(x_i - x_j)\big)\phi_x(m_{ij}) = Q\Big(x_i + C\sum_j(x_i - x_j)\phi_x(m_{ij})\Big) + t = Qx_i' + t,$$
using that $\phi_x(m_{ij})$ is an invariant scalar and relative vectors $x_i - x_j$ rotate but ignore translation. So $x'$ is **equivariant**. Sums over $j$ keep permutation equivariance as in any MPNN, and compositions of such layers stay $E(n)$-equivariant. ∎

**(b)** Raw coordinates in an MLP break the symmetry: the model must learn from data (or rotation augmentation) that a rotated molecule is the same molecule, which costs samples and gives only approximate invariance.
- **Invariant models** (SchNet: distances; DimeNet: distances + angles) are exactly invariant and output scalars such as energy; vector outputs like forces come as $-\nabla_xE$, which is automatically equivariant and conservative. But they cannot carry directional information between layers except through these invariants.
- **Tensor field networks / NequIP / MACE** carry higher-order equivariant features (spherical harmonics, Clebsch-Gordan tensor products): more expressive and data-efficient, but costly. EGNN gets equivariance with only scalar messages and vector updates along $x_i - x_j$: $O(|E|)$ and simple, but less expressive (only degree-1 vectors).
- **Limitation:** $E(n)$ includes **reflections**, so the model cannot distinguish a chiral molecule from its mirror image (invariant features are identical). Chirality-aware models use $SE(3)$ with pseudo-scalars (e.g. cross products or triple products). Some large models drop built-in equivariance and rely on augmentation, trading exactness for scale.""",
        "key_points": [
            "pairwise distances are invariant under x → Qx + t (QᵀQ = I), so messages m_ij and h' are invariant",
            "coordinate update along relative vectors (x_i − x_j) times invariant scalars gives x' → Qx' + t (translation cancels in differences)",
            "permutation equivariance from sum aggregation; composition preserves E(n) equivariance",
            "invariant models (SchNet/DimeNet) output scalars; forces as −∇E are equivariant and conservative",
            "spherical-harmonic tensor networks (TFN/NequIP/MACE) are more expressive but costly; EGNN is cheap with scalar messages",
            "E(n) includes reflections, so EGNN cannot distinguish enantiomers (chirality); SE(3) with pseudo-scalars needed",
        ],
        "links": [{"label": "Satorras et al. 2021 (EGNN)", "url": "https://arxiv.org/abs/2102.09844"}],
    },
    {
        "id": "gnn2-invent-bfs-gnn",
        "type": "intuition",
        "track": "graphs",
        "concept": "Algorithmic reasoning",
        "title": "Invent a GNN that executes BFS and extrapolates",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://web.stanford.edu/class/cs224w/homework/CS224W_Aut2627_HW1.pdf",
        "prompt": r"""Node states are 1-dimensional: the source node starts at 1, all others at 0. After step $t$, a node should hold 1 iff BFS from the source has reached it within $t$ hops. Design the message, aggregation and update so a GNN does this **exactly**, and so that it still works on graphs 10× larger, with much higher degrees, than in training. How many layers do you need? Why would sum or mean aggregation followed by an MLP extrapolate poorly? How would you extend the design to shortest-path distances?""",
        "answer": r"""**Design.** Message $m_{u\to v} = h_u$; aggregation $\max_{u\in N(v)}$; update $h_v^{t+1} = \max\big(h_v^t,\ \max_{u\in N(v)}h_u^t\big)$. This is a logical OR over the closed neighbourhood: after $t$ layers $h_v = 1$ iff $\mathrm{dist}(s, v) \le t$. You need $t = k$ layers for $k$-hop reachability and up to the source's eccentricity (worst case $n - 1$) for full reachability, so in practice use one **weight-tied processor applied recurrently**, with a termination signal when no state changes.

**Why max.** The output is exactly 0/1 regardless of degree or graph size, so nothing has to be learned outside the aggregator; it extrapolates by construction.
- **Sum** gives the *number* of reached neighbours; an MLP must learn "$\ge 1 \Rightarrow 1$". ReLU MLPs become linear outside the training range (Xu et al. 2021, "How neural networks extrapolate"), so counts larger than those seen in training produce wrong values.
- **Mean** divides by degree: one reached neighbour among 100 gives 0.01, which a threshold learned on small-degree graphs misclassifies.

This is **algorithmic alignment**: when the network's fixed operations match the algorithm's reduction (OR, min), the learned part is trivial and sample-efficient.

**Shortest paths (Bellman-Ford).** State $d_v$ (0 at the source, a large value elsewhere); message $d_u + w_{uv}$; aggregation **min**; update $d_v \leftarrow \min(d_v, \min_u(d_u + w_{uv}))$. After $t$ rounds $d_v$ is the shortest distance using at most $t$ edges. Neural execution work (Veličković et al.) trains such processors with max/min aggregation, supervises every intermediate step (hints), and predicts termination, then tests on larger graphs (CLRS-30).""",
        "key_points": [
            "message h_u, max aggregation, update h_v ← max(h_v, max_u h_u): exact OR of the closed neighbourhood",
            "t layers give reachability within t hops; full BFS needs up to eccentricity (n−1) layers, so use a recurrent weight-tied processor with termination",
            "max output is degree/size independent, so it extrapolates; sum needs an MLP threshold that fails outside the training range (ReLU MLPs extrapolate linearly)",
            "mean dilutes by degree (1 of 100 neighbours → 0.01)",
            "algorithmic alignment: aggregator matches the algorithm's reduction; Bellman-Ford uses message d_u + w_uv with min aggregation",
        ],
        "links": [{"label": "CS224W HW1 (Learning BFS with GNN)", "url": "https://web.stanford.edu/class/cs224w/homework/CS224W_Aut2627_HW1.pdf"}],
    },
    {
        "id": "gnn2-commute-time-puzzle",
        "type": "puzzle",
        "track": "graphs",
        "concept": "Failure modes",
        "title": "Commute time across a 6-cycle",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://arxiv.org/abs/2302.06835",
        "prompt": r"""A simple random walk runs on the 6-cycle $C_6$ (nodes $0, \dots, 5$; each step moves to one of the two neighbours uniformly). What is the expected **commute time** between node 0 and the opposite node 3, i.e. the expected number of steps to go from 0 to 3 and then back to 0?""",
        "final_answer": "18",
        "accept": ["18", "18.0"],
        "answer_tol": 1e-9,
        "answer": r"""**Effective resistance.** Treat each edge as a unit resistor. Between opposite nodes there are two parallel paths of 3 edges each: $R_\text{eff} = 3\,\|\,3 = 1.5$.

**Commute-time identity.** $\kappa(u, v) = 2|E|\,R_\text{eff}(u, v) = 2\cdot6\cdot1.5 = $ **18**.

**Check by hitting times.** By symmetry each direction takes the same time; for a cycle, $H(0\to k) = k(n - k) = 3\cdot3 = 9$, and $9 + 9 = 18$. In general $R_\text{eff}(u, v) = (e_u - e_v)^\top L^+(e_u - e_v)$ with $L^+$ the Laplacian pseudoinverse.

**Why GNN people care.** Effective resistance measures how well-connected two nodes are through *all* paths. High resistance means information between them must squeeze through few routes: Black et al. (2023) bound the sensitivity of node $v$'s output to node $u$'s input in terms of $R_\text{eff}(u, v)$, so pairs with high resistance are **over-squashed**. Rewiring methods add edges that most reduce total effective resistance (equivalently increase the spectral gap), and resistance is also a useful positional/structural encoding.""",
        "links": [{"label": "Black et al. 2023 (over-squashing via effective resistance)", "url": "https://arxiv.org/abs/2302.06835"}],
    },
]
