# Forward Pass content: Transformers & Architectures track (id prefix tf-).

ITEMS = [
    # ------------------------------------------------------------------ Attention (code)
    {
        "id": "tf-sdpa-mask",
        "type": "code",
        "track": "transformers",
        "concept": "Attention",
        "title": "Scaled dot-product attention with a boolean mask",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `attention(Q, K, V, mask=None)`.

- `Q`: shape `(..., n, d_k)`, `K`: `(..., m, d_k)`, `V`: `(..., m, d_v)` (same leading batch/head dims).
- `mask`: `None` or a boolean array broadcastable to `(..., n, m)`. `True` means query $i$ may attend to key $j$.
- Return an array of shape `(..., n, d_v)`.

$$\mathrm{Attn}(Q,K,V)=\mathrm{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_k}}+B\Big)V,\qquad B_{ij}=\begin{cases}0 & \text{mask}_{ij}\\ -\infty & \text{otherwise}\end{cases}$$

Requirements:
- Numerically stable for very large logits (no overflow, no NaN).
- A query row whose mask is entirely `False` (e.g. a padding query) returns a row of **zeros**, not NaN.

**Example**
```
Q = np.array([[1., 0.]]); K = np.array([[1., 0.], [0., 1.]]); V = np.array([[1., 2.], [3., 4.]])
attention(Q, K, V)                             -> [[1.6605, 2.6605]]
attention(Q, K, V, np.array([[False, True]]))  -> [[3., 4.]]
```""",
        "starter": "def attention(Q, K, V, mask=None):\n    import numpy as np\n    pass\n",
        "solution": r"""def attention(Q, K, V, mask=None):
    import numpy as np
    Q = np.asarray(Q, dtype=float)
    K = np.asarray(K, dtype=float)
    V = np.asarray(V, dtype=float)
    s = Q @ np.swapaxes(K, -1, -2) / np.sqrt(Q.shape[-1])
    if mask is not None:
        s = np.where(mask, s, -np.inf)
    m = s.max(axis=-1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)      # fully masked row: avoid -inf - -inf
    e = np.exp(s - m)
    z = e.sum(axis=-1, keepdims=True)
    p = e / np.where(z > 0, z, 1.0)           # fully masked row -> all-zero weights
    return p @ V
""",
        "setup": r"""def _ref_attn2d(Q, K, V):
    S = Q @ K.T / np.sqrt(Q.shape[1])
    P = np.exp(S - S.max(axis=1, keepdims=True))
    P = P / P.sum(axis=1, keepdims=True)
    return P @ V
_r = np.random.RandomState(3)
QS, KS, VS = _r.randn(4, 8), _r.randn(6, 8), _r.randn(6, 3)
QB4, KB4, VB4 = _r.randn(2, 3, 5, 4), _r.randn(2, 3, 5, 4), _r.randn(2, 3, 5, 6)
""",
        "tests": [
            {"call": "attention(np.array([[1., 0.]]), np.array([[1., 0.], [0., 1.]]), np.array([[1., 2.], [3., 4.]]))",
             "expect": "np.array([[1 + 2 / (1 + np.exp(1 / np.sqrt(2))), 2 + 2 / (1 + np.exp(1 / np.sqrt(2)))]])"},
            {"call": "attention(np.array([[1., 0.]]), np.array([[1., 0.], [0., 1.]]), np.array([[1., 2.], [3., 4.]]), np.array([[False, True]]))",
             "expect": "np.array([[3., 4.]])"},
            {"call": "attention(np.ones((2, 2)), np.ones((3, 2)), np.arange(6.).reshape(3, 2), np.array([[True, True, True], [False, False, False]]))",
             "expect": "np.array([[2., 3.], [0., 0.]])", "hidden": True},
            {"call": "attention(QB4, KB4, VB4, np.tril(np.ones((5, 5), dtype=bool)))",
             "check": "out.shape == (2, 3, 5, 6) and np.allclose(out[..., 0, :], VB4[..., 0, :])", "hidden": True},
            {"call": "attention(np.array([[1000., 0.]]), np.array([[1., 0.], [0., 1.]]), np.array([[1., 2.], [3., 4.]]))",
             "expect": "np.array([[1., 2.]])", "hidden": True},
            {"call": "attention(QS, KS, VS)", "expect": "_ref_attn2d(QS, KS, VS)", "hidden": True},
        ],
        "answer": r"""Compute logits $S = QK^\top/\sqrt{d_k}$ with `np.swapaxes(K, -1, -2)` so arbitrary leading dims broadcast, set disallowed entries to $-\infty$ with `np.where`, subtract the row max, exponentiate, normalize, multiply by $V$.

**Pitfalls**
- Fully masked rows: the row max is $-\infty$ and $-\infty-(-\infty)=\text{NaN}$. Replace a non-finite max by 0 so every `exp` is 0, then divide by 1 instead of 0. Real kernels do the same (padding queries, or the first rows of some sliding-window/varlen layouts).
- Use $-\infty$ (or the dtype's min) rather than a fixed `-1e9`: with bf16/fp16 logits `-1e9` overflows, and with large real logits a fixed constant may not dominate.
- Mask convention: here `True` = keep. PyTorch's `scaled_dot_product_attention` uses the same convention for bool masks, but `nn.MultiheadAttention`'s `key_padding_mask` uses `True` = ignore. Flipped masks are a classic silent bug.

**Cost** $O(nmd)$ time and $O(nm)$ memory for the score matrix; FlashAttention removes the memory term.""",
    },
    {
        "id": "tf-causal-mask",
        "type": "code",
        "track": "transformers",
        "concept": "Attention",
        "title": "Causal and sliding-window masks with a KV offset",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `causal_mask(n_q, n_k, window=None)` returning a boolean array of shape `(n_q, n_k)` (`True` = may attend).

The `n_q` queries are the **last** `n_q` positions of a sequence of length `n_k` (as when decoding with a KV cache, or chunked prefill). So query `i` sits at absolute position $p_i = i + (n_k - n_q)$ and key `j` at position $j$.

- Causal: query $i$ may attend key $j$ iff $j \le p_i$.
- Sliding window (if `window` is an int $w \ge 1$): additionally require $p_i - j < w$, i.e. each query sees at most $w$ keys including itself.

Constraints: $1 \le n_q \le n_k$. Return dtype `bool`.

**Example**
```
causal_mask(2, 4)            -> [[ True,  True,  True, False],
                                 [ True,  True,  True,  True]]
causal_mask(4, 4, window=2)  -> [[ True, False, False, False],
                                 [ True,  True, False, False],
                                 [False,  True,  True, False],
                                 [False, False,  True,  True]]
```""",
        "starter": "def causal_mask(n_q, n_k, window=None):\n    import numpy as np\n    pass\n",
        "solution": r"""def causal_mask(n_q, n_k, window=None):
    import numpy as np
    qpos = np.arange(n_q)[:, None] + (n_k - n_q)
    kpos = np.arange(n_k)[None, :]
    m = kpos <= qpos
    if window is not None:
        m = m & ((qpos - kpos) < window)
    return m
""",
        "tests": [
            {"call": "causal_mask(3, 3)", "expect": "np.tril(np.ones((3, 3), dtype=bool))"},
            {"call": "causal_mask(2, 4)", "expect": "np.array([[True, True, True, False], [True, True, True, True]])"},
            {"call": "causal_mask(4, 4, window=2)",
             "expect": "np.array([[1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=bool)", "hidden": True},
            {"call": "causal_mask(1, 5, window=3)", "expect": "np.array([[False, False, True, True, True]])", "hidden": True},
            {"call": "causal_mask(3, 3, window=1)", "expect": "np.eye(3, dtype=bool)", "hidden": True},
            {"call": "causal_mask(5, 7, window=3)", "check": "out.dtype == np.bool_ and out.shape == (5, 7) and int(out.sum()) == 15", "hidden": True},
        ],
        "answer": r"""Build position grids and compare: `qpos = arange(n_q)[:, None] + (n_k - n_q)`, `kpos = arange(n_k)[None, :]`, mask `kpos <= qpos`, and for a window also `qpos - kpos < w`.

**Why the offset matters.** `np.tril(np.ones((n_q, n_k)))` is top-left aligned: for one decode query against a cache of 100 keys it would let the query see only key 0. The correct alignment is bottom-right (FlashAttention 2.1+ switched to bottom-right for `causal=True` when $n_q \ne n_k$; older versions were top-left, a real source of bugs).

**Sliding window** (Longformer local, Mistral SWA with $w = 4096$): each layer sees $w$ tokens but stacking $L$ layers gives an effective receptive field of about $L \cdot w$. Cost per query drops from $O(n)$ to $O(w)$ and the KV cache can be a rolling buffer of size $w$. Combined with attention sinks (keep the first few tokens) for streaming.

Cost $O(n_q n_k)$ to materialize; real kernels never build it, they skip fully masked tiles.""",
    },
    {
        "id": "tf-attention-backward",
        "type": "code",
        "track": "transformers",
        "concept": "Attention",
        "title": "Backward pass of softmax attention (dQ, dK, dV)",
        "difficulty": "hard",
        "priority": 3,
        "source": "https://github.com/stanford-cs336/assignment2-systems",
        "prompt": r"""Implement the backward pass of single-head scaled dot-product attention:

`attention_backward(Q, K, V, dO, causal=False) -> (dQ, dK, dV)`

Forward pass (not returned, but you need its intermediates):
$$S = \frac{QK^\top}{\sqrt d},\qquad P = \mathrm{softmax}_{\text{row}}(S + B),\qquad O = PV$$
where $B_{ij} = -\infty$ for $j > i$ if `causal=True` (then $n = m$), else $B = 0$.

- `Q`: `(n, d)`, `K`: `(m, d)`, `V`: `(m, d_v)`, `dO` $= \partial L/\partial O$: `(n, d_v)`.
- Return $\partial L/\partial Q$, $\partial L/\partial K$, $\partial L/\partial V$ with the shapes of `Q`, `K`, `V`.
- Must be stable for large logits (no overflow, no NaN).
- Use the softmax backward identity $dS_{ij} = P_{ij}\,(dP_{ij} - D_i)$ with $D_i = \sum_j P_{ij}\,dP_{ij}$, and show that $D_i = \sum_c dO_{ic}\,O_{ic}$.

**Example** (one key: the softmax output is constant, so only `V` gets a gradient)
```
attention_backward(np.array([[1., 2.]]), np.array([[3., -1.]]),
                   np.array([[5., 7., 9.]]), np.array([[1., 0., -1.]]))
-> (array([[0., 0.]]), array([[0., 0.]]), array([[1., 0., -1.]]))
```
The tests compare against central finite differences of $L = \sum_{i,c} O_{ic}\,dO_{ic}$.""",
        "starter": "def attention_backward(Q, K, V, dO, causal=False):\n    import numpy as np\n    pass\n",
        "solution": r"""def attention_backward(Q, K, V, dO, causal=False):
    import numpy as np
    Q, K, V, dO = (np.asarray(a, dtype=float) for a in (Q, K, V, dO))
    scale = 1.0 / np.sqrt(Q.shape[1])
    S = Q @ K.T * scale
    if causal:
        S = np.where(np.tril(np.ones(S.shape, dtype=bool)), S, -np.inf)
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S)
    P = P / P.sum(axis=1, keepdims=True)
    O = P @ V
    dV = P.T @ dO
    dP = dO @ V.T
    D = (dO * O).sum(axis=1, keepdims=True)      # = rowsum(P * dP), no second pass over P
    dS = P * (dP - D)
    dQ = dS @ K * scale
    dK = dS.T @ Q * scale
    return dQ, dK, dV
""",
        "setup": r"""def _fwd(Q, K, V, causal=False):
    S = Q @ K.T / np.sqrt(Q.shape[1])
    if causal:
        S = S + np.triu(np.full(S.shape, -np.inf), 1)
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S)
    return (P / P.sum(axis=1, keepdims=True)) @ V
def _fd(Q, K, V, dO, causal=False, eps=1e-6):
    Q, K, V = Q.copy(), K.copy(), V.copy()
    grads = []
    for X in (Q, K, V):
        G = np.zeros_like(X)
        for idx in np.ndindex(*X.shape):
            old = X[idx]
            X[idx] = old + eps
            lp = np.sum(_fwd(Q, K, V, causal) * dO)
            X[idx] = old - eps
            lm = np.sum(_fwd(Q, K, V, causal) * dO)
            X[idx] = old
            G[idx] = (lp - lm) / (2 * eps)
        grads.append(G)
    return tuple(grads)
def _jac_ref(Q, K, V, dO, causal=False):
    # separate implementation: explicit per-row softmax Jacobian diag(p) - p p^T
    n, d = Q.shape
    S = Q @ K.T / np.sqrt(d)
    if causal:
        S = S + np.triu(np.full(S.shape, -np.inf), 1)
    dQ, dK, dV = np.zeros_like(Q), np.zeros_like(K), np.zeros_like(V)
    for i in range(n):
        p = np.exp(S[i] - S[i].max())
        p = p / p.sum()
        dV += np.outer(p, dO[i])
        ds = (np.diag(p) - np.outer(p, p)) @ (V @ dO[i])
        dQ[i] = ds @ K / np.sqrt(d)
        dK += np.outer(ds, Q[i]) / np.sqrt(d)
    return dQ, dK, dV
_r = np.random.RandomState(23)
QA, KA, VA, GA = _r.randn(3, 4), _r.randn(5, 4), _r.randn(5, 2), _r.randn(3, 2)
QC, KC, VC, GC = _r.randn(5, 4), _r.randn(5, 4), _r.randn(5, 3), _r.randn(5, 3)
QL, KL, VL, GL = _r.randn(6, 8) * 40, _r.randn(6, 8), _r.randn(6, 4), _r.randn(6, 4)
""",
        "tests": [
            {"call": "attention_backward(np.array([[1., 2.]]), np.array([[3., -1.]]), np.array([[5., 7., 9.]]), np.array([[1., 0., -1.]]))",
             "expect": "(np.zeros((1, 2)), np.zeros((1, 2)), np.array([[1., 0., -1.]]))"},
            {"call": "attention_backward(QA, KA, VA, GA)", "expect": "_fd(QA, KA, VA, GA)"},
            {"call": "attention_backward(QC, KC, VC, GC, causal=True)", "expect": "_fd(QC, KC, VC, GC, True)", "hidden": True},
            {"call": "attention_backward(QL, KL, VL, GL)", "expect": "_jac_ref(QL, KL, VL, GL)", "hidden": True},
            {"call": "attention_backward(QC, KC, VC, GC, causal=True)",
             "check": "np.allclose(out[1].sum(axis=0), 0) and np.allclose(out[0][0], 0) and out[2].shape == (5, 3)", "hidden": True},
            {"call": "attention_backward(QL, KL, VL, GL, causal=True)", "expect": "_jac_ref(QL, KL, VL, GL, True)", "hidden": True},
            {"call": "attention_backward(np.array([[2000., 0.]]), np.array([[1., 0.], [1., 0.]]), np.eye(2), np.array([[1., -1.]]))",
             "expect": "(np.zeros((1, 2)), np.array([[500 * np.sqrt(2), 0.], [-500 * np.sqrt(2), 0.]]), np.array([[0.5, -0.5], [0.5, -0.5]]))",
             "hidden": True},
        ],
        "answer": r"""Recompute the forward pass with a stable softmax, then apply the chain rule:
$$dV = P^\top dO,\quad dP = dO\,V^\top,\quad dS = P\odot(dP - D\mathbf 1^\top),\quad dQ = \frac{dS\,K}{\sqrt d},\quad dK = \frac{dS^\top Q}{\sqrt d}.$$

**Why $D$:** each row's softmax Jacobian is $\mathrm{diag}(p) - pp^\top$, so $ds = p\odot(dp - p\cdot dp)$. And $p\cdot dp = \sum_j p_j\,(v_j\cdot dO_i) = O_i\cdot dO_i$, so $D = \mathrm{rowsum}(dO\odot O)$ comes from two $(n, d_v)$ arrays instead of another pass over the $n\times m$ matrix. FlashAttention-2's backward computes $D$ this way first, then recomputes $P = \exp(S - \mathrm{lse})$ tile by tile from $Q$, $K$ and the saved log-sum-exp; it accumulates $dK, dV$ per key block and $dQ$ across key blocks.

**Masking** needs no special case: masked entries have $P = 0$, hence $dS = 0$.

**Cost:** four $O(nmd)$ matmuls ($dV$, $dP$, $dQ$, $dK$) versus two in the forward pass, so backward is about 2x forward (about 2.5x with FlashAttention's recompute of $S$).

**Sanity checks** (two hidden tests use them):
- $\sum_j dK_j = 0$: adding the same vector to every key shifts each row's logits by a constant, which softmax ignores.
- A causal query that sees one key gets $dQ = 0$.

**Pitfalls:** dropping the $1/\sqrt d$ on $dQ$ or $dK$; writing $dK = dS\,Q$ instead of $dS^\top Q$; computing $D$ as `dP.sum(axis=1)`, which is missing the $P$ weights.""",
        "links": [{"label": "CS336 assignment 2 (FlashAttention-2 fwd/bwd)", "url": "https://github.com/stanford-cs336/assignment2-systems"},
                  {"label": "FlashAttention-2", "url": "https://arxiv.org/abs/2307.08691"}],
    },
    # ------------------------------------------------------------------ Multi-head (code)
    {
        "id": "tf-mha-forward",
        "type": "code",
        "track": "transformers",
        "concept": "Multi-head & KV sharing",
        "title": "Multi-head attention forward with given weights",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `mha(X, Wq, Wk, Wv, Wo, n_heads, causal=False)` (self-attention, no biases).

- `X`: `(n, d_model)`; `Wq, Wk, Wv, Wo`: `(d_model, d_model)`; `d_head = d_model // n_heads`.
- `Q = X @ Wq`, `K = X @ Wk`, `V = X @ Wv`. Head `h` uses **columns** `h*d_head : (h+1)*d_head` of `Q`, `K`, `V`.
- Each head: $\mathrm{softmax}(Q_h K_h^\top/\sqrt{d_{head}})V_h$, with a causal mask if `causal=True`.
- Concatenate head outputs along the feature axis in head order to get `(n, d_model)`, then multiply by `Wo`.
- Return `(n, d_model)`.

**Example**
```
I = np.eye(2)
mha(I, I, I, I, I, 1, causal=True)
-> [[1.    , 0.    ],
    [0.3302, 0.6698]]      # row 1: softmax([0, 1/sqrt(2)]) applied to V rows
```
Constraints: `d_model % n_heads == 0`. Vectorize over heads (no Python loop over tokens).""",
        "starter": "def mha(X, Wq, Wk, Wv, Wo, n_heads, causal=False):\n    import numpy as np\n    pass\n",
        "solution": r"""def mha(X, Wq, Wk, Wv, Wo, n_heads, causal=False):
    import numpy as np
    n, d = X.shape
    dh = d // n_heads
    def heads(W):
        return (X @ W).reshape(n, n_heads, dh).transpose(1, 0, 2)   # (h, n, dh)
    Q, K, V = heads(Wq), heads(Wk), heads(Wv)
    S = Q @ K.transpose(0, 2, 1) / np.sqrt(dh)                   # (h, n, n)
    if causal:
        S = np.where(np.tril(np.ones((n, n), dtype=bool)), S, -np.inf)
    S = S - S.max(axis=-1, keepdims=True)
    P = np.exp(S)
    P = P / P.sum(axis=-1, keepdims=True)
    O = (P @ V).transpose(1, 0, 2).reshape(n, d)                 # concat heads
    return O @ Wo
""",
        "setup": r"""def _ref_mha(X, Wq, Wk, Wv, Wo, h, causal=False):
    n, d = X.shape
    dh = d // h
    outs = []
    for i in range(h):
        c = slice(i * dh, (i + 1) * dh)
        q, k, v = X @ Wq[:, c], X @ Wk[:, c], X @ Wv[:, c]
        s = q @ k.T / np.sqrt(dh)
        if causal:
            for a in range(n):
                s[a, a + 1:] = -np.inf
        s = s - s.max(axis=1, keepdims=True)
        p = np.exp(s)
        p = p / p.sum(axis=1, keepdims=True)
        outs.append(p @ v)
    return np.concatenate(outs, axis=1) @ Wo
_r = np.random.RandomState(7)
X1 = _r.randn(5, 8)
W1 = [_r.randn(8, 8) for _ in range(4)]
X2 = _r.randn(7, 12)
W2 = [_r.randn(12, 12) * 0.5 for _ in range(4)]
""",
        "tests": [
            {"call": "mha(np.eye(2), np.eye(2), np.eye(2), np.eye(2), np.eye(2), 1, causal=True)",
             "expect": "np.array([[1., 0.], [1 / (1 + np.exp(1 / np.sqrt(2))), 1 / (1 + np.exp(-1 / np.sqrt(2)))]])"},
            {"call": "mha(X1, *W1, 2)", "expect": "_ref_mha(X1, *W1, 2)"},
            {"call": "mha(X1, *W1, 4, causal=True)", "expect": "_ref_mha(X1, *W1, 4, True)", "hidden": True},
            {"call": "mha(X2, *W2, 3, causal=True)", "expect": "_ref_mha(X2, *W2, 3, True)", "hidden": True},
            {"call": "mha(X2, *W2, 1)", "expect": "_ref_mha(X2, *W2, 1)", "hidden": True},
            {"call": "(mha(X2, *W2, 3, causal=True), mha(np.vstack([X2[:-1], X2[-1:] + 5.0]), *W2, 3, causal=True))",
             "check": "np.allclose(out[0][:-1], out[1][:-1]) and not np.allclose(out[0][-1], out[1][-1])", "hidden": True},
        ],
        "answer": r"""Project once with the full matrices, then `reshape(n, h, d_head).transpose(1, 0, 2)` to get `(h, n, d_head)`; batched matmuls do all heads at once; undo the transpose and reshape to concatenate, then apply `Wo`.

**Why reshape works:** column $c = h\cdot d_{head} + j$ of $XW_q$ goes to head $h$, dim $j$, which is exactly what `reshape(n, h, d_head)` does on the last axis (C order). Reshaping to `(h, n, d_head)` directly without the transpose is a common bug: it mixes tokens and heads.

**Cost** $O(n d^2)$ for projections plus $O(n^2 d)$ for scores (summed over heads, $h \cdot n^2 \cdot d/h$). Same FLOPs and parameters as a single head of width $d$.

**Scale** uses $\sqrt{d_{head}}$, not $\sqrt{d_{model}}$.

In practice the three projections are fused into one `(d, 3d)` matmul, and K/V heads may be fewer than Q heads (GQA).""",
    },
    {
        "id": "tf-gqa-attention",
        "type": "code",
        "track": "transformers",
        "concept": "Multi-head & KV sharing",
        "title": "Grouped-query attention (MQA as a special case)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `gqa(Q, K, V, causal=True)` for self-attention with shared K/V heads.

- `Q`: `(h_q, n, d)`; `K`: `(h_kv, n, d)`; `V`: `(h_kv, n, d_v)`; `h_q % h_kv == 0`.
- Group size $g = h_q / h_{kv}$. Query head $i$ uses K/V head $\lfloor i / g \rfloor$ (consecutive query heads share a K/V head).
- Per head: $\mathrm{softmax}(Q_i K_{\lfloor i/g\rfloor}^\top / \sqrt{d})\,V_{\lfloor i/g\rfloor}$, causal-masked if `causal`.
- Return `(h_q, n, d_v)`.

$h_{kv} = h_q$ is ordinary MHA; $h_{kv} = 1$ is multi-query attention (MQA).

**Example**: with `h_q = 4, h_kv = 2`, query heads 0 and 1 read K/V head 0; heads 2 and 3 read K/V head 1.""",
        "starter": "def gqa(Q, K, V, causal=True):\n    import numpy as np\n    pass\n",
        "solution": r"""def gqa(Q, K, V, causal=True):
    import numpy as np
    hq, n, d = Q.shape
    g = hq // K.shape[0]
    K = np.repeat(K, g, axis=0)          # head i -> kv head i // g
    V = np.repeat(V, g, axis=0)
    S = Q @ K.transpose(0, 2, 1) / np.sqrt(d)
    if causal:
        S = np.where(np.tril(np.ones((n, K.shape[1]), dtype=bool)), S, -np.inf)
    S = S - S.max(axis=-1, keepdims=True)
    P = np.exp(S)
    P = P / P.sum(axis=-1, keepdims=True)
    return P @ V
""",
        "setup": r"""def _ref_head(q, k, v, causal):
    s = q @ k.T / np.sqrt(q.shape[1])
    if causal:
        s = np.where(np.tril(np.ones(s.shape, dtype=bool)), s, -np.inf)
    s = s - s.max(axis=1, keepdims=True)
    p = np.exp(s)
    p = p / p.sum(axis=1, keepdims=True)
    return p @ v
def _ref_gqa(Q, K, V, causal=True):
    g = Q.shape[0] // K.shape[0]
    return np.stack([_ref_head(Q[i], K[i // g], V[i // g], causal) for i in range(Q.shape[0])])
_r = np.random.RandomState(11)
QA, KA, VA = _r.randn(4, 5, 8), _r.randn(4, 5, 8), _r.randn(4, 5, 8)
QB, KB, VB = _r.randn(4, 6, 8), _r.randn(2, 6, 8), _r.randn(2, 6, 3)
QC, KC, VC = _r.randn(3, 5, 4), _r.randn(1, 5, 4), _r.randn(1, 5, 4)
QD, KD, VD = _r.randn(6, 7, 4), _r.randn(3, 7, 4), _r.randn(3, 7, 4)
""",
        "tests": [
            {"call": "gqa(QA, KA, VA)", "expect": "_ref_gqa(QA, KA, VA)"},
            {"call": "gqa(QB, KB, VB)", "expect": "_ref_gqa(QB, KB, VB)"},
            {"call": "gqa(QC, KC, VC)", "expect": "_ref_gqa(QC, KC, VC)", "hidden": True},
            {"call": "gqa(QD, KD, VD, causal=False)", "expect": "_ref_gqa(QD, KD, VD, False)", "hidden": True},
            {"call": "gqa(QB, KB, VB)[1]", "expect": "_ref_head(QB[1], KB[0], VB[0], True)", "hidden": True},
            {"call": "gqa(QB, KB, VB).shape", "expect": "(4, 6, 3)", "hidden": True},
        ],
        "answer": r"""Expand K/V along the head axis with `np.repeat(K, g, axis=0)` (head $i \to i // g$), then run ordinary batched attention. Real kernels avoid materializing the repeat: they index the shared K/V tile for each query-head group (or reshape Q to `(h_kv, g*n, d)` so a group's queries hit one K/V head in one matmul).

**Pitfall:** `np.tile(K, (g, 1, 1))` maps head $i \to i \bmod h_{kv}$, which is a different (wrong) grouping. With checkpoints, the grouping convention must match training.

**Why GQA:** the KV cache per token per layer is $2\cdot h_{kv}\cdot d\cdot$bytes, so it shrinks by $h_q/h_{kv}$ (8x for Llama-2-70B: 64 query heads, 8 KV heads). Decoding is memory-bandwidth bound on reading that cache, so it speeds up almost proportionally; quality stays close to MHA, unlike MQA ($h_{kv}=1$).

Cost: same attention FLOPs as MHA; only K/V projection FLOPs and cache bytes shrink.""",
        "links": [{"label": "GQA (Ainslie et al. 2023)", "url": "https://arxiv.org/abs/2305.13245"}],
    },
    # ------------------------------------------------------------------ Positional encoding (code)
    {
        "id": "tf-rope-apply",
        "type": "code",
        "track": "transformers",
        "concept": "Positional encoding",
        "title": "Apply rotary position embeddings (RoPE)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `rope(x, positions, base=10000.0)`.

- `x`: `(n, d)` float array (one head's queries or keys), `d` even.
- `positions`: int array `(n,)`, the absolute position of each row.
- Use the **interleaved pair** convention: for $i = 0,\dots,d/2-1$, the pair $(x_{2i}, x_{2i+1})$ at position $m$ is rotated by angle $m\theta_i$ with $\theta_i = \text{base}^{-2i/d}$:

$$\begin{pmatrix}x'_{2i}\\ x'_{2i+1}\end{pmatrix}=\begin{pmatrix}\cos m\theta_i & -\sin m\theta_i\\ \sin m\theta_i & \cos m\theta_i\end{pmatrix}\begin{pmatrix}x_{2i}\\ x_{2i+1}\end{pmatrix}$$

- Return a new `(n, d)` array (do not modify `x`).

The tests check the defining property: $\langle \mathrm{rope}(q, m), \mathrm{rope}(k, n)\rangle$ depends only on $m - n$.

**Example**
```
rope(np.array([[1., 0.]]), np.array([1]))  ->  [[cos(1), sin(1)]] = [[0.5403, 0.8415]]
```""",
        "starter": "def rope(x, positions, base=10000.0):\n    import numpy as np\n    pass\n",
        "solution": r"""def rope(x, positions, base=10000.0):
    import numpy as np
    x = np.asarray(x, dtype=float)
    n, d = x.shape
    inv_freq = base ** (-np.arange(0, d, 2) / d)                       # theta_i, (d/2,)
    ang = np.asarray(positions, dtype=float)[:, None] * inv_freq[None]  # (n, d/2)
    c, s = np.cos(ang), np.sin(ang)
    x0, x1 = x[:, 0::2], x[:, 1::2]
    out = np.empty_like(x)
    out[:, 0::2] = x0 * c - x1 * s
    out[:, 1::2] = x0 * s + x1 * c
    return out
""",
        "setup": r"""_r = np.random.RandomState(19)
XR = _r.randn(4, 8)
QR, KR = _r.randn(1, 8), _r.randn(1, 8)
def _ref_rope(x, pos, base=10000.0):
    n, d = x.shape
    out = np.zeros_like(x)
    for t in range(n):
        for i in range(d // 2):
            a = pos[t] * base ** (-2.0 * i / d)
            R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            out[t, 2 * i:2 * i + 2] = R @ x[t, 2 * i:2 * i + 2]
    return out
""",
        "tests": [
            {"call": "rope(np.array([[1., 0.]]), np.array([1]))", "expect": "np.array([[np.cos(1), np.sin(1)]])"},
            {"call": "rope(np.array([[1., 2., 3., 4.]]), np.array([1]), base=100.0)",
             "expect": "np.array([[np.cos(1) - 2 * np.sin(1), np.sin(1) + 2 * np.cos(1), 3 * np.cos(.1) - 4 * np.sin(.1), 3 * np.sin(.1) + 4 * np.cos(.1)]])"},
            {"call": "rope(XR, np.zeros(4, dtype=int))", "expect": "XR", "hidden": True},
            {"call": "(rope(QR, np.array([5])) @ rope(KR, np.array([3])).T, rope(QR, np.array([12])) @ rope(KR, np.array([10])).T)",
             "check": "np.allclose(out[0], out[1]) and not np.allclose(out[0], QR @ KR.T)", "hidden": True},
            {"call": "np.linalg.norm(rope(XR, np.arange(4) * 7), axis=1)", "expect": "np.linalg.norm(XR, axis=1)", "hidden": True},
            {"call": "rope(XR, np.array([0, 1, 2, 100]))", "expect": "_ref_rope(XR, [0, 1, 2, 100])", "hidden": True},
        ],
        "answer": r"""Vectorize: `inv_freq = base ** (-arange(0, d, 2) / d)`, angles `pos[:, None] * inv_freq`, then rotate even/odd slices: $x'_{even} = x_e\cos - x_o\sin$, $x'_{odd} = x_e\sin + x_o\cos$. $O(nd)$.

**Why relative:** a rotation satisfies $R_m^\top R_n = R_{n-m}$, so $(R_m q)^\top(R_n k) = q^\top R_{n-m} k$, a function of content and offset only. In complex form each pair is $q_i e^{\mathrm{i} m\theta_i}$ and the logit is $\mathrm{Re}\sum_i q_i \bar k_i e^{\mathrm{i}(m-n)\theta_i}$.

**Pitfalls**
- Convention: GPT-NeoX / HF Llama use *half-split* pairs $(x_i, x_{i+d/2})$ via `rotate_half`; Meta's original Llama code and this problem use interleaved pairs. They are equivalent up to a fixed permutation of the Q/K projection columns, so mixing conventions with a checkpoint silently ruins the model.
- Apply to Q and K only, per head, after projection; never to V.
- Compute angles in fp32: in bf16, $m\theta_i$ for large $m$ loses precision.
- With a KV cache, keys are rotated once at their absolute position and cached rotated.""",
        "links": [{"label": "RoFormer (Su et al.)", "url": "https://arxiv.org/abs/2104.09864"}],
    },
    {
        "id": "tf-sinusoidal-pe",
        "type": "code",
        "track": "transformers",
        "concept": "Positional encoding",
        "title": "Sinusoidal positional encoding",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `sinusoidal_pe(n, d)` returning the `(n, d)` table from "Attention Is All You Need" (`d` even):

$$PE[p, 2i] = \sin\!\Big(\frac{p}{10000^{2i/d}}\Big),\qquad PE[p, 2i+1] = \cos\!\Big(\frac{p}{10000^{2i/d}}\Big)$$

for positions $p = 0..n-1$ and $i = 0..d/2-1$.

**Example**
```
sinusoidal_pe(1, 4)   -> [[0., 1., 0., 1.]]
sinusoidal_pe(3, 4)[2] -> [sin(2), cos(2), sin(0.02), cos(0.02)]
```""",
        "starter": "def sinusoidal_pe(n, d):\n    import numpy as np\n    pass\n",
        "solution": r"""def sinusoidal_pe(n, d):
    import numpy as np
    pos = np.arange(n)[:, None].astype(float)
    div = 10000.0 ** (np.arange(0, d, 2) / d)
    pe = np.zeros((n, d))
    pe[:, 0::2] = np.sin(pos / div)
    pe[:, 1::2] = np.cos(pos / div)
    return pe
""",
        "tests": [
            {"call": "sinusoidal_pe(1, 4)", "expect": "np.array([[0., 1., 0., 1.]])"},
            {"call": "sinusoidal_pe(3, 4)[2]", "expect": "np.array([np.sin(2.), np.cos(2.), np.sin(.02), np.cos(.02)])"},
            {"call": "sinusoidal_pe(50, 16)", "check": "out.shape == (50, 16) and np.abs(out).max() <= 1.0", "hidden": True},
            {"call": "(lambda P: (P[3] @ P[8], P[20] @ P[25]))(sinusoidal_pe(30, 32))", "check": "np.isclose(out[0], out[1])", "hidden": True},
            {"call": "sinusoidal_pe(4, 6)[3]",
             "expect": "np.array([np.sin(3.), np.cos(3.), np.sin(3 / 10000 ** (2 / 6)), np.cos(3 / 10000 ** (2 / 6)), np.sin(3 / 10000 ** (4 / 6)), np.cos(3 / 10000 ** (4 / 6))])",
             "hidden": True},
        ],
        "answer": r"""Broadcast positions `(n,1)` against the `(d/2,)` divisors and fill even/odd columns. $O(nd)$.

**Properties worth saying in an interview**
- Wavelengths form a geometric progression from $2\pi$ to $2\pi\cdot 10^4$: each pair is a clock at a different speed, like binary digits but continuous.
- $PE_{p+k}$ is a fixed rotation of $PE_p$ (per pair), so a linear map can express "offset by $k$", and $PE_p\cdot PE_q = \sum_i \cos((p-q)\omega_i)$ depends only on $p-q$ (the hidden test checks this).
- It is *added* to token embeddings, so after the Q/K projections the logit mixes content and position terms; relativity is only approximate. RoPE applies the same frequencies multiplicatively to Q and K, which makes the logit exactly relative.
- No parameters, defined for any length, but in practice extrapolates poorly beyond the trained length.""",
    },
    {
        "id": "tf-alibi-bias",
        "type": "code",
        "track": "transformers",
        "concept": "Positional encoding",
        "title": "ALiBi attention bias",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `alibi_bias(n_heads, n)` returning the causal ALiBi bias tensor of shape `(n_heads, n, n)` that is added to attention logits.

- Head slopes (heads indexed $h = 1..H$, $H$ a power of 2): $m_h = 2^{-8h/H}$. For 8 heads: $1/2, 1/4, \dots, 1/256$.
- `bias[h-1, i, j] = -m_h * (i - j)` for $j \le i$, and `-np.inf` for $j > i$ (causal).

**Example**
```
alibi_bias(2, 3)
-> [[[ 0.   , -inf  , -inf],      # slope 1/16
     [-1/16 ,  0.   , -inf],
     [-2/16 , -1/16 ,  0. ]],
    [[ 0.   , -inf  , -inf],      # slope 1/256
     [-1/256,  0.   , -inf],
     [-2/256, -1/256,  0. ]]]
```""",
        "starter": "def alibi_bias(n_heads, n):\n    import numpy as np\n    pass\n",
        "solution": r"""def alibi_bias(n_heads, n):
    import numpy as np
    slopes = 2.0 ** (-8.0 * np.arange(1, n_heads + 1) / n_heads)
    i = np.arange(n)[:, None]
    j = np.arange(n)[None, :]
    bias = -slopes[:, None, None] * (i - j).astype(float)[None]
    return np.where((j <= i)[None], bias, -np.inf)
""",
        "tests": [
            {"call": "alibi_bias(2, 3)",
             "expect": "np.array([[[0., -np.inf, -np.inf], [-1/16, 0., -np.inf], [-2/16, -1/16, 0.]], [[0., -np.inf, -np.inf], [-1/256, 0., -np.inf], [-2/256, -1/256, 0.]]])"},
            {"call": "alibi_bias(8, 2)[:, 1, 0]", "expect": "-(0.5 ** np.arange(1, 9))"},
            {"call": "alibi_bias(4, 5)",
             "check": "out.shape == (4, 5, 5) and np.all(np.isneginf(out[:, np.triu_indices(5, 1)[0], np.triu_indices(5, 1)[1]])) and np.all(out[:, np.arange(5), np.arange(5)] == 0)",
             "hidden": True},
            {"call": "alibi_bias(4, 4)[:, 3, 0]", "expect": "np.array([-3/4, -3/16, -3/64, -3/256])", "hidden": True},
        ],
        "answer": r"""Slopes `2 ** (-8 * arange(1, H+1) / H)`, distance matrix `i - j`, multiply, then put $-\infty$ above the diagonal. $O(Hn^2)$ to materialize; kernels compute it on the fly.

**What ALiBi does** (Press et al., "Train Short, Test Long"): no positional embeddings at all; each head penalizes logits linearly in distance, with geometrically spaced slopes so some heads are very local (slope 1/2) and some nearly global (1/256). Because the bias is defined for any distance, perplexity stays flat when evaluating on sequences longer than training.

**Caveat:** extrapolation of perplexity is not the same as using long context. The linear penalty acts like a soft sliding window, so far tokens are hard to retrieve; ALiBi models do poorly on long-range retrieval, which is one reason RoPE plus interpolation (PI/YaRN) won. For non-power-of-2 head counts the paper takes the slopes of the nearest power of 2 and interleaves extra ones.""",
        "links": [{"label": "ALiBi (Press et al.)", "url": "https://arxiv.org/abs/2108.12409"}],
    },
    # ------------------------------------------------------------------ Transformer block (code)
    {
        "id": "tf-preln-block",
        "type": "code",
        "track": "transformers",
        "concept": "Transformer block",
        "title": "Pre-LN GPT block forward",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Implement `block_forward(x, p, n_heads)`: one GPT-2-style **pre-LN** decoder block with causal multi-head attention.

Inputs: `x` `(n, d)`; `p` a dict of arrays:
`ln1_g, ln1_b, ln2_g, ln2_b` `(d,)`; `W_qkv` `(d, 3d)`, `b_qkv` `(3d,)`; `W_o` `(d, d)`, `b_o` `(d,)`; `W_1` `(d, f)`, `b_1` `(f,)`; `W_2` `(f, d)`, `b_2` `(d,)`.

```
LN(z; g, b)  = (z - mean) / sqrt(var + 1e-5) * g + b     # over the last axis, biased variance
a            = LN(x; ln1)
q, k, v      = split(a @ W_qkv + b_qkv, 3, axis=-1)        # each (n, d), in that order
head h       = columns h*dh:(h+1)*dh, dh = d // n_heads
attn_h       = softmax(q_h k_h^T / sqrt(dh) + causal mask) v_h
h1           = x + concat_h(attn_h) @ W_o + b_o
y            = h1 + gelu(LN(h1; ln2) @ W_1 + b_1) @ W_2 + b_2
gelu(z)      = 0.5 z (1 + tanh(sqrt(2/pi) (z + 0.044715 z^3)))
```
Return `y` `(n, d)`.

**Example**: if `W_o, b_o, W_2, b_2` are all zeros, `block_forward(x, p, h)` returns `x` exactly (both residual branches contribute nothing).""",
        "starter": "def block_forward(x, p, n_heads):\n    import numpy as np\n    pass\n",
        "solution": r"""def block_forward(x, p, n_heads):
    import numpy as np
    def ln(z, g, b, eps=1e-5):
        mu = z.mean(axis=-1, keepdims=True)
        var = z.var(axis=-1, keepdims=True)
        return (z - mu) / np.sqrt(var + eps) * g + b
    def gelu(z):
        return 0.5 * z * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (z + 0.044715 * z ** 3)))
    n, d = x.shape
    dh = d // n_heads
    a = ln(x, p["ln1_g"], p["ln1_b"])
    q, k, v = np.split(a @ p["W_qkv"] + p["b_qkv"], 3, axis=-1)
    q, k, v = (t.reshape(n, n_heads, dh).transpose(1, 0, 2) for t in (q, k, v))
    s = q @ k.transpose(0, 2, 1) / np.sqrt(dh)
    s = np.where(np.tril(np.ones((n, n), dtype=bool)), s, -np.inf)
    s = s - s.max(axis=-1, keepdims=True)
    w = np.exp(s)
    w = w / w.sum(axis=-1, keepdims=True)
    att = (w @ v).transpose(1, 0, 2).reshape(n, d)
    h1 = x + att @ p["W_o"] + p["b_o"]
    u = ln(h1, p["ln2_g"], p["ln2_b"])
    return h1 + gelu(u @ p["W_1"] + p["b_1"]) @ p["W_2"] + p["b_2"]
""",
        "setup": r"""def _block_params(d, f, seed):
    r = np.random.RandomState(seed)
    return {"ln1_g": 1 + 0.1 * r.randn(d), "ln1_b": 0.1 * r.randn(d),
            "W_qkv": r.randn(d, 3 * d) / np.sqrt(d), "b_qkv": 0.1 * r.randn(3 * d),
            "W_o": r.randn(d, d) / np.sqrt(d), "b_o": 0.1 * r.randn(d),
            "ln2_g": 1 + 0.1 * r.randn(d), "ln2_b": 0.1 * r.randn(d),
            "W_1": r.randn(d, f) / np.sqrt(d), "b_1": 0.1 * r.randn(f),
            "W_2": r.randn(f, d) / np.sqrt(f), "b_2": 0.1 * r.randn(d)}
def _zero_proj(p):
    q = dict(p)
    for k in ("W_o", "b_o", "W_2", "b_2"):
        q[k] = np.zeros_like(p[k])
    return q
def _ref_block(x, p, h):
    def ln(z, g, b):
        out = np.empty_like(z)
        for t in range(z.shape[0]):
            mu = z[t].mean()
            var = ((z[t] - mu) ** 2).mean()
            out[t] = (z[t] - mu) / np.sqrt(var + 1e-5) * g + b
        return out
    def gelu(z):
        return 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z ** 3)))
    n, d = x.shape
    dh = d // h
    a = ln(x, p["ln1_g"], p["ln1_b"])
    qkv = a @ p["W_qkv"] + p["b_qkv"]
    q, k, v = qkv[:, :d], qkv[:, d:2 * d], qkv[:, 2 * d:]
    heads = []
    for i in range(h):
        c = slice(i * dh, (i + 1) * dh)
        o = np.zeros((n, dh))
        for t in range(n):
            s = np.array([q[t, c] @ k[u, c] for u in range(t + 1)]) / np.sqrt(dh)
            w = np.exp(s - s.max())
            w = w / w.sum()
            o[t] = w @ v[:t + 1, c]
        heads.append(o)
    hr = x + np.concatenate(heads, axis=1) @ p["W_o"] + p["b_o"]
    u = ln(hr, p["ln2_g"], p["ln2_b"])
    return hr + gelu(u @ p["W_1"] + p["b_1"]) @ p["W_2"] + p["b_2"]
_r = np.random.RandomState(5)
XB = _r.randn(5, 8)
PB = _block_params(8, 32, 1)
XB2 = _r.randn(6, 16)
PB2 = _block_params(16, 64, 2)
""",
        "tests": [
            {"call": "block_forward(XB, _zero_proj(PB), 2)", "expect": "XB"},
            {"call": "block_forward(XB, PB, 2)", "expect": "_ref_block(XB, PB, 2)"},
            {"call": "block_forward(XB2, PB2, 4)", "expect": "_ref_block(XB2, PB2, 4)", "hidden": True},
            {"call": "block_forward(XB2[:1], PB2, 4)", "expect": "_ref_block(XB2[:1], PB2, 4)", "hidden": True},
            {"call": "(block_forward(XB2, PB2, 4), block_forward(np.vstack([XB2[:-1], XB2[-1:] * 3 + 1]), PB2, 4))",
             "check": "np.allclose(out[0][:-1], out[1][:-1]) and not np.allclose(out[0][-1], out[1][-1])", "hidden": True},
        ],
        "answer": r"""Straight translation of the spec: LN, fused QKV matmul, `np.split` into q/k/v, reshape to heads, causal softmax, merge heads, output projection, residual; then LN, MLP with tanh-GELU, residual.

**Pitfalls**
- LayerNorm uses the *biased* variance (`np.var` default, `ddof=0`) and eps inside the sqrt.
- Pre-LN normalizes the *input* of each branch; the residual stream itself is never normalized inside the block. A GPT also needs a final LN before the LM head (`ln_f`), otherwise the un-normalized stream (whose norm grows with depth) feeds the logits.
- Split order of the fused QKV matters for loading checkpoints (GPT-2's `c_attn` is q, k, v).
- Causality: position $t$'s output must not depend on $x_{t+1:}$; the last test perturbs only the last token.

**Cost per block** $\approx 24nd^2 + 4n^2d$ forward FLOPs for $f = 4d$ (projections $8nd^2$, MLP $16nd^2$, attention $4n^2d$).""",
    },
    {
        "id": "tf-swiglu-ffn",
        "type": "code",
        "track": "transformers",
        "concept": "Transformer block",
        "title": "SwiGLU feed-forward layer",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `swiglu_ffn(x, W_gate, W_up, W_down)` (no biases):

$$\mathrm{FFN}(x) = \big(\mathrm{SiLU}(xW_{gate}) \odot xW_{up}\big)\,W_{down},\qquad \mathrm{SiLU}(z) = z\,\sigma(z)$$

- `x`: `(n, d)`; `W_gate`, `W_up`: `(d, f)`; `W_down`: `(f, d)`. Return `(n, d)`.
- Must be numerically stable: pre-activations of $\pm 1000$ must not produce NaN or inf.

**Example**
```
swiglu_ffn(np.array([[2.]]), np.array([[1.]]), np.array([[3.]]), np.array([[0.5]]))
-> [[silu(2) * (2*3) * 0.5]] = [[2*sigmoid(2) * 6 * 0.5]] = [[5.2848]]
```""",
        "starter": "def swiglu_ffn(x, W_gate, W_up, W_down):\n    import numpy as np\n    pass\n",
        "solution": r"""def swiglu_ffn(x, W_gate, W_up, W_down):
    import numpy as np
    g = x @ W_gate
    silu = g * 0.5 * (1.0 + np.tanh(0.5 * g))      # sigmoid(g) = (1 + tanh(g/2)) / 2, never overflows
    return (silu * (x @ W_up)) @ W_down
""",
        "setup": r"""_r = np.random.RandomState(29)
XS = _r.randn(7, 4)
WG, WU, WD = _r.randn(4, 6), _r.randn(4, 6), _r.randn(6, 4)
""",
        "tests": [
            {"call": "swiglu_ffn(np.array([[2.]]), np.array([[1.]]), np.array([[3.]]), np.array([[0.5]]))",
             "expect": "np.array([[2 / (1 + np.exp(-2)) * 6 * 0.5]])"},
            {"call": "swiglu_ffn(XS, WG, WU, WD)", "expect": "((XS @ WG) / (1 + np.exp(-(XS @ WG))) * (XS @ WU)) @ WD"},
            {"call": "swiglu_ffn(np.zeros((3, 4)), WG, WU, WD)", "expect": "np.zeros((3, 4))", "hidden": True},
            {"call": "swiglu_ffn(np.array([[1000.], [-1000.]]), np.array([[1.]]), np.array([[1.]]), np.array([[1.]]))",
             "expect": "np.array([[1e6], [0.]])", "hidden": True},
            {"call": "swiglu_ffn(XS, WG, WU, WD).shape", "expect": "(7, 4)", "hidden": True},
        ],
        "answer": r"""Two input projections, SiLU on the gate branch, elementwise product, down projection. $O(ndf)$, three matmuls.

**Stability:** `g * exp(g) / (1 + exp(g))` gives inf/inf = NaN for large $g$. Use $\sigma(g) = \tfrac12(1+\tanh(g/2))$ or `1/(1+exp(-g))` (which only underflows harmlessly to 0).

**Sizing:** with three matrices, the hidden width is set to $f \approx \tfrac{8}{3}d$ so parameters ($3df$) match a $4d$ GELU MLP ($2\cdot 4d^2$). Llama-7B: $d=4096$, $\tfrac83 d \approx 10923$, rounded up to a multiple of 256: $f = 11008$.

Implementations fuse `W_gate` and `W_up` into one `(d, 2f)` matmul; under tensor parallelism both are column-sharded and `W_down` row-sharded so one all-reduce suffices.""",
        "links": [{"label": "GLU Variants Improve Transformer", "url": "https://arxiv.org/abs/2002.05202"}],
    },
    {
        "id": "tf-gpt-param-count",
        "type": "code",
        "track": "transformers",
        "concept": "Transformer block",
        "title": "GPT-2 parameter count from config",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `gpt_params(vocab, n_ctx, d_model, n_layer, mlp_ratio=4, tied=True)` returning the exact parameter count (int) of a GPT-2-style model:

- token embedding `vocab x d`, learned position embedding `n_ctx x d`;
- per layer: LayerNorm (gain + bias) before attention, fused QKV linear `d -> 3d` **with** bias, attention output linear `d -> d` with bias, LayerNorm before the MLP, MLP `d -> f` and `f -> d` with biases, where `f = mlp_ratio * d`;
- a final LayerNorm;
- LM head `d -> vocab` without bias; if `tied=True` it shares the token-embedding matrix (adds 0 params).

**Example**
```
gpt_params(50257, 1024, 768, 12)  -> 124439808     # GPT-2 small
gpt_params(10, 4, 2, 1)           -> 106
```""",
        "starter": "def gpt_params(vocab, n_ctx, d_model, n_layer, mlp_ratio=4, tied=True):\n    pass\n",
        "solution": r"""def gpt_params(vocab, n_ctx, d_model, n_layer, mlp_ratio=4, tied=True):
    d = d_model
    f = mlp_ratio * d
    per_layer = (2 * d                     # ln_1
                 + 3 * d * d + 3 * d       # c_attn (qkv)
                 + d * d + d               # attn c_proj
                 + 2 * d                   # ln_2
                 + d * f + f               # mlp c_fc
                 + f * d + d)              # mlp c_proj
    total = vocab * d + n_ctx * d + n_layer * per_layer + 2 * d
    if not tied:
        total += vocab * d
    return int(total)
""",
        "tests": [
            {"call": "gpt_params(50257, 1024, 768, 12)", "expect": "124439808"},
            {"call": "gpt_params(10, 4, 2, 1)", "expect": "106"},
            {"call": "gpt_params(50257, 1024, 1024, 24)", "expect": "354823168", "hidden": True},
            {"call": "gpt_params(50257, 1024, 768, 12, tied=False)", "expect": "124439808 + 50257 * 768", "hidden": True},
            {"call": "gpt_params(100, 8, 4, 2, mlp_ratio=2)", "expect": "784", "hidden": True},
        ],
        "answer": r"""Per layer with $f = 4d$: attention $4d^2 + 4d$, MLP $8d^2 + 5d$, two LayerNorms $4d$, total $12d^2 + 13d$. Whole model: $Vd + n_{ctx}d + L(12d^2+13d) + 2d$ (+ $Vd$ if untied).

GPT-2 small: embeddings $38{,}597{,}376 + 786{,}432$, layers $12 \times 7{,}087{,}872 = 85{,}054{,}464$, final LN $1536$: $124{,}439{,}808$. Note that 31% of GPT-2 small is the token embedding; for large models the $12Ld^2$ term dominates, which is why "non-embedding parameters" $\approx 12Ld^2$ is the usual scaling-law $N$.

**Mental-math check at GPT-3 scale** ($L = 96$, $d = 12288$): $12\cdot 96\cdot 12288^2 \approx 173.9$B non-embedding, plus $\approx 0.62$B token and 25M position embeddings, giving $\approx 174.6$B, the "175B".

**Variants to adjust for:** SwiGLU MLP has $3df$ with $f\approx\frac83 d$ (same $8d^2$); GQA shrinks K/V to $2d\cdot h_{kv}d_{head}$; RMSNorm has no bias ($d$ per norm); Llama has no linear biases and unties the head.""",
    },
    # ------------------------------------------------------------------ MoE (code)
    {
        "id": "tf-moe-topk-router",
        "type": "code",
        "track": "transformers",
        "concept": "Mixture of Experts",
        "title": "Top-k MoE router with renormalized gates",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `topk_route(x, W_g, k)` for a token-choice MoE router.

- `x`: `(T, d)` tokens; `W_g`: `(d, E)` router weights; logits $= xW_g$ of shape `(T, E)`.
- For each token pick the `k` experts with the largest logits, ordered by **descending** logit; break ties toward the **lower** expert index.
- Gates: softmax over the `k` selected logits only (equivalently, the full softmax restricted to the top-k and renormalized to sum to 1).
- Return `(idx, gates)`: `idx` int array `(T, k)`, `gates` float array `(T, k)`.
- Must be stable for very large logits.

**Example**
```
topk_route(np.array([[1., 0.]]), np.array([[1., 2., 3.], [0., 0., 0.]]), 2)
-> (array([[2, 1]]), array([[0.7311, 0.2689]]))     # softmax([3, 2])
```""",
        "starter": "def topk_route(x, W_g, k):\n    import numpy as np\n    pass\n",
        "solution": r"""def topk_route(x, W_g, k):
    import numpy as np
    logits = x @ W_g
    idx = np.argsort(-logits, axis=-1, kind="stable")[:, :k]   # stable: ties -> lower index
    top = np.take_along_axis(logits, idx, axis=-1)
    top = top - top.max(axis=-1, keepdims=True)
    g = np.exp(top)
    return idx, g / g.sum(axis=-1, keepdims=True)
""",
        "setup": r"""def _sm(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
_r = np.random.RandomState(31)
XM = _r.randn(6, 4)
WM = _r.randn(4, 8)
""",
        "tests": [
            {"call": "topk_route(np.array([[1., 0.]]), np.array([[1., 2., 3.], [0., 0., 0.]]), 2)",
             "expect": "(np.array([[2, 1]]), np.array([[1 / (1 + np.exp(-1)), 1 / (1 + np.exp(1))]]))"},
            {"call": "topk_route(np.ones((1, 2)), np.zeros((2, 4)), 2)", "expect": "(np.array([[0, 1]]), np.array([[0.5, 0.5]]))"},
            {"call": "topk_route(XM, WM, 1)[1]", "expect": "np.ones((6, 1))", "hidden": True},
            {"call": "topk_route(XM, WM, 2)",
             "check": "np.array_equal(out[0], np.argsort(-(XM @ WM), axis=1)[:, :2]) and np.allclose(out[1], np.take_along_axis(_sm(XM @ WM), out[0], 1) / np.take_along_axis(_sm(XM @ WM), out[0], 1).sum(1, keepdims=True))",
             "hidden": True},
            {"call": "topk_route(XM * 1000, WM, 3)", "check": "np.all(np.isfinite(out[1])) and np.allclose(out[1].sum(axis=1), 1)", "hidden": True},
        ],
        "answer": r"""`argsort(-logits, kind="stable")[:, :k]` gives descending order with ties to the lower index; `take_along_axis` gathers the selected logits; stable softmax over those $k$ values. $O(TE\log E)$ (or $O(TE)$ with `argpartition` plus a sort of $k$ items).

**Design notes**
- Softmax-then-top-k-then-renormalize equals top-k-then-softmax (Mixtral style). Switch (k=1) instead multiplies the expert output by the *un*-renormalized top-1 probability, otherwise the gate is identically 1 and the router gets no gradient from the task loss.
- The layer output is $y = \sum_{j} g_j\, E_{idx_j}(x)$; gradient to the router flows only through the gate values of selected experts, which is why an auxiliary load-balancing loss is needed.
- In bf16, ties and near-ties are common and routing can flip between steps; routers are usually computed in fp32 (and ST-MoE adds a router z-loss).
- DeepSeek-V3 uses sigmoid affinities with a per-expert bias used only for selection (aux-loss-free balancing).""",
    },
    {
        "id": "tf-switch-aux-loss",
        "type": "code",
        "track": "transformers",
        "concept": "Mixture of Experts",
        "title": "Switch Transformer load-balancing loss",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `switch_aux_loss(router_probs, expert_index, alpha=0.01)`.

- `router_probs`: `(T, E)`, each row the full softmax over experts for one token.
- `expert_index`: int array `(T,)`, the expert each token was dispatched to (top-1).
- $f_i = \frac{1}{T}\sum_t \mathbb{1}[\text{expert\_index}_t = i]$ (fraction of tokens dispatched to $i$), $P_i = \frac{1}{T}\sum_t \text{router\_probs}_{t,i}$ (mean router probability).

$$\mathcal{L}_{aux} = \alpha \cdot E \cdot \sum_{i=1}^{E} f_i P_i$$

Return a Python float.

**Example**
```
probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3]]); idx = np.array([0, 1])
switch_aux_loss(probs, idx, alpha=1.0)  -> 3 * (0.5*0.4 + 0.5*0.4 + 0*0.2) = 1.2
```""",
        "starter": "def switch_aux_loss(router_probs, expert_index, alpha=0.01):\n    import numpy as np\n    pass\n",
        "solution": r"""def switch_aux_loss(router_probs, expert_index, alpha=0.01):
    import numpy as np
    P = np.asarray(router_probs, dtype=float)
    T, E = P.shape
    f = np.bincount(np.asarray(expert_index), minlength=E) / T
    return float(alpha * E * np.sum(f * P.mean(axis=0)))
""",
        "setup": r"""_r = np.random.RandomState(37)
_z = _r.randn(10, 4) * 2
PR = np.exp(_z) / np.exp(_z).sum(axis=1, keepdims=True)
""",
        "tests": [
            {"call": "switch_aux_loss(np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3]]), np.array([0, 1]), alpha=1.0)", "expect": "1.2"},
            {"call": "switch_aux_loss(np.full((4, 2), 0.5), np.array([0, 1, 0, 1]))", "expect": "0.01"},
            {"call": "switch_aux_loss(np.tile([1., 0.], (4, 1)), np.zeros(4, dtype=int))", "expect": "0.02", "hidden": True},
            {"call": "switch_aux_loss(PR, np.argmax(PR, axis=1))",
             "expect": "0.01 * 4 * sum((np.argmax(PR, axis=1) == i).mean() * PR[:, i].mean() for i in range(4))", "hidden": True},
            {"call": "switch_aux_loss(np.array([[0.6, 0.3, 0.1], [0.6, 0.3, 0.1]]), np.array([0, 0]), alpha=1.0)", "expect": "1.8", "hidden": True},
        ],
        "answer": r"""`np.bincount(expert_index, minlength=E) / T` for $f$ (the `minlength` matters when an expert receives no tokens), column mean of the probabilities for $P$. $O(TE)$.

**Why this form:** $f$ is a hard count (no gradient); $P$ is differentiable, so the gradient pushes down the router probability of experts that are over-loaded, in proportion to how over-loaded they are. Under perfectly uniform routing $f_i = P_i = 1/E$ and the loss equals $\alpha$ regardless of $E$ (the factor $E$ makes it scale-free). Full collapse onto one expert gives $\alpha E$. Switch used $\alpha = 10^{-2}$.

Applied per MoE layer and summed; with top-k routing $f_i$ counts all $k$ assignments (normalized appropriately). Too large an $\alpha$ fights the task loss and hurts quality, which motivated aux-loss-free schemes (DeepSeek-V3's bias adjustment).""",
        "links": [{"label": "Switch Transformers", "url": "https://arxiv.org/abs/2101.03961"}],
    },
    {
        "id": "tf-moe-aux-free-bias",
        "type": "code",
        "track": "transformers",
        "concept": "Mixture of Experts",
        "title": "Auxiliary-loss-free load balancing (DeepSeek-V3 bias routing)",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://huggingface.co/blog/NormalUhr/moe-balance",
        "prompt": r"""Implement one routing step with DeepSeek-V3-style auxiliary-loss-free balancing:

`aux_free_route(scores, bias, k, gamma) -> (idx, gates, new_bias)`

- `scores`: `(T, E)` token-to-expert affinities $s_{t,i}\in(0,1)$ (sigmoid of router logits); `bias`: `(E,)` per-expert bias $b_i$.
- **Selection:** for each token, the `k` experts with the largest $s_{t,i} + b_i$, in descending order of $s + b$; ties go to the lower expert index.
- **Gates:** the selected *unbiased* affinities $s_{t,i}$, normalized to sum to 1 over the token's `k` experts.
- **Bias update:** $\text{load}_i$ = number of (token, slot) assignments to expert $i$ in this batch, $\bar\ell = Tk/E$. New $b_i = b_i + \gamma$ if $\text{load}_i < \bar\ell$, $b_i - \gamma$ if $\text{load}_i > \bar\ell$, unchanged if equal.
- Return `idx` int `(T, k)`, `gates` float `(T, k)`, `new_bias` float `(E,)`.

**Example**
```
scores = [[0.75, 0.5, 0.125], [0.5, 0.25, 0.25]], bias = [0, 0, 0.5], k = 1, gamma = 0.125
s + b  = [[0.75, 0.5, 0.625], [0.5, 0.25, 0.75]]  -> idx = [[0], [2]], gates = [[1.], [1.]]
load = [1, 0, 1], mean 2/3                          -> new_bias = [-0.125, 0.125, 0.375]
```""",
        "starter": "def aux_free_route(scores, bias, k, gamma):\n    import numpy as np\n    pass\n",
        "solution": r"""def aux_free_route(scores, bias, k, gamma):
    import numpy as np
    s = np.asarray(scores, dtype=float)
    b = np.asarray(bias, dtype=float)
    T, E = s.shape
    idx = np.argsort(-(s + b), axis=1, kind="stable")[:, :k]     # select with the bias
    g = np.take_along_axis(s, idx, axis=1)                        # gate with the raw affinity
    g = g / g.sum(axis=1, keepdims=True)
    load = np.bincount(idx.ravel(), minlength=E)
    new_bias = b + gamma * np.sign(T * k / E - load)              # under-loaded up, over-loaded down
    return idx, g, new_bias
""",
        "setup": r"""def _ref_route(S, b, k, gamma):
    T, E = S.shape
    idx, gates, load = [], [], [0] * E
    for t in range(T):
        order = sorted(range(E), key=lambda i: (-(S[t, i] + b[i]), i))[:k]
        tot = sum(S[t, i] for i in order)
        idx.append(order)
        gates.append([S[t, i] / tot for i in order])
        for i in order:
            load[i] += 1
    mean = T * k / E
    nb = [b[i] + (gamma if load[i] < mean else -gamma if load[i] > mean else 0.0) for i in range(E)]
    return np.array(idx), np.array(gates), np.array(nb)
_r = np.random.RandomState(53)
SR = 1 / (1 + np.exp(-_r.randn(16, 8)))
BR = _r.randn(8) * 0.1
""",
        "tests": [
            {"call": "aux_free_route(np.array([[0.75, 0.5, 0.125], [0.5, 0.25, 0.25]]), np.array([0., 0., 0.5]), 1, 0.125)",
             "expect": "(np.array([[0], [2]]), np.array([[1.], [1.]]), np.array([-0.125, 0.125, 0.375]))"},
            {"call": "aux_free_route(np.array([[0.75, 0.5, 0.25]]), np.array([0., 0., 0.375]), 2, 0.01)",
             "expect": "(np.array([[0, 2]]), np.array([[0.75, 0.25]]), np.array([-0.01, 0.01, 0.365]))"},
            {"call": "aux_free_route(np.eye(4) * 0.5 + 0.25, np.zeros(4), 1, 0.1)",
             "expect": "(np.arange(4)[:, None], np.ones((4, 1)), np.zeros(4))", "hidden": True},
            {"call": "aux_free_route(np.full((1, 4), 0.5), np.zeros(4), 2, 0.5)",
             "expect": "(np.array([[0, 1]]), np.array([[0.5, 0.5]]), np.array([-0.5, -0.5, 0.5, 0.5]))", "hidden": True},
            {"call": "aux_free_route(SR, BR, 3, 0.001)", "expect": "_ref_route(SR, BR, 3, 0.001)", "hidden": True},
            {"call": "aux_free_route(SR, np.where(np.arange(8) == 7, 10.0, 0.0), 2, 0.1)",
             "check": "np.all(out[0][:, 0] == 7) and np.allclose(out[1], np.take_along_axis(SR, out[0], 1) / np.take_along_axis(SR, out[0], 1).sum(1, keepdims=True)) and np.isclose(out[2][7], 9.9)",
             "hidden": True},
        ],
        "answer": r"""`argsort(-(s + b), kind="stable")[:, :k]` selects. The gates come from the **raw** affinities with `take_along_axis`, renormalized. `bincount(..., minlength=E)` gives the load, and `sign(mean - load)` gives the $\pm\gamma$ update. $O(TE\log E)$.

**Why it works:** the bias acts only on the discrete top-$k$ choice, so it steers tokens away from overloaded experts without adding a gradient term that competes with the LM loss, which is the main drawback of the Switch/GShard auxiliary loss. Gating with the unbiased $s$ keeps the output mixture $\sum_i g_i E_i(x)$ a function of the true affinities. The update is a sign-based controller, a few lines of integral control on the load.

**DeepSeek-V3 details:** sigmoid affinities rather than softmax, top-8 of 256 routed experts plus 1 shared expert, a small $\gamma$ (0.001) updated after each step, and a tiny *sequence-wise* auxiliary loss to stop extreme imbalance inside a single sequence. Tokens are never dropped.

**Pitfalls**
- Gating with $s + b$, which leaks the balancing state into the model output.
- Flipping the sign: an overloaded expert must get a *lower* bias.
- Counting each token once instead of once per selected slot.
- $\gamma$ too large makes routing oscillate between steps; too small adapts slowly to shifts in the data mix.""",
        "links": [{"label": "DeepSeek-V3 Technical Report", "url": "https://arxiv.org/abs/2412.19437"},
                  {"label": "MoE load-balancing review (HF blog)", "url": "https://huggingface.co/blog/NormalUhr/moe-balance"}],
    },
    # ------------------------------------------------------------------ Efficient attention (code)
    {
        "id": "tf-kv-cache-step",
        "type": "code",
        "track": "transformers",
        "concept": "Efficient attention",
        "title": "KV-cache decoding step equals full causal attention",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement one decoding step of single-head causal self-attention with a KV cache:

`attend_step(x_t, K_cache, V_cache, Wq, Wk, Wv) -> (o_t, K_new, V_new)`

- `x_t`: `(d_model,)` the new token's hidden state; `Wq, Wk`: `(d_model, d_k)`; `Wv`: `(d_model, d_v)`.
- `K_cache`: `(t, d_k)`, `V_cache`: `(t, d_v)` for the $t$ previous tokens ($t$ may be 0: arrays of shape `(0, d_k)`).
- Compute $q = x_tW_q$, $k = x_tW_k$, $v = x_tW_v$; append $k, v$ to the caches; return the attention output of $q$ over all $t+1$ cached keys (scale $1/\sqrt{d_k}$) and the new caches `(t+1, d_k)`, `(t+1, d_v)`.

The test harness feeds a sequence token by token starting from empty caches and checks that the stacked outputs equal full causal attention over the whole sequence computed at once.

**Example**: on the first step (empty cache) the output is exactly $v = x_0 W_v$.""",
        "starter": "def attend_step(x_t, K_cache, V_cache, Wq, Wk, Wv):\n    import numpy as np\n    pass\n",
        "solution": r"""def attend_step(x_t, K_cache, V_cache, Wq, Wk, Wv):
    import numpy as np
    q = x_t @ Wq
    K = np.vstack([K_cache, (x_t @ Wk)[None, :]])
    V = np.vstack([V_cache, (x_t @ Wv)[None, :]])
    s = K @ q / np.sqrt(q.shape[0])
    s = s - s.max()
    w = np.exp(s)
    w = w / w.sum()
    return w @ V, K, V
""",
        "setup": r"""def _decode_all(X, Wq, Wk, Wv):
    K = np.zeros((0, Wk.shape[1]))
    V = np.zeros((0, Wv.shape[1]))
    outs = []
    for x in X:
        o, K, V = attend_step(x, K, V, Wq, Wk, Wv)
        outs.append(o)
    return np.stack(outs), K, V
def _full_causal(X, Wq, Wk, Wv):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    n = len(X)
    s = Q @ K.T / np.sqrt(K.shape[1])
    s = np.where(np.tril(np.ones((n, n), dtype=bool)), s, -np.inf)
    s = s - s.max(axis=1, keepdims=True)
    p = np.exp(s)
    p = p / p.sum(axis=1, keepdims=True)
    return p @ V
_r = np.random.RandomState(41)
XD = _r.randn(6, 5)
WQ, WK, WV = _r.randn(5, 4), _r.randn(5, 4), _r.randn(5, 3)
XE = _r.randn(20, 8) * 3
WQE, WKE, WVE = _r.randn(8, 8), _r.randn(8, 8), _r.randn(8, 8)
""",
        "tests": [
            {"call": "attend_step(XD[0], np.zeros((0, 4)), np.zeros((0, 3)), WQ, WK, WV)[0]", "expect": "XD[0] @ WV"},
            {"call": "_decode_all(XD, WQ, WK, WV)[0]", "expect": "_full_causal(XD, WQ, WK, WV)"},
            {"call": "_decode_all(XD, WQ, WK, WV)",
             "check": "out[1].shape == (6, 4) and out[2].shape == (6, 3) and np.allclose(out[1], XD @ WK) and np.allclose(out[2], XD @ WV)",
             "hidden": True},
            {"call": "_decode_all(XE, WQE, WKE, WVE)[0]", "expect": "_full_causal(XE, WQE, WKE, WVE)", "hidden": True},
        ],
        "answer": r"""Project only the new token, append its key/value, attend the single query over the cache. No mask is needed: the cache contains exactly the past and present, which is what the causal mask enforces in the full computation.

**Cost per step** $O(t\,d)$ attention + $O(d^2)$ projections, versus $O(t\,d^2 + t^2 d)$ to recompute the prefix. Total decode is $O(n^2 d)$ instead of $O(n^3 d)$.

**Real-system notes**
- `vstack` reallocates every step ($O(t)$ copy); real caches are preallocated buffers (or paged blocks, vLLM) written in place.
- Memory per token: $2 \cdot L \cdot h_{kv} \cdot d_{head}\cdot$bytes. Llama-2-7B (32 layers, 32 KV heads, 128 dims, fp16): 0.5 MB/token, so 4k context = 2 GB per sequence. That is why decode is memory-bandwidth bound and why GQA/MQA/MLA and KV quantization exist.
- With RoPE, cached keys are stored already rotated at their absolute positions.""",
    },
    {
        "id": "tf-flash-online-softmax",
        "type": "code",
        "track": "transformers",
        "concept": "Efficient attention",
        "title": "FlashAttention-style tiled forward with online softmax",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Implement `flash_forward(Q, kv_blocks)` computing exact (non-causal) attention $\mathrm{softmax}(QK^\top/\sqrt{d})V$ while streaming over key/value blocks **once**.

- `Q`: `(n, d)`.
- `kv_blocks`: an iterable (a generator: you can only iterate it once) yielding `(K_j, V_j)` with shapes `(b_j, d)` and `(b_j, d_v)`; block sizes may differ.
- Keep per-query running statistics (max $m$, normalizer $\ell$, unnormalized output accumulator) and rescale them when the running max changes. Never hold the full `n x N` score matrix.
- Return `(O, lse)`: `O` is `(n, d_v)`; `lse` is `(n,)` with $\mathrm{lse}_i = \log\sum_j \exp(q_i\cdot k_j/\sqrt{d})$ (FlashAttention saves this for the backward pass).
- Must be stable for very large logits.

**Example**: with a single block containing all keys, the result equals ordinary softmax attention.""",
        "starter": "def flash_forward(Q, kv_blocks):\n    import numpy as np\n    pass\n",
        "solution": r"""def flash_forward(Q, kv_blocks):
    import numpy as np
    Q = np.asarray(Q, dtype=float)
    n, d = Q.shape
    scale = 1.0 / np.sqrt(d)
    m = np.full(n, -np.inf)      # running max
    l = np.zeros(n)              # running sum of exp(s - m)
    acc = None                   # running sum of exp(s - m) v
    for K, V in kv_blocks:
        S = (Q @ K.T) * scale
        m_new = np.maximum(m, S.max(axis=1))
        alpha = np.exp(m - m_new)              # rescale old stats (0 on the first block)
        P = np.exp(S - m_new[:, None])
        l = alpha * l + P.sum(axis=1)
        pv = P @ V
        acc = pv if acc is None else alpha[:, None] * acc + pv
        m = m_new
    return acc / l[:, None], m + np.log(l)
""",
        "setup": r"""def _blocks(K, V, sizes):
    start = 0
    for s in sizes:
        yield K[start:start + s], V[start:start + s]
        start += s
def _naive(Q, K, V):
    S = Q @ K.T / np.sqrt(Q.shape[1])
    m = S.max(axis=1, keepdims=True)
    P = np.exp(S - m)
    return P @ V / P.sum(axis=1, keepdims=True), m[:, 0] + np.log(P.sum(axis=1))
_r = np.random.RandomState(13)
QF, KF, VF = _r.randn(4, 8), _r.randn(7, 8), _r.randn(7, 5)
QG, KG, VG = _r.randn(16, 16), _r.randn(40, 16), _r.randn(40, 16)
""",
        "tests": [
            {"call": "flash_forward(QF, _blocks(KF, VF, [7]))", "expect": "_naive(QF, KF, VF)"},
            {"call": "flash_forward(QF, _blocks(KF, VF, [2, 2, 2, 1]))", "expect": "_naive(QF, KF, VF)"},
            {"call": "flash_forward(QG, _blocks(KG, VG, [1, 3, 5, 31]))", "expect": "_naive(QG, KG, VG)", "hidden": True},
            {"call": "flash_forward(QG * 500, _blocks(KG, VG, [8] * 5))", "expect": "_naive(QG * 500, KG, VG)", "hidden": True},
            {"call": "flash_forward(QG, _blocks(KG, VG, [40]))[1]", "expect": "_naive(QG, KG, VG)[1]", "hidden": True},
        ],
        "answer": r"""Online softmax: for each block compute $S_j$, new max $m' = \max(m, \text{rowmax}(S_j))$, rescale old statistics by $\alpha = e^{m - m'}$:

$$\ell \leftarrow \alpha\ell + \textstyle\sum e^{S_j - m'},\qquad A \leftarrow \alpha A + e^{S_j - m'}V_j$$

and finish with $O = A/\ell$, $\mathrm{lse} = m + \log\ell$. On the first block $m = -\infty$ so $\alpha = 0$. Exact, not an approximation, because $\sum_j e^{s_j - m}$ only needs a common reference $m$.

**Why it matters:** the $n \times N$ matrix never leaves on-chip SRAM, so HBM traffic drops from $\Theta(Nd + N^2)$ to $\Theta(N^2d^2/M)$ ($M$ = SRAM size). FLOPs are unchanged; speed comes from IO. FlashAttention-2 delays the division by $\ell$ to the end (as here) to cut non-matmul FLOPs, and puts the Q-block loop outermost so each thread block owns its output rows.

**Backward:** store only $O$ and `lse`; recompute $P = \exp(S - \mathrm{lse})$ blockwise from Q and K instead of storing $P$.

Cost $O(nNd)$ time, $O(n d_v)$ extra memory.""",
        "links": [{"label": "FlashAttention", "url": "https://arxiv.org/abs/2205.14135"},
                  {"label": "FlashAttention-2", "url": "https://arxiv.org/abs/2307.08691"}],
    },
    # ------------------------------------------------------------------ Linear attention & SSMs (code)
    {
        "id": "tf-causal-linear-attention",
        "type": "code",
        "track": "transformers",
        "concept": "Linear attention",
        "title": "Causal linear attention as an RNN",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `causal_linear_attention(Q, K, V)` in **recurrent / cumulative** form, $O(n\,d_k d_v)$ time, without forming the $n\times n$ matrix.

Feature map $\phi(x) = \mathrm{elu}(x) + 1$ elementwise (i.e. $x + 1$ for $x > 0$, $e^{x}$ otherwise). With row vectors $q_t, k_t \in \mathbb{R}^{1\times d_k}$, $v_t \in \mathbb{R}^{1\times d_v}$:

$$S_t = \sum_{s \le t} \phi(k_s)^\top v_s,\qquad z_t = \sum_{s\le t}\phi(k_s),\qquad o_t = \frac{\phi(q_t)\,S_t}{\phi(q_t)\cdot z_t}$$

- `Q, K`: `(n, d_k)`, `V`: `(n, d_v)`. Return `(n, d_v)`.
- The tests compare with the quadratic form $\big(\mathrm{tril}(\phi(Q)\phi(K)^\top)\text{ row-normalized}\big)V$.

**Example**
```
Q = [[0.], [0.]], K = [[0.], [1.]], V = [[1.], [4.]]      # phi(K) = [1, 2], phi(Q) = [1, 1]
-> [[1.], [(1*1 + 2*4) / (1 + 2)]] = [[1.], [3.]]
```""",
        "starter": "def causal_linear_attention(Q, K, V):\n    import numpy as np\n    pass\n",
        "solution": r"""def causal_linear_attention(Q, K, V):
    import numpy as np
    def phi(x):
        return np.where(x > 0, x + 1.0, np.exp(np.minimum(x, 0.0)))
    Qf, Kf = phi(np.asarray(Q, float)), phi(np.asarray(K, float))
    n, dk = Kf.shape
    dv = V.shape[1]
    S = np.zeros((dk, dv))
    z = np.zeros(dk)
    out = np.empty((n, dv))
    for t in range(n):
        S += np.outer(Kf[t], V[t])     # write: S_t = S_{t-1} + phi(k_t)^T v_t
        z += Kf[t]
        out[t] = (Qf[t] @ S) / (Qf[t] @ z)
    return out
""",
        "setup": r"""def _phi(x):
    return np.where(x > 0, x + 1.0, np.exp(np.minimum(x, 0.0)))
def _quad_linear(Q, K, V):
    A = np.tril(_phi(Q) @ _phi(K).T)
    return (A / A.sum(axis=1, keepdims=True)) @ V
_r = np.random.RandomState(43)
QL, KL, VL = _r.randn(6, 4), _r.randn(6, 4), _r.randn(6, 3)
QL2, KL2, VL2 = _r.randn(64, 8), _r.randn(64, 8), _r.randn(64, 16)
""",
        "tests": [
            {"call": "causal_linear_attention(np.array([[0.], [0.]]), np.array([[0.], [1.]]), np.array([[1.], [4.]]))", "expect": "np.array([[1.], [3.]])"},
            {"call": "causal_linear_attention(QL, KL, VL)", "expect": "_quad_linear(QL, KL, VL)"},
            {"call": "causal_linear_attention(QL2, KL2, VL2)", "expect": "_quad_linear(QL2, KL2, VL2)", "hidden": True},
            {"call": "causal_linear_attention(np.array([[0.3, -1.]]), np.array([[2., 0.5]]), np.array([[4., -2., 1.]]))", "expect": "np.array([[4., -2., 1.]])", "hidden": True},
            {"call": "causal_linear_attention(QL * 50, KL * 50, VL)", "expect": "_quad_linear(QL * 50, KL * 50, VL)", "hidden": True},
        ],
        "answer": r"""Because the similarity is a dot product of features, $(\phi(Q)\phi(K)^\top)V = \phi(Q)(\phi(K)^\top V)$; under a causal mask the inner product becomes a running sum, i.e. an RNN with matrix state $S_t \in \mathbb{R}^{d_k\times d_v}$ and normalizer $z_t$ (Katharopoulos et al., "Transformers are RNNs").

**Cost** $O(n d_k d_v)$ time, $O(d_k d_v)$ state, $O(d_k d_v)$ per decoding step with no growing cache. A `cumsum` over outer products also works but uses $O(n d_k d_v)$ memory.

**Pitfalls / practice**
- $\phi$ must be positive for the normalizer to be safe; write it as `exp(minimum(x, 0))` so large positive inputs do not overflow inside `np.where`.
- The Python loop is sequential and uses no tensor cores; real training uses the chunkwise form: inter-chunk via states, intra-chunk via a masked $C\times C$ matmul, cost $O(nCd + nd^2)$.
- Modern variants (GLA, DeltaNet, Mamba-2) drop the normalizer (use output norm instead) and add decay or delta-rule updates because plain $S_t$ never forgets.""",
        "links": [{"label": "Transformers are RNNs", "url": "https://arxiv.org/abs/2006.16236"}],
    },
    {
        "id": "tf-deltanet-recurrence",
        "type": "code",
        "track": "transformers",
        "concept": "Linear attention",
        "title": "DeltaNet delta-rule recurrence",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement the DeltaNet recurrence `deltanet(Q, K, V, beta, S0=None) -> (O, S_n)`.

Row-vector convention: $q_t, k_t \in \mathbb{R}^{1\times d_k}$, $v_t \in \mathbb{R}^{1\times d_v}$, state $S \in \mathbb{R}^{d_k\times d_v}$, read-out $o_t = q_t S_t$.

$$S_t = S_{t-1} + \beta_t\, k_t^\top\big(v_t - k_t S_{t-1}\big) \;=\; (I - \beta_t k_t^\top k_t)\,S_{t-1} + \beta_t k_t^\top v_t$$

- `Q, K`: `(n, d_k)`; `V`: `(n, d_v)`; `beta`: `(n,)`; `S0`: `(d_k, d_v)` or `None` (zeros). Do **not** normalize keys inside the function.
- Return `O` `(n, d_v)` with $o_t = q_t S_t$ (state *after* the update) and the final state $S_n$.

**Example** (same unit key written twice with $\beta = 1$: the second write **overwrites**)
```
K = Q = [[1, 0], [1, 0]], V = [[1, 2], [3, 4]], beta = [1, 1]
-> O = [[1, 2], [3, 4]],  S_n = [[3, 4], [0, 0]]
```
(Plain linear attention $S_t = S_{t-1} + k_t^\top v_t$ would return $[4, 6]$ at step 2.)""",
        "starter": "def deltanet(Q, K, V, beta, S0=None):\n    import numpy as np\n    pass\n",
        "solution": r"""def deltanet(Q, K, V, beta, S0=None):
    import numpy as np
    n, dk = K.shape
    dv = V.shape[1]
    S = np.zeros((dk, dv)) if S0 is None else np.array(S0, dtype=float)
    O = np.empty((n, dv))
    for t in range(n):
        k = K[t]
        v_old = k @ S                                  # what memory currently returns for k_t
        S = S + beta[t] * np.outer(k, V[t] - v_old)    # write only the error
        O[t] = Q[t] @ S
    return O, S
""",
        "setup": r"""def _ref_delta(Q, K, V, beta, S0=None):
    dk, dv = K.shape[1], V.shape[1]
    S = np.zeros((dk, dv)) if S0 is None else S0.copy()
    O = []
    for t in range(len(K)):
        k = K[t:t + 1]
        M = np.eye(dk) - beta[t] * k.T @ k
        S = M @ S + beta[t] * k.T @ V[t:t + 1]
        O.append((Q[t:t + 1] @ S)[0])
    return np.array(O), S
_r = np.random.RandomState(17)
KN = _r.randn(10, 6)
KN = KN / np.linalg.norm(KN, axis=1, keepdims=True)
QN, VN, BN = _r.randn(10, 6), _r.randn(10, 4), _r.uniform(0.1, 0.9, 10)
S0N = _r.randn(6, 4)
""",
        "tests": [
            {"call": "deltanet(np.array([[1., 0.], [1., 0.]]), np.array([[1., 0.], [1., 0.]]), np.array([[1., 2.], [3., 4.]]), np.array([1., 1.]))",
             "expect": "(np.array([[1., 2.], [3., 4.]]), np.array([[3., 4.], [0., 0.]]))"},
            {"call": "deltanet(QN, KN, VN, np.zeros(10), S0N)", "expect": "(QN @ S0N, S0N)"},
            {"call": "deltanet(np.eye(4), np.eye(4), VN[:4], np.ones(4))", "check": "np.allclose(out[1], VN[:4]) and np.allclose(out[0], VN[:4])", "hidden": True},
            {"call": "deltanet(QN, KN, VN, BN)", "expect": "_ref_delta(QN, KN, VN, BN)", "hidden": True},
            {"call": "deltanet(QN, KN, VN, BN, S0N)", "expect": "_ref_delta(QN, KN, VN, BN, S0N)", "hidden": True},
        ],
        "answer": r"""Per step: read $\hat v = k_t S_{t-1}$, write $\beta_t k_t^\top(v_t - \hat v)$, read out $q_t S_t$. $O(d_k d_v)$ per token.

**Interpretation:** one SGD step with learning rate $\beta_t$ on $\mathcal{L}_t(S) = \tfrac12\|k_t S - v_t\|^2$, whose gradient is $k_t^\top(k_t S - v_t)$. Linear attention is a step on the unbounded loss $-\langle k_tS, v_t\rangle$, so it only accumulates. With $\|k_t\|=1$, $\beta_t = 1$ the value stored under $k_t$ is replaced exactly (the example), and with orthonormal keys every pair is retrievable exactly (hidden test).

**Stability:** the transition $I - \beta k^\top k$ has eigenvalue $1-\beta\|k\|^2$ along $k$ and 1 elsewhere, so keys are L2-normalized and $\beta = \sigma(\cdot)\in(0,1)$; allowing $\beta\in(0,2)$ gives negative eigenvalues, which helps state tracking (parity).

**Training at scale:** products of identity-plus-rank-1 transitions have a WY form $I - \sum_i k_i^\top w_i$; the UT transform computes the $w_i$ with a triangular solve, making a chunkwise-parallel, tensor-core algorithm (Yang et al. 2024). Gated DeltaNet multiplies $S_{t-1}$ by a decay $\alpha_t$ as well.""",
        "links": [{"label": "Parallelizing Linear Transformers with the Delta Rule", "url": "https://arxiv.org/abs/2406.06484"}],
    },
    {
        "id": "tf-selective-scan",
        "type": "code",
        "track": "transformers",
        "concept": "SSMs & hybrids",
        "title": "Mamba selective scan (discretized diagonal SSM)",
        "difficulty": "medium",
        "priority": 3,
        "source": "https://srush.github.io/annotated-mamba/hard.html",
        "prompt": r"""Implement the core recurrence of a Mamba (S6) layer:

`selective_scan(x, delta, A, B, C) -> y`

- `x`: `(L, D)` input with `D` channels; `delta`: `(L, D)` positive step sizes $\Delta_{t,d}$.
- `A`: `(D, N)` negative reals (a diagonal state matrix per channel, state size `N`).
- `B`, `C`: `(L, N)`, input-dependent and shared across channels.
- Discretize per step and channel: $\bar A_{t,d} = \exp(\Delta_{t,d}A_d)$ elementwise (zero-order hold), $\bar B_{t,d} = \Delta_{t,d}B_t$ (Mamba's simplified rule for $B$).
- Recurrence, with $h_{-1} = 0 \in \mathbb{R}^N$ for every channel:
$$h_{t,d} = \bar A_{t,d}\odot h_{t-1,d} + \bar B_{t,d}\,x_{t,d},\qquad y_{t,d} = C_t\cdot h_{t,d}$$
- Return `y` of shape `(L, D)`. Vectorize over channels and state; a Python loop over time is fine.

**Example** ($L = 2$, $D = N = 1$, $A = -1$, $\Delta = \ln 2$, so $\bar A = 1/2$)
```
selective_scan(x=[[1.], [1.]], delta=[[ln2], [ln2]], A=[[-1.]], B=[[1.], [1.]], C=[[1.], [2.]])
h0 = ln2,  y0 = ln2;   h1 = 0.5*ln2 + ln2 = 1.5 ln2,  y1 = 2 * 1.5 ln2 = 3 ln2
-> [[0.6931], [2.0794]]
```""",
        "starter": "def selective_scan(x, delta, A, B, C):\n    import numpy as np\n    pass\n",
        "solution": r"""def selective_scan(x, delta, A, B, C):
    import numpy as np
    x, delta, A, B, C = (np.asarray(a, dtype=float) for a in (x, delta, A, B, C))
    L, D = x.shape
    h = np.zeros((D, A.shape[1]))
    y = np.empty((L, D))
    for t in range(L):
        dA = np.exp(delta[t][:, None] * A)                       # (D, N): A-bar
        dBx = (delta[t] * x[t])[:, None] * B[t][None, :]        # (D, N): B-bar * x
        h = dA * h + dBx
        y[t] = h @ C[t]
    return y
""",
        "setup": r"""def _closed(x, delta, A, B, C):
    # unrolled: y_t = sum_{s<=t} C_t . (exp(A * sum_{r=s+1..t} delta_r) * delta_s * B_s) * x_s
    L, D = x.shape
    y = np.zeros((L, D))
    cum = np.vstack([np.zeros((1, D)), np.cumsum(delta, axis=0)])
    for t in range(L):
        for s in range(t + 1):
            for d in range(D):
                decay = np.exp(A[d] * (cum[t + 1, d] - cum[s + 1, d]))
                y[t, d] += C[t] @ (decay * delta[s, d] * B[s]) * x[s, d]
    return y
def _lti_conv(x, dt, A, b, c):
    # time-invariant SSM = causal convolution with kernel K_j = sum_n c_n exp(j dt A_n) dt b_n
    L, D = x.shape
    y = np.zeros((L, D))
    for d in range(D):
        K = np.array([np.sum(c * np.exp(j * dt[d] * A[d]) * dt[d] * b) for j in range(L)])
        y[:, d] = np.convolve(x[:, d], K)[:L]
    return y
_r = np.random.RandomState(47)
XS, DS = _r.randn(7, 3), np.exp(_r.randn(7, 3) * 0.5) * 0.3
AS = -np.exp(_r.randn(3, 4))
BS, CS = _r.randn(7, 4), _r.randn(7, 4)
XT, DT = _r.randn(12, 2), np.array([0.2, 0.7])
AT = -np.exp(_r.randn(2, 5))
bT, cT = _r.randn(5), _r.randn(5)
""",
        "tests": [
            {"call": "selective_scan(np.array([[1.], [1.]]), np.full((2, 1), np.log(2)), np.array([[-1.]]), np.array([[1.], [1.]]), np.array([[1.], [2.]]))",
             "expect": "np.array([[np.log(2)], [3 * np.log(2)]])"},
            {"call": "selective_scan(XS, DS, AS, BS, CS)", "expect": "_closed(XS, DS, AS, BS, CS)"},
            {"call": "selective_scan(XT, np.tile(DT, (12, 1)), AT, np.tile(bT, (12, 1)), np.tile(cT, (12, 1)))",
             "expect": "_lti_conv(XT, DT, AT, bT, cT)", "hidden": True},
            {"call": "selective_scan(XS, np.where(np.arange(7)[:, None] == 4, 60.0, DS), -np.ones((3, 4)), BS, CS)[4]",
             "expect": "60.0 * (CS[4] @ BS[4]) * XS[4]", "hidden": True},
            {"call": "selective_scan(np.zeros((5, 3)), DS[:5], AS, BS[:5], CS[:5])", "expect": "np.zeros((5, 3))", "hidden": True},
            {"call": "selective_scan(XS[:1], DS[:1], AS, BS[:1], CS[:1])", "expect": "DS[:1] * (CS[0] @ BS[0]) * XS[:1]", "hidden": True},
        ],
        "answer": r"""Keep a `(D, N)` state. Each step: $\bar A = \exp(\Delta_t[:, None]\,A)$, add $(\Delta_t x_t)[:, None]\,B_t[None, :]$, read out $y_t = h\,C_t$. Cost $O(LDN)$ time and $O(DN)$ state, constant per decoded token.

**Selectivity:** $\Delta$, $B$, $C$ depend on the input. A large $\Delta_t$ drives $\bar A\to 0$, which resets the state and stores the current token (hidden test: $\Delta = 60$ forgets everything). A small $\Delta_t$ keeps the state and ignores $x_t$. $B_t$ chooses what is written and $C_t$ what is read. This is a gate in continuous-time clothing.

**Why it must be a scan:** if $\Delta$, $B$, $C$ are constant (S4, LTI), unrolling gives $y = \bar K * x$ with kernel $\bar K = (C\bar B, C\bar A\bar B, \dots, C\bar A^{L-1}\bar B)$, so training can use an FFT convolution (another hidden test checks this equivalence). Input-dependent parameters break time invariance, so Mamba trains with a parallel associative scan instead, using the operator $(a_1, b_1)\circ(a_2, b_2) = (a_1a_2,\ a_2b_1 + b_2)$. It is fused so the expanded $(L, D, N)$ state lives in SRAM, never HBM.

**Details:** exact ZOH for $B$ is $(\Delta A)^{-1}(e^{\Delta A} - I)\Delta B$, about $\Delta B$ for small $\Delta$. $A$ is parameterized as $-\exp(\cdot)$ to stay stable. A full Mamba block adds an input projection, a short causal conv, SiLU, a gate branch and a $D\,x$ skip. Mamba-2 restricts $A$ to a scalar per head, which turns the scan into matmuls (SSD).

**Related:** RWKV-4's WKV is a similar per-channel exponential-decay recurrence with a fixed decay; RWKV-6 makes the decay data-dependent, and RWKV-7 adds a generalized delta-rule update.""",
        "links": [{"label": "Mamba", "url": "https://arxiv.org/abs/2312.00752"},
                  {"label": "Mamba: The Hard Way", "url": "https://srush.github.io/annotated-mamba/hard.html"},
                  {"label": "The Annotated S4", "url": "https://srush.github.io/annotated-s4/"}],
    },
    # ------------------------------------------------------------------ Attention (concept)
    {
        "id": "tf-why-multihead",
        "type": "recall",
        "track": "transformers",
        "concept": "Attention",
        "title": "Why multiple attention heads?",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Why use $h$ attention heads of width $d/h$ instead of one head of width $d$? What does it cost, what is the known downside of small heads, and what evidence says not all heads matter?""",
        "answer": r"""A single softmax head gives each query **one** attention distribution, so its output is one convex combination of values. A token often needs several unrelated things at once (previous token, syntactic head, coreferent entity, a matching earlier token for copying). In one head these would be averaged and blurred. With $h$ heads, each has its own $W_Q^h, W_K^h, W_V^h$ projecting into a $d/h$-dimensional subspace and its own softmax; outputs are concatenated and mixed by $W_O$.

**Cost:** parameters and FLOPs are the same as one width-$d$ head ($4d^2$ projections; scores $h\cdot n^2\cdot d/h = n^2 d$). What grows is the number of $n\times n$ score matrices ($h$ of them), i.e. softmax work and memory traffic in naive kernels, and the KV cache is per head, which motivated MQA/GQA.

**Downside:** each head's bilinear form $W_Q^h W_K^{h\top}$ has rank at most $d/h$, a low-rank bottleneck when heads are tiny (Bhojanapalli et al. 2020).

**Evidence:** Michel et al. 2019 ("Are Sixteen Heads Really Better than One?") pruned most heads at test time with little loss; Voita et al. 2019 found a few specialized heads (positional, syntactic, rare-word) doing most of the work. But specialized heads matter a lot: induction heads (previous-token head composed with a copying head) underpin in-context learning.""",
        "key_points": [
            "one head yields one softmax distribution per query (a single convex combination); multiple heads let a position attend to several places/relations at once",
            "each head works in its own learned d/h-dimensional subspace; head outputs are concatenated and mixed by W_O",
            "same parameter count and FLOPs as one width-d head (score cost n^2 d in total)",
            "per-head W_Q W_K^T has rank at most d/h, a low-rank bottleneck if heads are too small",
            "many heads can be pruned after training (Michel et al. 2019, Voita et al. 2019), though specialized heads such as induction heads matter",
        ],
        "links": [{"label": "Are Sixteen Heads Really Better than One?", "url": "https://arxiv.org/abs/1905.10650"}],
    },
    {
        "id": "tf-attention-flops",
        "type": "math",
        "track": "transformers",
        "concept": "Attention",
        "title": "When does attention dominate a layer's FLOPs?",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""One decoder layer, width $d$, sequence length $n$, batch 1, MLP hidden $4d$, multiply-add = 2 FLOPs. Count forward FLOPs for (a) the Q, K, V, O projections, (b) $QK^\top$ and $PV$ (ignore causal savings), (c) the MLP. At what $n$ does (b) equal (a)+(c)? Evaluate for $d = 4096$. What is the memory problem of naive attention at long $n$?""",
        "answer": r"""(a) Four $d\times d$ matmuls on $n$ tokens: $4\cdot 2nd^2 = 8nd^2$.

(b) $QK^\top$: $(n\times d)(d\times n)$ costs $2n^2d$; $PV$: $2n^2d$. Total $4n^2d$ (summed over heads, since $h\cdot n^2\cdot d/h$).

(c) $d\to 4d\to d$: $2\cdot 2\cdot n\cdot d\cdot 4d = 16nd^2$.

Linear part $24nd^2$. Setting $4n^2d = 24nd^2$ gives $n = 6d$, i.e. $n \approx 24{,}576$ for $d = 4096$. Below that, projections and MLP dominate, which is why $C \approx 6ND$ works for training at short context. Per token, attention adds $4nd$ forward per layer, $12nd$ with backward, i.e. the $12\,L\,n\,d$ term in PaLM's FLOP count $6N + 12LHQT$. Causal kernels that skip masked tiles halve (b).

**Memory:** naive attention materializes $h$ score matrices of $n\times n$. At $n = 32{,}768$, 32 heads, fp16: $32\cdot 32768^2\cdot 2$ B $\approx 68.7$ GB per layer, plus the same for $P$ if stored for backward. FlashAttention removes this $O(n^2)$ memory and the associated HBM traffic, but not the $O(n^2d)$ FLOPs; only sparse, sliding-window, or linear/recurrent attention changes the FLOP scaling.""",
        "key_points": [
            "QKVO projections cost 8 n d^2 FLOPs",
            "QK^T and PV together cost 4 n^2 d FLOPs",
            "MLP with 4d hidden costs 16 n d^2, so the linear part totals 24 n d^2",
            "attention matmuls equal the rest at n = 6d (about 24.6k tokens for d = 4096)",
            "naive attention stores an n x n matrix per head (O(n^2) memory); FlashAttention fixes memory/IO, not the n^2 d FLOPs",
        ],
    },
    {
        "id": "tf-scale-variance",
        "type": "math",
        "track": "transformers",
        "concept": "Attention",
        "title": "Why sqrt(d_k)? Derive the variance of q·k",
        "difficulty": "easy",
        "priority": 3,
        "source": "https://berkeleycs-web-archive.vercel.app/cs182/fa22/assets/assignments/hw6.pdf",
        "prompt": r"""Let $q, k\in\mathbb{R}^{d_k}$ be independent, each with i.i.d. components of mean 0 and variance $\sigma^2$.

(a) Compute $\mathbb{E}[q\cdot k]$ and $\mathrm{Var}(q\cdot k)$.
(b) Which scale $s$ makes $q\cdot k/s$ unit-variance when $\sigma = 1$?
(c) What goes wrong in the softmax, and in its gradient, without the scale?
(d) If $q$ and $k$ have nonzero means $\mu_q, \mu_k$ (as when they become aligned during training), how does the logit grow with $d_k$, and what does that imply for the scale?""",
        "answer": r"""(a) $\mathbb{E}[q\cdot k] = \sum_i\mathbb{E}[q_i]\,\mathbb{E}[k_i] = 0$. Each term has $\mathrm{Var}(q_ik_i) = \mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] - 0 = \sigma^4$, and the $d_k$ terms are independent, so $\mathrm{Var}(q\cdot k) = d_k\sigma^4$.

(b) $s = \sqrt{d_k}$, since the standard deviation grows like $\sqrt{d_k}$. At $d_k = 128$ unscaled logits have std $\approx 11$.

(c) The softmax of logits spread over tens of units is nearly one-hot. Its Jacobian $\mathrm{diag}(p) - pp^\top$ goes to 0 when $p$ is one-hot, so almost no gradient reaches $W_Q, W_K$. Early training then locks into arbitrary hard attention patterns. Dividing by $\sqrt{d_k}$ is a temperature that keeps the logits $O(1)$ at initialization.

(d) With means, $\mathbb{E}[q\cdot k] = \mu_q\cdot\mu_k$ and $\mathrm{Var} = d_k\sigma^4 + \sigma^2(\|\mu_q\|^2 + \|\mu_k\|^2)$. If the means have $\Theta(1)$ coordinates, the mean term grows like $d_k$ (law of large numbers), not $\sqrt{d_k}$ (central limit). This is the argument for $\mu$P's $1/d_{head}$ attention scaling (Tensor Programs V), which transfers hyperparameters across widths. In practice QK-norm or a learned temperature also bound the logits.""",
        "key_points": [
            "E[q·k] = 0 and Var(q·k) = d_k σ^4, a sum of d_k independent products each with variance σ^4",
            "s = sqrt(d_k) restores unit variance when σ = 1 (std of unscaled logits grows like sqrt(d_k))",
            "unscaled logits saturate softmax toward one-hot",
            "the softmax Jacobian diag(p) - pp^T vanishes when saturated, so gradients to W_Q, W_K vanish",
            "with aligned/nonzero-mean q and k the logit grows like d_k, motivating μP's 1/d scaling (or QK-norm)",
        ],
        "links": [{"label": "Attention Is All You Need (footnote 4)", "url": "https://arxiv.org/abs/1706.03762"}],
    },
    # ------------------------------------------------------------------ Efficient attention (concept)
    {
        "id": "tf-flashattention-io",
        "type": "recall",
        "track": "transformers",
        "concept": "Efficient attention",
        "title": "Why FlashAttention is faster with the same FLOPs",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""FlashAttention computes exact attention with the same (or more) FLOPs as the standard implementation, yet is several times faster and uses $O(n)$ extra memory. Explain why, covering tiling, online softmax, the backward pass, and what FlashAttention-2 changed.""",
        "answer": r"""Standard attention is **memory-bandwidth bound**: it writes $S = QK^\top$ to HBM, reads it for softmax, writes $P$, reads it for $PV$; mask/softmax/dropout are elementwise ops with tiny arithmetic intensity. On an A100, HBM is ~1.5-2 TB/s while tensor cores do 312 TFLOP/s, so moving $n^2$ elements several times costs more than the matmuls.

**Tiling + online softmax:** load a block of Q and stream blocks of K, V through on-chip SRAM. Keep per-row running max $m$, normalizer $\ell$ and an output accumulator; when a new block raises the max, rescale the old statistics by $e^{m_{old}-m_{new}}$. The result is exact. The $n\times n$ matrix never touches HBM. IO drops from $\Theta(nd + n^2)$ to $\Theta(n^2d^2/M)$ for SRAM size $M$, and memory is $O(n)$. Everything (mask, softmax, dropout, matmuls) is fused into one kernel.

**Backward:** do not store $P$; store $O$ and the row log-sum-exp, and recompute $S$ and $P$ blockwise from $Q, K$. More FLOPs, far fewer bytes, net faster.

**FlashAttention-2:** fewer non-matmul FLOPs (rescale the accumulator once at the end), parallelism over the sequence dimension (query blocks) in addition to batch x heads, which matters for long sequences with small batch, and a better split of work between warps so they do not communicate through shared memory. About 2x over v1, reaching 50-73% of A100 peak. FlashAttention-3 targets Hopper: asynchronous TMA/WGMMA, warp specialization overlapping softmax with matmuls, FP8.""",
        "key_points": [
            "naive attention is memory-bandwidth bound: it writes and reads n x n S and P to HBM",
            "tiling with online softmax (running max and normalizer, rescale by exp(m_old - m_new)) keeps blocks in SRAM and is exact",
            "HBM accesses drop from Theta(nd + n^2) to Theta(n^2 d^2 / M); extra memory O(n)",
            "backward recomputes S and P blockwise from Q, K and the saved log-sum-exp instead of storing P",
            "FlashAttention-2: parallelize over sequence length, fewer non-matmul FLOPs, better warp work partitioning",
        ],
        "links": [{"label": "FlashAttention", "url": "https://arxiv.org/abs/2205.14135"},
                  {"label": "FlashAttention-2", "url": "https://arxiv.org/abs/2307.08691"}],
    },
    {
        "id": "tf-sparse-attention",
        "type": "recall",
        "track": "transformers",
        "concept": "Efficient attention",
        "title": "Sparse, sliding-window and local/global attention",
        "difficulty": "medium",
        "priority": 3,
        "source": "https://github.com/amitshekhariitbhu/ai-engineering-interview-questions",
        "prompt": r"""Describe the main sparse and local attention patterns: sliding window, Sparse Transformer, Longformer, BigBird, and learned block selection such as NSA. For each, which query-key pairs are computed, what does it cost, and what is lost? Why do recent open LLMs interleave local and global layers instead of going fully sparse?""",
        "answer": r"""**Sliding window:** each query attends to the last $w$ tokens. Cost $O(nw)$, and the per-layer KV cache is a rolling buffer of $w$. Stacking $L$ layers gives a receptive field of about $L(w-1)+1$, but information has to hop layer by layer and gets diluted. Mistral 7B: $w = 4096$.

**Sparse Transformer** (Child et al. 2019): factorized strided/fixed patterns. One head covers a local block and another every $\ell$-th position, so any pair connects in two hops. $O(n\sqrt n)$ with $\ell\approx\sqrt n$.

**Longformer:** sliding window, dilated windows in some heads, and a few task-chosen global tokens (CLS, question tokens) that attend to and are attended by everything. $O(n(w+g))$.

**BigBird:** window + global + random keys. Proven a universal approximator of sequence functions and Turing complete; the global tokens carry those proofs.

**Learned/block selection:** NSA (DeepSeek) mixes compressed block summaries, the top-scoring fine-grained blocks and a sliding window through learned gates. It is block-aligned for fast kernels and trained end-to-end, unlike post-hoc sparsification.

**What is lost:** a fixed pattern can miss the one token a retrieval needs, multi-hop routes dilute information, and irregular sparsity is slow on GPUs.

**Local/global hybrids:** Gemma 2 alternates local (4096) and global layers 1:1; Gemma 3 uses 5 local layers (window 1024) per global layer; gpt-oss alternates. Local layers cut FLOPs and KV cache. The occasional global layer keeps exact one-hop retrieval over the whole context, which pure sparse or fixed-state models lose.""",
        "key_points": [
            "sliding window: O(n w) compute and a w-token rolling KV cache; receptive field grows about L·w over L layers, but long-range information needs multiple hops",
            "Sparse Transformer: strided/fixed factorized patterns, O(n sqrt n), any pair connected in two hops",
            "Longformer = window + dilation + a few global tokens; BigBird adds random keys, with universal-approximation/Turing-completeness results that rely on global tokens",
            "learned block selection (NSA: compressed blocks + top-k selected blocks + window with gates) is hardware-aligned and trained end-to-end",
            "modern LLMs interleave local and global layers (Gemma 3: 5 local with window 1024 per global) to cut KV cache and FLOPs while keeping exact one-hop retrieval",
        ],
        "links": [{"label": "Longformer", "url": "https://arxiv.org/abs/2004.05150"},
                  {"label": "BigBird", "url": "https://arxiv.org/abs/2007.14062"},
                  {"label": "Native Sparse Attention", "url": "https://arxiv.org/abs/2502.11089"},
                  {"label": "Source: AI engineering interview questions", "url": "https://github.com/amitshekhariitbhu/ai-engineering-interview-questions"}],
    },
    {
        "id": "tf-local-global-kv-puzzle",
        "type": "puzzle",
        "track": "transformers",
        "concept": "Efficient attention",
        "title": "KV cache of a 5:1 local/global stack",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison",
        "prompt": r"""A 48-layer decoder repeats a pattern of 5 sliding-window layers (window 1024 tokens) followed by 1 global layer, as in Gemma 3. Every layer has the same number of KV heads and head size, and a sliding-window layer caches only its last 1024 tokens.

At a context of 131,072 tokens, what fraction of the KV cache of the same model with all 48 layers global does it need? Give a decimal to 3 places.""",
        "final_answer": "0.173",
        "accept": ["0.1732", "17.3%"],
        "answer_tol": 0.0015,
        "answer": r"""48 layers = 8 global + 40 local. Count cached (token, layer) slots:
- global: $8\times131{,}072 = 1{,}048{,}576$
- local: $40\times1024 = 40{,}960$
- total $1{,}089{,}536$, versus $48\times131{,}072 = 6{,}291{,}456$ for all-global.

Ratio $= 1{,}089{,}536/6{,}291{,}456 \approx 0.173$. Per pattern: $\frac{1}{6}\big(1 + 5\cdot\frac{1024}{131072}\big) = 0.1732$.

At long context the local layers' share is negligible, so the cache is about $\frac{1}{r+1}$ of all-global for an $r{:}1$ ratio (here 5.8x smaller), and local attention FLOPs drop from $O(n^2)$ to $O(nw)$. The price: only 1 layer in 6 can retrieve beyond 1024 tokens in one hop. Gemma 2 used 1:1 with a 4096 window; Gemma 3 moved to 5:1 with 1024 and reported little perplexity loss.""",
        "links": [{"label": "The Big LLM Architecture Comparison", "url": "https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison"}],
    },
    # ------------------------------------------------------------------ Multi-head & KV sharing (concept)
    {
        "id": "tf-mqa-gqa-tradeoffs",
        "type": "recall",
        "track": "transformers",
        "concept": "Multi-head & KV sharing",
        "title": "MHA vs MQA vs GQA",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Compare MHA, MQA and GQA. Why does sharing K/V heads speed up autoregressive decoding a lot but training very little? How do you convert an MHA checkpoint into a GQA model?""",
        "answer": r"""**MHA:** $h$ query heads, $h$ K/V heads. **MQA** (Shazeer 2019): all query heads share one K/V head. **GQA** (Ainslie et al. 2023): $g$ K/V heads, each shared by a group of $h/g$ query heads; MHA and MQA are the endpoints.

**KV cache** per token per layer is $2\cdot n_{kv}\cdot d_{head}\cdot$bytes, so MQA shrinks it by $h\times$ and GQA by $h/g\times$ (Llama-2-70B: 64 query heads, 8 KV heads, 8x smaller).

**Why decode benefits:** each decode step processes one new token per sequence but must read all weights and the *entire* KV cache from HBM; attention over the cache has arithmetic intensity around 1 FLOP/byte, so time is set by bytes moved. A smaller cache means fewer bytes per step, larger batches and longer contexts in memory, and near-proportional speedup of the attention part. Training and prefill process all tokens in parallel and are compute bound; K/V projections are a small share of FLOPs, so sharing saves little there.

**Quality:** MQA loses quality and can be less stable; GQA with 8 groups is close to MHA at close to MQA speed. GQA also shards cleanly under tensor parallelism when $n_{kv} \ge$ TP degree (MQA must replicate its single head on every rank).

**Uptraining:** build each GQA K (and V) head by mean-pooling the MHA heads in its group, then continue pretraining for a small fraction (about 5%) of the original compute.""",
        "key_points": [
            "MQA: one K/V head shared by all query heads; GQA: g K/V heads, each shared by h/g query heads",
            "KV cache size is proportional to the number of K/V heads (reduced by h for MQA, h/g for GQA)",
            "decoding is memory-bandwidth bound (reads the whole KV cache each step), so a smaller cache speeds it up and allows bigger batches; training/prefill is compute bound and gains little",
            "MQA degrades quality; GQA is close to MHA quality",
            "convert MHA to GQA by mean-pooling K/V heads within each group, then uptrain for ~5% of pretraining compute",
        ],
        "links": [{"label": "MQA (Shazeer 2019)", "url": "https://arxiv.org/abs/1911.02150"},
                  {"label": "GQA (Ainslie et al. 2023)", "url": "https://arxiv.org/abs/2305.13245"}],
    },
    {
        "id": "tf-mla-latent-kv",
        "type": "recall",
        "track": "transformers",
        "concept": "Multi-head & KV sharing",
        "title": "DeepSeek Multi-head Latent Attention (MLA)",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""How does DeepSeek's Multi-head Latent Attention shrink the KV cache while keeping distinct per-head keys and values? Why does RoPE need special treatment, and how big is the cache compared with MHA/GQA?""",
        "answer": r"""MLA (DeepSeek-V2) caches a low-rank **latent** per token instead of per-head K and V: $c_t = W_{DKV}h_t \in \mathbb{R}^{d_c}$ ($d_c = 512$ in V2, versus $2\cdot n_h d_h = 2\cdot128\cdot128$ values for MHA). Per-head keys and values are up-projections $k_t^{(i)} = W_{UK}^{(i)} c_t$, $v_t^{(i)} = W_{UV}^{(i)} c_t$.

**Absorption:** at inference $q^{(i)\top}k_t^{(i)} = (W_{UK}^{(i)\top} q^{(i)})^\top c_t$, so $W_{UK}$ folds into the query projection, and $W_{UV}$ folds into the output projection. Attention then runs directly against the cached latents, like MQA with one 512-dim shared "head" but with per-head expressiveness through the absorbed matrices.

**RoPE problem:** a position-dependent rotation sits between $W_{UK}$ and $c_t$ ($q^\top R_{m-n} W_{UK} c_t$), so the product cannot be precomputed once. **Decoupled RoPE:** add a small extra key $k_t^R = \mathrm{RoPE}(W_{KR}h_t)$ of dim $d_h^R = 64$ *shared across heads* and per-head rotary query parts; concatenate with the non-rotary parts. Only $k^R_t$ is cached alongside $c_t$.

**Cache:** $d_c + d_h^R = 576$ elements per token per layer, which the paper equates to GQA with about 2.25 groups, while reporting quality at least as good as MHA. Queries are also low-rank compressed (to save activation memory in training). DeepSeek-V3 keeps MLA.""",
        "key_points": [
            "cache a low-rank latent c_t (d_c = 512 in DeepSeek-V2) per token instead of per-head K and V; K and V are up-projections of it",
            "the up-projection matrices are absorbed into W_Q and W_O at inference, so attention runs directly against the latent",
            "RoPE's position-dependent rotation between W_UK and c_t blocks absorption",
            "decoupled RoPE: a small rotary key (64 dims) shared across heads plus rotary query parts, concatenated with the non-rotary parts",
            "cache = d_c + d_h^R = 576 values per token per layer, about GQA with 2.25 groups, with quality reported at or above MHA",
        ],
        "links": [{"label": "DeepSeek-V2", "url": "https://arxiv.org/abs/2405.04434"}],
    },
    # ------------------------------------------------------------------ Positional encoding (concept)
    {
        "id": "tf-rope-properties",
        "type": "recall",
        "track": "transformers",
        "concept": "Positional encoding",
        "title": "RoPE: why relative, and its practical properties",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Explain how RoPE encodes position. Show why the attention logit depends only on relative position, and list its practical properties (what it is applied to, frequency structure, long-range behaviour, implementation conventions, extrapolation).""",
        "answer": r"""Split each head's $q, k$ into $d/2$ pairs; rotate pair $i$ at position $m$ by angle $m\theta_i$, $\theta_i = b^{-2i/d}$ ($b = 10000$ originally; Llama 3 uses 500k). With $R_m$ block-diagonal rotations, $R_m^\top R_n = R_{n-m}$, so

$$(R_m q)^\top (R_n k) = q^\top R_{n-m} k,$$

a function of content and offset only. In complex form: $\mathrm{Re}\sum_i q_i\bar k_i e^{\mathrm{i}(m-n)\theta_i}$.

**Properties**
- Applied to $q$ and $k$ only (never $v$), after projection, per head. Multiplicative, so position does not pollute the residual stream the way added embeddings do. Norm-preserving and parameter-free.
- KV-cache friendly: each key is rotated once at its absolute position.
- Frequency spectrum: wavelengths from $2\pi$ to $2\pi b$. High-frequency pairs encode fine local order; low-frequency pairs barely rotate over the context and behave almost position-free ("semantic" channels).
- Su et al. show a long-term decay of an upper bound on the logit with $|m-n|$.
- Conventions: interleaved pairs $(2i, 2i{+}1)$ (original/Meta) vs half-split $(i, i{+}d/2)$ (`rotate_half`, GPT-NeoX/HF). Equivalent up to permuting Q/K projection columns; mismatching them with a checkpoint breaks it. Partial rotary (rotate only some dims) is common.
- Extrapolation: beyond the training length, low-frequency dims see rotation angles never seen in training and perplexity explodes. It needs PI, NTK-aware scaling, YaRN, or a larger base during long-context training.""",
        "key_points": [
            "rotate each 2-D pair of q and k by angle m*theta_i with theta_i = base^(-2i/d)",
            "R_m^T R_n = R_(n-m), so the q-k logit depends only on the offset m-n; applied to q and k, not v",
            "multiplicative, norm-preserving, parameter-free; cached keys are stored already rotated",
            "high-frequency dims encode local order, low-frequency dims are nearly position-free; long-term decay of the logit bound",
            "interleaved vs half-split (rotate_half) conventions differ by a permutation; mismatching breaks checkpoints",
            "fails to extrapolate beyond training length (unseen angles in low-frequency dims), needing PI/NTK/YaRN",
        ],
        "links": [{"label": "RoFormer (Su et al.)", "url": "https://arxiv.org/abs/2104.09864"}],
    },
    {
        "id": "tf-rope-context-extension",
        "type": "recall",
        "track": "transformers",
        "concept": "Positional encoding",
        "title": "Extending RoPE context: PI, NTK-aware, YaRN",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""A RoPE model was trained at 4k context and you need 32k or more. Explain position interpolation, NTK-aware scaling and YaRN: what each does to the rotation frequencies, and why YaRN works best. Mention the simpler alternative used in long-context continued pretraining.""",
        "answer": r"""Let $s = L'/L$ be the extension factor.

**Position interpolation** (Chen et al. 2023): use position $m/s$. All angles stay inside the trained range, so attention does not blow up, and ~1000 fine-tuning steps suffice. But every frequency is compressed uniformly, so high-frequency dims, which resolve neighbouring tokens, lose resolution (adjacent tokens now differ by $1/s$ of a trained step).

**NTK-aware scaling** (bloc97, 2023): change the base instead, $b' = b\cdot s^{d/(d-2)}$. The lowest frequency is interpolated by exactly $s$, while the highest frequencies are nearly unchanged: interpolate the slow dims, extrapolate the fast ones. Works reasonably even without fine-tuning; "dynamic NTK" picks $s$ from the current length at inference.

**YaRN** (Peng et al. 2023) = NTK-by-parts + temperature. Per dimension, compare wavelength $\lambda_i = 2\pi/\theta_i$ with the training context: if $\lambda_i \ll L$ (the dim completed many rotations in training) do not interpolate; if $\lambda_i > L$ (never completed one) interpolate fully by $s$; ramp linearly in between. Then scale logits with $\sqrt{1/t} = 0.1\ln s + 1$ applied to q and k, countering the rise in attention entropy at long length. It preserves local resolution and keeps far positions in distribution, reaching 64k-128k with a tiny fine-tuning budget (~0.1% of pretraining tokens).

**Simpler alternative:** raise the base during long-context continued pretraining (adjusted base frequency: Code Llama uses $10^6$, Llama 3 500k). Further variants: LongRoPE searches per-dimension factors.""",
        "key_points": [
            "position interpolation divides positions by s = L'/L, compressing all frequencies uniformly; loses high-frequency (local) resolution; needs a short fine-tune",
            "NTK-aware raises the base (b' = b * s^(d/(d-2))) so low frequencies are interpolated and high frequencies are nearly unchanged",
            "YaRN / NTK-by-parts: per-dimension ramp by wavelength vs training context, with no interpolation for short wavelengths and full interpolation for wavelengths longer than the context",
            "YaRN adds an attention temperature (sqrt(1/t) = 0.1 ln s + 1) and needs only a small fine-tuning budget",
            "alternative: increase the RoPE base during long-context continued pretraining (e.g. Code Llama base 1e6)",
        ],
        "links": [{"label": "Position Interpolation", "url": "https://arxiv.org/abs/2306.15595"},
                  {"label": "YaRN", "url": "https://arxiv.org/abs/2309.00071"}],
    },
    {
        "id": "tf-positional-schemes-compare",
        "type": "recall",
        "track": "transformers",
        "concept": "Positional encoding",
        "title": "Learned, sinusoidal, RoPE, ALiBi, NoPE compared",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Compare learned absolute, sinusoidal, T5 relative bias, RoPE, ALiBi and NoPE: where position enters the computation, whether it is absolute or relative, and how each behaves beyond the training length.""",
        "answer": r"""**Learned absolute** (GPT-2, BERT): a table added to token embeddings. Simple, but capped at the trained maximum length, no extrapolation, and position is mixed into the residual stream.

**Sinusoidal** (Vaswani et al.): fixed sin/cos at geometric frequencies, added to embeddings. $PE_{p+k}$ is a linear function of $PE_p$ and $PE_p\cdot PE_q$ depends on $p-q$, but after addition and projection the logit mixes content and position terms, so relativity is approximate. Extrapolates poorly in practice.

**T5 relative bias:** a learned scalar per head per log-spaced distance bucket, added to logits. Relative and simple, but it needs a bias computation per pair, which complicates fused kernels.

**RoPE:** rotates $q, k$; the logit is exactly a function of content and offset. Dominant today (Llama, Qwen, DeepSeek). Fails to extrapolate unless frequencies are rescaled (PI/NTK/YaRN) or the base is raised.

**ALiBi:** no embeddings; adds $-m_h(i-j)$ to logits with geometric per-head slopes. Perplexity stays flat on longer inputs ("train short, test long"), but the linear penalty acts like a soft local window, so long-range retrieval is weak.

**NoPE:** no positional signal. A causal decoder can still infer position because the causal mask makes the attention distribution depend on the number of preceding tokens (for example, attending uniformly lets it count). Kazemnejad et al. 2023 found NoPE length-generalizes competitively at small scale. Some recent models interleave NoPE layers with RoPE layers.""",
        "key_points": [
            "learned absolute: added to embeddings, capped at trained length, no extrapolation",
            "sinusoidal: fixed geometric frequencies added to the input; offsets are linear maps but relativity is only approximate after projection",
            "T5: learned per-head scalar bias on bucketed relative distance",
            "RoPE: rotates q and k, logits depend exactly on relative offset; needs PI/NTK/YaRN to extend",
            "ALiBi: per-head linear distance penalty on logits; perplexity extrapolates but it behaves like a soft local window (weak long-range retrieval)",
            "NoPE: causal masking alone lets a decoder infer position",
        ],
    },
    {
        "id": "tf-permutation-equivariance",
        "type": "math",
        "track": "transformers",
        "concept": "Positional encoding",
        "title": "Self-attention without positions is permutation-equivariant",
        "difficulty": "easy",
        "priority": 2,
        "source": "https://web.stanford.edu/class/cs224n/assignments_w25/a4.pdf",
        "prompt": r"""Let $Z(X) = \mathrm{softmax}\big(XW_QW_K^\top X^\top/\sqrt d\big)\,XW_V$ (row-wise softmax, no mask, no positional information) for $X\in\mathbb{R}^{T\times d}$, and let $P$ be a $T\times T$ permutation matrix.

Show that $Z(PX) = P\,Z(X)$. What does this imply for a whole Transformer stack, what changes with a causal mask, and why do added position embeddings break the symmetry?""",
        "answer": r"""Write $S = XW_QW_K^\top X^\top/\sqrt d$. For input $PX$ the scores are $PX W_QW_K^\top X^\top P^\top/\sqrt d = PSP^\top$: rows and columns are permuted by the same $P$.

Row-wise softmax commutes with this. Permuting rows just reorders the rows, and permuting columns reorders entries within each row, which softmax follows. So $\mathrm{softmax}(PSP^\top) = P\,\mathrm{softmax}(S)\,P^\top = PAP^\top$. Then
$$Z(PX) = PAP^\top\,PXW_V = PA\,XW_V = P\,Z(X),$$
using $P^\top P = I$.

**Whole stack:** LayerNorm, the MLP and residual additions act on each token separately, so they are equivariant too. An unmasked encoder without positions treats its input as a bag of tokens ("dog bites man" and "man bites dog" give the same set of outputs), and any pooled output is invariant.

**Causal mask:** the output becomes $\mathrm{softmax}(S + M)$, and $PMP^\top \ne M$, so equivariance fails. Token $t$ sees exactly $t$ tokens, which is why a decoder without position embeddings (NoPE) can still infer position, e.g. from how diluted uniform attention is.

**Position embeddings:** the input becomes $PX + E$, not $P(X + E)$, because $E$ stays attached to slots, not tokens. Order then changes the output. This needs $E$ to differ across positions, which sinusoidal codes and learned tables provide. RoPE breaks the symmetry inside $q\cdot k$ instead.""",
        "key_points": [
            "for input PX the score matrix becomes P S P^T",
            "row-wise softmax commutes with a simultaneous row/column permutation: softmax(P S P^T) = P softmax(S) P^T",
            "Z(PX) = P A P^T P X W_V = P Z(X) because P^T P = I",
            "per-token parts (LayerNorm, MLP, residual) are also equivariant, so an unmasked stack without positions sees a bag of tokens",
            "a causal mask (P M P^T != M) or added position embeddings (PX + E != P(X + E)) break the symmetry",
        ],
        "links": [{"label": "CS224n W25 assignment 4", "url": "https://web.stanford.edu/class/cs224n/assignments_w25/a4.pdf"}],
    },
    # ------------------------------------------------------------------ Transformer block (concept)
    {
        "id": "tf-preln-vs-postln",
        "type": "recall",
        "track": "transformers",
        "concept": "Transformer block",
        "title": "Pre-LN vs Post-LN stability",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Compare Post-LN and Pre-LN transformers. Why does Post-LN need learning-rate warmup and struggle to train deep stacks, what does Pre-LN give up, and what newer normalization placements try to get both?""",
        "answer": r"""**Post-LN** (original): $x_{l+1} = \mathrm{LN}(x_l + F(x_l))$. **Pre-LN** (GPT-2 onward): $x_{l+1} = x_l + F(\mathrm{LN}(x_l))$, plus a final LN before the head.

**Gradient flow:** in Pre-LN the residual stream is an un-normalized sum, $x_L = x_0 + \sum_l F_l$, so $\partial x_L/\partial x_l = I + \ldots$ and the loss gradient reaches every layer through an identity path. In Post-LN every sum passes through a LayerNorm whose Jacobian rescales and projects, so there is no clean identity path. Xiong et al. 2020 show that at initialization Post-LN has large expected gradients for parameters near the output; with a large learning rate and no warmup, training diverges. Warmup is what keeps early Adam updates small enough. Liu et al. 2020 add that Post-LN depends heavily on the residual branches, which amplifies small parameter changes in deep stacks.

**Pre-LN trade-off:** trains without warmup (warmup is still used in practice), tolerates higher learning rates, scales deep. But the residual norm grows with depth, so each later layer's contribution is relatively smaller; deep layers drift toward identity and can often be pruned. When Post-LN does train, it often reaches slightly better final quality.

**Middle grounds:** DeepNorm (Post-LN with up-weighted residual $\mathrm{LN}(\alpha x + F(x))$ and down-scaled init, 1000-layer models); sandwich/peri-LN (normalize both input and output of each sublayer); OLMo 2 normalizes the sublayer *output*, $x + \mathrm{RMSNorm}(F(x))$; QK-norm inside attention. RMSNorm replaces LayerNorm for speed in most LLMs.""",
        "key_points": [
            "Post-LN: LN(x + F(x)); Pre-LN: x + F(LN(x)) with a final LN before the head",
            "Pre-LN keeps an un-normalized identity residual path so gradients reach all layers well-scaled",
            "Post-LN has large gradients near the output at initialization (Xiong et al. 2020), so it needs warmup and diverges at high LR or large depth",
            "Pre-LN cost: residual-stream norm grows with depth, so later layers contribute relatively less; Post-LN can reach slightly better quality when it trains",
            "fixes: DeepNorm (up-weighted residual + scaled init), sandwich/peri-LN, normalizing sublayer outputs (OLMo 2), QK-norm",
        ],
        "links": [{"label": "On Layer Normalization in the Transformer Architecture", "url": "https://arxiv.org/abs/2002.04745"}],
    },
    {
        "id": "tf-qknorm-softcap",
        "type": "recall",
        "track": "transformers",
        "concept": "Transformer block",
        "title": "QK-norm and logit soft-capping",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""What failure mode do QK-norm and logit soft-capping address? Give the formulas, where each has been used, and a practical downside of soft-capping.""",
        "answer": r"""**Failure mode:** attention logits $q\cdot k/\sqrt{d}$ can grow without bound as $\|W_Q\|, \|W_K\|$ grow. Huge logits make attention near one-hot (entropy collapse), gradients through softmax become spiky, and training shows loss spikes or divergence. Dehghani et al. saw this in ViT-22B; Wortsman et al. 2023 reproduced it in small models at high learning rate and showed QK-norm removes it. A second instability is output-logit divergence at the LM head.

**QK-norm:** apply LayerNorm or RMSNorm (with a learned gain) to $q$ and $k$ per head before the dot product, so logits are bounded by the gains and $d$. Used in ViT-22B, Chameleon, OLMo 2, Qwen3, Gemma 3. It makes higher learning rates usable.

**Soft-capping:** $z \leftarrow c\tanh(z/c)$, a smooth clamp to $(-c, c)$ that is near-identity for small $z$. Gemma 2 caps attention logits at $c = 50$ and final LM logits at $c = 30$.

**Downside:** a tanh inside the attention softmax does not fit standard fused kernels (FlashAttention needed special support), and it can interfere with sharp attention. Gemma 3 replaced attention soft-capping with QK-norm.

**Related:** z-loss $\lambda\log^2 Z$ on the output softmax (PaLM, $\lambda = 10^{-4}$) keeps the normalizer near 1 and controls output-logit drift; router z-loss does the same for MoE routers.""",
        "key_points": [
            "unbounded growth of attention logits gives entropy collapse (near one-hot attention) and loss spikes",
            "QK-norm: normalize q and k per head (LayerNorm/RMSNorm with learned gain) before the dot product, bounding logits",
            "soft-capping: z -> c*tanh(z/c); Gemma 2 uses c=50 for attention logits and c=30 for final logits",
            "soft-capping complicates fused attention kernels; Gemma 3 replaced it with QK-norm",
            "z-loss on log Z is the complementary fix for output-logit divergence",
        ],
        "links": [{"label": "Small-scale proxies for large-scale instabilities", "url": "https://arxiv.org/abs/2309.14322"}],
    },
    {
        "id": "tf-tied-embeddings",
        "type": "recall",
        "track": "transformers",
        "concept": "Transformer block",
        "title": "Tied input/output embeddings",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""What is weight tying between the token embedding and the LM head? Give the pros and cons, and say which kinds of models tie versus untie today.""",
        "answer": r"""Tying uses one matrix $E \in \mathbb{R}^{V\times d}$ both to look up input embeddings and to produce logits $hE^\top$ (Press & Wolf 2017, Inan et al. 2017).

**Pros**
- Saves $Vd$ parameters: 38.6M of GPT-2 small's 124M (31%); with a 256k vocabulary even more.
- Every row of $E$ gets a dense gradient through the output softmax at every step, so rare tokens' input embeddings are trained even when the tokens seldom appear as inputs.
- Acts as a regularizer for small models and data.

**Cons**
- Forces one geometry for "what this token means as input" and "which contexts predict this token as output".
- The direct path $E\,E^\top$ (embed then unembed, ignoring layers) is symmetric, but bigram statistics are not ($P(b\mid a) \ne P(a\mid b)$). An untied $W_U W_E$ can store bigrams directly; a tied model must use its layers to break the symmetry, and has a built-in bias toward predicting the current token again.
- Under μP the input and output embeddings need different multipliers, which is awkward when tied.

**In practice:** for large models the saving is negligible and untied is usually slightly better (Llama 2/3 at 7B+ untie). Small models (Llama 3.2 1B/3B) and models with huge vocabularies (Gemma) tie. GPT-2 ties.""",
        "key_points": [
            "tying uses one matrix E for the input lookup and the output logits h E^T",
            "saves V*d parameters, a large share for small models or huge vocabularies (~31% of GPT-2 small)",
            "every row of E gets dense gradient from the output softmax, helping rare tokens",
            "cost: one geometry for input and output roles; the direct embed-unembed path is symmetric, which cannot represent asymmetric bigram statistics",
            "large models usually untie (Llama 7B+); small and huge-vocab models often tie (GPT-2, Gemma, Llama 3.2 1B/3B)",
        ],
    },
    {
        "id": "tf-swiglu-why",
        "type": "recall",
        "track": "transformers",
        "concept": "Transformer block",
        "title": "Why SwiGLU FFNs?",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Why do most modern LLMs use a SwiGLU feed-forward layer instead of a GELU MLP? Why is the hidden width typically about $\tfrac83 d$ instead of $4d$?""",
        "answer": r"""SwiGLU (Shazeer 2020, "GLU Variants Improve Transformer"): $\mathrm{FFN}(x) = (\mathrm{SiLU}(xW_1)\odot xW_3)W_2$.

**Why it helps:** the output is a product of two learned projections of $x$, one passed through a smooth nonlinearity. That multiplicative gate gives second-order interactions ("feature $a$ matters only when feature $b$ is present") that a single elementwise activation of one projection does not express as cheaply. Empirically, GEGLU and SwiGLU gave the lowest perplexity at equal parameters and FLOPs in Shazeer's comparison and in later LLM ablations. Shazeer offered no theory: he attributed the success to "divine benevolence". SiLU $z\sigma(z)$ is smooth and non-monotone near 0, with nonzero gradient for negative inputs, so no dead units.

**Width:** three matrices instead of two. To keep parameters and FLOPs equal to a $4d$ MLP ($2\cdot 4d^2 = 8d^2$), set $3df = 8d^2$, so $f = \tfrac83 d$. Llama-7B: $\tfrac83\cdot 4096 \approx 10923$, rounded to a multiple of 256: $11008$.

**Practical:** $W_1$ and $W_3$ are fused into one matmul. Gated FFNs are also where very large activation outliers appear, which matters for quantization.""",
        "key_points": [
            "SwiGLU: (SiLU(x W1) * x W3) W2, a multiplicative gate between two linear projections",
            "the gate gives multiplicative (second-order) feature interactions; consistently lower perplexity at equal compute (Shazeer 2020)",
            "three weight matrices, so hidden width f = 8d/3 keeps parameters equal to a 4d two-matrix MLP (Llama-7B: 11008 for d=4096)",
            "SiLU is smooth with nonzero gradient for negative inputs (no dead units like ReLU)",
        ],
        "links": [{"label": "GLU Variants Improve Transformer", "url": "https://arxiv.org/abs/2002.05202"}],
    },
    {
        "id": "tf-modern-block",
        "type": "recall",
        "track": "transformers",
        "concept": "Transformer block",
        "title": "From the GPT-2 block to a modern LLM block",
        "difficulty": "medium",
        "priority": 3,
        "source": "https://www.techinterview.org/post/3233476952/transformer-questions-past-the-diagram/",
        "prompt": r"""List the changes between a GPT-2 decoder block and the block of a modern open LLM (Llama 3, Qwen3, DeepSeek-V3 style), and give the reason each was adopted.""",
        "answer": r"""**Normalization:** post-LN (original) or pre-LayerNorm (GPT-2) became pre-norm **RMSNorm** plus a final norm. Pre-norm keeps an identity residual path, so deep stacks train without fragile warmup. RMSNorm drops mean-centering and bias: cheaper, same quality. Several models add **QK-norm** (OLMo 2, Qwen3, Gemma 3) against attention-logit growth, and some put norms after sublayers too (OLMo 2, Gemma 3).

**Positions:** a learned absolute table added at the input became **RoPE** on $q, k$ in every layer. It is relative, keeps position out of the residual stream, and extends by raising the base or YaRN (Llama 3: base 500k).

**Attention:** MHA became **GQA**, or **MLA** in DeepSeek, to shrink the KV cache that dominates decode cost. Some models interleave sliding-window layers (Gemma, gpt-oss).

**FFN:** a $4d$ GELU MLP became **SwiGLU** with about $\frac83 d$ hidden (often wider). Many frontier models use **MoE** FFNs with fine-grained and shared experts (DeepSeek-V3, Qwen3-MoE, Llama 4), for more parameters at the same FLOPs.

**Other:** linear biases removed (a few keep attention biases, e.g. Qwen2's QKV bias), no dropout in single-epoch pretraining, untied embeddings at scale, vocabularies of 128k-150k+, and z-loss or logit soft-capping for stability.

**Theme:** stability at scale (pre-norm, RMSNorm, QK-norm, no biases), quality per FLOP (SwiGLU, MoE), inference memory (GQA/MLA, local layers) and long context (RoPE).""",
        "key_points": [
            "pre-norm RMSNorm (plus final norm) replaces post-LN/LayerNorm: identity residual path, cheaper norm; QK-norm added in several recent models",
            "RoPE on q and k in every layer replaces learned/absolute position embeddings at the input",
            "GQA (or MLA) replaces MHA to shrink the KV cache; some models interleave sliding-window layers",
            "SwiGLU FFN with about 8/3 d hidden replaces the 4d GELU MLP; MoE FFNs in many frontier open models",
            "no linear biases, no dropout, untied embeddings and larger vocabularies at scale",
        ],
        "links": [{"label": "The Big LLM Architecture Comparison", "url": "https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison"}],
    },
    # ------------------------------------------------------------------ MoE (concept)
    {
        "id": "tf-moe-collapse-capacity",
        "type": "recall",
        "track": "transformers",
        "concept": "Mixture of Experts",
        "title": "MoE expert collapse, capacity factor, routing stability",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""In a token-choice top-k MoE layer, what is expert collapse and why does it happen? How do the auxiliary load-balancing loss, the capacity factor and the router z-loss address problems in routing? Name alternatives to the auxiliary loss.""",
        "answer": r"""**Collapse:** the router $g = \mathrm{softmax}(xW_g)$ sends each token to its top-$k$ experts. There is a rich-get-richer loop: experts that receive more tokens get more gradient, get better, and are chosen even more. A few experts end up processing most tokens while the rest starve, wasting parameters. Imbalance also hurts systems: with expert parallelism the most loaded device sets the step time.

**Auxiliary loss** (Switch): $\alpha E\sum_i f_iP_i$, with $f_i$ the fraction of tokens dispatched to expert $i$ (hard count, no gradient) and $P_i$ the mean router probability (differentiable). It equals $\alpha$ under uniform routing; $\alpha \approx 10^{-2}$. Too large an $\alpha$ hurts quality.

**Capacity factor:** each expert processes at most $C = \mathrm{cf}\cdot kT/E$ tokens per batch. Overflow tokens are dropped from that layer and pass through the residual connection. $\mathrm{cf}\approx 1.0$-$1.25$ in training trades padding compute and memory (static shapes) against dropped tokens.

**Router z-loss** (ST-MoE): $\frac1T\sum_t(\log\sum_j e^{z_{tj}})^2$ keeps router logits small, which avoids round-off instability in bf16 and improves training stability.

**Alternatives:**
- Expert-choice routing: each expert picks its top tokens, giving perfect balance. But a token can get zero or many experts, and choices depend on other tokens in the batch, which is problematic for causal decoding.
- DeepSeek-V3 aux-loss-free balancing: a per-expert bias added to the affinity only for top-k *selection*, nudged by $\pm\gamma$ each step according to load, plus a tiny sequence-level auxiliary loss.
- Dropless MoE (MegaBlocks, block-sparse kernels) removes capacity limits and token dropping.
- Fine-grained experts plus always-on shared experts (DeepSeekMoE) reduce redundancy between experts.""",
        "key_points": [
            "collapse: rich-get-richer routing feedback concentrates tokens on a few experts, starving others; imbalance also slows expert-parallel steps",
            "Switch aux loss alpha*E*sum_i f_i P_i (f = dispatch fraction without gradient, P = mean router probability), minimized by uniform routing",
            "capacity factor caps tokens per expert at cf*k*T/E; overflow tokens are dropped and pass through the residual",
            "router z-loss penalizes the squared log-sum-exp of router logits for numerical stability",
            "alternatives: expert-choice routing, DeepSeek-V3 aux-loss-free bias adjustment, dropless MoE (MegaBlocks)",
        ],
        "links": [{"label": "Switch Transformers", "url": "https://arxiv.org/abs/2101.03961"}],
    },
    {
        "id": "tf-mixtral-active-params",
        "type": "puzzle",
        "track": "transformers",
        "concept": "Mixture of Experts",
        "title": "Active parameters of a Mixtral-style MoE",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""A decoder has 32 layers, $d = 4096$, attention with 32 query heads and 8 KV heads of dimension 128 (no biases), and in every layer 8 SwiGLU experts with hidden size 14336 (three $d\times f$ matrices per expert), top-2 routing, a $d\times 8$ router, and 2 RMSNorm gains per layer plus a final one. Vocabulary 32000, untied input embedding and LM head.

How many parameters are **active per token**, in billions, to one decimal? Count attention, the 2 selected experts, router, norms, and the full embedding and LM-head matrices.""",
        "final_answer": "12.9",
        "accept": ["12.9", "12.88"],
        "answer_tol": 0.06,
        "answer": r"""Per layer:
- Attention: $W_Q, W_O$: $2\cdot 4096^2 = 33{,}554{,}432$; $W_K, W_V$: $2\cdot 4096\cdot 1024 = 8{,}388{,}608$. Total $41{,}943{,}040$.
- One expert: $3\cdot 4096\cdot 14336 = 176{,}160{,}768$; two active: $352{,}321{,}536$.
- Router $32{,}768$; norms $8{,}192$.

Active per layer $= 394{,}305{,}536$; times 32 $= 12{,}617{,}777{,}152$. Add embedding + head $2\cdot 32000\cdot 4096 = 262{,}144{,}000$ and the final norm $4096$: $\approx 12.88$B active.

**Total** parameters use all 8 experts: $32\cdot(41.9\text{M} + 8\cdot176.2\text{M} + \ldots) + 0.26\text{B} \approx 46.7$B. These match Mixtral 8x7B's reported 46.7B total and 12.9B active. So "8x7B" is not 56B: attention and embeddings are shared. Inference FLOPs scale with active params (about $2\times 12.9$B per token), but memory must hold all 46.7B.""",
    },
    {
        "id": "tf-moe-vs-dense",
        "type": "recall",
        "track": "transformers",
        "concept": "Mixture of Experts",
        "title": "Total vs active parameters: when MoE beats dense",
        "difficulty": "medium",
        "priority": 3,
        "source": "https://www.techinterview.org/post/3233477294/mixture-of-experts-moe-interview-questions/",
        "prompt": r"""DeepSeek-V3 has 671B total and 37B active parameters per token. What does each number determine for training and serving? When does an MoE beat a dense model, which design choices matter (expert count and size, shared experts, placement), and what systems costs come with it?""",
        "answer": r"""**Active parameters** set FLOPs per token: about $6N_{active}$ per training token and $2N_{active}$ per generated token. **Total parameters** set memory: every expert must be resident (671B in FP8 is about 671 GB, so many GPUs even though per-token compute is that of a 37B dense model).

**Where MoE wins:** at a fixed training-compute budget it buys capacity (knowledge, lower loss) without more FLOPs. Switch reported up to 7x faster pretraining than a FLOP-matched dense T5; MoE models beat dense models with the same active parameters. Dense wins when memory is the binding constraint (a single GPU, edge devices) or for simplicity of fine-tuning.

**Serving subtlety:** at batch 1, decode reads only the active experts' weights, so it is fast. At large batch nearly every expert is hit each step, weight traffic approaches the total parameter count, and the MoE advantage shrinks to the FLOP side.

**Design:**
- fine-grained experts with larger top-$k$ (DeepSeek-V3: 256 routed, 8 active, plus 1 shared) for more expert combinations;
- shared experts absorb common knowledge so routed experts specialize;
- the first few layers dense (DeepSeek-V3: 3), or dense and MoE layers alternating (Llama 4).

**Systems:** expert parallelism needs two all-to-all exchanges (dispatch and combine) per MoE layer, which are bursty and data-dependent. Load imbalance makes stragglers, which drives balancing losses, capacity limits and node-limited routing. Also router instability and harder fine-tuning; upcycling initializes experts from a dense checkpoint.""",
        "key_points": [
            "active parameters set FLOPs per token (about 6 N_active per training token, 2 N_active per generated token); total parameters set memory footprint",
            "MoE gives more capacity at the same FLOPs, so lower loss than a dense model with equal active parameters, at the cost of much more memory",
            "at large serving batch nearly all experts are touched, so weight traffic approaches total parameters and the decode advantage shrinks; dense wins when memory-bound",
            "fine-grained experts with higher top-k plus always-on shared experts (DeepSeek-V3: 256 routed, 8 active + 1 shared), dense early layers",
            "expert parallelism needs all-to-all dispatch/combine every MoE layer; imbalance causes stragglers",
        ],
        "links": [{"label": "DeepSeek-V3 Technical Report", "url": "https://arxiv.org/abs/2412.19437"},
                  {"label": "DeepSeekMoE", "url": "https://arxiv.org/abs/2401.06066"}],
    },
    # ------------------------------------------------------------------ Linear attention & SSMs (concept)
    {
        "id": "tf-invent-linear-attention",
        "type": "intuition",
        "track": "transformers",
        "concept": "Linear attention",
        "title": "Invent linear attention",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Causal softmax attention costs $O(n^2 d)$ to train and its KV cache grows linearly with context, so each decoding step costs $O(nd)$. Propose a modification that makes training $O(nd^2)$ and decoding $O(d^2)$ per step with constant memory. Hint: what stops you from computing $Q(K^\top V)$ instead of $(QK^\top)V$? What do you lose?""",
        "answer": r"""The softmax applies a nonlinearity to each $q_i\cdot k_j$ and normalizes across $j$, so the $n\times n$ matrix must exist and matrix multiplication cannot be reassociated. Replace $\exp(q\cdot k)$ by a kernel with a finite feature map, $\mathrm{sim}(q,k) = \phi(q)\phi(k)^\top$ (e.g. $\phi = \mathrm{elu}+1$, random features as in Performer, or identity). Then

$$o_t = \frac{\phi(q_t)\sum_{s\le t}\phi(k_s)^\top v_s}{\phi(q_t)\sum_{s\le t}\phi(k_s)^\top},$$

and the sums are running states: $S_t = S_{t-1} + \phi(k_t)^\top v_t \in \mathbb{R}^{d\times d}$, $z_t = z_{t-1}+\phi(k_t)$. This is an RNN with a matrix-valued hidden state, a "fast weight" memory written by outer products (Katharopoulos et al. 2020; Schmidhuber's fast weight programmers). Training is $O(nd^2)$ (or chunkwise parallel on tensor cores); decoding is $O(d^2)$ per token with constant memory.

**What you lose**
- Fixed state size: about $d_k$ orthogonal keys can be stored without interference, so associative recall and copying degrade with context length.
- No forgetting: $S$ only accumulates. This motivates decay and gating (RetNet, GLA, Mamba-2) and the delta rule (DeltaNet).
- Feature-map attention is low-rank and less sharp than softmax ("attention dilution"); the normalizer can be unstable, so modern variants drop it and normalize outputs instead.""",
        "key_points": [
            "softmax blocks reassociation; replace exp(q.k) by a feature-map kernel phi(q).phi(k)",
            "compute phi(Q)(phi(K)^T V) instead of (phi(Q) phi(K)^T) V, giving O(n d^2) instead of O(n^2 d)",
            "causal version is an RNN with matrix state S_t = S_(t-1) + phi(k_t)^T v_t (plus normalizer z_t): O(d^2) per decode step, constant memory",
            "costs: fixed-size state limits associative recall; no forgetting; less sharp attention; motivates gating and the delta rule",
        ],
        "links": [{"label": "Transformers are RNNs", "url": "https://arxiv.org/abs/2006.16236"}],
    },
    {
        "id": "tf-invent-gla-gating",
        "type": "intuition",
        "track": "transformers",
        "concept": "Linear attention",
        "title": "Invent gated linear attention",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Vanilla linear attention $S_t = S_{t-1} + k_t^\top v_t$ never forgets, and on language modelling it trails softmax attention. Propose a fix inspired by LSTMs/GRUs that still allows chunkwise-parallel (matmul-based) training. What is the most expressive gate you can afford, and where do RetNet, Mamba-2 and GLA sit?""",
        "answer": r"""Add a **forget gate** on the matrix state: $S_t = G_t\odot S_{t-1} + k_t^\top v_t$. Options, in increasing expressiveness:
- **RetNet:** a constant scalar decay $\gamma$ per head (fixed, data-independent).
- **Mamba-2 / SSD:** a data-dependent scalar $\gamma_t$ per head.
- **GLA:** a data-dependent per-key-dimension gate $\alpha_t \in (0,1)^{d_k}$: $S_t = \mathrm{diag}(\alpha_t)S_{t-1} + k_t^\top v_t$, i.e. $G_t = \alpha_t^\top\mathbf{1}$.

Data dependence is what made gated RNNs (LSTM, GRU) work: the model decides when to erase (sentence boundary, topic change). The gate must keep a structure where cumulative products factor. With $b_t = \prod_{s\le t}\alpha_s$,

$$o_t = \sum_{s\le t}\big((q_t\odot b_t)\cdot(k_s/b_s)\big)\,v_s,$$

so inside a chunk it is ordinary linear attention on rescaled $\tilde q, \tilde k$, computed with matmuls. In practice this is done relative to the chunk start or in log space, since $1/b_s$ overflows; GLA adds secondary chunking. A full data-dependent $d\times d$ transition would break this structure. The cheap structured alternative is identity plus low rank, which is the delta rule.

GLA's gate is $\alpha_t = \sigma(x_tW_{\alpha_1}W_{\alpha_2} + b)^{1/\tau}$ with low-rank $W_\alpha$ and $\tau = 16$, pushing $\alpha$ toward 1 (slow forgetting). GLA is competitive with Mamba and Transformer++ at ~1.3B and extrapolates in length better. Recall-heavy tasks remain limited by the fixed state, which leads to DeltaNet and hybrids.""",
        "key_points": [
            "add a forget gate on the matrix state: S_t = G_t * S_(t-1) + k_t^T v_t",
            "spectrum: constant scalar decay (RetNet), data-dependent scalar (Mamba-2), data-dependent per-key-dimension diagonal (GLA)",
            "gates must be diagonal/outer-product structured so cumulative products factor (q*b_t, k/b_s) and chunkwise matmul training still works",
            "GLA gate: sigmoid of a low-rank projection of x_t raised to 1/tau (tau=16), biasing toward retention",
            "data-dependent forgetting is what made LSTM/GRU work; recall is still bounded by state size",
        ],
        "links": [{"label": "Gated Linear Attention (Yang et al.)", "url": "https://arxiv.org/abs/2312.06635"}],
    },
    {
        "id": "tf-invent-delta-rule",
        "type": "intuition",
        "track": "transformers",
        "concept": "Linear attention",
        "title": "Invent the delta rule for linear attention",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""In linear attention $S = \sum_t k_t^\top v_t$, reading with key $k_j$ returns exactly $v_j$ only if keys are orthonormal; otherwise retrieval is polluted by other values, and writing the same key twice adds the values instead of replacing them. Propose an update rule that fixes this, interpret it as an optimization step, say what constrains the keys, and explain how it can still be trained in parallel.""",
        "answer": r"""Before writing, **read** what memory currently returns for the key, $\hat v_t = k_tS_{t-1}$, and write only the **error**, scaled by a learned strength $\beta_t\in(0,1)$:

$$S_t = S_{t-1} + \beta_t k_t^\top(v_t - k_tS_{t-1}) = (I - \beta_tk_t^\top k_t)S_{t-1} + \beta_tk_t^\top v_t.$$

This is the Widrow-Hoff delta rule (DeltaNet: Schlag et al. 2021; parallel training: Yang et al. 2024). With $\|k_t\| = 1$, $\beta_t = 1$, the old value under $k_t$ is erased and replaced exactly.

**Optimization view:** it is one SGD step with learning rate $\beta_t$ on the online regression loss $\tfrac12\|k_tS - v_t\|^2$ (gradient $k_t^\top(k_tS - v_t)$). Plain linear attention is a step on $-\langle k_tS, v_t\rangle$, a linear loss with no minimum, so it only accumulates. TTT generalizes this to other losses and to nonlinear inner models.

**Keys:** the transition $I - \beta k^\top k$ is a generalized Householder matrix with eigenvalue $1-\beta\|k\|^2$ along $k$. Keys are L2-normalized and $\beta = \sigma(\cdot)$ for stability. Allowing $\beta\in(0,2)$ gives negative eigenvalues, which enables state tracking such as parity.

**Parallel training:** the update is not a simple sum, because the pseudo-value $v_t - k_tS_{t-1}$ depends on the state. But a product of identity-plus-rank-1 transitions has a WY form $I - \sum_i k_i^\top w_i$. The UT transform obtains the $w_i$ with a triangular solve expressed in matmuls, giving a chunkwise-parallel algorithm close to GLA's speed. Gated DeltaNet adds a decay $\alpha_t$ for fast forgetting. DeltaNet is near-perfect on MQAR, where linear attention fails.""",
        "key_points": [
            "read the current prediction k_t S_(t-1) and write only the error: S_t = S_(t-1) + beta_t k_t^T (v_t - k_t S_(t-1))",
            "it is one SGD step (lr beta_t) on 0.5*||k_t S - v_t||^2; linear attention is a step on an unbounded linear loss",
            "transition I - beta k^T k is a generalized Householder; keys are L2-normalized for stability; beta=1 with a unit key overwrites exactly",
            "chunkwise parallel training via the WY representation (product of rank-1 updates = I - sum k_i^T w_i) and the UT transform",
            "extensions: Gated DeltaNet (decay), beta in (0,2) for negative eigenvalues/state tracking, TTT as general online learning",
        ],
        "links": [{"label": "Parallelizing Linear Transformers with the Delta Rule", "url": "https://arxiv.org/abs/2406.06484"}],
    },
    {
        "id": "tf-mamba-vs-linear-vs-ttt",
        "type": "recall",
        "track": "transformers",
        "concept": "SSMs & hybrids",
        "title": "Mamba vs gated linear attention vs TTT",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Compare Mamba (selective SSM), gated linear attention and TTT layers as alternatives to quadratic attention. For each: what is the state, how is it updated, what makes it "selective", and how is it trained efficiently on GPUs? What limitation do they share?""",
        "answer": r"""All three are RNNs with a **fixed-size state** updated once per token, giving $O(1)$ memory per decoding step. They differ in the state and the update rule.

**Mamba (S6):** each channel has a diagonal SSM $h_t = \bar A_t h_{t-1} + \bar B_t x_t$, $y_t = C_th_t$, with state size $N = 16$ per channel (state $d\times N$). *Selectivity:* $\Delta_t, B_t, C_t$ are functions of $x_t$, and $\bar A_t = \exp(\Delta_tA)$. A large $\Delta$ resets the state and focuses on the current input; a small $\Delta$ ignores the input. Training uses a hardware-aware parallel associative scan that keeps the expanded state in SRAM, never in HBM. **Mamba-2 (SSD)** restricts $A$ to a scalar times identity per head, which is exactly linear attention with a data-dependent scalar decay. That allows chunkwise matmul training and much larger states (64-256).

**Gated linear attention:** a matrix state $S\in\mathbb{R}^{d_k\times d_v}$ written with outer products $k_t^\top v_t$, with a data-dependent decay (GLA: per-key-dimension $\alpha_t$; RetNet: constant). Variants with the delta rule use $S_t = (I-\beta k^\top k)S_{t-1}+\beta k^\top v$. Training is chunkwise parallel: states are passed between chunks and each chunk uses a masked quadratic matmul.

**TTT** (Sun et al. 2024): the state is the **weights** $W$ of an inner model $f$ (linear or MLP). The update is a gradient step on a self-supervised loss $\|f(\theta_Kx_t;W) - \theta_Vx_t\|^2$, and the output is $f(\theta_Qx_t;W)$. TTT-Linear with plain GD is essentially the delta rule. Efficiency comes from mini-batch TTT (one inner step per 16 tokens) and a "dual form" expressed in matmuls.

**Unifying view:** each update is a step of an online learner (Hebbian/linear loss, then MSE/delta, then a nonlinear model), with gating acting as weight decay.

**Shared limit:** a fixed state cannot do exact retrieval from arbitrarily long context (MQAR, copying), so the best models are hybrids with a few attention layers (Jamba, Samba).""",
        "key_points": [
            "all are RNNs with a fixed-size state, differing in state form and update rule",
            "Mamba: per-channel diagonal SSM with input-dependent Delta, B, C (selectivity); hardware-aware parallel scan keeping state in SRAM",
            "Mamba-2/SSD: scalar decay per head equals gated linear attention with a scalar gate; chunkwise matmul training with larger states",
            "linear attention: matrix state built from outer products k^T v, with gates (GLA) or delta-rule updates; chunkwise parallel training",
            "TTT: the state is the weights of an inner model updated by a gradient step on a self-supervised loss; TTT-Linear is close to the delta rule; mini-batch TTT + dual form for speed",
            "a fixed state limits exact long-range recall, so hybrids with a few attention layers are used",
        ],
        "links": [{"label": "Mamba", "url": "https://arxiv.org/abs/2312.00752"},
                  {"label": "Mamba-2 (SSD)", "url": "https://arxiv.org/abs/2405.21060"},
                  {"label": "TTT layers", "url": "https://arxiv.org/abs/2407.04620"}],
    },
    {
        "id": "tf-chunkwise-parallel",
        "type": "recall",
        "track": "transformers",
        "concept": "Linear attention",
        "title": "Chunkwise-parallel training of linear attention",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Causal linear attention has a parallel (quadratic) form and a recurrent form. Why is neither ideal for GPU training, and how does the chunkwise-parallel form fix it? Give its cost and how gates are handled.""",
        "answer": r"""**Parallel form** $O = (QK^\top\odot M)V$: uses tensor cores, but it is $O(n^2d)$ again, which defeats the purpose at long $n$.

**Recurrent form** $S_t = S_{t-1} + k_t^\top v_t$, $o_t = q_tS_t$: $O(nd^2)$ FLOPs, but it is sequential over $n$, built from outer products and matrix-vector products that do not use tensor cores (an order of magnitude lower throughput than matmuls). Storing every $S_t$ for the backward pass costs $O(nd^2)$ memory.

**Chunkwise form:** split the sequence into chunks of size $C$ and carry the state only at chunk boundaries. With $S_{[i]}$ the state before chunk $i$:

$$S_{[i+1]} = S_{[i]} + K_{[i]}^\top V_{[i]},\qquad O_{[i]} = \underbrace{Q_{[i]}S_{[i]}}_{\text{inter-chunk}} + \underbrace{(Q_{[i]}K_{[i]}^\top\odot M)V_{[i]}}_{\text{intra-chunk}}.$$

Everything is a matmul. Cost: $O(nCd + nd^2)$ FLOPs, only $n/C$ sequential steps, and states stored only at boundaries ($n/C$ matrices). $C = n$ recovers the parallel form and $C = 1$ the recurrent form; $C\approx 64$ to 256 is typical.

**Gates:** with a decay $\alpha_t$, use cumulative products within the chunk to rescale $q$ and $k$ (computed relative to the chunk start or in log space for stability; GLA adds secondary chunking for the per-dimension gate). The state is decayed by the chunk's total product. FlashLinearAttention (the FLA library) also chooses between materializing chunk states in HBM and recomputing them, trading memory for IO.""",
        "key_points": [
            "parallel form is O(n^2 d) again; recurrent form is O(n d^2) but sequential, not tensor-core friendly, and memory-heavy if every state is stored",
            "chunkwise: carry state only between chunks of size C: S_[i+1] = S_[i] + K_[i]^T V_[i]",
            "chunk output = inter-chunk Q_[i] S_[i] + intra-chunk masked (Q K^T * M) V, all matmuls",
            "cost O(n C d + n d^2) with n/C sequential steps and boundary states only",
            "gates handled with cumulative decay products inside chunks (log space / secondary chunking)",
        ],
        "links": [{"label": "Gated Linear Attention (Yang et al.)", "url": "https://arxiv.org/abs/2312.06635"}],
    },
    {
        "id": "tf-ssd-duality",
        "type": "math",
        "track": "transformers",
        "concept": "SSMs & hybrids",
        "title": "State-space duality: a scalar-decay SSM is masked attention",
        "difficulty": "hard",
        "priority": 2,
        "source": "https://tridao.me/blog/2024/mamba2-part1-model/",
        "prompt": r"""Consider a single-channel SSM with a scalar, input-dependent decay:
$$h_t = a_t h_{t-1} + B_t x_t,\qquad y_t = C_t^\top h_t,$$
with $h_t, B_t, C_t\in\mathbb{R}^N$, $a_t\in(0,1)$, $x_t\in\mathbb{R}$, $h_0 = 0$, $t = 1..T$.

Unroll the recurrence and write $y = Mx$ for a $T\times T$ matrix $M$. Show that $M$ is a masked attention matrix: identify Q, K, V and the mask. What do you get when all $a_t = 1$? Compare the cost of the recurrent and quadratic forms, and say how Mamba-2 combines them.""",
        "answer": r"""Unrolling, $h_t = \sum_{s\le t}\big(\prod_{r=s+1}^{t}a_r\big)B_sx_s$, so
$$y_t = \sum_{s\le t}\big(C_t^\top B_s\big)\Big(\prod_{r=s+1}^{t}a_r\Big)x_s.$$
Hence $M = L\circ(CB^\top)$ with $L_{ts} = a_{s+1}\cdots a_t$ for $s\le t$ (1 on the diagonal) and 0 above it.

This is attention without a softmax: $Q = C$, $K = B$, $V = x$, and the causal mask is replaced by a data-dependent decay mask $L$. $L$ is 1-semiseparable: with cumulative products $\alpha_t$, $L_{ts} = \alpha_t/\alpha_s$, so every block below the diagonal has rank 1.

**Special cases:** $a_t = 1$ gives the plain causal mask, i.e. causal linear attention $(L\circ QK^\top)V$. A constant $a_t = \gamma$ gives RetNet's $\gamma^{t-s}$ decay.

**Costs:** the recurrence is $O(TN)$ per channel but sequential and matrix-vector bound. The quadratic form is $O(T^2N)$ but pure matmuls on tensor cores.

**Mamba-2 (SSD):** split the sequence into chunks. Inside a chunk use the quadratic masked form; between chunks pass the $N\times P$ state recurrently (the same chunkwise algorithm as linear attention). This needs $A_t$ to be a scalar times the identity (Mamba-1 has a diagonal $A$, which breaks the matmul form), and it allows larger states ($N$ = 64-256 vs 16). Compute $L$ with segment sums of $\log a$ rather than dividing tiny cumulative products.""",
        "key_points": [
            "unrolled: y_t = sum_{s<=t} (C_t·B_s)(a_{s+1}···a_t) x_s",
            "matrix form y = (L ∘ C B^T) x with L_ts = a_{s+1}···a_t for s <= t, 0 above the diagonal",
            "this is softmax-free masked attention with Q = C, K = B, V = x and a data-dependent (1-semiseparable) decay mask",
            "a_t = 1 gives causal linear attention; constant a gives RetNet-style decay",
            "recurrence O(TN) sequential vs quadratic O(T^2 N) matmuls; SSD chunks them (quadratic within chunks, state passing between), which needs scalar-times-identity A",
        ],
        "links": [{"label": "Mamba-2 (SSD)", "url": "https://arxiv.org/abs/2405.21060"},
                  {"label": "State Space Duality (blog)", "url": "https://tridao.me/blog/2024/mamba2-part1-model/"}],
    },
    {
        "id": "tf-recall-state-bottleneck",
        "type": "recall",
        "track": "transformers",
        "concept": "SSMs & hybrids",
        "title": "Why recurrent models lag on associative recall",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Why do linear-attention and SSM models lag Transformers on associative recall and in-context retrieval (MQAR, phonebook lookup, copying), even when their perplexity is close? What fixes exist?""",
        "answer": r"""A softmax Transformer's "state" is its KV cache, which **grows with context**: any earlier token stays available and a sharp softmax match can retrieve it exactly. A recurrent model must compress the whole prefix into a **fixed-size** state ($d_k\times d_v$ per head for linear attention, $d\times N$ for Mamba).

**Capacity:** storing pairs as $\sum_i k_i^\top v_i$ in a $d_k$-dimensional key space allows at most $d_k$ orthogonal keys without interference. Beyond that, reading key $k_j$ returns $v_j$ plus crosstalk $\sum_{i\ne j}(k_j\cdot k_i)v_i$, and errors grow with the number of stored pairs. **Evidence:** Zoology (Arora et al.) shows MQAR accuracy of gated-convolution and recurrent models depends on model and state dimension, while attention solves it at small width; most of the perplexity gap to attention was associative recall. Jelassi et al. 2024 ("Repeat After Me") prove that copying a length-$n$ string needs a state that grows with $n$, and show Transformers beat SSMs at copying.

**Why perplexity hides it:** most next-token prediction is local or statistical. The recall-heavy tokens are a small fraction of the loss but matter a lot for in-context learning, retrieval and long documents.

**Fixes**
- Bigger states (state expansion; Mamba-2 grows $N$ from 16 to 64-256).
- Better update rules: the delta rule overwrites instead of accumulating (DeltaNet is near-perfect on MQAR).
- Hybrids: a few global attention layers (Jamba uses one attention layer per eight; the DeltaNet paper's hybrid swaps just two layers for global attention), or interleaved sliding-window attention for local precision (Griffin, Samba, Based).""",
        "key_points": [
            "a Transformer's KV cache grows with context, so any token can be retrieved exactly; recurrent models compress history into a fixed-size state",
            "a state with key dimension d_k stores about d_k orthogonal associations; more pairs cause interference/crosstalk",
            "MQAR (Zoology) shows recall accuracy tracks state size; copying provably needs state that grows with length (Jelassi et al. 2024)",
            "perplexity is dominated by local prediction, which hides the recall gap",
            "fixes: larger states, delta-rule updates, hybrids with a few global attention layers or sliding windows",
        ],
        "links": [{"label": "Zoology (MQAR)", "url": "https://arxiv.org/abs/2312.04927"},
                  {"label": "Repeat After Me", "url": "https://arxiv.org/abs/2402.01032"}],
    },
    # ------------------------------------------------------------------ Mechanisms & ICL
    {
        "id": "tf-induction-heads",
        "type": "recall",
        "track": "transformers",
        "concept": "Mechanisms & ICL",
        "title": "Induction heads and in-context learning",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""What is an induction head? Describe the two-layer circuit that implements it, and its evidence-backed connection to in-context learning.""",
        "answer": r"""**Behaviour:** on a sequence $\ldots[A][B]\ldots[A]$, predict $[B]$: find the earlier occurrence of the current token and copy what came after it.

**Circuit** (Elhage et al. 2021; Olsson et al. 2022):
1. A **previous-token head** in an earlier layer, at every position $t$, attends to $t-1$ and writes "the previous token was $X$" into the residual stream at $t$.
2. An **induction head** in a later layer forms its *key* from that information (K-composition) and its *query* from the current token $A$. So it attends to positions whose previous token is $A$: the position holding $B$. Its OV circuit copies $B$'s identity into the logits.

This requires at least two layers. A one-layer attention-only model can only implement skip-trigrams.

**Link to ICL:** Olsson et al. found that induction heads form in a sudden **phase change** early in training. At the same time, the "in-context learning score" (loss on token 500 minus loss on token 50, i.e. how much later context helps) improves sharply, and there is a visible bump in the training loss. In small attention-only models, ablating induction heads removes most ICL (causal evidence). For large models the evidence is correlational, and they argue induction heads may account for most ICL. "Fuzzy" induction heads generalize to approximate pattern completion (translation, few-shot formats).

**Connection to architecture:** induction is exactly associative recall. It is what fixed-state recurrent models do poorly, and what MQAR benchmarks test.""",
        "key_points": [
            "induction behaviour: after ...A B ... A, predict B (copy what followed the earlier occurrence)",
            "two-head circuit: a previous-token head writes info about token t-1 into position t; the induction head's key uses it (K-composition) and its query is the current token",
            "the induction head attends to the token after the earlier occurrence and its OV circuit copies it to the output",
            "needs at least 2 layers; forms in a sudden phase change coinciding with a jump in in-context-learning score and a loss-curve bump",
            "Olsson et al. 2022 argue they drive much of in-context learning (causal evidence in small models, correlational in large)",
        ],
        "links": [{"label": "In-context Learning and Induction Heads", "url": "https://arxiv.org/abs/2209.11895"}],
    },
    {
        "id": "tf-attention-sinks",
        "type": "recall",
        "track": "transformers",
        "concept": "Mechanisms & ICL",
        "title": "Attention sinks",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""What are attention sinks? Explain why they form and how they relate to massive activations, what evidence shows that heads depend on them, and which architectural changes remove them. (The serving side, StreamingLLM's KV eviction, is covered in the inference track.)""",
        "answer": r"""**Observation** (Xiao et al. 2023): many heads in most layers put a large share of attention on the first token or tokens (often BOS), whatever those tokens say. Delimiter tokens get the same treatment, and ViTs show an analogue: high-norm background patches that registers absorb (Darcet et al. 2023).

**Why:** softmax weights must sum to 1, so a head with nothing useful to read for a query still has to put its mass somewhere. Under causal masking the first token is visible to every query, so it becomes the learned no-op: its key matches a common query direction, and its value is small, so attending to it adds almost nothing. That lets a head switch itself off. Gu et al. (2024) find sinks emerge once training on enough data is effective, behave like key biases, and do not appear with unnormalized (sigmoid) attention up to 1B parameters.

**Massive activations** (Sun et al. 2024): a few residual dimensions at the sink token are orders of magnitude larger than the rest. They are nearly input-independent, act as fixed biases, and produce the attention concentration.

**Dependence:** evicting the initial tokens from a sliding-window cache makes perplexity explode. Keeping ~4 initial tokens restores it, even if they are replaced by newlines, so position matters, not content.

**Fixes:** a dedicated learnable sink token, or a learned per-head sink logit in the softmax denominator (gpt-oss), which generalizes "softmax off by one" ($e^{z_i}/(1+\sum_j e^{z_j})$) so a head can attend to nothing. A head-specific sigmoid gate on the attention output (Qiu et al. 2025) mitigates sinks and improves stability.

**Consequences:** sinks create outliers that hurt quantization, KV eviction must keep them, and high attention weight does not mean importance.""",
        "key_points": [
            "many heads put large attention on the first token(s) regardless of content (also delimiters; high-norm tokens in ViTs)",
            "cause: softmax must sum to 1, so a head with nothing to read dumps mass on an always-visible token whose value is near zero (a learned no-op)",
            "linked to massive activations: a few huge, input-independent residual dimensions at the sink token act as fixed biases",
            "evidence: evicting the initial tokens from a sliding-window cache blows up perplexity; keeping ~4 of them (even as newlines) restores it",
            "fixes: learnable sink token or per-head sink logit (softmax with +1 in the denominator), sigmoid output gating, unnormalized attention",
            "consequences: quantization outliers, eviction must keep sinks, attention weight is not importance",
        ],
        "links": [{"label": "StreamingLLM (attention sinks)", "url": "https://arxiv.org/abs/2309.17453"},
                  {"label": "Massive Activations in LLMs", "url": "https://arxiv.org/abs/2402.17762"},
                  {"label": "Gated Attention for LLMs", "url": "https://arxiv.org/abs/2505.06708"}],
    },
    {
        "id": "tf-icl-gradient-descent",
        "type": "math",
        "track": "transformers",
        "concept": "Mechanisms & ICL",
        "title": "In-context learning as one step of gradient descent",
        "difficulty": "hard",
        "priority": 2,
        "source": "https://d2l.ai/chapter_attention/what-attention-computes.html",
        "prompt": r"""A prompt holds pairs $(x_i, y_i)$, $i = 1..N$, with $x_i\in\mathbb{R}^d$, $y_i\in\mathbb{R}$, and a query $x_q$.

(a) Give the prediction for $x_q$ after one gradient-descent step with learning rate $\eta$ from $w_0 = 0$ on $L(w) = \frac{1}{2N}\sum_i(w^\top x_i - y_i)^2$.
(b) Show that one head of *linear* (softmax-free) self-attention can output exactly this prediction. Say what the keys, query and values must be, given tokens $e_i = (x_i, y_i)$ and query token $e_q = (x_q, 0)$.
(c) What does this suggest about in-context learning, and what are the limits of the result?""",
        "answer": r"""(a) $\nabla L(0) = -\frac1N\sum_i y_ix_i$, so $w_1 = \frac{\eta}{N}\sum_i y_ix_i$ and
$$\hat y_q = w_1^\top x_q = \frac{\eta}{N}\sum_i y_i\,x_i^\top x_q.$$

(b) Linear attention outputs $\sum_i v_i\,(k_i^\top q)$. Choose $W_K$ to read the $x$-part, so $k_i = x_i$; $W_Q$ so that $q = x_q$; and $W_V$ so that $v_i = \frac{\eta}{N}y_i$ is written into the empty $y$-slot of the query token. Then the head adds exactly $\frac{\eta}{N}\sum_i y_ix_i^\top x_q = \hat y_q$ to the query's residual stream. This is the kernel form of a GD step: the prediction is a sum of training targets weighted by $x_i^\top x_q$.

**More steps:** if the head also updates the context tokens' $y$-slots to residuals $y_i - w^\top x_i$, stacking $K$ layers implements $K$ GD steps. Von Oswald et al. (2023) show trained linear self-attention layers on regression tasks converge to this construction or match GD's predictions. Deeper models learn a curvature-corrected (preconditioned) GD, and with MLPs they do GD on learned features.

(c) Transformers can act as mesa-optimizers: a learning algorithm stored in the weights and run in the forward pass on the prompt. **Limits:** the equivalence is exact only for linear attention on linear regression with this token format. Softmax attention only approximates it, and whether LLM in-context learning is GD-like is debated. Induction-style copying and task recognition also explain much of it.""",
        "key_points": [
            "one GD step from w = 0 gives w_1 = (η/N) Σ_i y_i x_i, so the prediction is (η/N) Σ_i y_i x_i^T x_q",
            "linear attention outputs Σ_i v_i (k_i^T q); with keys x_i, query x_q and values (η/N) y_i it equals that prediction",
            "the (x_i, y_i) token layout lets W_K, W_Q, W_V pick out those coordinates and write into the query's y-slot",
            "stacked layers updating token residuals implement multiple GD steps; trained linear-attention models converge to this (von Oswald et al. 2023)",
            "limits: exact only for linear attention on linear regression; how GD-like real LLM in-context learning is remains debated",
        ],
        "links": [{"label": "Transformers learn in-context by gradient descent", "url": "https://arxiv.org/abs/2212.07677"},
                  {"label": "d2l.ai: Attention Circuits", "url": "https://d2l.ai/chapter_attention/what-attention-computes.html"}],
    },
    {
        "id": "tf-ffn-kv-memory",
        "type": "recall",
        "track": "transformers",
        "concept": "Mechanisms & ICL",
        "title": "What the FFN does: key-value memories",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://fusheng-ji.github.io/InfraLens/interview/transformer.html",
        "prompt": r"""What does the feed-forward (MLP) sublayer contribute to a Transformer? Give its share of parameters, the key-value-memory view of an MLP, and the evidence that factual associations are stored in MLPs. Why would an attention-only stack be weaker?""",
        "answer": r"""**Division of labour:** attention moves information *between* positions; the MLP processes each token independently. With a $4d$ hidden layer it holds $8d^2$ of the $12d^2$ per-layer parameters (two thirds), and MoE scales precisely this part.

**Key-value view** (Geva et al. 2021): $\mathrm{FFN}(x) = \sum_i f(x\cdot k_i)\,v_i$, where $k_i$ is the $i$-th column of $W_1$ and $v_i$ the $i$-th row of $W_2$. Each hidden unit is a key that fires on input patterns, and its value vector is added to the residual stream. Read through the unembedding, a value promotes tokens that tend to follow the key's pattern. Lower-layer keys capture shallow, lexical patterns; upper-layer keys are more semantic. The layer output is a weighted mix of memories, refined by later layers through the residual stream. Attention retrieves from the *context*; the MLP retrieves from the *weights* (parametric memory).

**Evidence for facts:** causal tracing (ROME, Meng et al. 2022) finds that restoring mid-layer MLP outputs at the subject's last token recovers factual recall, and a rank-one edit of one MLP's output matrix can change a stored fact. Caveat: localization does not reliably predict which layer is best to edit.

**Attention-only stacks:** attention outputs are convex combinations of value vectors, with no per-token nonlinearity to store arbitrary input-to-output associations. Pure attention stacks without skips and MLPs lose rank doubly exponentially with depth (Dong et al. 2021), with tokens collapsing toward a common vector.""",
        "key_points": [
            "attention mixes across positions; the MLP processes each token independently and holds about 2/3 of per-layer parameters (8d^2 of 12d^2)",
            "key-value view: FFN(x) = Σ_i f(x·k_i) v_i, with W_1 columns as pattern-detecting keys and W_2 rows as values that promote likely next tokens",
            "lower-layer keys capture shallow/lexical patterns, upper-layer keys more semantic ones; the output is a mixture of memories refined via the residual stream",
            "causal tracing/ROME localizes factual recall to mid-layer MLPs at the subject's last token; rank-one edits can change a fact",
            "attention-only stacks lack per-token nonlinear storage and suffer rank collapse with depth",
        ],
        "links": [{"label": "Transformer FFN layers are key-value memories", "url": "https://arxiv.org/abs/2012.14913"},
                  {"label": "Source: InfraLens transformer questions", "url": "https://fusheng-ji.github.io/InfraLens/interview/transformer.html"}],
    },
    # ------------------------------------------------------------------ Architecture families
    {
        "id": "tf-enc-dec-tradeoffs",
        "type": "recall",
        "track": "transformers",
        "concept": "Architecture families",
        "title": "Encoder-only vs decoder-only vs encoder-decoder",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Compare encoder-only, decoder-only and encoder-decoder transformers: objectives, attention masks, strengths. Why has decoder-only won for LLM pretraining?""",
        "answer": r"""**Encoder-only** (BERT, RoBERTa): bidirectional self-attention, masked-language-modelling objective (about 15% of tokens masked, loss only on those). Strong representations per parameter for classification, retrieval and embeddings. Not natively generative, and only ~15% of positions give a training signal.

**Encoder-decoder** (T5, BART): a bidirectional encoder over the input, and a causal decoder with cross-attention to the encoder outputs. Objectives are span corruption (T5) or denoising (BART). A good fit for input-to-output tasks (translation, summarization): the input is encoded once with full bidirectional context. But parameters are split across two stacks, and the input/output boundary is artificial for chat, in-context learning and open-ended continuation.

**Decoder-only** (GPT, Llama): causal mask, next-token prediction at **every** position, so a denser signal. One stack; trivial KV caching; prompt and answer live in one stream, so few-shot prompting, instructions and tool traces are all just text. Simple to scale and serve.

**Evidence:** Wang et al. 2022 found a causal decoder trained with a full language-modelling objective gives the best zero-shot generalization after pretraining alone, while encoder-decoder with masked LM is better after multitask fine-tuning. At LLM scale, the simplicity and generality of decoder-only won.

**Middle grounds:** prefix-LM (bidirectional over the prompt, causal over the continuation) and UL2's mixture of denoisers. Encoders remain standard for embedding and reranking models.""",
        "key_points": [
            "encoder-only: bidirectional attention, MLM loss on ~15% masked tokens; strong for representations/classification, not generative",
            "encoder-decoder: bidirectional encoder + causal decoder with cross-attention; span corruption; good for input-to-output tasks",
            "decoder-only: causal mask, loss on every token (denser signal), single stack, easy KV caching, prompt and output in one stream (natural ICL)",
            "causal decoder + LM objective generalizes best zero-shot after pretraining (Wang et al. 2022); enc-dec is better after multitask fine-tuning",
            "prefix-LM / UL2 as middle grounds",
        ],
        "links": [{"label": "Wang et al. 2022: architecture and objective", "url": "https://arxiv.org/abs/2204.05832"}],
    },
    {
        "id": "tf-rnn-cnn-attention",
        "type": "recall",
        "track": "transformers",
        "concept": "Architecture families",
        "title": "Self-attention vs recurrence vs convolution",
        "difficulty": "easy",
        "priority": 3,
        "source": "https://github.com/amitshekhariitbhu/ai-engineering-interview-questions",
        "prompt": r"""Compare a self-attention layer, a recurrent layer and a convolutional layer (kernel width $k$) on a sequence of length $n$ and width $d$: compute per layer, sequential operations, and maximum path length between two positions. Use this to explain why Transformers displaced RNNs for pretraining, and say what the comparison hides.""",
        "answer": r"""Vaswani et al. (Table 1):

| layer | compute | sequential ops | max path |
|---|---|---|---|
| self-attention | $O(n^2d)$ | $O(1)$ | $O(1)$ |
| recurrent | $O(nd^2)$ | $O(n)$ | $O(n)$ |
| convolution | $O(knd^2)$ | $O(1)$ | $O(\log_k n)$ dilated, $O(n/k)$ plain |
| windowed attention ($r$) | $O(rnd)$ | $O(1)$ | $O(n/r)$ |

**Why Transformers won:**
1. With teacher forcing every position is computed in parallel, as big matmuls that saturate GPUs and TPUs. An RNN must step through time, and backprop through time is sequential.
2. Path length 1 means any two tokens interact in one hop, so long-range credit assignment does not pass through $n$ Jacobians (vanishing or exploding gradients) or a fixed-size state.
3. At 2017 settings ($n$ in the hundreds, $d\sim 512$-$1024$) attention was even cheaper than recurrence, since $n < d$.
4. The weights are content-dependent.

**What it hides:** generation is sequential for both. A Transformer's per-token decode cost and KV cache grow with $n$ ($O(nd)$), while an RNN's state is $O(d)$. At long $n$ the $n^2d$ term dominates, so attention is "parallel yet expensive". A short path does not guarantee the model uses distant context. Modern linear RNNs and SSMs (Mamba, GLA) recover parallel training through scans and chunking while keeping $O(1)$ decode. What they give up is exact recall.""",
        "key_points": [
            "self-attention: O(n^2 d) compute, O(1) sequential steps, O(1) maximum path length",
            "RNN: O(n d^2) compute, O(n) sequential steps, O(n) path; CNN: O(k n d^2), O(1) sequential, O(log_k n) path with dilation",
            "parallel training over positions (teacher forcing) maps onto matmul hardware; backprop through time is sequential",
            "constant path length eases long-range dependencies (no vanishing gradients through time, no fixed-state bottleneck)",
            "hidden costs: quadratic compute and a KV cache that grows with n at decode, versus O(d) recurrent state; linear RNNs/SSMs aim for both",
        ],
        "links": [{"label": "Attention Is All You Need", "url": "https://arxiv.org/abs/1706.03762"},
                  {"label": "Source: AI engineering interview questions", "url": "https://github.com/amitshekhariitbhu/ai-engineering-interview-questions"}],
    },
    {
        "id": "tf-mlm-objectives",
        "type": "recall",
        "track": "transformers",
        "concept": "Architecture families",
        "title": "BERT's 80/10/10 masking, ELECTRA and span corruption",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://spawn08.github.io/llmbase/interview_questions",
        "prompt": r"""BERT selects 15% of tokens and replaces 80% of them with [MASK], 10% with a random token and leaves 10% unchanged. Why this recipe? Why can't BERT generate text the way GPT does? How do ELECTRA and T5's span corruption improve on masked language modelling?""",
        "answer": r"""**80/10/10:** [MASK] never occurs in fine-tuning inputs. If every selected token became [MASK], the model could learn that only [MASK] positions need predicting and put little effort into representing ordinary tokens. Random replacements and unchanged tokens mean any position might be corrupted, so the model must keep a good contextual estimate of every token. The random share stays small so that not too much context is destroyed.

**Weaknesses of MLM:** loss on only ~15% of positions (sample-inefficient), and masked tokens are predicted independently given the context.

**Why BERT can't generate:** bidirectional attention lets every position see the future, and the objective never learns a left-to-right factorization $p(x_t\mid x_{<t})$. There is no tractable ancestral sampling and no KV-cached incremental decoding. Iterative mask-filling works poorly, and full-sequence scores need pseudo-likelihoods.

**ELECTRA:** a small MLM generator fills in masked positions, and the main model, a discriminator, classifies **every** token as original or replaced. Loss on 100% of positions and no [MASK] in the discriminator's input make it far more compute-efficient than BERT at equal size. The discriminator is the model you keep.

**T5 span corruption:** replace contiguous spans (15% of tokens, mean span length 3) with sentinel tokens. The decoder outputs only the missing spans, so targets are short and training is cheap, and the format fits encoder-decoder text-to-text.

**Related:** RoBERTa re-samples masks every epoch (dynamic masking) and drops next-sentence prediction. Encoders remain the default for embeddings and reranking.""",
        "key_points": [
            "80/10/10 avoids the [MASK] pretrain/fine-tune mismatch: random/unchanged tokens force a good contextual representation at every position",
            "MLM gives loss on only ~15% of tokens and predicts masked tokens independently given the context",
            "bidirectional attention has no left-to-right factorization, so no autoregressive sampling or KV-cached decoding",
            "ELECTRA: a small generator corrupts tokens and the discriminator labels every token original/replaced (loss on all positions, no [MASK] mismatch), far more compute-efficient",
            "T5 span corruption replaces spans with sentinels and decodes only the missing spans (short targets)",
        ],
        "links": [{"label": "BERT", "url": "https://arxiv.org/abs/1810.04805"},
                  {"label": "ELECTRA", "url": "https://arxiv.org/abs/2003.10555"},
                  {"label": "Source: llmbase interview questions", "url": "https://spawn08.github.io/llmbase/interview_questions"}],
    },
]
