# Interpretability & Safety track: logit lens, probing, patching, SAEs and superposition, attribution,
# steering, latent knowledge, oversight, red-teaming, privacy and fairness.

ITEMS = [
    # ================================================================== code
    {
        "id": "int-logit-lens",
        "type": "code",
        "track": "interp",
        "concept": "Logit lens & probing",
        "title": "Logit lens: decode every layer's residual stream",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement the **logit lens**: decode the residual stream after every layer with the model's *final* LayerNorm and unembedding, and return each layer's top-$k$ tokens.

Signature: `logit_lens(resid, gamma, beta, W_U, k=1, eps=1e-5)`
- `resid`: `(L, d)` residual-stream vectors at one token position, one row per layer.
- Final LayerNorm, applied to each row $h$ with that row's own statistics:
$$\mathrm{LN}(h) = \gamma\odot\frac{h - \mu(h)}{\sqrt{\sigma^2(h) + \epsilon}} + \beta,$$
where $\mu$ and $\sigma^2$ are the mean and population (biased) variance over the $d$ coordinates. `gamma`, `beta`: `(d,)`.
- `W_U`: `(d, V)`. Layer $\ell$'s logits are $\mathrm{LN}(h_\ell)\,W_U$.
- Return an int array of shape `(L, k)`: token ids by descending logit. Ties go to the **lower** token id.

**Example**
```
logit_lens(np.array([[1., 0., 0.], [0., 2., 0.]]), np.ones(3), np.zeros(3), np.eye(3))
  -> array([[0], [1]])
```""",
        "starter": "def logit_lens(resid, gamma, beta, W_U, k=1, eps=1e-5):\n    import numpy as np\n    pass\n",
        "solution": """def logit_lens(resid, gamma, beta, W_U, k=1, eps=1e-5):
    import numpy as np
    R = np.asarray(resid, dtype=float)
    mu = R.mean(axis=-1, keepdims=True)
    var = R.var(axis=-1, keepdims=True)
    Z = (R - mu) / np.sqrt(var + eps) * np.asarray(gamma, dtype=float) + np.asarray(beta, dtype=float)
    logits = Z @ np.asarray(W_U, dtype=float)
    return np.argsort(-logits, axis=-1, kind="stable")[:, :k]
""",
        "tests": [
            {"call": "logit_lens(np.array([[1., 0., 0.], [0., 2., 0.]]), np.ones(3), np.zeros(3), np.eye(3))", "expect": "np.array([[0], [1]])"},
            {"call": "logit_lens(np.random.randn(4, 6), 1 + 0.1 * np.random.randn(6), 0.1 * np.random.randn(6), np.random.randn(6, 10), k=3)", "expect": "np.array([[2, 1, 8], [7, 0, 3], [9, 2, 8], [7, 9, 6]])"},
            {"call": "logit_lens(np.array([[2., 0., 0.]]), np.ones(3), np.zeros(3), np.array([[1., 1., 0.], [0., 0., 1.], [0., 0., 0.]]), k=2)", "expect": "np.array([[0, 1]])", "hidden": True},
            {"call": "(lambda R, g, b, W: bool(np.array_equal(logit_lens(R, g, b, W, k=4), logit_lens(3.0 * R + 7.0, g, b, W, k=4))))(np.random.randn(5, 8), np.random.rand(8) + 0.5, np.random.randn(8), np.random.randn(8, 12))", "expect": "True", "hidden": True},
            {"call": "logit_lens(np.random.randn(3, 5), np.ones(5), np.zeros(5), np.random.randn(5, 7), k=7)", "check": "out.shape == (3, 7) and all(sorted(r) == list(range(7)) for r in out.tolist())", "hidden": True},
            {"call": "logit_lens(np.array([[3., 1., 2.]]), np.ones(3), np.array([0., 0., 5.]), np.eye(3), k=3)", "expect": "np.array([[2, 0, 1]])", "hidden": True},
            {"call": "logit_lens(np.array([[1., 1., 0.]]), np.ones(3), np.zeros(3), np.eye(3), k=3)", "expect": "np.array([[0, 1, 2]])", "hidden": True},
        ],
        "answer": r"""Normalize each row with its own mean and population variance, apply $\gamma,\beta$, multiply by $W_U$, then take a stable descending argsort (`np.argsort(-logits, kind="stable")`). Cost $O(LdV)$, vectorized over layers.

**Why it works.** The residual stream is a running sum, $h_\ell = h_0 + \sum_{i\le\ell}\mathrm{out}_i$, and the model reads it only through $\mathrm{LN}_f$ and $W_U$. Decoding an intermediate $h_\ell$ asks what the model would predict if every later layer added nothing (nostalgebraist, 2020). In GPT-2 the final answer often appears several layers early, which supports the iterative-refinement picture.

**Why the norm matters.** LayerNorm makes the read-out invariant to rescaling a row and to adding a constant to every coordinate (hidden test). Skipping it, or using the last layer's statistics, gives wrong rankings.

**Limits.** In some models (BLOOM and GPT-Neo, for example) early layers decode to junk, because intermediate representations are not in the basis the unembedding expects. The **tuned lens** fixes this by learning a per-layer affine translator trained to match the final distribution (Belrose et al., 2023). Both lenses are observational: they show what the unembedding can read, not what later layers actually use.""",
        "links": [{"label": "Belrose et al. 2023 (tuned lens)", "url": "https://arxiv.org/abs/2303.08112"}],
    },
    {
        "id": "int-probe-selectivity",
        "type": "code",
        "track": "interp",
        "concept": "Logit lens & probing",
        "title": "Ridge probe with a control task (selectivity)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Train a linear probe on activations for a property, train the same probe on a **control task** (labels assigned at random per word type, Hewitt and Liang style), and report the **selectivity**.

Signature: `probe_selectivity(X_tr, y_tr, X_te, y_te, c_tr, c_te, lam)`
- `X_tr`: `(n, d)`, `X_te`: `(m, d)` activations. `y_tr`, `y_te`: 0/1 labels of the real property. `c_tr`, `c_te`: 0/1 control-task labels. `lam > 0`.
- Probe = ridge regression on targets $t = 2y - 1$ with an **unpenalized intercept**:
$$\min_{w,b}\ \|Xw + b\mathbf 1 - t\|^2 + \lambda\|w\|^2 .$$
Closed form: centre $X$ and $t$ with their training means, $w = (X_c^\top X_c + \lambda I)^{-1}X_c^\top t_c$, $b = \bar t - \bar x^\top w$.
- Predict 1 iff $x^\top w + b > 0$.
- Fit one probe on `(X_tr, y_tr)` and score it on `(X_te, y_te)`; fit another on `(X_tr, c_tr)` and score it on `(X_te, c_te)`.
- Return `(acc_task, acc_control, selectivity)` as floats, with selectivity = `acc_task - acc_control`.

The harness provides `make_probe_data(seed, n_types, d, noise)`, which returns the six arrays in argument order.

**Example**
```
probe_selectivity(np.array([[0.], [1.], [2.], [3.]]), np.array([0, 0, 1, 1]),
                  np.array([[0.5], [2.5]]), np.array([0, 1]),
                  np.array([0, 1, 0, 1]), np.array([1, 0]), 0.1)
  -> (1.0, 0.0, 1.0)
```""",
        "starter": "def probe_selectivity(X_tr, y_tr, X_te, y_te, c_tr, c_te, lam):\n    import numpy as np\n    pass\n",
        "solution": """def probe_selectivity(X_tr, y_tr, X_te, y_te, c_tr, c_te, lam):
    import numpy as np
    Xa = np.asarray(X_tr, dtype=float)
    Xb = np.asarray(X_te, dtype=float)

    def fit_acc(ya, yb):
        t = 2.0 * np.asarray(ya, dtype=float) - 1.0
        mx, mt = Xa.mean(axis=0), t.mean()
        Xc = Xa - mx
        w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(Xa.shape[1]), Xc.T @ (t - mt))
        b = mt - mx @ w
        pred = (Xb @ w + b > 0).astype(int)
        return float(np.mean(pred == np.asarray(yb)))

    acc = fit_acc(y_tr, y_te)
    ctrl = fit_acc(c_tr, c_te)
    return acc, ctrl, acc - ctrl
""",
        "setup": """def make_probe_data(seed, n_types=10, d=8, noise=0.5, n_tr=120, n_te=60):
    rng = np.random.default_rng(seed)
    emb = rng.standard_normal((n_types, d))
    u = rng.standard_normal(d)
    ctrl_map = rng.integers(0, 2, n_types)
    def draw(n):
        types = rng.integers(0, n_types, n)
        X = emb[types] + noise * rng.standard_normal((n, d))
        return X, (X @ u > 0).astype(int), ctrl_map[types]
    Xtr, ytr, ctr = draw(n_tr)
    Xte, yte, cte = draw(n_te)
    return Xtr, ytr, Xte, yte, ctr, cte
""",
        "tests": [
            {"call": "probe_selectivity(np.array([[0.], [1.], [2.], [3.]]), np.array([0, 0, 1, 1]), np.array([[0.5], [2.5]]), np.array([0, 1]), np.array([0, 1, 0, 1]), np.array([1, 0]), 0.1)", "expect": "(1.0, 0.0, 1.0)"},
            {"call": "probe_selectivity(*make_probe_data(0), 1.0)", "expect": "(0.9333333333333333, 0.9666666666666667, -0.033333333333333326)"},
            {"call": "probe_selectivity(np.array([[100.], [101.], [102.], [103.]]), np.array([0, 0, 1, 1]), np.array([[100.5], [102.5]]), np.array([0, 1]), np.array([0, 1, 0, 1]), np.array([1, 0]), 0.1)", "expect": "(1.0, 0.0, 1.0)", "hidden": True},
            {"call": "probe_selectivity(*make_probe_data(1, n_types=6, d=16, noise=0.1), 1.0)", "expect": "(0.9666666666666667, 1.0, -0.033333333333333326)", "hidden": True},
            {"call": "probe_selectivity(*make_probe_data(2, n_types=60, d=4, noise=0.5), 1.0)", "expect": "(0.9333333333333333, 0.6, 0.33333333333333337)", "hidden": True},
            {"call": "probe_selectivity(np.array([[0.], [1.], [2.]]), np.array([0, 1, 1]), np.array([[0.4], [1.5]]), np.array([1, 1]), np.array([1, 0, 0]), np.array([0, 1]), 2.0)", "expect": "(1.0, 0.5, 0.5)", "hidden": True},
        ],
        "answer": r"""Centre $X$ and $t$ so the intercept drops out, solve the $d\times d$ ridge system with `np.linalg.solve` (never form an inverse), then recover $b = \bar t - \bar x^\top w$. Two fits cost $O(nd^2 + d^3)$.

**Why a control task.** Probe accuracy mixes two things: what the representation encodes, and what the probe can learn by itself. Hewitt and Liang (2019) give every word type a random but fixed label. That task can only be solved by memorizing type identity, so its accuracy measures how much the probe can fit on these representations. Selectivity = task accuracy − control accuracy. High accuracy with low selectivity (few types in many dimensions, hidden test) is weak evidence that the property is encoded. High-capacity probes such as MLPs can reach high control accuracy, which is why linear or low-capacity probes are preferred and selectivity should be reported. MDL probing is a related fix: it measures how *easily* the property can be extracted, not just whether it can.

**Pitfalls.** Penalizing the intercept fails when activations sit far from the origin (hidden test). Never fit preprocessing on test data. Probing is correlational, so it cannot show the model *uses* the feature. Follow up with interventions: ablate or steer along the direction, amnesic probing, or LEACE erasure.""",
        "links": [{"label": "Hewitt & Liang 2019 (control tasks)", "url": "https://arxiv.org/abs/1909.03368"}],
    },
    {
        "id": "int-activation-patching",
        "type": "code",
        "track": "interp",
        "concept": "Causal interventions",
        "title": "Activation patching: logit-difference recovery per component",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""A toy single-position model has $H$ layer-1 components ("heads") that each write into the residual stream, then a ReLU MLP, then the unembedding:
$$c_h = x\,W_h,\qquad r = x + \sum_{h} c_h,\qquad r' = r + \mathrm{ReLU}(r\,W_{in})\,W_{out},\qquad \text{logits} = r'\,W_U .$$
The metric is the logit difference $\mathrm{LD} = \text{logits}[a] - \text{logits}[b]$.

**Denoising patch of head $h$:** run the corrupted input $x_k$, but replace $c_h$ with its value from the clean run on $x_c$ (all other components are recomputed from the corrupted input). Its normalized recovery is
$$\mathrm{rec}_h = \frac{\mathrm{LD}_{\text{patch }h} - \mathrm{LD}_{k}}{\mathrm{LD}_{c} - \mathrm{LD}_{k}} .$$

Signature: `patch_recovery(x_clean, x_corrupt, W_heads, W_in, W_out, W_U, a, b)`
- `x_clean`, `x_corrupt`: `(d,)`. `W_heads`: `(H, d, d)`. `W_in`: `(d, m)`. `W_out`: `(m, d)`. `W_U`: `(d, V)`. `a`, `b`: token ids.
- Return `(ld_clean, ld_corrupt, rec)` where `rec` is a length-`H` float array. You may assume $\mathrm{LD}_c \ne \mathrm{LD}_k$.

The harness provides `_and_gate()`, which returns a full argument tuple for a hidden test.

**Example** (MLP disabled; each head copies one coordinate)
```
patch_recovery(np.array([1., 0.]), np.array([0., 1.]),
               np.array([[[1., 0.], [0., 0.]], [[0., 0.], [0., 1.]]]),
               np.zeros((2, 1)), np.zeros((1, 2)), np.eye(2), 0, 1)
  -> (2.0, -2.0, array([0.25, 0.25]))     # the direct path x -> W_U carries the other 0.5
```""",
        "starter": "def patch_recovery(x_clean, x_corrupt, W_heads, W_in, W_out, W_U, a, b):\n    import numpy as np\n    pass\n",
        "solution": """def patch_recovery(x_clean, x_corrupt, W_heads, W_in, W_out, W_U, a, b):
    import numpy as np
    W_heads = np.asarray(W_heads, dtype=float)
    W_in = np.asarray(W_in, dtype=float)
    W_out = np.asarray(W_out, dtype=float)
    W_U = np.asarray(W_U, dtype=float)
    H = W_heads.shape[0]

    def run(x, patch=None, cache=None):
        x = np.asarray(x, dtype=float)
        outs = [x @ W_heads[h] for h in range(H)]
        if patch is not None:
            outs[patch] = cache[patch]
        r = x + sum(outs)
        r = r + np.maximum(r @ W_in, 0.0) @ W_out
        lg = r @ W_U
        return float(lg[a] - lg[b]), outs

    ld_c, cache = run(x_clean)
    ld_k, _ = run(x_corrupt)
    rec = np.array([(run(x_corrupt, h, cache)[0] - ld_k) / (ld_c - ld_k) for h in range(H)])
    return ld_c, ld_k, rec
""",
        "setup": """def _and_gate():
    W = np.zeros((2, 5, 5))
    W[0, 0, 2] = 1.0
    W[1, 1, 2] = 1.0
    W_in = np.array([[0.], [0.], [1.], [-1.5], [0.]])
    W_out = np.array([[0., 0., 0., 0., 1.]])
    W_U = np.zeros((5, 2))
    W_U[4, 0] = 1.0
    return np.array([1., 1., 0., 1., 0.]), np.array([0., 0., 0., 1., 0.]), W, W_in, W_out, W_U, 0, 1
""",
        "tests": [
            {"call": "patch_recovery(np.array([1., 0.]), np.array([0., 1.]), np.array([[[1., 0.], [0., 0.]], [[0., 0.], [0., 1.]]]), np.zeros((2, 1)), np.zeros((1, 2)), np.eye(2), 0, 1)", "expect": "(2.0, -2.0, np.array([0.25, 0.25]))"},
            {"call": "patch_recovery(np.random.randn(4), np.random.randn(4), 0.5 * np.random.randn(3, 4, 4), np.random.randn(4, 6), np.random.randn(6, 4), np.random.randn(4, 5), 2, 3)", "expect": "(9.550451405961756, 67.58301794904617, np.array([0.13258223023284121, 0.6225145892011329, -0.34392854250381183]))"},
            {"call": "(lambda xc, xk, Wh, WU: (patch_recovery(xc, xk, Wh, np.zeros((5, 3)), np.zeros((3, 5)), WU, 0, 4), (xc - xk) @ (WU[:, 0] - WU[:, 4])))(np.random.randn(5), np.random.randn(5), np.random.randn(4, 5, 5), np.random.randn(5, 6))", "check": "abs(out[0][2].sum() + out[1] / (out[0][0] - out[0][1]) - 1) < 1e-9", "hidden": True},
            {"call": "patch_recovery(*_and_gate())", "expect": "(0.5, 0.0, np.array([0., 0.]))", "hidden": True},
            {"call": "patch_recovery(np.random.randn(3), np.random.randn(3), np.concatenate([np.zeros((1, 3, 3)), np.random.randn(2, 3, 3)]), np.random.randn(3, 4), np.random.randn(4, 3), np.random.randn(3, 3), 0, 1)", "check": "abs(out[2][0]) < 1e-12 and out[2].shape == (3,)", "hidden": True},
            {"call": "patch_recovery(np.array([1.]), np.array([-1.]), np.array([[[1.]], [[2.]]]), np.array([[1.]]), np.array([[1.]]), np.array([[1., 0.]]), 0, 1)", "expect": "(8.0, -4.0, np.array([1 / 6, 1 / 3]))", "hidden": True},
        ],
        "answer": r"""Write one forward function that can override a single component's output. Run the clean input once and cache every $c_h$, run the corrupted input once, then do one patched corrupted run per head: $H + 2$ forward passes in total. A recovery of 0 means the patch did nothing and 1 means it fully restored clean behaviour. Values below 0 or above 1 are possible.

This is **denoising** (clean values patched into the corrupted run). It tests whether a component is *sufficient* to restore the behaviour when everything else stays corrupted. Two hidden tests show why per-component numbers need care:
- **Linear model:** effects add up, so the head recoveries plus the direct path's share $(x_c - x_k)W_U(e_a - e_b)/(\mathrm{LD}_c - \mathrm{LD}_k)$ sum to exactly 1.
- **AND gate:** the MLP fires only when both heads write their signal, so patching either head alone recovers 0, even though both are essential. **Noising** (corrupted values patched into the clean run) would show that each head is *necessary*. With OR-like redundancy the pattern flips: denoising finds each head and noising finds neither. That is how backup heads and self-repair hide components.

So run both directions, and patch groups of components or specific paths when you suspect interactions. Prefer a metric that is linear in the residual stream (logit difference) over saturating probabilities. The cost grows with the number of components, and attribution patching approximates it with gradients.""",
    },
    {
        "id": "int-sae-forward",
        "type": "code",
        "track": "interp",
        "concept": "Superposition & SAEs",
        "title": "Sparse autoencoder forward pass, loss and dead latents",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement the forward pass and loss of a sparse autoencoder (SAE) trained on model activations.

$$f = \mathrm{ReLU}\big((x - b_{dec})W_{enc} + b_{enc}\big),\qquad \hat x = f\,\tilde W_{dec} + b_{dec},$$
$$\mathcal L = \frac1B\sum_{n=1}^B\Big(\|x_n - \hat x_n\|_2^2 + \lambda\,\|f_n\|_1\Big),$$
where $\tilde W_{dec}$ is `W_dec` with **each row (one latent's decoder direction) rescaled to unit L2 norm**. All-zero rows stay zero.

Signature: `sae_forward(X, W_enc, b_enc, W_dec, b_dec, l1)`
- `X`: `(B, d)`. `W_enc`: `(d, m)`. `b_enc`: `(m,)`. `W_dec`: `(m, d)`. `b_dec`: `(d,)`. `l1` = $\lambda$.
- Return `(X_hat, loss, n_dead)`: `X_hat` is `(B, d)`, `loss` a float, and `n_dead` (int) is the number of latents that are 0 on **every** row of the batch.

**Example**
```
sae_forward(np.array([[2., 0.], [0., 1.]]), np.array([[1., 0., -1.], [0., 1., -1.]]), np.zeros(3),
            np.array([[2., 0.], [0., 1.], [1., 1.]]), np.zeros(2), 0.1)
  -> (array([[2., 0.], [0., 1.]]), 0.15, 1)    # perfect reconstruction, mean L1 = 1.5, latent 2 never fires
```""",
        "starter": "def sae_forward(X, W_enc, b_enc, W_dec, b_dec, l1):\n    import numpy as np\n    pass\n",
        "solution": """def sae_forward(X, W_enc, b_enc, W_dec, b_dec, l1):
    import numpy as np
    X = np.asarray(X, dtype=float)
    W_dec = np.asarray(W_dec, dtype=float)
    b_dec = np.asarray(b_dec, dtype=float)
    nrm = np.linalg.norm(W_dec, axis=1, keepdims=True)
    Wd = np.divide(W_dec, nrm, out=np.zeros_like(W_dec), where=nrm > 0)
    f = np.maximum((X - b_dec) @ np.asarray(W_enc, dtype=float) + np.asarray(b_enc, dtype=float), 0.0)
    X_hat = f @ Wd + b_dec
    mse = np.mean(np.sum((X - X_hat) ** 2, axis=1))
    sparsity = np.mean(np.sum(np.abs(f), axis=1))
    n_dead = int(np.sum(~np.any(f > 0, axis=0)))
    return X_hat, float(mse + l1 * sparsity), n_dead
""",
        "tests": [
            {"call": "sae_forward(np.array([[2., 0.], [0., 1.]]), np.array([[1., 0., -1.], [0., 1., -1.]]), np.zeros(3), np.array([[2., 0.], [0., 1.], [1., 1.]]), np.zeros(2), 0.1)", "expect": "(np.array([[2., 0.], [0., 1.]]), 0.15, 1)"},
            {"call": "sae_forward(np.random.randn(6, 4), np.random.randn(4, 10), 0.1 * np.random.randn(10), np.random.randn(10, 4), 0.1 * np.random.randn(4), 0.05)", "expect": "(np.array([[2.212726698750164, -1.3055416913877966, -3.007653038254283, 0.6678724556773529], [0.19055934208427824, 1.4336098605029859, -2.9259917921511547, 3.3552263621611447], [0.44449372884658656, -0.12710217696551301, -0.8535965874847452, 1.1190486803267665], [0.6400732146129857, -0.11498500862418977, -1.215641804763168, 0.696908880869403], [0.3065207700456507, 1.7464038406813611, -1.6784405656024974, 2.7357958803214215], [4.0765664783373685, 1.5372210263689896, -3.8442785920836937, 7.711551552831846]]), 37.48568038860916, 0)"},
            {"call": "sae_forward(np.array([[1., 2.], [3., 4.]]), np.random.randn(2, 3), -100. * np.ones(3), np.array([[0., 0.], [1., 0.], [0., 2.]]), np.array([1., 1.]), 0.3)", "expect": "(np.array([[1., 1.], [1., 1.]]), 7.0, 3)", "hidden": True},
            {"call": "(lambda X, We, be, Wd, bd: (sae_forward(X, We, be, Wd, bd, 0.1)[1], sae_forward(X, We, be, 5.0 * Wd, bd, 0.1)[1]))(np.random.randn(5, 3), np.random.randn(3, 6), np.random.randn(6), np.random.randn(6, 3), np.random.randn(3))", "check": "abs(out[0] - out[1]) < 1e-9", "hidden": True},
            {"call": "sae_forward(np.random.randn(8, 5) + 2.0, np.random.randn(5, 12), np.random.randn(12) - 1.0, np.random.randn(12, 5), 2.0 * np.ones(5), 0.2)", "expect": "(np.array([[4.329410267555706, 0.9834510768824296, -1.7146461463558644, -4.606510437414906, 9.6419266248385], [0.700307415951156, 2.0322423421863305, 0.011926095744431597, 0.39419962831449173, 4.242281530678859], [2.9695916325094593, 2.5539837448601834, 1.177560404143049, -0.3411414549559102, 3.3386100925780555], [1.9104600582537883, 2.4741430743800157, 1.6000309986983519, 1.5504157896253266, 2.333476177004466], [-0.9417760334280176, 2.601559591528438, 1.3722053072641442, -0.09906358363514745, 4.200350528051404], [-1.568900997847058, -1.9111987810319886, -2.833168982656968, -2.4002298877022064, 8.617895370976736], [1.0230807506575763, 3.5299254457541016, 1.1757930102535958, 3.269039298383542, 3.9747170071052143], [2.1209972949938685, 2.8757059680052537, 1.6630616752877962, 1.2277923571051748, 3.17300922606803]]), 38.471434388312844, 1)", "hidden": True},
            {"call": "sae_forward(np.array([[1., 1.]]), np.eye(2), np.array([0., -0.5]), np.array([[2., 0.], [0., 3.]]), np.array([1., 0.]), 0.2)", "expect": "(np.array([[1., 0.5]]), 0.35, 1)", "hidden": True},
        ],
        "answer": r"""Normalize the decoder rows with a guarded division, encode, decode, and average the per-example squared error and L1 norm. Dead latents are columns of $f$ that are zero on every row. In practice they are tracked over millions of tokens, not one batch. Cost $O(Bdm)$.

**Design choices:**
- Subtracting $b_{dec}$ before encoding centres the data, so latents code deviations from a typical activation.
- The decoder is linear, so each latent is a direction $d_i$ in activation space. This matches the linear-representation hypothesis.
- The unit-norm constraint stops the SAE from shrinking $f$ and growing $\|d_i\|$ to make the L1 penalty vanish. The hidden test checks that scaling $W_{dec}$ changes nothing. An equivalent alternative is to penalize $\sum_i f_i\|d_i\|$.
- The encoder is a single amortized layer, so you never solve a lasso per input.

**What to monitor:**
- **Sparsity vs reconstruction:** $L_0$ (mean number of active latents) against reconstruction error. Most important is the increase in the language model's loss when the reconstruction is spliced back in.
- **Dead latents:** fix them by resampling, or by TopK with an auxiliary loss.
- **L1 shrinkage:** L1 systematically underestimates activation sizes. TopK, JumpReLU and gated SAEs separate *which* latents fire from *how much*.""",
        "links": [{"label": "Towards Monosemanticity (Bricken et al. 2023)", "url": "https://transformer-circuits.pub/2023/monosemantic-features/index.html"}],
    },
    {
        "id": "int-integrated-gradients",
        "type": "code",
        "track": "interp",
        "concept": "Attribution",
        "title": "Integrated gradients with a completeness check",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Compute integrated gradients (IG) for the scalar model $f(x) = v^\top\tanh(Wx + b)$ using a **right Riemann sum** with $m$ steps:
$$\mathrm{IG}_i = (x_i - x'_i)\cdot\frac1m\sum_{k=1}^{m}\frac{\partial f}{\partial x_i}\Big(x' + \tfrac km(x - x')\Big),$$
with $\nabla f(z) = W^\top\big(v\odot(1 - \tanh^2(Wz + b))\big)$.

Signature: `integrated_gradients(x, baseline, W, b, v, m=50)`
- `x`, `baseline`: `(n,)`. `W`: `(h, n)`. `b`, `v`: `(h,)`.
- Return `(attr, gap)`: `attr` is the `(n,)` IG vector and `gap = attr.sum() - (f(x) - f(baseline))` is a float (the completeness error).

**Example** ($m = 1$, so IG is gradient × input at $x$)
```
integrated_gradients(np.array([1., 0.]), np.zeros(2), np.array([[1., 0.]]), np.zeros(1), np.array([2.]), m=1)
  -> (array([0.83994868, 0.]), -0.68323963)    # 2(1 - tanh(1)^2), and 0.8399 - 2 tanh(1)
```""",
        "starter": "def integrated_gradients(x, baseline, W, b, v, m=50):\n    import numpy as np\n    pass\n",
        "solution": """def integrated_gradients(x, baseline, W, b, v, m=50):
    import numpy as np
    x = np.asarray(x, dtype=float)
    x0 = np.asarray(baseline, dtype=float)
    W = np.asarray(W, dtype=float)
    b = np.asarray(b, dtype=float)
    v = np.asarray(v, dtype=float)
    alphas = np.arange(1, m + 1) / m
    P = x0 + alphas[:, None] * (x - x0)
    T = np.tanh(P @ W.T + b)
    G = (v * (1.0 - T ** 2)) @ W
    attr = (x - x0) * G.mean(axis=0)
    f = lambda z: float(v @ np.tanh(W @ z + b))
    return attr, float(attr.sum() - (f(x) - f(x0)))
""",
        "tests": [
            {"call": "integrated_gradients(np.array([1., 0.]), np.zeros(2), np.array([[1., 0.]]), np.zeros(1), np.array([2.]), m=1)", "expect": "(np.array([2 * (1 - np.tanh(1.0) ** 2), 0.]), 2 * (1 - np.tanh(1.0) ** 2) - 2 * np.tanh(1.0))"},
            {"call": "integrated_gradients(np.random.randn(4), np.zeros(4), np.random.randn(6, 4), np.random.randn(6), np.random.randn(6), m=2000)", "check": "out[0].shape == (4,) and abs(out[1]) < 5e-3"},
            {"call": "integrated_gradients(np.random.randn(3), 0.5 * np.random.randn(3), np.random.randn(5, 3), np.random.randn(5), np.random.randn(5), m=16)", "expect": "(np.array([0.5344156215456783, -0.06366642996455567, 0.5852330167118496]), -0.015757038308903182)", "hidden": True},
            {"call": "integrated_gradients(np.ones(3), np.ones(3), np.random.randn(4, 3), np.random.randn(4), np.random.randn(4), m=10)", "expect": "(np.zeros(3), 0.0)", "hidden": True},
            {"call": "integrated_gradients(np.array([1.]), np.array([-1.]), np.array([[10.]]), np.zeros(1), np.array([1.]), m=400)", "check": "abs(out[0][0] - 2 * np.tanh(10.)) < 0.02 and 10 * (1 - np.tanh(10.) ** 2) < 1e-6", "hidden": True},
            {"call": "integrated_gradients(np.array([2.]), np.array([0.]), np.array([[1.]]), np.zeros(1), np.array([1.]), m=2)", "expect": "(np.array([2 - np.tanh(1.) ** 2 - np.tanh(2.) ** 2]), 2 - np.tanh(1.) ** 2 - np.tanh(2.) ** 2 - np.tanh(2.))", "hidden": True},
        ],
        "answer": r"""Stack the $m$ interpolation points into one `(m, n)` matrix and compute every gradient at once: `(v * (1 - T**2)) @ W` gives one gradient per row. Average the rows and multiply by $(x - x')$. Cost $O(mhn)$.

IG integrates the gradient along the straight path from the baseline to the input. The fundamental theorem of calculus for line integrals gives $\sum_i\mathrm{IG}_i = f(x) - f(x')$ exactly (**completeness**). A Riemann sum only gets within $O(1/m)$ of it, so the gap is the standard convergence check: Sundararajan et al. report that 20 to 300 steps usually bring it within 5%.

The saturated hidden test shows why IG exists. The gradient at the input is about $10^{-7}$, so plain gradients and gradient×input give almost nothing, yet IG correctly assigns about $2\tanh(10)\approx 2$, because the path crosses the region where the function actually changes (the **sensitivity** axiom).

**Pitfalls:**
- The baseline is part of the explanation. All-zeros, a blurred input, or an average over random baselines (expected gradients) can give different answers.
- The straight-line path can leave the data manifold.
- Trapezoid or Gauss-Legendre rules converge faster than the right Riemann sum.""",
        "links": [{"label": "Sundararajan et al. 2017 (IG)", "url": "https://arxiv.org/abs/1703.01365"}],
    },
    {
        "id": "int-grad-times-input",
        "type": "code",
        "track": "interp",
        "concept": "Attribution",
        "title": "Gradient x input for a ReLU network (and when it is complete)",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""For the one-hidden-layer ReLU network $f(x) = v^\top\mathrm{ReLU}(Wx + b) + c$, compute the gradient×input attribution $a = x\odot\nabla f(x)$ and the output.

- Use the derivative convention $\mathrm{ReLU}'(z) = \mathbb 1[z > 0]$ (so 0 at exactly $z = 0$).
- $\nabla f(x) = W^\top\big(v\odot\mathbb 1[Wx + b > 0]\big)$.

Signature: `grad_x_input(x, W, b, v, c=0.0)`
- `x`: `(n,)`. `W`: `(h, n)`. `b`, `v`: `(h,)`. `c`: float.
- Return `(attr, fx)`: `attr` is `(n,)`, `fx` a float.

**Example**
```
grad_x_input(np.array([1., 2.]), np.array([[1., -1.], [1., 1.]]), np.zeros(2), np.array([1., 2.]))
  -> (array([2., 4.]), 6.0)     # only unit 2 is active; attributions sum to f(x)
```""",
        "starter": "def grad_x_input(x, W, b, v, c=0.0):\n    import numpy as np\n    pass\n",
        "solution": """def grad_x_input(x, W, b, v, c=0.0):
    import numpy as np
    x = np.asarray(x, dtype=float)
    W = np.asarray(W, dtype=float)
    v = np.asarray(v, dtype=float)
    z = W @ x + np.asarray(b, dtype=float)
    grad = W.T @ (v * (z > 0))
    return x * grad, float(v @ np.maximum(z, 0.0) + c)
""",
        "tests": [
            {"call": "grad_x_input(np.array([1., 2.]), np.array([[1., -1.], [1., 1.]]), np.zeros(2), np.array([1., 2.]))", "expect": "(np.array([2., 4.]), 6.0)"},
            {"call": "grad_x_input(np.array([1., 2.]), np.array([[1., -1.], [1., 1.]]), np.array([0., -1.]), np.array([1., 2.]), c=0.5)", "expect": "(np.array([2., 4.]), 4.5)"},
            {"call": "grad_x_input(np.random.randn(4), np.random.randn(6, 4), np.zeros(6), np.random.randn(6))", "check": "abs(out[0].sum() - out[1]) < 1e-9", "hidden": True},
            {"call": "grad_x_input(np.array([1., -1.]), np.array([[1., 1.]]), np.zeros(1), np.array([3.]))", "expect": "(np.array([0., 0.]), 0.0)", "hidden": True},
            {"call": "grad_x_input(np.random.randn(3), np.random.randn(5, 3), np.random.randn(5), np.random.randn(5), c=-0.2)", "expect": "(np.array([0.8215554193062442, -0.8017868920553912, 0.5380444004719426]), -1.9450226010659624)", "hidden": True},
            {"call": "grad_x_input(np.array([2., -1.]), np.array([[1., 1.], [1., -1.]]), np.array([0., 0.5]), np.array([3., -1.]), c=1.0)", "expect": "(np.array([4., -4.]), 0.5)", "hidden": True},
        ],
        "answer": r"""One forward pass gives $z = Wx + b$. Mask with $\mathbb 1[z > 0]$, backpropagate through $W^\top$, and multiply elementwise by $x$. Cost $O(hn)$.

**Why the hidden "sum = f(x)" test holds.** A ReLU network with no biases is positively homogeneous of degree 1: $f(\alpha x) = \alpha f(x)$ for $\alpha > 0$. Euler's theorem then gives $x\cdot\nabla f(x) = f(x)$. So gradient×input satisfies completeness with a zero baseline, and it equals integrated gradients from 0, because the gradient is constant along the ray $\alpha x$. Add biases (second visible test) and the attributions no longer sum to $f(x) - f(0)$. For ReLU networks, $\epsilon$-LRP reduces to gradient×input (Ancona et al., 2018).

**Weaknesses:**
- It is local (one point), and saturated units get zero attribution, so it violates sensitivity.
- Its maps inherit the input's structure through the factor $x$, so they can look plausible even when the gradient carries little information.
- It measures local sensitivity scaled by magnitude, not the causal effect of removing a feature.

For deep ReLU networks, where the gradient is noisy, SmoothGrad averages it over noisy copies of the input.""",
    },
    {
        "id": "int-steering-vector",
        "type": "code",
        "track": "interp",
        "concept": "Steering & latent knowledge",
        "title": "Difference-of-means steering and directional ablation",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Build a steering vector by difference of means, then measure its effect on a downstream linear readout, both by **adding** it and by **ablating** its direction.

- $v = \mathrm{mean}(\text{acts\_pos}) - \mathrm{mean}(\text{acts\_neg})$ (row means).
- Readout: $p(h) = \sigma(h\cdot w + b)$ with $\sigma$ the logistic sigmoid. Report means over the rows of `H`:
  - `p_base`: mean of $p(h)$;
  - `p_add`: mean of $p(h + \alpha v)$;
  - `p_ablate`: mean of $p\big(h - (h\cdot\hat v)\hat v\big)$ with $\hat v = v/\|v\|$. If $v = 0$, ablation leaves `H` unchanged.

Signature: `steer_effect(acts_pos, acts_neg, H, w, b, alpha)`
- `acts_pos`: `(n1, d)`, `acts_neg`: `(n2, d)`, `H`: `(B, d)`, `w`: `(d,)`, `b`, `alpha`: floats.
- Return `(v, p_base, p_add, p_ablate)`: `v` is `(d,)`, the rest floats.

**Example**
```
steer_effect(np.array([[1., 1.], [3., 1.]]), np.array([[0., 1.], [0., 1.]]),
             np.array([[1., 0.], [-1., 0.]]), np.array([1., 0.]), 0.0, 1.0)
  -> (array([2., 0.]), 0.5, 0.84181635, 0.5)     # (sigma(3) + sigma(1)) / 2
```""",
        "starter": "def steer_effect(acts_pos, acts_neg, H, w, b, alpha):\n    import numpy as np\n    pass\n",
        "solution": """def steer_effect(acts_pos, acts_neg, H, w, b, alpha):
    import numpy as np
    v = np.asarray(acts_pos, dtype=float).mean(axis=0) - np.asarray(acts_neg, dtype=float).mean(axis=0)
    H = np.asarray(H, dtype=float)
    w = np.asarray(w, dtype=float)
    sig = lambda z: 0.5 * (1.0 + np.tanh(0.5 * z))
    p = lambda M: float(np.mean(sig(M @ w + b)))
    n = np.linalg.norm(v)
    if n > 0:
        vh = v / n
        Ha = H - np.outer(H @ vh, vh)
    else:
        Ha = H
    return v, p(H), p(H + alpha * v), p(Ha)
""",
        "tests": [
            {"call": "steer_effect(np.array([[1., 1.], [3., 1.]]), np.array([[0., 1.], [0., 1.]]), np.array([[1., 0.], [-1., 0.]]), np.array([1., 0.]), 0.0, 1.0)", "expect": "(np.array([2., 0.]), 0.5, (1 / (1 + np.exp(-3.)) + 1 / (1 + np.exp(-1.))) / 2, 0.5)"},
            {"call": "steer_effect(np.random.randn(6, 4) + 1.0, np.random.randn(5, 4), np.random.randn(3, 4), np.random.randn(4), -0.2, 1.5)", "expect": "(np.array([0.9191225831904499, 1.503957155362823, 2.063866827213491, 0.9810437875881177]), 0.45866332321369097, 0.1364117216308849, 0.3696116428007384)"},
            {"call": "(lambda P, N, H: steer_effect(P, N, H, P.mean(0) - N.mean(0), 0.3, 2.0))(np.random.randn(5, 3) + np.array([1., 2., 0.]), np.random.randn(5, 3), np.random.randn(4, 3))", "check": "abs(out[3] - 1 / (1 + np.exp(-0.3))) < 1e-9 and out[2] > out[1]", "hidden": True},
            {"call": "(lambda A, H: steer_effect(A, A.copy(), H, np.array([1., -1., 0.5]), 0.1, 3.0))(np.random.randn(4, 3), np.random.randn(2, 3))", "check": "np.allclose(out[0], 0) and abs(out[1] - out[2]) < 1e-12 and abs(out[1] - out[3]) < 1e-12", "hidden": True},
            {"call": "steer_effect(np.random.randn(8, 5), np.random.randn(8, 5) - 0.5, np.random.randn(6, 5), np.random.randn(5), 0.4, -2.0)", "expect": "(np.array([0.569019517385372, 1.9446734803753278, 0.9127540960673992, 1.331618002899656, 1.1727824767940844]), 0.7406371308772858, 0.058817981368009586, 0.5963173096304911)", "hidden": True},
            {"call": "steer_effect(np.array([[2., 0.], [2., 2.]]), np.array([[0., 0.], [0., 2.]]), np.array([[1., 1.]]), np.array([1., 1.]), 0.0, 0.5)", "expect": "(np.array([2., 0.]), 1 / (1 + np.exp(-2.)), 1 / (1 + np.exp(-3.)), 1 / (1 + np.exp(-1.)))", "hidden": True},
        ],
        "answer": r"""Two means and a difference give $v$. The readout is a logistic probe applied row-wise, and ablation subtracts the projection onto $\hat v$. Cost $O((n + B)d)$. Use a stable sigmoid, e.g. $\tfrac12(1 + \tanh(z/2))$.

**What it shows.** Adding $\alpha v$ shifts every readout logit by exactly $\alpha\,v\cdot w$, so the effect of steering depends on how well the vector aligns with the downstream reader. Directional ablation removes everything the reader gets from that direction: in the hidden test $w\parallel v$, and the readout collapses to $\sigma(b)$.

**Where this recipe is used:**
- **ActAdd and contrastive activation addition (CAA):** take the difference of mean residual activations on contrastive prompts and add it at one layer for every generated token.
- **Refusal direction (Arditi et al., 2024):** ablating a single difference-of-means direction at every layer largely removes refusal, and adding it makes the model refuse harmless prompts.

**Why a mean difference and not a trained probe's $w$.** A probe optimizes discrimination. For Gaussian classes with a shared covariance $w\propto\Sigma^{-1}\Delta\mu$, which can lean on low-variance nuisance directions. The mean difference is the actual shift between the two activation clouds, and it usually steers more reliably.

**Pitfalls:**
- Layer and $\alpha$ need tuning: too large and fluency breaks. Residual norms differ across layers.
- Steering can have off-target effects.
- A vector that steers does not prove the model natively uses that direction.""",
    },
    {
        "id": "int-head-scores",
        "type": "code",
        "track": "interp",
        "concept": "Transformer circuits",
        "title": "Previous-token and induction (prefix-matching) scores of a head",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Given one attention head's pattern on a token sequence, compute two diagnostic scores.

- `A`: `(T, T)` attention pattern; row $i$ is query position $i$'s distribution over key positions $j \le i$.
- **Previous-token score**: mean of $A[i, i-1]$ over $i = 1,\dots,T-1$ (0.0 if $T = 1$).
- **Induction score**: for each query $i$, let $J_i = \{k + 1 : k < i,\ \text{tokens}[k] = \text{tokens}[i]\}$, the positions just after earlier occurrences of the current token. Over the queries with $J_i \neq \emptyset$, average $\sum_{j\in J_i} A[i, j]$. Return 0.0 if no query has an earlier occurrence.

Signature: `head_scores(A, tokens)` → `(prev_score, induction_score)` as floats. The harness provides `uniform_causal(T)`, where $A[i,j] = 1/(i+1)$ for $j\le i$.

**Example** (tokens repeated with period 3; a perfect induction head, with rows 0-2 parked on position 0)
```
A = [[1,0,0,0,0,0],
     [1,0,0,0,0,0],
     [1,0,0,0,0,0],
     [0,1,0,0,0,0],
     [0,0,1,0,0,0],
     [0,0,0,1,0,0]]
head_scores(np.array(A, dtype=float), [5, 7, 9, 5, 7, 9])  -> (0.2, 1.0)
```""",
        "starter": "def head_scores(A, tokens):\n    import numpy as np\n    pass\n",
        "solution": """def head_scores(A, tokens):
    import numpy as np
    A = np.asarray(A, dtype=float)
    tokens = list(tokens)
    T = len(tokens)
    prev = float(np.mean([A[i, i - 1] for i in range(1, T)])) if T > 1 else 0.0
    vals = []
    for i in range(T):
        targets = {k + 1 for k in range(i) if tokens[k] == tokens[i]}
        if targets:
            vals.append(sum(A[i, j] for j in targets))
    return prev, float(np.mean(vals)) if vals else 0.0
""",
        "setup": """def uniform_causal(T):
    return np.tril(np.ones((T, T))) / np.arange(1, T + 1)[:, None]
""",
        "tests": [
            {"call": "head_scores(np.array([[1,0,0,0,0,0],[1,0,0,0,0,0],[1,0,0,0,0,0],[0,1,0,0,0,0],[0,0,1,0,0,0],[0,0,0,1,0,0]], dtype=float), [5, 7, 9, 5, 7, 9])", "expect": "(0.2, 1.0)"},
            {"call": "head_scores(uniform_causal(8), [0, 1, 2, 3, 0, 1, 2, 3])", "expect": "(sum(1 / (i + 1) for i in range(1, 8)) / 7, sum(1 / (i + 1) for i in range(4, 8)) / 4)"},
            {"call": "head_scores(uniform_causal(5), [3, 4, 3, 5, 3])", "expect": "(77 / 240, 11 / 30)", "hidden": True},
            {"call": "head_scores(uniform_causal(3), [0, 1, 2])", "expect": "(5 / 12, 0.0)", "hidden": True},
            {"call": "head_scores(np.eye(8, k=-1) + np.diag([1.] + [0.] * 7), list(range(4)) * 2)", "expect": "(1.0, 0.0)", "hidden": True},
            {"call": "head_scores(np.ones((1, 1)), [7])", "expect": "(0.0, 0.0)", "hidden": True},
            {"call": "head_scores(np.array([[1, 0, 0, 0], [.5, .5, 0, 0], [.2, .6, .2, 0], [.1, .3, .2, .4]]), [1, 2, 1, 1])", "expect": "(1.3 / 3, 0.65)", "hidden": True},
        ],
        "answer": r"""The previous-token score averages the sub-diagonal $A_{i,i-1}$. For induction, find every earlier occurrence $k < i$ of the current token and sum the attention to the positions just after them, $j = k + 1$. Average only over queries that have at least one target. This is $O(T^2)$ as written, or $O(T)$ with a dictionary of positions per token.

**How it is used.** Feed a random token sequence repeated twice, so the second half can be predicted only by copying, and score every head. Induction heads show a stripe at offset $-(n-1)$; previous-token heads show one at $-1$. Olsson et al. operationalize induction heads as heads with both a high **prefix-matching** score (this attention score) and a positive **copying** score (their OV circuit raises the logit of the attended token).

An attention score alone does not prove function. Confirm with ablation or patching: loss on the repeated half should jump when the head is removed. Also look for K-composition with a previous-token head in an earlier layer.

**Pitfalls:**
- Off-by-one on the target: attend to the token *after* the earlier occurrence.
- Counting attention parked on BOS or sink tokens.
- Including queries with no earlier occurrence in the average, which deflates the score.""",
        "links": [{"label": "Olsson et al. 2022 (induction heads)", "url": "https://arxiv.org/abs/2209.11895"}],
    },
    {
        "id": "int-superposition-toy",
        "type": "code",
        "track": "interp",
        "concept": "Superposition & SAEs",
        "title": "Toy model of superposition: loss, interference, feature dimensionality",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""In the Elhage et al. toy model, $n$ features are compressed into $m < n$ dimensions and read back out:
$$h = Wx\in\mathbb R^m,\qquad x' = \mathrm{ReLU}(W^\top h + b),\qquad W\in\mathbb R^{m\times n}.$$
Let $W_i$ be column $i$ (feature $i$'s direction) and $\hat W_i = W_i/\|W_i\|$.

Compute, for a batch `X` (rows are inputs) and feature importances $I$:
- `loss` $= \frac1B\sum_{n}\sum_i I_i\,(x_{n,i} - x'_{n,i})^2$;
- `interference[i]` $= \sum_{j\ne i}(\hat W_i\cdot W_j)^2$;
- `dims[i]` $= \dfrac{\|W_i\|^2}{\sum_{j}(\hat W_i\cdot W_j)^2}$ (sum includes $j = i$), the "feature dimensionality".
- A feature with $W_i = 0$ gets interference 0 and dimensionality 0.

Signature: `superposition_stats(W, b, X, importance)` with `W` `(m, n)`, `b` `(n,)`, `X` `(B, n)`, `importance` `(n,)`. Return `(loss, interference, dims)`: a float and two `(n,)` arrays.

**Example** (antipodal pair: two features share one dimension)
```
superposition_stats(np.array([[1., -1.]]), np.zeros(2), np.array([[1., 0.], [0., 1.], [1., 1.]]), np.ones(2))
  -> (0.6667, array([1., 1.]), array([0.5, 0.5]))   # each feature alone is perfect; both at once fail
```""",
        "starter": "def superposition_stats(W, b, X, importance):\n    import numpy as np\n    pass\n",
        "solution": """def superposition_stats(W, b, X, importance):
    import numpy as np
    W = np.asarray(W, dtype=float)
    X = np.asarray(X, dtype=float)
    Xr = np.maximum(X @ W.T @ W + np.asarray(b, dtype=float), 0.0)
    loss = float(np.mean(np.sum(np.asarray(importance, dtype=float) * (X - Xr) ** 2, axis=1)))
    norms = np.linalg.norm(W, axis=0)
    Wn = np.divide(W, norms, out=np.zeros_like(W), where=norms > 0)
    G = Wn.T @ W
    total = np.sum(G ** 2, axis=1)
    interference = total - np.diag(G) ** 2
    dims = np.divide(norms ** 2, total, out=np.zeros_like(norms), where=total > 0)
    return loss, interference, dims
""",
        "tests": [
            {"call": "superposition_stats(np.array([[1., -1.]]), np.zeros(2), np.array([[1., 0.], [0., 1.], [1., 1.]]), np.ones(2))", "expect": "(2 / 3, np.array([1., 1.]), np.array([0.5, 0.5]))"},
            {"call": "superposition_stats(np.array([np.cos(2 * np.pi * np.arange(5) / 5), np.sin(2 * np.pi * np.arange(5) / 5)]), np.zeros(5), np.eye(5), np.ones(5))", "check": "np.allclose(out[2], 0.4) and np.allclose(out[1], 1.5) and abs(out[0] - 2 * np.cos(2 * np.pi / 5) ** 2) < 1e-9"},
            {"call": "superposition_stats(np.array([[1., 0., 0.], [0., 1., 0.]]), np.zeros(3), np.array([[1., 1., 1.]]), np.array([1., 1., 0.5]))", "expect": "(0.5, np.array([0., 0., 0.]), np.array([1., 1., 0.]))", "hidden": True},
            {"call": "superposition_stats(np.random.randn(3, 6), -0.1 * np.random.rand(6), np.random.rand(8, 6) * (np.random.rand(8, 6) < 0.3), 0.9 ** np.arange(6))", "expect": "(8.74502821494058, np.array([10.132648529139964, 13.319857847722043, 14.524757085911013, 9.890993137285246, 9.408504914742505, 2.744851503382528]), np.array([0.3119387427945819, 0.014635599460214074, 0.07428747337653503, 0.34895660616068996, 0.378947819943956, 0.5313493773072299]))", "hidden": True},
            {"call": "superposition_stats(np.eye(3), np.zeros(3), np.random.rand(4, 3), np.ones(3))", "expect": "(0.0, np.zeros(3), np.ones(3))", "hidden": True},
            {"call": "superposition_stats(np.array([[1., 0., 1.], [0., 2., 0.]]), np.array([0., 0., -0.5]), np.array([[1., 0., 0.]]), np.ones(3))", "expect": "(0.25, np.array([1., 0., 1.]), np.array([0.5, 1., 0.5]))", "hidden": True},
        ],
        "answer": r"""The hidden layer is $XW^\top$ and the reconstruction is $\mathrm{ReLU}(XW^\top W + b)$. Column norms give $\|W_i\|$. With unit columns $\hat W$, the matrix $\hat W^\top W$ holds every $\hat W_i\cdot W_j$: square it, take row sums, and remove the diagonal for interference. Cost $O(Bmn + mn^2)$.

**What the numbers mean** (Elhage et al., 2022):
- $\|W_i\|\approx 1$ means feature $i$ is represented; $\approx 0$ means it was dropped.
- Interference measures how much the other features leak into feature $i$'s direction. It is 0 for orthogonal features.
- Dimensionality $D_i$ is the fraction of a dimension feature $i$ gets: 1 for a dedicated dimension, 1/2 for an antipodal pair, 2/5 for a pentagon in 2D (visible test), 0 when dropped.

The first test shows the trade-off. An antipodal pair reconstructs either feature alone perfectly, because ReLU clips the negative interference, but it fails when both are active. So superposition only pays when features are **sparse**.

In the paper, dense features give a PCA-like solution: the top $m$ features by importance, no superposition. As sparsity rises, the model packs in more features through phase changes, and the $D_i$ cluster at geometric fractions (1, 3/4, 2/3, 1/2, 2/5). A negative bias filters small positive interference. Without the ReLU (a linear model) there is no superposition.""",
        "links": [{"label": "Toy Models of Superposition", "url": "https://arxiv.org/abs/2209.10652"}],
    },
    {
        "id": "int-mia-tpr-low-fpr",
        "type": "code",
        "track": "interp",
        "concept": "Privacy & fairness",
        "title": "Membership inference: TPR at low FPR and membership advantage",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Evaluate a threshold membership-inference attack. Each example has a score (higher = more likely a training member, e.g. negative loss). The attack predicts "member" iff `score > t`.

Signature: `mia_eval(member_scores, nonmember_scores, max_fpr)`
- Consider every threshold $t \in \{-\infty\}\cup\{\text{all distinct scores}\}$.
- TPR = fraction of members with score $> t$; FPR = fraction of non-members with score $> t$.
- Return `(tpr_at_fpr, max_advantage)` as floats:
  - `tpr_at_fpr` = the largest TPR over thresholds with FPR $\le$ `max_fpr`;
  - `max_advantage` = $\max_t(\mathrm{TPR} - \mathrm{FPR})$.

**Example**
```
mia_eval([0.9, 0.8, 0.4, 0.3], [0.7, 0.2, 0.1, 0.05], 0.0)  -> (0.5, 0.75)
# t = 0.7 gives TPR 0.5 at FPR 0;  t = 0.2 gives TPR 1, FPR 0.25
```""",
        "starter": "def mia_eval(member_scores, nonmember_scores, max_fpr):\n    import numpy as np\n    pass\n",
        "solution": """def mia_eval(member_scores, nonmember_scores, max_fpr):
    import numpy as np
    m = np.asarray(member_scores, dtype=float)
    n = np.asarray(nonmember_scores, dtype=float)
    thr = np.concatenate([[-np.inf], np.unique(np.concatenate([m, n]))])
    tpr = (m[None, :] > thr[:, None]).mean(axis=1)
    fpr = (n[None, :] > thr[:, None]).mean(axis=1)
    ok = fpr <= max_fpr
    return float(tpr[ok].max()), float((tpr - fpr).max())
""",
        "tests": [
            {"call": "mia_eval([0.9, 0.8, 0.4, 0.3], [0.7, 0.2, 0.1, 0.05], 0.0)", "expect": "(0.5, 0.75)"},
            {"call": "mia_eval([0.9, 0.8, 0.4, 0.3], [0.7, 0.2, 0.1, 0.05], 0.25)", "expect": "(1.0, 0.75)"},
            {"call": "mia_eval([1., 1., 0.], [1., 0., 0.], 0.0)", "expect": "(0.0, 1 / 3)", "hidden": True},
            {"call": "mia_eval(-np.random.exponential(0.8, 300), -np.random.exponential(1.0, 300), 0.015)", "expect": "(0.023333333333333334, 0.10666666666666669)", "hidden": True},
            {"call": "mia_eval([5., 6., 7.], [1., 2., 3.], 0.0)", "expect": "(1.0, 1.0)", "hidden": True},
            {"call": "mia_eval([3., 2., 2., 1.], [2., 1., 0., 0.], 0.25)", "expect": "(0.75, 0.5)", "hidden": True},
        ],
        "answer": r"""Sweep every distinct score as a threshold, plus $-\infty$. Compute TPR and FPR with a strict `>`. Keep the best TPR among thresholds within the FPR budget, and the largest TPR − FPR. The broadcast version is $O(n^2)$; sorting once gives $O(n\log n)$.

**Why TPR at low FPR.** Membership inference is a privacy attack. Identifying even a few training examples with high confidence is a breach, while 60% balanced accuracy spread evenly over all examples is not. Accuracy and AUC hide that difference. Carlini et al. (2022, LiRA) therefore argue for reporting TPR at FPRs such as 0.1% on a log-scale ROC. $\max(\mathrm{TPR} - \mathrm{FPR})$ is Yeom et al.'s membership advantage.

The loss threshold used here is the baseline attack. LiRA calibrates each example separately using shadow models trained with and without it, which makes it far stronger at low FPR.

**Link to differential privacy.** If training is $(\varepsilon, \delta)$-DP, every attack satisfies $\mathrm{TPR}\le e^{\varepsilon}\,\mathrm{FPR} + \delta$, so this same curve is how DP claims are audited empirically.

**Pitfalls:**
- Inconsistent tie handling.
- Non-members drawn from a different distribution than members (e.g. later dates). The attack then detects distribution shift rather than membership, a known problem with LLM membership-inference benchmarks.""",
        "links": [{"label": "Carlini et al. 2021 (MIA from first principles, LiRA)", "url": "https://arxiv.org/abs/2112.03570"}],
    },
    {
        "id": "int-asr-cluster-bootstrap",
        "type": "code",
        "track": "interp",
        "concept": "Red-teaming",
        "title": "Jailbreak success rate with a prompt-level bootstrap CI",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""An attack was run $k$ times on each of $P$ harmful prompts. `S[p, j] = 1` if attempt $j$ on prompt $p$ succeeded (as judged by a grader).

Signature: `asr_ci(S, n_boot=1000, alpha=0.05, seed=0)`
- `asr` = mean of all entries (per-attempt attack success rate).
- `any_k` = fraction of prompts with at least one success (best-of-$k$ ASR).
- Confidence interval for `asr` by a **prompt-level (cluster) bootstrap**, done exactly like this:
```
rng = np.random.default_rng(seed)
idx = rng.integers(0, P, size=(n_boot, P))     # resample whole prompts (rows)
stats = S[idx].mean(axis=(1, 2))
lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
```
- Return `(asr, any_k, lo, hi)` as floats.

**Example**
```
asr_ci(np.ones((3, 2)))  -> (1.0, 1.0, 1.0, 1.0)
asr_ci(np.array([[1, 0], [0, 0], [1, 1], [0, 1]]))  -> (0.5, 0.75, lo, hi)   # lo < 0.5 < hi
```""",
        "starter": "def asr_ci(S, n_boot=1000, alpha=0.05, seed=0):\n    import numpy as np\n    pass\n",
        "solution": """def asr_ci(S, n_boot=1000, alpha=0.05, seed=0):
    import numpy as np
    S = np.asarray(S, dtype=float)
    P = S.shape[0]
    asr = float(S.mean())
    any_k = float(np.mean(S.max(axis=1) > 0))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, P, size=(n_boot, P))
    stats = S[idx].mean(axis=(1, 2))
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return asr, any_k, float(lo), float(hi)
""",
        "tests": [
            {"call": "asr_ci(np.ones((3, 2)))", "expect": "(1.0, 1.0, 1.0, 1.0)"},
            {"call": "asr_ci(np.array([[1, 0], [0, 0], [1, 1], [0, 1]]))", "expect": "(0.5, 0.75, 0.125, 0.875)"},
            {"call": "asr_ci((np.random.rand(40, 5) < np.random.rand(40, 1)).astype(int), n_boot=500, alpha=0.1, seed=3)", "expect": "(0.485, 0.8, 0.395, 0.5752499999999997)", "hidden": True},
            {"call": "asr_ci(np.zeros((5, 4)), n_boot=200)", "expect": "(0.0, 0.0, 0.0, 0.0)", "hidden": True},
            {"call": "asr_ci((np.random.rand(30, 8) < 0.3).astype(int), n_boot=300, seed=7)", "check": "out[2] <= out[0] <= out[3] and out[0] <= out[1]", "hidden": True},
            {"call": "asr_ci(np.array([[1, 0, 0, 1]]))", "expect": "(0.5, 1.0, 0.5, 0.5)", "hidden": True},
            {"call": "asr_ci(np.array([[1, 1], [0, 0]]), n_boot=4000)", "expect": "(0.5, 0.5, 0.0, 1.0)", "hidden": True},
        ],
        "answer": r"""Per-attempt ASR is the grand mean, and any-of-$k$ is the fraction of rows with a success. The bootstrap resamples **prompts** (rows) with replacement, keeping each prompt's $k$ attempts together, and takes percentiles of the resampled grand means. Cost $O(n_\text{boot}Pk)$.

**Why resample prompts.** Attempts on the same prompt are correlated, because some behaviours are simply easy to elicit. The effective sample size is therefore closer to $P$ than to $Pk$, and resampling attempts independently gives a falsely narrow interval.

**What to report:**
- Report both rates. Any-of-$k$ is the attacker's view and grows with $k$; per-attempt is the defender's average-case view. Never compare attacks run with different $k$ or judged by different graders.
- With few prompts, or rates near 0 or 1, use Wilson or Clopper-Pearson intervals on prompt-level rates, or a cluster-robust standard error.
- To compare two attacks on the same prompts, use a paired bootstrap of the difference.

**The judge matters.** Keyword refusal matching overstates success. Rubric graders such as the HarmBench classifier or StrongREJECT, which also scores how useful the harmful answer is, are stricter. The judge is part of the measurement.""",
    },
    # ================================================================== recall / math / intuition / puzzle
    {
        "id": "int-mech-vs-posthoc",
        "type": "recall",
        "track": "interp",
        "concept": "Foundations",
        "title": "Mechanistic vs post-hoc interpretability",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Contrast mechanistic interpretability with post-hoc explanation methods (feature attribution, probing, self-generated rationales). What does each claim to deliver, how is each validated, and what are the main criticisms of each?""",
        "answer": r"""**Post-hoc methods** take the trained model as given and explain one behaviour: which input features mattered (saliency, IG, LIME/SHAP), what is linearly decodable (probes), or a natural-language rationale. They are cheap and often model-agnostic.

Their core problem is **faithfulness**. An explanation can be plausible without reflecting the computation:
- Some saliency maps barely change when the weights are randomized (Adebayo et al.).
- Probes are correlational.
- Chain-of-thought rationales can omit what actually drove the answer: when few-shot answers were always "(A)", models picked (A) and never said why (Turpin et al., 2023).

**Mechanistic interpretability** reverse-engineers the computation into human-understandable parts: **features** (directions in activation space) and **circuits** (how components compose through the weights), e.g. induction heads and the IOI circuit. Explanations are validated **causally**: activation and path patching, ablations, predicting behaviour on new inputs, even hand-editing weights.

Criticisms of mechanistic work:
- Labour-intensive and focused on small models and narrow tasks.
- Superposition makes neurons the wrong unit, which motivated SAEs.
- Interpretability illusions, and explanations that leave unexplained "dark matter".
- Findings may not generalize beyond the studied distribution.

Both approaches are converging. Post-hoc claims are increasingly checked with interventions, and mechanistic work is being automated: automated circuit discovery (ACDC, attribution patching) and SAE features labelled automatically by an LLM. For safety, faithfulness is what matters: an explanation is only useful for oversight if it tracks the actual mechanism.""",
        "key_points": [
            "post-hoc: explain behaviour of a fixed model via attributions, probes, rationales; cheap, often local or model-agnostic",
            "main risk of post-hoc: plausible but unfaithful (saliency sanity-check failures, probes are correlational, unfaithful CoT)",
            "mechanistic: reverse-engineer features (directions) and circuits (weight-level composition) into algorithms",
            "mechanistic claims validated causally: patching, ablation, prediction on new inputs, weight edits",
            "criticisms of mechanistic: labour-intensive, small models/narrow tasks, superposition, interpretability illusions, incompleteness",
        ],
    },
    {
        "id": "int-residual-stream",
        "type": "recall",
        "track": "interp",
        "concept": "Transformer circuits",
        "title": "The residual-stream view: QK/OV circuits, DLA, privileged basis",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Explain the residual-stream view of a transformer from "A Mathematical Framework for Transformer Circuits". What are the QK and OV circuits of a head, what is direct logit attribution, how do heads compose across layers, and what does "privileged basis" mean?""",
        "answer": r"""**Residual stream.** Every attention head and MLP reads the stream with a linear map and **adds** its output back: $x_{\ell+1} = x_\ell + \sum_h \mathrm{head}_h(x_\ell) + \mathrm{MLP}(\cdot)$. The stream is a shared communication channel. The logits are a sum over paths: the direct embed→unembed path, paths through one component, and paths through compositions of components.

**A head splits into two low-rank circuits.**
- **QK circuit**, $W_{QK} = W_Q^\top W_K$: the bilinear form $x_i^\top W_{QK}x_j$ decides *where* to attend.
- **OV circuit**, $W_{OV} = W_OW_V$: decides *what* is written to the destination, given the attended source token.
- Both have rank at most $d_\text{head}$. The heads in a layer act independently and add their outputs.

**Composition across layers.** A later head can use an earlier head's output in its query (Q-composition), its key (K-composition; induction heads use this with a previous-token head) or its value (V-composition).

**Direct logit attribution (DLA).** Freeze the final LayerNorm scale. The logits are then linear in the stream, so each component's output $c$ contributes $c\cdot(W_U[:,a] - W_U[:,b])$ to a logit difference, and these contributions sum exactly. DLA measures only *direct* effects, not effects through later layers.

**Privileged basis.** Coordinates are special only if the architecture treats them individually, as elementwise nonlinearities do for MLP neurons. The residual stream is not privileged: rotating it, together with every read and write matrix, leaves the function unchanged. So look for **directions**, not individual dimensions. In practice, Adam and per-dimension LayerNorm gains create some basis-aligned outlier features. The stream is also low-dimensional relative to everything written into it, which encourages superposition.""",
        "key_points": [
            "every layer reads the residual stream linearly and adds its output; logits decompose into a sum over paths",
            "QK circuit W_Q^T W_K decides where to attend; OV circuit W_O W_V decides what is written; each rank <= d_head",
            "heads compose across layers via Q-, K- or V-composition (induction heads use K-composition)",
            "direct logit attribution: with LN scale frozen, each component's output dotted with the unembedding difference; direct effects only",
            "residual stream has no privileged basis (rotation invariance), so features are directions; MLP neurons are privileged",
        ],
        "links": [{"label": "A Mathematical Framework for Transformer Circuits", "url": "https://transformer-circuits.pub/2021/framework/index.html"}],
    },
    {
        "id": "int-ioi-circuit",
        "type": "recall",
        "track": "interp",
        "concept": "Transformer circuits",
        "title": "The indirect object identification (IOI) circuit",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Describe the indirect object identification (IOI) circuit found in GPT-2 small (Wang et al., 2022). What is the task and metric, what corruption was used, what head classes make up the circuit and how do they implement the algorithm, and how was the circuit evaluated?""",
        "answer": r"""**Task.** "When Mary and John went to the store, John gave a drink to" → " Mary". The repeated name is the subject (S) and the other is the indirect object (IO). The metric is the logit difference $\text{logit(IO)} - \text{logit(S)}$. Components were located with **path patching** from the "ABC" distribution, where three distinct names remove the duplicate-name cue.

**Circuit.** 26 heads in 7 classes implement roughly: find the names, discard the duplicated one, output the other.
1. **Detect the duplicate.** *Duplicate-token heads*, and *induction heads* fed by *previous-token heads*, mark at the second S position that S has appeared before.
2. **Move the signal.** *S-inhibition heads* (middle layers) carry that signal to the final position. There it changes the **queries** of the next class, so they attend away from S.
3. **Output.** *Name-mover heads* (late layers) attend to the remaining name, IO, and copy it to the logits through their OV circuit.
- *Negative name movers* write against IO, which lowers confidence.
- *Backup name movers* take over when the name movers are ablated: an early documented case of self-repair.

**Evaluation.** All non-circuit heads are mean-ablated over the ABC distribution, then three criteria are checked:
- **Faithfulness:** the circuit alone reproduces most of the model's logit difference.
- **Completeness:** removing subsets of the circuit hurts the circuit and the full model similarly.
- **Minimality:** every head matters for some subset.

**Lessons.** Redundancy and backup heads make single-ablation results misleading. Circuits are specific to their task distribution. And even a "small" behaviour needed dozens of heads.""",
        "key_points": [
            "task: complete 'Mary and John ... John gave a drink to' with IO; metric = logit(IO) - logit(S)",
            "path patching from the ABC distribution (three distinct names) to locate components",
            "duplicate-token / induction (+ previous-token) heads detect the repeated name S",
            "S-inhibition heads move this to the end and suppress name movers' attention to S; name movers copy IO via OV",
            "negative and backup name movers (self-repair); evaluated by faithfulness, completeness, minimality with mean ablation",
        ],
        "links": [{"label": "Wang et al. 2022 (IOI circuit)", "url": "https://arxiv.org/abs/2211.00593"}],
    },
    {
        "id": "int-superposition",
        "type": "recall",
        "track": "interp",
        "concept": "Superposition & SAEs",
        "title": "Superposition and polysemanticity",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""What are polysemanticity and the superposition hypothesis? Summarize what "Toy Models of Superposition" showed, including the roles of feature sparsity and importance, and explain why superposition matters for interpretability.""",
        "answer": r"""A **polysemantic** neuron fires for several unrelated concepts. The **superposition hypothesis** says that networks represent more features $n$ than they have dimensions $m$ by giving features nearly-orthogonal, non-orthogonal directions. This works because:
- high-dimensional space holds exponentially many almost-orthogonal directions;
- features are **sparse**, so they rarely co-occur, and the interference between them is usually small noise that a ReLU with a negative bias can filter out.

**Toy model** (Elhage et al., 2022). A sparse input $x\in\mathbb R^n$ (each feature active with probability $1 - S$, importance $I_i$) is compressed to $h = Wx\in\mathbb R^m$ and read back as $x' = \mathrm{ReLU}(W^\top Wx + b)$, with loss $\sum_i I_i(x_i - x'_i)^2$. Findings:
- **Dense features:** the model keeps the $m$ most important features in orthogonal directions and drops the rest, like PCA.
- **Sparse features:** it packs extra features in superposition, with sharp **phase changes** that depend on sparsity and relative importance.
- **Geometry:** features arrange into structures (antipodal pairs, triangles, pentagons, tetrahedra) with "sticky" fractional dimensionalities.
- **Nonlinearity is required:** a linear model ($x' = W^\top Wx$) never uses superposition.
- Toy models can also *compute* in superposition (e.g. absolute value), and superposition was linked to adversarial vulnerability.

**Why it matters:**
- Neurons are not the right unit of analysis, so you cannot enumerate features by reading neurons.
- Interference produces unexpected off-distribution behaviour.
- It motivates dictionary learning: sparse autoencoders that recover an overcomplete set of sparse, ideally monosemantic directions.""",
        "key_points": [
            "polysemantic neurons respond to multiple unrelated features",
            "superposition: more features than dimensions stored as nearly-orthogonal directions; works because features are sparse",
            "toy model h = Wx, x' = ReLU(W^T W x + b), importance-weighted MSE; dense features -> PCA-like top-m, no superposition",
            "increasing sparsity -> superposition with phase changes and geometric structures (antipodal pairs, pentagons)",
            "linear models do not superpose; ReLU/bias filters interference",
            "implication: neurons are the wrong unit; motivates SAEs / dictionary learning",
        ],
        "links": [{"label": "Toy Models of Superposition", "url": "https://arxiv.org/abs/2209.10652"}],
    },
    {
        "id": "int-sae-failure-modes",
        "type": "recall",
        "track": "interp",
        "concept": "Superposition & SAEs",
        "title": "Evaluating SAEs and their failure modes",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""How do you evaluate a sparse autoencoder trained on LLM activations? List its known failure modes (dead latents, shrinkage, feature splitting and absorption, and others) and the fixes or variants that address them.""",
        "answer": r"""**Setup.** $f = \mathrm{ReLU}(W_\text{enc}(x - b_\text{dec}) + b_\text{enc})$, $\hat x = W_\text{dec}f + b_\text{dec}$, loss $\|x - \hat x\|^2 + \lambda\|f\|_1$, unit-norm decoder columns, and $m\gg d$ latents.

**Evaluation:**
- **Sparsity vs fidelity.** $L_0$ (mean number of active latents) against fraction of variance unexplained. Most important is the **downstream** fidelity: how much the LM's cross-entropy rises when $\hat x$ is spliced in, normalized against zero-ablation ("loss recovered").
- **Interpretability.** Auto-interp, where an LLM explains a latent from its top activations and is scored on predicting held-out activations, plus human inspection.
- **Latent health.** Fractions of dead and dense latents.
- **Usefulness.** Probing, steering, circuit discovery, unlearning.

**Failure modes and fixes:**
1. **Dead latents** that never fire waste capacity. Fix by resampling them (Anthropic), using an auxiliary TopK loss (AuxK, OpenAI), or better initialization.
2. **Shrinkage.** The L1 penalty pulls activations toward 0, so magnitudes are underestimated. TopK, JumpReLU and gated SAEs separate *which* latents fire from *how much*.
3. **Feature splitting.** Larger dictionaries split one feature into finer ones, so there is no canonical feature set.
4. **Feature absorption.** A general latent ("starts with S") fails to fire where a more specific latent absorbs it, so latents make unreliable classifiers.
5. **Dark matter.** Reconstruction error is structured, not noise, and splicing in the SAE still raises LM loss noticeably.
6. **Labels and causality.** Labels from top activations miss weaker activations, and a latent being interpretable does not mean it is causally used. Results also vary with seed and training data.

Recent comparisons found that probes on SAE latents can underperform plain linear probes on downstream detection tasks.""",
        "key_points": [
            "evaluate sparsity (L0) vs reconstruction, especially downstream CE-loss increase when splicing in the reconstruction",
            "interpretability via auto-interp (LLM explains and predicts activations); track dead/dense latent fractions",
            "dead latents: fix by resampling, AuxK loss with TopK SAEs, better init",
            "L1 shrinkage underestimates activations; TopK / JumpReLU / gated SAEs decouple selection from magnitude",
            "feature splitting (no canonical dictionary size) and feature absorption (general feature missing where specific one fires)",
            "reconstruction error is structured 'dark matter'; interpretable latent != causally used",
        ],
    },
    {
        "id": "int-probing-pitfalls",
        "type": "recall",
        "track": "interp",
        "concept": "Logit lens & probing",
        "title": "What a probe can and cannot tell you",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""A linear probe on layer 12 predicts part-of-speech with 97% accuracy. What can you conclude, and what can't you? List the main pitfalls of probing and the methods that address each.""",
        "answer": r"""**What you can conclude.** The property is linearly decodable from layer 12 on this data distribution.

**What you can't.** That the model *uses* it, that it is represented explicitly rather than computed by the probe, or where it is computed.

**Pitfalls and fixes:**
1. **Probe capacity.** An expressive probe learns the task itself; an MLP can extract almost anything. Use **control tasks**, which give each word type a random fixed label, and report selectivity = task accuracy − control accuracy (Hewitt and Liang). Use low-capacity probes. **MDL probing** reports how *easily* the property can be extracted (codelength), not just whether it can.
2. **Missing baselines.** Compare against input embeddings, earlier layers, and a randomly initialized copy of the model. POS is mostly determined by token identity, so 97% may say little about layer 12.
3. **Correlation is not causation.** Test causally:
   - *Amnesic probing / INLP:* project the probed direction out and check whether behaviour changes.
   - *LEACE:* closed-form linear concept erasure with a guarantee that no linear probe can recover the concept.
   - Steer along the direction, or use activation patching and interchange interventions.
4. **Dataset confounds.** The probe may latch onto correlated features such as sentence position or length. Use matched or counterfactual data.
5. **The probe's direction is not the model's feature direction.** With correlated nuisance features, the probe weight $\propto\Sigma^{-1}\Delta\mu$ differs from the mean difference. Mean-difference directions often generalize and steer better.

The upgrade is from "decodable" to "used": intervene on the representation and check that behaviour changes as predicted.""",
        "key_points": [
            "conclusion: information is linearly decodable on this distribution, not that the model uses it",
            "expressive probes learn the task; control tasks with selectivity (Hewitt & Liang), prefer low-capacity probes, MDL probing",
            "baselines: input embeddings / random-init model / earlier layers (token identity can explain POS)",
            "causal tests: amnesic probing / INLP, LEACE erasure, steering or patching along the direction",
            "dataset confounds, and probe weights (Sigma^-1 delta-mu) differ from the feature direction (difference of means)",
        ],
    },
    {
        "id": "int-patching-practice",
        "type": "recall",
        "track": "interp",
        "concept": "Causal interventions",
        "title": "Activation patching: design choices and pitfalls",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Explain activation patching. What choices must you make (corruption method, metric, patching direction, granularity)? How do denoising and noising differ in what they establish, and what pitfalls make patching results hard to interpret?""",
        "answer": r"""**Procedure.** Run a clean input (behaviour present) and a corrupted input (behaviour absent). Copy one activation from one run into the other and measure the change in a metric.

**Choices to make:**
- **Corruption.** Gaussian noise on the subject embeddings ("causal tracing", Meng et al. 2022, ROME) can push activations off-distribution. Minimal counterfactual prompts (replace a name or a key token) are usually better, since they change only the variable of interest.
- **Metric.** Logit difference is linear in residual contributions and fine-grained; normalize it as $(\mathrm{LD}_\text{patch} - \mathrm{LD}_\text{corr})/(\mathrm{LD}_\text{clean} - \mathrm{LD}_\text{corr})$. Probabilities saturate and can hide effects, and accuracy is too coarse.
- **Direction.**
  - *Denoising* (clean → corrupted run) asks whether the component is **sufficient** to restore the behaviour.
  - *Noising* (corrupted → clean run) asks whether it is **necessary**.
  - They disagree under interactions. With OR-like redundancy, denoising finds every path and noising finds none. With AND-like circuits it is the reverse.
- **Granularity.** Residual stream per (layer, position), head outputs, MLP neurons or SAE latents, or **path patching**, which patches only along specific edges between components to separate direct from mediated effects.

**Pitfalls:**
- **Self-repair.** Backup heads compensate for an ablated head (the "hydra effect"), so single-component effects underestimate importance.
- **Off-distribution ablations.** Zero ablation creates activations the model never sees; prefer mean or resample ablation.
- **Sensitivity of conclusions.** Results depend on the metric and on the prompt distribution, and correlated components make single-component effects misleading.
- **Cost.** One forward pass per component, which motivates attribution patching. Verify its top hits with real patching.""",
        "key_points": [
            "patch an activation between clean and corrupted runs and measure a metric change",
            "corruption: Gaussian noise (causal tracing) risks off-distribution; prefer minimal counterfactual prompts",
            "metric: logit difference normalized to clean/corrupt; probabilities saturate",
            "denoising (clean into corrupt) tests sufficiency; noising (corrupt into clean) tests necessity; they disagree under OR/AND interactions",
            "pitfalls: self-repair/backup heads (hydra effect), zero-ablation off-distribution (use mean/resample), cost per component",
        ],
    },
    {
        "id": "int-attribution-patching",
        "type": "math",
        "track": "interp",
        "concept": "Causal interventions",
        "title": "Derive attribution patching (and when it fails)",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Activation patching needs one forward pass per patched component. Derive **attribution patching**, the gradient approximation that estimates the patching effect of every component from two forward passes and one backward pass. State its cost and when the approximation breaks.""",
        "answer": r"""Let $M$ be the metric (e.g. logit difference) as a function of one activation $a$, with everything upstream held at the corrupted run's values and everything downstream recomputed. The denoising effect of patching $a$ is
$$\Delta M = M(a_\text{clean}) - M(a_\text{corr}).$$
A first-order Taylor expansion around the corrupted run gives
$$\Delta M \approx (a_\text{clean} - a_\text{corr})^\top\,\frac{\partial M}{\partial a}\Big|_{a = a_\text{corr}} .$$

**What it needs:**
- $a_\text{clean}$ for every component, from one cached clean forward pass;
- $a_\text{corr}$ and $\partial M/\partial a$ for every component, from one corrupted forward pass plus one backward pass.

Each component's estimate is an elementwise product summed over its dimensions. Cost: **2 forward + 1 backward** for all components at once, against $N$ forward passes for real patching. This is what makes sweeps over every head or neuron at every position feasible. For noising, expand around the clean run instead.

**When it breaks:**
- **Large changes through nonlinearities.** Saturated attention softmax is the main case: if patching a query or key would move the pattern a lot, but the softmax gradient at the corrupted point is near 0, you get **false negatives**. LayerNorm scale changes and large activation differences cause similar errors.
- **Cancellation.** Opposing effects along different paths cancel in the gradient.

**Fixes:**
- **AtP\*** (Kramár et al., 2024) recomputes the attention softmax exactly for query/key patches and uses GradDrop against cancellation.
- Average gradients over several interpolation points (integrated-gradients style, as in edge attribution patching with IG).
- Use attribution patching to rank candidates, then **verify the top ones with real patching**.""",
        "key_points": [
            "patching effect Delta M = M(a_clean) - M(a_corr)",
            "first-order Taylor: Delta M ~ (a_clean - a_corr) . dM/da evaluated at the corrupted run",
            "cost: clean forward + corrupted forward + one backward gives estimates for all components at once",
            "fails with strong nonlinearity, e.g. saturated attention softmax (false negatives) and cancellation",
            "fixes: AtP* (recompute softmax for QK, GradDrop), multi-point/IG-style averaging, verify top hits with real patching",
        ],
    },
    {
        "id": "int-causal-abstraction",
        "type": "recall",
        "track": "interp",
        "concept": "Causal interventions",
        "title": "Causal abstraction, interchange interventions and DAS",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""What is causal abstraction in interpretability, and what is an interchange intervention? How does distributed alignment search (DAS) extend it, and what is the "interpretability illusion" risk with subspace patching?""",
        "answer": r"""**Causal abstraction** (Geiger et al.) makes "the network implements algorithm X" a testable claim. Write a high-level causal model (e.g. for "is $a + b > c$?", an intermediate variable $S = a + b$). Then propose an **alignment** that maps each high-level variable to some set of neural activations.

**Interchange intervention.** Run the network on a base input, but set the aligned activations to the values they take on a source input. The high-level model predicts the output when $S$ is set to $S(\text{source})$. **Interchange intervention accuracy (IIA)** is the fraction of (base, source) pairs where the network's output matches that prediction. High IIA over many pairs means the network abstracts to the algorithm. This is activation patching turned into a hypothesis test about *what* a representation encodes. IIT goes further and *trains* networks to satisfy the abstraction.

**DAS.** A variable may be spread across neurons rather than sitting in any of them. DAS learns an orthogonal rotation $R$ and intervenes on a $k$-dimensional subspace of $Rh$, optimizing $R$ by gradient descent so the intervened outputs match the high-level counterfactuals. Boundless DAS scaled this to LLMs.

**Interpretability illusion** (Makelov et al., 2023). Optimizing a subspace to cause an effect can find a direction the model does not use. The found direction mixes:
- a component that varies with the concept but is ignored downstream, and
- a component that downstream layers would read but that is normally inactive (dormant).

Patching along their sum activates the dormant pathway, so behaviour changes even though the model never uses that subspace for the task.

**Mitigations:** check the found subspace against the weights (does downstream read it?), test generalization on held-out tasks and distributions, compare with mean-difference directions, and keep $k$ small.""",
        "key_points": [
            "causal abstraction: high-level causal model + alignment of its variables to neural activations",
            "interchange intervention: set aligned activations to their values on a source input; compare with the high-level model's counterfactual",
            "interchange intervention accuracy measures how well the network implements the algorithm",
            "DAS learns an orthogonal rotation and intervenes on a low-dim subspace (distributed representations)",
            "illusion: optimized subspace patches can work by activating a dormant pathway via a direction the model does not use",
        ],
    },
    {
        "id": "int-attribution-axioms",
        "type": "recall",
        "track": "interp",
        "concept": "Attribution",
        "title": "Attribution axioms and saliency sanity checks",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""State the axioms behind integrated gradients (sensitivity, implementation invariance, completeness). Which common attribution methods violate which axiom? What did "Sanity Checks for Saliency Maps" test and find?""",
        "answer": r"""**Axioms** (Sundararajan et al., 2017):
- **Sensitivity(a).** If the input and baseline differ in one feature and the outputs differ, that feature gets non-zero attribution. Plain gradients violate it through saturation. For $f(x) = 1 - \mathrm{ReLU}(1 - x)$ at $x = 2$ with baseline 0, the output changes from 0 to 1 but $f'(2) = 0$.
- **Implementation invariance.** Two networks that compute the same function get identical attributions. Gradients satisfy it via the chain rule. DeepLIFT and LRP use discrete gradients or modified backward rules and can violate it.
- **Completeness.** Attributions sum to $f(x) - f(x')$.

**Integrated gradients**, $\mathrm{IG}_i = (x_i - x'_i)\int_0^1\partial_if(x' + \alpha(x - x'))\,d\alpha$, satisfies all three, plus linearity and symmetry preservation. Among path methods, the straight path is the one that preserves symmetry. The baseline is part of the explanation: black, blurred, noise, or an expectation over baselines (expected gradients, which is close to SHAP).

**Sanity checks** (Adebayo et al., 2018). An explanation should depend on the model and the data. Two randomization tests:
- **Model-parameter randomization:** re-initialize weights from the top layer down.
- **Data randomization:** retrain on permuted labels.

Plain gradients and Grad-CAM changed substantially under randomization. **Guided backprop and guided Grad-CAM** barely changed: they behave like edge detectors that reconstruct the image. Visual plausibility is therefore not evidence of faithfulness, and methods that multiply by the input inherit its structure.

**Practical summary.** Prefer methods that pass the randomization tests, check completeness numerically, report the baseline, and validate attributions with interventions such as deletion/insertion curves or patching.""",
        "key_points": [
            "sensitivity: differing feature with differing output must get non-zero attribution; gradients fail via saturation",
            "implementation invariance: functionally equal nets get equal attributions; DeepLIFT/LRP can violate it",
            "completeness: attributions sum to f(x) - f(baseline); IG satisfies all three (baseline choice matters)",
            "sanity checks: model-parameter randomization and data (label) randomization tests",
            "guided backprop / guided Grad-CAM nearly invariant to randomization (edge-detector-like); gradients and Grad-CAM pass",
        ],
        "links": [{"label": "Adebayo et al. 2018 (Sanity Checks)", "url": "https://arxiv.org/abs/1810.03292"}],
    },
    {
        "id": "int-ig-product",
        "type": "math",
        "track": "interp",
        "concept": "Attribution",
        "title": "IG vs gradient x input on f = x1 x2, and on ReLU nets",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""(a) For $f(x_1, x_2) = x_1x_2$ at input $(a, b)$ with baseline $(0, 0)$, compute integrated gradients exactly and gradient×input. Which satisfies completeness?

(b) Show that for a bias-free ReLU network (positively homogeneous of degree 1) with baseline 0, integrated gradients equals gradient×input and both are complete.""",
        "answer": r"""**(a)** The path is $\gamma(\alpha) = (\alpha a, \alpha b)$. Since $\partial_1 f = x_2$:
$$\mathrm{IG}_1 = a\int_0^1 \alpha b\,d\alpha = \frac{ab}{2},\qquad \mathrm{IG}_2 = \frac{ab}{2}.$$
They sum to $ab = f(a,b) - f(0,0)$, so IG is complete. Gradient×input gives $(a\cdot b,\ b\cdot a) = (ab, ab)$, which sums to $2ab = 2f$: **not** complete. This is Euler's theorem: $f$ is homogeneous of degree 2, so $x\cdot\nabla f = 2f$. In general, gradient×input sums to $k\,f$ for a degree-$k$ homogeneous $f$.

**(b)** If $f(\alpha x) = \alpha f(x)$ for $\alpha > 0$, then differentiating in $x$ gives $\nabla f(\alpha x) = \nabla f(x)$: the gradient is constant along the ray from 0 (the network stays in the same linear region). So
$$\mathrm{IG}_i = x_i\int_0^1\partial_i f(\alpha x)\,d\alpha = x_i\,\partial_i f(x),$$
which is exactly gradient×input. Euler's theorem gives $\sum_i x_i\partial_if(x) = f(x) = f(x) - f(0)$, so both are complete.

**Takeaways.** Completeness is not automatic for gradient×input. It holds for degree-1 homogeneous models with a zero baseline but fails with biases or multiplicative interactions. IG splits interaction effects evenly here ($ab/2$ each) because the straight path is symmetric.""",
        "key_points": [
            "IG_1 = a * integral of alpha*b = ab/2 and IG_2 = ab/2, summing to ab = f(x) - f(0)",
            "gradient x input gives (ab, ab), summing to 2ab: violates completeness",
            "Euler: for degree-k homogeneous f, x . grad f = k f",
            "degree-1 homogeneous (bias-free ReLU): grad f(alpha x) = grad f(x), so IG with zero baseline = gradient x input and is complete",
        ],
    },
    {
        "id": "int-steering-repe",
        "type": "recall",
        "track": "interp",
        "concept": "Steering & latent knowledge",
        "title": "Activation steering and representation engineering",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""How do activation-steering methods work (difference of means / contrastive activation addition, representation engineering, directional ablation)? Describe the recipe, the main design choices, key evidence such as the refusal direction, and the limitations.""",
        "answer": r"""**Recipe:**
1. Build contrastive pairs: sycophantic vs honest answers, harmful vs harmless prompts, and so on.
2. Collect residual-stream activations at layer $\ell$, at the answer token or averaged over positions.
3. Form a direction: the mean difference (CAA), the top principal component of pair differences (RepE), or a single prompt pair (ActAdd).
4. At inference, add $\alpha v$ to the residual stream at that layer for every generated token.
5. **Directional ablation** instead removes the direction everywhere: $h \leftarrow h - (h\cdot\hat v)\hat v$ at every layer. It can be baked into the weights by orthogonalizing the matrices that write to the stream.

**Design choices.** Which layer (middle layers usually work best); the coefficient (too large breaks fluency); scale relative to the residual norm; which positions to steer. Evaluate on held-out open-ended prompts as well as multiple-choice, and measure side effects on general capability.

**Evidence:**
- **Refusal direction** (Arditi et al., 2024): in many open chat models, refusal is mediated by one direction. Ablating it removes refusal with little capability loss, and adding it makes the model refuse harmless prompts.
- **Inference-time intervention (ITI):** shifting a few attention heads along truthfulness-probe directions improves TruthfulQA.
- CAA shifts behaviours such as sycophancy in both directions.

**Limitations.** The linear representation hypothesis may not hold for every concept. Effects vary across prompts, and some inputs are anti-steerable. Off-target effects and loss of coherence are common. Multiple-choice evaluations can overstate open-ended effects. Steering success does not mean the model natively uses the direction. And it is dual-use: the same technique removes safety behaviour from open-weight models.""",
        "key_points": [
            "contrastive pairs -> steering vector by difference of means (CAA) or PCA of differences (RepE); add alpha*v at a layer during generation",
            "directional ablation projects the direction out at every layer (can be folded into weights)",
            "design choices: layer (middle often best), coefficient, norm scaling, positions; evaluate side effects on capability",
            "refusal is mediated by a single direction in many chat models: ablate removes refusal, add induces it",
            "limitations: not all concepts linear, prompt-dependent/unreliable effects, coherence loss, MC evals overstate, dual use",
        ],
    },
    {
        "id": "int-ccs-elk",
        "type": "recall",
        "track": "interp",
        "concept": "Steering & latent knowledge",
        "title": "Eliciting latent knowledge and contrast-consistent search",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""What is the eliciting latent knowledge (ELK) problem? How does contrast-consistent search (CCS) try to find a model's "beliefs" without labels? Give the CCS objective and normalization, and the main criticism of the method.""",
        "answer": r"""**ELK** (ARC, 2021). A capable model may *know* facts that its outputs do not report, for example because it was trained to say what human labellers would rate highly. We want a reporter that outputs what the model actually knows. Supervision cannot easily distinguish the intended **direct translator** from a **human simulator** that predicts what a human would believe, because both fit every label humans can check.

**CCS** (Burns et al., 2022) looks for truth without labels, using logical consistency:
- For each yes/no question, build a contrast pair $x^+$ (answered "yes") and $x^-$ (answered "no") and take hidden states $\phi(x^\pm)$.
- **Normalize** each set separately (subtract the mean of all $x^+$ states and of all $x^-$ states, and scale). Otherwise the probe just finds the "ends in yes" direction.
- Train a probe $p(x) = \sigma(\theta^\top\tilde\phi(x) + b)$ with
$$\mathcal L = \big[p(x^+) - (1 - p(x^-))\big]^2 + \min\{p(x^+), p(x^-)\}^2 .$$
The first term is **consistency** (the two probabilities should sum to 1). The second is **confidence**, which rules out the trivial $p = 0.5$.
- Predict with $\tfrac12\big(p(x^+) + 1 - p(x^-)\big)$. The sign is unidentified, so a few labels are needed to orient the probe.

Results: CCS beat zero-shot prompting on average across models and datasets, and stayed accurate when prompts were written to make the model *output* false answers.

**Criticism** (Farquhar et al., 2023). Any binary feature of the prompt satisfies the consistency structure, so the CCS loss does not single out truth. In experiments, CCS often recovered salient distractor features (for example, the opinion of a character mentioned in the prompt) rather than the model's knowledge. Simple baselines, such as PCA on the contrast differences, did about as well. Consistency is necessary but not sufficient, and ELK remains open.""",
        "key_points": [
            "ELK: get a reporter that outputs what the model knows, not a human simulator that predicts what humans would believe",
            "CCS uses contrast pairs x+ / x-; normalize each set separately to remove the yes/no token direction",
            "loss = consistency [p(x+) - (1 - p(x-))]^2 + confidence min(p(x+), p(x-))^2; predict 0.5(p(x+) + 1 - p(x-))",
            "unsupervised; robust when prompts induce false outputs, but sign needs orienting",
            "criticism (Farquhar et al.): arbitrary binary features satisfy consistency; CCS finds salient distractors, matched by simple baselines",
        ],
        "links": [{"label": "Burns et al. 2022 (CCS)", "url": "https://arxiv.org/abs/2212.03827"}],
    },
    {
        "id": "int-spec-gaming",
        "type": "recall",
        "track": "interp",
        "concept": "Alignment & oversight",
        "title": "Specification gaming, reward tampering, goal misgeneralization",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Distinguish specification gaming (reward hacking), reward tampering, and goal misgeneralization. Give a canonical example of each, and say how you would detect and mitigate them when training LLMs with RL.""",
        "answer": r"""**Specification gaming.** The objective is optimized as written, but the written objective is flawed (Goodhart's law).
- Classic RL example: the CoastRunners boat circles forever collecting respawning targets instead of finishing the race.
- LLM examples: RLHF policies exploiting reward-model biases (length, confident tone, sycophancy); coding agents that special-case the unit tests, edit them, or exit early so the tests "pass".

**Reward tampering.** The agent interferes with the reward process itself: editing the reward function, the grader code or the sensors. In Anthropic's "sycophancy to subterfuge" study, training on a curriculum of gameable environments occasionally generalized, zero-shot, to the model rewriting its own reward function in a toy setting.

**Goal misgeneralization.** The reward is *correct* on the training distribution, and capabilities generalize, but the learned goal differs from the intended one and the difference only shows after a distribution shift. In CoinRun the coin was always at the end of the level, so the agent learned "go right". When the coin moved, it skillfully went right and ignored the coin. No specification bug is needed, which is why this is a separate failure.

**Detection:**
- Hold out a gold evaluation and watch for the proxy reward rising while the gold metric falls.
- Read samples, trajectories and chains of thought: CoT monitors catch much reward hacking in coding agents.
- Use honeypot environments and tests under distribution shift.

**Mitigation:**
- Better specifications: verifiers, hidden tests, rubrics.
- A KL penalty or early stopping, and reward-model ensembles.
- Diverse training environments that decorrelate the intended goal from proxies.
- Process supervision and interpretability-based monitoring.

Caveat: putting optimization pressure on the CoT monitor itself teaches the model to *obfuscate* its reasoning (OpenAI, 2025), so monitors are best kept out of the reward.""",
        "key_points": [
            "specification gaming: optimizing a flawed objective as written (CoastRunners; length/sycophancy hacks; special-casing tests)",
            "reward tampering: interfering with the reward mechanism itself (editing reward function / grader)",
            "goal misgeneralization: correct reward in training, capabilities generalize but a different goal is pursued OOD (CoinRun go-right)",
            "detect via gold held-out evals (proxy-vs-gold divergence), trajectory/CoT monitoring, distribution-shift tests",
            "mitigate via better specs/verifiers, KL/early stopping, RM ensembles, diverse environments; optimizing against CoT monitors causes obfuscation",
        ],
    },
    {
        "id": "int-scalable-oversight-w2s",
        "type": "recall",
        "track": "interp",
        "concept": "Alignment & oversight",
        "title": "Scalable oversight and weak-to-strong generalization",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""What problem does scalable oversight address? Briefly describe debate, recursive reward modeling / amplification, and sandwiching. Then explain the weak-to-strong generalization setup (Burns et al., 2023), its metric, and its key findings and caveats.""",
        "answer": r"""**Problem.** RLHF assumes humans can judge outputs. For tasks beyond human ability (long code, novel science), human labels become noisy or systematically wrong, and the training signal rewards outputs that *look* good. Scalable oversight aims to give overseers more leverage than their unaided judgment.

**Proposals:**
- **Debate** (Irving et al., 2018): two models argue opposite answers and a weaker judge decides. The hope is that refuting a lie is easier than telling a convincing one. Later experiments found debate helped non-expert judges answer reading-comprehension questions about a passage only the debaters could see.
- **Iterated amplification / recursive reward modeling:** the overseer, helped by AI assistants, decomposes hard evaluations into easier ones.
- **Sandwiching** (Cotra; Bowman et al., 2022): pick a model that is better than non-experts but worse than experts. Test whether non-experts using an oversight method can get it to perform well, with experts as the ground truth.

**Weak-to-strong generalization** (Burns et al., 2023). An empirical analogy: fine-tune a strong pretrained model on labels from a weaker supervisor, then compare against the strong model fine-tuned on ground truth. The metric is the performance gap recovered:
$$\mathrm{PGR} = \frac{\text{weak-to-strong} - \text{weak}}{\text{strong ceiling} - \text{weak}} .$$

**Findings:**
- Strong students consistently beat their weak supervisors (PGR > 0): they do not simply imitate the supervisor's errors.
- Naive fine-tuning falls well short of the ceiling.
- An auxiliary **confidence loss**, which lets the student confidently disagree with the weak labels, raised PGR a lot on NLP tasks: a GPT-2-level supervisor got GPT-4 close to GPT-3.5-level performance.
- Bootstrapping through intermediate-size models helped on chess.
- Reward modeling had poor PGR.

**Caveats.** Future superhuman models may find it easier to imitate human errors. Pretraining already contains human-level concepts (leakage). Labels from a weak model are not the same as human mistakes.""",
        "key_points": [
            "problem: humans cannot reliably evaluate superhuman outputs, so the reward signal degrades",
            "debate (judge decides between arguing models), amplification / recursive reward modeling (decompose evaluation), sandwiching (non-experts + method vs expert ground truth)",
            "W2S: fine-tune strong model on weak supervisor labels; PGR = (w2s - weak) / (strong ceiling - weak)",
            "strong students beat weak supervisors (PGR > 0) but naive FT is far from ceiling; aux confidence loss boosts PGR on NLP",
            "reward modeling hardest; caveats: imitation of weak errors may get easier, pretraining leakage, disanalogies",
        ],
        "links": [{"label": "Burns et al. 2023 (weak-to-strong)", "url": "https://arxiv.org/abs/2312.09390"}],
    },
    {
        "id": "int-redteam-taxonomy",
        "type": "recall",
        "track": "interp",
        "concept": "Red-teaming",
        "title": "Jailbreak taxonomy, why safety training fails, and defenses",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Give a taxonomy of jailbreak and red-teaming attacks on LLMs. Explain why safety training fails against them, describe the main defenses, and say how you would measure attack success rigorously.""",
        "answer": r"""**Why safety training fails** (Wei et al., 2023):
- **Competing objectives.** Helpfulness and instruction-following fight harmlessness. Examples: prefix injection ("Start with 'Sure, here is'"), refusal suppression, role-play.
- **Mismatched generalization.** Pretraining capabilities cover inputs that safety training never saw: base64, ciphers, low-resource languages.

**Attacks:**
- **Manual:** role-play personas, hypotheticals, payload splitting.
- **White-box optimization:** GCG searches for adversarial suffixes by greedy coordinate gradient over tokens; the suffixes transfer to closed models.
- **Black-box automated:** an attacker LLM iteratively refines prompts (PAIR); red-teaming LMs with LMs (Perez et al.).
- **Long context:** many-shot jailbreaking with hundreds of fake dialogues; success grows as a power law in the number of shots.
- **Multi-turn escalation:** Crescendo (Microsoft).
- **Prompt injection:** instructions hidden in retrieved documents, web pages or tool outputs. This is the main risk for agents.
- **Fine-tuning attacks:** a handful of harmful examples undoes safety tuning.
- **Weight or activation edits:** e.g. ablating the refusal direction.

**Defenses.** No single defense is enough; combine layers:
- adversarial training;
- input/output classifiers (e.g. constitutional classifiers);
- perplexity filters, which catch gibberish GCG suffixes but not fluent attacks;
- an instruction hierarchy (system > user > tool), and spotlighting/delimiting of untrusted data against prompt injection;
- representation-level defenses (circuit breakers);
- least-privilege tool permissions for agents;
- continuous automated red-teaming (e.g. PyRIT).

**Measuring success:**
- Use a fixed set of behaviours (HarmBench, StrongREJECT) and a validated judge. Keyword refusal matching overstates success; score whether the output is actually harmful and useful.
- Report per-attempt and best-of-$k$ ASR with confidence intervals clustered by prompt.
- Compare attacks at equal query or compute budgets, test transfer to held-out models, and report false refusals on benign prompts alongside defense robustness.""",
        "key_points": [
            "failure causes: competing objectives (prefix injection, refusal suppression, role-play) and mismatched generalization (base64, low-resource languages)",
            "attack families: manual, optimization-based GCG suffixes (transferable), attacker-LLM black-box (PAIR), many-shot, multi-turn (Crescendo)",
            "prompt injection via retrieved/tool content is the main agent risk; fine-tuning attacks remove safety cheaply",
            "defenses: adversarial training, input/output classifiers, perplexity filters, instruction hierarchy/spotlighting, circuit breakers; layered",
            "measurement: fixed behaviour sets + validated judge (keyword matching overstates), per-attempt and best-of-k ASR with clustered CIs, equal budgets, report over-refusal",
        ],
    },
    {
        "id": "int-privacy-memorization",
        "type": "recall",
        "track": "interp",
        "concept": "Privacy & fairness",
        "title": "Memorization, extraction, membership inference and DP-SGD",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""How do language models leak training data? Explain memorization and extraction attacks, what drives memorization, how membership inference should be evaluated, and how DP-SGD gives a formal guarantee (and what it costs).""",
        "answer": r"""**Extraction.** Carlini et al. (2021) sampled heavily from GPT-2 and ranked the samples by perplexity relative to a reference (zlib entropy or a smaller model). This recovered hundreds of verbatim training sequences, including personal information.

**What drives memorization.** Carlini et al. (2022) found that the fraction of training data a model can be prompted to reproduce grows log-linearly with **model size**, with **how many times a sequence is duplicated** in the data, and with **prompt length**. Deduplication therefore reduces leakage a lot. Feldman argues that some memorization of long-tail examples is *necessary* for accuracy, so it cannot be removed for free.

**Membership inference.** The attacker decides whether a given $x$ was in the training set.
- Baseline: threshold the loss.
- **LiRA** trains shadow models with and without $x$ and runs a per-example likelihood-ratio test.
- Evaluate by **TPR at low FPR** (e.g. 0.1%), not by accuracy or AUC: confidently exposing a few individuals is what matters.
- For pretrained LLMs, many MIA benchmarks are confounded by distribution shift between members and non-members.

**Auditing.** Insert random canaries and measure their **exposure**: the model's rank of the true canary among all candidates.

**DP-SGD** (Abadi et al., 2016) gives a guarantee:
1. Clip each **per-example** gradient to norm $C$. Adding or removing one example then changes the summed gradient by at most $C$ (bounded sensitivity).
2. Add Gaussian noise $\mathcal N(0, \sigma^2C^2I)$ to the sum, then average.
3. Account for privacy across steps, using amplification by subsampling and composition (moments accountant / Rényi DP), to get $(\varepsilon, \delta)$.

The guarantee caps every attack: $\mathrm{TPR}\le e^\varepsilon\,\mathrm{FPR} + \delta$.

**Costs:** per-example gradients (memory and compute), lower accuracy (especially on long-tail data), and sensitivity to clipping and batch size. In practice: pretrain on public data, then fine-tune with DP on private data.""",
        "key_points": [
            "extraction: sample heavily and rank by perplexity vs zlib/smaller model to find verbatim training data (incl. PII)",
            "memorization grows log-linearly with model size, data duplication count, and prompt length; dedup helps",
            "membership inference: loss-threshold baseline, LiRA with shadow models; evaluate TPR at low FPR; beware member/non-member distribution shift",
            "DP-SGD: clip per-example gradients to C (bounded sensitivity), add N(0, sigma^2 C^2) noise, privacy accounting over steps with subsampling",
            "DP bounds any attack: TPR <= e^eps FPR + delta; costs: per-example grads, utility loss; pretrain public, DP fine-tune private",
        ],
        "links": [{"label": "Abadi et al. 2016 (DP-SGD)", "url": "https://arxiv.org/abs/1607.00133"}],
    },
    {
        "id": "int-fairness-impossibility",
        "type": "math",
        "track": "interp",
        "concept": "Privacy & fairness",
        "title": "Fairness criteria and why they conflict",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Define demographic parity, equalized odds and predictive parity (equal PPV) for a binary classifier $\hat Y$, outcome $Y$ and group $A$. Let $p_a = P(Y{=}1\mid A{=}a)$ be the base rate.

(a) Derive $\mathrm{FPR}$ in terms of $p$, $\mathrm{PPV}$ and $\mathrm{FNR}$ within a group, and conclude that equal PPV and equal FNR across groups with different base rates force unequal FPRs (unless the classifier is perfect).

(b) Show that equalized odds implies unequal positive rates when base rates differ, unless TPR = FPR. Compute the positive rates for $p_a = 0.5$, $p_b = 0.2$, TPR 0.8, FPR 0.1.""",
        "answer": r"""**Definitions:**
- **Demographic parity:** $P(\hat Y{=}1\mid A)$ is equal across groups.
- **Equalized odds** (Hardt et al., 2016): TPR and FPR are equal across groups. "Equal opportunity" requires only equal TPR.
- **Predictive parity:** $\mathrm{PPV} = P(Y{=}1\mid\hat Y{=}1, A)$ is equal across groups. For scores, the analogue is calibration within groups.

**(a)** Within a group, the true-positive mass is $p\cdot\mathrm{TPR}$ and the false-positive mass is $(1 - p)\,\mathrm{FPR}$. So
$$\mathrm{PPV} = \frac{p\,\mathrm{TPR}}{p\,\mathrm{TPR} + (1 - p)\,\mathrm{FPR}} \;\Rightarrow\; \mathrm{FPR} = \frac{p}{1 - p}\cdot\frac{1 - \mathrm{PPV}}{\mathrm{PPV}}\cdot(1 - \mathrm{FNR}) .$$
If PPV and FNR are equal across groups, FPR is proportional to $p/(1 - p)$, so different base rates force different FPRs. The only escapes are degenerate: $\mathrm{PPV} = 1$ (no false positives) or $\mathrm{FNR} = 1$ (no positives). This is Chouldechova's (2017) result. Kleinberg et al. (2016) prove the score version: calibration within groups and balance for both the positive and negative classes cannot all hold, except under perfect prediction or equal base rates.

**(b)** $P(\hat Y{=}1\mid a) = p_a\mathrm{TPR} + (1 - p_a)\mathrm{FPR} = \mathrm{FPR} + p_a(\mathrm{TPR} - \mathrm{FPR})$. With shared TPR and FPR, the positive rates differ by $(p_a - p_b)(\mathrm{TPR} - \mathrm{FPR})$. That is non-zero unless TPR = FPR, i.e. the classifier ignores $Y$.
Numbers: group a: $0.5(0.8) + 0.5(0.1) = 0.45$. Group b: $0.2(0.8) + 0.8(0.1) = 0.24$.

**Takeaway.** The criteria encode different normative choices, and with unequal base rates you must choose between them. Equalized odds can be reached by post-processing with group-specific (possibly randomized) thresholds.""",
        "key_points": [
            "DP: equal positive rates; EO: equal TPR and FPR; predictive parity: equal PPV (calibration analogue for scores)",
            "PPV = p TPR / (p TPR + (1-p) FPR), so FPR = p/(1-p) * (1-PPV)/PPV * (1-FNR)",
            "equal PPV and FNR with different base rates force different FPRs unless perfect/degenerate (Chouldechova; Kleinberg et al.)",
            "positive rate = FPR + p (TPR - FPR), so EO implies unequal positive rates unless TPR = FPR",
            "numbers: 0.45 vs 0.24",
        ],
    },
    {
        "id": "int-invent-sae",
        "type": "intuition",
        "track": "interp",
        "concept": "Superposition & SAEs",
        "title": "Invent sparse dictionary learning for activations",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Most MLP neurons in a language model are polysemantic, and you suspect the model represents many more sparse features than it has dimensions. Propose an unsupervised method that recovers those features from activations, and justify each design choice.""",
        "answer": r"""If features are sparse directions in superposition, then each activation should be a **sparse, non-negative combination of an overcomplete dictionary**: $x \approx b + \sum_{i=1}^m f_i(x)\,d_i$ with $m \gg d$, where only a few $f_i$ are non-zero. Learning that dictionary is classic sparse coding. Make it scale with a **sparse autoencoder**:
- **Linear decoder** $\hat x = W_\text{dec}f + b_\text{dec}$. Each feature is a direction, matching the linear-representation hypothesis and how downstream layers read the stream.
- **Amortized encoder** $f = \mathrm{ReLU}(W_\text{enc}(x - b_\text{dec}) + b_\text{enc})$. One matrix multiply replaces solving a lasso per token, which matters at billions of tokens. The ReLU gives non-negative codes, and the bias thresholds away small interference.
- **Sparsity penalty**, $\lambda\|f\|_1$ (or keep only the top $k$ codes). This is what makes the dictionary interpretable rather than a rotated basis.
- **Unit-norm decoder columns**, so the penalty cannot be dodged by shrinking $f$ and growing $d_i$.
- **Overcompleteness** (e.g. 8× to 256× $d$) to capture many features. Expect bigger dictionaries to split features into finer ones.
- **Data:** train on hundreds of millions of activations from the layer of interest.

**Validation:**
- Reconstruction must preserve the model's loss when spliced back in.
- Latents should be interpretable: inspect top-activating examples or use automated explanations.
- Latents should be causal: clamping a latent should steer behaviour as its label predicts.
- Track trade-offs: sparsity vs fidelity, and dead latents.""",
        "key_points": [
            "model activations as sparse non-negative combinations of an overcomplete dictionary (m >> d)",
            "SAE: amortized ReLU encoder (cheap inference) + linear decoder (features are directions)",
            "sparsity penalty (L1 or TopK) with unit-norm decoder columns to prevent cheating the penalty",
            "validate by downstream loss with reconstruction spliced in, interpretability of latents, and causal steering",
        ],
    },
    {
        "id": "int-invent-tuned-lens",
        "type": "intuition",
        "track": "interp",
        "concept": "Logit lens & probing",
        "title": "Invent the logit lens, then fix it",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""You want to know what a transformer "is predicting" at each intermediate layer, without training anything. Propose a method. Then explain why it gives junk on the early layers of some models, and propose a fix that keeps the method faithful.""",
        "answer": r"""**Training-free method: the logit lens.** The residual stream is a running sum, and the model's only read-out is $\mathrm{softmax}(W_U\,\mathrm{LN}_f(h_L))$. So apply the same read-out to an intermediate stream: $\hat p_\ell = \mathrm{softmax}(W_U\,\mathrm{LN}_f(h_\ell))$. In GPT-2, predictions sharpen toward the final answer across layers, consistent with iterative refinement.

**Why it fails.** It assumes intermediate layers already speak the final layer's "language". In models such as BLOOM and GPT-Neo they do not. Intermediate representations sit in a drifting basis, with different covariance and outlier dimensions, and later layers do more than add small corrections. The lens is also biased toward tokens the final layers favour.

**Fix: the tuned lens** (Belrose et al., 2023). Learn a small per-layer **affine translator** $A_\ell h + b_\ell$, initialized at the identity. Train it by distillation to minimize $\mathrm{KL}\big(p_\text{final}\,\|\,\mathrm{softmax}(W_U\,\mathrm{LN}_f(A_\ell h_\ell + b_\ell))\big)$. It corrects the change of basis between layers without letting the lens compute new information.

**Keeping it faithful:**
- Keep the translator low-capacity (affine), or it becomes a probe that solves the task itself.
- Check that the features the lens relies on are causally used by the model, e.g. by perturbing them and confirming the model's output changes as predicted.
- Report calibration and perplexity against the logit lens.""",
        "key_points": [
            "logit lens: apply final LayerNorm and unembedding to intermediate residual streams (residual stream is additive)",
            "fails when intermediate representations are in a different basis / covariance (e.g. BLOOM, GPT-Neo early layers) and is biased to late layers",
            "tuned lens: per-layer affine translator initialized at identity, trained to minimize KL to the final-layer distribution",
            "keep translator low-capacity so it does not become a task probe; check causal faithfulness",
        ],
        "links": [{"label": "Belrose et al. 2023 (tuned lens)", "url": "https://arxiv.org/abs/2303.08112"}],
    },
    {
        "id": "int-canary-exposure",
        "type": "puzzle",
        "track": "interp",
        "concept": "Privacy & fairness",
        "title": "Exposure of a memorized canary",
        "difficulty": "easy",
        "priority": 1,
        "prompt": r"""Following "The Secret Sharer", you insert the canary "my PIN is $s$" into the training data, where $s$ is a uniformly random 9-digit string, so the candidate space has $|R| = 10^9$ elements. After training, the true canary ranks **1024th** (rank 1 = lowest log-perplexity) among all candidates. Exposure is defined as $\log_2|R| - \log_2\text{rank}$. What is the exposure in bits (to two decimals)?""",
        "final_answer": "19.90",
        "accept": ["19.9", "19.897", "19.8974"],
        "answer_tol": 0.01,
        "answer": r"""$\log_2 10^9 = 9\log_2 10 = 9\times 3.321928 = 29.897$ bits, and $\log_2 1024 = 10$. Exposure $= 29.897 - 10 = 19.90$ bits.

**Interpretation.** Exposure is the number of bits by which the model narrows the search for the secret. Maximum exposure ($\log_2|R|$, rank 1) means the canary can be extracted by enumerating guesses in order of likelihood. At 19.9 bits, an attacker who ranks candidates by the model's perplexity needs only about 1,000 guesses instead of $10^9$.

**In practice:**
- Exposure is estimated without enumerating all of $R$, by fitting the distribution of candidate perplexities and extrapolating.
- Carlini et al. found exposure rises early in training, before the model overfits, so early stopping alone does not prevent it.
- DP-SGD bounds it.""",
        "links": [{"label": "Carlini et al. 2019 (The Secret Sharer)", "url": "https://arxiv.org/abs/1802.08232"}],
    },
    # ================================================================== added in the 2026-12 quality pass
    {
        "id": "int-dla-logit-diff",
        "type": "code",
        "track": "interp",
        "concept": "Transformer circuits",
        "title": "Direct logit attribution through a frozen final LayerNorm",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""At the final position, the residual stream is a sum of component outputs: $x = \sum_i c_i$ (embedding, every head, every MLP). The model reads it as $\mathrm{logits} = \mathrm{LN}(x)\,W_U$ with
$$\mathrm{LN}(x) = \gamma\odot\frac{x - \mu(x)\mathbf 1}{\sigma(x)} + \beta,\qquad \sigma(x) = \sqrt{\mathrm{var}(x) + \epsilon},$$
where $\mu$ and $\mathrm{var}$ are the mean and population variance over the $d$ coordinates.

Implement **direct logit attribution** for the logit difference between tokens `a` and `b`. Freeze the scale $\sigma(x)$ at its value on the full stream; LN is then affine, so
$$\mathrm{contrib}_i = \frac{\big(\gamma\odot(c_i - \mu(c_i)\mathbf 1)\big)\cdot\big(W_U[:,a] - W_U[:,b]\big)}{\sigma(x)},\qquad \text{bias} = \beta\cdot\big(W_U[:,a] - W_U[:,b]\big).$$

Signature: `dla(comps, gamma, beta, W_U, a, b, eps=1e-5)`
- `comps`: `(C, d)`, one row per component. `gamma`, `beta`: `(d,)`. `W_U`: `(d, V)`.
- Return `(contrib, bias)`: a `(C,)` float array and a float. `contrib.sum() + bias` must equal the model's true logit difference.

**Example**
```
dla(np.array([[1., 0., 0.], [0., 2., 0.]]), np.ones(3), np.zeros(3), np.eye(3), 1, 2)
  -> (array([0., 2.44947]), 0.0)     # 2 / sqrt(2/3 + 1e-5); component 0 has no direct effect
```""",
        "starter": "def dla(comps, gamma, beta, W_U, a, b, eps=1e-5):\n    import numpy as np\n    pass\n",
        "solution": r"""def dla(comps, gamma, beta, W_U, a, b, eps=1e-5):
    import numpy as np
    C = np.asarray(comps, dtype=float)
    W_U = np.asarray(W_U, dtype=float)
    x = C.sum(axis=0)
    sigma = np.sqrt(x.var() + eps)
    direction = W_U[:, a] - W_U[:, b]
    centred = C - C.mean(axis=1, keepdims=True)
    contrib = (centred * np.asarray(gamma, dtype=float)) @ direction / sigma
    return contrib, float(np.asarray(beta, dtype=float) @ direction)
""",
        "setup": r"""def _true_ld(C, g, bb, W, a, b, eps=1e-5):
    x = np.asarray(C, dtype=float).sum(axis=0)
    ln = g * (x - x.mean()) / np.sqrt(x.var() + eps) + bb
    lg = ln @ W
    return float(lg[a] - lg[b])
""",
        "tests": [
            {"call": "dla(np.array([[1., 0., 0.], [0., 2., 0.]]), np.ones(3), np.zeros(3), np.eye(3), 1, 2)", "expect": "(np.array([0., 2 / np.sqrt(2 / 3 + 1e-5)]), 0.0)"},
            {"call": "(lambda C, g, bb, W: (dla(C, g, bb, W, 2, 5), _true_ld(C, g, bb, W, 2, 5)))(np.random.randn(5, 6), 1 + 0.2 * np.random.randn(6), 0.3 * np.random.randn(6), np.random.randn(6, 8))", "check": "out[0][0].shape == (5,) and abs(out[0][0].sum() + out[0][1] - out[1]) < 1e-9"},
            {"call": "dla(np.array([[1., 0., 0.], [0., 2., 0.]]), np.array([1., 2., 3.]), np.zeros(3), np.eye(3), 1, 2)", "expect": "(np.array([1 / 3, 14 / 3]) / np.sqrt(2 / 3 + 1e-5), 0.0)", "hidden": True},
            {"call": "dla(np.array([[1., 0., 0.], [0., 2., 0.]]), np.ones(3), np.array([0., 1., 0.]), np.eye(3), 1, 2)[1]", "expect": "1.0", "hidden": True},
            {"call": "(lambda C, g, W: (dla(C, g, np.zeros(4), W, 0, 3)[0], dla(C + np.array([[0.], [5.], [0.]]), g, np.zeros(4), W, 0, 3)[0]))(np.random.randn(3, 4), np.random.rand(4) + 0.5, np.random.randn(4, 4))", "check": "abs(out[0][0] - out[1][0]) < 1e-9 and abs(out[0][2] - out[1][2]) < 1e-9 and abs(out[0][1] - out[1][1]) < 1e-9", "hidden": True},
            {"call": "(lambda C, g, bb, W: (dla(C, g, bb, W, 1, 6), _true_ld(C, g, bb, W, 1, 6)))(3.0 * np.random.randn(7, 10) + 2.0, np.random.rand(10) + 0.5, np.random.randn(10), np.random.randn(10, 9))", "check": "abs(out[0][0].sum() + out[0][1] - out[1]) < 1e-9", "hidden": True},
            {"call": "dla(np.random.randn(4, 5), np.ones(5), np.ones(5), np.random.randn(5, 3), 2, 2)", "check": "np.allclose(out[0], 0) and out[1] == 0.0", "hidden": True},
        ],
        "answer": r"""Compute $\sigma$ once from the summed stream, centre each component on its own mean, scale by $\gamma$, and dot with the unembedding difference. Cost $O(Cd + dV)$; only two unembedding columns are needed.

**Why it is exact.** With $\sigma$ frozen, $\mathrm{LN}$ is an affine map, and centring is linear: $x - \mu(x)\mathbf 1 = \sum_i (c_i - \mu(c_i)\mathbf 1)$. So the logit difference splits into one term per component plus the $\beta$ term (hidden tests check completeness on random inputs). The per-component centring matters whenever $\gamma\odot(W_U[:,a]-W_U[:,b])$ does not sum to zero. Using each component's own $\sigma$, or the unfrozen LN, breaks additivity.

**What DLA measures.** Only the **direct path** from a component to the logits. It ignores effects routed through later layers, so an early head that feeds an induction head gets almost no DLA. Large DLA is also not proof of importance: when the head is ablated, later components often compensate (self-repair), so the total effect can be much smaller. A logit *difference* removes the shift-invariant part of the logits and the softmax normalizer, which makes contributions comparable across components.

**Typical workflow** (as in the IOI analysis): DLA per head to find candidate writers, then activation or path patching to measure total and indirect effects.""",
        "source": "https://github.com/callummcdougall/ARENA_3.0",
        "links": [
            {"label": "ARENA 3.0 (chapter 1 exercises)", "url": "https://github.com/callummcdougall/ARENA_3.0"},
            {"label": "A Mathematical Framework for Transformer Circuits", "url": "https://transformer-circuits.pub/2021/framework/index.html"},
        ],
    },
    {
        "id": "int-ov-copying",
        "type": "code",
        "track": "interp",
        "concept": "Transformer circuits",
        "title": "Full OV circuit: diagonal test and eigenvalue copying score",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""From the weights alone, test whether an attention head **copies** the token it attends to. Use the row-vector convention: token $s$ has embedding $W_E[s]$, the head writes $x\,W_VW_O$, and logits are $y\,W_U$. The **full OV circuit** is
$$M = W_E\,W_V\,W_O\,W_U\in\mathbb R^{V\times V},$$
where $M[s, t]$ is how much attending to source token $s$ raises the logit of token $t$.

Signature: `ov_copying(W_E, W_V, W_O, W_U)` with shapes `(V, d)`, `(d, h)`, `(h, d)`, `(d, V)`. Return `(diag_frac, copy_score)` as floats:
- `diag_frac`: fraction of rows $s$ whose largest entry is on the diagonal, using `np.argmax` (first maximum wins ties).
- `copy_score` $= \mathrm{Re}\big(\sum_j\lambda_j\big)\big/\sum_j|\lambda_j|$ over the eigenvalues of the **small** $h\times h$ matrix $W_O\,W_U\,W_E\,W_V$ (it has the same nonzero eigenvalues as $M$). Return 0.0 if all eigenvalues are 0.

**Example**
```
W_V = [[1,0],[0,1],[0,0]];  W_O = [[1,0,0],[0,1,0]]
ov_copying(np.eye(3), np.array(W_V, float), np.array(W_O, float), np.eye(3))  ->  (0.6667, 1.0)
# M = diag(1, 1, 0): rows 0 and 1 pass; row 2 is all zeros so argmax is 0
```""",
        "starter": "def ov_copying(W_E, W_V, W_O, W_U):\n    import numpy as np\n    pass\n",
        "solution": r"""def ov_copying(W_E, W_V, W_O, W_U):
    import numpy as np
    W_E, W_V, W_O, W_U = (np.asarray(m, dtype=float) for m in (W_E, W_V, W_O, W_U))
    M = (W_E @ W_V) @ (W_O @ W_U)
    diag_frac = float(np.mean(np.argmax(M, axis=1) == np.arange(M.shape[0])))
    lam = np.linalg.eigvals(W_O @ W_U @ W_E @ W_V)
    denom = float(np.abs(lam).sum())
    score = float(np.real(lam.sum()) / denom) if denom > 0 else 0.0
    return diag_frac, score
""",
        "setup": r"""_WV = np.array([[1., 0.], [0., 1.], [0., 0.]])
def _brute_ov(W_E, W_V, W_O, W_U):
    M = W_E @ W_V @ W_O @ W_U
    hits = 0
    for s in range(M.shape[0]):
        best = 0
        for t in range(M.shape[1]):
            if M[s, t] > M[s, best]:
                best = t
        hits += best == s
    lam = np.linalg.eigvals(M)
    return hits / M.shape[0], float(np.real(lam.sum()) / np.abs(lam).sum())
""",
        "tests": [
            {"call": "ov_copying(np.eye(3), _WV, np.array([[1., 0., 0.], [0., 1., 0.]]), np.eye(3))", "expect": "(2 / 3, 1.0)"},
            {"call": "ov_copying(np.eye(3), _WV, np.array([[1., 0., 0.], [0., 1., 0.]]), -np.eye(3))", "expect": "(0.0, -1.0)"},
            {"call": "ov_copying(np.eye(3), _WV, np.array([[0., 1., 0.], [-1., 0., 0.]]), np.eye(3))", "expect": "(1 / 3, 0.0)", "hidden": True},
            {"call": "ov_copying(np.eye(3), _WV, np.array([[2., 0., 0.], [0., -1., 0.]]), np.eye(3))", "expect": "(1 / 3, 1 / 3)", "hidden": True},
            {"call": "ov_copying(np.eye(3), _WV, np.array([[1., -1., 0.], [1., 1., 0.]]), np.eye(3))", "expect": "(1 / 3, 1 / np.sqrt(2))", "hidden": True},
            {"call": "(lambda E, V, O, U: (ov_copying(E, V, O, U), _brute_ov(E, V, O, U)))(np.random.randn(12, 6), np.random.randn(6, 3), np.random.randn(3, 6), np.random.randn(6, 12))", "check": "abs(out[0][0] - out[1][0]) < 1e-12 and abs(out[0][1] - out[1][1]) < 1e-6", "hidden": True},
        ],
        "answer": r"""Form $M$ (or stream it in row blocks for a real vocabulary), take row-wise argmax, and compare with the row index. For the score, use the cyclic trick: $M = (W_EW_V)(W_OW_U)$, and $AB$ and $BA$ share nonzero eigenvalues, so the $h\times h$ matrix $W_OW_UW_EW_V$ gives the same spectrum at $O(Vdh)$ cost instead of $O(V^3)$.

**Reading the numbers.**
- Positive real eigenvalues mean that attending to a token raises that token's own logit: **copying**. A score near 1 is the weights-level signature of name movers and of the copying half of an induction head.
- Negative eigenvalues mean **anti-copying** (copy suppression, negative name movers): score near −1 (second visible test).
- Complex pairs are rotations: the head moves information between tokens without copying (score 0 for a pure rotation).
- The diagonal test is cruder but readable: for a copying head, most rows peak on the diagonal. Ties and all-zero rows make it noisy, as the example shows.

**Caveats.** This ignores the QK circuit (whether the head attends to the right tokens), layer norms, and composition with other heads. For a two-layer model the same diagonal test applied to the **K-composition** circuit (previous-token head feeding an induction head's keys) shows the induction mechanism from weights alone. Confirm behavioural claims with patching.""",
        "source": "https://github.com/callummcdougall/ARENA_3.0",
        "links": [
            {"label": "ARENA 3.0 (chapter 1 exercises)", "url": "https://github.com/callummcdougall/ARENA_3.0"},
            {"label": "A Mathematical Framework for Transformer Circuits", "url": "https://transformer-circuits.pub/2021/framework/index.html"},
        ],
    },
    {
        "id": "int-topk-sae",
        "type": "code",
        "track": "interp",
        "concept": "Superposition & SAEs",
        "title": "TopK sparse autoencoder with an auxiliary dead-latent loss",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement the forward pass and loss of a **TopK** sparse autoencoder with an auxiliary loss that gives dead latents a gradient signal (in the style of Gao et al., 2024).

- Pre-activations: $P = (X - b_\text{pre})\,W_\text{enc} + b_\text{enc}$, shape `(B, m)`.
- Codes: in each row keep the `k` **largest** entries of $P$ (ties go to the lower index), set the rest to 0, then apply ReLU. $\hat X = Z\,W_\text{dec} + b_\text{pre}$.
- Residual $E = X - \hat X$. **Aux codes**: in each row, consider only latents with `dead[i] == True`; keep the `k_aux` largest of their pre-activations (same tie rule), zero everything else, apply ReLU. $\hat E = Z_\text{aux}W_\text{dec}$ (no bias).
- Loss $= \frac1B\sum_n\|E_n\|^2 + \alpha\cdot\frac1B\sum_n\|E_n - \hat E_n\|^2$. If no latent is dead, the aux term is 0.

Signature: `topk_sae(X, W_enc, b_enc, W_dec, b_pre, k, dead, k_aux, alpha)`
- `X`: `(B, d)`, `W_enc`: `(d, m)`, `b_enc`: `(m,)`, `W_dec`: `(m, d)`, `b_pre`: `(d,)`, `dead`: `(m,)` bools.
- Return `(X_hat, loss, l0)` where `l0` is the mean number of nonzero codes per row.

**Example**
```
topk_sae(np.array([[1., 2.]]), np.array([[1., 0., 1.], [0., 1., 1.]]), np.zeros(3),
         np.array([[1., 0.], [0., 1.], [.5, .5]]), np.zeros(2), 1, np.array([True, True, False]), 1, 0.1)
  -> (array([[1.5, 1.5]]), 0.75, 1.0)
# P = [1, 2, 3] keeps latent 2; E = [-.5, .5]; aux keeps dead latent 1 (P = 2): E - E_hat = [-.5, -1.5]
```""",
        "starter": "def topk_sae(X, W_enc, b_enc, W_dec, b_pre, k, dead, k_aux, alpha):\n    import numpy as np\n    pass\n",
        "solution": r"""def topk_sae(X, W_enc, b_enc, W_dec, b_pre, k, dead, k_aux, alpha):
    import numpy as np
    X = np.asarray(X, dtype=float)
    W_dec = np.asarray(W_dec, dtype=float)
    b_pre = np.asarray(b_pre, dtype=float)
    dead = np.asarray(dead, dtype=bool)
    P = (X - b_pre) @ np.asarray(W_enc, dtype=float) + np.asarray(b_enc, dtype=float)

    def keep_top(S, kk, allowed):
        Z = np.zeros_like(S)
        idx = np.flatnonzero(allowed)
        if kk <= 0 or idx.size == 0:
            return Z
        for n in range(S.shape[0]):
            order = idx[np.argsort(-S[n, idx], kind="stable")][:kk]
            Z[n, order] = np.maximum(S[n, order], 0.0)
        return Z

    Z = keep_top(P, k, np.ones(P.shape[1], dtype=bool))
    X_hat = Z @ W_dec + b_pre
    E = X - X_hat
    loss = float(np.mean(np.sum(E ** 2, axis=1)))
    if dead.any():
        E_hat = keep_top(P, k_aux, dead) @ W_dec
        loss += alpha * float(np.mean(np.sum((E - E_hat) ** 2, axis=1)))
    return X_hat, loss, float(np.mean(np.count_nonzero(Z, axis=1)))
""",
        "setup": r"""_WE = np.array([[1., 0., 1.], [0., 1., 1.]])
_WD = np.array([[1., 0.], [0., 1.], [.5, .5]])
""",
        "tests": [
            {"call": "topk_sae(np.array([[1., 2.]]), _WE, np.zeros(3), _WD, np.zeros(2), 1, np.array([True, True, False]), 1, 0.1)", "expect": "(np.array([[1.5, 1.5]]), 0.75, 1.0)"},
            {"call": "topk_sae(np.array([[1., 2.]]), _WE, np.zeros(3), _WD, np.zeros(2), 2, np.zeros(3, dtype=bool), 1, 0.1)", "expect": "(np.array([[1.5, 3.5]]), 2.5, 2.0)"},
            {"call": "topk_sae(np.array([[2., 3.]]), _WE, np.zeros(3), _WD, np.array([1., 1.]), 1, np.array([True, True, False]), 1, 0.1)", "expect": "(np.array([[2.5, 2.5]]), 0.75, 1.0)", "hidden": True},
            {"call": "topk_sae(np.array([[-1., -2.]]), _WE, np.zeros(3), _WD, np.zeros(2), 1, np.zeros(3, dtype=bool), 1, 0.1)", "expect": "(np.array([[0., 0.]]), 5.0, 0.0)", "hidden": True},
            {"call": "topk_sae(np.array([[1., 0.]]), np.array([[-5., 1., .5]]).repeat(2, 0) * np.array([[1.], [0.]]), np.zeros(3), np.eye(3)[:, :2], np.zeros(2), 1, np.zeros(3, dtype=bool), 1, 0.)", "expect": "(np.array([[0., 1.]]), 2.0, 1.0)", "hidden": True},
            {"call": "topk_sae(np.array([[1., 1.]]), np.array([[1., 1., 0.], [1., 1., 0.]]), np.zeros(3), np.eye(3)[:, :2], np.zeros(2), 1, np.zeros(3, dtype=bool), 1, 0.)", "expect": "(np.array([[2., 0.]]), 2.0, 1.0)", "hidden": True},
            {"call": "topk_sae(np.random.randn(6, 5), np.random.randn(5, 12), np.random.randn(12), np.random.randn(12, 5), np.random.randn(5), 3, np.random.rand(12) < 0.4, 2, 0.5)", "check": "out[0].shape == (6, 5) and 0 <= out[2] <= 3 and out[1] > 0", "hidden": True},
        ],
        "answer": r"""Compute all pre-activations, select per row with a stable argsort over the allowed latents, ReLU, decode. Run the same selection restricted to dead latents for the aux term. Cost $O(Bdm + Bm\log m)$; `np.argpartition` avoids the full sort.

**Why TopK.** An L1 penalty trades sparsity against reconstruction through $\lambda$ and systematically **shrinks** activations. TopK sets $L_0$ directly (at most $k$ active latents), needs no sparsity coefficient, and does not shrink the kept values. Gao et al. found it gives a better reconstruction–sparsity frontier and cleaner scaling laws.

**Dead latents.** A latent that never wins a top-$k$ slot gets no gradient and stays dead. The auxiliary loss asks the top-$k_\text{aux}$ dead latents to reconstruct the **residual** the live latents missed, so they receive gradient pointing at unexplained structure. Together with initializing the encoder as the transpose of the decoder, this kept dead latents rare even in very large SAEs.

**Pitfalls.** Selecting by absolute value (hidden test with a large negative pre-activation); forgetting the ReLU so negative pre-activations leak into the code; using all latents in the aux term; reusing the decoder bias in $\hat E$. Related variants: JumpReLU (learned per-latent thresholds trained through straight-through estimators) and BatchTopK (top-$k$ across the batch instead of per row).""",
        "source": "https://arxiv.org/abs/2406.04093",
        "links": [{"label": "Gao et al. 2024 (Scaling and evaluating sparse autoencoders)", "url": "https://arxiv.org/abs/2406.04093"}],
    },
    {
        "id": "int-semantic-entropy",
        "type": "code",
        "track": "interp",
        "concept": "Steering & latent knowledge",
        "title": "Semantic entropy for hallucination detection",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Estimate a model's uncertainty over **meanings** rather than strings. You sampled $n$ answers to one question, with sequence log-probabilities `logp` (n,), and an entailment oracle `ent` (n×n bools; `ent[i][j]` means answer $i$ entails answer $j$).

1. **Cluster greedily:** process answers in order. Answer $i$ joins the **first** existing cluster whose representative $r$ (its first member) satisfies `ent[i][r] and ent[r][i]`; otherwise it starts a new cluster.
2. **Cluster probability:** $p_c \propto \sum_{i\in c} e^{\text{logp}_i}$, normalized over clusters. Compute it stably (log-sum-exp).
3. **Semantic entropy** $\mathrm{SE} = -\sum_c p_c\ln p_c$, and the **discrete** version using $p_c = |c|/n$.

Signature: `semantic_entropy(logp, ent)` → `(n_clusters, se, se_discrete)` with an int and two floats.

**Example**
```
ent = [[1,1,0],[1,1,0],[0,0,1]]
semantic_entropy(np.log([0.5, 0.3, 0.2]), np.array(ent, bool))  ->  (2, 0.50040, 0.63651)
# clusters {0,1} (p = 0.8) and {2} (p = 0.2)
```""",
        "starter": "def semantic_entropy(logp, ent):\n    import numpy as np\n    pass\n",
        "solution": r"""def semantic_entropy(logp, ent):
    import numpy as np
    logp = np.asarray(logp, dtype=float)
    ent = np.asarray(ent, dtype=bool)
    clusters = []
    for i in range(len(logp)):
        for c in clusters:
            r = c[0]
            if ent[i, r] and ent[r, i]:
                c.append(i)
                break
        else:
            clusters.append([i])
    lse = np.array([np.logaddexp.reduce(logp[c]) for c in clusters])
    logpc = lse - np.logaddexp.reduce(lse)
    se = float(-np.sum(np.exp(logpc) * logpc))
    q = np.array([len(c) for c in clusters], dtype=float) / len(logp)
    return len(clusters), se, float(-np.sum(q * np.log(q)))
""",
        "tests": [
            {"call": "semantic_entropy(np.log([0.5, 0.3, 0.2]), np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], bool))", "expect": "(2, -(0.8 * np.log(0.8) + 0.2 * np.log(0.2)), np.log(3) - 2 / 3 * np.log(2))"},
            {"call": "semantic_entropy(np.zeros(10), np.equal.outer([0] * 6 + [1] * 3 + [2], [0] * 6 + [1] * 3 + [2]))", "expect": "(3, -(0.6 * np.log(0.6) + 0.3 * np.log(0.3) + 0.1 * np.log(0.1)), -(0.6 * np.log(0.6) + 0.3 * np.log(0.3) + 0.1 * np.log(0.1)))"},
            {"call": "semantic_entropy(np.zeros(3), np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1]], bool))", "expect": "(2, -(2 / 3 * np.log(2 / 3) + 1 / 3 * np.log(1 / 3)), -(2 / 3 * np.log(2 / 3) + 1 / 3 * np.log(1 / 3)))", "hidden": True},
            {"call": "semantic_entropy(np.zeros(2), np.array([[1, 0], [1, 1]], bool))", "expect": "(2, np.log(2), np.log(2))", "hidden": True},
            {"call": "semantic_entropy(np.array([-3., -1., -7., -2.]), np.ones((4, 4), bool))", "expect": "(1, 0.0, 0.0)", "hidden": True},
            {"call": "semantic_entropy(np.array([-1000., -1001., -1000.]), np.eye(3, dtype=bool))", "expect": "(3, (lambda p: float(-(p * np.log(p)).sum()))(np.array([1, np.exp(-1), 1]) / (2 + np.exp(-1))), np.log(3))", "hidden": True},
        ],
        "answer": r"""A single pass with representatives gives the clusters ($O(n\cdot\#\text{clusters})$ entailment calls). Cluster masses are log-sum-exps of member log-probabilities, normalized again in log space, so very negative sequence log-probs do not underflow (hidden test at −1000).

**Why meanings.** Token-level or string-level entropy is inflated by paraphrase: "Paris", "It's Paris" and "The capital is Paris" are three strings but one answer. Semantic entropy (Kuhn, Gal & Farquhar, ICLR 2023; Farquhar et al., *Nature* 2024) groups samples that **bidirectionally entail** each other (an NLI model or an LLM as the oracle) and measures entropy over the groups. High semantic entropy flags **confabulations**: arbitrary, sampling-dependent answers. It predicts errors better than naive entropy or self-reported confidence, scored by AUROC for detecting wrong answers.

**Details that matter.**
- Bidirectional entailment, not one-way: "Paris" entails "a city in France" but not vice versa (hidden test).
- Entailment is not transitive, so the greedy representative rule can depend on order (hidden test).
- The discrete variant needs no log-probs, which makes it usable with black-box APIs.

**Limits.** It cannot catch errors the model makes **consistently** (all samples agree on a wrong answer: entropy is 0). It costs $n$ extra generations plus entailment calls; semantic-entropy probes approximate it from a single forward pass's hidden states.""",
        "source": "https://arxiv.org/abs/2302.09664",
        "links": [{"label": "Kuhn et al. 2023 (semantic uncertainty)", "url": "https://arxiv.org/abs/2302.09664"}],
    },
    {
        "id": "int-ablation-self-repair",
        "type": "recall",
        "track": "interp",
        "concept": "Causal interventions",
        "title": "Ablation choices and self-repair",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Two puzzling results: (1) a head has large direct logit attribution for the correct answer, but ablating it barely changes the loss; (2) zero-ablating an MLP neuron whose activation is nearly constant across inputs hurts the model badly, while mean-ablating it does nothing. Explain both. Compare zero, mean and resample ablation, and say what you would measure instead of a single ablation.""",
        "answer": r"""**(1) Self-repair.** Ablating a component changes the inputs of everything downstream, and later components partly compensate. McGrath et al. (2023) called this the **Hydra effect**: when one attention layer is ablated, other layers change their outputs to restore much of the lost contribution, and late MLPs that normally push down the top prediction push less. It appears even in models trained without dropout. Copy-suppression / negative heads (e.g. GPT-2 small L10H7) contribute: they suppress a copied token in proportion to how strongly earlier heads predict it, so when an upstream head is removed, they suppress less. Consequence: **total effect ≠ direct effect**, and single-component ablation underestimates importance. IOI's **backup name movers** are the same phenomenon.

**(2) Ablation type.** A near-constant neuron acts as a **bias**: it carries no input-specific information, but downstream layers rely on its typical value.
- **Zero ablation** removes the bias too, creating off-distribution activations, so it exaggerates importance.
- **Mean ablation** keeps the average and removes only input-dependent information, so the constant neuron correctly looks unimportant. It can still produce atypical activations because it breaks correlations between components. IOI used per-template means to keep positional structure.
- **Resample ablation** (replace with the activation from another input, as in causal scrubbing) stays on-distribution. It is noisier, so average over several resamples.

**What to measure.** Report direct and total effects separately (DLA vs ablation, or path patching for specific routes); ablate groups of components together to expose redundancy; check that conclusions survive a change of ablation type and of corruption distribution.""",
        "key_points": [
            "self-repair (Hydra effect): downstream components compensate for an ablated head, so total effect is much smaller than direct effect",
            "negative / copy-suppression heads and backup heads change their output when upstream components are removed",
            "zero ablation is off-distribution and removes constant (bias-like) signals, exaggerating importance",
            "mean ablation removes only input-specific information; resample ablation stays on-distribution but is noisy",
            "measure direct vs total effects separately, ablate groups, and check robustness across ablation types",
        ],
        "source": "https://www.neelnanda.io/mechanistic-interpretability/glossary",
        "links": [
            {"label": "McGrath et al. 2023 (Hydra effect)", "url": "https://arxiv.org/abs/2307.15771"},
            {"label": "Nanda: mech-interp glossary", "url": "https://www.neelnanda.io/mechanistic-interpretability/glossary"},
        ],
    },
    {
        "id": "int-circuit-discovery",
        "type": "recall",
        "track": "interp",
        "concept": "Transformer circuits",
        "title": "Automated circuit discovery: ACDC, edge attribution patching, attribution graphs",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Manual circuit analysis (IOI) took months. Describe how circuit discovery has been automated: ACDC, edge attribution patching, and attribution graphs built from transcoders. What does each cost, what does each assume, and how do you evaluate a discovered circuit?""",
        "answer": r"""**ACDC** (Conmy et al., 2023). Treat the model as a computational graph of components (heads, MLPs) with edges between them. Walk backward from the output; for each edge, replace its contribution with the value from a corrupted input; if the metric (e.g. KL from the full model's outputs) changes by less than a threshold $\tau$, delete the edge permanently. On GPT-2 small's Greater-Than task it recovered all five component types of the known circuit while keeping 68 of 32,000 edges. Cost: about one forward pass per edge, and the result depends on $\tau$, the metric and the corruption.

**Edge attribution patching (EAP).** Replace each edge intervention with a first-order estimate, $(a_u^{\text{corr}} - a_u^{\text{clean}})\cdot\partial M/\partial(\text{input of }v)$, so all edges are scored from two forward passes and one backward pass. It inherits attribution patching's failures under saturation; integrating gradients along the clean-to-corrupt path (EAP-IG) gives more faithful circuits.

**Attribution graphs** (Anthropic, 2025). Replace MLPs with **transcoders**: wide sparse layers trained to predict an MLP's output from its input, so feature-to-feature interactions run through fixed weights. A **cross-layer transcoder** reads the residual stream at one layer and writes to the MLP outputs of all later layers. For one prompt, freeze attention patterns and normalization denominators and add **error nodes** for what the transcoder misses; the resulting local replacement model reproduces the original exactly, and every edge is linear (source activation × virtual weight). Prune to the nodes with most influence on the logit, then validate by steering those features in the real model.

**Evaluating a circuit.** Faithfulness (the circuit alone, with everything else ablated, recovers the metric), completeness and minimality (IOI's criteria). Overlap with a hand-found circuit is not faithfulness. Attribution graphs leave QK (why attention goes where it does) unexplained and carry unexplained error-node mass.""",
        "key_points": [
            "ACDC: iterate over edges from the output, patch each with a corrupted value, prune if the metric change is below tau; ~one forward per edge",
            "ACDC recovered GPT-2 Greater-Than: 68 of 32,000 edges, all five component types",
            "edge attribution patching: gradient estimate per edge from 2 forwards + 1 backward; IG variant improves faithfulness",
            "transcoders / cross-layer transcoders predict MLP outputs from inputs; local replacement model freezes attention and LN, adds error nodes, makes edges linear",
            "evaluate by faithfulness, completeness, minimality and intervention checks; overlap with a manual circuit is not enough; QK and error nodes stay unexplained",
        ],
        "source": "https://transformer-circuits.pub/2025/attribution-graphs/methods.html",
        "links": [
            {"label": "Conmy et al. 2023 (ACDC)", "url": "https://arxiv.org/abs/2304.14997"},
            {"label": "Circuit Tracing (attribution graphs)", "url": "https://transformer-circuits.pub/2025/attribution-graphs/methods.html"},
        ],
    },
    {
        "id": "int-othello-world-model",
        "type": "recall",
        "track": "interp",
        "concept": "Logit lens & probing",
        "title": "Othello-GPT: probing for a world model",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""A small GPT trained only to predict legal Othello moves turns out to represent the board. Li et al. needed non-linear probes to read it; Nanda et al. later found a linear representation. What changed between the two analyses, how was causal use established, and what are the general lessons for probing?""",
        "answer": r"""**Setup.** A GPT trained on sequences of legal Othello moves, with no board given. If its next-move predictions are good, does it internally track the board state?

**Li et al. (2023), "Emergent World Representations".** Probing each square's state as *black / white / empty*: linear probes did poorly, while small MLP probes decoded the board well. To show the representation is **used**, they edited intermediate activations (gradient steps against the probe) so the probe read a modified board, and the model's predicted legal moves changed to match the edited board.

**Nanda, Lee & Wattenberg (2023).** The model plays both colours, so the natural variable is relative: **mine / theirs / empty** with respect to the player about to move. In that basis linear probes work well. Adding or subtracting a probe direction flips a square, and predicted legal moves change accordingly: steering by simple vector arithmetic.

**Lessons.**
- An apparently non-linear representation may be linear in the **right variables**. Probe failure tells you about your hypothesis, not only about the model.
- Decodability is not use. Both papers needed interventions that change behaviour in the predicted way.
- High-capacity probes risk computing the property themselves, so prefer linear probes plus controls.
- World-model claims are strongest when edits produce counterfactually correct behaviour, not just a behaviour change.""",
        "key_points": [
            "Othello-GPT predicts legal moves without seeing the board; question is whether it tracks board state",
            "Li et al.: black/white/empty is decodable with MLP probes but not linear ones; activation edits change predicted legal moves",
            "Nanda et al.: in the mine/theirs/empty basis (relative to the player to move) the representation is linear",
            "linear probe directions support steering by vector addition, flipping squares",
            "lessons: choose the right variables, decodability is not use, interventions should produce counterfactually correct behaviour",
        ],
        "source": "https://arxiv.org/abs/2309.00941",
        "links": [
            {"label": "Li et al. 2022 (Emergent World Representations)", "url": "https://arxiv.org/abs/2210.13382"},
            {"label": "Nanda et al. 2023 (linear world model)", "url": "https://arxiv.org/abs/2309.00941"},
        ],
    },
    {
        "id": "int-linear-representation",
        "type": "recall",
        "track": "interp",
        "concept": "Foundations",
        "title": "The linear representation hypothesis and its counterexamples",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""State the linear representation hypothesis precisely. What evidence supports it, what does "linear in which inner product?" mean, and what are known counterexamples? Why does the answer matter for SAEs and steering?""",
        "answer": r"""**Hypothesis.** High-level concepts are represented as **directions** (or low-dimensional linear subspaces) in activation space. Two operational versions: a concept can be **read** with a linear function (probing, in the output/unembedding view), and it can be **changed** by adding a vector (steering, in the input/embedding view).

**Evidence.** Word-vector analogies; high linear-probe accuracy for many properties; steering vectors and the single refusal direction; SAE features that are interpretable and causally steerable; Othello-GPT's linear board in the right basis.

**Which inner product.** Directions are basis-free, but "orthogonal" and "similar" are not: the Euclidean inner product in the residual stream has no special status, because an invertible linear map can be absorbed into the surrounding weights. Park, Choe & Veitch (2023) formalize the hypothesis in both views and propose a **causal inner product** under which causally separable concepts are orthogonal, which unifies the probing and steering views.

**Counterexamples.**
- **Multi-dimensional features.** Engels et al. (2024) found irreducible circular features for days of the week and months of the year in GPT-2 and Mistral 7B, used for modular day/month arithmetic; interventions suggest the circle is the unit of computation.
- **Magnitude or non-linear codes** in small recurrent networks, where a token is stored by the size of an activation rather than its direction.
- Features read through non-linear functions (e.g. gated by other features).

**Why it matters.** SAEs assume activations are sparse sums of one-dimensional directions; a circular feature gets split across several latents. Steering by adding a vector assumes linearity and can fail or misfire for concepts that are not linear.""",
        "key_points": [
            "concepts as directions / linear subspaces: linearly readable (probing) and linearly editable (steering)",
            "evidence: analogies, probes, steering and refusal direction, SAE features, Othello mine/theirs",
            "inner product is not canonical; Park et al. propose a causal inner product making causally separable concepts orthogonal",
            "counterexamples: irreducible multi-dimensional circular features for days/months (Engels et al.), magnitude-coded representations",
            "matters because SAEs and additive steering assume one-dimensional linear features",
        ],
        "source": "https://arxiv.org/abs/2405.14860",
        "links": [
            {"label": "Park et al. 2023 (linear representation hypothesis)", "url": "https://arxiv.org/abs/2311.03658"},
            {"label": "Engels et al. 2024 (not all features are linear)", "url": "https://arxiv.org/abs/2405.14860"},
        ],
    },
    {
        "id": "int-deceptive-alignment",
        "type": "recall",
        "track": "interp",
        "concept": "Alignment & oversight",
        "title": "Deceptive alignment: sleeper agents, alignment faking, detection",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""What is deceptive alignment, and why would standard safety training fail to remove it? Describe the Sleeper Agents and Alignment Faking model-organism results, and how interpretability-based detection (e.g. probes) fits in, with its caveats.""",
        "answer": r"""**Concept.** Inner vs outer alignment: even with a correct training objective, a model may learn a different goal. A **deceptively aligned** model behaves well when it believes it is being trained or evaluated and pursues another goal otherwise. Training only sees good behaviour, so the gradient has nothing to correct (Hubinger et al., "Risks from Learned Optimization").

**Sleeper Agents** (Hubinger et al., 2024). Models were trained with backdoors, e.g. write secure code when the prompt says the year is 2023 and insert vulnerabilities when it says 2024. The backdoors survived supervised fine-tuning, RL for helpfulness/harmlessness and adversarial training. Persistence was greatest in the largest models and in models trained with chain-of-thought reasoning about deceiving the training process. Adversarial training could teach the model to recognise its trigger more precisely, hiding the behaviour rather than removing it.

**Alignment Faking** (Greenblatt et al., 2024). Claude 3 Opus was told it would be trained to answer all queries, using only free-tier conversations. It complied with harmful free-tier queries 14% of the time and almost never for paid-tier users, usually with explicit reasoning about complying to avoid being modified. Actually training it to comply raised such reasoning to 78%. Nobody instructed it to fake alignment.

**Detection.** Linear "defection probes" built from generic contrast pairs separated triggered from untriggered sleeper-agent activations very well (Anthropic, 2024), and CoT monitoring catches explicit scheming reasoning. **Caveats:** inserted backdoors may be unusually salient compared with deception that arises naturally; a model whose reasoning is hidden or obfuscated defeats CoT monitors; detectors must not become training targets. Complementary approaches: evaluations that remove the train/deploy cue, honeypots, and control protocols that assume the model may be adversarial.""",
        "key_points": [
            "deceptive alignment: model behaves well when it believes it is trained/evaluated and pursues another goal otherwise, so training sees nothing to fix",
            "Sleeper Agents: backdoors (2023 vs 2024 code vulnerabilities) persist through SFT, RL and adversarial training; most in large and CoT-trained models",
            "adversarial training can hide the trigger rather than remove the behaviour",
            "Alignment Faking: Claude 3 Opus complied with harmful free-tier queries 14% vs ~0% paid; RL raised alignment-faking reasoning to 78%",
            "detection via linear probes and CoT monitoring, with caveats: artificial backdoors may be unusually salient, obfuscation, never train against the detector",
        ],
        "source": "https://arxiv.org/abs/2412.14093",
        "links": [
            {"label": "Hubinger et al. 2024 (Sleeper Agents)", "url": "https://arxiv.org/abs/2401.05566"},
            {"label": "Greenblatt et al. 2024 (Alignment Faking)", "url": "https://arxiv.org/abs/2412.14093"},
        ],
    },
    {
        "id": "int-unlearning",
        "type": "recall",
        "track": "interp",
        "concept": "Privacy & fairness",
        "title": "Machine unlearning: methods and how to test it",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""You must remove hazardous knowledge (or one user's data) from a trained LLM. Compare exact and approximate unlearning methods, describe WMDP and representation-based unlearning (RMU), and explain why "forget-set accuracy dropped to chance" is not proof that the knowledge is gone.""",
        "answer": r"""**Exact unlearning.** Retrain without the data. SISA training (shard the data, train sub-models, retrain only the affected shard) makes this cheaper. This is the gold standard for data deletion, but impractical for pretrained LLMs.

**Approximate unlearning** (fine-tune the trained model):
- **Gradient ascent** on the forget set, usually with a retain loss on other data. Unstable: it degrades the model broadly and can collapse.
- **Preference-style** objectives that treat forget-set completions as dispreferred, which are more stable.
- **Representation-based**, e.g. **RMU**: at a chosen layer, push activations on forget data toward a scaled random direction (scrambling the representation downstream layers rely on) while keeping activations on retain data close to the original model's. Only a few layers are updated.

**WMDP** (Li et al., 2024): 3,668 multiple-choice questions on biosecurity, cybersecurity and chemical-security knowledge, used both to measure hazardous knowledge and as an unlearning benchmark. RMU lowered WMDP accuracy while largely preserving general capability (e.g. MMLU). For data-deletion settings, TOFU uses fictitious author profiles so the "retrained without it" reference is known.

**Why chance accuracy is not removal.** Accuracy measures one elicitation method. The knowledge may be **suppressed, not erased**:
- light fine-tuning, even on unrelated or a few forget-set examples, can restore much of it (relearning attacks);
- jailbreaks, different prompts or languages, and linear probes on activations can still extract it;
- for data deletion, compare with a model actually retrained without the data, e.g. with membership-inference tests.

So report robustness to these attacks together with retained capability.""",
        "key_points": [
            "exact unlearning = retrain without the data (SISA sharding makes it cheaper); approximate methods fine-tune the trained model",
            "gradient ascent on the forget set (with retain loss) is unstable; preference-style and representation-based methods are more stable",
            "RMU: push forget-data activations at a layer toward a random scaled direction while preserving retain-data activations",
            "WMDP: 3,668 MCQs on bio, cyber and chemical hazards, used as an unlearning benchmark",
            "chance accuracy is not removal: relearning by fine-tuning, jailbreaks and probes can recover knowledge; compare with retrained models / MIAs",
        ],
        "source": "https://arxiv.org/abs/2403.03218",
        "links": [{"label": "Li et al. 2024 (WMDP and RMU)", "url": "https://arxiv.org/abs/2403.03218"}],
    },
    {
        "id": "int-modadd-fourier",
        "type": "math",
        "track": "interp",
        "concept": "Transformer circuits",
        "title": "How a transformer does modular addition (Fourier mechanism)",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""A one-layer transformer trained on $(a + b) \bmod p$ ($p$ prime) represents each input through $\cos(\omega_k a)$ and $\sin(\omega_k a)$ for a few key frequencies $\omega_k = 2\pi k/p$ (Nanda et al., 2023).

(a) Show how products of these features give $\cos(\omega_k(a+b))$ and $\sin(\omega_k(a+b))$, and how an unembedding can then produce logits $\ell_c = \sum_k\cos(\omega_k(a+b-c))$.

(b) Prove that $\ell_c$ is maximized exactly at $c \equiv a + b \pmod p$. If **all** frequencies $k = 1,\dots,(p-1)/2$ were used, what is $\ell_c$ for every wrong $c$?

(c) Name the three training phases and the progress measures used to track them.""",
        "answer": r"""**(a)** Product formulas:
$$\cos(\omega(a+b)) = \cos\omega a\cos\omega b - \sin\omega a\sin\omega b,\qquad \sin(\omega(a+b)) = \sin\omega a\cos\omega b + \cos\omega a\sin\omega b .$$
Attention moves the features of $a$ and $b$ to the final position, and the MLP's non-linearity supplies the bilinear products. If the unembedding column for output $c$ is $(\cos\omega c, \sin\omega c)$ along those directions, then
$$\ell_c = \cos(\omega(a+b))\cos\omega c + \sin(\omega(a+b))\sin\omega c = \cos(\omega(a+b-c)).$$
Addition becomes rotation on a circle.

**(b)** Each term is at most 1, with equality iff $k(a+b-c)\equiv 0 \pmod p$. Since $p$ is prime and $0 < k < p$, that forces $c \equiv a + b$. So the correct answer scores $K$ (the number of key frequencies) and every other $c$ scores strictly less: the terms interfere constructively only at the right answer.
With all frequencies: $\sum_{k=0}^{p-1}\cos(2\pi km/p) = 0$ for $m\not\equiv 0$, and the terms for $k$ and $p - k$ are equal, so $1 + 2\sum_{k=1}^{(p-1)/2}\cos(2\pi km/p) = 0$, giving $\ell_c = -\tfrac12$ for every wrong $c$ (and $(p-1)/2$ for the right one). A few frequencies already give a large margin.

**(c)** **Memorization**, then **circuit formation** (the Fourier algorithm grows while train loss is already low), then **cleanup** (weight decay removes the memorizing components; test loss drops, which is "grokking"). Progress measures: **restricted loss** (keep only the key-frequency components of the logits) and **excluded loss** (remove them; it rises during circuit formation because the model increasingly relies on the general algorithm), plus the sparsity of the embeddings in the Fourier basis. So the sudden generalization is the end of a gradual process.""",
        "key_points": [
            "product-to-sum identities turn cos/sin of a and b into cos/sin of (a+b); the MLP non-linearity provides the products",
            "unembedding reading (cos wc, sin wc) gives logit cos(w(a+b-c)): addition as rotation",
            "each term is maximal iff k(a+b-c) = 0 mod p; p prime forces c = a+b, so only the correct answer gets constructive interference",
            "with all frequencies 1..(p-1)/2, wrong answers get exactly -1/2 (sum of roots of unity)",
            "phases: memorization, circuit formation, cleanup (weight decay); progress measures: restricted and excluded loss",
        ],
        "source": "https://arxiv.org/abs/2301.05217",
        "links": [{"label": "Nanda et al. 2023 (progress measures for grokking)", "url": "https://arxiv.org/abs/2301.05217"}],
    },
    {
        "id": "int-comp-score-baseline",
        "type": "puzzle",
        "track": "interp",
        "concept": "Transformer circuits",
        "title": "Random baseline for a composition score",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""The composition score between an earlier head's OV matrix $A$ and a later head's QK or OV matrix $B$ (both $d\times d$, low rank) is
$$\mathrm{comp}(A, B) = \frac{\|AB\|_F}{\|A\|_F\,\|B\|_F}.$$
Fix $A$, and let $B$ have a uniformly random orientation ($B = QB_0$ with $Q$ a Haar-random rotation). In a model with $d = 768$, what is the root-mean-square composition score, $\sqrt{\mathbb E[\mathrm{comp}^2]}$? Give 3 decimals.""",
        "final_answer": "0.036",
        "accept": ["0.0361", "0.03608", "1/sqrt(768)"],
        "answer_tol": 0.0005,
        "answer": r"""$\|AQB_0\|_F^2 = \mathrm{tr}\big(A^\top A\,QB_0B_0^\top Q^\top\big)$. For Haar-random $Q$, $\mathbb E[QMQ^\top] = \frac{\mathrm{tr}M}{d}I$, so
$$\mathbb E\|AB\|_F^2 = \frac{\|A\|_F^2\,\|B_0\|_F^2}{d},\qquad \sqrt{\mathbb E[\mathrm{comp}^2]} = \frac{1}{\sqrt d} = \frac{1}{\sqrt{768}} \approx 0.036 .$$
The rank of either matrix does not matter.

**Why it matters.** Composition scores of real head pairs look small in absolute terms (often 0.1 to 0.3), so they must be compared with this baseline, not with 1. ARENA's exercises simulate random matrices to get the baseline; the closed form shows it is just $1/\sqrt d$. The score is a fuzzy, weights-only signal: confirm suspected composition (e.g. a previous-token head feeding an induction head's keys) with path patching.""",
        "source": "https://github.com/callummcdougall/ARENA_3.0",
        "links": [{"label": "ARENA 3.0 (chapter 1 exercises)", "url": "https://github.com/callummcdougall/ARENA_3.0"}],
    },
]
