# Deep Learning Core track (dl). See CONTENT_SPEC.md.
# Code items use numpy only. Shared test helpers live in setup strings below.

_NG = '''
def _rng(s):
    return np.random.default_rng(s)

def _ng(f, x, eps=1e-6):
    x = np.array(x, dtype=float)
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        o = x[i]
        x[i] = o + eps
        a = f(x)
        x[i] = o - eps
        b = f(x)
        x[i] = o
        g[i] = (a - b) / (2 * eps)
    return g
'''

_CONV_REF = '''
def _conv_ref(x, w, b, s, p):
    from numpy.lib.stride_tricks import sliding_window_view
    xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
    win = sliding_window_view(xp, w.shape[2:], axis=(2, 3))[:, :, ::s, ::s]
    return np.einsum('nchwij,fcij->nfhw', win, w) + b[None, :, None, None]
'''

ITEMS = [
    # ------------------------------------------------------------------ Backprop (code)
    {
        "id": "dl-linear-fwd-bwd",
        "type": "code",
        "track": "dl",
        "concept": "Backprop",
        "title": "Linear layer forward + backward",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement the forward and backward pass of a fully connected layer in PyTorch weight layout.

`linear_forward_backward(x, W, b, dy) -> (y, dx, dW, db)`

- `x`: `(N, D_in)`, `W`: `(D_out, D_in)`, `b`: `(D_out,)`
- forward: $y = xW^\top + b$, shape `(N, D_out)`
- `dy` $= \partial L/\partial y$, shape `(N, D_out)`
- return `dx`, `dW`, `db` with exactly the shapes of `x`, `W`, `b` (so `db` is 1-D even when `N = 1`).

**Example**
```
x  = [[1, 2]]; W = [[1, 0], [0, 1], [1, 1]]; b = [0, 0, 1]; dy = [[1, 1, 1]]
y  = [[1, 2, 4]]
dx = [[2, 2]]
dW = [[1, 2], [1, 2], [1, 2]]
db = [1, 1, 1]
```""",
        "starter": "def linear_forward_backward(x, W, b, dy):\n    import numpy as np\n    pass\n",
        "solution": '''def linear_forward_backward(x, W, b, dy):
    import numpy as np
    y = x @ W.T + b
    dx = dy @ W
    dW = dy.T @ x
    db = dy.sum(axis=0)
    return y, dx, dW, db
''',
        "setup": _NG + '''
def _fd_linear(seed):
    r = _rng(seed)
    x = r.standard_normal((4, 3)); W = r.standard_normal((5, 3)); b = r.standard_normal(5); dy = r.standard_normal((4, 5))
    _, dx, dW, db = linear_forward_backward(x, W, b, dy)
    L = lambda x_, W_, b_: float(np.sum((x_ @ W_.T + b_) * dy))
    e = [np.abs(dx - _ng(lambda t: L(t, W, b), x)).max(),
         np.abs(dW - _ng(lambda t: L(x, t, b), W)).max(),
         np.abs(db - _ng(lambda t: L(x, W, t), b)).max()]
    return float(max(e))
''',
        "tests": [
            {"call": "linear_forward_backward(np.array([[1., 2.]]), np.array([[1., 0.], [0., 1.], [1., 1.]]), np.array([0., 0., 1.]), np.array([[1., 1., 1.]]))",
             "expect": "(np.array([[1., 2., 4.]]), np.array([[2., 2.]]), np.array([[1., 2.], [1., 2.], [1., 2.]]), np.array([1., 1., 1.]))"},
            {"call": "[a.shape for a in linear_forward_backward(np.ones((4, 3)), np.ones((5, 3)), np.zeros(5), np.ones((4, 5)))]",
             "expect": "[(4, 5), (4, 3), (5, 3), (5,)]"},
            {"call": "_fd_linear(1)", "check": "out < 1e-6", "hidden": True},
            {"call": "_fd_linear(2)", "check": "out < 1e-6", "hidden": True},
            {"call": "linear_forward_backward(_rng(5).standard_normal((3, 4)), _rng(6).standard_normal((2, 4)), _rng(7).standard_normal(2), np.zeros((3, 2)))[0]",
             "expect": "_rng(5).standard_normal((3, 4)) @ _rng(6).standard_normal((2, 4)).T + _rng(7).standard_normal(2)", "hidden": True},
        ],
        "answer": r"""With $y = xW^\top + b$ and upstream $G = \partial L/\partial y$:
- $dx = G W$ (shape `(N, D_in)`)
- $dW = G^\top x$ (sum over the batch of outer products $g_n x_n^\top$)
- $db = \sum_n g_n$ (the bias is broadcast in the forward pass, so its gradient sums over every axis it was broadcast along).

Sanity trick: each gradient must have the shape of its variable, and there is only one way to multiply the available matrices to get it. Cost: two GEMMs in the backward, each the same FLOPs as the forward ($2ND_{in}D_{out}$), which is why backward ≈ 2× forward. Pitfalls: forgetting to sum `db` over the batch, or keeping it as `(1, D_out)`.""",
    },
    {
        "id": "dl-relu-gelu-fwd-bwd",
        "type": "code",
        "track": "dl",
        "concept": "Activations",
        "title": "ReLU and GELU (tanh) forward + backward",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement two elementwise activations with their backward pass. Each takes the input `x` and the upstream gradient `dy` (same shape) and returns `(y, dx)` where `dx = dy * f'(x)`.

1. `relu_fwd_bwd(x, dy)`: $y = \max(0, x)$; use $f'(0) = 0$.
2. `gelu_tanh_fwd_bwd(x, dy)`: the tanh approximation of GELU
$$y = \tfrac12 x\,\big(1 + \tanh u\big),\qquad u = \sqrt{2/\pi}\,\big(x + 0.044715\,x^3\big).$$

Must stay finite for $|x|$ up to 50.

**Example**
```
relu_fwd_bwd([-1, 0, 2], [5, 5, 5])      -> ([0, 0, 2], [0, 0, 5])
gelu_tanh_fwd_bwd([0, 1], [1, 1])[0]     -> [0, 0.841192]
gelu_tanh_fwd_bwd([0], [1])[1]           -> [0.5]
```""",
        "starter": "def relu_fwd_bwd(x, dy):\n    import numpy as np\n    pass\n\n\ndef gelu_tanh_fwd_bwd(x, dy):\n    import numpy as np\n    pass\n",
        "solution": '''def relu_fwd_bwd(x, dy):
    import numpy as np
    x = np.asarray(x, dtype=float)
    return np.maximum(x, 0.0), dy * (x > 0)


def gelu_tanh_fwd_bwd(x, dy):
    import numpy as np
    x = np.asarray(x, dtype=float)
    k = np.sqrt(2.0 / np.pi)
    u = k * (x + 0.044715 * x ** 3)
    t = np.tanh(u)
    y = 0.5 * x * (1.0 + t)
    dudx = k * (1.0 + 3 * 0.044715 * x ** 2)
    grad = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t ** 2) * dudx
    return y, dy * grad
''',
        "setup": _NG + '''
def _fd_gelu():
    x = np.linspace(-4, 4, 17) + 0.013
    _, d = gelu_tanh_fwd_bwd(x, np.ones_like(x))
    num = np.array([(gelu_tanh_fwd_bwd(np.array([v + 1e-6]), np.ones(1))[0][0] - gelu_tanh_fwd_bwd(np.array([v - 1e-6]), np.ones(1))[0][0]) / 2e-6 for v in x])
    return float(np.abs(d - num).max())
''',
        "tests": [
            {"call": "relu_fwd_bwd(np.array([-1., 0., 2.]), np.array([5., 5., 5.]))", "expect": "(np.array([0., 0., 2.]), np.array([0., 0., 5.]))"},
            {"call": "gelu_tanh_fwd_bwd(np.array([0., 1., -1., 2.]), np.ones(4))[0]", "expect": "np.array([0., 0.84119199, -0.15880801, 1.95459769])", "tol": 1e-7},
            {"call": "gelu_tanh_fwd_bwd(np.array([0.]), np.array([1.]))[1]", "expect": "np.array([0.5])"},
            {"call": "_fd_gelu()", "check": "out < 1e-6", "hidden": True},
            {"call": "gelu_tanh_fwd_bwd(np.array([0.7, -0.3]), np.array([2., -3.]))[1]", "expect": "np.array([2., -3.]) * gelu_tanh_fwd_bwd(np.array([0.7, -0.3]), np.ones(2))[1]", "hidden": True},
            {"call": "gelu_tanh_fwd_bwd(np.array([-50., 50.]), np.ones(2))", "check": "np.allclose(out[0], [0., 50.]) and np.allclose(out[1], [0., 1.]) and np.all(np.isfinite(out[1]))", "hidden": True},
            {"call": "relu_fwd_bwd(np.array([[0.5, -2.], [3., 0.]]), np.array([[1., 2.], [3., 4.]]))[1]", "expect": "np.array([[1., 0.], [3., 0.]])", "hidden": True},
        ],
        "answer": r"""ReLU: $dx = dy\cdot\mathbb 1[x>0]$ (the subgradient at 0 is a convention; PyTorch uses 0).

GELU-tanh: product rule on $y = \tfrac12 x(1+\tanh u)$:
$$y' = \tfrac12(1+\tanh u) + \tfrac12 x\,(1-\tanh^2 u)\,\sqrt{2/\pi}\,(1 + 3\cdot 0.044715\,x^2).$$
At $x=0$ this is $0.5$; for $x\to+\infty$ it tends to 1. GELU is non-monotone: its minimum is at $x\approx-0.75$ (value $\approx-0.17$), so the derivative is negative for $x<-0.75$ and tends to 0 from below as $x\to-\infty$. `np.tanh` saturates cleanly, so no overflow handling is needed. Exact GELU is $x\Phi(x)$ with derivative $\Phi(x) + x\varphi(x)$; the tanh form was a speed approximation that GPT-2/BERT kept. Unlike ReLU, GELU has nonzero gradient for small negative inputs, which reduces dead units.""",
        "links": [{"label": "GELU paper (arXiv 1606.08415)", "url": "https://arxiv.org/abs/1606.08415"}],
    },
    {
        "id": "dl-softmax-ce-fused",
        "type": "code",
        "track": "dl",
        "concept": "Losses",
        "title": "Fused softmax cross-entropy: loss and gradient",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `softmax_ce(logits, y) -> (loss, dlogits)`.

- `logits`: `(N, C)` floats, `y`: `(N,)` integer class ids.
- `loss`: Python float, the **mean** over the batch of $-\log \mathrm{softmax}(z_n)_{y_n}$.
- `dlogits`: `(N, C)`, the gradient of that mean loss w.r.t. the logits.
- Must be stable: logits around $\pm 1000$ must give finite loss and gradient.

**Example**
```
softmax_ce(np.zeros((2, 4)), np.array([0, 3]))
-> (1.3862944,  [[-0.375, 0.125, 0.125, 0.125],
                 [ 0.125, 0.125, 0.125, -0.375]])
```""",
        "starter": "def softmax_ce(logits, y):\n    import numpy as np\n    pass\n",
        "solution": '''def softmax_ce(logits, y):
    import numpy as np
    z = np.asarray(logits, dtype=float)
    N = z.shape[0]
    z = z - z.max(axis=1, keepdims=True)
    lse = np.log(np.exp(z).sum(axis=1, keepdims=True))
    logp = z - lse
    loss = -logp[np.arange(N), y].mean()
    d = np.exp(logp)
    d[np.arange(N), y] -= 1.0
    return float(loss), d / N
''',
        "setup": _NG + '''
def _fd_sce(seed):
    r = _rng(seed)
    z = 3 * r.standard_normal((5, 4)); y = r.integers(0, 4, 5)
    _, d = softmax_ce(z, y)
    return float(np.abs(d - _ng(lambda t: softmax_ce(t, y)[0], z)).max())
''',
        "tests": [
            {"call": "softmax_ce(np.zeros((2, 4)), np.array([0, 3]))", "expect": "(np.log(4.), np.array([[-0.375, 0.125, 0.125, 0.125], [0.125, 0.125, 0.125, -0.375]]))"},
            {"call": "softmax_ce(np.array([[1000., 0.], [0., 1000.]]), np.array([0, 0]))[0]", "expect": "500.0"},
            {"call": "softmax_ce(np.array([[1000., 0.]]), np.array([1]))[1]", "expect": "np.array([[1., -1.]])", "hidden": True},
            {"call": "_fd_sce(0)", "check": "out < 1e-6", "hidden": True},
            {"call": "softmax_ce(_rng(3).standard_normal((6, 5)), np.array([0, 1, 2, 3, 4, 0]))[1]", "check": "np.allclose(out.sum(axis=1), 0) and out.shape == (6, 5)", "hidden": True},
        ],
        "answer": r"""Write $\log p = z - \mathrm{LSE}(z)$ with $\mathrm{LSE}(z) = m + \log\sum_j e^{z_j - m}$, $m=\max_j z_j$. Then $L = -\frac1N\sum_n \log p_{n,y_n}$ and $\partial L/\partial z_n = (p_n - e_{y_n})/N$.

Fusing matters: computing softmax then `log` separately gives `log(0) = -inf` when a probability underflows, while the log-softmax form never exponentiates a positive number. The gradient is bounded in $[-1/N, 1/N]$, rows sum to zero (softmax shift invariance). Cost $O(NC)$; at LLM vocab sizes the logits tensor dominates memory, so real kernels (e.g. chunked/fused CE) never materialize full `float32` probabilities. Pitfall: forgetting the $1/N$ in the gradient when the loss is a mean.""",
    },
    {
        "id": "dl-mlp-backward",
        "type": "code",
        "track": "dl",
        "concept": "Backprop",
        "title": "2-layer MLP: loss and all gradients",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement backprop for a 2-layer ReLU MLP classifier (math layout, weights are `(in, out)`):

$$h = \mathrm{ReLU}(xW_1 + b_1),\quad z = hW_2 + b_2,\quad L = \frac1N\sum_n -\log\mathrm{softmax}(z_n)_{y_n}$$

`mlp_loss_grads(x, y, W1, b1, W2, b2) -> (loss, grads)`

- `x`: `(N, D)`, `y`: `(N,)` ints, `W1`: `(D, H)`, `b1`: `(H,)`, `W2`: `(H, C)`, `b2`: `(C,)`
- `loss`: float; `grads`: dict with keys `"W1", "b1", "W2", "b2"`, each the shape of its parameter.
- Use ReLU'(0) = 0. Make the softmax numerically stable.

**Example** (all weights zero, `C = 3`, `y = [0, 2]`): loss $= \log 3$, all grads zero except `b2 = [-1/6, 1/3, -1/6]`.""",
        "starter": "def mlp_loss_grads(x, y, W1, b1, W2, b2):\n    import numpy as np\n    pass\n",
        "solution": '''def mlp_loss_grads(x, y, W1, b1, W2, b2):
    import numpy as np
    N = x.shape[0]
    a = x @ W1 + b1
    h = np.maximum(a, 0.0)
    z = h @ W2 + b2
    z = z - z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    loss = -logp[np.arange(N), y].mean()
    dz = np.exp(logp)
    dz[np.arange(N), y] -= 1.0
    dz /= N
    dW2 = h.T @ dz
    db2 = dz.sum(axis=0)
    dh = dz @ W2.T
    da = dh * (a > 0)
    dW1 = x.T @ da
    db1 = da.sum(axis=0)
    return float(loss), {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
''',
        "setup": _NG + '''
def _mlp_case(seed):
    r = _rng(seed)
    return (r.standard_normal((6, 4)), r.integers(0, 3, 6), r.standard_normal((4, 5)),
            0.1 * r.standard_normal(5), r.standard_normal((5, 3)), 0.1 * r.standard_normal(3))

def _fd_mlp(seed, name):
    x, y, W1, b1, W2, b2 = _mlp_case(seed)
    P = {"W1": W1, "b1": b1, "W2": W2, "b2": b2}
    _, g = mlp_loss_grads(x, y, W1, b1, W2, b2)
    def f(t):
        Q = dict(P); Q[name] = t
        return mlp_loss_grads(x, y, Q["W1"], Q["b1"], Q["W2"], Q["b2"])[0]
    return float(np.abs(g[name] - _ng(f, P[name])).max())

def _mlp_loss_ref(seed):
    x, y, W1, b1, W2, b2 = _mlp_case(seed)
    z = np.maximum(x @ W1 + b1, 0) @ W2 + b2
    return float(np.mean(np.log(np.exp(z).sum(1)) - z[np.arange(len(y)), y]))
''',
        "tests": [
            {"call": "mlp_loss_grads(np.array([[1., 2.], [3., 4.]]), np.array([0, 2]), np.zeros((2, 3)), np.zeros(3), np.zeros((3, 3)), np.zeros(3))",
             "expect": "(np.log(3.), {'W1': np.zeros((2, 3)), 'b1': np.zeros(3), 'W2': np.zeros((3, 3)), 'b2': np.array([-1/6, 1/3, -1/6])})"},
            {"call": "_fd_mlp(0, 'W2')", "check": "out < 1e-6"},
            {"call": "_fd_mlp(0, 'W1')", "check": "out < 1e-6", "hidden": True},
            {"call": "max(_fd_mlp(1, 'b1'), _fd_mlp(1, 'b2'))", "check": "out < 1e-6", "hidden": True},
            {"call": "mlp_loss_grads(*_mlp_case(2))[0]", "expect": "_mlp_loss_ref(2)", "hidden": True},
        ],
        "answer": r"""Cache the forward intermediates ($a = xW_1+b_1$, $h$, $z$), then walk back:
1. $dz = (\mathrm{softmax}(z) - \mathrm{onehot}(y))/N$
2. $dW_2 = h^\top dz$, $db_2 = \sum_n dz_n$, $dh = dz\,W_2^\top$
3. $da = dh \odot \mathbb 1[a>0]$
4. $dW_1 = x^\top da$, $db_1 = \sum_n da_n$.

Verify with central differences $\frac{f(\theta+\epsilon e_i)-f(\theta-\epsilon e_i)}{2\epsilon}$ (error $O(\epsilon^2)$) in float64, on a few coordinates per tensor, away from ReLU kinks. Cost: backward ≈ 2× forward FLOPs. Pitfalls: masking with $h>0$ vs $a>0$ (equivalent here but not for other activations), the $1/N$, and transposes when the layout is `(in, out)` instead of PyTorch's `(out, in)`.""",
    },
    {
        "id": "dl-grad-check",
        "type": "code",
        "track": "dl",
        "concept": "Backprop",
        "title": "Gradient checker with relative error",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Write a numerical gradient checker.

`grad_check(f, x, analytic, eps=1e-5) -> float`

- `f`: function from a float array (any shape) to a scalar.
- `x`: float array; `analytic`: claimed gradient, same shape.
- For each entry $i$ compute the central difference $n_i = \frac{f(x+\epsilon e_i) - f(x-\epsilon e_i)}{2\epsilon}$ and the relative error
$$r_i = \frac{|a_i - n_i|}{\max(10^{-8},\ |a_i| + |n_i|)}.$$
- Return $\max_i r_i$ as a float. `x` must hold its original values when you return.

**Example**
```
grad_check(lambda z: np.sum(z**2), np.array([1., -2., 3.]), np.array([2., -4., 6.]))  -> ~1e-11
grad_check(lambda z: np.sum(z**2), np.array([1., -2., 3.]), np.array([2., -4., 7.]))  -> 1/13 ≈ 0.0769
```""",
        "starter": "def grad_check(f, x, analytic, eps=1e-5):\n    import numpy as np\n    pass\n",
        "solution": '''def grad_check(f, x, analytic, eps=1e-5):
    import numpy as np
    worst = 0.0
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + eps
        fp = float(f(x))
        x[i] = old - eps
        fm = float(f(x))
        x[i] = old
        n = (fp - fm) / (2 * eps)
        a = float(analytic[i])
        r = abs(a - n) / max(1e-8, abs(a) + abs(n))
        worst = max(worst, r)
    return worst
''',
        "setup": '''
def _gc_restores():
    x = np.arange(6, dtype=float).reshape(2, 3) - 2.5
    x0 = x.copy()
    grad_check(lambda z: float(np.sum(z ** 3)), x, 3 * x ** 2)
    return bool(np.allclose(x, x0, rtol=0, atol=1e-12))

def _gc_sin():
    x = np.array([0.3, -1.2, 2.0, 0.7])
    f = lambda z: float(np.sum(np.sin(z) * z[::-1]))
    a = np.cos(x) * x[::-1] + np.sin(x[::-1])
    return grad_check(f, x, a)
''',
        "tests": [
            {"call": "grad_check(lambda z: float(np.sum(z ** 2)), np.array([1., -2., 3.]), np.array([2., -4., 6.]))", "check": "out < 1e-8"},
            {"call": "grad_check(lambda z: float(np.sum(z ** 2)), np.array([1., -2., 3.]), np.array([2., -4., 7.]))", "expect": "1 / 13", "tol": 1e-6},
            {"call": "_gc_restores()", "expect": "True", "hidden": True},
            {"call": "grad_check(lambda z: 5.0, np.array([1., 2.]), np.zeros(2))", "expect": "0.0", "hidden": True},
            {"call": "_gc_sin()", "check": "out < 1e-7", "hidden": True},
        ],
        "answer": r"""Perturb one coordinate at a time, restore it immediately, use central differences (truncation error $O(\epsilon^2)$ vs $O(\epsilon)$ for one-sided). The relative error normalizes away gradient scale; the floor in the denominator handles both-zero entries.

Rules of thumb (float64): $<10^{-7}$ is right, $10^{-5}$–$10^{-3}$ is suspicious, $>10^{-2}$ is a bug. Run checks in float64 with $\epsilon\approx10^{-5}$–$10^{-6}$: too small and cancellation error $\sim \varepsilon_{\text{mach}}|f|/\epsilon$ dominates. Watch out for kinks (ReLU, max-pool ties), randomness inside `f` (fix dropout masks), and regularization terms that the analytic gradient includes but `f` does not. Cost: $2P$ function evaluations, so check a random subset of coordinates for big models.""",
    },
    {
        "id": "dl-autograd-engine",
        "type": "code",
        "track": "dl",
        "concept": "Backprop",
        "title": "Scalar reverse-mode autodiff engine (micrograd-style)",
        "difficulty": "medium",
        "priority": 3,
        "source": "https://github.com/karpathy/micrograd",
        "prompt": r"""Build a minimal reverse-mode automatic differentiation engine over Python scalars.

Implement `class Value`:
- `Value(data)` stores `data` as a float and sets `grad = 0.0`.
- Operators that return new `Value` nodes: `a + b`, `a * b`, `-a`, `a - b`, and `a ** k` for a constant Python `int`/`float` exponent `k`. Plain Python numbers must work on **either** side (`2 * a`, `1 + a`, `3 - a`).
- Methods `tanh()`, `relu()` (use $\mathrm{relu}'(0) = 0$) and `exp()`.
- `backward()`: called once on the output node of a freshly built graph. It sets the output's `grad` to 1 and leaves in every node that the output depends on `grad` $= \partial\,\text{out}/\partial\,\text{node}$. A node that is used several times (`x * x`, or an intermediate feeding two later nodes) must receive the **sum** of all its contributions.

**Example**
```
a = Value(2.0); b = Value(-3.0)
c = a * b + a          # c.data == -4.0
c.backward()
(a.grad, b.grad)  ->  (-2.0, 2.0)
```
Graphs in the tests have at most a few hundred nodes.""",
        "starter": '''class Value:
    def __init__(self, data, _children=(), _local_grads=()):
        self.data = float(data)
        self.grad = 0.0

    def __add__(self, other):
        pass

    def __radd__(self, other):
        pass

    def __mul__(self, other):
        pass

    def __rmul__(self, other):
        pass

    def __neg__(self):
        pass

    def __sub__(self, other):
        pass

    def __rsub__(self, other):
        pass

    def __pow__(self, k):
        pass

    def tanh(self):
        pass

    def relu(self):
        pass

    def exp(self):
        pass

    def backward(self):
        pass
''',
        "solution": '''class Value:
    def __init__(self, data, _children=(), _local_grads=()):
        self.data = float(data)
        self.grad = 0.0
        self._children = _children
        self._local = _local_grads

    @staticmethod
    def _wrap(o):
        return o if isinstance(o, Value) else Value(o)

    def __add__(self, other):
        other = Value._wrap(other)
        return Value(self.data + other.data, (self, other), (1.0, 1.0))

    def __radd__(self, other):
        return self + other

    def __mul__(self, other):
        other = Value._wrap(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __rmul__(self, other):
        return self * other

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-Value._wrap(other))

    def __rsub__(self, other):
        return Value._wrap(other) + (-self)

    def __pow__(self, k):
        return Value(self.data ** k, (self,), (k * self.data ** (k - 1),))

    def tanh(self):
        import math
        t = math.tanh(self.data)
        return Value(t, (self,), (1.0 - t * t,))

    def relu(self):
        return Value(max(0.0, self.data), (self,), (1.0 if self.data > 0 else 0.0,))

    def exp(self):
        import math
        e = math.exp(self.data)
        return Value(e, (self,), (e,))

    def backward(self):
        order, seen = [], set()
        stack = [(self, False)]
        while stack:
            node, done = stack.pop()
            if done:
                order.append(node)
                continue
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.append((node, True))
            for c in node._children:
                if id(c) not in seen:
                    stack.append((c, False))
        self.grad = 1.0
        for node in reversed(order):
            for c, lg in zip(node._children, node._local):
                c.grad += lg * node.grad
''',
        "setup": '''
def _ag_basic():
    a = Value(2.0); b = Value(-3.0)
    c = a * b + a
    c.backward()
    return (c.data, a.grad, b.grad)

def _ag_cube():
    x = Value(3.0)
    y = x * x * x
    y.backward()
    return (y.data, x.grad)

def _ag_diamond():
    a = Value(1.5); b = Value(-0.5)
    d = a * b + b
    e = d * d + d.tanh()
    e.backward()
    f = lambda A, B: (A * B + B) ** 2 + math.tanh(A * B + B)
    h = 1e-6
    ga = (f(1.5 + h, -0.5) - f(1.5 - h, -0.5)) / (2 * h)
    gb = (f(1.5, -0.5 + h) - f(1.5, -0.5 - h)) / (2 * h)
    return max(abs(e.data - f(1.5, -0.5)), abs(a.grad - ga), abs(b.grad - gb))

def _ag_scalars():
    x = Value(0.7)
    y = 2 * x + 1 - x ** 2 - (3 - x) * -x
    y.backward()
    return [y.data, x.grad]

def _ag_relu_exp():
    a = Value(-1.0); b = Value(0.0); c = Value(2.0)
    y = a.relu() + b.relu() * 5 + (c * 0.5).exp() * c.relu()
    y.backward()
    return [y.data, a.grad, b.grad, c.grad]

def _ag_neuron():
    xs = [0.5, -1.0, 2.0]
    ws = [Value(0.3), Value(-0.2), Value(0.1)]
    b = Value(0.05)
    s = b
    for w, x in zip(ws, xs):
        s = s + w * x
    y = s.tanh()
    y.backward()
    return [w.grad for w in ws] + [b.grad]

def _ag_reuse():
    x = Value(1.5)
    t = x * x
    s = 0
    for _ in range(40):
        s = s + t
    s.backward()
    return x.grad
''',
        "tests": [
            {"call": "_ag_basic()", "expect": "(-4.0, -2.0, 2.0)"},
            {"call": "_ag_cube()", "expect": "(27.0, 27.0)"},
            {"call": "_ag_diamond()", "check": "out < 1e-6", "hidden": True},
            {"call": "_ag_scalars()", "expect": "[3.52, 2.2]", "tol": 1e-12, "hidden": True},
            {"call": "_ag_relu_exp()", "expect": "[2 * np.e, 0.0, 0.0, 2 * np.e]", "tol": 1e-12, "hidden": True},
            {"call": "_ag_neuron()", "expect": "list((1 - np.tanh(0.6) ** 2) * np.array([0.5, -1.0, 2.0, 1.0]))", "tol": 1e-12, "hidden": True},
            {"call": "_ag_reuse()", "expect": "120.0", "tol": 1e-9, "hidden": True},
        ],
        "answer": r"""Each node stores its value, its parents and the local partial derivative toward each parent (for $c = ab$: $\partial c/\partial a = b$, $\partial c/\partial b = a$; for $t = \tanh u$: $1 - t^2$, computed from the *output*). Python numbers are wrapped into constant nodes; `__radd__`/`__rmul__`/`__rsub__` handle them on the left, and subtraction is addition of a negation.

`backward()`: topologically sort the graph (DFS post-order from the output), set the output grad to 1, then visit nodes in reverse topological order and push `child.grad += local * node.grad`. Reverse topological order guarantees a node's grad is complete (all of its consumers have already contributed) before it is propagated further. This is the multivariate chain rule summed over paths, computed in $O(\text{nodes} + \text{edges})$: one backward pass costs a small constant times the forward pass, independent of how many inputs there are (the reason reverse mode beats forward mode when there is one scalar loss).

Bugs this catches: naive recursion that propagates each time a node is reached (a node used $k$ times re-propagates partial sums and overcounts); `=` instead of `+=` (`x*x` gets $x$ instead of $2x$); a tanh derivative computed from the input. Real frameworks do the same over tensors with vector-Jacobian products, free the graph after `backward()` and *accumulate* into `.grad` across calls, which is why training loops call `zero_grad()`. Recursion depth is a practical limit for deep graphs; an iterative DFS avoids it.""",
        "links": [{"label": "micrograd (GitHub)", "url": "https://github.com/karpathy/micrograd"}],
    },
    # ------------------------------------------------------------------ Convolutions (code)
    {
        "id": "dl-conv2d-forward",
        "type": "code",
        "track": "dl",
        "concept": "Convolutions",
        "title": "conv2d forward (NCHW, stride, padding)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement a 2-D convolution forward pass (cross-correlation, no kernel flip, like PyTorch).

`conv2d(x, w, b, stride=1, pad=0) -> out`

- `x`: `(N, C, H, W)`, `w`: `(F, C, KH, KW)`, `b`: `(F,)`
- zero-pad `pad` pixels on each side of H and W, then slide with step `stride`
- `out`: `(N, F, H_out, W_out)` with $H_{out} = \lfloor (H + 2p - K_H)/s \rfloor + 1$ (same for W)
$$\text{out}[n,f,i,j] = b_f + \sum_{c,u,v} w[f,c,u,v]\;x_{\text{pad}}[n,c,\,is+u,\,js+v]$$

**Example**
```
x = np.arange(16.).reshape(1, 1, 4, 4); w = np.ones((1, 1, 2, 2)); b = [1.]
conv2d(x, w, b, stride=2) -> [[[[11, 19], [43, 51]]]]
```""",
        "starter": "def conv2d(x, w, b, stride=1, pad=0):\n    import numpy as np\n    pass\n",
        "solution": '''def conv2d(x, w, b, stride=1, pad=0):
    import numpy as np
    N, C, H, W = x.shape
    F, _, KH, KW = w.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    Ho = (H + 2 * pad - KH) // stride + 1
    Wo = (W + 2 * pad - KW) // stride + 1
    out = np.empty((N, F, Ho, Wo))
    for i in range(Ho):
        for j in range(Wo):
            patch = xp[:, :, i * stride:i * stride + KH, j * stride:j * stride + KW]
            out[:, :, i, j] = np.tensordot(patch, w, axes=([1, 2, 3], [1, 2, 3]))
    return out + b[None, :, None, None]
''',
        "setup": _NG + _CONV_REF,
        "tests": [
            {"call": "conv2d(np.ones((1, 1, 3, 3)), np.ones((1, 1, 2, 2)), np.zeros(1))", "expect": "np.full((1, 1, 2, 2), 4.)"},
            {"call": "conv2d(np.ones((1, 1, 3, 3)), np.ones((1, 1, 3, 3)), np.zeros(1), 1, 1)", "expect": "np.array([[[[4., 6., 4.], [6., 9., 6.], [4., 6., 4.]]]])"},
            {"call": "conv2d(np.arange(16.).reshape(1, 1, 4, 4), np.ones((1, 1, 2, 2)), np.array([1.]), 2)", "expect": "np.array([[[[11., 19.], [43., 51.]]]])"},
            {"call": "conv2d(_rng(0).standard_normal((2, 3, 7, 6)), _rng(1).standard_normal((4, 3, 3, 3)), _rng(2).standard_normal(4), 2, 1)",
             "expect": "_conv_ref(_rng(0).standard_normal((2, 3, 7, 6)), _rng(1).standard_normal((4, 3, 3, 3)), _rng(2).standard_normal(4), 2, 1)", "hidden": True},
            {"call": "conv2d(_rng(3).standard_normal((1, 2, 5, 8)), _rng(4).standard_normal((3, 2, 2, 3)), np.zeros(3), 1, 0)",
             "expect": "_conv_ref(_rng(3).standard_normal((1, 2, 5, 8)), _rng(4).standard_normal((3, 2, 2, 3)), np.zeros(3), 1, 0)", "hidden": True},
            {"call": "conv2d(_rng(5).standard_normal((2, 4, 3, 3)), _rng(6).standard_normal((5, 4, 1, 1)), np.zeros(5))",
             "expect": "np.einsum('fc,nchw->nfhw', _rng(6).standard_normal((5, 4, 1, 1))[:, :, 0, 0], _rng(5).standard_normal((2, 4, 3, 3)))", "hidden": True},
        ],
        "answer": r"""Pad once, then loop over output positions (only $H_{out}W_{out}$ Python iterations) and contract each `(N, C, KH, KW)` patch against all filters with `tensordot`; or build windows with `sliding_window_view` and one `einsum`; or im2col + GEMM.

Cost: $N F H_{out} W_{out} C K_H K_W$ MACs; params $F C K_H K_W + F$. Pitfalls: flipping the kernel (that's true convolution; DL frameworks compute cross-correlation), wrong output size with stride (floor), padding the batch/channel axes, and forgetting that a 1×1 conv is just a per-pixel matmul over channels. Rectangular kernels need separate $K_H$, $K_W$ in the size formula.""",
    },
    {
        "id": "dl-maxpool-fwd-bwd",
        "type": "code",
        "track": "dl",
        "concept": "Convolutions",
        "title": "Max-pool forward + backward",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement 2-D max pooling (no padding) and its backward pass.

`maxpool2d(x, k, stride, dout) -> (out, dx)`

- `x`: `(N, C, H, W)`; square window `k`; `H_out = (H - k)//stride + 1` (same for W)
- `out[n, c, i, j]` = max of the window starting at `(i*stride, j*stride)`
- `dout`: `(N, C, H_out, W_out)`; `dx` has the shape of `x`: each `dout` entry is routed to the position of its window's max. If several entries tie, use the **first** one in row-major order inside the window. Overlapping windows (`stride < k`) **accumulate**.

**Example**
```
x = np.arange(16.).reshape(1, 1, 4, 4); k = 2; stride = 2; dout = ones
out = [[[[5, 7], [13, 15]]]]
dx  = 1 at flat positions 5, 7, 13, 15; 0 elsewhere
```""",
        "starter": "def maxpool2d(x, k, stride, dout):\n    import numpy as np\n    pass\n",
        "solution": '''def maxpool2d(x, k, stride, dout):
    import numpy as np
    N, C, H, W = x.shape
    Ho = (H - k) // stride + 1
    Wo = (W - k) // stride + 1
    out = np.empty((N, C, Ho, Wo))
    dx = np.zeros_like(x, dtype=float)
    for i in range(Ho):
        for j in range(Wo):
            hs, ws = i * stride, j * stride
            win = x[:, :, hs:hs + k, ws:ws + k].reshape(N, C, k * k)
            idx = win.argmax(axis=2)
            out[:, :, i, j] = np.take_along_axis(win, idx[..., None], axis=2)[..., 0]
            u, v = np.divmod(idx, k)
            nn, cc = np.meshgrid(np.arange(N), np.arange(C), indexing="ij")
            np.add.at(dx, (nn, cc, hs + u, ws + v), dout[:, :, i, j])
    return out, dx
''',
        "setup": _NG + '''
def _fd_pool(seed, k, s):
    r = _rng(seed)
    x = r.standard_normal((2, 2, 5, 5)); _, _, H, W = x.shape
    Ho = (H - k) // s + 1
    dout = r.standard_normal((2, 2, Ho, Ho))
    _, dx = maxpool2d(x, k, s, dout)
    f = lambda t: float(np.sum(maxpool2d(t, k, s, dout)[0] * dout))
    return float(np.abs(dx - _ng(f, x)).max())
''',
        "tests": [
            {"call": "maxpool2d(np.arange(16.).reshape(1, 1, 4, 4), 2, 2, np.ones((1, 1, 2, 2)))",
             "expect": "(np.array([[[[5., 7.], [13., 15.]]]]), np.array([0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1.]).reshape(1, 1, 4, 4))"},
            {"call": "maxpool2d(np.zeros((2, 3, 5, 5)), 2, 2, np.zeros((2, 3, 2, 2)))[0].shape", "expect": "(2, 3, 2, 2)"},
            {"call": "_fd_pool(0, 3, 1)", "check": "out < 1e-6", "hidden": True},
            {"call": "_fd_pool(1, 2, 2)", "check": "out < 1e-6", "hidden": True},
            {"call": "maxpool2d(np.zeros((1, 1, 2, 2)), 2, 2, np.array([[[[3.]]]]))[1]", "expect": "np.array([[[[3., 0.], [0., 0.]]]])", "hidden": True},
            {"call": "maxpool2d(np.array([[[[1., 5., 2.], [0., 0., 0.], [0., 0., 0.]]]]), 2, 1, np.ones((1, 1, 2, 2)))[1]", "expect": "np.array([[[[0., 2., 0.], [1., 1., 0.], [0., 0., 0.]]]])", "hidden": True},
        ],
        "answer": r"""Forward: per window take the max and remember its argmax. Backward: max is piecewise linear, so its gradient is 1 at the argmax and 0 elsewhere; scatter each `dout` value to that location with `np.add.at` (or `+=` on a loop), accumulating when windows overlap.

Notes: frameworks store the argmax indices from the forward pass instead of recomputing them; ties are a subgradient choice (PyTorch picks one index, so gradient checks must avoid ties); with `stride == k` windows don't overlap and plain assignment works, with `stride < k` a single input can receive several gradients. Max-pool has no parameters, and its receptive-field and invariance effects are what made it standard before strided convs and global average pooling largely replaced it.""",
    },
    {
        "id": "dl-im2col",
        "type": "code",
        "track": "dl",
        "concept": "Convolutions",
        "title": "im2col (convolution as one GEMM)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `im2col(x, kh, kw, stride=1, pad=0) -> cols` so that a convolution becomes one matrix multiply.

- `x`: `(N, C, H, W)`; zero-pad `pad` on each side of H and W.
- `cols`: `(N * H_out * W_out, C * kh * kw)`
- **row** index $= n\cdot(H_{out}W_{out}) + i\cdot W_{out} + j$ (output position)
- **column** index $= c\cdot(k_h k_w) + u\cdot k_w + v$ (same order as `w.reshape(F, -1)` for a PyTorch weight `(F, C, kh, kw)`)

So `conv = (cols @ w.reshape(F, -1).T + b).reshape(N, H_out, W_out, F).transpose(0, 3, 1, 2)`.

**Example**
```
im2col(np.arange(9.).reshape(1, 1, 3, 3), 2, 2)
-> [[0, 1, 3, 4], [1, 2, 4, 5], [3, 4, 6, 7], [4, 5, 7, 8]]
```""",
        "starter": "def im2col(x, kh, kw, stride=1, pad=0):\n    import numpy as np\n    pass\n",
        "solution": '''def im2col(x, kh, kw, stride=1, pad=0):
    import numpy as np
    N, C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    Ho = (H + 2 * pad - kh) // stride + 1
    Wo = (W + 2 * pad - kw) // stride + 1
    cols = np.empty((N, Ho, Wo, C, kh, kw))
    for u in range(kh):
        for v in range(kw):
            cols[:, :, :, :, u, v] = xp[:, :, u:u + stride * Ho:stride, v:v + stride * Wo:stride].transpose(0, 2, 3, 1)
    return cols.reshape(N * Ho * Wo, C * kh * kw)
''',
        "setup": _NG + _CONV_REF + '''
def _conv_via_cols(seed, s, p):
    r = _rng(seed)
    x = r.standard_normal((2, 3, 6, 5)); w = r.standard_normal((4, 3, 3, 2)); b = r.standard_normal(4)
    Ho = (6 + 2 * p - 3) // s + 1; Wo = (5 + 2 * p - 2) // s + 1
    y = (im2col(x, 3, 2, s, p) @ w.reshape(4, -1).T + b).reshape(2, Ho, Wo, 4).transpose(0, 3, 1, 2)
    return float(np.abs(y - _conv_ref(x, w, b, s, p)).max())
''',
        "tests": [
            {"call": "im2col(np.arange(9.).reshape(1, 1, 3, 3), 2, 2)", "expect": "np.array([[0., 1., 3., 4.], [1., 2., 4., 5.], [3., 4., 6., 7.], [4., 5., 7., 8.]])"},
            {"call": "im2col(np.zeros((2, 2, 5, 5)), 3, 3, 2, 1).shape", "expect": "(18, 18)"},
            {"call": "im2col(np.arange(1., 9.).reshape(1, 2, 2, 2), 2, 2)", "expect": "np.array([[1., 2., 3., 4., 5., 6., 7., 8.]])", "hidden": True},
            {"call": "im2col(np.ones((1, 1, 1, 1)), 3, 3, 1, 1)", "expect": "np.array([[0., 0., 0., 0., 1., 0., 0., 0., 0.]])", "hidden": True},
            {"call": "_conv_via_cols(0, 1, 1)", "check": "out < 1e-9", "hidden": True},
            {"call": "_conv_via_cols(1, 2, 0)", "check": "out < 1e-9", "hidden": True},
        ],
        "answer": r"""Loop over the $k_h k_w$ kernel offsets (not over output pixels): for offset $(u,v)$ the strided slice `xp[:, :, u::s, v::s]` (cropped to $H_{out}\times W_{out}$) gives that kernel tap for every output position at once. Write it into a `(N, H_out, W_out, C, kh, kw)` buffer and reshape.

Why it matters: convolution becomes one GEMM of shape $(NH_{out}W_{out}) \times (Ck_hk_w) \times F$, which hits peak BLAS/tensor-core throughput. Cost: memory blow-up by $\approx k_hk_w/s^2$ since each input pixel is copied into many rows; implicit-GEMM kernels (cuDNN) form these tiles on the fly instead. Backward of conv uses col2im (scatter-add of `dcols` back to the image). Pitfall: column order must match `w.reshape(F, -1)`, i.e. channel-major then kernel row then kernel column.""",
    },
    {
        "id": "dl-conv2d-backward",
        "type": "code",
        "track": "dl",
        "concept": "Convolutions",
        "title": "conv2d backward: dx, dw, db (stride, padding)",
        "difficulty": "hard",
        "priority": 2,
        "source": "https://cs231n.github.io/assignments2025/assignment2/",
        "prompt": r"""Implement the backward pass of the 2-D convolution from `dl-conv2d-forward` (cross-correlation, PyTorch layout):
$$\text{out}[n,f,i,j] = b_f + \sum_{c,u,v} w[f,c,u,v]\;x_{\text{pad}}[n,c,\,is+u,\,js+v]$$

`conv2d_backward(x, w, b, dout, stride=1, pad=0) -> (dx, dw, db)`

- `x`: `(N, C, H, W)`, `w`: `(F, C, KH, KW)`, `b`: `(F,)`, `dout`: `(N, F, H_out, W_out)` with $H_{out} = \lfloor (H + 2p - K_H)/s\rfloor + 1$ (same for W).
- Return gradients with exactly the shapes of `x`, `w`, `b`. Input pixels that no window covers get gradient 0.

**Example** (1×1 kernel)
```
x = [[[[1, 2], [3, 4]]]], w = [[[[2]]]], b = [0], dout = ones((1, 1, 2, 2))
dx = 2 * ones((1, 1, 2, 2)),  dw = [[[[10]]]],  db = [4]
```""",
        "starter": "def conv2d_backward(x, w, b, dout, stride=1, pad=0):\n    import numpy as np\n    pass\n",
        "solution": '''def conv2d_backward(x, w, b, dout, stride=1, pad=0):
    import numpy as np
    N, C, H, W = x.shape
    F, _, KH, KW = w.shape
    Ho, Wo = dout.shape[2], dout.shape[3]
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    dxp = np.zeros(xp.shape)
    dw = np.zeros(w.shape)
    for i in range(Ho):
        for j in range(Wo):
            hs, ws = i * stride, j * stride
            patch = xp[:, :, hs:hs + KH, ws:ws + KW]
            g = dout[:, :, i, j]
            dw += np.tensordot(g, patch, axes=([0], [0]))
            dxp[:, :, hs:hs + KH, ws:ws + KW] += np.tensordot(g, w, axes=([1], [0]))
    db = dout.sum(axis=(0, 2, 3))
    dx = dxp[:, :, pad:pad + H, pad:pad + W]
    return dx, dw, db
''',
        "setup": _NG + _CONV_REF + '''
def _fd_convb(seed, sx, sw, s, p):
    r = _rng(seed)
    x = r.standard_normal(sx); w = r.standard_normal(sw); b = r.standard_normal(sw[0])
    dout = r.standard_normal(_conv_ref(x, w, b, s, p).shape)
    dx, dw, db = conv2d_backward(x, w, b, dout, s, p)
    e1 = np.abs(dx - _ng(lambda t: float(np.sum(_conv_ref(t, w, b, s, p) * dout)), x)).max()
    e2 = np.abs(dw - _ng(lambda t: float(np.sum(_conv_ref(x, t, b, s, p) * dout)), w)).max()
    e3 = np.abs(db - _ng(lambda t: float(np.sum(_conv_ref(x, w, t, s, p) * dout)), b)).max()
    return float(max(e1, e2, e3))

def _convb_uncovered():
    r = _rng(7)
    x = r.standard_normal((1, 2, 6, 6)); w = r.standard_normal((3, 2, 3, 3))
    dout = r.standard_normal((1, 3, 2, 2))
    dx = conv2d_backward(x, w, np.zeros(3), dout, 2, 0)[0]
    return float(np.abs(dx[:, :, 5, :]).max() + np.abs(dx[:, :, :, 5]).max()), _fd_convb(8, (1, 2, 6, 6), (3, 2, 3, 3), 2, 0)

def _convb_full(seed):
    r = _rng(seed)
    x = r.standard_normal((2, 3, 5, 6)); w = r.standard_normal((4, 3, 3, 3))
    dout = r.standard_normal((2, 4, 3, 4))
    dx = conv2d_backward(x, w, np.zeros(4), dout, 1, 0)[0]
    ref = _conv_ref(dout, w[:, :, ::-1, ::-1].transpose(1, 0, 2, 3), np.zeros(3), 1, 2)
    return float(np.abs(dx - ref).max())
''',
        "tests": [
            {"call": "conv2d_backward(np.array([[[[1., 2.], [3., 4.]]]]), np.array([[[[2.]]]]), np.zeros(1), np.ones((1, 1, 2, 2)))",
             "expect": "(2 * np.ones((1, 1, 2, 2)), np.array([[[[10.]]]]), np.array([4.]))"},
            {"call": "conv2d_backward(np.ones((1, 1, 3, 3)), np.ones((1, 1, 2, 2)), np.zeros(1), np.ones((1, 1, 2, 2)))",
             "expect": "(np.array([[[[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]]]), np.full((1, 1, 2, 2), 4.), np.array([4.]))"},
            {"call": "_fd_convb(0, (2, 3, 5, 5), (4, 3, 3, 3), 2, 1)", "check": "out < 1e-6", "hidden": True},
            {"call": "_fd_convb(1, (1, 2, 4, 7), (3, 2, 2, 3), 1, 2)", "check": "out < 1e-6", "hidden": True},
            {"call": "_convb_uncovered()", "check": "out[0] == 0.0 and out[1] < 1e-6", "hidden": True},
            {"call": "_convb_full(3)", "check": "out < 1e-9", "hidden": True},
        ],
        "answer": r"""Each output position used one input patch and the whole filter bank, so the backward visits the same windows and scatters:
- $dw\mathrel{+}= \sum_n \text{dout}[n,:,i,j]\otimes \text{patch}_n$ (correlate the input with `dout`),
- $dx_{\text{pad}}[\text{window}] \mathrel{+}= \sum_f \text{dout}[n,f,i,j]\,w[f]$ (accumulate: windows overlap when $s < K$),
- $db_f = \sum_{n,i,j}\text{dout}[n,f,i,j]$,
then crop the padding off $dx_{\text{pad}}$.

Structure worth stating in an interview: for stride 1, $dx$ is a **full** correlation of `dout` (zero-padded by $K-1$) with the kernel flipped spatially and with the in/out channel axes swapped, i.e. a transposed convolution; that is literally how "deconvolution" layers are implemented. With stride $s$, the transposed conv first dilates `dout` by inserting $s-1$ zeros between entries. $dw$ is a correlation of the input with `dout`, so weight-gradient cost equals forward cost; the full backward is about 2× the forward FLOPs. Pitfalls: forgetting to accumulate, forgetting to crop the padding, summing `db` over the wrong axes, and rows the windows never reach (here $H=6$, $K=3$, $s=2$ leaves the last row with zero gradient). Fast versions reuse im2col: $dW = \text{dout}_{\text{mat}}^\top\,\text{cols}$ and $dx = \mathrm{col2im}(\text{dout}_{\text{mat}}\,W_{\text{mat}})$.""",
        "links": [{"label": "CS231n assignment 2", "url": "https://cs231n.github.io/assignments2025/assignment2/"}],
    },
    # ------------------------------------------------------------------ Normalization (code)
    {
        "id": "dl-batchnorm-forward",
        "type": "code",
        "track": "dl",
        "concept": "Normalization",
        "title": "BatchNorm forward: train vs eval, running stats",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement BatchNorm1d forward for `x` of shape `(N, D)` (normalize each feature over the batch).

`batchnorm_forward(x, gamma, beta, running_mean, running_var, train, momentum=0.1, eps=1e-5) -> (y, new_running_mean, new_running_var)`

- **train**: $\mu = \text{mean}_n x$, $\sigma^2 = \frac1N\sum_n (x-\mu)^2$ (biased) used for normalizing: $y = \gamma\,\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}} + \beta$.
  Update running stats as PyTorch does: `new_mean = (1 - momentum) * running_mean + momentum * mu`, `new_var = (1 - momentum) * running_var + momentum * var_unbiased` where `var_unbiased` divides by $N-1$.
- **eval**: normalize with `running_mean` / `running_var`; return them unchanged.
- Do not modify the input arrays in place.

**Example** (train): `x = [[1, 2], [3, 6]]`, `gamma = 1`, `beta = 0`, `running_mean = 0`, `running_var = 1`
→ `y ≈ [[-1, -1], [1, 1]]`, `new_mean = [0.2, 0.4]`, `new_var = [1.1, 1.7]`.""",
        "starter": "def batchnorm_forward(x, gamma, beta, running_mean, running_var, train, momentum=0.1, eps=1e-5):\n    import numpy as np\n    pass\n",
        "solution": '''def batchnorm_forward(x, gamma, beta, running_mean, running_var, train, momentum=0.1, eps=1e-5):
    import numpy as np
    if train:
        N = x.shape[0]
        mu = x.mean(axis=0)
        var = x.var(axis=0)
        y = gamma * (x - mu) / np.sqrt(var + eps) + beta
        var_unb = var * N / (N - 1)
        new_mean = (1 - momentum) * running_mean + momentum * mu
        new_var = (1 - momentum) * running_var + momentum * var_unb
        return y, new_mean, new_var
    y = gamma * (x - running_mean) / np.sqrt(running_var + eps) + beta
    return y, running_mean.copy(), running_var.copy()
''',
        "tests": [
            {"call": "batchnorm_forward(np.array([[1., 2.], [3., 6.]]), np.ones(2), np.zeros(2), np.zeros(2), np.ones(2), True)",
             "expect": "(np.array([[-1 / np.sqrt(1 + 1e-5), -2 / np.sqrt(4 + 1e-5)], [1 / np.sqrt(1 + 1e-5), 2 / np.sqrt(4 + 1e-5)]]), np.array([0.2, 0.4]), np.array([1.1, 1.7]))"},
            {"call": "batchnorm_forward(np.array([[1., 2.], [3., 6.]]), np.array([2., 1.]), np.array([0., 1.]), np.array([1., 2.]), np.array([4., 1.]), False)",
             "expect": "(np.array([[0., 1.], [4 / np.sqrt(4 + 1e-5), 4 / np.sqrt(1 + 1e-5) + 1]]), np.array([1., 2.]), np.array([4., 1.]))"},
            {"call": "batchnorm_forward(np.random.default_rng(0).standard_normal((64, 3)) * 5 + 2, np.array([1., 2., 3.]), np.array([0., 1., -1.]), np.zeros(3), np.ones(3), True)[0]",
             "check": "np.allclose(out.mean(0), [0., 1., -1.]) and np.allclose(out.std(0), [1., 2., 3.], atol=1e-4)", "hidden": True},
            {"call": "batchnorm_forward(np.array([[1., 0.], [2., 4.], [6., 2.]]), np.ones(2), np.zeros(2), np.full(2, 9.), np.full(2, 9.), True, 1.0)[1:]",
             "expect": "(np.array([3., 2.]), np.array([7., 4.]))", "hidden": True},
            {"call": "batchnorm_forward(np.array([[5., 5.]]), np.ones(2), np.zeros(2), np.array([5., 3.]), np.array([1., 4.]), False)[0]",
             "expect": "np.array([[0., 2 / np.sqrt(4 + 1e-5)]])", "hidden": True},
        ],
        "answer": r"""Train mode normalizes with the current batch's biased statistics, so every output depends on every example in the batch (it is a batch-level op, and gradients flow through $\mu,\sigma$). The running averages are an EMA of batch statistics used only at eval; PyTorch stores the unbiased variance $\frac{N}{N-1}\sigma^2$ there.

Eval mode is an affine map per feature, so it can be folded into the previous linear/conv layer for inference. Failure modes worth naming: small or non-i.i.d. batches give noisy statistics; the train/eval gap (batch vs running stats) shows up with tiny batches or distribution shift; forgetting `model.eval()` changes outputs and corrupts running stats. For conv inputs `(N, C, H, W)` the statistics are over $(N, H, W)$ per channel.""",
    },
    {
        "id": "dl-batchnorm-backward",
        "type": "code",
        "track": "dl",
        "concept": "Normalization",
        "title": "BatchNorm backward (train mode)",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Implement the backward pass of train-mode BatchNorm for `x` of shape `(N, D)` with batch statistics ($\sigma^2$ biased):
$$\hat x = \frac{x-\mu}{\sqrt{\sigma^2+\epsilon}},\qquad y = \gamma\hat x + \beta$$

`batchnorm_backward(dy, x, gamma, eps=1e-5) -> (dx, dgamma, dbeta)`

- `dy`, `x`: `(N, D)`; `gamma`: `(D,)`. Return `dx` `(N, D)`, `dgamma` and `dbeta` `(D,)`.
- Remember that $\mu$ and $\sigma^2$ depend on every row of `x`.

**Example** (`eps = 0`, one feature)
```
dy = [[1], [0], [0]], x = [[0], [1], [2]], gamma = [1]
sigma = sqrt(2/3), xhat = [-1.2247, 0, 1.2247]
dbeta  = [1]
dgamma = [-1.2247]
dx     = [[0.5], [-1], [0.5]] / (3 * sigma) ≈ [[0.2041], [-0.4082], [0.2041]]
```""",
        "starter": "def batchnorm_backward(dy, x, gamma, eps=1e-5):\n    import numpy as np\n    pass\n",
        "solution": '''def batchnorm_backward(dy, x, gamma, eps=1e-5):
    import numpy as np
    N = x.shape[0]
    mu = x.mean(axis=0)
    var = x.var(axis=0)
    inv = 1.0 / np.sqrt(var + eps)
    xhat = (x - mu) * inv
    dbeta = dy.sum(axis=0)
    dgamma = (dy * xhat).sum(axis=0)
    dx = (gamma * inv / N) * (N * dy - dbeta - xhat * dgamma)
    return dx, dgamma, dbeta
''',
        "setup": _NG + '''
def _bn_fwd(x, gamma, beta, eps=1e-5):
    mu = x.mean(0); var = x.var(0)
    return gamma * (x - mu) / np.sqrt(var + eps) + beta

def _fd_bn(seed, which):
    r = _rng(seed)
    x = 2 * r.standard_normal((5, 3)) + 1; g = r.standard_normal(3); b = r.standard_normal(3); dy = r.standard_normal((5, 3))
    dx, dg, db = batchnorm_backward(dy, x, g)
    if which == "x":
        return float(np.abs(dx - _ng(lambda t: float(np.sum(_bn_fwd(t, g, b) * dy)), x)).max())
    if which == "gamma":
        return float(np.abs(dg - _ng(lambda t: float(np.sum(_bn_fwd(x, t, b) * dy)), g)).max())
    return float(np.abs(db - _ng(lambda t: float(np.sum(_bn_fwd(x, g, t) * dy)), b)).max())
''',
        "tests": [
            {"call": "batchnorm_backward(np.array([[1.], [0.], [0.]]), np.array([[0.], [1.], [2.]]), np.ones(1), 0.0)",
             "expect": "(np.array([[0.5], [-1.], [0.5]]) / (3 * np.sqrt(2 / 3)), np.array([-1 / np.sqrt(2 / 3)]), np.array([1.]))"},
            {"call": "_fd_bn(0, 'x')", "check": "out < 1e-6"},
            {"call": "_fd_bn(1, 'x')", "check": "out < 1e-6", "hidden": True},
            {"call": "max(_fd_bn(2, 'gamma'), _fd_bn(2, 'beta'))", "check": "out < 1e-6", "hidden": True},
            {"call": "batchnorm_backward(_rng(3).standard_normal((8, 4)), _rng(4).standard_normal((8, 4)), np.ones(4))[0]", "check": "np.allclose(out.sum(axis=0), 0, atol=1e-10)", "hidden": True},
            {"call": "batchnorm_backward(np.array([[2., -1.]]), np.array([[3., 4.]]), np.ones(2))[0]", "expect": "np.zeros((1, 2))", "hidden": True},
            {"call": "batchnorm_backward(np.array([[1., 0.], [0., 1.]]), np.array([[1., 2.], [3., 6.]]), np.ones(2), 0.0)[0]", "expect": "np.zeros((2, 2))", "hidden": True},
        ],
        "answer": r"""With $g = \gamma\odot dy$ (per feature, sums over the batch):
$$d\beta = \sum_n dy_n,\quad d\gamma = \sum_n dy_n\odot\hat x_n,\quad dx = \frac{\gamma}{N\sqrt{\sigma^2+\epsilon}}\Big(N\,dy - \sum_n dy_n - \hat x\odot\sum_n dy_n\hat x_n\Big).$$
Derivation: $\hat x$ is $x$ projected off the all-ones direction and rescaled to unit variance, so the Jacobian is $\frac1\sigma(I - \frac1N\mathbf 1\mathbf 1^\top - \frac1N\hat x\hat x^\top)$ per feature. Consequences: $\sum_n dx_n = 0$ and $\sum_n dx_n\hat x_n = 0$; the gradient has no component along shifts or rescalings of the batch (the layer is invariant to them). With $N=1$, $\hat x = 0$ and $dx = 0$; with $N=2$ (and $\epsilon=0$) the normalized outputs are always $\pm1$ whatever $x$ is, so $dx = 0$ too: tiny batches give BN almost nothing to learn from. Reusing $d\beta$ and $d\gamma$ in $dx$ makes it a single extra pass; caching `inv` and `xhat` from the forward avoids recomputation.""",
    },
    {
        "id": "dl-layernorm-fwd-bwd",
        "type": "code",
        "track": "dl",
        "concept": "Normalization",
        "title": "LayerNorm forward + backward",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Implement LayerNorm over the last axis, forward and backward.

`layernorm_fwd_bwd(x, gamma, beta, dy, eps=1e-5) -> (y, dx, dgamma, dbeta)`

- `x`, `dy`: shape `(..., D)` (any number of leading axes); `gamma`, `beta`: `(D,)`
- per row: $\mu = \frac1D\sum_d x_d$, $\sigma^2 = \frac1D\sum_d (x_d-\mu)^2$, $\hat x = (x-\mu)/\sqrt{\sigma^2+\epsilon}$, $y = \gamma\hat x + \beta$
- `dgamma`, `dbeta` sum over **all** leading axes.

**Example**
```
x = [[1, 2, 3]], gamma = [1, 1, 1], beta = [0, 0, 0]
y ≈ [[-1.2247, 0, 1.2247]]
```""",
        "starter": "def layernorm_fwd_bwd(x, gamma, beta, dy, eps=1e-5):\n    import numpy as np\n    pass\n",
        "solution": '''def layernorm_fwd_bwd(x, gamma, beta, dy, eps=1e-5):
    import numpy as np
    D = x.shape[-1]
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xhat = (x - mu) * inv
    y = gamma * xhat + beta
    lead = tuple(range(x.ndim - 1))
    dgamma = (dy * xhat).sum(axis=lead)
    dbeta = dy.sum(axis=lead)
    g = dy * gamma
    dx = (inv / D) * (D * g - g.sum(axis=-1, keepdims=True) - xhat * (g * xhat).sum(axis=-1, keepdims=True))
    return y, dx, dgamma, dbeta
''',
        "setup": _NG + '''
def _ln_fwd(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True); var = x.var(-1, keepdims=True)
    return g * (x - mu) / np.sqrt(var + eps) + b

def _fd_ln(seed, which, shape=(3, 5)):
    r = _rng(seed)
    x = r.standard_normal(shape); g = r.standard_normal(shape[-1]); b = r.standard_normal(shape[-1]); dy = r.standard_normal(shape)
    _, dx, dg, db = layernorm_fwd_bwd(x, g, b, dy)
    if which == "x":
        return float(np.abs(dx - _ng(lambda t: float(np.sum(_ln_fwd(t, g, b) * dy)), x)).max())
    if which == "gamma":
        return float(np.abs(dg - _ng(lambda t: float(np.sum(_ln_fwd(x, t, b) * dy)), g)).max())
    return float(np.abs(db - _ng(lambda t: float(np.sum(_ln_fwd(x, g, t) * dy)), b)).max())
''',
        "tests": [
            {"call": "layernorm_fwd_bwd(np.array([[1., 2., 3.]]), np.ones(3), np.zeros(3), np.zeros((1, 3)))[0]",
             "expect": "np.array([[-1., 0., 1.]]) / np.sqrt(2 / 3 + 1e-5)"},
            {"call": "_fd_ln(0, 'x')", "check": "out < 1e-6"},
            {"call": "_fd_ln(1, 'x', (2, 3, 4))", "check": "out < 1e-6", "hidden": True},
            {"call": "max(_fd_ln(2, 'gamma', (2, 3, 4)), _fd_ln(2, 'beta', (2, 3, 4)))", "check": "out < 1e-6", "hidden": True},
            {"call": "layernorm_fwd_bwd(np.full((2, 4), 7.), np.ones(4), np.arange(4.), np.ones((2, 4)))", "check": "np.allclose(out[0], np.arange(4.)) and np.all(np.isfinite(out[1]))", "hidden": True},
            {"call": "[a.shape for a in layernorm_fwd_bwd(np.ones((2, 3, 4)), np.ones(4), np.zeros(4), np.ones((2, 3, 4)))]", "expect": "[(2, 3, 4), (2, 3, 4), (4,), (4,)]", "hidden": True},
        ],
        "answer": r"""Same algebra as BatchNorm with the roles of axes swapped: statistics per row over the feature axis. With $g = \gamma\odot dy$:
$$dx = \frac{1}{D\sqrt{\sigma^2+\epsilon}}\Big(D g - \textstyle\sum_d g_d - \hat x \sum_d g_d\hat x_d\Big),\quad d\gamma = \sum_{\text{rows}} dy\odot\hat x,\quad d\beta = \sum_{\text{rows}} dy.$$
Each row's $dx$ is orthogonal to $\mathbf 1$ and to $\hat x$ (invariance to shifting and scaling the row). Note $\gamma$ enters *inside* the row reduction here (it multiplies before the sums over $d$), unlike BN where it factors out. Rows are independent, so there is no batch coupling and train = inference. Fused kernels compute $\mu$ and $\sigma^2$ in one pass (Welford) in fp32 even for bf16 inputs. Constant rows give $\hat x = 0$, $y=\beta$; $\epsilon$ keeps it finite.""",
    },
    {
        "id": "dl-rmsnorm-fwd-bwd",
        "type": "code",
        "track": "dl",
        "concept": "Normalization",
        "title": "RMSNorm forward + backward",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement RMSNorm over the last axis (no mean subtraction, no bias), forward and backward.

$$r = \sqrt{\tfrac1D\textstyle\sum_d x_d^2 + \epsilon},\qquad y = g\odot \frac{x}{r}$$

`rmsnorm_fwd_bwd(x, g, dy, eps=1e-6) -> (y, dx, dg)`

- `x`, `dy`: `(..., D)`; gain `g`: `(D,)`; `dg` sums over all leading axes.

**Example**
```
x = [[3, 4]], g = [1, 1]: r = sqrt(12.5 + 1e-6) ≈ 3.5355
y ≈ [[0.8485, 1.1314]]
```""",
        "starter": "def rmsnorm_fwd_bwd(x, g, dy, eps=1e-6):\n    import numpy as np\n    pass\n",
        "solution": '''def rmsnorm_fwd_bwd(x, g, dy, eps=1e-6):
    import numpy as np
    D = x.shape[-1]
    r = np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)
    xn = x / r
    y = g * xn
    lead = tuple(range(x.ndim - 1))
    dg = (dy * xn).sum(axis=lead)
    gd = dy * g
    dx = gd / r - x * (gd * x).sum(axis=-1, keepdims=True) / (D * r ** 3)
    return y, dx, dg
''',
        "setup": _NG + '''
def _rms_fwd(x, g, eps=1e-6):
    return g * x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)

def _fd_rms(seed, which, shape=(3, 5)):
    r = _rng(seed)
    x = r.standard_normal(shape); g = r.standard_normal(shape[-1]); dy = r.standard_normal(shape)
    _, dx, dg = rmsnorm_fwd_bwd(x, g, dy)
    if which == "x":
        return float(np.abs(dx - _ng(lambda t: float(np.sum(_rms_fwd(t, g) * dy)), x)).max())
    return float(np.abs(dg - _ng(lambda t: float(np.sum(_rms_fwd(x, t) * dy)), g)).max())
''',
        "tests": [
            {"call": "rmsnorm_fwd_bwd(np.array([[3., 4.]]), np.ones(2), np.zeros((1, 2)))[0]", "expect": "np.array([[3., 4.]]) / np.sqrt(12.5 + 1e-6)"},
            {"call": "_fd_rms(0, 'x')", "check": "out < 1e-6"},
            {"call": "_fd_rms(1, 'x', (2, 2, 6))", "check": "out < 1e-6", "hidden": True},
            {"call": "_fd_rms(2, 'g', (2, 2, 6))", "check": "out < 1e-6", "hidden": True},
            {"call": "rmsnorm_fwd_bwd(_rng(3).standard_normal((4, 8)), np.ones(8), _rng(4).standard_normal((4, 8)), 0.0)", "check": "np.allclose((out[1] * _rng(3).standard_normal((4, 8))).sum(-1), 0, atol=1e-9)", "hidden": True},
        ],
        "answer": r"""Forward: one reduction ($\overline{x^2}$), no mean. Backward with $u = g\odot dy$:
$$dx = \frac{u}{r} - \frac{x\,(u\cdot x)}{D\,r^3},\qquad dg = \sum_{\text{rows}} dy\odot\frac{x}{r}.$$
The second term comes from $\partial r/\partial x = x/(Dr)$. With $\epsilon=0$ the gradient is orthogonal to $x$ (the output is invariant to rescaling $x$), which is the only invariance RMSNorm keeps: it drops LayerNorm's re-centering. That saves one reduction and the bias, the "re-scaling invariance is what matters" observation of Zhang & Sennrich (2019); it is the norm in LLaMA-family models. Compute $r$ in fp32 for bf16 activations.""",
        "links": [{"label": "RMSNorm (arXiv 1910.07467)", "url": "https://arxiv.org/abs/1910.07467"}],
    },
    {
        "id": "dl-groupnorm",
        "type": "code",
        "track": "dl",
        "concept": "Normalization",
        "title": "GroupNorm forward (LayerNorm and InstanceNorm as special cases)",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://d2l.ai/chapter_convolutional-modern/batch-norm.html",
        "prompt": r"""Implement Group Normalization for image tensors.

`group_norm(x, G, gamma, beta, eps=1e-5) -> y`

- `x`: `(N, C, H, W)`; `C` is divisible by `G`. Channels are split into `G` **contiguous** groups: channels `0 .. C/G - 1` form group 0, and so on.
- For every sample $n$ and group $g$, compute the mean $\mu_{n,g}$ and the **biased** variance $\sigma^2_{n,g}$ over that group's channels and all spatial positions, and normalize: $\hat x = (x - \mu_{n,g})/\sqrt{\sigma^2_{n,g} + \epsilon}$.
- Then apply a **per-channel** affine map: $y = \gamma_c\,\hat x + \beta_c$ with `gamma`, `beta` of shape `(C,)`.

`G = 1` gives LayerNorm over `(C, H, W)`; `G = C` gives InstanceNorm.

**Example**
```
x = np.array([1., 2., 3., 4.]).reshape(1, 4, 1, 1), G = 2, gamma = ones(4), beta = zeros(4)
-> [-1, 1, -1, 1] * 0.5 / sqrt(0.25 + 1e-5), shape (1, 4, 1, 1)
```""",
        "starter": "def group_norm(x, G, gamma, beta, eps=1e-5):\n    import numpy as np\n    pass\n",
        "solution": '''def group_norm(x, G, gamma, beta, eps=1e-5):
    import numpy as np
    N, C, H, W = x.shape
    xg = x.reshape(N, G, C // G, H, W)
    mu = xg.mean(axis=(2, 3, 4), keepdims=True)
    var = xg.var(axis=(2, 3, 4), keepdims=True)
    xh = ((xg - mu) / np.sqrt(var + eps)).reshape(N, C, H, W)
    return xh * gamma[None, :, None, None] + beta[None, :, None, None]
''',
        "setup": '''
def _gn_ref(x, G, gamma, beta, eps=1e-5):
    N, C, H, W = x.shape
    cg = C // G
    y = np.empty(x.shape)
    for n in range(N):
        for g in range(G):
            sl = x[n, g * cg:(g + 1) * cg]
            vals = [float(t) for t in sl.ravel()]
            m = sum(vals) / len(vals)
            v = sum((t - m) ** 2 for t in vals) / len(vals)
            y[n, g * cg:(g + 1) * cg] = (sl - m) / math.sqrt(v + eps)
    return y * gamma[None, :, None, None] + beta[None, :, None, None]

def _gn_ln_check():
    x = 3 * _rng(0).standard_normal((2, 6, 3, 3)) + 1
    y = group_norm(x, 1, np.ones(6), np.zeros(6))
    e = 0.0
    for n in range(2):
        m = x[n].mean(); s = math.sqrt(((x[n] - m) ** 2).mean() + 1e-5)
        e = max(e, float(np.abs(y[n] - (x[n] - m) / s).max()))
    return e

def _gn_in_check():
    x = _rng(1).standard_normal((2, 3, 4, 5)) * np.array([1., 5., 0.1])[None, :, None, None]
    y = group_norm(x, 3, np.ones(3), np.zeros(3))
    e = 0.0
    for n in range(2):
        for c in range(3):
            m = x[n, c].mean(); s = math.sqrt(((x[n, c] - m) ** 2).mean() + 1e-5)
            e = max(e, float(np.abs(y[n, c] - (x[n, c] - m) / s).max()))
    return e

def _rng(s):
    return np.random.default_rng(s)
''',
        "tests": [
            {"call": "group_norm(np.array([1., 2., 3., 4.]).reshape(1, 4, 1, 1), 2, np.ones(4), np.zeros(4))",
             "expect": "np.array([-0.5, 0.5, -0.5, 0.5]).reshape(1, 4, 1, 1) / np.sqrt(0.25 + 1e-5)", "tol": 1e-12},
            {"call": "_gn_ln_check()", "check": "out < 1e-10"},
            {"call": "_gn_in_check()", "check": "out < 1e-10", "hidden": True},
            {"call": "group_norm(_rng(2).standard_normal((3, 8, 2, 3)), 4, np.arange(1., 9.), np.linspace(-1, 1, 8))",
             "expect": "_gn_ref(_rng(2).standard_normal((3, 8, 2, 3)), 4, np.arange(1., 9.), np.linspace(-1, 1, 8))", "tol": 1e-10, "hidden": True},
            {"call": "group_norm(np.concatenate([_rng(3).standard_normal((1, 4, 2, 2)), 100 * _rng(4).standard_normal((1, 4, 2, 2))]), 2, np.ones(4), np.zeros(4))[0]",
             "expect": "group_norm(_rng(3).standard_normal((1, 4, 2, 2)), 2, np.ones(4), np.zeros(4))[0]", "tol": 1e-12, "hidden": True},
            {"call": "group_norm(np.full((1, 4, 2, 2), 5.), 2, np.ones(4), np.array([0., 1., 2., 3.]))",
             "check": "np.all(np.isfinite(out)) and np.allclose(out, np.array([0., 1., 2., 3.])[None, :, None, None] * np.ones((1, 4, 2, 2)))", "hidden": True},
        ],
        "answer": r"""Reshape to `(N, G, C/G, H, W)`, reduce over the last three axes, normalize, reshape back, then apply the per-channel $\gamma, \beta$ (the affine map stays per channel even though the statistics are per group). Statistics never mix samples, so the layer behaves identically at train and test time and does not depend on batch size.

Why it exists: BatchNorm's batch statistics become noisy at small per-device batches (detection, segmentation, video: 1-2 images per GPU), and GN's error stays flat as the batch shrinks (Wu & He 2018: about 10% lower error than BN at batch 2 for ResNet-50 on ImageNet; at large batch BN is still slightly better). The family is one formula with different reduction axes: BN reduces over `(N, H, W)` per channel, LN over `(C, H, W)` per sample (G = 1), IN over `(H, W)` per sample and channel (G = C; used in style transfer because it removes per-image contrast), GN in between (G = 32 is the usual default). Pitfalls: grouping channels with a stride instead of contiguously (reshaping to `(N, C/G, G, ...)`), applying $\gamma$ per group, and unbiased variance. Backward has exactly the LayerNorm form applied per group.""",
        "links": [{"label": "Group Normalization (arXiv 1803.08494)", "url": "https://arxiv.org/abs/1803.08494"},
                  {"label": "d2l: normalization layers", "url": "https://d2l.ai/chapter_convolutional-modern/batch-norm.html"}],
    },
    # ------------------------------------------------------------------ Regularization (code)
    {
        "id": "dl-inverted-dropout",
        "type": "code",
        "track": "dl",
        "concept": "Regularization",
        "title": "Inverted dropout forward + backward",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement inverted dropout with a given mask.

`dropout_fwd_bwd(x, keep_mask, p, dy, train=True) -> (y, dx)`

- `p`: drop probability; `keep_mask`: boolean array, same shape as `x` (True = keep).
- train: scale kept units by $1/(1-p)$ so $\mathbb E[y] = x$; `dx` is the matching backward of upstream `dy`.
- eval (`train=False`): identity, `y = x`, `dx = dy`.
- If `p == 1` everything is dropped: return zeros (no division by zero).

**Example**
```
dropout_fwd_bwd([1, 2, 3, 4], [T, F, T, F], 0.5, [1, 1, 1, 1]) -> ([2, 0, 6, 0], [2, 0, 2, 0])
```""",
        "starter": "def dropout_fwd_bwd(x, keep_mask, p, dy, train=True):\n    import numpy as np\n    pass\n",
        "solution": '''def dropout_fwd_bwd(x, keep_mask, p, dy, train=True):
    import numpy as np
    x = np.asarray(x, dtype=float)
    dy = np.asarray(dy, dtype=float)
    if not train:
        return x.copy(), dy.copy()
    if p >= 1.0:
        return np.zeros_like(x), np.zeros_like(dy)
    scale = keep_mask / (1.0 - p)
    return x * scale, dy * scale
''',
        "tests": [
            {"call": "dropout_fwd_bwd(np.array([1., 2., 3., 4.]), np.array([True, False, True, False]), 0.5, np.ones(4))", "expect": "(np.array([2., 0., 6., 0.]), np.array([2., 0., 2., 0.]))"},
            {"call": "dropout_fwd_bwd(np.array([1., 2.]), np.array([False, False]), 0.5, np.array([3., 4.]), False)", "expect": "(np.array([1., 2.]), np.array([3., 4.]))"},
            {"call": "dropout_fwd_bwd(np.array([1., -2.]), np.array([True, True]), 0.0, np.array([5., 6.]))", "expect": "(np.array([1., -2.]), np.array([5., 6.]))", "hidden": True},
            {"call": "dropout_fwd_bwd(np.array([1., -2.]), np.array([False, False]), 1.0, np.array([5., 6.]))", "expect": "(np.zeros(2), np.zeros(2))", "hidden": True},
            {"call": "dropout_fwd_bwd(np.ones(200000), np.random.default_rng(0).random(200000) >= 0.3, 0.3, np.ones(200000))[0].mean()", "check": "abs(out - 1.0) < 0.01", "hidden": True},
        ],
        "answer": r"""Train: $y = x\odot m/(1-p)$, $dx = dy\odot m/(1-p)$ (the mask and scale are constants in the backward, so store the mask, or the RNG seed/offset as fused kernels do). Eval: identity.

Why inverted: scaling at train time makes $\mathbb E[y]=x$, so inference needs no change and the same graph serves both modes; the classic variant instead multiplied activations by $(1-p)$ at test time. Note the second moment is not preserved: $\mathbb E[y^2] = x^2/(1-p)$, the train/test "variance shift" that hurts when dropout precedes BatchNorm. Pitfalls: forgetting to disable at eval, sampling a fresh mask in the backward, and dividing by zero at $p=1$.""",
    },
    # ------------------------------------------------------------------ Optimizers (code)
    {
        "id": "dl-sgd-momentum-nesterov",
        "type": "code",
        "track": "dl",
        "concept": "Optimizers",
        "title": "SGD with momentum and Nesterov (PyTorch semantics)",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement one step of SGD with momentum, optionally Nesterov, using PyTorch's formulation (dampening 0):

$$g \leftarrow g + \lambda w,\qquad b \leftarrow \mu b + g,\qquad u = \begin{cases} g + \mu b & \text{nesterov} \\ b & \text{otherwise}\end{cases},\qquad w \leftarrow w - \eta\,u$$

`sgd_momentum_step(w, g, buf, lr, momentum, nesterov=False, weight_decay=0.0) -> (w_new, buf_new)`

All arrays have the same shape; do not modify inputs in place.

**Example** (`buf` starts at zero, `lr=0.1`, `momentum=0.9`, `w=[1, 1]`, `g=[1, -1]`)
```
plain:    w_new = [0.9, 1.1],   buf_new = [1, -1]
nesterov: w_new = [0.81, 1.19], buf_new = [1, -1]
```""",
        "starter": "def sgd_momentum_step(w, g, buf, lr, momentum, nesterov=False, weight_decay=0.0):\n    import numpy as np\n    pass\n",
        "solution": '''def sgd_momentum_step(w, g, buf, lr, momentum, nesterov=False, weight_decay=0.0):
    import numpy as np
    g = g + weight_decay * w
    buf = momentum * buf + g
    u = g + momentum * buf if nesterov else buf
    return w - lr * u, buf
''',
        "setup": '''
def _sgd_run(n, nesterov):
    w = np.array([1.0]); buf = np.zeros(1)
    for _ in range(n):
        w, buf = sgd_momentum_step(w, w.copy(), buf, 0.1, 0.9, nesterov)
    return float(w[0])
''',
        "tests": [
            {"call": "sgd_momentum_step(np.array([1., 1.]), np.array([1., -1.]), np.zeros(2), 0.1, 0.9)", "expect": "(np.array([0.9, 1.1]), np.array([1., -1.]))"},
            {"call": "sgd_momentum_step(np.array([1., 1.]), np.array([1., -1.]), np.zeros(2), 0.1, 0.9, True)", "expect": "(np.array([0.81, 1.19]), np.array([1., -1.]))"},
            {"call": "[_sgd_run(2, False), _sgd_run(2, True)]", "expect": "[0.72, 0.5751]", "tol": 1e-9, "hidden": True},
            {"call": "sgd_momentum_step(np.array([2.]), np.array([0.]), np.array([0.]), 0.1, 0.9, False, 0.5)", "expect": "(np.array([1.9]), np.array([1.]))", "hidden": True},
            {"call": "sgd_momentum_step(np.array([1., 2.]), np.array([0.5, 0.5]), np.array([3., 3.]), 0.1, 0.0)", "expect": "(np.array([0.95, 1.95]), np.array([0.5, 0.5]))", "hidden": True},
        ],
        "answer": r"""Heavy-ball momentum accumulates an EMA-like velocity $b$ (undamped: steady state $b = g/(1-\mu)$, so effective LR is $\eta/(1-\mu)$, 10× for $\mu=0.9$). Nesterov evaluates the gradient at the look-ahead point; PyTorch's reformulation avoids a second gradient by using $u = g + \mu b$, i.e. it applies the current gradient once more plus the updated velocity. On quadratics Nesterov damps oscillations along high-curvature directions better.

Conventions differ: Sutskever et al. write $v \leftarrow \mu v - \eta g$, $w \leftarrow w+v$ (LR inside the buffer), which behaves differently when the LR changes mid-training. Weight decay here is L2 added to the gradient. For plain SGD that is exactly decoupled decay (shrink by $\eta\lambda$). With momentum the $\lambda w$ term also accumulates in the buffer, so it differs slightly from decoupled (SGDW) decay.""",
    },
    {
        "id": "dl-adam-step",
        "type": "code",
        "track": "dl",
        "concept": "Optimizers",
        "title": "Adam step with bias correction",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement one Adam update.

`adam_step(w, g, m, v, t, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8) -> (w_new, m_new, v_new)`

- `t` is the 1-indexed number of this step (first update has `t = 1`).
$$m \leftarrow \beta_1 m + (1-\beta_1)g,\quad v \leftarrow \beta_2 v + (1-\beta_2)g^2,\quad \hat m = \frac{m}{1-\beta_1^t},\ \hat v = \frac{v}{1-\beta_2^t},\quad w \leftarrow w - \eta\frac{\hat m}{\sqrt{\hat v}+\epsilon}$$

**Example** (first step from zero state, `lr = 0.1`)
```
adam_step([1, 1, 1], [0.5, -2, 0], 0, 0, t=1, lr=0.1)
-> w ≈ [0.9, 1.1, 1.0], m = [0.05, -0.2, 0], v = [0.00025, 0.004, 0]
```""",
        "starter": "def adam_step(w, g, m, v, t, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):\n    import numpy as np\n    pass\n",
        "solution": '''def adam_step(w, g, m, v, t, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
    import numpy as np
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    mhat = m / (1 - beta1 ** t)
    vhat = v / (1 - beta2 ** t)
    return w - lr * mhat / (np.sqrt(vhat) + eps), m, v
''',
        "setup": '''
def _adam_two():
    w = np.array([1.0, -2.0, 0.5]); m = np.zeros(3); v = np.zeros(3)
    w, m, v = adam_step(w, np.array([0.1, -0.3, 0.0]), m, v, 1, 0.01)
    w, m, v = adam_step(w, np.array([0.2, 0.1, -0.5]), m, v, 2, 0.01)
    return w
''',
        "tests": [
            {"call": "adam_step(np.ones(3), np.array([0.5, -2., 0.]), np.zeros(3), np.zeros(3), 1, 0.1)",
             "expect": "(np.array([0.9, 1.1, 1.0]), np.array([0.05, -0.2, 0.]), np.array([0.00025, 0.004, 0.]))", "tol": 1e-7},
            {"call": "_adam_two()", "expect": "np.array([0.9803481813521252, -1.9859978147928081, 0.5074413680252488])", "tol": 1e-9},
            {"call": "adam_step(np.zeros(2), np.array([1e3, -1e-3]), np.zeros(2), np.zeros(2), 1, 0.01)[0]", "expect": "np.array([-0.01, 0.01])", "tol": 1e-7, "hidden": True},
            {"call": "adam_step(np.array([0.]), np.array([0.]), np.array([0.2]), np.array([0.04]), 3, 0.1)[0]",
             "expect": "np.array([-0.1 * (0.18 / (1 - 0.9 ** 3)) / (np.sqrt(0.03996 / (1 - 0.999 ** 3)) + 1e-8)])", "tol": 1e-9, "hidden": True},
        ],
        "answer": r"""Bias correction undoes the zero initialization of the moment EMAs: $\mathbb E[m_t] = (1-\beta_1^t)\mathbb E[g]$ for stationary gradients, same for $v$ with $\beta_2$. At $t=1$ the corrected update is exactly $\eta\,g/(|g|+\epsilon) \approx \eta\,\mathrm{sign}(g)$, independent of gradient scale (test 3). Equivalent cheaper form (noted in the Adam paper): $w \leftarrow w - \eta_t\, m/(\sqrt v + \hat\epsilon)$ with $\eta_t = \eta\sqrt{1-\beta_2^t}/(1-\beta_1^t)$; it differs only in how $\epsilon$ is scaled.

Memory: two fp32 states per parameter (8 bytes). $\epsilon$ sets a floor: coordinates whose gradient RMS is $\lesssim\epsilon$ get damped, SGD-like steps of size $\approx\eta g/\epsilon$, so with very small gradients the default $10^{-8}$ starts to matter and is sometimes tuned. $\beta_2 = 0.95$ is common in LLM pretraining for faster reaction to gradient-scale changes and fewer spikes.""",
        "links": [{"label": "Adam (arXiv 1412.6980)", "url": "https://arxiv.org/abs/1412.6980"}],
    },
    {
        "id": "dl-adamw-step",
        "type": "code",
        "track": "dl",
        "concept": "Optimizers",
        "title": "AdamW (decoupled) vs Adam + L2",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement one step of Adam with weight decay, in both flavors.

`adamw_step(w, g, m, v, t, lr, weight_decay, decoupled=True, beta1=0.9, beta2=0.999, eps=1e-8) -> (w_new, m_new, v_new)`

- `decoupled=True` (**AdamW**, PyTorch semantics): first $w \leftarrow w(1-\eta\lambda)$, then the usual bias-corrected Adam update computed from `g` alone.
- `decoupled=False` (**Adam + L2**): replace the gradient by $g + \lambda w$ before updating the moments, then the usual Adam update; no separate shrink.
- `t` is 1-indexed.

**Example** (`g = 0`, zero state, `t = 1`, `lr = 0.1`, `weight_decay = 0.01`, `w = [2, -4]`)
```
decoupled=True  -> w ≈ [1.998, -3.996]   (pure shrink by 1 - lr*wd)
decoupled=False -> w ≈ [1.9,   -3.9]     (decay gradient gets normalized: a full lr-sized step)
```""",
        "starter": "def adamw_step(w, g, m, v, t, lr, weight_decay, decoupled=True, beta1=0.9, beta2=0.999, eps=1e-8):\n    import numpy as np\n    pass\n",
        "solution": '''def adamw_step(w, g, m, v, t, lr, weight_decay, decoupled=True, beta1=0.9, beta2=0.999, eps=1e-8):
    import numpy as np
    if decoupled:
        w = w * (1 - lr * weight_decay)
    else:
        g = g + weight_decay * w
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    mhat = m / (1 - beta1 ** t)
    vhat = v / (1 - beta2 ** t)
    return w - lr * mhat / (np.sqrt(vhat) + eps), m, v
''',
        "tests": [
            {"call": "adamw_step(np.array([2., -4.]), np.zeros(2), np.zeros(2), np.zeros(2), 1, 0.1, 0.01, True)", "expect": "(np.array([1.998, -3.996]), np.zeros(2), np.zeros(2))", "tol": 1e-9},
            {"call": "adamw_step(np.array([2., -4.]), np.zeros(2), np.zeros(2), np.zeros(2), 1, 0.1, 0.01, False)[0]", "expect": "np.array([1.9, -3.9])", "tol": 1e-6},
            {"call": "adamw_step(np.array([1., -2.]), np.array([0.3, 0.3]), np.array([0.01, -0.02]), np.array([0.001, 0.002]), 3, 0.1, 0.1, True)",
             "expect": "(np.array([0.9661260206987213, -1.9853050581263567]), np.array([0.039, 0.012]), np.array([0.001089, 0.002088]))", "tol": 1e-9, "hidden": True},
            {"call": "adamw_step(np.array([1., -2.]), np.array([0.3, 0.3]), np.array([0.01, -0.02]), np.array([0.001, 0.002]), 3, 0.1, 0.1, False)",
             "expect": "(np.array([0.9709244118778717, -1.9963935303604865]), np.array([0.049, -0.008]), np.array([0.001159, 0.002008]))", "tol": 1e-9, "hidden": True},
            {"call": "adamw_step(np.array([1., 2.]), np.array([0.5, -0.1]), np.zeros(2), np.zeros(2), 1, 0.01, 0.0, True)[0]",
             "expect": "adamw_step(np.array([1., 2.]), np.array([0.5, -0.1]), np.zeros(2), np.zeros(2), 1, 0.01, 0.0, False)[0]", "hidden": True},
        ],
        "answer": r"""AdamW: $w \leftarrow (1-\eta\lambda)w - \eta\,\hat m/(\sqrt{\hat v}+\epsilon)$; the moments never see $\lambda w$. Adam+L2: $\lambda w$ enters $m$ and $v$, so the decay is divided by $\sqrt{\hat v}$: parameters with large historical gradients are barely decayed, and on a zero-gradient coordinate the "decay" becomes a full $\eta\,\mathrm{sign}(w)$ step (example 2), so L2 strength and gradient statistics are entangled.

With plain SGD the two coincide ($\lambda_{\text{L2}} = \lambda$ gives the same update), which is why the distinction was missed until Loshchilov & Hutter. Decoupled decay makes the optimal $\lambda$ and $\eta$ less coupled; in PyTorch the shrink factor is $\eta\lambda$, so the decay timescale $1/(\eta\lambda)$ steps follows the LR schedule. Usually excluded: biases, norm gains, often embeddings.""",
        "links": [{"label": "Decoupled Weight Decay (arXiv 1711.05101)", "url": "https://arxiv.org/abs/1711.05101"}],
    },
    {
        "id": "dl-warmup-cosine-lr",
        "type": "code",
        "track": "dl",
        "concept": "Schedules & batch size",
        "title": "Linear warmup + cosine decay LR",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Return the learning rate at integer step `step` (0-indexed).

`lr_at(step, max_lr, min_lr, warmup_steps, total_steps) -> float`

- `step < warmup_steps`: linear warmup, `max_lr * (step + 1) / warmup_steps`
- `warmup_steps <= step <= total_steps`: cosine from `max_lr` down to `min_lr`:
  $p = \frac{\text{step} - \text{warmup}}{\text{total} - \text{warmup}}$, $\ \eta = \eta_{min} + \tfrac12(\eta_{max}-\eta_{min})(1+\cos\pi p)$
- `step > total_steps`: `min_lr`
- `warmup_steps` may be 0. Assume `total_steps > warmup_steps`.

**Example** (`max_lr=1, min_lr=0.1, warmup=100, total=1000`)
```
lr_at(0) = 0.01,  lr_at(99) = 1.0,  lr_at(100) = 1.0,  lr_at(550) = 0.55,  lr_at(1000) = 0.1
```""",
        "starter": "def lr_at(step, max_lr, min_lr, warmup_steps, total_steps):\n    import numpy as np\n    pass\n",
        "solution": '''def lr_at(step, max_lr, min_lr, warmup_steps, total_steps):
    import math
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step > total_steps:
        return float(min_lr)
    p = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * p))
''',
        "tests": [
            {"call": "[lr_at(s, 1.0, 0.1, 100, 1000) for s in (0, 99, 100, 550)]", "expect": "[0.01, 1.0, 1.0, 0.55]", "tol": 1e-12},
            {"call": "lr_at(1000, 1.0, 0.1, 100, 1000)", "expect": "0.1", "tol": 1e-12},
            {"call": "lr_at(5000, 3e-4, 3e-5, 100, 1000)", "expect": "3e-5", "tol": 1e-15, "hidden": True},
            {"call": "[lr_at(s, 2.0, 0.0, 0, 10) for s in (0, 5, 10)]", "expect": "[2.0, 1.0, 0.0]", "tol": 1e-12, "hidden": True},
            {"call": "lr_at(325, 1.0, 0.0, 100, 1000)", "expect": "0.5 * (1 + np.cos(np.pi * 0.25))", "tol": 1e-12, "hidden": True},
            {"call": "[lr_at(s, 1.0, 0.1, 100, 1000) for s in range(100, 1001, 50)]", "check": "all(a >= b for a, b in zip(out, out[1:]))", "hidden": True},
        ],
        "answer": r"""Piecewise: linear ramp, half-cosine, then a floor. The cosine starts with zero slope (stays near peak for a while), decays fastest mid-run, and flattens near `min_lr`. Off-by-one conventions vary (`step/warmup` vs `(step+1)/warmup`); `(step+1)` avoids a useless zero-LR first step.

Interview points: cosine needs `total_steps` fixed in advance, so stopping early or extending a run leaves the model at a non-annealed LR; warmup-stable-decay (constant then short decay) fixes this. Typical LLM settings: warmup of a few hundred to a few thousand steps, `min_lr ≈ 0.1·max_lr` (or decay to 0, which often does as well or better). Implement as a pure function of the step so resumption from a checkpoint is exact.""",
    },
    {
        "id": "dl-clip-grad-norm",
        "type": "code",
        "track": "dl",
        "concept": "Optimizers",
        "title": "Global-norm gradient clipping",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement global-norm clipping across a list of gradient arrays (PyTorch `clip_grad_norm_` semantics).

`clip_grad_norm(grads, max_norm) -> (clipped, total_norm)`

- `total_norm` $= \sqrt{\sum_k \lVert g_k\rVert_2^2}$ over **all** arrays (computed before clipping), as a float.
- `coef = min(1, max_norm / (total_norm + 1e-6))`; every array is multiplied by the same `coef`.
- Return new arrays (do not modify the inputs), in the same order and shapes.

**Example**
```
clip_grad_norm([np.array([3., 0.]), np.array([[4.]])], 1.0)
-> ([array([0.6, 0.]), array([[0.8]])], 5.0)
```""",
        "starter": "def clip_grad_norm(grads, max_norm):\n    import numpy as np\n    pass\n",
        "solution": '''def clip_grad_norm(grads, max_norm):
    import numpy as np
    total = float(np.sqrt(sum(float(np.sum(g.astype(float) ** 2)) for g in grads)))
    coef = min(1.0, max_norm / (total + 1e-6))
    return [g * coef for g in grads], total
''',
        "tests": [
            {"call": "clip_grad_norm([np.array([3., 0.]), np.array([[4.]])], 1.0)[1]", "expect": "5.0"},
            {"call": "clip_grad_norm([np.array([3., 0.]), np.array([[4.]])], 1.0)[0]", "check": "np.allclose(out[0], [0.6, 0.]) and np.allclose(out[1], [[0.8]]) and out[1].shape == (1, 1)"},
            {"call": "clip_grad_norm([np.array([0.3, 0.4]), np.array([0.])], 1.0)[0]", "check": "np.array_equal(out[0], [0.3, 0.4]) and np.array_equal(out[1], [0.])", "hidden": True},
            {"call": "clip_grad_norm([np.zeros(3), np.zeros((2, 2))], 1.0)", "check": "out[1] == 0.0 and all(np.all(np.isfinite(a)) and not a.any() for a in out[0])", "hidden": True},
            {"call": "clip_grad_norm([np.full(4, 10.), np.full(5, -10.)], 2.0)", "check": "abs(out[1] - 30.) < 1e-9 and abs(np.sqrt(sum((a ** 2).sum() for a in out[0])) - 2.0) < 1e-6", "hidden": True},
        ],
        "answer": r"""One global norm across all parameters, one shared scale factor. Clipping by the global norm preserves the update *direction* and only caps its length; per-element value clipping changes the direction, and per-tensor norm clipping changes the relative scale between layers.

Practical points: compute the norm in fp32 and *after* unscaling when using fp16 loss scaling; under data/tensor/pipeline parallelism the squared norms must be all-reduced across shards (FSDP/ZeRO do this) before taking the root. With Adam, clipping mostly matters for rare spikes (the update is already normalized per coordinate, but a spike pollutes $m$ and $v$ for many steps). Logging the pre-clip norm is a cheap early-warning signal for loss spikes; LLM runs typically use `max_norm = 1.0`.""",
    },
    # ------------------------------------------------------------------ Initialization (code)
    {
        "id": "dl-init-scale",
        "type": "code",
        "track": "dl",
        "concept": "Init & parametrization",
        "title": "Xavier / He init scale from a weight shape",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Return the initialization scale for a PyTorch-layout weight.

`init_scale(shape, scheme) -> float`

- `shape`: `(out, in)` for linear or `(out, in, kh, kw, ...)` for conv. Receptive field $r = \prod$ `shape[2:]` (1 for linear); `fan_in = in * r`, `fan_out = out * r`.
- `scheme`:
  - `"xavier_normal"`: std $\sqrt{2/(\text{fan\_in}+\text{fan\_out})}$
  - `"xavier_uniform"`: bound $a$ of $U(-a,a)$ with $a=\sqrt{6/(\text{fan\_in}+\text{fan\_out})}$
  - `"he_normal"`: std $\sqrt{2/\text{fan\_in}}$ (ReLU, fan-in mode)
  - `"he_uniform"`: bound $\sqrt{6/\text{fan\_in}}$

**Example**
```
init_scale((256, 128), "he_normal")         -> 0.125
init_scale((64, 32, 3, 3), "he_uniform")    -> sqrt(6/288) ≈ 0.1443
```""",
        "starter": "def init_scale(shape, scheme):\n    import numpy as np\n    pass\n",
        "solution": '''def init_scale(shape, scheme):
    import math
    r = 1
    for s in shape[2:]:
        r *= s
    fan_in, fan_out = shape[1] * r, shape[0] * r
    if scheme == "xavier_normal":
        return math.sqrt(2.0 / (fan_in + fan_out))
    if scheme == "xavier_uniform":
        return math.sqrt(6.0 / (fan_in + fan_out))
    if scheme == "he_normal":
        return math.sqrt(2.0 / fan_in)
    if scheme == "he_uniform":
        return math.sqrt(6.0 / fan_in)
    raise ValueError(scheme)
''',
        "tests": [
            {"call": "init_scale((256, 128), 'he_normal')", "expect": "0.125"},
            {"call": "init_scale((256, 128), 'xavier_normal')", "expect": "np.sqrt(2 / 384)"},
            {"call": "init_scale((64, 32, 3, 3), 'he_uniform')", "expect": "np.sqrt(6 / 288)", "hidden": True},
            {"call": "init_scale((64, 32, 3, 3), 'xavier_uniform')", "expect": "np.sqrt(6 / (288 + 576))", "hidden": True},
            {"call": "init_scale((10, 1000), 'xavier_uniform')", "expect": "np.sqrt(6 / 1010)", "hidden": True},
        ],
        "answer": r"""Fans include the receptive field because each output of a conv sums over `in·kh·kw` inputs. A uniform $U(-a,a)$ has variance $a^2/3$, so bound $=\sqrt3\cdot$std: $\sqrt{6/(\cdot)}$ vs $\sqrt{2/(\cdot)}$.

He: preserves the forward second moment through ReLU ($\mathrm{Var}(W) = 2/\text{fan\_in}$, the 2 undoing ReLU's halving of $\mathbb E[h^2]$). Xavier: linear/tanh regime, averages forward ($1/\text{fan\_in}$) and backward ($1/\text{fan\_out}$) conditions. Caveat: PyTorch's *default* `nn.Linear` init is Kaiming-uniform with $a=\sqrt5$, i.e. bound $1/\sqrt{\text{fan\_in}}$ (std $\frac{1}{\sqrt{3\,\text{fan\_in}}}$), not He; GPT-style models typically use $\mathcal N(0, 0.02^2)$ plus $1/\sqrt{2L}$ scaling on residual output projections.""",
        "links": [{"label": "He et al. 2015 (arXiv 1502.01852)", "url": "https://arxiv.org/abs/1502.01852"}],
    },
    # ------------------------------------------------------------------ Recurrent nets (code)
    {
        "id": "dl-rnn-bptt",
        "type": "code",
        "track": "dl",
        "concept": "Recurrent nets",
        "title": "Vanilla RNN forward + BPTT",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Run a tanh RNN over a sequence and backpropagate through time.

$$h_t = \tanh(x_t W_x + h_{t-1}W_h + b),\quad t = 1..T$$

`rnn_fwd_bwd(x, h0, Wx, Wh, b, dhs) -> (hs, dx, dh0, dWx, dWh, db)`

- `x`: `(T, N, D)`, `h0`: `(N, H)`, `Wx`: `(D, H)`, `Wh`: `(H, H)`, `b`: `(H,)`
- `hs`: `(T, N, H)`, the hidden states $h_1..h_T$
- `dhs`: `(T, N, H)`, upstream gradient $\partial L/\partial h_t$ arriving **directly** at each $h_t$ (from a per-step loss); the recurrent contribution from $h_{t+1}$ must be added by you.
- Return gradients with the shapes of `x`, `h0`, `Wx`, `Wh`, `b`.

**Example**: with `Wx = 0`, `Wh = 0`, every $h_t = \tanh(b)$.""",
        "starter": "def rnn_fwd_bwd(x, h0, Wx, Wh, b, dhs):\n    import numpy as np\n    pass\n",
        "solution": '''def rnn_fwd_bwd(x, h0, Wx, Wh, b, dhs):
    import numpy as np
    T, N, D = x.shape
    H = h0.shape[1]
    hs = np.empty((T, N, H))
    h = h0
    for t in range(T):
        h = np.tanh(x[t] @ Wx + h @ Wh + b)
        hs[t] = h
    dx = np.zeros_like(x, dtype=float)
    dWx = np.zeros_like(Wx, dtype=float)
    dWh = np.zeros_like(Wh, dtype=float)
    db = np.zeros_like(b, dtype=float)
    dnext = np.zeros((N, H))
    for t in range(T - 1, -1, -1):
        da = (dhs[t] + dnext) * (1 - hs[t] ** 2)
        hprev = hs[t - 1] if t > 0 else h0
        dx[t] = da @ Wx.T
        dWx += x[t].T @ da
        dWh += hprev.T @ da
        db += da.sum(axis=0)
        dnext = da @ Wh.T
    return hs, dx, dnext, dWx, dWh, db
''',
        "setup": _NG + '''
def _rnn_case(seed):
    r = _rng(seed)
    T, N, D, H = 4, 2, 3, 3
    return (r.standard_normal((T, N, D)), r.standard_normal((N, H)), 0.6 * r.standard_normal((D, H)),
            0.6 * r.standard_normal((H, H)), 0.3 * r.standard_normal(H), r.standard_normal((T, N, H)))

def _fd_rnn(seed, k):
    args = list(_rnn_case(seed))
    dhs = args[5]
    grads = rnn_fwd_bwd(*args)
    def f(t):
        a = list(args); a[k] = t
        return float(np.sum(rnn_fwd_bwd(*a)[0] * dhs))
    return float(np.abs(grads[k + 1] - _ng(f, args[k])).max())
''',
        "tests": [
            {"call": "rnn_fwd_bwd(np.ones((3, 2, 4)), np.ones((2, 5)), np.zeros((4, 5)), np.zeros((5, 5)), np.arange(5.) / 5, np.zeros((3, 2, 5)))[0]",
             "expect": "np.broadcast_to(np.tanh(np.arange(5.) / 5), (3, 2, 5))"},
            {"call": "_fd_rnn(0, 3)", "check": "out < 1e-6"},
            {"call": "_fd_rnn(1, 0)", "check": "out < 1e-6", "hidden": True},
            {"call": "_fd_rnn(2, 1)", "check": "out < 1e-6", "hidden": True},
            {"call": "max(_fd_rnn(3, 2), _fd_rnn(3, 4))", "check": "out < 1e-6", "hidden": True},
        ],
        "answer": r"""Forward: cache every $h_t$. Backward from $t=T$ down to 1 with a running $\delta^{\text{next}}$ (gradient arriving from $h_{t+1}$):
- $da_t = (dh_t^{\text{direct}} + \delta^{\text{next}})\odot(1-h_t^2)$
- $dx_t = da_t W_x^\top$; accumulate $dW_x \mathrel{+}= x_t^\top da_t$, $dW_h \mathrel{+}= h_{t-1}^\top da_t$, $db \mathrel{+}= \sum_n da_t$
- $\delta^{\text{next}} = da_t W_h^\top$; after $t=1$ it is $dh_0$.

Weights are shared across time, so their gradients **sum** over steps. The gradient reaching $h_k$ from step $t$ is $\prod_{s=k+1}^{t}\big[\mathrm{diag}(1-h_s^2)W_h\big]^\top$, a product of $t-k$ Jacobians: spectral radius of $W_h$ times tanh' below 1 vanishes, above 1 can explode. Truncated BPTT caps the chain length; clipping handles explosion; LSTM/GRU gating handles vanishing. Memory is $O(TNH)$ for the cached states.""",
    },
    {
        "id": "dl-lstm-step",
        "type": "code",
        "track": "dl",
        "concept": "Recurrent nets",
        "title": "LSTM cell step",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement one LSTM cell step with a single fused weight matrix.

`lstm_step(x, h, c, W, b) -> (h_new, c_new)`

- `x`: `(N, D)`, `h`, `c`: `(N, H)`, `W`: `(D + H, 4H)`, `b`: `(4H,)`
- $z = [x, h]\,W + b$ (concatenate along features, `x` first), split columns into four blocks of size H in the order **i, f, g, o**
- $i, f, o = \sigma(\cdot)$, $g = \tanh(\cdot)$; $c' = f\odot c + i\odot g$, $h' = o\odot\tanh(c')$

**Example** (`W = 0`, `b = 0`, `c = [[2]]`): all gates are 0.5 and $g = 0$, so $c' = 1$, $h' = 0.5\tanh 1 \approx 0.3808$.""",
        "starter": "def lstm_step(x, h, c, W, b):\n    import numpy as np\n    pass\n",
        "solution": '''def lstm_step(x, h, c, W, b):
    import numpy as np
    H = h.shape[1]
    z = np.concatenate([x, h], axis=1) @ W + b
    sig = lambda u: 0.5 * (1.0 + np.tanh(0.5 * u))
    i = sig(z[:, :H])
    f = sig(z[:, H:2 * H])
    g = np.tanh(z[:, 2 * H:3 * H])
    o = sig(z[:, 3 * H:])
    c_new = f * c + i * g
    return o * np.tanh(c_new), c_new
''',
        "setup": '''
def _lstm_case():
    r = np.random.default_rng(3)
    x = r.standard_normal((2, 3)); h = r.standard_normal((2, 2)); c = r.standard_normal((2, 2))
    W = 0.5 * r.standard_normal((5, 8)); b = 0.5 * r.standard_normal(8)
    return x, h, c, W, b
''',
        "tests": [
            {"call": "lstm_step(np.zeros((1, 3)), np.zeros((1, 1)), np.array([[2.]]), np.zeros((4, 4)), np.zeros(4))", "expect": "(np.array([[0.3807970779778824]]), np.array([[1.]]))"},
            {"call": "lstm_step(np.ones((1, 2)), np.ones((1, 1)), np.array([[5.]]), np.zeros((3, 4)), np.array([100., -100., 0.5, 100.]))",
             "expect": "(np.array([[0.4318081805950962]]), np.array([[0.46211715726000974]]))"},
            {"call": "lstm_step(np.ones((1, 2)), np.ones((1, 1)), np.array([[0.7]]), np.zeros((3, 4)), np.array([-100., 100., 3., 100.]))",
             "expect": "(np.array([[np.tanh(0.7)]]), np.array([[0.7]]))", "hidden": True},
            {"call": "lstm_step(*_lstm_case())",
             "expect": "(np.array([[0.005797221472565485, 0.3928350742298254], [-0.33574945090952374, -0.40917906858367536]]), np.array([[0.024458078941945516, 0.7329336063513909], [-0.6053777704645804, -0.9271276699564575]]))", "tol": 1e-9, "hidden": True},
            {"call": "lstm_step(np.zeros((1, 1)), np.zeros((1, 1)), np.array([[1.]]), np.zeros((2, 4)), np.array([0., -1000., 0., 0.]))", "check": "np.all(np.isfinite(out[0])) and np.allclose(out[1], 0.)", "hidden": True},
        ],
        "answer": r"""One GEMM produces all four gate pre-activations, then cheap elementwise ops. Gate roles: $f$ keeps, $i$ writes, $g$ is the candidate content, $o$ reads. Gate-order conventions differ between libraries (PyTorch uses i, f, g, o; older TensorFlow cells use i, g, f, o), which is a classic bug when porting weights.

Why it works: $\partial c'/\partial c = \mathrm{diag}(f)$ directly, so along the cell path the gradient is scaled by forget gates instead of by $W_h$ and $\tanh'$ at every step; with $f\approx1$ information and gradients persist (the "constant error carousel"). Init the forget-gate bias to about 1 so memory is on by default. A stable sigmoid ($\tfrac12(1+\tanh(u/2))$) avoids overflow warnings for large $|u|$. Params: $4H(D+H) + 4H$.""",
    },
    # ------------------------------------------------------------------ Backprop (embedding)
    {
        "id": "dl-embedding-backward",
        "type": "code",
        "track": "dl",
        "concept": "Backprop",
        "title": "Embedding backward with repeated ids",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""The forward of an embedding layer is `out = W[ids]`. Implement its backward.

`embedding_backward(ids, dout, vocab_size) -> dW`

- `ids`: integer array of any shape `S` (e.g. `(B, T)`); `dout`: shape `S + (D,)`
- `dW`: `(vocab_size, D)`; rows never looked up are zero; **repeated ids must accumulate**.

**Example**
```
embedding_backward(np.array([0, 2, 0]), np.array([[1., 1.], [2., 2.], [3., 3.]]), 4)
-> [[4, 4], [0, 0], [2, 2], [0, 0]]
```""",
        "starter": "def embedding_backward(ids, dout, vocab_size):\n    import numpy as np\n    pass\n",
        "solution": '''def embedding_backward(ids, dout, vocab_size):
    import numpy as np
    D = dout.shape[-1]
    dW = np.zeros((vocab_size, D))
    np.add.at(dW, ids.reshape(-1), dout.reshape(-1, D))
    return dW
''',
        "setup": '''
def _emb_ref(ids, dout, V):
    D = dout.shape[-1]
    return np.stack([np.bincount(ids.ravel(), weights=dout.reshape(-1, D)[:, k], minlength=V) for k in range(D)], axis=1)
''',
        "tests": [
            {"call": "embedding_backward(np.array([0, 2, 0]), np.array([[1., 1.], [2., 2.], [3., 3.]]), 4)", "expect": "np.array([[4., 4.], [0., 0.], [2., 2.], [0., 0.]])"},
            {"call": "embedding_backward(np.array([[1, 1], [1, 0]]), np.ones((2, 2, 3)), 3)", "expect": "np.array([[1., 1., 1.], [3., 3., 3.], [0., 0., 0.]])"},
            {"call": "embedding_backward(np.full(50, 7), np.arange(100.).reshape(50, 2), 8)[7]", "expect": "np.array([2450., 2500.])", "hidden": True},
            {"call": "embedding_backward(np.random.default_rng(1).integers(0, 10, (4, 6)), np.random.default_rng(2).standard_normal((4, 6, 5)), 12)",
             "expect": "_emb_ref(np.random.default_rng(1).integers(0, 10, (4, 6)), np.random.default_rng(2).standard_normal((4, 6, 5)), 12)", "hidden": True},
        ],
        "answer": r"""A lookup is a sparse matmul with one-hot rows, $\text{out} = \text{onehot}(ids)\,W$, so $dW = \text{onehot}(ids)^\top dout$: a scatter-**add**. In NumPy `dW[ids] += dout` is wrong because fancy-index assignment is buffered: duplicate indices keep only the last write. Use `np.add.at` (unbuffered), `np.bincount` per column, or the one-hot matmul.

On GPU this is an atomic scatter-add (or sort-by-id then segment-sum for determinism). Consequences worth mentioning: frequent tokens get large summed gradients and rare tokens tiny sparse ones, one reason Adam's per-row normalization helps embeddings; with tied input/output embeddings, the output projection adds a dense gradient to every row. Cost $O(|ids|\cdot D)$, independent of vocab size apart from zeroing `dW`.""",
    },
    # ------------------------------------------------------------------ Losses (code)
    {
        "id": "dl-label-smoothing-ce",
        "type": "code",
        "track": "dl",
        "concept": "Losses",
        "title": "Label-smoothed cross-entropy + gradient",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement cross-entropy with label smoothing (PyTorch convention: the smoothing mass is spread uniformly over **all** $K$ classes, including the true one).

`label_smoothed_ce(logits, y, eps) -> (loss, dlogits)`

- `logits`: `(N, K)`, `y`: `(N,)` ints; target $q_n = (1-\varepsilon)\,e_{y_n} + \varepsilon/K$
- `loss` (float) $= \frac1N\sum_n\sum_k -q_{nk}\log\mathrm{softmax}(z_n)_k$
- `dlogits`: gradient of the mean loss. Stable for logits of magnitude 1000.

**Example**
```
label_smoothed_ce(np.array([[2., 0., 0.]]), np.array([0]), 0.3)[0]  ->  0.6395448
(target q = [0.8, 0.1, 0.1])
```""",
        "starter": "def label_smoothed_ce(logits, y, eps):\n    import numpy as np\n    pass\n",
        "solution": '''def label_smoothed_ce(logits, y, eps):
    import numpy as np
    z = np.asarray(logits, dtype=float)
    N, K = z.shape
    z = z - z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    q = np.full((N, K), eps / K)
    q[np.arange(N), y] += 1.0 - eps
    loss = -(q * logp).sum(axis=1).mean()
    return float(loss), (np.exp(logp) - q) / N
''',
        "setup": _NG + '''
def _fd_ls(seed, eps):
    r = _rng(seed)
    z = 2 * r.standard_normal((4, 5)); y = r.integers(0, 5, 4)
    _, d = label_smoothed_ce(z, y, eps)
    return float(np.abs(d - _ng(lambda t: label_smoothed_ce(t, y, eps)[0], z)).max())
''',
        "tests": [
            {"call": "label_smoothed_ce(np.array([[2., 0., 0.]]), np.array([0]), 0.3)[0]", "expect": "0.6395447662218846", "tol": 1e-9},
            {"call": "label_smoothed_ce(np.zeros((2, 4)), np.array([1, 3]), 0.0)[0]", "expect": "np.log(4.)"},
            {"call": "label_smoothed_ce(np.array([[1000., 0.]]), np.array([0]), 0.1)", "check": "abs(out[0] - 50.0) < 1e-6 and np.allclose(out[1], [[0.05, -0.05]])", "hidden": True},
            {"call": "_fd_ls(0, 0.2)", "check": "out < 1e-6", "hidden": True},
            {"call": "label_smoothed_ce(np.array([[0., np.log(3.)]]), np.array([1]), 0.5)[1]", "expect": "np.array([[0.25 - 0.25, 0.75 - 0.75]])", "hidden": True},
        ],
        "answer": r"""$L = -\sum_k q_k\log p_k$ with $\sum_k q_k = 1$, so $\partial L/\partial z = p - q$ (divide by $N$ for the mean). Equivalent decomposition: $L = (1-\varepsilon)\,\mathrm{CE}(e_y, p) + \varepsilon\,\mathrm{CE}(u, p)$ where the second term is $-\frac1K\sum_k \log p_k$, a penalty on low-probability classes (equivalently KL to uniform plus a constant).

Properties: loss floor is $H(q) > 0$, not 0; the gradient vanishes at $p = q$, so logits stop growing at a finite gap $\log\frac{1-\varepsilon+\varepsilon/K}{\varepsilon/K}$. Numerics: work in log-softmax; never compute $\log$ of a softmax output. Pitfall: some implementations put $\varepsilon/(K-1)$ on the non-target classes only (target gets exactly $1-\varepsilon$); PyTorch and Keras spread $\varepsilon/K$ over all classes.""",
        "links": [{"label": "When does label smoothing help? (arXiv 1906.02629)", "url": "https://arxiv.org/abs/1906.02629"}],
    },
    {
        "id": "dl-focal-loss",
        "type": "code",
        "track": "dl",
        "concept": "Losses",
        "title": "Binary focal loss (stable, from logits)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement the mean binary focal loss from logits.

`binary_focal_loss(logits, targets, gamma=2.0, alpha=None) -> float`

- $p = \sigma(z)$; $p_t = p$ if $y=1$ else $1-p$
- $\alpha_t = \alpha$ if $y=1$ else $1-\alpha$; if `alpha is None`, $\alpha_t = 1$
- $\mathrm{FL} = -\alpha_t (1-p_t)^\gamma \log p_t$, averaged over all elements
- Must be finite and accurate for $|z|$ up to 1000 (no `log(0)`).

**Example**
```
binary_focal_loss([0.], [1.], gamma=0)   -> log 2 ≈ 0.693147   (plain BCE)
binary_focal_loss([2.], [1.], gamma=2)   -> 0.00180356
```""",
        "starter": "def binary_focal_loss(logits, targets, gamma=2.0, alpha=None):\n    import numpy as np\n    pass\n",
        "solution": '''def binary_focal_loss(logits, targets, gamma=2.0, alpha=None):
    import numpy as np
    z = np.asarray(logits, dtype=float)
    y = np.asarray(targets, dtype=float)
    s = (2 * y - 1) * z
    log_pt = -np.logaddexp(0.0, -s)
    one_minus_pt = np.exp(-np.logaddexp(0.0, s))
    loss = -(one_minus_pt ** gamma) * log_pt
    if alpha is not None:
        loss = loss * np.where(y == 1, alpha, 1 - alpha)
    return float(loss.mean())
''',
        "tests": [
            {"call": "binary_focal_loss(np.array([0.]), np.array([1.]), gamma=0.0)", "expect": "np.log(2.)"},
            {"call": "binary_focal_loss(np.array([2.]), np.array([1.]), gamma=2.0)", "expect": "(1 - 1 / (1 + np.exp(-2.))) ** 2 * np.log(1 + np.exp(-2.))", "tol": 1e-10},
            {"call": "binary_focal_loss(np.array([1000., -1000.]), np.array([0., 1.]), gamma=2.0)", "expect": "1000.0", "hidden": True},
            {"call": "binary_focal_loss(np.array([1000., -1000.]), np.array([0., 1.]), gamma=2.0, alpha=0.25)", "expect": "500.0", "hidden": True},
            {"call": "binary_focal_loss(np.array([1000., -1000.]), np.array([1., 0.]), gamma=2.0)", "expect": "0.0", "hidden": True},
            {"call": "binary_focal_loss(np.array([0.3, -1.2, 2.5]), np.array([1., 0., 0.]), gamma=0.0)",
             "expect": "np.mean([np.log1p(np.exp(-0.3)), np.log1p(np.exp(-1.2)), np.log1p(np.exp(2.5))])", "tol": 1e-10, "hidden": True},
        ],
        "answer": r"""Let $s = (2y-1)z$ so $p_t = \sigma(s)$. Then $\log p_t = -\mathrm{softplus}(-s)$ and $1 - p_t = \sigma(-s) = e^{-\mathrm{softplus}(s)}$, with `softplus(u) = np.logaddexp(0, u)`: no overflow and no `log(0)` for any $|z|$.

Why focal loss: in dense detection ~$10^5$ easy negatives per image each contribute a small loss, but their sum swamps the rare positives. The modulating factor $(1-p_t)^\gamma$ shrinks the loss of well-classified examples (at $p_t = 0.9$ by 100× for $\gamma=2$), focusing training on hard ones; $\alpha$ rebalances classes ($\alpha = 0.25$ for positives in RetinaNet, which pairs with $\gamma = 2$). $\gamma = 0$, `alpha=None` recovers BCE. Side effect: focal loss tends to give better-calibrated probabilities than CE because it penalizes overconfidence.""",
        "links": [{"label": "Focal Loss (arXiv 1708.02002)", "url": "https://arxiv.org/abs/1708.02002"}],
    },
    {
        "id": "dl-infonce",
        "type": "code",
        "track": "dl",
        "concept": "Losses",
        "title": "Symmetric InfoNCE (CLIP-style) loss",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement the symmetric InfoNCE loss for a batch of `N` positive pairs.

`info_nce(z1, z2, tau=0.1) -> float`

- `z1`, `z2`: `(N, D)`; row `i` of `z1` and row `i` of `z2` are a positive pair; all other rows are negatives.
- L2-normalize each row, logits $S = \hat z_1\hat z_2^\top/\tau$ (`(N, N)`).
- Loss $= \tfrac12\big[\mathrm{CE}(S, \text{diag}) + \mathrm{CE}(S^\top, \text{diag})\big]$, each CE averaged over rows, where "diag" means the target for row $i$ is column $i$.
- Must be stable for $\tau$ as small as $10^{-3}$.

**Example**
```
info_nce(np.eye(3), np.eye(3), 0.1)       -> log(1 + 2e^{-10}) ≈ 9.0796e-05
info_nce(np.ones((4, 2)), np.ones((4, 2))) -> log 4   (all pairs identical)
```""",
        "starter": "def info_nce(z1, z2, tau=0.1):\n    import numpy as np\n    pass\n",
        "solution": '''def info_nce(z1, z2, tau=0.1):
    import numpy as np
    a = z1 / np.linalg.norm(z1, axis=1, keepdims=True)
    b = z2 / np.linalg.norm(z2, axis=1, keepdims=True)
    S = a @ b.T / tau
    def ce_diag(L):
        m = L.max(axis=1, keepdims=True)
        lse = (m + np.log(np.exp(L - m).sum(axis=1, keepdims=True)))[:, 0]
        return float(np.mean(lse - np.diag(L)))
    return 0.5 * (ce_diag(S) + ce_diag(S.T))
''',
        "setup": '''
def _nce_ref(z1, z2, tau):
    a = z1 / np.sqrt((z1 ** 2).sum(1, keepdims=True)); b = z2 / np.sqrt((z2 ** 2).sum(1, keepdims=True))
    S = a @ b.T / tau
    l1 = np.mean([np.log(np.sum(np.exp(S[i]))) - S[i, i] for i in range(len(S))])
    l2 = np.mean([np.log(np.sum(np.exp(S[:, i]))) - S[i, i] for i in range(len(S))])
    return 0.5 * (l1 + l2)
''',
        "tests": [
            {"call": "info_nce(np.eye(3), np.eye(3), 0.1)", "expect": "9.079573746725622e-05", "tol": 1e-10},
            {"call": "info_nce(np.ones((4, 2)), np.ones((4, 2)))", "expect": "np.log(4.)"},
            {"call": "info_nce(np.eye(3), np.eye(3), 1e-3)", "check": "np.isfinite(out) and abs(out) < 1e-12", "hidden": True},
            {"call": "info_nce(3 * np.random.default_rng(0).standard_normal((6, 4)), np.random.default_rng(1).standard_normal((6, 4)), 0.5)",
             "expect": "_nce_ref(np.random.default_rng(0).standard_normal((6, 4)), np.random.default_rng(1).standard_normal((6, 4)), 0.5)", "tol": 1e-9, "hidden": True},
            {"call": "info_nce(np.array([[1., 0.], [0., 1.], [1., 1.]]), np.array([[2., 0.], [1., 3.], [0., 1.]]), 0.2)",
             "expect": "_nce_ref(np.array([[1., 0.], [0., 1.], [1., 1.]]), np.array([[2., 0.], [1., 3.], [0., 1.]]), 0.2)", "tol": 1e-9, "hidden": True},
        ],
        "answer": r"""Normalize, form the $N\times N$ cosine-similarity matrix scaled by $1/\tau$, and apply a row-wise softmax CE with diagonal targets in both directions (z1→z2 and z2→z1); use log-sum-exp because $1/\tau = 1000$ gives logits of 1000.

Interview points: InfoNCE is a lower bound on mutual information, $I(z_1;z_2) \ge \log N - \mathcal L$, so the bound saturates at $\log N$: bigger batches = more negatives = tighter bound (SimCLR's large batches, MoCo's queue). $\tau$ controls how hard negatives are weighted: small $\tau$ focuses the gradient on the most similar negatives (CLIP learns $\tau$, clipped so $1/\tau \le 100$). Normalization makes it a cosine loss and prevents trivial norm growth. Cost $O(N^2D)$; in distributed training the embeddings are all-gathered so every device sees all negatives.""",
        "links": [{"label": "CPC / InfoNCE (arXiv 1807.03748)", "url": "https://arxiv.org/abs/1807.03748"},
                  {"label": "CLIP (arXiv 2103.00020)", "url": "https://arxiv.org/abs/2103.00020"}],
    },
    # ------------------------------------------------------------------ Optimizers: Newton-Schulz
    {
        "id": "dl-newton-schulz-muon",
        "type": "code",
        "track": "dl",
        "concept": "Muon",
        "title": "Newton-Schulz orthogonalization (Muon-style)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement the quintic Newton-Schulz iteration that approximately maps a matrix $G = U\Sigma V^\top$ to $UV^\top$.

`newton_schulz(G, steps=5, coeffs=(3.4445, -4.7750, 2.0315), eps=1e-7) -> X`

1. $X = G / (\lVert G\rVert_F + \epsilon)$ (so all singular values are $\le 1$)
2. If `G` has more rows than columns, work on $X^\top$ (so $XX^\top$ is the smaller Gram matrix), and transpose back at the end.
3. Repeat `steps` times: $A = XX^\top$, $X \leftarrow aX + (bA + cA^2)X$
4. Return `X` with the shape of `G`.

Each step maps every singular value $\sigma \mapsto a\sigma + b\sigma^3 + c\sigma^5$ while keeping $U, V$.

**Checks**: with Muon's default coefficients and 5 steps the singular values land roughly in $[0.7, 1.2]$; with the classical coefficients `(15/8, -10/8, 3/8)` and ~20 steps, `X` converges to $UV^\top$ for a well-conditioned `G`.""",
        "starter": "def newton_schulz(G, steps=5, coeffs=(3.4445, -4.7750, 2.0315), eps=1e-7):\n    import numpy as np\n    pass\n",
        "solution": '''def newton_schulz(G, steps=5, coeffs=(3.4445, -4.7750, 2.0315), eps=1e-7):
    import numpy as np
    a, b, c = coeffs
    X = G / (np.linalg.norm(G) + eps)
    tall = G.shape[0] > G.shape[1]
    if tall:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    return X.T if tall else X
''',
        "setup": '''
def _polar(G):
    U, S, Vt = np.linalg.svd(G, full_matrices=False)
    return U @ Vt

def _sv(X):
    return np.linalg.svd(X, compute_uv=False)
''',
        "tests": [
            {"call": "[newton_schulz(np.ones((6, 3))).shape, newton_schulz(np.ones((3, 6))).shape]", "expect": "[(6, 3), (3, 6)]"},
            {"call": "_sv(newton_schulz(np.random.default_rng(0).standard_normal((8, 16))))", "check": "out.min() > 0.6 and out.max() < 1.25"},
            {"call": "newton_schulz(np.random.default_rng(1).standard_normal((5, 5)), 25, (1.875, -1.25, 0.375))", "expect": "_polar(np.random.default_rng(1).standard_normal((5, 5)))", "tol": 1e-8, "hidden": True},
            {"call": "newton_schulz(np.random.default_rng(1).standard_normal((7, 4)), 25, (1.875, -1.25, 0.375))", "check": "np.allclose(out.T @ out, np.eye(4), atol=1e-8) and np.allclose(out, _polar(np.random.default_rng(1).standard_normal((7, 4))), atol=1e-8)", "hidden": True},
            {"call": "_sv(newton_schulz(np.random.default_rng(2).standard_normal((64, 16))))", "check": "out.min() > 0.6 and out.max() < 1.25", "hidden": True},
            {"call": "newton_schulz(np.zeros((3, 4)))", "check": "np.all(np.isfinite(out)) and not out.any()", "hidden": True},
        ],
        "answer": r"""An odd matrix polynomial acts on singular values only: $(XX^\top)^kX = U\Sigma^{2k+1}V^\top$. After Frobenius normalization $\sigma\in(0,1]$, and iterating $p(\sigma)$ pushes all of them toward 1, giving $\approx UV^\top$ (the polar factor, i.e. the orthogonalized matrix).

The classical quintic $p(\sigma) = (15\sigma - 10\sigma^3 + 3\sigma^5)/8$ has $p(1)=1$, $p'(1)=p''(1)=0$, so it converges fast near 1 but small $\sigma$ grow only by 1.875× per step. Muon's tuned $(3.4445, -4.7750, 2.0315)$ maximizes the slope at 0 (3.44×) so tiny singular values reach $O(1)$ in 5 steps, at the price of not converging exactly (the fixed band ~[0.7, 1.2] is fine for an optimizer update). Transposing to use the smaller Gram matrix makes cost $O(mn\min(m,n))$ per step; everything is matmuls, so it runs in bf16 on tensor cores, unlike an SVD.""",
        "links": [{"label": "Muon (Keller Jordan blog)", "url": "https://kellerjordan.github.io/posts/muon/"}],
    },
    # ================================================================== recall / math / intuition
    {
        "id": "dl-vanishing-exploding",
        "type": "recall",
        "track": "dl",
        "concept": "Backprop",
        "title": "Vanishing and exploding gradients",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Why do gradients vanish or explode in deep plain networks and in RNNs? State the quantitative condition, then list the standard fixes and say which half of the problem (vanishing or exploding) each one addresses.""",
        "answer": r"""Backprop multiplies layer Jacobians: $\frac{\partial L}{\partial h_0} = J_1^\top\cdots J_L^\top\,\frac{\partial L}{\partial h_L}$ with $J_l = \mathrm{diag}(\phi'(a_l))W_l$. The norm behaves like a product of per-layer gains, so if typical singular values of $J_l$ are below 1 the gradient shrinks exponentially in depth, above 1 it grows exponentially. Sigmoid has $\phi' \le 1/4$, so stacks of sigmoids vanish unless weights are large. In an RNN the *same* $W_h$ is applied $T$ times: with $\gamma$ bounding $|\phi'|$, largest singular value of $W_h$ $<1/\gamma$ is sufficient for vanishing and $>1/\gamma$ is necessary for exploding (Pascanu et al. 2013; $\gamma=1$ for tanh, $1/4$ for sigmoid).

Fixes: variance-preserving init (Xavier/He, orthogonal) sets the gain ≈1 at init (both); non-saturating activations (ReLU family) avoid $\phi'\to0$ (vanishing); normalization layers keep activation scales controlled during training (both); residual connections add an identity path, Jacobian $I + \partial F/\partial x$ (vanishing); LSTM/GRU gating gives an additive cell path scaled by forget gates (vanishing); gradient clipping caps the norm (exploding only); LR warmup avoids early blow-ups (exploding).""",
        "key_points": [
            "gradient is a product of layer Jacobians diag(phi') W, so it scales exponentially with depth",
            "singular values / gain below 1 vanish, above 1 explode; RNNs reuse the same W_h, so its largest singular value (vs 1/max|phi'|) decides",
            "saturating activations like sigmoid (derivative at most 1/4) cause vanishing",
            "residual connections, gating (LSTM) and careful init fix vanishing; ReLU-type activations avoid saturation",
            "gradient clipping fixes exploding only, not vanishing",
        ],
        "links": [{"label": "Pascanu et al. 2013 (arXiv 1211.5063)", "url": "https://arxiv.org/abs/1211.5063"}],
    },
    {
        "id": "dl-residual-jacobian",
        "type": "math",
        "track": "dl",
        "concept": "Backprop",
        "title": "Residual stack Jacobian and signal growth",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""For $x_{l+1} = x_l + F_l(x_l)$ stacked $L$ times, write $\partial x_L/\partial x_0$ and expand it. What does this imply for gradient flow compared with a plain stack, and what is the "ensemble of paths" view? What happens to the forward activation variance with depth, and how do modern nets keep it bounded?""",
        "answer": r"""With $J_l = \partial F_l/\partial x_l$:
$$\frac{\partial x_L}{\partial x_0} = \prod_{l}(I + J_l) = I + \sum_l J_l + \sum_{i<j} J_jJ_i + \dots + J_{L-1}\cdots J_0.$$
The gradient to $x_0$ always contains $\partial L/\partial x_L$ itself through the $I$ term, so even if every $J_l$ is small it cannot vanish; a plain stack has only the last, fully multiplied term. The expansion has $2^L$ terms, one per subset of blocks: a ResNet behaves like an ensemble of paths of different lengths, and most gradient comes from relatively short ones (Veit et al. 2016: deleting a single block of a trained ResNet barely hurts, unlike a plain net).

Forward: if branch outputs are roughly uncorrelated with the stream, $\mathrm{Var}(x_L) = \mathrm{Var}(x_0) + \sum_l \mathrm{Var}(F_l)$. With pre-norm branches each adds $\Theta(1)$, so variance grows linearly in $L$; without normalization in the branch, $\mathrm{Var}(F_l)\propto\mathrm{Var}(x_l)$ and growth is geometric. Fixes: scale or zero-init the last layer of each branch (zero-init BN $\gamma$, Fixup, ReZero, GPT-2's $1/\sqrt{2L}$ on residual output projections), a final norm before the head, and pre-LN placement.""",
        "key_points": [
            "Jacobian is the product of (I + J_l), which expands into a sum over 2^L paths",
            "the identity term passes the output gradient straight to x_0, so it cannot vanish (plain nets have only the product term)",
            "ensemble-of-paths view: effective contributions come mostly from short paths; removing one block barely hurts",
            "forward variance adds across blocks (grows ~linearly in L with pre-norm, geometrically without normalization)",
            "kept bounded by down-scaling or zero-initializing residual branches (e.g. 1/sqrt(2L), zero-init gamma) and a final norm",
        ],
        "links": [{"label": "ResNet (arXiv 1512.03385)", "url": "https://arxiv.org/abs/1512.03385"},
                  {"label": "Veit et al. 2016 (arXiv 1605.06431)", "url": "https://arxiv.org/abs/1605.06431"}],
    },
    {
        "id": "dl-bn-vs-ln",
        "type": "recall",
        "track": "dl",
        "concept": "Normalization",
        "title": "BatchNorm vs LayerNorm vs RMSNorm",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Compare BatchNorm and LayerNorm: which axes they normalize over, and how they behave at train vs inference time. Why do transformers use LayerNorm or RMSNorm instead of BatchNorm? What does RMSNorm drop, and why is that acceptable?""",
        "answer": r"""**BN**: per channel/feature, statistics over the batch (and spatial) axes. Training uses the current batch's mean/variance, inference uses running EMAs, so outputs depend on batch composition, there is a train/eval mismatch, and small or non-i.i.d. batches give noisy statistics. **LN**: per example (per token), statistics over the feature axis; identical computation at train and inference, no running state, no cross-example coupling.

Why not BN in transformers: (1) sequences are variable-length and padded, so batch statistics mix in padding and differ by position; (2) per-device micro-batches are small and token features are heavy-tailed, so batch statistics are noisy (BN in transformers was found unstable, e.g. PowerNorm, Shen et al. 2020); (3) autoregressive decoding runs with batch 1 and a KV cache, so batch statistics don't exist at inference; (4) statistics over the batch × time axis leak information across sequences and from future tokens, which breaks the causal training objective.

**RMSNorm** drops mean-centering and the bias: $y = g\odot x/\sqrt{\overline{x^2}+\epsilon}$. It keeps re-scaling invariance (which is what stabilizes training) and was found to match LN quality while saving a reduction and parameters; standard in LLaMA-family models.""",
        "key_points": [
            "BN normalizes each feature over the batch (and spatial) axes; LN normalizes each example/token over its features",
            "BN uses batch stats in training and running averages at inference (train/eval mismatch, batch-size dependence); LN is identical in both",
            "transformers: variable length/padding, small noisy batches, batch-1 autoregressive inference make batch statistics unsuitable",
            "batch statistics over tokens leak information across sequences/future positions, breaking causality",
            "RMSNorm removes mean subtraction and bias, keeps rescaling invariance, cheaper with similar quality",
        ],
        "links": [{"label": "LayerNorm (arXiv 1607.06450)", "url": "https://arxiv.org/abs/1607.06450"},
                  {"label": "RMSNorm (arXiv 1910.07467)", "url": "https://arxiv.org/abs/1910.07467"}],
    },
    {
        "id": "dl-why-bn-works",
        "type": "recall",
        "track": "dl",
        "concept": "Normalization",
        "title": "Why does BatchNorm help optimization?",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""The original BatchNorm paper credits "reducing internal covariate shift." What does later evidence say about *why* BN helps optimization? Give at least two mechanisms and one important failure mode.""",
        "answer": r"""Santurkar et al. (2018) showed internal covariate shift is not the story: injecting random, time-varying noise after BN layers (re-creating distribution shift) still trains about as well, and BN does not measurably reduce ICS. What BN does do:

1. **Smoother landscape**: it improves the Lipschitzness of the loss and of its gradients ($\beta$-smoothness) along the training trajectory, so gradients are more predictive and larger learning rates are stable.
2. **Scale invariance → automatic effective-LR control**: for weights feeding BN, $L(cw) = L(w)$, so $\nabla L \perp w$ and $\lVert\nabla L\rVert \propto 1/\lVert w\rVert$. The effective step on the direction of $w$ is $\eta/\lVert w\rVert^2$; norm growth self-stabilizes, and weight decay sets the effective LR.
3. **Conditioning**: keeps each layer's pre-activations near zero mean/unit variance, so nonlinearities stay in their useful range and per-layer scales are decoupled.
4. **Regularization** from batch-dependent noise.

Failure modes: small or non-i.i.d. batches (detection, segmentation, per-device batch 1-2) give bad statistics → GroupNorm/SyncBN; train/eval mismatch; cross-sample information leakage (contrastive learning can "cheat", hence MoCo's shuffled BN); awkward for RNNs and autoregressive models. Also, deep BN nets *without* skip connections have exploding gradients at initialization (Yang et al. 2019).""",
        "key_points": [
            "Santurkar et al.: BN does not really reduce internal covariate shift; adding noise after BN still trains well",
            "BN smooths the loss landscape (better Lipschitzness/smoothness of loss and gradients), enabling larger learning rates",
            "scale invariance: gradient orthogonal to w and proportional to 1/||w||, giving an effective LR of eta/||w||^2",
            "batch noise gives a regularization effect",
            "failure mode: small or non-iid batches / train-eval mismatch / cross-sample leakage",
        ],
        "links": [{"label": "Santurkar et al. 2018 (arXiv 1805.11604)", "url": "https://arxiv.org/abs/1805.11604"},
                  {"label": "BatchNorm (arXiv 1502.03167)", "url": "https://arxiv.org/abs/1502.03167"}],
    },
    {
        "id": "dl-norm-jacobian",
        "type": "math",
        "track": "dl",
        "concept": "Normalization",
        "title": "Jacobian of RMSNorm and LayerNorm: null space and consequences",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://d2l.ai/chapter_transformers/transformer-block.html",
        "prompt": r"""(a) For RMSNorm with $\epsilon = 0$ and no gain, $y = \sqrt d\,x/\lVert x\rVert_2$ for $x\in\mathbb R^d$, derive the Jacobian $\partial y/\partial x$, its null space and its eigenvalues.

(b) State the same for LayerNorm without affine parameters. What is its null space and rank?

(c) Use the result to explain: how the gradient reaching $x$ depends on $\lVert x\rVert$; why weights feeding a normalization layer have an effective learning rate $\eta/\lVert w\rVert^2$; and what weight normalization, $w = g\,v/\lVert v\rVert$, does to the gradient with respect to $v$.""",
        "answer": r"""(a) $\partial(x/\lVert x\rVert)/\partial x = I/\lVert x\rVert - xx^\top/\lVert x\rVert^3$, so
$$J = \frac{\sqrt d}{\lVert x\rVert}\big(I - \hat x\hat x^\top\big),\qquad \hat x = x/\lVert x\rVert.$$
$J$ is symmetric, $Jx = 0$ (differentiate $y(cx) = y(x)$ in $c$: radial perturbations do nothing), and on $x^\perp$ it is $\sqrt d/\lVert x\rVert = 1/\mathrm{rms}(x)$ times the identity: eigenvalues $1/\mathrm{rms}(x)$ (multiplicity $d-1$) and $0$ (along $x$). Backward: $dx = J\,dy = (dy - \hat x(\hat x^\top dy))/\mathrm{rms}(x)$. With $\epsilon>0$ the radial eigenvalue is small but nonzero.

(b) LayerNorm $= $ center with $P = I - \tfrac1d\mathbf 1\mathbf 1^\top$, then RMS-normalize: $J = \frac1\sigma\big(I - \tfrac1d\mathbf 1\mathbf 1^\top - \tfrac1d yy^\top\big)$. Null space $\mathrm{span}\{\mathbf 1, x\}$ (shift and scale invariance), rank $d-2$, nonzero eigenvalues $1/\sigma$.

(c) **Gradient size $\propto 1/\mathrm{rms}(x)$**, with the radial part removed. In a pre-norm residual stream whose norm grows with depth, each block's normalized input sees ever smaller gradients and contributes relatively less, which is one reason deep pre-LN layers drift toward identity. **Scale-invariant weights**: if $L(w) = L(w/\lVert w\rVert)$ (a linear layer followed by BN/LN), the same algebra gives $\nabla L\perp w$ and $\lVert\nabla L\rVert\propto 1/\lVert w\rVert$; a step of size $\eta\lVert\nabla L\rVert$ rotates $w$ by $\approx\eta\lVert\nabla L(\hat w)\rVert/\lVert w\rVert^2$, hence the effective LR $\eta/\lVert w\rVert^2$, norm growth without weight decay and the WD equilibrium. **Weight norm** (Salimans & Kingma 2016): $\nabla_v L = \frac{g}{\lVert v\rVert}(I - \hat v\hat v^\top)\nabla_w L$ and $\nabla_g L = \hat v^\top\nabla_w L$: it projects the gradient off the current direction and scales it by $g/\lVert v\rVert$, so length (learned by $g$) and direction are decoupled, with the same self-stabilizing norm growth of $v$.""",
        "key_points": [
            "RMSNorm Jacobian is (sqrt(d)/||x||)(I - x_hat x_hat^T): a symmetric projection scaled by 1/rms(x)",
            "J x = 0: the radial direction is the null space (scale invariance); the other d-1 eigenvalues equal 1/rms(x)",
            "LayerNorm Jacobian (1/sigma)(I - 11^T/d - y y^T/d) has null space span{1, x} and rank d-2",
            "gradients through a norm are orthogonal to x and shrink as 1/||x||, e.g. along a growing pre-norm residual stream",
            "for weights feeding a norm: grad orthogonal to w with norm ~1/||w||, effective LR eta/||w||^2; weight norm's grad_v = (g/||v||)(I - v_hat v_hat^T) grad_w is the same projection",
        ],
        "links": [{"label": "d2l: the transformer block (exercises)", "url": "https://d2l.ai/chapter_transformers/transformer-block.html"},
                  {"label": "Weight Normalization (arXiv 1602.07868)", "url": "https://arxiv.org/abs/1602.07868"}],
    },
    {
        "id": "dl-he-init-derivation",
        "type": "math",
        "track": "dl",
        "concept": "Init & parametrization",
        "title": "Derive He initialization",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Derive the weight variance for He (Kaiming) initialization of a ReLU MLP from the requirement that pre-activation variance stays constant across layers. Then state what Xavier/Glorot initialization assumes and how the backward-pass condition differs.""",
        "answer": r"""Layer $l$: $a^l = W^l h^{l-1}$, $h^{l-1} = \mathrm{ReLU}(a^{l-1})$, weights i.i.d. zero-mean with variance $\sigma^2$, independent of $h$. For one unit:
$$\mathrm{Var}(a^l_i) = \sum_{j=1}^{n_{l-1}}\mathrm{Var}(W_{ij}h_j) = n_{l-1}\,\sigma^2\,\mathbb E[h_j^2].$$
Use $\mathbb E[h^2]$, not $\mathrm{Var}(h)$: ReLU outputs are not zero-mean. If $a^{l-1}$ is symmetric around 0, $\mathbb E[\mathrm{ReLU}(a)^2] = \tfrac12\mathrm{Var}(a^{l-1})$. Hence $\mathrm{Var}(a^l) = \tfrac12 n_{l-1}\sigma^2\,\mathrm{Var}(a^{l-1})$, and preservation requires $\sigma^2 = 2/n_{\text{in}}$ (std $\sqrt{2/\text{fan\_in}}$).

Backward: $\delta^{l-1} = \phi'(a^{l-1})\odot W^{l\top}\delta^l$ gives $\mathrm{Var}(\delta^{l-1}) = \tfrac12 n_l\sigma^2\mathrm{Var}(\delta^l)$, so $\sigma^2 = 2/n_{\text{out}}$ (fan-out mode). Either choice suffices: the other ratio telescopes to $n_0/n_L$, a constant independent of depth.

Xavier assumes a linear/tanh regime ($\phi'(0) = 1$, no factor ½): forward needs $1/n_{in}$, backward $1/n_{out}$, compromise $\sigma^2 = 2/(n_{in}+n_{out})$; uniform bound $\sqrt{6/(n_{in}+n_{out})}$ since $\mathrm{Var}\,U(-a,a) = a^2/3$. These only fix second moments at init, not the full Jacobian spectrum (dynamical isometry needs orthogonal init).""",
        "key_points": [
            "Var(a^l) = n_in * Var(w) * E[h^2] (sum of independent products)",
            "for ReLU with symmetric zero-mean input, E[h^2] = Var(a^{l-1}) / 2",
            "preserving variance gives Var(w) = 2 / fan_in",
            "backward pass gives 2 / fan_out; either works since the mismatch does not compound with depth",
            "Xavier assumes linear/tanh (no 1/2 factor): Var(w) = 2 / (fan_in + fan_out) as a forward/backward compromise",
        ],
        "links": [{"label": "He et al. 2015 (arXiv 1502.01852)", "url": "https://arxiv.org/abs/1502.01852"}],
    },
    {
        "id": "dl-residual-branch-scaling",
        "type": "math",
        "track": "dl",
        "concept": "Init & parametrization",
        "title": "Residual-branch init scaling: 1/sqrt(2L), ReZero, Fixup",
        "difficulty": "hard",
        "priority": 3,
        "source": "https://d2l.ai/chapter_transformers/transformer-block.html",
        "prompt": r"""(a) A pre-norm transformer has $L$ blocks, i.e. $N = 2L$ residual sublayers $x \leftarrow x + f_m(\mathrm{Norm}(x))$. At init each branch output has per-coordinate variance $s^2$ (independent of the stream's scale, because of the norm) and is roughly uncorrelated with the stream. Find the stream variance after all sublayers, and the factor on each branch's output projection that makes it depth-independent. Relate this to GPT-2's $0.02/\sqrt{2L}$.

(b) In a residual network **without** normalization and with He-initialized branches, how does the forward variance grow with depth? How do zero-initialized residual gates (ReZero/SkipInit) or zero-initializing the last layer of each branch fix it, and what does BatchNorm in the branch do implicitly?

(c) Fixup scales the $m$ weight layers inside each of the $L$ branches by $L^{-1/(2m-2)}$ and zero-initializes the last one. Derive this exponent from the requirement that one SGD step changes the network output by $\Theta(\eta)$, independently of $L$.""",
        "answer": r"""(a) $\mathrm{Var}(x_N) = \mathrm{Var}(x_0) + N s^2$: linear growth in depth. Multiplying each output projection ($W_O$, $W_2$) by $c$ scales each branch's variance by $c^2$; $c = 1/\sqrt N = 1/\sqrt{2L}$ makes the total added variance $s^2$. GPT-2: "scale the weights of residual layers at initialization by $1/\sqrt N$", implemented as std $0.02/\sqrt{2L}$ on the residual output projections. Without it the final-layer RMS grows like $\sqrt L$; the final norm hides this in the forward pass, but every layer's relative contribution, and the gradient through each norm ($\propto 1/\mathrm{rms}$), shrink with depth.

(b) Unnormalized branch: $\mathrm{Var}(F(x)) \approx a\,\mathrm{Var}(x)$ with $a\approx1$ under He init, so $\mathrm{Var}(x_{l+1}) = (1+a)\mathrm{Var}(x_l)$: geometric growth, $\sim 2^L$. A scalar gate $x + \alpha F(x)$ with $\alpha = 0$ (ReZero, SkipInit), or zero init of the last layer of each branch (or of its last BN $\gamma$), makes every block exactly the identity at init: input-output Jacobian $= I$ (dynamical isometry) and constant variance, and the branches switch on as training moves $\alpha$ or the last layer. BatchNorm inside the branch does this implicitly: the branch output is $O(1)$ while the skip path carries variance $\sim l$, so block $l$ is downweighted by $\sim1/\sqrt l$ and deep BN-ResNets start close to the identity (De & Smith 2020).

(c) Branch $F = W_m\phi(\cdots\phi(W_1x))$ with weights scaled by $s$ and $W_m = 0$. At init only $W_m$ gets a gradient (the others are multiplied by $W_m = 0$): $\Delta W_m = -\eta\,\delta\,h_{m-1}^\top$, which changes the branch output by $-\eta\,\delta\,\lVert h_{m-1}\rVert^2$. With He scaling otherwise, $\lVert h_{m-1}\rVert^2 \propto s^{2(m-1)}$. Summed over $L$ branches the output moves by $\Theta(L\,\eta\,s^{2(m-1)})$. Setting this to $\Theta(\eta)$ gives $s^{2m-2} = 1/L$, i.e. $s = L^{-1/(2m-2)}$ ($L^{-1/2}$ for two-layer basic blocks). With scalar multipliers and biases added, Fixup trains 10,000-layer ResNets without normalization. Related: DeepNorm (post-LN with an up-weighted skip and down-scaled branch init) reaches 1,000-layer transformers; depth-μP uses $1/\sqrt L$ branch multipliers.""",
        "key_points": [
            "pre-norm stream variance is Var(x_0) + N s^2, growing linearly with the N = 2L sublayers",
            "scaling each residual output projection by 1/sqrt(2L) (GPT-2: std 0.02/sqrt(2L)) makes the added variance depth-independent",
            "without normalization the variance compounds geometrically ((1+a)^L); BN in the branch implicitly downweights block l by ~1/sqrt(l)",
            "ReZero/SkipInit (zero-init gate) or zero-init of each branch's last layer makes every block the identity at init (Jacobian = I)",
            "Fixup: output change per SGD step ~ L * eta * s^(2(m-1)), so s = L^(-1/(2m-2)) with the last branch layer zero-initialized",
        ],
        "links": [{"label": "Fixup (arXiv 1901.09321)", "url": "https://arxiv.org/abs/1901.09321"},
                  {"label": "ReZero (arXiv 2003.04887)", "url": "https://arxiv.org/abs/2003.04887"},
                  {"label": "SkipInit / BN biases to identity (arXiv 2002.10444)", "url": "https://arxiv.org/abs/2002.10444"},
                  {"label": "d2l: the transformer block (exercises)", "url": "https://d2l.ai/chapter_transformers/transformer-block.html"}],
    },
    {
        "id": "dl-zero-init-symmetry",
        "type": "recall",
        "track": "dl",
        "concept": "Init & parametrization",
        "title": "Why not initialize all weights to zero? Symmetry breaking",
        "difficulty": "easy",
        "priority": 2,
        "source": "https://huyenchip.com/ml-interviews-book/contents/8.3-training-neural-networks.html",
        "prompt": r"""Why not initialize every weight of an MLP to zero? Say exactly what gradient descent does with (i) all-zero weights and biases in a tanh or ReLU network, and (ii) all weights set to the same nonzero constant. Which parameters *can* safely start at zero, and why does a zero-initialized layer sometimes still learn?""",
        "answer": r"""**Symmetry.** Two hidden units with identical incoming and outgoing weights compute the same function and receive identical gradients, so every gradient step keeps them identical. Permutation symmetry makes "all units equal" a fixed point of GD: the layer behaves like a single unit, whatever its width.

(i) **All zeros, tanh or ReLU**: pre-activations are 0, so $h = \tanh(0) = \mathrm{ReLU}(0) = 0$. The gradient of the outgoing weights is $\delta h^\top = 0$, and the signal sent back to the hidden layer is $V^\top\delta = 0$ because $V = 0$. Only the output bias gets a gradient, at every step: the network learns a constant. (With sigmoid, $h = 0.5$, so the output weights do move, but all hidden units stay clones.)

(ii) **Same nonzero constant**: training proceeds, but the hidden units remain exact copies forever (rank-1 layer). SGD noise does not break the tie, because each unit sees the same minibatch gradient; only per-unit randomness (random init, dropout masks) does.

**Fix**: random init breaks the symmetry, scaled to preserve signal (He/Xavier). **Safe zeros**: biases (the asymmetry comes from the weights); a single layer whose neighbours are random, because its gradient $\delta h^\top$ uses the random activations $h$ feeding it. Examples: the last layer of each residual branch (Fixup, zero-init BN $\gamma$), the classifier head, LoRA's $B$ matrix ($A$ random, $B = 0$, so the adapter starts as a no-op but $B$ gets gradients immediately). Two *consecutive* zero layers block each other: each one's gradient is multiplied by the other's zero weights.""",
        "key_points": [
            "units with identical weights get identical gradients, so GD preserves the symmetry and the layer acts like one unit",
            "all-zero tanh/ReLU net: hidden activations and backpropagated signals are zero, so only the output bias learns",
            "a constant nonzero init keeps hidden units as exact clones forever; SGD noise does not break the tie",
            "random (scaled) init breaks symmetry; biases can start at zero",
            "a single zero layer between random layers still learns (zero-init last residual layer, LoRA B = 0); two consecutive zero layers block each other's gradients",
        ],
        "links": [{"label": "d2l: numerical stability and init (exercises)", "url": "https://d2l.ai/chapter_multilayer-perceptrons/numerical-stability-and-init.html"}],
    },
    {
        "id": "dl-adam-vs-sgd",
        "type": "recall",
        "track": "dl",
        "concept": "Optimizers",
        "title": "Adam vs SGD: what Adam does, when each wins",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""What does Adam actually do per coordinate, compared with SGD with momentum? Why is Adam the default for transformers while well-tuned SGD+momentum matches or beats it on ResNets for image classification? What does Adam cost?""",
        "answer": r"""Adam divides a momentum estimate by the RMS of recent gradients per coordinate: $\Delta w = -\eta\,\hat m/(\sqrt{\hat v}+\epsilon)$. Each coordinate's step is ~$\eta$ regardless of its gradient scale; when gradients are consistent it is close to sign descent with momentum. It is invariant to diagonal rescaling of the gradient, so it acts as a cheap diagonal preconditioner.

Why it wins on transformers: (1) strong heterogeneity across parameter blocks (embeddings, Q/K, value/MLP, norm gains, output layer) in gradient scale and curvature; a single SGD LR is too large for some blocks and too small for others (Hessian block heterogeneity, Zhang et al. 2024); (2) heavy-tailed gradient noise in attention models, where normalization/clipping helps (Zhang et al. 2020); (3) heavy-tailed class imbalance in language: rare tokens' parameters get small, infrequent gradients that SGD barely moves while Adam rescales them (Kunstner et al. 2024); the gap persists even full-batch, so it is not mainly about noise (sign-descent-like behavior explains much of it).

CNNs: blocks are more homogeneous and SGD's implicit regularization often generalizes slightly better (Wilson et al. 2017). Costs: two extra fp32 states (8 bytes/param), sensitivity to $\epsilon$ and $\beta_2$ (spikes when $v$ lags a sudden gradient increase), and coupling with L2 regularization (use AdamW).""",
        "key_points": [
            "Adam normalizes each coordinate by the RMS of its recent gradients, making steps ~lr regardless of gradient scale (close to sign descent with momentum)",
            "transformers have heterogeneous gradient scales/curvature across parameter blocks, which one global SGD LR cannot handle",
            "heavy-tailed noise or class imbalance (rare tokens get small, infrequent gradients) favors adaptive normalization",
            "on CNNs SGD+momentum is competitive and often generalizes better",
            "cost: two extra optimizer states (m, v) per parameter, about 8 bytes/param in fp32",
        ],
    },
    {
        "id": "dl-adamw-vs-l2",
        "type": "recall",
        "track": "dl",
        "concept": "Optimizers",
        "title": "AdamW vs L2 regularization",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""For SGD, L2 regularization and weight decay are equivalent. Show why, explain why they are *not* equivalent for Adam, write both Adam updates, and say which one behaves better and why.""",
        "answer": r"""SGD with L2 penalty $\tfrac\lambda2\lVert w\rVert^2$: $w \leftarrow w - \eta(g + \lambda w) = (1-\eta\lambda)w - \eta g$, which is exactly multiplicative weight decay at rate $\eta\lambda$.

Adam + L2: $g' = g + \lambda w$ goes into the moments, $w \leftarrow w - \eta\,\hat m'/(\sqrt{\hat v'}+\epsilon)$. The decay term is divided by $\sqrt{\hat v'}$: weights with large or frequent gradients are barely decayed, weights with tiny gradients get decay inflated up to a full $\eta\,\mathrm{sign}(w)$ step, and decay strength is entangled with momentum and gradient statistics. It no longer corresponds to a uniform pull toward zero.

AdamW (Loshchilov & Hutter 2019): $w \leftarrow w - \eta\big(\hat m/(\sqrt{\hat v}+\epsilon) + \lambda w\big)$ (PyTorch: shrink by $1-\eta\lambda$, then the Adam step from $g$ alone). Every weight decays at the same relative rate, independent of its gradient history. Empirically better generalization, and the optimal $\lambda$ and $\eta$ become more separable in hyperparameter search. Since the shrink per step is $\eta\lambda$, the decay timescale is $\approx 1/(\eta\lambda)$ steps, so $\lambda$ interacts with the LR schedule and run length; for scale-invariant (normalized) weights it effectively sets the angular learning rate. Biases and norm gains are usually excluded.""",
        "key_points": [
            "SGD: w - lr*(g + lambda*w) = (1 - lr*lambda) w - lr*g, identical to weight decay",
            "Adam+L2: the lambda*w term is divided by sqrt(v), so heavily-updated weights get little decay and decay depends on gradient history",
            "AdamW applies decay directly to weights, outside the adaptive normalization: w <- w - lr*(adam_update + lambda*w)",
            "AdamW generalizes better and decouples the optimal lambda from the learning rate",
            "per-step shrink is lr*lambda, so decay strength follows the LR schedule (timescale ~1/(lr*lambda) steps)",
        ],
        "links": [{"label": "Decoupled Weight Decay (arXiv 1711.05101)", "url": "https://arxiv.org/abs/1711.05101"}],
    },
    {
        "id": "dl-adam-bias-correction",
        "type": "math",
        "track": "dl",
        "concept": "Optimizers",
        "title": "Derive Adam's bias correction",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Adam initializes $m_0 = v_0 = 0$ and uses $m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t$, $v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2$. Show that $m_t$ and $v_t$ are biased and derive the correction. With $\beta_1 = 0.9$, $\beta_2 = 0.999$, what would the *uncorrected* first step $m_1/\sqrt{v_1}$ be, and why is the $v$ bias the more dangerous one?""",
        "answer": r"""Unrolling, $m_t = (1-\beta_1)\sum_{i=1}^t\beta_1^{t-i}g_i$. If gradients are stationary with $\mathbb E[g_i] = \mathbb E[g]$:
$$\mathbb E[m_t] = \mathbb E[g](1-\beta_1)\sum_{i=1}^t\beta_1^{t-i} = \mathbb E[g]\,(1-\beta_1^t).$$
So $\hat m_t = m_t/(1-\beta_1^t)$ is unbiased; likewise $\mathbb E[v_t] = \mathbb E[g^2](1-\beta_2^t)$ and $\hat v_t = v_t/(1-\beta_2^t)$ (non-stationarity adds a small term that the EMA keeps small).

Uncorrected step 1: $m_1 = 0.1g$, $v_1 = 0.001g^2$, so $m_1/\sqrt{v_1} = 0.1/\sqrt{0.001}\cdot\mathrm{sign}(g) \approx 3.16\,\mathrm{sign}(g)$: about 3× too large. The $v$ bias is worse because it decays on a timescale $1/(1-\beta_2) = 1000$ steps ($1-\beta_2^t$ is only 0.63 at $t=1000$), while $m$'s bias is largely gone after a few tens of steps; an underestimated $v$ inflates updates for hundreds of steps. With correction the first update is exactly $\eta\,g/(|g|+\epsilon)\approx\eta\,\mathrm{sign}(g)$. The two corrections fold into a step-dependent LR $\eta_t = \eta\sqrt{1-\beta_2^t}/(1-\beta_1^t)$.""",
        "key_points": [
            "m_t = (1-beta1) * sum beta1^(t-i) g_i, so E[m_t] = (1 - beta1^t) E[g]",
            "correction: divide m by (1 - beta1^t) and v by (1 - beta2^t)",
            "uncorrected first step is 0.1/sqrt(0.001) ≈ 3.16 times sign(g), i.e. ~3x too large",
            "v's bias lasts ~1/(1-beta2) = 1000 steps vs ~10 for m, so the v bias is the dangerous one",
            "equivalent to a step-dependent LR lr*sqrt(1-beta2^t)/(1-beta1^t)",
        ],
    },
    {
        "id": "dl-momentum-noise",
        "type": "math",
        "track": "dl",
        "concept": "Optimizers",
        "title": "Does momentum reduce gradient noise? Velocity statistics and effective LR",
        "difficulty": "hard",
        "priority": 2,
        "source": "https://d2l.ai/chapter_optimization/momentum.html",
        "prompt": r"""Heavy-ball momentum in PyTorch form: $v_t = \beta v_{t-1} + g_t$, $x_{t+1} = x_t - \eta v_t$. Let $g_t = g + \xi_t$ with $g$ fixed and $\xi_t$ i.i.d. zero-mean with variance $\sigma^2$ per coordinate.

(a) Find the stationary mean and variance of $v_t$ and its noise-to-signal ratio relative to one raw gradient.
(b) Show that the EMA form $m_t = \beta m_{t-1} + (1-\beta)g_t$, $x_{t+1} = x_t - \alpha m_t$, gives the same trajectory when $\alpha = \eta/(1-\beta)$.
(c) Using (a) and (b), explain why with a small learning rate SGD with momentum behaves like plain SGD with LR $\eta/(1-\beta)$, and in which regime momentum genuinely helps.""",
        "answer": r"""(a) $v_t = \sum_{k\ge0}\beta^k g_{t-k}$, so $\mathbb E[v] = g/(1-\beta)$ and $\mathrm{Var}(v) = \sigma^2\sum_k\beta^{2k} = \sigma^2/(1-\beta^2)$. Noise-to-signal:
$$\frac{\sigma/\sqrt{1-\beta^2}}{g/(1-\beta)} = \frac{\sigma}{g}\sqrt{\frac{1-\beta}{1+\beta}},$$
i.e. $\times0.23$ for $\beta = 0.9$, like averaging $(1+\beta)/(1-\beta) = 19$ gradients.

(b) By induction $m_t = (1-\beta)v_t$ (both start at 0 and obey the same linear recursion), so $\alpha m_t = \eta v_t$ iff $\alpha = \eta/(1-\beta)$. The two forms differ only in how the LR is reported, which matters when the LR schedule changes.

(c) The velocity is cleaner, but the *iterate* is not: each gradient sample enters $v$ and is applied over the following steps with total weight $\eta\sum_k\beta^k = \eta/(1-\beta)$. If $\eta$ is small enough that $x$ barely moves over the $\sim1/(1-\beta)$-step memory ($\eta\lambda \ll 1-\beta$ for curvature $\lambda$), every gradient is evaluated at essentially the same point, and the trajectory matches SGD with LR $\eta/(1-\beta)$: the noise is spread over steps, not removed. That is the small-batch, noise-dominated regime, where momentum mainly rescales the LR. Momentum genuinely helps when training is **curvature-limited** (large batches, ill-conditioning): the stable range grows to $\eta\lambda < 2(1+\beta)$ and flat directions progress like $\eta/(1-\beta)$ while sharp ones are damped (heavy-ball acceleration, $\sqrt\kappa$ instead of $\kappa$ on quadratics). This is why momentum and preconditioning raise the critical batch size but do little at small batch (Zhang et al. 2019, noisy quadratic model).""",
        "key_points": [
            "stationary velocity has mean g/(1-beta) and variance sigma^2/(1-beta^2)",
            "noise-to-signal ratio shrinks by sqrt((1-beta)/(1+beta)), about 0.23 for beta = 0.9",
            "the EMA form m = (1-beta) v matches heavy ball when alpha = eta/(1-beta)",
            "each gradient's total displacement weight is eta/(1-beta), so at small LR momentum ≈ plain SGD with LR eta/(1-beta): noise is spread, not removed",
            "momentum helps in the curvature-limited (large-batch, ill-conditioned) regime: larger stable steps eta*lambda < 2(1+beta) and acceleration",
        ],
        "links": [{"label": "d2l: momentum (exercises)", "url": "https://d2l.ai/chapter_optimization/momentum.html"},
                  {"label": "Zhang et al. 2019, noisy quadratic model (arXiv 1907.04164)", "url": "https://arxiv.org/abs/1907.04164"}],
    },
    {
        "id": "dl-adamw-saturation-puzzle",
        "type": "puzzle",
        "track": "dl",
        "concept": "Optimizers",
        "title": "Where does an AdamW weight saturate?",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://d2l.ai/chapter_optimization/adam.html",
        "prompt": r"""A scalar weight trained with AdamW (PyTorch semantics, $w \leftarrow (1-\eta\lambda)\,w - \eta\,u_t$) receives a gradient of the same sign and magnitude at every step, so after bias correction the Adam direction is $u_t = 1$ every step (ignore $\epsilon$). With $\eta = 10^{-3}$ and $\lambda = 0.1$, starting from $w = 0$, what is $|w|$ in the limit of many steps?""",
        "final_answer": "10",
        "accept": ["10", "10.0", "-10", "1/lambda"],
        "answer_tol": 1e-6,
        "answer": r"""The fixed point of $w = (1-\eta\lambda)w - \eta$ is $w^* = -1/\lambda = -10$, so $|w|\to 10$. The path is $w_t = -\frac1\lambda\big(1-(1-\eta\lambda)^t\big)$: a time constant of $1/(\eta\lambda) = 10^4$ steps, so 63% of the way there after 10k steps.

Takeaways: Adam's normalized updates are bounded (about $\eta$ per step), so decoupled weight decay caps $|w|$ near $1/\lambda$ *independently of $\eta$*. The weight is an EMA of past update directions with timescale $\tau = 1/(\eta\lambda)$ steps (Wang & Aitchison 2024: keep $\tau$ a fixed fraction of training when scaling data or model size). With zero-mean, unit-variance update directions instead, the equilibrium RMS is $\sqrt{\eta/(2\lambda)}\approx0.07$, which links to the rotational-equilibrium view of weight decay.""",
        "links": [{"label": "d2l: Adam (exercise 5)", "url": "https://d2l.ai/chapter_optimization/adam.html"},
                  {"label": "Wang & Aitchison 2024 (arXiv 2405.13698)", "url": "https://arxiv.org/abs/2405.13698"}],
    },
    {
        "id": "dl-why-warmup",
        "type": "recall",
        "track": "dl",
        "concept": "Schedules & batch size",
        "title": "Why does learning-rate warmup help?",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Why does a learning-rate warmup help, especially for transformers trained with Adam? Give at least three distinct mechanisms.""",
        "answer": r"""1. **Unreliable adaptive statistics early.** In the first steps Adam's $v$ is estimated from a handful of gradients, so the adaptive LR $1/\sqrt{\hat v}$ has high variance (RAdam's analysis); with bias correction every coordinate moves $\approx\eta$ in the sign direction of a noisy gradient, an aggregate step that is huge relative to the init.
2. **High curvature at init / stability bound.** GD is stable only if $\eta \lesssim 2/\lambda_{\max}$. Networks often start in sharp regions; a small LR lets training move into flatter regions (sharpness drops), after which a large LR is stable. Warmup is a curriculum on sharpness rather than a fixed property (Gilmer et al. 2021; Kalra & Barkeshli 2024).
3. **Post-LN transformers.** With LayerNorm after the residual add, gradients near the output layers are large at init, and training diverges without warmup (Xiong et al. 2020); Pre-LN reduces, but does not eliminate, the need.
4. **Large-batch SGD.** The linear scaling rule ("one step with $k$× batch and $k$× LR ≈ $k$ small steps") breaks early when the gradient changes quickly; gradual warmup fixed this (Goyal et al. 2017).

Without warmup the symptoms are early loss spikes, irrecoverable divergence, dead units, or attention-logit growth / entropy collapse. Typical: a linear ramp over 0.1-1% of training, more for larger LR and batch.""",
        "key_points": [
            "Adam's second-moment estimate is noisy in early steps, so adaptive step sizes are unreliable/too large",
            "at init the loss is sharp; stability needs lr < ~2/lambda_max, and warmup lets sharpness decrease before the LR is large",
            "Post-LN transformers have large gradients near the output at init and diverge without warmup (Pre-LN reduces this)",
            "large-batch SGD with the linear scaling rule needs gradual warmup because gradients change fast early",
        ],
        "links": [{"label": "Xiong et al. 2020 (arXiv 2002.04745)", "url": "https://arxiv.org/abs/2002.04745"},
                  {"label": "RAdam (arXiv 1908.03265)", "url": "https://arxiv.org/abs/1908.03265"}],
    },
    {
        "id": "dl-batch-size-lr",
        "type": "recall",
        "track": "dl",
        "concept": "Schedules & batch size",
        "title": "Batch size vs LR: linear scaling for SGD, square-root scaling for Adam",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""How should the learning rate change when you scale the batch size? Derive the linear scaling rule for SGD and say when it breaks. Then explain why Adam needs roughly square-root scaling instead, with a one-line argument, and what else must change with it.""",
        "answer": r"""**Linear scaling (SGD)**: $k$ steps with batch $B$ at LR $\eta$ move the weights by $-\eta\sum_{i=1}^k g_i \approx -k\eta\,\nabla L$ if the gradient barely changes over those $k$ steps. One step with batch $kB$ and LR $k\eta$ gives the same expected displacement. SDE view: SGD's noise "temperature" scales as $\eta/B$, so keeping $\eta/B$ fixed keeps the dynamics (Goyal et al. 2017 trained ImageNet ResNet-50 at batch 8k this way).

**Where it breaks**:
1. *Early in training* the gradient changes quickly, so the "$k$ small steps ≈ one big step" assumption fails. Hence gradual warmup.
2. *Stability*: $k\eta$ eventually exceeds $\approx 2/\lambda_{\max}$.
3. *Beyond the critical batch size* $\approx B_{\text{noise}} = \mathrm{tr}(\Sigma)/\lVert G\rVert^2$ (McCandlish et al. 2018), noise is no longer the bottleneck and the optimal LR saturates: $\eta_{\text{opt}}(B)\approx\eta_{\max}/(1+B_{\text{noise}}/B)$. The pretraining track covers the critical batch size and its growth during training.

**Adam, square-root rule**: in the noise-dominated regime the second moment is mostly noise, $v\approx\sigma^2/B$. So Adam's step $\eta\,m/\sqrt v$ acts like SGD with effective LR $\eta\sqrt B/\sigma$. Making that effective LR linear in $B$ requires $\eta\propto\sqrt B$. Malladi et al. (2022) make this precise with SDE approximations. When $B\to\kappa B$: $\eta\to\sqrt\kappa\,\eta$, $1-\beta_{1,2}\to\kappa(1-\beta_{1,2})$ (so the EMA horizons stay fixed in samples), and $\epsilon\to\epsilon/\sqrt\kappa$. Like linear scaling, it fails beyond the critical batch.

**In practice**: re-sweep the LR after changing the batch, keep or lengthen warmup, and use layer-wise trust ratios (LARS for SGD, LAMB for Adam) for very large batches.""",
        "key_points": [
            "linear scaling rule: k steps at LR eta ≈ one step with k× batch and k× LR, if the gradient changes little over k steps (SGD noise temperature eta/B fixed)",
            "it breaks early in training (needs warmup), at the stability limit (~2/lambda_max), and above the critical batch ~B_noise where the optimal LR saturates",
            "for Adam, v ≈ sigma^2/B in the noise-dominated regime, so its effective SGD LR is eta*sqrt(B)/sigma; linear scaling of that requires eta ∝ sqrt(B)",
            "Malladi et al. square-root rule for B -> kappa*B: eta × sqrt(kappa), (1 - beta) × kappa, eps / sqrt(kappa)",
            "in practice: re-sweep the LR, keep warmup, and use LARS/LAMB layer-wise trust ratios for very large batches",
        ],
        "links": [{"label": "Goyal et al. 2017 (arXiv 1706.02677)", "url": "https://arxiv.org/abs/1706.02677"},
                  {"label": "McCandlish et al. 2018 (arXiv 1812.06162)", "url": "https://arxiv.org/abs/1812.06162"},
                  {"label": "Malladi et al. 2022 (arXiv 2205.10287)", "url": "https://arxiv.org/abs/2205.10287"}],
    },
    {
        "id": "dl-lr-schedules-wsd",
        "type": "recall",
        "track": "dl",
        "concept": "Schedules & batch size",
        "title": "Cosine vs WSD schedules; why the cooldown drop",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Compare cosine decay with warmup-stable-decay (WSD) for LLM pretraining. Why does the loss drop sharply when the LR is decayed at the end, and what practical advantage does WSD give for scaling-law studies and continued training?""",
        "answer": r"""**Cosine** decays from the peak to ~10% (or 0) over a horizon fixed in advance. Checkpoints taken mid-run are not annealed, so they underestimate what a model trained for that many tokens could reach, and extending the run means re-warming or a suboptimal tail. Each budget needs its own run (Chinchilla-style fits needed many runs).

**WSD** (MiniCPM, 2024): warmup → long constant LR → short decay (≈10-20% of steps, linear or 1−sqrt shape). It matches or beats cosine at the decay point. Since the stable phase is budget-agnostic, you can branch a cooldown from any stable checkpoint: one long run yields models at many token budgets (cheap scaling-law data), and you can keep training from the stable branch later.

**Why the drop**: at a high LR, stochastic gradients keep the iterate bouncing across the high-curvature directions of the loss ("valley walls"), at a noise floor whose height scales with $\eta$ (for SGD-like dynamics, the excess loss is roughly proportional to $\eta\cdot$noise). Progress *along* the low-curvature direction (the "river") happens during the high-LR phase. Decaying the LR shrinks the noise floor, the iterate settles into the valley bottom, and the loss falls quickly: the drop reveals progress already made rather than new learning. Related: linear decay to zero often beats cosine-to-10%.""",
        "key_points": [
            "cosine needs the total steps fixed in advance; mid-run checkpoints are not annealed",
            "WSD: warmup, constant LR, then a short final decay (about 10-20% of training)",
            "WSD lets you branch cooldowns from any stable checkpoint, giving many token budgets from one run and enabling continued training",
            "high LR keeps the iterate at a noise floor across high-curvature directions; decaying LR lowers that floor, hence the sudden loss drop",
        ],
        "links": [{"label": "MiniCPM (arXiv 2404.06395)", "url": "https://arxiv.org/abs/2404.06395"}],
    },
    {
        "id": "dl-bf16-swamping-math",
        "type": "math",
        "track": "dl",
        "concept": "Precision & memory",
        "title": "Numbers: bf16 update swamping, fp16 underflow",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""(a) A weight equal to 1.0 is stored in bf16 (7 explicit mantissa bits, round-to-nearest-even). An optimizer update of $-10^{-3}$ is added directly in bf16. What value is stored? What is the smallest update magnitude that changes the weight, for a decrease and for an increase?

(b) An fp16 gradient value is $2\times10^{-8}$. What happens to it, and what does a loss scale of $2^{16}$ do?""",
        "answer": r"""(a) bf16 spacing in $[1,2)$ is $2^{-7} = 0.0078125$; in $[0.5,1)$ it is $2^{-8} = 0.00390625$. $1 - 0.001 = 0.999$ lies between $0.99609375$ and $1.0$; the nearer is $1.0$, so the **update is lost**. A decrease changes the weight only if it exceeds half the spacing below 1: $|\Delta| > 2^{-9}\approx1.95\times10^{-3}$ (exactly $2^{-9}$ ties and rounds to even, i.e. 1.0). An increase must exceed $2^{-8}\approx3.9\times10^{-3}$. Typical LLM updates are $\sim10^{-4}$-$10^{-3}$ relative to the weight, so most would vanish: keep fp32 master weights (spacing $2^{-23}\approx1.2\times10^{-7}$ at 1.0), or use stochastic rounding / Kahan-compensated summation for pure-bf16 training.

(b) The smallest fp16 subnormal is $2^{-24}\approx5.96\times10^{-8}$. $2\times10^{-8}$ is below half of it ($2.98\times10^{-8}$), so it **underflows to 0**. Scaling the loss by $2^{16}=65536$ scales every gradient by the same factor (chain rule): $2\times10^{-8}\cdot65536\approx1.31\times10^{-3}$, a normal fp16 number. Gradients are unscaled in fp32 before the update. Risk: large gradients times $S$ can exceed 65504 → inf, so dynamic loss scaling skips that step and halves $S$.""",
        "key_points": [
            "bf16 spacing is 2^-7 just above 1 and 2^-8 just below 1",
            "1 - 0.001 rounds back to 1.0, so the update is lost (swamping)",
            "a decrease needs |update| > 2^-9 ≈ 0.00195; an increase needs > 2^-8 ≈ 0.0039",
            "fp16 smallest subnormal is 2^-24 ≈ 6e-8, so 2e-8 underflows to zero",
            "loss scale 2^16 makes it ≈1.3e-3 (representable); unscale in fp32 and handle overflow by skipping the step and lowering the scale",
        ],
    },
    {
        "id": "dl-invent-grad-checkpointing",
        "type": "intuition",
        "track": "dl",
        "concept": "Precision & memory",
        "title": "Invent gradient checkpointing",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""You train a network of $L$ identical layers. Storing every layer's activations for the backward pass (memory $O(L)$) does not fit, but you can afford about one extra forward pass of compute. Invent a scheme, give its memory and compute cost, and say what you would choose to store versus recompute in a transformer layer.""",
        "answer": r"""**Checkpointing / rematerialization** (Chen et al. 2016): keep only the activations at segment boundaries, every $k$ layers. In the backward pass, for each segment (last first) rerun its forward from the stored checkpoint to rebuild the internal activations, then backprop through it and free them.

Memory: $L/k$ checkpoints plus one segment's internals, $O(L/k + k)$, minimized at $k=\sqrt L$: $O(\sqrt L)$. Compute: each layer's forward runs twice, so cost goes from ~3 forward-equivalents (backward ≈ 2× forward) to ~4: **≈33% overhead**. Recursive checkpointing gets $O(\log L)$ memory for $O(L\log L)$ compute.

Transformers: the usual choice is to checkpoint each layer's input (the residual stream, $b\cdot s\cdot d$ per layer) and recompute the layer. Smarter: **selective recomputation** (Korthikanti et al. 2022): the attention scores/softmax/dropout-mask tensors are $O(b\cdot h\cdot s^2)$, large in memory but cheap in FLOPs, so recompute only those and store the matmul outputs, which are expensive to recompute. FlashAttention already does this inside the kernel: it never stores the $s\times s$ matrix and recomputes it in backward from the saved log-sum-exp. Combine with sequence/tensor parallelism and CPU offload as needed.""",
        "key_points": [
            "store activations only at checkpoints and recompute each segment's forward during backward",
            "segment length sqrt(L) gives O(sqrt(L)) activation memory",
            "compute overhead is about one extra forward, ~33% more (backward ≈ 2x forward)",
            "in transformers recompute cheap-but-large tensors (attention scores/softmax, O(s^2)) and keep expensive matmul outputs (selective recomputation)",
            "FlashAttention recomputes the attention matrix in backward instead of storing it",
        ],
        "links": [{"label": "Chen et al. 2016 (arXiv 1604.06174)", "url": "https://arxiv.org/abs/1604.06174"},
                  {"label": "Korthikanti et al. 2022 (arXiv 2205.05198)", "url": "https://arxiv.org/abs/2205.05198"}],
    },
    {
        "id": "dl-grokking",
        "type": "recall",
        "track": "dl",
        "concept": "Training dynamics",
        "title": "Grokking",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""What is grokking, under which conditions does it appear, and what are the leading explanations for it?""",
        "answer": r"""**Phenomenon** (Power et al. 2022): small transformers trained on algorithmic tasks (modular arithmetic, permutation-group operations) using only a fraction of the full table fit the training set within ~$10^3$ steps but stay near chance on held-out pairs for a long time, then generalize abruptly, often orders of magnitude more steps later.

**Conditions**: limited data near a critical training fraction (with more data the delay shrinks or disappears); regularization, especially weight decay (stronger WD → earlier grokking; without it grokking may not happen); long training past zero training error.

**Explanations**:
1. *Circuit competition with a norm penalty*: a memorizing solution forms fast; a generalizing circuit (for modular addition: embeddings on a few Fourier frequencies and trig identities) is more parameter-efficient, so weight decay slowly favors it. Nanda et al. (2023) reverse-engineered the circuit and showed progress measures that grow smoothly long before test accuracy jumps (memorization → circuit formation → cleanup of memorization).
2. *Lazy → rich transition / weight norm*: with large init scale the net first fits in a kernel-like regime; as weight decay shrinks the norm it enters feature learning. Liu et al. (2022, "Omnigrok") induced grokking on MNIST by enlarging the init norm.

Takeaway: flat validation curves can hide steady internal progress; mechanistic progress measures can reveal it.""",
        "key_points": [
            "train accuracy saturates early while validation stays at chance, then validation jumps much later",
            "seen on small algorithmic datasets (e.g. modular arithmetic) with limited training fraction",
            "weight decay / regularization strongly affects it (more WD, faster grokking)",
            "explanation: memorizing solution first, then a lower-norm generalizing circuit (Fourier features for modular addition) slowly wins",
            "alternative view: transition from lazy (large init norm) to feature-learning regime as weight norm shrinks",
        ],
        "links": [{"label": "Power et al. 2022 (arXiv 2201.02177)", "url": "https://arxiv.org/abs/2201.02177"},
                  {"label": "Nanda et al. 2023 (arXiv 2301.05217)", "url": "https://arxiv.org/abs/2301.05217"}],
    },
    {
        "id": "dl-double-descent",
        "type": "recall",
        "track": "dl",
        "concept": "Training dynamics",
        "title": "Double descent",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Explain double descent: model-wise, epoch-wise and sample-wise. Where is the test-error peak and why does it occur there? How do label noise and regularization affect it?""",
        "answer": r"""**Model-wise** (Belkin et al. 2019; Nakkiran et al. 2019): as capacity grows, test error follows the classical U, then **peaks at the interpolation threshold**, where the model can just barely fit the training set (#params ≈ #samples for linear / random-feature models; "effective model complexity" ≈ $n$ for deep nets), then **decreases again** in the overparameterized regime, often below the classical optimum.

**Why the peak**: at the threshold there is essentially one interpolating solution, and it must fit the noise exactly. For min-norm least squares the solution norm and variance scale with $1/\sigma_{\min}^2$ of the feature matrix, and $\sigma_{\min}\to0$ when it is square. Past the threshold there are many interpolants and the min-norm one (GD's implicit bias) is smooth, so variance falls again.

**Epoch-wise**: effective complexity grows with training time, so a mid-size model can show test error go down, up, then down over epochs. **Sample-wise**: near the threshold, *more data* can hurt because it moves the threshold onto your model size.

**Label noise** amplifies the peak (there is more noise to interpolate); with clean data it can be barely visible. **Optimally tuned ℓ2 (ridge) regularization largely removes the peak** (Nakkiran et al. 2020), as can early stopping. Moral: "bigger is worse" near the threshold is a variance effect, not a law.""",
        "key_points": [
            "test error peaks at the interpolation threshold (#params or effective complexity ≈ #training samples) and decreases again beyond it",
            "at the threshold the unique interpolant fits noise with huge norm/variance (min-norm solution ill-conditioned)",
            "epoch-wise double descent: effective complexity grows with training time",
            "sample-wise: more data can hurt near the threshold",
            "label noise makes the peak larger; optimal regularization (ridge) or early stopping can remove it",
        ],
        "links": [{"label": "Belkin et al. 2019 (arXiv 1812.11118)", "url": "https://arxiv.org/abs/1812.11118"},
                  {"label": "Deep Double Descent (arXiv 1912.02292)", "url": "https://arxiv.org/abs/1912.02292"}],
    },
    {
        "id": "dl-lottery-ticket",
        "type": "recall",
        "track": "dl",
        "concept": "Training dynamics",
        "title": "Lottery ticket hypothesis and rewinding",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""State the lottery ticket hypothesis and the procedure used to find winning tickets. What changed for larger networks (rewinding), and how does this connect to linear mode connectivity? What are the practical caveats?""",
        "answer": r"""**Hypothesis** (Frankle & Carbin 2019): a dense randomly-initialized network contains sparse subnetworks ("winning tickets") that, trained in isolation **from their original initial weights**, reach the full network's test accuracy in a comparable number of steps.

**Procedure: iterative magnitude pruning (IMP)**: train; prune the $p\%$ smallest-magnitude weights (e.g. 20% per round); reset the survivors to their values at $\theta_0$; repeat. On MNIST/CIFAR conv nets, tickets at 10-20% of the original size (or smaller) match or beat the dense net. Keeping the mask but **re-initializing randomly** fails, so the specific init matters, not just the architecture.

**Scale**: for deeper nets (ResNet-50 on ImageNet) resetting to $\theta_0$ fails. Frankle et al. (2020) found that **rewinding** to an early iterate $\theta_k$ (a small fraction of the way into training) works. The link: IMP succeeds exactly when the subnetwork is **stable to SGD noise**: two copies trained from $\theta_k$ with different data orders end in the same linearly connected basin (no loss barrier on the straight line between them). Dense nets become stable early in training, not at init.

**Caveats**: finding a ticket costs several full training runs, so it is a scientific result rather than a speedup; unstructured sparsity rarely runs faster on GPUs; pruning-at-init methods (SNIP, GraSP, SynFlow) do not match IMP with rewinding.""",
        "key_points": [
            "sparse subnetworks trained from their original init match the dense network's accuracy",
            "found by iterative magnitude pruning: train, prune smallest weights, reset survivors to init, repeat",
            "random reinitialization of the same mask fails, so the init values matter",
            "at scale you must rewind to an early training iterate rather than to init",
            "IMP works when the subnetwork is stable to SGD noise (linear mode connectivity: no barrier between runs from the rewind point)",
            "caveat: finding tickets costs more than dense training; unstructured sparsity gives little speedup",
        ],
        "links": [{"label": "Frankle & Carbin 2019 (arXiv 1803.03635)", "url": "https://arxiv.org/abs/1803.03635"},
                  {"label": "LMC and the LTH (arXiv 1912.05671)", "url": "https://arxiv.org/abs/1912.05671"}],
    },
    {
        "id": "dl-dropout-ensemble",
        "type": "recall",
        "track": "dl",
        "concept": "Regularization",
        "title": "Dropout as an implicit ensemble",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Interpret dropout as an ensemble. Why does weight scaling at test time (or inverted dropout at train time) approximate the ensemble prediction, and when is that exact? Why is dropout usually off in LLM pretraining?""",
        "answer": r"""Each binary mask over $n$ units defines a subnetwork; dropout trains an ensemble of up to $2^n$ subnetworks that **share weights**, sampling one per example per step. The ideal prediction averages all of them, which is intractable.

**Weight-scaling inference rule**: replace each dropped unit by its expectation, i.e. scale outgoing weights by the keep probability $q$ at test (or divide by $q$ during training, inverted dropout, so test is the plain network). For a single softmax layer (softmax regression), this gives *exactly* the renormalized **geometric mean** of all subnetworks' predictions. With nonlinear hidden layers it is only an approximation (expectation of a nonlinearity ≠ nonlinearity of expectation), but it works well in practice. **MC dropout** keeps dropout on at test, averages several sampled masks and reads the spread as epistemic uncertainty (Gal & Ghahramani 2016: approximate variational inference).

Other effects: it prevents co-adaptation (units can't rely on specific partners) and injects multiplicative noise. It also shifts activation variance between train and test, which hurts if BatchNorm follows (BN's running statistics are estimated under the train-time variance).

**LLM pretraining**: training is ~1 epoch over huge data, so overfitting is negligible and dropout only adds noise and wastes capacity (slower convergence). It is used in fine-tuning on small data and some smaller models.""",
        "key_points": [
            "each mask is a subnetwork; dropout trains an exponential ensemble of weight-sharing subnetworks",
            "test-time weight scaling by the keep prob (or inverted dropout at train) approximates averaging the ensemble",
            "exact (normalized geometric mean) for a single softmax layer; approximate for deep nonlinear nets",
            "MC dropout averages sampled masks at test for uncertainty estimates",
            "LLM pretraining is ~single-epoch with little overfitting, so dropout mainly slows learning and is turned off",
        ],
        "links": [{"label": "MC dropout (arXiv 1506.02142)", "url": "https://arxiv.org/abs/1506.02142"}],
    },
    {
        "id": "dl-dropout-ridge",
        "type": "math",
        "track": "dl",
        "concept": "Regularization",
        "title": "Dropout on linear regression is a data-dependent ridge penalty",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://jmlr.org/papers/v15/srivastava14a.html",
        "prompt": r"""Linear regression $\hat y = \tilde x^\top w$ is trained with inverted dropout on the inputs: $\tilde x_j = m_j x_j/(1-p)$, $m_j\sim\mathrm{Bernoulli}(1-p)$ i.i.d. For a design matrix $X$ ($n\times d$) and targets $y$, compute the squared loss **in expectation over the masks**, show it is a regularized least-squares objective, and give the minimizer. Which weights does the penalty hit hardest, how does its strength depend on $p$, and how does it differ from plain L2?""",
        "answer": r"""For one example, the mask leaves the mean unchanged, $\mathbb E[\tilde x^\top w] = x^\top w$, and adds variance
$$\mathrm{Var}(\tilde x^\top w) = \sum_j \frac{w_j^2x_j^2\,p(1-p)}{(1-p)^2} = \frac{p}{1-p}\sum_j x_j^2w_j^2 .$$
Since $\mathbb E[(y-\hat y)^2] = (y - \mathbb E\hat y)^2 + \mathrm{Var}(\hat y)$, summing over the data gives
$$\mathbb E_m\lVert y - \tilde Xw\rVert^2 = \lVert y - Xw\rVert^2 + \frac{p}{1-p}\,w^\top\mathrm{diag}(X^\top X)\,w,$$
$$w^* = \Big(X^\top X + \tfrac{p}{1-p}\,\mathrm{diag}(X^\top X)\Big)^{-1}X^\top y.$$

**Interpretation**: ridge with a per-feature penalty $\lambda_j = \frac{p}{1-p}\sum_i x_{ij}^2$, proportional to the feature's energy. That is plain ridge on standardized features, so unlike L2 the fitted predictions do not change if you rescale a feature. Strength $p/(1-p)$: 0 as $p\to0$, 1 at $p = 0.5$, unbounded as $p\to1$. For GLMs (Wager et al. 2013) the second-order version is L2 after scaling features by the inverse diagonal Fisher information: an adaptive regularizer that depends on the data, and with unlabeled data it can be estimated better. Srivastava et al. derive the same result for non-inverted dropout (the weights are rescaled by $1-p$). For deep nets there is no closed form, but the same picture holds: dropout = data-dependent shrinkage plus noise injection.""",
        "key_points": [
            "the mask leaves the mean prediction unchanged: E[x_tilde^T w] = x^T w",
            "variance term (p/(1-p)) * sum_j x_j^2 w_j^2, so expected loss = ||y - Xw||^2 + (p/(1-p)) w^T diag(X^T X) w",
            "minimizer w = (X^T X + (p/(1-p)) diag(X^T X))^{-1} X^T y",
            "per-feature penalty proportional to the feature's energy: ridge on standardized features, invariant to feature rescaling unlike plain L2",
            "strength p/(1-p): zero at p -> 0, 1 at p = 0.5, unbounded as p -> 1",
        ],
        "links": [{"label": "Srivastava et al. 2014 (JMLR)", "url": "https://jmlr.org/papers/v15/srivastava14a.html"},
                  {"label": "Dropout as adaptive regularization (arXiv 1307.1493)", "url": "https://arxiv.org/abs/1307.1493"}],
    },
    {
        "id": "dl-early-stopping-l2",
        "type": "math",
        "track": "dl",
        "concept": "Regularization",
        "title": "Early stopping acts like L2 regularization",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://www.deeplearningbook.org/contents/regularization.html",
        "prompt": r"""Near a minimum $w^*$ approximate the loss by $L(w) = \tfrac12(w-w^*)^\top H(w-w^*)$ with $H = Q\Lambda Q^\top \succ 0$. Run gradient descent with step $\varepsilon$ from $w_0 = 0$ for $\tau$ steps. Express $w_\tau$ in the eigenbasis, compare it with the minimizer of $L(w) + \tfrac\alpha2\lVert w\rVert^2$, and find the relation between $(\tau,\varepsilon)$ and $\alpha$. When does the analogy break?""",
        "answer": r"""GD: $w_{t+1} - w^* = (I - \varepsilon H)(w_t - w^*)$, so from $w_0 = 0$:
$$w_\tau = Q\big[I - (I-\varepsilon\Lambda)^\tau\big]Q^\top w^*.$$
Ridge: $H(w-w^*) + \alpha w = 0 \Rightarrow \tilde w = Q\,\Lambda(\Lambda+\alpha I)^{-1}Q^\top w^* = Q\big[I - \alpha(\Lambda+\alpha I)^{-1}\big]Q^\top w^*$.

They coincide when $(1-\varepsilon\lambda_i)^\tau = \frac{\alpha}{\lambda_i+\alpha}$ for every $i$. Taking logs, for $\varepsilon\lambda_i \ll 1$ and $\lambda_i \ll \alpha$: $-\tau\varepsilon\lambda_i \approx -\lambda_i/\alpha$, so
$$\alpha \approx \frac{1}{\tau\varepsilon}.$$
Training time times learning rate acts as the inverse L2 strength. Directions with curvature $\lambda_i \gg 1/(\tau\varepsilon)$ are fit almost fully, while low-curvature directions stay shrunk toward the initialization, exactly the ridge filter $\lambda/(\lambda+\alpha)$. The effective number of fitted parameters grows with training time.

Practical value: one run traces the whole regularization path, and the validation curve picks the strength for free. The analogy breaks for non-quadratic losses, for momentum or adaptive optimizers (Adam's preconditioner changes which directions are fit first), with SGD noise, and with a nonzero init (early stopping shrinks toward $w_0$, not toward 0).""",
        "key_points": [
            "GD from zero gives w_tau = Q[I - (I - eps*Lambda)^tau] Q^T w*",
            "ridge gives Q[Lambda (Lambda + alpha I)^{-1}] Q^T w* = Q[I - alpha (Lambda + alpha I)^{-1}] Q^T w*",
            "matching per eigenvalue with small eps*lambda and lambda/alpha gives alpha ≈ 1/(tau * eps)",
            "high-curvature directions are learned first; low-curvature ones stay shrunk toward the init, so training time acts as inverse regularization strength",
            "breaks for non-quadratic losses, momentum/adaptive optimizers, SGD noise; shrinks toward the init rather than zero",
        ],
        "links": [{"label": "Goodfellow et al., ch. 7.8", "url": "https://www.deeplearningbook.org/contents/regularization.html"}],
    },
    {
        "id": "dl-label-smoothing-optimum",
        "type": "math",
        "track": "dl",
        "concept": "Regularization",
        "title": "Label smoothing: optimal logits and consequences",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""With label smoothing $\varepsilon$ over $K$ classes (target $q = (1-\varepsilon)e_y + \varepsilon/K$), find the minimizing predicted distribution and the optimal logit gap $z_y - z_k$ for $k\ne y$. Evaluate it for $K=1000$, $\varepsilon=0.1$. What does this imply for logit growth, calibration and the learned representations?""",
        "answer": r"""$\mathrm{CE}(q,p) = H(q) + \mathrm{KL}(q\Vert p)$, minimized at $p = q$ (Gibbs). So $p_y = 1-\varepsilon+\varepsilon/K$ and $p_k = \varepsilon/K$. Since $p_y/p_k = e^{z_y - z_k}$:
$$z_y - z_k = \log\frac{1-\varepsilon+\varepsilon/K}{\varepsilon/K} = \log\Big(1 + \frac{K(1-\varepsilon)}{\varepsilon}\Big).$$
For $K=1000$, $\varepsilon=0.1$: $\log(1+9000) = \log 9001\approx 9.1$.

Implications:
- **Bounded logits**: with hard targets the optimum is an infinite gap, so logits (and weight norms) keep growing and the model becomes overconfident. Smoothing makes the optimum finite; the loss floor becomes $H(q)>0$.
- **Calibration**: typically much better (lower ECE), similar to post-hoc temperature scaling (Müller et al. 2019).
- **Representations**: penultimate features of each class collapse into tight, equidistant clusters around their class template, erasing information about which wrong classes are similar; label-smoothed teachers are therefore worse for **knowledge distillation**.
- Related in LLMs: z-loss ($\log^2 Z$ penalty) also keeps logits bounded, for stability rather than calibration.""",
        "key_points": [
            "cross-entropy with soft target q is minimized at p = q",
            "optimal gap z_y - z_k = log((1 - eps + eps/K)/(eps/K)) = log(1 + K(1-eps)/eps)",
            "for K=1000, eps=0.1 the gap is log(9001) ≈ 9.1",
            "hard labels push the logit gap to infinity; smoothing bounds logits and the loss floor becomes H(q)",
            "improves calibration but makes class clusters tight, losing similarity information and hurting distillation",
        ],
        "links": [{"label": "Müller et al. 2019 (arXiv 1906.02629)", "url": "https://arxiv.org/abs/1906.02629"},
                  {"label": "Inception v3, label smoothing (arXiv 1512.00567)", "url": "https://arxiv.org/abs/1512.00567"}],
    },
    {
        "id": "dl-kd-temperature",
        "type": "math",
        "track": "dl",
        "concept": "Losses",
        "title": "Distillation loss: temperature, the T^2 factor, logit matching",
        "difficulty": "medium",
        "priority": 3,
        "source": "https://huyenchip.com/ml-interviews-book/contents/8.3-training-neural-networks.html",
        "prompt": r"""A student with logits $z$ learns from a teacher with logits $v$ over $K$ classes using soft targets $q = \mathrm{softmax}(v/T)$ and the loss $C = -\sum_i q_i\log p_i$ with $p = \mathrm{softmax}(z/T)$, usually added to the ordinary hard-label cross-entropy.

(a) Derive $\partial C/\partial z_i$.
(b) Show that for large $T$, with logits that sum to zero per example, $\partial C/\partial z_i \approx (z_i - v_i)/(KT^2)$. What objective is that?
(c) Why is the soft loss multiplied by $T^2$?
(d) Why does a small model distilled this way usually beat the same model trained from scratch on the hard labels?""",
        "answer": r"""(a) $C = -\sum_i q_i\big(z_i/T - \log\sum_j e^{z_j/T}\big)$ and $\sum_i q_i = 1$, so
$$\frac{\partial C}{\partial z_i} = \frac1T\,(p_i - q_i).$$
(b) For large $T$, $e^{z_i/T}\approx 1 + z_i/T$, so $p_i \approx \frac{1 + z_i/T}{K + \sum_j z_j/T} = \frac{1+z_i/T}{K}$ when $\sum_j z_j = 0$, and likewise for $q_i$. Then $\frac{\partial C}{\partial z_i}\approx \frac1T\cdot\frac{z_i - v_i}{KT} = \frac{z_i - v_i}{KT^2}$: the gradient of $\frac{1}{2KT^2}\sum_i(z_i - v_i)^2$. High-temperature distillation is **logit matching** (Caruana's model compression). Intermediate $T$ pays less attention to very negative logits, which are often noise.
(c) The soft-target gradient scales as $1/T^2$, so without the $T^2$ factor, raising $T$ would silently shrink the soft term relative to the hard-label term. Multiplying by $T^2$ keeps their relative weight roughly constant while you tune $T$ (Hinton et al. 2015).
(d) **Dark knowledge**: the teacher's probabilities over wrong classes encode similarity structure ("this 2 looks like a 7"). That gives many more bits of supervision per example than a one-hot label, lower-variance gradients, and a smoother target function, a per-example form of label smoothing. It also lets you train on unlabeled or augmented inputs labelled by the teacher. Caveat: label-smoothed teachers distill worse, because smoothing erases that structure. LLM distillation usually uses $T = 1$ per-token KL; for sequence-level and on-policy variants, see the inference track.""",
        "key_points": [
            "dC/dz_i = (p_i - q_i)/T with p and q softmaxes at temperature T",
            "large-T expansion with zero-mean logits gives (z_i - v_i)/(K T^2): matching logits with a squared error",
            "soft-target gradients scale as 1/T^2, so the soft loss is multiplied by T^2 to keep its weight relative to the hard loss",
            "soft targets carry similarity among wrong classes (dark knowledge): more information per example and lower-variance gradients than one-hot labels",
        ],
        "links": [{"label": "Hinton et al. 2015 (arXiv 1503.02531)", "url": "https://arxiv.org/abs/1503.02531"}],
    },
    {
        "id": "dl-wd-effective-lr",
        "type": "math",
        "track": "dl",
        "concept": "Regularization",
        "title": "Weight decay with normalization: effective LR and equilibrium",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Let weights $w$ feed a normalization layer so that $L(cw) = L(w)$ for all $c>0$.

(a) Show $w^\top\nabla L(w) = 0$ and $\nabla L(cw) = \nabla L(w)/c$.

(b) Train with SGD (LR $\eta$) plus weight decay $\lambda$: $w \leftarrow (1-\eta\lambda)w - \eta g$. Let $\lVert g\rVert = C/\lVert w\rVert$. Derive the equilibrium $\lVert w\rVert$ and the per-step angular update. What is weight decay really doing for such weights?""",
        "answer": r"""(a) Differentiate $L(cw) = L(w)$ in $c$ at $c=1$: $w^\top\nabla L(w) = 0$. Differentiate in $w$: $c\,\nabla L(cw) = \nabla L(w)$, so $\nabla L(cw) = \nabla L(w)/c$. The function depends only on the direction $\hat w$; the gradient is tangent to the sphere and shrinks as the radius grows.

(b) Without WD, orthogonality gives $\lVert w_{t+1}\rVert^2 = \lVert w_t\rVert^2 + \eta^2\lVert g_t\rVert^2$: the norm only grows, and the angular step $\eta\lVert g\rVert/\lVert w\rVert = \eta C/\lVert w\rVert^2$ decays on its own (effective LR $\eta/\lVert w\rVert^2$).

With WD, to first order in $\eta\lambda$: $\lVert w'\rVert^2 \approx (1-2\eta\lambda)\lVert w\rVert^2 + \eta^2C^2/\lVert w\rVert^2$. Equilibrium: $2\eta\lambda\lVert w\rVert^2 = \eta^2C^2/\lVert w\rVert^2$, so
$$\lVert w\rVert^{*} = \Big(\frac{\eta C^2}{2\lambda}\Big)^{1/4},\qquad \Delta\theta \approx \frac{\eta C}{\lVert w\rVert^{*2}} = \sqrt{2\eta\lambda}.$$
The equilibrium angular update is $\sqrt{2\eta\lambda}$, independent of the gradient scale $C$. For scale-invariant weights, weight decay does not limit capacity (the function ignores the norm); it **sets the effective learning rate** (the rotation speed on the sphere), and only the product $\eta\lambda$ matters at equilibrium (van Laarhoven 2017; Zhang et al. 2019; "rotational equilibrium", Kosson et al. 2024). The same $\sqrt{2\eta\lambda}$ holds for AdamW, where the update norm is ~$\eta\sqrt d$ instead of $\eta C/\lVert w\rVert$.""",
        "key_points": [
            "differentiating L(cw)=L(w) in c gives w · grad = 0; in w gives grad L(cw) = grad L(w)/c",
            "without weight decay the norm grows every step (orthogonal updates), so the effective LR eta/||w||^2 decays",
            "equilibrium: shrink 2*eta*lambda*||w||^2 balances growth eta^2*C^2/||w||^2, giving ||w||^4 = eta*C^2/(2*lambda)",
            "equilibrium angular update per step is sqrt(2*eta*lambda), independent of gradient scale",
            "for normalized weights weight decay controls the effective learning rate, not model capacity",
        ],
        "links": [{"label": "van Laarhoven 2017 (arXiv 1706.05350)", "url": "https://arxiv.org/abs/1706.05350"}],
    },
    {
        "id": "dl-invent-sam",
        "type": "intuition",
        "track": "dl",
        "concept": "Training dynamics",
        "title": "Invent sharpness-aware minimization",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""You believe minima whose loss stays low under small perturbations of the weights generalize better. Design a practical first-order training algorithm that seeks such minima: write the objective, how you approximate it, the update, and its cost. What is a known theoretical objection to "flat minima generalize"?""",
        "answer": r"""**Objective** (SAM, Foret et al. 2021): minimize the worst-case loss in a ball,
$$\min_w\ \max_{\lVert\epsilon\rVert_2\le\rho} L(w+\epsilon).$$
**Inner max, first order**: $L(w+\epsilon)\approx L(w) + \epsilon^\top\nabla L(w)$, maximized on the ball by $\epsilon^* = \rho\,\nabla L(w)/\lVert\nabla L(w)\rVert$ (for an $\ell_p$ ball, the dual-norm solution).
**Outer step**: take the gradient at the perturbed point, $g_{\text{SAM}} = \nabla L(w)\big|_{w+\epsilon^*}$, dropping the second-order term from differentiating $\epsilon^*(w)$, then hand $g_{\text{SAM}}$ to any base optimizer (SGD/Adam): $w\leftarrow w - \eta\,g_{\text{SAM}}$.

**Cost**: two forward/backward passes per step (2× compute). $\rho\approx0.05$ is typical. In practice $\epsilon$ is computed per micro-batch/device ("m-sharpness"), which works better than the full-batch version. Cheaper/robust variants: ASAM (scale-adaptive), LookSAM (reuse $\epsilon$ across steps), GSAM.

**Objection**: sharpness is not reparameterization-invariant. For ReLU nets, scaling one layer by $\alpha$ and the next by $1/\alpha$ leaves the function unchanged but makes the minimum arbitrarily sharp or flat (Dinh et al. 2017), so "flatness" alone cannot explain generalization; adaptive/scale-invariant sharpness measures partly address this. SAM's gains may come partly from its implicit gradient-norm regularization and altered dynamics rather than the flatness of the final point.""",
        "key_points": [
            "min-max objective: minimize max over ||eps|| <= rho of L(w + eps)",
            "first-order inner solution eps* = rho * grad / ||grad||",
            "update uses the gradient evaluated at w + eps* (ignoring the Hessian term), with any base optimizer",
            "costs two forward-backward passes per step",
            "objection: sharpness is not invariant to reparameterization (rescaling ReLU layers changes sharpness, not the function)",
        ],
        "links": [{"label": "SAM (arXiv 2010.01412)", "url": "https://arxiv.org/abs/2010.01412"}],
    },
    {
        "id": "dl-edge-of-stability",
        "type": "recall",
        "track": "dl",
        "concept": "Training dynamics",
        "title": "Edge of stability and progressive sharpening",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""What is the "edge of stability" phenomenon in full-batch gradient descent? Relate it to progressive sharpening, the classical stability bound, and what it suggests about learning rate, warmup and loss spikes. What changes for Adam?""",
        "answer": r"""**Classical bound**: on a quadratic with curvature $\lambda$, GD with step $\eta$ converges iff $\eta<2/\lambda$; for $L$-smooth losses, $\eta<2/L$ guarantees monotone decrease.

**Observation** (Cohen et al. 2021): with full-batch GD on neural nets, the top Hessian eigenvalue (sharpness) rises during training (**progressive sharpening**) until it reaches $\approx2/\eta$. Then it **hovers at about $2/\eta$** while the loss keeps decreasing over long horizons, non-monotonically, with oscillations along the top eigendirection. Classical analysis would predict divergence; instead the dynamics self-stabilize: the oscillation along the top eigenvector, through third-order terms, pushes sharpness back down (Damian et al. 2023).

**Implications**: the LR acts as an implicit regularizer on sharpness: training settles in regions with sharpness ≲ $2/\eta$, so larger LR → flatter regions. Warmup can be read as letting sharpness drop before the LR is large; loss spikes can occur when sharpness overshoots the threshold (e.g. after a data or LR change). SGD noise lowers the threshold further.

**Adam**: the relevant quantity is the **preconditioned sharpness** $\lambda_{\max}(P^{-1}H)$, which equilibrates near $\frac{2+2\beta_1}{(1-\beta_1)\eta} = 38/\eta$ for $\beta_1 = 0.9$ ("adaptive edge of stability", Cohen et al. 2022). Since $P$ adapts too, the raw sharpness can keep rising.""",
        "key_points": [
            "GD on a quadratic is stable only if lr < 2/lambda_max",
            "progressive sharpening: top Hessian eigenvalue rises during training until it reaches about 2/lr",
            "it then hovers at ~2/lr while loss still decreases non-monotonically (oscillations along the top eigenvector)",
            "LR implicitly bounds sharpness: larger LR keeps training in flatter regions; links to warmup and loss spikes",
            "for Adam the preconditioned sharpness equilibrates (about 38/lr for beta1 = 0.9)",
        ],
        "links": [{"label": "Cohen et al. 2021 (arXiv 2103.00065)", "url": "https://arxiv.org/abs/2103.00065"}],
    },
    {
        "id": "dl-weight-averaging",
        "type": "recall",
        "track": "dl",
        "concept": "Training dynamics",
        "title": "Weight averaging: EMA, SWA and model soups",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://huyenchip.com/ml-interviews-book/contents/8.3-training-neural-networks.html",
        "prompt": r"""Your model's weights fluctuate a lot late in training. Compare an EMA of the weights, stochastic weight averaging (SWA) and model soups: what each one averages, why averaging helps, how it relates to learning-rate decay, and the pitfalls (BatchNorm, and when averaging weights fails outright).""",
        "answer": r"""**Why it helps**: at a constant LR, SGD iterates bounce around the floor of a valley with a spread that grows with $\eta$ and gradient noise. Averaging iterates cancels that noise and lands near the centre without lowering the LR: the effect LR decay buys, at almost no cost (Polyak-Ruppert averaging gives optimal rates in the convex case). Hägele et al. (2024) report that weight averaging along a constant-LR run improves the loss at every point of the trajectory, though a real cooldown still helps.

- **EMA**: $\theta_{\text{ema}}\leftarrow\gamma\,\theta_{\text{ema}} + (1-\gamma)\theta$ with $\gamma\approx0.999$-$0.9999$ (memory $\approx 1/(1-\gamma)$ steps). You evaluate or ship the EMA weights. Standard in diffusion models and GANs, and the momentum teacher of BYOL/DINO/MoCo is the same mechanism. Warm $\gamma$ up or bias-correct so early averages are not dominated by the init.
- **SWA** (Izmailov et al. 2018): after normal training, continue with a constant or cyclic LR and average checkpoints (e.g. one per epoch). It finds flatter, better-generalizing points. **Recompute BatchNorm statistics** with one pass over the data: running stats from the individual checkpoints do not match the averaged weights. Checkpoint averaging (the last $k$ checkpoints) is the same idea, common in MT and LLM pretraining.
- **Model soups** (Wortsman et al. 2022): average models fine-tuned from the **same** pretrained init with different hyperparameters. They lie in one low-loss basin, so the average beats the best single model at no inference cost; a greedy soup adds a model only if validation improves.

**When it fails**: independently initialized networks differ by permutations of hidden units, with loss barriers between them, so naive averaging is bad. Averaging needs a shared trajectory or init (linear mode connectivity). Costs: one extra copy of the weights; too large a $\gamma$ lags behind a still-improving model.""",
        "key_points": [
            "constant-LR iterates bounce around the valley floor; averaging cancels the noise, similar to what LR decay achieves",
            "EMA of weights with decay ~0.999-0.9999 (memory ~1/(1-gamma) steps), evaluated instead of the raw weights; same mechanism as momentum teachers",
            "SWA averages checkpoints along a constant/cyclic-LR tail and needs BatchNorm statistics recomputed for the averaged weights",
            "model soups average models fine-tuned from one pretrained init (same basin) at no inference cost",
            "averaging independently initialized networks fails (permutation symmetry, loss barriers); it needs a shared init/trajectory",
        ],
        "links": [{"label": "SWA (arXiv 1803.05407)", "url": "https://arxiv.org/abs/1803.05407"},
                  {"label": "Model soups (arXiv 2203.05482)", "url": "https://arxiv.org/abs/2203.05482"},
                  {"label": "Hägele et al. 2024 (arXiv 2405.18392)", "url": "https://arxiv.org/abs/2405.18392"}],
    },
    {
        "id": "dl-debug-training",
        "type": "recall",
        "track": "dl",
        "concept": "Training dynamics",
        "title": "Debugging a model that will not train (and val loss below train loss)",
        "difficulty": "medium",
        "priority": 3,
        "source": "https://cs231n.github.io/neural-networks-3/",
        "prompt": r"""You wrote a new classifier and its training loss barely moves. Give an ordered debugging procedure: what you check first, what each check rules out, and the numbers you expect. Later, a healthy run shows a validation loss consistently *below* the training loss. What are the usual causes?""",
        "answer": r"""1. **Initial loss.** With small output weights the predictions are near uniform, so the CE should start at $\log C$: 2.30 for 10 classes, about 10.8 for a 50k vocabulary. Much higher means overconfident random logits (output init too large, wrong logit scale) or a label/loss mismatch. Adding regularization should raise it slightly.
2. **Overfit a tiny batch** (2-10 examples, regularization and augmentation off). It must reach ~0 loss. If it cannot, the bug is in the wiring, the loss, the optimizer step (missing `zero_grad`, parameters not passed to the optimizer, detached tensors, frozen layers) or the labels, not in capacity.
3. **Inspect the exact tensors entering the model**: decode inputs and labels after the full pipeline; check that labels stay aligned after shuffling, plus normalization, padding/attention masks and the LM target shift.
4. **Gradients and updates**: per-layer gradient norms, NaN/inf, layers whose gradient is exactly 0 (dead units, broken graph), and the update-to-weight ratio $\lVert\Delta w\rVert/\lVert w\rVert\approx10^{-3}$ per step. Gradient-check new custom ops in float64.
5. **LR sweep**: flat loss means the LR is too low (or vanishing gradients); spikes or NaN mean too high (add warmup, clipping). Also check train/eval mode and the loss reduction (mean vs sum).
6. Only then scale up and add regularization.

**Validation below training**: (a) regularization that is active only in training (dropout, stochastic depth, augmentation, label smoothing) inflates the reported train loss; (b) the train loss is averaged over an epoch while the model improves, so it lags the end-of-epoch validation loss by about half an epoch; (c) the validation set is easier or leaks (duplicates of training data, a different distribution). In single-epoch LLM pretraining every batch is unseen, so train ≈ val is expected, and small gaps come from the lag and from mixture differences.""",
        "key_points": [
            "initial loss should be about log(C) for near-uniform predictions (2.30 for 10 classes); far higher means bad output init/scale or label mismatch",
            "overfit a tiny batch to ~0 loss with regularization off; failure means a wiring/loss/optimizer bug, not lack of capacity",
            "inspect the exact inputs and labels after the pipeline (alignment, masks, target shift)",
            "monitor per-layer gradient norms, NaNs, zero gradients and update/weight ratio (~1e-3), then sweep the LR (flat = too low, blow-up = too high)",
            "val < train: train-only regularization (dropout, augmentation), train loss averaged over an improving epoch, or an easier/leaky validation set",
        ],
        "links": [{"label": "CS231n: babysitting the learning process", "url": "https://cs231n.github.io/neural-networks-3/"},
                  {"label": "Karpathy, A Recipe for Training Neural Networks", "url": "https://karpathy.github.io/2019/04/25/recipe/"}],
    },
    {
        "id": "dl-muon-steepest-descent",
        "type": "math",
        "track": "dl",
        "concept": "Muon",
        "title": "Muon as steepest descent under the spectral norm",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""For a weight matrix with gradient (or momentum) $G = U\Sigma V^\top$, solve
$$\min_{\Delta W}\ \langle G, \Delta W\rangle \quad\text{s.t.}\quad \lVert\Delta W\rVert_{\text{op}}\le\eta.$$
Relate the solution to Muon's update, explain what Newton-Schulz computes and why it is used instead of an SVD, and why the spectral norm is a sensible choice for a hidden layer.""",
        "answer": r"""$\langle G,\Delta W\rangle = \mathrm{tr}(G^\top\Delta W)$. The nuclear norm is dual to the spectral norm, so $|\mathrm{tr}(G^\top\Delta W)|\le\lVert G\rVert_*\lVert\Delta W\rVert_{\text{op}}$, giving $\langle G,\Delta W\rangle\ge-\eta\sum_i\sigma_i$. Equality at
$$\Delta W^* = -\eta\,UV^\top:\quad \mathrm{tr}(V\Sigma U^\top UV^\top) = \mathrm{tr}(\Sigma) = \lVert G\rVert_*.$$
So steepest descent under the spectral norm moves along the **polar factor** of the gradient: same singular vectors, all singular values set to 1.

**Muon**: momentum buffer $B\leftarrow\mu B + G$ (usually with a Nesterov-style look-ahead), $O = \mathrm{NS}_5(B)\approx UV^\top$, $W\leftarrow W - \eta\,s\,O$, where $s$ is a shape-dependent scale (e.g. $\sqrt{\max(1, m/n)}$, or $0.2\sqrt{\max(m,n)}$ to match AdamW's update RMS so AdamW hyperparameters transfer).

**Newton-Schulz**: an odd matrix polynomial $X\leftarrow aX + b(XX^\top)X + c(XX^\top)^2X$ maps $\sigma\mapsto a\sigma+b\sigma^3+c\sigma^5$ and leaves $U, V$ alone. After Frobenius normalization ($\sigma\le1$), 5 iterations with tuned coefficients push all $\sigma$ into ~[0.7, 1.2]. Only matmuls: runs in bf16 on tensor cores and is far cheaper and more parallel than an SVD.

**Why spectral norm**: for $y = Wx$, $\lVert\Delta W\rVert_{\text{op}}$ bounds the worst-case change of the output for unit-size inputs (in RMS→RMS terms, up to a $\sqrt{n_{out}/n_{in}}$ factor), i.e. how much the layer's function can change per step, the natural "trust region" for a linear map (Bernstein & Newhouse 2024). Shampoo with no accumulation gives the same update: $(GG^\top)^{-1/4}G(G^\top G)^{-1/4} = UV^\top$.""",
        "key_points": [
            "nuclear norm is dual to spectral norm: <G, dW> >= -eta * ||G||_* under ||dW||_op <= eta",
            "minimizer is dW = -eta * U V^T (polar factor; all singular values set to 1)",
            "Muon: momentum, then orthogonalize with Newton-Schulz, then scale by a shape-dependent factor",
            "Newton-Schulz applies an odd polynomial to singular values using only matmuls (bf16-friendly, cheaper than SVD)",
            "spectral norm bounds how much a linear layer's output can change per step; equals Shampoo without accumulation",
        ],
        "links": [{"label": "Muon (Keller Jordan blog)", "url": "https://kellerjordan.github.io/posts/muon/"}],
    },
    {
        "id": "dl-muon-which-params",
        "type": "recall",
        "track": "dl",
        "concept": "Muon",
        "title": "Muon: which parameters, why it helps, scaling issues",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Why is Muon applied only to 2-D hidden weight matrices, and what handles the other parameters? Why should orthogonalizing the update help at all? Name practical issues that come up when scaling Muon to large LLMs.""",
        "answer": r"""**Which parameters**: orthogonalization only makes sense for a matrix acting as a linear map between hidden spaces (attention Q/K/V/O, MLP up/down; conv filters flattened to `(out, in·k·k)`). Scalars and vectors (biases, norm gains) have no matrix structure, and "orthogonalizing" a vector just normalizes it, discarding per-coordinate scale. **Embeddings** are lookup tables: each row is a separate token, updated sparsely, so the right geometry is per-row, and orthogonalizing would mix unrelated tokens' updates. The **output/unembedding** layer empirically does better with AdamW (per-class logit scales matter). All of these use AdamW alongside Muon.

**Why it helps**: gradient and momentum matrices in transformers are close to low-rank: a few singular directions dominate, so SGD/Adam updates mostly push along them. Setting all singular values to 1 amplifies the rare but useful directions, like a whitening preconditioner (it equals Shampoo without accumulation), and it is steepest descent under the spectral norm, which bounds per-step change of each layer's function. Reported results: lower loss at the same compute and faster speedruns than AdamW.

**Scaling issues** (Moonshot, "Muon is scalable for LLM training", 2025): add decoupled **weight decay** (otherwise weights and activation norms grow over long runs); **match update RMS** to AdamW ($0.2\sqrt{\max(m,n)}$ scale) so LR/WD transfer; NS needs the **full matrix**, so with ZeRO/FSDP-sharded gradients you must gather each matrix (extra communication and compute); attention-logit blow-up, handled in Kimi K2 by QK-clip (MuonClip).""",
        "key_points": [
            "Muon is for 2-D matrices acting as linear maps between hidden spaces; biases, gains, embeddings and usually the output head use AdamW",
            "vectors/scalars have no matrix structure; embeddings are per-token lookup rows with sparse updates",
            "gradient/momentum matrices are near low-rank; orthogonalizing equalizes singular values and boosts rare directions",
            "equivalent to Shampoo without accumulation / steepest descent under the spectral norm",
            "at scale: needs decoupled weight decay, update-RMS matching to AdamW, and full-matrix gathering under sharding",
        ],
        "links": [{"label": "Muon (Keller Jordan blog)", "url": "https://kellerjordan.github.io/posts/muon/"},
                  {"label": "Muon is Scalable (arXiv 2502.16982)", "url": "https://arxiv.org/abs/2502.16982"}],
    },
    {
        "id": "dl-invent-mup",
        "type": "intuition",
        "track": "dl",
        "concept": "Init & parametrization",
        "title": "Invent muP (hyperparameter transfer across width)",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""You tune Adam's learning rate on a width-256 transformer, then train a width-4096 model with the same LR under standard parametrization and it diverges. Explain why the optimal LR shifts with width, and invent a parametrization (how init variance and per-layer Adam LR scale with width $n$) such that the optimal hyperparameters stay put.""",
        "answer": r"""**Why it shifts**: Adam moves each weight entry by ~$\eta$ per step regardless of width. For a hidden layer $y = Wx$ with fan-in $n$, the gradient is an outer product $\delta x^\top$, so the update $\Delta W$ is **correlated with the incoming activations**: $(\Delta W x)_i$ sums $n$ aligned terms of size ~$\eta$, giving $\Theta(\eta n)$. The init term $Wx$ with variance-$1/n$ weights stays $\Theta(1)$ (random signs: $\sqrt n\cdot1/\sqrt n$). So the per-step change of activations grows linearly in width and the max stable LR shrinks like $1/n$, while the optimum for other layers does not; no single global LR transfers.

**Invention, μP** (Yang & Hu 2021; Tensor Programs V, Yang et al. 2022): require every layer's activations to change by $\Theta(1)$ per step as $n\to\infty$ (maximal feature learning). For Adam:
- hidden weights: init var $1/\text{fan\_in}$, LR $\propto 1/\text{fan\_in}$;
- input/embedding weights and biases: standard init, LR $\Theta(1)$ (their fan-in, e.g. the vocab one-hot, does not grow);
- output layer: multiplier $1/n$ (or init var $1/n^2$, often zero init), LR $\propto 1/n$, otherwise logits blow up as features align with the readout;
- attention logits scaled by $1/d_{head}$ instead of $1/\sqrt{d_{head}}$, because after training $q$ and $k$ become correlated, so $q\cdot k = \Theta(d)$.

Then the HP landscape is approximately width-invariant: tune on a small proxy and transfer zero-shot (**μTransfer**: tuned on a ~40M proxy, beat published GPT-3 6.7B numbers at ~7% of pretraining compute). Depth transfer needs extra rules (e.g. $1/\sqrt L$ residual-branch scaling).""",
        "key_points": [
            "Adam updates are ~lr per entry; Delta W is aligned with the input activations, so Delta W x grows like lr * width",
            "init contribution W x stays O(1) with 1/fan_in variance (random signs), so the stable LR under SP shrinks ~1/width",
            "muP: choose scalings so each layer's activations change Theta(1) per step (maximal feature learning)",
            "Adam muP: hidden LR ∝ 1/fan_in; output layer multiplier/LR ∝ 1/width; input/bias LR constant",
            "attention scaled by 1/d instead of 1/sqrt(d); enables tuning on a small proxy and zero-shot transfer (muTransfer)",
        ],
        "links": [{"label": "Tensor Programs V / muTransfer (arXiv 2203.03466)", "url": "https://arxiv.org/abs/2203.03466"}],
    },
    {
        "id": "dl-loss-of-plasticity",
        "type": "recall",
        "track": "dl",
        "concept": "Training dynamics",
        "title": "Loss of plasticity",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""What is loss of plasticity in continual or non-stationary training (including RL)? How does it differ from catastrophic forgetting, what measurable symptoms accompany it, and which fixes work?""",
        "answer": r"""**Definition**: a network trained on a long sequence of tasks, or on a non-stationary target (bootstrapped values in RL), gradually loses the *ability to learn new things*: on the $k$-th task it ends worse than a freshly initialized network would (Dohare et al. 2024, *Nature*; Lyle et al. 2023). Related: warm-starting from a model trained on part of the data generalizes worse than training from scratch (Ash & Adams 2020), and the "primacy bias" in deep RL (Nikishin et al. 2022). **Catastrophic forgetting** is the opposite failure: losing *old* tasks while still learning new ones.

**Symptoms**: a growing fraction of dead/dormant units (ReLU units that never fire; "dormant neurons", Sokar et al. 2023); falling effective rank of the features; growing weight norms; increasing sharpness / worse conditioning; saturated activations and pre-activation drift.

**Fixes**: **continual backprop**: keep reinitializing a small fraction of low-utility units (Dohare et al.); **shrink-and-perturb** (scale weights by $\lambda<1$, add noise); **L2 toward the initial weights** rather than toward 0 (regenerative regularization); **resets** of the last layers in RL, with the replay buffer preserving knowledge; ReDo (recycle dormant neurons); LayerNorm and weight decay to control norms; activations like CReLU that cannot die completely. Plain L2 helps partially and dropout does not; Adam with default betas can worsen it in RL, where its stale second-moment estimates lag the shifts.""",
        "key_points": [
            "networks trained on many sequential/non-stationary tasks lose the ability to fit new tasks, ending worse than a fresh init",
            "different from catastrophic forgetting, which is losing performance on old tasks",
            "symptoms: dead/dormant units, lower feature effective rank, growing weight norms, sharper/ill-conditioned landscape",
            "fixes: continual backprop / reinitializing low-utility units, shrink-and-perturb, L2 toward init",
            "in RL: periodic resets of later layers (primacy bias) and recycling dormant neurons",
        ],
        "links": [{"label": "Dohare et al. (arXiv 2306.13812)", "url": "https://arxiv.org/abs/2306.13812"},
                  {"label": "Dormant neurons in RL (arXiv 2302.12902)", "url": "https://arxiv.org/abs/2302.12902"}],
    },
    {
        "id": "dl-dead-relu",
        "type": "recall",
        "track": "dl",
        "concept": "Activations",
        "title": "Dead ReLUs: cause, detection, fixes",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""What is a dead ReLU? How does a unit die, how do you detect dead units in a trained network, and how do you prevent or repair them?""",
        "answer": r"""A ReLU unit is dead when its pre-activation $w^\top x + b < 0$ for (essentially) every input in the data distribution. Its output is always 0 and its local gradient is 0 for every input, so $w$ and $b$ receive no gradient and never recover, unless upstream features happen to shift it back.

**How it happens**: a large update (high LR, gradient spike, no clipping) pushes $b$ strongly negative or rotates $w$ away from the data; large negative bias init or a bad init scale; input distribution shift in continual / RL settings.

**Detection**: over a large batch or validation set, compute per-unit the fraction of inputs with positive activation; units at 0% are dead (near 0% = dormant). Equivalently, rows of $W$ whose gradient is exactly zero for many steps. Track the dead fraction over training; a jump after a loss spike is a typical signature.

**Prevention**: He init with zero (or small positive) bias; moderate LR with warmup; gradient clipping; normalization before the activation (BN/LN keeps pre-activations centered, so about half are active); activations with nonzero negative-side gradient (LeakyReLU, PReLU, ELU, GELU, SiLU). **Repair**: reinitialize dead units' incoming weights (and zero their outgoing weights so the function is unchanged), as in ReDo or continual backprop.""",
        "key_points": [
            "pre-activation is negative for all inputs, so output and gradient are zero everywhere and the unit never updates",
            "caused by large updates/LR or gradient spikes pushing the bias negative, or bad init",
            "detect by measuring the per-unit fraction of inputs with positive activation (0% = dead)",
            "prevent with He init, lower LR/warmup/clipping, normalization before the activation, or leaky/smooth activations",
            "repair by reinitializing dead units (e.g. ReDo, continual backprop)",
        ],
    },
    {
        "id": "dl-receptive-field",
        "type": "puzzle",
        "track": "dl",
        "concept": "Convolutions",
        "title": "Receptive field of a conv stack",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""A CNN applies, in order: conv 3×3 stride 1; conv 3×3 stride 2; conv 3×3 stride 1; max-pool 2×2 stride 2; conv 3×3 stride 1. No dilation. What is the receptive field (side length, in input pixels) of one unit of the final layer?""",
        "final_answer": "19",
        "accept": ["19", "19x19", "19 x 19"],
        "answer": r"""Track the receptive field $r$ and the jump $j$ (input-pixel distance between adjacent units of the current layer): $r \leftarrow r + (k-1)\,j$, then $j \leftarrow j\cdot s$.

| layer | k | s | r | j after |
|---|---|---|---|---|
| input | | | 1 | 1 |
| conv 3, s1 | 3 | 1 | 1 + 2·1 = 3 | 1 |
| conv 3, s2 | 3 | 2 | 3 + 2·1 = 5 | 2 |
| conv 3, s1 | 3 | 1 | 5 + 2·2 = 9 | 2 |
| pool 2, s2 | 2 | 2 | 9 + 1·2 = 11 | 4 |
| conv 3, s1 | 3 | 1 | 11 + 2·4 = **19** | 4 |

Downsampling early multiplies the growth of every later layer. Note the *effective* receptive field is much smaller than the theoretical one: gradient contributions are roughly Gaussian-distributed around the center (Luo et al. 2016). Also: three stacked 3×3 convs see 7×7 with $27C^2$ weights instead of $49C^2$ for one 7×7, plus two extra nonlinearities (the VGG argument).""",
        "links": [{"label": "Effective receptive field (arXiv 1701.04128)", "url": "https://arxiv.org/abs/1701.04128"}],
    },
    {
        "id": "dl-depthwise-separable",
        "type": "math",
        "track": "dl",
        "concept": "Convolutions",
        "title": "Depthwise-separable conv: params, FLOPs, real speed",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Compare the parameter count and multiply-adds of a standard $k\times k$ convolution ($C_{in}\to C_{out}$, $H\times W$ output, no bias) with a depthwise-separable replacement (depthwise $k\times k$ + pointwise $1\times1$). Evaluate for $k=3$, $C_{in}=C_{out}=256$, $56\times56$ output. Why is the GPU speedup usually far below the FLOP ratio?""",
        "answer": r"""Standard: params $k^2C_{in}C_{out}$, MACs $k^2C_{in}C_{out}HW$. Depthwise: $k^2C_{in}$ params (one filter per channel), $k^2C_{in}HW$ MACs. Pointwise: $C_{in}C_{out}$ params, $C_{in}C_{out}HW$ MACs. Ratio separable/standard $= \frac1{C_{out}} + \frac1{k^2}$.

Numbers: standard $9\cdot256\cdot256 = 589{,}824$ params, $\times3136 = 1.85$ G MACs. Separable $2{,}304 + 65{,}536 = 67{,}840$ params, $\approx0.213$ G MACs. Ratio $1/256 + 1/9 \approx 0.115$, about **8.7× fewer** params and FLOPs.

Why the speedup is smaller on GPUs: the depthwise conv has very low **arithmetic intensity**: each loaded input value is used only $k^2$ times and there is no reduction across channels, so it is memory-bandwidth-bound and cannot use tensor-core GEMMs efficiently. The pointwise conv is a GEMM, but the extra intermediate activation tensor is written and read between the two ops, and small per-layer work raises launch overhead. So MobileNet-style models have far fewer FLOPs but not proportionally lower GPU latency; the gains are larger on CPUs and mobile. Modeling cost: spatial and cross-channel mixing are factorized, which is usually compensated by wider/expanded blocks (MobileNetV2 inverted residuals).""",
        "key_points": [
            "standard conv: k^2 * C_in * C_out params, times H*W for MACs",
            "separable: k^2 * C_in (depthwise) + C_in * C_out (pointwise); ratio 1/C_out + 1/k^2",
            "example: 589,824 vs 67,840 params, ~1.85 G vs ~0.21 G MACs, about 8.7x fewer",
            "depthwise conv has low arithmetic intensity and is memory-bandwidth-bound, so GPU speedup is far below the FLOP ratio",
        ],
        "links": [{"label": "MobileNets (arXiv 1704.04861)", "url": "https://arxiv.org/abs/1704.04861"}],
    },
    {
        "id": "dl-attention-vs-conv",
        "type": "recall",
        "track": "dl",
        "concept": "Convolutions",
        "title": "Inductive bias: convolution vs self-attention",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Contrast the inductive biases of a convolution layer and a self-attention layer. Why do ViTs need more data (or heavier augmentation) than CNNs, and can attention represent convolution?""",
        "answer": r"""**Convolution**: locality ($k\times k$ window), weight sharing across positions → translation equivariance, and fixed, content-independent mixing weights. The receptive field grows only linearly with depth (faster with striding). Cost $O(n\,k^2C^2)$ for $n$ positions.

**Self-attention**: mixing weights are **content-dependent** ($\mathrm{softmax}(q^\top k/\sqrt d)$), the receptive field is **global** from the first layer, and the layer is **permutation-equivariant**: without positional encodings it does not know the image's geometry, so locality and translation structure must be learned from position embeddings and data. Cost $O(n^2d)$ in sequence length.

**Data hunger**: fewer built-in priors means higher variance at small data. ViT trained from scratch on ImageNet-1k trails ResNets, but overtakes them when pre-trained on ImageNet-21k / JFT-300M (Dosovitskiy et al. 2021); DeiT closes the gap at 1k scale with strong augmentation, regularization and distillation from a CNN teacher.

**Expressivity**: multi-head self-attention with $N_h$ heads and relative positional encodings can express any convolution with kernel $\sqrt{N_h}\times\sqrt{N_h}$ (e.g. 9 heads → 3×3), and trained early-layer heads often attend locally like convs (Cordonnier et al. 2020). Hybrids reintroduce the bias cheaply: conv stems/patchify, local windows (Swin), relative position biases.""",
        "key_points": [
            "conv: locality, weight sharing, translation equivariance, fixed content-independent weights, receptive field grows with depth",
            "attention: content-dependent weights, global receptive field in one layer, permutation-equivariant without positional encodings, O(n^2) cost",
            "weaker priors mean ViTs need large pretraining data or strong augmentation/distillation (DeiT) to match CNNs",
            "multi-head attention with relative positions can express a convolution (sqrt(N_h) x sqrt(N_h) kernel with N_h heads)",
        ],
        "links": [{"label": "Cordonnier et al. 2020 (arXiv 1911.03584)", "url": "https://arxiv.org/abs/1911.03584"},
                  {"label": "ViT (arXiv 2010.11929)", "url": "https://arxiv.org/abs/2010.11929"}],
    },
    {
        "id": "dl-invent-lstm-gating",
        "type": "intuition",
        "track": "dl",
        "concept": "Recurrent nets",
        "title": "Invent LSTM gating",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""A vanilla RNN $h_t = \tanh(Wh_{t-1} + Ux_t)$ cannot carry information across 100 steps. Invent an architectural fix, show via the gradient path why it works, and give one initialization trick that matters.""",
        "answer": r"""The problem: $\partial h_t/\partial h_{t-1} = \mathrm{diag}(1-h_t^2)\,W$, so a gradient over $T$ steps is a product of $T$ such matrices, which shrinks or blows up exponentially.

**Fix**: add a memory cell updated **additively**, with **multiplicative gates** that decide what to keep, write and read:
$$c_t = f_t\odot c_{t-1} + i_t\odot g_t,\qquad h_t = o_t\odot\tanh(c_t),$$
with $f, i, o = \sigma(\cdot)$ and $g = \tanh(\cdot)$ of $[x_t, h_{t-1}]$. Along the cell path $\partial c_t/\partial c_{t-1} = \mathrm{diag}(f_t)$ (plus indirect terms through $h_{t-1}$): no repeated multiplication by $W$ and $\tanh'$. When $f\approx1$, information and gradient pass through many steps nearly unchanged (Hochreiter & Schmidhuber's "constant error carousel"; the forget gate was added later by Gers et al. 2000 so the cell can also reset). The gates make retention **data-dependent**.

**Init trick**: set the forget-gate bias to ~1 (or larger), so $f\approx\sigma(1)\approx0.73$ at the start and memory is on by default (Jozefowicz et al. 2015 found it made the LSTM competitive with the best architectures in their large search). Gradient clipping still handles occasional explosions.

Connections: GRU merges cell and state, $h_t = (1-z_t)h_{t-1} + z_t\tilde h_t$; residual connections are the depth analogue (identity path); modern gated linear RNNs/SSMs (e.g. Mamba's input-dependent decay) use the same gated additive recurrence.""",
        "key_points": [
            "vanilla RNN gradient is a product of diag(tanh') W over time steps, so it vanishes or explodes",
            "add a cell state updated additively: c_t = f*c_{t-1} + i*g, with sigmoid gates for keep, write, read",
            "along the cell path dc_t/dc_{t-1} = diag(f), so with f ≈ 1 gradients persist across many steps",
            "initialize the forget-gate bias to about 1 so memory is retained by default",
            "same idea as residual connections (identity path) and gated linear RNNs / SSMs",
        ],
    },
]
