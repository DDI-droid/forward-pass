# Reference examples of every item type. Files starting with "_" are not built into the app.
# Copy this shape. Use r"""...""" raw strings for anything with LaTeX backslashes.

ITEMS = [
    {
        "id": "example-softmax-stable",
        "type": "code",
        "track": "dl",
        "concept": "Activations",
        "title": "Numerically stable softmax",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `softmax(x, axis=-1)` for a NumPy array of any shape.

It must not overflow for large inputs: `softmax(np.array([1000., 1001.]))` must return finite values.

$$\mathrm{softmax}(x)_i = \frac{e^{x_i - m}}{\sum_j e^{x_j - m}},\quad m = \max_j x_j$$

**Example**
```
softmax(np.array([0., 0.]))  ->  array([0.5, 0.5])
```""",
        "starter": "def softmax(x, axis=-1):\n    import numpy as np\n    pass\n",
        "solution": "def softmax(x, axis=-1):\n    import numpy as np\n    x = np.asarray(x, dtype=float)\n    z = x - x.max(axis=axis, keepdims=True)\n    e = np.exp(z)\n    return e / e.sum(axis=axis, keepdims=True)\n",
        "tests": [
            {"call": "softmax(np.array([0., 0.]))", "expect": "np.array([0.5, 0.5])"},
            {"call": "softmax(np.array([1000., 1001.]))", "expect": "np.array([0.26894142, 0.73105858])", "tol": 1e-6},
            {"call": "softmax(np.array([[1., 2., 3.], [1., 1., 1.]])).sum(axis=-1)", "expect": "np.array([1., 1.])", "hidden": True},
            {"call": "softmax(np.random.randn(4, 5), axis=0)", "check": "out.shape == (4, 5) and np.allclose(out.sum(axis=0), 1)", "hidden": True},
        ],
        "answer": r"""Subtract the max before exponentiating: softmax is invariant to adding a constant to every logit, and after the shift the largest exponent is $e^0 = 1$, so nothing overflows. Underflow of tiny terms to 0 is harmless. Cost $O(n)$. In log space use log-sum-exp the same way.""",
        "links": [{"label": "Related: LogSumExp", "url": "https://en.wikipedia.org/wiki/LogSumExp"}],
    },
    {
        "id": "example-why-scale-attention",
        "type": "recall",
        "track": "transformers",
        "concept": "Attention",
        "title": "Why divide attention logits by sqrt(d_k)?",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Why does scaled dot-product attention divide $QK^\top$ by $\sqrt{d_k}$? What goes wrong without it?""",
        "answer": r"""If the components of $q$ and $k$ are independent with mean 0 and variance 1, then $q\cdot k = \sum_{i=1}^{d_k} q_i k_i$ has variance $d_k$. Logits therefore grow like $\sqrt{d_k}$, softmax saturates toward one-hot, and its gradient $\mathrm{diag}(p) - pp^\top$ goes to ~0 almost everywhere, so learning stalls. Dividing by $\sqrt{d_k}$ restores unit variance at initialization. It is a temperature; alternatives include QK-norm or learned temperature.""",
        "key_points": [
            "q·k is a sum of d_k terms, so its variance scales with d_k (std ~ sqrt(d_k))",
            "large logits saturate softmax toward one-hot",
            "saturated softmax has vanishing gradients, which slows or stalls training",
            "dividing by sqrt(d_k) keeps logit variance ~1 at init (acts as a temperature)",
        ],
    },
    {
        "id": "example-ce-softmax-grad",
        "type": "math",
        "track": "dl",
        "concept": "Backprop",
        "title": "Gradient of softmax cross-entropy",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Let $p = \mathrm{softmax}(z)$ and $L = -\log p_y$ for a true class $y$. Derive $\partial L / \partial z$.""",
        "answer": r"""$L = -z_y + \log \sum_j e^{z_j}$. Differentiating, $\frac{\partial L}{\partial z_i} = -\mathbb{1}[i=y] + \frac{e^{z_i}}{\sum_j e^{z_j}} = p_i - \mathbb{1}[i=y]$. So $\nabla_z L = p - e_y$: predicted minus one-hot. Bounded in $[-1,1]$, which is why the fused op is stable.""",
        "key_points": [
            "rewrite L = -z_y + logsumexp(z)",
            "derivative of logsumexp is softmax p",
            "result: dL/dz = p - one_hot(y)",
        ],
    },
    {
        "id": "example-invent-residual",
        "type": "intuition",
        "track": "dl",
        "concept": "Architectures",
        "title": "Invent the residual connection",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""A 56-layer plain network has *higher training* error than a 20-layer one. It is not overfitting. Propose a minimal architectural change that guarantees the deeper net can do at least as well, and explain why it also helps optimization.""",
        "answer": r"""Let each block learn a residual: $y = x + F(x)$. If extra layers are not useful, $F \to 0$ gives the identity, so depth can never hurt representational capacity. For optimization, $\partial y / \partial x = I + \partial F/\partial x$: the identity term gives gradients a direct path back through every block, avoiding the multiplicative shrinkage of deep plain stacks. Pair it with normalization and init so $F$ starts small.""",
        "key_points": [
            "add a skip: y = x + F(x), so blocks learn residuals",
            "identity is easy to represent (F=0), so a deeper net is at least as good as a shallower one",
            "Jacobian I + dF/dx gives an unobstructed gradient path, fixing vanishing gradients in depth",
        ],
    },
    {
        "id": "example-hh-before-ht",
        "type": "puzzle",
        "track": "probability",
        "concept": "Expectation",
        "title": "Expected flips to see HH",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Flip a fair coin until you see two heads in a row. What is the expected number of flips?""",
        "final_answer": "6",
        "accept": ["6", "6.0"],
        "answer_tol": 1e-9,
        "answer": r"""Let $E_0$ be the expected remaining flips from scratch and $E_1$ after one H. $E_1 = 1 + \tfrac12\cdot 0 + \tfrac12 E_0$ and $E_0 = 1 + \tfrac12 E_1 + \tfrac12 E_0$. Solving: $E_0 = 6$. (For HT the answer is 4: HH can overlap with itself, which delays it.)""",
    },
]
