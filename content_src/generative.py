# Generative models track: VAEs, GANs, diffusion, score SDEs, guidance, flow matching,
# normalizing flows, autoregressive models, evaluation. See CONTENT_SPEC.md.

_CPL_REF = '''
def _cpl_case(seed, B, D, scale=1.0):
    g = np.random.default_rng(seed)
    mask = (np.arange(D) % 2 == seed % 2).astype(float)
    return (g.standard_normal((B, D)), mask, scale * g.standard_normal((D, D)), g.standard_normal(D),
            scale * g.standard_normal((D, D)), g.standard_normal(D))

def _cpl_row(x, mask, Ws, bs, Wt, bt):
    # scalar-loop reference of one coupling layer on a single row
    D = len(x)
    xa = [x[i] * mask[i] for i in range(D)]
    y = []
    for j in range(D):
        if mask[j] == 1:
            y.append(x[j])
        else:
            s = math.tanh(sum(xa[i] * Ws[i, j] for i in range(D)) + bs[j])
            t = sum(xa[i] * Wt[i, j] for i in range(D)) + bt[j]
            y.append(x[j] * math.exp(s) + t)
    return np.array(y)

def _fd_logdet(x, mask, Ws, bs, Wt, bt, h=1e-6):
    out = []
    for row in x:
        D = len(row)
        J = np.zeros((D, D))
        for k in range(D):
            e = np.zeros(D); e[k] = h
            J[:, k] = (_cpl_row(row + e, mask, Ws, bs, Wt, bt) - _cpl_row(row - e, mask, Ws, bs, Wt, bt)) / (2 * h)
        out.append(np.log(abs(np.linalg.det(J))))
    return np.array(out)

def _ref_logprob(x, mask, Ws, bs, Wt, bt):
    D = x.shape[1]
    ys = np.array([_cpl_row(r, mask, Ws, bs, Wt, bt) for r in x])
    return -0.5 * (ys ** 2).sum(1) - 0.5 * D * np.log(2 * np.pi) + _fd_logdet(x, mask, Ws, bs, Wt, bt)
'''

_FID_REF = '''
def _feats(seed, n, d, shift=0.0, mix=None):
    g = np.random.default_rng(seed)
    A = g.standard_normal((d, d)) if mix is None else mix
    return g.standard_normal((n, d)) @ A + shift

def _fid_ref(a, b):
    # independent route: symmetric square roots via eigh
    m1, m2 = a.mean(0), b.mean(0)
    S1 = np.atleast_2d(np.cov(a, rowvar=False)); S2 = np.atleast_2d(np.cov(b, rowvar=False))
    w, V = np.linalg.eigh(S1)
    R = V @ np.diag(np.sqrt(np.clip(w, 0, None))) @ V.T
    M = R @ S2 @ R
    w2 = np.linalg.eigvalsh((M + M.T) / 2)
    return float(((m1 - m2) ** 2).sum() + np.trace(S1) + np.trace(S2) - 2 * np.sqrt(np.clip(w2, 0, None)).sum())
'''

ITEMS = [
    # ------------------------------------------------------------------ code
    {
        "id": "gen-vae-reparam-kl",
        "type": "code",
        "track": "generative",
        "concept": "VAEs",
        "title": "VAE reparameterized sample and Gaussian KL",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""A VAE encoder outputs a diagonal Gaussian $q(z\mid x) = \mathcal N(\mu, \mathrm{diag}(\sigma^2))$ parameterized by `mu` and `log_var` $= \log\sigma^2$.

Implement `reparam_and_kl(mu, log_var, eps)` returning a tuple `(z, kl)`:
- `z = mu + sigma * eps` with $\sigma = \exp(\tfrac12 \log\sigma^2)$ (the noise `eps` is given, so the result is deterministic),
- `kl` = closed-form $\mathrm{KL}\big(\mathcal N(\mu,\sigma^2)\,\|\,\mathcal N(0, I)\big)$ **summed over the latent dimension**, one value per row.

$$\mathrm{KL} = \tfrac12 \sum_{d}\big(\mu_d^2 + \sigma_d^2 - 1 - \log\sigma_d^2\big)$$

Inputs: `mu`, `log_var`, `eps` are float arrays of shape `(B, D)`. Output: `z` shape `(B, D)`, `kl` shape `(B,)`.

**Example**
```
reparam_and_kl(np.array([[1., 2.]]), np.zeros((1, 2)), np.zeros((1, 2)))
  -> (array([[1., 2.]]), array([2.5]))
```""",
        "starter": "def reparam_and_kl(mu, log_var, eps):\n    import numpy as np\n    pass\n",
        "solution": "def reparam_and_kl(mu, log_var, eps):\n    import numpy as np\n    mu = np.asarray(mu, dtype=float)\n    log_var = np.asarray(log_var, dtype=float)\n    eps = np.asarray(eps, dtype=float)\n    z = mu + np.exp(0.5 * log_var) * eps\n    kl = 0.5 * np.sum(mu ** 2 + np.exp(log_var) - 1.0 - log_var, axis=-1)\n    return z, kl\n",
        "tests": [
            {"call": "reparam_and_kl(np.array([[1., 2.]]), np.zeros((1, 2)), np.zeros((1, 2)))", "expect": "(np.array([[1., 2.]]), np.array([2.5]))"},
            {"call": "reparam_and_kl(np.zeros((1, 2)), np.zeros((1, 2)), np.array([[1., -1.]]))", "expect": "(np.array([[1., -1.]]), np.array([0.]))"},
            {"call": "reparam_and_kl(np.array([[0.]]), np.array([[np.log(4.)]]), np.array([[0.5]]))", "expect": "(np.array([[1.]]), np.array([0.8068528194400547]))", "hidden": True},
            {"call": "reparam_and_kl(np.random.randn(3, 4), np.random.randn(3, 4), np.random.randn(3, 4))", "check": "out[0].shape == (3, 4) and out[1].shape == (3,) and bool(np.all(out[1] >= 0))", "hidden": True},
            {"call": "reparam_and_kl(np.array([[0., 0.], [3., 0.]]), np.array([[-2., 2.], [0., 0.]]), np.ones((2, 2)))", "expect": "(np.array([[np.exp(-1.), np.exp(1.)], [4., 1.]]), np.array([0.5*(np.exp(-2.)+np.exp(2.)-2.), 4.5]))", "hidden": True},
        ],
        "answer": r"""Sampling $z \sim q_\phi(z\mid x)$ is not differentiable in $\phi$, but $z = \mu_\phi + \sigma_\phi \odot \epsilon$ with $\epsilon \sim \mathcal N(0,I)$ moves the randomness into an input, so $\partial z/\partial\mu = 1$ and $\partial z/\partial\sigma = \epsilon$ and gradients flow through the encoder. Parameterize $\log\sigma^2$ (unconstrained, so $\sigma > 0$ for free).

The KL is analytic for two Gaussians: per dimension $\tfrac12(\mu^2+\sigma^2-1-\log\sigma^2)$, which is zero only at $\mu=0,\sigma=1$. Sum over latent dims (not mean) so it matches the log-likelihood term, which is also summed over data dims; averaging one and summing the other silently changes the effective $\beta$. Cost $O(BD)$.

Why reparameterize instead of the score-function (REINFORCE) estimator $\mathbb E[f(z)\nabla_\phi\log q_\phi(z)]$: the pathwise gradient uses $\nabla_z f$, while REINFORCE only sees values of $f$, so its variance grows with $|f|$ and with dimension (the bayes track works the numbers). Reparameterization needs a continuous, reparameterizable $q$ (location-scale, or implicit reparameterization) and a differentiable $f$. For discrete latents use REINFORCE with baselines/control variates, Gumbel-softmax relaxations (biased, temperature-controlled) or straight-through estimators (as in VQ-VAE).""",
        "links": [{"label": "Kingma & Welling 2013 (VAE)", "url": "https://arxiv.org/abs/1312.6114"}],
    },
    {
        "id": "gen-vae-elbo-bernoulli",
        "type": "code",
        "track": "generative",
        "concept": "VAEs",
        "title": "ELBO with a Bernoulli decoder (stable, with beta)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `elbo_bernoulli(x, logits, mu, log_var, beta=1.0)` returning the per-example (beta-)ELBO

$$\mathcal L(x) = \underbrace{\sum_{d} \big[x_d \log \sigma(\ell_d) + (1-x_d)\log(1-\sigma(\ell_d))\big]}_{\log p(x\mid z)} \;-\; \beta\,\underbrace{\tfrac12 \sum_k \big(\mu_k^2 + e^{v_k} - 1 - v_k\big)}_{\mathrm{KL}(q(z\mid x)\,\|\,\mathcal N(0,I))}$$

where $\ell$ are decoder logits and $v$ = `log_var`.

- `x`, `logits`: shape `(B, D)`, `x` in $\{0,1\}$ (or $[0,1]$).
- `mu`, `log_var`: shape `(B, K)`.
- Return shape `(B,)`.
- Must be numerically stable: logits of $\pm 1000$ must give finite results. Do not compute `log(sigmoid(l))` directly.

**Example**
```
elbo_bernoulli(np.array([[1., 0.]]), np.zeros((1, 2)), np.zeros((1, 1)), np.zeros((1, 1)))
  -> array([-1.38629436])   # 2 * log(1/2), KL = 0
```""",
        "starter": "def elbo_bernoulli(x, logits, mu, log_var, beta=1.0):\n    import numpy as np\n    pass\n",
        "solution": "def elbo_bernoulli(x, logits, mu, log_var, beta=1.0):\n    import numpy as np\n    x = np.asarray(x, dtype=float)\n    l = np.asarray(logits, dtype=float)\n    mu = np.asarray(mu, dtype=float)\n    lv = np.asarray(log_var, dtype=float)\n    # log p(x|z) = x*l - softplus(l)\n    rec = np.sum(x * l - np.logaddexp(0.0, l), axis=-1)\n    kl = 0.5 * np.sum(mu ** 2 + np.exp(lv) - 1.0 - lv, axis=-1)\n    return rec - beta * kl\n",
        "tests": [
            {"call": "elbo_bernoulli(np.array([[1., 0.]]), np.zeros((1, 2)), np.zeros((1, 1)), np.zeros((1, 1)))", "expect": "np.array([-1.3862943611198906])"},
            {"call": "elbo_bernoulli(np.array([[1., 0., 1.]]), np.array([[2., -1., 0.5]]), np.array([[0.5, -0.5]]), np.array([[0., np.log(0.25)]]))", "expect": "np.array([-1.4824138633012474])"},
            {"call": "elbo_bernoulli(np.array([[1., 0., 1.]]), np.array([[2., -1., 0.5]]), np.array([[0.5, -0.5]]), np.array([[0., np.log(0.25)]]), beta=2.0)", "expect": "np.array([-2.0505610438611925])", "hidden": True},
            {"call": "elbo_bernoulli(np.array([[1., 0.], [0., 1.]]), np.array([[1000., -1000.], [1000., 0.]]), np.zeros((2, 1)), np.zeros((2, 1)))", "expect": "np.array([0., -1000. - np.log(2.)])", "hidden": True},
            {"call": "elbo_bernoulli(np.array([[1., 1.]]), np.array([[-1000., 3.]]), np.zeros((1, 3)), np.zeros((1, 3)))", "check": "np.all(np.isfinite(out)) and abs(out[0] - (-1000. - np.log1p(np.exp(-3.)))) < 1e-6", "hidden": True},
        ],
        "answer": r"""Use $\log\sigma(\ell) = -\mathrm{softplus}(-\ell)$ and $\log(1-\sigma(\ell)) = -\mathrm{softplus}(\ell)$, which combine to $x\ell - \mathrm{softplus}(\ell)$, with $\mathrm{softplus}(\ell) = \log(1+e^{\ell})$ computed as `np.logaddexp(0, l)`. That is the negative of BCE-with-logits.

The ELBO is $\mathbb E_q[\log p(x\mid z)] - \mathrm{KL}(q\,\|\,p)$; here the expectation uses one reparameterized $z$ (the logits). $\beta > 1$ (beta-VAE) trades reconstruction for a tighter rate and more factorized latents; $\beta < 1$ or KL annealing from 0 fights posterior collapse. Sum over data dims and latent dims consistently. Train by maximizing the mean ELBO over the batch. A Gaussian decoder with fixed variance instead gives an MSE term scaled by $1/(2\sigma^2)$, and that scale acts like $\beta$.""",
    },
    {
        "id": "gen-gan-losses",
        "type": "code",
        "track": "generative",
        "concept": "GANs",
        "title": "GAN losses: minimax vs non-saturating generator",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""The discriminator outputs **logits**; $D(x) = \sigma(\text{logit})$. Implement `gan_losses(d_real, d_fake)` where `d_real`, `d_fake` are 1-D arrays of logits on real and generated samples. Return a dict with:

- `"d_loss"`: $-\mathbb E[\log D(x)] - \mathbb E[\log(1-D(G(z)))]$ (batch means),
- `"g_minimax"`: $\mathbb E[\log(1 - D(G(z)))]$, the original generator objective (G **minimizes** it),
- `"g_nonsat"`: $-\mathbb E[\log D(G(z))]$, the non-saturating generator loss,
- `"grad_minimax"`: per-sample derivative of $\log(1-\sigma(f))$ w.r.t. the fake logit $f$ (array, same shape as `d_fake`),
- `"grad_nonsat"`: per-sample derivative of $-\log\sigma(f)$ w.r.t. $f$ (array).

Must be stable for logits of magnitude 1000 (use softplus identities).

**Example**
```
gan_losses(np.array([0.]), np.array([0.]))
  -> {"d_loss": 1.386294, "g_minimax": -0.693147, "g_nonsat": 0.693147,
      "grad_minimax": array([-0.5]), "grad_nonsat": array([-0.5])}
```""",
        "starter": "def gan_losses(d_real, d_fake):\n    import numpy as np\n    pass\n",
        "solution": "def gan_losses(d_real, d_fake):\n    import numpy as np\n    r = np.asarray(d_real, dtype=float)\n    f = np.asarray(d_fake, dtype=float)\n    sp = lambda u: np.logaddexp(0.0, u)\n    sig = lambda u: 0.5 * (1.0 + np.tanh(0.5 * u))\n    return {\n        \"d_loss\": float(np.mean(sp(-r)) + np.mean(sp(f))),\n        \"g_minimax\": float(np.mean(-sp(f))),\n        \"g_nonsat\": float(np.mean(sp(-f))),\n        \"grad_minimax\": -sig(f),\n        \"grad_nonsat\": sig(f) - 1.0,\n    }\n",
        "tests": [
            {"call": "gan_losses(np.array([0.]), np.array([0.]))", "expect": "{'d_loss': 1.3862943611198906, 'g_minimax': -0.6931471805599453, 'g_nonsat': 0.6931471805599453, 'grad_minimax': np.array([-0.5]), 'grad_nonsat': np.array([-0.5])}"},
            {"call": "gan_losses(np.array([2., -1.]), np.array([-3., 0.5]))", "expect": "{'d_loss': 1.2314270171575221, 'g_minimax': -0.5113321678769244, 'g_nonsat': 1.7613321678769243, 'grad_minimax': np.array([-0.04742587317756678, -0.6224593312018546]), 'grad_nonsat': np.array([-0.9525741268224333, -0.3775406687981454])}"},
            {"call": "gan_losses(np.array([5.]), np.array([-10.]))['grad_minimax']", "expect": "np.array([-4.5397868702434395e-05])", "tol": 1e-9, "hidden": True},
            {"call": "gan_losses(np.array([5.]), np.array([-10.]))['grad_nonsat']", "expect": "np.array([-0.9999546021312976])", "hidden": True},
            {"call": "gan_losses(np.array([1000., -1000.]), np.array([-1000., 1000.]))", "check": "abs(out['d_loss'] - 1000.) < 1e-6 and abs(out['g_nonsat'] - 500.) < 1e-6 and abs(out['g_minimax'] + 500.) < 1e-6", "hidden": True},
        ],
        "answer": r"""With logits $f$: $\log D = -\mathrm{softplus}(-f)$, $\log(1-D) = -\mathrm{softplus}(f)$. So $d_\text{loss} = \overline{\mathrm{sp}(-r)} + \overline{\mathrm{sp}(f)}$ (BCE with labels 1 for real, 0 for fake).

Gradients: $\frac{d}{df}\log(1-\sigma(f)) = -\sigma(f)$ and $\frac{d}{df}[-\log\sigma(f)] = \sigma(f) - 1$. Early in training D easily rejects fakes ($f \ll 0$, $\sigma(f)\approx 0$): the minimax gradient $\approx 0$ (it saturates exactly when G is worst), while the non-saturating gradient $\approx -1$, strong. Both losses have the same fixed point ($D = 1/2$ at $p_g = p_\text{data}$), but the non-saturating game no longer minimizes JS divergence; with an optimal D it minimizes $\mathrm{KL}(p_g\|p_\text{data}) - 2\,\mathrm{JS}$, which is mode-seeking. Pitfalls: computing `log(sigmoid(f))` directly gives `-inf` at $|f| = 1000$.""",
        "links": [{"label": "Goodfellow et al. 2014 (GAN)", "url": "https://arxiv.org/abs/1406.2661"}],
    },
    {
        "id": "gen-noise-schedules",
        "type": "code",
        "track": "generative",
        "concept": "Diffusion",
        "title": "Linear and cosine noise schedules (alpha-bar)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `alpha_bar_schedule(T, kind, beta_start=1e-4, beta_end=0.02, s=0.008)` returning a float array `ab` of length `T + 1` with `ab[0] = 1` and `ab[t]` $= \bar\alpha_t$ for $t = 1..T$.

- `kind == "linear"` (DDPM): $\beta_t$ = `np.linspace(beta_start, beta_end, T)` for $t=1..T$, and $\bar\alpha_t = \prod_{i=1}^{t}(1-\beta_i)$.
- `kind == "cosine"` (improved DDPM): $f(t) = \cos^2\!\Big(\frac{t/T + s}{1+s}\cdot\frac{\pi}{2}\Big)$ and $\bar\alpha_t = f(t)/f(0)$ for $t = 0..T$. Do **not** clip.

**Example**
```
alpha_bar_schedule(2, "linear", beta_start=0.1, beta_end=0.3) -> array([1.  , 0.9 , 0.63])
alpha_bar_schedule(2, "cosine", s=0.0)                         -> array([1. , 0.5, 0. ])  # last ~3.7e-33
```""",
        "starter": "def alpha_bar_schedule(T, kind, beta_start=1e-4, beta_end=0.02, s=0.008):\n    import numpy as np\n    pass\n",
        "solution": "def alpha_bar_schedule(T, kind, beta_start=1e-4, beta_end=0.02, s=0.008):\n    import numpy as np\n    if kind == \"linear\":\n        betas = np.linspace(beta_start, beta_end, T)\n        return np.concatenate([[1.0], np.cumprod(1.0 - betas)])\n    if kind == \"cosine\":\n        t = np.arange(T + 1, dtype=float)\n        f = np.cos(((t / T + s) / (1.0 + s)) * np.pi / 2.0) ** 2\n        return f / f[0]\n    raise ValueError(kind)\n",
        "tests": [
            {"call": "alpha_bar_schedule(2, 'linear', beta_start=0.1, beta_end=0.3)", "expect": "np.array([1., 0.9, 0.63])"},
            {"call": "alpha_bar_schedule(2, 'cosine', s=0.0)", "expect": "np.array([1., 0.5, 0.])"},
            {"call": "alpha_bar_schedule(4, 'cosine')", "expect": "np.array([1.0, 0.8470121613269047, 0.49384359044063775, 0.1442721023857358, 3.749982237642683e-33])", "hidden": True},
            {"call": "alpha_bar_schedule(1000, 'linear')[[1, 500, 1000]]", "expect": "np.array([0.9999, 0.07858724288177824, 4.035829765375676e-05])", "tol": 1e-9, "hidden": True},
            {"call": "alpha_bar_schedule(1000, 'cosine')", "check": "out.shape == (1001,) and abs(out[500] - 0.49384359044063775) < 1e-9 and bool(np.all(np.diff(out) < 0))", "hidden": True},
        ],
        "answer": r"""Linear: $\bar\alpha_t = \prod_{i\le t}(1-\beta_i)$ via `cumprod`, prepending 1 for $t=0$. With DDPM defaults ($T=1000$, $10^{-4}\to 0.02$), $\bar\alpha_{500}\approx 0.079$: the signal is mostly destroyed by mid-chain and the last few hundred steps are nearly pure noise, wasting compute (and at low resolution information is gone too fast).

Cosine: defines $\bar\alpha_t$ directly so that it falls roughly linearly in the middle of the chain and changes slowly near $t=0$ and $t=T$, with $\bar\alpha_{T/2}\approx 0.49$. The offset $s$ keeps $\beta_1$ from being too tiny near $t=0$. In practice $\beta_t = 1-\bar\alpha_t/\bar\alpha_{t-1}$ is clipped to $\le 0.999$ because $\bar\alpha_T \to 0$ makes $\beta_T \to 1$. Related point: a schedule whose $\bar\alpha_T > 0$ (e.g. SD's) leaks low-frequency signal at $t=T$, so training and inference mismatch (the "zero terminal SNR" fix).""",
        "links": [{"label": "Nichol & Dhariwal 2021 (improved DDPM)", "url": "https://arxiv.org/abs/2102.09672"}],
    },
    {
        "id": "gen-ddpm-forward-targets",
        "type": "code",
        "track": "generative",
        "concept": "Diffusion",
        "title": "DDPM forward noising and eps / x0 / v targets",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""The DDPM forward process has the closed form $q(x_t\mid x_0) = \mathcal N(\sqrt{\bar\alpha_t}\,x_0,\,(1-\bar\alpha_t)I)$, so $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$.

Implement `ddpm_forward(x0, t, eps, alpha_bar, param="eps")` returning `(x_t, target)`:
- `x0`, `eps`: shape `(B, D)`; `t`: int array shape `(B,)` indexing into `alpha_bar` (shape `(T+1,)`, `alpha_bar[0] = 1`).
- `target` is the regression target for the chosen parameterization:
  - `"eps"`: $\epsilon$
  - `"x0"`: $x_0$
  - `"v"`: $v = \sqrt{\bar\alpha_t}\,\epsilon - \sqrt{1-\bar\alpha_t}\,x_0$

**Example**
```
ab = np.array([1., 0.36, 0.])
ddpm_forward(np.array([[1., 2.]]), np.array([1]), np.array([[0.5, -1.]]), ab, "v")
  -> (array([[1. , 0.4]]), array([[-0.5, -2.2]]))
```""",
        "starter": "def ddpm_forward(x0, t, eps, alpha_bar, param=\"eps\"):\n    import numpy as np\n    pass\n",
        "solution": "def ddpm_forward(x0, t, eps, alpha_bar, param=\"eps\"):\n    import numpy as np\n    x0 = np.asarray(x0, dtype=float)\n    eps = np.asarray(eps, dtype=float)\n    ab = np.asarray(alpha_bar, dtype=float)[np.asarray(t)][:, None]\n    a, s = np.sqrt(ab), np.sqrt(1.0 - ab)\n    xt = a * x0 + s * eps\n    if param == \"eps\":\n        tgt = eps\n    elif param == \"x0\":\n        tgt = x0\n    elif param == \"v\":\n        tgt = a * eps - s * x0\n    else:\n        raise ValueError(param)\n    return xt, tgt\n",
        "tests": [
            {"call": "ddpm_forward(np.array([[1., 2.]]), np.array([1]), np.array([[0.5, -1.]]), np.array([1., 0.36, 0.]), 'v')", "expect": "(np.array([[1., 0.4]]), np.array([[-0.5, -2.2]]))"},
            {"call": "ddpm_forward(np.array([[1., 2.]]), np.array([1]), np.array([[0.5, -1.]]), np.array([1., 0.36, 0.]), 'eps')", "expect": "(np.array([[1., 0.4]]), np.array([[0.5, -1.]]))"},
            {"call": "ddpm_forward(np.array([[1., 2.], [3., -1.]]), np.array([0, 2]), np.array([[0.5, -1.], [0.2, 0.1]]), np.array([1., 0.36, 0.]), 'x0')", "expect": "(np.array([[1., 2.], [0.2, 0.1]]), np.array([[1., 2.], [3., -1.]]))", "hidden": True},
            {"call": "ddpm_forward(np.array([[1., 2.], [3., -1.]]), np.array([0, 2]), np.array([[0.5, -1.], [0.2, 0.1]]), np.array([1., 0.36, 0.]), 'v')[1]", "expect": "np.array([[0.5, -1.], [-3., 1.]])", "hidden": True},
            {"call": "(lambda x0, e, ab, t: (x0, ddpm_forward(x0, t, e, ab, 'v'), ab[t][:, None]))(np.random.randn(4, 3), np.random.randn(4, 3), np.linspace(1., 0.01, 11), np.array([1, 4, 7, 10]))", "check": "np.allclose(np.sqrt(out[2]) * out[1][0] - np.sqrt(1 - out[2]) * out[1][1], out[0])", "hidden": True},
        ],
        "answer": r"""Index $\bar\alpha$ per example and broadcast over features with `[:, None]`. Sampling any $t$ in one shot (no chain) is what makes training cheap: draw $t \sim U\{1..T\}$, $\epsilon\sim\mathcal N(0,I)$, form $x_t$, regress the network output on the target with MSE ($L_\text{simple}$ for $\epsilon$).

The three targets are linear reparameterizations of each other given $x_t$: $\hat x_0 = (x_t - \sqrt{1-\bar\alpha}\,\hat\epsilon)/\sqrt{\bar\alpha}$ and $x_0 = \sqrt{\bar\alpha}\,x_t - \sqrt{1-\bar\alpha}\,v$ (check: $\alpha^2+\sigma^2=1$). They differ in the implied per-timestep loss weighting and conditioning: $\epsilon$-prediction is well scaled but $\hat x_0$ blows up as $\bar\alpha\to 0$; $x_0$-prediction is the reverse; $v$ stays bounded at both ends, which is why it is used for progressive distillation and zero-terminal-SNR schedules (at $\bar\alpha_T=0$, $\epsilon$-prediction is degenerate since $x_T=\epsilon$).""",
        "links": [
            {"label": "Ho et al. 2020 (DDPM)", "url": "https://arxiv.org/abs/2006.11239"},
            {"label": "Salimans & Ho 2022 (v-prediction)", "url": "https://arxiv.org/abs/2202.00512"},
        ],
    },
    {
        "id": "gen-ddim-step",
        "type": "code",
        "track": "generative",
        "concept": "Diffusion",
        "title": "DDIM update (deterministic and eta > 0)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement one DDIM step `ddim_step(x_t, eps_hat, ab_t, ab_prev, eta=0.0, z=None)` going from timestep $t$ to an earlier timestep with $\bar\alpha_\text{prev} > \bar\alpha_t$.

1. $\hat x_0 = \big(x_t - \sqrt{1-\bar\alpha_t}\,\hat\epsilon\big)/\sqrt{\bar\alpha_t}$
2. $\sigma = \eta\,\sqrt{\frac{1-\bar\alpha_\text{prev}}{1-\bar\alpha_t}}\,\sqrt{1-\frac{\bar\alpha_t}{\bar\alpha_\text{prev}}}$
3. $x_\text{prev} = \sqrt{\bar\alpha_\text{prev}}\,\hat x_0 + \sqrt{1-\bar\alpha_\text{prev}-\sigma^2}\;\hat\epsilon + \sigma z$

`x_t`, `eps_hat`, `z` are arrays of the same shape; `ab_t`, `ab_prev` are floats; when `eta == 0` ignore `z` (it may be `None`). Return `x_prev`.

**Example** (if `eps_hat` is the true noise, deterministic DDIM lands exactly on $q(x_\text{prev}\mid x_0)$ with the same noise)
```
x0, e = np.array([1., -2.]), np.array([0.3, 0.7])
x_t = np.sqrt(.5) * x0 + np.sqrt(.5) * e
ddim_step(x_t, e, 0.5, 0.8)  ->  np.sqrt(.8) * x0 + np.sqrt(.2) * e  = array([ 1.02859127, -1.47580487])
```""",
        "starter": "def ddim_step(x_t, eps_hat, ab_t, ab_prev, eta=0.0, z=None):\n    import numpy as np\n    pass\n",
        "solution": "def ddim_step(x_t, eps_hat, ab_t, ab_prev, eta=0.0, z=None):\n    import numpy as np\n    x_t = np.asarray(x_t, dtype=float)\n    e = np.asarray(eps_hat, dtype=float)\n    x0 = (x_t - np.sqrt(1.0 - ab_t) * e) / np.sqrt(ab_t)\n    sigma = eta * np.sqrt((1.0 - ab_prev) / (1.0 - ab_t)) * np.sqrt(1.0 - ab_t / ab_prev)\n    out = np.sqrt(ab_prev) * x0 + np.sqrt(max(1.0 - ab_prev - sigma ** 2, 0.0)) * e\n    if sigma > 0:\n        out = out + sigma * np.asarray(z, dtype=float)\n    return out\n",
        "tests": [
            {"call": "ddim_step(np.sqrt(.5) * np.array([1., -2.]) + np.sqrt(.5) * np.array([0.3, 0.7]), np.array([0.3, 0.7]), 0.5, 0.8)", "expect": "np.array([1.02859127, -1.47580487])", "tol": 1e-7},
            {"call": "ddim_step(np.array([0.6, 0.0]), np.array([1.0, 0.0]), 0.36, 1.0)", "expect": "np.array([-1/3, 0.0])"},
            {"call": "ddim_step(np.sqrt(.5) * np.array([1., -2.]) + np.sqrt(.5) * np.array([0.3, 0.7]), np.array([0.3, 0.7]), 0.5, 0.8, eta=1.0, z=np.array([1., -1.]))", "expect": "np.array([1.34880756, -2.01962796])", "tol": 1e-7, "hidden": True},
            {"call": "(lambda x0, e: (ddim_step(np.sqrt(0.1) * x0 + np.sqrt(0.9) * e, e, 0.1, 0.7), np.sqrt(0.7) * x0 + np.sqrt(0.3) * e))(np.random.randn(2, 5), np.random.randn(2, 5))", "check": "np.allclose(out[0], out[1])", "hidden": True},
            {"call": "ddim_step(np.array([0.3, -0.4]), np.array([0.1, 0.2]), 0.25, 0.64, eta=0.0, z=np.array([100., 100.]))", "expect": "np.array([0.8*(0.3-np.sqrt(0.75)*0.1)/0.5 + 0.6*0.1, 0.8*(-0.4-np.sqrt(0.75)*0.2)/0.5 + 0.6*0.2])", "hidden": True},
        ],
        "answer": r"""DDIM defines a family of non-Markovian forward processes with the **same marginals** $q(x_t\mid x_0)$ as DDPM, so a network trained with the DDPM $\epsilon$ loss can be reused. Each step: predict $\hat x_0$, then re-noise it to level $\bar\alpha_\text{prev}$ using the *predicted* noise direction $\hat\epsilon$ (plus fresh noise of std $\sigma$). With $\eta = 0$ the map is deterministic: it is an Euler-type discretization of the probability-flow ODE, so you can skip timesteps (e.g. 50 instead of 1000), get a consistent latent-to-image map, and invert it (DDIM inversion, used for editing). $\eta = 1$ recovers DDPM ancestral sampling variance.

Pitfalls: the square root needs $1-\bar\alpha_\text{prev}-\sigma^2\ge 0$ (true for $\eta \le 1$); when skipping steps, $\bar\alpha_\text{prev}$ is the value at the next timestep in your subsequence, not $t-1$; many pipelines clip $\hat x_0$ for pixel models.""",
        "links": [{"label": "Song et al. 2020 (DDIM)", "url": "https://arxiv.org/abs/2010.02502"}],
    },
    {
        "id": "gen-cfg-combine",
        "type": "code",
        "track": "generative",
        "concept": "Guidance",
        "title": "Classifier-free guidance with batched passes and rescale",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Samplers usually run the unconditional and conditional passes as one batch of size $2B$. Implement `cfg_combine(eps_batched, scale, rescale=0.0)`:

- `eps_batched`: shape `(2B, D)`; rows `[:B]` are unconditional predictions $\epsilon_u$, rows `[B:]` are conditional $\epsilon_c$ (same order of samples).
- Guided prediction: $\epsilon_\text{cfg} = \epsilon_u + s\,(\epsilon_c - \epsilon_u)$ with $s$ = `scale` ($s=1$: plain conditional, $s=0$: unconditional).
- If `rescale` $=\phi > 0$, apply guidance rescale per sample: $\epsilon_r = \epsilon_\text{cfg}\cdot \mathrm{std}(\epsilon_c)/\mathrm{std}(\epsilon_\text{cfg})$ (std over the D features of that sample), and return $\phi\,\epsilon_r + (1-\phi)\,\epsilon_\text{cfg}$.

Return shape `(B, D)`.

**Example**
```
cfg_combine(np.array([[0., 1.], [1., 1.]]), 3.0)   # B = 1
  -> array([[3., 1.]])
```""",
        "starter": "def cfg_combine(eps_batched, scale, rescale=0.0):\n    import numpy as np\n    pass\n",
        "solution": "def cfg_combine(eps_batched, scale, rescale=0.0):\n    import numpy as np\n    e = np.asarray(eps_batched, dtype=float)\n    B = e.shape[0] // 2\n    eu, ec = e[:B], e[B:]\n    g = eu + scale * (ec - eu)\n    if rescale > 0:\n        r = g * (ec.std(axis=1, keepdims=True) / g.std(axis=1, keepdims=True))\n        g = rescale * r + (1.0 - rescale) * g\n    return g\n",
        "tests": [
            {"call": "cfg_combine(np.array([[0., 1.], [1., 1.]]), 3.0)", "expect": "np.array([[3., 1.]])"},
            {"call": "cfg_combine(np.array([[0., 1.], [2., 0.], [1., 1.], [2., 2.]]), 1.0)", "expect": "np.array([[1., 1.], [2., 2.]])"},
            {"call": "cfg_combine(np.array([[0., 1.], [2., 0.], [1., 1.], [2., 2.]]), 0.0)", "expect": "np.array([[0., 1.], [2., 0.]])", "hidden": True},
            {"call": "cfg_combine(np.array([[0., 0.], [1., -1.]]), 4.0, rescale=1.0)", "expect": "np.array([[1., -1.]])", "hidden": True},
            {"call": "cfg_combine(np.array([[1., 3., 0.], [0., 2., 2.]]), 7.5, rescale=0.7)", "check": "out.shape == (1, 3) and np.allclose(out, 0.7 * (np.array([1., 3., 0.]) + 7.5 * np.array([-1., -1., 2.])) * np.std([0., 2., 2.]) / np.std(np.array([1., 3., 0.]) + 7.5 * np.array([-1., -1., 2.])) + 0.3 * (np.array([1., 3., 0.]) + 7.5 * np.array([-1., -1., 2.])))", "hidden": True},
        ],
        "answer": r"""Classifier-free guidance extrapolates from the unconditional toward (and past) the conditional prediction. In score terms, $\nabla\log p(x\mid c) - \nabla\log p(x) = \nabla \log p(c\mid x)$ is an implicit classifier gradient, so $s > 1$ samples from a sharpened $p(x)\,p(c\mid x)^{s}$. The paper writes it as $(1+w)\epsilon_c - w\epsilon_u$, i.e. $s = 1+w$. One model serves both terms because the condition is dropped (replaced by a null embedding) for ~10-20% of training examples. Cost: 2 forward passes per step, hence the batched $2B$ layout.

Large $s$ inflates the norm of the prediction (over-saturated, over-exposed images). Guidance rescale matches the per-sample std back to the conditional prediction's std, then blends with $\phi$ (around 0.7) to avoid flat-looking outputs. Pitfall: keep the unconditional and conditional halves aligned sample by sample.""",
        "links": [{"label": "Ho & Salimans 2022 (CFG)", "url": "https://arxiv.org/abs/2207.12598"}],
    },
    {
        "id": "gen-flow-matching",
        "type": "code",
        "track": "generative",
        "concept": "Flow matching",
        "title": "Rectified-flow target and Euler sampler",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Use the convention $t\in[0,1]$, $x_0\sim\mathcal N(0,I)$ (noise), $x_1$ = data, straight path $x_t = (1-t)\,x_0 + t\,x_1$.

Implement two functions:

1. `fm_target(x1, x0, t, v_pred)` returning `(x_t, u, loss)`: `x1`, `x0`, `v_pred` shape `(B, D)`, `t` shape `(B,)`; `u` is the conditional target velocity $\frac{d x_t}{dt}$; `loss` is the mean of $(v_\text{pred} - u)^2$ over **all** entries (a float).
2. `euler_integrate(x0, velocity, n_steps)`: start at `x0` at $t=0$, take `n_steps` equal Euler steps of size $h=1/n$ using `velocity(x, t)` evaluated at $t = 0, h, \dots, 1-h$. Return the final state.

**Example**
```
fm_target(np.array([[2., 0.]]), np.array([[0., 1.]]), np.array([0.25]), np.array([[2., -1.]]))
  -> (array([[0.5, 0.75]]), array([[ 2., -1.]]), 0.0)
euler_integrate(np.array([1.]), lambda x, t: x, 4)  -> array([2.44140625])   # (1 + 1/4)**4
```""",
        "starter": "def fm_target(x1, x0, t, v_pred):\n    import numpy as np\n    pass\n\n\ndef euler_integrate(x0, velocity, n_steps):\n    import numpy as np\n    pass\n",
        "solution": "def fm_target(x1, x0, t, v_pred):\n    import numpy as np\n    x1 = np.asarray(x1, dtype=float)\n    x0 = np.asarray(x0, dtype=float)\n    tt = np.asarray(t, dtype=float)[:, None]\n    xt = (1.0 - tt) * x0 + tt * x1\n    u = x1 - x0\n    loss = float(np.mean((np.asarray(v_pred, dtype=float) - u) ** 2))\n    return xt, u, loss\n\n\ndef euler_integrate(x0, velocity, n_steps):\n    import numpy as np\n    x = np.asarray(x0, dtype=float).copy()\n    h = 1.0 / n_steps\n    for k in range(n_steps):\n        x = x + h * velocity(x, k * h)\n    return x\n",
        "tests": [
            {"call": "fm_target(np.array([[2., 0.]]), np.array([[0., 1.]]), np.array([0.25]), np.array([[2., -1.]]))", "expect": "(np.array([[0.5, 0.75]]), np.array([[2., -1.]]), 0.0)"},
            {"call": "euler_integrate(np.array([1.]), lambda x, t: x, 4)", "expect": "np.array([2.44140625])"},
            {"call": "fm_target(np.array([[1., 1.], [3., -1.]]), np.array([[0., 0.], [1., 1.]]), np.array([0., 1.]), np.zeros((2, 2)))", "expect": "(np.array([[0., 0.], [3., -1.]]), np.array([[1., 1.], [2., -2.]]), 2.5)", "hidden": True},
            {"call": "euler_integrate(np.array([0., 0.]), lambda x, t: np.array([t, 1.]), 2)", "expect": "np.array([0.25, 1.])", "hidden": True},
            {"call": "euler_integrate(np.array([-1., 2.]), lambda x, t: (np.array([3., 5.]) - x) / (1. - t), 3)", "expect": "np.array([3., 5.])", "hidden": True},
        ],
        "answer": r"""Conditional flow matching: pick a path $x_t$ between a noise sample and a data sample, and regress $v_\theta(x_t,t)$ on its time derivative $u = x_1 - x_0$. The conditional loss has the same gradient as regressing on the intractable marginal velocity $\mathbb E[x_1 - x_0\mid x_t]$, so the learned field transports the noise distribution to the data distribution along an ODE.

Sampling is plain ODE integration from $t=0$ to $1$. If paths were truly straight (one data point, or after reflow), one Euler step would be exact, as in the last test: the field $(x_1 - x)/(1-t)$ is constant along the straight line. The marginal field is curved where paths cross, which is why few-step sampling still has error. Conventions differ: SD3 puts data at $t=0$ and noise at $t=1$, flipping the sign of $u$. Pitfall: evaluate the field at the left endpoint $t=kh$, never at $t=1$.""",
        "links": [
            {"label": "Lipman et al. 2022 (flow matching)", "url": "https://arxiv.org/abs/2210.02747"},
            {"label": "Liu et al. 2022 (rectified flow)", "url": "https://arxiv.org/abs/2209.03003"},
        ],
    },
    {
        "id": "gen-affine-coupling",
        "type": "code",
        "track": "generative",
        "concept": "Normalizing flows",
        "title": "RealNVP affine coupling: forward, inverse, log-det, log-likelihood",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement one RealNVP-style affine coupling layer. To keep it testable, the conditioner networks are single linear maps.

- `x`: `(B, D)`; `mask`: `(D,)` of 0/1 where 1 marks **pass-through** dimensions; `Ws`, `Wt`: `(D, D)`; `bs`, `bt`: `(D,)`.
- Conditioner (sees only the pass-through part): $x_a = x\odot m$, $\;s = \tanh(x_a W_s + b_s)\odot(1-m)$, $\;t = (x_a W_t + b_t)\odot(1-m)$.
- Forward: $y = x_a + (1-m)\odot\big(x\odot e^{s} + t\big)$.

Write three functions:
1. `coupling_forward(x, mask, Ws, bs, Wt, bt) -> (y, log_det)` with `log_det` of shape `(B,)` equal to $\log\lvert\det \partial y/\partial x\rvert$ per row.
2. `coupling_inverse(y, mask, Ws, bs, Wt, bt) -> x`, the exact inverse.
3. `coupling_log_prob(x, mask, Ws, bs, Wt, bt) -> (B,)`: $\log p(x)$ when $y = f(x)$ has a standard normal base density $\mathcal N(0, I_D)$.

**Example**
```
x = [[1., 2.]], mask = [1, 0], Ws = [[0, 0.5], [0, 0]], bs = [0, 0], Wt = [[0, 1], [0, 0]], bt = [0, 0.25]
s = [0, tanh(0.5)], t = [0, 1.25]
coupling_forward(...) -> (array([[1., 2*exp(tanh 0.5) + 1.25]]) = [[1., 4.42480...]], array([0.46211716]))
```""",
        "starter": "def coupling_forward(x, mask, Ws, bs, Wt, bt):\n    import numpy as np\n    pass\n\n\ndef coupling_inverse(y, mask, Ws, bs, Wt, bt):\n    import numpy as np\n    pass\n\n\ndef coupling_log_prob(x, mask, Ws, bs, Wt, bt):\n    import numpy as np\n    pass\n",
        "solution": '''def _coupling_st(xa, mask, Ws, bs, Wt, bt):
    import numpy as np
    s = np.tanh(xa @ Ws + bs) * (1 - mask)
    t = (xa @ Wt + bt) * (1 - mask)
    return s, t


def coupling_forward(x, mask, Ws, bs, Wt, bt):
    import numpy as np
    x = np.asarray(x, dtype=float)
    mask = np.asarray(mask, dtype=float)
    xa = x * mask
    s, t = _coupling_st(xa, mask, Ws, bs, Wt, bt)
    y = xa + (1 - mask) * (x * np.exp(s) + t)
    return y, s.sum(axis=1)


def coupling_inverse(y, mask, Ws, bs, Wt, bt):
    import numpy as np
    y = np.asarray(y, dtype=float)
    mask = np.asarray(mask, dtype=float)
    ya = y * mask
    s, t = _coupling_st(ya, mask, Ws, bs, Wt, bt)
    return ya + (1 - mask) * (y - t) * np.exp(-s)


def coupling_log_prob(x, mask, Ws, bs, Wt, bt):
    import numpy as np
    y, log_det = coupling_forward(x, mask, Ws, bs, Wt, bt)
    D = y.shape[1]
    return -0.5 * (y ** 2).sum(axis=1) - 0.5 * D * np.log(2 * np.pi) + log_det
''',
        "setup": _CPL_REF,
        "tests": [
            {"call": "coupling_forward(np.array([[1., 2.]]), np.array([1., 0.]), np.array([[0., 0.5], [0., 0.]]), np.zeros(2), np.array([[0., 1.], [0., 0.]]), np.array([0., 0.25]))",
             "expect": "(np.array([[1., 2 * np.exp(np.tanh(0.5)) + 1.25]]), np.array([np.tanh(0.5)]))"},
            {"call": "(lambda c: coupling_inverse(coupling_forward(*c)[0], *c[1:]) - c[0])(_cpl_case(0, 4, 6))",
             "check": "np.allclose(out, 0, atol=1e-10)"},
            {"call": "coupling_forward(*_cpl_case(1, 3, 5))[1]", "expect": "_fd_logdet(*_cpl_case(1, 3, 5))", "tol": 1e-6, "hidden": True},
            {"call": "coupling_forward(*_cpl_case(2, 3, 4))[0]", "expect": "np.array([_cpl_row(r, *_cpl_case(2, 3, 4)[1:]) for r in _cpl_case(2, 3, 4)[0]])", "hidden": True},
            {"call": "coupling_log_prob(*_cpl_case(3, 4, 4, 2.0))", "expect": "_ref_logprob(*_cpl_case(3, 4, 4, 2.0))", "tol": 1e-6, "hidden": True},
            {"call": "(lambda c: coupling_forward(coupling_inverse(c[0], *c[1:]), *c[1:])[0] - c[0])(_cpl_case(4, 5, 7, 3.0))",
             "check": "np.allclose(out, 0, atol=1e-9)", "hidden": True},
            {"call": "coupling_forward(np.array([[0.3, -1.2, 2.0]]), np.ones(3), np.ones((3, 3)), np.ones(3), np.ones((3, 3)), np.ones(3))",
             "expect": "(np.array([[0.3, -1.2, 2.0]]), np.array([0.]))", "hidden": True},
        ],
        "answer": r"""Compute $s, t$ from the pass-through part only, then $y = x_a + (1-m)\odot(x e^{s} + t)$. The Jacobian is triangular (after permuting the pass-through dimensions first): identity on the pass-through block, $\mathrm{diag}(e^{s})$ on the transformed block, and an off-diagonal block that does not enter the determinant. So $\log\lvert\det J\rvert = \sum_j s_j$. Inversion is exact and cheap: $y_a = x_a$, so you recompute $s, t$ from $y_a$ and set $x_b = (y_b - t)\,e^{-s}$. The networks $s, t$ are never inverted, so they can be arbitrary (ResNets in RealNVP). Then $\log p(x) = \log\mathcal N(f(x); 0, I) + \log\lvert\det J\rvert$. Cost $O(BD^2)$ here.

Pitfalls:
- Letting the conditioner see the dimensions it transforms breaks both invertibility and the triangular structure.
- Summing $s$ before masking puts pass-through dimensions into the log-det.
- Inverting in the wrong order: it must be subtract $t$, then divide by $e^{s}$.
- The $\tanh$ bound on $s$ (or a learned scale on it) keeps $e^{s}$ from exploding early in training.

A real flow alternates masks (or adds permutations or Glow's invertible 1×1 convs) so every dimension is transformed, and the log-dets of the stacked layers add.""",
        "links": [{"label": "RealNVP (arXiv 1605.08803)", "url": "https://arxiv.org/abs/1605.08803"},
                  {"label": "Lilian Weng: flow-based models", "url": "https://lilianweng.github.io/posts/2018-10-13-flow-models/"}],
        "source": "https://lilianweng.github.io/posts/2018-10-13-flow-models/",
    },
    {
        "id": "gen-fid",
        "type": "code",
        "track": "generative",
        "concept": "Evaluation",
        "title": "Frechet Inception Distance from feature matrices",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement the Fréchet distance used by FID, given precomputed features (in practice 2048-d Inception pool features).

`fid(feat_a, feat_b) -> float`

- `feat_a`: `(N, d)`, `feat_b`: `(M, d)`, with $d \ge 1$.
- Fit a Gaussian to each set: mean and **unbiased** covariance (`np.cov(..., rowvar=False)`, divisor $N-1$).
- Return $\lVert\mu_a - \mu_b\rVert^2 + \mathrm{tr}\big(\Sigma_a + \Sigma_b - 2(\Sigma_a\Sigma_b)^{1/2}\big)$.
- numpy only (no `scipy.linalg.sqrtm`). Covariances can be rank-deficient (fewer samples than dimensions); the result must still be finite and $\ge 0$ up to round-off.

**Example** (1-D)
```
fid([[0.], [2.]], [[3.], [7.]])  ->  (1 - 5)^2 + (sqrt(2) - sqrt(8))^2 = 16 + 2 = 18.0
```""",
        "starter": "def fid(feat_a, feat_b):\n    import numpy as np\n    pass\n",
        "solution": '''def fid(feat_a, feat_b):
    import numpy as np
    a = np.asarray(feat_a, dtype=float)
    b = np.asarray(feat_b, dtype=float)
    mu_a, mu_b = a.mean(axis=0), b.mean(axis=0)
    Sa = np.atleast_2d(np.cov(a, rowvar=False))
    Sb = np.atleast_2d(np.cov(b, rowvar=False))
    # eigenvalues of Sa @ Sb equal those of Sa^1/2 Sb Sa^1/2: real and >= 0
    ev = np.linalg.eigvals(Sa @ Sb)
    tr_sqrt = np.sqrt(np.clip(ev.real, 0, None)).sum()
    return float(((mu_a - mu_b) ** 2).sum() + np.trace(Sa) + np.trace(Sb) - 2 * tr_sqrt)
''',
        "setup": _FID_REF,
        "tests": [
            {"call": "fid(np.array([[0.], [2.]]), np.array([[3.], [7.]]))", "expect": "18.0"},
            {"call": "fid(_feats(0, 50, 4), _feats(0, 50, 4))", "expect": "0.0", "tol": 1e-6},
            {"call": "fid(_feats(1, 200, 6), _feats(2, 300, 6, mix=np.diag([1., 2, 3, 1, 1, 0.5]) + 0.3))", "expect": "_fid_ref(_feats(1, 200, 6), _feats(2, 300, 6, mix=np.diag([1., 2, 3, 1, 1, 0.5]) + 0.3))", "tol": 1e-6, "hidden": True},
            {"call": "fid(_feats(3, 80, 5), _feats(3, 80, 5) + np.array([1., -2., 0., 0.5, 3.]))", "expect": "1 + 4 + 0 + 0.25 + 9", "tol": 1e-6, "hidden": True},
            {"call": "fid(_feats(4, 3, 6), _feats(5, 4, 6))", "check": "np.isfinite(out) and out > -1e-6 and abs(out - _fid_ref(_feats(4, 3, 6), _feats(5, 4, 6))) < 1e-5", "hidden": True},
            {"call": "(fid(_feats(6, 40, 3), _feats(7, 60, 3)), fid(_feats(7, 60, 3), _feats(6, 40, 3)))", "check": "abs(out[0] - out[1]) < 1e-8", "hidden": True},
        ],
        "answer": r"""Means, unbiased covariances, then the trace term. The matrix square root is the only hard part. $\Sigma_a\Sigma_b$ is similar to $\Sigma_a^{1/2}\Sigma_b\Sigma_a^{1/2}$, which is PSD, so its eigenvalues are real and non-negative and $\mathrm{tr}(\Sigma_a\Sigma_b)^{1/2} = \sum_i\sqrt{\lambda_i}$. Clip tiny negative and imaginary round-off. Cost $O(d^3)$, which is fine for $d = 2048$. The reference implementations use `scipy.linalg.sqrtm` and discard its spurious imaginary part.

It is exactly the 2-Wasserstein distance squared between the two fitted Gaussians.

Pitfalls:
- $\mathrm{tr}(\Sigma_a^{1/2}\Sigma_b^{1/2})$ is wrong unless the covariances commute.
- `np.sqrt` of the matrix product is elementwise, not a matrix root.
- With $N < d$ the covariance is singular, so use $\gg d$ samples. Standard practice is 50k generated images against the training set.
- FID is biased in $N$: fewer samples give a higher FID. Only compare numbers computed with the same $N$, the same feature extractor and the same resizing and compression pipeline (clean-fid showed that resize filters alone change the score).""",
        "links": [{"label": "FID / TTUR (arXiv 1706.08500)", "url": "https://arxiv.org/abs/1706.08500"}],
        "source": "https://www.techinterview.org/post/3233474434/ai-ml-interview-generative-ai-diffusion-models-stable-diffusion-gans-variational-autoencoders-image-generation-text-to-image/",
    },
    # ------------------------------------------------------------------ recall / math / intuition
    {
        "id": "gen-family-tradeoffs",
        "type": "recall",
        "track": "generative",
        "concept": "Model families",
        "title": "Diffusion vs VAE vs GAN trade-offs",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Compare VAEs, GANs and diffusion models on sample quality, mode coverage, sampling speed, likelihood, and training stability. Why did diffusion win for text-to-image?""",
        "answer": r"""**VAE**: maximizes an ELBO, so it is likelihood-based and covers modes; fast single-pass sampling and a useful encoder. But the factorized Gaussian decoder and the KL bottleneck give blurry samples (the decoder averages over plausible outputs) and the bound can be loose.

**GAN**: adversarial game, no likelihood. One forward pass and sharp samples, but training is unstable (non-convergent dynamics, sensitive hyperparameters) and it drops modes; no encoder by default.

**Diffusion**: trains a denoiser with a simple, stable regression loss at many noise levels. This is a weighted ELBO, so it covers modes well and gives likelihoods via the probability-flow ODE. Sample quality is high, but sampling needs tens to hundreds of network evaluations (mitigated by DDIM/DPM-Solver, distillation, consistency models).

The "trilemma": quality, coverage, speed; each family gets two. Diffusion won text-to-image because a stable MSE objective scales with data and model size, covers the huge conditional distribution without mode collapse, and conditioning plus guidance gives a controllable quality/diversity knob. Latent diffusion made the cost acceptable.""",
        "key_points": [
            "VAE: likelihood (ELBO) based, good coverage and fast sampling, but blurry samples from Gaussian decoder / KL bottleneck",
            "GAN: sharp samples in one pass, but unstable adversarial training and mode collapse, no likelihood",
            "diffusion: stable denoising regression (weighted ELBO), high quality and coverage, but many sampling steps",
            "trilemma: quality, mode coverage, sampling speed; each family trades one away",
            "diffusion scales well and offers guidance as a quality/diversity knob; latent diffusion cuts cost",
        ],
    },
    {
        "id": "gen-ar-models",
        "type": "recall",
        "track": "generative",
        "concept": "Model families",
        "title": "Autoregressive image and audio models: PixelCNN, WaveNet, tokens, parallel decoding",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Autoregressive models factorize $p(x) = \prod_i p(x_i\mid x_{<i})$. How is this made to work for images and audio (PixelCNN, WaveNet), what are the blind-spot and output-distribution issues, and how do modern AR image and audio generators avoid producing one pixel or one audio sample at a time?""",
        "answer": r"""**The trade-off**: exact likelihood by the chain rule, and training is parallel (teacher forcing with causal masks), but sampling is sequential.

**PixelCNN**: masked convolutions in raster order. **Mask A** (first layer) excludes the current pixel. **Mask B** (later layers) includes the center, since that feature already depends only on earlier pixels. For RGB, the channels are also ordered R→G→B. Stacked masked 3×3 kernels leave a **blind spot** to the upper right. Gated PixelCNN fixes it with separate vertical and horizontal stacks and adds gated $\tanh\odot\sigma$ units and conditioning. For outputs, a 256-way softmax per subpixel ignores ordinal structure; PixelCNN++ uses a **discretized mixture of logistics**, which is smoother and cheaper.

**WaveNet**: stacks of **dilated causal 1-D convolutions**, with dilation doubling from 1 to 512 and the pattern repeated, so the receptive field grows exponentially with depth. Audio is $\mu$-law companded to 256 levels with a softmax output. Generating 16-24k samples per second one at a time is slow, which motivated Parallel WaveNet (distilling into an IAF student) and WaveRNN.

**Avoiding pixel-level sequences**: raw pixels are too long ($256^2\times3$ steps). Image GPT worked at low resolution with a 9-bit color palette.
- **Image tokens**: a VQ-VAE or VQGAN tokenizer ($f = 8$ or 16, so 256-1024 tokens) plus a transformer prior (DALL-E, Parti).
- **Audio tokens**: neural codecs (SoundStream, EnCodec) use **residual vector quantization**, several codebooks per frame, modeled by AudioLM or MusicGen (codebook delay patterns).
- **Parallel decoding**: MaskGIT trains a bidirectional masked-token model, then decodes from all-masked in about 8 steps, committing the most confident tokens on a cosine schedule. VAR predicts whole token maps **coarse-to-fine by scale** (next-scale prediction).

**Versus diffusion**: likelihoods and LLM-compatible tokens (unified multimodal models). The costs are an arbitrary raster order, error accumulation, and fidelity capped by the tokenizer.""",
        "key_points": [
            "chain-rule factorization: exact likelihood, parallel teacher-forced training with causal masks, sequential sampling",
            "PixelCNN masks: type A excludes the current pixel in the first layer, type B includes it later; stacked masks leave a blind spot fixed by Gated PixelCNN's vertical/horizontal stacks",
            "outputs: 256-way softmax per subpixel or a discretized logistic mixture (PixelCNN++)",
            "WaveNet: dilated causal convolutions with exponentially growing receptive field, mu-law 256-level softmax, slow sample-by-sample generation",
            "modern: VQ / residual-VQ tokenizers + transformer priors (DALL-E, Parti, AudioLM, MusicGen); parallel decoding via MaskGIT confidence-based unmasking or VAR next-scale prediction",
        ],
        "links": [{"label": "Gated PixelCNN (arXiv 1606.05328)", "url": "https://arxiv.org/abs/1606.05328"},
                  {"label": "WaveNet (arXiv 1609.03499)", "url": "https://arxiv.org/abs/1609.03499"},
                  {"label": "MaskGIT (arXiv 2202.04200)", "url": "https://arxiv.org/abs/2202.04200"}],
        "source": "https://github.com/rll/deepul/blob/master/homeworks/hw1/hw1.ipynb",
    },
    {
        "id": "gen-eps-is-score",
        "type": "math",
        "track": "generative",
        "concept": "Score-based view",
        "title": "Show that eps-prediction is a scaled score",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""With $x_t = \sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$, show that the MSE-optimal noise predictor satisfies $\epsilon^*(x_t,t) = -\sqrt{1-\bar\alpha_t}\,\nabla_{x_t}\log p_t(x_t)$. Name the identity you use and what it implies for $\hat x_0$.""",
        "answer": r"""For a fixed $x_0$, $\nabla_{x_t}\log q(x_t\mid x_0) = -\frac{x_t - \sqrt{\bar\alpha_t}x_0}{1-\bar\alpha_t} = -\frac{\epsilon}{\sqrt{1-\bar\alpha_t}}$.

**Denoising score matching** (Vincent 2011): minimizing $\mathbb E\,\|s_\theta(x_t) - \nabla\log q(x_t\mid x_0)\|^2$ over $x_0, x_t$ has the same minimizer as matching the marginal score $\nabla\log p_t(x_t)$, because $\nabla \log p_t(x_t) = \mathbb E[\nabla\log q(x_t\mid x_0)\mid x_t]$. The MSE-optimal $\epsilon$ predictor is the conditional mean $\mathbb E[\epsilon\mid x_t]$, so
$$\epsilon^*(x_t) = -\sqrt{1-\bar\alpha_t}\,\nabla\log p_t(x_t).$$
The $\epsilon$-loss is just DSM with weight $(1-\bar\alpha_t)$.

**Tweedie's formula** gives the same thing from the posterior mean: $\mathbb E[x_0\mid x_t] = \big(x_t + (1-\bar\alpha_t)\nabla\log p_t(x_t)\big)/\sqrt{\bar\alpha_t}$, which is exactly $\hat x_0 = (x_t - \sqrt{1-\bar\alpha_t}\,\epsilon^*)/\sqrt{\bar\alpha_t}$. So DDPM sampling is annealed Langevin / reverse-SDE integration with a learned score, and guidance can be written as adding score terms.""",
        "key_points": [
            "conditional score of q(x_t|x_0) equals -eps / sqrt(1 - alpha_bar_t)",
            "denoising score matching: regressing on the conditional score has the same minimizer as the marginal score",
            "MSE-optimal eps predictor is E[eps | x_t], giving eps* = -sqrt(1 - alpha_bar) * grad log p_t(x_t)",
            "Tweedie: E[x_0|x_t] = (x_t + (1 - alpha_bar) * score) / sqrt(alpha_bar), matching the x0-hat formula",
        ],
        "links": [{"label": "Song et al. 2020 (score SDE)", "url": "https://arxiv.org/abs/2011.13456"}],
    },
    {
        "id": "gen-score-sde",
        "type": "math",
        "track": "generative",
        "concept": "Score-based view",
        "title": "Score SDEs: VP/VE, reverse-time SDE, probability-flow ODE",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Song et al. (2021) unify DDPM and score-based models as SDEs. Write the forward SDE $dx = f(x,t)\,dt + g(t)\,dw$ for the variance-preserving (DDPM) and variance-exploding (SMLD/NCSN) cases. State the reverse-time SDE and the probability-flow ODE. What does each one let you do, and how do DDPM ancestral sampling and DDIM fit in?""",
        "answer": r"""**Forward SDEs.**
- **VP** (continuous DDPM): $dx = -\tfrac12\beta(t)\,x\,dt + \sqrt{\beta(t)}\,dw$. Its marginals are $x_t = \sqrt{\bar\alpha(t)}\,x_0 + \sqrt{1-\bar\alpha(t)}\,\epsilon$ with $\bar\alpha(t) = e^{-\int_0^t\beta}$.
- **VE** (SMLD/NCSN): $dx = \sqrt{d\sigma^2(t)/dt}\;dw$, so $x_t = x_0 + \sigma(t)\epsilon$ and the variance explodes.

**Reverse-time SDE** (Anderson 1982):
$$dx = \big[f(x,t) - g(t)^2\,\nabla_x\log p_t(x)\big]dt + g(t)\,d\bar w,$$
integrated from $T$ down to 0. The only unknown is the **score**, so train $s_\theta(x,t)\approx\nabla\log p_t$ by denoising score matching with a weighting $\lambda(t)$ (the $\epsilon$-loss up to scale). DDPM ancestral sampling is a discretization of the reverse VP SDE. A predictor-corrector sampler adds Langevin MCMC corrector steps at each noise level.

**Probability-flow ODE**:
$$\frac{dx}{dt} = f(x,t) - \tfrac12 g(t)^2\,\nabla_x\log p_t(x).$$
It is deterministic and has the **same marginals** $p_t$ for every $t$ (same Fokker-Planck equation, with the diffusion term folded into the drift). It enables:
- **Exact likelihoods** via the instantaneous change of variables, $\log p_0(x_0) = \log p_T(x_T) + \int_0^T\nabla\cdot\tilde f\,dt$, with the divergence estimated by Hutchinson's trick.
- A **deterministic, invertible** noise-to-data map (encoding, interpolation, editing).
- **Off-the-shelf and high-order ODE solvers.** DDIM ($\eta=0$) is a first-order discretization of this ODE; DPM-Solver exploits its semi-linear form to sample in about 10-20 steps.

**Conditioning**: replacing the score with $\nabla\log p_t(x) + \nabla\log p_t(y\mid x)$ gives classifier guidance and inverse-problem solvers without retraining.""",
        "key_points": [
            "forward SDE dx = f dt + g dw; VP: f = -beta(t) x / 2, g = sqrt(beta(t)) (DDPM); VE: f = 0, g = sqrt(d sigma^2/dt) (SMLD/NCSN)",
            "reverse SDE: dx = [f - g^2 grad log p_t(x)] dt + g dw_bar; only the score is unknown, learned by denoising score matching",
            "probability-flow ODE dx/dt = f - (1/2) g^2 grad log p_t(x): deterministic with the same marginals p_t",
            "DDPM ancestral sampling discretizes the reverse SDE; DDIM (eta = 0) discretizes the probability-flow ODE; higher-order ODE solvers (DPM-Solver) cut steps",
            "the ODE gives exact likelihoods via the instantaneous change of variables (divergence/trace, Hutchinson) and an invertible latent map",
        ],
        "links": [{"label": "Score SDE (arXiv 2011.13456)", "url": "https://arxiv.org/abs/2011.13456"},
                  {"label": "DPM-Solver (arXiv 2206.00927)", "url": "https://arxiv.org/abs/2206.00927"}],
        "source": "https://lilianweng.github.io/posts/2021-07-11-diffusion-models/",
    },
    {
        "id": "gen-why-predict-noise",
        "type": "recall",
        "track": "generative",
        "concept": "Diffusion",
        "title": "Why predict the noise (and when not to)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""DDPM trains the network to predict $\epsilon$ rather than $x_0$ or the posterior mean $\tilde\mu_t$. Why does that work well, what does the "simple" loss change relative to the true ELBO, and when is $v$- or $x_0$-prediction preferable?""",
        "answer": r"""The ELBO term for step $t$ is a KL between Gaussians, i.e. a weighted MSE on the posterior mean $\tilde\mu_t$. Writing the mean through $\epsilon$ makes it a weighted MSE on $\epsilon$. Ho et al. dropped the weights ($L_\text{simple}$): a reweighting that down-weights tiny-noise steps and spends capacity on harder, larger-noise denoising, which improved sample quality (FID) while the likelihood got slightly worse.

Why $\epsilon$: the target has unit variance at every $t$, so a single network sees a well-scaled regression problem across noise levels. It is also a scaled score, so it connects to score matching and Langevin sampling.

When it fails: at high noise $\hat x_0 = (x_t - \sqrt{1-\bar\alpha}\hat\epsilon)/\sqrt{\bar\alpha}$ amplifies errors by $\sqrt{(1-\bar\alpha)/\bar\alpha}$, and at zero terminal SNR ($x_T=\epsilon$) $\epsilon$-prediction is trivial and carries no information about $x_0$. $v$-prediction ($\sqrt{\bar\alpha}\epsilon - \sqrt{1-\bar\alpha}x_0$) stays well-conditioned at both ends; it is used in progressive distillation and with zero-terminal-SNR schedules. $x_0$-prediction suits low-noise steps and discrete or structured outputs.""",
        "key_points": [
            "per-step ELBO term is a weighted MSE on the posterior mean, rewritable as weighted MSE on eps",
            "L_simple drops the weights: reweighting that favours harder high-noise steps, better FID, slightly worse likelihood",
            "eps target has unit variance at all t, so it is a well-scaled regression target across noise levels",
            "x0-hat from eps amplifies error by sqrt((1-alpha_bar)/alpha_bar) at high noise; degenerate at zero terminal SNR",
            "v-prediction is well-conditioned at both ends (used in distillation / zero-terminal-SNR)",
        ],
    },
    {
        "id": "gen-latent-diffusion",
        "type": "recall",
        "track": "generative",
        "concept": "Diffusion",
        "title": "Latent diffusion: what and why",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Explain latent diffusion (Stable Diffusion): the two stages, how text conditioning enters, why it is cheaper than pixel diffusion, and what can go wrong because of the autoencoder.""",
        "answer": r"""**Stage 1**: train an autoencoder with perceptual + patch-adversarial losses and a light regularizer (small KL or VQ) that compresses images by a spatial factor $f$ (SD: $f=8$, $512^2\times3 \to 64^2\times4$). It removes imperceptible high-frequency detail ("perceptual compression") while keeping a 2-D latent with spatial structure.

**Stage 2**: train a diffusion model (U-Net or DiT) on the latents ("semantic compression"). Text enters through cross-attention: queries from latent features, keys and values from a frozen text encoder's token embeddings (CLIP text encoder in SD 1.x). The timestep enters through embeddings that modulate the blocks. Latents are rescaled to roughly unit variance (SD 1.x uses 0.18215).

**Why cheaper**: attention and convolution cost scales with spatial size; $64^2$ instead of $512^2$ is ~64x fewer positions, so training and sampling are much faster at similar quality.

**Failure modes**: the decoder caps fidelity (small text, faces, fine texture); the latent is not a Gaussian-friendly space unless scaled; edits or losses applied in pixel space must backprop through the decoder (as in score distillation for 3-D, where the VAE encoder sits in the gradient path).""",
        "key_points": [
            "stage 1 autoencoder (perceptual + adversarial loss, KL/VQ regularized) compresses by factor f (8 in SD) to a spatial latent",
            "stage 2 diffusion runs in latent space; decoder maps samples back to pixels",
            "text conditioning via cross-attention: queries from latents, keys/values from frozen text-encoder tokens",
            "compute drops roughly with the number of spatial positions (64x for f=8)",
            "autoencoder bounds fidelity (fine detail, text) and latents need rescaling to unit variance",
        ],
        "links": [{"label": "Rombach et al. 2021 (LDM)", "url": "https://arxiv.org/abs/2112.10752"}],
    },
    {
        "id": "gen-score-distillation",
        "type": "recall",
        "track": "generative",
        "concept": "Guidance",
        "title": "Score distillation sampling for 3-D",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""You optimize a 3-D representation (NeRF or Gaussian splats) with parameters $\theta$ so its renders look like samples from a frozen 2-D text-to-image diffusion model. Write the score distillation (SDS) gradient, explain the trick that makes it cheap, and name its typical artifacts and why they happen.""",
        "answer": r"""Render $x = g(\theta)$ from a random camera, noise it to $x_t = \sqrt{\bar\alpha_t}x + \sqrt{1-\bar\alpha_t}\epsilon$, query the frozen denoiser with the prompt $y$, and use
$$\nabla_\theta \mathcal L_\text{SDS} = \mathbb E_{t,\epsilon}\Big[w(t)\,\big(\hat\epsilon_\phi(x_t; y, t) - \epsilon\big)\,\frac{\partial x}{\partial\theta}\Big].$$
The trick: the gradient of the diffusion loss w.r.t. $x$ contains the U-Net Jacobian $\partial\hat\epsilon/\partial x_t$; SDS **drops it**. That avoids backprop through the U-Net, and the remaining term pushes renders toward higher density under the (guided) model, so it is cheap and still works. Subtracting $\epsilon$ is a control variate that lowers variance and keeps the expected gradient intact.

Artifacts: SDS behaves like mode seeking on a sharpened distribution, and DreamFusion uses very high CFG (around 100), so results are over-saturated, over-smoothed and low in diversity. Independent per-view queries cause the multi-face "Janus" problem (each view wants a front-facing subject), mitigated with view-dependent prompts or multi-view diffusion priors. With latent diffusion the gradient also passes through the VAE encoder. Variants such as VSD (ProlificDreamer) replace $\epsilon$ with a learned estimate of the render distribution's score to reduce over-saturation.""",
        "key_points": [
            "SDS gradient: w(t) (eps_hat(x_t; y, t) - eps) dx/dtheta, with x = rendered image",
            "drops the U-Net Jacobian, so no backprop through the diffusion model",
            "subtracting eps is a variance-reducing baseline (control variate)",
            "needs very high CFG; causes over-saturation, over-smoothing and low diversity (mode seeking)",
            "Janus / multi-face problem from independent per-view 2-D supervision",
        ],
        "links": [{"label": "Poole et al. 2022 (DreamFusion)", "url": "https://arxiv.org/abs/2209.14988"}],
    },
    {
        "id": "gen-mode-collapse",
        "type": "recall",
        "track": "generative",
        "concept": "GANs",
        "title": "Mode collapse: cause and fixes",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""What is mode collapse in GANs, why does the adversarial game produce it, and what are the main remedies?""",
        "answer": r"""**What**: the generator maps many $z$ to a few outputs (one digit, one face), covering only some modes of $p_\text{data}$; partial collapse shows as low diversity at good per-sample quality.

**Why**: alternating gradient steps do not solve $\min_G\max_D$. If G moves against a fixed D, its best response is to put all mass on the single point D currently scores highest; D then adapts and G hops to another mode (cycling). The non-saturating loss with an optimal D minimizes $\mathrm{KL}(p_g\|p_\text{data}) - 2\mathrm{JS}$, whose reverse-KL part barely penalizes missing modes. When supports barely overlap, JS saturates and D's gradients carry little information about where the missing mass is.

**Remedies**: feed batch statistics to D (minibatch discrimination, minibatch std layer) so it can detect low diversity; Wasserstein / gradient-penalty losses and spectral normalization for smoother, informative critics; unrolled GANs (G anticipates D's response); two-timescale updates; packing; conditioning on labels; mode-covering objectives or hybrid models (VAE-GAN). Diagnose with precision/recall-for-distributions or coverage metrics, not FID alone.""",
        "key_points": [
            "generator outputs collapse onto few modes, low diversity",
            "alternating updates: G best-responds to the current D by concentrating mass where D is fooled, then cycles",
            "non-saturating objective is mode-seeking (reverse-KL-like), so missing modes are barely penalized",
            "fixes: minibatch discrimination / minibatch std, WGAN-GP or spectral norm, unrolled GANs",
            "measure diversity with precision/recall or coverage, not only FID",
        ],
    },
    {
        "id": "gen-gan-divergences",
        "type": "math",
        "track": "generative",
        "concept": "GANs",
        "title": "Optimal discriminator, Jensen-Shannon, and why WGAN",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""For the minimax value $V(G,D) = \mathbb E_{p_\text{data}}[\log D(x)] + \mathbb E_{p_g}[\log(1-D(x))]$:
(a) derive the optimal discriminator for a fixed generator;
(b) show that the generator then minimizes a Jensen-Shannon divergence;
(c) explain why this gives useless gradients when $p_g$ and $p_\text{data}$ have (nearly) disjoint supports;
(d) describe how the Wasserstein GAN changes the objective and how its constraint is enforced.""",
        "answer": r"""(a) $V = \int\big[p_d(x)\log D(x) + p_g(x)\log(1-D(x))\big]dx$. Maximize pointwise: $a\log y + b\log(1-y)$ peaks at $y = a/(a+b)$, so
$$D^*(x) = \frac{p_d(x)}{p_d(x)+p_g(x)}.$$
(b) Substitute and let $m = \tfrac12(p_d+p_g)$:
$$V(G,D^*) = \mathbb E_{p_d}\log\frac{p_d}{2m} + \mathbb E_{p_g}\log\frac{p_g}{2m} = -\log 4 + 2\,\mathrm{JS}(p_d\,\|\,p_g).$$
The minimum $-\log 4$ is reached iff $p_g = p_d$, where $D^* = \tfrac12$.

(c) Natural images lie near low-dimensional manifolds, and early generators produce another low-dimensional set, so the supports generically do not overlap. Then $\mathrm{JS} = \log 2$ no matter how close the two sets are. A (near-)optimal $D$ separates them perfectly and gives no signal about which direction to move. The minimax generator loss saturates (vanishing gradients). The non-saturating loss keeps a gradient, but it is unstable and high-variance (Arjovsky and Bottou 2017).

(d) **WGAN** minimizes the earth-mover distance $W_1(p_d, p_g) = \inf_\gamma\mathbb E_{(x,y)\sim\gamma}\lVert x-y\rVert$. It is continuous in the generator parameters and keeps shrinking as the supports approach each other. Kantorovich-Rubinstein duality gives
$$W_1 = \sup_{\lVert f\rVert_L\le1}\mathbb E_{p_d}f(x) - \mathbb E_{p_g}f(x).$$
The critic $f$ is unbounded (no sigmoid or log) and maximizes this gap; the generator minimizes $-\mathbb E_{p_g}f$. The 1-Lipschitz constraint can be enforced in three ways:
- weight clipping (crude: it limits capacity and is sensitive to the clip value);
- a **gradient penalty**, $\lambda\,\mathbb E_{\hat x}(\lVert\nabla f(\hat x)\rVert - 1)^2$ on random interpolates between real and fake samples ($\lambda = 10$);
- **spectral normalization**, which divides each weight matrix by its largest singular value.

Benefits: the critic can be trained close to optimality without killing gradients, and its loss tracks sample quality.""",
        "key_points": [
            "D*(x) = p_data(x) / (p_data(x) + p_g(x)) from pointwise maximization of a log y + b log(1 - y)",
            "V(G, D*) = -log 4 + 2 JS(p_data || p_g), minimized iff p_g = p_data (D* = 1/2)",
            "with (nearly) disjoint low-dimensional supports JS is constant log 2, so a near-optimal D gives vanishing (minimax) or unstable (non-saturating) gradients",
            "WGAN uses W1 via Kantorovich-Rubinstein duality: sup over 1-Lipschitz critics of E_data f - E_g f, continuous even for disjoint supports",
            "Lipschitz constraint enforced by weight clipping, gradient penalty on interpolates, or spectral normalization",
        ],
        "links": [{"label": "WGAN (arXiv 1701.07875)", "url": "https://arxiv.org/abs/1701.07875"},
                  {"label": "WGAN-GP (arXiv 1704.00028)", "url": "https://arxiv.org/abs/1704.00028"},
                  {"label": "Lilian Weng: from GAN to WGAN", "url": "https://lilianweng.github.io/posts/2017-08-20-gan/"}],
        "source": "https://lilianweng.github.io/posts/2017-08-20-gan/",
    },
    {
        "id": "gen-cfg-tradeoff",
        "type": "math",
        "track": "generative",
        "concept": "Guidance",
        "title": "What distribution does CFG sample, and why it trades diversity",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Starting from Bayes' rule, show which (unnormalized) distribution classifier-free guidance with scale $s$ targets in score space. Use it to explain the quality/diversity trade-off and why the result is not exactly that distribution.""",
        "answer": r"""Bayes: $\log p(c\mid x) = \log p(x\mid c) - \log p(x) + \text{const}$, so $\nabla_x\log p(c\mid x) = \nabla\log p(x\mid c) - \nabla\log p(x)$. CFG uses
$$\tilde s = \nabla\log p(x) + s\big(\nabla\log p(x\mid c) - \nabla\log p(x)\big) = \nabla\log\big[p(x)\,p(c\mid x)^{s}\big].$$
So at each noise level it follows the score of $p_t(x)\,p_t(c\mid x)^s \propto p_t(x\mid c)^s\,p_t(x)^{1-s}$. With $s>1$ the implicit classifier is sharpened: mass moves to regions where $c$ is most identifiable, which raises prompt adherence and per-sample quality (IS, CLIP score), shrinks diversity, and gives a U-shaped FID vs scale curve. Very high $s$ over-saturates.

It is not exactly sampling that tilted distribution: the tilt is applied to each noisy marginal $p_t$ separately, and $\{p_t(x)p_t(c\mid x)^s\}_t$ are not the marginals of one diffusion process from the tilted $p_0$, so the result is a heuristic (correcting it needs extra MCMC steps or a different construction). Classifier guidance does the same with an explicit noisy classifier $\nabla\log p_\phi(c\mid x_t)$.""",
        "key_points": [
            "grad log p(c|x) = grad log p(x|c) - grad log p(x) (implicit classifier via Bayes)",
            "guided score = grad log [p(x) p(c|x)^s], equivalently p(x|c)^s p(x)^(1-s)",
            "s > 1 sharpens the classifier: better fidelity/adherence, less diversity, U-shaped FID vs scale",
            "tilt is applied per noise level, which does not correspond to a single diffusion of the tilted data distribution",
        ],
    },
    {
        "id": "gen-flow-vs-diffusion",
        "type": "recall",
        "track": "generative",
        "concept": "Flow matching",
        "title": "Flow matching vs diffusion",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""How does flow matching relate to diffusion? Is it a different model class? What practical advantages are claimed for straight (rectified) paths, and what did large models like SD3 adopt?""",
        "answer": r"""Flow matching learns a velocity field $v_\theta(x,t)$ whose ODE transports noise to data, trained by regressing on conditional velocities of a chosen probability path (simulation-free, like diffusion's denoising loss). Diffusion is a special case: Gaussian paths $x_t = \alpha_t x_0 + \sigma_t\epsilon$ with the variance-preserving schedule, and its probability-flow ODE is a flow with velocity linear in $(x_t, \hat\epsilon)$. So $\epsilon$-, $x_0$-, $v$- and velocity prediction are reparameterizations; what differs is the **path** (schedule) and the **loss weighting over t**.

Straight paths $x_t = (1-t)x_0 + t x_1$ (rectified flow, OT-style conditional paths) give simpler targets ($x_1 - x_0$) and less curved trajectories, so ODE solvers need fewer steps. The marginal field is still curved where conditional paths cross; "reflow" retrains on the model's own noise-to-sample couplings to straighten further, enabling few-step or one-step distillation.

SD3 uses a rectified-flow objective with a transformer backbone (MM-DiT) and samples $t$ from a logit-normal distribution so training concentrates on intermediate noise levels. The ODE view also allows any source distribution, not just Gaussian.""",
        "key_points": [
            "flow matching regresses a velocity field on conditional path velocities, simulation-free",
            "diffusion is a special case (Gaussian paths); eps/x0/v/velocity predictions are reparameterizations",
            "differences are the path/schedule and the loss weighting over time",
            "straight (rectified) paths are less curved, so fewer solver steps; reflow straightens further",
            "SD3 uses rectified flow with logit-normal timestep sampling",
        ],
        "links": [{"label": "Esser et al. 2024 (SD3)", "url": "https://arxiv.org/abs/2403.03206"}],
    },
    {
        "id": "gen-invent-coupling",
        "type": "intuition",
        "track": "generative",
        "concept": "Normalizing flows",
        "title": "Invent a normalizing-flow layer (coupling vs autoregressive flows)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""You want a generative model with an **exact** log-likelihood: an invertible network $f$ maps data $x \in \mathbb R^d$ to $z = f(x) \sim \mathcal N(0, I)$. (a) Write $\log p(x)$. (b) A generic layer needs an $O(d^3)$ log-determinant and possibly an iterative inverse. Propose a layer family whose inverse and log-det are cheap but which can still use arbitrary neural networks. (c) Autoregressive flows come in two directions (MAF and IAF): which is fast for density evaluation, which for sampling, and why? (d) What structural limits explain why flows trail diffusion models in sample quality?""",
        "answer": r"""(a) Change of variables: $\log p(x) = \log p_z(f(x)) + \log\lvert\det \partial f/\partial x\rvert$, summed over the stacked layers.

(b) Make the Jacobian **triangular**, so the determinant is the product of the diagonal. **Coupling layer** (NICE, RealNVP): split $x = (x_a, x_b)$ and keep $y_a = x_a$; set $y_b = x_b\odot e^{s(x_a)} + t(x_a)$. Then $\log\lvert\det\rvert = \sum s(x_a)$. The inverse is $x_b = (y_b - t(x_a))e^{-s(x_a)}$, so $s$ and $t$ can be any networks and are never inverted. Alternate the split (or use Glow's invertible 1×1 convolutions) so every dimension gets transformed. Multi-scale squeezing keeps the cost manageable.

(c) **Autoregressive flows** transform each dimension using all earlier ones: $y_i = x_i e^{s_i(x_{<i})} + t_i(x_{<i})$, with masked networks (MADE). They are more expressive per layer than coupling.
- **MAF** computes $s_i, t_i$ from the data $x$. Density evaluation takes one parallel pass, but sampling must invert dimension by dimension ($d$ sequential passes).
- **IAF** computes them from the noise side. Sampling is parallel, but the density of an external point is sequential.

So MAF suits density estimation and IAF suits fast sampling, for example VAE posteriors or Parallel WaveNet's distilled student.

(d) The limits are structural:
- **Bijectivity**: no dimensionality reduction, so every layer runs at full data dimension.
- **Topology**: a smooth bijection from a Gaussian cannot cleanly produce disconnected or manifold-supported data.
- **Weak layers**: each layer is restricted, so flows need very deep stacks.
- **Discrete data**: pixels must be dequantized (add uniform noise) to report bits/dim.

Continuous flows (neural ODEs, FFJORD) relax the architecture. They replace the determinant with $\frac{d\log p}{dt} = -\mathrm{tr}\,\frac{\partial f}{\partial z}$, estimated by Hutchinson's trick. Flow matching trains such flows without simulating the ODE.""",
        "key_points": [
            "change of variables: log p(x) = log p_z(f(x)) + log |det df/dx|",
            "a triangular Jacobian makes the log-det a sum of log-diagonal terms (O(d) instead of O(d^3))",
            "coupling layer: x_a passes through, x_b is scaled and shifted by networks s(x_a), t(x_a); inverse needs no network inversion; log-det = sum s; alternate the partition",
            "MAF: one-pass density, sequential sampling; IAF: parallel sampling, sequential density of external points",
            "limits: dimension-preserving bijection, topology constraints, dequantization for discrete data; continuous flows use the Jacobian trace (Hutchinson)",
        ],
        "links": [{"label": "MAF (arXiv 1705.07057)", "url": "https://arxiv.org/abs/1705.07057"},
                  {"label": "IAF (arXiv 1606.04934)", "url": "https://arxiv.org/abs/1606.04934"},
                  {"label": "Lilian Weng: flow-based models", "url": "https://lilianweng.github.io/posts/2018-10-13-flow-models/"}],
        "source": "https://lilianweng.github.io/posts/2018-10-13-flow-models/",
    },
    {
        "id": "gen-eval-metrics",
        "type": "recall",
        "track": "generative",
        "concept": "Evaluation",
        "title": "IS, FID, precision/recall: what each measures and misses",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""How do you evaluate an image generative model? Define the Inception Score and FID and say what each misses. Explain precision and recall for generative models and why they are reported separately. What would you add for a text-to-image model, and why is likelihood (bits/dim) not enough?""",
        "answer": r"""**Inception Score**: $\mathrm{IS} = \exp\big(\mathbb E_x\,\mathrm{KL}(p(y\mid x)\,\|\,p(y))\big)$ with an ImageNet classifier. It is high when each sample is confidently classified (fidelity) and the marginal $p(y)$ is spread over classes (diversity), with a maximum of 1000. It never looks at real data, it is blind to mode collapse *within* a class, and it is meaningless off ImageNet-like domains.

**FID**: fit Gaussians to Inception pool features of real and generated images and compute $\lVert\mu_r-\mu_g\rVert^2 + \mathrm{tr}(\Sigma_r+\Sigma_g-2(\Sigma_r\Sigma_g)^{1/2})$. Lower is better. It compares against data and reacts to both fidelity and diversity, but folds them into one number. Its weaknesses:
- It is biased in the sample count, so fix $N$ (for example 50k).
- It assumes the features are Gaussian.
- It inherits ImageNet feature biases, and can even be lowered by matching ImageNet class statistics.
- It is sensitive to resizing and compression details.

**Precision and recall** (Kynkäänniemi et al.): approximate each manifold by the union of k-NN balls around its samples in feature space.
- Precision is the fraction of generated samples that land inside the real manifold (fidelity).
- Recall is the fraction of real samples that land inside the generated manifold (coverage).

Truncation or high guidance raises precision and lowers recall, which FID alone hides. Density and coverage are a more outlier-robust variant.

**Text-to-image**: add CLIP score (image-prompt cosine) for prompt adherence, compositional benchmarks, and human preference studies. Plot FID against CLIP score across guidance scales. FID computed with DINOv2 features tracks human judgment better than with Inception features.

**Likelihood**: bits/dim is dominated by imperceptible low-level detail. Good likelihood and good samples can come apart in both directions, and GANs have no likelihood at all.""",
        "key_points": [
            "IS = exp(E_x KL(p(y|x) || p(y))): confident per-sample predictions and a diverse class marginal; never compares to real data and misses within-class collapse",
            "FID = ||mu_r - mu_g||^2 + tr(S_r + S_g - 2 (S_r S_g)^(1/2)) on Inception features; lower is better; one number mixing fidelity and diversity",
            "FID pitfalls: biased in sample count (fix N), ImageNet-feature bias, Gaussian assumption, preprocessing sensitivity",
            "precision = generated samples inside the real k-NN manifold (fidelity); recall = real samples inside the generated manifold (coverage); guidance/truncation trades them",
            "text-to-image: CLIP score for prompt alignment plus human preference; bits/dim does not track perceptual sample quality",
        ],
        "links": [{"label": "Improved precision and recall (arXiv 1904.06991)", "url": "https://arxiv.org/abs/1904.06991"},
                  {"label": "Exposing flaws of metrics (arXiv 2306.04675)", "url": "https://arxiv.org/abs/2306.04675"}],
        "source": "https://sebastianraschka.com/books/ml-q-and-ai-chapters/ch09/",
    },
    {
        "id": "gen-elbo-derivation",
        "type": "math",
        "track": "generative",
        "concept": "VAEs",
        "title": "Derive the ELBO two ways",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Derive the evidence lower bound for a latent-variable model $p_\theta(x,z) = p(z)p_\theta(x\mid z)$ with an encoder $q_\phi(z\mid x)$. Show (a) the exact gap, and (b) the reconstruction minus KL form. Then say what causes posterior collapse.""",
        "answer": r"""(a) For any $q$:
$$\log p_\theta(x) = \mathbb E_{q}\Big[\log\frac{p_\theta(x,z)}{q_\phi(z\mid x)}\Big] + \mathrm{KL}\big(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x)\big).$$
(Expand $\log p(x) = \log p(x,z) - \log p(z\mid x)$ and take $\mathbb E_q$.) KL $\ge 0$, so the first term, the ELBO, is a lower bound, tight iff $q$ equals the true posterior. Maximizing it over $\phi$ shrinks the gap; over $\theta$ it raises likelihood. (Jensen's inequality on $\log\mathbb E_q[p(x,z)/q]$ gives the same bound without the gap.)

(b) Split $\log p(x,z) = \log p(x\mid z) + \log p(z)$:
$$\mathrm{ELBO} = \mathbb E_q[\log p_\theta(x\mid z)] - \mathrm{KL}\big(q_\phi(z\mid x)\,\|\,p(z)\big).$$
Reconstruction rewards informative codes; the KL (the "rate") charges nats for every bit $z$ carries about $x$.

**Posterior collapse**: with a powerful autoregressive decoder, $p(x\mid z)$ can model $x$ without $z$, so the optimum sets $q(z\mid x) = p(z)$ (KL = 0) and $z$ is ignored. Fixes: KL annealing, free bits, weaker decoders, $\beta<1$, skip connections from $z$.""",
        "key_points": [
            "log p(x) = ELBO + KL(q(z|x) || p(z|x)), so ELBO is a lower bound tight iff q is the true posterior",
            "ELBO = E_q[log p(x|z)] - KL(q(z|x) || p(z))",
            "KL term is the rate: penalizes information z carries about x",
            "posterior collapse: strong decoder ignores z, q matches the prior, KL goes to 0",
            "fixes: KL annealing, free bits, weaker decoder",
        ],
    },
]
