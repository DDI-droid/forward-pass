# Post-training & Alignment track (id prefix post-).
# Expected values in tests were computed with independent loop-based reference code (math module,
# per-token loops), not with the vectorized solutions below.
# DeepSeek-R1 facts are taken from the local copy of arXiv 2501.12948v2 (Jan 2026 revision).

SFT_SETUP = '''
import numpy as np
_L = np.random.default_rng(0).normal(size=(2, 5, 7))
_IDS = np.array([[1, 4, 2, 6, 0], [3, 3, 5, 1, 2]])
# Same logits, but positions that predict prompt tokens or padding are perturbed.
_L_MOD = _L.copy()
_L_MOD[0, 0] += 50.0
_L_MOD[0, 4] -= 30.0
_L_MOD[1, 3] *= 9.0
_L_MOD[1, 4] = 0.0
'''

GRPO_SETUP = '''
import numpy as np
_LP = np.array([[-1.0, -0.5, -2.0], [-0.2, -1.5, -0.9]])
_OLD = np.array([[-1.1, -0.5, -1.5], [-0.2, -1.0, -1.2]])
_REF = np.array([[-1.3, -0.4, -2.0], [-0.5, -1.5, -0.7]])
_MASK = np.array([[1, 1, 1], [1, 1, 0]])
_LP_PAD = _LP.copy(); _LP_PAD[1, 2] = 5.0
_OLD_PAD = _OLD.copy(); _OLD_PAD[1, 2] = -9.0
'''

LORA_SETUP = '''
import numpy as np
def _lora_case():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(5, 8)); W = rng.normal(size=(6, 8))
    A = rng.normal(size=(2, 8)); B = rng.normal(size=(6, 2))
    return x, W, A, B, 4.0
'''

RLOO_SETUP = r'''
def _rloo_ref(scores, logp, ref, beta):
    scores, logp, ref = (np.asarray(a, float) for a in (scores, logp, ref))
    P, k = scores.shape
    out = np.zeros((P, k))
    for p in range(P):
        R = [scores[p, j] - beta * (logp[p, j] - ref[p, j]) for j in range(k)]
        for i in range(k):
            others = [R[j] for j in range(k) if j != i]
            out[p, i] = R[i] - sum(others) / len(others)
    return out
_q = np.random.RandomState(11)
SC = _q.randn(3, 5); LPQ = -_q.rand(3, 5) * 30; RFQ = LPQ + _q.randn(3, 5)
'''

PL_SETUP = r'''
import itertools
def _pl_prob(r, perm):
    # probability of a full ranking as an explicit product of choice probabilities
    p, rest = 1.0, list(perm)
    while rest:
        den = sum(math.exp(r[j]) for j in rest)
        p *= math.exp(r[rest[0]]) / den
        rest = rest[1:]
    return p
R4 = [0.3, -1.2, 2.0, 0.7]
'''

GSPO_SETUP = r'''
LPG = np.array([[-1.0, -0.5, -2.0], [-0.2, -1.5, 9.0]])
OLDG = np.array([[-1.3, -0.5, -1.4], [-0.4, -1.9, -7.0]])
MASKG = np.array([[1, 1, 1], [1, 1, 0]])
S0 = float(np.prod(np.exp([0.3, 0.0, -0.6])) ** (1 / 3))
S1 = float(np.prod(np.exp([0.2, 0.4])) ** (1 / 2))
LONG_LP = np.full((1, 4000), -1.0); LONG_OLD = LONG_LP - 0.01; LONG_M = np.ones((1, 4000))
'''

ITEMS = [
    # ------------------------------------------------------------------ code
    {
        "id": "post-sft-masked-loss",
        "type": "code",
        "track": "posttraining",
        "concept": "SFT",
        "title": "SFT loss with prompt and padding masking",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `sft_loss(logits, input_ids, prompt_lens, seq_lens)`: the mean next-token cross-entropy over **response tokens only**.

- `logits`: `(B, T, V)`; `logits[b, t]` is the model's prediction for token `input_ids[b, t + 1]` (standard causal shift).
- `input_ids`: `(B, T)` ints. Sequence `b` = prompt tokens `[0, prompt_lens[b])`, response tokens `[prompt_lens[b], seq_lens[b])`, then padding.
- A target position `j = t + 1` counts iff `prompt_lens[b] <= j < seq_lens[b]`.
- Return the **token-level mean** of $-\log\mathrm{softmax}(\text{logits}[b,t])[\text{input\_ids}[b,t+1]]$ over all counted positions in the batch (a Python float). Must be stable for logits of magnitude ~1e3.

**Example**: `B = 1`, `T = 3`, `V = 4`, `prompt_lens = [1]`, `seq_lens = [3]` counts positions `t = 0, 1` (targets `input_ids[0, 1]` and `input_ids[0, 2]`). With all-zero logits the loss is $\log 4$.

Constraints: every row has at least one counted position.""",
        "setup": SFT_SETUP,
        "starter": "def sft_loss(logits, input_ids, prompt_lens, seq_lens):\n    import numpy as np\n    pass\n",
        "solution": """def sft_loss(logits, input_ids, prompt_lens, seq_lens):
    import numpy as np
    L = np.asarray(logits, dtype=float)
    ids = np.asarray(input_ids)
    B, T, V = L.shape
    z = L[:, :-1, :]
    z = z - z.max(axis=-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    tgt = ids[:, 1:]
    tok_lp = np.take_along_axis(logp, tgt[..., None], axis=-1)[..., 0]
    j = np.arange(1, T)[None, :]
    pl = np.asarray(prompt_lens)[:, None]; sl = np.asarray(seq_lens)[:, None]
    mask = (j >= pl) & (j < sl)
    return float(-(tok_lp * mask).sum() / mask.sum())
""",
        "tests": [
            {"call": "sft_loss(np.zeros((1, 3, 4)), np.array([[0, 2, 3]]), [1], [3])", "expect": "np.log(4)"},
            {"call": "sft_loss(_L, _IDS, [2, 1], [5, 4])", "expect": "1.8708884168363078"},
            {"call": "sft_loss(_L_MOD, _IDS, [2, 1], [5, 4])", "expect": "1.8708884168363078", "hidden": True},
            {"call": "sft_loss(_L, _IDS, [4, 1], [5, 2])", "expect": "1.4206947228316902", "hidden": True},
            {"call": "sft_loss(_L * 1000, _IDS, [2, 1], [5, 4])", "expect": "845.2036875527356", "tol": 1e-8, "hidden": True},
            {"call": "sft_loss(np.array([[[0., 0., 2., 0.], [0., -1., 0., 0.], [9., 9., 9., 9.]]]), np.array([[0, 2, 3]]), [1], [3])",
             "expect": "0.7775181271379458", "hidden": True},
        ],
        "answer": r"""Shift, then mask: `logits[:, :-1]` scores `input_ids[:, 1:]`. Build the mask over target positions $j=t+1$ as `prompt_len <= j < seq_len`, take `log_softmax` via log-sum-exp, gather with `take_along_axis`, and average over masked tokens. Cost $O(BTV)$.

Pitfalls: (1) off-by-one between logits and targets, the most common SFT bug, so test that perturbing prompt-position logits leaves the loss unchanged; (2) computing loss on prompt tokens, which wastes capacity on modeling user text and can teach the model to emit prompts; (3) **token-mean vs sequence-mean**: averaging per sequence first upweights tokens of short responses, and mean over the whole batch's tokens is the common default, but it changes the effective weight of long examples; (4) the final logit position predicts nothing; (5) use a fused log-softmax for stability.""",
    },
    {
        "id": "post-bt-reward-loss",
        "type": "code",
        "track": "posttraining",
        "concept": "Reward modeling",
        "title": "Bradley-Terry reward-model loss and pairwise accuracy",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `bt_loss(r_chosen, r_rejected)` returning `(loss, acc)`.

- Inputs: 1-D arrays of reward-model scores for the preferred and dispreferred response of each pair.
- `loss` $= \frac1N\sum_i -\log\sigma(r^{c}_i - r^{r}_i)$, computed stably (margins like $\pm1000$ must work).
- `acc` = fraction of pairs with $r^c_i > r^r_i$ (strict; ties count as wrong).

**Example**
```
bt_loss([1., 0.5, 2.], [0., 1., 2.])  ->  (0.66016195, 0.33333333)
bt_loss([-1000.], [0.])               ->  (1000.0, 0.0)
```""",
        "starter": "def bt_loss(r_chosen, r_rejected):\n    import numpy as np\n    pass\n",
        "solution": """def bt_loss(r_chosen, r_rejected):
    import numpy as np
    d = np.asarray(r_chosen, dtype=float) - np.asarray(r_rejected, dtype=float)
    loss = np.logaddexp(0.0, -d).mean()
    return float(loss), float((d > 0).mean())
""",
        "tests": [
            {"call": "bt_loss([1., 0.5, 2.], [0., 1., 2.])", "expect": "[0.6601619507527583, 1/3]"},
            {"call": "bt_loss([-1000.], [0.])", "expect": "[1000.0, 0.0]"},
            {"call": "bt_loss([3.], [1.])", "expect": "[0.1269280110429725, 1.0]", "hidden": True},
            {"call": "bt_loss([1000., 0.], [0., 0.])", "expect": "[np.log(2) / 2, 0.5]", "hidden": True},
        ],
        "answer": r"""$-\log\sigma(d) = \mathrm{softplus}(-d) = $ `logaddexp(0, -d)`, which is stable for both signs, whereas `log(sigmoid(d))` underflows to $\log 0$ for very negative $d$. Gradient w.r.t. $d$: $-(1-\sigma(d))$, so confidently correct pairs contribute almost nothing.

Modeling notes: Bradley-Terry assumes $P(y_w\succ y_l)=\sigma(r_w-r_l)$, so rewards are identified only up to a per-prompt constant. Add a small centering penalty or normalize reward statistics before RL. The RM is usually the SFT model with a scalar head read at the final token. InstructGPT trained on all $\binom K2$ pairs from one ranking as a single batch element to avoid overfitting to correlated pairs. Held-out pairwise accuracy is typically only about 65-75% on human data (inter-annotator agreement is about that), so a 0.7 accuracy RM is normal. Accuracy alone says little about over-optimization risk.""",
    },
    {
        "id": "post-plackett-luce-loss",
        "type": "code",
        "track": "posttraining",
        "concept": "Reward modeling",
        "title": "Plackett-Luce (K-wise) reward-model loss",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://arxiv.org/abs/2504.12501",
        "prompt": r"""Annotators rank $K$ responses to one prompt. Under the Plackett-Luce model, the ranking is built by repeatedly picking the best of the remaining responses with softmax probabilities over their rewards:

$$P(\pi\mid r)=\prod_{k=0}^{K-1}\frac{e^{r_{\pi_k}}}{\sum_{j\ge k}e^{r_{\pi_j}}}.$$

Implement `pl_loss(rewards, ranking)` returning the negative log-likelihood $-\log P(\pi\mid r)$ (a float).
- `rewards`: length-$K$ list/array of reward-model scores.
- `ranking`: the indices of the responses from **most** to **least** preferred (a permutation of `range(K)`).
- Must be stable for rewards of magnitude 1000.

**Example**
```
pl_loss([0., 0.], [0, 1])          ->  0.6931     # log 2
pl_loss([2., 0., 1.], [0, 2, 1])   ->  0.7209
```""",
        "setup": PL_SETUP,
        "starter": "def pl_loss(rewards, ranking):\n    import numpy as np\n    pass\n",
        "solution": r"""def pl_loss(rewards, ranking):
    import numpy as np
    r = np.asarray(rewards, dtype=float)[list(ranking)]   # rewards in ranked order
    nll = 0.0
    for k in range(len(r) - 1):                            # last factor is 1
        tail = r[k:]
        m = tail.max()
        nll += m + np.log(np.exp(tail - m).sum()) - r[k]
    return float(nll)
""",
        "tests": [
            {"call": "pl_loss([0., 0.], [0, 1])", "expect": "np.log(2)"},
            {"call": "pl_loss([2., 0., 1.], [0, 2, 1])", "expect": "-np.log(_pl_prob([2., 0., 1.], [0, 2, 1]))"},
            {"call": "pl_loss([0.3, 1.7], [1, 0])", "expect": "np.logaddexp(0, -(1.7 - 0.3))", "hidden": True},
            {"call": "sum(math.exp(-pl_loss(R4, p)) for p in itertools.permutations(range(4)))", "expect": "1.0", "hidden": True},
            {"call": "pl_loss(R4, [3, 0, 2, 1])", "expect": "-np.log(_pl_prob(R4, [3, 0, 2, 1]))", "hidden": True},
            {"call": "(pl_loss([1000., 0., -1000.], [0, 1, 2]), pl_loss([1000., 0., -1000.], [2, 1, 0]))", "expect": "(0.0, 3000.0)", "hidden": True},
        ],
        "answer": r"""Reorder the rewards by the ranking, then for each position $k$ add $\mathrm{logsumexp}(r_{\pi_k},\dots,r_{\pi_{K-1}}) - r_{\pi_k}$, using the max trick. $O(K^2)$, or $O(K)$ with a reverse cumulative logsumexp.

**Facts to know**
- At $K=2$ it reduces exactly to Bradley-Terry: $-\log\sigma(r_w-r_l)$ (the third test).
- It is a proper distribution over the $K!$ rankings (the fourth test), so it uses the *whole* ranking in one likelihood. InstructGPT instead turned each ranking into all $\binom K2$ BT pairs, batched together as one element. Those pairs are correlated, and their summed log-likelihood is not the PL likelihood.
- Like BT, rewards are identified only up to a per-prompt constant.
- Zhu, Jordan & Jiao (2023) analyse the MLE under pairwise and K-wise comparisons; the RLHF book notes the K-wise loss was used to train Starling's reward models.
- Ranking many responses is cheaper per comparison for annotators, but long rankings are noisy at the bottom. Truncated variants keep only the top few factors (top-1 alone is a softmax "choice" loss).""",
        "links": [{"label": "RLHF book (Lambert), reward modeling", "url": "https://arxiv.org/abs/2504.12501"},
                  {"label": "Zhu et al. 2023, K-wise comparisons", "url": "https://arxiv.org/abs/2301.11270"}],
    },
    {
        "id": "post-dpo-loss",
        "type": "code",
        "track": "posttraining",
        "concept": "DPO & variants",
        "title": "DPO loss from policy and reference log-probs",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `dpo_loss(pol_chosen, pol_rejected, ref_chosen, ref_rejected, beta)` returning `(loss, acc)`.

Inputs are 1-D arrays of **sequence** log-probs $\log\pi(y|x)$ (summed over response tokens).

- Implicit rewards: $\hat r_w = \beta(\log\pi_\theta(y_w|x)-\log\pi_{ref}(y_w|x))$, $\hat r_l$ likewise.
- `loss` $=\frac1N\sum_i-\log\sigma(\hat r_{w,i}-\hat r_{l,i})$, numerically stable.
- `acc` = fraction of pairs with $\hat r_w > \hat r_l$ (strict).

**Example**
```
dpo_loss([-3.], [-4.], [-3.], [-4.], 0.5)  ->  (0.6931472, 0.0)     # policy == reference
```""",
        "starter": "def dpo_loss(pol_chosen, pol_rejected, ref_chosen, ref_rejected, beta):\n    import numpy as np\n    pass\n",
        "solution": """def dpo_loss(pol_chosen, pol_rejected, ref_chosen, ref_rejected, beta):
    import numpy as np
    pc, pr = np.asarray(pol_chosen, float), np.asarray(pol_rejected, float)
    rc, rr = np.asarray(ref_chosen, float), np.asarray(ref_rejected, float)
    rw = beta * (pc - rc)
    rl = beta * (pr - rr)
    h = rw - rl
    return float(np.logaddexp(0.0, -h).mean()), float((rw > rl).mean())
""",
        "tests": [
            {"call": "dpo_loss([-3.], [-4.], [-3.], [-4.], 0.5)", "expect": "[np.log(2), 0.0]"},
            {"call": "dpo_loss([-10., -12., -5.], [-11., -9., -5.5], [-10.5, -11., -6.], [-10.5, -10., -5.], 0.1)", "expect": "[0.6878308590815649, 2/3]"},
            {"call": "dpo_loss([-500.], [-1.], [-1.], [-300.], 1.0)", "expect": "[798.0, 0.0]", "hidden": True},
            {"call": "dpo_loss([-1.], [-500.], [-300.], [-1.], 1.0)", "expect": "[0.0, 1.0]", "hidden": True},
        ],
        "answer": r"""The loss is binary logistic regression on the implicit reward margin $h=\beta[(\log\pi_\theta-\log\pi_{ref})(y_w)-(\log\pi_\theta-\log\pi_{ref})(y_l)]$, computed as `logaddexp(0, -h)`. At initialization ($\pi_\theta=\pi_{ref}$), $h=0$ and the loss is $\log 2$, a good sanity check.

Practice: precompute reference log-probs once (the reference is frozen). Sum log-probs over **response** tokens only: DPO uses the true sequence log-likelihood (the sum), while averaging per token is SimPO's length-normalized choice. Compute policy and reference log-probs identically (dropout off, same tokenization, fp32 softmax). If the first logged loss is not $\ln 2$, the reference log-probs or the masks are wrong. Log chosen and rejected implicit rewards separately: margin accuracy can rise while both rewards fall (likelihood displacement). $\beta$ around 0.1 is typical; smaller $\beta$ lets the policy move further from the reference. Ties count as wrong so that the initial accuracy is 0, not 1.""",
        "links": [{"label": "DPO (arXiv 2305.18290)", "url": "https://arxiv.org/abs/2305.18290"}],
    },
    {
        "id": "post-simpo-loss",
        "type": "code",
        "track": "posttraining",
        "concept": "DPO & variants",
        "title": "SimPO loss (reference-free, length-normalized, margin)",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `simpo_loss(pol_chosen, pol_rejected, len_chosen, len_rejected, beta, gamma)`.

Inputs: 1-D arrays of **summed** policy log-probs and response lengths (token counts). No reference model.
$$\text{loss}=\frac1N\sum_i -\log\sigma\Big(\frac{\beta}{|y_w|}\log\pi_\theta(y_w|x)-\frac{\beta}{|y_l|}\log\pi_\theta(y_l|x)-\gamma\Big).$$
Return a float; compute stably.

**Example**
```
simpo_loss([-5.], [-5.], [5], [5], 2.5, 1.0)  ->  1.3132617      # softplus(1.0)
```""",
        "starter": "def simpo_loss(pol_chosen, pol_rejected, len_chosen, len_rejected, beta, gamma):\n    import numpy as np\n    pass\n",
        "solution": """def simpo_loss(pol_chosen, pol_rejected, len_chosen, len_rejected, beta, gamma):
    import numpy as np
    rw = beta * np.asarray(pol_chosen, float) / np.asarray(len_chosen, float)
    rl = beta * np.asarray(pol_rejected, float) / np.asarray(len_rejected, float)
    return float(np.logaddexp(0.0, -(rw - rl - gamma)).mean())
""",
        "tests": [
            {"call": "simpo_loss([-5.], [-5.], [5], [5], 2.5, 1.0)", "expect": "1.3132616875182228"},
            {"call": "simpo_loss([-20., -30.], [-12., -60.], [10, 20], [4, 20], 2.0, 0.5)", "expect": "0.140151506137651"},
            {"call": "simpo_loss([-2000.], [-10.], [10], [10], 1.0, 0.0)", "expect": "199.0", "hidden": True},
            {"call": "simpo_loss([-1.], [-1000.], [1], [1], 1.0, 1.0)", "expect": "0.0", "hidden": True},
        ],
        "answer": r"""SimPO's implicit reward is the **average** log-likelihood $\frac{\beta}{|y|}\log\pi_\theta(y|x)$. That matches how sequences are ranked at generation time and removes the length bias of summed log-probs. In the second visible test the chosen response has a lower total log-prob (−20 vs −12) but a higher per-token log-prob (−2 vs −3). The margin $\gamma$ asks the chosen reward to exceed the rejected one by a fixed gap (a hinge-like target), which improves separation.

Dropping the reference saves memory and compute, but removes the KL anchor. Regularization then comes only from the learning rate, early stopping, and data, so SimPO is more prone to drifting or degrading capabilities with too large $\beta$ or learning rate. $O(N)$.""",
        "links": [{"label": "SimPO (arXiv 2405.14734)", "url": "https://arxiv.org/abs/2405.14734"}],
    },
    {
        "id": "post-grpo-advantages",
        "type": "code",
        "track": "posttraining",
        "concept": "GRPO & RLVR",
        "title": "GRPO group-normalized advantages",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `grpo_advantages(rewards, eps=1e-6)`.

- `rewards`: `(P, G)` array: `G` sampled responses for each of `P` prompts.
- Return `(P, G)` advantages $A_{pi} = \dfrac{r_{pi}-\mathrm{mean}_p}{\mathrm{std}_p+\epsilon}$, with the mean and the **population** std (`ddof=0`) taken within each row.

**Example**
```
grpo_advantages([[1, 0, 0, 1], [1, 1, 1, 1]])
-> [[ 0.999998, -0.999998, -0.999998,  0.999998],
    [ 0.,        0.,        0.,        0.      ]]
```""",
        "starter": "def grpo_advantages(rewards, eps=1e-6):\n    import numpy as np\n    pass\n",
        "solution": """def grpo_advantages(rewards, eps=1e-6):
    import numpy as np
    r = np.asarray(rewards, dtype=float)
    mu = r.mean(axis=1, keepdims=True)
    sd = r.std(axis=1, keepdims=True)
    return (r - mu) / (sd + eps)
""",
        "tests": [
            {"call": "grpo_advantages([[1, 0, 0, 1], [1, 1, 1, 1]])", "expect": "np.array([[0.999998000004, -0.999998000004, -0.999998000004, 0.999998000004], [0., 0., 0., 0.]])"},
            {"call": "grpo_advantages([[0., 0.5, 1., 0.]])", "expect": "np.array([[-0.9045318519203719, 0.30151061730679063, 1.507553086533953, -0.9045318519203719]])"},
            {"call": "grpo_advantages(np.random.rand(5, 8))", "check": "out.shape == (5, 8) and np.allclose(out.mean(axis=1), 0) and np.allclose(out.std(axis=1), 1, atol=1e-4)", "hidden": True},
            {"call": "grpo_advantages([[1., 0., 0., 0., 0., 0., 0., 0.]])", "expect": "np.array([[7 / np.sqrt(7), -1 / np.sqrt(7), -1 / np.sqrt(7), -1 / np.sqrt(7), -1 / np.sqrt(7), -1 / np.sqrt(7), -1 / np.sqrt(7), -1 / np.sqrt(7)]])", "tol": 1e-5, "hidden": True},
        ],
        "answer": r"""The group mean is a per-prompt Monte Carlo baseline (no critic), and the std division rescales each prompt to unit variance. With binary rewards and success rate $p$ in the group, $A_{\text{correct}}=\sqrt{(1-p)/p}$ and $A_{\text{wrong}}=-\sqrt{p/(1-p)}$. A rare success on a hard prompt gets a big positive advantage. All-equal groups give exactly 0 advantage, so no learning signal comes from them, which is why DAPO's dynamic sampling filters them out.

Implementation differences matter: torch's `.std()` defaults to the unbiased (`ddof=1`) estimator, and the eps value varies. Dr. GRPO argues for dropping the std division entirely, because it upweights near-uniform (very easy or very hard) prompts. Leave-one-out baselines (RLOO) avoid including a sample in its own baseline.""",
        "links": [{"label": "DeepSeekMath / GRPO (arXiv 2402.03300)", "url": "https://arxiv.org/abs/2402.03300"}],
    },
    {
        "id": "post-grpo-loss",
        "type": "code",
        "track": "posttraining",
        "concept": "GRPO & RLVR",
        "title": "GRPO clipped token-level objective with k3 KL",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `grpo_loss(logp, old_logp, ref_logp, mask, adv, eps=0.2, beta=0.04)` for one group of `G` responses, returning a scalar **loss to minimize** (a float).

- `logp`, `old_logp`, `ref_logp`, `mask`: `(G, T)` per-token log-probs of the sampled tokens under the current, rollout (old) and reference policies; `mask` is 1 on response tokens. `adv`: `(G,)` sequence advantages (shared by all tokens of a response).
- Per token: $\rho = e^{\text{logp}-\text{old\_logp}}$, $\;s = \min(\rho A_i,\ \mathrm{clip}(\rho,1-\epsilon,1+\epsilon)A_i)$, $\;k = e^{\text{ref}-\text{logp}} - (\text{ref}-\text{logp}) - 1$.
- Objective $J = \frac1G\sum_i\frac{1}{|o_i|}\sum_{t\in o_i}\big(s_{it}-\beta k_{it}\big)$ (mean over each response's **valid** tokens, then mean over the group). Return $-J$.

**Example**: if `logp == old_logp == ref_logp`, then $\rho=1$ and $k=0$, so the loss is `-mean(adv)`.""",
        "setup": GRPO_SETUP,
        "starter": "def grpo_loss(logp, old_logp, ref_logp, mask, adv, eps=0.2, beta=0.04):\n    import numpy as np\n    pass\n",
        "solution": """def grpo_loss(logp, old_logp, ref_logp, mask, adv, eps=0.2, beta=0.04):
    import numpy as np
    lp = np.asarray(logp, float); olp = np.asarray(old_logp, float); rlp = np.asarray(ref_logp, float)
    m = np.asarray(mask, float); A = np.asarray(adv, float)[:, None]
    rho = np.exp(np.where(m > 0, lp - olp, 0.0))
    surr = np.minimum(rho * A, np.clip(rho, 1 - eps, 1 + eps) * A)
    d = np.where(m > 0, rlp - lp, 0.0)
    kl = np.exp(d) - d - 1.0
    per_tok = (surr - beta * kl) * m
    per_seq = per_tok.sum(axis=1) / m.sum(axis=1)
    return float(-per_seq.mean())
""",
        "tests": [
            {"call": "grpo_loss(_LP, _LP, _LP, _MASK, np.array([1.0, -0.5]), 0.2, 0.1)", "expect": "-0.25"},
            {"call": "grpo_loss(_LP, _OLD, _REF, _MASK, np.array([1.0, -1.0]), 0.2, 0.0)", "expect": "-0.0019502629647134562"},
            {"call": "grpo_loss(_LP, _OLD, _REF, _MASK, np.array([1.0, -1.0]), 0.2, 0.04)", "expect": "-0.0012354864995139936", "hidden": True},
            {"call": "grpo_loss(_LP_PAD, _OLD_PAD, _REF, _MASK, np.array([1.0, -1.0]), 0.2, 0.04)", "expect": "-0.0012354864995139936", "hidden": True},
            {"call": "grpo_loss(_LP, _OLD, _REF, _MASK, np.array([0.5, 2.0]), 0.1, 0.1)", "expect": "-1.0270226103360371", "hidden": True},
        ],
        "answer": r"""This is PPO's clipped surrogate with (a) one advantage per response, broadcast to all its tokens, (b) no value model, and (c) the KL to the reference **inside the loss** via the k3 estimator $\frac{\pi_{ref}}{\pi_\theta}-\log\frac{\pi_{ref}}{\pi_\theta}-1\ge0$, instead of as a per-token reward penalty. Mask before exponentiating, so garbage in padded positions cannot produce `inf`/`nan`. That is what the padded hidden test checks. $O(GT)$.

Aggregation is a real design choice. $\frac{1}{|o_i|}$ per sequence (original GRPO) gives each token of a short response more weight. DAPO uses a token-level mean over all tokens in the batch; Dr. GRPO uses a constant normalizer. On the first minibatch after a rollout $\pi_\theta=\pi_{old}$, so $\rho=1$ and clipping is inactive. It matters once a rollout is reused across several minibatch steps; R1 splits each rollout into 16 minibatches. DeepSeek-R1-Zero used $\beta=0.001$, 16 samples per question, and reset the reference to the current policy every 400 steps.""",
        "links": [{"label": "DeepSeek-R1 (arXiv 2501.12948)", "url": "https://arxiv.org/abs/2501.12948"}],
    },
    {
        "id": "post-gspo-loss",
        "type": "code",
        "track": "posttraining",
        "concept": "GRPO & RLVR",
        "title": "GSPO: sequence-level clipped importance ratio",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://github.com/stanford-cs336/assignment5-alignment",
        "prompt": r"""GSPO replaces GRPO's per-token importance ratios with one ratio per response: the **geometric mean** of the token ratios.

Implement `gspo_loss(logp, old_logp, mask, adv, eps=0.2)` returning `(loss, s)`:
- `logp`, `old_logp`, `mask`: `(G, T)`: per-token log-probs of the sampled tokens under the current and rollout policies; `mask` is 1 on response tokens (padding may contain garbage). `adv`: `(G,)` sequence advantages.
- $s_i = \exp\Big(\frac{1}{|o_i|}\sum_{t\in o_i}(\text{logp}_{it}-\text{old\_logp}_{it})\Big)$, computed in log space.
- $J = \frac1G\sum_i \min\big(s_iA_i,\ \mathrm{clip}(s_i,1-\epsilon,1+\epsilon)A_i\big)$; return `loss` $=-J$ (float) and `s` (array `(G,)`).

**Example**: if `logp == old_logp`, then `s` is all ones and the loss is `-mean(adv)`.""",
        "setup": GSPO_SETUP,
        "starter": "def gspo_loss(logp, old_logp, mask, adv, eps=0.2):\n    import numpy as np\n    pass\n",
        "solution": r"""def gspo_loss(logp, old_logp, mask, adv, eps=0.2):
    import numpy as np
    lp, olp = np.asarray(logp, float), np.asarray(old_logp, float)
    m = np.asarray(mask, float); A = np.asarray(adv, float)
    d = np.where(m > 0, lp - olp, 0.0)                 # ignore padding garbage
    s = np.exp(d.sum(axis=1) / m.sum(axis=1))          # geometric-mean ratio
    obj = np.minimum(s * A, np.clip(s, 1 - eps, 1 + eps) * A)
    return float(-obj.mean()), s
""",
        "tests": [
            {"call": "gspo_loss(LPG, OLDG, MASKG, np.array([1.0, -1.0]))", "expect": "(-(S0 - S1) / 2, np.array([S0, S1]))"},
            {"call": "gspo_loss(LPG, LPG, MASKG, np.array([0.5, 2.0]))", "expect": "(-1.25, np.array([1.0, 1.0]))"},
            {"call": "gspo_loss(LPG, OLDG, MASKG, np.array([-1.0, 1.0]))[0]", "expect": "-(-S0 + 1.2) / 2", "hidden": True},
            {"call": "gspo_loss(LPG, OLDG, MASKG, np.array([-1.0, 1.0]), eps=0.05)[0]", "expect": "-(-0.95 + 1.05) / 2", "hidden": True},
            {"call": "gspo_loss(LONG_LP, LONG_OLD, LONG_M, np.array([1.0]))", "expect": "(-np.exp(0.01), np.array([np.exp(0.01)]))", "hidden": True},
        ],
        "answer": r"""Mask the per-token log-ratio, average it over each response's valid tokens, exponentiate, and apply PPO's pessimistic clipped objective once per sequence. $O(GT)$. Working in log space matters: the product of 4000 token ratios of $e^{0.01}$ is $e^{40}$; the geometric mean is $e^{0.01}$.

**Why sequence level:** the reward and advantage belong to the whole response, so GSPO (Qwen, 2025) argues the importance weight should too. The exact sequence ratio $\prod_t\pi_\theta/\pi_{old}$ has variance that explodes with length, so they use its $1/|o|$ power. The gradient is $A_i s_i\frac{1}{|o_i|}\sum_t\nabla\log\pi_\theta(y_t)$, which builds in length normalization. Clipping then drops or keeps *whole responses*, so its ranges are far narrower than token-level $\epsilon$. The authors report it notably stabilizes MoE RL, used for Qwen3.

**The bias picture** (CS336 A5): token-level reweighting (PPO/GRPO) optimizes a surrogate in which the prefix and suffix around token $t$ come from the *old* policy. That is fine near on-policy, but biased as $\pi_\theta$ drifts. Sequence-level IS corrects this at the cost of variance; no IS is biased but lowest variance. **CISPO** (MiniMax-M1) clips the importance *weight* (stop-gradient) instead of the update, so rare high-ratio tokens still get gradient. Off-policyness is unavoidable in practice: minibatch reuse, asynchronous rollouts, and inference-engine vs trainer numerics all make $\pi_{old}\ne\pi_\theta$.""",
        "links": [{"label": "GSPO (arXiv 2507.18071)", "url": "https://arxiv.org/abs/2507.18071"},
                  {"label": "CS336 assignment 5 (alignment)", "url": "https://github.com/stanford-cs336/assignment5-alignment"}],
    },
    {
        "id": "post-kl-estimators",
        "type": "code",
        "track": "posttraining",
        "concept": "KL control",
        "title": "Per-token KL estimators k1, k2, k3",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Tokens are sampled from the policy $\pi_\theta$. Given per-sample log-probs `logp` (under $\pi_\theta$) and `ref_logp` (under $\pi_{ref}$), implement `kl_estimators(logp, ref_logp)` returning a tuple `(k1, k2, k3)` of arrays (same shape as the inputs), each a per-sample estimator of $\mathrm{KL}(\pi_\theta\|\pi_{ref})$.

With $\log r = \text{ref\_logp}-\text{logp}$:
- $k_1 = -\log r$
- $k_2 = \tfrac12(\log r)^2$
- $k_3 = (r-1)-\log r$

**Example**
```
kl_estimators(np.array([-1.0, -2.0]), np.array([-1.5, -1.0]))
-> k1 [0.5, -1.0], k2 [0.125, 0.5], k3 [0.1065307, 0.7182818]
```""",
        "starter": "def kl_estimators(logp, ref_logp):\n    import numpy as np\n    pass\n",
        "solution": """def kl_estimators(logp, ref_logp):
    import numpy as np
    log_r = np.asarray(ref_logp, float) - np.asarray(logp, float)
    k1 = -log_r
    k2 = 0.5 * log_r ** 2
    k3 = np.expm1(log_r) - log_r
    return k1, k2, k3
""",
        "tests": [
            {"call": "kl_estimators(np.array([-1.0, -2.0]), np.array([-1.5, -1.0]))",
             "expect": "[np.array([0.5, -1.0]), np.array([0.125, 0.5]), np.array([0.10653065971263342, 0.7182818284590451])]"},
            {"call": "kl_estimators(np.log(np.array([0.5, 0.3, 0.2])), np.log(np.array([0.25, 0.25, 0.5])))",
             "check": "abs((np.array([0.5, 0.3, 0.2]) * out[0]).sum() - 0.218011910943328) < 1e-9 and abs((np.array([0.5, 0.3, 0.2]) * out[2]).sum() - 0.218011910943328) < 1e-9"},
            {"call": "kl_estimators(np.random.randn(200), np.random.randn(200))", "check": "np.all(out[1] >= 0) and np.all(out[2] >= 0) and np.any(out[0] < 0)", "hidden": True},
            {"call": "kl_estimators(np.array([-0.7]), np.array([-0.7]))", "expect": "[np.array([0.]), np.array([0.]), np.array([0.])]", "hidden": True},
        ],
        "answer": r"""All three need only the two log-probs of the **sampled** token, never the full-vocabulary KL. Their properties (samples from $q=\pi_\theta$, $r=p/q$, $p=\pi_{ref}$):
- $k_1$ is unbiased but can be negative per sample, with high variance.
- $k_3=k_1+(r-1)$ is also unbiased, because $\mathbb E_q[r]=1$ makes $(r-1)$ a zero-mean control variate. It is always $\ge0$ since $\log r\le r-1$, and has low variance when $p\approx q$. GRPO uses it.
- $k_2$ is biased (it is a different f-divergence) but non-negative and low-variance; it matches KL to second order near $p=q$.

The second visible test checks unbiasedness exactly: the $\pi_\theta$-weighted averages of $k_1$ and $k_3$ over all outcomes equal the true KL (0.2180). Use `expm1` for accuracy near $r=1$.""",
    },
    {
        "id": "post-kl-shaped-rewards",
        "type": "code",
        "track": "posttraining",
        "concept": "RLHF with PPO & RLOO",
        "title": "RLHF per-token rewards with KL shaping",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Build the per-token reward used by PPO-based RLHF (InstructGPT style).

Implement `kl_shaped_rewards(logp, ref_logp, mask, scores, beta)` returning a `(B, T)` float array:
- `logp`, `ref_logp`: `(B, T)` per-token log-probs of the sampled response under the rollout policy and the frozen reference. `mask`: `(B, T)` 0/1, right-padded (ones then zeros, at least one 1 per row). `scores`: `(B,)` reward-model scores of each full response.
- Every valid token gets $-\beta(\text{logp}_t-\text{ref\_logp}_t)$.
- The reward-model score is **added** on the **last valid** token only.
- Padded positions are exactly 0.

**Example**
```
logp = [[-1.0, -0.5, -2.0]], ref = [[-1.3, -0.4, -2.0]], mask = [[1, 1, 1]], scores = [2.0], beta = 0.1
-> [[-0.03, 0.01, 2.0]]
```""",
        "setup": GRPO_SETUP,
        "starter": "def kl_shaped_rewards(logp, ref_logp, mask, scores, beta):\n    import numpy as np\n    pass\n",
        "solution": """def kl_shaped_rewards(logp, ref_logp, mask, scores, beta):
    import numpy as np
    lp = np.asarray(logp, float); rl = np.asarray(ref_logp, float); m = np.asarray(mask, float)
    out = -beta * (lp - rl) * m
    last = m.sum(axis=1).astype(int) - 1
    out[np.arange(lp.shape[0]), last] += np.asarray(scores, float)
    return out
""",
        "tests": [
            {"call": "kl_shaped_rewards([[-1.0, -0.5, -2.0]], [[-1.3, -0.4, -2.0]], [[1, 1, 1]], [2.0], 0.1)", "expect": "np.array([[-0.03, 0.01, 2.0]])"},
            {"call": "kl_shaped_rewards(_LP, _REF, _MASK, [2.0, -1.0], 0.1)", "expect": "np.array([[-0.03, 0.01, 2.0], [-0.03, -1.0, 0.0]])"},
            {"call": "kl_shaped_rewards(_LP, _REF, _MASK, [2.0, -1.0], 0.0)", "expect": "np.array([[0., 0., 2.0], [0., -1.0, 0.]])", "hidden": True},
            {"call": "kl_shaped_rewards([[-1.0, 7.0, 7.0]], [[-2.0, 0.0, 0.0]], [[1, 0, 0]], [0.5], 0.5)", "expect": "np.array([[0.0, 0.0, 0.0]])", "hidden": True},
        ],
        "answer": r"""Tokens are actions, prefixes are states, and the episode is the response. The sequence-level RM score is a terminal reward. The $-\beta\log(\pi/\pi_{ref})$ term is a dense per-token penalty whose sum is the sampled (k1) estimate of $\beta\,\mathrm{KL}(\pi\|\pi_{ref})$ for that response. GAE with $\gamma=1$ then spreads credit back through the response. Index of the last valid token: `mask.sum(1) - 1` for right padding (use the actual EOS position with left padding).

Why shaping instead of a separate KL loss: the penalty enters the return, so the critic and advantages account for it, and the optimization target is exactly $\mathbb E[r]-\beta\mathrm{KL}$. A side effect noted in the DeepSeek-R1 paper: summed per-token penalties grow with length, which implicitly discourages long responses. GRPO instead puts the KL in the loss.""",
        "links": [{"label": "InstructGPT (arXiv 2203.02155)", "url": "https://arxiv.org/abs/2203.02155"}],
    },
    {
        "id": "post-rloo-advantages",
        "type": "code",
        "track": "posttraining",
        "concept": "RLHF with PPO & RLOO",
        "title": "RLOO advantages with a KL-penalized sequence reward",
        "difficulty": "easy",
        "priority": 3,
        "source": "https://arxiv.org/abs/2402.14740",
        "prompt": r"""REINFORCE Leave-One-Out (RLOO) for RLHF samples $k$ completions per prompt and treats each whole completion as one action.

Implement `rloo_advantages(scores, logp, ref_logp, beta)`:
- `scores`, `logp`, `ref_logp`: `(P, k)` arrays with $k\ge2$: reward-model scores, and **sequence** log-probs (summed over tokens) under the policy and the frozen reference.
- Sequence reward: $R_{pi} = \text{score}_{pi} - \beta\,(\text{logp}_{pi} - \text{ref\_logp}_{pi})$.
- Advantage: $A_{pi} = R_{pi} - \frac{1}{k-1}\sum_{j\ne i} R_{pj}$ (baseline = mean of the *other* samples for the same prompt).
- Return the `(P, k)` float array.

**Example**
```
rloo_advantages([[1, 0, 0, 1]], [[-5, -5, -5, -5]], [[-5, -5, -5, -5]], 0.1)
-> [[ 0.6667, -0.6667, -0.6667,  0.6667]]
```""",
        "setup": RLOO_SETUP,
        "starter": "def rloo_advantages(scores, logp, ref_logp, beta):\n    import numpy as np\n    pass\n",
        "solution": r"""def rloo_advantages(scores, logp, ref_logp, beta):
    import numpy as np
    s, lp, rl = (np.asarray(a, dtype=float) for a in (scores, logp, ref_logp))
    R = s - beta * (lp - rl)
    k = R.shape[1]
    loo_mean = (R.sum(axis=1, keepdims=True) - R) / (k - 1)
    return R - loo_mean
""",
        "tests": [
            {"call": "rloo_advantages([[1, 0, 0, 1]], [[-5, -5, -5, -5]], [[-5, -5, -5, -5]], 0.1)",
             "expect": "np.array([[2/3, -2/3, -2/3, 2/3]])"},
            {"call": "rloo_advantages([[1.0, 0.0]], [[-10.0, -12.0]], [[-11.0, -12.0]], 0.5)", "expect": "np.array([[0.5, -0.5]])"},
            {"call": "rloo_advantages(SC, LPQ, RFQ, 0.05)", "expect": "_rloo_ref(SC, LPQ, RFQ, 0.05)", "hidden": True},
            {"call": "rloo_advantages([[2.0, 2.0, 2.0]], [[-3.0, -3.0, -3.0]], [[-4.0, -4.0, -4.0]], 1.0)", "expect": "np.zeros((1, 3))", "hidden": True},
            {"call": "rloo_advantages(SC, LPQ, RFQ, 0.0)",
             "check": "np.allclose(out, SC.shape[1] / (SC.shape[1] - 1) * (SC - SC.mean(axis=1, keepdims=True)))", "hidden": True},
            {"call": "rloo_advantages([[3.0, 1.0], [0.0, 0.5]], [[-1.0, -2.0], [-1.0, -1.0]], [[-2.0, -2.0], [-1.0, -3.0]], 1.0)",
             "expect": "np.array([[1.0, -1.0], [1.5, -1.5]])", "hidden": True},
        ],
        "answer": r"""Compute the KL-penalized reward per completion, then subtract the leave-one-out mean: $(\sum_j R_j - R_i)/(k-1)$. Vectorized $O(Pk)$. Equivalently $A_i=\frac{k}{k-1}(R_i-\bar R)$: RLOO is a mean-centred advantage, rescaled.

**Why leave one out:** the baseline must not depend on the sample it is subtracted from. With the other $k-1$ samples, $\mathbb E[b_i\nabla\log\pi(y_i)]=0$, so the estimator $\frac1k\sum_iA_i\nabla\log\pi(y_i|x)$ is unbiased for $\nabla\mathbb E[R]$ while still cancelling the prompt's difficulty. Including $R_i$ in its own baseline (the plain group mean) shrinks every advantage by $\frac{k-1}{k}$, a scale bias rather than a direction bias.

**RLOO vs PPO vs GRPO** (Ahmadian et al. 2024, "Back to Basics"): RLHF starts from a strong SFT policy and has a sequence-level reward, so PPO's machinery buys little. RLOO drops the critic, GAE and (usually) clipping. It treats the full completion as one action and folds the KL into the reward as the sampled sequence-level penalty. The paper reports it beating PPO, DPO and RAFT at lower memory cost. GRPO also divides by the group std, puts the KL in the loss and keeps PPO's token-level ratio clipping. All of these give zero signal when every sample for a prompt scores the same.""",
        "links": [{"label": "Back to Basics: RLOO (arXiv 2402.14740)", "url": "https://arxiv.org/abs/2402.14740"}],
    },
    {
        "id": "post-rejection-filter",
        "type": "code",
        "track": "posttraining",
        "concept": "Self-improvement & AI feedback",
        "title": "Rejection-sampling data filter (top-k per prompt)",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Build a rejection-sampling fine-tuning set from scored samples.

Implement `rs_filter(rewards, groups, k, min_reward=float("-inf"))` returning a **sorted list of ints** (indices of kept samples).
- `rewards[i]`: score of sample `i`; `groups[i]`: id of the prompt it answers (ids may be interleaved).
- Within each group, rank by reward descending, ties broken by **lower index first**; keep the first `k` (all if the group has fewer).
- Then drop any kept sample whose reward is `< min_reward`.

**Example**
```
rs_filter([0.2, 0.9, 0.5, 0.9, 0.1, 0.7], [0, 0, 0, 1, 1, 1], 2)        -> [1, 2, 3, 5]
rs_filter([0.2, 0.9, 0.5, 0.9, 0.1, 0.7], [0, 0, 0, 1, 1, 1], 2, 0.6)   -> [1, 3, 5]
```""",
        "starter": "def rs_filter(rewards, groups, k, min_reward=float(\"-inf\")):\n    pass\n",
        "solution": """def rs_filter(rewards, groups, k, min_reward=float("-inf")):
    from collections import defaultdict
    by = defaultdict(list)
    for i, g in enumerate(groups):
        by[g].append(i)
    keep = []
    for g, idx in by.items():
        idx = sorted(idx, key=lambda i: (-rewards[i], i))[:k]
        keep.extend(i for i in idx if rewards[i] >= min_reward)
    return sorted(int(i) for i in keep)
""",
        "tests": [
            {"call": "rs_filter([0.2, 0.9, 0.5, 0.9, 0.1, 0.7], [0, 0, 0, 1, 1, 1], 2)", "expect": "[1, 2, 3, 5]"},
            {"call": "rs_filter([0.2, 0.9, 0.5, 0.9, 0.1, 0.7], [0, 0, 0, 1, 1, 1], 2, 0.6)", "expect": "[1, 3, 5]"},
            {"call": "rs_filter([1, 1, 1, 0], [0, 0, 0, 0], 2)", "expect": "[0, 1]", "hidden": True},
            {"call": "rs_filter([0.5, 0.5, 0.6, 0.4], [1, 0, 1, 0], 1)", "expect": "[1, 2]", "hidden": True},
            {"call": "rs_filter([3, 1, 2], [7, 7, 7], 10)", "expect": "[0, 1, 2]", "hidden": True},
            {"call": "rs_filter([0, 0, 0, 0], [0, 0, 1, 1], 1, 1.0)", "expect": "[]", "hidden": True},
        ],
        "answer": r"""Group by prompt, sort each group by `(-reward, index)`, take `k`, then apply the absolute threshold. $O(n\log n)$.

Why both filters: per-prompt top-k keeps prompt coverage balanced, so easy prompts do not dominate the dataset. The absolute threshold ensures that kept samples are actually good, e.g. verified-correct. Without it, the best of $k$ bad answers on a hard prompt gets trained on. This is the data step of rejection-sampling fine-tuning, expert iteration, STaR, and ReST-EM. Training on the filtered set is approximately a policy-gradient step on the thresholded reward. Pitfalls: the best samples on a learned RM are the ones most likely to exploit it (Goodhart). Keeping only top-1 collapses diversity, so dedupe and keep several distinct correct samples per prompt.""",
    },
    {
        "id": "post-lora-forward-merge",
        "type": "code",
        "track": "posttraining",
        "concept": "PEFT",
        "title": "LoRA forward pass and weight merge",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `lora_forward_merge(x, W, A, B, alpha)` returning `(y, W_merged)`.

- `x`: `(n, d_in)`; frozen `W`: `(d_out, d_in)`; `A`: `(r, d_in)`; `B`: `(d_out, r)`; scale $s = \alpha / r$ with `r = A.shape[0]`.
- `y` $= xW^\top + s\,(xA^\top)B^\top$, computed **without** materializing $BA$.
- `W_merged` $= W + s\,BA$ (so that `x @ W_merged.T` equals `y`).

**Example**
```
x = [[1, 2]], W = [[1, 0], [0, 1], [1, 1]], A = [[1, -1]], B = [[1], [0], [2]], alpha = 2
-> y = [[-1, 2, -1]],  W_merged = [[3, -2], [0, 1], [5, -3]]
```""",
        "setup": LORA_SETUP,
        "starter": "def lora_forward_merge(x, W, A, B, alpha):\n    import numpy as np\n    pass\n",
        "solution": """def lora_forward_merge(x, W, A, B, alpha):
    import numpy as np
    x = np.asarray(x, float); W = np.asarray(W, float); A = np.asarray(A, float); B = np.asarray(B, float)
    s = alpha / A.shape[0]
    y = x @ W.T + s * (x @ A.T) @ B.T
    return y, W + s * (B @ A)
""",
        "tests": [
            {"call": "lora_forward_merge(np.array([[1., 2.]]), np.array([[1., 0.], [0., 1.], [1., 1.]]), np.array([[1., -1.]]), np.array([[1.], [0.], [2.]]), 2.0)",
             "expect": "[np.array([[-1., 2., -1.]]), np.array([[3., -2.], [0., 1.], [5., -3.]])]"},
            {"call": "lora_forward_merge(np.array([[1., 2.], [0., 1.]]), np.eye(2), np.ones((4, 2)), np.zeros((2, 4)), 16.0)",
             "expect": "[np.array([[1., 2.], [0., 1.]]), np.eye(2)]"},
            {"call": "lora_forward_merge(*_lora_case())",
             "check": "np.allclose(out[0], _lora_case()[0] @ out[1].T) and np.linalg.matrix_rank(out[1] - _lora_case()[1]) == 2 and np.allclose(out[1] - _lora_case()[1], 2.0 * _lora_case()[3] @ _lora_case()[2])", "hidden": True},
            {"call": "lora_forward_merge(np.ones((1, 3)), np.zeros((2, 3)), np.array([[1., 1., 1.]]), np.array([[1.], [-1.]]), 0.5)",
             "expect": "[np.array([[1.5, -1.5]]), np.array([[0.5, 0.5, 0.5], [-0.5, -0.5, -0.5]])]", "hidden": True},
        ],
        "answer": r"""Unmerged: $x\mapsto xW^\top + s\,(xA^\top)B^\top$ costs $O(n\,r(d_{in}+d_{out}))$ extra, and computing $(xA^\top)$ first avoids forming the $d_{out}\times d_{in}$ product. Merged: $W' = W + \frac{\alpha}{r}BA$ has **zero inference overhead**. Unmerge by subtracting, so you can hot-swap adapters per task.

Initialization: $A\sim$ small Gaussian (or Kaiming), $B=0$, so $\Delta W=0$ and training starts exactly at the pretrained model (the second test). The $\alpha/r$ scale keeps the update magnitude roughly stable as you change $r$, so the learning rate needs less retuning (rsLoRA argues for $\alpha/\sqrt r$ at high rank). $\Delta W$ has rank at most $r$, which the hidden test checks. Caveat: merging into a quantized base (QLoRA) requires dequantizing, or the merged weights lose precision.""",
        "links": [{"label": "LoRA (arXiv 2106.09685)", "url": "https://arxiv.org/abs/2106.09685"}],
    },
    # ------------------------------------------------------------------ recall / math / intuition
    {
        "id": "post-sft-data-recipe",
        "type": "recall",
        "track": "posttraining",
        "concept": "SFT",
        "title": "What SFT teaches, and what makes SFT data good",
        "difficulty": "medium",
        "priority": 3,
        "source": "https://arxiv.org/abs/2305.11206",
        "prompt": r"""What does supervised fine-tuning actually teach a pretrained model? Discuss LIMA's superficial alignment hypothesis, quality vs quantity vs diversity of SFT data, chat templates and which tokens receive loss, and the main failure modes of SFT.""",
        "answer": r"""**What it teaches:** mostly *format and behaviour*: the turn structure, following instructions, persona, tone, refusing or answering, when to stop. Most knowledge and skill come from pretraining. **LIMA** (Zhou et al. 2023) fine-tuned LLaMA-65B on only ~1,000 carefully curated examples, with no RL. In their human study its answers were equivalent to or preferred over GPT-4's in 43% of cases. Hence the "superficial alignment hypothesis": alignment mainly selects a sub-distribution the model already knows.

**Quality, diversity, quantity:** for style and format, a small, diverse, high-quality set beats a large noisy one. Duplicated or templated prompts teach narrow habits. For *capabilities* (math, code, long reasoning), large volumes of verified data still help: DeepSeek-R1's SFT stage used ~800k samples, mostly rejection-sampled reasoning traces. Mix tasks to avoid forgetting, and decontaminate against evaluations.

**Chat template and loss mask:** conversations are serialized with role markers and an end-of-turn token. The template must match exactly between training and inference. Loss goes only on **assistant** tokens, in every assistant turn, *including* the end-of-turn token so the model learns to stop. System and user tokens are masked. Packing needs per-example attention masks, or at least correct masking.

**Failure modes**
- **Imitation without capability:** copying a stronger model's style yields confident-sounding answers the model can't back up (Gudibande et al. 2023, "The False Promise of Imitating Proprietary LLMs").
- **Hallucination:** fine-tuning on facts the model doesn't know teaches it to answer beyond its knowledge.
- **Exposure bias:** SFT is off-policy imitation. The model never sees its own mistakes, which motivates the preference and RL stages.
- **Forgetting and narrowing.** Over-training: many epochs at high LR. Learned length and verbosity biases. Template or masking bugs, e.g. training on the user turns.""",
        "key_points": [
            "SFT mainly teaches format/behaviour; knowledge comes from pretraining (LIMA: ~1k curated examples on LLaMA-65B, no RL; superficial alignment hypothesis)",
            "small, diverse, high-quality data wins for style; large verified data still helps capabilities (e.g. R1's ~800k rejection-sampled SFT set)",
            "chat template must match train/inference; loss only on assistant tokens of every turn, including the end-of-turn token",
            "imitating a stronger model's style without its knowledge gives confident but wrong outputs; training on unknown facts encourages hallucination",
            "SFT is off-policy imitation (exposure bias), motivating preference/RL stages; also forgetting, verbosity, masking bugs",
        ],
        "links": [{"label": "LIMA (arXiv 2305.11206)", "url": "https://arxiv.org/abs/2305.11206"}],
    },
    {
        "id": "post-instructgpt-pipeline",
        "type": "recall",
        "track": "posttraining",
        "concept": "RLHF with PPO & RLOO",
        "title": "The InstructGPT pipeline (SFT -> RM -> PPO)",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Walk through the InstructGPT pipeline (Ouyang et al., 2022): the data, model, and objective at each stage. What is PPO-ptx and why was it needed? What was the headline result?""",
        "answer": r"""**1. SFT.** Labelers write demonstrations for prompts (from the API plus labeler-written; about 13k training prompts). GPT-3 is fine-tuned with supervised learning for 16 epochs. That overfits the validation loss, but it still improves RM score and human ratings.

**2. Reward model.** For each prompt, labelers rank $K=4$-$9$ model outputs. All $\binom K2$ comparisons from one prompt are treated as a single batch element, which avoids overfitting on correlated pairs and saves forward passes. Loss: $-\mathbb E\log\sigma(r_\phi(x,y_w)-r_\phi(x,y_l))$. The RM is a 6B model with a scalar head, initialized from SFT; 175B RMs were unstable.

**3. RL.** PPO maximizes $r_\phi(x,y)-\beta\log\frac{\pi^{RL}(y|x)}{\pi^{SFT}(y|x)}$, with the KL applied per token, to limit RM over-optimization and stay near SFT. The value function is initialized from the RM.

**PPO-ptx** adds $\gamma\,\mathbb E_{x\sim D_{pretrain}}[\log\pi(x)]$ to the RL objective to counter the "alignment tax": regressions on public NLP benchmarks (e.g. SQuAD, DROP, HellaSwag, WMT translation) that pure PPO caused.

**Result:** labelers preferred the 1.3B InstructGPT over the 175B GPT-3. Truthfulness improved and toxicity dropped when the model was prompted to be respectful; bias did not improve. Alignment with human preferences is cheap relative to pretraining.""",
        "key_points": [
            "SFT on labeler demonstrations",
            "RM trained on K=4-9 rankings, all C(K,2) pairs per prompt as one batch element, BT loss, 6B RM from SFT init",
            "PPO with per-token KL penalty to the SFT policy, value function initialized from RM",
            "PPO-ptx mixes pretraining log-likelihood to reduce the alignment tax on NLP benchmarks",
            "1.3B InstructGPT preferred over 175B GPT-3",
        ],
        "links": [{"label": "InstructGPT (arXiv 2203.02155)", "url": "https://arxiv.org/abs/2203.02155"}],
    },
    {
        "id": "post-ppo-rlhf-components",
        "type": "recall",
        "track": "posttraining",
        "concept": "RLHF with PPO & RLOO",
        "title": "PPO-RLHF moving parts and data flow",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Name every model held during PPO-based RLHF, what each does, and which are trained. Then describe the per-token data flow of one PPO iteration.""",
        "answer": r"""Four models:
1. **Policy/actor** $\pi_\theta$: initialized from SFT and **trained**.
2. **Reference** $\pi_{ref}$: a frozen SFT copy used for the KL penalty.
3. **Reward model** $r_\phi$: frozen; produces a scalar for the whole response, read at the final token.
4. **Value model/critic** $V_\psi$: **trained**; predicts the return from each prefix. It is often initialized from the RM or SFT and is about policy-sized.

One iteration:
- Sample prompts and **generate** responses with the policy (usually the dominant cost; often a separate inference engine).
- Compute per-token log-probs under the rollout policy and the reference. Score each full response with the RM.
- Per-token reward: $-\beta(\log\pi_{old}-\log\pi_{ref})$ on every token, plus the RM score on the last token.
- Compute values $V(s_t)$ for each prefix, then GAE advantages (usually $\gamma=1$, $\lambda\approx0.95$) and returns. Whiten advantages.
- Run several epochs of minibatch updates: clipped policy loss plus (clipped) value loss.

Costs: four models in memory, two of them with optimizer state, plus generation, and a critic that is hard to learn from terminal reward. These costs drove the simplifications: GRPO/RLOO drop the critic; DPO drops the RM, critic, and online generation; LoRA lets the policy and reference share base weights.""",
        "key_points": [
            "policy (trained), frozen reference, frozen reward model, value model (trained)",
            "rollout generation from the current policy, then logprobs under policy and reference",
            "per-token reward = -beta * log(pi/pi_ref) with RM score added at the last token",
            "critic values -> GAE advantages and returns; advantage whitening",
            "multiple epochs of clipped policy + value loss; motivates GRPO/DPO to cut models",
        ],
    },
    {
        "id": "post-dpo-derivation",
        "type": "math",
        "track": "posttraining",
        "concept": "DPO & variants",
        "title": "Derive DPO from the KL-regularized objective",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Starting from $\max_\pi\ \mathbb E_{x,\,y\sim\pi}[r(x,y)]-\beta\,\mathrm{KL}(\pi(\cdot|x)\|\pi_{ref}(\cdot|x))$, derive the DPO loss. Show where the partition function appears and why it cancels.""",
        "answer": r"""For fixed $x$:
$$\sum_y\pi(y)\Big[r(y)-\beta\log\frac{\pi(y)}{\pi_{ref}(y)}\Big] = -\beta\sum_y\pi(y)\log\frac{\pi(y)}{\pi_{ref}(y)e^{r(y)/\beta}} = -\beta\,\mathrm{KL}(\pi\|\pi^*)+\beta\log Z(x),$$
where $\pi^*(y|x)=\frac{1}{Z(x)}\pi_{ref}(y|x)\exp(r(x,y)/\beta)$ and $Z(x)=\sum_y\pi_{ref}(y|x)e^{r(x,y)/\beta}$. $Z$ does not depend on $\pi$, and $\mathrm{KL}\ge0$ with equality iff $\pi=\pi^*$, so $\pi^*$ is the unique optimum.

Invert: $r(x,y)=\beta\log\frac{\pi^*(y|x)}{\pi_{ref}(y|x)}+\beta\log Z(x)$. Every reward function corresponds to an optimal policy in this way.

Bradley-Terry needs only reward **differences for the same prompt**:
$$p(y_w\succ y_l|x)=\sigma(r(x,y_w)-r(x,y_l))=\sigma\Big(\beta\log\frac{\pi^*(y_w|x)}{\pi_{ref}(y_w|x)}-\beta\log\frac{\pi^*(y_l|x)}{\pi_{ref}(y_l|x)}\Big),$$
and the intractable $\beta\log Z(x)$ cancels. Parameterize $\pi^*$ by $\pi_\theta$ and maximize the likelihood of the preferences:
$$\mathcal L_{DPO}=-\mathbb E\Big[\log\sigma\Big(\beta\log\frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)}-\beta\log\frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\Big)\Big].$$
The policy is its own reward model, $\hat r=\beta\log(\pi_\theta/\pi_{ref})$, defined up to a prompt-dependent shift. No sampling, critic, or explicit RM is needed.""",
        "key_points": [
            "rewrite objective as -beta KL(pi || pi_ref e^{r/beta} / Z) + beta log Z(x)",
            "optimal policy pi*(y|x) = pi_ref(y|x) exp(r(x,y)/beta) / Z(x)",
            "invert to r = beta log(pi*/pi_ref) + beta log Z(x)",
            "Bradley-Terry uses only reward differences for the same x, so beta log Z(x) cancels",
            "loss = -log sigma(beta[log pi_theta/pi_ref (y_w) - log pi_theta/pi_ref (y_l)])",
        ],
        "links": [{"label": "DPO (arXiv 2305.18290)", "url": "https://arxiv.org/abs/2305.18290"}],
    },
    {
        "id": "post-dpo-gradient",
        "type": "math",
        "track": "posttraining",
        "concept": "DPO & variants",
        "title": "The DPO gradient and its weighting",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Derive $\nabla_\theta\mathcal L_{DPO}$. Interpret the weighting term. What happens to pairs the model already ranks correctly, and what does the gradient **not** constrain?""",
        "answer": r"""Let $\hat r_w=\beta\log\frac{\pi_\theta(y_w)}{\pi_{ref}(y_w)}$, $\hat r_l$ likewise, $u=\hat r_w-\hat r_l$, and $\mathcal L=-\log\sigma(u)$. Then $\frac{d\mathcal L}{du}=-(1-\sigma(u))=-\sigma(-u)$ and $\nabla_\theta u=\beta(\nabla\log\pi_\theta(y_w)-\nabla\log\pi_\theta(y_l))$, so
$$\nabla_\theta\mathcal L_{DPO}=-\beta\,\mathbb E\Big[\sigma(\hat r_l-\hat r_w)\big(\nabla\log\pi_\theta(y_w|x)-\nabla\log\pi_\theta(y_l|x)\big)\Big].$$
A descent step raises the likelihood of $y_w$ and lowers that of $y_l$, weighted by $\sigma(\hat r_l-\hat r_w)$: how strongly the **implicit** reward misorders the pair. Confidently correct pairs get weight near 0. Misordered pairs get weight near 1. This per-example weighting is what separates DPO from naive unlikelihood training, which the DPO paper reports degenerates.

What it does not constrain: only the **difference** of log-ratios is controlled. $\log\pi(y_w)$ and $\log\pi(y_l)$ can both fall, as long as $y_l$ falls faster. Mass removed from $y_l$ goes wherever the softmax geometry sends it, not necessarily to $y_w$. This is the mechanism of likelihood displacement. $\beta$ scales both the step and the sharpness of the weighting.""",
        "key_points": [
            "dL/du = -sigma(-u) where u = rhat_w - rhat_l",
            "grad = -beta E[sigma(rhat_l - rhat_w)(grad log pi(y_w) - grad log pi(y_l))]",
            "weight = how much the implicit reward misorders the pair; correct confident pairs ~0 weight",
            "per-example weighting distinguishes DPO from naive unlikelihood, which degenerates",
            "only the margin is constrained: both log-probs can decrease (likelihood displacement)",
        ],
    },
    {
        "id": "post-dpo-failure-modes",
        "type": "recall",
        "track": "posttraining",
        "concept": "DPO & variants",
        "title": "DPO failure modes and mitigations",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""What are the main failure modes of DPO in practice, and the mitigations for each?""",
        "answer": r"""1. **Off-policy, static data, no exploration.** Preference pairs often come from other models, so the loss shapes the policy only on those $y$'s. Generations from $\pi_\theta$ drift into regions the data never covered. Fix: online or iterative DPO (sample from the current policy, label with an RM or judge, repeat).
2. **Likelihood displacement.** Only the margin is optimized, so $\log\pi(y_w)$ and $\log\pi(y_l)$ often both decrease, and mass flows to unseen responses, sometimes bad ones. It is worst when $y_w$ and $y_l$ are very similar (shared prefixes or embeddings). Fix: add an NLL/SFT term on $y_w$ (RPO-style) or a penalty when the chosen likelihood drops (DPOP), and curate pairs that are not near-duplicates.
3. **Overfitting deterministic preferences.** An empirical $p(y_w\succ y_l)=1$ makes the BT-optimal margin infinite, so $\pi(y_l)\to0$ and $\beta$ no longer regularizes. Fix: IPO's bounded squared loss, label smoothing (cDPO), early stopping.
4. **Length exploitation.** Chosen responses are often longer, so DPO learns verbosity. Fix: length-controlled data or regularization, or length-normalized objectives (SimPO).
5. **Sensitivity** to $\beta$ and the reference model, and a mismatch between reward accuracy and generation quality: the implicit-reward accuracy can be high while samples get worse.
6. For **verifiable reasoning**, on-policy RL with a checker (RLVR) generally outperforms offline preference optimization, because it explores and gets exact credit.""",
        "key_points": [
            "off-policy / static data and no exploration -> fix with online or iterative DPO",
            "likelihood displacement: both chosen and rejected logprobs drop; fix with NLL anchor on chosen / DPOP",
            "deterministic preferences push margin to infinity, ignoring beta; IPO or label smoothing",
            "length bias / verbosity; length-normalized (SimPO) or length-controlled data",
            "beta/reference sensitivity; implicit reward accuracy != generation quality",
        ],
    },
    {
        "id": "post-ipo-why",
        "type": "recall",
        "track": "posttraining",
        "concept": "DPO & variants",
        "title": "Why IPO? DPO under deterministic preferences",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Why did Azar et al. propose IPO? What exactly goes wrong with RLHF/DPO when preferences are (empirically) deterministic, and how does the IPO objective fix it?""",
        "answer": r"""They frame preference learning as $\Psi$PO: $\max_\pi\mathbb E_{y\sim\pi,y'\sim\mu}[\Psi(p(y\succ y'|x))]-\tau\,\mathrm{KL}(\pi\|\pi_{ref})$. RLHF and DPO correspond to $\Psi(q)=\log\frac{q}{1-q}$ (the logit) under the Bradley-Terry assumption.

Failure: with finite data many pairs are seen in one direction only, so the empirical preference is $p=1$. Then $\Psi(1)=+\infty$: the BT-optimal reward gap is infinite. In DPO the implicit reward is $\beta\log(\pi/\pi_{ref})$, so the loss keeps pushing $\pi(y_l)\to0$ (and the log-ratio gap $\to\infty$) **regardless of $\beta$**. The KL regularization becomes ineffective exactly where data is thin, which leads to overfitting. A learned RM partly avoids this because it underfits and is regularized; DPO has no such buffer.

IPO picks $\Psi=$ identity (bounded). The empirical objective becomes a regression:
$$\mathbb E\Big[\Big(\log\frac{\pi_\theta(y_w)\pi_{ref}(y_l)}{\pi_\theta(y_l)\pi_{ref}(y_w)}-\frac{1}{2\tau}\Big)^2\Big].$$
The margin is driven to a finite target, $1/(2\tau)$, so overshooting is penalized and $\tau$ genuinely controls distance from the reference, even for deterministic preferences. For example, with target 1 a margin of 7 costs $(7-1)^2=36$, as much as a margin of $-5$, whereas DPO's logistic loss keeps rewarding larger margins. No reward model is needed. The cost: the target margin is the same for every pair, whatever the true preference strength.""",
        "key_points": [
            "PsiPO framework; RLHF/DPO use Psi = logit under Bradley-Terry",
            "empirical p=1 implies infinite reward gap -> pi(y_l) -> 0",
            "KL regularization (beta) becomes ineffective -> overfitting",
            "IPO uses identity Psi -> squared loss regressing the log-ratio margin to 1/(2 tau)",
            "finite target means regularization is respected even with deterministic preferences",
        ],
        "links": [{"label": "IPO / PsiPO (arXiv 2310.12036)", "url": "https://arxiv.org/abs/2310.12036"}],
    },
    {
        "id": "post-reward-overoptimization",
        "type": "recall",
        "track": "posttraining",
        "concept": "Reward modeling",
        "title": "Reward over-optimization (Gao, Schulman & Hilton 2022)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Explain reward-model over-optimization. What did Gao, Schulman & Hilton (2022) measure, what functional forms did they find, and what practical levers follow?""",
        "answer": r"""This is Goodhart's law. A proxy RM learned from finite preferences is accurate near the data distribution. Optimizing against it moves the policy into regions where its errors are large and positively selected. The proxy score keeps rising while the true quality first rises, then falls.

**Setup:** a synthetic "gold" RM (6B) labels preferences used to train proxy RMs of many sizes (about 3M to 3B parameters). Policies are optimized against the proxy with best-of-$n$ and with PPO, and the **gold** score is measured as a function of $d=\sqrt{\mathrm{KL}(\pi\|\pi_{init})}$.

**Fits:** best-of-$n$, $R(d)=d(\alpha-\beta d)$; RL, $R(d)=d(\alpha-\beta\log d)$. Both rise and then fall. The coefficients vary smoothly, roughly logarithmically, with proxy-RM size: larger RMs and more preference data over-optimize less and reach higher peak gold reward. For best-of-$n$ they used the analytical $\mathrm{KL}=\log n-\frac{n-1}{n}$, which Beirami et al. (2024) later showed is an upper bound on the true KL. In their RL runs, adding a KL penalty mostly acted like early stopping: it moved runs along the same gold-vs-KL curve rather than improving the frontier.

**Levers:** larger or better RMs and more data; RM ensembles or uncertainty penalties; a KL budget with early stopping chosen on a held-out gold proxy; periodically retraining the RM on fresh policy samples; and verifiable rule-based rewards where possible. The DeepSeek-R1 paper avoided neural RMs for reasoning because of reward hacking, and used the preference RM only in the final 400 of 1,700 steps of its last RL stage.""",
        "key_points": [
            "Goodhart: proxy RM score keeps rising while gold reward rises then falls",
            "synthetic setup: gold RM labels data for proxy RMs of varying size; measure gold vs sqrt(KL)",
            "BoN: R(d) = d(alpha - beta d); RL: R(d) = d(alpha - beta log d)",
            "larger RMs / more data overoptimize less; coefficients scale smoothly with RM size",
            "levers: KL budget / early stopping, ensembles, RM retraining, verifiable rewards",
        ],
        "links": [{"label": "Gao et al. 2022 (arXiv 2210.10760)", "url": "https://arxiv.org/abs/2210.10760"}],
    },
    {
        "id": "post-process-vs-outcome",
        "type": "recall",
        "track": "posttraining",
        "concept": "Reward modeling",
        "title": "Designing rewards for RL post-training: verifiers, reward models, LLM judges",
        "difficulty": "medium",
        "priority": 3,
        "source": "https://jxzhangjhu.github.io/blog/2026/everything-about-rl-and-agentic-rl/",
        "prompt": r"""You are setting up RL for a new task. Compare three reward sources: rule-based verifiers, learned Bradley-Terry reward models, and generative reward models / LLM-as-judge with rubrics. When does each fit, how does each get hacked, and how do you detect and mitigate reward hacking during training? (Process reward models are covered in the reasoning track.)""",
        "answer": r"""**Rule-based verifiers** (RLVR): exact match after normalization, unit tests, compilers, instruction-constraint checkers. Cheap, precise and hard to fool *in-domain*, so they are the default wherever correctness is checkable. DeepSeek-R1-Zero used only accuracy and format rules and avoided neural reward models because of reward hacking at scale. Limits: binary and sparse, only verifiable tasks, and the checker's gaps get exploited: answer-extraction quirks (several boxed answers, a guessed final number), weak or special-casable tests, edits to the test harness in agentic settings, and format-only reward.

**Learned BT reward models:** cover fuzzy goals such as helpfulness, style and harmlessness. They are accurate only near their training distribution, so the policy finds their blind spots: length and verbosity, sycophancy, confident tone, lists and markdown, hedging. This is Goodhart over-optimization (Gao et al.). Mitigations: KL budget and early stopping, ensembles or uncertainty penalties, length-controlled rewards, and retraining the RM on fresh policy samples.

**Generative RMs / LLM-as-judge:** a strong model scores pointwise against a rubric or compares pairwise, often after reasoning. Flexible and more robust out of distribution, but costly. Known biases (Zheng et al. 2023, MT-Bench): **position bias** (swap the order and average), **verbosity bias**, **self-preference** for its own family's outputs, plus sensitivity to formatting and prompt injection inside the response. Mitigate with reference answers and checklist rubrics, both orderings, calibration against human labels, ensembles of judges, and hiding identifying metadata.

**Detecting hacking:** track proxy reward against held-out *gold* evaluations (humans, a stronger judge, hidden tests). Divergence is the signature. Watch length, format and refusal statistics, KL growth and entropy, and per-component rewards. Read the highest-reward samples every few hundred steps. Red-team the reward function before training. R1 limited its preference RM to the final 400 of 1,700 RL steps because longer use led to hacking.""",
        "key_points": [
            "rule-based verifiers (exact match, unit tests, constraint checkers): cheap, precise, default where checkable; binary/sparse; exploited via extraction quirks, weak tests, harness edits",
            "learned BT reward models: needed for fuzzy goals; hacked via length, sycophancy, style; mitigate with KL/early stopping, ensembles, length control, RM retraining",
            "LLM-as-judge / generative RMs: flexible but costly; position, verbosity and self-preference biases plus injection; mitigate with rubrics/reference answers, swapped orderings, human calibration",
            "detect hacking: proxy reward diverging from held-out gold evals, length/format/KL/entropy monitoring, reading top-reward samples",
            "R1: rule rewards for reasoning; preference RM only in the final 400 of 1,700 steps to avoid hacking",
        ],
        "links": [{"label": "Judging LLM-as-a-Judge (arXiv 2306.05685)", "url": "https://arxiv.org/abs/2306.05685"},
                  {"label": "Gao et al. 2022 (arXiv 2210.10760)", "url": "https://arxiv.org/abs/2210.10760"}],
    },
    {
        "id": "post-grpo-vs-ppo",
        "type": "recall",
        "track": "posttraining",
        "concept": "GRPO & RLVR",
        "title": "GRPO vs PPO for LLMs",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""How does GRPO differ from PPO for LLM training? Why is the critic the part worth removing, and what did the DeepSeek-R1 paper report when comparing them?""",
        "answer": r"""**PPO** computes per-token advantages with GAE from a learned value model, typically as large as the policy. That costs memory and compute. Learning per-token values from an outcome-only reward is also hard. The R1 paper adds that in long chain-of-thought, later text often revises or contradicts earlier text, so predicting the final reward from a partial response is especially unreliable.

**GRPO** samples a group of $G$ outputs per question from $\pi_{old}$ and scores each one. It sets $A_i=(r_i-\mathrm{mean})/\mathrm{std}$ over the group and shares $A_i$ across all tokens of $o_i$. It keeps PPO's clipped ratio objective. The baseline is an empirical, prompt-specific mean, with no critic.

**KL placement:** GRPO adds an unbiased KL estimator (k3) directly to the **loss**. PPO-RLHF adds a per-token KL penalty to the **reward**. Because the reward-side penalty accumulates over tokens, it implicitly penalizes length, which can stop responses from growing.

**Empirical (R1, Supplementary A.3, on DeepSeek-Coder-V2-Lite, MATH):** PPO with the default GAE $\lambda=0.95$ was considerably worse than GRPO. With $\lambda=1.0$ it came close to GRPO, but only after tuning and with the critic's overhead.

**GRPO costs:** it needs $G$ samples per prompt (16 in R1-Zero). Groups with all-equal rewards give zero gradient. The std and length normalizations add biases (Dr. GRPO, DAPO).""",
        "key_points": [
            "GRPO drops the value model; baseline = mean reward of G samples for the same prompt, normalized by group std",
            "advantage is shared by all tokens of a response",
            "KL to reference added in the loss (k3 estimator) instead of as per-token reward (which implicitly penalizes length)",
            "critic is policy-sized and hard to train from outcome-only reward on long CoT",
            "R1 paper: PPO with lambda=0.95 much worse, lambda=1.0 approaches GRPO; identical-reward groups give zero signal",
        ],
        "links": [{"label": "DeepSeekMath / GRPO (arXiv 2402.03300)", "url": "https://arxiv.org/abs/2402.03300"}],
    },
    {
        "id": "post-grpo-normalization-biases",
        "type": "recall",
        "track": "posttraining",
        "concept": "GRPO & RLVR",
        "title": "GRPO's built-in biases (Dr. GRPO, DAPO)",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Follow-up work (Dr. GRPO, DAPO) argued that GRPO's objective has built-in biases. Which normalizations cause them, what behavior results, and what are the fixes? What else did DAPO change?""",
        "answer": r"""**Length normalization $1/|o_i|$.** Each token's gradient weight is $A_i/|o_i|$. Among correct responses ($A>0$), shorter ones get a larger per-token push. Among wrong ones ($A<0$), longer responses are penalized **less** per token. The optimizer is therefore mildly pushed toward long incorrect outputs, which contributes to length inflation that looks like "more thinking". Fixes: Dr. GRPO uses a constant normalizer (independent of the response); DAPO uses a **token-level** mean over all tokens in the batch, so every token counts equally and long, bad responses are penalized in full.

**Std normalization.** Dividing by the group std upweights prompts with near-uniform rewards (almost all right or almost all wrong, where the std is small). That is a question-difficulty bias. Dr. GRPO drops it and uses $A=r-\text{mean}$.

**DAPO's other changes:**
- **Clip-higher:** decoupled $\epsilon_{low}=0.2$, $\epsilon_{high}=0.28$, so low-probability tokens can rise. This counters entropy collapse.
- **Dynamic sampling:** oversample and drop groups whose accuracy is 0 or 1 (zero advantage), so every batch carries gradient.
- **Overlong reward shaping:** filter or softly penalize truncated responses instead of punishing them as wrong.
- **No KL term** for long-CoT reasoning RL, since the policy is expected to move far from the reference. R1 instead kept a small KL ($\beta=0.001$) but reset the reference every 400 steps.""",
        "key_points": [
            "1/|o_i| normalization: short correct answers upweighted, long wrong answers under-penalized -> length growth",
            "fix: token-level aggregation (DAPO) or constant normalizer (Dr. GRPO)",
            "std normalization upweights near-uniform (too easy / too hard) prompts; Dr. GRPO removes it",
            "DAPO clip-higher (eps_low 0.2, eps_high 0.28) to prevent entropy collapse",
            "DAPO dynamic sampling drops all-correct/all-wrong groups; overlong shaping; no KL",
        ],
    },
    {
        "id": "post-difficulty-reweighting",
        "type": "math",
        "track": "posttraining",
        "concept": "GRPO & RLVR",
        "title": "Which prompts does each advantage normalizer upweight?",
        "difficulty": "hard",
        "priority": 2,
        "source": "https://github.com/stanford-cs336/assignment5-alignment",
        "prompt": r"""Binary rewards; for prompt $x$ let $\eta(x)=\mathbb E_{y\sim\pi_\theta}[r(y|x)]$ be the policy's success rate. For a group of $G$ samples with mean $\mu$ and std $\sigma$, consider the per-prompt estimators $\frac1G\sum_j g_j\,\nabla\log\pi_\theta(y_j|x)$ with
(i) Dr. GRPO: $g=r-\mu$; (ii) GRPO: $g=(r-\mu)/\sigma$; (iii) mean-normalized (MaxRL): $g=(r-\mu)/\mu$; (iv) rejection fine-tuning: $g=r$.
As $G\to\infty$, each equals $\nabla_\theta\,\mathbb E_x[w(x)\,\eta(x)]$ for some weight $w$ that is not differentiated. Find $w$ for each and interpret.""",
        "answer": r"""As $G\to\infty$, $\mu\to\eta$ and, for binary rewards, $\sigma\to\sqrt{\eta(1-\eta)}$. The key identity is the score-function trick, $\mathbb E_y[\nabla\log\pi]=0$, so
$$\frac1G\sum_j(r_j-\mu)\nabla\log\pi(y_j)\to\mathbb E_y[(r-\eta)\nabla\log\pi]=\mathbb E_y[r\nabla\log\pi]=\nabla\eta(x).$$

- **(i) Dr. GRPO:** $w=1$. This is the true policy gradient of the average success rate.
- **(iv) RFT** (SFT on correct samples): $\mathbb E[r\nabla\log\pi]=\nabla\eta$, so also $w=1$. Same expectation as (i), but no baseline, so higher variance and no push away from wrong answers.
- **(ii) GRPO:** $w=1/\sqrt{\eta(1-\eta)}$. This is symmetric, and large for both very hard ($\eta\to0$) and very easy ($\eta\to1$) prompts: $\eta=0.01$ or $0.99$ gets about 5x the weight of $\eta=0.5$. That is the "difficulty bias" Dr. GRPO criticized.
- **(iii) Mean-normalized:** $w=1/\eta$, so the objective's gradient is $\mathbb E_x[\nabla\eta/\eta]=\nabla\,\mathbb E_x[\log\eta(x)]$: maximize the **log-likelihood of success**, hence "maximum-likelihood RL". It upweights hard prompts only ($\eta=0.01$ gets 50x the weight of $\eta=0.5$), like a classifier's log loss versus accuracy.

**Finite-$G$ caveats:** when every sample in a group gets the same reward, all four give zero gradient, so prompts with $\eta\approx0$ contribute nothing until a success appears, whatever $w$ promises. $\mu$ and $\sigma$ are estimated from the same samples, which adds bias, and the $\epsilon$ in the denominator caps the weights. Sequence-length normalization adds a separate length bias on top.""",
        "key_points": [
            "as G->inf: mu->eta and sigma->sqrt(eta(1-eta)); E_y[(r-eta) grad log pi] = grad eta(x) by the score-function identity",
            "Dr. GRPO (r - mu): w = 1, the unbiased gradient of mean success rate",
            "RFT (r only): also w = 1 in expectation, but higher variance (no baseline, no negative signal)",
            "GRPO std normalization: w = 1/sqrt(eta(1-eta)), upweights both very easy and very hard prompts",
            "dividing by the mean: w = 1/eta, i.e. gradient of E[log eta(x)] (maximum likelihood of success), upweights hard prompts",
            "finite G: all-equal groups give zero signal, so eta~0 prompts contribute nothing until a success is sampled",
        ],
        "links": [{"label": "CS336 assignment 5 (alignment)", "url": "https://github.com/stanford-cs336/assignment5-alignment"},
                  {"label": "Dr. GRPO (arXiv 2503.20783)", "url": "https://arxiv.org/abs/2503.20783"}],
    },
    {
        "id": "post-r1-zero",
        "type": "recall",
        "track": "posttraining",
        "concept": "Recipes & pipelines",
        "title": "The DeepSeek-R1-Zero recipe",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Describe DeepSeek-R1-Zero: base model, algorithm, reward, prompt template, key hyperparameters, what emerged, and what went wrong. Why no neural reward model?""",
        "answer": r"""**Base and algorithm:** DeepSeek-V3-Base, trained with pure RL and **no SFT**, using GRPO. The hypothesis: human-written reasoning patterns would limit exploration.

**Reward:** rule-based only. An **accuracy** reward (math answers in a specified format such as a box, checked against ground truth; code compiled and run against test cases) plus a **format** reward (reasoning enclosed in `<think>...</think>`), with equal weight. Neural outcome or process RMs were deliberately avoided: they were observed to be reward-hacked in large-scale RL, and retraining them adds cost and complexity.

**Template:** "think in `<think>` tags, then answer in `<answer>` tags". There are no content constraints, so the model's natural progression could be observed.

**Hyperparameters (paper):** learning rate 3e-6, KL coefficient 0.001, temperature 1, 16 samples per question, 32 questions per step (batch 512), max length 32,768 tokens and then 65,536 after step 8.2k, 10,400 steps (about 1.6 epochs). The reference was replaced with the current policy every 400 steps.

**Emergence:** AIME 2024 pass@1 rose from 15.6% to 77.9% (86.7% with self-consistency, cons@16). Response length grew steadily. Reflection, verification, and exploring alternatives emerged, along with an "aha moment": a sudden jump in the use of "wait".

**Problems:** poor readability, mixing English and Chinese, and a narrow (reasoning-only) skill set. These motivated the multi-stage R1 pipeline.""",
        "key_points": [
            "pure RL with GRPO directly on DeepSeek-V3-Base, no SFT",
            "rule-based accuracy reward (answer match / test cases) + format reward for <think> tags",
            "no neural ORM/PRM because of reward hacking and retraining cost",
            "16 samples/question, KL coef 0.001, reference reset every 400 steps",
            "AIME pass@1 15.6% -> 77.9%; longer responses, reflection, 'aha moment'; issues: readability and language mixing",
        ],
        "links": [{"label": "DeepSeek-R1 (arXiv 2501.12948)", "url": "https://arxiv.org/abs/2501.12948"}],
    },
    {
        "id": "post-r1-pipeline",
        "type": "recall",
        "track": "posttraining",
        "concept": "Recipes & pipelines",
        "title": "The multi-stage DeepSeek-R1 pipeline and distillation",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""R1-Zero had readability and language-mixing problems. Describe the multi-stage DeepSeek-R1 pipeline (data, rewards, which model each SFT starts from) and the distillation finding.""",
        "answer": r"""1. **Cold start.** Thousands of long-CoT examples with a conversational, first-person thinking style. They were made by sampling R1-Zero at temperature 1.0, keeping correct and readable outputs, and refining them with DeepSeek-V3 (plus human refinement). SFT on V3-Base gives Dev1. Dev1's instruction following improves (IF-Eval 46.6 to 71.7), but AIME drops (77.9 to 59.0) because the cold-start set is small.
2. **Reasoning RL** (GRPO) with rule-based rewards plus a **language-consistency reward**: the fraction of CoT words in the target language. It costs a little benchmark performance but improves readability. Result: Dev2.
3. **Rejection sampling + SFT.** About 800k samples: reasoning trajectories rejection-sampled from the RL checkpoint (some judged by DeepSeek-V3 as a generative reward model), plus non-reasoning data (writing, QA, etc.). Fine-tune **DeepSeek-V3-Base** for 2-3 epochs to get Dev3.
4. **Second RL stage.** Rule rewards for reasoning, helpful and safety reward models for general prompts, plus the language reward, at temperature 0.7. It ran 1,700 steps, with general data and preference rewards only in the final 400, because longer use led to reward hacking. Result: DeepSeek-R1.

**Distillation:** SFT-only on the 800k samples into Qwen2.5 (1.5B-32B) and Llama bases. R1-Distill-Qwen-32B clearly beats Qwen2.5-32B-Zero, i.e. large-scale RL applied directly to the same 32B base, which only matched QwQ-32B-Preview. Conclusion: distilling a strong reasoner is cheaper and better for small models, but pushing the frontier still needs strong bases and large-scale RL.""",
        "key_points": [
            "cold-start SFT on thousands of readable long-CoT samples (from R1-Zero, filtered, refined by V3/humans)",
            "reasoning RL with rule rewards + language-consistency reward (fraction of target-language words)",
            "rejection sampling ~800k samples (reasoning + non-reasoning) and SFT of V3-Base",
            "second RL with rule rewards + helpful/safety RMs; preference reward only in final 400 of 1,700 steps to avoid hacking",
            "distillation via SFT into Qwen/Llama beats running RL on the small base (Qwen2.5-32B-Zero)",
        ],
        "links": [{"label": "DeepSeek-R1 (arXiv 2501.12948)", "url": "https://arxiv.org/abs/2501.12948"}],
    },
    {
        "id": "post-pipeline-design",
        "type": "recall",
        "track": "posttraining",
        "concept": "Recipes & pipelines",
        "title": "Design a post-training pipeline for a base model",
        "difficulty": "hard",
        "priority": 3,
        "source": "https://jxzhangjhu.github.io/blog/2026/everything-about-rl-and-agentic-rl/",
        "prompt": r"""You are handed a strong base model and asked to turn it into a chat assistant that is also good at math and code. Lay out the post-training pipeline: the stages, the data and signal each uses, what each fixes, and how you decide when to move on. Relate it to published recipes (InstructGPT, Llama 3, Tülu 3, DeepSeek-R1).""",
        "answer": r"""**0. Evaluations first.** Build held-out, decontaminated suites for chat quality (judge-based, validated against humans), math and code (verifiable), instruction following, safety and over-refusal. Every later decision is read off these, not off training reward.

**1. SFT.** Diverse instruction and chat data (human-written plus filtered synthetic/rejection-sampled), plus long-CoT traces if you want a reasoning style. Fixes format and instruction following and gives RL a policy that already succeeds sometimes. Move on when format is reliable and pass rates on the RL prompts are intermediate, not near 0.

**2. Preference optimization.** Pairs sampled *on-policy* from the SFT model, labelled by humans, a reward model or an LLM judge. Then DPO (cheap, offline) or RM + PPO/RLOO (online). Fixes helpfulness, style, harmlessness. Watch length and verbosity.

**3. RL with verifiable rewards.** Math answer checks, unit tests, instruction-constraint checkers, via GRPO/PPO. Improves reasoning and pass@1. Monitor entropy, response length and held-out evaluations for hacking.

**4. Iterate and consolidate.** Rejection-sample the improved model into new SFT data, repeat, and average or merge checkpoints. Keep KL or replay data to limit forgetting.

**Published recipes**
- InstructGPT: SFT, then RM, then PPO with a pretraining-loss mix (PPO-ptx).
- Llama 3: several rounds of reward modeling, rejection sampling, SFT and DPO (no PPO), with model averaging.
- Tülu 3: SFT, then DPO on preference data mixing on-policy and off-policy completions, then RLVR.
- DeepSeek-R1: cold-start SFT on readable long CoT, then reasoning RL, then rejection-sampled SFT (~800k samples, reasoning and general) from the base, then a final RL stage with rule rewards plus preference RMs.

**Decision rules:** on-policy data beats off-policy for preference stages. Use verifiable rewards wherever they exist and learned rewards only where needed, and for few steps. Stop a stage when held-out evaluations plateau or proxy reward diverges from them.""",
        "key_points": [
            "build held-out decontaminated evals first; decisions read off evals, not training reward",
            "SFT on diverse instruction data (and long-CoT if wanted) to fix format and make RL prompts solvable at intermediate pass rates",
            "preference stage on on-policy samples labelled by humans/RM/judge, via DPO or RM+PPO/RLOO, for helpfulness/style/safety",
            "RLVR stage with verifiers (math checks, unit tests, constraint checkers) for reasoning; monitor entropy, length, hacking",
            "iterate: rejection-sample into new SFT data, merge/average checkpoints; recipes: InstructGPT (SFT-RM-PPO), Llama 3 (rounds of RS+SFT+DPO), Tülu 3 (SFT-DPO-RLVR), R1 (cold start-RL-RS SFT-RL)",
        ],
        "links": [{"label": "Tülu 3 (arXiv 2411.15124)", "url": "https://arxiv.org/abs/2411.15124"},
                  {"label": "Llama 3 (arXiv 2407.21783)", "url": "https://arxiv.org/abs/2407.21783"}],
    },
    {
        "id": "post-rlvr-sharpening",
        "type": "recall",
        "track": "posttraining",
        "concept": "Recipes & pipelines",
        "title": "Does RLVR teach new reasoning or sharpen the base model?",
        "difficulty": "hard",
        "priority": 3,
        "source": "https://arxiv.org/abs/2504.13837",
        "prompt": r"""Does reinforcement learning with verifiable rewards give a model reasoning abilities its base model lacks, or does it sharpen what the base can already sample? Describe the pass@k evidence, the mechanism behind it, the counter-arguments, and what you would change in training if you wanted to expand the boundary.""",
        "answer": r"""**Evidence for sharpening** (Yue et al. 2025): across model families, RL algorithms and math, code and visual benchmarks, RLVR models beat their base models at small $k$ (pass@1), but **base models reach higher pass@k at large $k$**. Coverage and perplexity analyses show the RLVR model's correct reasoning paths already lie in the base model's sampling distribution. The coverage boundary often *narrows* as RL training continues. Six RLVR algorithms performed similarly by this measure. Distillation from a stronger teacher, by contrast, did add new reasoning patterns.

**Mechanism**
- Reward maximization with a reverse-KL anchor is mode-seeking: it moves mass onto trajectories that already succeed.
- GRPO-style updates give **zero gradient** on prompts where no sample succeeds, so the policy cannot learn what it never samples.
- Policy **entropy collapses** early, shrinking exploration. This is why DAPO's clip-higher, entropy bonuses, and higher temperature help.

**Counterpoints**
- pass@1 (sample efficiency) is what users experience; turning a 1-in-100 behaviour into a 9-in-10 one is valuable even if it is "only" sharpening.
- Large-$k$ pass rates can be inflated by guessing on tasks with small answer spaces.
- Longer, more diverse RL with resets has been reported to push the boundary on some tasks, so the result describes current practice more than a limit of RL.
- Also, RLVR with random or spurious rewards still improved some model families (notably Qwen2.5-Math). That fits elicitation of latent behaviours, and it means gains should be checked across base models.

**To expand rather than sharpen:** report full pass@k curves, not only pass@1. Keep entropy up. Curate prompts at intermediate pass rates (curriculum, dynamic sampling). Use pass@k-aware objectives. Add exploration or search, or seed new behaviours by distillation or SFT before RL. Use multi-turn and tool environments with richer feedback.""",
        "key_points": [
            "Yue et al. 2025: RLVR beats base at small k, but base models reach higher pass@k at large k; RLVR paths already lie in the base distribution; boundary can narrow with training",
            "distillation from a stronger teacher can add genuinely new reasoning patterns, unlike current RLVR",
            "mechanism: mode-seeking reward maximization, zero gradient on prompts with no successes, entropy collapse",
            "counterpoints: pass@1 gains matter in practice; large-k pass can be inflated by guessing; longer/diverse RL reportedly expands some boundaries; spurious-reward gains are model-specific",
            "to expand: track pass@k curves, preserve entropy (clip-higher, temperature), intermediate-difficulty curricula, exploration/search, seed behaviours via distillation",
        ],
        "links": [{"label": "Yue et al. 2025 (arXiv 2504.13837)", "url": "https://arxiv.org/abs/2504.13837"}],
    },
    {
        "id": "post-star-expert-iteration",
        "type": "math",
        "track": "posttraining",
        "concept": "Self-improvement & AI feedback",
        "title": "STaR / rejection-sampling fine-tuning as policy gradient",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""STaR (and rejection-sampling fine-tuning) samples rationales, keeps those that reach the correct answer, fine-tunes on them, and repeats. Show this is approximately policy gradient on a binary reward. What does "rationalization" add, and what are the failure modes?""",
        "answer": r"""Objective $J(\theta)=\mathbb E_x\mathbb E_{y\sim\pi_\theta(\cdot|x)}[R(x,y)]$ with $R\in\{0,1\}$ (final answer correct). Policy gradient: $\nabla J=\mathbb E[R\,\nabla\log\pi_\theta(y|x)]$. The Monte Carlo estimate with samples $y_j\sim\pi_\theta$ is $\frac1N\sum_jR_j\nabla\log\pi_\theta(y_j|x)$. Only $R=1$ samples contribute, so it is the gradient of the SFT log-likelihood on the **filtered** set. One gradient step of filtered SFT on fresh samples is REINFORCE without a baseline.

The differences: STaR generates a dataset from a frozen iterate, then takes many optimizer steps on it, an expert-iteration or EM view (ReST-EM: E-step = sample and filter, M-step = fit). It also restarts fine-tuning from the base model each outer iteration to limit overfitting.

**Rationalization:** for problems the model fails, give the correct answer as a hint, generate a rationale that reaches it, and train on that rationale **without** the hint. This adds signal on hard problems where $p(\text{correct})\approx0$, at the cost of bias (post-hoc rationales may not reflect a policy the model would follow).

**Failure modes:** no signal when the success rate is 0; correct answers with wrong reasoning get reinforced (false positives); no negative gradient on wrong samples (adding a baseline, e.g. a group mean, gives the GRPO-style correction); diversity collapse; and overfitting to its own outputs.""",
        "key_points": [
            "objective E_{y~pi}[R(x,y)] with binary correctness reward",
            "grad J = E[R grad log pi(y|x)]; filtered-SFT gradient on fresh samples equals this MC estimate",
            "STaR adds off-policy reuse / many steps per batch: expert iteration / EM view; restart from base",
            "rationalization: hint the answer for failed problems, train on the rationale without the hint",
            "failures: zero signal at p=0, reinforced lucky wrong reasoning, no negatives (no baseline), diversity collapse",
        ],
        "links": [{"label": "STaR (arXiv 2203.14465)", "url": "https://arxiv.org/abs/2203.14465"}],
    },
    {
        "id": "post-constitutional-ai",
        "type": "recall",
        "track": "posttraining",
        "concept": "Self-improvement & AI feedback",
        "title": "Constitutional AI and RLAIF",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Describe Constitutional AI (Bai et al., 2022): both phases, what humans provide, and what "RLAIF" means. What are the risks?""",
        "answer": r"""**Goal:** a harmless but **non-evasive** assistant without human harmfulness labels. Humans supply a short list of natural-language principles (the constitution), plus the existing human helpfulness preferences.

**Phase 1, supervised (SL-CAI).** Take red-team prompts and responses from a helpful-only RLHF model. Ask the model to **critique** its response against a randomly drawn principle, then **revise** it, possibly repeating. Fine-tune a pretrained model on the final revisions, mixed with helpful samples. This moves the starting distribution before RL.

**Phase 2, RL (RL-CAI).** Sample pairs of responses from the SL-CAI model. A feedback model is asked, as a multiple-choice question grounded in a principle, which response is better. Its normalized probabilities become soft preference labels. Chain-of-thought labeling helps, with probabilities clamped (to about 40-60%) to avoid overconfident targets. Train a preference model on these AI-labeled harmlessness comparisons plus human helpfulness comparisons, then run RL against it. This is **RL from AI Feedback (RLAIF)**.

**Results:** better harmlessness at similar helpfulness than human-feedback RLHF, and fewer evasive refusals, since the model explains its objections.

**Risks:** the feedback model's own biases and blind spots get amplified; principles can conflict or be gamed; feedback quality is bounded by the labeler model; and over-optimizing the AI preference model is still Goodhart. Follow-ups include RLAIF at scale and self-rewarding or LLM-as-judge rewards.""",
        "key_points": [
            "humans provide a constitution (principles) instead of harmfulness labels; helpfulness labels still human",
            "SL phase: self-critique and revision against principles, then SFT on revisions",
            "RL phase: AI model compares response pairs per principle -> AI preference labels -> preference model -> RL (RLAIF)",
            "CoT feedback with clamped probabilities; result: harmless and less evasive",
            "risks: amplifies feedback model biases, principle conflicts, still Goodhart on the preference model",
        ],
        "links": [{"label": "Constitutional AI (arXiv 2212.08073)", "url": "https://arxiv.org/abs/2212.08073"}],
    },
    {
        "id": "post-invent-lora",
        "type": "intuition",
        "track": "posttraining",
        "concept": "PEFT",
        "title": "Invent LoRA",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""You must fine-tune a 175B model for hundreds of tasks. Full fine-tuning stores a full copy per task and optimizer state for every weight; adapter layers add inference latency. You suspect fine-tuning updates have low intrinsic dimension. Propose a parameterization of the update and its initialization, and argue its costs and benefits.""",
        "answer": r"""Freeze $W_0\in\mathbb R^{d\times k}$ and learn a low-rank update $\Delta W=BA$, with $B\in\mathbb R^{d\times r}$, $A\in\mathbb R^{r\times k}$, and $r\ll\min(d,k)$. The forward pass becomes $h=W_0x+\frac{\alpha}{r}BAx$.

**Init:** $A$ random, $B=0$, so $\Delta W=0$ and training starts exactly at the pretrained function. The $\alpha/r$ factor keeps the update scale stable across ranks.

**Costs and benefits:** trainable parameters are $r(d+k)$ per matrix instead of $dk$. For GPT-3 the paper reports VRAM falling from 1.2TB to 350GB and checkpoints shrinking from 350GB to about 35MB ($r=4$, adapting only $W_q,W_v$). There is no optimizer state for frozen weights. At deployment, merge $W=W_0+\frac\alpha rBA$, which costs **zero extra latency**. Tasks swap by adding or subtracting $BA$.

**Why it works:** Aghajanyan et al. showed fine-tuning can succeed in a tiny random subspace (low intrinsic dimension), and larger models need even fewer dimensions. The LoRA paper finds $\Delta W$ amplifies directions already present but not emphasized in $W_0$, and very small $r$ (1-8) suffices on GPT-3.

**Limits:** LoRA learns less and forgets less than full fine-tuning; it underperforms on large distribution shifts (e.g. continued pretraining on code or math). Performance depends on which matrices are adapted (all linear layers is usually best) and on the learning rate, which typically needs to be higher than for full fine-tuning.""",
        "key_points": [
            "freeze W0 and learn Delta W = B A with rank r << d, k; forward W0 x + (alpha/r) B A x",
            "init B = 0 (A random) so training starts at the pretrained model",
            "params r(d+k) vs dk, no optimizer state for frozen weights, tiny per-task checkpoints",
            "merge W0 + (alpha/r) BA at inference: no added latency; swap tasks",
            "justified by low intrinsic dimension of fine-tuning updates; learns less / forgets less than full FT",
        ],
        "links": [{"label": "LoRA (arXiv 2106.09685)", "url": "https://arxiv.org/abs/2106.09685"}],
    },
    {
        "id": "post-qlora",
        "type": "recall",
        "track": "posttraining",
        "concept": "PEFT",
        "title": "QLoRA: NF4, double quantization, paged optimizers",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""What are QLoRA's three innovations and what does each buy? How are the forward and backward passes computed?""",
        "answer": r"""**Setup:** the base model is frozen in 4-bit. LoRA adapters are kept in BF16 and are the only trained parameters. In each forward pass, weights are dequantized on the fly to BF16, $Y = X\,\mathrm{dequant}(W_{NF4})^\top + s\,XA^\top B^\top$. Gradients flow through the dequantized frozen weights into the adapters only.

1. **NF4 (4-bit NormalFloat).** Pretrained weights are roughly zero-mean normal. NF4's 16 levels are quantiles of $\mathcal N(0,1)$, rescaled to $[-1,1]$ with an exact zero, and applied per block of 64 weights with absmax scaling. Each code is then used about equally often (information-theoretically optimal for normal data). It beats FP4 and Int4 at the same bit width.
2. **Double quantization.** The per-block FP32 absmax constants cost $32/64=0.5$ bits per parameter. Quantizing them to 8-bit in blocks of 256 cuts this to $8/64+32/(64\cdot256)\approx0.127$ bits per parameter, a saving of about 0.37 bits per parameter (about 3GB on a 65B model).
3. **Paged optimizers.** Optimizer states live in NVIDIA unified memory and are paged to CPU RAM during memory spikes (long sequences, gradient-checkpointing peaks), which avoids OOM.

**Result:** fine-tuning a 65B model on a single 48GB GPU while matching 16-bit full or LoRA fine-tuning quality. This requires LoRA on **all** linear layers. The Guanaco models reached about 99% of ChatGPT on the Vicuna benchmark.

**Caveat:** merging adapters back into a 4-bit base requires dequantizing.""",
        "key_points": [
            "frozen 4-bit base, BF16 LoRA adapters trained; dequantize on the fly for compute",
            "NF4: quantiles of a normal distribution, blockwise absmax (block 64), optimal for normally distributed weights",
            "double quantization of the quantization constants: ~0.5 -> ~0.127 bits/param",
            "paged optimizers via unified memory to survive memory spikes",
            "65B fine-tuning on one 48GB GPU; need LoRA on all linear layers to match 16-bit",
        ],
        "links": [{"label": "QLoRA (arXiv 2305.14314)", "url": "https://arxiv.org/abs/2305.14314"}],
    },
    {
        "id": "post-reverse-kl-mode-seeking",
        "type": "math",
        "track": "posttraining",
        "concept": "KL control",
        "title": "RLHF minimizes reverse KL: mode seeking",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Show that the KL-regularized RLHF objective is equivalent to minimizing a reverse KL to a specific target distribution. Why does this make RLHF mode-seeking, unlike SFT/MLE? What are observable consequences?""",
        "answer": r"""$J(\pi)=\mathbb E_\pi[r]-\beta\,\mathrm{KL}(\pi\|\pi_{ref}) = -\beta\,\mathbb E_\pi\Big[\log\frac{\pi(y)}{\pi_{ref}(y)e^{r(y)/\beta}}\Big] = -\beta\,\mathrm{KL}(\pi\|\pi^*)+\beta\log Z$, with $\pi^*\propto\pi_{ref}e^{r/\beta}$. Maximizing $J$ is therefore minimizing the **reverse** KL $\mathrm{KL}(\pi\|\pi^*)=\mathbb E_\pi[\log\pi-\log\pi^*]$.

Reverse KL is evaluated under $\pi$'s own samples. Putting mass where $\pi^*\approx0$ is heavily penalized (zero-forcing), but ignoring some of $\pi^*$'s modes costs nothing. So the optimum within a restricted model class, and the path of stochastic optimization, concentrates on a subset of high-reward modes: **mode-seeking**. SFT/MLE minimizes the **forward** KL $\mathrm{KL}(p_{data}\|\pi)=-\mathbb E_{data}\log\pi+\text{const}$. That is zero-avoiding: $\pi$ must cover everywhere the data has mass, which makes it mass-covering.

**Consequences:** reduced output diversity and entropy after RLHF (samples look alike, and a GRPO group collapses), worse calibration (the GPT-4 report noted post-training hurt calibration relative to the pretrained model), and RLVR "sharpening": pass@1 rises while the gain at large $k$ shrinks and can reverse against the base model.

**Mitigations:** larger $\beta$, entropy bonuses, diversity-aware rewards, or other divergences (forward or mixed f-divergences, as in f-DPO variants).""",
        "key_points": [
            "E_pi[r] - beta KL(pi||pi_ref) = -beta KL(pi || pi*) + beta log Z with pi* ∝ pi_ref exp(r/beta)",
            "reverse KL is an expectation under pi: zero-forcing, missing modes is not penalized -> mode-seeking",
            "SFT/MLE minimizes forward KL(data || pi): mass-covering / zero-avoiding",
            "consequences: diversity/entropy collapse, worse calibration, pass@k gains shrink at large k",
            "mitigations: larger beta, entropy/diversity terms, alternative divergences",
        ],
    },
    {
        "id": "post-kl-estimator-unbiased",
        "type": "math",
        "track": "posttraining",
        "concept": "KL control",
        "title": "Why k3 is unbiased and non-negative (and its gradient pitfall)",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""With $x\sim q$ and $r=p(x)/q(x)$, Schulman's estimators of $\mathrm{KL}(q\|p)$ are $k_1=-\log r$, $k_2=\tfrac12(\log r)^2$, $k_3=(r-1)-\log r$. Show that $k_1$ and $k_3$ are unbiased and $k_3\ge0$, and explain $k_2$. In RLHF, what are $q$ and $p$? What gradient do you get if you put the sample mean of $k_3$ in the loss and differentiate through it?""",
        "answer": r"""$\mathrm{KL}(q\|p)=\mathbb E_q[\log\frac qp]=\mathbb E_q[-\log r]$, so $k_1$ is unbiased. It can be negative per sample and has high variance.

$\mathbb E_q[r]=\sum_xq\frac pq=1$, so $\mathbb E[r-1]=0$: $(r-1)$ is a control variate with known zero mean. Hence $k_3=k_1+(r-1)$ is also unbiased. Since $\log r\le r-1$ for $r>0$, $k_3\ge0$, with equality iff $r=1$. When $p\approx q$ its variance is far lower than $k_1$'s.

$k_2$: $\mathbb E_q[\tfrac12(\log r)^2]$ is an f-divergence that agrees with KL to second order when $p\approx q$ (both $\approx\tfrac12\mathbb E[(r-1)^2]$). It is biased but non-negative and low-variance.

RLHF: tokens are sampled from the policy, so $q=\pi_\theta$, $p=\pi_{ref}$, and $r=\pi_{ref}(y_t)/\pi_\theta(y_t)$ per token. GRPO's KL term is $k_3$.

Gradient pitfall (score-function terms dropped): $\nabla_\theta k_3=(1-r)\nabla\log q_\theta$, so $\mathbb E_q[\nabla k_3]=\mathbb E_q[\nabla\log q]-\sum_xp\nabla\log q_\theta=-\mathbb E_p[\nabla\log q_\theta]=\nabla_\theta\mathrm{KL}(p\|q_\theta)$. That is the gradient of the **forward** KL, $\mathrm{KL}(\pi_{ref}\|\pi_\theta)$, not the reverse KL you estimated. The same treatment of $k_1$ gives $\mathbb E_q[\nabla\log q]=0$. An unbiased value estimate does not imply an unbiased gradient. The classic PPO-RLHF approach instead puts $k_1$ in the **reward**, so the score-function gradient handles it correctly.""",
        "key_points": [
            "KL(q||p) = E_q[-log r] so k1 unbiased (can be negative, high variance)",
            "E_q[r] = 1, so (r-1) is a zero-mean control variate and k3 is unbiased",
            "log r <= r - 1 gives k3 >= 0",
            "k2 is a biased but low-variance f-divergence matching KL to second order",
            "RLHF: q = pi_theta, p = pi_ref; naively differentiating k3 gives the gradient of forward KL(pi_ref || pi_theta)",
        ],
    },
    {
        "id": "post-forgetting-kl-anchor",
        "type": "recall",
        "track": "posttraining",
        "concept": "KL control",
        "title": "Catastrophic forgetting and anchoring in post-training",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""SFT and RL post-training can erode pretrained capabilities. What mechanisms anchor the model, and what does each trade off?""",
        "answer": r"""**Forgetting / alignment tax:** fine-tuning on a narrow distribution moves the model away from regions that support other skills. InstructGPT's pure-PPO model regressed on SQuAD, DROP, and translation.

Anchors:
1. **KL to a reference**, as a per-token reward penalty (PPO-RLHF) or a loss term (GRPO). It keeps the output distribution near $\pi_{ref}$, but it also caps improvement, and $\beta$ is a single global knob. **Reference resets** (R1 replaced the reference with the latest policy every 400 steps) trade anchoring for exploration over long runs.
2. **Data mixing and replay:** PPO-ptx adds the pretraining log-likelihood to the RL objective; general and instruction data are mixed into SFT and RL. R1's second SFT combined about 800k reasoning and non-reasoning samples, and its final RL used diverse prompts. Costs: compute, and tuning the mix.
3. **Parameter-space constraints:** LoRA (low-rank updates learn less and forget less); EWC or L2-SP penalties, weighted by Fisher information, toward the pretrained weights.
4. **Optimization hygiene:** small learning rates, few epochs, early stopping on KL or on held-out capability evaluations.
5. **Weight interpolation and merging** with the base (WiSE-FT style), which picks a point on the tradeoff curve after training.

Empirically, on-policy RL tends to forget less than SFT on off-policy data for the same target gain. That is consistent with forgetting tracking how far the model's own output distribution moves. Always monitor a broad capability suite, not just the target reward.""",
        "key_points": [
            "alignment tax: narrow fine-tuning degrades other skills (InstructGPT regressions)",
            "KL penalty to reference anchors outputs but caps improvement; reference resets trade anchoring for exploration",
            "data mixing / replay: PPO-ptx pretraining loss, mixed general data in SFT/RL",
            "parameter-space anchors: LoRA, EWC/L2-SP; plus small lr / early stopping",
            "weight interpolation with base; on-policy RL tends to forget less than off-policy SFT",
        ],
    },
    # ------------------------------------------------------------------ puzzles
    {
        "id": "post-puzzle-lora-params",
        "type": "puzzle",
        "track": "posttraining",
        "concept": "PEFT",
        "title": "Count LoRA parameters",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""LoRA with rank $r=16$ is applied to $W_q, W_k, W_v, W_o$ in every layer of a 32-layer model with $d_{model}=4096$ (each projection is $4096\times4096$). How many trainable parameters does LoRA add?""",
        "final_answer": "16777216",
        "accept": ["16,777,216", "2^24", "16.8M", "16.78M", "16.777M"],
        "answer_tol": 0.5,
        "answer": r"""Per matrix: $r(d_{in}+d_{out})=16\cdot8192=131{,}072$. Times 4 matrices times 32 layers: $131{,}072\cdot128=16{,}777{,}216=2^{24}\approx16.8$M. The frozen projections hold $4\cdot32\cdot4096^2\approx2.15$B parameters, so LoRA trains about 0.78% of them. With grouped-query attention, $W_k,W_v$ are smaller ($d_{out}=n_{kv}\cdot d_{head}$), so the count drops.""",
    },
    {
        "id": "post-puzzle-grpo-signal",
        "type": "puzzle",
        "track": "posttraining",
        "concept": "GRPO & RLVR",
        "title": "How often does a GRPO group carry signal?",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""GRPO with group size $G=8$ and binary rewards. On a prompt where the policy's per-sample success probability is $p=0.9$ (independent samples), what is the probability that the group yields a **nonzero** advantage signal (i.e. not all 8 rewards equal)? 4 decimals.""",
        "final_answer": "0.5695",
        "accept": ["0.56953", "0.570", "0.57"],
        "answer_tol": 1e-3,
        "answer": r"""All-equal happens if all succeed ($0.9^8=0.43047$) or all fail ($0.1^8=10^{-8}$). So $P(\text{signal})=1-0.43047-10^{-8}\approx0.5695$. About 43% of rollouts on such an easy prompt are wasted. As training makes prompts easy, the effective batch shrinks, which motivates DAPO's dynamic sampling (oversample, then drop all-equal groups) and curricula that keep prompts at intermediate pass rates.""",
    },
    {
        "id": "post-bon-kl-puzzle",
        "type": "puzzle",
        "track": "posttraining",
        "concept": "Reward modeling",
        "title": "KL cost of best-of-16",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://arxiv.org/abs/2401.01879",
        "prompt": r"""Best-of-$n$: draw $n=16$ samples from $\pi_{ref}$ and return the one with the highest reward. The commonly used formula for $\mathrm{KL}(\pi_{BoN}\,\|\,\pi_{ref})$ is $\log n - \frac{n-1}{n}$. Evaluate it in nats to 3 decimals. (Then: where does it come from, and is it exact?)""",
        "final_answer": "1.835",
        "accept": ["1.8351", "1.84"],
        "answer_tol": 0.002,
        "answer": r"""$\log 16 - 15/16 = 2.7726 - 0.9375 = \mathbf{1.835}$ nats.

**Derivation** (continuous rewards, no ties): let $u = F(r(y))$ be the reward's CDF under $\pi_{ref}$, which is uniform on $[0,1]$. The best-of-$n$ sample has density $\pi_{BoN}(y) = n\,u^{n-1}\pi_{ref}(y)$. So $\mathrm{KL} = \mathbb E_{BoN}[\log n + (n-1)\log u]$. The max of $n$ uniforms has $\mathbb E[\log u] = -1/n$, so $\mathrm{KL} = \log n - (n-1)/n$.

**Not exact in general:** Beirami et al. (2024) show it is an **upper bound** on the true KL. It is close when $n\varepsilon\ll1$ ($\varepsilon$ = the reference probability of the best response) and can be very loose when good responses are likely under $\pi_{ref}$, e.g. when many samples are identical.

**Why it matters:** BoN is the standard KL-efficient baseline for alignment. Its KL grows only like $\log n$, so even $n=1000$ costs under 6 nats. Gao et al. plot gold reward against $\sqrt{\mathrm{KL}}$ with this formula to compare BoN with RL over-optimization.""",
        "links": [{"label": "Beirami et al. 2024 (arXiv 2401.01879)", "url": "https://arxiv.org/abs/2401.01879"}],
    },
    {
        "id": "post-dpo-margin-puzzle",
        "type": "puzzle",
        "track": "posttraining",
        "concept": "DPO & variants",
        "title": "The DPO-optimal margin for a 75% preference",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://prachub.com/resources/llm-post-training-interview-questions-sft-dpo-ppo-and-grpo-trade-offs",
        "prompt": r"""For one prompt, annotators prefer $y_w$ over $y_l$ 75% of the time, and the dataset contains the pair in both orders in a 3:1 ratio. With $\beta=0.1$, what log-ratio margin
$$h=\log\frac{\pi_\theta(y_w)}{\pi_{ref}(y_w)}-\log\frac{\pi_\theta(y_l)}{\pi_{ref}(y_l)}$$
minimizes the expected DPO loss? Two decimals.""",
        "final_answer": "10.99",
        "accept": ["10.986", "11.0", "11", "10.98"],
        "answer_tol": 0.02,
        "answer": r"""Expected loss: $\ell(h) = -0.75\log\sigma(\beta h) - 0.25\log\sigma(-\beta h)$. Setting $\ell'(h)=0$ gives $\sigma(\beta h) = 0.75$, so $\beta h = \mathrm{logit}(0.75) = \ln 3$ and
$$h = \ln 3/0.1 \approx \mathbf{10.99}.$$

**Reading it:** DPO fits the implicit reward gap $\beta h$ to the preference log-odds, exactly as a Bradley-Terry RM would. In log-probability units the movement is $1/\beta$ times larger: here the policy must shift the odds of $y_w$ vs $y_l$ by $e^{11}\approx 60{,}000$x relative to the reference. A smaller $\beta$ means more movement per unit of preference.

If the data only ever shows $y_w\succ y_l$ (empirical $p=1$), the optimum is $h\to\infty$ for **any** $\beta$, which is IPO's motivation. If $p=0.5$, then $h=0$.""",
    },
]
