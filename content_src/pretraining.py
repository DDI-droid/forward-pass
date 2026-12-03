# Forward Pass content: Pretraining & Scaling track (id prefix pt-).

ISOFLOP_SETUP = r'''
def _ols_slope_intercept(xs, ys):
    # independent reference: numpy polyfit on log10 values
    a, b = np.polyfit(np.log10(np.asarray(xs, float)), np.log10(np.asarray(ys, float)), 1)
    return a, b
RUNS_EX = [(1e18, 5e7, 3.10), (1e18, 1e8, 3.02), (1e18, 2e8, 3.05),
           (1e20, 5e8, 2.71), (1e20, 1e9, 2.65), (1e20, 2e9, 2.69)]
RUNS_3 = [(1e18, 2e7, 3.40), (1e18, 5e7, 3.20), (1e18, 1e8, 3.25),
          (1e19, 1e8, 2.95), (1e19, 2e8, 2.90), (1e19, 4e8, 2.93),
          (1e20, 4e8, 2.70), (1e20, 8e8, 2.66), (1e20, 1.6e9, 2.68)]
# shuffled, with a tie at 1e19 (smaller N must win) and the global-min run at the largest budget
RUNS_TIE = [(1e19, 2 * 10 ** 8.5, 2.90), (1e20, 1e9, 2.60), (1e18, 1e8, 3.25), (1e19, 10 ** 8.5, 2.90),
            (1e18, 5e7, 3.30), (1e20, 2e9, 2.64), (1e19, 0.5 * 10 ** 8.5, 2.97), (1e18, 2e8, 3.31),
            (1e20, 5e8, 2.63)]
# non-collinear optima: least squares matters
RUNS_NC = []
for _C, _Nopt in [(1e17, 1e7), (1e18, 4e7), (1e19, 1e8), (1e20, 5e8)]:
    for _f, _dl in [(0.5, 0.04), (1.0, 0.0), (2.0, 0.03)]:
        RUNS_NC.append((_C, _Nopt * _f, 4.0 - 0.3 * np.log10(_C / 1e17) + _dl))
_aNC, _bNC = _ols_slope_intercept([1e17, 1e18, 1e19, 1e20], [1e7, 4e7, 1e8, 5e8])
NC_N = 10 ** (_bNC + _aNC * np.log10(3e23))
'''

TP_SETUP = r'''
def _tp_ref(x, W1, W2, n):
    # loop reference over hidden units, contiguous shards
    B, D = x.shape; F = W1.shape[1]; w = F // n
    parts = []
    for i in range(n):
        P = np.zeros((B, D))
        for f in range(i * w, (i + 1) * w):
            for b in range(B):
                h = sum(x[b, d] * W1[d, f] for d in range(D))
                if h > 0:
                    P[b] += h * W2[f]
        parts.append(P)
    return parts
_g = np.random.RandomState(5)
XT = _g.randn(3, 4); W1T = _g.randn(4, 8); W2T = _g.randn(8, 4)
REF4 = _tp_ref(XT, W1T, W2T, 4)
XE = np.array([[1., -1.]])
W1E = np.array([[1., 0., 2., -1.], [0., 1., 1., 1.]])
W2E = np.array([[1., 0.], [0., 1.], [1., 1.], [2., -1.]])
'''

ITEMS = [
    # ------------------------------------------------------------------ Tokenization (code)
    {
        "id": "pt-bpe-train",
        "type": "code",
        "track": "pretraining",
        "concept": "Tokenization",
        "title": "Train BPE merges on a toy corpus",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `bpe_train(words, num_merges)` returning the list of learned merges.

- `words`: list of strings, one entry per word **occurrence** (the corpus is already split on whitespace, so a word that appears 3 times is listed 3 times). Each word starts as a sequence of single characters. No end-of-word marker; merges never cross word boundaries.
- Repeat up to `num_merges` times:
  1. Count every adjacent symbol pair over all words, weighted by occurrence (overlapping occurrences each count: `"aaa"` contributes 2 to `('a', 'a')`).
  2. Pick the pair with the highest count. **Tie-break:** the lexicographically smallest pair, comparing `(left, right)` as Python tuples of strings.
  3. In every word, scan left to right and replace each non-overlapping occurrence of the pair with the concatenated symbol.
  4. If no pairs exist (every word is a single symbol), stop early.
- Return a list of `(left, right)` tuples in the order learned.

**Example**
```
bpe_train(["low", "low", "lower", "newest", "newest", "widest"], 4)
-> [('e', 's'), ('es', 't'), ('l', 'o'), ('lo', 'w')]
```
(First step: `es`, `lo`, `ow`, `st`, `we` all have count 3; `('e','s')` is smallest.)""",
        "starter": "def bpe_train(words, num_merges):\n    pass\n",
        "solution": r"""def bpe_train(words, num_merges):
    from collections import Counter
    vocab = Counter(tuple(w) for w in words)          # symbol tuple -> frequency
    merges = []
    for _ in range(num_merges):
        pairs = Counter()
        for sym, c in vocab.items():
            for a, b in zip(sym, sym[1:]):
                pairs[(a, b)] += c
        if not pairs:
            break
        best = min(pairs, key=lambda p: (-pairs[p], p))
        merges.append(best)
        new_vocab = Counter()
        for sym, c in vocab.items():
            out, i = [], 0
            while i < len(sym):
                if i + 1 < len(sym) and (sym[i], sym[i + 1]) == best:
                    out.append(sym[i] + sym[i + 1])
                    i += 2
                else:
                    out.append(sym[i])
                    i += 1
            new_vocab[tuple(out)] += c
        vocab = new_vocab
    return merges
""",
        "tests": [
            {"call": "bpe_train(['low', 'low', 'lower', 'newest', 'newest', 'widest'], 4)",
             "expect": "[('e', 's'), ('es', 't'), ('l', 'o'), ('lo', 'w')]"},
            {"call": "bpe_train(['ab', 'ba'], 1)", "expect": "[('a', 'b')]"},
            {"call": "bpe_train(['aaa'], 5)", "expect": "[('a', 'a'), ('aa', 'a')]", "hidden": True},
            {"call": "bpe_train(['aaaa'], 2)", "expect": "[('a', 'a'), ('aa', 'aa')]", "hidden": True},
            {"call": "bpe_train(['xy', 'xy', 'ab', 'ab', 'ab', 'q'], 2)", "expect": "[('a', 'b'), ('x', 'y')]", "hidden": True},
            {"call": "bpe_train(['hug', 'pug', 'pun', 'bun', 'hugs'], 3)", "expect": "[('u', 'g'), ('h', 'ug'), ('u', 'n')]", "hidden": True},
        ],
        "answer": r"""Keep a `Counter` from symbol tuples to frequency (so each distinct word is processed once), count weighted pairs, pick `min(pairs, key=lambda p: (-count, p))`, rewrite every word, repeat.

**Cost:** naive $O(M\cdot W\cdot L)$ for $M$ merges over $W$ distinct words of length $L$. Production trainers (HF `tokenizers`, SentencePiece) keep pair counts and a pair-to-words index and update only the words containing the merged pair, using a priority queue.

**Details that matter**
- Tie-breaking must be specified or the vocabulary is not reproducible across implementations.
- `"aaa"` counts `('a','a')` twice, but merging left to right yields `aa a`: counts and actual merges differ for overlapping pairs.
- Byte-level BPE (GPT-2) starts from 256 byte symbols, so there are no unknown tokens. A regex pre-tokenizer first splits text into words, numbers and punctuation (with a leading space attached to words) so merges never cross those boundaries.
- Original Sennrich BPE appends an end-of-word marker `</w>`; GPT-2 instead encodes the leading space into the token.""",
        "links": [{"label": "Sennrich et al. 2016 (BPE)", "url": "https://arxiv.org/abs/1508.07909"}],
    },
    {
        "id": "pt-bpe-encode",
        "type": "code",
        "track": "pretraining",
        "concept": "Tokenization",
        "title": "BPE encode a word with a ranked merge list",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `bpe_encode(word, merges)` returning the list of token strings.

- `merges`: list of `(left, right)` pairs; the rank of a pair is its index (lower = learned earlier = higher priority).
- Start from the word's characters. Repeat: among the adjacent pairs currently present, take the one with the **lowest rank**. If no adjacent pair is in `merges`, stop. Otherwise replace every non-overlapping occurrence of that pair (left to right) with the concatenated symbol.
- An empty word returns `[]`.

**Example**
```
M = [('e', 's'), ('es', 't'), ('l', 'o'), ('lo', 'w')]
bpe_encode("lowest", M)  -> ['low', 'est']
bpe_encode("slow", M)    -> ['s', 'low']
```""",
        "starter": "def bpe_encode(word, merges):\n    pass\n",
        "solution": r"""def bpe_encode(word, merges):
    ranks = {tuple(m): i for i, m in enumerate(merges)}
    toks = list(word)
    while len(toks) > 1:
        cands = [(ranks[p], p) for p in zip(toks, toks[1:]) if p in ranks]
        if not cands:
            break
        _, best = min(cands)
        out, i = [], 0
        while i < len(toks):
            if i + 1 < len(toks) and (toks[i], toks[i + 1]) == best:
                out.append(toks[i] + toks[i + 1])
                i += 2
            else:
                out.append(toks[i])
                i += 1
        toks = out
    return toks
""",
        "setup": "M_BPE = [('e', 's'), ('es', 't'), ('l', 'o'), ('lo', 'w')]\n",
        "tests": [
            {"call": "bpe_encode('lowest', M_BPE)", "expect": "['low', 'est']"},
            {"call": "bpe_encode('slow', M_BPE)", "expect": "['s', 'low']"},
            {"call": "bpe_encode('', M_BPE)", "expect": "[]", "hidden": True},
            {"call": "bpe_encode('xyz', M_BPE)", "expect": "['x', 'y', 'z']", "hidden": True},
            {"call": "bpe_encode('abc', [('b', 'c'), ('a', 'b')])", "expect": "['a', 'bc']", "hidden": True},
            {"call": "bpe_encode('aaaaa', [('a', 'a')])", "expect": "['aa', 'aa', 'a']", "hidden": True},
            {"call": "bpe_encode('abc', [('a', 'bc'), ('b', 'c')])", "expect": "['abc']", "hidden": True},
        ],
        "answer": r"""Rank lookup in a dict; each round find the lowest-rank pair present and merge all its occurrences. Worst case $O(L^2)$ per word since each round shrinks the sequence; GPT-2 caches results per pre-tokenized word, which makes it fast in practice.

**Why rank order, not left to right:** encoding must replay training. On `abc` with merges `[('b','c'), ('a','b')]`, greedy left-to-right merging would produce `ab c`, a segmentation the trainer would never have produced, because `bc` was learned first.

**Rank loop vs "apply each merge in list order":** for merge lists produced by training they usually coincide, but the rank loop is the reference (GPT-2) algorithm, and it is much faster: it only looks at pairs actually present, instead of sweeping all ~50k merges per word. The last hidden test uses a hand-made list where the two differ: after `('b','c')` fires, the lower-rank `('a','bc')` becomes available and must then fire.

**Gotchas**
- Pre-tokenization must match training exactly (same regex, same handling of leading spaces).
- Special tokens (`<|endoftext|>`) are split out before BPE, otherwise user text could forge them.
- Different segmentations of the same string are possible in principle (non-canonical tokenizations); models only ever see the canonical one, which is one source of prompt-boundary artifacts.""",
    },
    # ------------------------------------------------------------------ LM objective (code)
    {
        "id": "pt-lm-loss-shift",
        "type": "code",
        "track": "pretraining",
        "concept": "LM objective & eval",
        "title": "Next-token loss: shift, ignore_index, perplexity",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `lm_loss(logits, labels, ignore_index=-100)` returning `(loss, ppl)` as Python floats.

- `logits`: `(B, T, V)`; `logits[b, t]` is the model's prediction after reading input token `t`.
- `labels`: int `(B, T)`, a copy of the input ids where positions that must not be trained on (padding, prompt tokens) are set to `ignore_index`.
- Shift internally: `logits[:, t]` is scored against `labels[:, t+1]` for `t = 0..T-2`. The last logit has no target and `labels[:, 0]` is never a target.
- `loss` = mean cross-entropy in nats over **all** non-ignored targets in the batch (a token-level mean, not a mean of per-sequence means). `ppl = exp(loss)`.
- Must be stable for very large logits. You may assume at least one valid target.

**Example**
```
lm_loss(np.zeros((2, 5, 7)), np.ones((2, 5), dtype=int))  -> (log 7, 7.0) = (1.9459, 7.0)
```""",
        "starter": "def lm_loss(logits, labels, ignore_index=-100):\n    import numpy as np\n    pass\n",
        "solution": r"""def lm_loss(logits, labels, ignore_index=-100):
    import numpy as np
    lg = np.asarray(logits, dtype=float)[:, :-1, :]
    tg = np.asarray(labels)[:, 1:]
    m = lg.max(axis=-1, keepdims=True)
    logp = lg - m - np.log(np.exp(lg - m).sum(axis=-1, keepdims=True))
    valid = tg != ignore_index
    safe = np.where(valid, tg, 0)                       # avoid indexing with -100
    nll = -np.take_along_axis(logp, safe[..., None], axis=-1)[..., 0]
    loss = nll[valid].sum() / valid.sum()
    return float(loss), float(np.exp(loss))
""",
        "setup": r"""LG2 = np.array([[[2., 0.], [0., 0.], [5., 5.]]])
_r = np.random.RandomState(47)
LGR = _r.randn(3, 6, 5) * 3
LBR = _r.randint(0, 5, size=(3, 6))
LBR[0, 2] = -100
LBR[1, 4:] = -100
LBR[2, 1] = -100
def _ref_lm(lg, lb, ig=-100):
    tot, cnt = 0.0, 0
    for b in range(lg.shape[0]):
        for t in range(lg.shape[1] - 1):
            y = lb[b, t + 1]
            if y == ig:
                continue
            z = lg[b, t]
            tot += np.log(np.exp(z - z.max()).sum()) + z.max() - z[y]
            cnt += 1
    return tot / cnt, np.exp(tot / cnt)
""",
        "tests": [
            {"call": "lm_loss(np.zeros((2, 5, 7)), np.ones((2, 5), dtype=int))", "expect": "(np.log(7), 7.0)"},
            {"call": "lm_loss(LG2, np.array([[0, 0, 1]]))",
             "expect": "((np.log(1 + np.exp(-2)) + np.log(2)) / 2, np.exp((np.log(1 + np.exp(-2)) + np.log(2)) / 2))"},
            {"call": "lm_loss(LG2, np.array([[0, 0, -100]]))", "expect": "(np.log(1 + np.exp(-2)), 1 + np.exp(-2))", "hidden": True},
            {"call": "lm_loss(LG2, np.array([[-100, 0, 1]]))",
             "expect": "((np.log(1 + np.exp(-2)) + np.log(2)) / 2, np.exp((np.log(1 + np.exp(-2)) + np.log(2)) / 2))", "hidden": True},
            {"call": "lm_loss(np.array([[[1000., 0.], [0., 1000.], [0., 0.]]]), np.array([[0, 0, 1]]))", "expect": "(0.0, 1.0)", "hidden": True},
            {"call": "lm_loss(LGR, LBR)", "expect": "_ref_lm(LGR, LBR)", "hidden": True},
        ],
        "answer": r"""Slice `logits[:, :-1]` against `labels[:, 1:]`, compute log-softmax with the max trick, gather the target log-probs (replace ignored labels by a dummy index before `take_along_axis`), and average over valid positions only.

**Pitfalls**
- Forgetting the shift trains the model to copy its input (loss collapses to ~0).
- Indexing with `-100` silently wraps around to the last class in NumPy and PyTorch gather-style code; mask first.
- Token-level mean vs per-sequence mean: with padding, averaging per-sequence means over-weights short sequences. The same issue appears across gradient-accumulation micro-batches.
- Perplexity is $\exp$ of the *per-token* mean, so it depends on the tokenizer; compare models with different tokenizers in bits per byte instead.

Cost $O(BTV)$; at large $V$ the logits are the memory hot spot, so real code fuses the LM head and cross-entropy in chunks rather than materializing all `(B, T, V)` logits.""",
    },
    {
        "id": "pt-packing-mask",
        "type": "code",
        "track": "pretraining",
        "concept": "LM objective & eval",
        "title": "Sequence packing with a document-boundary mask",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Several documents of lengths `doc_lens` are concatenated into one training row of length $T = \sum$ `doc_lens`. Implement `packed_mask(doc_lens)` returning `(mask, pos)`:

- `mask`: bool `(T, T)`, `mask[i, j]` is `True` iff $j \le i$ **and** tokens $i$ and $j$ belong to the same document (block-diagonal causal mask).
- `pos`: int `(T,)` position ids that restart at 0 at the start of each document.

**Example**
```
packed_mask([2, 3])
mask = [[1,0,0,0,0],
        [1,1,0,0,0],
        [0,0,1,0,0],
        [0,0,1,1,0],
        [0,0,1,1,1]]
pos  = [0, 1, 0, 1, 2]
```
Constraints: every length $\ge 1$.""",
        "starter": "def packed_mask(doc_lens):\n    import numpy as np\n    pass\n",
        "solution": r"""def packed_mask(doc_lens):
    import numpy as np
    lens = np.asarray(doc_lens, dtype=int)
    doc_id = np.repeat(np.arange(len(lens)), lens)
    T = len(doc_id)
    same = doc_id[:, None] == doc_id[None, :]
    causal = np.tril(np.ones((T, T), dtype=bool))
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    pos = np.arange(T) - np.repeat(starts, lens)
    return same & causal, pos
""",
        "tests": [
            {"call": "packed_mask([2, 3])",
             "expect": "(np.array([[1,0,0,0,0],[1,1,0,0,0],[0,0,1,0,0],[0,0,1,1,0],[0,0,1,1,1]], dtype=bool), np.array([0, 1, 0, 1, 2]))"},
            {"call": "packed_mask([4])", "expect": "(np.tril(np.ones((4, 4), dtype=bool)), np.arange(4))"},
            {"call": "packed_mask([1, 1, 1])", "expect": "(np.eye(3, dtype=bool), np.zeros(3, dtype=int))", "hidden": True},
            {"call": "packed_mask([3, 1, 2])",
             "check": "out[0].dtype == np.bool_ and out[0].shape == (6, 6) and int(out[0].sum()) == 10 and list(out[1]) == [0, 1, 2, 0, 0, 1]",
             "hidden": True},
        ],
        "answer": r"""Document ids via `np.repeat(arange(k), lens)`; mask = same-document AND lower-triangular; positions = global index minus the document's start offset. $O(T^2)$ to materialize.

**Why pack:** padding wastes compute; packing fills every row with real tokens (separated by EOS). **Why mask:** without the block-diagonal mask, tokens attend across unrelated documents. Many pretraining runs (GPT-3 era) simply let them, which is cheap, mostly harmless at scale, and the model learns to ignore content before an EOS. Intra-document masking is now common: Llama 3 uses a cross-document mask and reports it had limited impact in standard pretraining but mattered for continued pretraining on very long sequences.

**In practice** nobody materializes $T\times T$: FlashAttention's variable-length API takes cumulative sequence lengths (`cu_seqlens`) and skips cross-document tiles, so the mask costs nothing and saves FLOPs. Position ids must restart per document for RoPE to match unpacked inference. Labels at document boundaries (the first token of the next document predicted from the EOS) are usually kept; the loss can mask them.""",
    },
    # ------------------------------------------------------------------ Scaling laws (code)
    {
        "id": "pt-chinchilla-optimal",
        "type": "code",
        "track": "pretraining",
        "concept": "Scaling laws",
        "title": "Chinchilla-optimal N and D for a compute budget",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `chinchilla_optimal(C, tokens_per_param=20.0)` returning `(N, D)` as floats: the parameter count and token count that use training compute `C` FLOPs under

$$C = 6ND, \qquad D = r\cdot N \quad (r = \texttt{tokens\_per\_param}).$$

**Example**
```
chinchilla_optimal(5.88e23)  ->  (7.0e10, 1.4e12)     # Chinchilla: 70B params, 1.4T tokens
```""",
        "starter": "def chinchilla_optimal(C, tokens_per_param=20.0):\n    pass\n",
        "solution": r"""def chinchilla_optimal(C, tokens_per_param=20.0):
    import math
    N = math.sqrt(C / (6.0 * tokens_per_param))
    return N, tokens_per_param * N
""",
        "tests": [
            {"call": "chinchilla_optimal(5.88e23)", "expect": "(7.0e10, 1.4e12)"},
            {"call": "chinchilla_optimal(1.2e20)", "expect": "(1e9, 2e10)"},
            {"call": "chinchilla_optimal(1e24)", "expect": "((1e24 / 120) ** 0.5, 20 * (1e24 / 120) ** 0.5)", "hidden": True},
            {"call": "chinchilla_optimal(6e22, tokens_per_param=100)", "expect": "(1e10, 1e12)", "hidden": True},
        ],
        "answer": r"""Substitute $D = rN$: $C = 6rN^2$, so $N = \sqrt{C/(6r)}$, $D = rN$. Both scale as $C^{0.5}$, so 10x more compute means about 3.16x more parameters *and* 3.16x more tokens.

**Context:** $r\approx 20$ is a rule of thumb from Chinchilla's fits (their three methods give exponents 0.46-0.50 for $N$, so the optimal ratio drifts slowly with scale). It minimizes training compute for a target loss and ignores inference. Llama-style models deliberately go far beyond (Llama 3 8B: ~1900 tokens/param). Over a wide band around the optimum the loss is flat, so modest deviations cost little.

Sanity numbers: GPT-3 (175B, 300B tokens, $r\approx1.7$) was heavily undertrained by this standard; Chinchilla 70B/1.4T ($5.9\times10^{23}$ FLOPs) beat Gopher 280B at the same compute. Mental check for $C=10^{24}$: $N=\sqrt{10^{24}/120}\approx91$B on $\approx1.8$T tokens; at 40% MFU on H100s (989 TFLOP/s dense BF16) that is roughly 700k GPU-hours.""",
        "links": [{"label": "Chinchilla (Hoffmann et al.)", "url": "https://arxiv.org/abs/2203.15556"}],
    },
    {
        "id": "pt-isoflop-fit",
        "type": "code",
        "track": "pretraining",
        "concept": "Scaling laws",
        "title": "Fit a compute-optimal scaling law from IsoFLOP profiles",
        "difficulty": "medium",
        "priority": 3,
        "source": "https://github.com/stanford-cs336/assignment3-scaling",
        "prompt": r"""You trained many models at a few compute budgets (Chinchilla's IsoFLOP method). Implement `isoflop_fit(runs, target_C)`.

- `runs`: list of `(C, N, loss)` tuples: training FLOPs, parameter count, final loss. Runs with the same `C` form one IsoFLOP profile. There are at least 2 distinct budgets, and runs may come in any order.
- For each budget, $N_{opt}(C)$ is the `N` of the run with the **lowest loss** at that budget (tie: the smaller `N`).
- Fit $N_{opt} = k\,C^{a}$ by ordinary least squares of $\log N_{opt}$ on $\log C$ (one point per budget).
- Return `(a, N_pred, D_pred)` as floats: the exponent, the predicted $N_{opt}$ at `target_C`, and $D_{pred} = \texttt{target\_C} / (6 N_{pred})$.

**Example**
```
runs = [(1e18, 5e7, 3.10), (1e18, 1e8, 3.02), (1e18, 2e8, 3.05),
        (1e20, 5e8, 2.71), (1e20, 1e9, 2.65), (1e20, 2e9, 2.69)]
isoflop_fit(runs, 1e22)  ->  (0.5, 1e10, 1.6667e11)     # optima 1e8 @ 1e18 and 1e9 @ 1e20
```""",
        "setup": ISOFLOP_SETUP,
        "starter": "def isoflop_fit(runs, target_C):\n    import numpy as np\n    pass\n",
        "solution": r"""def isoflop_fit(runs, target_C):
    import numpy as np
    best = {}
    for C, N, loss in runs:
        key = (loss, N)
        if C not in best or key < best[C]:
            best[C] = key
    Cs = np.array(sorted(best), dtype=float)
    Ns = np.array([best[c][1] for c in sorted(best)], dtype=float)
    x, y = np.log(Cs), np.log(Ns)
    a = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()
    b = y.mean() - a * x.mean()
    N_pred = float(np.exp(b + a * np.log(target_C)))
    return float(a), N_pred, float(target_C / (6.0 * N_pred))
""",
        "tests": [
            {"call": "isoflop_fit(RUNS_EX, 1e22)", "expect": "(0.5, 1e10, 1e22 / 6e10)"},
            {"call": "isoflop_fit(RUNS_3, 1e23)", "expect": "(np.log10(16) / 2, 5.12e10, 1e23 / (6 * 5.12e10))"},
            {"call": "isoflop_fit(RUNS_TIE, 1e22)", "expect": "(0.5, 1e10, 1e22 / 6e10)", "hidden": True},
            {"call": "isoflop_fit(RUNS_NC, 3e23)", "expect": "(_aNC, NC_N, 3e23 / (6 * NC_N))", "hidden": True},
            {"call": "isoflop_fit(RUNS_3, 1e19)", "expect": "(np.log10(16) / 2, 2e8, 1e19 / 1.2e9)", "hidden": True},
            {"call": "isoflop_fit(list(reversed(RUNS_NC)), 1e21)[0]", "expect": "_aNC", "hidden": True},
        ],
        "answer": r"""Group runs by budget, keep the lowest-loss run in each profile, then fit a line in log-log space (slope $a$, intercept $\log k$) and extrapolate. $D_{opt}=C/(6N_{opt})$, so its exponent is automatically $1-a$. Cost $O(R)$ for $R$ runs.

**How Chinchilla did it (Approach 2):** 9 compute budgets, many sizes each. Loss vs $\log N$ along one IsoFLOP profile is close to a parabola; fitting a parabola and taking its vertex gives $N_{opt}$ more precisely than the best grid point (the CS336 handout suggests the simpler argmin). They found $a\approx0.49$, i.e. scale $N$ and $D$ about equally, while Approach 1 gave 0.50 and the parametric Approach 3 gave 0.46.

**What makes or breaks the fit**
- Each run's LR schedule must be tuned to its own length (cosine cycle = its token count). Reading losses off intermediate checkpoints of a longer run biases $N_{opt}$ upward (the Kaplan mistake).
- Budgets should span several decades. The extrapolation then goes 2-4 decades past the data, so small slope errors become large: bootstrap the fit for error bars.
- Grid resolution: with sizes spaced 2x apart, each optimum is only known to within ~$\sqrt2$.
- Count $N$ consistently (with or without embeddings) and keep the data, tokenizer and $C=6ND$ convention fixed across runs.

Common bugs: taking the argmin over all runs instead of per budget, fitting in natural log but exponentiating with base 10, and forgetting the 6 in $D=C/(6N)$.""",
        "links": [{"label": "Chinchilla (Hoffmann et al.)", "url": "https://arxiv.org/abs/2203.15556"},
                  {"label": "CS336 assignment 3 (scaling)", "url": "https://github.com/stanford-cs336/assignment3-scaling"}],
    },
    # ------------------------------------------------------------------ Compute accounting (code)
    {
        "id": "pt-training-days",
        "type": "code",
        "track": "pretraining",
        "concept": "Compute accounting",
        "title": "Training wall-clock from FLOPs, GPUs and MFU",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `training_days(n_params, n_tokens, n_gpus, peak_flops, mfu)` returning the wall-clock training time in **days** (float), using $C = 6ND$ and an achieved throughput of `n_gpus * peak_flops * mfu` FLOP/s.

**Example**
```
training_days(1e9, 1e10, 1, 1e15, 0.6)   -> 1.1574     # 6e19 / 6e14 s = 1e5 s
```""",
        "starter": "def training_days(n_params, n_tokens, n_gpus, peak_flops, mfu):\n    pass\n",
        "solution": r"""def training_days(n_params, n_tokens, n_gpus, peak_flops, mfu):
    flops = 6.0 * n_params * n_tokens
    seconds = flops / (n_gpus * peak_flops * mfu)
    return seconds / 86400.0
""",
        "tests": [
            {"call": "training_days(1e9, 1e10, 1, 1e15, 0.6)", "expect": "1e5 / 86400"},
            {"call": "training_days(7e9, 2e12, 1024, 312e12, 0.5)", "expect": "6 * 7e9 * 2e12 / (1024 * 312e12 * 0.5) / 86400"},
            {"call": "training_days(70e9, 1.4e12, 4096, 312e12, 0.4)", "expect": "6 * 70e9 * 1.4e12 / (4096 * 312e12 * 0.4) / 86400", "hidden": True},
            {"call": "(training_days(1e9, 1e11, 8, 1e15, 0.4), training_days(1e9, 1e11, 16, 1e15, 0.4))", "check": "abs(out[0] / out[1] - 2) < 1e-9", "hidden": True},
        ],
        "answer": r"""$t = 6ND / (G\cdot\text{peak}\cdot\text{MFU})$ seconds, divided by 86400. Example: 7B on 2T tokens is $8.4\times10^{22}$ FLOPs; 1024 A100s (312 TFLOP/s dense BF16) at 50% MFU deliver $1.6\times10^{17}$ FLOP/s, so ~6.1 days (~150k GPU-hours). For comparison, Meta reported ~184k A100 GPU-hours for Llama 2 7B on 2T tokens, i.e. ~40% effective utilization once the omissions below are included.

**What the estimate leaves out**
- Attention FLOPs ($+12 L\,n_{ctx}\,d$ per token, about $+n_{ctx}/(6d)$ relative).
- Recomputation (activation checkpointing adds a forward pass: hardware FLOPs $\approx 8ND$; MFU by definition excludes it).
- Restarts, failures, evals and checkpoints: large runs lose a meaningful fraction of time to interruptions (Llama 3 reported hundreds of unexpected interruptions over 54 days).
- Use the *dense* peak (not the 2:4-sparsity number) and the right precision (FP8 peak is 2x BF16 on H100).""",
    },
    {
        "id": "pt-mfu",
        "type": "code",
        "track": "pretraining",
        "concept": "Compute accounting",
        "title": "Model FLOPs utilization from throughput",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `mfu(n_params, n_layers, d_model, seq_len, tokens_per_sec, n_gpus, peak_flops, include_attn=True)` returning MFU as a fraction.

Model FLOPs per token (PaLM appendix B, training = forward + backward):
$$F = 6N + 12\,L\,d\,T \quad(\text{drop the } 12LdT \text{ term if } \texttt{include\_attn} \text{ is False}),$$
with $N$ params, $L$ layers, $d$ = `d_model` (= heads x head_dim), $T$ = `seq_len`.

$$\mathrm{MFU} = \frac{F\cdot\texttt{tokens\_per\_sec}}{\texttt{n\_gpus}\cdot\texttt{peak\_flops}}$$

**Example**
```
mfu(1e9, 24, 2048, 2048, 1e5, 8, 1e15, include_attn=False)  -> 6e9 * 1e5 / 8e15 = 0.075
```""",
        "starter": "def mfu(n_params, n_layers, d_model, seq_len, tokens_per_sec, n_gpus, peak_flops, include_attn=True):\n    pass\n",
        "solution": r"""def mfu(n_params, n_layers, d_model, seq_len, tokens_per_sec, n_gpus, peak_flops, include_attn=True):
    f = 6.0 * n_params
    if include_attn:
        f += 12.0 * n_layers * d_model * seq_len
    return f * tokens_per_sec / (n_gpus * peak_flops)
""",
        "tests": [
            {"call": "mfu(1e9, 24, 2048, 2048, 1e5, 8, 1e15, include_attn=False)", "expect": "0.075"},
            {"call": "mfu(1e9, 24, 2048, 2048, 1e5, 8, 1e15)", "expect": "(6e9 + 12 * 24 * 2048 * 2048) * 1e5 / 8e15"},
            {"call": "mfu(124e6, 12, 768, 1024, 1.8e5, 1, 312e12)", "expect": "(6 * 124e6 + 12 * 12 * 768 * 1024) * 1.8e5 / 312e12", "hidden": True},
            {"call": "mfu(7e9, 32, 4096, 4096, 3e3, 1, 989e12)", "check": "0.1 < out < 0.2", "hidden": True},
        ],
        "answer": r"""Multiply FLOPs per token by tokens per second and divide by aggregate peak. $O(1)$.

**Why the $12LdT$ term:** per layer per token, $QK^\top$ and $PV$ cost $2\cdot 2\cdot T\cdot d$ forward, and 3x that with backward. It grows with context; at $T = 4096$, $d = 4096$ it adds about $T/(6d) \approx 17\%$ over $6N$. nanoGPT/nanochat use exactly this estimate (and do not halve it for causal masking).

**MFU vs HFU:** hardware FLOPs utilization counts executed FLOPs including activation recomputation, so HFU $\ge$ MFU. MFU is the honest cross-implementation metric because recomputation is overhead, not useful work. Typical large runs reach 35-55% MFU (PaLM 46.2%; Llama 3 405B 38-43% on H100).""",
        "links": [{"label": "PaLM (MFU definition)", "url": "https://arxiv.org/abs/2204.02311"}],
    },
    # ------------------------------------------------------------------ Memory & precision, parallelism (code)
    {
        "id": "pt-zero-memory",
        "type": "code",
        "track": "pretraining",
        "concept": "Memory & precision",
        "title": "Adam mixed-precision memory and ZeRO stages",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Mixed-precision Adam stores per parameter: bf16/fp16 weights (2 B), bf16/fp16 gradients (2 B), and fp32 optimizer state: master weights, Adam $m$, Adam $v$ (4 + 4 + 4 = 12 B). Total 16 B/param.

Implement `zero_bytes_per_gpu(n_params, n_gpus, stage)` returning per-GPU bytes (float) for model states only (no activations) under data parallelism over `n_gpus` ranks:

- stage 0 (plain DDP): everything replicated.
- stage 1: optimizer state (the 12 B) sharded across ranks.
- stage 2: optimizer state and gradients sharded.
- stage 3: optimizer state, gradients and parameters sharded.

**Example**
```
[zero_bytes_per_gpu(7.5e9, 64, s) for s in range(4)]
-> [1.2e11, 3.140625e10, 1.6640625e10, 1.875e9]     # 120 GB, 31.4 GB, 16.6 GB, 1.9 GB
```""",
        "starter": "def zero_bytes_per_gpu(n_params, n_gpus, stage):\n    pass\n",
        "solution": r"""def zero_bytes_per_gpu(n_params, n_gpus, stage):
    P, N = float(n_params), float(n_gpus)
    if stage == 0:
        return 16 * P
    if stage == 1:
        return 2 * P + 2 * P + 12 * P / N
    if stage == 2:
        return 2 * P + (2 + 12) * P / N
    if stage == 3:
        return 16 * P / N
    raise ValueError("stage must be 0-3")
""",
        "tests": [
            {"call": "[zero_bytes_per_gpu(7.5e9, 64, s) for s in range(4)]", "expect": "[1.2e11, 3.140625e10, 1.6640625e10, 1.875e9]"},
            {"call": "zero_bytes_per_gpu(70e9, 8, 3)", "expect": "1.4e11"},
            {"call": "[zero_bytes_per_gpu(1e9, 1, s) for s in range(4)]", "expect": "[1.6e10] * 4", "hidden": True},
            {"call": "zero_bytes_per_gpu(1e9, 4, 2)", "expect": "2e9 + 14e9 / 4", "hidden": True},
        ],
        "answer": r"""ZeRO paper with $\Psi$ params, $K = 12$, $N_d$ ranks: baseline $(2+2+K)\Psi$; $P_{os}$: $4\Psi + K\Psi/N_d$; $P_{os+g}$: $2\Psi + (2+K)\Psi/N_d$; $P_{os+g+p}$: $(2+2+K)\Psi/N_d$. The 7.5B, 64-GPU example is the paper's figure: 120 GB, 31.4 GB, 16.6 GB, 1.9 GB.

**Interview follow-ups**
- Communication: stages 1-2 cost the same as DDP ($\approx 2\Psi$ per step: reduce-scatter grads + all-gather params); stage 3 costs $\approx 3\Psi$ (1.5x) because params are all-gathered in both forward and backward.
- Activations are separate and often dominate at long context; ZeRO-R / activation checkpointing / sequence parallelism handle those.
- Variants: master weights in bf16 with stochastic rounding or Kahan summation, 8-bit Adam states, or Adafactor's factored second moment all cut the 12 B.
- Frameworks: PyTorch FSDP (`FULL_SHARD` is stage 3, `SHARD_GRAD_OP` is stage 2).""",
        "links": [{"label": "ZeRO (Rajbhandari et al.)", "url": "https://arxiv.org/abs/1910.02054"}],
    },
    {
        "id": "pt-activation-memory",
        "type": "code",
        "track": "pretraining",
        "concept": "Memory & precision",
        "title": "Activation memory with and without recomputation",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Use the per-layer activation memory model of Korthikanti et al. (2022) for a GPT layer with 16-bit activations and no parallelism: sequence length $s$, micro-batch $b$, hidden $h$, heads $a$:

$$\text{bytes per layer} = s\,b\,h\left(34 + \frac{5\,a\,s}{h}\right)$$

Implement `activation_bytes(seq_len, micro_batch, hidden, n_heads, n_layers, recompute="none")` returning total bytes (float) over all layers:
- `"none"`: the formula above.
- `"selective"`: recompute the attention core (scores, softmax, dropout, attention over V), which removes the $5as/h$ term: $34\,sbh$ per layer.
- `"full"`: checkpoint only each layer's input: $2\,sbh$ per layer.

**Example**
```
activation_bytes(4, 1, 8, 2, 1)   -> 4*1*8*(34 + 5*2*4/8) = 32 * 39 = 1248.0
```""",
        "starter": "def activation_bytes(seq_len, micro_batch, hidden, n_heads, n_layers, recompute=\"none\"):\n    pass\n",
        "solution": r"""def activation_bytes(seq_len, micro_batch, hidden, n_heads, n_layers, recompute="none"):
    s, b, h, a, L = seq_len, micro_batch, hidden, n_heads, n_layers
    sbh = float(s * b * h)
    if recompute == "full":
        return 2 * sbh * L
    if recompute == "selective":
        return 34 * sbh * L
    return sbh * (34 + 5 * a * s / h) * L
""",
        "tests": [
            {"call": "activation_bytes(4, 1, 8, 2, 1)", "expect": "1248.0"},
            {"call": "activation_bytes(2048, 1, 12288, 96, 96)", "expect": "2048 * 12288 * (34 + 5 * 96 * 2048 / 12288) * 96"},
            {"call": "activation_bytes(2048, 1, 12288, 96, 96, 'selective')", "expect": "34 * 2048 * 12288 * 96", "hidden": True},
            {"call": "activation_bytes(2048, 1, 12288, 96, 96, 'full')", "expect": "2 * 2048 * 12288 * 96", "hidden": True},
            {"call": "activation_bytes(8192, 2, 4096, 32, 32) / activation_bytes(4096, 2, 4096, 32, 32)", "check": "out > 2", "hidden": True},
        ],
        "answer": r"""Direct evaluation. Breakdown of $34sbh + 5as^2b$: attention block $11sbh + 5as^2b$ (Q, K, V inputs, the $as^2$ softmax output and dropout mask, etc.), MLP $19sbh$, two LayerNorms $4sbh$. The $5as^2b$ term is quadratic in sequence length and dominates at long context.

GPT-3-scale example ($s = 2048$, $h = 12288$, $a = 96$, 96 layers, $b = 1$): ~275 GB with no recomputation, ~82 GB selective, ~4.8 GB full. Hence nobody trains without some recomputation.

**Trade-offs:** full recomputation costs one extra forward (~33% more compute: $8N$ vs $6N$ per token). Selective recomputes only the cheap-to-recompute, memory-heavy attention core (FlashAttention does this implicitly). With tensor parallelism $t$ plus sequence parallelism the per-GPU figure becomes $sbh(34/t + 5as/(ht))$. Pipeline stage 1 must hold activations for up to $p$ in-flight micro-batches under 1F1B.""",
        "links": [{"label": "Reducing Activation Recomputation (Korthikanti et al.)", "url": "https://arxiv.org/abs/2205.05198"}],
    },
    {
        "id": "pt-tp-mlp-shards",
        "type": "code",
        "track": "pretraining",
        "concept": "Parallelism",
        "title": "Tensor-parallel MLP: column- then row-parallel shards",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://github.com/stanford-cs336/assignment2-systems",
        "prompt": r"""Megatron-style tensor parallelism for the MLP $y = \mathrm{relu}(xW_1)\,W_2$ with `x` `(B, D)`, `W1` `(D, F)`, `W2` `(F, D)`, split over `n` ranks (`n` divides `F`).

Rank `i` owns the contiguous hidden slice $s_i = [\,iF/n,\ (i+1)F/n\,)$: **columns** $s_i$ of $W_1$ (column-parallel) and the same **rows** $s_i$ of $W_2$ (row-parallel).

Implement `tp_mlp(x, W1, W2, n)` returning `(partials, y)`:
- `partials`: list of `n` arrays `(B, D)`; `partials[i]` $=\mathrm{relu}(x\,W_1[:, s_i])\,W_2[s_i, :]$, what rank `i` computes with no communication.
- `y`: the sum of the partials (the single all-reduce), which must equal the unsharded output.

**Example**
```
x  = [[1, -1]]
W1 = [[1, 0, 2, -1], [0, 1, 1, 1]]
W2 = [[1, 0], [0, 1], [1, 1], [2, -1]]
tp_mlp(x, W1, W2, 2)  ->  partials [[[1, 0]], [[1, 1]]],  y [[2, 1]]
```""",
        "setup": TP_SETUP,
        "starter": "def tp_mlp(x, W1, W2, n):\n    import numpy as np\n    pass\n",
        "solution": r"""def tp_mlp(x, W1, W2, n):
    import numpy as np
    x, W1, W2 = (np.asarray(a, dtype=float) for a in (x, W1, W2))
    w = W1.shape[1] // n
    partials = []
    for i in range(n):
        s = slice(i * w, (i + 1) * w)
        h = np.maximum(x @ W1[:, s], 0.0)      # local: relu is elementwise over hidden units
        partials.append(h @ W2[s, :])          # partial sum over this rank's hidden units
    return partials, sum(partials)             # the all-reduce
""",
        "tests": [
            {"call": "tp_mlp(XE, W1E, W2E, 2)", "expect": "([np.array([[1., 0.]]), np.array([[1., 1.]])], np.array([[2., 1.]]))"},
            {"call": "tp_mlp(XE, W1E, W2E, 1)", "expect": "([np.array([[2., 1.]])], np.array([[2., 1.]]))"},
            {"call": "tp_mlp(XT, W1T, W2T, 4)[1]", "expect": "sum(REF4)", "hidden": True},
            {"call": "tp_mlp(XT, W1T, W2T, 4)[0]", "expect": "REF4", "hidden": True},
            {"call": "tp_mlp(XT, W1T, W2T, 2)[1]", "expect": "np.maximum(XT @ W1T, 0) @ W2T", "hidden": True},
            {"call": "tp_mlp(XT, W1T, W2T, 8)[0][3]", "expect": "np.outer(np.maximum(XT @ W1T[:, 3], 0), W2T[3])", "hidden": True},
        ],
        "answer": r"""Slice, apply the nonlinearity locally, multiply by the matching rows of $W_2$, and sum. Per rank: $2BDF/n$ FLOPs per matmul and $DF/n$ parameters per matrix.

**Why column-then-row:** with $W_1$ split by columns, each rank holds complete pre-activations for its own hidden units, so the elementwise nonlinearity needs no communication. Splitting $W_1$ by rows instead would leave partial sums of the pre-activations, and $\mathrm{relu}(a+b)\ne\mathrm{relu}(a)+\mathrm{relu}(b)$, forcing an all-reduce *before* the activation. Row-parallel $W_2$ then produces partial outputs that sum to $y$, so the whole MLP costs **one all-reduce in forward** (of $B\times D$ activations) and one in backward (for $dx$). Attention is split the same way: heads are column-parallel for $Q,K,V$, and the output projection is row-parallel.

**Costs:** the all-reduce volume scales with $BD$ and does not shrink with $n$, while compute shrinks as $1/n$. So TP becomes communication-bound at small $n$ unless links are fast; that is why TP stays inside an NVLink domain (typically $n\le8$). With sequence parallelism the all-reduce becomes a reduce-scatter plus all-gather, and LayerNorm/dropout work is sharded along the sequence. A GeLU or SwiGLU works the same way: SwiGLU's gate and up projections are both column-parallel.""",
        "links": [{"label": "Megatron-LM", "url": "https://arxiv.org/abs/1909.08053"},
                  {"label": "CS336 assignment 2 (systems)", "url": "https://github.com/stanford-cs336/assignment2-systems"}],
    },
    # ------------------------------------------------------------------ Optimization & stability (code)
    {
        "id": "pt-grad-accum",
        "type": "code",
        "track": "pretraining",
        "concept": "Optimization & stability",
        "title": "Gradient accumulation that matches the full batch",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""A linear model has per-token loss $\ell_i = \tfrac12(x_i\cdot w - y_i)^2$. The global objective is the **mean over all valid tokens in the whole batch**:
$$\mathcal{L}(w) = \frac{1}{N_{valid}}\sum_{\text{valid } i}\ell_i .$$
The batch is split into micro-batches with different numbers of valid (unmasked) tokens.

Implement `accumulate_grad(w, micro_batches)` returning $\nabla_w\mathcal{L}$ `(d,)`, processing one micro-batch at a time.
- `w`: `(d,)`; `micro_batches`: list of `(X, y, mask)` with `X` `(m, d)`, `y` `(m,)`, `mask` `(m,)` bool or 0/1 (1 = valid). A micro-batch may have zero valid tokens.
- The result must equal the full-batch gradient. Averaging per-micro-batch mean gradients is **wrong** when valid counts differ.

**Example**: two micro-batches with 5 and 1 valid tokens: the correct gradient weights each token by $1/6$; averaging the two micro-batch means would weight the lone token by $1/2$.""",
        "starter": "def accumulate_grad(w, micro_batches):\n    import numpy as np\n    pass\n",
        "solution": r"""def accumulate_grad(w, micro_batches):
    import numpy as np
    total = sum(int(np.sum(m)) for _, _, m in micro_batches)   # global valid-token count
    g = np.zeros(len(w))
    for X, y, m in micro_batches:
        r = (X @ w - y) * np.asarray(m, dtype=float)              # masked residuals
        g += X.T @ r                                              # sum of per-token grads
    return g / total
""",
        "setup": r"""def _full_grad(w, mbs):
    X = np.vstack([mb[0] for mb in mbs])
    y = np.concatenate([mb[1] for mb in mbs])
    m = np.concatenate([np.asarray(mb[2]) for mb in mbs]).astype(bool)
    r = X[m] @ w - y[m]
    return X[m].T @ r / m.sum()
_r = np.random.RandomState(23)
WGA = _r.randn(3)
MB_EQ = [(_r.randn(4, 3), _r.randn(4), np.ones(4, dtype=bool)) for _ in range(3)]
MB_UNEQ = [(_r.randn(5, 3), _r.randn(5), np.array([1, 1, 1, 1, 1], dtype=bool)),
           (_r.randn(5, 3), _r.randn(5), np.array([1, 0, 0, 0, 0], dtype=bool)),
           (_r.randn(5, 3), _r.randn(5), np.array([1, 1, 0, 1, 0], dtype=bool))]
MB_EMPTY = MB_UNEQ[:2] + [(_r.randn(4, 3), _r.randn(4), np.zeros(4, dtype=bool))]
MB_INT = [(mb[0], mb[1], mb[2].astype(int)) for mb in MB_UNEQ]
""",
        "tests": [
            {"call": "accumulate_grad(WGA, MB_EQ)", "expect": "_full_grad(WGA, MB_EQ)"},
            {"call": "accumulate_grad(WGA, MB_UNEQ)", "expect": "_full_grad(WGA, MB_UNEQ)"},
            {"call": "accumulate_grad(WGA, MB_UNEQ[:1])", "expect": "_full_grad(WGA, MB_UNEQ[:1])", "hidden": True},
            {"call": "accumulate_grad(WGA, MB_EMPTY)", "expect": "_full_grad(WGA, MB_EMPTY)", "hidden": True},
            {"call": "accumulate_grad(WGA, MB_INT)", "expect": "_full_grad(WGA, MB_UNEQ)", "hidden": True},
        ],
        "answer": r"""Accumulate the **sum** of per-token gradients $\sum_i (x_i\cdot w - y_i)x_i$ over micro-batches and divide once by the global number of valid tokens. In a framework: compute the loss as `sum(token_losses) / N_valid_global` in each micro-batch (count valid tokens for the whole step first), then `backward()` and let gradients add up.

**Why it matters:** the usual recipe `loss = mean_over_microbatch / n_accum` equals the full-batch mean only if every micro-batch has the same number of valid tokens. With padding or packed variable-length data it over-weights tokens in sparse micro-batches. This was the widely discussed 2024 gradient-accumulation bug in HF Transformers trainers: losses with accumulation did not match larger batches.

**Same issue elsewhere:** data parallelism (each rank must normalize by the *global* token count, or all-reduce counts) and sequence packing. With DP + accumulation, the effective batch is micro x accum x ranks. Equivalence holds for the gradient; BatchNorm-style batch statistics would break it, but LLMs use LayerNorm/RMSNorm.""",
    },
    # ------------------------------------------------------------------ Data (code)
    {
        "id": "pt-mixture-temperature",
        "type": "code",
        "track": "pretraining",
        "concept": "Data",
        "title": "Temperature-based data mixture sampling",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `mixture_probs(sizes, tau=1.0)` returning sampling probabilities (NumPy array summing to 1) over datasets of token counts `sizes` (all $> 0$):

$$q_i = \frac{n_i}{\sum_j n_j}, \qquad p_i = \frac{q_i^{1/\tau}}{\sum_j q_j^{1/\tau}}.$$

$\tau = 1$ is proportional sampling; $\tau\to\infty$ approaches uniform; $\tau < 1$ sharpens toward the largest source. Must not underflow for tiny $q_i$ or small $\tau$ (compute in log space).

**Example**
```
mixture_probs([90, 10], tau=2)   -> [0.75, 0.25]       # sqrt(0.9) : sqrt(0.1) = 3 : 1
```""",
        "starter": "def mixture_probs(sizes, tau=1.0):\n    import numpy as np\n    pass\n",
        "solution": r"""def mixture_probs(sizes, tau=1.0):
    import numpy as np
    n = np.asarray(sizes, dtype=float)
    logq = np.log(n) - np.log(n.sum())
    z = logq / tau
    z = z - z.max()
    w = np.exp(z)
    return w / w.sum()
""",
        "tests": [
            {"call": "mixture_probs([90, 10], tau=2)", "expect": "np.array([0.75, 0.25])"},
            {"call": "mixture_probs([90, 10])", "expect": "np.array([0.9, 0.1])"},
            {"call": "mixture_probs([1e12, 1e9, 1e6], tau=1e6)", "expect": "np.ones(3) / 3", "tol": 1e-4, "hidden": True},
            {"call": "mixture_probs([90, 10], tau=0.5)", "expect": "np.array([0.81, 0.01]) / 0.82", "hidden": True},
            {"call": "mixture_probs([1e12, 1.0], tau=0.01)", "check": "np.all(np.isfinite(out)) and abs(out.sum() - 1) < 1e-12 and out[0] == 1.0", "hidden": True},
            {"call": "mixture_probs([1, 1, 2], tau=0.0005)", "expect": "np.array([0., 0., 1.])", "hidden": True},
        ],
        "answer": r"""Normalize, raise to $1/\tau$ (in log space with max subtraction), renormalize. $O(k)$.

**Use:** multilingual and multi-domain pretraining. Proportional sampling starves low-resource languages; uniform over-samples them into many repeated epochs. XLM-R and mT5 use $p\propto q^{\alpha}$ with $\alpha = 0.3$ ($\tau\approx 3.3$).

**Check the epochs:** dataset $i$ is seen $p_i D/n_i$ times for a total budget $D$. Muennighoff et al. 2023 found up to ~4 epochs of repeated data is nearly as good as fresh data, with fast-diminishing value beyond ~16. A good mixture step is to compute $p$, then cap each source's epochs and redistribute the remainder.

Learned alternatives: DoReMi (Group-DRO proxy model), RegMix and data-mixing laws (fit small-model losses as a function of the weights), plus schedule changes (upweight high-quality data during the LR decay).""",
        "links": [{"label": "Scaling Data-Constrained LMs", "url": "https://arxiv.org/abs/2305.16264"}],
    },
    {
        "id": "pt-minhash-jaccard",
        "type": "code",
        "track": "pretraining",
        "concept": "Data",
        "title": "MinHash signatures and Jaccard estimation",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement two functions for near-duplicate detection.

`minhash_signature(items, a, b, p)`:
- `items`: a non-empty set or list of distinct non-negative ints, each $< p$ (e.g. hashed shingles).
- `a`, `b`: int arrays of length `k`; hash function $j$ is $h_j(x) = (a_j x + b_j) \bmod p$ with prime $p < 2^{31}$ and $a_j, b_j < p$.
- Return an int array `(k,)` with entry $j$ equal to $\min_{x\in\text{items}} h_j(x)$. Use exact integer arithmetic (no floats).

`jaccard_estimate(sig1, sig2)`: fraction of positions where two signatures agree (Python float).

**Example**
```
minhash_signature({1, 2, 3}, [1, 2], [0, 5], 7)   -> [1, 0]   # h0: 1,2,3 ; h1: 0,2,4
jaccard_estimate([1, 2, 3, 4], [1, 0, 3, 0])       -> 0.5
```""",
        "starter": "def minhash_signature(items, a, b, p):\n    import numpy as np\n    pass\n\n\ndef jaccard_estimate(sig1, sig2):\n    import numpy as np\n    pass\n",
        "solution": r"""def minhash_signature(items, a, b, p):
    import numpy as np
    x = np.asarray(sorted(items), dtype=np.int64)
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    h = (a[:, None] * x[None, :] + b[:, None]) % p     # a*x < 2^62: fits in int64
    return h.min(axis=1)


def jaccard_estimate(sig1, sig2):
    import numpy as np
    return float(np.mean(np.asarray(sig1) == np.asarray(sig2)))
""",
        "setup": r"""P31 = 2 ** 31 - 1
_r = np.random.RandomState(21)
HA = _r.randint(1, P31, size=1000).astype(np.int64)
HB = _r.randint(0, P31, size=1000).astype(np.int64)
_pool = _r.choice(10 ** 6, 1200, replace=False).tolist()
SET1 = set(_pool[:700])
SET2 = set(_pool[300:1000])
SET3 = set(_pool[1000:])
TRUEJ = len(SET1 & SET2) / len(SET1 | SET2)
""",
        "tests": [
            {"call": "minhash_signature({1, 2, 3}, [1, 2], [0, 5], 7)", "expect": "[1, 0]"},
            {"call": "jaccard_estimate([1, 2, 3, 4], [1, 0, 3, 0])", "expect": "0.5"},
            {"call": "jaccard_estimate(minhash_signature(SET1, HA, HB, P31), minhash_signature(set(SET1), HA, HB, P31))", "expect": "1.0", "hidden": True},
            {"call": "jaccard_estimate(minhash_signature(SET1, HA, HB, P31), minhash_signature(SET2, HA, HB, P31))", "check": "abs(out - TRUEJ) < 0.05", "hidden": True},
            {"call": "jaccard_estimate(minhash_signature(SET1, HA, HB, P31), minhash_signature(SET3, HA, HB, P31))", "check": "out < 0.02", "hidden": True},
            {"call": "minhash_signature({P31 - 2, P31 - 3}, [P31 - 1], [P31 - 1], P31)", "expect": "[1]", "hidden": True},
        ],
        "answer": r"""Broadcast all $k$ hash functions over all items in int64 (`a*x < 2^62`), take the row-wise min; the estimate is the agreement rate. $O(k\,|S|)$.

**Why it works:** for a random permutation of the universe, the minimum over $A\cup B$ is equally likely to be any element of the union, and both sets share that minimum exactly when it lies in $A\cap B$. So $\Pr[\min h(A) = \min h(B)] = |A\cap B|/|A\cup B| = J$. Averaging $k$ independent hashes gives an unbiased estimate with standard deviation $\sqrt{J(1-J)/k}$ (~0.016 for $k = 1000$, $J = 0.5$). Linear hashes mod a prime approximate random permutations well enough in practice.

**Pitfalls:** float arithmetic loses exactness above $2^{53}$ (the last hidden test uses values near $p$); Python's built-in `hash()` of strings is randomized per process, so shingle hashing must use a stable hash. In pipelines (FineWeb, DCLM), documents become word 5-gram shingles, about 100-250 hashes go into LSH bands, and candidate pairs above a Jaccard threshold of about 0.7-0.8 are clustered and deduplicated.""",
    },
    # ------------------------------------------------------------------ Tokenization (concept)
    {
        "id": "pt-tokenizer-algorithms",
        "type": "recall",
        "track": "pretraining",
        "concept": "Tokenization",
        "title": "BPE vs WordPiece vs Unigram LM",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Compare byte-level BPE, WordPiece and Unigram-LM (SentencePiece) tokenizers: how each builds its vocabulary and how it segments text. What does pre-tokenization do, and how do you choose the vocabulary size?""",
        "answer": r"""**Byte-level BPE** (GPT-2 onward): start from the 256 bytes, so there are no unknown tokens. Repeatedly merge the most frequent adjacent pair until the target vocabulary size. Encoding replays merges in rank order. Deterministic.

**WordPiece** (BERT): bottom-up like BPE, but chooses the merge that most increases training-data likelihood, roughly $\mathrm{count}(ab)/(\mathrm{count}(a)\,\mathrm{count}(b))$, which favours pairs whose parts rarely occur apart. Encoding is greedy longest-match-first within a word; continuation pieces are marked `##`.

**Unigram LM** (Kudo 2018, SentencePiece): top-down. Start from a large seed vocabulary, model text as a sequence of independent tokens, fit token probabilities with EM, and repeatedly prune the tokens whose removal reduces likelihood least. Encoding is Viterbi (most probable segmentation). It can *sample* segmentations (subword regularization) for robustness. SentencePiece works on raw text with whitespace as `▁` and byte fallback, which makes it language-agnostic (no space-based word splitting).

**Pre-tokenization:** a regex splits text into chunks (words with a leading space, numbers, punctuation, whitespace runs) so merges never cross those boundaries. Otherwise you get tokens like `dog.` and `dog!`, wasting vocabulary. Digit handling is decided here (split single digits, or groups of up to 3).

**Vocabulary size:** larger $V$ means fewer tokens per byte (more text per context window, fewer FLOPs per document) but a bigger embedding and softmax ($Vd$ params, logit compute) and more rare, under-trained tokens. Multilingual and code coverage push it up: GPT-2 50k, cl100k ~100k, Llama 3 128k, Gemma 256k.""",
        "key_points": [
            "byte-level BPE starts from 256 bytes (no UNK) and greedily merges the most frequent adjacent pair; encoding applies merges in rank order",
            "WordPiece merges by likelihood gain ~ count(ab)/(count(a)count(b)); encodes greedy longest-match with ## continuation pieces",
            "Unigram LM starts from a large vocabulary, fits token probabilities with EM, prunes least useful tokens; Viterbi segmentation; can sample segmentations (subword regularization)",
            "pre-tokenization (regex split on spaces, punctuation, digits) prevents merges across word/category boundaries",
            "vocab size trades sequence length (compression) against embedding/softmax cost and under-trained rare tokens",
        ],
        "links": [{"label": "Kudo 2018 (Unigram / subword regularization)", "url": "https://arxiv.org/abs/1804.10959"}],
    },
    {
        "id": "pt-tokenizer-artifacts",
        "type": "recall",
        "track": "pretraining",
        "concept": "Tokenization",
        "title": "Tokenizer-induced failure modes",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Give concrete ways tokenization causes LLM failure modes: numbers and arithmetic, glitch tokens, multilingual cost, character-level tasks, code and whitespace, prompt boundaries. Propose fixes for each.""",
        "answer": r"""**Numbers:** GPT-2's BPE merges digit strings by frequency, so `1234` and `1235` may split differently (`12|34` vs `123|5`). Place value is inconsistent and arithmetic suffers. Fixes: split every digit (LLaMA, PaLM), or use fixed groups of up to 3 digits (cl100k). Grouping right-to-left, aligned with place value, helps addition further (Singh & Strouse 2024).

**Glitch tokens** (`SolidGoldMagikarp`): strings frequent in the *tokenizer's* training data (e.g. Reddit usernames) but nearly absent from the *model's* training data. Their embeddings stay near initialization and the model behaves erratically when it sees them. Fix: train the tokenizer on the same distribution as the model, and audit for low-norm or untrained embeddings.

**Multilingual fertility:** tokens per word or character vary by up to ~15x across languages (Petrov et al. 2023). Low-resource and non-Latin scripts pay more per request, fit less into the context window, and get worse quality. Fix: larger, balanced vocabularies with temperature-sampled tokenizer training data.

**Character-level tasks:** the model sees token ids, not letters, so spelling, counting letters ("r"s in "strawberry"), reversing and rhyming are hard. Fixes: byte or character models, or tokenization-free architectures (byte-level with patching), or tools.

**Code and whitespace:** early tokenizers spent one token per space of indentation. Fix: whitespace-run tokens.

**Prompt boundaries:** ending a prompt with a trailing space or a partial word forces a non-canonical token split never seen in training. Fix: token healing (back up one token and constrain generation to match the prefix).""",
        "key_points": [
            "inconsistent number chunking hurts arithmetic; fixes: individual digits (LLaMA/PaLM), 3-digit groups (cl100k), right-to-left grouping",
            "glitch tokens (SolidGoldMagikarp): in the vocab from tokenizer data but rare in LM training data, so embeddings are untrained and behaviour is erratic",
            "fertility (tokens per word) is much higher for non-Latin/low-resource languages: higher cost, shorter effective context, worse quality",
            "models see tokens not characters, so spelling and letter counting are hard",
            "whitespace/code inefficiency and prompt-boundary (trailing space / partial token) issues; fix with whitespace tokens and token healing",
        ],
    },
    # ------------------------------------------------------------------ LM objective & eval (concept)
    {
        "id": "pt-bits-per-byte",
        "type": "puzzle",
        "track": "pretraining",
        "concept": "LM objective & eval",
        "title": "Convert loss per token to bits per byte",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""A model scores 2.0 nats/token cross-entropy on a test set. Its tokenizer averages 4.2 UTF-8 bytes per token on that set. What is its loss in **bits per byte**, to 3 decimals? (Then think about why this is the right number to compare across tokenizers.)""",
        "final_answer": "0.687",
        "accept": ["0.687", "0.69"],
        "answer_tol": 0.002,
        "answer": r"""$$\text{BPB} = \frac{L_{tok}}{\ln 2}\cdot\frac{\#\text{tokens}}{\#\text{bytes}} = \frac{2.0}{0.6931\cdot 4.2} = 0.687.$$

**Why BPB:** the quantity that matters is the total code length of the text, $-\log p(\text{text})$. Per-token loss divides it by the token count, which depends on the tokenizer: a tokenizer that splits text into more, smaller tokens gets a lower per-token loss (and lower perplexity) for the same total. Normalizing by bytes (or characters) makes models with different tokenizers comparable. That is why nanochat, The Pile and many scaling studies report BPB, and why "perplexity 10" means nothing without the tokenizer.

Related: bits per character for character-level text; word-level perplexity $= \exp(\text{total nats}/\#\text{words})$.""",
    },
    {
        "id": "pt-contamination",
        "type": "recall",
        "track": "pretraining",
        "concept": "LM objective & eval",
        "title": "Benchmark contamination: detection and mitigation",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""What is benchmark contamination? How do you detect it when you control the pretraining corpus, and when you only have a black-box model? How do you mitigate it?""",
        "answer": r"""**Contamination:** test items, their answers, or close paraphrases appear in the training data, so scores measure memorization rather than capability. Web crawls routinely include benchmark files, GitHub copies, solution blogs and forum posts.

**With corpus access**
- n-gram overlap between each test item and the corpus (GPT-3 used 13-grams), then report scores separately on clean and dirty subsets. If they are close, contamination did not drive the score.
- Weaknesses: thresholds are arbitrary, and n-gram filters miss paraphrased, translated or reformatted copies. Rephrased test sets can inflate scores while passing n-gram decontamination.

**Black box**
- Membership inference: Min-K% Prob (the average log-prob of the least likely tokens is unusually high for seen text).
- Exchangeability tests (Oren et al. 2023): the model prefers the canonical ordering of a benchmark's examples over shuffled orderings.
- Ask the model to complete a held-out portion of a test item verbatim, or guess masked answer options.
- Compare against a fresh, equivalent test set. GSM1k, a freshly written GSM8K-style set, showed accuracy drops of up to 8% (current version of the paper) with systematic overfitting in several model families, and little or none for frontier models.

**Mitigation:** decontaminate training data against all eval sets before training; embed canary strings in benchmarks (BIG-bench) and filter them; keep private held-out sets; use time-based or dynamically refreshed benchmarks with problems published after the training cutoff (LiveCodeBench); report clean-subset numbers. Beware fine-tuning data, which is a common contamination path.""",
        "key_points": [
            "contamination: test items, answers or paraphrases appear in training data, inflating scores through memorization",
            "corpus-side detection: n-gram overlap (GPT-3 used 13-grams), with clean vs contaminated subset reporting",
            "black-box detection: membership inference (Min-K% Prob), canonical-order preference, verbatim completion of test items, drops on fresh equivalent sets (GSM1k)",
            "n-gram filters miss paraphrased or translated contamination",
            "mitigation: decontaminate data, canary strings, private or post-cutoff dynamic benchmarks (LiveCodeBench), report clean-subset results",
        ],
    },
    {
        "id": "pt-emergence-debate",
        "type": "recall",
        "track": "pretraining",
        "concept": "LM objective & eval",
        "title": "Emergent abilities: real or a metric artifact?",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Wei et al. (2022) described "emergent abilities" that appear abruptly with scale. Schaeffer et al. (2023) called them a mirage. Explain both positions with a worked example of how a metric can create a jump, and what remains of the debate.""",
        "answer": r"""**Emergence claim** (Wei et al. 2022): on many BIG-bench tasks, multi-digit arithmetic and others, performance is near random for small models and then rises sharply past a scale threshold. That would make capabilities unpredictable from smaller models.

**Mirage argument** (Schaeffer et al. 2023): sharpness can come from the *metric*, not the model. Suppose per-token accuracy $p(N)$ improves smoothly with scale. Exact match on an $L$-token answer is roughly $p^L$: with $L = 10$, going from $p = 0.5$ to $0.9$ moves exact match from 0.001 to 0.35, which looks like a sudden jump on a log-scale x-axis. Multiple-choice accuracy also thresholds a smooth quantity. Re-scoring the same outputs with continuous metrics (token edit distance, Brier score, log-likelihood of the correct answer) gives smooth, predictable curves. They also note that few model sizes were evaluated, and small test sets give coarse resolution near zero. They could even induce "emergence" in vision models by choosing discontinuous metrics.

**What remains**
- Thresholded metrics are what users experience: an answer is correct or not. So "abrupt usefulness" is real even if the underlying improvement is smooth.
- Some tasks still look sharp under continuous metrics.
- Plotting against pretraining loss instead of parameters predicts many abilities better (Du et al. 2024: abilities appear below a loss threshold).
- The practical lesson: to forecast capabilities, track smooth proxies (log-likelihood on held-out task data) across many scales instead of extrapolating accuracy.""",
        "key_points": [
            "Wei et al. 2022: abilities near random for small models, then sharply above random past a scale threshold",
            "Schaeffer et al. 2023: the sharpness can come from nonlinear or discontinuous metrics (exact match, multiple-choice accuracy) applied to smoothly improving models",
            "example: smooth per-token accuracy p gives exact match ~p^L for an L-token answer, which looks like a jump",
            "continuous metrics (log-likelihood, token edit distance, Brier score) show smooth scaling; sparse model sizes and small test sets exaggerate jumps",
            "counterpoint: thresholded success is what users care about; some tasks stay sharp; ability vs pretraining loss is more predictable",
        ],
        "links": [{"label": "Emergent Abilities (Wei et al.)", "url": "https://arxiv.org/abs/2206.07682"},
                  {"label": "Are Emergent Abilities a Mirage?", "url": "https://arxiv.org/abs/2304.15004"}],
    },
    # ------------------------------------------------------------------ Scaling laws (concept)
    {
        "id": "pt-kaplan-vs-chinchilla",
        "type": "recall",
        "track": "pretraining",
        "concept": "Scaling laws",
        "title": "Kaplan vs Chinchilla scaling laws",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Kaplan et al. (2020) and Hoffmann et al. (2022, Chinchilla) reached different compute-optimal allocations. State both results and explain the methodological reasons for the discrepancy.""",
        "answer": r"""**Kaplan:** $N_{opt}\propto C^{0.73}$, $D_{opt}\propto C^{0.27}$: put most extra compute into parameters and train relatively briefly. This guided GPT-3 (175B on 300B tokens).

**Chinchilla:** $N_{opt}\propto C^{a}$, $D_{opt}\propto C^{b}$ with $a\approx b\approx 0.5$, about 20 tokens per parameter. Three methods (envelope of training curves, IsoFLOP profiles, a parametric fit) and over 400 models from 70M to 16B+ parameters agreed. Chinchilla (70B, 1.4T tokens) beat Gopher (280B, 300B tokens) at the same compute.

**Why they differ**
1. **Learning-rate schedule.** Kaplan used one fixed cosine schedule length for all runs and read losses at intermediate checkpoints to estimate performance at smaller $D$. A checkpoint partway through a long cosine has not decayed its learning rate, so its loss overstates what a run tuned to that $D$ would reach. That under-credits data and biases the fit toward bigger models trained shorter. Chinchilla matched the cosine cycle length to each run's token count (overshooting by more than ~25% hurt).
2. **Parameter counting and scale.** Kaplan counted *non-embedding* parameters and used small models (up to ~1.5B). At small scale, embeddings are a large fraction of parameters and compute, which bends the fitted exponent. Later analyses (Pearce & Song 2024; Porian et al. 2024) attribute much of the gap to this, plus details such as warmup, last-layer compute and tuning of the optimizer at small scale.
3. Chinchilla's larger models reduced curvature effects that small-scale fits extrapolated.

Practical upshot: Chinchilla-optimal is about training compute only. Deployed models are now trained far past it to cut inference cost.""",
        "key_points": [
            "Kaplan: N_opt ~ C^0.73, D_opt ~ C^0.27 (scale params mostly); Chinchilla: both ~ C^0.5, about 20 tokens per parameter",
            "Kaplan used one fixed cosine schedule length and intermediate checkpoints; un-decayed LR overstates loss at small token counts, biasing toward bigger models",
            "Chinchilla matched the cosine cycle length to each run's token budget",
            "Kaplan counted non-embedding parameters at small scale (<= ~1.5B), which also shifts the fitted exponent",
            "evidence: Chinchilla 70B on 1.4T tokens beats Gopher 280B on 300B tokens at equal compute",
        ],
        "links": [{"label": "Kaplan et al. 2020", "url": "https://arxiv.org/abs/2001.08361"},
                  {"label": "Chinchilla", "url": "https://arxiv.org/abs/2203.15556"}],
    },
    {
        "id": "pt-chinchilla-derivation",
        "type": "math",
        "track": "pretraining",
        "concept": "Scaling laws",
        "title": "Derive compute-optimal N and D from L(N, D)",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Assume $L(N,D) = E + \dfrac{A}{N^\alpha} + \dfrac{B}{D^\beta}$ and $C = 6ND$. Derive $N_{opt}(C)$ and $D_{opt}(C)$. With Chinchilla's fit $\alpha = 0.34$, $\beta = 0.28$, what exponents do you get, and what is the intuition for which side gets more budget?""",
        "answer": r"""Substitute $D = C/(6N)$:

$$f(N) = AN^{-\alpha} + B\Big(\frac{C}{6}\Big)^{-\beta}N^{\beta}.$$

Set $f'(N) = 0$:

$$-\alpha AN^{-\alpha-1} + \beta B\Big(\frac{C}{6}\Big)^{-\beta}N^{\beta-1} = 0 \;\Longrightarrow\; \alpha AN^{-\alpha} = \beta BD^{-\beta}.$$

At the optimum the *marginal* returns of the two terms balance, i.e. the reducible losses are in ratio $\frac{A/N^\alpha}{B/D^\beta} = \frac{\beta}{\alpha}$. Solving:

$$N^{\alpha+\beta} = \frac{\alpha A}{\beta B}\Big(\frac{C}{6}\Big)^{\beta} \Rightarrow N_{opt} = G\Big(\frac{C}{6}\Big)^{\frac{\beta}{\alpha+\beta}},\quad D_{opt} = G^{-1}\Big(\frac{C}{6}\Big)^{\frac{\alpha}{\alpha+\beta}},\quad G = \Big(\frac{\alpha A}{\beta B}\Big)^{\frac{1}{\alpha+\beta}}.$$

With $\alpha = 0.34$, $\beta = 0.28$: $a = 0.28/0.62 \approx 0.45$ and $b = 0.34/0.62 \approx 0.55$, matching Chinchilla's third approach (0.46/0.54).

**Intuition:** the exponents are equal (0.5/0.5) only when $\alpha = \beta$. The term that decays *more slowly* is the bottleneck. Here the data term ($\beta < \alpha$) decays more slowly, so data gets the larger share of extra compute. $E$ (irreducible entropy) does not affect the allocation. The fitted constants were $E = 1.69$, $A = 406.4$, $B = 410.7$.

**Caveat:** Besiroglu et al. (2024) re-fit this parametric approach on data recovered from the paper. They found the published estimates inconsistent with Chinchilla's other two methods, a poor fit to that data, and implausibly narrow confidence intervals. Their re-fit agrees with Approaches 1-2 (exponents near 0.5, ~20 tokens/parameter). Quote the derivation, but not the 0.45/0.55 split as settled.""",
        "key_points": [
            "substitute D = C/(6N) and minimize A N^-alpha + B (C/6N)^-beta over N",
            "first-order condition alpha A N^-alpha = beta B D^-beta (marginal returns balance)",
            "N_opt = G (C/6)^(beta/(alpha+beta)), D_opt = G^-1 (C/6)^(alpha/(alpha+beta)), G = (alpha A / beta B)^(1/(alpha+beta))",
            "with alpha=0.34, beta=0.28: N ~ C^0.45, D ~ C^0.55",
            "exponents are 0.5/0.5 only if alpha = beta; the slower-decaying term (data here) gets more of the budget",
        ],
        "links": [{"label": "Chinchilla", "url": "https://arxiv.org/abs/2203.15556"},
                  {"label": "Chinchilla replication (Besiroglu et al.)", "url": "https://arxiv.org/abs/2404.10102"}],
    },
    {
        "id": "pt-chinchilla-loss-puzzle",
        "type": "puzzle",
        "track": "pretraining",
        "concept": "Scaling laws",
        "title": "Gopher vs Chinchilla under the parametric loss fit",
        "difficulty": "medium",
        "priority": 2,
        "source": "https://arxiv.org/abs/2404.10102",
        "prompt": r"""Chinchilla's parametric fit is $L(N,D) = 1.69 + \dfrac{406.4}{N^{0.34}} + \dfrac{410.7}{D^{0.28}}$. At a fixed budget $C = 5.76\times10^{23}$ FLOPs with $C=6ND$, compare a 280B-parameter model (Gopher's size) with a 70B one (Chinchilla's). How much higher, in nats, is the predicted loss of the 280B model? Three decimals.""",
        "final_answer": "0.046",
        "accept": ["0.0465", "0.04645"],
        "answer_tol": 0.002,
        "answer": r"""$D = C/(6N)$: 70B gets $1.371\times10^{12}$ tokens and 280B gets $3.43\times10^{11}$.

- 70B: $406.4/(7\times10^{10})^{0.34} = 0.0835$ and $410.7/(1.371\times10^{12})^{0.28} = 0.1641$, so $L = 1.938$.
- 280B: $406.4/(2.8\times10^{11})^{0.34} = 0.0521$ and $410.7/(3.43\times10^{11})^{0.28} = 0.2420$, so $L = 1.984$.

Gap $\approx$ **0.046 nats**. The bigger model wins on the parameter term but loses more on the data term.

**Caveat worth knowing:** plugging this fit into the compute-optimal formula gives $N_{opt}\approx32$B on $\approx3$T tokens here, about 93 tokens per parameter. That is far from the ~20 tokens/parameter of Chinchilla's other two methods. Besiroglu et al. (2024) re-fit Approach 3 on data recovered from the paper and found the published constants did not fit it and had implausibly narrow confidence intervals; their re-fit agrees with Approaches 1-2. Use the fit for intuition, not for exact allocations.""",
        "links": [{"label": "Chinchilla replication (Besiroglu et al.)", "url": "https://arxiv.org/abs/2404.10102"}],
    },
    {
        "id": "pt-overtraining-inference",
        "type": "recall",
        "track": "pretraining",
        "concept": "Scaling laws",
        "title": "Why train past Chinchilla-optimal?",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Llama 3 8B was trained on ~15T tokens, almost 100x Chinchilla's 20 tokens/parameter. Why is that rational? What objective is being optimized instead, and what limits how far you can push it?""",
        "answer": r"""Chinchilla minimizes **training** compute for a target loss. Deployment cost is different: inference costs about $2N$ FLOPs per generated token, plus memory and latency proportional to $N$ (and KV cache). The total lifetime cost is roughly

$$6ND_{train} + 2N\,D_{inference}.$$

When a model will serve trillions of tokens, a smaller $N$ trained on more tokens reaches the same loss with more training compute but far less inference compute. Loss keeps falling log-linearly in $D$ well past 20 tokens/param; there is no wall at the Chinchilla point, just diminishing returns. Sardana et al. 2023 extend the scaling law with inference demand: for high demand the optimal model is substantially smaller and trained longer. Small models also fit on cheaper hardware and edge devices, and are faster for interactive use. Examples: Llama 1 7B on 1T tokens (~140 tokens/param), Llama 2 on 2T, Llama 3 8B on 15T (~1900).

**Limits**
- Diminishing returns: each doubling of $D$ buys less.
- Data supply: high-quality unique text is finite. Repeating data is nearly free up to ~4 epochs (Muennighoff et al. 2023), and degrades after that.
- Heavily over-trained models are more sensitive to post-training quantization (Kumar et al. 2024, "Scaling Laws for Precision"), eroding some of the inference savings.
- At fixed small $N$, capacity limits knowledge storage, so some tasks need size, not tokens.
- Distillation from a larger teacher is the complementary route to strong small models.""",
        "key_points": [
            "Chinchilla minimizes training compute for a target loss and ignores inference cost",
            "inference cost scales with N (about 2N FLOPs per token, plus memory/latency), so lifetime cost ~ 6N D_train + 2N D_inference",
            "over-training a smaller model reaches the same loss with more training but much cheaper serving; loss keeps improving with D (Llama 3 8B: ~15T tokens, ~1900 tokens/param)",
            "Sardana et al. 2023: with high inference demand the optimal model is smaller and trained longer than Chinchilla",
            "limits: diminishing returns, finite unique data (repetition fine up to ~4 epochs), greater quantization sensitivity of over-trained models",
        ],
        "links": [{"label": "Beyond Chinchilla-Optimal (Sardana et al.)", "url": "https://arxiv.org/abs/2401.00448"}],
    },
    {
        "id": "pt-critical-batch-size",
        "type": "recall",
        "track": "pretraining",
        "concept": "Scaling laws",
        "title": "Batch size and learning rate at scale: critical batch and hyperparameter laws",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""You are scaling a pretraining run 100x in compute. How do you choose the global batch size and the peak learning rate? Cover the critical batch size (what sets it in pretraining and how it changes during a run), hyperparameter scaling laws fitted on small runs, and how the batch size constrains the parallel layout. (The general LR-batch rules and the noise-scale definition are in the dl track.)""",
        "answer": r"""**Critical batch size.** Below $B_{crit}$, doubling the batch roughly halves the steps to a target loss, so it is free speed. Above it, extra examples per step are wasted compute. The gradient noise scale $\mathrm{tr}(\Sigma)/|G|^2$ predicts it (McCandlish et al. 2018). In pretraining:
- **It grows as the loss falls.** Kaplan et al. fit $B_{crit}$ as a power law in the loss. Hence batch ramps: GPT-3 grew its batch from 32k tokens to the full size over the first 4-12B tokens.
- **It scales mainly with data, not model size.** Zhang et al. (2024; 85M-1.2B models on C4) found the critical batch size depends mostly on the training-data size, with support from infinite-width and least-squares theory. Longer runs can use bigger batches; bigger models alone do not buy that.

**Hyperparameter scaling laws.** DeepSeek LLM grid-searched batch size and LR at small compute ($10^{17}$-$2\times10^{19}$ FLOPs) and fitted power laws in compute: $B_{opt}\propto C^{0.327}$ (grows) and $\eta_{opt}\propto C^{-0.125}$ (shrinks). They validated the fit at $10^{20}$ and used it for their 7B and 67B models. Near-optimal settings form a broad band, so the fit only needs to land inside it. Width transfer of the LR is the job of $\mu$P (dl track). Duration, batch size and data still need their own rules.

**Recipe:** fit $B_{opt}(C)$ and $\eta_{opt}(C)$, or tune on $\mu$P proxies. Ramp the batch early, warm up the LR, and re-tune the LR whenever the batch changes: roughly square-root scaling for Adam below $B_{crit}$.

**Why it matters for systems:** the global batch is micro-batch x accumulation x data-parallel degree, and every data-parallel rank needs enough tokens per step to hide its gradient all-reduce. Once the critical batch caps the global batch, adding GPUs requires tensor, pipeline or context parallelism instead. That cap is what forces 3D layouts on large clusters.""",
        "key_points": [
            "below B_crit doubling the batch halves steps; above it compute is wasted; predicted by the gradient noise scale (McCandlish et al. 2018)",
            "B_crit grows as loss falls (Kaplan: power law in loss), motivating batch ramps (GPT-3: 32k tokens up to full batch over the first 4-12B tokens)",
            "Zhang et al. 2024: critical batch size scales mainly with data size (training duration), not model size",
            "hyperparameter scaling laws: DeepSeek LLM fitted B_opt ~ C^0.327 and lr_opt ~ C^-0.125 on small runs; near-optimal region is broad",
            "global batch is capped by B_crit, which limits data-parallel degree and forces tensor/pipeline/context parallelism at scale",
        ],
        "links": [{"label": "How does critical batch size scale? (Zhang et al.)", "url": "https://arxiv.org/abs/2410.21676"},
                  {"label": "DeepSeek LLM (hyperparameter scaling)", "url": "https://arxiv.org/abs/2401.02954"},
                  {"label": "An Empirical Model of Large-Batch Training", "url": "https://arxiv.org/abs/1812.06162"}],
    },
    # ------------------------------------------------------------------ Compute accounting (concept)
    {
        "id": "pt-6nd-derivation",
        "type": "math",
        "track": "pretraining",
        "concept": "Compute accounting",
        "title": "Derive C ≈ 6ND",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Derive the training-compute estimate $C\approx 6ND$. Where do the 2 and the 4 come from, what does it leave out, and when does the omission matter?""",
        "answer": r"""Take a dense layer $Y = XW$, $W\in\mathbb{R}^{a\times b}$, applied to one token ($x\in\mathbb{R}^{1\times a}$).

- **Forward:** each weight is used in one multiply and one add: $2ab$ FLOPs, i.e. **2 FLOPs per parameter per token**.
- **Backward:** the gradient w.r.t. the input, $\partial L/\partial x = (\partial L/\partial y)W^\top$, costs $2ab$; the gradient w.r.t. the weights, $\partial L/\partial W = x^\top(\partial L/\partial y)$, costs another $2ab$. That is **4 FLOPs per parameter per token**.

Total 6 FLOPs per parameter per token, so $C\approx 6ND$. (Inference is $\approx 2N$ per token.)

**Left out**
- Attention score and value products, which depend on context rather than parameters: $4\,n_{ctx}d$ forward per token per layer, $12\,L\,n_{ctx}\,d$ with backward. Relative to $6N\approx 72Ld^2$ that is a fraction $n_{ctx}/(6d)$: ~4% for $n_{ctx} = 2048$, $d = 8192$, but significant for long-context training with small $d$.
- Elementwise work (norms, activations, softmax, optimizer update): small in FLOPs but memory-bound, so it costs real time.
- Recomputation for activation checkpointing (one extra forward: $8N$ hardware FLOPs per token).
- Embedding lookups (no FLOPs) vs the LM head (a real $Vd$ matmul, which should be counted in $N$).

Kaplan used non-embedding $N$; Chinchilla included embeddings, one of the small reasons their numbers differ.""",
        "key_points": [
            "forward: each weight does one multiply-add per token, 2 FLOPs per parameter per token",
            "backward: gradient w.r.t. inputs (2N) plus gradient w.r.t. weights (2N) = 4N",
            "total 6N per token, so C ~ 6ND (inference ~ 2N per token)",
            "omits attention QK^T/PV FLOPs (~12 L n_ctx d per token), elementwise ops, optimizer, and recomputation (+2N)",
            "attention term relative size ~ n_ctx/(6d): negligible at short context, significant at long context",
        ],
    },
    {
        "id": "pt-mfu-hfu",
        "type": "recall",
        "track": "pretraining",
        "concept": "Compute accounting",
        "title": "MFU vs HFU, and where utilization goes",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Define MFU and HFU. What MFU do large training runs achieve, where does the rest go, and what are the main levers to raise it?""",
        "answer": r"""**MFU** (model FLOPs utilization, PaLM): $\frac{\text{model FLOPs/token}\times\text{tokens/s}}{\#\text{devices}\times\text{peak FLOP/s}}$, with model FLOPs $\approx 6N + 12L\,n_{ctx}\,d$ per token. It counts only the FLOPs the model mathematically needs, so it is comparable across implementations.

**HFU** (hardware FLOPs utilization) counts FLOPs actually executed, including activation recomputation. So HFU $\ge$ MFU, and HFU can be inflated by recomputing more. PaLM 540B: 46.2% MFU, 57.8% HFU on TPU v4. Llama 3 405B: 38-43% MFU on H100 (BF16). GPT-3-era V100 training was around 20-30%.

**Where the rest goes**
- Communication not overlapped with compute (TP all-reduces, FSDP all-gathers, DP gradient reduction, MoE all-to-all).
- Pipeline bubbles.
- Memory-bound kernels (norms, softmax, activations, rotary, optimizer) running far below peak FLOP/s.
- Small or skinny matmuls with poor tile utilization; kernel launch overhead.
- Data loading, checkpointing, stragglers, failures and restarts.

**Levers**
- Fused kernels (FlashAttention, fused norm/activation/cross-entropy) and `torch.compile`.
- Larger micro-batches and sequence lengths to raise arithmetic intensity.
- Keep TP inside NVLink domains, minimize the PP degree, and use interleaved schedules.
- Overlap communication with compute (FSDP prefetch, async TP).
- FP8 matmuls. Note that MFU should then be quoted against the FP8 peak, or stated explicitly.""",
        "key_points": [
            "MFU = (model FLOPs per token x tokens/s) / (devices x peak FLOP/s), with model FLOPs ~ 6N + 12 L n_ctx d (PaLM)",
            "HFU counts executed FLOPs including recomputation, so HFU >= MFU; MFU is the implementation-independent metric",
            "typical large runs: ~40-55% MFU (PaLM 46.2%; Llama 3 405B 38-43% on H100)",
            "losses: un-overlapped communication, pipeline bubbles, memory-bound elementwise kernels, small matmuls, data loading and failures",
            "levers: fused kernels (FlashAttention), larger micro-batches, TP within NVLink, comm/compute overlap, FP8",
        ],
    },
    # ------------------------------------------------------------------ Parallelism and precision (concept)
    {
        "id": "pt-3d-parallelism",
        "type": "recall",
        "track": "pretraining",
        "concept": "Parallelism",
        "title": "Data, tensor, pipeline and sequence parallelism",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Explain data, tensor, pipeline and sequence/context parallelism for LLM training: what each splits, what it communicates, its main cost, and how they are combined on a GPU cluster.""",
        "answer": r"""**Data parallelism (DP):** replicate the model, split the batch, and all-reduce gradients each step. Scales until per-rank batch or memory runs out. ZeRO/FSDP shards optimizer state, gradients and parameters across DP ranks (all-gather params just in time, reduce-scatter grads) to remove the replication memory.

**Tensor parallelism (TP, Megatron):** split each layer's matmuls across $t$ GPUs. MLP: first matrix column-parallel, second row-parallel, so the GeLU is local and one all-reduce follows. Attention: split by heads, then the output projection is row-parallel. That is 2 all-reduces per layer in forward and 2 in backward, on the critical path, so TP needs NVLink bandwidth and stays within a node (typically $t\le 8$). It also reduces per-GPU activation and weight memory.

**Pipeline parallelism (PP):** split layers into $p$ stages and stream micro-batches through them. Only point-to-point activation transfers between stages, so it works across nodes. Cost: a bubble fraction $(p-1)/(m+p-1)$ for $m$ micro-batches. 1F1B bounds in-flight activations; interleaved virtual stages cut the bubble; zero-bubble schedules split the backward pass.

**Sequence parallelism (SP, Megatron):** in the TP region, LayerNorm and dropout activations are replicated; SP shards them along the sequence, replacing each all-reduce with a reduce-scatter plus all-gather (same volume) and cutting activation memory by $t$. **Context parallelism / ring attention** shards the sequence itself across GPUs for attention, passing K/V blocks around a ring, for very long contexts.

**Expert parallelism:** MoE experts on different GPUs, with all-to-all token dispatch.

**Layout:** TP (and SP) inside a node, PP across nodes, DP/FSDP outermost over replicas; world size = DP x TP x PP (x CP x EP). Choose the smallest TP/PP that fits memory, because both reduce efficiency.""",
        "key_points": [
            "DP: replicate the model, split the batch, all-reduce gradients; ZeRO/FSDP shards optimizer state, grads and params across DP ranks",
            "TP (Megatron): split matmuls within a layer (column- then row-parallel), 2 all-reduces per layer in forward; needs NVLink so stays inside a node",
            "PP: split layers into stages with micro-batches; bubble (p-1)/(m+p-1); 1F1B/interleaved schedules; only point-to-point comm, so it spans nodes",
            "SP shards LayerNorm/dropout activations along the sequence in TP regions; context parallelism / ring attention shards the sequence for attention",
            "typical layout: TP inside node, PP across nodes, DP/FSDP outermost; expert parallelism (all-to-all) for MoE",
        ],
        "links": [{"label": "Megatron-LM", "url": "https://arxiv.org/abs/1909.08053"},
                  {"label": "Efficient Large-Scale Training (PTD-P)", "url": "https://arxiv.org/abs/2104.04473"}],
    },
    {
        "id": "pt-pipeline-bubble",
        "type": "math",
        "track": "pretraining",
        "concept": "Parallelism",
        "title": "Pipeline bubble fraction",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""A pipeline with $p = 8$ stages processes $m = 32$ micro-batches per step (GPipe or 1F1B schedule). Each stage takes $t_f$ forward and $t_b$ backward per micro-batch. Derive the bubble overhead. What does an interleaved schedule with $v = 2$ model chunks per device give? Why not simply make $m$ huge?""",
        "answer": r"""Each device does useful work $m(t_f + t_b)$. Filling and draining the pipeline adds $(p-1)$ forward slots and $(p-1)$ backward slots of idle time per device, so a step takes

$$(m + p - 1)(t_f + t_b).$$

**Bubble fraction of total time:** $\frac{p-1}{m+p-1} = \frac{7}{39}\approx 17.9\%$. Relative to ideal compute (Megatron's convention): $\frac{p-1}{m} = \frac{7}{32}\approx 21.9\%$.

**1F1B** has the same bubble as GPipe but alternates forward and backward after warmup, so each stage holds activations for at most about $p$ in-flight micro-batches instead of $m$, a large memory saving.

**Interleaved 1F1B** (Megatron): each device holds $v$ non-contiguous chunks of layers, which shrinks each pipeline "slot". Bubble relative to ideal: $\frac{p-1}{v\,m} = \frac{7}{64}\approx 10.9\%$, at the cost of $v\times$ more point-to-point communication.

**Why not huge $m$:** the global batch is micro-batch x $m$ x DP degree, and it is capped by the critical batch size: beyond that, optimization efficiency drops. Shrinking the micro-batch to raise $m$ lowers per-kernel efficiency (skinny matmuls). So $p$ is kept as small as memory allows. Zero-bubble schedules split backward into input-gradient and weight-gradient parts and use the deferrable weight-gradient work to fill bubbles.""",
        "key_points": [
            "fill/drain adds (p-1)(t_f + t_b) idle time per device; a step takes (m + p - 1)(t_f + t_b)",
            "bubble fraction (p-1)/(m+p-1) = 7/39 ~ 18% (or (p-1)/m ~ 22% relative to ideal compute)",
            "1F1B has the same bubble as GPipe but keeps only ~p micro-batches of activations in flight",
            "interleaving with v chunks per device cuts the bubble to (p-1)/(v m) ~ 11% at the cost of more communication",
            "m is limited by the global batch size (critical batch) and micro-batch efficiency",
        ],
        "links": [{"label": "GPipe", "url": "https://arxiv.org/abs/1811.06965"},
                  {"label": "Efficient Large-Scale Training (PTD-P)", "url": "https://arxiv.org/abs/2104.04473"}],
    },
    {
        "id": "pt-comm-bound-dp-tp",
        "type": "math",
        "track": "pretraining",
        "concept": "Parallelism",
        "title": "When do data and tensor parallelism become communication-bound?",
        "difficulty": "hard",
        "priority": 3,
        "source": "https://github.com/stanford-cs336/assignment2-systems",
        "prompt": r"""$N$ devices in a ring; each has compute $C$ FLOP/s and egress bandwidth $W$ bytes/s, and communication overlaps with compute. Model one MLP layer: $x$ is $(B, D)$, $W_1$ is $(D, F)$, $W_2$ is $(F, D)$, everything in bf16 (2 bytes); count only matmuls ($2mnk$ FLOPs).

(a) Derive the time of a ring all-gather, a ring reduce-scatter and a ring all-reduce of an $S$-byte tensor.
(b) **Data parallelism:** compare per-device backward compute with the gradient all-reduce time. When is training compute-bound?
(c) **Tensor parallelism** ($W_1$ column-, $W_2$ row-parallel): compare forward compute with the activation all-reduce. What limits $N$?
(d) Plug in an H100 ($C\approx10^{15}$ FLOP/s bf16; $W\approx450$ GB/s over NVLink, $\approx50$ GB/s over 400 Gb/s InfiniBand).""",
        "answer": r"""**(a)** Split the tensor into $N$ chunks of $S/N$ bytes. A ring all-gather takes $N-1$ steps, and in each step every device forwards one chunk to its neighbour: $\frac{N-1}{N}\frac{S}{W}$. A reduce-scatter is the same pattern with an add before forwarding, so the same time. All-reduce = reduce-scatter + all-gather $=2\frac{N-1}{N}\frac{S}{W}\approx\frac{2S}{W}$. This is bandwidth-optimal and almost independent of $N$ (latency terms ignored).

**(b) DP.** Per device the batch is $B/N$. Backward runs two matmuls per weight matrix ($dX$ and $dW$), each $2\frac BN DF$, so $8BDF/N$ FLOPs. The gradients are $2DF$ values $=4DF$ bytes, so the all-reduce takes $\approx 2\frac{N-1}{N}\cdot\frac{4DF}{W}$. Compute-bound iff
$$\frac{8BDF}{NC}\ \ge\ \frac{8(N-1)DF}{NW}\iff \frac{B}{N-1}\ \gtrsim\ \frac{C}{W}.$$
$D$ and $F$ cancel: **each device needs at least $C/W$ tokens per step.** FSDP gives the same condition: its forward all-gather of $4DF$ bytes is set against $4BDF/N$ forward FLOPs.

**(c) TP.** Each device computes $4BDF/N$ forward FLOPs. The all-reduce of $y$ moves $2BD$ bytes: $\approx2\frac{N-1}{N}\frac{2BD}{W}$. Compute-bound iff
$$\frac{4BDF}{NC}\ge\frac{4(N-1)BD}{NW}\iff N-1\ \lesssim\ \frac{F\,W}{C}.$$
The batch cancels: **TP degree is capped by the layer width** relative to $C/W$.

**(d)** NVLink: $C/W\approx2{,}200$. InfiniBand: $\approx20{,}000$. DP over IB therefore needs about 20k tokens per GPU per step, so the global batch grows with the GPU count until it hits the critical batch size. TP with $F=32{,}768$ allows $N\lesssim15$ on NVLink but only about 2 over IB. That is why TP stays inside a node, DP/FSDP spans nodes, and pipeline or 2D sharding is added when the batch cap binds.""",
        "key_points": [
            "ring all-gather and reduce-scatter each take (N-1)/N * S/W; all-reduce = both = 2(N-1)/N * S/W, nearly independent of N",
            "DP: backward compute 8BDF/N FLOPs vs gradient all-reduce ~2*4DF/W; compute-bound iff per-device batch B/N >~ C/W tokens (D and F cancel)",
            "FSDP has the same per-device batch condition (weight all-gathers vs matmul FLOPs)",
            "TP (column then row): forward 4BDF/N FLOPs vs all-reduce of 2BD bytes; compute-bound iff N-1 <~ F*W/C, independent of batch",
            "H100 numbers: C/W ~2,200 on NVLink, ~20,000 on 50 GB/s IB, so TP stays inside a node and DP batch is capped by the critical batch size",
        ],
        "links": [{"label": "CS336 assignment 2 (systems)", "url": "https://github.com/stanford-cs336/assignment2-systems"}],
    },
    {
        "id": "pt-mixed-precision",
        "type": "recall",
        "track": "pretraining",
        "concept": "Memory & precision",
        "title": "Mixed-precision training: fp16, bf16, fp8",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""How does mixed-precision training work? Compare fp16 and bf16 (why fp16 needs loss scaling), explain why fp32 master weights are kept, which operations stay in fp32, and what FP8 training adds.""",
        "answer": r"""**Formats:** fp16 has 5 exponent bits and 10 mantissa bits: max 65504, smallest normal about $6\times10^{-5}$. bf16 has 8 exponent bits (the same range as fp32) and 7 mantissa bits (relative spacing $2^{-7}\approx 0.8\%$).

**Loss scaling (fp16):** many gradient values fall below fp16's range and flush to zero. Multiply the loss by $S$ (e.g. $2^{16}$) before backward, unscale the gradients in fp32, and skip the step and lower $S$ on overflow (dynamic loss scaling, Micikevicius et al. 2018). bf16 has fp32's range, so no scaling is needed. That is why bf16 became the default on A100/TPU and why fp16 runs show more overflow-related instabilities.

**fp32 master weights:** an update is often about $10^{-4}$ to $10^{-3}$ of a weight's magnitude, smaller than bf16's spacing, so $w + \Delta w$ rounds back to $w$ and training stalls. Keep fp32 master weights and fp32 Adam moments, do the update in fp32, and cast to bf16 for the forward and backward. Per parameter: 2 (bf16 weights) + 2 (grads) + 4 + 4 + 4 (master, $m$, $v$) = 16 bytes.

**What stays fp32:** matmul *accumulation* (tensor cores accumulate in fp32), reductions such as softmax normalizers, LayerNorm/RMSNorm statistics, the log-sum-exp and loss, and often the router and the final logits.

**FP8:** E4M3 (more precision) and E5M2 (more range, traditionally for gradients). The range is so narrow that tensors need scaling factors: per-tensor delayed scaling (NVIDIA Transformer Engine), or fine-grained per-tile/per-block scaling. DeepSeek-V3 used 1x128 activation tiles and 128x128 weight blocks, E4M3 throughout, with higher-precision accumulation. This doubles matmul throughput on H100 versus bf16; sensitive ops stay in bf16/fp32.""",
        "key_points": [
            "fp16: 5 exponent / 10 mantissa bits, small range, so gradients underflow and need (dynamic) loss scaling; bf16: 8 exponent bits (fp32 range), 7 mantissa bits, no loss scaling",
            "fp32 master weights and Adam states, because small updates (~1e-4 relative) round to zero in bf16",
            "matmuls run in bf16 with fp32 accumulation; softmax, norm statistics, log-sum-exp/loss stay in fp32",
            "memory: 2 + 2 + 4 + 4 + 4 = 16 bytes per parameter",
            "FP8 (E4M3/E5M2) needs scaling factors: per-tensor delayed scaling or fine-grained tile/block scaling (DeepSeek-V3)",
        ],
        "links": [{"label": "Mixed Precision Training", "url": "https://arxiv.org/abs/1710.03740"}],
    },
    {
        "id": "pt-zero-fsdp-comm",
        "type": "recall",
        "track": "pretraining",
        "concept": "Parallelism",
        "title": "FSDP / ZeRO-3: what moves when",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Walk through one training step of FSDP (ZeRO-3): what is all-gathered or reduce-scattered, and when? Compare its communication volume with DDP and ZeRO-1/2, and name the knobs that make it efficient.""",
        "answer": r"""Each of the $N$ ranks permanently holds a $1/N$ shard of the parameters, gradients and optimizer state of every FSDP unit (typically one transformer block).

**Forward:** before running unit $i$, all-gather its full parameters from all ranks, compute, then free the non-owned shards.

**Backward:** all-gather unit $i$'s parameters again (they were freed), compute activation and weight gradients, then **reduce-scatter** the weight gradients so each rank receives the summed gradient for the shard it owns. Free the full gradients.

**Optimizer step:** purely local: each rank updates its fp32 shard (master weights, Adam $m$, $v$). There is no extra communication, because the next forward all-gathers the updated parameters.

**Volume per step**, for $\Psi$ parameters:
- DDP: all-reduce $\approx$ reduce-scatter + all-gather $= 2\Psi$.
- ZeRO-1/2: reduce-scatter gradients + all-gather updated parameters $= 2\Psi$, the same as DDP.
- ZeRO-3/FSDP: two all-gathers (forward and backward) + one reduce-scatter $= 3\Psi$, i.e. **1.5x DDP**, in exchange for $16\Psi/N$ memory.

**Efficiency knobs**
- Prefetch the next unit's all-gather during the current unit's compute (forward and backward prefetch), so communication hides behind compute.
- Wrapping granularity: bigger units mean fewer, larger collectives but higher peak memory.
- Rate-limit in-flight all-gathers to cap memory.
- `reshard_after_forward=False` (ZeRO-2-like) keeps parameters gathered between forward and backward, saving one all-gather for memory.
- Hybrid sharding (HSDP): shard within a node, replicate across nodes, so the heavy all-gathers stay on NVLink and only gradient all-reduce crosses the network.
- Communicate in bf16; quantized collectives (ZeRO++).""",
        "key_points": [
            "each rank stores 1/N of params, grads and optimizer state; the optimizer step is local to the shard",
            "forward: all-gather each unit's params just in time, then free; backward: all-gather again, compute, reduce-scatter grads to their owners",
            "volume: DDP and ZeRO-1/2 ~ 2 Psi per step; ZeRO-3 ~ 3 Psi (1.5x DDP)",
            "overlap by prefetching the next unit's all-gather; reshard_after_forward=False trades memory for one fewer all-gather",
            "hybrid sharding (shard within node, replicate across nodes) keeps heavy collectives on fast links",
        ],
        "links": [{"label": "ZeRO (Rajbhandari et al.)", "url": "https://arxiv.org/abs/1910.02054"}],
    },
    # ------------------------------------------------------------------ Optimization & stability (concept)
    {
        "id": "pt-loss-spikes",
        "type": "recall",
        "track": "pretraining",
        "concept": "Optimization & stability",
        "title": "Loss spikes and stability fixes",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""A large pretraining run shows recurring loss spikes and occasionally diverges. List the known mechanisms behind such instabilities and the fixes for each, including the operational response when a spike happens.""",
        "answer": r"""**1. Attention-logit growth.** $\|W_Q\|,\|W_K\|$ grow, logits blow up, attention becomes near one-hot (entropy collapse) and gradients spike. Fix: **QK-norm** (LayerNorm/RMSNorm on $q$ and $k$), or logit soft-capping. Wortsman et al. 2023 reproduce this in small models at high LR, and QK-norm removes it.

**2. Output-logit divergence.** Final logits drift, so the softmax normalizer $Z$ grows. Fix: **z-loss** $10^{-4}\cdot\log^2 Z$ (PaLM), or soft-capping the final logits.

**3. Adam dynamics.** When some parameters receive tiny gradients for many steps, $v$ decays toward zero; a sudden larger gradient then produces an update of magnitude $\sim\eta\,g/\sqrt{v}$, far larger than normal. Fixes: a **lower $\beta_2$** (0.95 instead of 0.999) so $v$ tracks changes faster, **gradient clipping** (global norm 1.0), and LR warmup so early updates stay small. An $\epsilon$ that is too large relative to the gradient RMS has the opposite problem: it damps updates at scale.

**4. LR and precision.** A peak LR too high for the scale, no or too-short warmup, fp16 overflow. Fixes: warmup, a lower peak LR (or μP-transferred LR), bf16.

**5. Embedding and normalization issues.** Fixes: shrinking the embedding gradient (GLM-130B scales it by 0.1), embedding LayerNorm, no weight decay on gains/embeddings, normalized sublayer outputs (OLMo 2), removing biases.

**Operational response** (PaLM): restart from a checkpoint ~100 steps before the spike and **skip** the ~200-500 data batches seen around it. Spikes often recur with the same data and model state, but not with different batches. Monitor gradient norm, update/parameter-norm ratios, attention-logit maxima and per-layer activation norms to catch problems early.""",
        "key_points": [
            "attention logit growth gives entropy collapse; fix with QK-norm (or soft-capping)",
            "output logit divergence / softmax normalizer drift; fix with z-loss (~1e-4 * log^2 Z, PaLM)",
            "Adam: a large gradient after a long run of tiny ones gives huge updates when v is stale; lower beta2 (0.95), gradient clipping (norm 1.0)",
            "learning-rate warmup and a lower peak LR; bf16 instead of fp16; embedding-gradient shrink / embedding norm",
            "operational: rewind to a checkpoint before the spike and skip the offending data batches (PaLM); monitor grad and update norms",
        ],
        "links": [{"label": "Small-scale proxies for large-scale instabilities", "url": "https://arxiv.org/abs/2309.14322"}],
    },
    {
        "id": "pt-wsd-annealing",
        "type": "intuition",
        "track": "pretraining",
        "concept": "Data",
        "title": "Invent mid-training: data annealing in the LR decay",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""A WSD or cosine run ends with a short learning-rate decay in which the loss drops sharply and the final model takes shape (the schedule itself is covered in the dl track). Propose how to exploit that final phase for **data**. How could the same trick measure the value of a small candidate dataset far more cheaply than a scaling-law study? What can go wrong?""",
        "answer": r"""**Idea: anneal on your best data.** During the decay the model consolidates whatever it is currently seeing; at low LR, recent data shapes the final weights most. So switch the mixture at the start of the decay: upsample curated math, code, textbook-quality and instruction-like text, and long-context documents. Llama 3 annealed on a mix that upsampled very high-quality sources over the final tokens, then averaged checkpoints from the annealing phase. It reported +24.0% on GSM8k and +6.4% on MATH validation for the 8B model, but negligible gains for 405B. MiniCPM and OLMo 2 ("mid-training", the Dolmino mix) use the same pattern. With WSD the decay branches off a stable checkpoint, so you can try several annealing mixes cheaply.

**Measuring a dataset's value:** take a partially trained checkpoint, anneal it to zero LR on a mix that gives the candidate dataset a large share, and compare downstream evaluations with a control anneal on the default mix. Llama 3 annealed a 50%-trained 8B model over 40B tokens with 30% weight on the new dataset. That costs a small fraction of a pretraining run and is more efficient than scaling-law experiments for every small source.

**What can go wrong**
- **Benchmark leakage:** annealing on benchmark-like or benchmark-derived data inflates scores. Llama 3 kept benchmark training sets out of its annealing data. Decontaminate and judge on held-out evaluations.
- **Narrowing:** a tiny, heavily repeated annealing set can overfit or degrade general ability. Keep a share of the default mix.
- **Scale dependence:** gains measured on small models may vanish at large scale (Llama 3's 405B result).
- **Order effects:** data seen only in the decay is learned differently from data spread through training, so annealing results rank datasets but do not exactly predict their value as pretraining data.""",
        "key_points": [
            "the final LR decay disproportionately shapes the model, so switch the mixture there to upsample the highest-quality data (math, code, curated, long-context)",
            "Llama 3 annealed on upsampled high-quality sources and averaged checkpoints; big GSM8k/MATH gains at 8B, negligible at 405B; also called mid-training (OLMo 2, MiniCPM)",
            "cheap data valuation: anneal a partially trained checkpoint with the candidate data at a large share (Llama 3: 50%-trained 8B, 40B tokens, 30% weight) vs a control anneal",
            "risks: benchmark leakage via benchmark-like annealing data (decontaminate, held-out evals), overfitting a small repeated set, gains that vanish at scale",
        ],
        "links": [{"label": "Llama 3 (annealing data)", "url": "https://arxiv.org/abs/2407.21783"},
                  {"label": "MiniCPM (WSD)", "url": "https://arxiv.org/abs/2404.06395"},
                  {"label": "Hägele et al. 2024", "url": "https://arxiv.org/abs/2405.18392"}],
    },
    # ------------------------------------------------------------------ Data (concept)
    {
        "id": "pt-data-quality-dedup",
        "type": "recall",
        "track": "pretraining",
        "concept": "Data",
        "title": "Web data filtering and deduplication",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Describe a modern web-data pipeline for LLM pretraining: which filters are applied, how quality classifiers work, how exact and near-duplicate removal is done, and why deduplication helps. What are the trade-offs?""",
        "answer": r"""**Extraction and language ID:** extract main text from HTML (e.g. trafilatura rather than raw WET files), then fastText language identification with a confidence threshold.

**Heuristic filters** (C4, Gopher, FineWeb rules): document length, mean word length, symbol-to-word ratio, fraction of lines ending in punctuation, bullet-heavy pages, repeated lines and n-grams, boilerplate ("lorem ipsum", cookie banners), bad-word lists, URL blocklists.

**Model-based quality filtering**
- Perplexity under a reference LM: CCNet uses a KenLM 5-gram trained on Wikipedia to bucket documents.
- Classifiers that separate reference-quality text from random web text: GPT-3 used Wikipedia, books and WebText as positives; DCLM uses a fastText classifier with OpenHermes and ELI5 as positives; FineWeb-Edu trains a classifier on Llama-3-70B ratings of "educational value".
- These give large benchmark gains per token, but can narrow diversity and amplify the reference set's biases.

**Deduplication**
- Exact: URL dedup and document hashes; exact-substring dedup with suffix arrays (Lee et al. 2022 removed repeated spans of $\ge$50 tokens).
- Near-duplicate: MinHash over word n-gram shingles with LSH banding, then cluster candidates above a Jaccard threshold (~0.7-0.8).

**Why dedup helps:** duplicated text is memorized and regurgitated (Lee et al.: about 10x less verbatim emission after dedup), wastes compute on repeats, skews the effective mixture toward templated spam, and leaks evaluation data.

**Trade-offs:** aggressive filtering shrinks the token pool, so data runs out sooner at scale. FineWeb found that deduplicating each crawl snapshot separately worked better than global dedup across all snapshots, since global dedup kept relatively more low-quality text. Filters tuned to benchmark-like positives risk overfitting to benchmarks.""",
        "key_points": [
            "heuristic filters: language ID, length, symbol/word ratios, repetition, boilerplate (C4/Gopher-style rules)",
            "model-based quality filters: reference-LM perplexity (CCNet) or classifiers trained on high-quality positives (GPT-3, DCLM fastText, FineWeb-Edu from LLM ratings)",
            "exact dedup (hashes, suffix-array substring dedup) and near-dup removal with MinHash-LSH over n-gram shingles",
            "dedup reduces memorization/regurgitation and wasted compute and improves downstream quality (Lee et al. 2022)",
            "trade-offs: aggressive filtering loses diversity and tokens; FineWeb found per-snapshot dedup better than global dedup",
        ],
        "links": [{"label": "Deduplicating Training Data (Lee et al.)", "url": "https://arxiv.org/abs/2107.06499"},
                  {"label": "FineWeb", "url": "https://arxiv.org/abs/2406.17557"}],
    },
    {
        "id": "pt-minhash-lsh-math",
        "type": "math",
        "track": "pretraining",
        "concept": "Data",
        "title": "MinHash LSH banding probabilities",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""MinHash LSH uses $b$ bands of $r$ rows each ($k = br$ hash functions); two documents become a candidate pair if all $r$ values match in at least one band. For two documents with Jaccard similarity $s$:
(a) why does a single MinHash agree with probability $s$?
(b) what is the probability they become candidates?
(c) with $b = 20$, $r = 5$, compute it for $s = 0.8$ and $s = 0.5$, and give the approximate threshold similarity.""",
        "answer": r"""**(a)** For a random permutation $\pi$, the minimum of $\pi$ over $A\cup B$ is equally likely to be any element of the union. $\min\pi(A) = \min\pi(B)$ exactly when that element lies in $A\cap B$. So

$$\Pr[\text{agree}] = \frac{|A\cap B|}{|A\cup B|} = s.$$

**(b)** One band matches with probability $s^r$ (independent hashes). Candidate if at least one of the $b$ bands matches:

$$P(s) = 1 - (1 - s^r)^b,$$

an S-curve in $s$.

**(c)** $s = 0.8$: $s^5 = 0.328$, $(1 - 0.328)^{20} = 0.672^{20}\approx 3.6\times10^{-4}$, so $P\approx \mathbf{0.9996}$.
$s = 0.5$: $s^5 = 0.03125$, $0.96875^{20}\approx 0.530$, so $P\approx \mathbf{0.47}$.
Threshold (steepest point) $\approx (1/b)^{1/r} = 0.05^{0.2}\approx \mathbf{0.55}$.

**Tuning:** increasing $r$ moves the threshold up and sharpens the curve (fewer false positives); increasing $b$ moves it down and raises recall. With $k$ fixed, choose $(b, r)$ to put the threshold just below your target Jaccard (e.g. ~0.75-0.8 for near-dup web pages), then verify candidates by estimating Jaccard from the full signature. Cost: hash each band into buckets, about $O(b\cdot\#\text{docs})$, versus $O(\#\text{docs}^2)$ pairwise comparison.""",
        "key_points": [
            "P(minhash equal) = |A intersect B| / |A union B| = s, because the minimum over the union is equally likely to be any element",
            "a band matches with probability s^r; candidate probability 1 - (1 - s^r)^b (an S-curve)",
            "b=20, r=5: s=0.8 gives ~0.9996, s=0.5 gives ~0.47",
            "threshold ~ (1/b)^(1/r) ~ 0.55; larger r raises and sharpens the threshold, larger b raises recall",
        ],
    },
    {
        "id": "pt-data-mixture",
        "type": "recall",
        "track": "pretraining",
        "concept": "Data",
        "title": "Choosing pretraining data mixture weights",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""How do you choose mixture weights across domains (web, code, books, math, papers, languages) for pretraining? Describe temperature sampling, DoReMi-style optimization, small-proxy regression approaches, and the repetition constraint.""",
        "answer": r"""**Heuristic: temperature sampling.** $p_i\propto q_i^{1/\tau}$ with $q_i$ the natural share of tokens. $\tau = 1$ is proportional sampling; larger $\tau$ flattens toward uniform, upsampling small domains and low-resource languages. XLM-R and mT5 use exponent $\alpha = 1/\tau = 0.3$. Hand-set upweighting of "high-value" sources (Wikipedia, books, code) is also common (GPT-3 sampled Wikipedia ~3 epochs but Common Crawl under 1).

**Repetition constraint:** upsampling a small source means repeating it. Up to ~4 epochs is nearly as good as fresh data; value falls off quickly after that (Muennighoff et al. 2023). Mixture weights must respect per-source token supply over the planned budget.

**DoReMi** (Xie et al. 2023): train a small reference model on a default mixture. Then train a small proxy with Group DRO that up-weights domains where its *excess loss* over the reference is highest (domains that are learnable but not yet learned, rather than just noisy). Average the domain weights over training and use them for the large model.

**Regression on small runs** (RegMix, data-mixing laws): train many small models on random mixtures, fit validation loss as a function of the weights, and choose the optimum. The bet is that the ranking of mixtures transfers across scale.

**Schedules:** the mixture can change over training: curricula, more code or math later, and upweighting curated data during the LR decay (annealing / mid-training).

**What to optimize:** pick the target carefully. Loss on a diverse held-out set, or downstream evaluations? Optimizing for a benchmark-like validation set can overfit the mixture.""",
        "key_points": [
            "temperature sampling p_i ~ q_i^(1/tau) upsamples small domains/languages (tau=1 proportional, large tau ~ uniform; XLM-R/mT5 use alpha=0.3)",
            "upsampling means repetition: ~4 epochs is nearly as good as fresh data, much more degrades (Muennighoff et al. 2023)",
            "DoReMi: a small reference model plus a proxy trained with Group DRO that upweights domains with highest excess loss; averaged weights used for the big model",
            "regression approaches (RegMix, data-mixing laws): fit loss vs mixture weights from many small runs and pick the optimum",
            "mixtures can change over training (curricula, annealing on high-quality data at the end)",
        ],
        "links": [{"label": "DoReMi", "url": "https://arxiv.org/abs/2305.10429"},
                  {"label": "Scaling Data-Constrained LMs", "url": "https://arxiv.org/abs/2305.16264"}],
    },
    {
        "id": "pt-data-wall",
        "type": "intuition",
        "track": "pretraining",
        "concept": "Data",
        "title": "Invent a plan for running out of tokens",
        "difficulty": "hard",
        "priority": 3,
        "source": "https://arxiv.org/abs/2305.16264",
        "prompt": r"""Your compute budget calls for about 10T training tokens, but after quality filtering and deduplication you have only 2.5T unique high-quality tokens. Propose what to do and in what order, with the evidence for each lever. How should the model-size/data allocation change, and what are the risks?""",
        "answer": r"""**1. Repeat.** Muennighoff et al. (2023, ~400 runs up to 9B params / 900B tokens) found that up to about **4 epochs** of repeated data give negligible loss change versus unique data. Value then decays: their fitted "half-life" of repeated tokens is about 15 repetitions (~16 epochs), and around 40 epochs repetition is worthless. 2.5T x 4 = 10T is right at the edge, so repeat high-quality sources more than low-quality ones.

**2. Shift the allocation.** In their data-constrained scaling law, excess parameters lose value faster than repeated tokens ($R^*_N\approx5.3 < R^*_D\approx15.4$). So once data is limited, spend extra compute on **more epochs rather than a bigger model**, unlike Chinchilla's equal scaling.

**3. Widen the pool.** Add code: filling up to 50% of the data with code showed no loss on natural-language tasks in the same study. Add multilingual data and other domains. Relax filters selectively: perplexity filtering paid off there, but each relaxed heuristic admits noise.

**4. Synthetic data.** Rephrase web text into cleaner styles (WRAP), generate textbook- or QA-style data, or distill from a stronger model. Risks: homogenized style, generator errors and biases, benchmark leakage through the generator, and **model collapse**: recursive training on generated data loses the tails of the distribution (Shumailov et al. 2024). Keep real data in the mix and dedupe synthetic data against eval sets.

**5. Spend data where it counts.** Upweight the best sources and anneal on them at the end of training; drop the lowest-value tokens rather than repeating everything uniformly.

**Monitor:** held-out loss on *unseen* data (training loss hides memorization), memorization and verbatim-regurgitation rates, and downstream evals per epoch.""",
        "key_points": [
            "repeating data is nearly free up to ~4 epochs; value decays after (half-life ~15 repetitions, ~worthless by ~40 epochs) (Muennighoff et al. 2023)",
            "under a data constraint, allocate extra compute to more epochs rather than more parameters (excess parameters decay faster than repeated tokens)",
            "widen the pool: code (up to ~50% without hurting NL tasks), multilingual, selectively relaxed filters",
            "synthetic data (rephrasing, textbook/QA generation, distillation) with risks: homogenization, generator errors, eval leakage, model collapse",
            "repeat the highest-quality sources more and monitor held-out loss on unseen data plus memorization",
        ],
        "links": [{"label": "Scaling Data-Constrained LMs", "url": "https://arxiv.org/abs/2305.16264"}],
    },
]
