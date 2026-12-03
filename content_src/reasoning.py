# Reasoning & Agents track for Forward Pass.
# Paper items are grounded in the papers' PDFs (numbers quoted from the papers).

ITEMS = [
    # ================================================================== Sampling, voting, verifiers (code)
    {
        "id": "rsn-self-consistency-vote",
        "type": "code",
        "track": "reasoning",
        "concept": "Sampling & voting",
        "title": "Self-consistency vote with answer normalization",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement the aggregation step of self-consistency:

```python
majority_vote(answers) -> str | None
```

Normalize each sampled final answer, then return the most frequent normalized answer.

Normalization (in this order): skip `None`; `s = str(a).strip().lower()`; strip trailing `.` characters; delete every `,` and `$`; collapse internal whitespace to single spaces; skip if empty. If `s` parses as a finite `float`, canonicalize it: `str(int(f))` if `f` is integral, else `repr(f)` (so `"42.0" -> "42"`, `"3.50" -> "3.5"`).

Ties: return the tied answer whose **first occurrence** in the input comes earliest. Return `None` if nothing valid remains.

**Example**
```
majority_vote(["42", " 42.0 ", "41", "$42"])            ->  "42"
majority_vote(["Paris", "paris.", "London", "London"])  ->  "paris"   # 2-2 tie, Paris seen first
```""",
        "starter": "def majority_vote(answers):\n    import numpy as np\n    pass\n",
        "solution": r"""def majority_vote(answers):
    import math
    def norm(a):
        if a is None:
            return None
        s = str(a).strip().lower().rstrip(".")
        s = s.replace(",", "").replace("$", "")
        s = " ".join(s.split())
        if not s:
            return None
        try:
            f = float(s)
            if math.isfinite(f):
                s = str(int(f)) if f == int(f) else repr(f)
        except ValueError:
            pass
        return s
    counts, first = {}, {}
    for i, a in enumerate(answers):
        s = norm(a)
        if s is None:
            continue
        counts[s] = counts.get(s, 0) + 1
        first.setdefault(s, i)
    if not counts:
        return None
    return min(counts, key=lambda s: (-counts[s], first[s]))
""",
        "tests": [
            {"call": "majority_vote(['42', ' 42.0 ', '41', '$42'])", "expect": "'42'"},
            {"call": "majority_vote(['Paris', 'paris.', 'London', 'London'])", "expect": "'paris'"},
            {"call": "majority_vote([None, '', '  ', '.'])", "expect": "None"},
            {"call": "majority_vote(['1,000', '1000.00', '999', '999', '999'])", "expect": "'999'", "hidden": True},
            {"call": "majority_vote(['3.50', '3.5', '7/2', '7/2', '7/2'])", "expect": "'7/2'", "hidden": True},
            {"call": "majority_vote(['B', 'A', 'A', 'B'])", "expect": "'b'", "hidden": True},
            {"call": "majority_vote(['-0.0', '0', '1'])", "expect": "'0'", "hidden": True},
        ],
        "answer": r"""Self-consistency (Wang et al.) samples diverse CoT paths at temperature > 0 and marginalizes over reasoning by voting on the final answer. Most of the engineering is in **answer extraction and canonicalization**. Without it, "42", "42.0" and "$42" split the vote and the method looks worse than it is. Production graders go further: symbolic equivalence (sympy), unit stripping, LaTeX `\boxed{}` parsing.

Deterministic tie-breaking makes results reproducible. Earliest occurrence is one choice; others are model log-prob or a verifier score. Cost is $O(N)$. The method needs a final answer that can be extracted and compared, so it does not apply directly to open-ended outputs (use a verifier or universal self-consistency instead). It saturates once the wrong answers are correlated. Huang et al. (ICLR 2024) found self-consistency beat multi-agent debate at an equal number of responses.""",
    },
    {
        "id": "rsn-pass-at-k",
        "type": "code",
        "track": "reasoning",
        "concept": "Evaluation",
        "title": "Unbiased pass@k, computed stably",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Given `n` samples for a problem of which `c` are correct, implement the unbiased estimator

$$\text{pass@}k = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}$$

```python
pass_at_k(n, c, k) -> float
```

Do **not** compute the binomials directly (they overflow floats for large `n`). Use the product form $\frac{\binom{n-c}{k}}{\binom{n}{k}} = \prod_{i=n-c+1}^{n}\left(1 - \frac{k}{i}\right)$, and return `1.0` when `n - c < k`.

**Example**
```
pass_at_k(10, 3, 5)  ->  0.91666...   # 1 - C(7,5)/C(10,5) = 1 - 21/252
```""",
        "starter": "def pass_at_k(n, c, k):\n    import numpy as np\n    pass\n",
        "solution": r"""def pass_at_k(n, c, k):
    import numpy as np
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))
""",
        "tests": [
            {"call": "pass_at_k(10, 3, 5)", "expect": "11 / 12"},
            {"call": "pass_at_k(5, 0, 1)", "expect": "0.0"},
            {"call": "pass_at_k(5, 5, 3)", "expect": "1.0", "hidden": True},
            {"call": "pass_at_k(200, 1, 1)", "expect": "0.005", "hidden": True},
            {"call": "pass_at_k(1000, 10, 100)", "expect": "1 - math.comb(990, 100) / math.comb(1000, 100)", "hidden": True},
            {"call": "pass_at_k(20, 2, 19)", "expect": "1.0", "hidden": True},
        ],
        "answer": r"""Sampling $k$ of the $n$ generations without replacement, the chance that all $k$ are wrong is $\binom{n-c}{k}/\binom{n}{k}$. One minus that is an unbiased estimate of pass@k for this problem, which you then average over problems. The naive $1-(1-c/n)^k$ is biased: it samples with replacement. Use $n \gg k$ (Codex used $n=200$) for low variance.

The product form avoids huge binomials and stays in $[0,1]$. Pitfall: forgetting the `n - c < k` case, where some $k$-subset must contain a correct sample.

Interpretation: pass@k measures **coverage**, i.e. whether *some* attempt succeeds, which is useful when a verifier or unit tests can pick the winner. It says nothing about reliability. For deployed agents the mirror metric is pass^k (all $k$ succeed, from τ-bench), which falls as $k$ grows while pass@k rises.""",
        "links": [{"label": "Codex / HumanEval (arXiv)", "url": "https://arxiv.org/abs/2107.03374"}],
    },
    {
        "id": "rsn-pass-hat-k",
        "type": "code",
        "track": "reasoning",
        "concept": "Evaluation",
        "title": "pass^k reliability metric (tau-bench)",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""τ-bench defines pass^k as the probability that **all** k i.i.d. trials of a task succeed, averaged over tasks, with the unbiased estimate $\binom{c}{k}/\binom{n}{k}$ per task (n trials, c successes).

```python
pass_hat_k(results, k) -> float
```

`results` is a list of `(n, c)` pairs, one per task, with `k <= n`. Compute each ratio stably as $\prod_{i=0}^{k-1} \frac{c-i}{n-i}$ (it is 0 when `c < k`) and return the mean over tasks.

**Example**
```
pass_hat_k([(8, 6)], 4)          ->  0.2142857   # C(6,4)/C(8,4) = 15/70
pass_hat_k([(4, 4), (4, 2)], 2)  ->  0.5833333   # (1 + 1/6) / 2
```""",
        "starter": "def pass_hat_k(results, k):\n    import numpy as np\n    pass\n",
        "solution": r"""def pass_hat_k(results, k):
    import numpy as np
    vals = []
    for n, c in results:
        v = 1.0
        for i in range(k):
            v *= max(c - i, 0) / (n - i)
        vals.append(v)
    return float(np.mean(vals))
""",
        "tests": [
            {"call": "pass_hat_k([(8, 6)], 4)", "expect": "15 / 70"},
            {"call": "pass_hat_k([(4, 4), (4, 2)], 2)", "expect": "7 / 12"},
            {"call": "pass_hat_k([(5, 3), (5, 1)], 1)", "expect": "0.4", "hidden": True},
            {"call": "pass_hat_k([(10, 9), (10, 5), (10, 0)], 3)", "expect": "(0.7 + 60 / 720 + 0.0) / 3", "hidden": True},
            {"call": "pass_hat_k([(8, 2)], 3)", "expect": "0.0", "hidden": True},
            {"call": "pass_hat_k([(16, 12)] * 3, 8)", "expect": "math.comb(12, 8) / math.comb(16, 8)", "hidden": True},
        ],
        "answer": r"""$\binom{c}{k}$ counts the $k$-subsets of trials that are all successes, so the ratio is the fraction of $k$-subsets that are all correct. That is an unbiased estimate of $p^k$ for a task with per-trial success $p$. Averaged over tasks it is $E_t[p_t^k]$, so pass^k punishes *inconsistency*: a task solved 60% of the time contributes $0.6^8 \approx 0.017$ to pass^8.

τ-bench reported gpt-4o function calling above 60% pass^1 on τ-retail but under 25% pass^8. interwhen reports pass^4 on τ²-bench telecom (32% → 87.7% for Qwen3-30B with verifiers). Pitfalls: computing $\binom{c}{k}$ when $c<k$ (it is 0), and averaging $c/n$ first and then raising to the power $k$, which gives $(E p)^k \le E[p^k]$, the wrong quantity.""",
    },
    {
        "id": "rsn-verifier-select",
        "type": "code",
        "track": "reasoning",
        "concept": "Sampling & voting",
        "title": "Best-of-N vs verifier-weighted vote vs majority",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Given N sampled final answers (already canonical strings) and a verifier/reward score per sample, implement

```python
select_answer(answers, scores, method) -> str
```

- `"best_of_n"`: the answer of the single highest-scoring sample (ties: earliest sample index).
- `"weighted_vote"`: sum scores per distinct answer and return the argmax (ties: answer whose first occurrence is earliest).
- `"majority"`: ignore scores; most frequent answer (same tie rule).

**Example**
```
A = ["12", "15", "12", "15", "15"];  S = [0.9, 0.2, 0.8, 0.3, 0.1]
select_answer(A, S, "best_of_n")      ->  "12"
select_answer(A, S, "weighted_vote")  ->  "12"   # 1.7 vs 0.6
select_answer(A, S, "majority")       ->  "15"
```""",
        "starter": "def select_answer(answers, scores, method):\n    import numpy as np\n    pass\n",
        "solution": r"""def select_answer(answers, scores, method):
    import numpy as np
    if method == "best_of_n":
        best = max(range(len(answers)), key=lambda i: (scores[i], -i))
        return answers[best]
    tot, first = {}, {}
    for i, a in enumerate(answers):
        w = scores[i] if method == "weighted_vote" else 1.0
        tot[a] = tot.get(a, 0.0) + w
        first.setdefault(a, i)
    return min(tot, key=lambda a: (-tot[a], first[a]))
""",
        "tests": [
            {"call": "[select_answer(['12','15','12','15','15'], [0.9,0.2,0.8,0.3,0.1], m) for m in ('best_of_n','weighted_vote','majority')]", "expect": "['12', '12', '15']"},
            {"call": "[select_answer(['7','9','9','9'], [0.95,0.5,0.5,0.5], m) for m in ('best_of_n','weighted_vote','majority')]", "expect": "['7', '9', '9']"},
            {"call": "[select_answer(['a','b'], [0.5,0.5], m) for m in ('best_of_n','weighted_vote','majority')]", "expect": "['a', 'a', 'a']", "hidden": True},
            {"call": "select_answer(['x','y','y','x'], [0.1, 0.9, 0.0, 0.8], 'weighted_vote')", "expect": "'x'", "hidden": True},
            {"call": "select_answer(['x','y','z'], [0.1, 0.3, 0.3], 'best_of_n')", "expect": "'y'", "hidden": True},
        ],
        "answer": r"""Three points on one spectrum. **Majority** needs no verifier but plateaus when the model's modal answer is wrong. **Best-of-N** trusts the verifier fully: its ceiling is the verifier's accuracy, and as N grows it increasingly selects samples that *exploit* the verifier (reward hacking or over-optimization). **Weighted vote** hedges by pooling evidence across samples that agree.

Lightman et al. found that at large N the PRM's best-of-N beat both the ORM and majority voting (78.2% vs 72.4% vs 69.6% at N=1860 on MATH). They tried RM-weighted voting and it gave no noticeable further gain. With weaker verifiers, weighted voting is often more robust. Compare methods at **equal sample budgets**, and report verifier compute too.""",
    },
    {
        "id": "rsn-math-majority",
        "type": "math",
        "track": "reasoning",
        "concept": "Sampling & voting",
        "title": "When does majority voting help?",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""A model answers a binary question correctly with probability $p$ per sample, independently. (a) Compute the probability that the majority of 3 samples is correct, and of 5 samples, for $p = 0.7$. (b) What happens as $N \to \infty$ for $p > 0.5$ and $p < 0.5$? (c) What changes with many possible answers and correlated samples?""",
        "answer": r"""(a) $N=3$: $p^3 + 3p^2(1-p) = 0.343 + 0.441 = 0.784$.
$N=5$: $\sum_{k=3}^{5}\binom{5}{k}p^k(1-p)^{5-k} = 0.3087 + 0.36015 + 0.16807 = 0.83692$.

(b) By the law of large numbers, the vote fraction converges to $p$ (Condorcet jury theorem). For $p > 0.5$ majority accuracy goes to 1. For $p < 0.5$ it goes to 0. Voting amplifies whichever side the model already leans toward, so it cannot fix systematic errors.

(c) With many possible answers you need a **plurality**: the correct answer only has to be the mode. Wrong answers that scatter (arithmetic slips) make voting strong even when $p<0.5$. Wrong answers that concentrate on one plausible distractor make it fail. Correlated samples (same misconception, low temperature) shrink the effective $N$ and the gain flattens. That is why self-consistency saturates, why diverse prompts or models help, and why verifiers (best-of-N, PRMs) can beat voting at large $N$.""",
        "key_points": [
            "majority of 3 at p=0.7: p^3 + 3p^2(1-p) = 0.784",
            "majority of 5 at p=0.7 is about 0.837",
            "as N grows majority accuracy tends to 1 if p > 0.5 and to 0 if p < 0.5",
            "multi-answer case only needs correct answer to be the mode; scattered errors help, concentrated distractors hurt",
            "correlated samples reduce effective N so gains saturate",
        ],
    },
    {
        "id": "rsn-math-pass-estimators",
        "type": "math",
        "track": "reasoning",
        "concept": "Evaluation",
        "title": "Why C(c,k)/C(n,k) is unbiased for p^k",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""A task is run $n$ times with i.i.d. success probability $p$; $c$ successes are observed. Show that $\binom{c}{k}/\binom{n}{k}$ is an unbiased estimator of $p^k$ (pass^k) and $1-\binom{n-c}{k}/\binom{n}{k}$ is unbiased for $1-(1-p)^k$ (pass@k). Why not just plug in $\hat p = c/n$?""",
        "answer": r"""$\binom{c}{k} = \sum_{S \subseteq [n], |S|=k} \prod_{i \in S} X_i$, where $X_i \in \{0,1\}$ marks success of trial $i$: it counts the $k$-subsets in which every trial succeeded. By linearity and independence, $E\big[\binom{c}{k}\big] = \binom{n}{k} p^k$. Dividing by the constant $\binom{n}{k}$ gives $E\big[\binom{c}{k}/\binom{n}{k}\big] = p^k$.

The same argument on failures: $\binom{n-c}{k}$ counts all-failure subsets, so $E\big[\binom{n-c}{k}/\binom{n}{k}\big] = (1-p)^k$ and one minus it is unbiased for pass@k.

Plug-in: $\hat p^k$ is biased because $E[\hat p^k] \ne p^k$ for $k \ge 2$ (Jensen; for example $E[\hat p^2] = p^2 + p(1-p)/n$). The bias is worst when $n$ is close to $k$. For pass@k the plug-in $1-(1-\hat p)^k$ treats draws as with replacement. Over tasks, average the per-task estimates. Never raise the mean success rate to the power $k$, since $E_t[p_t^k] \ne (E_t p_t)^k$.""",
        "key_points": [
            "C(c,k) = sum over k-subsets of the product of success indicators",
            "E[C(c,k)] = C(n,k) p^k by linearity and independence, so the ratio is unbiased",
            "same argument on failures gives unbiased pass@k = 1 - C(n-c,k)/C(n,k)",
            "plug-in p_hat^k is biased (Jensen), e.g. E[p_hat^2] = p^2 + p(1-p)/n",
            "average per-task estimates; (mean p)^k != mean(p^k)",
        ],
    },
    {
        "id": "rsn-compositionality-gap",
        "type": "code",
        "track": "reasoning",
        "concept": "Multi-hop QA & RAG",
        "title": "Compositionality gap (Self-Ask)",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Press et al. define the **compositionality gap** as the fraction of compositional (2-hop) questions the model answers **incorrectly**, among those for which it answers **both** sub-questions correctly.

```python
compositionality_gap(records) -> float | None
```

`records` is a list of `(sub1_correct, sub2_correct, composed_correct)` booleans (or 0/1). Return the gap, or `None` if no question has both sub-questions correct.

**Example**
```
compositionality_gap([(1,1,1), (1,1,0), (1,0,0), (0,1,1), (1,1,0)])  ->  0.6667   # 2 of the 3 "knows both facts" cases fail
```""",
        "starter": "def compositionality_gap(records):\n    import numpy as np\n    pass\n",
        "solution": r"""def compositionality_gap(records):
    import numpy as np
    both = [bool(c) for a, b, c in records if a and b]
    if not both:
        return None
    return sum(1 for c in both if not c) / len(both)
""",
        "tests": [
            {"call": "compositionality_gap([(1,1,1), (1,1,0), (1,0,0), (0,1,1), (1,1,0)])", "expect": "2 / 3"},
            {"call": "compositionality_gap([(1,0,1), (0,0,1)])", "expect": "None"},
            {"call": "compositionality_gap([(True, True, True)] * 3)", "expect": "0.0", "hidden": True},
            {"call": "compositionality_gap([(1,1,0)] * 2 + [(1,1,1)] * 3 + [(0,0,1)] * 10)", "expect": "0.4", "hidden": True},
        ],
        "answer": r"""The denominator conditions on the model *knowing* both facts in isolation, so the gap isolates **composition** failure from **knowledge** failure. Note that composed-correct answers where a sub-question was wrong (`(0,1,1)`) are excluded: they come from shortcuts or luck, not composition.

Press et al. built Compositional Celebrities (8.6k 2-hop questions combining facts unlikely to co-occur in training). Across GPT-3 sizes the gap stayed at roughly 40%: single-hop accuracy improved faster with scale than multi-hop accuracy. Elicitive prompting (CoT, self-ask) narrows it by giving the model explicit steps to compose in. A useful interview point: the metric depends on sub-question prompts, so "knows the fact" is itself prompt-sensitive, and the authors found sub-answer confidence (low perplexity) predicted composition success.""",
    },
    # ================================================================== Search & verification (code)
    {
        "id": "rsn-prm-beam",
        "type": "code",
        "track": "reasoning",
        "concept": "Search & verifiers",
        "title": "Step-level beam search with PRM scores (min vs product)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Search a tree of reasoning steps scored by a process reward model:

```python
prm_beam_search(tree, root, beam_width, agg) -> (path, score)
```

- `tree[node]` is a list of `(child, step_score)` with `step_score` in (0, 1]. Nodes absent from `tree` or with an empty list are **leaves** (complete solutions).
- A path's score aggregates its step scores: `agg="prod"` (product) or `agg="min"`. The root alone has score 1.0.
- Start with live = `[[root]]`. Repeat: extend every live path by every child; sort all extensions by score descending, ties by path (list of node names) ascending; keep the top `beam_width`. Kept paths ending at a leaf are finished; the others stay live. Stop when no live paths remain. (If the root is a leaf, return `([root], 1.0)`.)
- Return the finished `(path, score)` with the highest score (ties: smaller path).

**Example**
```
tree = {"R": [("A", .9), ("B", .7)], "A": [("A1", .6)], "B": [("B1", .8)], "B1": [("B2", .8)], "B2": [("B3", .8)]}
prm_beam_search(tree, "R", 2, "prod") -> (["R","A","A1"], 0.54)
prm_beam_search(tree, "R", 2, "min")  -> (["R","B","B1","B2","B3"], 0.7)
prm_beam_search(tree, "R", 1, "min")  -> (["R","A","A1"], 0.6)        # greedy commits to A
```""",
        "starter": "def prm_beam_search(tree, root, beam_width, agg):\n    import numpy as np\n    pass\n",
        "solution": r"""def prm_beam_search(tree, root, beam_width, agg):
    import numpy as np
    if not tree.get(root):
        return [root], 1.0
    live = [([root], 1.0)]
    finished = []
    while live:
        cands = []
        for path, s in live:
            for child, sc in tree.get(path[-1], []):
                ns = s * sc if agg == "prod" else min(s, sc)
                cands.append((path + [child], ns))
        cands.sort(key=lambda c: (-c[1], c[0]))
        live = []
        for p, s in cands[:beam_width]:
            if tree.get(p[-1]):
                live.append((p, s))
            else:
                finished.append((p, s))
    best = min(finished, key=lambda c: (-c[1], c[0]))
    return best[0], best[1]
""",
        "tests": [
            {"call": "prm_beam_search({'R': [('A', .9), ('B', .7)], 'A': [('A1', .6)], 'B': [('B1', .8)], 'B1': [('B2', .8)], 'B2': [('B3', .8)]}, 'R', 2, 'prod')", "expect": "(['R', 'A', 'A1'], 0.54)"},
            {"call": "prm_beam_search({'R': [('A', .9), ('B', .7)], 'A': [('A1', .6)], 'B': [('B1', .8)], 'B1': [('B2', .8)], 'B2': [('B3', .8)]}, 'R', 2, 'min')", "expect": "(['R', 'B', 'B1', 'B2', 'B3'], 0.7)"},
            {"call": "prm_beam_search({'R': [('A', .9), ('B', .7)], 'A': [('A1', .6)], 'B': [('B1', .8)], 'B1': [('B2', .8)], 'B2': [('B3', .8)]}, 'R', 1, 'min')", "expect": "(['R', 'A', 'A1'], 0.6)", "hidden": True},
            {"call": "prm_beam_search({'r': [('x', .5), ('y', .9), ('z', .8)], 'y': [('y1', .3), ('y2', .4)], 'z': [('z1', .85)], 'x': [('x1', 1.0)]}, 'r', 1, 'prod')", "expect": "(['r', 'y', 'y2'], 0.36)", "hidden": True},
            {"call": "prm_beam_search({'r': [('x', .5), ('y', .9), ('z', .8)], 'y': [('y1', .3), ('y2', .4)], 'z': [('z1', .85)], 'x': [('x1', 1.0)]}, 'r', 2, 'prod')", "expect": "(['r', 'z', 'z1'], 0.68)", "hidden": True},
            {"call": "prm_beam_search({}, 'only', 3, 'min')", "expect": "(['only'], 1.0)", "hidden": True},
        ],
        "answer": r"""The **min** reduction scores a solution by its weakest step ("no step is wrong"). The **product** treats steps as independent correctness events ("probability all steps are correct"), which Lightman et al. used. They found the reductions nearly tied (78.2% product vs 77.6% min, neutral steps counted as positive) and noted the product's slight bias against long solutions. The toy tree shows that bias: under product the 4-step path loses to a 2-step path with a weaker step.

Beam width matters. Greedy step selection ($B=1$) commits to the locally best first step, the same failure ToT's lookahead and backtracking address. Larger beams trade compute for recall over solution paths. Cost is $O(\text{depth} \cdot B \cdot \text{branching})$ PRM calls.

Pitfalls: letting finished leaves keep occupying beam slots or drop out unrecorded, non-deterministic tie-breaking, and comparing PRM-guided search with best-of-N at unequal generation budgets.""",
    },
    {
        "id": "rsn-game24-solver",
        "type": "code",
        "track": "reasoning",
        "concept": "Search & verifiers",
        "title": "Game of 24 by exhaustive tree search",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Write the symbolic solver that ToT-style methods are compared against:

```python
solve24(nums) -> str | None
```

Combine the given positive integers with `+ - * /` and parentheses, using **each exactly once**, to reach exactly 24. Return any valid expression string (only digits, operators, parentheses and spaces), or `None` if impossible. Use **exact rational arithmetic** (`fractions.Fraction`); `8/(3-8/3)` must count. Works for any list length >= 1.

Search: repeatedly pick an ordered pair of remaining numbers, replace them by the result of one operation (skip division by zero), and recurse (DFS); a single remaining value equal to 24 is a solution.

**Example**
```
solve24([4, 9, 10, 13])  ->  "((4-10)*(9-13))"     # any valid expression is accepted
solve24([1, 1, 1, 1])    ->  None
```""",
        "setup": r"""def _ok24(expr, nums):
    if not isinstance(expr, str) or '**' in expr or not re.fullmatch(r'[0-9+\-*/() ]+', expr):
        return False
    if sorted(int(t) for t in re.findall(r'\d+', expr)) != sorted(nums):
        return False
    try:
        return abs(eval(expr) - 24) < 1e-6
    except ZeroDivisionError:
        return False
""",
        "starter": "def solve24(nums):\n    import numpy as np\n    from fractions import Fraction\n    pass\n",
        "solution": r"""def solve24(nums):
    from fractions import Fraction

    def dfs(items):
        if len(items) == 1:
            return items[0][1] if items[0][0] == 24 else None
        n = len(items)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                (a, ea), (b, eb) = items[i], items[j]
                rest = [items[k] for k in range(n) if k != i and k != j]
                cands = [(a + b, "(" + ea + "+" + eb + ")"),
                         (a - b, "(" + ea + "-" + eb + ")"),
                         (a * b, "(" + ea + "*" + eb + ")")]
                if b != 0:
                    cands.append((a / b, "(" + ea + "/" + eb + ")"))
                for v, e in cands:
                    r = dfs(rest + [(v, e)])
                    if r is not None:
                        return r
        return None

    return dfs([(Fraction(x), str(x)) for x in nums])
""",
        "tests": [
            {"call": "solve24([4, 9, 10, 13])", "check": "_ok24(out, [4, 9, 10, 13])"},
            {"call": "solve24([1, 1, 1, 1])", "expect": "None"},
            {"call": "solve24([3, 3, 8, 8])", "check": "_ok24(out, [3, 3, 8, 8])"},
            {"call": "solve24([1, 5, 5, 5])", "check": "_ok24(out, [1, 5, 5, 5])", "hidden": True},
            {"call": "solve24([1, 1, 2, 2])", "expect": "None", "hidden": True},
            {"call": "solve24([13, 13, 13, 13])", "expect": "None", "hidden": True},
            {"call": "solve24([24])", "check": "_ok24(out, [24])", "hidden": True},
            {"call": "solve24([1, 2, 3, 4])", "check": "_ok24(out, [1, 2, 3, 4])", "hidden": True},
        ],
        "answer": r"""Exhaustive search over pairwise merges: for 4 numbers, $12 \cdot 4 \cdot 6 \cdot 4 \cdot 2 \cdot 4 = 9216$ leaf evaluations at most, which is trivial. Exact `Fraction`s matter: `8/(3-8/3)` passes through 1/3, and float equality would be fragile.

Why it matters for the reading list: ToT used this task (GPT-4 IO 7.3%, CoT 4.0%, ToT b=5 74%). LLM-Modulo's critique is that a sound verifier for 24 is a few lines of arithmetic, so a guarantee should come from the external checker, not from LLM self-evaluation. interwhen uses exactly such a rule-based Game-of-24 verifier on intermediate expressions (97.2% accuracy at 61.6% of CoT tokens vs ToT's 95.0% at 936.5%). Takeaway: when the domain has a cheap exact checker, use it, either as the search oracle or as a process verifier.""",
    },
    {
        "id": "rsn-react-parser",
        "type": "code",
        "track": "reasoning",
        "concept": "Agents & tool use",
        "title": "Parse a ReAct trace into structured steps",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Parse a ReAct-style trace into steps:

```python
parse_react(trace: str) -> list[dict]   # dict keys: "thought", "tool", "arg", "observation"
```

Rules:
- A prefixed line matches `^(Thought|Action|Observation)( <digits>)?:` followed by text (strip the text). Blank lines are ignored.
- `Thought` always starts a new step `{"thought": text, "tool": None, "arg": None, "observation": None}`.
- `Action` attaches to the current step unless there is no current step or it already has a tool or observation, in which case it starts a new step (thought `None`). Parse `Tool[arg]` with `^(\w+)\[(.*)\]$` (greedy, so `Search[list[int] python]` gives arg `list[int] python`); if it does not match, `tool` is the whole text and `arg` is `None`.
- `Observation` attaches to the current step unless there is no current step or it already has an observation (then start a new step).
- A non-blank line with no recognised prefix is a continuation: if the most recent prefixed line was a Thought or Observation, append `"\n" + line.strip()` to that field; otherwise ignore it.

**Example**
```
parse_react("Action: Search[x]\nObservation: y")
-> [{"thought": None, "tool": "Search", "arg": "x", "observation": "y"}]
```""",
        "setup": r"""_TRACE1 = '''Thought 1: I need to search Colorado orogeny.
Action 1: Search[Colorado orogeny]
Observation 1: The Colorado orogeny was an episode
  of mountain building in Colorado.

Thought 2: It does not mention the eastern sector.
Action 2: Lookup[eastern sector]
Observation 2: (Result 1 / 1) The eastern sector extends into the High Plains.
Thought 3: High Plains rise to 1,800 to 7,000 ft.
Action 3: Finish[1,800 to 7,000 ft]'''

_TRACE2 = '''Thought: plan
Action: think harder
stray line after action
Action: Search[list[int] python]
Observation: o1
Observation: o2'''
""",
        "starter": "def parse_react(trace):\n    import re\n    pass\n",
        "solution": r"""def parse_react(trace):
    import re
    pat = re.compile(r"^(Thought|Action|Observation)(?:\s+\d+)?:(.*)$")
    steps = []
    last = None

    def new_step():
        steps.append({"thought": None, "tool": None, "arg": None, "observation": None})

    for raw in trace.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = pat.match(line)
        if not m:
            if last in ("thought", "observation") and steps:
                steps[-1][last] = (steps[-1][last] or "") + "\n" + line
            continue
        kind, text = m.group(1), m.group(2).strip()
        if kind == "Thought":
            new_step()
            steps[-1]["thought"] = text
            last = "thought"
        elif kind == "Action":
            if not steps or steps[-1]["tool"] is not None or steps[-1]["observation"] is not None:
                new_step()
            am = re.match(r"^(\w+)\[(.*)\]$", text)
            if am:
                steps[-1]["tool"], steps[-1]["arg"] = am.group(1), am.group(2)
            else:
                steps[-1]["tool"] = text
            last = "action"
        else:
            if not steps or steps[-1]["observation"] is not None:
                new_step()
            steps[-1]["observation"] = text
            last = "observation"
    return steps
""",
        "tests": [
            {"call": "parse_react('Action: Search[x]\\nObservation: y')", "expect": "[{'thought': None, 'tool': 'Search', 'arg': 'x', 'observation': 'y'}]"},
            {"call": "parse_react(_TRACE1)",
             "expect": "[{'thought': 'I need to search Colorado orogeny.', 'tool': 'Search', 'arg': 'Colorado orogeny', 'observation': 'The Colorado orogeny was an episode\\nof mountain building in Colorado.'}, {'thought': 'It does not mention the eastern sector.', 'tool': 'Lookup', 'arg': 'eastern sector', 'observation': '(Result 1 / 1) The eastern sector extends into the High Plains.'}, {'thought': 'High Plains rise to 1,800 to 7,000 ft.', 'tool': 'Finish', 'arg': '1,800 to 7,000 ft', 'observation': None}]"},
            {"call": "parse_react(_TRACE2)",
             "expect": "[{'thought': 'plan', 'tool': 'think harder', 'arg': None, 'observation': None}, {'thought': None, 'tool': 'Search', 'arg': 'list[int] python', 'observation': 'o1'}, {'thought': None, 'tool': None, 'arg': None, 'observation': 'o2'}]", "hidden": True},
            {"call": "parse_react('')", "expect": "[]", "hidden": True},
            {"call": "len(parse_react(_TRACE1))", "expect": "3", "hidden": True},
        ],
        "answer": r"""A small state machine: Thought opens a step, Action and Observation fill slots in order, and anything out of order opens a new step. Getting this right is what turns free-text agent traces into something you can verify. interwhen treats tool calls and tool responses as verifiable states and parses tool name and arguments with regex-style extraction, falling back to an LLM extractor only for states buried in free-form reasoning.

Design notes: ReAct interleaves reasoning with actions so the model can plan, track progress and handle exceptions. Its text format is brittle: τ-bench found native function calling beat text ReAct, and ReAct beat Act-only. Production agents use structured tool calls (JSON schemas) and keep thoughts separate. Pitfalls: non-greedy bracket matching, swallowing continuation lines into the wrong field, and assuming every step has all four parts (Finish has no observation).""",
    },
    # ================================================================== Retrieval (code)
    {
        "id": "rsn-bm25",
        "type": "code",
        "track": "reasoning",
        "concept": "Multi-hop QA & RAG",
        "title": "BM25 scoring",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement Okapi BM25 over pre-tokenized documents:

```python
bm25_scores(query, docs, k1=1.5, b=0.75) -> np.ndarray   # one score per doc
```

$$\text{score}(d) = \sum_{t \in \text{query}} \mathrm{idf}(t)\,\frac{f(t,d)\,(k_1+1)}{f(t,d) + k_1\left(1 - b + b\,\frac{|d|}{\text{avgdl}}\right)},\qquad \mathrm{idf}(t) = \ln\!\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right)$$

- `query` and each doc are lists of tokens; sum over query tokens **as given** (a repeated query token counts twice).
- $N$ = number of docs, $n_t$ = number of docs containing $t$, $f(t,d)$ = count of $t$ in $d$, avgdl = mean doc length.

**Example**
```
docs = [["the","cat","sat","on","the","mat"], ["the","dog","sat"], ["cats","and","dogs"], ["cat","cat","cat","dog"]]
bm25_scores(["cat", "sat"], docs)  ->  [1.13167, 0.78101, 0.0, 1.15525]
```""",
        "starter": "def bm25_scores(query, docs, k1=1.5, b=0.75):\n    import numpy as np\n    pass\n",
        "solution": r"""def bm25_scores(query, docs, k1=1.5, b=0.75):
    import numpy as np
    from collections import Counter
    N = len(docs)
    avgdl = sum(len(d) for d in docs) / N
    df = Counter()
    for d in docs:
        df.update(set(d))
    out = np.zeros(N)
    for i, d in enumerate(docs):
        tf = Counter(d)
        norm = k1 * (1 - b + b * len(d) / avgdl)
        s = 0.0
        for t in query:
            f = tf.get(t, 0)
            if f:
                idf = np.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * f * (k1 + 1) / (f + norm)
        out[i] = s
    return out
""",
        "tests": [
            {"call": "bm25_scores(['cat', 'sat'], [['the','cat','sat','on','the','mat'], ['the','dog','sat'], ['cats','and','dogs'], ['cat','cat','cat','dog']])",
             "expect": "[1.131668866220319, 0.7810109076731778, 0.0, 1.1552453009332422]"},
            {"call": "bm25_scores(['zebra'], [['a'], ['b', 'c']])", "expect": "[0.0, 0.0]"},
            {"call": "bm25_scores(['cat', 'cat'], [['the','cat','sat','on','the','mat'], ['the','dog','sat'], ['cats','and','dogs'], ['cat','cat','cat','dog']], k1=1.2, b=0.5)",
             "expect": "[1.2199390377855037, 0.0, 0.0, 2.1784625674741136]", "hidden": True},
            {"call": "bm25_scores(['dog'], [['the','cat','sat','on','the','mat'], ['the','dog','sat'], ['cats','and','dogs'], ['cat','cat','cat','dog']], b=0.0)",
             "expect": "[0.0, 0.6931471805599453, 0.0, 0.6931471805599453]", "hidden": True},
        ],
        "answer": r"""Three ingredients. **IDF** down-weights common terms (this smoothed form stays non-negative, unlike the classic Robertson–Sparck Jones form). **Saturating TF**: $f(k_1+1)/(f+k_1\cdot)$ approaches $k_1+1$, so the third "cat" adds less than the first. **Length normalization** $b$ penalizes long documents (with $b=0$ the two docs containing "dog" tie despite different lengths).

Cost: $O(\sum_d |d| + N|q|)$ here; real systems use inverted indexes. BM25 is a strong lexical baseline for multi-hop QA. HotpotQA built its distractors with bigram tf-idf, and IRCoT ran its interleaved retrieval on BM25. It fails on paraphrase and vocabulary mismatch, which is why hybrid retrieval fuses BM25 with dense retrievers (E5, ColBERTv2), often via reciprocal rank fusion. Pitfalls: computing df with term counts instead of document counts, and dividing by zero when every doc is empty.""",
    },
    {
        "id": "rsn-rrf",
        "type": "code",
        "track": "reasoning",
        "concept": "Multi-hop QA & RAG",
        "title": "Reciprocal rank fusion",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Fuse several ranked lists of document ids:

```python
rrf(rankings, k=60) -> list   # fused ranking
```

$\text{score}(d) = \sum_{r} \frac{1}{k + \text{rank}_r(d)}$ with 1-based ranks; a document missing from a list contributes 0 for that list. Return all documents that appear anywhere, sorted by score descending, ties broken by document id ascending.

**Example**
```
rrf([["a","b","c"], ["b","c","d"], ["c","a"]])  ->  ["c", "a", "b", "d"]
```""",
        "starter": "def rrf(rankings, k=60):\n    import numpy as np\n    pass\n",
        "solution": r"""def rrf(rankings, k=60):
    import numpy as np
    score = {}
    for r in rankings:
        for pos, d in enumerate(r):
            score[d] = score.get(d, 0.0) + 1.0 / (k + pos + 1)
    return sorted(score, key=lambda d: (-score[d], d))
""",
        "tests": [
            {"call": "rrf([['a','b','c'], ['b','c','d'], ['c','a']])", "expect": "['c', 'a', 'b', 'd']"},
            {"call": "rrf([['x','y'], ['y','x']])", "expect": "['x', 'y']"},
            {"call": "rrf([[3, 1, 2], [2, 3]], k=0)", "expect": "[3, 2, 1]", "hidden": True},
            {"call": "rrf([['a','b','c'], ['b','c','d'], ['c','a']], k=1)", "expect": "['c', 'a', 'b', 'd']", "hidden": True},
            {"call": "rrf([])", "expect": "[]", "hidden": True},
        ],
        "answer": r"""RRF uses only ranks, so it needs no score calibration across retrievers (BM25 scores and cosine similarities are on incomparable scales). The constant $k$ (60 by convention) flattens the advantage of top positions so that consensus across lists beats a single first place. With $k$ small, one retriever's #1 dominates.

It is the default way to build hybrid lexical + dense retrieval, and to merge results from multiple sub-queries in multi-hop RAG (e.g. the sub-queries an agent issues in ReAct-style search). Cost $O(\sum |r| + D\log D)$. Limitations: it ignores score margins, so a confident retriever gets no extra say, and documents absent from a list get no partial credit.""",
    },
    {
        "id": "rsn-mmr",
        "type": "code",
        "track": "reasoning",
        "concept": "Multi-hop QA & RAG",
        "title": "Maximal marginal relevance re-ranking",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Select a relevant **and** diverse set of passages:

```python
mmr(query_sims, doc_sims, lam, top_n) -> list[int]
```

Greedy: start with selected = []. While fewer than `top_n` are selected and candidates remain, pick

$$\arg\max_{i \notin S} \; \lambda\, \text{sim}(q, d_i) - (1-\lambda) \max_{j \in S} \text{sim}(d_i, d_j)$$

(the max term is 0 when S is empty). Ties go to the lowest index. `query_sims` has shape (n,), `doc_sims` (n, n).

**Example**
```
q = [0.9, 0.85, 0.5, 0.4]
D = [[1,.95,.1,.2], [.95,1,.15,.1], [.1,.15,1,.3], [.2,.1,.3,1]]
mmr(q, D, 1.0, 3)  ->  [0, 1, 2]   # pure relevance picks the near-duplicate
mmr(q, D, 0.7, 3)  ->  [0, 2, 1]
```""",
        "starter": "def mmr(query_sims, doc_sims, lam, top_n):\n    import numpy as np\n    pass\n",
        "solution": r"""def mmr(query_sims, doc_sims, lam, top_n):
    import numpy as np
    q = np.asarray(query_sims, dtype=float)
    D = np.asarray(doc_sims, dtype=float)
    selected, remaining = [], list(range(len(q)))
    while remaining and len(selected) < top_n:
        best, best_v = None, -np.inf
        for i in remaining:
            red = max(D[i, j] for j in selected) if selected else 0.0
            v = lam * q[i] - (1 - lam) * red
            if v > best_v + 1e-12:
                best, best_v = i, v
        selected.append(best)
        remaining.remove(best)
    return selected
""",
        "tests": [
            {"call": "mmr([0.9, 0.85, 0.5, 0.4], [[1,.95,.1,.2],[.95,1,.15,.1],[.1,.15,1,.3],[.2,.1,.3,1]], 1.0, 3)", "expect": "[0, 1, 2]"},
            {"call": "mmr([0.9, 0.85, 0.5, 0.4], [[1,.95,.1,.2],[.95,1,.15,.1],[.1,.15,1,.3],[.2,.1,.3,1]], 0.7, 3)", "expect": "[0, 2, 1]"},
            {"call": "mmr([0.9, 0.85, 0.5, 0.4], [[1,.95,.1,.2],[.95,1,.15,.1],[.1,.15,1,.3],[.2,.1,.3,1]], 0.5, 3)", "expect": "[0, 2, 3]", "hidden": True},
            {"call": "mmr([0.9, 0.85, 0.5, 0.4], [[1,.95,.1,.2],[.95,1,.15,.1],[.1,.15,1,.3],[.2,.1,.3,1]], 0.5, 10)", "expect": "[0, 2, 3, 1]", "hidden": True},
            {"call": "mmr([0.5, 0.5], [[1, 0], [0, 1]], 0.6, 1)", "expect": "[0]", "hidden": True},
        ],
        "answer": r"""MMR trades relevance against redundancy with $\lambda$. At $\lambda=1$ it is plain top-k and happily returns near-duplicates. Lowering $\lambda$ forces coverage. That matters for multi-hop RAG with a fixed context budget: the second hop's evidence is often *less* similar to the question than paraphrases of the first hop's evidence, so pure similarity ranking crowds it out.

Greedy MMR is $O(k \cdot n \cdot k)$ as written ($O(kn)$ if you keep a running max). Caveat: diversity is not the same as complementarity. MMR cannot know which passage holds the bridge entity. Iterative retrieval (IRCoT, ReAct, Search-R1, FrugalRAG) attacks the multi-hop problem more directly by conditioning the next query on what has been found.""",
    },
    {
        "id": "rsn-qa-em-f1",
        "type": "code",
        "track": "reasoning",
        "concept": "Evaluation",
        "title": "SQuAD/HotpotQA exact match and token F1",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement the standard QA answer metrics:

```python
qa_em_f1(prediction, gold_answers) -> (em, f1)   # max over gold answers
```

Normalize: lowercase; remove every character in `string.punctuation`; remove the words `a`, `an`, `the` (regex `\b(a|an|the)\b`); collapse whitespace.

- EM = 1.0 if normalized strings are equal else 0.0.
- F1 over whitespace tokens with multiset overlap: $P = \frac{|\text{common}|}{|\text{pred}|}$, $R = \frac{|\text{common}|}{|\text{gold}|}$, $F1 = \frac{2PR}{P+R}$ (0 if no overlap). If either token list is empty, F1 = 1.0 if both are empty else 0.0.
- HotpotQA rule: if the normalized prediction **or** gold is one of `yes`, `no`, `noanswer` and they differ, F1 = 0.

**Example**
```
qa_em_f1("Eiffel Tower in Paris", ["the Eiffel Tower"])  ->  (0.0, 0.6667)
qa_em_f1("yes it is", ["yes"])                          ->  (0.0, 0.0)    # yes/no rule
```""",
        "starter": "def qa_em_f1(prediction, gold_answers):\n    import re, string\n    pass\n",
        "solution": r"""def qa_em_f1(prediction, gold_answers):
    import re, string
    from collections import Counter

    def norm(s):
        s = s.lower()
        s = "".join(ch for ch in s if ch not in set(string.punctuation))
        s = re.sub(r"\b(a|an|the)\b", " ", s)
        return " ".join(s.split())

    p = norm(prediction)
    best_em = best_f1 = 0.0
    for g in gold_answers:
        gn = norm(g)
        em = float(p == gn)
        if (p in ("yes", "no", "noanswer") or gn in ("yes", "no", "noanswer")) and p != gn:
            f1 = 0.0
        else:
            pt, gt = p.split(), gn.split()
            if not pt or not gt:
                f1 = float(pt == gt)
            else:
                same = sum((Counter(pt) & Counter(gt)).values())
                if same == 0:
                    f1 = 0.0
                else:
                    pr, rc = same / len(pt), same / len(gt)
                    f1 = 2 * pr * rc / (pr + rc)
        best_em, best_f1 = max(best_em, em), max(best_f1, f1)
    return best_em, best_f1
""",
        "tests": [
            {"call": "qa_em_f1('The Eiffel Tower!', ['eiffel tower'])", "expect": "(1.0, 1.0)"},
            {"call": "qa_em_f1('Eiffel Tower in Paris', ['the Eiffel Tower'])", "expect": "(0.0, 2 / 3)"},
            {"call": "qa_em_f1('yes it is', ['yes'])", "expect": "(0.0, 0.0)"},
            {"call": "qa_em_f1('No.', ['no'])", "expect": "(1.0, 1.0)", "hidden": True},
            {"call": "qa_em_f1('Barack Obama', ['Obama', 'Barack H. Obama'])", "expect": "(0.0, 0.8)", "hidden": True},
            {"call": "qa_em_f1('1,800 to 7,000 ft', ['1,800 to 7,000 feet'])", "expect": "(0.0, 0.75)", "hidden": True},
            {"call": "qa_em_f1('yes', ['no'])", "expect": "(0.0, 0.0)", "hidden": True},
        ],
        "answer": r"""This is the SQuAD normalization (lower, strip punctuation, drop articles, fix whitespace) plus HotpotQA's yes/no guard, so that "yes" cannot earn partial F1 against a longer gold answer. Max over golds handles aliases.

Why it matters for the reading list: Search-R1 trains with an **EM reward**, so any normalization quirk becomes a reward-shaping decision. EM under-credits verbose but correct answers, which is one reason FrugalRAG and BrowseComp-Plus report an LLM-judge metric (model-based evaluation) alongside retrieval recall. HotpotQA also scores supporting facts and a joint metric ($P_{joint} = P_{ans} P_{sup}$, $R_{joint} = R_{ans} R_{sup}$). Pitfalls: removing punctuation after splitting, so that "1,800" and "1800" differ inconsistently, and treating the token overlap as a set instead of a multiset.""",
    },
    # ================================================================== Concept items
    {
        "id": "rsn-prm-vs-orm",
        "type": "recall",
        "track": "reasoning",
        "concept": "Search & verifiers",
        "title": "Process vs outcome reward models",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Compare outcome-supervised (ORM) and process-supervised (PRM) reward models: training signal, how a PRM scores a solution, evidence for each, and the practical problems that made DeepSeek-R1 avoid PRMs.""",
        "answer": r"""**ORM:** trained to predict whether a whole solution is correct, usually from automatic final-answer checks. Cheap labels, but (1) hard credit assignment: on hard problems most solutions contain *some* error, so a negative label says little about where; (2) false positives: right answer, wrong reasoning, labeled good.

**PRM:** predicts the correctness of each step. In Lightman et al. a single token is predicted after each step, labeled positive, negative or neutral by humans, supervised up to the first mistake. Solution score = product (or min) of step-correct probabilities. Precise credit assignment; it rewards the process, not just the outcome.

**Evidence (Let's Verify Step by Step, MATH):** best-of-1860 PRM 78.2% vs ORM 72.4% vs majority voting 69.6%, and the gap widens with N. In controlled small-scale runs (a large PRM as labeler) process supervision beat outcome supervision at every data size. Active learning on "convincing wrong-answer" solutions was 2.6x more data-efficient. OOD AP/AMC: 72.9% vs 63.8%.

**Problems (DeepSeek-R1, "Unsuccessful Attempts"):** a "step" is hard to define for general reasoning; judging intermediate correctness is hard (model labels are unreliable, human labels do not scale); a neural PRM used as an RL reward invites **reward hacking** and needs retraining. R1 concluded PRMs help reranking and guided search but did not pay for their overhead in large-scale RL. Code or formal process verifiers (interwhen) avoid learned-RM hacking.""",
        "key_points": [
            "ORM: whole-solution correctness label; cheap but poor credit assignment and false positives",
            "PRM: per-step correctness; solution score = product (or min) of step probabilities",
            "Lightman et al.: PRM 78.2% vs ORM 72.4% vs majority 69.6% best-of-1860 on MATH; gap grows with N",
            "PRM800K: 800K human step labels; active learning on convincing wrong-answer solutions (2.6x data efficiency)",
            "R1 avoided PRMs: step definition, step labeling, reward hacking and retraining cost in large-scale RL",
        ],
        "links": [{"label": "Let's Verify Step by Step (arXiv)", "url": "https://arxiv.org/abs/2305.20050"}],
    },
    {
        "id": "rsn-sc-tot-bon",
        "type": "recall",
        "track": "reasoning",
        "concept": "Test-time compute",
        "title": "Self-consistency vs best-of-N vs Tree of Thoughts",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Compare self-consistency, best-of-N with a verifier, and Tree of Thoughts: what each needs, what failure each addresses, its cost profile, and evidence from the reading list. When would you pick each?""",
        "answer": r"""**Self-consistency:** N independent CoT samples, then a majority vote on extracted answers. Needs no verifier, just a comparable final answer. Fixes variance in single samples; cannot fix systematic errors. Parallel and embarrassingly cheap to serve because samples share the prompt prefix. On Game of 24 it barely helps: CoT-SC (k=100) got 9.0%.

**Best-of-N:** N samples ranked by an ORM, a PRM or an exact checker. Its ceiling is the verifier. With a learned verifier, large N over-optimizes it. With exact verifiers (unit tests, arithmetic) it is strong. PRM best-of-1860 reached 78.2% on MATH vs 69.6% for majority.

**Tree of Thoughts:** searches over *partial* states with a generator and an evaluator (LM value or vote), using BFS (b=5) or DFS with pruning and backtracking. Fixes the early-commitment failure: about 60% of CoT samples on Game of 24 were already dead after the first step. ToT got 74% vs 49% for CoT best-of-100. Cost: about 5.5k completion tokens per Game-of-24 task (≈100 CoT samples), 5–100x CoT tokens in general. interwhen measured ToT at 7–18x CoT tokens, collapsing on ZebraLogic (17.2%).

**Pick:** SC for cheap robustness when answers are extractable. BoN when a reliable verifier exists. Tree search when early decisions are decisive *and* partial states can be evaluated. Better still, process verification on a single trajectory (interwhen) when there is a sound state checker. Always compare at matched compute.""",
        "key_points": [
            "self-consistency: sample N CoTs and vote; no verifier; reduces variance but not systematic error",
            "best-of-N: verifier-bounded; learned verifiers get over-optimized at large N; exact checkers are strong",
            "ToT: search over partial states with LM evaluation, lookahead and backtracking; fixes early-commitment errors",
            "Game of 24: CoT-SC 9%, CoT best-of-100 49%, ToT (b=5) 74%; ToT costs ~100 CoT samples of tokens",
            "compare at matched compute; interwhen found ToT at 7-18x CoT tokens and collapsing on ZebraLogic",
        ],
    },
    {
        "id": "rsn-test-time-compute",
        "type": "recall",
        "track": "reasoning",
        "concept": "Test-time compute",
        "title": "Test-time compute scaling: axes and trade-offs",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Lay out the axes along which you can spend test-time compute on reasoning (parallel, sequential, search, verification) and the trade-offs between them. How would you allocate a fixed budget across questions of different difficulty?""",
        "answer": r"""**Axes:**
1. **Parallel**: N samples plus a vote or verifier. Latency-friendly and prefix-cache-friendly. Bounded by verifier quality and by correlated errors.
2. **Sequential**: longer thinking or revisions (R1-style long CoT, "Wait" budget forcing). Each step conditions on earlier ones, but errors compound and models overthink easy problems (an R1 limitation).
3. **Search**: tree or beam search over steps with a PRM or LM value. Fixes early commitment but costs many times CoT (ToT 5–100x) and needs evaluable partial states.
4. **Verifier compute**: spend tokens on checking, not generating. interwhen frames this as a separate axis: asynchronous process verification on one trajectory gave 87.7% pass^4 on τ²-telecom at about 97% of CoT tokens.
5. **Tool and retrieval calls**: FrugalRAG uses RL to make the agent *stop* searching once evidence suffices.

**Trade-offs:** tokens vs wall-clock (parallel helps latency, sequential hurts it); sound vs learned verifiers (hacking); the returns of each axis saturate; self-correction without feedback can *lower* accuracy (Huang et al.).

**Allocation:** make it adaptive. Estimate difficulty (agreement among a few samples, verifier confidence, early-answer stability) and stop early on easy items. Spend extra samples, search or retrieval on hard ones. Snell et al. (2024) found compute-optimal per-prompt allocation beats a fixed best-of-N, with the best strategy depending on difficulty. Always report accuracy against **matched compute** (tokens including verification), as interwhen's token % does.""",
        "key_points": [
            "parallel sampling + vote/verifier: good latency, limited by verifier and correlated errors",
            "sequential long CoT/revision: conditions on prior work but compounds errors and overthinks easy items",
            "search over partial states (ToT/beam+PRM): fixes early commitment at large token cost",
            "verification compute is its own axis: interwhen's single-trajectory process checks match CoT-level tokens with large gains",
            "allocate adaptively by estimated difficulty with early stopping; compare at matched compute",
        ],
    },
    {
        "id": "rsn-self-correction-works",
        "type": "recall",
        "track": "reasoning",
        "concept": "Self-correction & feedback",
        "title": "When does self-correction actually work?",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Under what conditions does iterative self-correction actually improve an LLM's reasoning? Cover feedback from execution and tools, external critics, process-level verification during generation, and training models to self-correct. How should such methods be evaluated fairly?""",
        "answer": r"""**Short answer:** correction helps when the signal that something is wrong comes from **outside the generator** and is informative. Intrinsic self-critique on reasoning mostly does not.

**Why intrinsic correction fails.** To review its own answer, the model must solve a verification problem with the same knowledge that produced the error, so its critique is only weakly correlated with correctness and mostly perturbs the answer. Huang et al. found reasoning accuracy often *drops* (GPT-3.5 on CommonSenseQA 75.8 → 38.1 after one round), with earlier gains traced to oracle stopping and weak baselines (see the paper card).

**What works:**
- **Execution and tool feedback:** unit tests and execution traces (Self-Debugging), search engines and code interpreters used to check claims (CRITIC). Reflexion turns such signals into verbal reflections kept in memory across attempts and reached 91% pass@1 on HumanEval vs 80% for GPT-4; because it writes its own tests, weak tests become false positives.
- **Sound external critics:** LLM-Modulo's plan validator lifted Blocksworld to 82% within 15 backprompting rounds. Soundness comes from the critic.
- **Process-level checks during generation:** interwhen verifies intermediate states and injects targeted feedback; in its probing study, feedback raised the probability of the correct answer by about 0.33 on Maze.
- **Training the model to self-correct:** SFT on correction traces suffers distribution mismatch or collapses to minimal edits. SCoRe uses multi-turn online RL on the model's own attempts and improved self-correction by 15.6% on MATH and 9.1% on HumanEval (Gemini models).
- Tasks where judging is easier than generating (style, safety, checkable constraints).

**Fair evaluation:** compare with self-consistency at an equal number of samples; give the first attempt the same information as the feedback prompt; never use the gold label to decide when to stop; report correct→incorrect flips as well as fixes.""",
        "key_points": [
            "intrinsic self-critique without an external signal rarely helps reasoning; the critique is weakly correlated with correctness",
            "execution/tool feedback works: tests and execution traces (Self-Debugging), tools (CRITIC), Reflexion's verbal memory (91% HumanEval), but self-written tests can be wrong",
            "sound external critics (LLM-Modulo, Blocksworld 82% in 15 rounds) and process-level verifiers (interwhen) give reliable feedback",
            "self-correction can be trained: SCoRe multi-turn RL (+15.6% MATH, +9.1% HumanEval) where SFT on correction traces mismatches or collapses",
            "fair evaluation: equal-sample self-consistency, equally informative first prompt, no oracle stopping, count flips in both directions",
        ],
        "links": [
            {"label": "Reflexion (arXiv)", "url": "https://arxiv.org/abs/2303.11366"},
            {"label": "SCoRe (arXiv)", "url": "https://arxiv.org/abs/2409.12917"},
        ],
    },
    {
        "id": "rsn-cot-faithfulness",
        "type": "recall",
        "track": "reasoning",
        "concept": "Self-correction & feedback",
        "title": "Chain-of-thought faithfulness",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""What does it mean for a chain of thought to be *unfaithful*? How has it been measured, and what does it imply for process supervision and process verification?""",
        "answer": r"""A CoT is **faithful** if it reflects the computation that actually produced the answer. It is unfaithful if it is a post-hoc rationalization: plausible text that the answer does not causally depend on, or that leaves out what actually drove the answer.

**Measurement (interventions on the trace or input):**
- *Biasing features*: add a cue such as reordering few-shot answers so the correct one is always "(A)", or a user-suggested answer. Models follow the cue while their CoTs rarely mention it (Turpin et al., 2023).
- *Trace perturbations*: truncate the CoT and force an early answer, insert a mistake, paraphrase, or replace it with filler tokens. If the answer does not change, the CoT was not load-bearing (Lanham et al., 2023). Reliance on CoT varied by task, and larger models were often *less* dependent on their stated reasoning.
- Hint-verbalization tests on reasoning models: models use hints without acknowledging them.

**Implications:**
- A PRM that rewards good-looking steps can be satisfied by rationalizations. Outcome-correct but process-wrong traces exist (the ORM false positives in Lightman et al.).
- Process verification is safest on **actions and extracted states** whose effects are real: tool calls, arithmetic, moves. interwhen checks those, and its write-tool calls are blocked before execution. The narrative around them needs no checking.
- Perturbation-based evaluations (DeduCE inserts correct premises into the trace; RE-IMAGINE mutates problems) probe whether the reasoning, not the recall, is doing the work.""",
        "key_points": [
            "faithful = stated reasoning reflects the causal computation; unfaithful = post-hoc rationalization",
            "biasing-feature tests: models follow injected cues (e.g. answer always (A)) without mentioning them",
            "trace interventions (truncation/early answering, inserted mistakes, paraphrase, filler) test whether CoT is load-bearing",
            "PRMs can reward plausible but non-causal steps",
            "verify actions and extracted states (tool calls, arithmetic) rather than narrative text",
        ],
    },
    {
        "id": "rsn-multihop-rag",
        "type": "recall",
        "track": "reasoning",
        "concept": "Multi-hop QA & RAG",
        "title": "Single-hop vs multi-hop RAG and interleaved retrieval",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Why does retrieve-then-read fail on multi-hop questions? Trace the progression IRCoT → Self-Ask → ReAct-style agents → Search-R1 → FrugalRAG, and say what each changes about *when* and *how much* to retrieve.""",
        "answer": r"""**Failure of one-shot retrieval:** the second hop's evidence is usually not lexically or semantically close to the question. "In what country was Lost Gravity manufactured?" needs "Mack Rides" first. What to retrieve next depends on what has been derived (IRCoT's argument). Shortcuts in datasets hide this: MuSiQue showed many HotpotQA questions are answerable without the bridge.

**Progression:**
- **IRCoT** (prompting): retrieve with the question, then alternate: generate one CoT sentence, use it as the next query. Up to 8 steps, 15 paragraphs. +11–21 recall points and up to +15 F1. Fixed loop, one LM call per sentence.
- **Self-Ask**: explicit "Follow up:" sub-questions that a search engine answers. The decomposition is parseable, so retrieval plugs in cleanly.
- **ReAct/agents**: the model decides when to call search among other tools. FrugalRAG found a DSPy-optimized ReAct with several sub-queries reached higher recall on HotpotQA (63.4) than Search-R1 (48.2).
- **Search-R1**: RL with an EM outcome reward teaches when to issue `<search>` mid-reasoning (retrieved tokens are masked from the loss). It reported a 24% average relative gain (7B) over RAG baselines, but on HotpotQA it issues few searches (1.28 on average).
- **FrugalRAG**: SFT a high-recall explorer, then RL to learn **when to stop**. About half the searches with similar or better answers, and searches scale with hop count.

**Metrics:** evaluate retrieval recall *and* answer accuracy (EM/F1 or LLM judge), plus cost (searches, tokens).""",
        "key_points": [
            "second-hop evidence depends on first-hop answers, so question-only retrieval misses it",
            "IRCoT: interleave one CoT sentence with retrieval using that sentence as the query (+11-21 recall points)",
            "Self-Ask/ReAct: explicit sub-questions or tool calls make search pluggable; tuned ReAct is a strong baseline",
            "Search-R1: outcome-reward RL teaches when to search, with retrieved-token loss masking",
            "FrugalRAG: RL learns when to stop retrieving, roughly halving searches",
        ],
    },
    {
        "id": "rsn-agent-benchmark-design",
        "type": "recall",
        "track": "reasoning",
        "concept": "Agents & tool use",
        "title": "Designing agent benchmarks: tau-bench lessons",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""You are designing an evaluation for a customer-support agent that follows a policy and uses tools. Using τ-bench and τ²-bench, what design choices make the evaluation faithful, and what are the known failure modes of the evaluation itself?""",
        "answer": r"""**Design choices:**
- **State-based reward:** compare the final database with an annotated goal state, plus required information in agent messages. This is objective and lets dialogue vary. It requires instructions written so that **only one outcome** is valid under the policy (τ-bench iterated instructions with agent runs to remove ambiguity).
- **Reliability metric:** report **pass^k** (all k i.i.d. trials succeed), not only pass@1. gpt-4o was above 60% pass^1 but under 25% pass^8 on retail.
- **Policy in context plus ablations:** removing the policy dropped gpt-4o airline pass^1 from 33.2 to 10.8 and retail only slightly, which shows which domains really test rule-following.
- **Simulated users:** LLM users with hidden goals. τ² constrains the user with **tools and observable state**, cutting simulator errors from 40% (12% critical) on τ-retail to 16% (6% critical).
- **Decomposed diagnosis (τ²):** no-user vs dual-control vs oracle-plan modes separate reasoning from communication and coordination. gpt-4.1 went 52% → 34% from no-user to dual control, and 73% with an oracle plan.
- **Controlled generation:** compositional task generators give coverage and tunable difficulty.

**Known failure modes:** state match is necessary but not sufficient (an agent can act without required confirmation, a policy violation the reward misses), which is why interwhen tracks compliance separately. Simulator errors inject label noise. Domains are simplified. Cost is high (~$200 per retail trial). Task counts are small (115/50), so confidence intervals matter.""",
        "key_points": [
            "reward from final DB state vs annotated goal state; instructions engineered to have a unique valid outcome",
            "pass^k measures consistency across i.i.d. trials (gpt-4o retail pass^8 < 25%)",
            "policy-removal ablations and failure taxonomies show what is actually tested",
            "tau2: user tools constrain the simulator (16% vs 40% error) and no-user/dual/oracle-plan modes separate reasoning from coordination",
            "state match misses process violations (e.g. no confirmation); simulator noise, small task counts and cost",
        ],
    },
    {
        "id": "rsn-invent-process-verification",
        "type": "intuition",
        "track": "reasoning",
        "concept": "Search & verifiers",
        "title": "Invent single-trajectory process verification",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""A reasoning agent produces long thinking traces interleaved with tool calls, some of which write to a production database. Its operations are governed by a 20-page natural-language policy. Final-answer checking catches violations only after irreversible writes; tree search multiplies cost by an order of magnitude; you have no trained PRM for this domain. Design a verification system that improves compliance at roughly the cost of a single chain of thought.""",
        "answer": r"""This is interwhen's design ("LLM-Process-Modulo"). It has three questions: when to intervene, how to verify, how to intervene.

**Offline, how to verify:** have a frontier LLM turn each policy rule into a **code verifier**, plus a map from trace states (e.g. a `cancel_order` call) to applicable verifiers. Rules are three-valued: satisfied, violated, or unknown until there is enough information. For guarantees, generate a **Lean** spec, a verifier and a machine-checked proof that verifier ⇔ spec, so humans review only the spec. Add rules mined from a few failing traces when the policy turns out to be incomplete.

**Online, when to intervene:** cut the stream at cheap markers ("\n\n", "Wait", tool calls). At each boundary **fork** the model (or a 3B extractor) with an extraction prompt to pull out the state variables the verifiers need. Parse tool calls with regex.

**Online, how to intervene:** run the verifiers **asynchronously**, so the main generation continues and correct traces pay almost no latency. On a violation, halt, roll back to the fork point, and inject the verifier's text feedback (as a "Wait..." in the reasoning or as a tool response). **Write** tool calls are checked synchronously, before execution. After a retry cap (5), **abstain**. That makes the system sound modulo extraction errors.

Reported effect: τ²-bench telecom pass^4 went from 32% to 87.7% for Qwen3-30B at about 97% of CoT tokens. Open risk: **completeness**, i.e. implicit rules the verifiers do not encode.""",
        "key_points": [
            "verify intermediate states of a single trajectory instead of only final answers or many branches",
            "offline: LLM compiles policy rules into code verifiers (optionally Lean spec + proof of equivalence), three-valued T/F/Unknown",
            "online: fork the model at step boundaries to extract state variables; run verifiers asynchronously",
            "on violation roll back to the fork point and inject feedback; block write tool calls until verified; abstain after max retries",
            "sound by construction (modulo extraction); completeness of the verifier set is the main risk",
        ],
    },
    {
        "id": "rsn-memorization-vs-reasoning",
        "type": "recall",
        "track": "reasoning",
        "concept": "Evaluation",
        "title": "Separating reasoning from memorization in evaluations",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""How do the papers on the reading list try to separate genuine reasoning from recall of training data? Compare the perturbation strategies of LLM-Modulo (Mystery Blocksworld), Self-Ask (Compositional Celebrities, Bamboogle), MuSiQue, DeduCE and RE-IMAGINE, and their blind spots.""",
        "answer": r"""All of them change the problem so a memorized answer or solution path no longer works, while keeping the reasoning required the same or controlled.

- **Obfuscation (Mystery Blocksworld, LLM-Modulo):** rename actions and objects. Classical planners are unaffected. GPT-4-class models fall to about 0–4%, pointing to approximate retrieval of plans.
- **Novel compositions (Self-Ask):** Compositional Celebrities combines individually well-known facts in improbable ways, and Bamboogle keeps only questions where a search engine's featured snippet was wrong. The compositionality gap stays around 40% across GPT-3 scales.
- **Connected construction (MuSiQue):** build multi-hop questions bottom-up and filter out any whose hops can be skipped. Reduce train–test leakage at the single-hop level and add hard distractors and unanswerable contrast questions.
- **Value perturbation + partial traces (DeduCE):** mutate GSM8K variable values through a code template, then give k correct steps and test inference l hops ahead. Original problems sit at ~1 consistency (masked by memorization). Perturbed ones decay 15–30% from 1 to 5 hops.
- **Symbolic mutation ladder (RE-IMAGINE):** convert to code, mutate the computation graph (Level 2: SampleValues, UselessInfo; Level 3: AddDependence, InsertConditional, CounterFactual), and translate back. About a 10% drop on SampleValues for nearly all models, and larger Level-3 drops.

**Blind spots:** mutations can change difficulty or naturalness; LLM-based translation adds label noise (RE-IMAGINE hand-checked invalid rates of 0–6.7%); published perturbation sets can leak into future training (Self-Ask flags this for its GPT-4 measurement); and accuracy drops show *that* reasoning fails, not *why*, which DeduCE's premise/hop decomposition targets.""",
        "key_points": [
            "Mystery Blocksworld: obfuscated names leave planners unaffected but collapse LLM plan accuracy",
            "Self-Ask: improbable compositions of known facts (CC) and search-engine-filtered Bamboogle; ~40% compositionality gap",
            "MuSiQue: bottom-up composition with connected-reasoning filters and leakage reduction",
            "DeduCE: value-perturbed problems with k given steps; consistency decays 15-30% from 1 to 5 hops",
            "RE-IMAGINE: symbolic mutations across levels; ~10% drop on SampleValues, larger at Level 3",
            "blind spots: difficulty/naturalness shifts, LLM translation noise, future leakage, accuracy drops do not explain why",
        ],
    },
    # ================================================================== Added in the 2026-12 quality pass
    {
        "id": "rsn-ms-step-labels",
        "type": "code",
        "track": "reasoning",
        "concept": "Search & verifiers",
        "title": "Monte Carlo process labels (Math-Shepherd style)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Label the steps of one solution **without human annotators**. For each step prefix $i$ (the solution truncated after step $i$), a completer model sampled several continuations; `rollouts[i]` lists whether each continuation reached the gold answer.

```python
ms_step_labels(rollouts, agg) -> (hard, soft, first_error, score)
```
- `hard[i]` = 1 if **any** rollout from prefix $i$ reached the gold answer, else 0 (ints).
- `soft[i]` = fraction of rollouts from prefix $i$ that reached it (floats).
- `first_error` = index of the first step with `hard == 0`, or `None`.
- `score` aggregates the **soft** labels into a solution score: `agg` is `"min"`, `"prod"` or `"last"`.

Every `rollouts[i]` is non-empty; entries are bools or 0/1.

**Example**
```
ms_step_labels([[1,1,1,1], [1,1,0,0], [1,0,0,0]], "prod")
  -> ([1, 1, 1], [1.0, 0.5, 0.25], None, 0.125)
```""",
        "starter": "def ms_step_labels(rollouts, agg):\n    import numpy as np\n    pass\n",
        "solution": r"""def ms_step_labels(rollouts, agg):
    import numpy as np
    soft = [float(np.mean([bool(r) for r in rs])) for rs in rollouts]
    hard = [int(any(bool(r) for r in rs)) for rs in rollouts]
    first_error = next((i for i, h in enumerate(hard) if h == 0), None)
    if agg == "min":
        score = min(soft)
    elif agg == "prod":
        score = float(np.prod(soft))
    else:
        score = soft[-1]
    return hard, soft, first_error, float(score)
""",
        "tests": [
            {"call": "ms_step_labels([[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]], 'prod')", "expect": "([1, 1, 1], [1.0, 0.5, 0.25], None, 0.125)"},
            {"call": "ms_step_labels([[1, 0, 1, 1, 0, 1, 0, 1], [0, 0, 0, 1, 0, 0, 0, 0], [0] * 8], 'min')", "expect": "([1, 1, 0], [0.625, 0.125, 0.0], 2, 0.0)"},
            {"call": "[ms_step_labels([[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]], a)[3] for a in ('min', 'prod', 'last')]", "expect": "[0.25, 0.125, 0.25]", "hidden": True},
            {"call": "ms_step_labels([[False] * 4, [True, False, False, False]], 'last')", "expect": "([0, 1], [0.0, 0.25], 0, 0.25)", "hidden": True},
            {"call": "ms_step_labels([[1] * 9 + [0]] * 10, 'prod')[3], ms_step_labels([[1] * 9 + [0]] * 10, 'min')[3]", "expect": "(0.9 ** 10, 0.9)", "hidden": True},
            {"call": "ms_step_labels([[True, True]], 'min')", "expect": "([1], [1.0], None, 1.0)", "hidden": True},
        ],
        "answer": r"""One pass per step: the mean of the rollout outcomes is the soft label, `any` is the hard label. Labelling costs (number of steps) × N completions per solution, which dominates everything else.

**What the label estimates.** Math-Shepherd (Wang et al., 2024) trains a PRM on these automatic labels instead of human ones. A soft label is a Monte Carlo estimate of the prefix's **value under the completer policy**: the probability that this completer finishes correctly from here. That is not the same as "the step is correct":
- a strong completer can recover from a wrong step (false positive);
- a weak completer can fail from a correct prefix (false negative);
- hard labels become more optimistic as N grows, since one lucky rollout is enough.

Math-Shepherd scored a solution by the **minimum** step score. With Mistral-7B it reported GSM8K 77.9 → 84.1 and MATH 28.6 → 33.0 from step-by-step PPO, and 89.1 / 43.5 when used as a verifier for reranking.

**Aggregation trade-offs** (hidden test): the product penalizes long solutions ($0.9^{10}\approx 0.35$), min looks only at the weakest step, and last uses only the final prefix's value. Lightman et al. used the product with human labels; Snell et al. found the last-step score worked best for their PRM.

**Cheaper labelling.** If values are roughly monotone along the trajectory, the first error can be located by binary search over prefixes (OmegaPRM) instead of rolling out from every step.""",
        "source": "https://arxiv.org/abs/2312.08935",
        "links": [{"label": "Math-Shepherd (arXiv)", "url": "https://arxiv.org/abs/2312.08935"}],
    },
    {
        "id": "rsn-judge-position-consistency",
        "type": "code",
        "track": "reasoning",
        "concept": "Evaluation",
        "title": "Position-consistent pairwise LLM judging",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""An LLM judge compares answers A and B twice: once shown as (A, B) and once swapped as (B, A). Each verdict is **positional**: `"first"`, `"second"` or `"tie"`.

```python
judge_swap(pairs) -> (verdicts, consistency, first_rate, win_rate_a)
```
- `pairs`: list of `(v_ab, v_ba)`. Map back to answer labels: in `v_ab`, first→`"A"`, second→`"B"`; in `v_ba`, first→`"B"`, second→`"A"`; tie→`"tie"`.
- `verdicts[i]`: the mapped label if both orders agree, else `"tie"` (conservative aggregation).
- `consistency`: fraction of pairs whose two mapped labels agree (two ties agree).
- `first_rate`: fraction of the **non-tie** raw judgments (over both orders) that chose `"first"`; 0.5 if there are none.
- `win_rate_a`: (number of `"A"` verdicts + 0.5 × number of `"tie"` verdicts) / number of pairs.

**Example**
```
judge_swap([("first","second"), ("first","first"), ("second","first"), ("tie","second")])
  -> (["A", "tie", "B", "tie"], 0.5, 0.5714, 0.5)     # 4 of 7 non-tie judgments said "first"
```""",
        "starter": "def judge_swap(pairs):\n    import numpy as np\n    pass\n",
        "solution": r"""def judge_swap(pairs):
    m_ab = {"first": "A", "second": "B", "tie": "tie"}
    m_ba = {"first": "B", "second": "A", "tie": "tie"}
    verdicts, agree, firsts, nontie = [], 0, 0, 0
    for v_ab, v_ba in pairs:
        x, y = m_ab[v_ab], m_ba[v_ba]
        if x == y:
            agree += 1
            verdicts.append(x)
        else:
            verdicts.append("tie")
        for v in (v_ab, v_ba):
            if v != "tie":
                nontie += 1
                firsts += v == "first"
    n = len(pairs)
    first_rate = firsts / nontie if nontie else 0.5
    win_a = (verdicts.count("A") + 0.5 * verdicts.count("tie")) / n
    return verdicts, agree / n, first_rate, win_a
""",
        "tests": [
            {"call": "judge_swap([('first', 'second'), ('first', 'first'), ('second', 'first'), ('tie', 'second')])", "expect": "(['A', 'tie', 'B', 'tie'], 0.5, 4 / 7, 0.5)"},
            {"call": "judge_swap([('second', 'first'), ('second', 'first')])", "expect": "(['B', 'B'], 1.0, 0.5, 0.0)"},
            {"call": "judge_swap([('first', 'first')] * 5)", "expect": "(['tie'] * 5, 0.0, 1.0, 0.5)", "hidden": True},
            {"call": "judge_swap([('tie', 'tie'), ('tie', 'tie')])", "expect": "(['tie', 'tie'], 1.0, 0.5, 0.5)", "hidden": True},
            {"call": "judge_swap([('first', 'second'), ('first', 'second'), ('first', 'second'), ('second', 'second')])", "expect": "(['A', 'A', 'A', 'tie'], 0.75, 3 / 8, 0.875)", "hidden": True},
        ],
        "answer": r"""Map each verdict back to answer labels before comparing; then aggregation, consistency and the position statistic are counts. $O(n)$.

**Why swap.** LLM judges have documented biases (Zheng et al., 2023, MT-bench / Chatbot Arena):
- **Position bias:** the verdict depends on presentation order. Even GPT-4 gave the same verdict after swapping only about 65% of the time in their test, and weaker judges much less.
- **Verbosity bias:** longer, list-padded answers get preferred.
- **Self-enhancement:** a judge may favour its own model's outputs.
- **Limited reasoning:** judges mis-grade maths they could solve, unless given a reference answer or asked to solve first.

Strong judges still agreed with human preferences over 80% of the time, about the human–human level, which is why the method is used at all.

**Mitigations.** Judge both orders and call disagreements a tie (this item), or average the two scores; few-shot examples and chain-of-thought or reference-guided grading for maths; a judge from a different model family to avoid self-preference; length-controlled win rates (regress out the length difference, as in AlpacaEval-LC); and periodic calibration against human labels, reported with an agreement statistic such as Cohen's $\kappa$.

**Reading the outputs.** `consistency` is the judge's reliability on this data; `first_rate` far from 0.5 measures position bias directly; a win rate computed from only one order can swing wildly between the two orders.""",
        "source": "https://arxiv.org/abs/2306.05685",
        "links": [{"label": "Zheng et al. 2023 (LLM-as-a-judge)", "url": "https://arxiv.org/abs/2306.05685"}],
    },
    {
        "id": "rsn-toolformer-filter",
        "type": "code",
        "track": "reasoning",
        "concept": "Agents & tool use",
        "title": "Toolformer's self-supervised tool-call filter",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Toolformer labels its own training data: it inserts a candidate API call at position $i$ of a text, executes it, and keeps the call only if it makes the following tokens easier to predict. Implement the keep/reject decision.

```python
toolformer_keep(L_none, L_call, L_result, tau) -> (keep, L_minus, L_plus)
```
- Each argument `L_*` is a list of per-token negative log-likelihoods for the tokens after position $i$ (all the same length $T$), computed with: no call (`L_none`), the call text but no result (`L_call`), and the call with its result (`L_result`).
- Weights decay with distance: $\tilde w_t = \max(0,\ 1 - 0.2t)$ for $t = 0, 1, \dots$, normalized by their total over all $t \ge 0$ (which is 3), so $w = [1, .8, .6, .4, .2]/3$ and 0 after $t = 4$.
- Weighted loss $L(z) = \sum_{t<T} w_t\,L_z[t]$. Let $L^+ = L(\text{result})$ and $L^- = \min\big(L(\text{none}), L(\text{call})\big)$.
- Keep the call iff $L^- - L^+ \ge \tau$.

**Example**
```
toolformer_keep([2, 1, .5, .5, .5], [1.8, 1, .5, .5, .5], [.2, .4, .5, .5, .5], 1.0)
  -> (False, 1.06667, 0.37333)       # reduction 0.693 < 1.0
```""",
        "starter": "def toolformer_keep(L_none, L_call, L_result, tau):\n    import numpy as np\n    pass\n",
        "solution": r"""def toolformer_keep(L_none, L_call, L_result, tau):
    import numpy as np
    def wloss(L):
        L = np.asarray(L, dtype=float)
        w = np.maximum(0.0, 1.0 - 0.2 * np.arange(len(L))) / 3.0
        return float(w @ L)
    L_plus = wloss(L_result)
    L_minus = min(wloss(L_none), wloss(L_call))
    return bool(L_minus - L_plus >= tau), L_minus, L_plus
""",
        "tests": [
            {"call": "toolformer_keep([2, 1, .5, .5, .5], [1.8, 1, .5, .5, .5], [.2, .4, .5, .5, .5], 1.0)", "expect": "(False, 3.2 / 3, 1.12 / 3)"},
            {"call": "toolformer_keep([2, 1, .5, .5, .5], [1.8, 1, .5, .5, .5], [.2, .4, .5, .5, .5], 0.5)", "expect": "(True, 3.2 / 3, 1.12 / 3)"},
            {"call": "toolformer_keep([3, 3], [1, 1], [1, 1], 0.5)", "expect": "(False, 0.6, 0.6)", "hidden": True},
            {"call": "toolformer_keep([1] * 7, [1] * 7, [1] * 5 + [0, 0], 0.1)", "expect": "(False, 1.0, 1.0)", "hidden": True},
            {"call": "toolformer_keep([1.5], [1.5], [0.], 0.45)", "expect": "(True, 0.5, 0.0)", "hidden": True},
            {"call": "toolformer_keep([1, 1, 1], [2, 2, 2], [0, 0, 0], 0.75)", "expect": "(True, 0.8, 0.0)", "hidden": True},
        ],
        "answer": r"""Build the decaying weights, take three weighted sums, and compare. $O(T)$.

**Why compare against the best of "no call" and "call without result".** If writing the call text alone already lowers the loss (the call acts like a hint or a topic marker), the *result* is not what helps, and training on it would teach the model to emit pointless calls (hidden test). The decaying weights focus credit on the tokens right after the call, where the result should matter.

**The pipeline** (Schick et al., 2023, on GPT-J): (1) prompt the model with a few demonstrations to propose API calls at positions where it assigns high probability to starting a call; (2) execute them (question answering, Wikipedia search, calculator, calendar, machine translation); (3) keep calls that pass this filter; (4) fine-tune the same model on the text with the surviving calls inserted. Because the data is the model's own pretraining text, it learns *when* a tool helps without losing language-modelling ability, and without human tool-use labels.

**Limits.** Calls are independent (no chaining or interactive search), the filter only sees next-token loss, and most sampled calls are discarded. Modern function calling instead trains on structured tool-call traces (often from stronger models) and RL with task rewards, but the idea of keeping a call only when its result helps survives in many data pipelines.""",
        "source": "https://arxiv.org/abs/2302.04761",
        "links": [{"label": "Toolformer (arXiv)", "url": "https://arxiv.org/abs/2302.04761"}],
    },
    {
        "id": "rsn-why-cot-works",
        "type": "intuition",
        "track": "reasoning",
        "concept": "Chain of thought",
        "title": "Why do intermediate tokens help a fixed-depth transformer?",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""A transformer with a fixed number of layers must output the answer to a long multi-step problem (iterated composition, multi-digit arithmetic) as its very next token, and it fails. Propose a change at inference time that lets the same weights solve it, explain *why* it works in terms of computation, and say what evidence separates "the steps do useful work" from "the model just gets more tokens". Where does the idea not help?""",
        "answer": r"""**Idea: let the model write intermediate steps (chain of thought).** Each generated token costs one forward pass of fixed depth, and the next pass can read it back. Emitting $T$ tokens therefore turns a constant-depth circuit into a recurrence with $T$ serial steps: the scratchpad is working memory, and generation is a loop.

**Theory.**
- Without CoT, constant-depth transformers with bounded precision sit in shallow parallel circuit classes (TC$^0$; AC$^0$ with constant-bit precision), so inherently serial problems are out of reach unless the model grows with the input (Li et al., 2024; Feng et al., 2023 for arithmetic and equation solving).
- With $T$ CoT steps, a constant-depth transformer can simulate any boolean circuit of size $T$ (Li et al., 2024). Merrill & Sabharwal (2024) show the power depends on the number of steps: a linear number reaches all regular languages, a polynomial number gives exactly P.

**Evidence that the content matters, not the token count.** Wei et al. (2022) ablated CoT: writing only the equation, emitting dots of the same length as the reasoning (extra compute, no content), or giving the reasoning *after* the answer all failed to recover CoT's gain. Filler tokens can help only in narrow settings with specially designed training (Pfau et al., 2024). Gains also appeared only at large scale, consistent with the model needing to produce correct steps.

**Where it does not help.** A meta-analysis plus 20 datasets and 14 models (Sprague et al., 2024) found the gains concentrate on maths and symbolic logic; on MMLU, CoT barely helps unless the question or answer contains "=". Much of the gain is symbolic execution, which a real solver or interpreter does better. And the stated steps need not be the computation the model actually uses (faithfulness).""",
        "key_points": [
            "each emitted token adds one more serial forward pass; CoT turns fixed depth into a recurrence with T steps",
            "without CoT, bounded-precision constant-depth transformers are limited to shallow circuit classes (TC0 / AC0), so serial problems fail",
            "with T CoT steps they can simulate size-T circuits; linear steps give regular languages, polynomial steps give P",
            "ablations: equation-only, length-matched dots and reasoning-after-answer do not recover CoT gains; filler tokens help only with special training",
            "gains concentrate on math/symbolic tasks (little on MMLU without '='); a symbolic solver does better",
        ],
        "source": "https://arxiv.org/abs/2402.12875",
        "links": [
            {"label": "Li et al. 2024 (CoT and serial problems)", "url": "https://arxiv.org/abs/2402.12875"},
            {"label": "Sprague et al. 2024 (To CoT or not to CoT)", "url": "https://arxiv.org/abs/2409.12183"},
        ],
    },
    {
        "id": "rsn-cot-prompting-variants",
        "type": "recall",
        "track": "reasoning",
        "concept": "Chain of thought",
        "title": "Zero-shot CoT, least-to-most and program-aided reasoning",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Compare few-shot chain of thought, zero-shot CoT ("Let's think step by step"), least-to-most prompting, and program-aided reasoning (PAL). What failure does each address, how does each work, and what evidence supports it?""",
        "answer": r"""**Few-shot CoT** (Wei et al., 2022): exemplars with worked reasoning before the answer. Gains emerge only in large models.

**Zero-shot CoT** (Kojima et al., 2022): no exemplars. Stage 1 appends "Let's think step by step" to extract reasoning; stage 2 appends an answer trigger to extract a clean final answer. With text-davinci-002 it lifted MultiArith from 17.7% to 78.7% and GSM8K from 10.4% to 40.7%. Few-shot CoT remained better, and the effect again needs scale. Addresses: no task-specific demonstrations.

**Least-to-most** (Zhou et al., 2023): stage 1 decomposes the problem into simpler subproblems; stage 2 solves them in order, feeding earlier answers forward. Addresses **easy-to-hard generalization**: CoT exemplars cannot show solutions longer than themselves. On SCAN's length split it reached about 99.7% accuracy where CoT got about 16%.

**PAL / program of thought** (Gao et al., 2023): the model writes a Python program and an interpreter executes it. It separates *planning* (the LM) from *execution* (exact arithmetic). It beat CoT on GSM8K (72.0% with Codex vs 56.9% for PaLM-540B CoT) and held up much better on GSM-Hard, where numbers are replaced by large values (about 61% vs about 20%). Having the LM produce the answer without running the code removes most of the gain, so the interpreter, not the code format, is the cause.

**Pattern.** All four make the decomposition explicit; they differ in who executes it (the LM, the LM step by step, or a tool). Their errors differ too: CoT fails on execution slips, least-to-most on bad decompositions, PAL on wrong programs. Sampling and voting (self-consistency) stack on top of any of them.""",
        "key_points": [
            "few-shot CoT: worked exemplars; emergent with scale",
            "zero-shot CoT: 'Let's think step by step' plus an answer-extraction stage; MultiArith 17.7 -> 78.7, GSM8K 10.4 -> 40.7 (text-davinci-002)",
            "least-to-most: decompose then solve subproblems sequentially; easy-to-hard generalization (SCAN length split ~99.7% vs ~16% CoT)",
            "PAL: LM writes a program, interpreter executes; GSM8K 72.0 vs 56.9 CoT; robust on GSM-Hard; gain comes from execution",
        ],
        "source": "https://arxiv.org/abs/2211.10435",
        "links": [
            {"label": "Kojima et al. 2022 (zero-shot CoT)", "url": "https://arxiv.org/abs/2205.11916"},
            {"label": "Zhou et al. 2022 (least-to-most)", "url": "https://arxiv.org/abs/2205.10625"},
            {"label": "Gao et al. 2022 (PAL)", "url": "https://arxiv.org/abs/2211.10435"},
        ],
    },
    {
        "id": "rsn-coverage-scaling",
        "type": "recall",
        "track": "reasoning",
        "concept": "Test-time compute",
        "title": "Repeated sampling: coverage scaling and the verification gap",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""How does coverage (the fraction of problems solved by at least one of $k$ samples) scale with $k$, and why does that gain turn into accuracy in some domains but not others? Discuss "Large Language Monkeys" and what it implies for choosing between one strong model and many samples of a cheaper one.""",
        "answer": r"""**Coverage scales smoothly.** Brown et al. (2024) found coverage grows roughly log-linearly with the number of samples over four orders of magnitude, well fit by an exponentiated power law $c(k)\approx\exp(a k^{b})$. On SWE-bench Lite, DeepSeek-Coder-V2-Instruct went from 15.9% of issues solved with one sample to 56% with 250 samples, above the then single-sample state of the art of 43%.

**Why it is log-linear.** Per-problem success is $1-(1-p_i)^k$. Easy problems saturate quickly; the curve's tail is set by the distribution of small $p_i$, so each 10× in samples picks up the next band of hard problems.

**The verification gap.** Coverage is not accuracy; you still have to pick the right sample.
- With an **automatic verifier** (unit tests, proof checkers), coverage converts into accuracy directly.
- Without one, **majority voting and reward models plateau** after a few hundred samples while coverage keeps climbing: voting picks the mode, which stays wrong when the correct answer is rare, and learned verifiers fail to find needles.
- Imperfect verifiers cap the gain: flaky or weak tests create false positives and false negatives.

**Implications.**
- Under a cost budget, several samples from a cheaper model can beat one sample from a stronger model when a verifier exists.
- Report pass@k with the unbiased estimator, and separate coverage from selection accuracy.
- Investing in verifiers (tests, formal checkers, better PRMs) is how sampling compute pays off.""",
        "key_points": [
            "coverage grows roughly log-linearly with samples over four orders of magnitude; fit by an exponentiated power law",
            "SWE-bench Lite: DeepSeek-Coder-V2 15.9% with 1 sample -> 56% with 250 (single-sample SOTA 43%)",
            "coverage becomes accuracy only with an automatic verifier; majority vote and reward models plateau after a few hundred samples",
            "log-linear shape comes from the spread of per-problem success rates: 1 - (1 - p_i)^k",
            "many cheap samples plus a verifier can beat one expensive sample; invest in verifiers",
        ],
        "source": "https://arxiv.org/abs/2407.21787",
        "links": [{"label": "Brown et al. 2024 (Large Language Monkeys)", "url": "https://arxiv.org/abs/2407.21787"}],
    },
    {
        "id": "rsn-compute-optimal-ttc",
        "type": "recall",
        "track": "reasoning",
        "concept": "Test-time compute",
        "title": "Compute-optimal test-time scaling (Snell et al.)",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Snell et al. (2024) asked how best to spend a fixed test-time budget. What two mechanisms did they compare, how did they condition on question difficulty, what did they find about beam search vs best-of-N and about sequential revisions vs parallel samples, and when does test-time compute substitute for a larger model?""",
        "answer": r"""**Two mechanisms.** (1) **Search against a verifier:** best-of-N, beam search and lookahead search guided by a dense process reward model. (2) **Changing the proposal distribution:** a model fine-tuned to **revise** its previous answers sequentially.

**Difficulty.** Questions are binned by difficulty, estimated from the model's own success rate on many samples (oracle) or from the PRM's average score (predicted, usable at test time). The best strategy is chosen per bin.

**Findings.**
- **Beam search vs best-of-N:** PRM-guided beam search helps most at low budgets and on medium-hard questions. On easy questions at high budgets it can do *worse* than best-of-N, because the stronger optimizer exploits PRM errors (repetitive or overly short solutions), a test-time form of reward over-optimization. The hardest questions barely improve with either.
- **Revisions vs parallel:** easy questions prefer purely sequential revisions (the first answer is close; refine it); harder questions do best with a mix of parallel samples and sequential revisions.
- **Compute-optimal allocation** (pick the strategy per difficulty bin) beat a best-of-N baseline with **more than 4× less compute**.

**Substitution for parameters.** In a FLOPs-matched comparison, a smaller model with test-time compute beat a **14× larger** model on questions where the small model already had non-trivial success. It did not on the hardest questions, or when inference load is large relative to pretraining compute: there, pretraining compute is the better buy. Test-time and pretraining compute are not interchangeable one-for-one.

**Takeaway for system design:** estimate difficulty cheaply, allocate adaptively, and keep the verifier's exploitability in mind when you strengthen the search.""",
        "key_points": [
            "two levers: search against a dense PRM verifier (best-of-N, beam, lookahead) and revising the proposal distribution (sequential revisions)",
            "condition on difficulty bins estimated from sample success rate or predicted PRM score",
            "beam search wins at low budgets / medium-hard questions but over-optimizes the PRM on easy questions at high budget",
            "easy questions favour sequential revisions, hard ones a parallel/sequential mix; compute-optimal allocation >4x more efficient than best-of-N",
            "FLOPs-matched: small model + test-time compute beats a 14x larger model only where it has non-trivial success; not on the hardest questions",
        ],
        "source": "https://arxiv.org/abs/2408.03314",
        "links": [{"label": "Snell et al. 2024 (arXiv)", "url": "https://arxiv.org/abs/2408.03314"}],
    },
    {
        "id": "rsn-swe-bench-eval",
        "type": "recall",
        "track": "reasoning",
        "concept": "Agents & tool use",
        "title": "Evaluating coding agents: SWE-bench, its validity, and the agent interface",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""How is SWE-bench built and scored? What validity problems did later audits find? And what did SWE-agent show about how the agent's tool interface affects results?""",
        "answer": r"""**Construction.** Real GitHub issues paired with the pull requests that resolved them: 2,294 task instances from 12 popular Python repositories. The model gets the issue and the repository and must produce a patch.

**Scoring.** The patch must apply, the tests the reference PR made pass (**FAIL_TO_PASS**) must now pass, and the existing tests (**PASS_TO_PASS**) must still pass. The metric is % resolved. Subsets: Lite (cheaper) and Verified (500 tasks screened by human annotators for well-specified issues and fair tests).

**Validity problems** (SWE-Bench+ audit of SWE-agent + GPT-4's successful patches):
- **Solution leakage:** 32.67% of "successful" patches had the fix described in the issue text or comments.
- **Weak tests:** 31.08% passed only because the tests were too weak to check correctness.
- Filtering these dropped the resolve rate from 12.47% to 3.97%. The same problems were reported for Lite and Verified.
- **Contamination:** over 94% of issues predate the models' knowledge cutoffs.
- Flaky tests add noise to both success and failure.

**Agent–computer interface** (SWE-agent, Yang et al., 2024). Designing tools for the model, not reusing human shells, mattered as much as the model: a windowed file viewer instead of `cat`, search commands that cap and summarise results, an edit command that runs a linter and rejects syntactically broken edits, and collapsing old observations to save context. Removing these tools (e.g. shell-only) cost several points of resolve rate on SWE-bench Lite.

**Evaluation lessons.** Report the scaffold with the model; audit passing patches, not only failing ones; use held-out or post-cutoff issues; strengthen tests; rerun flaky tests; give confidence intervals, since subsets are small.""",
        "key_points": [
            "SWE-bench: 2,294 real issue/PR tasks from 12 Python repos; model writes a patch for the repository",
            "resolved = patch applies, FAIL_TO_PASS tests pass and PASS_TO_PASS tests still pass; Lite and human-screened Verified subsets",
            "SWE-Bench+: 32.67% of successes leaked the solution in the issue, 31.08% passed weak tests; 12.47% -> 3.97% after filtering",
            "contamination: >94% of issues predate model cutoffs; flaky tests add noise",
            "SWE-agent: tool interface design (windowed viewer, capped search, linted edits, collapsed history) changes resolve rates substantially",
        ],
        "source": "https://arxiv.org/abs/2410.06992",
        "links": [
            {"label": "SWE-bench (arXiv)", "url": "https://arxiv.org/abs/2310.06770"},
            {"label": "SWE-Bench+ (arXiv)", "url": "https://arxiv.org/abs/2410.06992"},
            {"label": "SWE-agent (arXiv)", "url": "https://arxiv.org/abs/2405.15793"},
        ],
    },
    {
        "id": "rsn-lost-in-middle-vs-rag",
        "type": "recall",
        "track": "reasoning",
        "concept": "Multi-hop QA & RAG",
        "title": "Lost in the middle, and long context vs RAG",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""How does a long-context model's accuracy depend on where the relevant passage sits in its input? What does that imply for building RAG prompts? And when should a system use RAG versus simply putting everything into a long-context model?""",
        "answer": r"""**Lost in the middle** (Liu et al., 2023). In multi-document QA with one relevant passage among distractors, accuracy is **U-shaped** in the passage's position: best at the very beginning or end, worst in the middle. With 20 documents, GPT-3.5-Turbo's accuracy with the answer in the middle fell below its closed-book accuracy (no documents at all). Extended-context variants were not better at *using* their context. A synthetic key–value retrieval task showed the same effect.

**Implications for RAG prompts.**
- Retrieve fewer, better passages: adding documents raises retriever recall long after reader accuracy has saturated.
- Rerank and place the strongest evidence first (or last), not in the middle.
- Summarize or compress passages; for multi-hop questions, retrieve iteratively so each step's context stays short.
- Measure the reader separately from the retriever (answer accuracy vs recall@k).

**Long context vs RAG** (Li et al., 2024). Given enough resources, long-context models beat RAG on average, but RAG is far cheaper because it processes only a few passages. **Self-Route** gets most of both: answer with RAG first and let the model declare the query unanswerable from the retrieved chunks; only then fall back to the full long context. It performed comparably to long context at a much lower cost, since most queries are answerable from retrieved chunks. RAG's typical failures are multi-step questions, broad or implicit questions, and questions whose evidence is spread across the document.

**Rule of thumb:** RAG plus reranking for large, changing corpora and cost-sensitive serving; long context (with caching) for a single document that must be read as a whole; route per query when both are available.""",
        "key_points": [
            "U-shaped accuracy vs position of the relevant passage: best at start/end, worst in the middle",
            "with 20 documents GPT-3.5-Turbo's middle-position accuracy fell below closed-book; longer-context variants did not use context better",
            "RAG implications: fewer better passages, rerank and place evidence at the edges, measure reader and retriever separately",
            "long context beats RAG on average with enough resources, but RAG is much cheaper",
            "Self-Route: try RAG with an 'unanswerable' option, fall back to long context; near-LC quality at much lower cost",
        ],
        "source": "https://arxiv.org/abs/2307.03172",
        "links": [
            {"label": "Liu et al. 2023 (Lost in the Middle)", "url": "https://arxiv.org/abs/2307.03172"},
            {"label": "Li et al. 2024 (RAG or long context? Self-Route)", "url": "https://arxiv.org/abs/2407.16833"},
        ],
    },
    {
        "id": "rsn-adaptive-retrieval",
        "type": "recall",
        "track": "reasoning",
        "concept": "Multi-hop QA & RAG",
        "title": "Adaptive retrieval: when to retrieve (popularity, FLARE, Self-RAG)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Always retrieving can hurt. Describe three ways to decide *when* to retrieve: entity popularity (Mallen et al.), confidence-triggered retrieval during generation (FLARE), and learned reflection tokens (Self-RAG). How does each make the decision, and what are the trade-offs?""",
        "answer": r"""**Why not always retrieve.** Retrieved passages can be irrelevant or misleading, and models already know popular facts. Mallen et al. (2023, PopQA) found that parametric knowledge is reliable for popular entities but poor on the long tail, where scaling the model helped little and retrieval helped a lot. For popular entities retrieval sometimes turned a correct answer into a wrong one.

**1. Popularity threshold.** Retrieve only when the question's entity is rare (e.g. low Wikipedia page views), with a threshold tuned per relation type on dev data. Cheap and effective, but it needs an entity-popularity signal and ignores what the model actually knows.

**2. FLARE (active retrieval).** Generate a tentative next sentence. If any token's probability falls below a threshold, retrieve, using the tentative sentence as the query (with low-confidence tokens masked out, or turned into questions), then regenerate the sentence with the evidence. Retrieval happens only where the model is unsure, and the query targets what it is about to say. Costs extra generation passes and relies on token probabilities being calibrated.

**3. Self-RAG.** Train the generator to emit **reflection tokens**: *Retrieve* (whether to retrieve), *IsRel* (is the passage relevant), *IsSup* (is the output supported by it) and *IsUse* (overall usefulness). A critic model, trained on labels from a stronger LLM, annotates the training data offline; the generator then learns to produce the tokens itself. At inference, retrieval triggers when $p(\text{Retrieve}=\text{yes})$ exceeds a threshold, and candidate segments generated from different passages are ranked by their likelihood plus a weighted sum of the critique-token scores (segment-level beam search). Adjustable at test time, at the cost of special training.

**Beyond these:** RL agents learn retrieval decisions from outcome rewards (Search-R1) and when to stop searching (FrugalRAG). Evaluate adaptive schemes on accuracy **and** retrieval cost.""",
        "key_points": [
            "retrieval helps long-tail entities but can hurt popular ones; models already know popular facts (PopQA)",
            "popularity-threshold retrieval: retrieve only for rare entities, threshold tuned per relation",
            "FLARE: draft next sentence; if a token is low-confidence, retrieve with the draft (low-confidence tokens masked) and regenerate",
            "Self-RAG: reflection tokens Retrieve / IsRel / IsSup / IsUse learned from a critic's offline labels; threshold on Retrieve; segment beam search with critique scores",
            "trade-offs: calibration of confidence, extra passes, special training; evaluate accuracy and retrieval cost",
        ],
        "source": "https://arxiv.org/abs/2310.11511",
        "links": [
            {"label": "Mallen et al. 2022 (PopQA, adaptive retrieval)", "url": "https://arxiv.org/abs/2212.10511"},
            {"label": "Jiang et al. 2023 (FLARE)", "url": "https://arxiv.org/abs/2305.06983"},
            {"label": "Asai et al. 2023 (Self-RAG)", "url": "https://arxiv.org/abs/2310.11511"},
        ],
    },
    {
        "id": "rsn-puzzle-votes-can-hurt",
        "type": "puzzle",
        "track": "reasoning",
        "concept": "Sampling & voting",
        "title": "When more votes lower accuracy",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""A benchmark of binary questions is half easy and half hard. On easy questions each independent sample is correct with probability 0.8; on hard ones with probability 0.3. You answer each question by majority vote over $N$ samples ($N$ odd). Which $N$ maximizes benchmark accuracy?""",
        "final_answer": "3",
        "accept": ["3", "N=3", "n=3"],
        "answer_tol": 1e-9,
        "answer": r"""Majority accuracy for per-sample success $p$ is $P(\mathrm{Bin}(N, p) > N/2)$.

| $N$ | easy ($p=0.8$) | hard ($p=0.3$) | mean |
|---|---|---|---|
| 1 | 0.800 | 0.300 | 0.550 |
| 3 | 0.896 | 0.216 | **0.556** |
| 5 | 0.942 | 0.163 | 0.553 |
| 7 | 0.967 | 0.126 | 0.546 |
| $\infty$ | 1 | 0 | 0.500 |

So $N = 3$ is best. Voting amplifies whatever the model leans toward: it pushes easy questions toward 1 and hard ones toward 0, and the hard half's losses eventually outweigh the easy half's gains.

This is the non-monotone scaling Chen et al. (2024) found for Vote and Filter-Vote systems on real tasks: performance first rises then falls with the number of LM calls when a task mixes easy and hard queries. Their analytical model predicts the best number of calls from a few samples. With many possible answers the picture changes (scattered wrong answers make plurality voting stronger), but concentrated distractors behave like the hard case.""",
        "source": "https://arxiv.org/abs/2403.02419",
        "links": [{"label": "Chen et al. 2024 (Are more LM calls all you need?)", "url": "https://arxiv.org/abs/2403.02419"}],
    },
    {
        "id": "rsn-puzzle-verifier-ceiling",
        "type": "puzzle",
        "track": "reasoning",
        "concept": "Search & verifiers",
        "title": "Accuracy ceiling of resampling against an imperfect verifier",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Each sampled program is correct with probability 0.4. The unit tests accept every correct program, but also accept 25% of incorrect ones. You resample until a program passes the tests, with an unlimited budget. What is the probability that the accepted program is correct? Give a fraction.""",
        "final_answer": "8/11",
        "accept": ["8/11", "0.7273", "0.727"],
        "answer_tol": 0.001,
        "answer": r"""Each attempt is accepted with probability $0.4 + 0.6\times 0.25 = 0.55$, and the first accepted program is a draw from the accepted pool:
$$P(\text{correct}\mid\text{accepted}) = \frac{0.4}{0.4 + 0.6\times0.25} = \frac{0.4}{0.55} = \frac{8}{11}\approx 0.727 .$$
The budget does not appear: more resampling only finds an accepted program sooner, it cannot change this ratio.

Stroebl et al. (2024) make this point for coding benchmarks with limited test coverage: resampling has a ceiling set by the verifier's false-positive rate, so a weaker model cannot catch up with a stronger model's single-sample accuracy by sampling more. Once false positives carry a cost, the optimal number of attempts is often below 10. Raising the ceiling requires a better verifier (more tests, property checks), not more samples.""",
        "source": "https://arxiv.org/abs/2411.17501",
        "links": [{"label": "Stroebl et al. 2024 (arXiv)", "url": "https://arxiv.org/abs/2411.17501"}],
    },
    {
        "id": "rsn-eval-variance",
        "type": "intuition",
        "track": "reasoning",
        "concept": "Evaluation",
        "title": "Does a reported reasoning gain survive variance?",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""A paper reports that its RL method improves a 7B model on AIME'24 by 6 points, from a single evaluation run per model. Before believing it, what would you check, and how would you design the comparison so the result is trustworthy?""",
        "answer": r"""**Size of the claim.** AIME'24 has 30 problems, so 6 points is under two problems. At 18/30 correct, the Wald 95% interval is $0.6 \pm 1.96\sqrt{0.6\cdot0.4/30} = 0.6 \pm 0.175$, i.e. about ±17.5 points (use Wilson or exact intervals at this size). A single run cannot distinguish this from noise.

**Sources of variance to control** (Hochlehnert et al., 2025, found maths-reasoning scores highly sensitive to all of these):
- **Sampling seeds.** Different seeds give visibly different scores on small benchmarks.
- **Decoding settings.** Temperature, top-p and the max-token limit (truncated long CoTs score zero).
- **Prompt and chat template**, answer extraction and normalization.
- **Hardware and software stack** (kernels, inference engine versions).
Both models must use identical settings, or each its own tuned settings, stated explicitly.

**A trustworthy design.**
- Many samples per problem (e.g. 10+ seeds), reporting mean ± std and the per-problem average accuracy.
- A **paired** comparison per problem (same problems, same seeds), which removes the large between-problem variance; a paired test or bootstrap over problems.
- Know what extra samples fix: they shrink within-problem noise, but the uncertainty from having only 30 problems remains (Miller, 2024), so add more benchmarks (AIME'25, MATH-500, out-of-distribution sets).
- Contamination checks and post-cutoff problems.
- Release prompts, code and raw outputs.

**What re-evaluations found.** Under such controls, many RL gains on small benchmarks shrank to modest improvements and showed overfitting, while SFT on good reasoning traces generalized more consistently. The lesson is not that RL does not work, but that small benchmarks need statistics.""",
        "key_points": [
            "6 points on 30 problems is under 2 problems; single-run 95% interval is about +-17 points",
            "control seeds, decoding settings (temperature, top-p, max tokens), prompt/template and answer extraction, hardware/software stack",
            "evaluate many seeds per problem and report mean +- std; compare models paired per problem",
            "more samples reduce within-problem noise only; few questions still limit precision, so add benchmarks and contamination checks",
            "careful re-evaluations found many RL gains modest/overfit on AIME'24, SFT more consistent",
        ],
        "source": "https://arxiv.org/abs/2504.07086",
        "links": [
            {"label": "Hochlehnert et al. 2025 (A sober look at reasoning progress)", "url": "https://arxiv.org/abs/2504.07086"},
            {"label": "Miller 2024 (Adding error bars to evals)", "url": "https://arxiv.org/abs/2411.00640"},
        ],
    },
    # ================================================================== Paper cards (reasoning reading list)
    {
        "id": "rsn-paper-llm-modulo",
        "type": "recall",
        "track": "reasoning",
        "concept": "Papers: read first",
        "title": "LLM-Modulo (Kambhampati et al., ICML 2024)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""LLM-Modulo ("LLMs Can't Plan, But Can Help Planning in LLM-Modulo Frameworks"): give the core claim, the architecture, the key results, and the main limitation.""",
        "answer": r"""**Claim:** autoregressive LLMs cannot plan or self-verify on their own. They act as approximate retrievers ("pseudo System 1"), but they are valuable **approximate knowledge sources and candidate generators** when paired with sound external verifiers.

**Evidence for "can't":** on PlanBench in autonomous mode only about 12% of GPT-4's plans were executable and reached the goal. On obfuscated Mystery Blocksworld, models fell to about 0–4%. CoT and ReAct prompting barely helped. In graph coloring, LLM self-critique did not improve results and sometimes made them worse, because the model could not recognize correct colorings.

**Architecture:** a **generate–test–critique** loop. The LLM proposes a plan. A bank of **hard critics** (model-based and sound, e.g. VAL for PDDL; simulators) and **soft critics** (style or preferences, possibly LLM-based) evaluate it. A **meta (backprompt) controller** pools critiques into the next prompt. LLMs also reformulate plans into critics' formats, help experts acquire domain models (once per domain), and help users refine specs (once per problem). No human sits in the inner loop. Soundness comes from the hard critics; completeness depends on the generator.

**Results:** with VAL backprompting, Blocksworld reached 82% within 15 rounds and Logistics 70%, but Mystery BW only about 10%. On TravelPlanner (GPT-3.5-Turbo baseline 0.7%), it gave about 6x the baseline within 10 rounds.

**Limitations:** someone must build the verifiers or simulators. When a complete combinatorial solver exists it is far cheaper. Only the final plan is verified, so process errors are caught late. interwhen extends this to process-level checks.""",
        "key_points": [
            "LLMs can't plan or self-verify autonomously: ~12% executable GPT-4 plans on PlanBench, near zero on Mystery Blocksworld",
            "generate-test-critique loop: LLM proposes, hard (sound) and soft critics evaluate, backprompt controller feeds back",
            "LLMs also reformulate for critics and help acquire domain models/specs; no human in the inner loop",
            "VAL backprompting: Blocksworld 82% in 15 rounds, Logistics 70%; travel planning ~6x baseline",
            "limitations: verifiers must be built; only final output is checked (interwhen extends to process)",
        ],
        "links": [{"label": "arXiv 2402.01817", "url": "https://arxiv.org/abs/2402.01817"}],
    },
    {
        "id": "rsn-paper-interwhen",
        "type": "recall",
        "track": "reasoning",
        "concept": "Papers: read first",
        "title": "interwhen / LLM-Process-Modulo (Bhat et al., 2026)",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""interwhen ("A Generalizable Framework for Steering Reasoning Models with Test-time Verification", Microsoft Research India): core claim, method (the three questions), key results, and main limitation.""",
        "answer": r"""**Claim:** verifying only the final answer (LLM-Modulo) misses early errors, and branch-and-verify (ToT, MCTS) multiplies cost. **Single-trajectory process verification** ("LLM-Process-Modulo") can steer reasoning models toward correct, policy-compliant traces at about CoT cost.

**Method:**
1. *When to intervene*: split the stream at cheap markers ("\n\n", "Wait", tool calls). **Fork** the same model (or a 3B SLM) with an extraction prompt to recover verifiable state variables. Use regex for tool calls.
2. *How to verify*: offline, a frontier LLM compiles the natural-language **policy** into code verifiers mapped to states, using rule-based Python, z3, or **Lean** (spec + verifier + machine-checked equivalence proof). Rules are three-valued: T, F or Unknown.
3. *How to intervene*: verifiers run **asynchronously**. On a violation, roll back to the fork point and inject feedback. **Write** tool calls are checked before execution. After 5 retries the system **abstains**, so it is sound modulo extraction errors.

**Results:** on τ²-bench telecom with Qwen3-30B-A3B-Thinking (solo), pass^4 went 32.17% → 87.70% at 96.93% of CoT tokens. Policy-only verifiers gave 42.11%, adding trace-mined rules 71.10%, and adding a completeness check 87.70%. Dual mode: 24.56% → 55.26%. Lean verifiers reached 83.77%. A 3B extractor matched GPT-5.4 within 0.4 pp. ToT used 7–18x CoT tokens and fell to 17.2% on ZebraLogic. A Markov-chain analysis shows steering helps when the base model cannot recover from errors.

**Limitation:** **completeness**. Policies have implicit rules ("exactly 2GB" vs the stated "at most 2GB"), and vague policies cause over-blocking: AgentSafetyBench helpfulness on fulfillable tasks fell from 98.24 to 89.26.""",
        "key_points": [
            "process-level, single-trajectory verification vs final-answer checking or branch-and-verify",
            "fork the model at step boundaries to extract states; verifiers run asynchronously; rollback + feedback; write calls blocked; abstain after retries",
            "verifiers synthesized offline from NL policy by a frontier LLM, incl. Lean spec+proof and z3",
            "tau2-bench telecom Qwen3-30B solo pass^4 32.17% -> 87.70% at ~97% CoT tokens; 3B extractor suffices",
            "limitation: verifier completeness/implicit policy rules and over-blocking under vague policies",
        ],
        "links": [{"label": "arXiv 2602.11202", "url": "https://arxiv.org/abs/2602.11202"}],
    },
    {
        "id": "rsn-paper-frugalrag",
        "type": "recall",
        "track": "reasoning",
        "concept": "Papers: read first",
        "title": "FrugalRAG (Java et al., ICLR 2026)",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""FrugalRAG ("Less is More in RL Finetuning for Multi-Hop Question Answering"): core claim, two-stage method and reward, key results, and limitations.""",
        "answer": r"""**Claim:** RL with a final-answer reward gives limited gains in multi-hop RAG. A prompt-optimized ReAct baseline already reaches higher document recall on HotpotQA (63.4%) than Search-R1 (48.2%). So use RL **to optimize search efficiency (when to stop)**, not to add more searching, and do it with about 1,000 examples instead of 100k+.

**Method:** a reasoner $f$ emits (thought, action, search query) per hop. A separate off-the-shelf model writes the final answer.
- *Stage 1, Explore (SFT):* at each hop, sample queries from n bootstrapped DSPy prompts and keep the one with the highest **recall against ground-truth evidence**. Fine-tune on 90% rollouts without FINISH and 10% with it, giving a high-coverage base policy.
- *Stage 2, RL (GRPO):* the reward targets the optimal stop $h^*$, the smallest hop with recall ≥ τ. It is $\log\frac{1-\Delta}{\Delta}$-shaped in the normalized deviation $\Delta = |h_{term} - h^*|/B$, with a bonus for stopping exactly at $h^*$ that is proportional to $h^*/B$, plus a format reward.

**Results:** with ColBERTv2 on HotpotQA, Explore needed 5.99 searches and FrugalRAG 2.05, with answer quality (MBE) 67.70 → 68.47. Searches dropped about 50% on average across datasets. FlashRAG/E5: HotpotQA MBE 58.5, recall 70.4 (best), 2.89 searches. Searches correlate with hop count (r = 0.95 on MuSiQue). Zero-shot BrowseComp-Plus: about 20–21.5% accuracy, above DeepSeek-R1-0528 (16.39) and Search-R1-32B (11.08), issuing 7–10 queries though trained with a budget of 6.

**Limitations:** training needs **ground-truth supporting documents** (a recall-based reward). τ and $h^*$ are tied to the Explore policy.""",
        "key_points": [
            "claim: tuned ReAct already beats Search-R1 recall on HotpotQA, so use RL to learn when to stop, not to search more",
            "stage 1: SFT explorer from recall-maximizing bootstrapped rollouts (90% without FINISH / 10% with)",
            "stage 2: GRPO reward centered on optimal stopping hop h* (smallest hop reaching recall threshold) + format reward",
            "~1,000 training examples; searches roughly halved with equal or better answer quality",
            "generalizes zero-shot to BrowseComp-Plus (~20%) beating Search-R1-32B and DeepSeek-R1; needs gold evidence docs",
        ],
        "links": [{"label": "arXiv 2507.07634", "url": "https://arxiv.org/abs/2507.07634"}],
    },
    {
        "id": "rsn-paper-deduce",
        "type": "recall",
        "track": "reasoning",
        "concept": "Papers: read first",
        "title": "DeduCE: deductive consistency (Pandey et al., 2025)",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""DeduCE ("Deductive Consistency as a Framework to Evaluate LLM Reasoning"): what does it measure, how does the pipeline work, what did it find, and what are its limitations?""",
        "answer": r"""**Claim:** final accuracy hides *where* reasoning fails. Treat the CoT as a deductive proof and split deduction into **understanding premises** and **inferring over hops**. Measure **deductive consistency** DedCons(k, l): given the problem plus k correct reference steps, does the model derive the correct value l hops later?

**Pipeline:** Llama-3-70B templatizes a GSM8K solution into a templated CoT and equivalent **Python code**, cross-checked for equivalence (about 30% of templatizations fail and are filtered). Sampling new variable values gives a **novel problem** with ground-truth intermediate steps. Partial correct traces are fed in and the model's step values are checked. **Coverage** handles valid alternative solutions. **Decay** is the negative slope of consistency against normalized hops. A synthetic set, SynDeduct (up to 12 hops), controls depth.

**Findings:**
- On original GSM8K, consistency is about 1 at every hop: **memorization masks** the weakness.
- On perturbed problems, models are fairly robust to **more premises** but consistency falls **15–30% as hops go 1→5**.
- Language-style shifts and early-error propagation do not explain the gap (max deviation about 5%).
- Errors are mostly calculation errors, plus a tendency to reproduce the original problem's reasoning graph.
- Post-training (RL, R1-distilled SFT) improves task-specific patterns, not general deduction. SFT worsened decay.

**Limitations:** only value perturbations; GSM8K premise length capped at 7; 165 common problems; one reference solution, so consistency can be underestimated; and it depends on LLMs for templatization and parsing.""",
        "key_points": [
            "measures deductive consistency over (k given premises/steps, l reasoning hops) instead of final accuracy",
            "pipeline: LLM templatizes solution into CoT template + equivalent code, perturbs values to create novel problems with ground-truth steps",
            "memorization masks errors: ~1.0 consistency on original GSM8K",
            "robust to more premises but consistency drops 15-30% from 1 to 5 hops; style and early errors do not explain it",
            "limitations: value-only perturbations, short GSM8K chains, single reference solution, LLM-dependent pipeline",
        ],
        "links": [{"label": "arXiv 2504.07080", "url": "https://arxiv.org/abs/2504.07080"}],
    },
    {
        "id": "rsn-paper-reimagine",
        "type": "recall",
        "track": "reasoning",
        "concept": "Papers: read first",
        "title": "RE-IMAGINE (Xu et al., ICML 2025)",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""RE-IMAGINE ("Symbolic Benchmark Synthesis for Reasoning Evaluation"): the reasoning hierarchy, the synthesis pipeline, key findings, and limitations.""",
        "answer": r"""**Claim:** high benchmark scores may reflect statistical recall. Following Pearl's ladder of causation (association, intervention, counterfactual), define a three-level hierarchy and generate unlimited problem variants that **cannot be solved by memorization**.
- **Level 1 Observe:** the original benchmark problems.
- **Level 2 Mutate:** change values or add irrelevant information with the core logic unchanged (SampleValues, UselessInfo). A true reasoner's accuracy should be invariant.
- **Level 3 Imagine:** add a statement that revises earlier facts (AddDependence, InsertConditional, CounterFactual, Bi-CounterFactual with probabilities of necessity and sufficiency).

**Pipeline:** (1) NL → executable **symbolic form** (Python) → computation graph; (2) apply a mutation to the graph or code; (3) symbolic → NL with GPT-4o, checked by back-translation; (4) **execute** the code for the ground-truth answer. It works across GSM8K, CLadder (causal), CRUXEval and Loop (code). Manual checks found 0–6.7% invalid items per mutation type.

**Findings:** about 95% on Level-1 GSM8K (8-shot). Nearly all models drop about 10% on SampleValues despite identical reasoning paths. Level 3 drops much more, and composing mutations widens the gap. CLadder Level 3 drops about 20%. Code Level-2 drops point to benchmark leakage. Even controlling for the number of reasoning steps, mutated questions are harder (Level 3 with 3 steps scores below originals with 7). o1 was the most robust. Mixing mutated examples into the in-context exemplars helps.

**Limitations:** per-benchmark NL↔symbolic adaptation; LLM translation noise; Loop is limited to Level 2; the metrics show *that* accuracy drops, not *why* (DeduCE is complementary).""",
        "key_points": [
            "three-level ladder inspired by Pearl: Observe (original), Mutate (values/irrelevant info), Imagine (counterfactual/revised logic)",
            "pipeline: NL to executable code, mutate computation graph, translate back, execute for ground truth",
            "applies to math (GSM8K, CLadder) and code (CRUXEval, Loop)",
            "~10% drop on SampleValues for nearly all models; larger Level-3 drops; composition widens gaps",
            "drop persists when controlling for reasoning-step count; limitations: translation noise, per-benchmark adaptation",
        ],
        "links": [{"label": "arXiv 2506.15455", "url": "https://arxiv.org/abs/2506.15455"}],
    },
    {
        "id": "rsn-paper-self-correct",
        "type": "recall",
        "track": "reasoning",
        "concept": "Papers: reasoning & verification",
        "title": "LLMs Cannot Self-Correct Reasoning Yet (Huang et al., ICLR 2024)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Huang et al., "Large Language Models Cannot Self-Correct Reasoning Yet": core claim, experimental setup, key numbers, and the paper's own caveats.""",
        "answer": r"""**Claim:** in **intrinsic** self-correction (no external feedback), LLMs do not improve their reasoning and often get worse. Earlier positive results came from (1) **oracle labels** deciding when to stop, (2) **unfair compute comparisons**, and (3) **weak initial prompts**.

**Setup:** three steps (answer → review and give feedback → revise), up to 2 rounds, on GSM8K, CommonSenseQA and HotpotQA (closed-book), with GPT-3.5, GPT-4, GPT-4-Turbo and Llama-2-70B. Several feedback prompts were tried.

**Numbers:**
- With oracle stopping, GPT-3.5 GSM8K went 75.9 → 84.3 and CSQA 75.8 → 89.7. Not deployable.
- Intrinsic: GPT-3.5 CSQA 75.8 → 38.1 (round 1). GPT-4 GSM8K 95.5 → 91.5 → 89.0. Llama-2 GSM8K 62.0 → 36.5.
- GPT-3.5 GSM8K kept its answer 74.7% of the time, and changed correct→incorrect (8.8%) slightly more often than incorrect→correct (7.6%). Root cause: models cannot judge whether their own reasoning is correct.
- Multi-agent debate (6 responses, 83.2) did not beat self-consistency with 6 samples (85.3).
- Self-Refine on CommonGen-Hard: a better initial prompt gives 81.8, above self-correction's 75.1.

**Caveats:** this is about reasoning. Self-correction can help for style and safety, and with **external feedback** (code execution, tools, trained verifiers). That is the foundation for LLM-Modulo-style external critics.""",
        "key_points": [
            "intrinsic self-correction without external feedback does not improve reasoning and often degrades it",
            "prior gains came from oracle stopping labels, unequal compute, or weak initial prompts",
            "e.g. GPT-3.5 CSQA 75.8 -> 38.1; GPT-4 GSM8K 95.5 -> 89.0; correct->incorrect flips at least as common as fixes",
            "multi-agent debate no better than self-consistency at equal responses (83.2 vs 85.3 at 6)",
            "self-correction can help with external feedback (execution, tools, verifiers) or non-reasoning goals like style/safety",
        ],
        "links": [{"label": "arXiv 2310.01798", "url": "https://arxiv.org/abs/2310.01798"}],
    },
    {
        "id": "rsn-paper-tot",
        "type": "recall",
        "track": "reasoning",
        "concept": "Papers: reasoning & verification",
        "title": "Tree of Thoughts (Yao et al., NeurIPS 2023)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Tree of Thoughts: core claim, the four design choices, key results on Game of 24 and crosswords, cost, and limitations (including later critiques).""",
        "answer": r"""**Claim:** token-level left-to-right decoding fails on tasks that need exploration, lookahead or backtracking. Treat problem solving as **search over a tree of "thoughts"**, coherent text units that are intermediate steps, with the LM both proposing and evaluating.

**Four design choices:** (1) **thought decomposition** (an equation line for 24, a word for crosswords, a plan paragraph for writing); (2) **generator**: i.i.d. CoT samples for rich spaces, or a sequential "propose" prompt for constrained ones; (3) **state evaluator**: value each state (sure/likely/impossible via lookahead plus commonsense) or vote across states; (4) **search**: BFS keeping the best b states, or DFS with value-threshold pruning and backtracking. IO, CoT and CoT-SC are special cases.

**Results (GPT-4):** Game of 24 (100 hard games): IO 7.3%, CoT 4.0%, CoT-SC (k=100) 9.0%, ToT b=1 45%, **b=5 74%**; CoT best-of-100 49%. About 60% of CoT samples failed after the first step. Mini crosswords: word-level success 60% vs under 16%, 4 of 20 games solved. Creative writing coherence: 7.56 vs CoT 6.93.

**Cost:** about 5.5k completion tokens per Game-of-24 task, close to 100 CoT samples (6.7k), and 5–100x CoT tokens in general.

**Limitations and critiques:** task-specific prompts and decomposition; expensive. LLM-Modulo argues the guarantees come from an external arithmetic check, and that the LLM's own critiques are often off. interwhen measured ToT at 7–18x CoT tokens collapsing on ZebraLogic (17.2%) and ZebraLogic-XL (1.2%).""",
        "key_points": [
            "search over coherent intermediate 'thoughts' with lookahead and backtracking instead of left-to-right decoding",
            "four choices: thought decomposition, generator (sample/propose), evaluator (value/vote), search (BFS/DFS)",
            "Game of 24: CoT 4%, CoT-SC 9%, ToT b=5 74%; ~60% of CoT samples fail at step 1",
            "cost ~5.5k completion tokens per 24 task (~100 CoT samples); 5-100x tokens generally",
            "critiques: task-specific setup; guarantees come from external checks; collapses on logic tasks at 7-18x CoT cost (interwhen)",
        ],
        "links": [{"label": "arXiv 2305.10601", "url": "https://arxiv.org/abs/2305.10601"}],
    },
    {
        "id": "rsn-paper-prm800k",
        "type": "recall",
        "track": "reasoning",
        "concept": "Papers: reasoning & verification",
        "title": "Let's Verify Step by Step (Lightman et al., 2023)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Let's Verify Step by Step: core claim, data collection, how the PRM scores solutions, key results, and limitations.""",
        "answer": r"""**Claim:** for training reliable reward models on hard math, **process supervision** (feedback on each step) beats **outcome supervision** (feedback on the final answer).

**Setup:** a fixed GPT-4-based generator, fine-tuned only to emit newline-separated steps, samples MATH solutions. There is no RL on the generator. Reward models are judged by **best-of-N** selection. Humans label each step positive, negative or neutral, which gives **PRM800K**: 800K step labels on 75K solutions to 12K problems. **Active learning** surfaces "convincing wrong-answer" solutions (rated high by the current PRM, wrong final answer). Labels stop at the first mistake, so the information matches the ORM except for the location of the error.

**Scoring:** the PRM predicts one correctness token after each step. Solution score = **product** of step-correct probabilities, with neutral counted as positive. The min reduction is nearly as good (78.2 vs 77.6).

**Results:** best-of-1860 on a 500-problem MATH test subset: **PRM 78.2%**, ORM 72.4%, majority vote 69.6%, and the gap grows with N. Small-scale experiments with the large PRM as labeler showed process supervision winning at all data scales. Active learning was 2.6x more data-efficient. OOD (fresh AP and AMC exams): PRM 72.9% vs ORM 63.8% vs MV 61.3%. A "negative alignment tax": the safer method is also the better one.

**Limitations:** expensive human step labels; math only; reranking only; large-scale ORM and PRM training sets not directly comparable; contamination not fully excludable; product scoring is slightly biased against long solutions.""",
        "key_points": [
            "process supervision (per-step labels) trains more reliable reward models than outcome supervision on MATH",
            "PRM800K: 800K human step labels on 75K solutions/12K problems, collected with active learning on convincing wrong answers",
            "PRM scores a solution by the product of per-step correctness probabilities",
            "best-of-1860: PRM 78.2% vs ORM 72.4% vs majority vote 69.6%; gap widens with N; also wins OOD",
            "limitations: costly human labels, math only, reranking not RL, ORM/PRM data not directly comparable",
        ],
        "links": [{"label": "arXiv 2305.20050", "url": "https://arxiv.org/abs/2305.20050"}],
    },
    {
        "id": "rsn-paper-deepseek-r1",
        "type": "recall",
        "track": "reasoning",
        "concept": "Papers: reasoning & verification",
        "title": "DeepSeek-R1 (DeepSeek-AI, 2025)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""DeepSeek-R1: core claim, R1-Zero vs R1 training pipeline, key results (including distillation), what the authors tried that failed (PRMs, MCTS, small bases), and limitations.""",
        "answer": r"""**Claim:** reasoning can be **incentivized by pure RL** with verifiable rewards, with no human-written reasoning traces. Self-reflection, verification and longer thinking **emerge**.

**R1-Zero:** GRPO directly on DeepSeek-V3-Base (no SFT). A minimal template puts reasoning in `<think>` and the answer in `<answer>`. Rewards are rule-based **accuracy** (boxed answers, test cases) plus **format**. No neural RMs (reward hacking). 16 samples per question, and group-normalized advantages replace a critic.

**R1 pipeline:** a few thousand **cold-start** long-CoT examples (readable, conversational) → reasoning RL with a **language-consistency** reward → **rejection sampling + SFT** on reasoning and non-reasoning data → a second RL stage mixing rule rewards and preference reward models (helpfulness on the summary, safety on the whole output).

**Results:** R1-Zero AIME 2024 pass@1 went **15.6% → 77.9%** (86.7% with self-consistency), with response length growing and an "aha moment" spike in "wait". Final R1: AIME 79.8, MATH-500 97.3, Codeforces rating 2029. **Distillation:** R1-Distill-Qwen-32B reached 72.6 on AIME vs 47.0 for RL from scratch on Qwen2.5-32B, so distillation beats small-model RL.

**What failed ("Unsuccessful Attempts"):**
- **PRMs:** a fine-grained "step" is hard to define in general reasoning; judging an intermediate step is hard (model labels are unsatisfying, manual labels do not scale); a model-based PRM invites reward hacking and retraining cost. Useful for reranking top-N or guided search, but not worth the overhead in large-scale RL.
- **MCTS:** token generation has an exponentially larger search space than chess; capping node expansion risks local optima; training a fine-grained value model to guide search is hard, so the AlphaGo-style iterate-and-improve loop did not work at scale.
- **Small bases:** RL from a 7B dense and a 16B MoE base gave no meaningful AIME gains; responses became repetitive as they grew.

**Limitations:** R1-Zero has poor readability and language mixing; overthinking on simple questions; sensitivity to prompts (few-shot hurts); no tool use; limited gains on software engineering. Pure RL **needs reliable verifiers**, and model-based rewards get hacked. Sampling still adds coverage: R1's AIME 2024 pass@64 is 90.0% vs pass@1 79.8%, and majority voting lifts it to 86.7%.""",
        "key_points": [
            "pure RL (GRPO) with rule-based accuracy + format rewards on a base model elicits long reflective reasoning",
            "R1-Zero AIME 2024 pass@1 15.6% -> 77.9% with growing response length ('aha moment')",
            "R1 pipeline: cold-start SFT, reasoning RL with language-consistency reward, rejection sampling + SFT, second RL with preference RMs",
            "distilling R1 into Qwen-32B (72.6 AIME) beats RL from scratch on the 32B base (47.0)",
            "failed: PRMs (step definition, step labeling, reward hacking/overhead), MCTS (exponential token search space, local optima, hard value model), RL on 7B/16B bases",
            "limitations: readability/language mixing, overthinking, no tools, needs reliable verifiers (reward hacking)",
        ],
        "links": [{"label": "arXiv 2501.12948", "url": "https://arxiv.org/abs/2501.12948"}],
    },
    {
        "id": "rsn-paper-tau-bench",
        "type": "recall",
        "track": "reasoning",
        "concept": "Papers: agents & benchmarks",
        "title": "tau-bench (Yao et al., 2024)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""τ-bench: what gap does it fill, how is it built and scored, what is pass^k, and what were the key results and failure modes?""",
        "answer": r"""**Gap:** agent benchmarks gave all information up front and had no human in the loop and no domain rules. Real deployments need agents that **talk to users, call APIs, follow a domain policy, and do so consistently**.

**Construction:** each task is a POMDP with two domains: **τ-retail** (115 tasks; 500 users, 50 products, 1,000 orders; 7 write and 8 read tools) and **τ-airline** (50 tasks). It has JSON databases, Python API tools, a Markdown **policy** given to the agent, and an LLM-**simulated user** (gpt-4-0613) with a hidden instruction. Built in three stages: manual schema, API and policy design; LM-generated data; manual task annotation iterated with agent runs until each task has **one valid outcome**.

**Scoring:** reward = (final DB equals annotated goal state) × (required outputs appear in the agent's messages). **pass^k** = probability that all k i.i.d. trials succeed, estimated as $E_{task}[\binom{c}{k}/\binom{n}{k}]$, which measures reliability, unlike pass@k.

**Results:** gpt-4o function calling had the best pass^1 at **61.2 retail and 35.2 airline**, with retail **pass^8 below 25%**. Function calling > ReAct > Act. Removing the policy dropped gpt-4o airline from 33.2 to 10.8 and retail only slightly. Failures: wrong argument or information (~55%), wrong decision or rule-following (25%), and partial resolution of compound requests.

**Limitations:** a state match does not prove policy compliance (e.g. a write without user confirmation); user-simulator errors; simplified domains; cost (~$200 per retail trial).""",
        "key_points": [
            "tests tool use + dialogue with simulated users + domain policy following, reliably",
            "reward = final DB state matches unique annotated goal AND required info conveyed; tasks engineered for one valid outcome",
            "pass^k = all k i.i.d. trials succeed, estimated by C(c,k)/C(n,k) averaged over tasks",
            "gpt-4o FC: pass^1 61.2 retail / 35.2 airline; retail pass^8 < 25%; FC > ReAct > Act",
            "failures: wrong arguments/info, wrong rule-following decisions, partial compound requests; state match misses process violations",
        ],
        "links": [{"label": "arXiv 2406.12045", "url": "https://arxiv.org/abs/2406.12045"}],
    },
    {
        "id": "rsn-paper-tau2-bench",
        "type": "recall",
        "track": "reasoning",
        "concept": "Papers: agents & benchmarks",
        "title": "tau2-bench: dual control (Barres et al., 2025)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""τ²-bench: what does "dual control" add over τ-bench, what are its four contributions, what are the key results, and what limitation do the authors name?""",
        "answer": r"""**Dual control:** in τ-bench only the agent acts on the world and the user just supplies information. In technical support the **user must act too** (toggle airplane mode, restart). τ² adds a **Telecom** domain modeled as a **Dec-POMDP**, where agent and user each have tools over a shared, dynamic environment. The agent must reason *and* guide the user.

**Contributions:**
1. The telecom dual-control domain.
2. A **compositional task generator** that composes verifiable tasks from atomic sub-tasks (init, solution and assertion functions), giving provable correctness, coverage and controllable complexity.
3. A **user simulator tightly coupled to the environment**: user tools constrain behaviour and return human-readable outputs. Simulator error fell to 16% (6% critical) from 40% (12% critical) on τ-retail.
4. **Fine-grained diagnosis** via modes: *no-user* (agent controls everything, pure reasoning), *default* dual control, and *oracle plan* (the tool-call sequence is given).

**Results:** telecom pass^1: gpt-4.1 34%, o4-mini 42%, claude-3.7-sonnet 49%. Moving from no-user to dual control costs about 20 points (gpt-4.1 52% → 34%, o4-mini 67% → 42%), so **communication and coordination** are bottlenecks beyond reasoning. An oracle plan lifts gpt-4.1 to 73% and o4-mini to 96%. Performance falls as the number of required actions grows.

**Limitation:** it does not model the **expert–novice gap** (adapting explanations to a naive user's mental model). Extending domains still needs human experts. This is the benchmark where interwhen reports pass^4 32% → 87.7%.""",
        "key_points": [
            "dual control: both agent and user have tools acting on a shared environment (Dec-POMDP telecom domain)",
            "compositional task generator from atomic sub-tasks gives verifiable, controllable tasks",
            "environment-constrained user simulator: 16% error (6% critical) vs 40% (12%) in tau-retail",
            "no-user vs dual-control drop ~20 pts (gpt-4.1 52->34%); oracle plan 73%/96% separates reasoning from coordination",
            "limitation: no expert-novice gap modeling; domain extension needs experts",
        ],
        "links": [{"label": "arXiv 2506.07982", "url": "https://arxiv.org/abs/2506.07982"}],
    },
    {
        "id": "rsn-paper-hotpotqa",
        "type": "recall",
        "track": "reasoning",
        "concept": "Papers: multi-hop QA",
        "title": "HotpotQA (Yang et al., EMNLP 2018)",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""HotpotQA: what does it add over earlier QA datasets, how was it collected, what are its settings and metrics, and what are its known weaknesses?""",
        "answer": r"""**Adds:** 113k Wikipedia QA pairs that (1) require **reasoning over multiple documents**, (2) are not tied to a KB schema, (3) come with **sentence-level supporting facts** for strong supervision and explainability, and (4) include a new type of **comparison** question (including yes/no).

**Collection:** crowdworkers saw paragraph pairs linked through **bridge entities** in the Wikipedia hyperlink graph (first paragraphs, curated bridge pages), or pairs of entities from 42 curated lists for comparisons, and wrote questions needing both. Reasoning types in a 100-question sample: bridge inference 42%, comparison 27%, multi-property intersection 15%. A train-easy split holds the mostly single-hop questions. Dev and test contain only "hard" examples.

**Settings:** **distractor** (2 gold + 8 bigram tf-idf distractor paragraphs) and **fullwiki** (first paragraphs of all of Wikipedia, so retrieval is required).

**Metrics:** answer EM/F1, supporting-fact EM/F1, and **joint** metrics ($P_{joint} = P_{ans}P_{sup}$, $R_{joint} = R_{ans}R_{sup}$).

**Baseline:** distractor test answer F1 about 59 and joint F1 about 41, versus human answer F1 91.4. Fullwiki is much lower.

**Weaknesses:** later work (MuSiQue) showed many questions can be answered with **disconnected reasoning**. They are over-specified, so the final hop can be answered without resolving the bridge. Questions are at most 2 hops. Distractors retrieved with the question are weak. It remains the standard multi-hop RAG benchmark (IRCoT, Search-R1, FrugalRAG).""",
        "key_points": [
            "113k Wikipedia multi-document questions with sentence-level supporting facts and comparison/yes-no questions",
            "collected via bridge entities in the hyperlink graph and curated entity lists",
            "distractor (2 gold + 8 tf-idf) and fullwiki settings",
            "metrics: answer EM/F1, supporting-fact EM/F1, joint metrics multiplying precisions and recalls",
            "weakness: many questions solvable by shortcuts/disconnected reasoning (MuSiQue); only 2 hops",
        ],
        "links": [{"label": "arXiv 1809.09600", "url": "https://arxiv.org/abs/1809.09600"}],
    },
    {
        "id": "rsn-paper-musique",
        "type": "recall",
        "track": "reasoning",
        "concept": "Papers: multi-hop QA",
        "title": "MuSiQue (Trivedi et al., TACL 2022)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""MuSiQue: what problem with earlier multi-hop datasets does it target, how does bottom-up composition enforce connected reasoning, what are the results, and what are the limitations?""",
        "answer": r"""**Problem:** existing multi-hop datasets (HotpotQA, 2Wiki) are largely solvable by **shortcuts**: over-specified sub-questions, train–test leakage, weak distractors. Models skip hops ("disconnected reasoning").

**Key intuition:** if a model solves each hop with probability $p$ but can "cheat" the last hop with probability $r$, honest k-hop success is about $p^k$ while cheating stays at $r$, independent of k. You want $r < p^k$, i.e. **each hop must need its predecessor's answer**.

**Method (bottom-up):** start from single-hop RC questions in SQuAD, Natural Questions, MLQA, T-REx and Zero Shot RE. Find **composable pairs** (the answer to one appears in the other). Keep only pairs meeting the **MuSiQue condition**: the tail question cannot be answered with the bridge answer masked, and sub-questions cannot be answered without context (checked with a model ensemble). Build 2–4 hop questions in six composition structures. Reduce leakage at the single-hop level. Use **20-paragraph contexts** with hard distractors retrieved by bridge-masked queries. Add unanswerable contrast questions.

**Results:** MuSiQue-Ans has about 25K 2–4 hop questions, roughly a **3x human–machine gap** vs HotpotQA and 2Wiki, a **30-point F1 drop** for a single-hop model, and a much lower disconnected-reasoning score. MuSiQue-Full (~50K, answerable and unanswerable pairs) is harder still. Gold decompositions come with every question.

**Limitations:** composed questions can read less naturally than ones humans write from scratch. The "can't be answered without context" filters depend on the models used. It is a reading-comprehension setting, so open-domain use (IRCoT, FrugalRAG) adds retrieval.""",
        "key_points": [
            "targets shortcut/disconnected reasoning in HotpotQA/2Wiki",
            "connected reasoning: each hop must require the previous answer (want cheat prob r < p^k)",
            "bottom-up composition of single-hop questions with MuSiQue-condition filters, leakage control, hard distractors, 20-paragraph contexts",
            "~25K 2-4 hop questions; ~3x human-machine gap; single-hop model drops 30 F1",
            "MuSiQue-Full adds unanswerable contrast questions; limitations: naturalness, model-dependent filters",
        ],
        "links": [{"label": "arXiv 2108.00573", "url": "https://arxiv.org/abs/2108.00573"}],
    },
    {
        "id": "rsn-paper-self-ask",
        "type": "recall",
        "track": "reasoning",
        "concept": "Papers: multi-hop QA",
        "title": "Compositionality gap & Self-Ask (Press et al., 2023)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Press et al., "Measuring and Narrowing the Compositionality Gap": define the gap, how it was measured, how it scales, what self-ask is, and the main results and limitations.""",
        "answer": r"""**Gap:** among 2-hop questions where the model answers **both sub-questions correctly**, the fraction it gets **wrong** when asked the composed question.

**Measurement:** *Compositional Celebrities* (8.6k 2-hop questions from 17 templates) combines well-known facts in improbable ways ("Who won the Masters the year Justin Bieber was born?"), so the combination is unlikely to be memorized. Across GPT-3 and InstructGPT sizes the gap stays at **about 40%**. Single-hop accuracy improves faster with scale than multi-hop. Davinci-002 answered 45.4% of 2-hop questions. In the hardest category it answered 80% of the sub-questions but only 1.2% of the composed questions. Confidence predicts success: low perplexity on the sub-answers means the model is more likely to compose them. Rough estimates for later models: ChatGPT 42.9%, GPT-4 23.0%, the latter possibly contaminated.

**Self-ask:** a few-shot scaffold. "Are follow up questions needed here: Yes. / Follow up: … / Intermediate answer: … / So the final answer is: …". It separates decomposition from answering and gives parseable answers. Because the follow-ups are explicit, a **search engine** can answer them instead of the LM (SA+SE).

**Results:** on CC with InstructGPT-Davinci-002, self-ask scored 79.6% vs 45.7% for "Let's think step by step". It improved over CoT on 2Wiki, MuSiQue and **Bamboogle** (125 hand-written 2-hop questions that a search engine answered wrongly). On Bamboogle, CoT gave non-short-form answers 40% of the time vs 17% for self-ask and 3% for SA+SE.

**Limitations:** models only up to 175B; 2-hop English questions; templated CC.""",
        "key_points": [
            "compositionality gap = fraction of composed questions answered wrong among those whose sub-questions are both answered right",
            "measured on Compositional Celebrities (improbable fact combinations); ~40% gap that does not shrink with GPT-3 scale",
            "confidence on sub-answers predicts composition success",
            "self-ask: explicit follow-up questions and intermediate answers; easily plugs in a search engine",
            "beats zero-shot CoT (79.6% vs 45.7% on CC); Bamboogle: 125 search-engine-filtered questions; limits: <=175B, 2-hop",
        ],
        "links": [{"label": "arXiv 2210.03350", "url": "https://arxiv.org/abs/2210.03350"}],
    },
    {
        "id": "rsn-paper-ircot",
        "type": "recall",
        "track": "reasoning",
        "concept": "Papers: multi-hop QA",
        "title": "IRCoT (Trivedi et al., ACL 2023)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""IRCoT ("Interleaving Retrieval with Chain-of-Thought Reasoning"): core claim, algorithm, key results, and limitations.""",
        "answer": r"""**Claim:** one-step retrieve-and-read with the question as the query is not enough for knowledge-intensive multi-step QA. **What to retrieve depends on what has already been derived**, and correct reasoning depends on retrieved facts. So reasoning and retrieval should guide each other.

**Algorithm (few-shot, no training):** retrieve K paragraphs with the question. Then loop: **Reason**: generate the *next CoT sentence* from the question, all paragraphs collected so far, and the CoT so far, keeping only the first generated sentence. **Retrieve**: use that sentence as the query and add K more paragraphs. Stop when the CoT says "answer is" or after 8 steps, with collected paragraphs capped at 15. Then a separate reader (direct or CoT prompting) answers from the collected paragraphs. The base retriever in the paper is BM25.

**Results:** on HotpotQA, 2WikiMultihopQA, MuSiQue and IIRC with GPT-3 (code-davinci-002), retrieval recall rose by **11–21 points** over one-step retrieval and QA by up to **15 F1**. Factual errors in the generated CoT fell by up to 50%. Gains held out of distribution and with Flan-T5 models. Flan-T5-XL (3B) + IRCoT beat the 58x larger GPT-3 with one-step retrieval.

**Limitations:** it needs CoT ability and long inputs. It makes one LM call per CoT sentence, which adds cost. The loop is fixed rather than adaptive (FrugalRAG and Search-R1 learn when to search or stop). It depended on a since-deprecated API model.""",
        "key_points": [
            "what to retrieve depends on what has been derived; one-shot question retrieval is insufficient for multi-step QA",
            "alternate: generate one CoT sentence, use it as the next retrieval query; stop at 'answer is' or max steps",
            "few-shot prompting only, no training; separate reader answers from collected paragraphs",
            "+11-21 recall points and up to +15 F1 on HotpotQA/2Wiki/MuSiQue/IIRC; fewer CoT factual errors",
            "limitations: one LM call per sentence, needs long context and CoT ability, fixed non-adaptive loop",
        ],
        "links": [{"label": "arXiv 2212.10509", "url": "https://arxiv.org/abs/2212.10509"}],
    },
    {
        "id": "rsn-paper-search-r1",
        "type": "recall",
        "track": "reasoning",
        "concept": "Papers: multi-hop QA",
        "title": "Search-R1 (Jin et al., COLM 2025)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Search-R1: core claim, how search is integrated into RL training, the reward, key results and ablations, and limitations (including FrugalRAG's critique).""",
        "answer": r"""**Claim:** prompting LLMs to use search is suboptimal, and supervised tool-use data is hard to scale. R1-style **RL with only an outcome reward** can teach a model **when and what to search** during step-by-step reasoning.

**Integration:** the search engine is part of the **environment**. Rollouts interleave `<think>`, `<search>query</search>`, retrieved text in `<information>…</information>`, and finally `<answer>`. **Retrieved-token loss masking** means the policy gradient covers only model-generated tokens, which stabilizes training. It works with PPO (the default, GAE critic) or GRPO.

**Reward:** exact match of the extracted answer against gold. No format reward and no neural reward model.

**Setup:** Qwen2.5-3B/7B (base and instruct), an E5 retriever over the 2018 Wikipedia dump, top-3 passages, trained on NQ + HotpotQA, evaluated with EM on 7 QA datasets.

**Results:** **24% (7B) and 20% (3B) average relative improvement** over RAG baselines, holding in- and out-of-domain. Masking matters: average 0.431 with masking vs 0.343 without. GRPO converges faster but can collapse; PPO is more stable, and final rewards are similar. Base and instruct models end similar. The model learns to call search more over training.

**Limitations:** the EM reward has no notion of retrieval cost or stopping. FrugalRAG shows it issues few searches on HotpotQA (1.28 on average) with lower recall (48.2) than a tuned ReAct (63.4), uses more than 100k training examples, and does not adapt query count on BrowseComp-Plus (Search-R1-32B at 11.08%).""",
        "key_points": [
            "outcome-reward RL teaches an LLM when/what to search inside its reasoning (extends R1-Zero to retrieval)",
            "search engine as environment; <search>/<information> tags; retrieved tokens masked from the policy-gradient loss",
            "reward = exact match of final answer only; PPO default, GRPO faster but less stable",
            "24% (7B) / 20% (3B) average relative gains over RAG baselines on 7 QA datasets; masking 0.431 vs 0.343",
            "limitations: no cost/stopping signal, few searches and lower recall than tuned ReAct, >100k training examples (FrugalRAG)",
        ],
        "links": [{"label": "arXiv 2503.09516", "url": "https://arxiv.org/abs/2503.09516"}],
    },
]
