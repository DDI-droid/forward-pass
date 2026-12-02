# Forward Pass content spec

Forward Pass is a local revision app for ML researchers and engineers preparing for research-lab interviews.
Assume a strong learner revising fast: content must be interview-grade (precise, dense, correct).
Keep some basics, but weight toward what a research interviewer actually asks.

## Where content goes
- Write Python files in `content_src/<name>.py`, each defining `ITEMS = [ {...}, ... ]`.
- Copy the shape of `content_src/_example.py` exactly (one example of every type).
- Use raw triple-quoted strings `r"""..."""` for prompts/answers (LaTeX backslashes!).
- Validate: `python tools/build.py content_src/<name>.py` must report **0 errors** before you finish.
  It runs every code item's `solution` against its tests in the real runner (Python 3.12 + numpy 2.x).
  Fix or delete failing items; never weaken a test just to pass a wrong solution.

## Item fields
Common (all types):
- `id`: globally unique kebab-case, prefix with your track, e.g. `tf-rope-apply`, `dsa-coin-change`.
- `type`: `code` | `recall` | `math` | `intuition` | `puzzle`
- `track`: one of `math, probability, optimization, ml, theory, bayes, dl, vision, transformers, pretraining,
  posttraining, inference, reasoning, interp, rl, generative, graphs, causal, timeseries, systems, dsa`
- `concept`: short group label inside the track (e.g. "Attention", "KV cache", "Dynamic programming").
  Reuse the same concept strings so items group cleanly (aim for 5-12 concepts per track).
- `title`: short, specific.
- `difficulty`: `easy` | `medium` | `hard`
- `priority`: 3 = very likely in a research/ML interview, 2 = solid, 1 = nice to have.
- `prompt`: Markdown. Inline math `$...$`, display `$$...$$`. Code fences allowed.
- `answer`: Markdown. For code: approach, complexity, pitfalls (shown after solving).
  For recall/math/intuition: the model answer, 60-250 words, dense and technical, math where it helps.
  For puzzle: full worked solution.
- `links` (optional): `[{"label": "LeetCode 322", "url": "https://leetcode.com/problems/coin-change/"}]`.
  Only include a link if you are sure the URL is right. Paper links: arXiv abs pages you are sure of.
- `hints` (optional): list of 1-3 progressive hints.

Type-specific:
- `code`: `starter` (function signature + `pass`, put `import numpy as np` INSIDE the function),
  `solution` (reference, must pass all tests), `tests` (4-8), optional `setup` (helper code run before the
  user's code, e.g. `ListNode`/`TreeNode` classes and builders for DSA), optional `timeout` seconds.
  - A test is `{"call": "f(args)", "expect": "python expr"}` or `{"call": ..., "check": "bool expr using out"}`.
  - Optional test keys: `"hidden": True`, `"tol": 1e-4`, `"unordered": True` (outer list order ignored),
    `"unordered_deep": True` (inner lists also sorted).
  - At least 2 visible tests (shown on Run) and 2 hidden (Submit). Include edge cases.
  - The namespace already has `np, math, random, heapq, collections, deque, defaultdict, Counter, itertools,
    functools, bisect, lru_cache, List, Optional, Dict, Tuple, inf`. Seeds are reset to 0 before each test.
  - Keep each test fast (< 1 s CPU). numpy only (no torch).
  - Prompt must state the exact signature, input/output types and shapes, one worked example, constraints.
  - Write problem statements in your own words. Do not copy DeepML / LeetCode / TensorTonic text.
- `recall` / `math` / `intuition`: `key_points` = 3-6 atomic, checkable rubric points. An automatic grader
  (Claude) scores the learner's spoken answer against them, so each point must be specific
  ("variance of q·k grows linearly with d_k"), not vague ("explains scaling").
  - `recall`: concept questions ("Why...", "Compare...", "What happens if...").
  - `math`: derivations / calculations with a definite result (derive DPO from the KL-regularized objective,
    KV-cache bytes for a given model, Chinchilla-optimal tokens...).
  - `intuition`: "invent the idea" prompts: pose the problem the technique solved, ask the learner to propose it.
- `puzzle`: `final_answer` (string; a number like "6" or "1/3" or a short word), optional `accept`
  (list of equivalent strings), optional `answer_tol` (numeric tolerance). Answers are checked
  numerically when both parse as numbers or fractions, else case-insensitive exact match.

## Quality bar
- Correctness above all. If unsure of a paper detail, check the local source (see your brief) or leave it out.
- Original wording. Classic problems are fine; restate them yourself.
- No filler. The learner knows the basics; answers should read like a strong senior researcher explaining.
- Mix: roughly 40% code, 45% recall/math/intuition, rest puzzles where the track fits (DSA is ~100% code).
