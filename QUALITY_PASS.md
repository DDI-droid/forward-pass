# Quality pass protocol (per track)

Goal: make each track's question set better by pooling our existing items with strong questions found on
the web, judging all of them with one rubric, and rewriting the track file with the winners.
The learner uses the app live: edit ONLY the content_src file(s) you are assigned, never run
`tools/build.py --all` or `--write`, never touch content/all.json, runner.py, server.py, tools/ or web/.
Read `CONTENT_SPEC.md` and `content_src/_example.py` first; every item you write must follow them.

## 0. Context first (added after the pilot)
- Read `reports/quality/_titles.tsv` (every item in every track). Novelty is judged against ALL tracks, not just yours.
- Read `reports/quality/transformers.md` (the pilot) for the expected depth and report shape.
- Topic ownership (an item lives in exactly one track; other tracks may reference it in prose only):
  FlashAttention/online softmax, attention variants, positional schemes, MoE architecture, SSMs -> transformers;
  KV-cache memory, paged attention, batching, speculative decoding, quantization, serving kernels (split-KV decode) -> inference;
  tokenization, scaling laws, data, parallelism/ZeRO, training-time mixed precision -> pretraining;
  optimizer update rules (SGD/Adam/AdamW/Muon), schedules, normalization, init, residual scaling -> dl;
  convex analysis, convergence rates, duality, second-order methods -> optimization;
  SFT/RM/RLHF/DPO/GRPO/RLVR -> posttraining; MDPs, TD, policy gradients, PPO math, MCTS -> rl;
  CoT/test-time compute/PRMs/agents/RAG methods/paper cards -> reasoning; ANN indexes, retrieval metrics, A/B stats -> systems;
  KL/entropy basics -> probability; MI, bounds, PAC/VC/Rademacher -> theory; VAE/diffusion/flows -> generative;
  VI/MCMC/GP/conformal -> bayes; mechanistic interpretability, attribution, safety -> interp;
  graph algorithms as coding -> dsa; GNNs and graph embeddings -> graphs; contrastive SSL methods -> vision (InfoNCE loss itself -> dl).

## 1. Inventory (existing items)
List every item in your file(s): id, type, concept, difficulty, title. Flag:
- near-duplicates (same idea asked twice, even with different wording or type);
- weak items: vague prompt, trivial, answer can't be checked, rubric points vague, factual risk;
- the concept map: which sub-topics of the track are covered and how deeply.

## 2. Web research
For each concept, and for the track's standard syllabus, find real questions people ask. Use WebSearch, and
WebFetch to read pages (if WebFetch is unavailable, `curl -sL -A "Mozilla/5.0"` the page and extract text with
python). Prefer reputable, interview- or exam-grade sources, for example:
- ML interview books/collections: Chip Huyen's ML Interviews book (huyenchip.com/ml-interviews-book),
  Sebastian Raschka "Machine Learning Q and AI", well-maintained GitHub interview-question repos;
- university courses: problem sets, quizzes and exams (Stanford CS229/CS231n/CS224n/CS336/CS234/CS330,
  CMU 10-701/10-708/11-711, MIT 6.390/6.7960, Berkeley CS182/CS285), textbook exercises
  (Bishop, Murphy, Goodfellow, d2l.ai, Sutton & Barto, Boyd & Vandenberghe, Shalev-Shwartz & Ben-David);
- coding: DeepML / TensorTonic problem lists (topics only), NeetCode 150, Blind 75, Grind 169;
- puzzles: classic collections (Mosteller's 50 Challenging Problems, Brainstellar, quant-interview lists).
Collect candidate questions with their source URL. Aim for roughly 1.5-2x the current item count as candidates.
Never copy text verbatim: questions are restated in our own words, answers are always ours.

## 3. Judge (one rubric for ours and theirs)
Score every existing item and every candidate 1-5 on each axis, and write the scores down:
- R relevance: would a research-lab ML interviewer (Microsoft Research, DeepMind, FAIR level) ask this?
- D depth: does it separate a strong candidate from a weak one (mechanism, trade-off, derivation), not trivia?
- C clarity: one well-posed question with a checkable answer.
- N novelty: adds an aspect not already covered by a kept item.
- K correctness risk (inverse): can we state the answer with confidence?
Keep score = R + D + C + N + K (max 25).
Calibration rules (from the pilot): reject anything with N <= 2 regardless of total (a duplicate can otherwise score 21);
score C and K for code items on the same footing as prose items (do not default them to 5); follow the real gaps
when choosing types rather than forcing the previous type ratio. Then select:
- keep every existing item scoring >= 17 unless it duplicates a better item (merge into the better one);
- add web-derived items scoring >= 19 that fill a gap or beat a weaker existing item on the same idea;
- make sure every concept keeps at least 2 items and the important ones 4+; keep the type mix
  (code / recall / math / intuition / puzzle) roughly as before, and keep every code item runnable and tested;
- if a whole standard sub-topic is missing, add it (new concept label is fine).

## 4. Size limits
Final count per file: between 0.8x and 1.35x the current count. Grow only where real gaps exist; shrink only
by removing duplicates and weak items. Do not pad.

## 5. Rewrite
- Keep the `id` of every kept existing item unchanged (learner progress is keyed by id). Improve its wording,
  answer or rubric only if the judge found a concrete flaw.
- New items get new ids with the file's prefix. Add `"source": "<url>"` to every web-derived item, and a
  `links` chip to the source when it is a public, stable page.
- Code items: tests at least 2 visible + 2 hidden; expected values from an independent computation (brute force,
  separate implementation, or hand calculation), not copied from your own solution's output.
- Mandatory for every NEW code item: plant at least 2 realistic bugs in the solution and confirm the tests fail on
  each; list them in the report. Draft new items in `content_src/_scratch_<track>.py` (underscore files are not built),
  validate that file with build.py, then move the items into the real file and delete the scratch file.
- If an existing item in another track duplicates yours, do not edit that file; list it in the report under
  "Cross-track duplicates" with which track owns the topic.
- PDFs: WebFetch may return raw bytes; use `curl -sL -o f.pdf <url>` then pypdf (`sys.stdout.reconfigure(encoding='utf-8')`).
- Time budget: about 40 minutes per 50 items. Most useful sources in the pilot: university assignment handouts and
  exams, then textbook exercises; interview-question lists were mostly useful for judging relevance.
- Validate: `cd /c/Users/AnshulThakur/Documents/training/forward-pass && python tools/build.py content_src/<file>.py`
  must report 0 errors.

## 6. Report
Write `reports/quality/<track>.md`: counts before/after by type and concept, the sources used, a table of
removed items (id, reason), merged items, added items (id, source, score), and the concepts that were missing.
Reply with a 10-line summary: before -> after counts, top 5 additions, top 5 removals, gaps filled.
