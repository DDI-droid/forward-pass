# Quality pass: `systems` track

File: `content_src/systems.py` (id prefix `sys-`). Protocol: `QUALITY_PASS.md`, step 0 included. Run date: 2026-12-02.
Validation: `python tools/build.py content_src/systems.py` reports **46 items, 18 code items checked, 0 errors, 0 warnings**.

## Summary

| | before | after |
|---|---|---|
| items | 41 | 46 (allowed range 33-55) |
| code | 16 (39%) | 18 (39%) |
| recall | 16 | 19 |
| intuition | 4 | 4 |
| math | 0 | 3 |
| puzzle | 5 | 2 |

- **Kept:** 36 existing items, ids unchanged.
- **Merged answers:** 4 kept items received the content of the puzzles they absorbed.
- **Removed:** 5 puzzles, every one an arithmetic restatement of a kept item (N = 1-2). All 5 original puzzles fail the N <= 2 gate.
- **Added:** 10 items, each scoring at least 20/25. They include 2 new puzzles that are not duplicates.
- **File layout:** the two `ITEMS = [...]` / `ITEMS += [...]` lists were merged into one list grouped by concept. Ids and item text are unchanged apart from the merged answers.

## Counts by concept

| concept | before | after | added | removed |
|---|---|---|---|---|
| Vector search | 6 | 6 | sys-simhash-lsh | sys-puzzle-pq-memory |
| Retrieval & recommenders | 3 | 5 | sys-ope-estimators, sys-ltr-objectives | |
| Distributed training comms | 3 | 2 | | sys-puzzle-allreduce |
| Experiment statistics | 9 | 11 | sys-delta-method-ratio, sys-puzzle-srm, sys-eval-error-bars, sys-puzzle-design-effect | sys-puzzle-ab-sample-size, sys-puzzle-mcnemar |
| Load balancing & reliability | 8 | 8 | sys-mm1-queueing | sys-puzzle-tail-fanout |
| System design | 5 | 6 | sys-design-safety-classifier | |
| Production ML | 7 | 8 | sys-test-in-production | |

Every concept has at least 2 items. "Distributed training comms" is at the minimum on purpose; parallelism belongs to pretraining (see cross-track). Retrieval & recommenders was the thinnest important concept (3) and now has 5.

## Sources used

| # | source | what it gave |
|---|---|---|
| S1 | Miller, "Adding Error Bars to Evals", arXiv 2411.00640 (HTML read) | exact CLT, clustered and paired SE formulas; K-resample variance; power formula (n ~ 969 example); five recommendations |
| S2 | Deng, Knoblich & Lu, delta method in metric analytics, arXiv 1803.06336 (KDD 2018) | ratio metrics under user randomization; relative-lift and quantile CIs |
| S3 | Microsoft ExP, "Diagnosing sample ratio mismatch" https://www.microsoft.com/en-us/research/articles/diagnosing-sample-ratio-mismatch-in-a-b-testing/ | chi-square SRM test, p < 0.0005 threshold, root-cause taxonomy |
| S4 | Dudík, Langford & Li, Doubly Robust Policy Evaluation, arXiv 1103.4601 | the DR estimator and its "either model correct" property |
| S5 | Burges, "From RankNet to LambdaRank to LambdaMART", MSR-TR-2010-82 https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/ | lambda gradients and LambdaMART |
| S6 | Leskovec, Rajaraman & Ullman, *Mining of Massive Datasets*, ch. 3 http://www.mmds.org/ | random-hyperplane LSH, AND/OR amplification, sketches |
| S7 | alirezadir ML system design checklist https://github.com/alirezadir/Machine-Learning-Interviews/blob/main/src/MLSD/ml-system-design.md | full MLSD syllabus, common design questions (harmful content, fraud, ads, search), shadow/canary, LTR families |
| S8 | spawn08 llmbase interview questions https://spawn08.github.io/llmbase/interview_questions | 14 system-design prompts (RAG, eval, hallucination, routing, prompt versioning) |
| S9 | Netflix interleaving post (Parks et al. 2017), cited via secondary sources (the page returned 403 to fetches); DoorDash and Spotify interleaving notes | team-draft interleaving, sensitivity vs A/B |
| S10 | M/M/1 queue https://en.wikipedia.org/wiki/M/M/1_queue | M/M/1 and Pollaczek-Khinchine formulas, cross-checked by derivation |
| S11 | ByteByteGo ML System Design Interview, "Harmful content detection" (client-rendered; topic only); Llama Guard arXiv 2312.06674 | safety-classifier design topics; LLM-as-policy-classifier |
| S12 | Bowyer, Aitchison & Ivanova, arXiv 2503.01747 (search summary) | caveat that CLT error bars are too narrow at small n; used in the eval-error-bars answer |

## Judge: existing items

| id | type | R | D | C | N | K | total | decision |
|---|---|---|---|---|---|---|---|---|
| sys-ivf-recall | code | 4 | 4 | 4 | 4 | 5 | 21 | keep |
| sys-pq-adc | code | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| sys-hnsw-search | code | 4 | 4 | 4 | 4 | 5 | 21 | keep |
| sys-retrieval-metrics | code | 5 | 3 | 5 | 5 | 5 | 23 | keep |
| sys-als-step | code | 3 | 4 | 4 | 5 | 5 | 21 | keep |
| sys-two-tower-logq | code | 4 | 4 | 5 | 5 | 5 | 23 | keep |
| sys-allreduce-time | code | 4 | 3 | 5 | 4 | 5 | 21 | keep (absorbs the 7B puzzle) |
| sys-ddp-buckets | code | 3 | 4 | 4 | 5 | 5 | 21 | keep |
| sys-ab-ztest | code | 4 | 2 | 5 | 4 | 5 | 20 | keep (absorbs the sample-size puzzle) |
| sys-paired-bootstrap | code | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| sys-mcnemar | code | 4 | 3 | 5 | 4 | 5 | 21 | keep (its example *is* the McNemar puzzle) |
| sys-benjamini-hochberg | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| sys-p2c-routing | code | 3 | 3 | 4 | 4 | 5 | 19 | keep |
| sys-token-bucket | code | 3 | 2 | 5 | 5 | 5 | 20 | keep |
| sys-circuit-breaker | code | 2 | 2 | 4 | 5 | 5 | 18 | keep (weakest kept item; generic SRE, but the only reliability state-machine item) |
| sys-consistent-hash | code | 3 | 3 | 5 | 4 | 5 | 20 | keep |
| sys-design-llm-eval | recall | 5 | 4 | 3 | 5 | 4 | 21 | keep |
| sys-design-enterprise-rag | recall | 5 | 4 | 3 | 5 | 4 | 21 | keep |
| sys-design-code-assistant | recall | 4 | 4 | 3 | 5 | 4 | 20 | keep |
| sys-design-recsys | recall | 4 | 4 | 3 | 5 | 4 | 20 | keep |
| sys-design-agent-platform | recall | 4 | 4 | 3 | 5 | 4 | 20 | keep |
| sys-online-offline-goodhart | recall | 5 | 4 | 4 | 4 | 4 | 21 | keep |
| sys-data-flywheel | recall | 4 | 3 | 4 | 4 | 4 | 19 | keep |
| sys-train-serve-skew | recall | 4 | 3 | 4 | 4 | 5 | 20 | keep |
| sys-shift-monitoring | recall | 4 | 4 | 4 | 5 | 4 | 21 | keep |
| sys-invent-cascade-router | intuition | 4 | 4 | 4 | 5 | 4 | 21 | keep |
| sys-feature-store | recall | 3 | 2 | 4 | 3 | 5 | 17 | keep (at the bar; the only point-in-time-join item) |
| sys-reproducibility | recall | 4 | 3 | 4 | 5 | 4 | 20 | keep |
| sys-ann-tradeoffs | recall | 5 | 4 | 4 | 4 | 4 | 21 | keep |
| sys-invent-pq | intuition | 4 | 4 | 4 | 3 | 5 | 20 | keep (absorbs the PQ-memory puzzle) |
| sys-peeking | recall | 4 | 4 | 4 | 5 | 5 | 22 | keep |
| sys-multiple-comparisons-seeds | recall | 5 | 4 | 4 | 4 | 5 | 22 | keep |
| sys-invent-cuped | intuition | 4 | 4 | 4 | 5 | 5 | 22 | keep |
| sys-invent-p2c | intuition | 3 | 4 | 4 | 3 | 5 | 19 | keep (concept twin of sys-p2c-routing) |
| sys-tail-latency | recall | 4 | 4 | 4 | 5 | 5 | 22 | keep (absorbs the fan-out puzzle) |
| sys-retries-backoff | recall | 3 | 3 | 4 | 5 | 4 | 19 | keep |
| sys-puzzle-allreduce | puzzle | 4 | 2 | 5 | 2 | 5 | 18 | **remove** (N gate): the ring formula of sys-allreduce-time with numbers |
| sys-puzzle-ab-sample-size | puzzle | 4 | 1 | 5 | 1 | 5 | 16 | **remove**: equals `sample_size_per_arm(0.05, 0.005)` from sys-ab-ztest |
| sys-puzzle-pq-memory | puzzle | 3 | 2 | 5 | 2 | 5 | 17 | **remove** (N gate): bytes-per-code arithmetic already in sys-pq-adc and sys-invent-pq |
| sys-puzzle-tail-fanout | puzzle | 4 | 1 | 5 | 1 | 5 | 16 | **remove**: $1-0.99^{100}$ is the first key point of sys-tail-latency |
| sys-puzzle-mcnemar | puzzle | 3 | 1 | 5 | 1 | 5 | 15 | **remove**: the same 30/15 example as sys-mcnemar's prompt and first test |

Code/concept pairs kept on purpose:
- sys-p2c-routing / sys-invent-p2c
- sys-pq-adc / sys-invent-pq
- sys-paired-bootstrap / sys-mcnemar (bootstrap vs exact sign test)

Fact checks on kept items found no errors. Checked:
- Armitage's 14% / 19% type-I error with 5 / 10 looks;
- $E[\max]$ of 3 and 5 normals (0.85, 1.16);
- Faiss's nlist $4\sqrt n$ to $16\sqrt n$ guidance;
- HNSW $m_L = 1/\ln M$;
- PyTorch DDP's 25 MB buckets and 1 MB first bucket;
- the Berg-Kirkpatrick one-sided bootstrap rule;
- the supermarket-model tail.

## Judge: web candidates (67 collected, 10 added)

| # | candidate (restated) | source | R | D | C | N | K | total | verdict |
|---|---|---|---|---|---|---|---|---|---|
| D01 | CLT standard error of an eval mean | S1 | 5 | 2 | 5 | 3 | 5 | 20 | merged into D02 |
| D02 | Clustered SEs for evals with grouped questions | S1 | 5 | 4 | 4 | 4 | 5 | 22 | **add** sys-eval-error-bars |
| D03 | Paired-difference SE when comparing two models | S1 | 5 | 3 | 5 | 2 | 5 | 20 | merged into D02 (paired mode); N=2 alone vs sys-paired-bootstrap |
| D04 | Variance reduction by K resamples / next-token probs | S1 | 4 | 4 | 4 | 3 | 4 | 19 | folded into D02 answer |
| D05 | Eval power analysis with paired variance | S1 | 4 | 3 | 5 | 2 | 5 | 19 | folded into D02 answer (N gate vs sys-ab-ztest) |
| D06 | Design effect / effective n of a clustered eval | S1 | 4 | 3 | 5 | 3 | 5 | 20 | **add** sys-puzzle-design-effect |
| D07 | CLT error bars too narrow at small n | S12 | 3 | 3 | 3 | 3 | 3 | 15 | reject; caveat noted in D02 answer |
| D08 | Delta method for ratio metrics (CTR, user randomization) | S2 | 4 | 5 | 4 | 5 | 5 | 23 | **add** sys-delta-method-ratio |
| D09 | Delta-method CIs for quantile metrics | S2 | 3 | 4 | 3 | 4 | 3 | 17 | reject |
| D10 | CI for relative lift | S2 | 4 | 3 | 4 | 3 | 4 | 18 | folded into D08 |
| D11 | Sample ratio mismatch chi-square check | S3 | 4 | 3 | 5 | 4 | 5 | 21 | **add** sys-puzzle-srm |
| D12 | SRM root-cause taxonomy | S3 | 3 | 3 | 3 | 3 | 4 | 16 | folded into D11 answer |
| D13 | IPS / SNIPS / doubly robust off-policy evaluation | S4 | 4 | 4 | 4 | 5 | 5 | 22 | **add** sys-ope-estimators |
| D14 | Position bias and unbiased LTR | S5, S7 | 4 | 4 | 3 | 2 | 4 | 17 | folded into D15; dup sys-design-recsys |
| D15 | Pointwise vs pairwise vs listwise; LambdaRank | S5, S7 | 4 | 4 | 4 | 5 | 4 | 21 | **add** sys-ltr-objectives |
| D16 | LambdaRank lambdas as code | S5 | 3 | 4 | 4 | 3 | 4 | 18 | reject (D15 covers it) |
| D17 | SimHash collision probability and amplification | S6, S7 | 3 | 4 | 5 | 4 | 5 | 21 | **add** sys-simhash-lsh |
| D18 | MinHash banding for Jaccard | S6 | 4 | 4 | 5 | 1 | 5 | 19 | xtrack (pt-minhash-lsh-math) |
| D19 | Bloom filter false-positive rate | S6 | 2 | 3 | 5 | 4 | 5 | 19 | reject (generic CS, not an ML-systems gap) |
| D20 | Reservoir sampling | S7 | 3 | 3 | 5 | 1 | 5 | 17 | xtrack (prob-reservoir-sampling) |
| D21 | Stratified / importance sampling of training data | S7 | 3 | 3 | 4 | 1 | 5 | 16 | xtrack probability |
| D22 | Negative sampling for implicit feedback | S7 | 4 | 3 | 4 | 1 | 5 | 17 | dup sys-two-tower-logq, sys-als-step |
| D23 | Class imbalance handling | S7 | 3 | 2 | 3 | 3 | 4 | 15 | reject (ml basics) |
| D24 | Model calibration | S7 | 4 | 3 | 4 | 1 | 5 | 17 | xtrack (ml-calibration-platt-isotonic) |
| D25 | Time-based splits and leakage | S7 | 4 | 3 | 4 | 2 | 5 | 18 | reject (N gate vs sys-feature-store, sys-train-serve-skew) |
| D26 | Batch vs online prediction | S7 | 3 | 2 | 3 | 4 | 4 | 16 | reject |
| D27 | Shadow and canary deployment | S7 | 4 | 3 | 4 | 5 | 4 | 20 | **add** sys-test-in-production (with D28, D30) |
| D28 | Interleaving (team-draft) vs A/B | S9 | 3 | 3 | 4 | 5 | 4 | 19 | merged into D27 |
| D29 | Team-draft interleaving as code | S9 | 3 | 3 | 4 | 4 | 4 | 18 | reject (merged into D27 as concept) |
| D30 | Bandits instead of A/B | S7 | 3 | 3 | 4 | 3 | 4 | 17 | merged into D27 (rl owns bandit algorithms) |
| D31 | Retraining cadence / continual learning | S7 | 3 | 3 | 3 | 4 | 4 | 17 | reject |
| D32 | System vs ML metrics, alarms | S7 | 3 | 2 | 3 | 1 | 4 | 13 | dup sys-shift-monitoring |
| D33 | Feedback loops | S7 | 4 | 3 | 4 | 1 | 4 | 16 | dup sys-online-offline-goodhart, sys-data-flywheel |
| D34 | Compression for edge serving | S7 | 3 | 3 | 3 | 1 | 4 | 14 | xtrack inference |
| D35 | Choosing an ANN index | S7 | 5 | 3 | 4 | 1 | 4 | 17 | dup sys-ann-tradeoffs |
| D36 | Sharding, replication, caching, load balancers | S7 | 3 | 2 | 3 | 1 | 4 | 13 | dup sys-consistent-hash, sys-p2c-routing |
| D37 | Utilization vs latency, Little's law (M/M/1) | S10, S7 | 4 | 4 | 5 | 5 | 5 | 23 | **add** sys-mm1-queueing |
| D38 | Harmful-content detection design | S7, S11 | 4 | 4 | 4 | 4 | 4 | 20 | **add** sys-design-safety-classifier |
| D39 | Fraud detection design | S7 | 3 | 4 | 3 | 3 | 4 | 17 | reject (overlaps D38: imbalance, adversaries) |
| D40 | Ad click prediction design | S7 | 3 | 4 | 3 | 3 | 4 | 17 | reject (overlaps sys-design-recsys) |
| D41 | Visual / multimodal search design | S7 | 3 | 3 | 3 | 3 | 4 | 16 | reject (RAG + ANN items cover it) |
| D42 | People-you-may-know | S7 | 3 | 3 | 3 | 1 | 4 | 14 | xtrack graphs |
| D43 | Autocomplete design | S7 | 3 | 3 | 3 | 4 | 4 | 17 | reject |
| D44 | Support chatbot with human fallback | S7 | 4 | 3 | 3 | 1 | 4 | 15 | dup sys-design-enterprise-rag, sys-design-agent-platform |
| D45 | Document QA over 10k PDFs | S8 | 5 | 3 | 3 | 1 | 4 | 16 | dup sys-design-enterprise-rag |
| D46 | Eval pipeline for an LLM product | S8 | 5 | 4 | 3 | 1 | 4 | 17 | dup sys-design-llm-eval |
| D47 | System to detect hallucinations | S8 | 4 | 3 | 3 | 3 | 3 | 16 | reject (RAG citation checks + eval cover it) |
| D48 | Prompt management and versioning | S8 | 2 | 2 | 3 | 4 | 4 | 15 | reject |
| D49 | Fine-tuning on private enterprise data | S8 | 3 | 3 | 3 | 3 | 4 | 16 | reject |
| D50 | Training infrastructure for a 7B model | S8 | 4 | 4 | 3 | 1 | 4 | 16 | xtrack pretraining |
| D51 | Multi-model routing | S8 | 4 | 4 | 4 | 1 | 4 | 17 | dup sys-invent-cascade-router |
| D52 | Guardrails: PII redaction, prompt injection | S7 | 4 | 3 | 3 | 2 | 4 | 16 | folded into D38; dup agent-platform |
| D53 | LLM gateway: rate limits, retries, fallbacks | S7 | 4 | 3 | 3 | 1 | 4 | 15 | dup token-bucket, retries, circuit-breaker |
| D54 | Semantic caching for LLM apps | S7 | 3 | 3 | 3 | 5 | 4 | 18 | reject |
| D55 | LLM-as-judge biases, pairwise win rate | S7 | 5 | 3 | 4 | 2 | 4 | 18 | dup sys-design-llm-eval (judges are posttraining/reasoning territory) |
| D56 | Interference / network effects in A/B tests | S7 | 2 | 4 | 4 | 5 | 4 | 19 | reject (marketplace-specific; low research-lab relevance) |
| D57 | Novelty and primacy effects | S7 | 4 | 2 | 4 | 1 | 5 | 16 | dup sys-ab-ztest pitfalls, sys-peeking |
| D58 | Exploration bandits in recsys | S7 | 4 | 3 | 4 | 1 | 4 | 16 | xtrack rl; mentioned in sys-design-recsys |
| D59 | Cold start | S7 | 4 | 3 | 3 | 1 | 4 | 15 | dup sys-design-recsys |
| D60 | Matrix factorization / collaborative filtering | S7 | 4 | 3 | 4 | 1 | 5 | 17 | dup sys-als-step |
| D61 | Two-tower retrieval | S7 | 5 | 3 | 4 | 1 | 5 | 18 | dup sys-two-tower-logq |
| D62 | Multi-stage ranking with blender | S7 | 4 | 3 | 3 | 1 | 4 | 15 | dup sys-design-recsys |
| D63 | Hybrid search and reranking | S7 | 4 | 3 | 4 | 1 | 4 | 16 | xtrack reasoning (rsn-bm25, rsn-rrf); dup enterprise-rag |
| D64 | Metadata filters in ANN | S7 | 4 | 3 | 3 | 1 | 4 | 15 | dup sys-ann-tradeoffs |
| D65 | nDCG / MRR definitions | S7 | 5 | 2 | 5 | 1 | 5 | 18 | dup sys-retrieval-metrics |
| D66 | Sync vs async data-parallel SGD | S7 | 3 | 3 | 3 | 3 | 4 | 16 | reject (pretraining territory) |
| D67 | Hedged requests | S7 | 4 | 3 | 4 | 1 | 5 | 17 | dup sys-tail-latency |

## Removed items

| id | reason |
|---|---|
| sys-puzzle-allreduce | Scored 18 with N = 2: the ring formula of sys-allreduce-time evaluated at realistic numbers. Its worked example moved into that item's answer. |
| sys-puzzle-ab-sample-size | Scored 16 with N = 1: it is `sample_size_per_arm(0.05, 0.005)`. The 31.2k-per-arm figure and the "relative 1% needs 100x" point moved into sys-ab-ztest. |
| sys-puzzle-pq-memory | Scored 17 with N = 2: the bytes per code are already computed in sys-pq-adc (96 B vs 3072 B) and sys-invent-pq (64 GB). The id overhead and the 104 GB total moved into sys-invent-pq. |
| sys-puzzle-tail-fanout | Scored 16 with N = 1: $1-0.99^{100}=0.634$ is sys-tail-latency's first key point. The inverse (a p99.99 leaf target) moved into that answer. |
| sys-puzzle-mcnemar | Scored 15 with N = 1: the identical 30-vs-15 example is sys-mcnemar's prompt and visible test, including the 165-vs-150 counterexample. Nothing needed to move. |

## Merged items (edits to kept answers)

| from | into | what moved |
|---|---|---|
| sys-puzzle-allreduce | sys-allreduce-time | worked 7B example (24.5 GB per GPU, 0.49 s, tends to 0.56 s) and what to do if it is not hidden |
| sys-puzzle-ab-sample-size | sys-ab-ztest | 5.0% to 5.5% needs about 31,200 per arm; a relative 1% lift needs about 3.1M |
| sys-puzzle-pq-memory | sys-invent-pq | 8-byte ids, 104 B per vector, 104 GB per 1B vectors vs 3.07 TB raw |
| sys-puzzle-tail-fanout | sys-tail-latency | inverse calculation: a p99.99 per-leaf target |
| D01/D03/D04/D05, D10, D12, D14, D28/D30, D52 (web) | the added items' answers | see the candidate table |

## Added items

| id | type | concept | source | score |
|---|---|---|---|---|
| sys-delta-method-ratio | math | Experiment statistics | https://arxiv.org/abs/1803.06336 | 23 |
| sys-mm1-queueing | math | Load balancing & reliability | https://en.wikipedia.org/wiki/M/M/1_queue | 23 |
| sys-eval-error-bars | code | Experiment statistics | https://arxiv.org/abs/2411.00640 | 22 |
| sys-ope-estimators | code | Retrieval & recommenders | https://arxiv.org/abs/1103.4601 | 22 |
| sys-puzzle-srm | puzzle | Experiment statistics | https://www.microsoft.com/en-us/research/articles/diagnosing-sample-ratio-mismatch-in-a-b-testing/ | 21 |
| sys-ltr-objectives | recall | Retrieval & recommenders | https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/ | 21 |
| sys-simhash-lsh | math | Vector search | http://www.mmds.org/ | 21 |
| sys-test-in-production | recall | Production ML | https://github.com/alirezadir/Machine-Learning-Interviews/blob/main/src/MLSD/ml-system-design.md | 20 |
| sys-design-safety-classifier | recall | System design | https://bytebytego.com/courses/machine-learning-system-design-interview/harmful-content-detection | 20 |
| sys-puzzle-design-effect | puzzle | Experiment statistics | https://arxiv.org/abs/2411.00640 | 20 |

**Links.** Every added item has a `source` field. Link chips:
- sys-simhash-lsh: MMDS is http-only (the build requires https links), so its chip points to Wikipedia's LSH page.
- sys-design-safety-classifier: the ByteByteGo chapter is client-rendered and was not readable, so its chip points to Llama Guard (arXiv 2312.06674, abstract verified).
- sys-puzzle-design-effect: no chip; its source is the same paper as sys-eval-error-bars.

**Code-item tests and planted bugs.** Expected values come from independent computations:
- **sys-eval-error-bars:** hand-derived cases (0.25; $\sqrt{1/12+1/16}$; $\sqrt{0.1}$ paired). Hidden tests compare against an explicit $O(n^2)$ double loop over same-cluster pairs, whereas the solution uses the grouped-sum identity. One test checks that singleton clusters reproduce the CLT SE exactly.
- **sys-ope-estimators:** a hand-worked 4-row example (IPS 1.0625, SNIPS 0.5, DR 0.5, ESS 2.249) and a deterministic-target case worked by hand. Also a 200k-sample simulation with a known true value of 0.33, and an exact check that DR with a perfect reward model equals the direct-method value.

Each bug was planted in the reference solution and run through the real runner. Every one failed at least one test:

| item | planted bug | failing tests |
|---|---|---|
| sys-eval-error-bars | $n$ instead of $n-1$ in the CLT variance | 0,1,2,4,5,6 |
| | cluster term includes $i=j$ | 1,3,4,5,6 |
| | paired analysed as unpaired | 2,5 |
| | $z = 2.0$ instead of 1.96 | 0,1,2 |
| sys-ope-estimators | inverted importance weights | 2,3,4 |
| | SNIPS normalized by $n$ | 0,2 |
| | DR without the direct-method term | 0,2,4,5 |
| | inverted ESS | 0,1,4 |
| | DR baseline uses $\hat r$ at the logged action only | 2,5 |

The inverted-weight bug passes the visible example by symmetry (weights 0.25 and 4 swap). That is why the hidden tests include an asymmetric deterministic-target case.

## Concepts that were missing (now filled)

- **Math items:** 0 -> 3 (delta method, M/M/1 and Little's law, SimHash). The track had no derivations.
- **Queueing theory** (utilization vs latency, Little's law, pooling, service-time variance) is the core of capacity planning and was absent. Now sys-mm1-queueing.
- **Ratio metrics and SRM**, the two most common A/B-analysis pitfalls, were only mentioned in passing in sys-ab-ztest. Now sys-delta-method-ratio and sys-puzzle-srm.
- **LLM-eval statistics:** clustered and paired SEs and the effective sample size. Directly relevant to research labs. Now sys-eval-error-bars and sys-puzzle-design-effect.
- **Counterfactual / off-policy evaluation** of recommenders (IPS, SNIPS, DR) was only named inside design answers. Now sys-ope-estimators.
- **Learning-to-rank objectives** were missing entirely, though the retrieval metrics existed. Now sys-ltr-objectives.
- **LSH for vector search.** Graph and quantization indexes were covered; hashing was not. Now sys-simhash-lsh.
- **Model rollout methods** (shadow, canary, interleaving, bandits). Now sys-test-in-production.
- **A classic ML design prompt with heavy class imbalance and adversaries:** harmful content. Now sys-design-safety-classifier.

## Cross-track duplicates (not edited; owner noted)

| our item | other item | owner | note |
|---|---|---|---|
| sys-allreduce-time, sys-ddp-buckets | pt-3d-parallelism, pt-zero-fsdp-comm | pretraining owns parallelism/ZeRO | No pretraining item covers collective algorithms (ring vs tree, alpha-beta) or DDP bucketing, so both stay here. If pretraining adds them, move these. |
| sys-ope-estimators | prob-importance-sampling | probability owns IS basics | Same identity and ESS, different application (logged bandit feedback, SNIPS, DR). |
| sys-eval-error-bars | int-asr-cluster-bootstrap | interp | Both handle clustered eval items: bootstrap of jailbreak success rate there, analytic clustered and paired SEs here. |
| sys-simhash-lsh | pt-minhash-lsh-math | pretraining (data dedup) | Different hash family; the AND/OR amplification formula appears in both. |
| sys-design-enterprise-rag | rsn-bm25, rsn-rrf, rsn-mmr, rsn-multihop-rag | reasoning owns RAG methods | Ours is the system-design view; methods are referenced only in prose. |
| sys-design-safety-classifier | interp safety items | interp owns safety research | Ours is classifier system design (thresholds, prevalence, review queues). |
| sys-reproducibility | (inference) batch-invariant kernels | systems | The inference pass rejected its own candidate for this, in favour of this item. |

## Process notes

- **All 5 puzzles failed the N <= 2 gate.** Each restated a kept code or recall item with numbers. The 2 replacement puzzles (SRM, design effect) test a fact no other item computes.
- **Highest-yield sources:**
  1. Primary methodology papers with formulas: Miller 2024, Deng et al. 2018, Dudík et al. 2011. They gave the most checkable new items.
  2. The alirezadir MLSD checklist: best for spotting syllabus gaps (LTR, shadow/canary, harmful content), but about 50% of its items were N = 1 here.
- **Client-rendered sources** (ByteByteGo, DeepML) and some blogs (Netflix returns 403) cannot be fetched. Cite them as topic sources only, without link chips.
