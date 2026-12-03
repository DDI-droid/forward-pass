# Quality pass: `pretraining` track

File: `content_src/pretraining.py` (id prefix `pt-`). Protocol: `QUALITY_PASS.md`. Run date: 2026-12-02.
Validation: `python tools/build.py content_src/pretraining.py` reports **37 items, 14 code items checked, 0 errors, 0 warnings**. All ids are unique across every track.

## Summary

| | before | after |
|---|---|---|
| items | 36 | 37 (limit 29-48) |
| code | 13 (36%) | 14 (38%) |
| recall | 14 | 14 |
| math | 4 | 5 |
| intuition | 2 | 2 |
| puzzle | 3 | 2 |

- 32 existing items kept with ids unchanged. 4 removed: 2 arithmetic puzzles duplicated code items, and 2 items duplicated topics the `dl` track owns.
- 2 kept items were refocused to remove cross-track overlap: `pt-critical-batch-size` and `pt-wsd-annealing`. 2 were fact-fixed: `pt-contamination` and `pt-chinchilla-derivation`.
- 5 items added, each scoring 21-24: 2 code, 1 math, 1 intuition, 1 puzzle.
- Concept "Memory & parallelism" (6 items, 8 after additions) was split into "Memory & precision" (3) and "Parallelism" (5). `pt-wsd-annealing` moved to "Data". Ids are unchanged.

## Counts by concept

| concept | before | after | added | removed / moved |
|---|---|---|---|---|
| Tokenization | 4 | 4 | | |
| LM objective & eval | 5 | 5 | | |
| Scaling laws | 6 | 7 | pt-isoflop-fit, pt-chinchilla-loss-puzzle | pt-chinchilla-puzzle |
| Compute accounting | 5 | 4 | | pt-training-days-puzzle |
| Memory & precision (new label) | - | 3 | | (3 relabelled from Memory & parallelism) |
| Parallelism (new label) | - | 5 | pt-tp-mlp-shards, pt-comm-bound-dp-tp | (3 relabelled from Memory & parallelism) |
| Memory & parallelism (old label) | 6 | - | | split into the two above |
| Optimization & stability | 5 | 2 | | pt-wsd-schedule, pt-mup; pt-wsd-annealing moved to Data |
| Data | 5 | 7 | pt-data-wall | (+ pt-wsd-annealing) |

Every concept has at least 2 items. The important ones (scaling laws, parallelism, data, LM objective) have 5-7.

## Sources used

| # | source | what it gave |
|---|---|---|
| S1 | Stanford CS336 assignment 1 handout https://github.com/stanford-cs336/assignment1-basics | unicode/UTF-8, BPE training and encoding, tokenizer experiments, transformer and AdamW accounting (mostly confirmed existing coverage) |
| S2 | Stanford CS336 assignment 2 handout https://github.com/stanford-cs336/assignment2-systems | mixed-precision accumulation, checkpointing, DDP and sharding, ring collectives, DP/FSDP/TP/2D communication-vs-compute calculations (the best yield) |
| S3 | Stanford CS336 assignment 3 handout https://github.com/stanford-cs336/assignment3-scaling | IsoFLOP fitting procedure |
| S4 | Stanford CS336 assignment 4 handout https://github.com/stanford-cs336/assignment4-data | extraction, language ID, PII, Gopher rules, quality classifier, exact and MinHash dedup |
| S5 | mshojaei77 LLM interview guide https://mshojaei77.github.io/writing/interview/ | relevance calibration (tokenization, scaling laws, parallelism, precision) |
| S6 | SimranAnand1/LLMInterviewQuestions https://github.com/SimranAnand1/LLMInterviewQuestions | relevance calibration (vocab size, low precision) |
| S7 | DeepSeek LLM, arXiv 2401.02954 (PDF read) | batch-size and LR scaling laws: exponents 0.3271 and -0.1250, fitted over 1e17-2e19 FLOPs |
| S8 | Zhang et al. 2024, arXiv 2410.21676 | critical batch size scales mainly with data size |
| S9 | Besiroglu et al. 2024, arXiv 2404.10102 | Chinchilla Approach 3 replication |
| S10 | Muennighoff et al. 2023, arXiv 2305.16264 (PDF read) | 4 epochs; $R^*_D\approx15.4$, $R^*_N\approx5.3$; code up to 50%; perplexity filtering |
| S11 | Llama 3, arXiv 2407.21783 (PDF read) | annealing data, dataset valuation by annealing, checkpoint averaging |
| S12 | GSM1k, arXiv 2405.00332 | fact check (drop is up to 8% in the current version) |

## Judge: existing items (R relevance, D depth, C clarity, N novelty, K correctness confidence)

| id | type | R | D | C | N | K | total | decision |
|---|---|---|---|---|---|---|---|---|
| pt-bpe-train | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| pt-bpe-encode | code | 4 | 3 | 5 | 3 | 5 | 20 | keep |
| pt-lm-loss-shift | code | 4 | 2 | 5 | 4 | 5 | 20 | keep (near-twin of post-sft-masked-loss, see below) |
| pt-packing-mask | code | 3 | 2 | 5 | 4 | 4 | 18 | keep |
| pt-chinchilla-optimal | code | 5 | 2 | 5 | 4 | 5 | 21 | keep (absorbed pt-chinchilla-puzzle) |
| pt-training-days | code | 4 | 2 | 5 | 3 | 5 | 19 | keep (absorbed pt-training-days-puzzle) |
| pt-mfu | code | 4 | 2 | 5 | 3 | 5 | 19 | keep |
| pt-zero-memory | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| pt-activation-memory | code | 4 | 3 | 5 | 4 | 4 | 20 | keep |
| pt-wsd-schedule | code | 3 | 2 | 5 | 2 | 5 | 17 | **remove** (dl owns schedules) |
| pt-grad-accum | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| pt-mixture-temperature | code | 3 | 2 | 5 | 3 | 5 | 18 | keep |
| pt-minhash-jaccard | code | 3 | 3 | 5 | 3 | 5 | 19 | keep |
| pt-tokenizer-algorithms | recall | 4 | 3 | 4 | 4 | 4 | 19 | keep |
| pt-tokenizer-artifacts | recall | 4 | 3 | 4 | 4 | 4 | 19 | keep |
| pt-bits-per-byte | puzzle | 4 | 2 | 5 | 4 | 5 | 20 | keep |
| pt-contamination | recall | 5 | 3 | 4 | 4 | 3 | 19 | keep, **fixed** (K 3 -> 4) |
| pt-emergence-debate | recall | 4 | 4 | 4 | 4 | 4 | 20 | keep |
| pt-kaplan-vs-chinchilla | recall | 5 | 4 | 4 | 4 | 4 | 21 | keep |
| pt-chinchilla-derivation | math | 5 | 5 | 5 | 4 | 4 | 23 | keep, caveat added |
| pt-chinchilla-puzzle | puzzle | 4 | 1 | 5 | 1 | 5 | 16 | **remove** (its exact case is a hidden test of pt-chinchilla-optimal) |
| pt-overtraining-inference | recall | 5 | 4 | 4 | 4 | 4 | 21 | keep |
| pt-critical-batch-size | recall | 4 | 4 | 4 | 1 | 4 | 17 | **refocused** (N 1 -> 4, total 20) |
| pt-6nd-derivation | math | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| pt-training-days-puzzle | puzzle | 3 | 1 | 5 | 1 | 5 | 15 | **remove** (same numbers as pt-training-days test 2 and answer) |
| pt-mfu-hfu | recall | 4 | 3 | 4 | 3 | 4 | 18 | keep |
| pt-3d-parallelism | recall | 5 | 4 | 4 | 4 | 5 | 22 | keep |
| pt-pipeline-bubble | math | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| pt-mixed-precision | recall | 5 | 4 | 4 | 4 | 4 | 21 | keep (pretraining owns training-time precision) |
| pt-zero-fsdp-comm | recall | 4 | 4 | 4 | 3 | 4 | 19 | keep |
| pt-loss-spikes | recall | 5 | 4 | 4 | 4 | 4 | 21 | keep |
| pt-mup | intuition | 4 | 5 | 4 | 1 | 4 | 18 | **remove** (same prompt as dl-invent-mup; dl owns init/parametrization) |
| pt-wsd-annealing | intuition | 4 | 3 | 4 | 2 | 4 | 17 | **refocused** on data annealing (N 2 -> 4, total 19) |
| pt-data-quality-dedup | recall | 5 | 4 | 4 | 4 | 4 | 21 | keep |
| pt-minhash-lsh-math | math | 3 | 4 | 5 | 3 | 5 | 20 | keep |
| pt-data-mixture | recall | 4 | 3 | 4 | 3 | 4 | 18 | keep |

Near-duplicate pairs kept on purpose, because each pairs an implementation with a concept question:
- pt-mfu / pt-mfu-hfu
- pt-minhash-jaccard / pt-minhash-lsh-math
- pt-mixture-temperature / pt-data-mixture
- pt-zero-memory / pt-zero-fsdp-comm

## Judge: web candidates (58 collected, 5 added, 6 merged into existing or new items)

"dup" = an existing item already covers it (N = 1-2). "xtrack" = another track owns it.

| # | candidate (restated) | source | R | D | C | N | K | total | verdict |
|---|---|---|---|---|---|---|---|---|---|
| C01 | Why byte-level UTF-8 rather than UTF-16/32; why per-byte decoding breaks | S1 | 3 | 3 | 4 | 3 | 5 | 18 | reject (covered in BPE items) |
| C02 | Train BPE with explicit tie-breaking | S1 | 5 | 3 | 5 | 1 | 5 | 19 | dup pt-bpe-train |
| C03 | Tokenizer encode/decode with special tokens | S1 | 4 | 3 | 5 | 1 | 5 | 18 | dup pt-bpe-encode |
| C04 | Compression ratio; tokenizing one domain with another's tokenizer | S1 | 3 | 2 | 4 | 2 | 5 | 16 | reject |
| C05 | Tokenizer throughput; why uint16 ids | S1 | 2 | 1 | 5 | 3 | 5 | 16 | reject (trivia) |
| C06 | Balance vocabulary size | S6 | 4 | 3 | 4 | 1 | 4 | 16 | dup pt-tokenizer-algorithms |
| C07 | Optimize the architecture for a 100K vocab | S6 | 3 | 3 | 2 | 2 | 3 | 13 | reject |
| C08 | OOV words and multilingual tokenization | S5 | 4 | 2 | 4 | 1 | 5 | 16 | dup pt-tokenizer-artifacts |
| C09 | Params/FLOPs accounting for GPT-2 XL | S1 | 4 | 3 | 5 | 1 | 5 | 18 | dup (tf-gpt-param-count, pt-6nd-derivation) |
| C10 | AdamW peak memory vs batch size; max batch on 80 GB | S1 | 4 | 3 | 4 | 2 | 4 | 17 | reject (pt-zero-memory + pt-activation-memory) |
| C11 | GPT-2 XL training time on one H100 at 50% MFU | S1 | 3 | 2 | 5 | 1 | 5 | 16 | dup pt-training-days |
| C12 | Cosine LR schedule with warmup | S1 | 4 | 2 | 5 | 1 | 5 | 17 | xtrack (dl-warmup-cosine-lr) |
| C13 | Gradient clipping | S1 | 3 | 2 | 5 | 1 | 5 | 16 | xtrack (dl-clip-grad-norm) |
| C14 | Random-window data loader over a token array | S1 | 2 | 1 | 5 | 3 | 5 | 16 | reject |
| C15 | Stable cross-entropy | S1 | 4 | 2 | 5 | 1 | 5 | 17 | dup pt-lm-loss-shift |
| C16 | fp16 vs fp32 accumulation of many small numbers | S2 | 3 | 3 | 5 | 2 | 5 | 18 | dup (dl-bf16-swamping-math) |
| C17 | Which ops autocast keeps in fp32; bf16 vs fp16 | S2 | 4 | 3 | 4 | 1 | 5 | 17 | dup pt-mixed-precision |
| C18 | Memory profile: activations dominate at long context | S2 | 3 | 3 | 3 | 2 | 4 | 15 | reject |
| C19 | Memory-optimal checkpointing ($\sqrt L$ segments) | S2 | 4 | 4 | 4 | 1 | 5 | 18 | xtrack (dl-invent-grad-checkpointing) |
| C20 | torch.compile and fused kernels | S2 | 2 | 2 | 3 | 3 | 4 | 14 | reject |
| C21 | Naive vs flat vs bucketed-overlapped DDP | S2 | 4 | 4 | 4 | 3 | 4 | 19 | reject (N 3; the overlap assumption is in pt-comm-bound-dp-tp) |
| C22 | ZeRO-1 optimizer-state sharding and accounting | S2 | 4 | 3 | 4 | 1 | 5 | 17 | dup pt-zero-memory |
| C23 | FSDP implementation and accounting | S2 | 4 | 4 | 4 | 1 | 5 | 18 | dup pt-zero-fsdp-comm |
| C24 | Ring all-gather / reduce-scatter / all-reduce time | S2 | 5 | 4 | 5 | 4 | 5 | 23 | **merged** into pt-comm-bound-dp-tp (a) |
| C25 | "Alternate" ring all-reduce time | S2 | 3 | 3 | 4 | 3 | 5 | 18 | reject |
| C26 | DP compute vs communication: per-device batch >= C/W | S2 | 5 | 5 | 4 | 5 | 4 | 23 | **add** pt-comm-bound-dp-tp |
| C27 | FSDP compute vs communication bound | S2 | 4 | 4 | 4 | 3 | 4 | 19 | merged into pt-comm-bound-dp-tp |
| C28 | TP backward pass and communication bound | S2 | 4 | 4 | 4 | 4 | 4 | 20 | merged (bound in pt-comm-bound-dp-tp, mechanics in pt-tp-mlp-shards) |
| C29 | Column-then-row tensor-parallel MLP as code | S2, Megatron | 4 | 3 | 5 | 4 | 5 | 21 | **add** pt-tp-mlp-shards |
| C30 | Best FSDP x TP split to maximize devices | S2 | 4 | 5 | 3 | 4 | 3 | 19 | folded (conclusion only) into pt-comm-bound-dp-tp |
| C31 | IsoFLOP fit and extrapolation of N_opt, D_opt | S3 | 5 | 4 | 5 | 5 | 5 | 24 | **add** pt-isoflop-fit |
| C32 | Design a scaling-law study under a fixed budget | S3 | 5 | 5 | 2 | 3 | 3 | 18 | reject (open-ended) |
| C33 | Batch-size and LR scaling laws in compute | S7 | 4 | 4 | 4 | 4 | 4 | 20 | merged into refocused pt-critical-batch-size |
| C34 | Critical batch scales with data, not model size | S8 | 4 | 4 | 4 | 4 | 4 | 20 | merged into pt-critical-batch-size |
| C35 | Chinchilla Approach 3 replication critique | S9 | 4 | 3 | 4 | 4 | 5 | 20 | merged into pt-chinchilla-derivation; motivates C36 |
| C36 | Predict loss from the parametric fit (Gopher vs Chinchilla) | S5, S9 | 4 | 3 | 5 | 4 | 5 | 21 | **add** pt-chinchilla-loss-puzzle |
| C37 | Model size vs compute relationship | S5 | 4 | 2 | 4 | 1 | 5 | 16 | dup |
| C38 | How scaling laws guide design | S5 | 4 | 2 | 3 | 1 | 4 | 14 | dup |
| C39 | HTML-to-text extraction quality | S4 | 3 | 2 | 3 | 3 | 4 | 15 | reject |
| C40 | fastText language ID thresholds | S4 | 3 | 2 | 4 | 2 | 4 | 15 | reject |
| C41 | PII masking with regexes | S4 | 3 | 2 | 4 | 4 | 4 | 17 | reject |
| C42 | Harmful-content classifiers | S4 | 3 | 2 | 3 | 3 | 3 | 14 | reject |
| C43 | Gopher quality rules | S4 | 3 | 1 | 5 | 1 | 5 | 15 | dup |
| C44 | Quality classifier with Wikipedia-linked positives | S4 | 4 | 3 | 4 | 1 | 4 | 16 | dup pt-data-quality-dedup |
| C45 | Exact line deduplication | S4 | 3 | 2 | 5 | 2 | 5 | 17 | reject |
| C46 | MinHash + LSH document dedup | S4 | 4 | 3 | 5 | 1 | 5 | 18 | dup |
| C47 | Dataset quality and diversity | S5 | 4 | 2 | 3 | 1 | 4 | 14 | dup |
| C48 | Bias in training data | S5 | 3 | 2 | 3 | 3 | 3 | 14 | reject (interp) |
| C49 | Data-constrained regime: repeat, reallocate, code, synthetic data | S10 | 5 | 4 | 4 | 5 | 4 | 22 | **add** pt-data-wall |
| C50 | Use annealing to value a dataset | S11 | 4 | 4 | 4 | 3 | 5 | 20 | merged into refocused pt-wsd-annealing |
| C51 | MLM / NSP / autoregressive objectives | S5 | 3 | 2 | 4 | 1 | 5 | 15 | xtrack (tf-mlm-objectives) |
| C52 | Train at low precision without accuracy loss | S5, S6 | 5 | 3 | 3 | 1 | 4 | 16 | dup pt-mixed-precision |
| C53 | What FP8 is and why | S5 | 4 | 3 | 4 | 1 | 4 | 16 | dup |
| C54 | Pipeline-parallel efficiency | S5 | 4 | 3 | 4 | 1 | 5 | 17 | dup pt-pipeline-bubble |
| C55 | How ZeRO enables large models | S5 | 5 | 3 | 4 | 1 | 5 | 18 | dup |
| C56 | Implement gradient accumulation | S5 | 4 | 2 | 4 | 1 | 5 | 16 | dup pt-grad-accum |
| C57 | FSDP2 + QLoRA integration | S5 | 3 | 4 | 2 | 3 | 3 | 15 | reject |
| C58 | TPU vs GPU throughput and cost | S5 | 2 | 2 | 2 | 4 | 3 | 13 | reject |

## Removed items

| id | reason |
|---|---|
| pt-chinchilla-puzzle | Scored 16, N = 1. Same computation as pt-chinchilla-optimal, whose hidden test already uses $C=10^{24}$. Its numbers (91B, 1.8T tokens, ~700k H100-hours) were merged into that item's answer. |
| pt-training-days-puzzle | Scored 15, N = 1. Its inputs (7B, 2T tokens, 1024 A100, 50% MFU) are test 2 and the worked example of pt-training-days. The Llama 2 GPU-hours comparison was merged into that answer. |
| pt-mup | N = 1 across tracks. Same "invent μP" prompt and rubric as `dl-invent-mup`; topic ownership puts init/parametrization in dl. |
| pt-wsd-schedule | N = 2 across tracks. Schedules are owned by dl (`dl-warmup-cosine-lr` code, `dl-lr-schedules-wsd` concept). The WSD-specific code could move to dl in that track's pass. |

## Merged items

| from | into | what moved |
|---|---|---|
| pt-chinchilla-puzzle | pt-chinchilla-optimal | $C=10^{24}$ mental check: 91B / 1.8T / ~700k H100-hours |
| pt-training-days-puzzle | pt-training-days | ~150k GPU-hours vs Llama 2 7B's reported ~184k |
| C24, C27, C28, C30 (web) | pt-comm-bound-dp-tp | ring collective costs, FSDP bound, 2D conclusion |
| C33, C34 (web) | pt-critical-batch-size | DeepSeek LLM hyperparameter laws; CBS scales with data |
| C35 (web) | pt-chinchilla-derivation | Approach 3 caveat |
| C50 (web) | pt-wsd-annealing | annealing-based dataset valuation (Llama 3) |

## Added items

| id | type | concept | source | score |
|---|---|---|---|---|
| pt-isoflop-fit | code (medium) | Scaling laws | https://github.com/stanford-cs336/assignment3-scaling | 24 |
| pt-comm-bound-dp-tp | math (hard) | Parallelism | https://github.com/stanford-cs336/assignment2-systems | 23 |
| pt-data-wall | intuition (hard) | Data | https://arxiv.org/abs/2305.16264 | 22 |
| pt-tp-mlp-shards | code (medium) | Parallelism | https://github.com/stanford-cs336/assignment2-systems | 21 |
| pt-chinchilla-loss-puzzle | puzzle (medium) | Scaling laws | https://arxiv.org/abs/2404.10102 | 21 |

Each added item has a `source` field and a `links` chip to its source: the stable GitHub handout or the arXiv abstract.

**Code-item tests and mutation testing.**
- **pt-isoflop-fit:** 2 visible and 4 hidden tests.
  - Expected values come from hand-designed optima that lie exactly on $C^{0.5}$ and $C^{0.602}$ lines, plus `np.polyfit` as an independent OLS for the non-collinear case.
  - Planted bugs, each caught: argmax instead of argmin (5 tests fail); ties resolved to the first-listed run (1 hidden test); fitting in ln but predicting with $10^x$ (5); dropping the 6 in $D=C/(6N)$ (5).
- **pt-tp-mlp-shards:** 2 visible and 4 hidden tests.
  - Expected values come from a hand-computed example, a triple-loop reference over hidden units, and the unsharded `relu(x W1) W2`.
  - Planted bugs, each caught: ReLU applied after the all-reduce (6 tests fail); interleaved instead of contiguous shards (2: the output sum is unchanged, the partials are not); row-parallel $W_1$ (5).

The puzzle answer (0.046 nats) and every number in the new text items were computed independently in Python (Chinchilla fit, $C/W$ ratios, LSH and loss values).

## Edited kept items (concrete flaws only)

| id | flaw | fix |
|---|---|---|
| pt-contamination | Said GSM1k showed drops "up to ~13%". The current arXiv version (v4) says up to 8%; 13% was the v1 figure. | Now "up to 8% (current version of the paper)". |
| pt-chinchilla-derivation | Presented Approach 3's 0.45/0.55 split as settled. Besiroglu et al. 2024 show the published fit is inconsistent with Approaches 1-2. | Caveat paragraph added, plus Chinchilla and replication links. |
| pt-critical-batch-size | Near-copy of `dl-batch-size-lr`: noise scale, linear vs sqrt LR, B_crit growth. | Refocused on scaling: B_crit growth and batch ramps, CBS scaling with data size (Zhang et al.), DeepSeek LLM's $B_{opt}\propto C^{0.327}$, $\eta_{opt}\propto C^{-0.125}$, and the batch cap's effect on parallel layout. New prompt, answer, 5 key points and 3 links; priority 2 -> 3. |
| pt-wsd-annealing | Half of it duplicated `dl-lr-schedules-wsd` (WSD mechanics, river valley). | Refocused on data: mid-training and annealing mixes, Llama 3's annealing numbers (8B gains, 405B none), annealing-based dataset valuation (50%-trained 8B, 40B tokens, 30% weight), and risks. All facts checked against the Llama 3 PDF. Concept moved to Data. |
| pt-chinchilla-optimal, pt-training-days | merge targets | Answers gained the removed puzzles' checks. |
| 6 items | Concept "Memory & parallelism" would have held 8 items. | Relabelled to "Memory & precision" and "Parallelism"; ids unchanged. |

All other kept items were spot-checked against their papers, with no other errors found. Checks included PaLM's 46.2/57.8% MFU/HFU, Korthikanti's activation breakdown, Llama 3's cross-document mask, Chinchilla Table 2's exponents, FineWeb per-snapshot dedup, DCLM positives and GLM-130B's embedding-gradient shrink.

## Concepts that were missing (now filled)

- **Scaling-law fitting in practice:** nothing showed *how* a law is fitted from runs. pt-isoflop-fit (CS336 A3) now covers it, and pt-chinchilla-loss-puzzle uses the parametric form.
- **Communication vs compute limits of parallelism:** the parallelism items said what moves but never when it becomes the bottleneck. pt-comm-bound-dp-tp now derives ring costs, the per-device batch $\ge C/W$ rule for DP/FSDP, and the width cap on TP.
- **Tensor parallelism mechanics as code:** TP was only described in prose. pt-tp-mlp-shards adds it.
- **The data wall:** repetition limits, reallocation under data constraints, code and synthetic data, model collapse. pt-data-wall adds these.
- **Hyperparameter scaling and annealing-based data valuation:** filled through the two refocused items.

## Cross-track duplicates (for the other tracks' passes)

- **dl**:
  - `dl-invent-mup` was duplicated by pt-mup, now removed. dl owns this.
  - `dl-lr-schedules-wsd` and `dl-warmup-cosine-lr` overlapped pt-wsd-schedule (removed) and half of pt-wsd-annealing (refocused). dl owns schedules and could adopt a WSD code item.
  - `dl-batch-size-lr` overlapped the old pt-critical-batch-size, now refocused. dl keeps the LR-batch rule and the noise scale.
  - `dl-bf16-vs-fp16` is near-identical to pt-mixed-precision. Ownership gives training-time mixed precision to pretraining, so the dl pass should drop or refocus its copy. `dl-bf16-swamping-math` is a distinct numeric exercise on the same topic; dl may keep it or hand it over.
  - `dl-invent-grad-checkpointing` vs pt-activation-memory: different focus, so both kept.
- **transformers:** `tf-gpt-param-count` and `tf-attention-flops` overlap the accounting parts of pt-6nd-derivation and pt-mfu. Minor; no action.
- **theory:** `thy-ce-kl-perplexity` vs pt-bits-per-byte: different angles (information theory vs tokenizer normalization). No action.
- **systems:** `sys-design-llm-eval` covers contamination as a design question; pt-contamination keeps detection and mitigation.
- **posttraining (also mine):** pt-lm-loss-shift and post-sft-masked-loss share the shift, mask and token-mean mechanism. Kept, because one tests `ignore_index` plus perplexity and the other the prompt/response boundary.

## Protocol notes

- CS336 handouts were again the best source. Assignment 2's section 8 gave two strong items. Interview lists only confirmed relevance; most of their questions were N = 1.
- The N <= 2 gate removed two near-copies that would otherwise score 17-18.
- Refocusing (as in the pilot) handled overlaps where the other track owns half the topic.
- `tools/build.py` with no file argument defaults to `--all`. Always pass the file path.
