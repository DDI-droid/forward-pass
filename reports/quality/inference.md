# Quality pass: `inference` track

File: `content_src/inference.py` (id prefix `inf-`). Protocol: `QUALITY_PASS.md`, step 0 included. Run date: 2026-12-02.
Validation: `python tools/build.py content_src/inference.py` reports **36 items, 17 code items checked, 0 errors, 0 warnings**.

## Summary

| | before | after |
|---|---|---|
| items | 32 | 36 (allowed range 26-43) |
| code | 14 (44%) | 17 (47%) |
| recall | 11 | 11 |
| math | 3 | 5 |
| intuition | 2 | 2 |
| puzzle | 2 | 1 |

- **Kept unchanged:** 28 items, ids unchanged.
- **Refocused (ids kept):** 2 cross-track duplicates of transformers items. They now cover decode-time split-KV (Flash-Decoding).
- **Removed:** 2 puzzles that were arithmetic restatements of kept items (N = 1).
- **Added:** 6 items, each scoring at least 19/25.
- **Relabelled concepts (ids unchanged):**
  - "Attention kernels" became "Decode attention kernels".
  - "Quantization" became "Quantization & distillation", and now includes `inf-distillation-serving`.
  - The overloaded "Serving systems" (8 items) was split into "Paged KV & prefix caching" (4) and "Batching & scheduling" (4).

## Counts by concept

| concept | before | after | added | removed / moved |
|---|---|---|---|---|
| KV cache | 5 | 4 | | inf-puzzle-kv-per-token |
| Roofline & latency | 4 | 5 | inf-moe-decode-experts | |
| Decode attention kernels (was "Attention kernels") | 2 | 3 | inf-decode-attn-intensity | 2 refocused |
| Decoding & sampling | 3 | 4 | inf-constrained-decoding | |
| Speculative decoding | 5 | 5 | inf-tree-verify | inf-puzzle-spec-tokens |
| Quantization & distillation (was "Quantization") | 5 | 7 | inf-gptq-quantize | + inf-distillation-serving moved in |
| Paged KV & prefix caching (split from "Serving systems") | (8) | 4 | | |
| Batching & scheduling (split from "Serving systems") | | 4 | inf-puzzle-littles-law-kv | |

Every concept has at least 3 items. The important ones (KV cache, roofline, speculative decoding, quantization) have 4 or more.

## Sources used

| # | source | what it gave |
|---|---|---|
| I1 | How to Scale Your Model, inference chapter https://jax-ml.github.io/scaling-book/inference/ | 7 worked problems: KV size, max batch, load-time bound, MoE critical batch (E/k scaling), expert sharding, 2D sharding; Little's-law-style capacity reasoning |
| I2 | Stanford CS336 lecture 10 (inference) https://github.com/stanford-cs336/spring2025-lectures | decode attention intensity $ST/(S+T) < 1$, H100 ridge ~295, GQA/MLA/CLA, LLM.int8, AWQ, speculative proof, Orca/vLLM |
| I3 | Flash-Decoding, Stanford CRFM https://crfm.stanford.edu/2023/10/12/flashdecoding.html | why FA underuses SMs at decode; split-KV + LSE reduction; up to 8x end-to-end / 50x attention |
| I4 | GPTQ, arXiv 2210.17323 | OBS column update, Cholesky of $H^{-1}$, 1% damping, lazy batches |
| I5 | Willard & Louf, Efficient Guided Generation, arXiv 2307.09702 | FSM/regex-guided decoding with a precomputed vocabulary index (Outlines) |
| I6 | Medusa arXiv 2401.10774, EAGLE arXiv 2401.15077 | tree drafts, tree attention, typical acceptance, feature-level drafting |
| I7 | DeepSeek-V3 report arXiv 2412.19437, section 3.4 (HTML read directly) | prefill unit 32 GPUs / EP32; decode unit 40 nodes, 320 GPUs, EP320, one expert per GPU, redundant experts |
| I8 | spawn08 llmbase interview questions https://spawn08.github.io/llmbase/interview_questions | relevance: serving for 10k users, "cut 70B cost 4x", streaming, routing |
| I9 | alirezadir ML system design checklist https://github.com/alirezadir/Machine-Learning-Interviews/blob/main/src/MLSD/ml-system-design.md | GenAI serving checklist (KV, batching, quantization, spec decoding, routing, caching) |
| I10 | NVIDIA "Mastering LLM techniques: inference optimization", and the efficient-LLM survey arXiv 2312.03863 (search snippets only) | KV formula, KIVI/KVQuant per-channel keys and per-token values |
| I11 | Pilot report `reports/quality/transformers.md` | cross-track notes: C18 (LSE merge of partial softmax states) and C19 (attention arithmetic intensity) were handed to inference |

Every new claim was checked against its source: the I3 numbers, the I7 deployment numbers (from the arXiv HTML), the I2 decode intensity, and the I4 damping and Cholesky details. arXiv abstract pages were opened for every new link: 2307.09702, 2401.10774 (Medusa) and 2401.15077 (EAGLE). 2210.17323 and 2412.19437 were already in use and checked in the existing items or the pilot.

## Judge: existing items

Axes: R relevance, D depth, C clarity, N novelty (judged against all tracks), K correctness confidence.

| id | type | R | D | C | N | K | total | decision |
|---|---|---|---|---|---|---|---|---|
| inf-kv-cache-bytes | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| inf-kv-math | math | 5 | 3 | 5 | 4 | 5 | 22 | keep (absorbs the per-token puzzle) |
| inf-puzzle-kv-per-token | puzzle | 4 | 1 | 5 | 1 | 5 | 16 | **remove**: identical to part (a) of inf-kv-math |
| inf-kv-compression | recall | 5 | 4 | 4 | 4 | 4 | 21 | keep |
| inf-attention-sinks | recall | 4 | 4 | 4 | 4 | 5 | 21 | keep (serving-focused; tf-attention-sinks covers the mechanism) |
| inf-prefill-vs-decode | recall | 5 | 4 | 4 | 3 | 5 | 21 | keep |
| inf-decode-roofline | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| inf-roofline-math | math | 5 | 4 | 5 | 3 | 5 | 22 | keep |
| inf-latency-throughput | recall | 5 | 4 | 4 | 3 | 4 | 20 | keep |
| inf-flashattention | recall | 5 | 4 | 4 | 1 | 5 | 19 | **refocus** (N gate; near-copy of tf-flashattention-io). Rescored after the refocus: 5/4/4/5/4 = 22 |
| inf-online-softmax-attention | code | 5 | 5 | 5 | 1 | 5 | 21 | **refocus** (N gate; near-copy of tf-flash-online-softmax). Rescored: 5/4/5/4/5 = 23 |
| inf-sampling-filters | code | 5 | 3 | 5 | 5 | 4 | 22 | keep |
| inf-repetition-penalty | code | 3 | 2 | 5 | 5 | 4 | 19 | keep |
| inf-beam-search | code | 4 | 3 | 4 | 5 | 5 | 21 | keep |
| inf-spec-verify | code | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| inf-spec-exactness | math | 5 | 5 | 5 | 4 | 5 | 24 | keep |
| inf-spec-stats | code | 4 | 3 | 5 | 3 | 5 | 20 | keep (code twin of the exactness derivation) |
| inf-puzzle-spec-tokens | puzzle | 3 | 1 | 5 | 1 | 5 | 15 | **remove**: equals a hidden test of inf-spec-stats (alpha 0.5, gamma 3 gives 1.875) |
| inf-spec-variants | recall | 4 | 4 | 4 | 4 | 4 | 20 | keep |
| inf-int8-absmax | code | 5 | 2 | 5 | 4 | 5 | 21 | keep |
| inf-uint8-zeropoint | code | 4 | 2 | 5 | 4 | 5 | 20 | keep |
| inf-int4-group | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| inf-quant-methods | recall | 5 | 5 | 4 | 4 | 4 | 22 | keep |
| inf-invent-smoothquant | intuition | 4 | 5 | 4 | 3 | 5 | 21 | keep |
| inf-invent-paged-attention | intuition | 5 | 4 | 4 | 4 | 5 | 22 | keep |
| inf-paged-allocator | code | 4 | 3 | 5 | 3 | 5 | 20 | keep |
| inf-continuous-batching-sim | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| inf-continuous-batching | recall | 5 | 4 | 4 | 3 | 5 | 21 | keep |
| inf-prefix-cache-hits | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| inf-prefix-caching | recall | 4 | 3 | 4 | 3 | 4 | 18 | keep |
| inf-disaggregation | recall | 4 | 4 | 4 | 5 | 4 | 21 | keep |
| inf-distillation-serving | recall | 4 | 4 | 3 | 5 | 4 | 20 | keep (relabelled into Quantization & distillation) |

Near-duplicate pairs kept on purpose, because each pairs implementation with concept:
- inf-invent-paged-attention / inf-paged-allocator
- inf-continuous-batching / inf-continuous-batching-sim
- inf-prefix-caching / inf-prefix-cache-hits
- inf-spec-exactness / inf-spec-stats
- inf-quant-methods / inf-invent-smoothquant

inf-prefill-vs-decode and inf-roofline-math overlap (concept vs numbers); both are kept.

Fact checks on kept items found no errors. Checked: the DeepSeek-R1 distillation numbers (72.6 vs 47.0 AIME), StreamingLLM's 4 sink tokens, the 0.25 bits per weight overhead at g=64, and vLLM's reported 2-4x.

## Judge: web candidates (58 collected, 6 added, 2 used for refocusing)

"dup" means a kept item already covers it (N = 1-2). "xtrack" means another track owns it. "folded" means it went into the answer of an added item.

| # | candidate (restated) | source | R | D | C | N | K | total | verdict |
|---|---|---|---|---|---|---|---|---|---|
| C01 | KV bytes per token / per sequence for a given model | I1 Q1, I2, I10 | 5 | 3 | 5 | 1 | 5 | 19 | dup inf-kv-math |
| C02 | Largest batch that fits at 128k context | I1 Q2 | 4 | 3 | 5 | 2 | 5 | 19 | dup (inf-kv-math (c), inf-latency-throughput) |
| C03 | Weight-load time as a latency lower bound | I1 Q3 | 4 | 2 | 5 | 1 | 5 | 17 | dup inf-roofline-math (c) |
| C04 | Step latency at batch 4 vs 256 | I1 pop quiz | 4 | 3 | 5 | 1 | 5 | 18 | dup inf-decode-roofline |
| C05 | MoE total/active params and critical batch scaling with E/k | I1 Q5 | 4 | 4 | 4 | 4 | 4 | 20 | merged into C06 |
| C06 | Expected distinct experts per decode step; batch for compute-bound experts | I1 Q5, I7 | 4 | 5 | 4 | 4 | 4 | 21 | **add** inf-moe-decode-experts |
| C07 | Expert-sharded layout and HBM per chip | I1 Q6 | 3 | 4 | 3 | 3 | 3 | 16 | folded into C06 answer (EP320) |
| C08 | 2D weight-stationary sharding comms | I1 Q7 | 2 | 5 | 3 | 4 | 3 | 17 | reject (TPU-specific) |
| C09 | Choose sharding for prefill vs decode | I1 Q4 | 3 | 4 | 2 | 3 | 3 | 15 | reject (open-ended; no answer in source) |
| C10 | Critical batch ~240 (v5e) / ~295 (H100) | I1, I2 | 5 | 3 | 5 | 1 | 5 | 19 | dup inf-roofline-math |
| C11 | Decode attention intensity below 1; batching does not help | I2 | 4 | 5 | 4 | 4 | 4 | 21 | **add** inf-decode-attn-intensity (extended to GQA/MQA/MLA) |
| C12 | Arithmetic intensity of naive attention | pilot C19 | 3 | 4 | 4 | 2 | 4 | 17 | merged into C11 |
| C13 | GQA shrinks the KV cache by N/K | I2 | 5 | 2 | 5 | 1 | 5 | 18 | dup inf-kv-compression, tf-mqa-gqa-tradeoffs |
| C14 | MLA 512+64 latent | I2 | 4 | 4 | 4 | 1 | 4 | 17 | xtrack (tf-mla-latent-kv); used in C11 |
| C15 | Cross-layer / local attention for KV | I2 | 4 | 3 | 4 | 1 | 4 | 16 | dup inf-kv-compression |
| C16 | SSM/hybrid O(1) state vs KV | I2 | 4 | 3 | 4 | 1 | 4 | 16 | xtrack transformers |
| C17 | Diffusion LMs for parallel decoding | I2 | 3 | 3 | 3 | 5 | 3 | 17 | reject |
| C18 | LLM.int8() outlier decomposition code | I2 | 3 | 3 | 4 | 4 | 4 | 18 | reject |
| C19 | AWQ salient 0.1-1% channels | I2 | 4 | 3 | 4 | 1 | 4 | 16 | dup inf-quant-methods |
| C20 | AWQ scale grid-search code | I2, I4 | 3 | 4 | 4 | 3 | 4 | 18 | reject |
| C21 | GPTQ column-wise OBS update as code | I4 | 4 | 5 | 4 | 5 | 4 | 22 | **add** inf-gptq-quantize |
| C22 | Pruning + distillation with calibration data | I2 | 3 | 3 | 3 | 4 | 4 | 17 | reject |
| C23 | Two-token proof of speculative sampling | I2 | 5 | 4 | 5 | 1 | 5 | 20 | dup inf-spec-exactness |
| C24 | Draft/target pairings (70B/8B) | I2 | 3 | 2 | 4 | 1 | 4 | 14 | dup inf-spec-variants |
| C25 | Orca selective batching | I2 | 4 | 3 | 4 | 1 | 5 | 17 | dup inf-continuous-batching |
| C26 | Paged prefix sharing, copy-on-write | I2 | 4 | 3 | 4 | 1 | 5 | 17 | dup inf-invent-paged-attention |
| C27 | Why FA underuses the GPU at decode; split-KV | I3 | 5 | 4 | 4 | 5 | 4 | 22 | **refocus** inf-flashattention |
| C28 | Merge partial softmax states by log-sum-exp | I3, pilot C18 | 5 | 4 | 5 | 4 | 5 | 23 | **refocus** inf-online-softmax-attention |
| C29 | Paged split-KV kernels (PagedAttention V2) | I3 | 3 | 3 | 3 | 3 | 4 | 16 | folded into C27 |
| C30 | Regex/FSM-guided decoding with a vocabulary index | I5, I9 | 4 | 4 | 4 | 5 | 4 | 21 | **add** inf-constrained-decoding |
| C31 | CFG/JSON via pushdown automata (XGrammar) | I5 | 3 | 4 | 3 | 4 | 3 | 17 | folded into C30 answer |
| C32 | Tree attention mask and tree verification | I6 | 3 | 4 | 4 | 4 | 4 | 19 | **add** inf-tree-verify |
| C33 | EAGLE feature-level drafting | I6 | 4 | 4 | 4 | 1 | 4 | 17 | dup inf-spec-variants |
| C34 | Medusa typical acceptance | I6 | 3 | 3 | 3 | 2 | 4 | 15 | folded into C32 answer |
| C35 | Explain the KV cache | I8 Q27 | 5 | 2 | 5 | 1 | 5 | 18 | dup |
| C36 | Why GQA matters | I8 Q22 | 5 | 3 | 4 | 1 | 5 | 18 | xtrack (tf-mqa-gqa-tradeoffs) |
| C37 | Explain speculative decoding | I8 Q60 | 5 | 3 | 4 | 1 | 5 | 18 | dup |
| C38 | Design LLM serving for 10k concurrent users | I8 Q40 | 5 | 3 | 2 | 3 | 3 | 16 | reject (open-ended); its quantitative core became C39 |
| C39 | Little's law concurrency to resident KV | I8 Q40, I1 | 4 | 3 | 4 | 4 | 5 | 20 | **add** inf-puzzle-littles-law-kv |
| C40 | Cut the inference cost of a 70B model 4x | I8 Q42 | 5 | 4 | 2 | 2 | 3 | 16 | reject (synthesis of kept items) |
| C41 | Streaming inference API | I8 Q51 | 3 | 2 | 3 | 4 | 4 | 16 | reject |
| C42 | Multi-model routing | I8 Q53 | 4 | 3 | 3 | 1 | 4 | 15 | xtrack (sys-invent-cascade-router) |
| C43 | KIVI per-channel keys / per-token values | I10 | 4 | 3 | 4 | 1 | 4 | 16 | dup inf-kv-compression |
| C44 | KV quantization as code | I10 | 3 | 3 | 4 | 3 | 4 | 17 | reject |
| C45 | H2O heavy-hitter eviction code | I10 | 3 | 3 | 4 | 3 | 4 | 17 | reject |
| C46 | Multi-LoRA serving (S-LoRA/Punica) | I9 | 3 | 3 | 3 | 5 | 4 | 18 | reject |
| C47 | CUDA graphs and launch overhead at small batch | I9 | 2 | 3 | 4 | 5 | 4 | 18 | reject |
| C48 | Tensor-parallel decode: per-layer all-reduce latency | I1 appendix | 4 | 4 | 4 | 2 | 4 | 18 | reject (N gate; pt-3d-parallelism) |
| C49 | Disaggregated prefill/decode | I1, I9 | 4 | 4 | 4 | 1 | 4 | 17 | dup inf-disaggregation |
| C50 | Prefix caching | I1, I9 | 4 | 3 | 4 | 1 | 5 | 17 | dup |
| C51 | Swap vs recompute preemption cost model | I2 | 3 | 4 | 4 | 4 | 3 | 18 | reject |
| C52 | Long-context serving (KV offload, sparse decode) | I10 | 4 | 4 | 3 | 4 | 3 | 18 | reject |
| C53 | Temperature-0 non-determinism (batch invariance) | I9 | 4 | 3 | 4 | 2 | 4 | 17 | dup sys-reproducibility |
| C54 | Compute TTFT/TPOT/ITL/goodput from timestamps | I9 | 3 | 2 | 5 | 3 | 5 | 18 | reject |
| C55 | Prompt-lookup (n-gram) drafting code | I9 | 3 | 2 | 4 | 3 | 5 | 17 | reject |
| C56 | FP8 E4M3 vs E5M2 and scaling | I2 | 4 | 3 | 4 | 2 | 4 | 17 | dup inf-quant-methods |
| C57 | SQNR of about 6 dB per bit | I2 | 3 | 3 | 5 | 2 | 5 | 18 | reject (N gate) |
| C58 | Cost per million tokens from $/GPU-hour | I9 | 3 | 2 | 4 | 4 | 4 | 17 | reject |

## Removed items

| id | reason |
|---|---|
| inf-puzzle-kv-per-token | Scored 16, N = 1. It is the first line of inf-kv-math (327,680 B = 320 KiB per token), and inf-kv-cache-bytes's answer quotes the same figure. Nothing to merge; the number is already in both kept items. |
| inf-puzzle-spec-tokens | Scored 15, N = 1. It evaluates $(1-\alpha^{\gamma+1})/(1-\alpha)$ at $\alpha = 0.5, \gamma = 3$. That formula is derived in inf-spec-exactness, and this exact case is a hidden test of inf-spec-stats. |

## Refocused items (cross-track duplicates, ids kept)

| id | before | after |
|---|---|---|
| inf-flashattention | "What FlashAttention actually changes": tiling, online softmax, backward recompute, IO complexity. Near-identical to tf-flashattention-io. | "Flash-Decoding: why decode attention needs split-KV". Covers FA2's batch x heads parallelism at decode, split-KV with an LSE reduction, GQA head packing, paged gathers, and when splitting stops paying. New concept "Decode attention kernels". Source and link: CRFM Flash-Decoding. |
| inf-online-softmax-attention | Blockwise online-softmax attention forward. Near-identical to tf-flash-online-softmax. | `split_kv_decode(q, K, V, n_splits) -> (out, lse)`: per-chunk partial outputs and LSEs, then an exact merge, with empty chunks and 1000-scale logits. 7 tests (2 visible, 5 hidden) against a direct-softmax reference and a hand-derived case. Mutation-tested (below). |

## Merged items

| from | into | what moved |
|---|---|---|
| C05, C07 (web) | inf-moe-decode-experts | E/k critical-batch scaling; expert-parallel layout (DeepSeek-V3 EP320) |
| C12 (pilot C19) | inf-decode-attn-intensity | attention arithmetic intensity |
| C29, C31, C34 (web) | inf-flashattention, inf-constrained-decoding, inf-tree-verify | PagedAttention V2 split; XGrammar pushdown automata; Medusa typical acceptance |

## Added items

| id | type | concept | source | score |
|---|---|---|---|---|
| inf-gptq-quantize | code (hard) | Quantization & distillation | https://arxiv.org/abs/2210.17323 | 22 |
| inf-decode-attn-intensity | math | Decode attention kernels | https://github.com/stanford-cs336/spring2025-lectures | 21 |
| inf-moe-decode-experts | math | Roofline & latency | https://jax-ml.github.io/scaling-book/inference/ | 21 |
| inf-constrained-decoding | code | Decoding & sampling | https://arxiv.org/abs/2307.09702 | 21 |
| inf-puzzle-littles-law-kv | puzzle | Batching & scheduling | https://jax-ml.github.io/scaling-book/inference/ | 20 |
| inf-tree-verify | code | Speculative decoding | https://arxiv.org/abs/2401.10774 | 19 |

Every added and refocused item has a `source` field. `links` chips point to arXiv abstract pages, the CRFM post, the scaling book and the CS336 lecture repo. The Little's-law puzzle has no chip (its source is a background chapter, not the question).

**Code-item tests and planted bugs.** Expected values come from independent computations:
- **inf-online-softmax-attention:** a direct full-softmax reference (`_ref`), and a hand-derived $d=1$ case ($2e^2/(e^2+1)$, $\log(2e^2+2)$).
- **inf-gptq-quantize:** a brute-force reference that re-inverts $H$ restricted to the remaining columns at every step (no Schur or Cholesky trick). Also a hand-worked 1x3 example (0.28 vs 0.48 output error), the diagonal-$H$ case (must equal RTN), an error-reduction property vs RTN, grid membership, and input immutability.
- **inf-constrained-decoding:** hand-traced DFA masks for two grammars (`yes|no`, `-?[0-9]+`), plus tie, max-token and dead-end cases.
- **inf-tree-verify:** hand-built trees (Medusa-like 2x2, a chain, sibling ties, a depth-4 branch, an empty tree).

Each bug was planted in the reference solution and run through the real runner. Every one failed at least one test:

| item | planted bug | failing tests |
|---|---|---|
| inf-online-softmax-attention | uniform average of chunk outputs | 1,2,3,4,6 |
| | LSE without the chunk max | all 7 |
| | NaN from empty chunks | 3 |
| | LSE missing the $1/\sqrt d$ scale | 1-6 |
| inf-gptq-quantize | no error feedback (plain RTN) | 0,1,2,4 |
| | stale inverse (no Schur update) | 1,2,4 |
| | $H$ instead of $H^{-1}$ | 0,1,2,4 |
| | scale recomputed from updated weights | 1,2,3,5 |
| | mutates the caller's `W` | 4,5,6 |
| inf-constrained-decoding | checks only a token's first character | 3,4 |
| | EOS always allowed | 0,1,2,3,5,6,7 |
| | state advanced by first character only | 7 |
| | argmax ignores the mask | 1,4,5,7 |
| inf-tree-verify | mask has parent only, not all ancestors | 2,3,4 |
| | matches any node at the next depth, not a child | 0 |
| | no bonus token | all 7 |
| | uses the parent's prediction instead of the node's | 0,2,3,4,5 |

## Edited kept items

The only changes besides concept relabels are the two refocused items above. No factual flaw was found in the other 28 kept items.

## Concepts that were missing (now filled)

- **Decode-time attention kernels.** The track had FlashAttention (owned by transformers) but no split-KV / Flash-Decoding, and no quantitative decode-attention intensity. Filled by the two refocused items and inf-decode-attn-intensity, which covers MHA/GQA/MQA/MLA.
- **MoE serving.** Expert-touch rate, critical batch times E/k, expert parallelism. Filled by inf-moe-decode-experts.
- **Structured output / constrained decoding**, a standard engine feature (Outlines, XGrammar, JSON mode). Filled by inf-constrained-decoding.
- **Tree-based speculative verification** (Medusa/EAGLE/SpecInfer). The track only mentioned it in a recall. Filled by inf-tree-verify.
- **The GPTQ algorithm itself.** It was only described in a recall. Filled by inf-gptq-quantize.
- **Capacity planning with Little's law.** Filled by inf-puzzle-littles-law-kv.
- **Math items:** 3 -> 5.
- Considered but not added (scored 18 or below): multi-LoRA serving, CUDA-graph and launch overhead, swap-vs-recompute preemption, long-context KV offload, KV-quantization and H2O code.

## Cross-track duplicates (other tracks own these; not edited)

| our item | other item | owner | note |
|---|---|---|---|
| (was) inf-flashattention, inf-online-softmax-attention | tf-flashattention-io, tf-flash-online-softmax | transformers | resolved here by refocusing ours on decode split-KV |
| inf-decode-attn-intensity | tf-mqa-gqa-tradeoffs | transformers owns MQA/GQA; inference owns serving kernels | tf's answer says decode attention runs at "~1 FLOP/byte"; ours derives h/g across variants. Light overlap, fine. |
| inf-moe-decode-experts | tf-moe-vs-dense ("serving subtlety" paragraph) | transformers owns MoE architecture | ours quantifies the claim; consider trimming the tf paragraph to a pointer |
| inf-kv-cache-bytes, inf-kv-math | tf-local-global-kv-puzzle, tf-kv-cache-step | inference owns KV-cache memory | tf-local-global-kv-puzzle is a KV-memory calculation; acceptable as an architecture consequence, but it is in inference's scope |
| inf-quant-methods | post-qlora (NF4, double quantization) | posttraining | different purpose (fine-tuning memory); no action |
| (rejected C53) | sys-reproducibility | systems | batch-invariant kernels / temperature-0 non-determinism live there |

## Process notes

- **Shared scratchpad.** Several parallel track agents share one scratchpad directory, and another agent overwrote my `mutate.py` mid-run. Use a per-track subfolder for helper scripts (I moved to `scratchpad/qp_infsys/`).
- Text-level merging by top-level `{ "id": ... }` blocks with 4-space indentation worked cleanly for regrouping concepts without touching kept item text.
- The 58 candidates took about 12 fetches. The densest sources were the scaling book's inference chapter (worked problems with answers) and the CS336 lecture code (concrete intensity formulas). Interview lists were again mostly useful for relevance; about 60% of their questions were N = 1.
