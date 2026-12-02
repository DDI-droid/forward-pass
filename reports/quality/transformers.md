# Quality pass: `transformers` track (pilot run)

File: `content_src/transformers.py` (id prefix `tf-`). Protocol: `QUALITY_PASS.md`. Run date: 2026-12-02.
Validation: `python tools/build.py content_src/transformers.py` reports **53 items, 19 code items checked, 0 errors, 0 warnings**.

## Summary

| | before | after |
|---|---|---|
| items | 40 | 53 (limit 32-54) |
| code | 16 (40%) | 19 (36%) |
| recall | 18 | 24 |
| math | 1 | 5 |
| intuition | 3 | 3 |
| puzzle | 2 | 2 |

- 39 existing items kept with their ids unchanged. 1 removed (merged into another item). 14 added, every one scoring at least 20/25.
- 3 kept items had concrete flaws fixed: an unsupported claim, a cross-track overlap and a merge target.
- The overloaded concept "Linear attention & SSMs" (8 items, 10 after additions) was split into "Linear attention" (6) and "SSMs & hybrids" (4). Ids are unchanged.

## Counts by concept

| concept | before | after | added | removed |
|---|---|---|---|---|
| Attention | 4 | 6 | tf-attention-backward, tf-scale-variance | |
| Multi-head & KV sharing | 4 | 4 | | |
| Positional encoding | 6 | 7 | tf-permutation-equivariance | |
| Transformer block | 8 | 8 | tf-modern-block | tf-gpt3-params-puzzle |
| Mixture of Experts | 4 | 6 | tf-moe-aux-free-bias, tf-moe-vs-dense | |
| Efficient attention | 3 | 5 | tf-sparse-attention, tf-local-global-kv-puzzle | |
| Linear attention (was "Linear attention & SSMs") | 8 | 6 | | (2 moved to SSMs & hybrids) |
| SSMs & hybrids (new label) | - | 4 | tf-selective-scan, tf-ssd-duality | |
| Mechanisms & ICL | 2 | 4 | tf-icl-gradient-descent, tf-ffn-kv-memory | |
| Architecture families | 1 | 3 | tf-rnn-cnn-attention, tf-mlm-objectives | |

Every concept now has at least 2 items, and the important ones have 4 or more. Architecture families was below the minimum (1) before this pass.

## Sources used

| # | source | what it gave |
|---|---|---|
| S1 | techinterview.org, "The transformer questions that go past the diagram" https://www.techinterview.org/post/3233476952/transformer-questions-past-the-diagram/ | 15 probes with expected answers; relevance calibration |
| S2 | techinterview.org, "What LLM interviewers ask about transformers" https://www.techinterview.org/post/3233476821/what-llm-interviewers-ask-about-transformers/ | 22 questions, ~8 in scope |
| S3 | amitshekhariitbhu/ai-engineering-interview-questions https://github.com/amitshekhariitbhu/ai-engineering-interview-questions | ~33 architecture questions (SWA, sinks, RNN vs Transformer, FFN) |
| S4 | SimranAnand1/LLMInterviewQuestions https://github.com/SimranAnand1/LLMInterviewQuestions | 15 questions (local vs global attention, long context) |
| S5 | spawn08 llmbase interview questions https://spawn08.github.io/llmbase/interview_questions | ~25 labelled Core/Advanced/Research (BERT, T5, SSM, Jamba) |
| S6 | InfraLens transformer questions https://fusheng-ji.github.io/InfraLens/interview/transformer.html | 16 questions (FFN role, SDPA vs Flash) |
| S7 | techinterview.org MoE page https://www.techinterview.org/post/3233477294/mixture-of-experts-moe-interview-questions/ | 7 MoE probes (total vs active, expert parallelism) |
| S8 | Raschka, *Machine Learning Q and AI*, ch. 8 and 16 https://sebastianraschka.com/books/ml-q-and-ai-chapters/ch16/ | 4 thin questions (complexity, "parallel yet expensive") |
| S9 | Stanford CS336 assignment 1 handout https://github.com/stanford-cs336/assignment1-basics | transformer_accounting; norm, post-norm, NoPE and SwiGLU ablations |
| S10 | Stanford CS336 assignment 2 handout https://github.com/stanford-cs336/assignment2-systems | flash_forward, flash_backward (with the D vector), causal flag |
| S11 | Stanford CS224n W25 assignment 4 https://web.stanford.edu/class/cs224n/assignments_w25/a4.pdf | attention copying/averaging, single- vs multi-head, permutation proof, RoPE |
| S12 | Berkeley EECS182 FA22 HW6/HW8 (third-party mirror) https://berkeleycs-web-archive.vercel.app/cs182/fa22/assets/assignments/hw6.pdf | sqrt(d_k) variance derivation, kernelized attention, Performer features |
| S13 | d2l.ai attention chapter (10.4-10.7) https://d2l.ai/chapter_attention/positional-information.html, .../attention-at-scale.html, .../windowed-linear-attention.html, .../what-attention-computes.html, and the transformer section | ~25 research-grade exercises (online-softmax merge, local/global KV, ICL head, rank collapse, init variance) |
| S14 | Raschka, "The Big LLM Architecture Comparison" https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison | current-model facts (Gemma 3 5:1 with window 1024, gpt-oss sinks, OLMo 2 norms, DeepSeek-V3 MoE) |
| S15 | HF blog, MoE load-balancing review https://huggingface.co/blog/NormalUhr/moe-balance | GShard to DeepSeek-V3 balancing, including the aux-free bias rule |
| S16 | Tri Dao, State Space Duality part I https://tridao.me/blog/2024/mamba2-part1-model/ | exact SSD formulation |
| S17 | Rush, Annotated S4 / Mamba: The Hard Way https://srush.github.io/annotated-s4/, https://srush.github.io/annotated-mamba/hard.html | SSM discretization, convolution vs scan |

Paper abstracts checked against arXiv (export.arxiv.org) for every new claim and link: 1706.03762, 1810.04805, 2003.10555, 2012.14913, 2212.07677, 2004.05150, 2007.14062, 1904.10509, 2502.11089, 2310.06825, 2412.19437, 2401.06066, 2405.21060, 2406.06484 (to check the hybrid claim), 2402.17762, 2410.10781, 2505.06708, 2309.16588, 2309.17453, 2307.08691.

## Judge: existing items (R relevance, D depth, C clarity, N novelty, K correctness confidence)

| id | type | R | D | C | N | K | total | decision |
|---|---|---|---|---|---|---|---|---|
| tf-sdpa-mask | code | 5 | 3 | 5 | 5 | 5 | 23 | keep |
| tf-causal-mask | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| tf-mha-forward | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| tf-gqa-attention | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| tf-rope-apply | code | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| tf-sinusoidal-pe | code | 3 | 2 | 5 | 3 | 5 | 18 | keep |
| tf-alibi-bias | code | 3 | 2 | 5 | 4 | 5 | 19 | keep |
| tf-preln-block | code | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| tf-swiglu-ffn | code | 3 | 2 | 5 | 3 | 5 | 18 | keep |
| tf-gpt-param-count | code | 4 | 3 | 5 | 4 | 5 | 21 | keep (absorbed the GPT-3 puzzle) |
| tf-moe-topk-router | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| tf-switch-aux-loss | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| tf-kv-cache-step | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| tf-flash-online-softmax | code | 5 | 5 | 5 | 3 | 5 | 23 | keep (N=3: near-twin of inf-online-softmax-attention) |
| tf-causal-linear-attention | code | 4 | 3 | 5 | 3 | 5 | 20 | keep |
| tf-deltanet-recurrence | code | 3 | 4 | 5 | 3 | 5 | 20 | keep (code twin of tf-invent-delta-rule) |
| tf-why-multihead | recall | 5 | 4 | 4 | 4 | 4 | 21 | keep |
| tf-attention-flops | math | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| tf-flashattention-io | recall | 5 | 4 | 4 | 2 | 5 | 20 | keep (N=2: near-identical to inf-flashattention; see cross-track) |
| tf-mqa-gqa-tradeoffs | recall | 5 | 4 | 4 | 4 | 5 | 22 | keep |
| tf-mla-latent-kv | recall | 4 | 5 | 4 | 5 | 4 | 22 | keep |
| tf-rope-properties | recall | 5 | 4 | 4 | 3 | 5 | 21 | keep |
| tf-rope-context-extension | recall | 5 | 5 | 4 | 5 | 4 | 23 | keep |
| tf-positional-schemes-compare | recall | 4 | 3 | 4 | 3 | 4 | 18 | keep |
| tf-preln-vs-postln | recall | 5 | 4 | 4 | 5 | 4 | 22 | keep |
| tf-qknorm-softcap | recall | 4 | 4 | 4 | 4 | 4 | 20 | keep |
| tf-tied-embeddings | recall | 3 | 3 | 4 | 5 | 4 | 19 | keep |
| tf-swiglu-why | recall | 4 | 3 | 4 | 3 | 5 | 19 | keep |
| tf-gpt3-params-puzzle | puzzle | 3 | 2 | 5 | 1 | 5 | 16 | **remove** (merged into tf-gpt-param-count) |
| tf-moe-collapse-capacity | recall | 5 | 4 | 4 | 5 | 4 | 22 | keep |
| tf-mixtral-active-params | puzzle | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| tf-invent-linear-attention | intuition | 4 | 4 | 4 | 3 | 5 | 20 | keep |
| tf-invent-gla-gating | intuition | 3 | 5 | 3 | 3 | 4 | 18 | keep |
| tf-invent-delta-rule | intuition | 3 | 5 | 4 | 3 | 4 | 19 | keep |
| tf-mamba-vs-linear-vs-ttt | recall | 4 | 5 | 3 | 4 | 4 | 20 | keep (concept relabelled to SSMs & hybrids) |
| tf-chunkwise-parallel | recall | 3 | 5 | 4 | 3 | 4 | 19 | keep |
| tf-recall-state-bottleneck | recall | 4 | 4 | 4 | 4 | 3 | 19 | keep, **fixed** (K 3 -> 4) |
| tf-induction-heads | recall | 5 | 4 | 4 | 4 | 5 | 22 | keep |
| tf-attention-sinks | recall | 4 | 4 | 4 | 2 | 4 | 18 | keep, **refocused** (N 2 -> 4) |
| tf-enc-dec-tradeoffs | recall | 4 | 3 | 4 | 5 | 4 | 20 | keep |

Near-duplicate pairs flagged and kept on purpose. Each pairs an implementation with a concept question, so they test different skills:
- tf-causal-linear-attention / tf-invent-linear-attention
- tf-deltanet-recurrence / tf-invent-delta-rule
- tf-swiglu-ffn / tf-swiglu-why
- tf-rope-apply / tf-rope-properties
- tf-flash-online-softmax / tf-flashattention-io

The gating and chunking material overlaps across tf-invent-gla-gating, tf-chunkwise-parallel and tf-mamba-vs-linear-vs-ttt; each still has a distinct focus.

## Judge: web candidates (91 collected, 14 added)

"dup" means an existing item already covers it (N = 1). "xtrack" means another track owns it.

| # | candidate (restated) | source | R | D | C | N | K | total | verdict |
|---|---|---|---|---|---|---|---|---|---|
| C01 | Derive Var(q·k); why sqrt(d_k) | S12, S1, S3 | 5 | 3 | 5 | 5 | 5 | 23 | **add** tf-scale-variance |
| C02 | Explain Q/K/V step by step | S3, S5, S6 | 3 | 1 | 4 | 1 | 5 | 14 | dup tf-sdpa-mask |
| C03 | Derive SDPA on a whiteboard | S2 | 3 | 2 | 4 | 1 | 5 | 15 | dup |
| C04 | Additive vs multiplicative attention | S1 | 2 | 2 | 4 | 4 | 5 | 17 | reject (historical) |
| C05 | When does attention copy one value | S11 | 3 | 2 | 4 | 2 | 5 | 16 | reject |
| C06 | Design a query that averages two values | S11 | 3 | 3 | 4 | 3 | 5 | 18 | reject |
| C07 | Single-head fragility to key-norm noise; multi-head fix | S11 | 3 | 3 | 3 | 2 | 4 | 15 | dup tf-why-multihead |
| C08 | Time/memory complexity of self-attention | S8, S6 | 4 | 2 | 5 | 1 | 5 | 17 | dup tf-attention-flops |
| C09 | "Parallelizable yet expensive" contradiction | S8 | 3 | 3 | 4 | 2 | 5 | 17 | folded into C10 |
| C10 | Self-attention vs RNN vs CNN: cost, sequential ops, path length | S3, S4, S8 | 4 | 3 | 5 | 4 | 5 | 21 | **add** tf-rnn-cnn-attention |
| C11 | Is attention feature selection? | S8 | 2 | 3 | 3 | 4 | 3 | 15 | reject |
| C12 | Attention backward pass (dQ, dK, dV, D vector) | S10 | 4 | 5 | 4 | 5 | 5 | 23 | **add** tf-attention-backward |
| C13 | Why a causal mask | S3, S5, S6 | 4 | 2 | 5 | 1 | 5 | 17 | dup tf-causal-mask |
| C14 | Tensor shapes in an MHA block | S4, S6 | 3 | 2 | 4 | 1 | 5 | 15 | dup tf-mha-forward |
| C15 | Why multiple heads | S1, S3, S5 | 5 | 3 | 4 | 1 | 5 | 18 | dup tf-why-multihead |
| C16 | Prove permutation equivariance without positions | S11, S5, S1 | 4 | 3 | 5 | 3 | 5 | 20 | **add** tf-permutation-equivariance |
| C17 | Can two position codes coincide | S11, S13 | 2 | 2 | 4 | 3 | 5 | 16 | reject |
| C18 | Merge two partial softmax states via LSE | S13 | 3 | 4 | 4 | 2 | 5 | 18 | reject here; good fit for inference (split-KV) |
| C19 | Arithmetic intensity of naive attention | S13 | 3 | 4 | 4 | 2 | 4 | 17 | xtrack (inference roofline) |
| C20 | Does FlashAttention make attention linear? | S1 | 4 | 2 | 5 | 1 | 5 | 17 | dup |
| C21 | FlashAttention-2 tiled forward | S10 | 5 | 5 | 5 | 1 | 5 | 21 | dup tf-flash-online-softmax |
| C22 | Count tiles visited for causal/window kernels | S10, S13 | 3 | 3 | 4 | 3 | 4 | 17 | reject |
| C23 | SDPA vs FlashAttention backend choice | S6 | 2 | 2 | 3 | 2 | 4 | 13 | reject |
| C24 | Long documents OOM: how to scale attention | S1, S2, S3, S4 | 5 | 3 | 3 | 3 | 4 | 18 | merged into C26 |
| C25 | Local vs global attention | S4 | 3 | 2 | 4 | 3 | 5 | 17 | merged into C26 |
| C26 | Sliding-window and sparse attention patterns | S3, S13 | 4 | 4 | 4 | 5 | 4 | 21 | **add** tf-sparse-attention |
| C27 | KV fraction of a local:global stack | S13, S14 | 4 | 3 | 5 | 4 | 5 | 21 | **add** tf-local-global-kv-puzzle |
| C28 | Receptive field of stacked windows | S13 | 3 | 2 | 5 | 3 | 5 | 18 | folded into C26 |
| C29 | GQA vs MHA | S1, S3, S5 | 5 | 3 | 4 | 1 | 5 | 18 | dup tf-mqa-gqa-tradeoffs |
| C30 | Why GQA over MQA in Llama 3 | S1 | 4 | 3 | 4 | 1 | 5 | 17 | dup |
| C31 | What the KV cache is and why it helps | S3, S5, S6 | 5 | 2 | 5 | 1 | 5 | 18 | dup tf-kv-cache-step |
| C32 | KV-cache size at 128k / 70B at 100k, batch 8 | S1, S4 | 5 | 3 | 5 | 1 | 5 | 19 | xtrack (inf-kv-math) |
| C33 | Explain MLA | S14 | 4 | 5 | 4 | 1 | 4 | 18 | dup tf-mla-latent-kv |
| C34 | MLA weight absorption as code | S14 | 4 | 4 | 3 | 3 | 4 | 18 | reject |
| C35 | Speed up decode without GQA | S4 | 3 | 3 | 2 | 2 | 3 | 13 | xtrack (inference) |
| C36 | Why positional encodings are needed | S1, S3 | 5 | 2 | 5 | 1 | 5 | 18 | dup |
| C37 | How RoPE works, why over learned | S3, S6 | 5 | 4 | 4 | 1 | 5 | 19 | dup tf-rope-properties |
| C38 | RoPE vs ALiBi | S5 | 4 | 3 | 4 | 1 | 4 | 16 | dup |
| C39 | Extend 4k to 32k after training | S1, S4 | 5 | 4 | 4 | 1 | 4 | 18 | dup tf-rope-context-extension |
| C40 | Additive codes vs RoPE under shifts | S13 | 3 | 4 | 4 | 2 | 5 | 18 | reject |
| C41 | Which additive biases keep the permutation symmetry | S13 | 2 | 3 | 4 | 3 | 4 | 16 | reject |
| C42 | RoPE offset preference | S13 | 3 | 4 | 3 | 2 | 4 | 16 | reject |
| C43 | RoPE in complex form | S11 | 3 | 2 | 5 | 1 | 5 | 16 | dup tf-rope-apply |
| C44 | NoPE ablation | S9 | 3 | 3 | 3 | 2 | 4 | 15 | dup |
| C45 | PI/NTK rescaling analysis | S13 | 4 | 4 | 3 | 1 | 4 | 16 | dup |
| C46 | Walk one token through a decoder layer | S1, S5, S6 | 5 | 2 | 4 | 1 | 5 | 17 | dup tf-preln-block |
| C47 | What a modern decoder block contains | S1, S5, S14 | 5 | 3 | 4 | 3 | 5 | 20 | **add** tf-modern-block |
| C48 | RMSNorm vs LayerNorm | S3, S5 | 4 | 2 | 5 | 1 | 5 | 17 | xtrack (dl-bn-vs-ln) |
| C49 | RMSNorm scale invariance and Jacobian | S13 | 3 | 4 | 4 | 3 | 5 | 19 | xtrack (dl normalization) |
| C50 | Pre-LN vs post-LN | S3, S9, S13 | 5 | 4 | 4 | 1 | 4 | 18 | dup tf-preln-vs-postln |
| C51 | Remove all norms and train | S9 | 3 | 3 | 3 | 2 | 3 | 14 | reject |
| C52 | SwiGLU what/why | S3, S5, S9 | 4 | 3 | 4 | 1 | 5 | 17 | dup tf-swiglu-why |
| C53 | Role of the FFN; key-value memory | S3, S6 | 3 | 4 | 4 | 5 | 4 | 20 | **add** tf-ffn-kv-memory |
| C54 | Residual-stream interpretation | S5 | 4 | 4 | 4 | 1 | 4 | 17 | xtrack (int-residual-stream) |
| C55 | Weight tying | S5 | 3 | 3 | 4 | 1 | 4 | 15 | dup tf-tied-embeddings |
| C56 | GPT-2 XL parameter/FLOP accounting | S9 | 4 | 3 | 5 | 1 | 5 | 18 | dup |
| C57 | QK-norm keeps attention entropy bounded | S13 | 4 | 4 | 4 | 1 | 4 | 17 | dup tf-qknorm-softcap |
| C58 | Residual-branch init 0.02/sqrt(2L) | S13 | 4 | 4 | 4 | 3 | 4 | 19 | xtrack (dl init) |
| C59 | Token/rank collapse in attention-only stacks | S13 | 3 | 5 | 3 | 4 | 3 | 18 | folded into C53 |
| C60 | Biases in attention layers | S14 | 2 | 2 | 4 | 3 | 4 | 15 | reject |
| C61 | Optimize the architecture for a 100k vocab | S4 | 3 | 3 | 2 | 3 | 3 | 14 | reject |
| C62 | Width vs depth | S14 | 3 | 3 | 3 | 4 | 3 | 16 | reject |
| C63 | What MoE is, Mixtral | S3, S4, S5 | 5 | 3 | 4 | 1 | 5 | 18 | dup |
| C64 | Router and load balancing | S5, S15 | 5 | 4 | 4 | 1 | 5 | 19 | dup |
| C65 | Expert choice vs token choice | S5 | 4 | 4 | 4 | 2 | 4 | 18 | dup (in tf-moe-collapse-capacity) |
| C66 | Total vs active params; MoE vs dense; expert parallelism | S7, S3 | 5 | 4 | 4 | 4 | 4 | 21 | **add** tf-moe-vs-dense |
| C67 | Router sends 80% of tokens to 3 experts | S7 | 5 | 4 | 4 | 1 | 4 | 18 | dup tf-moe-collapse-capacity |
| C68 | DeepSeek-V3 aux-loss-free bias routing | S15 | 4 | 3 | 5 | 4 | 4 | 20 | **add** tf-moe-aux-free-bias |
| C69 | Noisy top-k gating | deep-ml search | 3 | 2 | 4 | 3 | 5 | 17 | reject |
| C70 | Shared and fine-grained experts | S14, S15 | 4 | 3 | 4 | 3 | 4 | 18 | merged into C66 |
| C71 | What problem SSMs solve | S5 | 4 | 3 | 4 | 1 | 4 | 16 | dup |
| C72 | Mamba selection mechanism (verbal) | S5 | 4 | 4 | 4 | 2 | 4 | 18 | implemented as C73 |
| C73 | Selective scan code; LTI case equals a convolution | S16, S17 | 4 | 4 | 4 | 5 | 4 | 21 | **add** tf-selective-scan |
| C74 | Hybrids like Jamba | S5 | 4 | 3 | 4 | 1 | 4 | 16 | dup tf-recall-state-bottleneck |
| C75 | SSD: scalar-decay SSM as masked attention | S16 | 3 | 5 | 4 | 4 | 4 | 20 | **add** tf-ssd-duality |
| C76 | Quadratic-kernel attention feature map and cost | S12 | 3 | 3 | 5 | 2 | 5 | 18 | reject (in tf-invent-linear-attention) |
| C77 | Performer random features | S12 | 2 | 4 | 4 | 4 | 4 | 18 | reject |
| C78 | Decaying state: parallel/chunked forms, overflow | S13 | 3 | 4 | 4 | 2 | 4 | 17 | reject |
| C79 | Feature maps cannot sharpen like softmax | S13 | 3 | 4 | 3 | 3 | 4 | 17 | reject |
| C80 | RWKV (brief scope) | brief | 3 | 3 | 4 | 4 | 4 | 18 | folded into C73 answer |
| C81 | Induction heads | S13 | 5 | 4 | 4 | 1 | 5 | 19 | dup |
| C82 | Attention sinks | S3 | 4 | 3 | 4 | 1 | 4 | 16 | dup |
| C83 | One layer gives only bigrams/skip-trigrams | S13 | 3 | 3 | 4 | 2 | 4 | 16 | reject |
| C84 | A head that takes a gradient step (ICL as GD) | S13 | 4 | 5 | 4 | 5 | 4 | 22 | **add** tf-icl-gradient-descent |
| C85 | Zero vs mean ablation | S13 | 3 | 3 | 4 | 2 | 4 | 16 | xtrack (interp) |
| C86 | BERT vs GPT is the mask | S1 | 4 | 2 | 5 | 1 | 5 | 17 | dup tf-enc-dec-tradeoffs |
| C87 | When to choose encoder-decoder | S1 | 4 | 3 | 4 | 1 | 4 | 16 | dup |
| C88 | 80/10/10 masking, why BERT can't generate, ELECTRA, span corruption | S5, S3 | 4 | 3 | 5 | 5 | 5 | 22 | **add** tf-mlm-objectives |
| C89 | Cross-attention | S3 | 4 | 2 | 5 | 2 | 5 | 18 | dup |
| C90 | T5 text-to-text framing | S5 | 2 | 2 | 4 | 3 | 5 | 16 | reject |
| C91 | RoBERTa/ALBERT/DeBERTa differences | S5 | 2 | 2 | 3 | 4 | 4 | 15 | reject |

## Removed items

| id | reason |
|---|---|
| tf-gpt3-params-puzzle | Scored 16. Arithmetic-only restatement of the $12Ld^2$ rule already derived in tf-gpt-param-count (N = 1). Its GPT-3 numbers were merged into that item's answer. |

## Merged items

| from | into | what moved |
|---|---|---|
| tf-gpt3-params-puzzle | tf-gpt-param-count | the GPT-3 mental-math check ($12\cdot96\cdot12288^2\approx173.9$B, ~174.6B total) |
| C09, C24, C25, C28 (web) | tf-sparse-attention, tf-rnn-cnn-attention | folded into the answers of the new items |
| C59, C70, C80 (web) | tf-ffn-kv-memory, tf-moe-vs-dense, tf-selective-scan | rank collapse, shared/fine-grained experts, RWKV lineage |

## Added items

| id | type | concept | source | score |
|---|---|---|---|---|
| tf-attention-backward | code (hard) | Attention | https://github.com/stanford-cs336/assignment2-systems | 23 |
| tf-scale-variance | math | Attention | https://berkeleycs-web-archive.vercel.app/cs182/fa22/assets/assignments/hw6.pdf | 23 |
| tf-icl-gradient-descent | math | Mechanisms & ICL | https://d2l.ai/chapter_attention/what-attention-computes.html | 22 |
| tf-mlm-objectives | recall | Architecture families | https://spawn08.github.io/llmbase/interview_questions | 22 |
| tf-rnn-cnn-attention | recall | Architecture families | https://github.com/amitshekhariitbhu/ai-engineering-interview-questions | 21 |
| tf-sparse-attention | recall | Efficient attention | https://github.com/amitshekhariitbhu/ai-engineering-interview-questions | 21 |
| tf-local-global-kv-puzzle | puzzle | Efficient attention | https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison | 21 |
| tf-moe-vs-dense | recall | Mixture of Experts | https://www.techinterview.org/post/3233477294/mixture-of-experts-moe-interview-questions/ | 21 |
| tf-selective-scan | code | SSMs & hybrids | https://srush.github.io/annotated-mamba/hard.html | 21 |
| tf-permutation-equivariance | math | Positional encoding | https://web.stanford.edu/class/cs224n/assignments_w25/a4.pdf | 20 |
| tf-modern-block | recall | Transformer block | https://www.techinterview.org/post/3233476952/transformer-questions-past-the-diagram/ | 20 |
| tf-moe-aux-free-bias | code | Mixture of Experts | https://huggingface.co/blog/NormalUhr/moe-balance | 20 |
| tf-ssd-duality | math | SSMs & hybrids | https://tridao.me/blog/2024/mamba2-part1-model/ | 20 |
| tf-ffn-kv-memory | recall | Mechanisms & ICL | https://fusheng-ji.github.io/InfraLens/interview/transformer.html | 20 |

Every added item has a `source` field. A source `links` chip was added wherever the source is a public, stable page. Two kinds of source got no chip: the CS182 mirror, which is third-party and not the official course site, and the techinterview.org posts, which are blog pages of unknown permanence. Where the source was a question list, the items also carry paper links.

**Code-item tests.** Each new code item has 2 visible and 4-5 hidden tests.
- Expected values come from independent computations:
  - tf-attention-backward: central finite differences, an explicit per-row softmax-Jacobian reference, and hand-derived cases.
  - tf-selective-scan: the closed-form unrolled sum, and an FFT-style causal convolution for the time-invariant case.
  - tf-moe-aux-free-bias: a brute-force sorted-loop reference and hand calculations.
- Each test set was also **mutation-tested** with planted bugs:
  - tf-attention-backward: wrong $D$, missing $1/\sqrt d$, no max subtraction.
  - tf-moe-aux-free-bias: biased gates, flipped bias sign.
  - tf-selective-scan: exact-ZOH $B$, $\Delta$ ignored, off-by-one $C$.
- Every planted bug fails at least one test. The run caught one weak test: the overflow test for attention-backward did not actually overflow, so a hand-computed $2000$-logit case was added.

## Edited kept items (concrete flaws only)

| id | flaw | fix |
|---|---|---|
| tf-recall-state-bottleneck | Claimed "the DeltaNet paper found about 10% attention layers is enough". The paper (arXiv 2406.06484) only swaps 2 layers for global attention and states no threshold. | Now: "Jamba uses one attention layer per eight; the DeltaNet paper's hybrid swaps just two layers for global attention", plus SWA hybrids (Griffin, Samba, Based). |
| tf-attention-sinks | Half the item (StreamingLLM eviction, ~4 sink tokens) duplicated inf-attention-sinks. | Refocused on mechanism: why sinks form, massive activations (Sun et al. 2024), the emergence study (Gu et al. 2024), dependence evidence, and architectural fixes (sink logit / softmax+1, gated attention, ViT registers). Prompt points to the inference track for serving. Key points 5 -> 6; two paper links added. |
| tf-gpt-param-count | (merge target) | Answer gained the GPT-3 check from the removed puzzle. |
| 8 linear/SSM items | Concept "Linear attention & SSMs" would have held 10 items. | Relabelled to "Linear attention" (6) and "SSMs & hybrids" (4). Ids unchanged. |

All other kept items were fact-checked against their cited papers; no other errors were found.

## Concepts that were missing (now filled)

- **Sparse and sliding-window attention** was a standard sub-topic in the brief's scope but only mentioned inside the causal-mask answer. Now covered by tf-sparse-attention and tf-local-global-kv-puzzle.
- **SSM mechanics**: Mamba appeared only in comparison recalls; there was no discretization or scan code and no SSD duality. Now covered by tf-selective-scan and tf-ssd-duality. RWKV (in the brief's scope) is now covered inside tf-selective-scan's answer (RWKV-4 to RWKV-7 lineage), not as a standalone item; it scored 18.
- **The sqrt(d_k) classic** existed only in `_example.py`, which is never built. Now covered by tf-scale-variance, extended with the muP 1/d argument.
- **Attention backward**: no gradient-level attention item existed. Now covered by tf-attention-backward.
- **Architecture families**: had only 1 item. Added tf-rnn-cnn-attention (why attention replaced recurrence) and tf-mlm-objectives (encoder-side objectives).
- **System-level MoE trade-offs and modern balancing**: tf-moe-vs-dense and tf-moe-aux-free-bias.
- **Mechanism items beyond induction and sinks**: tf-icl-gradient-descent and tf-ffn-kv-memory.
- **Math items**: 1 -> 5.
- Not added, by scope rule: tokenization (pretraining), KV-cache sizing for serving (inference).

## Cross-track overlaps (for the other tracks' passes)

- **inference**:
  - `inf-flashattention` is near-identical to tf-flashattention-io, and `inf-online-softmax-attention` is near-identical to tf-flash-online-softmax. The brief puts FlashAttention in transformers, so the transformers items were kept. Recommendation for the inference pass: drop both, or refocus them on FlashDecoding / split-KV. Candidate C18 (merging partial softmax states by log-sum-exp) is a ready-made code item for that.
  - `inf-attention-sinks` should stay serving-focused. tf-attention-sinks no longer duplicates it.
- **dl**: C49 (RMSNorm scale invariance and Jacobian null space) and C58 (residual-branch init $0.02/\sqrt{2L}$) scored 19 but belong to dl's normalization and init concepts.
- **interp**: C85 (zero vs mean ablation) belongs there. tf-induction-heads overlaps int-head-scores slightly; this pass kept it, since it covers the ICL link while the interp item covers score computation.

## Protocol notes (pilot feedback)

**Most useful sources, ranked by yield per fetch**
1. **University handouts with concrete problems.** CS336 A2 produced the best new code item (FlashAttention backward with the D vector). CS336 A1 confirmed that our accounting and ablation coverage is complete. CS224n A4 gave the permutation proof; EECS182 HW6 gave the sqrt(d_k) derivation. These are well-posed and checkable, so C and K are high by construction.
2. **d2l.ai's rewritten attention chapter** (sections 10.4-10.7): the densest research-grade exercises, including online-softmax merging, local/global KV, the ICL gradient-step head, rank collapse and init variance. 4 of 14 additions trace to it directly or in part.
3. **Interview-question lists** (techinterview.org, amitshekhariitbhu, spawn08, InfraLens). Weak as content (shallow answers), but the best signal for R and for spotting missing classics: sqrt(d_k), RNN vs Transformer, the modern block, BERT masking. About 70% of their questions were already covered (N = 1).
4. **Raschka's architecture comparison**: the most efficient way to check current-model facts (Gemma 3 ratio and window, gpt-oss sinks, OLMo 2 norms).
5. Low yield:
   - Chip Huyen's book: its questions chapter has no transformer content.
   - Raschka's ML Q and AI: 3 thin questions.
   - DeepML/TensorTonic: problem lists are not readable by fetch, since the pages are client-rendered.
   - MIT 6.7960: problem sets not found via search.

**What the rubric got right**
- R and N together sorted ~90 web candidates quickly. Most "classic" web questions correctly landed at N = 1.
- The add threshold of 19 kept padding out: Performer features, MLA-absorption code, LSE merge and the tile-count exercise all scored 17-18 and were rejected.
- K flagged the one real factual problem in the existing set.

**What the rubric got wrong or left unspecified**
1. **N is defined within the track only.** It does not say what to do when another track already has the same item (FlashAttention x2 and attention sinks with inference; RMSNorm with dl; residual stream with interp). Suggest an explicit rule: the track whose scope names the topic keeps it, and the other track's pass drops or refocuses its copy, with a list of every other track's titles generated before step 1.
2. **Duplicates can clear the threshold on total score.** A 5-5-5-1-5 duplicate totals 21. Suggest a gate: N <= 2 means reject, or merge, regardless of total.
3. **Code items get C = 5 and K = 5 almost automatically**, since tests make them checkable. That is a built-in +2 over recall items. Consider scoring D for code as "does implementing it teach the mechanism".
4. **R is subjective** (expect +-1 between raters). It mildly favours 2017 classics over recent techniques labs do ask about (DeepSeek-V3 aux-free routing, SSD).
5. **The type-mix rule conflicts with CONTENT_SPEC's ~40% code target** when the gaps are conceptual. Code share fell 40% -> 36% here because the real gaps were concept and derivation questions.
6. **Concept relabelling is not covered.** I split one overloaded concept; ids are unaffected. Suggest explicitly allowing relabels that keep ids.

**Process additions worth making mandatory**
- **Mutation-test every new code item** (plant 2-3 bugs and confirm a test fails). This caught a non-overflowing "stability" test in 2 minutes.
- **Validate new items in a scratch file first.** `tools/build.py` accepts any `.py` path, so new items can be checked before touching the track file.
- **PDFs:** WebFetch returns raw PDF bytes. Instead, `curl` the PDF and extract it with `pypdf`. Note: `pypdf` lives in user site-packages, so run `python -P`, not `-I`.

**Time per step** (wall clock, one agent; total about 37 min)

| step | time | notes |
|---|---|---|
| 1. Inventory | ~8 min | Read spec, example and the 1720-line file; dumped titles of related tracks; read 10 overlapping items in full |
| 2. Web research | ~12 min | ~25 searches/fetches plus 5 PDF extractions; about half the fetches yielded candidates |
| 3. Judge | ~4 min | Scored inline while reading; writing the tables happened in step 6 |
| 4-5. Rewrite | ~10 min | 3 code items with mutation tests, 11 text items, 3 fixes, relabel; each `build.py` run takes ~13 s |
| 6. Report | ~8 min | |

Per-axis scoring of 131 rows (40 existing + 91 candidates) is the biggest cost in tokens, not wall time. For larger tracks, consider scoring only candidates that pass an N >= 2 pre-filter.
