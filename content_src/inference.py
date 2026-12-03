# Inference & Efficiency track for Forward Pass.
# Code items are numpy-only and deterministic; recall/math items are interview-grade summaries.
# Quality pass 2026-12-02: see reports/quality/inference.md.

ITEMS = [
    # ------------------------------------------------------------------ KV cache
    {
        "id": "inf-kv-cache-bytes",
        "type": "code",
        "track": "inference",
        "concept": "KV cache",
        "title": "KV-cache size calculator (GQA, window, dtype)",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement

```python
kv_cache_bytes(n_layers, n_kv_heads, head_dim, seq_len, batch, bytes_per_elem, window=None) -> number
```

Return the number of bytes needed to cache keys **and** values for a decoder-only transformer.

- Every layer stores one K and one V vector of size `head_dim` per KV head per cached token.
- With grouped-query attention, `n_kv_heads` can be smaller than the number of query heads; only KV heads matter.
- `bytes_per_elem` may be fractional (e.g. `0.5` for int4).
- If `window` is not `None` (sliding-window attention), only the last `min(seq_len, window)` tokens are cached.

$$\text{bytes} = 2 \cdot L \cdot H_{kv} \cdot d_h \cdot T_{\text{cached}} \cdot B \cdot b$$

**Example**
```
kv_cache_bytes(32, 32, 128, 4096, 1, 2)  ->  2147483648   # Llama-2-7B shape, fp16, 4k context: 2 GiB
```""",
        "starter": "def kv_cache_bytes(n_layers, n_kv_heads, head_dim, seq_len, batch, bytes_per_elem, window=None):\n    import numpy as np\n    pass\n",
        "solution": r"""def kv_cache_bytes(n_layers, n_kv_heads, head_dim, seq_len, batch, bytes_per_elem, window=None):
    import numpy as np
    t = seq_len if window is None else min(seq_len, window)
    return 2 * n_layers * n_kv_heads * head_dim * t * batch * bytes_per_elem
""",
        "tests": [
            {"call": "kv_cache_bytes(32, 32, 128, 4096, 1, 2)", "expect": "2147483648"},
            {"call": "kv_cache_bytes(80, 8, 128, 4096, 1, 2)", "expect": "1342177280"},
            {"call": "kv_cache_bytes(80, 8, 128, 32768, 8, 2)", "expect": "85899345920", "hidden": True},
            {"call": "kv_cache_bytes(32, 8, 128, 100000, 2, 1, window=4096)", "expect": "536870912", "hidden": True},
            {"call": "kv_cache_bytes(32, 32, 128, 1000, 1, 0.5)", "expect": "131072000", "hidden": True},
            {"call": "kv_cache_bytes(32, 8, 128, 1000, 1, 2, window=4096)", "expect": "131072000"},
        ],
        "answer": r"""Factor 2 for K and V, then layers x KV heads x head dim x cached tokens x batch x bytes. It is linear in context and batch, which is why KV cache, not weights, caps concurrency at long context: a 70B GQA model (80 layers, 8 KV heads, d=128, bf16) needs 320 KiB per token, 10 GiB per 32k-token sequence.

Pitfalls: using query heads instead of KV heads (overstates GQA models by $H/H_{kv}$, 8x for 70B); forgetting the factor 2; forgetting that a sliding window caps cached tokens. MLA-style latent caches and KV quantization change the per-token term, not the structure.""",
    },
    {
        "id": "inf-kv-math",
        "type": "math",
        "track": "inference",
        "concept": "KV cache",
        "title": "KV cache for a 70B GQA model at 32k context",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""A 70B model has 80 layers, 64 query heads, 8 KV heads (GQA), head dim 128, and serves in bf16. Compute (a) KV bytes per token, (b) KV bytes for one 32,768-token sequence, (c) for a batch of 8 such sequences, and (d) what (c) would be with full multi-head attention (64 KV heads). Compare with the weight memory.""",
        "answer": r"""(a) Per token: $2 \cdot 80 \cdot 8 \cdot 128 \cdot 2\,\text{B} = 327{,}680$ B = 320 KiB.

(b) One 32k sequence: $327{,}680 \times 32{,}768 = 10{,}737{,}418{,}240$ B = 10 GiB.

(c) Batch 8: 80 GiB, roughly 60% of the ~140 GB of bf16 weights ($70\text{e}9 \times 2$ B).

(d) MHA would multiply by $64/8 = 8$: 2.5 MiB per token, 80 GiB per sequence, 640 GiB for the batch. That is why GQA (and MLA, KV quantization) exist: at long context the KV cache, not the weights, limits batch size. Every decode step must also *read* the whole cache, so its size sets the bandwidth cost per step on top of the weights.""",
        "key_points": [
            "per-token KV = 2 * layers * kv_heads * head_dim * bytes = 327,680 B = 320 KiB",
            "one 32k-token sequence needs 10 GiB of KV cache",
            "batch of 8 needs 80 GiB, comparable to the ~140 GB of bf16 weights",
            "MHA with 64 KV heads would be 8x larger (640 GiB for the batch)",
            "KV cache size limits batch size and adds bandwidth cost to every decode step",
        ],
    },
    {
        "id": "inf-kv-compression",
        "type": "recall",
        "track": "inference",
        "concept": "KV cache",
        "title": "Ways to shrink the KV cache",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""List the main families of KV-cache reduction (architectural, numeric, eviction). For each, say what it changes, whether it needs training, and what it costs.""",
        "answer": r"""**Architectural (needs pretraining or uptraining).** MQA/GQA share K/V across groups of query heads, so the cache shrinks by $H/H_{kv}$ at small quality cost. MLA (DeepSeek-V2) caches a low-rank latent vector per token plus a small decoupled RoPE key. The K/V up-projections can be absorbed into the query and output projections, so attention runs against the latent. Cross-layer KV sharing and sliding-window or local layers also cut the cache.

**Numeric (post-training).** Store K/V in int8, FP8 or lower with per-head, per-channel or per-token scales. Keys have outlier channels, so per-channel scaling suits keys and per-token scaling suits values. Cost: quantization error, which builds up over long generations.

**Eviction or selection (training-free, lossy).** StreamingLLM keeps a few initial attention-sink tokens plus a recent window, which gives stable streaming but loses the middle of the context. H2O keeps "heavy hitters" (tokens with high accumulated attention) plus recent tokens. Both lose information you might need later, so needle-in-a-haystack retrieval and long multi-hop dependencies suffer.

**Orthogonal:** PagedAttention removes fragmentation waste, and prefix caching shares identical prefixes. Neither changes the bytes per token.""",
        "key_points": [
            "GQA/MQA share K/V across query heads: cache shrinks by H/H_kv, needs (up)training",
            "MLA caches a compressed low-rank latent per token (plus decoupled RoPE key); projections absorbed at inference",
            "KV quantization (int8/FP8/lower) with per-channel keys / per-token values; training-free but adds error",
            "eviction (StreamingLLM sinks + window, H2O heavy hitters) is training-free but lossy for long-range retrieval",
            "paging/prefix caching reduce waste and duplication, not per-token bytes",
        ],
    },
    {
        "id": "inf-attention-sinks",
        "type": "recall",
        "track": "inference",
        "concept": "KV cache",
        "title": "StreamingLLM and attention sinks",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Why does plain sliding-window KV caching collapse once the first tokens are evicted, and how does StreamingLLM fix it? What does it *not* give you?""",
        "answer": r"""Softmax attention must put its probability mass somewhere. Trained LMs learn to dump excess attention on the first few tokens, which every later token can see, whatever those tokens say. These are **attention sinks**. With a pure sliding window, once those initial KV entries are evicted the dumped mass is redistributed over the remaining tokens, the attention distribution shifts, and perplexity blows up.

StreamingLLM keeps the KV of a few initial tokens (4 in the paper) plus a rolling window of recent tokens. Positions are assigned by position *inside the cache*, not in the original text, so RoPE distances stay in the trained range. This gives stable generation on very long streams with no fine-tuning and constant memory. Pretraining with a dedicated learnable sink token lets one token play this role.

It does **not** extend the context window. Evicted content is gone, so the model cannot recall facts from the dropped middle. It is a fix for streaming stability (chat sessions, agents with long logs), not for long-context retrieval.""",
        "key_points": [
            "initial tokens receive large attention regardless of content because softmax needs a place to dump mass (attention sinks)",
            "evicting them in window attention shifts attention distributions and perplexity explodes",
            "fix: keep a few initial tokens' KV + rolling recent window, positions assigned within the cache",
            "no fine-tuning needed; a learnable sink token in pretraining also works",
            "does not extend effective context: evicted information cannot be recalled",
        ],
    },
    # ------------------------------------------------------------------ Roofline & latency
    {
        "id": "inf-prefill-vs-decode",
        "type": "recall",
        "track": "inference",
        "concept": "Roofline & latency",
        "title": "Prefill is compute-bound, decode is memory-bound",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Explain why prefill is compute-bound and decode is memory-bandwidth-bound, in terms of arithmetic intensity. What follows for batching, quantization and attention kernels?""",
        "answer": r"""Arithmetic intensity is FLOPs per byte moved from HBM. In **prefill** each weight matrix multiplies a $T \times d$ block of prompt tokens. That is a GEMM doing about $2T$ FLOPs per weight read, so for $T$ in the hundreds or thousands it sits above the ridge point (peak FLOP/s divided by bandwidth) and is compute-bound. Prefill time sets TTFT.

In **decode** each sequence contributes one token. Each step reads every weight once and does $2B$ FLOPs per weight, so intensity is about $B$ FLOPs per weight element (about $B/2$ per byte in bf16), far below a ridge of a few hundred. Step time is about (weight bytes + KV bytes) / bandwidth. That sets TPOT.

Consequences:
- Batching decode amortizes weight reads almost for free until intensity reaches the ridge.
- KV reads do not amortize, because each sequence reads its own cache. Decode attention is memory-bound at any batch size.
- Weight-only quantization (W4A16) speeds up decode by cutting bytes. W8A8/FP8 matters for compute-bound prefill and large batches.
- FlashAttention-style tiling targets prefill. Decode kernels (FlashDecoding, split-KV) parallelize over the KV length instead.
- Mixing the two phases causes interference, which is why chunked prefill and P/D disaggregation exist.""",
        "key_points": [
            "prefill: GEMM over many tokens, ~2T FLOPs per weight read, above ridge point -> compute-bound (TTFT)",
            "decode: one token per sequence, intensity ~ batch size, below ridge -> bandwidth-bound (TPOT)",
            "decode step time ~ (weight bytes + KV bytes) / HBM bandwidth",
            "batching amortizes weights but not per-sequence KV reads; decode attention stays memory-bound",
            "weight-only quantization helps decode; activation quantization (W8A8/FP8) helps compute-bound prefill",
        ],
    },
    {
        "id": "inf-decode-roofline",
        "type": "code",
        "track": "inference",
        "concept": "Roofline & latency",
        "title": "Decode step-time roofline bound",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement

```python
decode_step_bound(n_params, bytes_per_param, kv_bytes_per_seq, batch, mem_bw, peak_flops)
    -> (step_time_s, tokens_per_s_total, bound)
```

A roofline model of one decode step for a dense model with `batch` sequences:

- bytes moved = `n_params * bytes_per_param + batch * kv_bytes_per_seq` (all weights once, each sequence's KV cache once)
- FLOPs = `2 * n_params * batch` (ignore attention FLOPs)
- `t_mem = bytes / mem_bw`, `t_comp = flops / peak_flops`, `step_time = max(t_mem, t_comp)`
- `tokens_per_s_total = batch / step_time`
- `bound = "memory"` if `t_mem >= t_comp` else `"compute"`

**Example**
```
decode_step_bound(7e9, 2, 0, 1, 2e12, 1e15)  ->  (0.007, 142.857..., "memory")
```""",
        "starter": "def decode_step_bound(n_params, bytes_per_param, kv_bytes_per_seq, batch, mem_bw, peak_flops):\n    import numpy as np\n    pass\n",
        "solution": r"""def decode_step_bound(n_params, bytes_per_param, kv_bytes_per_seq, batch, mem_bw, peak_flops):
    import numpy as np
    nbytes = n_params * bytes_per_param + batch * kv_bytes_per_seq
    flops = 2.0 * n_params * batch
    t_mem = nbytes / mem_bw
    t_comp = flops / peak_flops
    step = max(t_mem, t_comp)
    return step, batch / step, ("memory" if t_mem >= t_comp else "compute")
""",
        "tests": [
            {"call": "decode_step_bound(7e9, 2, 0, 1, 2e12, 1e15)", "expect": "(0.007, 142.85714285714286, 'memory')"},
            {"call": "decode_step_bound(7e9, 2, 0, 1024, 2e12, 1e15)", "expect": "(0.014336, 71428.57142857143, 'compute')"},
            {"call": "decode_step_bound(7e9, 2, 5e8, 64, 2e12, 1e15)", "expect": "(0.023, 2782.608695652174, 'memory')", "hidden": True},
            {"call": "decode_step_bound(7e9, 0.5, 0, 1, 2e12, 1e15)", "expect": "(0.00175, 571.4285714285714, 'memory')", "hidden": True},
            {"call": "decode_step_bound(1e9, 2, 0, 2000, 1e12, 1e15)[2]", "expect": "'compute'", "hidden": True},
        ],
        "answer": r"""Step time is the max of the bandwidth time and the compute time. At batch 1 a 7B bf16 model reads 14 GB per token, so it is capped near 143 tok/s on 2 TB/s however many FLOPs you have. Batching is almost free until $2N B / \text{peak} > \text{bytes}/\text{BW}$, i.e. $B \gtrsim \text{peak}\cdot b/(2\,\text{BW})$ (about 1000 here with $b=2$). After that throughput saturates and per-token latency grows.

Per-sequence KV traffic (the third test) breaks the amortization. At long context, batching buys much less, because every extra sequence adds its own KV bytes. Int4 weights cut the batch-1 time 4x, which is why weight-only quantization is the usual first optimization for latency-bound serving. Real systems reach maybe 60-80% of these bounds (kernel efficiency, communication, sampling overhead).""",
    },
    {
        "id": "inf-roofline-math",
        "type": "math",
        "track": "inference",
        "concept": "Roofline & latency",
        "title": "Ridge point and decode speed for a 70B model",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Take a GPU with 1000 TFLOP/s dense bf16 and 3.35 TB/s HBM. (a) What is the ridge point? (b) For a 70B bf16 model at batch $B$, what is decode's arithmetic intensity, and roughly what batch makes it compute-bound (ignore KV)? (c) Upper-bound the batch-1 tokens/s on one GPU, ignoring capacity. (d) Is a 2048-token prefill compute- or memory-bound?""",
        "answer": r"""(a) Ridge = peak / BW = $10^{15} / 3.35\times10^{12} \approx 300$ FLOP/byte.

(b) Decode does about $2 \cdot 70\text{e}9 \cdot B$ FLOPs and reads $1.4\times10^{11}$ bytes of weights, so intensity $\approx B$ FLOP/byte. It becomes compute-bound only for $B \gtrsim 300$. KV reads add bytes that do not amortize, which pushes the threshold higher. Decode attention stays memory-bound at any batch.

(c) Batch-1 step time $\ge 1.4\times10^{11} / 3.35\times10^{12} \approx 42$ ms, so at most about 24 tok/s. (In practice the model is sharded across GPUs. Tensor parallelism over 8 GPUs gives about 8x the bandwidth, so roughly 190 tok/s minus communication.)

(d) Prefill of 2048 tokens has intensity of about 2048 FLOP/byte, far above 300, so it is compute-bound: about $2.9\times10^{14}$ FLOPs, at least 0.29 s at peak on one GPU.""",
        "key_points": [
            "ridge point = peak FLOP/s / bandwidth ~ 300 FLOP/byte",
            "bf16 decode intensity ~ batch size B FLOP/byte; compute-bound only near B ~ 300",
            "batch-1 decode time >= weight bytes / bandwidth ~ 42 ms -> <= ~24 tok/s on one GPU",
            "prefill of T tokens has intensity ~ T, so 2048-token prefill is compute-bound (~0.29 s at peak)",
            "KV-cache reads do not amortize with batch and keep decode attention memory-bound",
        ],
    },
    {
        "id": "inf-latency-throughput",
        "type": "recall",
        "track": "inference",
        "concept": "Roofline & latency",
        "title": "Latency vs throughput when choosing batch size",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""A serving team asks you to "just increase the batch size". Explain how per-token latency, throughput and memory change with batch size, and how you would pick it under a TPOT SLO.""",
        "answer": r"""In the memory-bound regime the decode step time is about (weights + $B \cdot$ KV per sequence) / BW. If KV traffic is small next to the weights, step time is roughly flat in $B$: throughput grows about linearly and per-token latency (TPOT) barely moves. This is free money.

As $B$ grows, two things end it. (1) **Compute ridge**: past $B \approx$ peak$\cdot b/(2\,$BW$)$ the step becomes compute-bound. Step time then grows linearly, throughput saturates, and TPOT rises. (2) **KV traffic and capacity**: each sequence adds its own KV reads, so with long contexts step time grows with $B$ well before the compute ridge. The max batch is capped at (HBM − weights − activations) / KV per sequence, and beyond that you preempt (swap or recompute).

Queueing adds more. Large batches with continuous batching keep GPUs full, but they raise TTFT when prefills queue up, and they increase prefill/decode interference.

Choose $B$ as the largest batch whose measured TPOT (p50/p99) meets the SLO. Then maximize **goodput** (requests per second that meet SLOs), not raw tokens/s. Levers that move the curve: quantization (fewer bytes), GQA/KV quantization (bigger batch fits), speculative decoding (better latency at small batch), and disaggregation (separate TTFT and TPOT tuning).""",
        "key_points": [
            "memory-bound: step time ~flat in batch, so throughput rises ~linearly at nearly constant TPOT",
            "past the compute ridge, step time grows with batch: throughput saturates, latency rises",
            "per-sequence KV reads and KV capacity limit batch earlier at long context",
            "choose largest batch meeting p99 TPOT SLO; optimize goodput, not raw tokens/s",
            "larger batches also raise TTFT/queueing and prefill-decode interference",
        ],
    },
    {
        "id": "inf-moe-decode-experts",
        "type": "math",
        "track": "inference",
        "concept": "Roofline & latency",
        "title": "MoE decode: experts touched per step and the batch needed",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""An MoE layer has $E$ routed experts and each token picks $k$ of them. Assume routing is uniform and independent across tokens.

(a) In one decode step with $B$ tokens, what is the expected number of distinct experts whose weights must be read from HBM? Evaluate it for $E=8, k=2$ at $B = 1, 8, 32$, and for $E=256, k=8$ (DeepSeek-V3-like) at $B = 1, 32, 256$.
(b) How many tokens does an active expert see on average? Roughly what batch makes the expert FFNs compute-bound on a GPU whose bf16 ridge is about 300 FLOP/byte?
(c) What do (a) and (b) imply for serving MoE models?""",
        "answer": r"""(a) An expert is missed by one token with probability $1 - k/E$, and by all $B$ tokens with probability $(1-k/E)^B$. By linearity of expectation:
$$E[\#\text{experts}] = E\left(1 - (1 - k/E)^B\right).$$
- $E=8, k=2$: 2.0 at $B=1$, 7.2 at $B=8$, 8.0 at $B=32$.
- $E=256, k=8$: 8 at $B=1$, about 163 at $B=32$, about 256 at $B=256$.

At batch 1 only the active parameters are read. By a few dozen tokens almost every expert is read, so weight traffic approaches the **total** parameter count, while FLOPs per token still match the active count.

(b) Total expert slots per step are $Bk$, spread over $E$ experts, so each expert sees about $Bk/E$ tokens. An expert matmul's intensity is about the number of tokens sharing its weight read, so it is compute-bound only when $Bk/E \gtrsim 300$, i.e. $B \gtrsim 300\,E/k$. That is about 1,200 tokens for $E/k = 4$ and about 9,600 for $E/k = 32$: the dense critical batch multiplied by the sparsity factor.

(c)
- Small-batch MoE decode is latency-cheap (only $k$ experts read), but its throughput advantage disappears in the bandwidth-bound middle regime.
- Efficient MoE serving needs very large aggregate batches. That is achieved with expert parallelism across many GPUs, so each GPU holds few experts and receives tokens from many replicas. DeepSeek-V3's decode unit uses 320 GPUs with EP320 (one expert per GPU) and redundant copies of hot experts.
- The costs: two all-to-alls per layer (dispatch and combine), and stragglers from load imbalance.""",
        "key_points": [
            "expected distinct experts = E * (1 - (1 - k/E)^B) by linearity of expectation",
            "numbers: 7.2 of 8 at B=8 (E=8,k=2); ~163 of 256 at B=32 (E=256,k=8): weight traffic approaches total, not active, parameters",
            "each active expert sees ~B*k/E tokens, so expert matmuls are compute-bound only for B >~ ridge * E/k",
            "MoE critical batch is the dense one times the sparsity factor E/k (~9,600 tokens for E/k = 32)",
            "serving needs huge aggregate batches via expert parallelism across many GPUs (DeepSeek-V3: EP320), paying all-to-all and load-imbalance costs",
        ],
        "source": "https://jax-ml.github.io/scaling-book/inference/",
        "links": [
            {"label": "How to Scale Your Model: inference", "url": "https://jax-ml.github.io/scaling-book/inference/"},
            {"label": "DeepSeek-V3 (arXiv)", "url": "https://arxiv.org/abs/2412.19437"},
        ],
    },
    # ------------------------------------------------------------------ Decode attention kernels
    {
        "id": "inf-flashattention",
        "type": "recall",
        "track": "inference",
        "concept": "Decode attention kernels",
        "title": "Flash-Decoding: why decode attention needs split-KV",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""At decode time (one new query token per sequence), a FlashAttention-2 kernel can leave most of a GPU idle, even though attention over a long KV cache dominates the step time. Explain why. How does Flash-Decoding (split-KV) fix it while keeping the result exact? How should a decode kernel treat GQA query heads and a paged KV cache, and when does splitting stop paying off?

(FlashAttention's tiling and online softmax for training and prefill are covered in the transformers track. Focus here on decode.)""",
        "answer": r"""**Why FA2 underuses the GPU at decode.** FA2 gives each thread block one (batch, head, query-block) tile. At decode the query length is 1, so there are only $B \cdot h$ blocks. With batch 1 and 16 heads that is 16 blocks on a GPU with 100+ SMs. Each block then streams the whole $T$-token cache alone, so most SMs idle exactly when the cache is long.

**Split-KV (Flash-Decoding).** Partition the cached sequence into $S$ chunks and launch $B \cdot h \cdot S$ blocks. Each block computes attention of the query against its chunk only and writes a chunk-normalized partial output $o_c$ plus its log-sum-exp $\ell_c = m_c + \log\sum_{j\in c} e^{s_j - m_c}$. A second, small reduction kernel computes $\ell = \log\sum_c e^{\ell_c}$ and $o = \sum_c e^{\ell_c - \ell}\, o_c$. This is exact, the same algebra as online softmax applied across chunks. The CRFM post reports attention up to 50x faster than FlashAttention and up to 8x faster end-to-end decoding at very long context (CodeLlama-34B).

**GQA.** Load each K/V tile once and use it for all $h/g$ query heads in the group (pack them as rows of the query tile), so each byte of cache serves several heads.

**Paged KV.** The kernel walks the block table and gathers pages. vLLM's PagedAttention V2 uses the same partition-then-reduce scheme for long sequences.

**When not to split.** If $B \cdot h$ already fills the SMs (large batch), or the context is short, the extra reduction pass and the HBM writes of the partials cost more than they save. Engines pick $S$ by a heuristic on SM count, $B \cdot h$ and $T$.""",
        "key_points": [
            "FA2 parallelizes over batch x heads x query blocks; at decode the query length is 1, so small batches give too few thread blocks to fill the SMs",
            "split-KV: partition the cached sequence into chunks processed in parallel, each writing a chunk-normalized partial output and its log-sum-exp",
            "a reduction rescales partials by exp(lse_c - lse_total) and sums them, so the result is exact",
            "GQA kernels read each K/V tile once for all query heads in the group; paged caches are gathered through the block table",
            "splitting pays at small batch and long context; at large batch the extra reduction and partial writes cost more than they gain",
        ],
        "source": "https://crfm.stanford.edu/2023/10/12/flashdecoding.html",
        "links": [{"label": "Flash-Decoding (Stanford CRFM)", "url": "https://crfm.stanford.edu/2023/10/12/flashdecoding.html"}],
    },
    {
        "id": "inf-online-softmax-attention",
        "type": "code",
        "track": "inference",
        "concept": "Decode attention kernels",
        "title": "Split-KV decode attention with log-sum-exp merge",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement one decode step of attention the way Flash-Decoding does it: split the KV cache into chunks, compute each chunk independently, then merge.

```python
split_kv_decode(q, K, V, n_splits) -> (out, lse)
```

- `q`: `(h, d)`, the queries of `h` heads for **one** new token (for example the query heads of one GQA group), all attending to the same cache. `K`: `(T, d)`, `V`: `(T, dv)`, with `T >= 1`. Scores are $s = qK^\top/\sqrt d$.
- Split the positions `0..T-1` with `np.array_split(np.arange(T), n_splits)`. Chunks may be empty when `n_splits > T`.
- **Per chunk** $c$ (independently): partial output $o_c = \mathrm{softmax}(s_c)\,V_c$ (normalized *within* the chunk) and $\ell_c = \log\sum_{j\in c} e^{s_j}$, computed stably. An empty chunk contributes nothing.
- **Merge:** $\ell = \log\sum_c e^{\ell_c}$, $\;\text{out} = \sum_c e^{\ell_c - \ell}\, o_c$.
- Return `out` with shape `(h, dv)` and `lse` = $\ell$ with shape `(h,)`. Both must stay finite for logits in the thousands.

**Example** (`d = 1`, scores `[2, 0, 2, 0]`)
```
split_kv_decode([[2.]], [[1.],[0.],[1.],[0.]], [[1.],[0.],[3.],[0.]], 2)
-> (array([[1.7616]]), array([2.8201]))
# chunk 0: o = e^2/(e^2+1) = 0.8808,   l = log(e^2+1)
# chunk 1: o = 3e^2/(e^2+1) = 2.6424,  l = log(e^2+1)   -> equal weights, out = 1.7616
```

The helpers `_data(seed, h, T, d, dv, scale)` and `_ref(q, K, V)` exist only for the tests.""",
        "setup": r"""def _data(seed, h=2, T=10, d=8, dv=5, scale=1.0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((h, d)) * scale, rng.standard_normal((T, d)) * scale, rng.standard_normal((T, dv))

def _ref(q, K, V):
    q = np.atleast_2d(np.asarray(q, float))
    S = q @ np.asarray(K, float).T / np.sqrt(q.shape[1])
    m = S.max(axis=1)
    P = np.exp(S - m[:, None])
    l = P.sum(axis=1)
    return (P @ np.asarray(V, float)) / l[:, None], m + np.log(l)
""",
        "starter": "def split_kv_decode(q, K, V, n_splits):\n    import numpy as np\n    pass\n",
        "solution": r"""def split_kv_decode(q, K, V, n_splits):
    import numpy as np
    q = np.atleast_2d(np.asarray(q, dtype=float))
    K = np.asarray(K, dtype=float)
    V = np.asarray(V, dtype=float)
    scale = 1.0 / np.sqrt(q.shape[1])
    lses, outs = [], []
    for idx in np.array_split(np.arange(K.shape[0]), n_splits):
        if len(idx) == 0:
            continue                                  # empty chunk: lse = -inf, no contribution
        s = (q @ K[idx].T) * scale                    # (h, chunk)
        m = s.max(axis=1, keepdims=True)
        p = np.exp(s - m)
        l = p.sum(axis=1, keepdims=True)
        outs.append((p @ V[idx]) / l)                 # chunk-normalized partial output
        lses.append((m + np.log(l))[:, 0])            # chunk log-sum-exp
    L = np.stack(lses)                                # (chunks, h)
    M = L.max(axis=0)
    w = np.exp(L - M)                                 # e^(l_c - M), safe
    lse = M + np.log(w.sum(axis=0))
    out = sum(w[c][:, None] * outs[c] for c in range(len(outs))) / w.sum(axis=0)[:, None]
    return out, lse
""",
        "tests": [
            {"call": "split_kv_decode([[2.]], [[1.],[0.],[1.],[0.]], [[1.],[0.],[3.],[0.]], 2)",
             "expect": "(np.array([[2 * math.e ** 2 / (math.e ** 2 + 1)]]), np.array([math.log(2 * math.e ** 2 + 2)]))"},
            {"call": "split_kv_decode(*_data(0), n_splits=3)", "expect": "_ref(*_data(0))"},
            {"call": "split_kv_decode(*_data(1, h=4, T=37, d=16, dv=3), n_splits=5)", "expect": "_ref(*_data(1, h=4, T=37, d=16, dv=3))", "hidden": True},
            {"call": "split_kv_decode(*_data(2, T=3), n_splits=8)", "expect": "_ref(*_data(2, T=3))", "hidden": True},
            {"call": "split_kv_decode(*_data(3, scale=40.0), n_splits=4)", "expect": "_ref(*_data(3, scale=40.0))", "hidden": True},
            {"call": "split_kv_decode(*_data(4, h=3, T=1), n_splits=1)", "expect": "_ref(*_data(4, h=3, T=1))", "hidden": True},
            {"call": "(lambda q, K, V: split_kv_decode(q, K, V, 2)[0] - split_kv_decode(q, K, V, 7)[0])(*_data(5, T=50, scale=3.0))",
             "check": "np.allclose(out, 0, atol=1e-9)", "hidden": True},
        ],
        "answer": r"""Per chunk keep three numbers per head: the chunk max $m_c$, the normalizer, and the normalized output $o_c$. Folding $m_c$ into $\ell_c = m_c + \log\sum e^{s-m_c}$ makes the merge one log-sum-exp across chunks. Subtracting $\max_c \ell_c$ before exponentiating keeps the merge finite for huge logits. The result is the exact softmax over all $T$ keys: $e^{\ell_c-\ell}$ is the share of total softmax mass that falls in chunk $c$.

**Cost.** Same FLOPs as plain attention, plus $O(S \cdot h \cdot d_v)$ extra writes and reads for the partials. On a GPU each chunk is a separate thread block, so a long cache keeps every SM busy even at batch 1. The reduction is a second, tiny kernel. Returning `lse` also lets you merge with other partial results: the attention over a shared prefix cache plus a per-request suffix (cascade attention), or over the pages of a paged cache.

**Pitfalls**
- Averaging the chunk outputs, or weighting them by chunk length, instead of by $e^{\ell_c}$.
- Weighting by un-shifted sums $\sum e^{s-m_c}$ that use different maxes in different chunks.
- Producing `nan` from an empty chunk ($-\infty - (-\infty)$).
- Forgetting the $1/\sqrt d$ scale in $\ell_c$ while using it for $o_c$.""",
        "source": "https://crfm.stanford.edu/2023/10/12/flashdecoding.html",
    },
    {
        "id": "inf-decode-attn-intensity",
        "type": "math",
        "track": "inference",
        "concept": "Decode attention kernels",
        "title": "Arithmetic intensity of decode attention: MHA, GQA, MQA, MLA",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""One decode step for one sequence: a single new token attends to a cache of $T$ tokens. The layer has $h$ query heads, $g$ KV heads, head dimension $d$, and a bf16 cache.

(a) Derive the FLOPs and the bytes read for the attention part (ignore projections), and hence its arithmetic intensity in FLOP/byte.
(b) Evaluate it for MHA, for GQA with 64 query and 8 KV heads, and for MQA with 64 query heads.
(c) DeepSeek-style MLA caches one 576-element vector per token (a 512-d latent plus a 64-d RoPE key), shared by all 128 heads. With the up-projections absorbed, each head scores against the 576-d vector and reads out a 512-d value. Estimate the intensity.
(d) Why does a larger batch not help? Which levers do raise it?""",
        "answer": r"""(a) Per query head: $QK^\top$ costs $2Td$ FLOPs and $PV$ another $2Td$, so the total is $4Tdh$. Bytes: K and V for $g$ heads, $2 \cdot T \cdot d \cdot g$ elements at 2 B, so $4Tdg$. Intensity $= 4Tdh / 4Tdg = h/g$ FLOP/byte: the number of query heads served by each KV head. It does not depend on $T$.

(b)
- MHA ($h=g$): about 1 FLOP/byte.
- GQA 64/8: about 8.
- MQA ($g=1$, $h=64$): about 64.

All of these are far below an H100-class ridge of about 300, so decode attention time is simply KV bytes / bandwidth.

(c) MLA: per cached token, $128 \times 2 \times (576 + 512) \approx 2.8\times10^5$ FLOPs against $576 \times 2 = 1152$ bytes, so about 240 FLOP/byte. That is close to the ridge. MLA decode attention is nearly compute-bound, which is a different kernel regime from GQA decode.

(d) Every sequence reads its own cache. Bytes and FLOPs both grow with $B$, so the ratio stays put; only the weight matmuls amortize over the batch. The levers that do raise it:
- more query heads per KV head (GQA, MQA, MLA);
- fewer bytes per element (FP8 or int4 KV cache);
- more query tokens per cache read: speculative verification of $\gamma+1$ tokens, or parallel samples and beams sharing a prefix that is read once, which multiply intensity by the number of queries.

Split-KV adds parallelism, not intensity.""",
        "key_points": [
            "attention FLOPs ~ 4*T*d per query head; bytes ~ 2*T*d*2 per KV head in bf16",
            "intensity ~ h/g FLOP/byte (query heads per KV head), independent of T: MHA ~1, GQA-8 ~8, MQA ~h",
            "MLA: 128 heads share one 576-element latent, giving ~240 FLOP/byte, near the ridge (almost compute-bound)",
            "batching does not raise it because each sequence reads its own cache",
            "levers: share KV across more query heads, quantize the cache, put more query tokens per cache read (speculative verification, shared prefixes)",
        ],
        "source": "https://github.com/stanford-cs336/spring2025-lectures",
        "links": [{"label": "Stanford CS336 lectures (inference)", "url": "https://github.com/stanford-cs336/spring2025-lectures"}],
    },
    # ------------------------------------------------------------------ Decoding & sampling
    {
        "id": "inf-sampling-filters",
        "type": "code",
        "track": "inference",
        "concept": "Decoding & sampling",
        "title": "Temperature, top-k, top-p and min-p (exact tie rules)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement

```python
sample_filter(logits, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0) -> np.ndarray
```

Return the final sampling distribution (same length as `logits`, removed tokens get probability 0, sums to 1). Apply these steps **in order, renormalizing after each filter**:

1. `p = softmax(logits / temperature)` (temperature > 0).
2. **top-k** (skip if `top_k == 0` or `top_k >= len(p)`): let `t` be the k-th largest probability (counting duplicates). Keep every token with `p >= t`, so ties at the boundary are **all kept**.
3. **top-p** (skip if `top_p >= 1`): sort tokens by probability descending, ties broken by **lower token index first**. Keep the shortest prefix whose cumulative probability is `>= top_p` (at least one token).
4. **min-p** (skip if `min_p == 0`): keep tokens with `p >= min_p * max(p)`.

**Example**
```
L = np.log([0.5, 0.2, 0.2, 0.1])
sample_filter(L, top_k=2)   ->  [5/9, 2/9, 2/9, 0]     # tie at the k-th value keeps 3 tokens
sample_filter(L, top_p=0.6) ->  [5/7, 2/7, 0, 0]       # tie broken by index
```""",
        "starter": "def sample_filter(logits, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0):\n    import numpy as np\n    pass\n",
        "solution": r"""def sample_filter(logits, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0):
    import numpy as np
    z = np.asarray(logits, dtype=np.float64) / temperature
    p = np.exp(z - z.max())
    p = p / p.sum()
    if top_k and top_k < len(p):
        kth = np.sort(p)[::-1][top_k - 1]
        p = np.where(p >= kth, p, 0.0)
        p = p / p.sum()
    if top_p < 1.0:
        order = np.argsort(-p, kind="stable")
        cum = np.cumsum(p[order])
        n_keep = min(int(np.searchsorted(cum, top_p)) + 1, len(p))
        mask = np.zeros(len(p), dtype=bool)
        mask[order[:n_keep]] = True
        p = np.where(mask, p, 0.0)
        p = p / p.sum()
    if min_p > 0:
        p = np.where(p >= min_p * p.max(), p, 0.0)
        p = p / p.sum()
    return p
""",
        "tests": [
            {"call": "sample_filter(np.log([0.5, 0.2, 0.2, 0.1]), top_k=2)", "expect": "[5/9, 2/9, 2/9, 0.0]"},
            {"call": "sample_filter(np.log([0.5, 0.2, 0.2, 0.1]), top_p=0.6)", "expect": "[5/7, 2/7, 0.0, 0.0]"},
            {"call": "sample_filter([1.0, 0.0], temperature=0.5)", "expect": "[0.8807970779778823, 0.11920292202211755]"},
            {"call": "sample_filter(np.log([0.5, 0.2, 0.2, 0.1]), min_p=0.3)", "expect": "[5/9, 2/9, 2/9, 0.0]", "hidden": True},
            {"call": "sample_filter([2.0, 1.0, 0.0, -1.0, 3.0], temperature=2.0, top_k=4, top_p=0.8)",
             "expect": "[0.3071958857184984, 0.1863237232258476, 0.0, 0.0, 0.506480391055654]", "hidden": True},
            {"call": "sample_filter([2.0, 1.0, 0.0, -1.0, 3.0], top_p=0.95, min_p=0.1)",
             "expect": "[0.24472847105479767, 0.09003057317038046, 0.0, 0.0, 0.6652409557748219]", "hidden": True},
            {"call": "sample_filter([1000.0, 999.0, -5.0], top_p=0.01)", "expect": "[1.0, 0.0, 0.0]", "hidden": True},
        ],
        "answer": r"""Temperature rescales logits (T<1 sharpens, T→0 is greedy). Top-k caps the candidate count. Top-p keeps the smallest high-mass set, so the candidate count adapts to the entropy. Min-p keeps tokens within a factor of the top token's probability, so it is scale-aware: permissive when the model is unsure, strict when it is confident. That holds up better at high temperature than top-p.

Implementation: a stable softmax with the max subtracted, `searchsorted(cum, top_p)` for the first index where cumulative mass reaches `top_p`, and a stable argsort for tie-breaking. Order matters. Libraries differ: HF applies warpers sequentially on logits, which is equivalent to renormalizing as here, while some engines compute every mask on the same distribution. Pitfalls: dropping boundary ties in top-k, returning an empty set in top-p (always keep the argmax), and overflow without the max shift.""",
    },
    {
        "id": "inf-repetition-penalty",
        "type": "code",
        "track": "inference",
        "concept": "Decoding & sampling",
        "title": "Repetition, frequency and presence penalties",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement

```python
apply_penalties(logits, prev_tokens, repetition_penalty=1.0, frequency_penalty=0.0, presence_penalty=0.0) -> np.ndarray
```

Return a **new** float array (do not modify the input). For each token id `t` that occurs `c_t >= 1` times in `prev_tokens`:

1. CTRL-style repetition penalty (applied once per distinct token): if `logit[t] > 0` divide it by `repetition_penalty`, otherwise multiply it by `repetition_penalty`.
2. Then subtract `frequency_penalty * c_t + presence_penalty`.

Tokens that never occurred are unchanged.

**Example**
```
apply_penalties([2.0, -1.0, 0.5], [0, 1, 1], repetition_penalty=2.0)  ->  [1.0, -2.0, 0.5]
```""",
        "starter": "def apply_penalties(logits, prev_tokens, repetition_penalty=1.0, frequency_penalty=0.0, presence_penalty=0.0):\n    import numpy as np\n    pass\n",
        "solution": r"""def apply_penalties(logits, prev_tokens, repetition_penalty=1.0, frequency_penalty=0.0, presence_penalty=0.0):
    import numpy as np
    from collections import Counter
    out = np.array(logits, dtype=float, copy=True)
    for t, c in Counter(prev_tokens).items():
        if out[t] > 0:
            out[t] = out[t] / repetition_penalty
        else:
            out[t] = out[t] * repetition_penalty
        out[t] -= frequency_penalty * c + presence_penalty
    return out
""",
        "tests": [
            {"call": "apply_penalties([2.0, -1.0, 0.5], [0, 1, 1], repetition_penalty=2.0)", "expect": "[1.0, -2.0, 0.5]"},
            {"call": "apply_penalties([2.0, -1.0, 0.5], [1, 1, 1, 2], frequency_penalty=0.5, presence_penalty=0.25)", "expect": "[2.0, -2.75, -0.25]"},
            {"call": "apply_penalties([3.0, 0.0, -2.0, 1.0], [0, 1, 2, 2], repetition_penalty=1.5, frequency_penalty=0.1)", "expect": "[1.9, -0.1, -3.2, 1.0]", "hidden": True},
            {"call": "(lambda x: (apply_penalties(x, [0], 2.0), x))(np.array([4.0, 1.0]))[1]", "expect": "[4.0, 1.0]", "hidden": True},
            {"call": "apply_penalties([1.0, 2.0], [])", "expect": "[1.0, 2.0]", "hidden": True},
        ],
        "answer": r"""The CTRL/HF repetition penalty is multiplicative and sign-aware. Dividing a positive logit or multiplying a negative one both push the token *down*. Naively dividing a negative logit would raise it, a classic bug. OpenAI-style frequency (per occurrence) and presence (once) penalties are additive in logit space, so the frequency term gives a log-linear penalty on repetition count.

Trade-offs: penalties are heuristics that fight degenerate loops in greedy or low-temperature decoding, but they also penalize legitimate repeats (variable names in code, entity names in QA, JSON keys). Many engines apply them only over the generated tokens, not the prompt. That choice changes behaviour a lot for RAG and tool outputs. Cost is $O(|\text{prev}| + V)$ per step. Use a count vector, not a Python loop, in production.""",
    },
    {
        "id": "inf-beam-search",
        "type": "code",
        "track": "inference",
        "concept": "Decoding & sampling",
        "title": "Beam search over a next-token log-prob oracle",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Implement

```python
beam_search(next_logprobs, eos, beam_width, max_len, alpha=0.0) -> (list_of_tokens, raw_logprob)
```

`next_logprobs(prefix_tuple)` returns a sequence of log-probabilities over the vocabulary (vocab size = its length). Rules:

- Start with one live hypothesis: the empty tuple with score 0.
- Each step, extend **every** live hypothesis by **every** token (score += log-prob). Sort all candidates by score descending, ties broken by the token tuple ascending, and keep the top `beam_width`.
- Among the kept candidates, those ending in `eos` move to a finished list; the rest stay live. Stop when no live hypotheses remain or after `max_len` steps; at that point remaining live hypotheses also count as finished.
- Return the finished hypothesis with the highest **normalized** score `score / len(tokens) ** alpha` (length includes `eos`; ties by token tuple ascending), as `(list(tokens), raw_score)`.

**Example** (`toy_lm` is provided; vocab {0, 1, 2=eos})
```
beam_search(toy_lm, 2, 1, 5)  ->  ([0, 2], log 0.2)    # greedy
beam_search(toy_lm, 2, 2, 5)  ->  ([1, 2], log 0.36)   # beam finds the better sequence
```""",
        "setup": r"""def toy_lm(prefix):
    table = {(): [0.5, 0.4, 0.1], (0,): [0.3, 0.3, 0.4], (1,): [0.05, 0.05, 0.9]}
    return np.log(table.get(tuple(prefix), [0.1, 0.1, 0.8]))

def toy_lm2(prefix):
    t = {(): [0.55, 0.4, 0.05], (0,): [0.05, 0.05, 0.9], (1,): [0.95, 0.03, 0.02],
         (1, 0): [0.02, 0.95, 0.03], (1, 0, 1): [0.01, 0.01, 0.98]}
    return np.log(t.get(tuple(prefix), [0.1, 0.1, 0.8]))
""",
        "starter": "def beam_search(next_logprobs, eos, beam_width, max_len, alpha=0.0):\n    import numpy as np\n    pass\n",
        "solution": r"""def beam_search(next_logprobs, eos, beam_width, max_len, alpha=0.0):
    import numpy as np
    live = [((), 0.0)]
    finished = []
    for _ in range(max_len):
        cands = []
        for seq, s in live:
            for v, l in enumerate(next_logprobs(seq)):
                cands.append((seq + (v,), s + float(l)))
        cands.sort(key=lambda c: (-c[1], c[0]))
        live = []
        for seq, s in cands[:beam_width]:
            if seq[-1] == eos:
                finished.append((seq, s))
            else:
                live.append((seq, s))
        if not live:
            break
    finished.extend(live)
    best = min(finished, key=lambda c: (-(c[1] / (len(c[0]) ** alpha)), c[0]))
    return list(best[0]), best[1]
""",
        "tests": [
            {"call": "beam_search(toy_lm, 2, 1, 5)", "expect": "([0, 2], float(np.log(0.2)))"},
            {"call": "beam_search(toy_lm, 2, 2, 5)", "expect": "([1, 2], float(np.log(0.36)))"},
            {"call": "beam_search(toy_lm2, 2, 2, 6, alpha=0.0)", "expect": "([0, 2], -0.7031975164134467)", "hidden": True},
            {"call": "beam_search(toy_lm2, 2, 2, 6, alpha=1.0)", "expect": "([1, 0, 1, 2], -1.0390800279667756)", "hidden": True},
            {"call": "beam_search(toy_lm2, 2, 1, 6, alpha=1.0)", "expect": "([0, 2], -0.7031975164134467)", "hidden": True},
            {"call": "beam_search(lambda p: np.log([0.7, 0.2, 0.1]), 2, 2, 3)", "expect": "([0, 0, 0], -1.0700248318161973)", "hidden": True},
        ],
        "answer": r"""Each step expands $B \times V$ candidates and keeps the top $B$: $O(T \cdot B V \log(BV))$ here, $O(TBV)$ with a partial sort. Greedy ($B=1$) commits to the locally best token (0.5) and ends up with a sequence of probability 0.2. Beam 2 keeps the runner-up and finds 0.36.

Length bias: summed log-probs favour short sequences, so systems divide by $|y|^\alpha$ (GNMT used a related penalty). With $\alpha=1$ the 4-token hypothesis wins on per-token score.

Why LLM chat rarely uses beam search: it maximizes likelihood, which for open-ended generation gives bland, repetitive text (likelihood is not quality). It also multiplies KV cache by $B$ (paged attention shares the prefix with copy-on-write). Beam search still shows up in constrained or structured decoding, MT/ASR, and in step-level search with a verifier (PRM-guided beams), where the score is no longer LM likelihood.""",
    },
    {
        "id": "inf-constrained-decoding",
        "type": "code",
        "track": "inference",
        "concept": "Decoding & sampling",
        "title": "Grammar-constrained decoding with a DFA token mask",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Structured-output engines (Outlines, XGrammar, JSON mode) compile the allowed language into an automaton and mask every token that would leave it. Implement the two core pieces.

```python
allowed_mask(vocab, delta, state, accepting, eos_id) -> np.ndarray   # bool, shape (V,)
constrained_greedy(logits_fn, vocab, delta, start, accepting, eos_id, max_tokens) -> list[int]
```

- `vocab`: list of token strings. `vocab[eos_id]` is the end-of-sequence token (its text is ignored). All other tokens are non-empty and may span **several characters**.
- `delta`: dict `{(state, char): next_state}` of a DFA. A missing key means that character is not allowed in that state.
- A non-EOS token is allowed in `state` iff feeding **all** its characters through `delta` from `state` never hits a missing key. EOS is allowed iff `state in accepting`.
- `constrained_greedy`: start from `start` with output `[]`. Each step call `logits_fn(tuple(out))` (a length-V array), pick the **allowed** token with the highest logit (ties: lowest id), append it, and advance the state through all of its characters. Stop after appending EOS, after `max_tokens` tokens, or when no token is allowed. Return the token ids.

**Example** (language `yes|no`; `YN_VOCAB`, `YN_DELTA`, `toy_logits` are provided)
```
YN_VOCAB = ["<eos>", "y", "yes", "no", "n", "o", "es", "e", "s", "maybe"]
YN_DELTA: 0-y->1-e->2-s->3,  0-n->4-o->5,  accepting {3, 5}
allowed_mask(YN_VOCAB, YN_DELTA, 0, {3, 5}, 0)
    -> [F, T, T, T, T, F, F, F, F, F]      # "y", "yes", "no", "n"
constrained_greedy(toy_logits, YN_VOCAB, YN_DELTA, 0, {3, 5}, 0, 10)
    -> [1, 7, 8, 0]                        # "y" + "e" + "s" + <eos>; the model wanted "maybe"
```""",
        "setup": r"""YN_VOCAB = ["<eos>", "y", "yes", "no", "n", "o", "es", "e", "s", "maybe"]
YN_DELTA = {(0, "y"): 1, (1, "e"): 2, (2, "s"): 3, (0, "n"): 4, (4, "o"): 5}
_TOY = [[0, 2, 1, 0.5, 0, 0, 0, 0, 0, 5], [3, 0, 0, 0, 0, 0, 1, 2, 4, 5],
        [3, 0, 0, 0, 0, 0, 0, 1, 0.5, 5], [0, 1, 1, 1, 1, 1, 1, 1, 1, 9]]

def toy_logits(prefix):
    return np.array(_TOY[min(len(prefix), 3)], dtype=float)

NUM_VOCAB = ["<eos>", "-", "12", "3", "-4", "a", "1a", "--", "0"]
NUM_DELTA = {(0, "-"): 1}
for _c in "0123456789":
    NUM_DELTA[(0, _c)] = 2
    NUM_DELTA[(1, _c)] = 2
    NUM_DELTA[(2, _c)] = 2
""",
        "starter": "def allowed_mask(vocab, delta, state, accepting, eos_id):\n    import numpy as np\n    pass\n\n\ndef constrained_greedy(logits_fn, vocab, delta, start, accepting, eos_id, max_tokens):\n    import numpy as np\n    pass\n",
        "solution": r"""def allowed_mask(vocab, delta, state, accepting, eos_id):
    import numpy as np
    mask = np.zeros(len(vocab), dtype=bool)
    for t, text in enumerate(vocab):
        if t == eos_id:
            mask[t] = state in accepting
            continue
        s, ok = state, len(text) > 0
        for ch in text:
            s = delta.get((s, ch))
            if s is None:
                ok = False
                break
        mask[t] = ok
    return mask


def constrained_greedy(logits_fn, vocab, delta, start, accepting, eos_id, max_tokens):
    import numpy as np
    out, state = [], start
    for _ in range(max_tokens):
        idx = np.flatnonzero(allowed_mask(vocab, delta, state, accepting, eos_id))
        if len(idx) == 0:
            break
        z = np.asarray(logits_fn(tuple(out)), dtype=float)
        t = int(idx[np.argmax(z[idx])])          # argmax returns the first (lowest id) on ties
        out.append(t)
        if t == eos_id:
            break
        for ch in vocab[t]:
            state = delta[(state, ch)]
    return out
""",
        "tests": [
            {"call": "allowed_mask(YN_VOCAB, YN_DELTA, 0, {3, 5}, 0)", "expect": "[False, True, True, True, True, False, False, False, False, False]"},
            {"call": "constrained_greedy(toy_logits, YN_VOCAB, YN_DELTA, 0, {3, 5}, 0, 10)", "expect": "[1, 7, 8, 0]"},
            {"call": "[allowed_mask(YN_VOCAB, YN_DELTA, s, {3, 5}, 0).tolist() for s in (1, 3)]",
             "expect": "[[False, False, False, False, False, False, True, True, False, False], [True] + [False] * 9]", "hidden": True},
            {"call": "[allowed_mask(NUM_VOCAB, NUM_DELTA, s, {2}, 0).tolist() for s in (0, 1, 2)]",
             "expect": "[[False, True, True, True, True, False, False, False, True], [False, False, True, True, False, False, False, False, True], [True, False, True, True, False, False, False, False, True]]", "hidden": True},
            {"call": "constrained_greedy(lambda p: np.array([0., 9, 1, 2, 8, 9, 9, 9, 0]), NUM_VOCAB, NUM_DELTA, 0, {2}, 0, 4)", "expect": "[1, 3, 3, 3]", "hidden": True},
            {"call": "constrained_greedy(lambda p: np.array([5., 1, 1, 1, 1, 1, 1, 1, 1]), NUM_VOCAB, NUM_DELTA, 0, {2}, 0, 6)", "expect": "[1, 2, 0]", "hidden": True},
            {"call": "constrained_greedy(lambda p: np.zeros(3), ['<eos>', 'x', 'yz'], {(0, 'a'): 1}, 0, {1}, 0, 5)", "expect": "[]", "hidden": True},
            {"call": "constrained_greedy(lambda p: np.array([0., 1, 1, 0, 0, 0, 0, 0, 0, 0]), YN_VOCAB, YN_DELTA, 0, {3, 5}, 0, 10)", "expect": "[1, 6, 0]", "hidden": True},
        ],
        "answer": r"""**Masking is exact enforcement.** A token is legal only if *all* its characters keep the automaton alive. Checking only the first character lets `"1a"` through after a digit and breaks the grammar mid-token. After choosing a token, advance the state through every character it contains.

**Make it fast.** Recomputing the mask by scanning the vocabulary is $O(V \cdot \text{len})$ per step, too slow for $V \approx 128$k. Outlines (Willard & Louf) precomputes, for every DFA state, the allowed token set and each token's end state. Each step is then one lookup plus a masked argmax or sample. Context-free grammars such as JSON with nesting need a pushdown automaton: XGrammar splits tokens into context-independent ones (precomputed) and a few context-dependent ones checked at runtime against the stack.

**Subtleties**
- **Constrained ≠ conditioned.** Masking and renormalizing step by step samples from $\prod_t p(y_t \mid y_{<t}, \text{legal})$, not from $p(y \mid y \in L)$. The model can be steered into a legal but unlikely string. Example: it wanted `"maybe"`, could not continue it, and the result came from low-probability prefixes. Prompting the model with the schema keeps the two close.
- **Token boundaries.** The grammar forces tokenizations the model rarely saw (`"y"+"e"+"s"` instead of `"yes"`), which can hurt quality. Prefer canonical tokens, or use token healing.
- Mask computation must overlap with the GPU forward pass, or it becomes the bottleneck at large batch.""",
        "source": "https://arxiv.org/abs/2307.09702",
        "links": [{"label": "Efficient Guided Generation (Outlines, arXiv)", "url": "https://arxiv.org/abs/2307.09702"}],
    },
    # ------------------------------------------------------------------ Speculative decoding
    {
        "id": "inf-spec-verify",
        "type": "code",
        "track": "inference",
        "concept": "Speculative decoding",
        "title": "Speculative decoding verification step",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Implement one verification round of speculative sampling (Leviathan et al. / Chen et al.):

```python
speculative_verify(p_target, q_draft, draft_tokens, u_accept, u_sample) -> list[int]
```

- `p_target`: (γ+1, V) target distributions at each drafted position plus the bonus position. `q_draft`: (γ, V) draft distributions. `draft_tokens`: γ token ids sampled from `q_draft`.
- For i = 0..γ-1: accept token $x_i$ if `u_accept[i] < min(1, p_i(x_i) / q_i(x_i))`, append it and continue. Otherwise sample a replacement from the residual $\mathrm{norm}(\max(0, p_i - q_i))$, append it and **stop**.
- If all γ are accepted, append a bonus token sampled from `p_target[γ]`.
- "Sample from distribution r with uniform u" means inverse CDF: the smallest index j with `cumsum(r)[j] / sum(r) > u`.

**Example**
```
P = [[.5,.3,.2], [.2,.5,.3], [.6,.2,.2]];  Q = [[.6,.2,.2], [.1,.8,.1]]
speculative_verify(P, Q, [0, 1], [0.5, 0.1], 0.7)  ->  [0, 1, 1]    # both accepted + bonus
speculative_verify(P, Q, [0, 1], [0.9, 0.1], 0.3)  ->  [1]          # reject at 0, residual is all on token 1
```""",
        "starter": "def speculative_verify(p_target, q_draft, draft_tokens, u_accept, u_sample):\n    import numpy as np\n    pass\n",
        "solution": r"""def speculative_verify(p_target, q_draft, draft_tokens, u_accept, u_sample):
    import numpy as np
    P = np.asarray(p_target, dtype=float)
    Q = np.asarray(q_draft, dtype=float)

    def inv_cdf(dist, u):
        c = np.cumsum(dist)
        c = c / c[-1]
        return int(min(np.searchsorted(c, u, side="right"), len(c) - 1))

    out = []
    for i, x in enumerate(draft_tokens):
        x = int(x)
        if u_accept[i] < min(1.0, P[i, x] / Q[i, x]):
            out.append(x)
        else:
            out.append(inv_cdf(np.maximum(P[i] - Q[i], 0.0), u_sample))
            return out
    out.append(inv_cdf(P[len(draft_tokens)], u_sample))
    return out
""",
        "tests": [
            {"call": "speculative_verify([[.5,.3,.2],[.2,.5,.3],[.6,.2,.2]], [[.6,.2,.2],[.1,.8,.1]], [0, 1], [0.5, 0.1], 0.7)", "expect": "[0, 1, 1]"},
            {"call": "speculative_verify([[.5,.3,.2],[.2,.5,.3],[.6,.2,.2]], [[.6,.2,.2],[.1,.8,.1]], [0, 1], [0.9, 0.1], 0.3)", "expect": "[1]"},
            {"call": "speculative_verify([[.5,.3,.2],[.2,.5,.3],[.6,.2,.2]], [[.6,.2,.2],[.1,.8,.1]], [0, 1], [0.5, 0.7], 0.2)", "expect": "[0, 0]", "hidden": True},
            {"call": "speculative_verify([[.5,.3,.2],[.2,.5,.3],[.6,.2,.2]], [[.6,.2,.2],[.1,.8,.1]], [0, 1], [0.5, 0.7], 0.5)", "expect": "[0, 2]", "hidden": True},
            {"call": "speculative_verify([[.1,.9],[.5,.5]], [[.9,.1]], [1], [0.999], 0.0)", "expect": "[1, 0]", "hidden": True},
            {"call": "(lambda rng, P, Q: np.bincount([speculative_verify(P, Q, [rng.choice(3, p=Q[0]), rng.choice(3, p=Q[1])], rng.random(2), rng.random())[0] for _ in range(10000)], minlength=3) / 10000)(np.random.default_rng(0), np.array([[.5,.3,.2],[.2,.5,.3],[.6,.2,.2]]), np.array([[.2,.2,.6],[.1,.8,.1]]))",
             "check": "np.allclose(out, [0.5, 0.3, 0.2], atol=0.02)", "hidden": True},
        ],
        "answer": r"""Accept with probability $\min(1, p/q)$; on rejection resample from $\mathrm{norm}(\max(0, p-q))$. The marginal of each emitted token is then exactly $p$ (the last hidden test checks this empirically). So speculative sampling is **lossless**: same output distribution as sampling the target, and it is not an approximation.

One target forward pass scores all γ+1 positions in parallel, and that is where the speedup comes from in the memory-bound regime: reading the weights once yields several tokens. The bonus token means a fully accepted round emits γ+1 tokens. Greedy variant: accept while the draft token equals the target argmax.

Pitfalls: forgetting to stop after the first rejection (later draft tokens were conditioned on a rejected prefix), forgetting the bonus token, and sampling the residual from $p$ instead of $\max(0,p-q)$, which over-weights tokens the draft already proposes and biases the output.""",
        "links": [{"label": "Leviathan et al. 2023 (arXiv)", "url": "https://arxiv.org/abs/2211.17192"}],
    },
    {
        "id": "inf-spec-exactness",
        "type": "math",
        "track": "inference",
        "concept": "Speculative decoding",
        "title": "Prove speculative sampling is exact; acceptance rate",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Draft proposes $x \sim q$. Accept with probability $\min(1, p(x)/q(x))$, else sample from $p'(x) = \max(0, p(x)-q(x)) / \sum_y \max(0, p(y)-q(y))$. Show the emitted token is distributed exactly as $p$, give the acceptance probability in terms of a distance between $p$ and $q$, and derive the expected tokens per target pass for draft length $\gamma$ with i.i.d. acceptance $\alpha$.""",
        "answer": r"""$P(\text{emit } x) = q(x)\min\!\big(1, \tfrac{p(x)}{q(x)}\big) + P(\text{reject})\,p'(x)$.

The first term is $\min(p(x), q(x))$.

$P(\text{reject}) = 1 - \sum_y \min(p(y),q(y)) = \sum_y \big(p(y) - \min(p(y),q(y))\big) = \sum_y \max(0, p(y)-q(y))$, using $\sum p = 1$. This is exactly the normalizer of $p'$, so the second term is $\max(0, p(x)-q(x))$. Adding the two: $\min(p,q) + \max(0, p-q) = p(x)$. ∎

Acceptance probability: $\beta = \sum_x \min(p(x),q(x)) = 1 - \mathrm{TV}(p,q)$. A draft closer to the target in total variation gets accepted more often.

Tokens per target pass: the number of accepted draft tokens is a geometric run capped at $\gamma$, plus one token from either the residual sample or the bonus. $E[\text{tokens}] = \sum_{i=0}^{\gamma} \alpha^i = \frac{1-\alpha^{\gamma+1}}{1-\alpha}$. With draft cost $c$ (relative to one target pass), wall-clock speedup is about $\frac{1-\alpha^{\gamma+1}}{(1-\alpha)(\gamma c + 1)}$.""",
        "key_points": [
            "emit probability = q*min(1,p/q) + P(reject)*p'(x) = min(p,q) + max(0,p-q) = p",
            "P(reject) = sum_y max(0, p(y)-q(y)), which equals the residual normalizer",
            "acceptance rate beta = sum min(p,q) = 1 - TV(p,q)",
            "expected tokens per target pass = (1 - alpha^(gamma+1)) / (1 - alpha), counting the bonus/resampled token",
            "speedup ~ (1 - alpha^(gamma+1)) / ((1 - alpha)(gamma*c + 1)) with draft cost ratio c",
        ],
    },
    {
        "id": "inf-spec-stats",
        "type": "code",
        "track": "inference",
        "concept": "Speculative decoding",
        "title": "Expected accepted tokens, speedup and best draft length",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement two functions:

```python
spec_decode_stats(alpha, gamma, c) -> (expected_tokens, speedup)
optimal_gamma(alpha, c, max_gamma=20) -> int
```

- `expected_tokens` per target forward pass $= \frac{1-\alpha^{\gamma+1}}{1-\alpha}$ (and $\gamma+1$ when $\alpha = 1$).
- `speedup` $=$ `expected_tokens / (gamma * c + 1)`, where `c` is the cost of one draft step relative to one target step.
- `optimal_gamma` returns the γ in `1..max_gamma` maximizing speedup (smallest γ on ties).

**Example**
```
spec_decode_stats(0.8, 4, 0.05)  ->  (3.3616, 2.80133...)
optimal_gamma(0.8, 0.05)         ->  8
```""",
        "starter": "def spec_decode_stats(alpha, gamma, c):\n    import numpy as np\n    pass\n\n\ndef optimal_gamma(alpha, c, max_gamma=20):\n    import numpy as np\n    pass\n",
        "solution": r"""def spec_decode_stats(alpha, gamma, c):
    import numpy as np
    if alpha == 1.0:
        e = gamma + 1.0
    else:
        e = (1 - alpha ** (gamma + 1)) / (1 - alpha)
    return e, e / (gamma * c + 1)


def optimal_gamma(alpha, c, max_gamma=20):
    import numpy as np
    best, best_g = -1.0, None
    for g in range(1, max_gamma + 1):
        s = spec_decode_stats(alpha, g, c)[1]
        if s > best + 1e-12:
            best, best_g = s, g
    return best_g
""",
        "tests": [
            {"call": "spec_decode_stats(0.8, 4, 0.05)", "expect": "(3.3616, 2.8013333333333335)"},
            {"call": "optimal_gamma(0.8, 0.05)", "expect": "8"},
            {"call": "spec_decode_stats(0.5, 3, 0.2)", "expect": "(1.875, 1.171875)", "hidden": True},
            {"call": "spec_decode_stats(0.0, 5, 0.1)", "expect": "(1.0, 0.6666666666666666)", "hidden": True},
            {"call": "spec_decode_stats(1.0, 3, 0.0)", "expect": "(4.0, 4.0)", "hidden": True},
            {"call": "[optimal_gamma(0.6, 0.1), optimal_gamma(0.9, 0.02), optimal_gamma(0.3, 0.5)]", "expect": "[3, 19, 1]", "hidden": True},
        ],
        "answer": r"""The accepted run is truncated-geometric, so $E = \sum_{i=0}^{\gamma}\alpha^i$. Longer drafts give diminishing returns ($\alpha^{\gamma+1}\to 0$) while draft cost grows linearly. So the optimal γ grows with α and shrinks with c: high-acceptance, cheap drafts (EAGLE-style heads, n-gram lookup) justify long drafts, and a poor draft at α=0.3, c=0.5 is barely worth one token. With α=0 you are strictly slower (the 0.67 case).

Caveats the formula hides: α is not i.i.d. (it drops on hard spans, so systems adapt γ online or use draft *trees*), verification of γ+1 positions is not free at large batch (decode stops being memory-bound), and c includes draft KV-cache maintenance.""",
    },
    {
        "id": "inf-spec-variants",
        "type": "recall",
        "track": "inference",
        "concept": "Speculative decoding",
        "title": "Medusa, EAGLE, lookahead and self-speculative decoding",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Compare draft-model speculative decoding with Medusa, EAGLE, lookahead decoding and self-speculative (layer-skipping) decoding. Where does each get its draft, how is it verified, and when does speculation stop paying off?""",
        "answer": r"""**Draft model (Leviathan/Chen):** a small separate LM proposes γ tokens and the target verifies them in one pass with rejection sampling, so the output is lossless. You have to host, align and tokenize-match a second model. Distilling the draft toward the target raises α.

**Medusa:** extra decoding heads on the target's last hidden state. The original LM head predicts the next token and Medusa head $k$ predicts the token $k+1$ positions ahead. Top candidates from the heads form a **tree**, which is verified in one forward pass with a tree attention mask. No separate model. Medusa-1 freezes the backbone and Medusa-2 trains jointly. A relaxed "typical acceptance" option trades exactness for speed.

**EAGLE:** drafts at the **feature level**. A lightweight autoregressive head predicts the target's next second-to-top-layer feature from current features plus the sampled token shifted one step ahead, which resolves sampling uncertainty. The target's LM head turns features into tokens, and tree verification keeps it lossless. EAGLE-2 makes the tree dynamic using draft confidence.

**Lookahead decoding:** no draft model. Jacobi-style parallel iteration generates n-grams that are cached and verified alongside normal decoding.

**Self-speculative** (Draft&Verify, LayerSkip): the draft is the same model with layers skipped or exited early, so it shares weights and KV.

Speculation helps when decode is **memory-bound** (small batch) and α is high. At large batch the extra verification FLOPs compete with real work and the speedup shrinks or turns negative. Low-entropy outputs (code, extraction, repetitive RAG) accept more than creative sampling at high temperature.""",
        "key_points": [
            "draft-model SD: separate small LM, rejection-sampling verification keeps output distribution exact",
            "Medusa: extra heads predict future tokens; candidate tree verified in one pass with tree attention",
            "EAGLE: autoregressive drafting of second-to-top-layer features (with token shifted one step), tree verification",
            "lookahead: Jacobi iteration n-gram generation, no draft model; self-speculative: skip layers / early exit of same model",
            "gains require memory-bound decode and high acceptance; shrink or reverse at large batch",
        ],
    },
    {
        "id": "inf-tree-verify",
        "type": "code",
        "track": "inference",
        "concept": "Speculative decoding",
        "title": "Tree attention mask and greedy verification of a draft tree",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Medusa, EAGLE and SpecInfer propose a **tree** of draft continuations and verify all of it in one target forward pass. Implement the mask and the greedy acceptance rule.

```python
tree_verify(parents, tokens, root_pred, node_pred) -> (mask, emitted)
```

- The draft tree has `n` nodes. Node `i` holds draft token `tokens[i]`; `parents[i]` is its parent, or `-1` if it hangs directly off the root (the last committed token). Nodes are topologically ordered (`parents[i] < i`).
- `mask`: boolean array `(n, n)` with `mask[i, j] = True` iff `j == i` or `j` is an **ancestor** of `i`. With this mask (plus the committed prefix, which every node sees) each node attends exactly to its own path.
- After the single forward pass, `root_pred` is the target's greedy next token after the committed prefix, and `node_pred[i]` is the target's greedy next token after the path ending at node `i`.
- **Greedy acceptance:** start at the root with `pred = root_pred`. Among the current node's children (lowest index first), take the first whose token equals `pred`; accept it, move to it and set `pred = node_pred[child]`. Stop when no child matches.
- `emitted` = the accepted tokens in order, followed by the final `pred` (the target's own correction or bonus token). Return `(mask, emitted)` with `emitted` a list of ints.

**Example**
```
parents = [-1, -1, 0, 0, 1];  tokens = [5, 7, 9, 3, 9]
tree_verify(parents, tokens, 7, [3, 9, 1, 4, 2])
-> (mask rows: {0}, {1}, {0,2}, {0,3}, {1,4},  emitted = [7, 9, 2])
```
The root's children are nodes 0 (token 5) and 1 (token 7). The target predicts 7, so node 1 is accepted. Its child node 4 holds 9, which the target predicts next, so node 4 is accepted. Node 4 has no children; the target's prediction 2 is the bonus. One pass yields 3 tokens.""",
        "starter": "def tree_verify(parents, tokens, root_pred, node_pred):\n    import numpy as np\n    pass\n",
        "solution": r"""def tree_verify(parents, tokens, root_pred, node_pred):
    import numpy as np
    n = len(parents)
    mask = np.zeros((n, n), dtype=bool)
    for i in range(n):
        if parents[i] >= 0:
            mask[i] = mask[parents[i]]          # inherit the parent's ancestor set
        mask[i, i] = True
    children = {}
    for i, p in enumerate(parents):
        children.setdefault(p, []).append(i)
    emitted, cur, pred = [], -1, root_pred
    while True:
        nxt = next((c for c in children.get(cur, []) if tokens[c] == pred), None)
        if nxt is None:
            break
        emitted.append(int(tokens[nxt]))
        cur, pred = nxt, node_pred[nxt]
    emitted.append(int(pred))
    return mask, emitted
""",
        "tests": [
            {"call": "tree_verify([-1, -1, 0, 0, 1], [5, 7, 9, 3, 9], 7, [3, 9, 1, 4, 2])",
             "expect": "([[1,0,0,0,0],[0,1,0,0,0],[1,0,1,0,0],[1,0,0,1,0],[0,1,0,0,1]], [7, 9, 2])"},
            {"call": "tree_verify([-1, -1, 0, 0, 1], [5, 7, 9, 3, 9], 4, [3, 9, 1, 4, 2])[1]", "expect": "[4]"},
            {"call": "tree_verify([-1, 0, 1, 2], [10, 11, 12, 13], 10, [11, 12, 13, 14])", "expect": "([[1,0,0,0],[1,1,0,0],[1,1,1,0],[1,1,1,1]], [10, 11, 12, 13, 14])", "hidden": True},
            {"call": "tree_verify([-1, -1, 0, 1, 3], [6, 6, 8, 8, 2], 6, [1, 8, 0, 2, 5])", "expect": "([[1,0,0,0,0],[0,1,0,0,0],[1,0,1,0,0],[0,1,0,1,0],[0,1,0,1,1]], [6, 1])", "hidden": True},
            {"call": "tree_verify([-1, 0, 0, 2, 2, 4], [3, 1, 4, 1, 5, 9], 3, [4, 0, 5, 0, 9, 2])", "expect": "([[1,0,0,0,0,0],[1,1,0,0,0,0],[1,0,1,0,0,0],[1,0,1,1,0,0],[1,0,1,0,1,0],[1,0,1,0,1,1]], [3, 4, 5, 9, 2])", "hidden": True},
            {"call": "tree_verify([-1, 0, 0, 2], [3, 1, 4, 1], 3, [1, 7, 6, 0])[1]", "expect": "[3, 1, 7]", "hidden": True},
            {"call": "tree_verify([], [], 42, [])", "check": "np.shape(out[0]) == (0, 0) and out[1] == [42]", "hidden": True},
        ],
        "answer": r"""**Mask.** Row $i$ is its parent's row plus itself, so one pass in topological order builds the ancestor closure in $O(n^2)$. The tree is flattened into $n$ extra query positions after the prefix. The mask makes each node see only its own branch, and position ids are set to each node's depth, not its flat index. One forward pass then scores every branch at once.

**Greedy acceptance** walks down the tree, following the child that matches the target's argmax. It accepts the longest matching branch and emits the target's prediction at the stop point, so even a total miss yields one token. Under greedy decoding this is lossless: the output equals the target's greedy decode. For sampling, SpecInfer and EAGLE apply rejection sampling over siblings (multi-draft speculative sampling) to keep the target distribution exact. Medusa's "typical acceptance" relaxes exactness for speed.

**Why trees.** One draft chain dies at its first miss. A tree with top-$k$ alternatives at each depth raises the expected accepted length for the same single verification pass. The extra cost is $n$ query tokens in that pass, which is nearly free while decode is memory-bound. Tree shape is a budget problem: EAGLE-2 grows it dynamically using draft confidence.

**Pitfalls**
- Masking only the parent instead of all ancestors.
- Matching any node at the right depth instead of a child of the accepted node.
- Off-by-one between `node_pred` of a node and of its parent.
- Dropping the bonus token.""",
        "source": "https://arxiv.org/abs/2401.10774",
        "links": [
            {"label": "Medusa (arXiv)", "url": "https://arxiv.org/abs/2401.10774"},
            {"label": "EAGLE (arXiv)", "url": "https://arxiv.org/abs/2401.15077"},
        ],
    },
    # ------------------------------------------------------------------ Quantization & distillation
    {
        "id": "inf-int8-absmax",
        "type": "code",
        "track": "inference",
        "concept": "Quantization & distillation",
        "title": "Per-row absmax int8 quantization",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement symmetric per-row (per-output-channel) int8 quantization of a 2-D weight matrix:

```python
quantize_int8_rowwise(W) -> (q, scale)
```

- `scale[r] = max(|W[r]|) / 127`; if a row is all zeros use `scale[r] = 1.0`.
- `q = clip(round(W / scale[:, None]), -127, 127)` as **`np.int8`**, using `np.round` (round-half-to-even).
- `scale` is a float array of shape `(n_rows,)`. Dequantization is `q * scale[:, None]`.

**Example**
```
q, s = quantize_int8_rowwise(np.array([[1.0, -4.0, 0.5]]))
q -> [[32, -127, 16]],  s -> [4/127]
```""",
        "starter": "def quantize_int8_rowwise(W):\n    import numpy as np\n    pass\n",
        "solution": r"""def quantize_int8_rowwise(W):
    import numpy as np
    W = np.asarray(W, dtype=np.float64)
    amax = np.abs(W).max(axis=1)
    scale = np.where(amax > 0, amax / 127.0, 1.0)
    q = np.clip(np.round(W / scale[:, None]), -127, 127).astype(np.int8)
    return q, scale
""",
        "tests": [
            {"call": "quantize_int8_rowwise(np.array([[1.0, -4.0, 0.5]]))", "expect": "([[32, -127, 16]], [4 / 127])"},
            {"call": "quantize_int8_rowwise(np.array([[1.0, -4.0, 0.5], [0.0, 0.0, 0.0]]))[0].dtype == np.int8", "expect": "True"},
            {"call": "quantize_int8_rowwise(np.array([[0.0, 0.0], [2.54, -1.3]]))", "expect": "([[0, 0], [127, -65]], [1.0, 0.02])", "hidden": True},
            {"call": "(lambda W: (lambda q, s: float(np.max(np.abs(q * s[:, None] - W) / s[:, None])))(*quantize_int8_rowwise(W)))(np.random.randn(16, 64))",
             "check": "out <= 0.5 + 1e-9", "hidden": True},
            {"call": "quantize_int8_rowwise(np.random.randn(5, 7) * 10)[1].shape", "expect": "(5,)", "hidden": True},
        ],
        "answer": r"""The scale maps each row's largest magnitude to 127. Using ±127 instead of -128 keeps the grid symmetric, so zero is exact and negation is exact. The error per element is at most half a step, $s/2$ (checked by a hidden test), and it is uniform-like with variance $s^2/12$.

Per-row (per-output-channel) scales are free in a GEMM: $y_r = s_r \sum_j q_{rj} x_j$, so the scale is applied once per output. Per-*input*-channel scales cannot be pulled out of the inner sum. The catch with absmax is outliers: one large weight inflates $s$ and crushes the rest of the row toward zero. Fixes are smaller groups (group-wise scales), outlier-aware methods (GPTQ error compensation, AWQ scaling, LLM.int8() mixed precision), and clipping chosen by minimizing MSE rather than taking the max.""",
    },
    {
        "id": "inf-uint8-zeropoint",
        "type": "code",
        "track": "inference",
        "concept": "Quantization & distillation",
        "title": "Asymmetric uint8 quantization with a zero-point",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement per-tensor asymmetric (affine) uint8 quantization:

```python
quantize_uint8_asym(x) -> (q, scale, zero_point)
```

- Range must include 0: `lo = min(x.min(), 0)`, `hi = max(x.max(), 0)`.
- If `hi == lo` (all zeros) return `(zeros uint8, 1.0, 0)`.
- `scale = (hi - lo) / 255`, `zero_point = int(clip(round(-lo / scale), 0, 255))`.
- `q = clip(round(x / scale) + zero_point, 0, 255)` as **`np.uint8`** (`np.round`). Dequantize as `(q - zero_point) * scale`.

**Example**
```
quantize_uint8_asym(np.array([-1., 0., 1., 2.]))  ->  ([0, 85, 170, 255], 3/255, 85)
```""",
        "starter": "def quantize_uint8_asym(x):\n    import numpy as np\n    pass\n",
        "solution": r"""def quantize_uint8_asym(x):
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    lo = min(float(x.min()), 0.0)
    hi = max(float(x.max()), 0.0)
    if hi == lo:
        return np.zeros(x.shape, dtype=np.uint8), 1.0, 0
    scale = (hi - lo) / 255.0
    zp = int(np.clip(np.round(-lo / scale), 0, 255))
    q = np.clip(np.round(x / scale) + zp, 0, 255).astype(np.uint8)
    return q, scale, zp
""",
        "tests": [
            {"call": "quantize_uint8_asym(np.array([-1., 0., 1., 2.]))", "expect": "([0, 85, 170, 255], 3 / 255, 85)"},
            {"call": "quantize_uint8_asym(np.array([0.2, 1.0, 3.0]))", "expect": "([17, 85, 255], 3 / 255, 0)"},
            {"call": "quantize_uint8_asym(np.zeros(3))", "expect": "([0, 0, 0], 1.0, 0)", "hidden": True},
            {"call": "quantize_uint8_asym(np.array([-2.0, -0.5]))", "expect": "([0, 191], 2 / 255, 255)", "hidden": True},
            {"call": "quantize_uint8_asym(np.array([-1., 2.]))[0].dtype == np.uint8", "expect": "True", "hidden": True},
            {"call": "(lambda x: (lambda q, s, z: float(np.max(np.abs((q.astype(float) - z) * s - x)) / s))(*quantize_uint8_asym(x)))(np.random.rand(50) * 6 - 1)",
             "check": "out <= 0.5 + 1e-6", "hidden": True},
        ],
        "answer": r"""Affine quantization $x \approx s\,(q - z)$ spends all 256 levels on $[lo, hi]$, so it beats symmetric quantization for skewed data: post-ReLU/GELU activations, softmax outputs, KV values. Forcing 0 into the range makes $z$ an integer and real zero exactly representable, which matters for padding and sparsity.

The cost is in matmuls. $\sum_j s_x(q_j - z_x)\,s_w(w_j - z_w)$ expands into cross terms with the zero-points, which need extra row/column sums. That is why weights are usually quantized symmetrically and only activations asymmetrically, if at all. Pitfalls: integer overflow when subtracting `z` from a `uint8` array (cast first), and a stale zero-point under clipping.""",
    },
    {
        "id": "inf-int4-group",
        "type": "code",
        "track": "inference",
        "concept": "Quantization & distillation",
        "title": "Group-wise int4 fake-quantization",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement group-wise symmetric int4 fake quantization of a 1-D weight vector (length divisible by `group_size`):

```python
group_quant_int4(w, group_size) -> np.ndarray   # dequantized weights, same shape
```

For each contiguous group: `scale = max(|group|) / 7` (use `1.0` for an all-zero group), `q = clip(round(group / scale), -8, 7)` with `np.round`, and return `q * scale`.

**Example**
```
w = [0.1, -0.7, 0.3, 0.0, 2.0, -1.2, 0.5, 0.25]
group_quant_int4(w, 4) -> [0.1, -0.7, 0.3, 0.0, 2.0, -8/7, 4/7, 2/7]
group_quant_int4(w, 8) -> [0.0, -4/7, 2/7, 0.0, 2.0, -8/7, 4/7, 2/7]   # one scale: small weights crushed
```""",
        "starter": "def group_quant_int4(w, group_size):\n    import numpy as np\n    pass\n",
        "solution": r"""def group_quant_int4(w, group_size):
    import numpy as np
    w = np.asarray(w, dtype=np.float64)
    g = w.reshape(-1, group_size)
    amax = np.abs(g).max(axis=1, keepdims=True)
    scale = np.where(amax > 0, amax / 7.0, 1.0)
    q = np.clip(np.round(g / scale), -8, 7)
    return (q * scale).reshape(w.shape)
""",
        "tests": [
            {"call": "group_quant_int4([0.1, -0.7, 0.3, 0.0, 2.0, -1.2, 0.5, 0.25], 4)", "expect": "[0.1, -0.7, 0.3, 0.0, 2.0, -8/7, 4/7, 2/7]"},
            {"call": "group_quant_int4([0.1, -0.7, 0.3, 0.0, 2.0, -1.2, 0.5, 0.25], 8)", "expect": "[0.0, -4/7, 2/7, 0.0, 2.0, -8/7, 4/7, 2/7]"},
            {"call": "group_quant_int4(np.zeros(4), 2)", "expect": "[0.0, 0.0, 0.0, 0.0]", "hidden": True},
            {"call": "(lambda w: (float(np.mean((group_quant_int4(w, 4) - w) ** 2)), float(np.mean((group_quant_int4(w, 64) - w) ** 2))))(np.random.randn(64) * np.r_[np.ones(63), [20.0]])",
             "check": "out[0] < 0.05 and out[1] > 0.5", "hidden": True},
            {"call": "group_quant_int4(np.arange(-8, 8, dtype=float), 16)", "expect": "np.round(np.arange(-8, 8) / (8 / 7)) * (8 / 7)", "hidden": True},
        ],
        "answer": r"""Int4 has only 16 levels, so one large weight sets a coarse step for everything that shares its scale. With one scale over 64 weights, a 20x outlier gives an MSE about 50x worse than groups of 4 (hidden test). Group-wise scales (g = 32/64/128 in practice) localize outliers at the cost of storing one fp16 scale per group: about 0.25 extra bits per weight at g=64, plus a zero-point for asymmetric schemes.

This is the format behind most W4A16 kernels (GPTQ and AWQ checkpoints). Weights are stored in int4, dequantized to fp16 in registers, and multiplied in fp16, so the win is bandwidth for memory-bound decode, not int4 compute. The asymmetric grid [-8, 7] wastes one level for symmetric data, and some schemes use a scale of amax/8 with clipping instead.""",
    },
    {
        "id": "inf-quant-methods",
        "type": "recall",
        "track": "inference",
        "concept": "Quantization & distillation",
        "title": "GPTQ vs AWQ vs SmoothQuant vs FP8; weight-only vs W8A8",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Compare GPTQ, AWQ, SmoothQuant and FP8 inference. For each: what is quantized, the key idea, and which serving regime it speeds up. When would you pick weight-only (W4A16) versus W8A8?""",
        "answer": r"""**GPTQ** (weight-only, PTQ): layer-wise, it minimizes $\|WX - \hat W X\|^2$ on calibration activations. It quantizes weights column by column and uses the inverse Hessian $H^{-1}$ ($H = 2XX^\top$) to update the not-yet-quantized weights so they compensate each column's error (Optimal Brain Surgeon lineage). Lazy batch updates and Cholesky make it fast enough for 3–4 bit on 100B+ models.

**AWQ** (weight-only): a small fraction of weight channels is salient, and saliency is set by **activation** magnitude, not weight magnitude. Rather than mixed precision, it scales salient input channels up before quantization (inputs scaled down equivalently). The scale is searched per layer to minimize output error. No backprop or reconstruction, so it overfits calibration data less.

**SmoothQuant** (W8A8): activations have outlier channels while weights are easy. It moves difficulty into the weights with $\hat X = X\,\mathrm{diag}(s)^{-1}$, $\hat W = \mathrm{diag}(s)W$, $s_j = \max|X_j|^\alpha / \max|W_j|^{1-\alpha}$. The product is mathematically unchanged and int8 GEMMs become usable.

**FP8** (E4M3 for weights and activations, E5M2 where range matters) with per-tensor or per-block scales: native on Hopper-class tensor cores. Usually near-lossless W8A8 without smoothing tricks.

**Choice:** decode at small batch is bandwidth-bound, so **weight-only W4A16** wins (4x fewer bytes, fp16 math). Prefill and large-batch serving are compute-bound, so **W8A8/FP8** wins (2x tensor-core throughput) and also halves the weights. At long context, also quantize the KV cache.""",
        "key_points": [
            "GPTQ: layer-wise PTQ, column-by-column quantization with inverse-Hessian error compensation on calibration data",
            "AWQ: salient channels identified by activation magnitude; per-channel scaling before quantization, no backprop",
            "SmoothQuant: migrate activation outliers into weights via per-channel scale s_j = max|X_j|^a / max|W_j|^(1-a), enabling W8A8",
            "FP8 (E4M3/E5M2) with scales gives near-lossless W8A8 on hardware with FP8 tensor cores",
            "weight-only helps bandwidth-bound decode; W8A8/FP8 helps compute-bound prefill and large batches",
        ],
        "links": [
            {"label": "GPTQ (arXiv)", "url": "https://arxiv.org/abs/2210.17323"},
            {"label": "AWQ (arXiv)", "url": "https://arxiv.org/abs/2306.00978"},
            {"label": "SmoothQuant (arXiv)", "url": "https://arxiv.org/abs/2211.10438"},
        ],
    },
    {
        "id": "inf-invent-smoothquant",
        "type": "intuition",
        "track": "inference",
        "concept": "Quantization & distillation",
        "title": "Invent SmoothQuant",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""You want int8 weights **and** int8 activations for $Y = XW$. Weights quantize fine per output channel. But a handful of activation channels (columns of $X$) are ~100x larger than the rest, consistently across tokens. Per-tensor activation scales destroy the small channels, and per-input-channel activation scales cannot be used with an integer GEMM. Why not, and what transformation would you propose?""",
        "answer": r"""In $Y_{ik} = \sum_j X_{ij} W_{jk}$ the input channel $j$ is the **summation index**. A per-$j$ activation scale would have to be applied inside the sum, so it cannot be factored out of an int8 GEMM. Only per-row (per-token) scales on $X$ and per-column (per-output-channel) scales on $W$ factor out.

But the product is invariant to a diagonal rescaling: $XW = (X\,\mathrm{diag}(s)^{-1})(\mathrm{diag}(s)\,W)$. Choose $s_j$ large for outlier channels. This divides the outliers out of the activations and multiplies the corresponding **rows** of $W$, which are easy to quantize and can absorb some extra range. Balance the two with $s_j = \max|X_j|^\alpha / \max|W_j|^{1-\alpha}$, where $\alpha \approx 0.5$ splits the difficulty evenly. $\alpha$ is a migration strength, larger for models with worse outliers.

$s$ is computed offline from calibration data, because outlier channels are consistent across tokens. $\mathrm{diag}(s)^{-1}$ is folded into the preceding LayerNorm or linear layer, so there is zero runtime cost. Then use per-token activation scales and per-channel weight scales with standard int8 GEMMs.""",
        "key_points": [
            "per-input-channel activation scales sit on the GEMM contraction index, so they cannot be factored out of an integer matmul",
            "XW is invariant to X diag(s)^-1 and diag(s) W",
            "choose s_j = max|X_j|^alpha / max|W_j|^(1-alpha) to balance quantization difficulty",
            "compute s offline from calibration (outlier channels are consistent) and fold into the previous LayerNorm/linear",
        ],
    },
    {
        "id": "inf-gptq-quantize",
        "type": "code",
        "track": "inference",
        "concept": "Quantization & distillation",
        "title": "GPTQ: column-wise quantization with inverse-Hessian error feedback",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Implement the core of GPTQ for one linear layer $y = Wx$.

```python
gptq_quantize(W, X, bits=4, damp=0.01) -> Q     # dequantized weights, shape (r, c)
```

- `W`: `(r, c)` weights. `X`: `(c, n)` calibration inputs (columns are samples). Do **not** modify the caller's `W`.
- Hessian of the layer-wise loss $\lVert WX - QX\rVert_F^2$: $H = 2XX^\top + \lambda I$ with $\lambda = $ `damp` $\cdot\,\mathrm{mean}(\mathrm{diag}(2XX^\top))$.
- Grid, fixed up front from the original `W`: $q_{\max} = 2^{\text{bits}-1} - 1$, row scale $s_r = \max_j |W_{rj}| / q_{\max}$ (use 1 for an all-zero row), and $\mathrm{quant}(v) = s_r \cdot \mathrm{clip}(\mathrm{round}(v/s_r), -q_{\max}, q_{\max})$ with `np.round`.
- Process columns $j = 0, 1, \dots, c-1$ in order. Let $F$ be the columns not yet quantized (including $j$) and $H_F^{-1}$ the inverse of $H$ restricted to $F$:
  1. $q_j = \mathrm{quant}(w_j)$, using the **current** (already updated) column $w_j$.
  2. Spread its error over the remaining columns (the Optimal Brain Surgeon update): $w_F \leftarrow w_F - \dfrac{w_j - q_j}{[H_F^{-1}]_{jj}}\,[H_F^{-1}]_{j,:}$.
  3. Remove $j$ from $F$.

**Example** (`bits=3`, `damp=0`, so the grid step is 0.5)
```
W = [[0.7, 0.7, 1.5]]
X = [[1, 1, 1, 1], [1, 1, 1, -1], [1, -1, 0, 0]]     # inputs 0 and 1 are correlated
gptq_quantize(W, X, bits=3, damp=0.0)  ->  [[0.5, 1.0, 1.5]]
# round-to-nearest gives [[0.5, 0.5, 1.5]]; output error ||(W-Q)X||^2 is 0.28 vs 0.48
```
Column 0 rounds down by 0.2. Because $x_1$ tracks $x_0$, the update raises $w_1$ to 0.8, which rounds to 1.0.

Hint: you never need to re-invert. Dropping one index from $H_F^{-1}$ is a Schur complement (one step of Gaussian elimination). Helpers `_wx`, `_rtn` and `_gptq_ref` exist only for the tests.""",
        "setup": r"""def _wx(seed, r, c, n):
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((r, c))
    X = rng.standard_normal((c, c)) @ rng.standard_normal((c, n))   # correlated input features
    return W, X

def _rtn(W, bits):
    W = np.asarray(W, float)
    qmax = 2 ** (bits - 1) - 1
    a = np.abs(W).max(axis=1, keepdims=True)
    s = np.where(a > 0, a / qmax, 1.0)
    return s * np.clip(np.round(W / s), -qmax, qmax)

def _gptq_ref(W, X, bits, damp):
    # brute force: re-invert H restricted to the remaining columns at every step
    W = np.array(W, float); X = np.asarray(X, float); c = W.shape[1]
    H = 2 * X @ X.T
    H = H + damp * np.mean(np.diag(H)) * np.eye(c)
    qmax = 2 ** (bits - 1) - 1
    a = np.abs(W).max(axis=1)
    s = np.where(a > 0, a / qmax, 1.0)
    Q = np.zeros_like(W)
    for j in range(c):
        F = list(range(j, c))
        Hi = np.linalg.inv(H[np.ix_(F, F)])
        Q[:, j] = s * np.clip(np.round(W[:, j] / s), -qmax, qmax)
        W[:, F] -= np.outer((W[:, j] - Q[:, j]) / Hi[0, 0], Hi[0, :])
    return Q
""",
        "starter": "def gptq_quantize(W, X, bits=4, damp=0.01):\n    import numpy as np\n    pass\n",
        "solution": r"""def gptq_quantize(W, X, bits=4, damp=0.01):
    import numpy as np
    W = np.array(W, dtype=float)                       # private copy; columns get updated
    X = np.asarray(X, dtype=float)
    c = W.shape[1]
    H = 2.0 * X @ X.T
    H = H + damp * np.mean(np.diag(H)) * np.eye(c)
    qmax = 2 ** (bits - 1) - 1
    amax = np.abs(W).max(axis=1)
    s = np.where(amax > 0, amax / qmax, 1.0)
    Hinv = np.linalg.inv(H)                            # always the inverse over remaining columns
    Q = np.zeros_like(W)
    for j in range(c):
        q = s * np.clip(np.round(W[:, j] / s), -qmax, qmax)
        Q[:, j] = q
        err = (W[:, j] - q) / Hinv[0, 0]
        W[:, j + 1:] -= np.outer(err, Hinv[0, 1:])
        Hinv = Hinv[1:, 1:] - np.outer(Hinv[1:, 0], Hinv[0, 1:]) / Hinv[0, 0]
    return Q
""",
        "tests": [
            {"call": "gptq_quantize([[0.7, 0.7, 1.5]], [[1, 1, 1, 1], [1, 1, 1, -1], [1, -1, 0, 0]], bits=3, damp=0.0)", "expect": "[[0.5, 1.0, 1.5]]"},
            {"call": "gptq_quantize(*_wx(0, 4, 6, 32), bits=3)", "expect": "_gptq_ref(*_wx(0, 4, 6, 32), 3, 0.01)"},
            {"call": "gptq_quantize(*_wx(1, 8, 16, 64), bits=4)", "expect": "_gptq_ref(*_wx(1, 8, 16, 64), 4, 0.01)", "hidden": True},
            {"call": "(lambda W: gptq_quantize(W, 3.0 * np.eye(10)) - _rtn(W, 4))(np.random.default_rng(2).standard_normal((5, 10)))", "check": "np.allclose(out, 0)", "hidden": True},
            {"call": "(lambda W, X: (float(np.sum(((W - gptq_quantize(W, X, 3)) @ X) ** 2)), float(np.sum(((W - _rtn(W, 3)) @ X) ** 2))))(*_wx(3, 16, 24, 200))",
             "check": "out[0] < 0.7 * out[1]", "hidden": True},
            {"call": "(lambda W: (lambda Q: (Q[0].tolist(), bool(np.allclose(Q[1:] / (np.abs(W[1:]).max(1, keepdims=True) / 7), np.round(Q[1:] / (np.abs(W[1:]).max(1, keepdims=True) / 7))))))(gptq_quantize(W, _wx(4, 1, 6, 40)[1])))(np.vstack([np.zeros(6), _wx(4, 3, 6, 40)[0]]))",
             "expect": "([0.0] * 6, True)", "hidden": True},
            {"call": "(lambda W, X: (gptq_quantize(W, X), W)[1])(*_wx(5, 3, 5, 20))", "expect": "_wx(5, 3, 5, 20)[0]", "hidden": True},
        ],
        "answer": r"""**Why it works.** Quantizing column $j$ perturbs the layer output by $(w_j - q_j)x_j$. Because the inputs are correlated, the remaining weights can absorb part of that error. The OBS step is the closed-form least-squares adjustment of the not-yet-quantized columns, and $[H_F^{-1}]_{jj}$ sets how expensive an error in column $j$ is.

**Making it fast (the GPTQ paper).**
- **Fixed column order** for all rows. Then $H_F^{-1}$ is shared by every row, and the whole matrix updates with one outer product per column.
- **The Schur update** of $H^{-1}$ after each column (here) is equivalent to reading rows of the upper Cholesky factor of $H^{-1}$. That is what GPTQ uses, because it is numerically stable.
- **Lazy batch updates**: apply them in blocks of 128 columns, to make the work GEMM-shaped.
- **Damping** of 1% of the mean diagonal, which keeps the inverse well conditioned.

These bring a 175B model to 3-4 bits in a few GPU hours. Cost is $O(c^3)$ for the inverse plus $O(r c^2)$ for the updates.

**Practice.**
- Grids are usually asymmetric with zero-points and group-wise scales (group size 128).
- "act-order" quantizes columns in decreasing $\mathrm{diag}(H)$, so salient columns are quantized while the most weights remain to compensate.
- Calibration is a few hundred sequences. Quality depends on them matching the deployment distribution.

**Pitfalls**
- Using the full $H^{-1}$ row for every step without the Schur update (stale inverse).
- Multiplying by $H$ instead of $H^{-1}$.
- Recomputing scales from the updated weights.
- Mutating the caller's weights.""",
        "source": "https://arxiv.org/abs/2210.17323",
        "links": [{"label": "GPTQ (arXiv)", "url": "https://arxiv.org/abs/2210.17323"}],
    },
    {
        "id": "inf-distillation-serving",
        "type": "recall",
        "track": "inference",
        "concept": "Quantization & distillation",
        "title": "Distillation as a serving optimization",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""When is distilling into a smaller model the right inference optimization? Compare word-level, sequence-level and on-policy distillation, forward vs reverse KL, and the role of distillation for speculative-decoding drafts and reasoning models.""",
        "answer": r"""Distillation cuts the parameter bytes read per token. That is a multiplicative win in memory-bound decode and it composes with quantization. It suits high-volume, narrow-distribution traffic where a smaller student can match the teacher on *that* distribution.

- **Word-level KD:** match the teacher's per-token distribution (forward KL / soft cross-entropy) on fixed data. A rich signal, but trained on teacher-forced prefixes.
- **Sequence-level KD** (Kim & Rush): fine-tune on teacher-generated outputs (beam or samples). Simple and cheap, and the student learns the teacher's mode.
- **On-policy KD** (e.g. GKD): the student generates, and the teacher scores the student's own prefixes. This fixes train/inference mismatch (exposure bias), at the cost of teacher queries during training.
- **Forward vs reverse KL:** forward KL is mass-covering, so a small student spreads probability over regions it cannot model well. Reverse KL (MiniLLM) is mode-seeking, giving more precise but less diverse outputs.

**For speculative decoding**, distilling the draft toward the target raises acceptance α (DistillSpec), which matters more than raw draft quality. **For reasoning**, the DeepSeek-R1 report found that distilling R1's long-CoT outputs into a 32B model gave much better results (AIME 2024 72.6 pass@1) than large-scale RL directly on the 32B base (47.0). Distillation is the cheaper way to give small models reasoning ability.""",
        "key_points": [
            "smaller student reads fewer bytes per token: direct decode speedup, composable with quantization",
            "word-level (token distributions), sequence-level (teacher outputs), on-policy (student samples scored by teacher, fixes exposure bias)",
            "forward KL is mass-covering; reverse KL (MiniLLM) is mode-seeking",
            "distilling a draft toward the target raises speculative acceptance rate",
            "R1: distilled 32B beat RL-from-scratch on the 32B base, so distillation is cheaper for small models",
        ],
    },
    # ------------------------------------------------------------------ Paged KV & prefix caching
    {
        "id": "inf-invent-paged-attention",
        "type": "intuition",
        "track": "inference",
        "concept": "Paged KV & prefix caching",
        "title": "Invent PagedAttention",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Your server preallocates a contiguous KV buffer of `max_seq_len` per request. GPU memory is full, yet most of it holds no tokens and you cannot raise the batch size. Parallel samples of the same prompt each store their own copy of the prompt KV. Diagnose the waste and design a fix, including what the attention kernel must change.""",
        "answer": r"""Waste: (1) **reservation / internal fragmentation**, since output lengths are unknown and you reserve the max; (2) **external fragmentation** between variable-sized contiguous chunks; (3) **duplication**, since identical prefixes (parallel sampling, beam search, shared system prompts) are stored several times.

Fix, borrowed from OS virtual memory: split the KV cache into fixed-size **blocks** (pages) of e.g. 16 tokens. Each sequence has a **block table** mapping logical block $i$ to a physical block id. Blocks are allocated on demand as tokens are generated, so waste is at most one partially filled block per sequence, and any free block fits any request, so there is no external fragmentation. Blocks carry **reference counts**, so forks share prompt blocks and **copy-on-write** when a shared last block diverges. When memory runs out, the scheduler preempts whole sequences (swap to CPU or recompute later).

Kernel change: attention can no longer assume contiguous K/V. It walks the block table and gathers each block, so you need a custom PagedAttention kernel. Trade-off: smaller blocks waste less but cost more indirection and less efficient memory access. This is the design of vLLM, which reported 2–4x throughput over prior systems at the same latency, mainly from fitting larger batches.""",
        "key_points": [
            "contiguous max-length reservation causes internal fragmentation, external fragmentation and duplicated prefixes",
            "fixed-size KV blocks with a per-sequence block table (logical -> physical), allocated on demand",
            "waste limited to the last partially filled block; any free block can be used",
            "reference counting + copy-on-write lets parallel samples/beams share prompt KV",
            "attention kernel must gather K/V through the block table; block size trades waste vs efficiency",
        ],
        "links": [{"label": "vLLM / PagedAttention (arXiv)", "url": "https://arxiv.org/abs/2309.06180"}],
    },
    {
        "id": "inf-paged-allocator",
        "type": "code",
        "track": "inference",
        "concept": "Paged KV & prefix caching",
        "title": "Paged KV-cache block allocator",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Simulate a PagedAttention block manager:

```python
simulate_paged_kv(num_blocks, block_size, ops) -> dict
```

- Physical blocks `0..num_blocks-1` start free. Allocation always takes the **smallest free block id**.
- `("append", seq_id, n)`: add `n >= 1` tokens to the sequence (created if new). First fill the unused slots of its last block, then allocate `ceil(remaining / block_size)` new blocks. If there are not enough free blocks, the op **fails atomically** (no change) and its index goes to `failed`.
- `("free", seq_id)`: return all its blocks to the pool and forget the sequence (unknown ids are a no-op).

Return `{"tables": {seq_id: [physical block ids in logical order]}, "num_free": int, "wasted_slots": int, "failed": [op indices]}` where `wasted_slots` is the total number of unused token slots in allocated blocks of live sequences.

**Example**
```
ops = [("append","a",5), ("append","b",3), ("append","a",3), ("free","b"), ("append","c",9), ("append","a",1)]
simulate_paged_kv(6, 4, ops)
-> {"tables": {"a": [0, 1, 5], "c": [2, 3, 4]}, "num_free": 0, "wasted_slots": 6, "failed": []}
```""",
        "starter": "def simulate_paged_kv(num_blocks, block_size, ops):\n    import numpy as np\n    pass\n",
        "solution": r"""def simulate_paged_kv(num_blocks, block_size, ops):
    import heapq
    free = list(range(num_blocks))
    heapq.heapify(free)
    tables, lens, failed = {}, {}, []
    for i, op in enumerate(ops):
        if op[0] == "append":
            _, sid, n = op
            cur = lens.get(sid, 0)
            blocks = tables.get(sid, [])
            slack = len(blocks) * block_size - cur
            need = max(0, -(-(n - slack) // block_size))
            if need > len(free):
                failed.append(i)
                continue
            tables[sid] = blocks + [heapq.heappop(free) for _ in range(need)]
            lens[sid] = cur + n
        elif op[0] == "free":
            for b in tables.pop(op[1], []):
                heapq.heappush(free, b)
            lens.pop(op[1], None)
    wasted = sum(len(tables[s]) * block_size - lens[s] for s in tables)
    return {"tables": tables, "num_free": len(free), "wasted_slots": wasted, "failed": failed}
""",
        "tests": [
            {"call": "simulate_paged_kv(6, 4, [('append','a',5), ('append','b',3), ('append','a',3), ('free','b'), ('append','c',9), ('append','a',1)])",
             "expect": "{'tables': {'a': [0, 1, 5], 'c': [2, 3, 4]}, 'num_free': 0, 'wasted_slots': 6, 'failed': []}"},
            {"call": "simulate_paged_kv(4, 4, [('append',0,4), ('append',1,4), ('append',0,9), ('append',2,1), ('free',1), ('append',0,4)])",
             "expect": "{'tables': {0: [0, 1], 2: [2]}, 'num_free': 1, 'wasted_slots': 3, 'failed': [2]}"},
            {"call": "simulate_paged_kv(3, 16, [('append','x',17), ('append','y',1), ('append','y',16), ('free','zz'), ('free','x'), ('append','y',40)])",
             "expect": "{'tables': {'y': [2, 0, 1]}, 'num_free': 0, 'wasted_slots': 7, 'failed': [2]}", "hidden": True},
            {"call": "simulate_paged_kv(3, 2, [('append','s',2), ('append','s',1), ('append','t',1), ('append','t',1), ('append','s',1)])",
             "expect": "{'tables': {'s': [0, 1], 't': [2]}, 'num_free': 0, 'wasted_slots': 0, 'failed': []}", "hidden": True},
            {"call": "simulate_paged_kv(1, 4, [('append','a',5)])", "expect": "{'tables': {}, 'num_free': 1, 'wasted_slots': 0, 'failed': [0]}", "hidden": True},
        ],
        "answer": r"""Track per-sequence length and block list. Slack in the last block is `len(blocks)*B - len`, and new blocks needed are `ceil((n - slack)/B)` clipped at 0. A min-heap free list gives the lowest-id policy in $O(\log N)$ per block. Atomic failure mirrors what a scheduler does: it checks capacity before admitting or extending a sequence, and if the check fails it preempts or queues instead of half-allocating.

Waste is bounded by `B-1` slots per sequence, versus `max_len - len` with contiguous reservation. That gap is the whole PagedAttention win. Extensions in real systems: reference counts and copy-on-write for forks, hashing full blocks for prefix caching, swap-out or recompute preemption, and watermarks to avoid thrashing.

Pitfalls: re-allocating a block when the append fits in the slack, leaking blocks on free, and partial allocation on failure.""",
    },
    {
        "id": "inf-prefix-cache-hits",
        "type": "code",
        "track": "inference",
        "concept": "Paged KV & prefix caching",
        "title": "Prefix caching with chained block hashes",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement automatic prefix caching at block granularity:

```python
prefix_cache_hits(requests, block_size) -> list[int]
```

Process requests (lists of token ids) in order. Split each into **full** blocks of `block_size` tokens (a trailing partial block is never cached). A block's cache key must identify the block **and its entire prefix** (chain it: key_i = f(key_{i-1}, tokens of block i)). For each request, report how many prompt tokens are served from cache: `block_size *` (number of leading blocks whose keys are already cached, stopping at the first miss). Then insert all of this request's block keys. The cache has unlimited capacity.

**Example**
```
prefix_cache_hits([[1,2,3,4,5], [1,2,3,4,9,9], [3,4,1,2], [1,2,7,7], [1]], 2)
-> [0, 4, 0, 2, 0]      # [3,4] at position 0 is a different block than [3,4] after [1,2]
```""",
        "starter": "def prefix_cache_hits(requests, block_size):\n    import numpy as np\n    pass\n",
        "solution": r"""def prefix_cache_hits(requests, block_size):
    import numpy as np
    cache = set()
    out = []
    for toks in requests:
        keys, parent = [], None
        for j in range(len(toks) // block_size):
            parent = (parent, tuple(toks[j * block_size:(j + 1) * block_size]))
            keys.append(parent)
        hits = 0
        for k in keys:
            if k in cache:
                hits += 1
            else:
                break
        out.append(hits * block_size)
        cache.update(keys)
    return out
""",
        "tests": [
            {"call": "prefix_cache_hits([[1,2,3,4,5], [1,2,3,4,9,9], [3,4,1,2], [1,2,7,7], [1]], 2)", "expect": "[0, 4, 0, 2, 0]"},
            {"call": "prefix_cache_hits([[5,6,7,8,9,10], [5,6,7,8,9,11], [5,6,7,0,9,10], [5,6,7,8,9,10,1,2,3]], 3)", "expect": "[0, 3, 3, 6]"},
            {"call": "prefix_cache_hits([[1,1,1,1], [1,1,1,1], [2,1,1,1]], 2)", "expect": "[0, 4, 0]", "hidden": True},
            {"call": "prefix_cache_hits([[9,9,9], [9,9,9,9], [9,9,9,9,9,9]], 4)", "expect": "[0, 0, 4]", "hidden": True},
            {"call": "prefix_cache_hits([], 4)", "expect": "[]", "hidden": True},
        ],
        "answer": r"""A block's KV depends on every earlier token (attention context and absolute or rotary positions), so equal block contents after different prefixes are *not* reusable. Hence chaining: hash(parent_hash, block_tokens), plus extra keys such as LoRA adapter or multimodal hashes in real engines. Matching proceeds left to right and stops at the first miss. Partial blocks are not cached because they will still change.

vLLM's automatic prefix caching keeps a hash to physical block map with reference counts and LRU eviction of unreferenced blocks. SGLang's RadixAttention keeps a radix tree over token sequences, evicts leaves with LRU, and schedules requests to maximize prefix reuse. Payoff: shared system prompts, few-shot exemplars, multi-turn chat and agent loops (tool schemas plus history) skip most prefill, which cuts TTFT and cost. For routing across replicas, cache affinity (sending a session back to the replica holding its prefix) is often worth more than balancing load.""",
    },
    {
        "id": "inf-prefix-caching",
        "type": "recall",
        "track": "inference",
        "concept": "Paged KV & prefix caching",
        "title": "Prefix caching and cache-aware routing for agents",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Your agent framework sends long, mostly shared prompts (system prompt, tool schemas, growing history) to a pool of inference replicas. How do prefix caching and routing interact, and what breaks cache reuse?""",
        "answer": r"""Prefix caching reuses KV blocks for a previously seen token prefix, keyed by chained block hashes or a radix tree. The prefill for those tokens is skipped, cutting TTFT and GPU time roughly in proportion to the hit length. Agent loops are an ideal workload: each turn resends the previous context plus a small delta. Parallel samples, self-consistency and tree search also share their question prefix.

Across replicas the cache is local, so **routing decides the hit rate**. Session or prefix-affine routing (consistent hashing on a prefix fingerprint, or radix-tree-aware routers) sends a conversation back to the replica holding its KV. Pure least-loaded routing spreads turns around and keeps re-prefilling. A cost-based router should score *expected cached tokens* next to queue depth and price, and accept some load imbalance to get hits.

What breaks reuse: anything that changes early tokens. That includes timestamps or request IDs in the system prompt, reordered tool lists, non-deterministic serialization of history (JSON key order), and truncating or summarizing the *middle* of the context, which invalidates every later block. Different LoRA adapters or sampling-irrelevant metadata baked into the prompt also break it. Eviction under memory pressure (LRU) and block-granularity rounding (partial blocks are not cached) cap the gains. Hosted "prompt caching" APIs apply the same rules: the stable content must come first.""",
        "key_points": [
            "cached KV for a shared prefix skips that prefill, cutting TTFT and compute",
            "caches are per replica, so prefix/session-affine routing determines hit rate",
            "router should trade load balance against expected cached tokens",
            "any change to early tokens (timestamps, tool order, serialization, mid-context edits) invalidates all later blocks",
            "eviction and block granularity limit reuse; keep stable content first",
        ],
    },
    # ------------------------------------------------------------------ Batching & scheduling
    {
        "id": "inf-continuous-batching-sim",
        "type": "code",
        "track": "inference",
        "concept": "Batching & scheduling",
        "title": "Continuous vs static batching simulator",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Simulate iteration-level scheduling:

```python
simulate_batching(requests, max_batch, mode="continuous") -> list[int]   # finish step per request
```

- `requests[i] = (arrival_step, output_len)` with `output_len >= 1`. Steps are `t = 0, 1, 2, ...`.
- Waiting requests are ordered by `(arrival_step, index)`.
- At the **start** of step t, admit waiting requests that have `arrival_step <= t`, in order, while fewer than `max_batch` are running.
  - `"continuous"`: admission happens every step.
  - `"static"`: admission happens only when **no** request is running.
- During step t every running request (including ones just admitted) emits one token. A request that emits its `output_len`-th token at step t has finish step `t` and leaves after the step.
- Run until every request has finished.

**Example**
```
R = [(0, 3), (0, 1), (0, 4), (1, 2)]
simulate_batching(R, 2, "continuous")  ->  [2, 0, 4, 4]
simulate_batching(R, 2, "static")      ->  [2, 0, 6, 4]
```""",
        "starter": "def simulate_batching(requests, max_batch, mode=\"continuous\"):\n    import numpy as np\n    pass\n",
        "solution": r"""def simulate_batching(requests, max_batch, mode="continuous"):
    import numpy as np
    n = len(requests)
    waiting = sorted(range(n), key=lambda i: (requests[i][0], i))
    running, produced, finish = [], [0] * n, [None] * n
    t = 0
    while any(f is None for f in finish):
        if mode == "continuous" or not running:
            while len(running) < max_batch and waiting and requests[waiting[0]][0] <= t:
                running.append(waiting.pop(0))
        still = []
        for i in running:
            produced[i] += 1
            if produced[i] >= requests[i][1]:
                finish[i] = t
            else:
                still.append(i)
        running = still
        t += 1
    return finish
""",
        "tests": [
            {"call": "simulate_batching([(0, 3), (0, 1), (0, 4), (1, 2)], 2, 'continuous')", "expect": "[2, 0, 4, 4]"},
            {"call": "simulate_batching([(0, 3), (0, 1), (0, 4), (1, 2)], 2, 'static')", "expect": "[2, 0, 6, 4]"},
            {"call": "simulate_batching([(0, 5), (0, 1), (0, 1), (2, 2), (6, 1)], 2, 'continuous')", "expect": "[4, 0, 1, 3, 6]", "hidden": True},
            {"call": "simulate_batching([(0, 5), (0, 1), (0, 1), (2, 2), (6, 1)], 2, 'static')", "expect": "[4, 0, 5, 6, 7]", "hidden": True},
            {"call": "simulate_batching([(0, 5), (0, 1), (0, 1), (2, 2), (6, 1)], 3, 'continuous')", "expect": "[4, 0, 0, 3, 6]", "hidden": True},
            {"call": "simulate_batching([(3, 2)], 1)", "expect": "[4]", "hidden": True},
        ],
        "answer": r"""Static (request-level) batching holds a batch until its longest member finishes. Slots freed by short requests sit idle, and new arrivals wait behind the longest output: head-of-line blocking. Continuous (iteration-level) batching, introduced by Orca, re-forms the batch every decode step, so finished sequences leave and queued ones join at once. Decode steps cost about the same whether or not a slot is filled (memory-bound), so filling slots is nearly free throughput and also cuts queueing delay.

What this toy omits: (1) a joining request's **prefill** is expensive and stalls the decodes in its step. Chunked prefill (Sarathi-Serve) splits prompts into token-budgeted chunks piggybacked on decode steps. (2) Admission is also limited by free **KV blocks**, not just a slot count, and running out forces preemption. (3) Batch shapes vary every step, so kernels must handle ragged batches (flattened tokens, paged KV).""",
    },
    {
        "id": "inf-continuous-batching",
        "type": "recall",
        "track": "inference",
        "concept": "Batching & scheduling",
        "title": "Continuous batching, chunked prefill and preemption",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Explain iteration-level (continuous) batching. Why does admitting a new request still hurt running ones, how does chunked prefill fix it, and what happens when the KV cache fills up?""",
        "answer": r"""**Iteration-level scheduling (Orca):** the scheduler picks the batch at every forward step instead of per request. Finished sequences leave right away and waiting ones join, so there is no padding to the longest output and no head-of-line blocking. Orca batches the non-attention ops over the flattened tokens of all requests ("selective batching") and does attention per request. vLLM pairs this with paged KV so admission is limited by free blocks.

**Prefill interference:** a newly admitted request must prefill its whole prompt in the step where it joins. A long prompt turns a cheap memory-bound decode step into an expensive compute-bound one, so every running request sees a TPOT spike ("generation stall"). Prefill-prioritizing schedulers maximize throughput but hurt tail TPOT. Decode-prioritizing ones starve TTFT.

**Chunked prefill (Sarathi-Serve):** split prompts into chunks and build each step from a fixed **token budget**: all ongoing decodes (one token each) plus a prefill chunk that fills the rest. Step time stays bounded and predictable, and the compute-bound prefill chunk soaks up the FLOPs decode leaves idle.

**KV exhaustion:** the scheduler preempts sequences, typically the most recently admitted. It either **swaps** their blocks to CPU or **recomputes** them later (drops KV and re-prefills, which is cheaper for short contexts). Watermarks keep spare blocks so running sequences can grow without thrashing.""",
        "key_points": [
            "batch is re-formed every iteration; finished requests leave and new ones join immediately",
            "prefill of an admitted request stalls decodes in the same step (TPOT spikes)",
            "chunked prefill: fixed per-step token budget mixing decode tokens with prompt chunks",
            "when KV blocks run out, preempt sequences by swapping to CPU or recomputing later",
            "admission is limited by free KV blocks, not just a batch-size cap",
        ],
    },
    {
        "id": "inf-disaggregation",
        "type": "recall",
        "track": "inference",
        "concept": "Batching & scheduling",
        "title": "Disaggregated prefill and decode",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""What is prefill/decode disaggregation (DistServe, Splitwise), what problem does it solve, what does it cost, and when would you prefer chunked prefill on a single pool instead?""",
        "answer": r"""Prefill is compute-bound and governs **TTFT**. Decode is bandwidth-bound and governs **TPOT**. Colocated on one GPU pool they **interfere**: prefills stall decodes, and decode-heavy batches delay prefills. One parallelism and batching configuration has to serve two different workloads. Optimizing one SLO costs the other, so you overprovision.

**Disaggregation** runs prefill and decode on separate instance pools. A request is prefilled on a prefill instance, its KV cache is transferred (NVLink or RDMA) to a decode instance, and decoding continues there. Each pool picks its own parallelism and batch size: more tensor parallelism for latency-critical prefill, large batches for decode. You can even use different hardware, as in Splitwise's use of cheaper or older GPUs for the token phase. The pool ratio is tuned to the workload's prompt and output length mix. The target metric is **goodput**: requests per second meeting both SLOs.

Costs: KV transfer bandwidth (prompt length × per-token KV bytes per request), more scheduling and failure modes, and fewer GPUs per pool, so possibly lower utilization at low load.

Prefer **chunked prefill** on one pool when the interconnect is weak, the deployment is small, or prompts are short. It bounds per-step latency without moving KV. Disaggregation pays off at scale with long prompts and strict, separate TTFT and TPOT SLOs.""",
        "key_points": [
            "prefill (compute-bound, TTFT) and decode (memory-bound, TPOT) interfere when colocated",
            "separate pools; KV cache transferred from prefill to decode instances",
            "each phase gets its own parallelism, batch size, even hardware; optimize goodput under both SLOs",
            "costs: KV transfer bandwidth, scheduling complexity, possibly lower utilization",
            "chunked prefill is the single-pool alternative when interconnect or scale do not justify disaggregation",
        ],
        "links": [{"label": "DistServe (arXiv)", "url": "https://arxiv.org/abs/2401.09670"}],
    },
    {
        "id": "inf-puzzle-littles-law-kv",
        "type": "puzzle",
        "track": "inference",
        "concept": "Batching & scheduling",
        "title": "Little's law: KV memory for a serving load",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""A chat endpoint serves a Llama-3-8B-shaped model (32 layers, 8 KV heads, head dimension 128, bf16 KV cache). Requests arrive at 12 per second on average. Each request has 3,584 prompt tokens and 512 output tokens, and it stays in the server for 25 s from admission to completion. Worst case: assume every in-flight request holds KV for all 4,096 of its tokens for its whole stay.

On average, how many **GiB** of KV cache must be resident?""",
        "final_answer": "150",
        "accept": ["150 GiB", "150GiB"],
        "answer_tol": 0.5,
        "answer": r"""**KV per token:** $2 \times 32 \times 8 \times 128 \times 2\text{ B} = 131{,}072$ B $= 128$ KiB.

**Per request:** $4096 \times 128$ KiB $= 512$ MiB $= 0.5$ GiB.

**Concurrency, by Little's law:** $L = \lambda W = 12 \text{ req/s} \times 25 \text{ s} = 300$ requests in flight.

**Total:** $300 \times 0.5 = \mathbf{150}$ GiB, roughly ten times the 16 GB of bf16 weights.

**What this means**
- The KV cache alone needs two 80 GB GPUs. To serve this load on fewer, you need a smaller cache per request (KV quantization), or a shorter $W$: faster decode, which also cuts concurrency.
- Little's law holds for averages. With bursty (Poisson) arrivals, provision for a high percentile of concurrency, or the scheduler will preempt.
- The "full KV for the whole stay" assumption overestimates: during decode the cache grows from 3,584 to 4,096 tokens, and paged allocation only holds what is used. Real engines also need headroom for activations and fragmentation.""",
        "source": "https://jax-ml.github.io/scaling-book/inference/",
    },
]
