# Quality pass: `posttraining` track

File: `content_src/posttraining.py` (id prefix `post-`). Protocol: `QUALITY_PASS.md`. Run date: 2026-12-02.
Validation: `python tools/build.py content_src/posttraining.py` reports **40 items, 13 code items checked, 0 errors, 0 warnings**. All ids are unique across every track.

## Summary

| | before | after |
|---|---|---|
| items | 34 | 40 (limit 28-45) |
| code | 12 (35%) | 13 (33%) |
| recall | 13 | 16 |
| math | 5 | 6 |
| intuition | 1 | 1 |
| puzzle | 3 | 4 |

- 31 existing items kept with ids unchanged. 3 removed as near-duplicates; their useful content was merged.
- 1 kept item refocused (post-process-vs-outcome) because the reasoning track owns PRMs. 1 kept item fact-fixed (post-reward-overoptimization).
- 9 items added, each scoring 20-23: 3 code, 1 math, 3 recall, 2 puzzles.
- Two concept labels renamed, ids unchanged: "RLHF with PPO" -> "RLHF with PPO & RLOO", and "Reasoning RL recipes" -> "Recipes & pipelines".

## Counts by concept

| concept | before | after | added | removed |
|---|---|---|---|---|
| SFT | 2 | 2 | post-sft-data-recipe | post-seq-logprob |
| Reward modeling | 3 | 5 | post-plackett-luce-loss, post-bon-kl-puzzle | (post-process-vs-outcome refocused) |
| DPO & variants | 8 | 7 | post-dpo-margin-puzzle | post-ipo-loss, post-puzzle-dpo-init-loss |
| GRPO & RLVR | 5 | 7 | post-gspo-loss, post-difficulty-reweighting | |
| KL control | 4 | 4 | | |
| RLHF with PPO & RLOO (was RLHF with PPO) | 3 | 4 | post-rloo-advantages | |
| Self-improvement & AI feedback | 3 | 3 | | |
| PEFT | 4 | 4 | | |
| Recipes & pipelines (was Reasoning RL recipes) | 2 | 4 | post-pipeline-design, post-rlvr-sharpening | |

Every concept has at least 2 items. The core ones (reward modeling, DPO, GRPO/RLVR, KL, PEFT, recipes) have 4-7.

## Sources used

| # | source | what it gave |
|---|---|---|
| P1 | Stanford CS336 assignment 5 (spring 2026) https://github.com/stanford-cs336/assignment5-alignment | baseline variance, GRPO/Dr. GRPO/RFT/MaxRL, difficulty reweightings, token vs sequence IS, GSPO, CISPO (the best yield) |
| P2 | CS336 assignment 5 safety/RLHF supplement (same repo) | SFT data inspection and loading, DPO loss, red-teaming, baseline evals |
| P3 | jxzhangjhu, RL and agentic-RL interview questions https://jxzhangjhu.github.io/blog/2026/everything-about-rl-and-agentic-rl/ | ~35 interview probes: pipeline, LLM-as-judge, reward hacking, sharpening vs expansion, GRPO variants |
| P4 | PracHub post-training interview questions https://prachub.com/resources/llm-post-training-interview-questions-sft-dpo-ppo-and-grpo-trade-offs | 24 probes: pipeline design, preference-pair numerics, async RL |
| P5 | mshojaei77 interview guide https://mshojaei77.github.io/writing/interview/ | relevance (SFT, PEFT, RLHF/RLAIF, distillation) |
| P6 | SimranAnand1/LLMInterviewQuestions https://github.com/SimranAnand1/LLMInterviewQuestions | relevance (preference alignment vs SFT, reward hacking) |
| P7 | Lambert, RLHF book https://rlhfbook.com (arXiv 2504.12501) | K-wise Plackett-Luce loss (Starling), RLOO, distillation chapter |
| P8 | Ahmadian et al. 2024, RLOO, arXiv 2402.14740 (PDF read) | leave-one-out estimator, results vs PPO/DPO/RAFT |
| P9 | Beirami et al. 2024, arXiv 2401.01879 (PDF read) | BoN KL formula is an upper bound, and when it is tight |
| P10 | Yue et al. 2025, arXiv 2504.13837 (PDF read) | pass@k evidence for RLVR sharpening |
| P11 | LIMA arXiv 2305.11206; Tülu 3 arXiv 2411.15124; Llama 3 arXiv 2407.21783 (PDF read) | SFT and pipeline facts |
| P12 | GSPO arXiv 2507.18071; Dr. GRPO arXiv 2503.20783 | sequence-level ratio, MoE stability, Qwen3; length bias |
| P13 | DeepSeek-R1 local PDF (`09 DeepSeek-R1.pdf`) | re-verified every R1 number in kept items |

## Judge: existing items

| id | type | R | D | C | N | K | total | decision |
|---|---|---|---|---|---|---|---|---|
| post-sft-masked-loss | code | 5 | 3 | 5 | 3 | 5 | 21 | keep (N 3: shares mechanism with pt-lm-loss-shift) |
| post-seq-logprob | code | 3 | 2 | 5 | 2 | 5 | 17 | **remove** (building block; sum vs mean merged into post-dpo-loss, already in post-simpo-loss) |
| post-bt-reward-loss | code | 5 | 2 | 5 | 4 | 5 | 21 | keep |
| post-dpo-loss | code | 5 | 2 | 5 | 4 | 5 | 21 | keep (absorbed 2 removed items' points) |
| post-ipo-loss | code | 3 | 2 | 5 | 2 | 5 | 17 | **remove** (a squared loss; its insight merged into post-ipo-why) |
| post-simpo-loss | code | 4 | 2 | 5 | 4 | 5 | 20 | keep |
| post-grpo-advantages | code | 5 | 2 | 5 | 4 | 5 | 21 | keep |
| post-grpo-loss | code | 5 | 4 | 4 | 4 | 5 | 22 | keep |
| post-kl-estimators | code | 4 | 3 | 5 | 3 | 5 | 20 | keep |
| post-kl-shaped-rewards | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| post-rejection-filter | code | 3 | 2 | 5 | 3 | 5 | 18 | keep |
| post-lora-forward-merge | code | 5 | 2 | 5 | 3 | 5 | 20 | keep |
| post-instructgpt-pipeline | recall | 5 | 3 | 4 | 4 | 5 | 21 | keep |
| post-ppo-rlhf-components | recall | 5 | 3 | 4 | 3 | 5 | 20 | keep |
| post-dpo-derivation | math | 5 | 5 | 5 | 4 | 5 | 24 | keep |
| post-dpo-gradient | math | 4 | 4 | 5 | 3 | 5 | 21 | keep |
| post-dpo-failure-modes | recall | 5 | 4 | 4 | 3 | 4 | 20 | keep |
| post-ipo-why | recall | 3 | 4 | 4 | 3 | 4 | 18 | keep (absorbed post-ipo-loss example) |
| post-reward-overoptimization | recall | 5 | 4 | 4 | 4 | 3 | 20 | keep, **fixed** (K 3 -> 4) |
| post-process-vs-outcome | recall | 5 | 4 | 4 | 1 | 4 | 18 | **refocused** (N 1 -> 4, total 21) |
| post-grpo-vs-ppo | recall | 5 | 4 | 4 | 4 | 5 | 22 | keep |
| post-grpo-normalization-biases | recall | 5 | 4 | 4 | 4 | 4 | 21 | keep |
| post-r1-zero | recall | 5 | 3 | 4 | 3 | 5 | 20 | keep (hyperparameters re-verified against the local PDF) |
| post-r1-pipeline | recall | 5 | 4 | 4 | 4 | 5 | 22 | keep (re-verified) |
| post-star-expert-iteration | math | 4 | 4 | 4 | 4 | 4 | 20 | keep |
| post-constitutional-ai | recall | 4 | 3 | 4 | 5 | 4 | 20 | keep |
| post-invent-lora | intuition | 5 | 3 | 4 | 3 | 4 | 19 | keep |
| post-qlora | recall | 4 | 3 | 4 | 4 | 4 | 19 | keep |
| post-reverse-kl-mode-seeking | math | 5 | 4 | 4 | 3 | 4 | 20 | keep |
| post-kl-estimator-unbiased | math | 4 | 5 | 4 | 3 | 5 | 21 | keep (gradient-pitfall algebra re-derived; correct) |
| post-forgetting-kl-anchor | recall | 4 | 3 | 4 | 4 | 4 | 19 | keep |
| post-puzzle-dpo-init-loss | puzzle | 3 | 1 | 5 | 1 | 5 | 15 | **remove** (the $\ln 2$ fact is post-dpo-loss's worked example and first test) |
| post-puzzle-lora-params | puzzle | 3 | 2 | 5 | 3 | 5 | 18 | keep |
| post-puzzle-grpo-signal | puzzle | 4 | 3 | 5 | 4 | 5 | 21 | keep |

Near-duplicate pairs kept on purpose, because each pairs an implementation with a concept or derivation:
- post-kl-estimators / post-kl-estimator-unbiased
- post-lora-forward-merge / post-invent-lora
- post-dpo-loss / post-dpo-derivation

## Judge: web candidates (55 collected, 9 added, 10 merged into kept or new items)

| # | candidate (restated) | source | R | D | C | N | K | total | verdict |
|---|---|---|---|---|---|---|---|---|---|
| D01 | Variance of a Bernoulli policy gradient with and without baseline (b = p is worse iff p > 2/3) | P1 | 4 | 4 | 5 | 4 | 5 | 22 | xtrack (rl owns policy gradients and baselines) |
| D02 | Group-normalized GRPO rewards | P1 | 5 | 2 | 5 | 1 | 5 | 18 | dup post-grpo-advantages |
| D03 | Response log-probs and per-token entropy | P1 | 3 | 2 | 5 | 2 | 5 | 17 | dup |
| D04 | r1_zero format + answer reward function | P1 | 4 | 2 | 4 | 3 | 4 | 17 | reject (covered by reward design item) |
| D05 | Loss aggregation: per-sequence vs constant normalizer | P1 | 4 | 3 | 5 | 2 | 5 | 19 | dup (post-grpo-normalization-biases) |
| D06 | Think about length normalization | P1 | 4 | 3 | 3 | 1 | 4 | 15 | dup |
| D07 | RFT vs Dr. GRPO: same expectation? variance? | P1 | 4 | 4 | 4 | 3 | 5 | 20 | merged into post-difficulty-reweighting (iv) |
| D08 | Derive the prompt weights induced by std / none / mean normalization | P1 | 4 | 5 | 5 | 4 | 5 | 23 | **add** post-difficulty-reweighting |
| D09 | MaxRL (divide by the group mean) | P1 | 3 | 4 | 4 | 4 | 4 | 19 | merged into D08 |
| D10 | Surrogate objective of token-level IS; pairwise variant | P1 | 3 | 5 | 3 | 4 | 4 | 19 | merged into post-gspo-loss answer |
| D11 | Off-policy clipped GRPO loss | P1 | 5 | 3 | 5 | 1 | 5 | 19 | dup post-grpo-loss |
| D12 | GSPO sequence-level geometric-mean ratio | P1, P12 | 4 | 4 | 5 | 4 | 5 | 22 | **add** post-gspo-loss |
| D13 | CISPO clipping | P1, P3 | 4 | 3 | 4 | 3 | 4 | 18 | merged into post-gspo-loss |
| D14 | Bias-variance of no / token / sequence IS | P1 | 4 | 4 | 3 | 3 | 4 | 18 | merged into post-gspo-loss |
| D15 | SFT data loading and packing | P2 | 3 | 2 | 4 | 2 | 5 | 16 | reject (pt-packing-mask) |
| D16 | What SFT changes; data quality (LIMA) | P2, P11, P5 | 5 | 3 | 4 | 5 | 4 | 21 | **add** post-sft-data-recipe |
| D17 | Implement the DPO loss | P2 | 5 | 2 | 5 | 1 | 5 | 18 | dup post-dpo-loss |
| D18 | Walk through or design a post-training pipeline | P3, P4 | 5 | 4 | 3 | 5 | 4 | 21 | **add** post-pipeline-design |
| D19 | RLHF vs RLVR: when no RM is needed | P3 | 5 | 3 | 4 | 2 | 4 | 18 | folded into reward design and pipeline items |
| D20 | How much SFT before RL | P3 | 4 | 3 | 3 | 3 | 4 | 17 | folded into post-pipeline-design |
| D21 | Importance sampling vs rejection sampling in LLM RL | P3, P4 | 4 | 3 | 3 | 2 | 4 | 16 | folded |
| D22 | Online vs offline RL in post-training | P3, P4 | 4 | 3 | 3 | 2 | 4 | 16 | dup post-dpo-failure-modes |
| D23 | RM training; why only score differences matter | P3 | 5 | 2 | 5 | 1 | 5 | 18 | dup post-bt-reward-loss |
| D24 | LLM-as-judge failures and hardening | P3 | 5 | 3 | 4 | 5 | 4 | 21 | merged into refocused post-process-vs-outcome |
| D25 | Reward design per setting; detecting reward hacking | P3, P4 | 5 | 4 | 3 | 4 | 4 | 20 | **refocus** of post-process-vs-outcome |
| D26 | On-policy distillation vs RL vs SFT | P3, P7 | 4 | 4 | 4 | 2 | 4 | 18 | xtrack (inf-distillation-serving) |
| D27 | Rejection-sampling FT vs inference-time BoN | P3 | 4 | 2 | 4 | 2 | 5 | 17 | dup post-rejection-filter |
| D28 | What PPO's clip and min defend against | P3, P4 | 5 | 3 | 5 | 1 | 5 | 19 | xtrack (rl-invent-ppo-clip) |
| D29 | Async RL staleness bound | P3, P4 | 4 | 4 | 3 | 4 | 3 | 18 | folded into post-gspo-loss answer |
| D30 | Must GRPO divide by the std? | P3 | 5 | 3 | 4 | 2 | 5 | 19 | dup (biases item; derived in D08) |
| D31 | GRPO's KL term and why DAPO/GSPO drop it | P3 | 5 | 3 | 4 | 2 | 5 | 19 | dup |
| D32 | Group size, LR, epochs, generation length | P3 | 3 | 3 | 2 | 3 | 3 | 14 | reject |
| D33 | DPO implicit reward; can DPO over-optimize | P3 | 4 | 4 | 4 | 3 | 4 | 19 | implicit reward taken up by D39 |
| D34 | DPO vs PPO/GRPO: when | P3, P4 | 5 | 3 | 4 | 1 | 4 | 17 | dup |
| D35 | At which stage reasoning appears | P3 | 4 | 3 | 3 | 2 | 4 | 16 | dup (R1 items) |
| D36 | Can RL expand the capability boundary or only sharpen | P3, P10 | 5 | 4 | 4 | 5 | 4 | 22 | **add** post-rlvr-sharpening |
| D37 | Was the RL gain real or verifier overfitting; what to log; debug collapse | P3 | 5 | 4 | 3 | 3 | 4 | 19 | merged into the reward design and sharpening items |
| D38 | Multi-turn agentic RL credit assignment | P3 | 4 | 4 | 3 | 3 | 3 | 17 | xtrack (reasoning, agents) |
| D39 | Work a preference pair numerically (optimal DPO margin) | P4 | 4 | 3 | 5 | 3 | 5 | 20 | **add** post-dpo-margin-puzzle |
| D40 | GRPO advantages in NumPy with shaped rewards | P4 | 5 | 2 | 5 | 1 | 5 | 18 | dup |
| D41 | SFT vs instruction tuning; fine-tune vs RAG | P5, P6 | 3 | 2 | 3 | 3 | 4 | 15 | reject |
| D42 | Catastrophic forgetting mitigation | P5, P6 | 4 | 3 | 3 | 1 | 4 | 15 | dup post-forgetting-kl-anchor |
| D43 | Fine-tuning hyperparameters and infrastructure estimate | P5, P6 | 4 | 3 | 3 | 3 | 4 | 17 | reject |
| D44 | PEFT method categories | P6 | 3 | 2 | 3 | 3 | 4 | 15 | reject |
| D45 | LoRA vs QLoRA vs full fine-tuning | P5 | 4 | 3 | 4 | 1 | 5 | 17 | dup |
| D46 | RLHF vs RLAIF | P5 | 4 | 3 | 4 | 1 | 4 | 16 | dup post-constitutional-ai |
| D47 | Reward hacking in RLHF | P5, P6 | 5 | 3 | 3 | 1 | 4 | 16 | dup |
| D48 | When to choose preference alignment over SFT | P6 | 4 | 3 | 3 | 3 | 4 | 17 | folded into post-pipeline-design |
| D49 | Knowledge distillation for compression | P5 | 4 | 2 | 4 | 2 | 5 | 17 | xtrack (inference) |
| D50 | K-wise Plackett-Luce RM loss | P7 | 3 | 4 | 5 | 4 | 5 | 21 | **add** post-plackett-luce-loss |
| D51 | RLOO leave-one-out baseline | P8, P7 | 4 | 3 | 5 | 4 | 5 | 21 | **add** post-rloo-advantages |
| D52 | Best-of-n KL formula and its tightness | P9 | 4 | 3 | 5 | 4 | 5 | 21 | **add** post-bon-kl-puzzle |
| D53 | Tülu 3 SFT -> DPO -> RLVR recipe | P11 | 4 | 3 | 4 | 2 | 4 | 17 | folded into post-pipeline-design |
| D54 | Red-team the SFT model | P2 | 3 | 2 | 3 | 4 | 3 | 15 | xtrack (interp, safety) |
| D55 | Zero-shot MMLU / GSM8K / AlpacaEval baselines | P2 | 3 | 2 | 3 | 3 | 4 | 15 | reject |

## Removed items

| id | reason |
|---|---|
| post-seq-logprob | Scored 17, N = 2. The log-softmax-gather-mask pattern is tested by post-sft-masked-loss and pt-lm-loss-shift, and sum vs mean is the subject of post-simpo-loss. The "DPO uses the sum; compute both the same way" note moved into post-dpo-loss. |
| post-ipo-loss | Scored 17, N = 2. A one-line squared loss whose objective is stated and motivated in post-ipo-why. Its worked insight (margin 7 vs target 1 costs as much as -5) moved there. |
| post-puzzle-dpo-init-loss | Scored 15, N = 1. $\ln 2$ at initialization is post-dpo-loss's worked example, first test and answer. The debugging tip moved there. |

## Merged items

| from | into | what moved |
|---|---|---|
| post-seq-logprob, post-puzzle-dpo-init-loss | post-dpo-loss | sum vs mean; identical policy/reference log-prob computation; "first loss must be ln 2" check |
| post-ipo-loss | post-ipo-why | bounded-target numeric example |
| D07, D09 (web) | post-difficulty-reweighting | RFT and MaxRL cases |
| D10, D13, D14, D29 (web) | post-gspo-loss | token-IS surrogate bias, CISPO, sources of off-policyness |
| D24, D37 (web) | post-process-vs-outcome (refocused) | judge biases, hacking detection |
| D20, D48, D53 (web) | post-pipeline-design | how much SFT, SFT vs preference stage, Tülu 3 |

## Added items

| id | type | concept | source | score |
|---|---|---|---|---|
| post-difficulty-reweighting | math (hard) | GRPO & RLVR | https://github.com/stanford-cs336/assignment5-alignment | 23 |
| post-gspo-loss | code (medium) | GRPO & RLVR | https://github.com/stanford-cs336/assignment5-alignment | 22 |
| post-rlvr-sharpening | recall (hard) | Recipes & pipelines | https://arxiv.org/abs/2504.13837 | 22 |
| post-sft-data-recipe | recall (medium) | SFT | https://arxiv.org/abs/2305.11206 | 21 |
| post-pipeline-design | recall (hard) | Recipes & pipelines | https://jxzhangjhu.github.io/blog/2026/everything-about-rl-and-agentic-rl/ | 21 |
| post-rloo-advantages | code (easy) | RLHF with PPO & RLOO | https://arxiv.org/abs/2402.14740 | 21 |
| post-plackett-luce-loss | code (medium) | Reward modeling | https://arxiv.org/abs/2504.12501 | 21 |
| post-bon-kl-puzzle | puzzle (medium) | Reward modeling | https://arxiv.org/abs/2401.01879 | 21 |
| post-dpo-margin-puzzle | puzzle (medium) | DPO & variants | https://prachub.com/resources/llm-post-training-interview-questions-sft-dpo-ppo-and-grpo-trade-offs | 20 |

Every added item has a `source` field.
- Link chips point to arXiv abstracts or the stable CS336 GitHub repo. They were checked: 2402.14740, 2301.11270, 2504.12501, 2507.18071, 2503.20783, 2305.11206, 2411.15124, 2407.21783, 2504.13837, 2401.01879, 2306.05685.
- Two items get no chip to their question-list source: post-pipeline-design (a blog post) and post-dpo-margin-puzzle (a commercial page). Both carry paper links instead, or none for the puzzle.

**Code-item tests and mutation testing.** Each new code item has 2 visible and 3-4 hidden tests.
- **post-rloo-advantages:**
  - Expected values come from a hand-computed example, a hand-computed KL case, a per-sample loop reference, and the identity $A=\frac{k}{k-1}(R-\bar R)$.
  - Planted bugs, each caught: the group mean includes self (5 tests fail); KL sign flipped (3); divide by $k$ instead of $k-1$ (6).
- **post-plackett-luce-loss:**
  - Expected values come from an explicit product-of-choice-probabilities reference, BT equivalence at $K=2$, probabilities summing to 1 over all 24 permutations, and hand-computed extremes (0 and 3000).
  - Planted bugs, each caught: normalizing over all items at every step (4 tests fail); ranking read worst-to-best (4); no max-subtraction (1, the overflow test).
- **post-gspo-loss:**
  - Expected values come from product-then-root ratios computed separately, hand-derived clip cases, and a 4000-token sequence where the product ratio would be $e^{40}$.
  - Planted bugs, each caught: product ratio instead of geometric mean (3 tests fail); max instead of min (3); padding not masked (1); dividing by $T$ instead of $|o_i|$ (1).

Puzzle answers (1.835, 10.99) and the weight ratios in the new math item were computed independently in Python.

## Edited kept items (concrete flaws only)

| id | flaw | fix |
|---|---|---|
| post-reward-overoptimization | Stated $\mathrm{KL}_{BoN}=\log n-\frac{n-1}{n}$ as exact. Beirami et al. (2024) show it is an upper bound. | Reworded; the new post-bon-kl-puzzle explains tightness ($n\varepsilon\ll1$). |
| post-process-vs-outcome | ORM vs PRM vs verifier, plus R1's PRM verdict: near-copy of `rsn-prm-vs-orm` and `rsn-r1-no-prm-mcts`. Topic ownership gives PRMs to reasoning. | Refocused on reward design for RL post-training: verifiers vs BT reward models vs LLM-as-judge, how each is hacked (extraction quirks, length and sycophancy, position/verbosity/self-preference bias), and how to detect hacking. New title, prompt, answer, 5 key points, `source`, and 2 links. Id unchanged. |
| post-dpo-loss, post-ipo-why | merge targets | Gained the removed items' points (see Merged). |
| 5 items | concept labels | "RLHF with PPO" -> "RLHF with PPO & RLOO" (3 items); "Reasoning RL recipes" -> "Recipes & pipelines" (2 items). |

All DeepSeek-R1 numbers in kept items were re-checked against the local PDF:
- LR 3e-6, KL 0.001, 16 samples, 32 questions/step, length 32,768 then 65,536 after step 8.2k, 10,400 steps (1.6 epochs);
- reference reset every 400 steps, 16 minibatches with a single inner epoch;
- Dev1 IF-Eval 46.6 -> 71.7 and AIME 77.9 -> 59.0;
- 800k SFT samples, temperature 0.7, preference RM only in the final 400 of 1,700 steps;
- PPO with $\lambda=0.95$ much worse and $\lambda=1.0$ near GRPO (Supplementary A.3).

No errors were found.

## Concepts that were missing (now filled)

- **SFT as a concept** (it had only code items): what SFT teaches, LIMA, chat templates and loss masks, failure modes. Now post-sft-data-recipe.
- **End-to-end pipeline design**, the most common open interview question in P3 and P4. Now post-pipeline-design, which relates InstructGPT, Llama 3, Tülu 3 and R1.
- **Critic-free REINFORCE for RLHF:** RLOO appeared only as a one-line mention. Now post-rloo-advantages.
- **K-wise preference data:** post-plackett-luce-loss.
- **GRPO variant theory and off-policy corrections:** what std / mean / no normalization optimize, GSPO and CISPO, token vs sequence IS. Now post-difficulty-reweighting and post-gspo-loss.
- **Sharpening vs new capability:** post-rlvr-sharpening.
- **Reward design and LLM-as-judge:** via the refocused post-process-vs-outcome.
- **Best-of-n KL and DPO's implicit-reward scale as numbers:** the two new puzzles.

## Cross-track duplicates (for the other tracks' passes)

- **reasoning:**
  - `rsn-prm-vs-orm` and `rsn-r1-no-prm-mcts` duplicated the old post-process-vs-outcome. Reasoning owns PRMs, so the post item was refocused and no action is needed there.
  - `rsn-paper-deepseek-r1` (paper card) overlaps post-r1-zero and post-r1-pipeline. Posttraining keeps the RLVR recipe; the card should stay a summary.
- **rl:**
  - `rl-ppo-failure-modes` (LLM part: entropy collapse, clip-higher, zero-signal batches, logprob mismatch) overlaps post-grpo-normalization-biases. Rl owns PPO math.
  - Candidate D01 (Bernoulli baseline variance: the mean baseline increases variance when $p>2/3$, from CS336 A5) is a good rl item.
- **probability:** the last key point of `prob-forward-vs-reverse-kl` (RLHF penalty is a reverse KL) overlaps post-reverse-kl-mode-seeking. Keep both; the post item covers the RLHF consequences.
- **inference:** `inf-distillation-serving` covers on-policy distillation and R1's distillation result, so no distillation item was added here (candidates D26 and D49).
- **pretraining (also mine):** post-sft-masked-loss vs pt-lm-loss-shift. Same mechanism, different boundary. Both kept.

## Protocol notes

- The CS336 2026 alignment handout was the best source by far. It contains derivation-grade problems on GRPO variants that no interview list has.
- Interview lists (P3, P4) were valuable for R and for spotting the missing "design the pipeline" question, but about 60% of their questions were N = 1.
- Re-verifying a kept item's numbers against the local R1 PDF took about 2 minutes, and is worth doing for every paper-heavy track.
