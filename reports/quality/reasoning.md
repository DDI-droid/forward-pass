# Quality pass: `reasoning` track

File: `content_src/reasoning.py` (id prefix `rsn-`). Protocol: `QUALITY_PASS.md`. Run date: 2026-12-02/03.
Validation: `python tools/build.py content_src/reasoning.py` reports **52 items, 15 code items checked, 0 errors, 0 warnings**.

## Summary

| | before | after |
|---|---|---|
| items | 42 | 52 (limit 34-56) |
| code | 12 | 15 |
| recall | 25 (16 of them paper cards) | 30 (16 paper cards) |
| math | 2 | 2 |
| intuition | 1 | 3 |
| puzzle | 2 | 2 |

- 39 of the 42 existing items kept with ids unchanged. 3 removed: 2 duplicate puzzles, and 1 item merged into its paper card.
- 13 items added. A 14th (an AIME confidence-interval puzzle) was added, then dropped after a cross-track check.
- **All 16 paper cards kept.** One improved (`rsn-paper-deepseek-r1` absorbed the merged item); every number in it re-checked against the PDF.
- Code share is 29% overall, but 15 of 36 (42%) once the 16 paper cards are excluded. The real gaps were conceptual: chain of thought, test-time scaling, agents and evaluation.

## Counts by concept

| concept | before | after | added | removed |
|---|---|---|---|---|
| Chain of thought (new) | 0 | 2 | rsn-why-cot-works, rsn-cot-prompting-variants | |
| Test-time compute | 2 | 4 | rsn-coverage-scaling, rsn-compute-optimal-ttc | |
| Sampling & voting | 3 | 4 | rsn-puzzle-votes-can-hurt | |
| Search & verifiers | 5 | 6 | rsn-ms-step-labels, rsn-puzzle-verifier-ceiling | rsn-r1-no-prm-mcts (merged) |
| Agents & tool use | 2 | 4 | rsn-toolformer-filter, rsn-swe-bench-eval | |
| Multi-hop QA & RAG | 5 | 7 | rsn-lost-in-middle-vs-rag, rsn-adaptive-retrieval | |
| Evaluation | 7 | 7 | rsn-judge-position-consistency, rsn-eval-variance | rsn-puzzle-pass-at-k, rsn-puzzle-pass-hat-k |
| Self-correction & feedback | 2 | 2 | | (rsn-self-correction-works refocused) |
| Papers: read first | 5 | 5 | | |
| Papers: reasoning & verification | 4 | 4 | | |
| Papers: agents & benchmarks | 2 | 2 | | |
| Papers: multi-hop QA | 5 | 5 | | |

Every concept has at least 2 items. The important ones (test-time compute, search and verifiers, RAG, evaluation, agents) have 4 or more, plus their paper cards.

## Sources used

| # | source | what it gave |
|---|---|---|
| P | Local PDFs `lit_brain_storm/advanced_llms_offline/1 Interview papers/01-16` (pypdf) | ground truth for all 16 paper cards and every number cited from them |
| S1 | Berkeley CS294 LLM Agents, Denny Zhou's reasoning lecture https://rdi.berkeley.edu/llm-agents/assets/llm-reasoning.pdf | CoT as marginalization, self-consistency questions, distractor/premise-order effects (relevance calibration) |
| S2 | CMU 11-711 ANLP Fall 2025 agents and RAG lectures https://cmu-l3.github.io/anlp-fall2025/ | agent-as-policy and tool-interface framing, "when to retrieve" |
| S3 | Li et al. 2024, CoT and serial problems https://arxiv.org/abs/2402.12875 ; Merrill & Sabharwal https://arxiv.org/abs/2310.07923 ; Feng et al. https://arxiv.org/abs/2305.15408 | CoT expressivity theory |
| S4 | Sprague et al. 2024, To CoT or not to CoT https://arxiv.org/abs/2409.12183 | where CoT helps (abstract checked) |
| S5 | Kojima et al. https://arxiv.org/abs/2205.11916 ; least-to-most https://arxiv.org/abs/2205.10625 ; PAL https://arxiv.org/abs/2211.10435 | CoT prompting variants |
| S6 | Brown et al., Large Language Monkeys https://arxiv.org/abs/2407.21787 | coverage scaling, verification gap (abstract checked) |
| S7 | Snell et al. https://arxiv.org/abs/2408.03314 | compute-optimal test-time scaling (abstract checked: >4x, 14x) |
| S8 | Math-Shepherd https://arxiv.org/abs/2312.08935 ; OmegaPRM https://arxiv.org/abs/2406.06592 | Monte Carlo step labels (abstract numbers checked) |
| S9 | Chen et al., Are more LM calls all you need? https://arxiv.org/abs/2403.02419 | non-monotone voting (abstract checked) |
| S10 | Stroebl et al., inference scaling flaws https://arxiv.org/abs/2411.17501 | verifier false-positive ceiling (abstract checked) |
| S11 | Zheng et al., LLM-as-a-judge https://arxiv.org/abs/2306.05685 ; Wang et al. https://arxiv.org/abs/2305.17926 | judge biases, swap-order consistency |
| S12 | Toolformer https://arxiv.org/abs/2302.04761 | self-supervised call filter |
| S13 | SWE-bench https://arxiv.org/abs/2310.06770 ; SWE-Bench+ https://arxiv.org/abs/2410.06992 ; SWE-agent https://arxiv.org/abs/2405.15793 | coding-agent evaluation validity (SWE-Bench+ numbers checked in its abstract) |
| S14 | Lost in the Middle https://arxiv.org/abs/2307.03172 ; Self-Route https://arxiv.org/abs/2407.16833 | position effects, RAG vs long context (Self-Route abstract checked) |
| S15 | PopQA https://arxiv.org/abs/2212.10511 ; FLARE https://arxiv.org/abs/2305.06983 ; Self-RAG https://arxiv.org/abs/2310.11511 | adaptive retrieval |
| S16 | Hochlehnert et al., sober look https://arxiv.org/abs/2504.07086 ; Miller, error bars https://arxiv.org/abs/2411.00640 | eval variance (abstract checked) |
| S17 | Reflexion https://arxiv.org/abs/2303.11366 ; SCoRe https://arxiv.org/abs/2409.12917 | refocused self-correction item (abstract numbers checked) |
| S18 | Interview-question lists seen in search (e.g. amitshekhariitbhu/ai-engineering-interview-questions) | relevance calibration only |

A research subagent collected 64 candidates. Every number that went into an added or edited item was rechecked in this pass, against the arXiv abstract or the local PDF. Numbers that could not be checked were left out or stated qualitatively.

## Paper-card verification

A script extracted every multi-digit number from each card's prompt, answer and key points and searched for it in that paper's PDF text.
- All numbers in all 16 cards are present in the source PDFs.
- Cross-paper numbers were found in the paper they are attributed to. For example, the ToT card's 17.2% / 1.2% ZebraLogic figures come from interwhen, and Search-R1's 1.28 searches and 48.2 recall come from FrugalRAG's Table 2.
- Matches that needed manual confirmation:
  - interwhen: 87.7 is printed as 87.70.
  - HotpotQA: human F1 91.4 is printed as 91.40.
  - RE-IMAGINE: the 6.7% invalid rate is printed as 6.67%.
  - FrugalRAG: BrowseComp-Plus "about 20-21.5%" corresponds to 20.46-21.53.
  - tau2-bench: 52/67/96 are the Figure 4 values 0.52/0.67/0.96.
- Contexts spot-checked: PRM800K RM-weighted voting ("did not noticeably improve") and product vs min (78.2 vs 77.6); ToT's "5-100 times more generated tokens"; the DeepSeek-R1 "Unsuccessful Attempts" section (PRM, MCTS, 7B dense / 16B MoE bases), pass@64 90.0 vs pass@1 79.8, majority vote 86.7.
- No errors were found in the existing cards.

## Judge: existing items (R relevance, D depth, C clarity, N novelty, K correctness confidence)

| id | type | R | D | C | N | K | total | decision |
|---|---|---|---|---|---|---|---|---|
| rsn-self-consistency-vote | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| rsn-pass-at-k | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| rsn-pass-hat-k | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| rsn-verifier-select | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| rsn-math-majority | math | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| rsn-math-pass-estimators | math | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| rsn-puzzle-pass-hat-k | puzzle | 3 | 1 | 5 | 1 | 5 | 15 | **remove**: same numbers (8, 6, 4 → 15/70) as rsn-pass-hat-k's worked example |
| rsn-puzzle-pass-at-k | puzzle | 3 | 1 | 5 | 1 | 5 | 15 | **remove**: same numbers (10, 3, 5 → 11/12) as rsn-pass-at-k's worked example |
| rsn-compositionality-gap | code | 3 | 2 | 5 | 4 | 5 | 19 | keep |
| rsn-prm-beam | code | 5 | 4 | 4 | 5 | 5 | 23 | keep |
| rsn-game24-solver | code | 3 | 3 | 5 | 4 | 5 | 20 | keep |
| rsn-react-parser | code | 3 | 3 | 4 | 4 | 5 | 19 | keep |
| rsn-bm25 | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| rsn-rrf | code | 4 | 2 | 5 | 4 | 5 | 20 | keep |
| rsn-mmr | code | 3 | 3 | 5 | 4 | 5 | 20 | keep |
| rsn-qa-em-f1 | code | 4 | 2 | 5 | 4 | 5 | 20 | keep |
| rsn-prm-vs-orm | recall | 5 | 4 | 4 | 4 | 5 | 22 | keep |
| rsn-sc-tot-bon | recall | 5 | 4 | 4 | 3 | 5 | 21 | keep |
| rsn-test-time-compute | recall | 5 | 5 | 4 | 4 | 4 | 22 | keep |
| rsn-self-correction-works | recall | 5 | 4 | 4 | 2 | 5 | 20 | keep, **refocused** (N 2 → 4) |
| rsn-cot-faithfulness | recall | 5 | 4 | 4 | 5 | 4 | 22 | keep |
| rsn-multihop-rag | recall | 5 | 4 | 4 | 3 | 5 | 21 | keep |
| rsn-agent-benchmark-design | recall | 5 | 4 | 4 | 3 | 5 | 21 | keep |
| rsn-invent-process-verification | intuition | 4 | 5 | 4 | 3 | 5 | 21 | keep |
| rsn-r1-no-prm-mcts | recall | 5 | 4 | 5 | 2 | 5 | 21 | **merge** into rsn-paper-deepseek-r1 (N ≤ 2 rule) |
| rsn-memorization-vs-reasoning | recall | 4 | 5 | 4 | 3 | 5 | 21 | keep |
| 16 paper cards (rsn-paper-*) | recall | 5 | 4 | 4 | 4-5 | 5 | 22-23 | keep (mandatory reading list) |

Near-duplicates kept on purpose:
- Concept / paper-card pairs: rsn-invent-process-verification ↔ rsn-paper-interwhen, rsn-agent-benchmark-design ↔ τ/τ² cards, rsn-multihop-rag ↔ IRCoT/Search-R1/FrugalRAG cards. They are cross-paper synthesis questions an interviewer asks separately from "summarize paper X".
- Code / concept pair: rsn-prm-beam ↔ rsn-prm-vs-orm.

## Judge: web candidates (64 collected, 13 added, 1 more added then dropped)

"dup" means N = 1-2 against a kept item; "xtrack" means another track owns it.

| # | candidate (restated) | source | R | D | C | N | K | total | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Why CoT adds expressivity to fixed-depth transformers | S3 | 5 | 5 | 4 | 5 | 4 | 23 | **add** rsn-why-cot-works |
| 2 | CoT as latent variable; SC as marginalization | S1 | 4 | 4 | 4 | 2 | 5 | 19 | dup (rsn-sc-tot-bon, rsn-self-consistency-vote) |
| 3 | Lecture questions on SC without CoT / in-context votes | S1 | 3 | 3 | 3 | 3 | 4 | 16 | reject |
| 4 | CoT ablations (equation-only, dots, after-answer), filler tokens | S3 | 4 | 4 | 4 | 4 | 4 | 20 | folded into rsn-why-cot-works |
| 5 | When does CoT help (Sprague meta-analysis) | S4 | 4 | 3 | 4 | 4 | 5 | 20 | folded into rsn-why-cot-works |
| 6 | Locality of experience (Prystawski) | arXiv 2304.03843 | 3 | 4 | 3 | 4 | 3 | 17 | reject |
| 7 | Zero-shot vs few-shot CoT | S5 | 4 | 3 | 4 | 5 | 5 | 21 | **add** (merged into rsn-cot-prompting-variants) |
| 8 | Least-to-most prompting | S5 | 4 | 3 | 4 | 5 | 4 | 20 | merged into the same item |
| 9 | Program-aided reasoning (PAL) | S5 | 4 | 3 | 4 | 5 | 4 | 20 | merged into the same item |
| 10 | CoT decoding answer selection (code) | arXiv 2402.10200 | 3 | 3 | 4 | 4 | 4 | 18 | reject |
| 11 | Distractors and premise order | S1 | 3 | 3 | 4 | 4 | 4 | 18 | reject |
| 12 | Coverage scaling and the verification gap | S6 | 5 | 4 | 4 | 5 | 4 | 22 | **add** rsn-coverage-scaling |
| 13 | Majority vote vs pass@N on one question (puzzle) | S6 | 4 | 3 | 5 | 2 | 5 | 19 | dup (rsn-math-majority (c)); #23 chosen |
| 14 | Coverage on a heterogeneous benchmark (puzzle) | S6 | 3 | 3 | 5 | 3 | 5 | 19 | folded into rsn-coverage-scaling |
| 15 | Fit the exponentiated power law (code) | S6 | 3 | 2 | 4 | 4 | 4 | 17 | reject |
| 16 | Snell et al.: difficulty bins, beam vs BoN, revisions | S7 | 5 | 5 | 4 | 4 | 4 | 22 | **add** rsn-compute-optimal-ttc |
| 17 | Compute-optimal strategy per bin (code) | S7 | 3 | 2 | 4 | 4 | 5 | 18 | reject (table lookup) |
| 18 | Pretraining vs inference FLOPs exchange (puzzle) | S7 | 4 | 4 | 3 | 4 | 2 | 17 | reject (accounting not verifiable) |
| 19 | Small model + search vs large model (Wu et al.) | arXiv 2408.00724 | 4 | 3 | 4 | 3 | 4 | 18 | reject (covered by #16) |
| 20 | s1 budget forcing and control/scaling metrics | arXiv 2501.19393 | 4 | 3 | 4 | 3 | 4 | 18 | reject (named in rsn-test-time-compute) |
| 21 | Budget-forcing decoding controller (code) | arXiv 2501.19393 | 4 | 3 | 4 | 4 | 4 | 19 | eligible, not added (size cap) |
| 22 | Overthinking efficiency metrics (code) | arXiv 2412.21187 | 3 | 3 | 4 | 4 | 4 | 18 | reject |
| 23 | More votes can hurt on mixed difficulty (puzzle) | S9 | 4 | 4 | 5 | 4 | 5 | 22 | **add** rsn-puzzle-votes-can-hurt |
| 24 | Predict the vote curve and best N (code) | S9 | 3 | 3 | 4 | 3 | 5 | 18 | reject (covered by #23) |
| 25 | Math-Shepherd hard/soft step labels (code) | S8 | 5 | 4 | 5 | 5 | 5 | 24 | **add** rsn-ms-step-labels |
| 26 | What Monte Carlo labels estimate | S8 | 4 | 4 | 4 | 3 | 4 | 19 | folded into rsn-ms-step-labels |
| 27 | Binary search for the first error (OmegaPRM, code) | S8 | 3 | 3 | 5 | 4 | 4 | 19 | folded into rsn-ms-step-labels answer |
| 28 | Process advantage verifiers | arXiv 2410.08146 | 3 | 4 | 3 | 4 | 4 | 18 | reject |
| 29 | Cobbe et al. GSM8K verifiers | arXiv 2110.14168 | 4 | 3 | 4 | 3 | 4 | 18 | reject |
| 30 | Generative verifiers (GenRM) | arXiv 2408.15240 | 4 | 4 | 4 | 4 | 3 | 19 | eligible, not added (size cap; K 3) |
| 31 | Beam search exploits PRM errors | S7 | 4 | 4 | 4 | 2 | 5 | 19 | folded into rsn-compute-optimal-ttc |
| 32 | Resampling ceiling with an imperfect verifier (puzzle) | S10 | 4 | 4 | 5 | 5 | 4 | 22 | **add** rsn-puzzle-verifier-ceiling |
| 33 | Costed resampling with verifier types (code) | S10 | 3 | 4 | 3 | 4 | 3 | 17 | reject |
| 34 | CoVe and universal self-consistency | arXiv 2309.11495 | 3 | 3 | 4 | 3 | 4 | 17 | reject |
| 35 | LLM-as-a-judge biases and mitigations | S11 | 5 | 4 | 4 | 5 | 4 | 22 | folded into #36's answer |
| 36 | Swap-order consistent judging (code) | S11 | 5 | 3 | 5 | 5 | 4 | 22 | **add** rsn-judge-position-consistency |
| 37 | Length-controlled win rate (code) | arXiv 2404.04475 | 3 | 4 | 3 | 4 | 4 | 18 | reject (mentioned in #36) |
| 38 | Length inflation of win rate (puzzle) | arXiv 2404.04475 | 3 | 2 | 4 | 4 | 4 | 17 | reject |
| 39 | Self-preference in judges | arXiv 2404.13076 | 4 | 3 | 4 | 3 | 4 | 18 | folded into #36 |
| 40 | Toolformer pipeline | S12 | 4 | 4 | 4 | 5 | 5 | 22 | folded into #42 |
| 41 | Toolformer filter by hand (puzzle) | S12 | 3 | 3 | 5 | 2 | 5 | 18 | used as #42's visible test |
| 42 | Toolformer filter (code) | S12 | 4 | 4 | 5 | 5 | 4 | 22 | **add** rsn-toolformer-filter |
| 43 | Reflexion: verbal feedback memory | S17 | 4 | 3 | 4 | 3 | 5 | 19 | folded into refocused rsn-self-correction-works |
| 44 | SWE-agent interface ablations | S13 | 4 | 4 | 4 | 4 | 4 | 20 | merged into #48 |
| 45 | Agent context manager (code) | S13 | 3 | 3 | 3 | 4 | 4 | 17 | reject |
| 46 | Parallel function-call DAG (LLMCompiler, code) | arXiv 2312.04511 | 3 | 3 | 4 | 4 | 3 | 17 | reject |
| 47 | AST matching of function calls (BFCL, code) | gorilla.cs.berkeley.edu | 4 | 3 | 4 | 4 | 4 | 19 | eligible, not added (size cap) |
| 48 | SWE-bench construction and validity | S13 | 5 | 4 | 4 | 5 | 4 | 22 | **add** rsn-swe-bench-eval |
| 49 | SWE-bench resolution checker (code) | S13 | 3 | 2 | 4 | 4 | 4 | 17 | reject |
| 50 | n-gram contamination detector (code) | S13 | 4 | 2 | 4 | 3 | 3 | 16 | xtrack (pretraining: pt-contamination) |
| 51 | Lost in the middle | S14 | 5 | 3 | 5 | 5 | 4 | 22 | **add** rsn-lost-in-middle-vs-rag |
| 52 | Long context vs RAG, Self-Route | S14 | 4 | 4 | 4 | 5 | 4 | 21 | merged into the same item |
| 53 | Self-RAG reflection tokens | S15 | 4 | 4 | 4 | 5 | 4 | 21 | merged into rsn-adaptive-retrieval |
| 54 | Self-RAG segment scoring (code) | S15 | 3 | 3 | 4 | 4 | 3 | 17 | reject |
| 55 | When to retrieve: popularity vs FLARE | S15 | 4 | 4 | 4 | 5 | 4 | 21 | **add** rsn-adaptive-retrieval |
| 56 | FLARE trigger and masked query (code) | S15 | 3 | 2 | 4 | 4 | 4 | 17 | reject |
| 57 | Popularity-threshold tuning (code) | S15 | 3 | 2 | 4 | 4 | 4 | 17 | reject |
| 58 | HyDE | arXiv 2212.10496 | 4 | 3 | 4 | 4 | 3 | 18 | reject |
| 59 | 95% CI on 18/30 AIME (puzzle) | S16 | 5 | 2 | 5 | 2 | 5 | 19 | added, then **dropped**: same computation as probability's prob-clt-error-bars (N 2); punchline moved into rsn-eval-variance |
| 60 | What resampling per question can and cannot fix (puzzle) | S16 | 4 | 4 | 5 | 3 | 5 | 21 | folded into rsn-eval-variance |
| 61 | Paired comparison / McNemar (puzzle) | S16 | 4 | 4 | 5 | 2 | 5 | 20 | xtrack (systems owns A/B stats: sys-paired-bootstrap) |
| 62 | Eval error-bar toolkit (code) | S16 | 4 | 3 | 4 | 2 | 5 | 18 | xtrack (systems / probability) |
| 63 | Sober look at reasoning benchmarks | S16 | 5 | 4 | 4 | 4 | 4 | 21 | merged into #64 |
| 64 | Does a +6-point AIME gain survive variance? | S16 | 5 | 4 | 4 | 4 | 4 | 21 | **add** rsn-eval-variance |

## Removed items

| id | reason |
|---|---|
| rsn-puzzle-pass-hat-k | Scored 15. Its numbers (8 trials, 6 successes, pass^4 = 15/70) are exactly the worked example of rsn-pass-hat-k (N = 1). |
| rsn-puzzle-pass-at-k | Scored 15. Its numbers (n = 10, c = 3, pass@5 = 11/12) are exactly the worked example of rsn-pass-at-k (N = 1). |
| rsn-r1-no-prm-mcts | N = 2: its content was split across rsn-paper-deepseek-r1, rsn-prm-vs-orm and posttraining's post-r1-zero. Merged into the R1 paper card. |

## Merged items

| from | into | what moved |
|---|---|---|
| rsn-r1-no-prm-mcts | rsn-paper-deepseek-r1 | A new "What failed" section, checked against the PDF's "Unsuccessful Attempts" section: the three PRM problems; the MCTS problems (exponential token search space, local optima from expansion caps, hard-to-train value model); and no meaningful AIME gains from RL on 7B dense / 16B MoE bases. Also added: pass@64 90.0 vs pass@1 79.8, majority vote 86.7. The prompt now asks what failed, and a key point was added. |
| web #4, #5 | rsn-why-cot-works | CoT ablations, filler tokens, the Sprague meta-analysis |
| web #7, #8, #9 | rsn-cot-prompting-variants | zero-shot CoT, least-to-most and PAL in one comparison item |
| web #26, #27 | rsn-ms-step-labels | what Monte Carlo labels estimate; binary search for the first error |
| web #31 | rsn-compute-optimal-ttc | beam search over-optimizing the PRM |
| web #35, #39 | rsn-judge-position-consistency | judge biases and self-preference |
| web #43 | rsn-self-correction-works | Reflexion |
| web #44, #52, #53, #60, #63 | the corresponding added items | |

## Added items

| id | type | concept | source | score |
|---|---|---|---|---|
| rsn-ms-step-labels | code | Search & verifiers | https://arxiv.org/abs/2312.08935 | 24 |
| rsn-why-cot-works | intuition | Chain of thought | https://arxiv.org/abs/2402.12875 | 23 |
| rsn-coverage-scaling | recall | Test-time compute | https://arxiv.org/abs/2407.21787 | 22 |
| rsn-compute-optimal-ttc | recall | Test-time compute | https://arxiv.org/abs/2408.03314 | 22 |
| rsn-judge-position-consistency | code | Evaluation | https://arxiv.org/abs/2306.05685 | 22 |
| rsn-toolformer-filter | code | Agents & tool use | https://arxiv.org/abs/2302.04761 | 22 |
| rsn-swe-bench-eval | recall | Agents & tool use | https://arxiv.org/abs/2410.06992 | 22 |
| rsn-lost-in-middle-vs-rag | recall | Multi-hop QA & RAG | https://arxiv.org/abs/2307.03172 | 22 |
| rsn-puzzle-votes-can-hurt | puzzle | Sampling & voting | https://arxiv.org/abs/2403.02419 | 22 |
| rsn-puzzle-verifier-ceiling | puzzle | Search & verifiers | https://arxiv.org/abs/2411.17501 | 22 |
| rsn-adaptive-retrieval | recall | Multi-hop QA & RAG | https://arxiv.org/abs/2310.11511 | 21 |
| rsn-eval-variance | intuition | Evaluation | https://arxiv.org/abs/2504.07086 | 21 |
| rsn-cot-prompting-variants | recall | Chain of thought | https://arxiv.org/abs/2211.10435 | 21 |

Every added item has a `source` field and arXiv `links` chips (all are stable arXiv abs pages).

**Code-item tests.** Each new code item has 2 visible and 3-4 hidden tests. Every expected value is a hand calculation, written out in the test or in the prompt's worked example:
- Math-Shepherd: soft labels 5/8, 1/8, 0/8; 0.9^10 vs 0.9.
- Judge: the 7-judgment position count giving 4/7.
- Toolformer: weights [1, .8, .6, .4, .2]/3, giving L⁻ = 3.2/3 and L⁺ = 1.12/3.

Two tests that sat exactly on the ≥ τ boundary failed on floating-point rounding (0.7999…). The threshold was moved off the boundary so that a correct learner solution cannot fail on rounding.

**Planted bugs (all caught):**
- rsn-ms-step-labels:
  - hard label computed with `all` instead of `any`: caught by 3 tests;
  - product over hard labels: caught by 3;
  - first error taken as the first soft label below 0.5: caught by 2.
- rsn-judge-position-consistency:
  - swapped verdict not remapped: caught by 4;
  - ties counted in the position-rate denominator: caught by 2;
  - win rate ignoring ties: caught by 4.
- rsn-toolformer-filter:
  - L⁻ from the no-call loss only: caught by 3;
  - uniform weights: caught by 6;
  - weights renormalized over the present window: caught by 3.

## Edited kept items (concrete flaws only)

| id | flaw | fix |
|---|---|---|
| rsn-self-correction-works | N = 2: it repeated rsn-paper-self-correct's numbers (75.8 → 38.1, 8.8% vs 7.6% flips, debate 83.2 vs 85.3, Self-Refine 81.8 vs 75.1). | Refocused on when correction works across the literature: why intrinsic critique fails; execution and tool feedback (Self-Debugging, CRITIC, Reflexion at 91% vs 80% HumanEval, with its self-written-test caveat); sound critics (LLM-Modulo, 82%); process checks (interwhen, +0.33 on Maze); trained self-correction (SCoRe: +15.6% MATH, +9.1% HumanEval). Kept one Huang number and pointed to the card. New key points; Reflexion and SCoRe links. |
| rsn-paper-deepseek-r1 | merge target | see Merged items |

## Concepts that were missing (now filled)

- **Chain of thought itself.** No item explained why CoT works or compared prompting variants. Added rsn-why-cot-works (expressivity theory, ablations, where CoT does not help) and rsn-cot-prompting-variants.
- **Inference scaling.** Coverage vs samples and compute-optimal allocation were only one line each in rsn-test-time-compute. Added rsn-coverage-scaling, rsn-compute-optimal-ttc, and two puzzles on the limits of voting and of verifiers.
- **Automatic process supervision.** PRM labels existed only as human labels (PRM800K). Added Math-Shepherd Monte Carlo labels as code.
- **LLM-as-a-judge.** Absent from every track as an evaluation method. Added the swap-order code item with the bias catalogue.
- **Tool learning and coding agents.** Agents had 2 items. Added Toolformer (code) and SWE-bench validity plus the agent interface.
- **RAG beyond multi-hop.** Lost in the middle, long context vs RAG, and adaptive retrieval.
- **Evaluation statistics for small reasoning benchmarks** (rsn-eval-variance). Kept within reasoning's scope; generic A/B statistics belong to systems.

## Cross-track duplicates (for the other tracks' passes)

- **posttraining:**
  - `post-r1-zero` / `post-r1-pipeline` overlap rsn-paper-deepseek-r1. Both are kept: posttraining owns the RL recipe; the reasoning card is the reading-list summary.
  - `post-process-vs-outcome` already defers PRMs to reasoning; no action.
- **probability:** `prob-clt-error-bars` owns the eval-error-bar computation, so the AIME-CI puzzle was dropped here.
- **systems:** `sys-design-llm-eval` partly overlaps rsn-eval-variance. The systems item is pipeline design; the reasoning item is judging one RL claim on a 30-problem benchmark. `sys-paired-bootstrap` owns paired comparisons (web candidates #61 and #62 were left to systems).
- **pretraining:** `pt-contamination` owns contamination detection (web candidate #50).

## Process notes

- This run was interrupted once by a usage limit. Both track files were backed up before editing, and the per-track helper scripts are in a scratchpad subfolder (`rsn_int/`). The scratch content files were deleted after the items moved into the track file.
- The number-presence script was the fastest way to audit 16 paper cards: about 300 numbers, with 6 needing a manual look because of trailing zeros or figure text.
