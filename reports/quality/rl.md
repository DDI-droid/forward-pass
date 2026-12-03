# Quality pass: `rl` track

File: `content_src/rl.py` (id prefix `rl-`). Protocol: `QUALITY_PASS.md`. Run date: 2026-12-02/03.
Validation: `python tools/build.py content_src/rl.py content_src/causal.py content_src/timeseries.py` reports **98 items, 43 code items checked, 0 errors, 0 warnings** (rl: 45 items, 20 code).

## Summary

| | before | after |
|---|---|---|
| items | 35 | 45 (limit 28-47) |
| code | 16 (46%) | 20 (44%) |
| recall | 8 | 11 |
| math | 5 | 6 |
| intuition | 3 | 3 |
| puzzle | 3 | 5 |

- 34 existing items kept with ids unchanged; 1 removed (merged into a new, more general item). 11 added, each scoring 21-23/25.
- No factual errors found in kept rl items (all claims checked against S&B, the cited papers and Spinning Up). Changes to kept items are concept relabels only.
- Every new code item was mutation-tested: 20 planted bugs, all caught (table below).

## Counts by concept

| concept | before | after | added | removed / relabelled |
|---|---|---|---|---|
| MDPs & Bellman | 3 | 3 | | |
| Dynamic programming | 4 | 4 | | |
| TD learning | 5 | 6 | rl-td-lambda-traces, rl-batch-td-vs-mc | rl-td0-update (merged) |
| Actor-critic & GAE | 3 | 3 | | |
| Policy gradients | 3 | 4 | rl-short-corridor-stochastic | |
| Trust regions & PPO | 5 | 5 | | |
| Exploration & bandits | 4 | 4 | | |
| Value function approximation (was "Value-based deep RL") | 3 | 5 | rl-lstd, rl-c51-projection | 3 relabelled |
| Planning & model-based RL (was "MCTS & planning") | 2 | 3 | rl-model-based-rl | 2 relabelled |
| Offline RL & imitation (split from "Offline RL & reward design") | 3 | 3 | rl-is-off-policy-eval, rl-imitation-dagger | rl-offline-cql relabelled |
| Reward design (split from "Offline RL & reward design") | - | 3 | rl-reward-transformations | rl-potential-shaping, rl-sparse-reward-curriculum relabelled |
| Continuous control (new) | - | 2 | rl-sac-squashed-gaussian, rl-continuous-control | |

12 concepts, every one with at least 2 items; the core ones (TD, DP, PPO, value approximation, PG) have 4-6.

## Sources used

| # | source | what it gave |
|---|---|---|
| S1 | Sutton & Barto, 2nd ed. http://incompleteideas.net/book/RLbook2020.pdf (exercises ch. 3, 5, 6, 7, 8, 9, 12, 13; Examples 6.4, 13.1) | the richest source: reward shifts (Ex 3.15/3.16/3.22), IS variance (ch. 5), batch TD vs MC (Ex 6.4), Dyna (ch. 8), LSTD/TD fixed point (ch. 9), eligibility traces (ch. 12), short corridor (Ex 13.1) |
| S2 | Stanford CS234 W2026 Assignment 1 https://stanford.edu/class/cs234/assignments/a1/CS234_A1_Questions.pdf | effective horizon / discount changes the optimal policy, reward hacking, Bellman-residual bounds, RiverSwim VI/PI |
| S3 | Berkeley CS285 HW2 (Spring 2026) https://rail.eecs.berkeley.edu/deeprlcourse/static/homeworks/hw2.pdf | reward-to-go, baselines, n-step and GAE, advantage normalization (all already covered) |
| S4 | Berkeley CS285 HW1 (Fall 2022) https://rail.eecs.berkeley.edu/deeprlcourse-fa23/static/homeworks/hw1.pdf and HW3 (Fall 2020) https://rail.eecs.berkeley.edu/deeprlcourse-fa20/static/homeworks/hw3.pdf | behaviour cloning vs DAgger; DQN/actor-critic experiments |
| S5 | OpenAI Spinning Up, Key Papers https://spinningup.openai.com/en/latest/spinningup/keypapers.html | syllabus check: DPG/DDPG/TD3, SAC, C51/QR-DQN, model-based (MBPO, PETS, world models), imitation/IRL, meta/hierarchical RL |
| S6 | Spinning Up, SAC https://spinningup.openai.com/en/latest/algorithms/sac.html | SAC target, tanh squashing, alpha, SAC vs TD3 |
| S7 | Devinterview RL questions https://github.com/Devinterview-io/reinforcement-learning-interview-questions | relevance only (model-based vs model-free, MC vs TD, replay) |

Every arXiv link added was checked against the arXiv API: 1906.08253 (MBPO), 1805.12114 (PETS), 1509.02971 (DDPG), 1802.09477 (TD3), 1801.01290 (SAC), 1707.06887 (C51), 1011.0686 (DAgger). incompleteideas.net does not serve HTTPS, so the S&B-derived items carry a `source` field but no `links` chip (the build requires https chips).

## Judge: existing items

| id | type | R | D | C | N | K | total | decision |
|---|---|---|---|---|---|---|---|---|
| rl-discounted-returns | code | 3 | 2 | 5 | 4 | 5 | 19 | keep |
| rl-policy-evaluation | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| rl-value-iteration | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| rl-policy-iteration | code | 4 | 3 | 5 | 3 | 5 | 20 | keep (twin of VI, different algorithm) |
| rl-td0-update | code | 3 | 2 | 5 | 2 | 5 | 17 | **remove**: N=2, same update loop as rl-q-learning-updates and the lambda=0 case of the new rl-td-lambda-traces |
| rl-q-learning-updates | code | 5 | 2 | 5 | 3 | 5 | 20 | keep |
| rl-sarsa-updates | code | 4 | 2 | 5 | 3 | 5 | 19 | keep (tests chosen so it differs from Q-learning) |
| rl-n-step-returns | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| rl-gae | code | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| rl-reinforce-softmax-grad | code | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| rl-ppo-clip-objective | code | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| rl-categorical-entropy | code | 3 | 2 | 5 | 3 | 5 | 18 | keep (cross-track note) |
| rl-eps-greedy-probs | code | 2 | 2 | 5 | 4 | 5 | 18 | keep |
| rl-ucb1-select | code | 4 | 2 | 5 | 4 | 5 | 20 | keep |
| rl-beta-posterior | code | 3 | 2 | 5 | 3 | 5 | 18 | keep |
| rl-puct-select | code | 4 | 3 | 5 | 4 | 5 | 21 | keep, relabelled |
| rl-bellman-equations | recall | 5 | 3 | 4 | 4 | 5 | 21 | keep |
| rl-vi-contraction | math | 5 | 4 | 4 | 4 | 5 | 22 | keep |
| rl-on-vs-off-policy | recall | 5 | 4 | 4 | 4 | 5 | 22 | keep |
| rl-double-q | recall | 5 | 4 | 4 | 4 | 5 | 22 | keep, relabelled |
| rl-dqn-stabilizers | recall | 5 | 3 | 4 | 4 | 5 | 21 | keep, relabelled |
| rl-pg-theorem | math | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| rl-actor-critic-advantage | math | 4 | 4 | 4 | 4 | 5 | 21 | keep |
| rl-gae-bias-variance | math | 5 | 5 | 4 | 3 | 5 | 22 | keep (derivation twin of rl-gae) |
| rl-trpo-natural-gradient | recall | 4 | 5 | 4 | 4 | 4 | 21 | keep |
| rl-invent-ppo-clip | intuition | 5 | 4 | 4 | 3 | 5 | 21 | keep |
| rl-ppo-failure-modes | recall | 5 | 4 | 3 | 4 | 4 | 20 | keep |
| rl-exploration-methods | recall | 4 | 3 | 4 | 4 | 5 | 20 | keep |
| rl-alphazero-muzero | recall | 4 | 4 | 4 | 4 | 4 | 20 | keep, relabelled |
| rl-offline-cql | intuition | 4 | 5 | 4 | 5 | 4 | 22 | keep, relabelled |
| rl-potential-shaping | math | 4 | 4 | 4 | 5 | 5 | 22 | keep, relabelled |
| rl-sparse-reward-curriculum | intuition | 4 | 4 | 3 | 4 | 4 | 19 | keep, relabelled |
| rl-puzzle-two-state-value | puzzle | 3 | 2 | 5 | 3 | 5 | 18 | keep |
| rl-puzzle-ppo-dead-gradient | puzzle | 4 | 2 | 5 | 3 | 5 | 19 | keep (quick-check twin of the PPO code item) |
| rl-puzzle-max-bias | puzzle | 4 | 3 | 5 | 3 | 5 | 20 | keep, relabelled |

Near-duplicate pairs kept on purpose (implementation vs derivation or quick check): rl-gae / rl-gae-bias-variance; rl-ppo-clip-objective / rl-invent-ppo-clip / rl-puzzle-ppo-dead-gradient; rl-double-q / rl-puzzle-max-bias; rl-value-iteration / rl-policy-iteration; rl-td-lambda-traces / rl-gae (both are gamma*lambda sums of TD errors, one online, one backward over a rollout); rl-lstd / rl-batch-td-vs-mc (same certainty-equivalence fixed point, different data and skill); rl-sac-squashed-gaussian / rl-continuous-control.

## Judge: web candidates (60 collected, 11 added)

"dup" = an existing item covers it (N <= 2, rejected by the gate). "xtrack" = another track owns it.

| # | candidate (restated) | source | R | D | C | N | K | total | verdict |
|---|---|---|---|---|---|---|---|---|---|
| C01 | Horizon / discount changes the optimal policy (inventory MDP) | S2 | 4 | 3 | 4 | 4 | 5 | 20 | merged into rl-reward-transformations |
| C02 | Reward hacking with a proxy reward (AI car never merges) | S2 | 4 | 3 | 3 | 2 | 4 | 16 | xtrack (interp: int-spec-gaming) |
| C03 | B^pi contraction, unique fixed point, monotonicity | S2 | 4 | 3 | 5 | 2 | 5 | 19 | dup rl-vi-contraction |
| C04 | Bellman-residual performance bounds | S2 | 4 | 4 | 4 | 2 | 5 | 19 | dup rl-vi-contraction |
| C05 | RiverSwim VI/PI; largest gamma that never swims | S2 | 3 | 3 | 4 | 2 | 5 | 17 | dup VI/PI code |
| C06 | Reward-to-go via causality | S3 | 5 | 3 | 5 | 1 | 5 | 19 | dup rl-pg-theorem |
| C07 | Discount on full trajectory vs reward-to-go | S3 | 3 | 3 | 4 | 2 | 4 | 16 | dup |
| C08 | State-dependent baseline is unbiased | S3 | 5 | 3 | 5 | 1 | 5 | 19 | dup |
| C09 | n-step advantage estimators | S3 | 4 | 3 | 5 | 1 | 5 | 18 | dup rl-n-step-returns |
| C10 | Finite-horizon GAE | S3 | 5 | 4 | 4 | 1 | 5 | 19 | dup rl-gae |
| C11 | Advantage normalization is biased (batch of 1 gives 0) | S3 | 3 | 2 | 4 | 3 | 5 | 17 | reject |
| C12 | BC vs DAgger experiment | S4 | 4 | 3 | 3 | 4 | 4 | 18 | implemented as C13 |
| C13 | BC compounding error eps*T^2 and DAgger O(eps*T) | S4, DAgger paper | 5 | 4 | 4 | 5 | 4 | 22 | **add** rl-imitation-dagger |
| C14 | DQN on Atari with replay, target net, double Q | S4 | 5 | 3 | 3 | 1 | 5 | 17 | dup |
| C15 | Actor-critic target-update vs gradient-step counts | S4 | 3 | 3 | 3 | 2 | 4 | 15 | reject |
| C16 | Compute returns backwards (Ex 3.8/3.9) | S1 | 3 | 1 | 5 | 1 | 5 | 15 | dup rl-discounted-returns |
| C17 | Constant added to all rewards: continuing vs episodic (Ex 3.15/3.16) | S1 | 4 | 4 | 4 | 5 | 5 | 22 | **add** rl-reward-transformations |
| C18 | +1 now vs +2 later: threshold gamma = 0.5 (Ex 3.22) | S1 | 4 | 3 | 5 | 3 | 5 | 20 | folded into C17 |
| C19 | v in terms of q and vice versa (Ex 3.12/3.13) | S1 | 3 | 1 | 5 | 1 | 5 | 15 | dup |
| C20 | Gridworld optimal value 24.4 symbolically (Ex 3.24) | S1 | 2 | 2 | 4 | 3 | 5 | 16 | reject |
| C21 | First-visit vs every-visit MC estimate (Ex 5.5) | S1 | 2 | 3 | 5 | 3 | 5 | 18 | reject |
| C22 | Ordinary vs weighted IS, infinite variance (ch. 5) | S1 | 5 | 4 | 5 | 4 | 5 | 23 | **add** rl-is-off-policy-eval |
| C23 | Per-decision IS / control variates (Ex 5.13, 7.6) | S1 | 3 | 4 | 4 | 3 | 4 | 18 | folded into C22 (per_decision output) |
| C24 | Batch TD vs batch MC on the same data (Example 6.4) | S1 | 4 | 4 | 5 | 5 | 5 | 23 | **add** rl-batch-td-vs-mc (own numbers) |
| C25 | Is greedy Q-learning the same as Sarsa? (Ex 6.12) | S1 | 3 | 4 | 4 | 2 | 4 | 17 | dup rl-on-vs-off-policy |
| C26 | Double Expected Sarsa updates (Ex 6.13) | S1 | 2 | 3 | 4 | 2 | 4 | 15 | dup |
| C27 | n-step error as a sum of TD errors (Ex 7.1) | S1 | 3 | 3 | 4 | 2 | 5 | 17 | dup rl-gae-bias-variance |
| C28 | Dyna-Q planning, Dyna-Q+ bonus (ch. 8) | S1, S7 | 5 | 4 | 4 | 5 | 4 | 22 | **add** rl-model-based-rl |
| C29 | Dyna in stochastic / changing environments (Ex 8.5) | S1 | 3 | 3 | 3 | 3 | 4 | 16 | folded into C28 |
| C30 | Semi-gradient TD fixed point, LSTD (ch. 9) | S1 | 4 | 4 | 5 | 5 | 5 | 23 | **add** rl-lstd |
| C31 | Baird's counterexample / deadly triad | S1 | 4 | 4 | 4 | 1 | 4 | 17 | dup rl-dqn-stabilizers |
| C32 | Eligibility traces, TD(lambda), lambda-return recursion (ch. 12) | S1 | 4 | 4 | 5 | 5 | 5 | 23 | **add** rl-td-lambda-traces |
| C33 | Offline TD(lambda) equals the lambda-return update (Ex 12.3-12.5) | S1 | 3 | 4 | 4 | 3 | 4 | 18 | folded into C32 answer |
| C34 | Short corridor: optimal policy is stochastic (Example 13.1) | S1 | 4 | 4 | 5 | 5 | 5 | 23 | **add** rl-short-corridor-stochastic |
| C35 | Linear-softmax eligibility vector (Ex 13.3) | S1 | 4 | 3 | 5 | 1 | 5 | 18 | dup rl-reinforce-softmax-grad |
| C36 | Gaussian-policy eligibility vector (Ex 13.4) | S1 | 4 | 3 | 5 | 3 | 5 | 20 | folded into rl-sac-squashed-gaussian |
| C37 | gamma^t factor in the discounted PG (Ex 13.2) | S1 | 3 | 3 | 4 | 2 | 5 | 17 | dup rl-pg-theorem |
| C38 | Model-based vs model-free: pros and cons | S7 | 5 | 3 | 4 | 5 | 4 | 21 | merged into C28 |
| C39 | SAC tanh-squashed Gaussian log-prob | S6 | 4 | 4 | 5 | 5 | 5 | 23 | **add** rl-sac-squashed-gaussian |
| C40 | SAC objective, alpha tuning, SAC vs TD3 | S6 | 4 | 4 | 4 | 5 | 4 | 21 | merged into rl-continuous-control |
| C41 | DPG theorem, DDPG, TD3's three tricks | S5 | 4 | 4 | 4 | 5 | 4 | 21 | **add** rl-continuous-control |
| C42 | C51 categorical projection | S5 | 3 | 4 | 5 | 5 | 4 | 21 | **add** rl-c51-projection |
| C43 | QR-DQN quantile-Huber loss | S5 | 3 | 4 | 4 | 3 | 4 | 18 | folded into C42 answer |
| C44 | Dueling heads / prioritized replay | S5 | 3 | 3 | 4 | 2 | 5 | 17 | dup rl-dqn-stabilizers |
| C45 | Rainbow ablations | S5 | 3 | 3 | 3 | 2 | 4 | 15 | reject |
| C46 | Hindsight experience replay | S5 | 4 | 3 | 4 | 2 | 4 | 17 | dup rl-sparse-reward-curriculum |
| C47 | MBPO short branched rollouts | S5 | 4 | 4 | 4 | 4 | 4 | 20 | merged into C28 |
| C48 | PETS ensembles + CEM MPC | S5 | 3 | 4 | 4 | 4 | 4 | 19 | merged into C28 |
| C49 | Meta-RL (RL^2, MAML) | S5 | 2 | 3 | 3 | 5 | 3 | 16 | reject |
| C50 | Hierarchical RL (options, FeUdal, HIRO) | S5 | 2 | 3 | 3 | 5 | 3 | 16 | reject |
| C51 | IMPALA V-trace | S5 | 3 | 4 | 4 | 3 | 4 | 18 | reject (V-trace named in rl-on-vs-off-policy and rl-is-off-policy-eval) |
| C52 | GAIL / max-entropy IRL | S5 | 3 | 4 | 3 | 5 | 3 | 18 | reject |
| C53 | Evolution strategies vs RL | S5 | 2 | 2 | 4 | 5 | 4 | 17 | reject |
| C54 | RND / ICM / count-based bonuses | S5 | 4 | 3 | 4 | 1 | 4 | 16 | dup rl-exploration-methods |
| C55 | Define agent, state, action, MDP | S7 | 3 | 1 | 4 | 1 | 5 | 14 | dup |
| C56 | Exploration vs exploitation | S7 | 4 | 2 | 3 | 1 | 5 | 15 | dup |
| C57 | MC vs TD | S7 | 5 | 3 | 4 | 2 | 5 | 19 | dup (sharpened version added as C24) |
| C58 | Why experience replay | S7 | 5 | 2 | 4 | 1 | 5 | 17 | dup |
| C59 | Constrained policy optimization | S5 | 2 | 4 | 3 | 5 | 3 | 17 | reject |
| C60 | Action-dependent baselines ("mirage") | S5 | 2 | 4 | 3 | 4 | 3 | 16 | reject |

## Removed items

| id | reason |
|---|---|
| rl-td0-update | Scored 17 with N=2: the same in-order update loop as rl-q-learning-updates (state values instead of action values), and exactly the lambda=0 case of the new rl-td-lambda-traces. |

## Merged items

| from | into | what moved |
|---|---|---|
| rl-td0-update | rl-td-lambda-traces | its visible test (the five-transition example, expected [0.19, 0.045, 0.5]) is now the lambda=0 test of the new item; the terminal-bootstrap and no-mutation checks carry over |
| C18, C01 | rl-reward-transformations | the gamma = 0.5 threshold and the finite-horizon non-stationarity point |
| C23, C33, C36, C43 | rl-is-off-policy-eval, rl-td-lambda-traces, rl-sac-squashed-gaussian, rl-c51-projection | per-decision IS, offline lambda-return equivalence, Gaussian-policy log-likelihood, QR-DQN |
| C38, C40, C47, C48 | rl-model-based-rl, rl-continuous-control | MB vs MF trade-off, SAC details, MBPO, PETS |

## Added items

| id | type | concept | source | score |
|---|---|---|---|---|
| rl-td-lambda-traces | code | TD learning | http://incompleteideas.net/book/RLbook2020.pdf | 23 |
| rl-is-off-policy-eval | code | Offline RL & imitation | http://incompleteideas.net/book/RLbook2020.pdf | 23 |
| rl-lstd | code | Value function approximation | http://incompleteideas.net/book/RLbook2020.pdf | 23 |
| rl-sac-squashed-gaussian | code | Continuous control | https://spinningup.openai.com/en/latest/algorithms/sac.html | 23 |
| rl-batch-td-vs-mc | puzzle | TD learning | http://incompleteideas.net/book/RLbook2020.pdf | 23 |
| rl-short-corridor-stochastic | puzzle | Policy gradients | http://incompleteideas.net/book/RLbook2020.pdf | 23 |
| rl-imitation-dagger | math | Offline RL & imitation | https://rail.eecs.berkeley.edu/deeprlcourse/ | 22 |
| rl-model-based-rl | recall | Planning & model-based RL | https://spinningup.openai.com/en/latest/spinningup/keypapers.html | 22 |
| rl-reward-transformations | recall | Reward design | http://incompleteideas.net/book/RLbook2020.pdf | 22 |
| rl-c51-projection | code | Value function approximation | https://spinningup.openai.com/en/latest/spinningup/keypapers.html | 21 |
| rl-continuous-control | recall | Continuous control | https://spinningup.openai.com/en/latest/algorithms/sac.html | 21 |

Puzzle answers were derived independently: batch TD V(A) = 1 + V(B) = 1.6 (my own episode counts, not the book's); the corridor optimum p = 2 - sqrt(2) from J(p) = -2(2-p)/(p(1-p)), checked by a dense grid search and a direct linear solve (J = -11.657).

**Code-item tests** (each has 2 visible and 3-4 hidden tests). Expected values come from independent computations:
- rl-td-lambda-traces: a non-recursive reference that recomputes every trace as an explicit sum of (gamma*lambda)^(t-k) over past visits, plus hand cases.
- rl-is-off-policy-eval: explicit per-episode loops, hand cases, an on-policy case (all estimators equal the MC mean) and a 20k-sample unbiasedness check against the analytic value 2.0.
- rl-lstd: explicit per-transition sums, a hand-solved chain, a certainty-equivalence model solve for one-hot features, and the projected-Bellman property X^T delta = 0.
- rl-sac-squashed-gaussian: the density of a = tanh(u) computed through arctanh and 1/(1-a^2) (change of variables in the other direction), and the analytic large-|u| value.
- rl-c51-projection: a triangular "hat kernel" reference, hand cases, mass and mean conservation.

**Planted bugs** (all caught):

| item | planted bug | failing tests |
|---|---|---|
| rl-td-lambda-traces | no trace reset at episode end | 2, 3 |
| | bootstraps through terminal | 1, 2, 4 |
| | replacing instead of accumulating traces | 2, 4 |
| | decay after increment | 0, 1, 2, 4, 5 |
| | mutates the input array | 5 |
| rl-is-off-policy-eval | inverted ratio b/pi | 0, 1, 2, 5 |
| | weighted IS normalized by n | 0, 1, 2 |
| | per-decision uses the full-episode ratio | 1, 2 |
| | no discounting | 1, 2, 3 |
| rl-lstd | transposed bootstrap term | 0, 2, 3, 4, 5 |
| | ignores dones | 1, 5 |
| | b built from next-state features | 0, 2, 3, 4, 5 |
| rl-sac-squashed-gaussian | no Jacobian correction | 1, 2, 3, 4 |
| | naive log(1 - tanh^2) (overflows at u=20) | 3, 4 |
| | epsilon hack log(1 - a^2 + 1e-6) | 0-4 |
| | missing -log_std | 2, 4 |
| rl-c51-projection | mass lost when b lands exactly on an atom | 2, 3, 4, 5 |
| | no clipping | 0, 2, 3, 4 |
| | gamma applied at terminal | 1, 5 |
| | swapped interpolation weights | 1, 3, 4, 5 |

## Edited kept items

| id | change |
|---|---|
| rl-double-q, rl-dqn-stabilizers, rl-puzzle-max-bias | concept "Value-based deep RL" -> "Value function approximation" (now also holds LSTD and C51) |
| rl-puct-select, rl-alphazero-muzero | concept "MCTS & planning" -> "Planning & model-based RL" |
| rl-offline-cql | concept -> "Offline RL & imitation" |
| rl-potential-shaping, rl-sparse-reward-curriculum | concept -> "Reward design" |

Ids, wording and answers of kept items are unchanged. Fact checks of kept items found no errors (e.g. Nature DQN replay 1M / target period 10k, greedy-policy bound 2*gamma*eps/(1-gamma), the entropy gradient -p(log p + H), E[max of two N(0,1)] = 1/sqrt(pi)).

## Concepts that were missing (now filled)

- **Eligibility traces / TD(lambda)**: only GAE existed. Now rl-td-lambda-traces.
- **Off-policy evaluation by importance sampling**: mentioned in prose only. Now rl-is-off-policy-eval (ordinary, weighted, per-decision).
- **Linear function approximation / TD fixed point**: none. Now rl-lstd, plus rl-batch-td-vs-mc for the batch TD vs MC classic.
- **Model-based RL**: only MuZero. Now rl-model-based-rl (Dyna, MBPO, PETS, Dreamer).
- **Continuous control (DPG/DDPG/TD3/SAC)**: only a TD3 sentence. Now rl-continuous-control and rl-sac-squashed-gaussian.
- **Distributional RL**: none. Now rl-c51-projection.
- **Imitation learning**: none. Now rl-imitation-dagger.
- **Stochastic optimal policies under aliasing** and **reward/discount invariances**: rl-short-corridor-stochastic, rl-reward-transformations.
- Not added: meta-RL, hierarchical RL, IRL/GAIL, ES (all <= 18).

## Cross-track duplicates

- **probability**: rl-categorical-entropy overlaps prob-entropy-ce-kl (entropy from logits). probability owns entropy basics; the rl item is policy-specific (masked actions, entropy bonus), N=3, kept.
- **posttraining**: the LLM paragraphs of rl-ppo-failure-modes (clip-higher, loss aggregation) and rl-gae (the DeepSeek-R1 lambda comparison) overlap post-grpo-vs-ppo and post-grpo-normalization-biases; rl-sparse-reward-curriculum's p(1-p) signal overlaps post-puzzle-grpo-signal. posttraining owns GRPO/RLHF; the rl items own the PPO math, so both stay, but the posttraining pass should not add more PPO-mechanics items.
- **interp**: candidate C02 (reward hacking with a proxy reward) belongs to int-spec-gaming.

## Protocol notes

- S&B exercises were the best source (6 of 11 additions); course homeworks were mostly experiment-driven and already covered.
- incompleteideas.net has no HTTPS, so its items cannot carry link chips.
- LaTeX through a Python heredoc turned `\a` into a BEL character once; use the Edit tool for any text with backslashes.
