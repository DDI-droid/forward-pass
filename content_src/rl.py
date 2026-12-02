# Reinforcement Learning track (id prefix rl-).
# Expected values in tests were computed with independent reference code (brute-force policy
# enumeration, direct double sums, finite differences), not with the solutions below.

MDP_SETUP = '''
import numpy as np

def make_random_mdp(nS, nA, seed):
    """Random MDP: P[s, a, s'] rows sum to 1, R[s, a] in [-1, 1] rounded to 2 decimals."""
    rng = np.random.default_rng(seed)
    P = rng.random((nS, nA, nS)) ** 3
    P = P / P.sum(axis=2, keepdims=True)
    R = np.round(rng.uniform(-1, 1, size=(nS, nA)), 2)
    return P, R

# Two-state MDP. Action 0 goes to state 0, action 1 goes to state 1 (deterministic).
# Rewards: R[0] = [0, 1], R[1] = [0, 2].
P_TWO = np.array([[[1., 0.], [0., 1.]], [[1., 0.], [0., 1.]]])
R_TWO = np.array([[0., 1.], [0., 2.]])
'''

MDP_DESC = r"""Conventions: `P` has shape `(nS, nA, nS)` with `P[s, a, s2]` = probability of moving to `s2`; `R` has shape `(nS, nA)` = expected immediate reward. The tests use a helper `make_random_mdp(nS, nA, seed)` and a two-state MDP `P_TWO, R_TWO` (action 0 moves to state 0, action 1 moves to state 1, `R_TWO = [[0, 1], [0, 2]]`)."""

ITEMS = [
    # ------------------------------------------------------------------ code
    {
        "id": "rl-discounted-returns",
        "type": "code",
        "track": "rl",
        "concept": "MDPs & Bellman",
        "title": "Discounted returns with episode boundaries",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `discounted_returns(rewards, gamma, dones=None)`.

- `rewards`: list or 1-D array of length `T`.
- `dones`: optional length-`T` array of 0/1. `dones[t] = 1` means the episode **ended after** step `t`, so nothing after `t` may leak into `G_t`. `None` means one episode.
- The last step never bootstraps: treat the buffer as ending at `T`.

Return a float array `G` of length `T` with
$$G_t = r_t + \gamma (1 - d_t)\, G_{t+1}, \qquad G_{T} = 0.$$

**Example**
```
discounted_returns([1, 1, 1], 0.9)                     -> [2.71, 1.9, 1.0]
discounted_returns([1, 2, 3, 4], 0.5, [0, 1, 0, 0])    -> [2.0, 2.0, 5.0, 4.0]
```
Constraints: `0 <= gamma <= 1`, `T` up to 10^5 (one backward pass, $O(T)$).""",
        "starter": "def discounted_returns(rewards, gamma, dones=None):\n    import numpy as np\n    pass\n",
        "solution": """def discounted_returns(rewards, gamma, dones=None):
    import numpy as np
    r = np.asarray(rewards, dtype=float)
    T = len(r)
    d = np.zeros(T) if dones is None else np.asarray(dones, dtype=float)
    G = np.zeros(T)
    running = 0.0
    for t in range(T - 1, -1, -1):
        running = r[t] + gamma * (1.0 - d[t]) * running
        G[t] = running
    return G
""",
        "tests": [
            {"call": "discounted_returns([1, 1, 1], 0.9)", "expect": "np.array([2.71, 1.9, 1.0])"},
            {"call": "discounted_returns([1, 2, 3, 4], 0.5, [0, 1, 0, 0])", "expect": "np.array([2.0, 2.0, 5.0, 4.0])"},
            {"call": "discounted_returns([0.5, -1, 2, 0, 3], 0.99, [0, 0, 1, 0, 0])", "expect": "np.array([1.4702, 0.98, 2.0, 2.97, 3.0])", "hidden": True},
            {"call": "discounted_returns([3., 1., 4.], 0.0)", "expect": "np.array([3., 1., 4.])", "hidden": True},
            {"call": "discounted_returns([1., 2., 3.], 1.0)", "expect": "np.array([6., 5., 3.])", "hidden": True},
            {"call": "len(discounted_returns([], 0.9))", "expect": "0", "hidden": True},
        ],
        "answer": r"""Single backward pass carrying a running return that is multiplied by $\gamma(1-d_t)$, so it resets at episode boundaries. $O(T)$ time, $O(T)$ output.

Pitfalls: the forward double loop is $O(T^2)$; forgetting the done mask leaks rewards from the next episode into the previous one (a common bug when rollouts from vectorized envs are concatenated); for truncated (time-limit) episodes you should **bootstrap** with $\gamma V(s_T)$ instead of 0, which is a different flag from `done`.""",
    },
    {
        "id": "rl-policy-evaluation",
        "type": "code",
        "track": "rl",
        "concept": "Dynamic programming",
        "title": "Policy evaluation on a tabular MDP",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `policy_evaluation(P, R, pi, gamma)` returning $V^\pi$ as a float array of shape `(nS,)`.

""" + MDP_DESC + r"""

`pi` has shape `(nS, nA)` with `pi[s, a]` = probability of action `a` in `s`. $V^\pi$ is the unique solution of
$$V(s) = \sum_a \pi(a|s)\Big[R(s,a) + \gamma \sum_{s'} P(s'|s,a) V(s')\Big].$$
Either iterate to convergence (max change < 1e-12) or solve the linear system. Answers must be accurate to 1e-6.

**Example**: uniform policy on the two-state MDP with `gamma = 0.9` gives `[7.25, 7.75]`.

Constraints: `nS, nA <= 50`, `0 <= gamma < 1`.""",
        "setup": MDP_SETUP,
        "starter": "def policy_evaluation(P, R, pi, gamma):\n    import numpy as np\n    pass\n",
        "solution": """def policy_evaluation(P, R, pi, gamma):
    import numpy as np
    P = np.asarray(P, dtype=float); R = np.asarray(R, dtype=float); pi = np.asarray(pi, dtype=float)
    nS = R.shape[0]
    P_pi = np.einsum('sa,sat->st', pi, P)
    R_pi = (pi * R).sum(axis=1)
    return np.linalg.solve(np.eye(nS) - gamma * P_pi, R_pi)
""",
        "tests": [
            {"call": "policy_evaluation(P_TWO, R_TWO, np.full((2, 2), 0.5), 0.9)", "expect": "np.array([7.25, 7.75])"},
            {"call": "policy_evaluation(P_TWO, R_TWO, np.array([[0., 1.], [0., 1.]]), 0.9)", "expect": "np.array([19., 20.])"},
            {"call": "policy_evaluation(*make_random_mdp(4, 3, 7), np.array([[0.2, 0.5, 0.3], [1, 0, 0], [0, 0, 1], [1/3, 1/3, 1/3]]), 0.95)",
             "expect": "np.array([10.5349753233, 10.742698638, 11.7754471597, 10.8235633897])", "tol": 1e-6, "hidden": True},
            {"call": "policy_evaluation(P_TWO, R_TWO, np.array([[1., 0.], [1., 0.]]), 0.5)", "expect": "np.array([0., 0.])", "hidden": True},
        ],
        "answer": r"""In matrix form $V^\pi = R_\pi + \gamma P_\pi V^\pi$ with $P_\pi[s,s'] = \sum_a \pi(a|s)P(s'|s,a)$ and $R_\pi[s] = \sum_a \pi(a|s)R(s,a)$, so $V^\pi = (I-\gamma P_\pi)^{-1}R_\pi$. The inverse exists because $P_\pi$ is stochastic, so $\gamma P_\pi$ has spectral radius $\le\gamma<1$.

Cost: direct solve $O(nS^3)$; iterative evaluation is $O(nS^2 nA)$ per sweep and needs about $\log(1/\epsilon)/(1-\gamma)$ sweeps because $T^\pi$ is a $\gamma$-contraction. Use `einsum` to build $P_\pi$, and do not loop in Python over $(s,a,s')$.""",
    },
    {
        "id": "rl-value-iteration",
        "type": "code",
        "track": "rl",
        "concept": "Dynamic programming",
        "title": "Value iteration with a greedy policy",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `value_iteration(P, R, gamma, tol=1e-10)` returning a tuple `(V, policy)`.

""" + MDP_DESC + r"""

- Repeat $V \leftarrow \max_a \big[R(s,a) + \gamma \sum_{s'}P(s'|s,a)V(s')\big]$ starting from $V=0$ until $\|V_{new}-V\|_\infty < $ `tol`.
- `policy` is an int array of shape `(nS,)`: greedy w.r.t. $Q = R + \gamma P V$ of the final `V`. **Tie rule:** choose the smallest action index whose Q is within `1e-8` of the row max.

**Example**
```
value_iteration(P_TWO, R_TWO, 0.9)  ->  (array([19., 20.]), array([1, 1]))
```
Constraints: `nS, nA <= 50`, `0 <= gamma <= 0.99`. Values must be accurate to 1e-6.""",
        "setup": MDP_SETUP,
        "starter": "def value_iteration(P, R, gamma, tol=1e-10):\n    import numpy as np\n    pass\n",
        "solution": """def value_iteration(P, R, gamma, tol=1e-10):
    import numpy as np
    P = np.asarray(P, dtype=float); R = np.asarray(R, dtype=float)
    V = np.zeros(R.shape[0])
    while True:
        Q = R + gamma * (P @ V)
        V_new = Q.max(axis=1)
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new
            break
        V = V_new
    Q = R + gamma * (P @ V)
    policy = np.argmax(Q >= Q.max(axis=1, keepdims=True) - 1e-8, axis=1)
    return V, policy
""",
        "tests": [
            {"call": "value_iteration(P_TWO, R_TWO, 0.9)", "expect": "[np.array([19., 20.]), np.array([1, 1])]"},
            {"call": "value_iteration(np.ones((1, 2, 1)), np.array([[1., 1.]]), 0.5)", "expect": "[np.array([2.]), np.array([0])]"},
            {"call": "value_iteration(*make_random_mdp(4, 3, 7), 0.95)",
             "expect": "[np.array([12.548513477, 12.1281437792, 12.5447750806, 12.7875542405]), np.array([1, 0, 2, 1])]", "hidden": True},
            {"call": "value_iteration(*make_random_mdp(3, 4, 11), 0.99)",
             "expect": "[np.array([39.3810502176, 38.343500451, 38.9721972226]), np.array([2, 2, 0])]", "tol": 1e-6, "hidden": True},
            {"call": "value_iteration(np.concatenate([P_TWO, P_TWO[:, 1:2]], axis=1), np.concatenate([R_TWO, R_TWO[:, 1:2]], axis=1), 0.9)",
             "expect": "[np.array([19., 20.]), np.array([1, 1])]", "hidden": True},
        ],
        "answer": r"""Each sweep applies the Bellman optimality operator $T$, a $\gamma$-contraction in sup-norm, so $V_k\to V^*$ geometrically. `P @ V` computes $\sum_{s'}P(s'|s,a)V(s')$ for all $(s,a)$ at once: $O(nS^2 nA)$ per sweep.

Error control: $\|V_{k+1}-V^*\|_\infty \le \frac{\gamma}{1-\gamma}\|V_{k+1}-V_k\|_\infty$, so with $\gamma=0.99$ a stopping tolerance of 1e-10 still leaves error around 1e-8. A greedy policy from an $\epsilon$-accurate $V$ is $\frac{2\gamma\epsilon}{1-\gamma}$-optimal.

Tie handling: `argmax` over a boolean mask returns the first `True`, which implements the lowest-index-within-tolerance rule. A plain `argmax(Q)` can flip on floating-point noise between equal actions.""",
    },
    {
        "id": "rl-policy-iteration",
        "type": "code",
        "track": "rl",
        "concept": "Dynamic programming",
        "title": "Policy iteration",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `policy_iteration(P, R, gamma)` returning `(V, policy)` for the optimal policy.

""" + MDP_DESC + r"""

1. Start from the deterministic policy that takes action 0 everywhere.
2. **Evaluate** it exactly (solve the linear system).
3. **Improve**: greedy w.r.t. $Q = R + \gamma P V$, tie rule = smallest action index whose Q is within `1e-9` of the row max.
4. Stop when the policy does not change; return its value and the policy (int array).

**Example**
```
policy_iteration(P_TWO, R_TWO, 0.9)  ->  (array([19., 20.]), array([1, 1]))
```
Constraints: `nS, nA <= 50`, `0 <= gamma < 1`.""",
        "setup": MDP_SETUP,
        "starter": "def policy_iteration(P, R, gamma):\n    import numpy as np\n    pass\n",
        "solution": """def policy_iteration(P, R, gamma):
    import numpy as np
    P = np.asarray(P, dtype=float); R = np.asarray(R, dtype=float)
    nS, nA = R.shape
    pol = np.zeros(nS, dtype=int)
    idx = np.arange(nS)
    for _ in range(10000):
        V = np.linalg.solve(np.eye(nS) - gamma * P[idx, pol], R[idx, pol])
        Q = R + gamma * (P @ V)
        new = np.argmax(Q >= Q.max(axis=1, keepdims=True) - 1e-9, axis=1)
        if np.array_equal(new, pol):
            break
        pol = new
    return V, pol
""",
        "tests": [
            {"call": "policy_iteration(P_TWO, R_TWO, 0.9)", "expect": "[np.array([19., 20.]), np.array([1, 1])]"},
            {"call": "policy_iteration(np.ones((1, 2, 1)), np.array([[1., 1.]]), 0.5)", "expect": "[np.array([2.]), np.array([0])]"},
            {"call": "policy_iteration(*make_random_mdp(4, 3, 7), 0.95)",
             "expect": "[np.array([12.548513477, 12.1281437792, 12.5447750806, 12.7875542405]), np.array([1, 0, 2, 1])]", "hidden": True},
            {"call": "policy_iteration(*make_random_mdp(5, 2, 3), 0.9)",
             "expect": "[np.array([2.8642455852, 3.033019438, 3.415980382, 2.7496660156, 2.8888059225]), np.array([0, 0, 0, 0, 0])]", "hidden": True},
            {"call": "policy_iteration(*make_random_mdp(3, 4, 11), 0.99)",
             "expect": "[np.array([39.3810502176, 38.343500451, 38.9721972226]), np.array([2, 2, 0])]", "hidden": True},
        ],
        "answer": r"""Evaluation: $V^{\pi} = (I-\gamma P_\pi)^{-1}R_\pi$ where `P[idx, pol]` picks the chosen action's transition row for each state. Improvement: the policy improvement theorem gives $V^{\pi'}\ge V^\pi$ pointwise, with strict improvement somewhere unless $\pi$ is already optimal. There are finitely many deterministic policies, so it terminates, usually in a handful of iterations; each costs $O(nS^3 + nS^2 nA)$.

Ties: the greedy policy is a deterministic function of $V$. If the policy changes but its value does not, the next greedy step returns the same policy and the loop stops, so a consistent tie rule (lowest index within tolerance) prevents cycling between equally good policies. Comparing with exact equality instead can oscillate on floating-point noise.

VI vs PI: PI takes few expensive iterations, VI many cheap ones; modified PI (k evaluation sweeps) sits in between.""",
    },
    {
        "id": "rl-td0-update",
        "type": "code",
        "track": "rl",
        "concept": "TD learning",
        "title": "TD(0) prediction updates",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `td0(V, transitions, alpha, gamma)`.

- `V`: float array `(nS,)` of initial state values. **Do not modify it in place**; return a new array.
- `transitions`: list of `(s, r, s_next, done)` processed **in order**.
- Update: $V(s) \leftarrow V(s) + \alpha\big[r + \gamma (1-\text{done}) V(s') - V(s)\big]$.

**Example**
```
td0(np.zeros(3), [(0, 1.0, 1, False), (1, 0.0, 2, False), (2, 5.0, 0, True),
                  (0, 1.0, 1, False), (1, 0.0, 2, False)], 0.1, 0.9)
-> [0.19, 0.045, 0.5]
```""",
        "starter": "def td0(V, transitions, alpha, gamma):\n    import numpy as np\n    pass\n",
        "solution": """def td0(V, transitions, alpha, gamma):
    import numpy as np
    V = np.array(V, dtype=float, copy=True)
    for s, r, s2, done in transitions:
        target = r + (0.0 if done else gamma * V[s2])
        V[s] += alpha * (target - V[s])
    return V
""",
        "tests": [
            {"call": "td0(np.zeros(3), [(0, 1.0, 1, False), (1, 0.0, 2, False), (2, 5.0, 0, True), (0, 1.0, 1, False), (1, 0.0, 2, False)], 0.1, 0.9)",
             "expect": "np.array([0.19, 0.045, 0.5])"},
            {"call": "td0(np.array([1., 2.]), [(0, 0.0, 1, False)], 1.0, 0.5)", "expect": "np.array([1., 2.])"},
            {"call": "(lambda V0: [td0(V0, [(0, 1.0, 1, False)], 0.5, 0.9), V0])(np.zeros(2))",
             "expect": "[np.array([0.5, 0.]), np.zeros(2)]", "hidden": True},
            {"call": "td0(np.array([0., 10.]), [(1, 1.0, 1, True), (0, 0.0, 1, False)], 0.5, 1.0)", "expect": "np.array([2.75, 5.5])", "hidden": True},
        ],
        "answer": r"""TD(0) bootstraps from the current estimate of the next state: the target $r+\gamma V(s')$ has low variance (one reward) but is biased while $V$ is wrong. With Robbins-Monro step sizes and a fixed policy it converges to $V^\pi$ in the tabular case. Order matters: later updates see earlier ones, so the result is not a batch average. Terminal transitions must not bootstrap. Copy the input; in-place mutation is a classic source of aliasing bugs when the caller keeps a reference to the old table. $O(1)$ per transition.""",
    },
    {
        "id": "rl-q-learning-updates",
        "type": "code",
        "track": "rl",
        "concept": "TD learning",
        "title": "Tabular Q-learning updates",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `q_learning(Q, transitions, alpha, gamma)`.

- `Q`: float array `(nS, nA)`. Return a **new** array; do not mutate the input.
- `transitions`: list of `(s, a, r, s_next, done)`, processed in order.
- Update: $Q(s,a) \leftarrow Q(s,a) + \alpha\big[r + \gamma(1-\text{done})\max_{a'}Q(s',a') - Q(s,a)\big]$.

**Example**
```
q_learning(np.zeros((2, 2)), [(0, 1, 1.0, 1, False), (1, 0, 0.0, 0, False), (0, 1, 1.0, 1, True)], 0.5, 0.9)
-> [[0., 0.75], [0.225, 0.]]
```""",
        "starter": "def q_learning(Q, transitions, alpha, gamma):\n    import numpy as np\n    pass\n",
        "solution": """def q_learning(Q, transitions, alpha, gamma):
    import numpy as np
    Q = np.array(Q, dtype=float, copy=True)
    for s, a, r, s2, done in transitions:
        target = r + (0.0 if done else gamma * Q[s2].max())
        Q[s, a] += alpha * (target - Q[s, a])
    return Q
""",
        "tests": [
            {"call": "q_learning(np.zeros((2, 2)), [(0, 1, 1.0, 1, False), (1, 0, 0.0, 0, False), (0, 1, 1.0, 1, True)], 0.5, 0.9)",
             "expect": "np.array([[0., 0.75], [0.225, 0.]])"},
            {"call": "q_learning(np.zeros((3, 2)), [(0, 1, 1.0, 1, False), (1, 0, -0.5, 2, False), (2, 1, 2.0, 0, True), (0, 0, 0.0, 0, False), (0, 1, 1.0, 1, False), (1, 1, 0.0, 2, False)], 0.5, 0.9)",
             "expect": "np.array([[0.225, 0.75], [-0.25, 0.45], [0., 1.]])"},
            {"call": "q_learning(np.zeros((3, 2)), [(0, 1, 1.0, 1, False), (1, 0, -0.5, 2, False), (2, 1, 2.0, 0, True), (0, 0, 0.0, 0, False), (0, 1, 1.0, 1, False), (1, 1, 0.0, 0, False), (2, 0, 1.0, 1, False)], 0.5, 0.9)",
             "expect": "np.array([[0.225, 0.75], [-0.25, 0.3375], [0.651875, 1.]])", "hidden": True},
            {"call": "(lambda Q0: [q_learning(Q0, [(0, 0, 1.0, 0, True)], 1.0, 0.9), Q0])(np.zeros((1, 1)))",
             "expect": "[np.array([[1.]]), np.zeros((1, 1))]", "hidden": True},
        ],
        "answer": r"""The target uses $\max_{a'}Q(s',a')$, so it evaluates the greedy policy no matter which action the behavior policy takes next: this is what makes Q-learning off-policy and lets it learn $Q^*$ from exploratory data (tabular convergence needs every $(s,a)$ visited infinitely often plus Robbins-Monro steps). Done transitions must not bootstrap. The max over noisy estimates is biased upward (maximization bias), which motivates Double Q-learning. $O(nA)$ per update.""",
    },
    {
        "id": "rl-sarsa-updates",
        "type": "code",
        "track": "rl",
        "concept": "TD learning",
        "title": "SARSA updates (on-policy TD control)",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `sarsa(Q, transitions, alpha, gamma)`.

- `Q`: float array `(nS, nA)`. Return a **new** array.
- `transitions`: list of `(s, a, r, s_next, a_next, done)` in order; `a_next` is the action the behavior policy **actually took** in `s_next`.
- Update: $Q(s,a) \leftarrow Q(s,a) + \alpha\big[r + \gamma(1-\text{done})\,Q(s',a') - Q(s,a)\big]$.

**Example**
```
sarsa(np.zeros((2, 2)), [(0, 1, 1.0, 1, 0, False), (1, 0, 0.0, 0, 0, False)], 0.5, 0.9)
-> [[0., 0.5], [0., 0.]]      # second update bootstraps from Q[0, 0] = 0, not max Q[0] = 0.5
```""",
        "starter": "def sarsa(Q, transitions, alpha, gamma):\n    import numpy as np\n    pass\n",
        "solution": """def sarsa(Q, transitions, alpha, gamma):
    import numpy as np
    Q = np.array(Q, dtype=float, copy=True)
    for s, a, r, s2, a2, done in transitions:
        target = r + (0.0 if done else gamma * Q[s2, a2])
        Q[s, a] += alpha * (target - Q[s, a])
    return Q
""",
        "tests": [
            {"call": "sarsa(np.zeros((2, 2)), [(0, 1, 1.0, 1, 0, False), (1, 0, 0.0, 0, 0, False)], 0.5, 0.9)",
             "expect": "np.array([[0., 0.5], [0., 0.]])"},
            {"call": "sarsa(np.zeros((3, 2)), [(0, 1, 1.0, 1, 0, False), (1, 0, -0.5, 2, 1, False), (2, 1, 2.0, 0, 0, True), (0, 0, 0.0, 0, 1, False), (0, 1, 1.0, 1, 1, False), (1, 1, 0.0, 0, 0, False), (2, 0, 1.0, 1, 0, False)], 0.5, 0.9)",
             "expect": "np.array([[0.225, 0.75], [-0.25, 0.10125], [0.3875, 1.]])"},
            {"call": "sarsa(np.array([[0., 4.], [2., 8.]]), [(0, 0, 1.0, 1, 0, False)], 1.0, 0.5)", "expect": "np.array([[2., 4.], [2., 8.]])", "hidden": True},
            {"call": "(lambda Q0: [sarsa(Q0, [(0, 0, 1.0, 0, 0, True)], 1.0, 0.9), Q0])(np.zeros((1, 1)))",
             "expect": "[np.array([[1.]]), np.zeros((1, 1))]", "hidden": True},
        ],
        "answer": r"""SARSA bootstraps from the action the behavior policy actually takes, so it estimates $Q^\pi$ of the (e.g. $\epsilon$-greedy) policy it follows. That makes it on-policy. It converges to $Q^*$ only if exploration decays (GLIE). On the same data, Q-learning would use $\max_{a'}Q(s',a')$ instead. The second visible test is chosen so the two differ.

Cliff walking: SARSA learns the safer path because its targets include the cost of its own exploratory slips; Q-learning learns the optimal cliff-edge path but falls off more during training. Expected SARSA replaces $Q(s',a')$ with $\sum_{a'}\pi(a'|s')Q(s',a')$: lower variance, and with a greedy target policy it reduces to Q-learning.""",
    },
    {
        "id": "rl-n-step-returns",
        "type": "code",
        "track": "rl",
        "concept": "TD learning",
        "title": "n-step bootstrapped returns",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `n_step_returns(rewards, values, gamma, n, last_value=0.0)`.

- `rewards[t]`, `values[t]` = $V(s_t)$ for $t = 0..T-1$ (one trajectory of length `T`).
- `last_value` = $V(s_T)$, the value of the state after the last step (0 if the episode terminated; nonzero if the rollout was truncated).
- With $m = \min(n, T-t)$ and $V(s_T) = $ `last_value`:
$$G^{(n)}_t = \sum_{k=0}^{m-1}\gamma^k r_{t+k} + \gamma^{m} V(s_{t+m}).$$

Return a float array of length `T`.

**Example**
```
n_step_returns([1, 0, 2, 0, 1], [0.5, 1, 1.5, 0, 2], 0.9, 2)  ->  [2.215, 1.8, 3.62, 0.9, 1.0]
```
`n = 1` gives TD(0) targets; `n >= T` with `last_value = 0` gives Monte Carlo returns.""",
        "starter": "def n_step_returns(rewards, values, gamma, n, last_value=0.0):\n    import numpy as np\n    pass\n",
        "solution": """def n_step_returns(rewards, values, gamma, n, last_value=0.0):
    import numpy as np
    r = np.asarray(rewards, dtype=float)
    v = np.append(np.asarray(values, dtype=float), float(last_value))
    T = len(r)
    out = np.zeros(T)
    for t in range(T):
        m = min(n, T - t)
        disc = gamma ** np.arange(m)
        out[t] = (disc * r[t:t + m]).sum() + gamma ** m * v[t + m]
    return out
""",
        "tests": [
            {"call": "n_step_returns([1, 0, 2, 0, 1], [0.5, 1, 1.5, 0, 2], 0.9, 2)", "expect": "np.array([2.215, 1.8, 3.62, 0.9, 1.0])"},
            {"call": "n_step_returns([1, 0, 2], [0.5, 1, 1.5], 0.9, 2, last_value=4.0)", "expect": "np.array([2.215, 5.04, 5.6])"},
            {"call": "n_step_returns([1, 0, 2, 0, 1], [0.5, 1, 1.5, 0, 2], 0.9, 10)", "expect": "np.array([3.2761, 2.529, 2.81, 0.9, 1.0])", "hidden": True},
            {"call": "n_step_returns([1, 0, 2, 0, 1], [0.5, 1, 1.5, 0, 2], 0.9, 1)", "expect": "np.array([1.9, 1.35, 2.0, 1.8, 1.0])", "hidden": True},
        ],
        "answer": r"""Pad `values` with $V(s_T)$ so every index $t+m$ is valid, then truncate the reward sum at the end of the trajectory. A terminal state bootstraps with 0 and a truncated rollout with the critic's estimate. Conflating the two biases value targets on time-limited environments.

Bias-variance: larger $n$ uses more real rewards (less dependence on a wrong $V$, more variance); $n=1$ is TD(0), $n\to\infty$ is Monte Carlo. A2C/A3C use n-step targets; the $\lambda$-return / GAE averages all $n$ with weights $(1-\lambda)\lambda^{n-1}$. This direct form is $O(Tn)$; a sliding window makes it $O(T)$.""",
    },
    {
        "id": "rl-gae",
        "type": "code",
        "track": "rl",
        "concept": "Actor-critic & GAE",
        "title": "Generalized Advantage Estimation",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `gae(rewards, values, dones, gamma, lam)` returning `(advantages, returns)`.

- `rewards`, `dones`: length `T`. `dones[t] = 1` means the episode ended after step `t` (so $s_{t+1}$ is terminal and nothing flows backward across it).
- `values`: length `T + 1`; `values[t]` $= V(s_t)$ and `values[T]` is the bootstrap value of the state after the last step.
- $\delta_t = r_t + \gamma(1-d_t)V(s_{t+1}) - V(s_t)$, $\;\hat A_t = \delta_t + \gamma\lambda(1-d_t)\hat A_{t+1}$, $\;\hat A_T = 0$.
- `returns = advantages + values[:T]` (the $\lambda$-return used as the value target).

**Example**
```
gae([1., 0., 0., 1., 0.5], [0.5, 0.4, 0.3, 0.6, 0.2, 0.7], [0, 0, 1, 0, 0], 0.9, 1.0)
-> advantages [0.5, -0.4, -0.3, 1.417, 0.93], returns [1.0, 0.0, 0.0, 2.017, 1.13]
```""",
        "starter": "def gae(rewards, values, dones, gamma, lam):\n    import numpy as np\n    pass\n",
        "solution": """def gae(rewards, values, dones, gamma, lam):
    import numpy as np
    r = np.asarray(rewards, dtype=float)
    v = np.asarray(values, dtype=float)
    d = np.asarray(dones, dtype=float)
    T = len(r)
    adv = np.zeros(T)
    last = 0.0
    for t in range(T - 1, -1, -1):
        nonterm = 1.0 - d[t]
        delta = r[t] + gamma * v[t + 1] * nonterm - v[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + v[:T]
""",
        "tests": [
            {"call": "gae([1., 0., 0., 1., 0.5], [0.5, 0.4, 0.3, 0.6, 0.2, 0.7], [0, 0, 1, 0, 0], 0.9, 1.0)",
             "expect": "[np.array([0.5, -0.4, -0.3, 1.417, 0.93]), np.array([1.0, 0.0, 0.0, 2.017, 1.13])]"},
            {"call": "gae([1., 0., 0., 1., 0.5], [0.5, 0.4, 0.3, 0.6, 0.2, 0.7], [0, 0, 1, 0, 0], 0.9, 0.0)",
             "expect": "[np.array([0.86, -0.13, -0.3, 0.58, 0.93]), np.array([1.36, 0.27, 0.0, 1.18, 1.13])]"},
            {"call": "gae([1., 0., 0., 1., 0.5], [0.5, 0.4, 0.3, 0.6, 0.2, 0.7], [0, 0, 1, 0, 0], 0.99, 0.95)",
             "expect": "[np.array([0.533766425, -0.38515, -0.3, 1.5319165, 0.993]), np.array([1.033766425, 0.01485, 0.0, 2.1319165, 1.193])]", "hidden": True},
            {"call": "gae([0., 0., 1.], [0., 0., 0., 0.], [0, 0, 1], 1.0, 1.0)", "expect": "[np.array([1., 1., 1.]), np.array([1., 1., 1.])]", "hidden": True},
            {"call": "gae([2.], [1., 5.], [1], 0.9, 0.95)", "expect": "[np.array([1.]), np.array([2.])]", "hidden": True},
        ],
        "answer": r"""Backward recursion, $O(T)$. $\hat A_t = \sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l}$ truncated at episode ends. $\lambda=0$ gives the one-step TD error (low variance, biased by critic error); $\lambda=1$ gives the discounted return minus $V(s_t)$ (unbiased for any baseline, high variance).

Pitfalls: (1) the done mask must multiply **both** the bootstrap $V(s_{t+1})$ and the recursion term, or advantages leak across episodes; (2) truncation by time limit is not termination: bootstrap there; (3) the value target is `adv + V`, computed **before** advantage normalization; (4) normalize advantages per batch for the policy loss only. In LLM RLHF with a terminal-only reward, $\gamma=1$ is standard and $\lambda=1$ is often better than 0.95 because the critic is poor. The DeepSeek-R1 paper reports PPO with $\lambda=0.95$ well below GRPO, and close to it at $\lambda=1$.""",
        "links": [{"label": "GAE paper (arXiv 1506.02438)", "url": "https://arxiv.org/abs/1506.02438"}],
    },
    {
        "id": "rl-reinforce-softmax-grad",
        "type": "code",
        "track": "rl",
        "concept": "Policy gradients",
        "title": "REINFORCE gradient for a linear-softmax policy",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""A linear-softmax policy has $\pi(a\mid x) = \mathrm{softmax}(x^\top W)_a$ with `W` of shape `(d, nA)`.

Implement `reinforce_grad(X, actions, returns, W, baseline=0.0)` that returns the **analytic** gradient w.r.t. `W` (shape `(d, nA)`) of the surrogate
$$L(W) = \frac{1}{T}\sum_{t=0}^{T-1}\big(G_t - b\big)\log \pi(a_t\mid x_t).$$

- `X`: `(T, d)` features, `actions`: `(T,)` ints, `returns`: `(T,)` floats $G_t$, `baseline`: scalar $b$.
- Use a numerically stable softmax.

**Example**: with `T = 1`, `x = [1, 0]`, `W = 0` (2 actions), action 0, return 2:
gradient `= 2 * x[:, None] * (onehot(0) - [0.5, 0.5]) = [[1, -1], [0, 0]]`.""",
        "starter": "def reinforce_grad(X, actions, returns, W, baseline=0.0):\n    import numpy as np\n    pass\n",
        "solution": """def reinforce_grad(X, actions, returns, W, baseline=0.0):
    import numpy as np
    X = np.asarray(X, dtype=float); W = np.asarray(W, dtype=float)
    a = np.asarray(actions, dtype=int); G = np.asarray(returns, dtype=float)
    T = X.shape[0]
    Z = X @ W
    Z = Z - Z.max(axis=1, keepdims=True)
    p = np.exp(Z); p /= p.sum(axis=1, keepdims=True)
    g = -p
    g[np.arange(T), a] += 1.0
    g *= (G - baseline)[:, None]
    return X.T @ g / T
""",
        "tests": [
            {"call": "reinforce_grad(np.array([[1., 0.]]), [0], [2.], np.zeros((2, 2)))", "expect": "np.array([[1., -1.], [0., 0.]])"},
            {"call": "reinforce_grad(np.array([[1., 0., 2.], [0.5, -1., 0.], [0., 1., 1.], [2., 0.5, -0.5]]), [0, 2, 1, 2], [1., -0.5, 2., 0.3], np.array([[0.1, -0.2, 0.0], [0.3, 0.1, -0.1], [0.0, 0.2, 0.05]]))",
             "expect": "np.array([[0.1161755766, -0.1020927541, -0.0140828225], [-0.2387145713, 0.26925759, -0.0305430187], [0.1719448995, 0.1451911735, -0.3171360731]])", "tol": 1e-7},
            {"call": "reinforce_grad(np.array([[1., 0., 2.], [0.5, -1., 0.], [0., 1., 1.], [2., 0.5, -0.5]]), [0, 2, 1, 2], [1., -0.5, 2., 0.3], np.array([[0.1, -0.2, 0.0], [0.3, 0.1, -0.1], [0.0, 0.2, 0.05]]), baseline=0.7)",
             "expect": "np.array([[0.1891679571, 0.0614762629, -0.2506442199], [-0.1828341825, 0.1246416936, 0.0581924889], [-0.042242692, 0.1407687638, -0.0985260717]])", "tol": 1e-7, "hidden": True},
            {"call": "reinforce_grad(np.random.randn(6, 4), [0, 1, 2, 0, 1, 2], np.full(6, 1.5), np.random.randn(4, 3), baseline=1.5)", "expect": "np.zeros((4, 3))", "hidden": True},
            {"call": "reinforce_grad(np.random.randn(5, 3), [1, 0, 1, 1, 0], np.random.randn(5), 500 * np.random.randn(3, 2))",
             "check": "out.shape == (3, 2) and np.all(np.isfinite(out)) and np.allclose(out.sum(axis=1), 0)", "hidden": True},
        ],
        "answer": r"""For a softmax over logits $z = W^\top x$: $\nabla_z \log\pi(a|x) = e_a - \pi(\cdot|x)$, and $\partial z_k/\partial W_{jk} = x_j$, so $\nabla_W \log\pi(a|x) = x\,(e_a - \pi)^\top$. Batched: `X.T @ ((G-b)[:,None] * (onehot - P)) / T`, which is $O(Tdn_A)$.

Checks: each row of the gradient sums to 0 across actions, because softmax is invariant to adding the same constant to all logits. If every $G_t$ equals $b$ the gradient is exactly zero. A constant baseline changes this finite-sample estimate but not its expectation, since $\mathbb E_{a\sim\pi}[\nabla\log\pi(a|x)] = 0$. Using $G_t$ (reward-to-go) rather than the full-episode return is the causality trick. Verify analytic gradients with central finite differences, which is how the expected values here were produced.""",
    },
    {
        "id": "rl-ppo-clip-objective",
        "type": "code",
        "track": "rl",
        "concept": "Trust regions & PPO",
        "title": "PPO clipped surrogate and its dead-gradient fraction",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `ppo_clip_objective(logp_new, logp_old, adv, eps=0.2)` returning a tuple `(objective, zero_grad_frac)`.

- Inputs are 1-D arrays of equal length `N` (per-sample log-probs of the taken actions and advantages).
- $\rho_i = \exp(\text{logp\_new}_i - \text{logp\_old}_i)$.
- `objective` (to **maximize**) $= \frac1N\sum_i \min\big(\rho_i A_i,\ \mathrm{clip}(\rho_i, 1-\epsilon, 1+\epsilon)A_i\big)$.
- `zero_grad_frac` = fraction of samples where the clipped branch is strictly selected, so the gradient w.r.t. $\rho_i$ is 0: $(A_i>0 \wedge \rho_i>1+\epsilon)\ \vee\ (A_i<0 \wedge \rho_i<1-\epsilon)$.

**Example**
```
ratios = [1.0, 1.5, 0.7, 1.1, 0.5, 1.3], A = [1, 2, -1, -0.5, 1, -2], eps = 0.2
per-sample terms = [1.0, 2.4, -0.8, -0.55, 0.5, -2.6]  ->  objective = -0.05/6,  zero_grad_frac = 2/6
```
Return Python floats (or numpy scalars).""",
        "starter": "def ppo_clip_objective(logp_new, logp_old, adv, eps=0.2):\n    import numpy as np\n    pass\n",
        "solution": """def ppo_clip_objective(logp_new, logp_old, adv, eps=0.2):
    import numpy as np
    lpn = np.asarray(logp_new, dtype=float); lpo = np.asarray(logp_old, dtype=float)
    A = np.asarray(adv, dtype=float)
    rho = np.exp(lpn - lpo)
    surr = np.minimum(rho * A, np.clip(rho, 1 - eps, 1 + eps) * A)
    dead = ((A > 0) & (rho > 1 + eps)) | ((A < 0) & (rho < 1 - eps))
    return float(surr.mean()), float(dead.mean())
""",
        "tests": [
            {"call": "ppo_clip_objective(np.log([1.0, 1.5, 0.7, 1.1, 0.5, 1.3]), np.zeros(6), [1.0, 2.0, -1.0, -0.5, 1.0, -2.0], 0.2)",
             "expect": "[-0.05 / 6, 2 / 6]"},
            {"call": "ppo_clip_objective([-1.0, -0.4, -2.5, -0.7], [-1.2, -0.3, -2.0, -0.7], [0.5, -1.0, -2.0, 3.0], 0.1)",
             "expect": "[0.21129064549101012, 0.5]"},
            {"call": "ppo_clip_objective([-1.0, -2.0], [-1.0, -2.0], [3.0, -1.0])", "expect": "[1.0, 0.0]", "hidden": True},
            {"call": "ppo_clip_objective(np.log([2.0, 0.1]), [0.0, 0.0], [-1.0, 1.0], 0.2)", "expect": "[-0.95, 0.0]", "hidden": True},
            {"call": "ppo_clip_objective(np.log([2.0, 0.1]), [0.0, 0.0], [1.0, -1.0], 0.2)", "expect": "[0.2, 1.0]", "hidden": True},
        ],
        "answer": r"""`np.minimum(rho*A, clip(rho)*A)` is the whole objective. The asymmetry is the point:
- $A>0$: the objective is capped once $\rho>1+\epsilon$ (zero gradient). If $\rho<1-\epsilon$ the **unclipped** term is the min, so the gradient still pushes $\rho$ back up.
- $A<0$: capped once $\rho<1-\epsilon$; if $\rho>1+\epsilon$ the unclipped (more negative) term is kept, and the gradient pushes it down.

So clipping only removes the incentive to move further in the direction the advantage favors. The min is a pessimistic bound. For example, ratio 2.0 with $A=-1$ gives the term $-2$, and that sample keeps its gradient.

The usual logged "clipfrac" is $\mathrm{mean}(|\rho-1|>\epsilon)$, which also counts samples that still receive gradient; the dead-gradient fraction is the more informative diagnostic. Work in log space: `exp(logp_new - logp_old)`, never a ratio of raw probabilities.""",
        "links": [{"label": "PPO paper (arXiv 1707.06347)", "url": "https://arxiv.org/abs/1707.06347"}],
    },
    {
        "id": "rl-categorical-entropy",
        "type": "code",
        "track": "rl",
        "concept": "Policy gradients",
        "title": "Entropy of categorical policies from logits",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `categorical_entropy(logits)` for a 2-D array of logits `(B, K)`; return the entropy (nats) of each row's softmax distribution, shape `(B,)`.

$$H(p) = -\sum_k p_k \log p_k, \qquad \log p = z - \mathrm{logsumexp}(z).$$

Requirements:
- Stable for huge logits (e.g. `1000`).
- Logits may contain `-np.inf` for masked (illegal) actions; these have $p_k = 0$ and contribute 0 (no `nan`). Each row has at least one finite logit.

**Example**
```
categorical_entropy(np.zeros((1, 4)))            -> [1.38629436]   # log 4
categorical_entropy(np.array([[0., -np.inf, 0.]])) -> [0.69314718]
```""",
        "starter": "def categorical_entropy(logits):\n    import numpy as np\n    pass\n",
        "solution": """def categorical_entropy(logits):
    import numpy as np
    z = np.asarray(logits, dtype=float)
    m = np.max(np.where(np.isfinite(z), z, -np.inf), axis=1, keepdims=True)
    zs = z - m
    e = np.exp(zs)
    lse = np.log(e.sum(axis=1, keepdims=True))
    logp = zs - lse
    p = np.exp(logp)
    terms = np.where(p > 0, p * np.where(np.isfinite(logp), logp, 0.0), 0.0)
    return -terms.sum(axis=1)
""",
        "tests": [
            {"call": "categorical_entropy(np.zeros((1, 4)))", "expect": "np.array([np.log(4)])"},
            {"call": "categorical_entropy(np.array([[0., -np.inf, 0.]]))", "expect": "np.array([np.log(2)])"},
            {"call": "categorical_entropy(np.array([[1000., 1000., -1000.], [1., 2., 3.]]))", "expect": "np.array([0.6931471805599453, 0.8323955818399389])", "hidden": True},
            {"call": "categorical_entropy(np.array([[2., 0.5, -1., 0.], [5., -np.inf, -np.inf, -np.inf]]))", "expect": "np.array([0.8782811752687326, 0.0])", "hidden": True},
            {"call": "categorical_entropy(10 * np.random.randn(50, 6))", "check": "out.shape == (50,) and np.all(out >= -1e-12) and np.all(out <= np.log(6) + 1e-12)", "hidden": True},
        ],
        "answer": r"""Use log-softmax via log-sum-exp, then $H = -\sum p\log p$. With `-inf` logits, $p=0$ and $\log p=-\infty$, so the naive product is `0 * -inf = nan`: mask those terms to 0. Bounds: $0 \le H \le \log K$.

RL use: an entropy bonus $c\,H(\pi(\cdot|s))$ in the actor loss slows premature collapse to a deterministic policy. Its gradient for softmax logits is $-p\odot(\log p + H)$. In LLM RL, entropy collapse shows up as identical rollouts within a group, which makes GRPO advantages zero; mitigations include temperature, clip-higher, and entropy regularization.""",
    },
    {
        "id": "rl-eps-greedy-probs",
        "type": "code",
        "track": "rl",
        "concept": "Exploration & bandits",
        "title": "Epsilon-greedy action probabilities with ties",
        "difficulty": "easy",
        "priority": 1,
        "prompt": r"""Implement `eps_greedy_probs(q, eps)` that returns the action distribution of an $\epsilon$-greedy policy as a float array of shape `(nA,)`.

- With probability `eps` pick uniformly among **all** `nA` actions.
- With probability `1 - eps` pick a greedy action; if several actions share the maximum value (exact equality), split that mass **equally** among them.

**Example**
```
eps_greedy_probs([1, 3, 2], 0.3)     -> [0.1, 0.8, 0.1]
eps_greedy_probs([2, 2, 0, 1], 0.2)  -> [0.45, 0.45, 0.05, 0.05]
```""",
        "starter": "def eps_greedy_probs(q, eps):\n    import numpy as np\n    pass\n",
        "solution": """def eps_greedy_probs(q, eps):
    import numpy as np
    q = np.asarray(q, dtype=float)
    nA = len(q)
    greedy = (q == q.max())
    p = np.full(nA, eps / nA)
    p[greedy] += (1.0 - eps) / greedy.sum()
    return p
""",
        "tests": [
            {"call": "eps_greedy_probs([1, 3, 2], 0.3)", "expect": "np.array([0.1, 0.8, 0.1])"},
            {"call": "eps_greedy_probs([2, 2, 0, 1], 0.2)", "expect": "np.array([0.45, 0.45, 0.05, 0.05])"},
            {"call": "eps_greedy_probs([5., 5.], 0.0)", "expect": "np.array([0.5, 0.5])", "hidden": True},
            {"call": "eps_greedy_probs([0., 9., 1.], 1.0)", "expect": "np.array([1/3, 1/3, 1/3])", "hidden": True},
            {"call": "eps_greedy_probs([-1., -3.], 0.1)", "expect": "np.array([0.95, 0.05])", "hidden": True},
        ],
        "answer": r"""Each action gets $\epsilon/n_A$; greedy actions share the remaining $1-\epsilon$. This distribution is exactly what Expected SARSA needs, $\sum_{a'}\pi(a'|s')Q(s',a')$, and what you need for importance ratios when learning off-policy from $\epsilon$-greedy data.

Pitfalls: breaking ties with `argmax` biases toward low indices, which systematically under-explores when many Q-values are initialized equal (e.g. zeros). A constant $\epsilon$ gives linear regret; GLIE schedules (e.g. $\epsilon_t = 1/t$) are needed for convergence of on-policy control.""",
    },
    {
        "id": "rl-ucb1-select",
        "type": "code",
        "track": "rl",
        "concept": "Exploration & bandits",
        "title": "UCB1 arm selection",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `ucb1_select(counts, means, t, c=2.0)` returning the index (int) of the arm to pull.

- `counts[i]` = times arm `i` was pulled, `means[i]` = its empirical mean reward, `t` = total pulls so far.
- If any arm has `counts[i] == 0`, return the **lowest** such index.
- Otherwise return $\arg\max_i \; \bar\mu_i + \sqrt{c \ln t / n_i}$, ties to the **lowest** index.

**Example**
```
ucb1_select([10, 2, 5], [0.6, 0.4, 0.5], 17)  -> 1     # scores ~ [1.353, 2.083, 1.565]
ucb1_select([4, 0, 2], [0.9, 0.0, 0.1], 6)    -> 1     # untried arm first
```""",
        "starter": "def ucb1_select(counts, means, t, c=2.0):\n    import numpy as np\n    pass\n",
        "solution": """def ucb1_select(counts, means, t, c=2.0):
    import numpy as np
    n = np.asarray(counts, dtype=float); mu = np.asarray(means, dtype=float)
    zero = np.flatnonzero(n == 0)
    if len(zero):
        return int(zero[0])
    scores = mu + np.sqrt(c * np.log(t) / n)
    return int(np.argmax(scores))
""",
        "tests": [
            {"call": "ucb1_select([10, 2, 5], [0.6, 0.4, 0.5], 17)", "expect": "1"},
            {"call": "ucb1_select([4, 0, 2], [0.9, 0.0, 0.1], 6)", "expect": "1"},
            {"call": "ucb1_select([3, 3], [0.5, 0.5], 6)", "expect": "0", "hidden": True},
            {"call": "ucb1_select([100, 1], [0.9, 0.0], 101)", "expect": "1", "hidden": True},
            {"call": "ucb1_select([100, 1], [0.9, 0.0], 101, c=0.05)", "expect": "0", "hidden": True},
            {"call": "ucb1_select([0, 0, 3], [0.0, 0.0, 1.0], 3)", "expect": "0", "hidden": True},
        ],
        "answer": r"""Optimism in the face of uncertainty: the bonus $\sqrt{2\ln t/n_i}$ is a Hoeffding confidence radius, so the index is an upper confidence bound on the arm's mean. Rarely pulled arms keep large bonuses; because $\ln t$ keeps growing, every arm is retried eventually, but only logarithmically often. UCB1 has regret $O\big(\sum_{i:\Delta_i>0} \frac{\ln T}{\Delta_i}\big)$, which matches the Lai-Robbins lower bound in order.

The same principle appears in MCTS as UCT, where the bonus uses the parent's visit count. Pitfalls: dividing by zero counts (initialize by pulling each arm once), and using $\ln n_i$ instead of $\ln t$.""",
    },
    {
        "id": "rl-beta-posterior",
        "type": "code",
        "track": "rl",
        "concept": "Exploration & bandits",
        "title": "Thompson sampling: Beta-Bernoulli posterior update",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""For Bernoulli bandits with independent $\mathrm{Beta}(\alpha_0, \beta_0)$ priors, implement `beta_posterior(n_arms, arms, rewards, alpha0=1.0, beta0=1.0)` returning `(alpha, beta, mean)`, three float arrays of shape `(n_arms,)`.

- `arms[j]` is the arm pulled at step `j`, `rewards[j]` in {0, 1}.
- Posterior: $\alpha_i = \alpha_0 + \#\{\text{successes on } i\}$, $\beta_i = \beta_0 + \#\{\text{failures on } i\}$; `mean` $= \alpha/(\alpha+\beta)$.

**Example**
```
beta_posterior(3, [0, 0, 1, 2, 2, 2], [1, 0, 1, 1, 1, 0])
-> alpha [2, 2, 3], beta [2, 1, 2], mean [0.5, 0.6667, 0.6]
```
(Thompson sampling then draws $\theta_i\sim\mathrm{Beta}(\alpha_i,\beta_i)$ and pulls $\arg\max_i\theta_i$.)""",
        "starter": "def beta_posterior(n_arms, arms, rewards, alpha0=1.0, beta0=1.0):\n    import numpy as np\n    pass\n",
        "solution": """def beta_posterior(n_arms, arms, rewards, alpha0=1.0, beta0=1.0):
    import numpy as np
    arms = np.asarray(arms, dtype=int); r = np.asarray(rewards, dtype=float)
    succ = np.bincount(arms, weights=r, minlength=n_arms) if len(arms) else np.zeros(n_arms)
    pulls = np.bincount(arms, minlength=n_arms) if len(arms) else np.zeros(n_arms)
    alpha = alpha0 + succ
    beta = beta0 + (pulls - succ)
    return alpha.astype(float), beta.astype(float), alpha / (alpha + beta)
""",
        "tests": [
            {"call": "beta_posterior(3, [0, 0, 1, 2, 2, 2], [1, 0, 1, 1, 1, 0])", "expect": "[np.array([2., 2., 3.]), np.array([2., 1., 2.]), np.array([0.5, 2/3, 0.6])]"},
            {"call": "beta_posterior(2, [], [])", "expect": "[np.array([1., 1.]), np.array([1., 1.]), np.array([0.5, 0.5])]"},
            {"call": "beta_posterior(2, [1, 1, 1, 1], [0, 0, 0, 1], alpha0=0.5, beta0=0.5)", "expect": "[np.array([0.5, 1.5]), np.array([0.5, 3.5]), np.array([0.5, 0.3])]", "hidden": True},
            {"call": "beta_posterior(4, [3, 3, 0], [1, 1, 1], alpha0=2.0, beta0=3.0)", "expect": "[np.array([3., 2., 2., 4.]), np.array([3., 3., 3., 3.]), np.array([0.5, 0.4, 0.4, 4/7])]", "hidden": True},
        ],
        "answer": r"""The Beta prior is conjugate to the Bernoulli likelihood: $p(\theta\mid\text{data})\propto\theta^{\alpha_0-1+s}(1-\theta)^{\beta_0-1+f}$, so the update is pure counting, done here with `bincount`. The posterior variance is $\frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}$, which shrinks like $1/n$.

Thompson sampling (probability matching) pulls each arm with the posterior probability that it is the best. Exploration is driven by posterior uncertainty and is randomized, which helps with delayed or batched feedback, where a deterministic UCB would repeat the same arm. It has logarithmic regret for Bernoulli bandits and strong empirical performance. In deep RL it is approximated with ensembles or bootstrapped heads.""",
    },
    {
        "id": "rl-puct-select",
        "type": "code",
        "track": "rl",
        "concept": "MCTS & planning",
        "title": "PUCT child selection (AlphaZero-style)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `puct_select(N, W, P, c_puct)` returning `(best, scores)` for one MCTS node.

- `N[a]`: visit counts of each child, `W[a]`: total backed-up value, `P[a]`: prior from the policy network.
- $Q(a) = W(a)/N(a)$ if $N(a)>0$, else $0$.
- $U(a) = c_{\text{puct}}\, P(a)\,\dfrac{\sqrt{N_{\text{parent}}}}{1+N(a)}$ with $N_{\text{parent}} = \max\big(1, \sum_b N(b)\big)$ (so the very first selection follows the prior).
- `scores = Q + U` (float array); `best` = argmax, ties to the **lowest** index (int).

**Example**
```
puct_select([0, 0, 0], [0, 0, 0], [0.2, 0.5, 0.3], 1.5)  ->  (1, array([0.3, 0.75, 0.45]))
```""",
        "starter": "def puct_select(N, W, P, c_puct):\n    import numpy as np\n    pass\n",
        "solution": """def puct_select(N, W, P, c_puct):
    import numpy as np
    N = np.asarray(N, dtype=float); W = np.asarray(W, dtype=float); P = np.asarray(P, dtype=float)
    Q = np.where(N > 0, W / np.maximum(N, 1.0), 0.0)
    U = c_puct * P * np.sqrt(max(1.0, N.sum())) / (1.0 + N)
    scores = Q + U
    return int(np.argmax(scores)), scores
""",
        "tests": [
            {"call": "puct_select([0, 0, 0], [0, 0, 0], [0.2, 0.5, 0.3], 1.5)", "expect": "[1, np.array([0.3, 0.75, 0.45])]"},
            {"call": "puct_select([10, 5, 0], [6., 4., 0.], [0.5, 0.3, 0.2], 1.0)", "expect": "[1, np.array([0.7760447, 0.99364917, 0.77459667])]", "tol": 1e-6},
            {"call": "puct_select([10, 5, 1], [-6., 1., -0.5], [0.5, 0.3, 0.2], 2.0)", "expect": "[1, np.array([-0.23636364, 0.6, 0.3])]", "tol": 1e-6, "hidden": True},
            {"call": "puct_select([2, 2], [1., 1.], [0.5, 0.5], 1.0)", "expect": "[0, np.array([0.5 + 1/3, 0.5 + 1/3])]", "hidden": True},
            {"call": "puct_select([3, 1], [3., 0.], [0.9, 0.1], 0.0)", "expect": "[0, np.array([1.0, 0.0])]", "hidden": True},
        ],
        "answer": r"""PUCT blends exploitation ($Q$) with a prior-weighted exploration bonus that decays as $1/(1+N(a))$ and grows like $\sqrt{N_{\text{parent}}}$. A child with a high prior gets visited early even before it has a value estimate. Compare UCT: $Q + c\sqrt{\ln N_{\text{parent}}/N(a)}$, with no prior and infinite bonus for unvisited children.

Details that matter: unvisited-child $Q$ initialization (0, parent value, or a pessimistic value; MuZero normalizes $Q$ to $[0,1]$ using min-max over the tree); with $\sum N=0$, a literal $\sqrt{0}$ makes the first pick ignore the prior, hence the `max(1, ...)`. Root Dirichlet noise is mixed into $P$ for self-play exploration. In two-player games $W$ must be backed up from the perspective of the player to move.""",
        "links": [{"label": "AlphaZero (arXiv 1712.01815)", "url": "https://arxiv.org/abs/1712.01815"}],
    },
    # ------------------------------------------------------------------ recall / math / intuition
    {
        "id": "rl-bellman-equations",
        "type": "recall",
        "track": "rl",
        "concept": "MDPs & Bellman",
        "title": "Bellman expectation vs optimality equations",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Write the Bellman expectation equations for $V^\pi$ and $Q^\pi$ and the Bellman optimality equations for $V^*$ and $Q^*$. What structural difference makes the optimality equations harder to solve, and which algorithms come from each set?""",
        "answer": r"""Expectation: $V^\pi(s) = \sum_a\pi(a|s)\big[R(s,a) + \gamma\sum_{s'}P(s'|s,a)V^\pi(s')\big]$, $\;Q^\pi(s,a) = R(s,a) + \gamma\sum_{s'}P(s'|s,a)\sum_{a'}\pi(a'|s')Q^\pi(s',a')$.

Optimality: $V^*(s) = \max_a\big[R(s,a)+\gamma\sum_{s'}P(s'|s,a)V^*(s')\big]$, $\;Q^*(s,a) = R(s,a)+\gamma\sum_{s'}P(s'|s,a)\max_{a'}Q^*(s',a')$.

The expectation equations are **linear** in $V$: $V^\pi = R_\pi + \gamma P_\pi V^\pi \Rightarrow V^\pi = (I-\gamma P_\pi)^{-1}R_\pi$. The optimality equations contain a max, so they are nonlinear (piecewise linear and convex). They are solved by fixed-point iteration (value iteration), by policy iteration (alternating linear solves with greedy steps), or by an LP. Both operators are $\gamma$-contractions, so both have unique fixed points.

Algorithms: expectation gives policy evaluation, TD($\lambda$), SARSA, and critic targets in actor-critic. Optimality gives value iteration, Q-learning, and DQN. Any policy greedy w.r.t. $Q^*$ is optimal, which is why learning $Q^*$ is enough for control. With samples, the max inside the expectation is what makes Q-learning off-policy, and it is also the source of maximization bias.""",
        "key_points": [
            "V^pi(s) = sum_a pi(a|s)[R(s,a) + gamma sum_s' P(s'|s,a) V^pi(s')]",
            "optimality replaces the average over pi with a max over actions",
            "expectation equations are linear: V^pi = (I - gamma P_pi)^{-1} R_pi",
            "optimality equations are nonlinear (max), solved iteratively by VI / PI / LP",
            "expectation -> policy evaluation, TD, SARSA; optimality -> VI, Q-learning; greedy w.r.t. Q* is optimal",
        ],
    },
    {
        "id": "rl-vi-contraction",
        "type": "math",
        "track": "rl",
        "concept": "Dynamic programming",
        "title": "Why value iteration converges (contraction)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Show that the Bellman optimality operator $T$ is a $\gamma$-contraction in the sup norm. What does Banach's fixed-point theorem give you? Turn $\|V_{k+1}-V_k\|_\infty$ into a bound on $\|V_{k+1}-V^*\|_\infty$.""",
        "answer": r"""$(TV)(s) = \max_a[R(s,a)+\gamma\sum_{s'}P(s'|s,a)V(s')]$. Use $|\max_a f(a)-\max_a g(a)|\le\max_a|f(a)-g(a)|$:
$$|(TV)(s)-(TU)(s)| \le \gamma\max_a\Big|\sum_{s'}P(s'|s,a)\big(V(s')-U(s')\big)\Big| \le \gamma\|V-U\|_\infty,$$
because $P(\cdot|s,a)$ is a probability vector, so its weighted average of the differences is bounded by their maximum. Taking the max over $s$ gives $\|TV-TU\|_\infty\le\gamma\|V-U\|_\infty$.

Banach: $(\mathbb R^{S},\|\cdot\|_\infty)$ is complete, so $T$ has a **unique** fixed point $V^*$, and $V_k=T^kV_0\to V^*$ with $\|V_k-V^*\|\le\gamma^k\|V_0-V^*\|$. That is linear convergence, needing about $\log(1/\epsilon)/(1-\gamma)$ iterations; $1/(1-\gamma)$ is the effective horizon.

A-posteriori bound: $\|V_{k+1}-V^*\| = \|TV_k-TV^*\|\le\gamma\|V_k-V^*\|\le\gamma(\|V_k-V_{k+1}\|+\|V_{k+1}-V^*\|)$, hence
$$\|V_{k+1}-V^*\|_\infty\le\frac{\gamma}{1-\gamma}\|V_{k+1}-V_k\|_\infty.$$
The greedy policy of a $V$ with $\|V-V^*\|\le\epsilon$ has $\|V^{\pi}-V^*\|\le\frac{2\gamma\epsilon}{1-\gamma}$. The same argument applies to $T^\pi$ (policy evaluation).""",
        "key_points": [
            "|max_a f - max_a g| <= max_a |f - g|",
            "P(.|s,a) is a probability vector, so the expected difference is bounded by gamma * sup-norm of V - U",
            "Banach: unique fixed point V*, geometric convergence ||V_k - V*|| <= gamma^k ||V_0 - V*||",
            "stopping bound ||V_{k+1} - V*|| <= gamma/(1-gamma) ||V_{k+1} - V_k||",
            "greedy policy from an eps-accurate V is 2*gamma*eps/(1-gamma)-optimal",
        ],
    },
    {
        "id": "rl-on-vs-off-policy",
        "type": "recall",
        "track": "rl",
        "concept": "TD learning",
        "title": "On-policy vs off-policy learning",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Define on-policy vs off-policy learning. Why is Q-learning off-policy and SARSA on-policy, and what does that do on cliff walking with $\epsilon$-greedy behavior? Where does importance sampling come in, and why can't you use it everywhere?""",
        "answer": r"""**On-policy** methods evaluate or improve the same policy that generates the data (SARSA, REINFORCE, A2C; PPO up to one batch of staleness). **Off-policy** methods learn about a target policy $\pi$ from data generated by a behavior policy $\mu$ (Q-learning, DQN, SAC, offline RL).

Q-learning's target $r+\gamma\max_{a'}Q(s',a')$ evaluates the greedy policy regardless of the next action actually taken, so it learns $Q^*$ from any sufficiently exploratory data. SARSA's target uses the $a'$ sampled by the $\epsilon$-greedy behavior, so it learns the value of that $\epsilon$-greedy policy. On cliff walking, Q-learning learns the optimal edge path but falls off during $\epsilon$-greedy training (lower online return). SARSA learns a safer path that accounts for its own exploration noise.

Multi-step off-policy returns need importance weights $\prod_k\pi(a_k|s_k)/\mu(a_k|s_k)$. These are unbiased, but the variance grows exponentially with horizon and explodes when $\mu$ rarely takes actions that $\pi$ likes. Fixes: per-decision IS, weighted IS, truncated or clipped traces (Retrace, V-trace). One-step Q-learning needs no IS because it conditions on $(s,a)$. PPO's ratio is a one-step IS weight kept near 1 by clipping. Off-policy learning combined with function approximation and bootstrapping can diverge (the deadly triad).""",
        "key_points": [
            "on-policy learns about the behavior policy; off-policy learns a target policy from another policy's data",
            "Q-learning bootstraps with max_a' Q (greedy target) -> learns Q*; SARSA uses the sampled a' -> learns Q of the eps-greedy policy",
            "cliff walking: Q-learning takes the risky optimal edge path, SARSA a safer path",
            "multi-step off-policy needs products of pi/mu ratios: unbiased but variance explodes with horizon; truncation (Retrace/V-trace) trades bias",
            "off-policy + function approximation + bootstrapping = deadly triad (can diverge)",
        ],
    },
    {
        "id": "rl-double-q",
        "type": "recall",
        "track": "rl",
        "concept": "Value-based deep RL",
        "title": "Maximization bias and Double Q-learning",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Why does Q-learning overestimate action values even when each estimate is unbiased noise around the truth? How do Double Q-learning and Double DQN fix it, and what does TD3 do differently?""",
        "answer": r"""The target uses $\max_a\hat Q(s',a)$. If $\hat Q = Q+\text{zero-mean noise}$, then because max is convex, Jensen gives $\mathbb E[\max_a\hat Q(s',a)]\ge\max_a\mathbb E[\hat Q(s',a)] = \max_a Q(s',a)$. The same noisy numbers are used both to **select** the argmax and to **evaluate** it, so whichever action got lucky is picked and its lucky value is used. The bias grows with the number of actions and the noise scale, and bootstrapping propagates it backward through states. Example: two actions with true value 0 and $N(0,1)$ errors give a bias of $1/\sqrt\pi\approx0.56$.

Double Q-learning keeps two tables and updates $Q^A$ toward $r+\gamma Q^B(s',\arg\max_a Q^A(s',a))$, and symmetrically for $Q^B$. Selection and evaluation use independent noise, so the estimate is no longer biased upward (it can underestimate). Double DQN reuses the existing networks: the online net selects $a^*=\arg\max_a Q_\theta(s',a)$ and the target net evaluates it, $y = r+\gamma Q_{\theta^-}(s',a^*)$.

TD3 (continuous control) uses clipped double Q, $\min(Q_1,Q_2)$, a deliberate underestimate, because actor-critic optimizes against the critic and amplifies any overestimate. The same winner's-curse logic explains reward-model exploitation in RLHF.""",
        "key_points": [
            "max is convex: E[max_a Qhat] >= max_a Q even with zero-mean noise (Jensen)",
            "bias comes from using the same estimate to select and evaluate the argmax; bootstrapping propagates it",
            "Double Q: select with one estimator, evaluate with the other (independent noise)",
            "Double DQN: online net picks argmax, target net evaluates it",
            "TD3 takes min of two critics (clipped double Q) to counter overestimation in actor-critic",
        ],
        "links": [{"label": "Double DQN (arXiv 1509.06461)", "url": "https://arxiv.org/abs/1509.06461"}],
    },
    {
        "id": "rl-dqn-stabilizers",
        "type": "recall",
        "track": "rl",
        "concept": "Value-based deep RL",
        "title": "DQN: experience replay, target networks, deadly triad",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""What did experience replay and the target network each fix in DQN? Why is replay only legitimate for an off-policy method? Explain the "deadly triad".""",
        "answer": r"""Naive online Q-learning with a neural net has three problems: consecutive samples are highly correlated (non-i.i.d. SGD), the data distribution shifts as the policy changes, and the regression target $r+\gamma\max_a Q_\theta(s',a)$ moves every time $\theta$ changes. Together these cause oscillation or divergence.

**Experience replay** stores transitions (about 1M in Nature DQN) and trains on uniformly sampled minibatches. This decorrelates samples, averages over many past behavior policies, and reuses each transition many times (sample efficiency). It is valid only because the Q-learning target does not depend on which policy produced $(s,a,r,s')$. An on-policy method like SARSA or vanilla PG would be biased by stale data.

The **target network** $\theta^-$ is a copy refreshed every $C$ steps (10k in Nature DQN) or Polyak-averaged. The target $r+\gamma\max_aQ_{\theta^-}(s',a)$ then stays fixed for a while, so learning becomes a sequence of near-supervised regressions, which breaks the feedback loop. Other stabilizers: Huber loss and reward clipping.

**Deadly triad** (Sutton & Barto): function approximation, bootstrapping, and off-policy training together can diverge (Baird's counterexample); any two of the three are fine. DQN mitigates the triad rather than solving it. Later fixes include Double DQN, prioritized replay with IS correction, dueling heads, n-step targets, and distributional RL (combined in Rainbow).""",
        "key_points": [
            "replay buffer breaks temporal correlation and reuses data (sample efficiency)",
            "replay is valid because the Q-learning target is off-policy (independent of the behavior policy)",
            "target network frozen for C steps (or Polyak) stops the target moving with every update",
            "deadly triad: function approximation + bootstrapping + off-policy can diverge (Baird)",
            "extensions: Double DQN, prioritized replay, dueling, n-step, distributional (Rainbow)",
        ],
    },
    {
        "id": "rl-pg-theorem",
        "type": "math",
        "track": "rl",
        "concept": "Policy gradients",
        "title": "Derive the policy gradient (REINFORCE) and the baseline",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""For $J(\theta)=\mathbb E_{\tau\sim\pi_\theta}[R(\tau)]$, derive $\nabla_\theta J$. Show why the environment dynamics drop out, why $R(\tau)$ can be replaced by the reward-to-go $G_t$, and why subtracting a state-dependent baseline $b(s_t)$ adds no bias.""",
        "answer": r"""$\nabla J = \int\nabla p_\theta(\tau)R(\tau)\,d\tau = \int p_\theta(\tau)\nabla\log p_\theta(\tau)R(\tau)\,d\tau = \mathbb E_\tau[\nabla\log p_\theta(\tau)R(\tau)]$ (log-derivative trick).

$\log p_\theta(\tau) = \log\rho_0(s_0)+\sum_t[\log\pi_\theta(a_t|s_t)+\log P(s_{t+1}|s_t,a_t)]$. Only the policy terms depend on $\theta$, so $\nabla\log p_\theta(\tau)=\sum_t\nabla\log\pi_\theta(a_t|s_t)$. This makes the estimator model-free.

Key identity: $\mathbb E_{a\sim\pi(\cdot|s)}[\nabla\log\pi(a|s)] = \sum_a\nabla\pi(a|s) = \nabla 1 = 0$.

**Reward-to-go:** for $t'<t$, $r_{t'}$ is fixed given the history up to $s_t$, so $\mathbb E[\nabla\log\pi(a_t|s_t)\,r_{t'}]=0$. Dropping past rewards gives $\nabla J=\mathbb E[\sum_t\nabla\log\pi(a_t|s_t)G_t]$.

**Baseline:** $\mathbb E_{a_t}[\nabla\log\pi(a_t|s_t)b(s_t)] = b(s_t)\cdot0 = 0$, so any function of the state (not of $a_t$) is unbiased. Choosing $b=V^\pi(s_t)$ gives the advantage form $\mathbb E[\sum_t\nabla\log\pi(a_t|s_t)A^\pi(s_t,a_t)]$, a large variance reduction. The variance-minimizing constant baseline is $\mathbb E[\|g\|^2G]/\mathbb E[\|g\|^2]$. For the discounted objective a $\gamma^t$ factor appears, which practitioners usually drop (a known bias).""",
        "key_points": [
            "log-derivative trick: grad J = E[grad log p_theta(tau) R(tau)]",
            "dynamics and initial-state terms don't depend on theta, so grad log p = sum_t grad log pi(a_t|s_t)",
            "E_{a~pi}[grad log pi(a|s)] = grad sum_a pi = 0",
            "that identity removes past rewards (reward-to-go) and makes any state-only baseline unbiased",
            "b = V(s_t) gives the advantage form; the baseline must not depend on a_t",
        ],
    },
    {
        "id": "rl-actor-critic-advantage",
        "type": "math",
        "track": "rl",
        "concept": "Actor-critic & GAE",
        "title": "TD error as an advantage estimate",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""In actor-critic, show that $\delta_t = r_t+\gamma V(s_{t+1})-V(s_t)$ is an unbiased estimate of $A^\pi(s_t,a_t)$ when $V=V^\pi$. What happens with an approximate critic, and why use advantages rather than $Q$ in the policy gradient?""",
        "answer": r"""With $V=V^\pi$: $\mathbb E[\delta_t\mid s_t,a_t] = \mathbb E[r_t+\gamma V^\pi(s_{t+1})\mid s_t,a_t]-V^\pi(s_t) = Q^\pi(s_t,a_t)-V^\pi(s_t) = A^\pi(s_t,a_t)$. So $\mathbb E[\nabla\log\pi(a_t|s_t)\,\delta_t]$ is an unbiased policy gradient.

With $\hat V = V^\pi+\varepsilon$: $\mathbb E[\delta_t\mid s_t,a_t] = A^\pi(s_t,a_t)+\gamma\mathbb E[\varepsilon(s_{t+1})\mid s_t,a_t]-\varepsilon(s_t)$. The $-\varepsilon(s_t)$ term is a valid baseline and adds no bias, but $\gamma\mathbb E[\varepsilon(s_{t+1})]$ depends on the action and **does** bias the gradient. The estimate has low variance, though: one reward instead of a long random sum. Multi-step targets (n-step, GAE) let you choose the bias-variance tradeoff.

Why advantages: $Q^\pi(s,a)$ is dominated by the state value, which is common to all actions in $s$. Using $A=Q-V$ centers the signal, so the gradient increases the log-probability of better-than-average actions and decreases worse ones. Subtracting $V$ is a near-optimal baseline and cuts variance a lot. Practicalities: the critic is trained by TD or $\lambda$-return regression and must track the changing actor (two time-scales), and actor and critic either share a trunk with separate heads or are separate networks (LLM PPO uses a separate value model).""",
        "key_points": [
            "E[r + gamma V^pi(s') | s,a] = Q^pi(s,a), so E[delta | s,a] = A^pi(s,a)",
            "approximate critic adds bias gamma*E[eps(s')] - eps(s); the -eps(s) part is a harmless baseline",
            "TD error has low variance (one reward) compared with Monte Carlo returns",
            "advantage removes the action-independent state value: centered, lower-variance signal",
            "n-step / GAE interpolate between TD bias and MC variance",
        ],
    },
    {
        "id": "rl-gae-bias-variance",
        "type": "math",
        "track": "rl",
        "concept": "Actor-critic & GAE",
        "title": "GAE: derivation and bias-variance via lambda",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Define the k-step advantage estimators $\hat A^{(k)}_t$ in terms of TD errors, then derive GAE($\gamma,\lambda$) as their exponentially weighted average. Show that $\lambda=0$ and $\lambda=1$ recover TD and Monte Carlo advantages, and explain the bias-variance tradeoff.""",
        "answer": r"""With $\delta_t = r_t+\gamma V(s_{t+1})-V(s_t)$, the sum telescopes:
$$\hat A^{(k)}_t = \sum_{l=0}^{k-1}\gamma^l\delta_{t+l} = -V(s_t)+r_t+\gamma r_{t+1}+\dots+\gamma^{k-1}r_{t+k-1}+\gamma^kV(s_{t+k}).$$
GAE averages these with weights $(1-\lambda)\lambda^{k-1}$:
$$\hat A^{GAE}_t = (1-\lambda)\sum_{k\ge1}\lambda^{k-1}\hat A^{(k)}_t = \sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l},$$
since $\delta_{t+l}$ appears in every $\hat A^{(k)}$ with $k>l$, with total weight $(1-\lambda)\sum_{k>l}\lambda^{k-1}=\lambda^l$. Recursively, $\hat A_t=\delta_t+\gamma\lambda(1-d_t)\hat A_{t+1}$.

- $\lambda=0$: $\hat A_t=\delta_t$. Lowest variance, but biased whenever $V\ne V^\pi$.
- $\lambda=1$: $\sum_l\gamma^l\delta_{t+l}=\sum_l\gamma^lr_{t+l}-V(s_t)$. $V$ acts only as a baseline, so this is unbiased for any $V$, but the variance is high (a sum of many random rewards).

Intermediate $\lambda$ geometrically downweights far-future TD errors: it trusts the critic beyond about $1/(1-\lambda)$ steps. Typical values are $\lambda\approx0.95$, $\gamma\approx0.99$. In the GAE paper $\gamma$ also serves as a variance-reduction parameter. $\hat A+V$ is the $\lambda$-return, used as the value target. With weak critics and terminal-only rewards (LLM RL), $\lambda=1$ is often better.""",
        "key_points": [
            "k-step advantage = sum_{l<k} gamma^l delta_{t+l} (telescoping)",
            "GAE = (1-lambda) sum_k lambda^{k-1} A^(k) = sum_l (gamma*lambda)^l delta_{t+l}",
            "lambda=0 -> one-step TD error: low variance, biased by critic error",
            "lambda=1 -> MC return minus V(s_t): unbiased for any V, high variance",
            "recursion A_t = delta_t + gamma*lambda*A_{t+1}; A + V is the lambda-return value target",
        ],
        "links": [{"label": "GAE paper (arXiv 1506.02438)", "url": "https://arxiv.org/abs/1506.02438"}],
    },
    {
        "id": "rl-trpo-natural-gradient",
        "type": "recall",
        "track": "rl",
        "concept": "Trust regions & PPO",
        "title": "TRPO and the natural gradient",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""What problem does TRPO solve? State its optimization problem, how it is solved in practice, and the connection to the natural gradient.""",
        "answer": r"""A vanilla PG step is small in parameter space but can be large in **policy** space. One bad step collapses performance, and because data is on-policy, the next batch comes from the collapsed policy, so recovery is hard.

Surrogate: $L_{\theta_{old}}(\theta)=\mathbb E_{s,a\sim\pi_{old}}\big[\frac{\pi_\theta(a|s)}{\pi_{old}(a|s)}A^{\pi_{old}}(s,a)\big]$. It matches $J$ to first order at $\theta_{old}$. The Kakade-Langford-style bound $J(\pi)\ge L(\pi)-C\max_s\mathrm{KL}(\pi_{old}\|\pi)$ guarantees monotonic improvement for the penalized objective. Because $C$ is very conservative, TRPO instead solves
$$\max_\theta L_{\theta_{old}}(\theta)\ \text{ s.t. }\ \mathbb E_s[\mathrm{KL}(\pi_{old}(\cdot|s)\|\pi_\theta(\cdot|s))]\le\delta.$$

Solution: linearize the objective ($g$) and take the KL to second order, $\tfrac12\Delta^\top F\Delta$, where $F$ is the Fisher information. The step is $\Delta = \sqrt{2\delta/(g^\top F^{-1}g)}\,F^{-1}g$. $F^{-1}g$ is computed by conjugate gradient using Fisher-vector products (no explicit $F$), followed by a backtracking line search that enforces the KL constraint and actual surrogate improvement.

$F^{-1}g$ is the natural gradient: steepest ascent when distance is measured by KL between policies, which makes it invariant to how the policy is parameterized. The costs (CG, line search, awkward with shared actor-critic networks) motivated PPO's first-order clipped objective.""",
        "key_points": [
            "importance-weighted surrogate L = E[pi_theta/pi_old * A], first-order accurate at theta_old",
            "constraint: average KL(pi_old || pi_theta) <= delta (trust region), motivated by a monotonic-improvement bound",
            "quadratic KL uses the Fisher matrix; direction F^{-1} g = natural gradient, step scaled by sqrt(2 delta / g^T F^{-1} g)",
            "conjugate gradient with Fisher-vector products plus backtracking line search",
            "natural gradient is invariant to the policy parameterization",
        ],
        "links": [{"label": "TRPO (arXiv 1502.05477)", "url": "https://arxiv.org/abs/1502.05477"}],
    },
    {
        "id": "rl-invent-ppo-clip",
        "type": "intuition",
        "track": "rl",
        "concept": "Trust regions & PPO",
        "title": "Invent PPO's clipped objective",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""You want TRPO's stability (don't move far from the policy that collected the batch) but with plain first-order SGD, minibatches, and several epochs over each batch. Optimizing the importance-weighted surrogate $\rho_t\hat A_t$ for many epochs blows up. Propose an objective and argue why it works.""",
        "answer": r"""Option 1: penalize, $\rho\hat A-\beta\,\mathrm{KL}$, with $\beta$ adapted to hit a target KL (PPO-penalty). Option 2, which became the standard: **remove the incentive** to move the ratio beyond a band:
$$L^{CLIP}=\mathbb E_t\big[\min(\rho_t\hat A_t,\ \mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t)\big],\qquad \rho_t=\frac{\pi_\theta(a_t|s_t)}{\pi_{old}(a_t|s_t)}.$$
For $\hat A>0$ the objective stops rising once $\rho>1+\epsilon$; for $\hat A<0$ it stops once $\rho<1-\epsilon$. Beyond the band that sample contributes zero gradient. The **min** makes this a pessimistic lower bound on the unclipped surrogate. If an update moved the ratio the wrong way (e.g. $\hat A>0$, $\rho<1-\epsilon$), the unclipped term is selected and still gets gradient, so the error is corrected rather than ignored.

It needs only first-order autodiff, works with minibatches, shared actor-critic networks, and $K\approx3$-$10$ epochs per batch, with $\epsilon\approx0.1$-$0.2$. The full loss adds a value term and an entropy bonus. Caveat: this is not a hard trust region. Updates from other samples keep moving clipped ratios, so the true KL can drift; monitor approximate KL and stop epochs early.""",
        "key_points": [
            "objective min(rho*A, clip(rho, 1-eps, 1+eps)*A) with rho = pi_theta/pi_old",
            "beyond 1+eps (A>0) or below 1-eps (A<0) the sample gives zero gradient: no incentive to move further",
            "the min makes it a pessimistic lower bound; moves in the harmful direction are not clipped",
            "first-order, minibatch SGD, several epochs per batch, shared actor-critic",
            "not a hard trust region: ratios/KL can still drift, so monitor KL / early stop",
        ],
        "links": [{"label": "PPO paper (arXiv 1707.06347)", "url": "https://arxiv.org/abs/1707.06347"}],
    },
    {
        "id": "rl-ppo-failure-modes",
        "type": "recall",
        "track": "rl",
        "concept": "Trust regions & PPO",
        "title": "PPO failure modes in practice (control and LLMs)",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""PPO looks simple, but it fails in practice in many ways. List the important failure modes, what you would monitor, and the fixes, in classic control and in LLM RL.""",
        "answer": r"""1. **Clipping is not a trust region.** With a large learning rate or many epochs, ratios drift far past $1\pm\epsilon$. Fix: approximate-KL early stopping, fewer epochs, smaller learning rate.
2. **Entropy collapse.** The policy turns deterministic early and exploration dies. In LLM RL this shows up as identical samples within a group. Fixes: entropy bonus, temperature, decoupled clip-higher (DAPO) so low-probability tokens can grow.
3. **Critic problems.** A poor value function gives biased GAE advantages; value-loss scale fights the policy in shared networks. LLM critics trained from terminal-only reward are weak; fixes: $\lambda=1$, a critic warm-up, or critic-free baselines (GRPO, RLOO).
4. **Implementation sensitivity.** Engstrom et al. ("Implementation Matters", 2020) showed that code-level choices (value clipping, reward scaling and normalization, orthogonal init, learning-rate annealing) explain much of PPO's advantage over TRPO.
5. **Reward hacking or over-optimization** of learned rewards. Fixes: KL to a reference, early stopping by KL, RM ensembles, verifiable rewards.
6. **Hidden off-policyness.** Stale or asynchronous rollouts, and inference-engine vs trainer log-prob mismatch, make the ratios wrong. Fix: recompute old log-probs with the trainer, or apply truncated IS corrections.
7. **Vanishing signal.** All samples clipped, or groups with identical rewards (zero advantage). Fixes: dynamic sampling, curricula.
8. **Loss-aggregation bias.** Per-sequence length normalization changes the per-token weight and can push response length up or down.

Monitor: dead-gradient/clip fraction, approximate KL, entropy, critic explained variance, gradient norm, response length, and proxy reward vs held-out gold evaluation.""",
        "key_points": [
            "clipping doesn't bound KL: ratios drift with many epochs / high lr; use KL early stopping",
            "entropy collapse; fixes include entropy bonus, temperature, clip-higher",
            "bad critic -> biased advantages; critic-free GRPO/RLOO or lambda=1 for terminal-reward LLM RL",
            "code-level details (value clipping, normalization, init, lr annealing) matter a lot (Implementation Matters)",
            "reward hacking / train-inference logprob mismatch / zero-signal batches; monitor KL, clipfrac, entropy, explained variance, gold eval",
        ],
    },
    {
        "id": "rl-exploration-methods",
        "type": "recall",
        "track": "rl",
        "concept": "Exploration & bandits",
        "title": "Exploration: epsilon-greedy, UCB, Thompson, intrinsic motivation",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Compare $\epsilon$-greedy, UCB, Thompson sampling, and intrinsic-motivation bonuses. What principle does each embody, what regret or behavior do you get, and where does each break?""",
        "answer": r"""**$\epsilon$-greedy:** undirected dithering. It ignores how uncertain each action is, so a constant $\epsilon$ gives linear regret and a decay schedule is needed. In MDPs that require deep exploration (long chains of specific actions), random dithering takes exponential time.

**UCB:** optimism in the face of uncertainty. Pick $\arg\max_a\hat\mu_a+\sqrt{2\ln t/n_a}$. The bonus is a confidence radius that shrinks with visits, giving $O(\sum_a\ln T/\Delta_a)$ regret, the Lai-Robbins order. Deterministic, so it is fragile with delayed or batched feedback.

**Thompson sampling:** probability matching. Sample $\theta$ from the posterior and act greedily for that sample. Bayesian and randomized; it has logarithmic regret for Beta-Bernoulli bandits and strong empirical results. Deep RL approximates it with ensembles, bootstrapped DQN, or randomized priors.

**Intrinsic motivation** for large state spaces: a reward bonus for novelty. Count-based $\beta/\sqrt{N(s)}$ generalizes via pseudo-counts from density models. Prediction-error curiosity (ICM) rewards poorly predicted transitions. RND rewards the error in predicting a fixed random network's features. Failure mode: the **noisy-TV problem**, where stochastic, unlearnable observations give endless prediction-error reward. RND is more robust because its target is deterministic. Bonuses are also non-stationary and can distract from the task.

LLM RL explores through sampling temperature, many rollouts per prompt, entropy preservation, and pass@k-aware objectives.""",
        "key_points": [
            "eps-greedy: undirected, ignores uncertainty, linear regret with constant eps, fails at deep exploration",
            "UCB: optimism, bonus sqrt(2 ln t / n_a), logarithmic regret",
            "Thompson: sample from posterior then act greedily (probability matching), randomized Bayesian exploration",
            "intrinsic rewards: count/pseudo-count bonuses, curiosity (prediction error), RND",
            "noisy-TV problem for prediction-error curiosity; RND's deterministic target mitigates it",
        ],
    },
    {
        "id": "rl-alphazero-muzero",
        "type": "recall",
        "track": "rl",
        "concept": "MCTS & planning",
        "title": "AlphaZero and MuZero: search with learned priors and values",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""How does AlphaZero combine MCTS with a neural network, and what are the training targets? Why is search a policy-improvement operator? What does MuZero change?""",
        "answer": r"""A network $f_\theta(s)=(p,v)$ outputs move priors and a value. Each MCTS simulation descends the tree choosing $\arg\max_a Q(s,a)+c\,P(s,a)\frac{\sqrt{N(s)}}{1+N(s,a)}$ (PUCT), expands a leaf by evaluating $f_\theta$ (no random rollouts), and backs $v$ up the path (sign-flipped per player). Dirichlet noise on the root priors adds exploration. After about 800 simulations, play a move with probability $\propto N(s,a)^{1/\tau}$.

Search improves the policy: the visit distribution $\pi$ is stronger than the raw prior $p$, because it uses lookahead and value estimates. Training distills search into the network:
$$\ell = (z-v)^2-\pi^\top\log p+c\|\theta\|^2,$$
where $z$ is the final self-play game outcome. The loop is self-play, then fit $p\to\pi$ and $v\to z$, then a stronger network makes search stronger. It uses the game rules for search but no human data.

**MuZero** removes the need for a simulator. It learns a representation $h$ (observations to latent $s^0$), dynamics $g$ ($s^{k-1},a^k\to r^k,s^k$), and prediction $f$ ($s^k\to p^k,v^k$), and runs MCTS entirely in latent space. Unrolled $K$ steps, it is trained to match observed rewards, n-step bootstrapped value targets, and MCTS policies. There is no observation-reconstruction loss (a value-equivalent model). It matched AlphaZero on Go, chess, and shogi, and set state of the art on Atari.""",
        "key_points": [
            "network gives priors p and value v; MCTS uses PUCT with priors and leaf evaluation by v (no rollouts)",
            "MCTS visit counts are an improved policy (policy improvement operator)",
            "loss (z - v)^2 - pi^T log p + L2, with z the game outcome and pi the visit distribution",
            "self-play loop; root Dirichlet noise for exploration; temperature on visit counts",
            "MuZero learns representation, dynamics (with reward), prediction; plans in latent space without reconstruction",
        ],
        "links": [{"label": "MuZero (arXiv 1911.08265)", "url": "https://arxiv.org/abs/1911.08265"}],
    },
    {
        "id": "rl-offline-cql",
        "type": "intuition",
        "track": "rl",
        "concept": "Offline RL & reward design",
        "title": "Offline RL: why Q-learning breaks, and conservative Q",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""You have a fixed dataset of transitions from some behavior policy and no environment access. Running standard Q-learning or actor-critic on it gives wildly overestimated Q-values and a useless policy. Explain the failure and propose a fix in the spirit of CQL.""",
        "answer": r"""**Distribution shift and extrapolation error.** The Bellman target $\max_{a'}Q(s',a')$ (or $a'\sim\pi$ for an actor) queries actions that never appear in the data. $Q$ at those out-of-distribution actions is arbitrary extrapolation by the function approximator. Online, acting on an overestimate produces data that corrects it; offline, that never happens. The max then selects exactly the most overestimated actions, bootstrapping propagates the error, and the policy steers toward these phantom high values.

Fixes: (a) **constrain the policy** to the behavior support (BCQ, BEAR, TD3+BC); (b) **be pessimistic** about unseen actions. CQL adds a regularizer to the TD loss:
$$\alpha\Big(\mathbb E_{s\sim D}\big[\log\textstyle\sum_a e^{Q(s,a)}\big]-\mathbb E_{(s,a)\sim D}[Q(s,a)]\Big).$$
The log-sum-exp term pushes Q down everywhere, weighted toward high-Q actions, which are often out-of-distribution. The data term pushes Q back up on actions actually taken. With enough weight, the learned Q lower-bounds the policy's true value in expectation, so improving against it is safe. (c) **Avoid querying unseen actions at all**: IQL uses expectile regression on in-sample actions only. Model-based variants (MOPO) penalize rewards by model uncertainty.

LLM analogue: offline preference optimization on a fixed dataset, and reward models exploited off their training distribution, are the same extrapolation problem.""",
        "key_points": [
            "Bellman backup queries out-of-distribution actions whose Q is arbitrary extrapolation",
            "no new data can correct overestimates; max picks the most overestimated actions; bootstrapping amplifies",
            "fixes: constrain policy to behavior support (BCQ, TD3+BC) or pessimism",
            "CQL regularizer: logsumexp_a Q(s,a) minus Q on dataset actions -> pushes OOD Q down, data Q up (lower bound)",
            "IQL avoids OOD queries via expectile regression on in-sample actions",
        ],
        "links": [{"label": "CQL (arXiv 2006.04779)", "url": "https://arxiv.org/abs/2006.04779"}],
    },
    {
        "id": "rl-potential-shaping",
        "type": "math",
        "track": "rl",
        "concept": "Offline RL & reward design",
        "title": "Potential-based reward shaping preserves optimal policies",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Show that adding $F(s,a,s')=\gamma\Phi(s')-\Phi(s)$ to every reward leaves the optimal policy unchanged. How are the shaped and original $Q^*$ related? Why are arbitrary shaping bonuses dangerous?""",
        "answer": r"""Shaped return from $s_0$:
$$\sum_t\gamma^t\big(r_t+\gamma\Phi(s_{t+1})-\Phi(s_t)\big) = \sum_t\gamma^tr_t+\sum_t\big(\gamma^{t+1}\Phi(s_{t+1})-\gamma^t\Phi(s_t)\big) = G-\Phi(s_0),$$
because the second sum telescopes (assuming $\gamma^t\Phi(s_t)\to0$, or $\Phi=0$ at terminal states). Taking expectations under any policy, starting with action $a$ in $s$: $Q'^\pi(s,a)=Q^\pi(s,a)-\Phi(s)$, and hence $Q'^*(s,a)=Q^*(s,a)-\Phi(s)$. The shift depends only on $s$, so $\arg\max_a$ is unchanged. The optimal policy is the same and every policy's ranking is preserved.

Ng, Harada & Russell (1999) also showed potential-based shaping is **necessary** for this guarantee if you know nothing about the dynamics. Non-potential bonuses can create positive-reward cycles: an agent rewarded for progress toward a goal but not penalized for moving away learns to loop. In the bicycle-riding example they discuss (from Randløv & Alstrøm), the agent learned to ride in circles. A good $\Phi\approx V^*$ makes the reward dense and speeds learning, and is equivalent to initializing $Q$ with $\Phi$.

LLM RLVR link: format, length, and partial-credit bonuses are not potential-based, so they change the optimum and can be hacked. Weight them small or validate against the true objective.""",
        "key_points": [
            "shaping terms telescope: shaped return = original return - Phi(s_0)",
            "Q'*(s,a) = Q*(s,a) - Phi(s), so argmax and optimal policy unchanged",
            "requires gamma^t Phi(s_t) -> 0 / Phi(terminal) = 0",
            "potential-based form is also necessary without knowledge of dynamics (Ng et al. 1999)",
            "non-potential bonuses create exploitable reward cycles (e.g. agent riding in circles)",
        ],
    },
    {
        "id": "rl-sparse-reward-curriculum",
        "type": "intuition",
        "track": "rl",
        "concept": "Offline RL & reward design",
        "title": "Learning from near-zero success rates",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Your agent gets reward only on full task success (e.g. a generated sorting program must pass every test), and its initial success rate is about 0. The policy gradient is essentially zero. Propose ways to get learning started, and the risk each one carries.""",
        "answer": r"""With zero successes every return is equal, so with a baseline or group normalization the gradient is **exactly** zero. The per-prompt signal scales with the reward variance, $p(1-p)$, so you want problems where $p$ is intermediate.

- **Curriculum:** start with easy instances (short arrays, few tests) where $p>0$, and raise difficulty as success rises, keeping tasks in the band of intermediate pass rate. This can be automated (prioritized level replay, teacher-student, self-generated goals). Risk: forgetting the easy cases, and a curriculum that does not transfer.
- **Dense partial credit:** fraction of tests passed, or sortedness (fewer inversions). Risk: a hackable proxy that does not share the true optimum. Keep it small, potential-based where possible, and check against the true metric.
- **Warm start:** SFT or behavior cloning on demonstrations, or distillation from a stronger model, so $p$ is non-negligible. Risk: inheriting the demonstrator's style and limits, and less discovery.
- **More samples per problem:** pass@k can be above 0 when pass@1 is about 0. Keep only informative groups (dynamic sampling) and train on the rare successes (expert iteration). Risk: compute cost and diversity collapse.
- **Hindsight relabeling (HER):** for goal-conditioned tasks, treat the achieved outcome as the goal.
- **Exploration bonuses** and **decomposition** into subgoals or verified intermediate steps.

The verifier is the asset: make it cheap, exact, and hard to game, and spend compute where the pass rate is between 0 and 1.""",
        "key_points": [
            "zero successes -> identical returns -> zero gradient; signal ~ reward variance p(1-p)",
            "curriculum keeping problems at intermediate success rate (risk: forgetting / non-transfer)",
            "dense partial credit (tests passed, inversions) risks proxy hacking unless potential-based / validated",
            "warm start via SFT/demonstrations or distillation to make p > 0",
            "more samples per prompt + keep informative groups / expert iteration; HER and exploration bonuses",
        ],
    },
    # ------------------------------------------------------------------ puzzles
    {
        "id": "rl-puzzle-two-state-value",
        "type": "puzzle",
        "track": "rl",
        "concept": "MDPs & Bellman",
        "title": "Value of a two-state cycle",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Two states A and B, one action each. From A you move to B with reward 0; from B you move to A with reward 1. With $\gamma=0.9$, what is $V(A)$? (Exact fraction or 4 decimals.)""",
        "final_answer": "90/19",
        "accept": ["4.7368", "4.737", "4.74"],
        "answer_tol": 1e-3,
        "answer": r"""Bellman equations: $V(A)=0+0.9V(B)$ and $V(B)=1+0.9V(A)$. Substituting: $V(A)=0.9+0.81V(A)$, so $V(A)=0.9/0.19=90/19\approx4.7368$ and $V(B)=1+0.9\cdot 90/19 = 100/19$. Check: the reward stream from A is $0,1,0,1,\dots$, so $V(A)=\sum_k 0.9^{2k+1} = 0.9/(1-0.81)$.""",
    },
    {
        "id": "rl-puzzle-ppo-dead-gradient",
        "type": "puzzle",
        "track": "rl",
        "concept": "Trust regions & PPO",
        "title": "Does this PPO sample get a gradient?",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""PPO-clip with $\epsilon=0.2$. One sample has advantage $\hat A=-1$ and probability ratio $\rho=0.7$. What is $\partial/\partial\rho$ of its term $\min(\rho\hat A,\ \mathrm{clip}(\rho,0.8,1.2)\hat A)$?""",
        "final_answer": "0",
        "accept": ["0.0", "zero"],
        "answer_tol": 1e-9,
        "answer": r"""$\rho\hat A=-0.7$ and $\mathrm{clip}(0.7,0.8,1.2)\cdot(-1)=-0.8$. The min is $-0.8$, which is the clipped constant, so the derivative is **0**. The action was already made less likely beyond the band, so there is no further incentive to push it down. Contrast: with $\hat A=-1$ and $\rho=1.3$, the min is the unclipped $-1.3$ and the gradient is $-1$, so PPO keeps correcting a move in the harmful direction.""",
    },
    {
        "id": "rl-puzzle-max-bias",
        "type": "puzzle",
        "track": "rl",
        "concept": "Value-based deep RL",
        "title": "Size of the maximization bias",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Two actions both have true value 0. Your estimates are independent $\mathcal N(0,1)$. What is $\mathbb E[\max(\hat Q_1,\hat Q_2)]$? Give a closed form or 4 decimals.""",
        "final_answer": "0.5642",
        "accept": ["1/sqrt(pi)", "0.564", "0.56419", "1/√π"],
        "answer_tol": 1e-3,
        "answer": r"""$\max(X,Y)=\frac{X+Y}{2}+\frac{|X-Y|}{2}$. $X-Y\sim\mathcal N(0,2)$ and $\mathbb E|Z|=\sigma\sqrt{2/\pi}$, so $\mathbb E|X-Y|=\sqrt2\sqrt{2/\pi}=2/\sqrt\pi$. Hence $\mathbb E[\max]=1/\sqrt\pi\approx0.5642$, although the true max is 0. That is the upward bias Q-learning bakes into every bootstrapped target. It grows with the number of actions (about $\sqrt{2\ln n}$ for $n$ actions) and is what Double Q-learning removes.""",
    },
]
