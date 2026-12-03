# Forward Pass content: DSA core patterns (track "dsa", ids "dsa-a-*").
# Arrays & hashing, two pointers, sliding window, stack, binary search, linked lists, trees,
# tries, heaps, intervals, greedy, bit manipulation, math & matrix, prefix sums & range queries,
# design, string matching (the last three, and the items appended at the end of the file, were added
# by the 2026-12-02 quality pass; see reports/quality/dsa.md).
#
# Hidden random tests get their expected values from independent brute-force code in this file,
# evaluated when the file is loaded, so every expected literal is cross-checked against a
# different algorithm than the reference solution.

import random
import heapq
from collections import Counter
from itertools import combinations

_R = random.Random(20261202)

# ---------------------------------------------------------------------------------------------
# Setup code shipped with items (runs before the learner's code)
# ---------------------------------------------------------------------------------------------

LIST_SETUP = r'''
class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

    def __repr__(self):
        return f"ListNode({self.val})"


def build_linked(vals):
    """[1, 2, 3] -> 1 -> 2 -> 3 (returns the head, or None for [])."""
    dummy = ListNode()
    cur = dummy
    for v in vals:
        cur.next = ListNode(v)
        cur = cur.next
    return dummy.next


def linked_to_list(head, limit=200000):
    """Head -> Python list of values (stops after `limit` nodes, so a cycle cannot hang)."""
    out = []
    while head is not None and len(out) < limit:
        out.append(head.val)
        head = head.next
    return out
'''

TREE_SETUP = r'''
from collections import deque


class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right

    def __repr__(self):
        return f"TreeNode({self.val})"


def build_tree(vals):
    """LeetCode level-order list with None for missing children -> root (None for [])."""
    if not vals or vals[0] is None:
        return None
    root = TreeNode(vals[0])
    q = deque([root])
    i = 1
    while q and i < len(vals):
        node = q.popleft()
        if i < len(vals) and vals[i] is not None:
            node.left = TreeNode(vals[i])
            q.append(node.left)
        i += 1
        if i < len(vals) and vals[i] is not None:
            node.right = TreeNode(vals[i])
            q.append(node.right)
        i += 1
    return root


def tree_to_list(root, limit=200000):
    """Root -> LeetCode level-order list (None gaps, trailing Nones stripped)."""
    out = []
    q = deque([root])
    while q and len(out) < limit:
        node = q.popleft()
        if node is None:
            out.append(None)
            continue
        out.append(node.val)
        q.append(node.left)
        q.append(node.right)
    while out and out[-1] is None:
        out.pop()
    return out
'''

RAND_SETUP = r'''
import random as _random


def rand_ints(n, lo, hi, seed):
    """Deterministic list of n ints in [lo, hi]."""
    r = _random.Random(seed)
    return [r.randint(lo, hi) for _ in range(n)]


def shuffled_range(lo, hi, seed):
    """Deterministic shuffle of range(lo, hi)."""
    a = list(range(lo, hi))
    _random.Random(seed).shuffle(a)
    return a
'''

CYCLE_SETUP = LIST_SETUP + r'''

def cycle_case(vals, pos):
    """Builds a list whose tail links to index `pos` (-1: no cycle), calls detect_cycle(head) and
    returns the index of the node it returned (-1 for None)."""
    nodes = [ListNode(v) for v in vals]
    for a, b in zip(nodes, nodes[1:]):
        a.next = b
    if pos >= 0 and nodes:
        nodes[-1].next = nodes[pos]
    links = [n.next for n in nodes]
    res = detect_cycle(nodes[0] if nodes else None)
    if any(n.next is not l for n, l in zip(nodes, links)):
        return "the list was modified"
    if res is None:
        return -1
    for i, n in enumerate(nodes):
        if n is res:
            return i
    return "returned a node that is not in the list"
'''

LCA_SETUP = TREE_SETUP + r'''

def find_node(root, val):
    stack = [root]
    while stack:
        n = stack.pop()
        if n is None:
            continue
        if n.val == val:
            return n
        stack.append(n.left)
        stack.append(n.right)
    return None


def lca_case(vals, p_val, q_val):
    """Builds the tree, finds the nodes holding p_val and q_val, calls
    lowest_common_ancestor(root, p, q) and returns the value of the node it returned."""
    root = build_tree(vals)
    ids, stack = set(), [root]
    while stack:
        n = stack.pop()
        if n is not None:
            ids.add(id(n))
            stack.append(n.left)
            stack.append(n.right)
    res = lowest_common_ancestor(root, find_node(root, p_val), find_node(root, q_val))
    if res is None or id(res) not in ids:
        return "did not return a node of the tree"
    return res.val
'''

ROTATE_SETUP = r'''

def rotated(matrix):
    """Calls rotate(matrix) and returns the same matrix object (so the rotation must be in place)."""
    rotate(matrix)
    return matrix
'''

SEARCH_ROT_SETUP = r'''

def all_rotations(max_n):
    """Every rotation of [0, 2, 4, ..., 2(n-1)] for n = 1..max_n."""
    out = []
    for n in range(1, max_n + 1):
        base = [2 * v for v in range(n)]
        for s in range(n):
            out.append(base[s:] + base[:s])
    return out
'''

_TS = {}
exec(TREE_SETUP, _TS)
_RS = {}
exec(RAND_SETUP, _RS)
rand_ints = _RS["rand_ints"]


# ---------------------------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------------------------

def _c(fn, *args):
    """Call string with repr'd literal arguments."""
    return f"{fn}(" + ", ".join(repr(a) for a in args) + ")"


def _tc(call, expected, hidden=False, **kw):
    """Test whose expected value is a Python value (embedded with repr)."""
    d = {"call": call, "expect": repr(expected)}
    if hidden:
        d["hidden"] = True
    d.update(kw)
    return d


def _te(call, expect_expr, hidden=False, **kw):
    """Test whose expected value is a Python expression string."""
    d = {"call": call, "expect": expect_expr}
    if hidden:
        d["hidden"] = True
    d.update(kw)
    return d


def _ck(call, check, hidden=False):
    d = {"call": call, "check": check}
    if hidden:
        d["hidden"] = True
    return d


def _tree(fn, vals, *extra):
    tail = "".join(", " + repr(e) for e in extra)
    return f"{fn}(build_tree({vals!r}){tail})"


def _lc(n=20, lo=-50, hi=50):
    return [_R.randint(lo, hi) for _ in range(n)]


def _ops_call(ops, args):
    return f"run_ops({ops!r}, {args!r})"


# ---------------------------------------------------------------------------------------------
# Independent brute forces (used only to compute expected values)
# ---------------------------------------------------------------------------------------------

def _two_sum_brute(a, t):
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            if a[i] + a[j] == t:
                return [i, j]


def _product_brute(a):
    out = []
    for i in range(len(a)):
        p = 1
        for j, x in enumerate(a):
            if j != i:
                p *= x
        out.append(p)
    return out


def _longest_consec_brute(a):
    s = sorted(set(a))
    best = run = 0
    for i, x in enumerate(s):
        run = run + 1 if i and s[i - 1] == x - 1 else 1
        best = max(best, run)
    return best


def _three_sum_brute(a):
    return [list(t) for t in sorted({tuple(sorted(t)) for t in combinations(a, 3) if sum(t) == 0})]


def _max_area_brute(h):
    return max((j - i) * min(h[i], h[j]) for i in range(len(h)) for j in range(i + 1, len(h)))


def _max_area_nlogn(h):
    # Answer = max_i h[i] * (farthest j with h[j] >= h[i]); process heights in decreasing groups.
    order = sorted(range(len(h)), key=lambda i: -h[i])
    best, lo, hi, k = 0, None, None, 0
    while k < len(order):
        g = k
        while g < len(order) and h[order[g]] == h[order[k]]:
            idx = order[g]
            lo = idx if lo is None else min(lo, idx)
            hi = idx if hi is None else max(hi, idx)
            g += 1
        for t in range(k, g):
            i = order[t]
            best = max(best, h[i] * max(i - lo, hi - i))
        k = g
    return best


def _trap_brute(h):
    return sum(max(0, min(max(h[:i + 1]), max(h[i:])) - h[i]) for i in range(len(h)))


def _trap_prefix(h):
    n = len(h)
    if n == 0:
        return 0
    L, Rm = h[:], h[:]
    for i in range(1, n):
        L[i] = max(L[i - 1], h[i])
    for i in range(n - 2, -1, -1):
        Rm[i] = max(Rm[i + 1], h[i])
    return sum(min(L[i], Rm[i]) - h[i] for i in range(n))


def _lls_brute(s):
    best = 0
    for i in range(len(s)):
        seen = set()
        for j in range(i, len(s)):
            if s[j] in seen:
                break
            seen.add(s[j])
            best = max(best, j - i + 1)
    return best


def _min_window_brute(s, t):
    need = Counter(t)
    for L in range(len(t), len(s) + 1):
        for i in range(len(s) - L + 1):
            if Counter(s[i:i + L]) >= need:
                return s[i:i + L]
    return ""


def _slide_brute(a, k):
    return [max(a[i:i + k]) for i in range(len(a) - k + 1)]


def _slide_heap(a, k):
    h, out = [], []
    for i, x in enumerate(a):
        heapq.heappush(h, (-x, i))
        if i >= k - 1:
            while h[0][1] <= i - k:
                heapq.heappop(h)
            out.append(-h[0][0])
    return out


def _daily_brute(t):
    out = []
    for i in range(len(t)):
        d = 0
        for j in range(i + 1, len(t)):
            if t[j] > t[i]:
                d = j - i
                break
        out.append(d)
    return out


def _hist_brute(h):
    best = 0
    for i in range(len(h)):
        m = float("inf")
        for j in range(i, len(h)):
            m = min(m, h[j])
            best = max(best, m * (j - i + 1))
    return best


def _hist_nearest(h):
    n = len(h)
    left, right, st = [-1] * n, [n] * n, []
    for i in range(n):
        while st and h[st[-1]] >= h[i]:
            st.pop()
        left[i] = st[-1] if st else -1
        st.append(i)
    st = []
    for i in range(n - 1, -1, -1):
        while st and h[st[-1]] >= h[i]:
            st.pop()
        right[i] = st[-1] if st else n
        st.append(i)
    return max((h[i] * (right[i] - left[i] - 1) for i in range(n)), default=0)


def _minstack_case(n_ops):
    ops, args, out, st = ["MinStack"], [[]], [None], []
    for _ in range(n_ops):
        op = _R.choice(["push"] if not st else ["push", "push", "pop", "top", "getMin"])
        ops.append(op)
        if op == "push":
            x = _R.randint(-5, 5)
            st.append(x)
            args.append([x])
            out.append(None)
        elif op == "pop":
            st.pop()
            args.append([])
            out.append(None)
        elif op == "top":
            args.append([])
            out.append(st[-1])
        else:
            args.append([])
            out.append(min(st))
    return ops, args, out


def _koko_brute(p, h):
    k = 1
    while sum(-(-x // k) for x in p) > h:
        k += 1
    return k


def _median_brute(a, b):
    m = sorted(a + b)
    n = len(m)
    return float(m[n // 2]) if n % 2 else (m[n // 2 - 1] + m[n // 2]) / 2


def _lru_case(n_ops, cap, keys):
    ops, args, out = ["LRUCache"], [[cap]], [None]
    order, store = [], {}  # order: least recent first
    for _ in range(n_ops):
        k = _R.randint(1, keys)
        if _R.random() < 0.5:
            v = _R.randint(0, 100)
            ops.append("put")
            args.append([k, v])
            out.append(None)
            if k in store:
                order.remove(k)
            elif len(store) == cap:
                del store[order.pop(0)]
            store[k] = v
            order.append(k)
        else:
            ops.append("get")
            args.append([k])
            if k in store:
                order.remove(k)
                order.append(k)
                out.append(store[k])
            else:
                out.append(-1)
    return ops, args, out


def _rand_tree_vals(n, lo, hi):
    TreeNode = _TS["TreeNode"]
    root = TreeNode(_R.randint(lo, hi))
    slots = [(root, "left"), (root, "right")]
    for _ in range(n - 1):
        node, side = slots.pop(_R.randrange(len(slots)))
        child = TreeNode(_R.randint(lo, hi))
        setattr(node, side, child)
        slots += [(child, "left"), (child, "right")]
    return _TS["tree_to_list"](root)


def _tree_nodes_with_parent(vals):
    root = _TS["build_tree"](vals)
    parent, nodes, stack = {id(root): None}, [], [root]
    while stack:
        n = stack.pop()
        if n is None:
            continue
        nodes.append(n)
        for ch in (n.left, n.right):
            if ch is not None:
                parent[id(ch)] = n
                stack.append(ch)
    return nodes, parent


def _path(u, v, parent):
    anc = []
    x = u
    while x is not None:
        anc.append(x)
        x = parent[id(x)]
    anc_ids = {id(a): i for i, a in enumerate(anc)}
    tail, y = [], v
    while id(y) not in anc_ids:
        tail.append(y)
        y = parent[id(y)]
    return anc[:anc_ids[id(y)] + 1] + tail[::-1]


def _max_path_brute(vals):
    nodes, parent = _tree_nodes_with_parent(vals)
    return max(sum(n.val for n in _path(u, v, parent)) for u in nodes for v in nodes)


def _diameter_brute(vals):
    nodes, parent = _tree_nodes_with_parent(vals)
    if not nodes:
        return 0
    return max(len(_path(u, v, parent)) - 1 for u in nodes for v in nodes)


def _trie_case(n_ops):
    words, ops, args, out = set(), ["Trie"], [[]], [None]
    for _ in range(n_ops):
        w = "".join(_R.choice("abc") for _ in range(_R.randint(1, 4)))
        r = _R.random()
        if r < 0.4:
            words.add(w)
            ops.append("insert")
            args.append([w])
            out.append(None)
        elif r < 0.7:
            ops.append("search")
            args.append([w])
            out.append(w in words)
        else:
            ops.append("startsWith")
            args.append([w])
            out.append(any(x.startswith(w) for x in words))
    return ops, args, out


def _word_dict_case(n_ops):
    words, ops, args, out = set(), ["WordDictionary"], [[]], [None]
    for _ in range(n_ops):
        if _R.random() < 0.45:
            w = "".join(_R.choice("ab") for _ in range(_R.randint(1, 4)))
            words.add(w)
            ops.append("addWord")
            args.append([w])
            out.append(None)
        else:
            p = "".join(_R.choice("ab..") for _ in range(_R.randint(1, 4)))
            ops.append("search")
            args.append([p])
            out.append(any(len(w) == len(p) and all(c == "." or c == d for c, d in zip(p, w)) for w in words))
    return ops, args, out


def _exist(board, word):
    R, C = len(board), len(board[0])

    def dfs(r, c, i, used):
        if board[r][c] != word[i]:
            return False
        if i == len(word) - 1:
            return True
        used.add((r, c))
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C and (nr, nc) not in used and dfs(nr, nc, i + 1, used):
                used.discard((r, c))
                return True
        used.discard((r, c))
        return False

    return any(dfs(r, c, 0, set()) for r in range(R) for c in range(C))


def _word_search_brute(board, words):
    return [w for w in words if _exist(board, w)]


def _median_stream_case(n_ops):
    ops, args, out, vals = ["MedianFinder"], [[]], [None], []
    for _ in range(n_ops):
        if not vals or _R.random() < 0.6:
            x = _R.randint(-20, 20)
            vals.append(x)
            ops.append("addNum")
            args.append([x])
            out.append(None)
        else:
            ops.append("findMedian")
            args.append([])
            out.append(_median_brute(vals, []))
    return ops, args, out


def _task_formula(tasks, n):
    cnt = Counter(tasks)
    mx = max(cnt.values())
    return max(len(tasks), (mx - 1) * (n + 1) + sum(1 for v in cnt.values() if v == mx))


def _merge_brute(iv):
    # Union-find style: overlapping (touching counts) intervals are connected.
    iv = [list(x) for x in iv]
    comps = []
    for s, e in iv:
        merged = [s, e]
        rest = []
        for c in comps:
            if max(c[0], merged[0]) <= min(c[1], merged[1]):
                merged = [min(c[0], merged[0]), max(c[1], merged[1])]
            else:
                rest.append(c)
        changed = True
        while changed:  # re-merge until stable
            changed = False
            nxt = []
            for c in rest:
                if max(c[0], merged[0]) <= min(c[1], merged[1]):
                    merged = [min(c[0], merged[0]), max(c[1], merged[1])]
                    changed = True
                else:
                    nxt.append(c)
            rest = nxt
        comps = rest + [merged]
    return sorted(comps)


def _rand_intervals(n, span=30, maxlen=8):
    out = []
    for _ in range(n):
        s = _R.randint(0, span)
        out.append([s, s + _R.randint(0, maxlen)])
    return out


def _erase_brute(iv):
    n = len(iv)
    best = 0
    for mask in range(1 << n):
        chosen = [iv[i] for i in range(n) if mask >> i & 1]
        chosen.sort()
        if all(chosen[i][1] <= chosen[i + 1][0] for i in range(len(chosen) - 1)):
            best = max(best, len(chosen))
    return n - best


def _rooms_brute(iv):
    if not iv:
        return 0
    return max(sum(1 for s, e in iv if s <= t < e) for t in {s for s, _ in iv})


def _can_jump_brute(a):
    n = len(a)
    ok = [False] * n
    ok[-1] = True
    for i in range(n - 2, -1, -1):
        ok[i] = any(ok[j] for j in range(i + 1, min(n, i + a[i] + 1)))
    return ok[0]


def _jump2_brute(a):
    n = len(a)
    d = [10 ** 9] * n
    d[0] = 0
    for i in range(n):
        for j in range(i + 1, min(n, i + a[i] + 1)):
            d[j] = min(d[j], d[i] + 1)
    return d[-1]


def _gas_valid_starts(g, c):
    n, res = len(g), []
    for s in range(n):
        tank, ok = 0, True
        for k in range(n):
            i = (s + k) % n
            tank += g[i] - c[i]
            if tank < 0:
                ok = False
                break
        if ok:
            res.append(s)
    return res


def _spiral_brute(m):
    R, C = len(m), len(m[0])
    seen = [[False] * C for _ in range(R)]
    dirs = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    r = c = d = 0
    out = []
    for _ in range(R * C):
        out.append(m[r][c])
        seen[r][c] = True
        nr, nc = r + dirs[d][0], c + dirs[d][1]
        if not (0 <= nr < R and 0 <= nc < C) or seen[nr][nc]:
            d = (d + 1) % 4
            nr, nc = r + dirs[d][0], c + dirs[d][1]
        r, c = nr, nc
    return out


# ---------------------------------------------------------------------------------------------
# Pre-generated random cases
# ---------------------------------------------------------------------------------------------

_TWO_SUM_IN = [11, 75, 25, -10, 41, 63, 1]
assert sum(1 for i in range(7) for j in range(i + 1, 7) if _TWO_SUM_IN[i] + _TWO_SUM_IN[j] == 66) == 1

# top-k with a unique answer: distinct counts per value
_TOPK_VALS = list(range(-9, 11))
_TOPK_COUNTS = _R.sample(range(1, 21), len(_TOPK_VALS))
_TOPK_NUMS = [v for v, c in zip(_TOPK_VALS, _TOPK_COUNTS) for _ in range(c)]
_R.shuffle(_TOPK_NUMS)
_TOPK_EXP = [v for v, c in sorted(zip(_TOPK_VALS, _TOPK_COUNTS), key=lambda vc: -vc[1])[:7]]

_PROD_IN = _lc(11, -3, 3)
_CONSEC_IN = _lc(40, -30, 30)
_3SUM_IN = _lc(25, -8, 8)
_AREA_IN = _lc(40, 0, 30)
_AREA_STRESS = _max_area_nlogn(rand_ints(100000, 0, 10000, 21))
_TRAP_IN = _lc(40, 0, 12)
_TRAP_STRESS = _trap_prefix(rand_ints(100000, 0, 10000, 7))
_LLS_IN = "".join(_R.choice("abcdefgh") for _ in range(200))
_MINWIN_S = "".join(_R.choice("abcd") for _ in range(60))
_MINWIN_T = "".join(_R.choice("abcd") for _ in range(5))
_SLIDE_IN = _lc(40, -20, 20)
_SLIDE_STRESS = _slide_heap(rand_ints(100000, -10000, 10000, 13), 50000)
_SLIDE_W = sum((i + 1) * v for i, v in enumerate(_SLIDE_STRESS))
_DAILY_IN = _lc(60, 30, 50)
_HIST_IN = _lc(40, 0, 15)
_HIST_STRESS = _hist_nearest(rand_ints(100000, 0, 10000, 3))
_MINSTACK = _minstack_case(60)
_KOKO_PILES = [_lc(_R.randint(1, 8), 1, 40) for _ in range(6)]
_KOKO_IN = [(p, _R.randint(len(p), len(p) * 4)) for p in _KOKO_PILES]
_MED_IN = []
for _ in range(20):
    _a = sorted(_lc(_R.randint(0, 6), -20, 20))
    _b = sorted(_lc(_R.randint(0 if _a else 1, 6), -20, 20))
    _MED_IN.append((_a, _b))
_MERGEK_IN = [sorted(_lc(_R.randint(0, 6), -10, 10)) for _ in range(30)]
_LRU1 = _lru_case(80, 3, 6)
_LRU2 = _lru_case(120, 1, 3)
_MAXPATH_TREES = [_rand_tree_vals(_R.randint(1, 25), -10, 10) for _ in range(6)]
_SER_TREE = _rand_tree_vals(40, -1000, 1000)
_TRIE = _trie_case(80)
_WORDDICT = _word_dict_case(80)
_WS_BOARD = [[_R.choice("abc") for _ in range(4)] for _ in range(4)]
_WS_WORDS = sorted({"".join(_R.choice("abc") for _ in range(_R.randint(1, 7))) for _ in range(40)})
_KTH_STRESS = sorted(rand_ints(100000, -10 ** 4, 10 ** 4, 9), reverse=True)[12345 - 1]
_KTH_IN = _lc(30, -50, 50)
_MEDSTREAM = _median_stream_case(60)
_TASKS_IN = [([_R.choice("ABCDE") for _ in range(_R.randint(1, 15))], _R.randint(0, 4)) for _ in range(8)]
_MERGE_IN = _rand_intervals(15)
_INSERT_IN = [(_merge_brute(_rand_intervals(8, 40, 4)), sorted([_R.randint(0, 44), _R.randint(0, 44)])) for _ in range(6)]
_ERASE_IN = _rand_intervals(11, 20, 6)
_ERASE_IN = [[s, e + 1] if s == e else [s, e] for s, e in _ERASE_IN]  # LeetCode: start < end
_ROOMS_IN = [[s, e + 1] if s == e else [s, e] for s, e in _rand_intervals(15, 30, 10)]
_JUMP_IN = [_lc(_R.randint(1, 12), 0, 3) for _ in range(12)]
_JUMP2_IN = [_lc(_R.randint(1, 15), 1, 4) for _ in range(10)]
_GAS_IN = []
while len(_GAS_IN) < 10:
    _n = _R.randint(1, 7)
    _g, _co = _lc(_n, 0, 6), _lc(_n, 0, 6)
    _v = _gas_valid_starts(_g, _co)
    if len(_v) <= 1 and (len(_v) == 1) == (len(_GAS_IN) % 2 == 0):
        _GAS_IN.append((_g, _co, _v[0] if _v else -1))
_SN_BASE = _R.sample(range(-1000, 1001), 15)
_SN_IN = _SN_BASE + _SN_BASE[:-1]
_R.shuffle(_SN_IN)
_SN2_BASE = _R.sample(range(-1000, 1001), 12)
_SN2_IN = _SN2_BASE[:-1] * 3 + [_SN2_BASE[-1]]
_R.shuffle(_SN2_IN)
_ROT5 = [[_R.randint(-9, 9) for _ in range(5)] for _ in range(5)]
_SPIRAL_45 = [[r * 5 + c for c in range(5)] for r in range(4)]
_SPIRAL_RAND = [[_R.randint(0, 99) for _ in range(3)] for _ in range(6)]


# ---------------------------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------------------------

ITEMS = [
    # ============================== Arrays & hashing ==============================
    {
        "id": "dsa-a-two-sum",
        "timeout": 30,
        "type": "code",
        "track": "dsa",
        "concept": "Arrays & hashing",
        "title": "Two sum (return indices)",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement `two_sum(nums: List[int], target: int) -> List[int]`.

Return the pair of indices `[i, j]` with `i < j` and `nums[i] + nums[j] == target`. Exactly one such pair exists. An index cannot be used twice, but two equal values at different indices may pair up.

**Example**
```
two_sum([2, 7, 11, 15], 9)  ->  [0, 1]      # 2 + 7 = 9
```

**Constraints:** $2 \le n \le 10^5$; values and `target` in $[-10^9, 10^9]$. Target $O(n)$ time.""",
        "starter": "def two_sum(nums: List[int], target: int) -> List[int]:\n    pass\n",
        "solution": r'''def two_sum(nums: List[int], target: int) -> List[int]:
    seen = {}                      # value -> index of an earlier occurrence
    for j, x in enumerate(nums):
        i = seen.get(target - x)
        if i is not None:
            return [i, j]
        seen[x] = j
    return []
''',
        "tests": [
            _tc("two_sum([2, 7, 11, 15], 9)", [0, 1]),
            _tc("two_sum([3, 2, 4], 6)", [1, 2]),
            _tc("two_sum([-1, -2, -3, -4, -5], -8)", [2, 4]),
            _tc("two_sum([3, 3], 6)", [0, 1], hidden=True),
            _tc("two_sum([0, 4, 3, 0], 0)", [0, 3], hidden=True),
            _tc(_c("two_sum", _TWO_SUM_IN, 66), _two_sum_brute(_TWO_SUM_IN, 66), hidden=True),
            _tc("two_sum([2 * i for i in range(50000)] + [3], 100001)", [49999, 50000], hidden=True),
        ],
        "answer": r"""**Approach.** One pass with a hash map `value -> index`. At index `j`, look up the complement `target - nums[j]` among *earlier* elements; if present return `[seen[complement], j]`, else record `nums[j]`.

**Complexity.** $O(n)$ time, $O(n)$ space.

**Pitfalls.**
- Look up *before* inserting. Inserting first lets an element pair with itself when `target = 2·x`; looking up first still handles `[3, 3]` correctly.
- Sort + two pointers is $O(n\log n)$ and loses the original indices unless you sort `(value, index)` pairs.
- The $O(n^2)$ double loop times out at $n = 10^5$.""",
        "hints": ["For each element there is exactly one partner value that works.", "Keep a dict of values seen so far; check it before inserting the current one."],
        "links": [{"label": "LeetCode 1", "url": "https://leetcode.com/problems/two-sum/"}],
    },
    {
        "id": "dsa-a-group-anagrams",
        "type": "code",
        "track": "dsa",
        "concept": "Arrays & hashing",
        "title": "Group anagrams",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `group_anagrams(strs: List[str]) -> List[List[str]]`.

Partition the strings into groups of anagrams (same multiset of letters). Return the groups in any order; the strings inside a group may also be in any order. Keep duplicates (two copies of `"a"` go in the same group twice).

**Example**
```
group_anagrams(["eat", "tea", "tan", "ate", "nat", "bat"])
  ->  [["bat"], ["nat", "tan"], ["ate", "eat", "tea"]]   (any order)
```

**Constraints:** $1 \le n \le 10^4$, each string has length $0..100$, lowercase English letters only.""",
        "starter": "def group_anagrams(strs: List[str]) -> List[List[str]]:\n    pass\n",
        "solution": r'''def group_anagrams(strs: List[str]) -> List[List[str]]:
    groups = defaultdict(list)
    for s in strs:
        cnt = [0] * 26
        for ch in s:
            cnt[ord(ch) - 97] += 1
        groups[tuple(cnt)].append(s)
    return list(groups.values())
''',
        "tests": [
            _tc(_c("group_anagrams", ["eat", "tea", "tan", "ate", "nat", "bat"]), [["bat"], ["nat", "tan"], ["ate", "eat", "tea"]], unordered_deep=True),
            _tc(_c("group_anagrams", [""]), [[""]], unordered_deep=True),
            _tc(_c("group_anagrams", ["a"]), [["a"]], unordered_deep=True),
            _tc(_c("group_anagrams", ["ab", "ba", "abc", "cab", "bca", "x"]), [["ab", "ba"], ["abc", "bca", "cab"], ["x"]], hidden=True, unordered_deep=True),
            _tc(_c("group_anagrams", ["a", "a", "b"]), [["a", "a"], ["b"]], hidden=True, unordered_deep=True),
            _tc(_c("group_anagrams", ["ac", "bb", "ca"]), [["ac", "ca"], ["bb"]], hidden=True, unordered_deep=True),
            _tc(_c("group_anagrams", ["abbbbbbbbbbb", "aaaaaaaaaaab", "", "bbbbbbbbbbba"]), [["abbbbbbbbbbb", "bbbbbbbbbbba"], ["aaaaaaaaaaab"], [""]], hidden=True, unordered_deep=True),
        ],
        "answer": r"""**Approach.** Map each string to a canonical key and bucket by key in a `defaultdict(list)`. Key options: `tuple(sorted(s))` ($O(k\log k)$ per string) or the 26-letter count vector as a tuple ($O(k)$ per string).

**Complexity.** $O(n k)$ with count keys ($O(nk\log k)$ with sorted keys), $O(nk)$ space.

**Pitfalls.**
- Lists are unhashable: convert the count vector to a tuple.
- Lossy keys collide: the sum of character codes (`"ac"` vs `"bb"`) or the *set* of letters (`"abbb"` vs `"aaab"`) both put non-anagrams together.
- A product of per-letter primes works in Python but overflows fixed-width ints elsewhere.""",
        "hints": ["What canonical form do all anagrams share?", "Use a tuple of 26 letter counts (or the sorted string) as a dict key."],
        "links": [{"label": "LeetCode 49", "url": "https://leetcode.com/problems/group-anagrams/"}],
    },
    {
        "id": "dsa-a-top-k-frequent",
        "type": "code",
        "track": "dsa",
        "concept": "Arrays & hashing",
        "title": "Top k frequent elements",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `top_k_frequent(nums: List[int], k: int) -> List[int]`.

Return the `k` values that occur most often in `nums`, in any order. The answer is guaranteed to be unique (no tie at the cut-off).

**Example**
```
top_k_frequent([1, 1, 1, 2, 2, 3], 2)  ->  [1, 2]
```

**Constraints:** $1 \le n \le 10^5$, $1 \le k \le$ number of distinct values. Do better than $O(n \log n)$.""",
        "starter": "def top_k_frequent(nums: List[int], k: int) -> List[int]:\n    pass\n",
        "solution": r'''def top_k_frequent(nums: List[int], k: int) -> List[int]:
    cnt = Counter(nums)
    buckets = [[] for _ in range(len(nums) + 1)]   # buckets[f] = values with frequency f
    for x, c in cnt.items():
        buckets[c].append(x)
    out = []
    for f in range(len(nums), 0, -1):
        for x in buckets[f]:
            out.append(x)
            if len(out) == k:
                return out
    return out
''',
        "tests": [
            _tc("top_k_frequent([1, 1, 1, 2, 2, 3], 2)", [1, 2], unordered=True),
            _tc("top_k_frequent([1], 1)", [1], unordered=True),
            _tc("top_k_frequent([4, 1, -1, 2, -1, 2, 3], 2)", [-1, 2], unordered=True),
            _tc("top_k_frequent([5, 5, 5, 6, 6, 7, 7, 7, 7], 3)", [5, 6, 7], hidden=True, unordered=True),
            _tc("top_k_frequent([1, 2], 2)", [1, 2], hidden=True, unordered=True),
            _tc(_c("top_k_frequent", _TOPK_NUMS, 7), _TOPK_EXP, hidden=True, unordered=True),
        ],
        "answer": r"""**Approach.** Count with a hash map, then select the top $k$ by frequency:
- **Bucket sort:** frequencies lie in $[1, n]$, so put each value in `buckets[freq]` and scan from high to low until $k$ values are collected. $O(n)$.
- **Min-heap of size $k$** over `(freq, value)`: $O(n \log k)$, good when $k \ll n$ or for streaming.
- **Quickselect** on the distinct values by frequency: $O(n)$ average.

**Complexity.** $O(n)$ time and space for buckets.

**Pitfalls.** A max-heap of all distinct values is $O(n + u\log u)$-ish and misses the point; with a size-$k$ heap it must be a *min*-heap so the smallest of the current top-$k$ is evicted. Bucket array needs size $n+1$ (a value can occur $n$ times).""",
        "hints": ["Frequencies are integers between 1 and n.", "Bucket values by frequency, then walk buckets from the top."],
        "links": [{"label": "LeetCode 347", "url": "https://leetcode.com/problems/top-k-frequent-elements/"}],
    },
    {
        "id": "dsa-a-product-except-self",
        "type": "code",
        "track": "dsa",
        "concept": "Arrays & hashing",
        "title": "Product of array except self (no division)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `product_except_self(nums: List[int]) -> List[int]`.

Return `out` where `out[i]` is the product of every element except `nums[i]`. Do **not** use division. Use $O(n)$ time and $O(1)$ extra space beyond the output list.

**Example**
```
product_except_self([1, 2, 3, 4])  ->  [24, 12, 8, 6]
```

**Constraints:** $2 \le n \le 10^5$, $-30 \le$ `nums[i]` $\le 30$; every prefix/suffix product fits in a 32-bit int. Zeros may appear.""",
        "starter": "def product_except_self(nums: List[int]) -> List[int]:\n    pass\n",
        "solution": r'''def product_except_self(nums: List[int]) -> List[int]:
    n = len(nums)
    out = [1] * n
    pre = 1
    for i in range(n):              # out[i] = product of nums[:i]
        out[i] = pre
        pre *= nums[i]
    suf = 1
    for i in range(n - 1, -1, -1):  # multiply in product of nums[i+1:]
        out[i] *= suf
        suf *= nums[i]
    return out
''',
        "tests": [
            _tc("product_except_self([1, 2, 3, 4])", [24, 12, 8, 6]),
            _tc("product_except_self([-1, 1, 0, -3, 3])", [0, 0, 9, 0, 0]),
            _tc("product_except_self([2, 3])", [3, 2]),
            _tc("product_except_self([0, 0])", [0, 0], hidden=True),
            _tc("product_except_self([5, 0, 2])", [0, 10, 0], hidden=True),
            _tc(_c("product_except_self", _PROD_IN), _product_brute(_PROD_IN), hidden=True),
        ],
        "answer": r"""**Approach.** `out[i] = prefix(i) * suffix(i)`. First pass left-to-right writes the prefix product of `nums[:i]` into `out[i]`; second pass right-to-left multiplies in a running suffix product of `nums[i+1:]`.

**Complexity.** $O(n)$ time, $O(1)$ extra (the output array does not count).

**Pitfalls.** Division breaks with zeros: one zero means every entry except the zero's is 0; two zeros means all 0. Handling that by counting zeros works but is exactly what the "no division" rule forbids. Keep separate `pre` / `suf` accumulators; updating `pre` before writing `out[i]` shifts everything by one.""",
        "hints": ["Everything except i = everything left of i times everything right of i.", "Two passes: prefix products into the output, then a running suffix product."],
        "links": [{"label": "LeetCode 238", "url": "https://leetcode.com/problems/product-of-array-except-self/"}],
    },
    {
        "id": "dsa-a-longest-consecutive",
        "timeout": 30,
        "type": "code",
        "track": "dsa",
        "concept": "Arrays & hashing",
        "title": "Longest consecutive sequence in O(n)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `longest_consecutive(nums: List[int]) -> int`.

Return the length of the longest run of consecutive integers (`x, x+1, ..., x+L-1`) whose values all appear in `nums`. Order in the array does not matter; duplicates count once. Run in $O(n)$ time.

**Example**
```
longest_consecutive([100, 4, 200, 1, 3, 2])  ->  4      # 1, 2, 3, 4
```

**Constraints:** $0 \le n \le 10^5$, values in $[-10^9, 10^9]$.""",
        "starter": "def longest_consecutive(nums: List[int]) -> int:\n    pass\n",
        "setup": RAND_SETUP,
        "solution": r'''def longest_consecutive(nums: List[int]) -> int:
    s = set(nums)
    best = 0
    for x in s:                      # iterate the SET, not nums (duplicates)
        if x - 1 not in s:           # x starts a run
            y = x
            while y + 1 in s:
                y += 1
            best = max(best, y - x + 1)
    return best
''',
        "tests": [
            _tc("longest_consecutive([100, 4, 200, 1, 3, 2])", 4),
            _tc("longest_consecutive([0, 3, 7, 2, 5, 8, 4, 6, 0, 1])", 9),
            _tc("longest_consecutive([])", 0),
            _tc("longest_consecutive([1, 2, 0, 1])", 3, hidden=True),
            _tc(_c("longest_consecutive", _CONSEC_IN), _longest_consec_brute(_CONSEC_IN), hidden=True),
            _tc("longest_consecutive(shuffled_range(0, 100000, 1))", 100000, hidden=True),
            _tc("longest_consecutive([1] * 50000 + list(range(2, 50001)))", 50000, hidden=True),
        ],
        "answer": r"""**Approach.** Put everything in a hash set. Only start counting from a *run start* `x` (where `x - 1` is absent), then walk `x+1, x+2, ...` while present. Each value is visited by at most one walk, so total work is linear.

**Complexity.** $O(n)$ expected time, $O(n)$ space. Sorting gives a simple $O(n\log n)$ alternative (skip duplicates when scanning). Union-find over `x` and `x+1` also works.

**Pitfalls.**
- Walking from every element (not only run starts) is $O(n^2)$ on one long run.
- Iterating over `nums` instead of the set: many duplicate copies of a run start each re-walk the whole run, again $O(n^2)$.
- Duplicates must not extend the length (`[1, 2, 0, 1]` is 3).""",
        "hints": ["Use a hash set for O(1) membership.", "Only begin counting at x when x - 1 is not in the set."],
        "links": [{"label": "LeetCode 128", "url": "https://leetcode.com/problems/longest-consecutive-sequence/"}],
    },

    # ============================== Two pointers ==============================
    {
        "id": "dsa-a-three-sum",
        "type": "code",
        "track": "dsa",
        "concept": "Two pointers",
        "title": "3Sum: all unique zero-sum triplets",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `three_sum(nums: List[int]) -> List[List[int]]`.

Return every distinct triplet of values `[a, b, c]` taken from three different indices with `a + b + c == 0`. No duplicate triplets (as multisets). Triplets and the values inside each may be in any order.

**Example**
```
three_sum([-1, 0, 1, 2, -1, -4])  ->  [[-1, -1, 2], [-1, 0, 1]]
```

**Constraints:** $3 \le n \le 3000$, values in $[-10^5, 10^5]$. Target $O(n^2)$.""",
        "starter": "def three_sum(nums: List[int]) -> List[List[int]]:\n    pass\n",
        "solution": r'''def three_sum(nums: List[int]) -> List[List[int]]:
    a = sorted(nums)
    n = len(a)
    res = []
    for i in range(n - 2):
        if a[i] > 0:
            break                              # smallest value positive: no more zero sums
        if i > 0 and a[i] == a[i - 1]:
            continue                           # skip duplicate anchors
        lo, hi = i + 1, n - 1
        while lo < hi:
            s = a[i] + a[lo] + a[hi]
            if s < 0:
                lo += 1
            elif s > 0:
                hi -= 1
            else:
                res.append([a[i], a[lo], a[hi]])
                lo += 1
                hi -= 1
                while lo < hi and a[lo] == a[lo - 1]:
                    lo += 1
                while lo < hi and a[hi] == a[hi + 1]:
                    hi -= 1
    return res
''',
        "tests": [
            _tc("three_sum([-1, 0, 1, 2, -1, -4])", [[-1, -1, 2], [-1, 0, 1]], unordered_deep=True),
            _tc("three_sum([0, 1, 1])", [], unordered_deep=True),
            _tc("three_sum([0, 0, 0])", [[0, 0, 0]], unordered_deep=True),
            _tc("three_sum([0, 0, 0, 0])", [[0, 0, 0]], hidden=True, unordered_deep=True),
            _tc("three_sum([-2, 0, 1, 1, 2])", [[-2, 0, 2], [-2, 1, 1]], hidden=True, unordered_deep=True),
            _tc(_c("three_sum", _3SUM_IN), _three_sum_brute(_3SUM_IN), hidden=True, unordered_deep=True),
        ],
        "answer": r"""**Approach.** Sort. For each anchor index `i` (skipping equal anchors), solve two-sum for `-a[i]` on `a[i+1:]` with two pointers: move `lo` up if the sum is too small, `hi` down if too large. On a hit, record it and advance both pointers past equal values.

**Complexity.** $O(n^2)$ time, $O(1)$ extra besides the output (sorting aside). Early exit when `a[i] > 0`.

**Pitfalls.**
- Duplicates: skip equal anchors *and* equal `lo`/`hi` values after a hit; otherwise `[0,0,0,0]` yields `[0,0,0]` several times.
- Deduplicating with a set of tuples works but hides the reasoning and costs memory.
- Hash-set variant per anchor is also $O(n^2)$ but messier to dedupe.
- Generalisation: $k$-sum is $O(n^{k-1})$ by recursing down to this two-pointer base case.""",
        "hints": ["Sort first; fix the smallest element of the triplet.", "For each anchor, run a two-pointer two-sum on the suffix and skip equal neighbours."],
        "links": [{"label": "LeetCode 15", "url": "https://leetcode.com/problems/3sum/"}],
    },
    {
        "id": "dsa-a-container-water",
        "timeout": 30,
        "type": "code",
        "track": "dsa",
        "concept": "Two pointers",
        "title": "Container with most water",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `max_area(height: List[int]) -> int`.

Vertical lines stand at x = 0..n-1 with heights `height[i]`. Pick two lines `i < j`; together with the x-axis they hold water of area `(j - i) * min(height[i], height[j])`. Return the maximum area.

**Example**
```
max_area([1, 8, 6, 2, 5, 4, 8, 3, 7])  ->  49      # lines 1 and 8: 7 * min(8, 7)
```

**Constraints:** $2 \le n \le 10^5$, $0 \le$ `height[i]` $\le 10^4$. Target $O(n)$.""",
        "starter": "def max_area(height: List[int]) -> int:\n    pass\n",
        "setup": RAND_SETUP,
        "solution": r'''def max_area(height: List[int]) -> int:
    i, j = 0, len(height) - 1
    best = 0
    while i < j:
        best = max(best, (j - i) * min(height[i], height[j]))
        if height[i] < height[j]:   # the shorter side can never do better with a narrower partner
            i += 1
        else:
            j -= 1
    return best
''',
        "tests": [
            _tc("max_area([1, 8, 6, 2, 5, 4, 8, 3, 7])", 49),
            _tc("max_area([1, 1])", 1),
            _tc("max_area([4, 3, 2, 1, 4])", 16),
            _tc("max_area([1, 2, 1])", 2, hidden=True),
            _tc(_c("max_area", _AREA_IN), _max_area_brute(_AREA_IN), hidden=True),
            _tc("max_area(rand_ints(100000, 0, 10000, 21))", _AREA_STRESS, hidden=True),
        ],
        "answer": r"""**Approach.** Two pointers at both ends. Record the area, then move the pointer at the *shorter* line inward.

**Why it is correct.** Suppose `height[i] <= height[j]`. Every pair `(i, j')` with `i < j' < j` has width smaller than `j - i` and height at most `height[i]`, so none beats the pair just recorded. Index `i` can be discarded for good. Each step discards one index, so all $O(n^2)$ pairs are implicitly covered.

**Complexity.** $O(n)$ time, $O(1)$ space.

**Pitfalls.** Moving the taller pointer (or both) can skip the optimum. With equal heights either move is safe (both lines are then dominated). Not the same as trapping rain water: here only the two chosen walls matter, lines in between do not block.""",
        "hints": ["Start with the widest container.", "Which pointer can be discarded without losing the optimum: the taller or the shorter line?"],
        "links": [{"label": "LeetCode 11", "url": "https://leetcode.com/problems/container-with-most-water/"}],
    },
    {
        "id": "dsa-a-trapping-rain-water",
        "timeout": 30,
        "type": "code",
        "track": "dsa",
        "concept": "Two pointers",
        "title": "Trapping rain water",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Implement `trap(height: List[int]) -> int`.

`height` is an elevation map of unit-width bars. Return the total units of water trapped after rain. Water above bar `i` rises to `min(max(height[:i+1]), max(height[i:])) - height[i]`.

**Example**
```
trap([0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1])  ->  6
```

**Constraints:** $0 \le n \le 10^5$, $0 \le$ `height[i]` $\le 10^4$. Target $O(n)$ time and $O(1)$ extra space.""",
        "starter": "def trap(height: List[int]) -> int:\n    pass\n",
        "setup": RAND_SETUP,
        "solution": r'''def trap(height: List[int]) -> int:
    i, j = 0, len(height) - 1
    lmax = rmax = water = 0
    while i < j:
        if height[i] < height[j]:
            # some bar at or right of j is >= lmax, so water at i is bounded by lmax
            lmax = max(lmax, height[i])
            water += lmax - height[i]
            i += 1
        else:
            rmax = max(rmax, height[j])
            water += rmax - height[j]
            j -= 1
    return water
''',
        "tests": [
            _tc("trap([0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1])", 6),
            _tc("trap([4, 2, 0, 3, 2, 5])", 9),
            _tc("trap([])", 0),
            _tc("trap([5, 4, 3, 2, 1])", 0, hidden=True),
            _tc("trap([2, 0, 2])", 2, hidden=True),
            _tc(_c("trap", _TRAP_IN), _trap_brute(_TRAP_IN), hidden=True),
            _tc("trap(rand_ints(100000, 0, 10000, 7))", _TRAP_STRESS, hidden=True),
        ],
        "answer": r"""**Approach.** Water at `i` is `min(Lmax(i), Rmax(i)) - h[i]`.
- **Prefix/suffix maxima:** two arrays, $O(n)$ time and space.
- **Two pointers ($O(1)$ space):** keep `lmax` over `h[..i]` and `rmax` over `h[j..]`, and always advance the side with the lower bar. Invariant: the left pointer only ever passed bars that were lower than some bar at or right of the current right pointer. So when `h[i] < h[j]`, `lmax` (attained at some passed bar or at `i`) is at most the true right max of `i`, hence `min(Lmax(i), Rmax(i)) = lmax` and `i` is settled with `lmax - h[i]`. Symmetric for `j`.
- **Monotonic stack:** pop bars lower than the current one and add water layer by layer (bounded by the popped bar's two neighbours).

**Complexity.** $O(n)$ time; $O(1)$ space for two pointers.

**Pitfalls.** The per-bar scan for left and right maxima is $O(n^2)$. Using `lmax`/`rmax` from the wrong side, or updating the max *after* adding water (negative contributions). Edges never hold water.""",
        "hints": ["Water above bar i depends only on the tallest bar to its left and to its right.", "With pointers at both ends, the side with the lower bar is limited by its own running max."],
        "links": [{"label": "LeetCode 42", "url": "https://leetcode.com/problems/trapping-rain-water/"}],
    },

    # ============================== Sliding window ==============================
    {
        "id": "dsa-a-longest-substring-no-repeat",
        "type": "code",
        "track": "dsa",
        "concept": "Sliding window",
        "title": "Longest substring without repeating characters",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `length_of_longest_substring(s: str) -> int`.

Return the length of the longest contiguous substring of `s` in which no character repeats.

**Example**
```
length_of_longest_substring("abcabcbb")  ->  3      # "abc"
```

**Constraints:** $0 \le |s| \le 5\cdot 10^4$; letters, digits, symbols and spaces. Target $O(n)$.""",
        "starter": "def length_of_longest_substring(s: str) -> int:\n    pass\n",
        "solution": r'''def length_of_longest_substring(s: str) -> int:
    last = {}            # char -> last index seen
    left = best = 0
    for r, ch in enumerate(s):
        if ch in last and last[ch] >= left:   # repeat inside the current window
            left = last[ch] + 1
        last[ch] = r
        best = max(best, r - left + 1)
    return best
''',
        "tests": [
            _tc('length_of_longest_substring("abcabcbb")', 3),
            _tc('length_of_longest_substring("bbbbb")', 1),
            _tc('length_of_longest_substring("pwwkew")', 3),
            _tc('length_of_longest_substring("")', 0, hidden=True),
            _tc('length_of_longest_substring("abba")', 2, hidden=True),
            _tc('length_of_longest_substring("dvdf")', 3, hidden=True),
            _tc('length_of_longest_substring(" ")', 1, hidden=True),
            _tc(_c("length_of_longest_substring", _LLS_IN), _lls_brute(_LLS_IN), hidden=True),
        ],
        "answer": r"""**Approach.** Sliding window `[left, r]` with no repeats. Store the last index of each character. When `s[r]` was last seen at `p >= left`, jump `left = p + 1`. Answer is the max window width.

**Complexity.** $O(n)$ time, $O(\min(n, |\Sigma|))$ space.

**Pitfalls.**
- `left` must never move backwards: `"abba"` — at the final `a`, its last index 0 is outside the window `[2, 3]`; jumping to 1 would be wrong. Guard with `last[ch] >= left` (or `left = max(left, last[ch] + 1)`).
- The set-based variant (shrink one step at a time while `s[r]` is in the set) is also $O(n)$ amortised; restarting the scan from each start is $O(n^2)$.""",
        "hints": ["Maintain a window that never contains a duplicate.", "Remember the last index of each character; jump the left edge past it, but never backwards."],
        "links": [{"label": "LeetCode 3", "url": "https://leetcode.com/problems/longest-substring-without-repeating-characters/"}],
    },
    {
        "id": "dsa-a-min-window-substring",
        "type": "code",
        "track": "dsa",
        "concept": "Sliding window",
        "title": "Minimum window substring",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Implement `min_window(s: str, t: str) -> str`.

Return the shortest contiguous substring of `s` that contains every character of `t` **with multiplicity** (if `t` has two `a`s, the window needs at least two). Return `""` if none exists. If several shortest windows exist, return the leftmost. Case-sensitive.

**Example**
```
min_window("ADOBECODEBANC", "ABC")  ->  "BANC"
```

**Constraints:** $1 \le |s|, |t| \le 10^5$, English letters. Target $O(|s| + |t|)$.""",
        "starter": "def min_window(s: str, t: str) -> str:\n    pass\n",
        "solution": r'''def min_window(s: str, t: str) -> str:
    if len(t) > len(s):
        return ""
    need = Counter(t)          # need[c] > 0: still missing; < 0: surplus inside window
    missing = len(t)
    left = 0
    best_len, best_l = float("inf"), 0
    for r, ch in enumerate(s):
        if need[ch] > 0:
            missing -= 1
        need[ch] -= 1
        if missing == 0:
            while need[s[left]] < 0:          # drop surplus chars from the left
                need[s[left]] += 1
                left += 1
            if r - left + 1 < best_len:
                best_len, best_l = r - left + 1, left
            need[s[left]] += 1                 # break the window to look for the next one
            missing += 1
            left += 1
    return "" if best_len == float("inf") else s[best_l:best_l + best_len]
''',
        "tests": [
            _tc('min_window("ADOBECODEBANC", "ABC")', "BANC"),
            _tc('min_window("a", "a")', "a"),
            _tc('min_window("a", "aa")', ""),
            _tc('min_window("ab", "b")', "b", hidden=True),
            _tc('min_window("aaflslflsldkalskaaa", "aaa")', _min_window_brute("aaflslflsldkalskaaa", "aaa"), hidden=True),
            _tc('min_window("cabwefgewcwaefgcf", "cae")', _min_window_brute("cabwefgewcwaefgcf", "cae"), hidden=True),
            _tc('min_window("aA", "A")', "A", hidden=True),
            _tc(_c("min_window", _MINWIN_S, _MINWIN_T), _min_window_brute(_MINWIN_S, _MINWIN_T), hidden=True),
        ],
        "answer": r"""**Approach.** Variable sliding window with a deficit counter. `need = Counter(t)`, `missing = len(t)`. Extend `r`; when `need[s[r]] > 0` it fills a real requirement so `missing -= 1`; always `need[s[r]] -= 1` (negative = surplus). When `missing == 0`, shrink from the left while the left char is surplus, record the window, then release the left char to search for the next one.

**Complexity.** $O(|s| + |t|)$ time (each index enters and leaves once), $O(|\Sigma|)$ space.

**Pitfalls.**
- Multiplicity: a set of required chars is wrong for `t = "aa"`.
- Checking "does the window cover t" by comparing full counters each step is $O(|\Sigma|)$ per step; the single `missing` counter makes it $O(1)$.
- Only decrement `missing` when the char was still needed, otherwise surplus copies fake progress.
- Leftmost tie-break comes free from updating only on strictly shorter windows.""",
        "hints": ["Expand right until the window covers t, then shrink left as far as possible.", "Track one integer: how many characters of t are still missing (with multiplicity)."],
        "links": [{"label": "LeetCode 76", "url": "https://leetcode.com/problems/minimum-window-substring/"}],
    },
    {
        "id": "dsa-a-sliding-window-max",
        "timeout": 30,
        "type": "code",
        "track": "dsa",
        "concept": "Sliding window",
        "title": "Sliding window maximum (monotonic deque)",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Implement `max_sliding_window(nums: List[int], k: int) -> List[int]`.

A window of size `k` slides from the left end of `nums` to the right end one step at a time. Return the maximum of each of the `n - k + 1` windows.

**Example**
```
max_sliding_window([1, 3, -1, -3, 5, 3, 6, 7], 3)  ->  [3, 3, 5, 5, 6, 7]
```

**Constraints:** $1 \le k \le n \le 10^5$, values in $[-10^4, 10^4]$. Target $O(n)$ (an $O(nk)$ scan is too slow when $k \approx n/2$).""",
        "starter": "def max_sliding_window(nums: List[int], k: int) -> List[int]:\n    pass\n",
        "setup": RAND_SETUP,
        "solution": r'''def max_sliding_window(nums: List[int], k: int) -> List[int]:
    dq = deque()        # indices; nums[dq] strictly decreasing from front to back
    out = []
    for i, x in enumerate(nums):
        while dq and nums[dq[-1]] <= x:   # dominated: older and not larger
            dq.pop()
        dq.append(i)
        if dq[0] <= i - k:                # front slid out of the window
            dq.popleft()
        if i >= k - 1:
            out.append(nums[dq[0]])
    return out
''',
        "tests": [
            _tc("max_sliding_window([1, 3, -1, -3, 5, 3, 6, 7], 3)", [3, 3, 5, 5, 6, 7]),
            _tc("max_sliding_window([1], 1)", [1]),
            _tc("max_sliding_window([1, -1], 1)", [1, -1]),
            _tc("max_sliding_window([9, 11], 2)", [11], hidden=True),
            _tc("max_sliding_window([7, 2, 4], 2)", [7, 4], hidden=True),
            _tc(_c("max_sliding_window", _SLIDE_IN, 5), _slide_brute(_SLIDE_IN, 5), hidden=True),
            _ck("max_sliding_window(rand_ints(100000, -10000, 10000, 13), 50000)",
                f"len(out) == 50001 and sum((i + 1) * v for i, v in enumerate(out)) == {_SLIDE_W}", hidden=True),
        ],
        "answer": r"""**Approach.** Monotonic deque of indices whose values decrease front to back. For each new `x`: pop from the back every index with value `<= x` (it can never be a future max while `x` is in the window), push `i`, pop the front if it left the window, and the front is the current max.

**Complexity.** $O(n)$ time (each index pushed and popped at most once), $O(k)$ space.

**Alternatives.** Max-heap with lazy deletion of out-of-window indices: $O(n\log n)$. Block decomposition: prefix max within blocks of size $k$ plus suffix max, answer `max(suffix[i], prefix[i+k-1])`, also $O(n)$.

**Pitfalls.** Storing values instead of indices makes expiry ambiguous with duplicates. Evicting the front by comparing values rather than indices. Popping with `<` vs `<=` both work for correctness; `<=` keeps the deque smaller.""",
        "hints": ["An element smaller than a newer element can never again be a window max.", "Keep indices in a deque with decreasing values; the front is the answer."],
        "links": [{"label": "LeetCode 239", "url": "https://leetcode.com/problems/sliding-window-maximum/"}],
    },

    # ============================== Stack ==============================
    {
        "id": "dsa-a-valid-parentheses",
        "type": "code",
        "track": "dsa",
        "concept": "Stack",
        "title": "Valid parentheses",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `is_valid(s: str) -> bool`.

`s` contains only the characters `()[]{}`. Return `True` iff every bracket is closed by the same type, in the correct order (properly nested). The empty string is valid.

**Example**
```
is_valid("{[]}")  ->  True
is_valid("([)]")  ->  False
```

**Constraints:** $0 \le |s| \le 10^4$.""",
        "starter": "def is_valid(s: str) -> bool:\n    pass\n",
        "solution": r'''def is_valid(s: str) -> bool:
    match = {")": "(", "]": "[", "}": "{"}
    st = []
    for ch in s:
        if ch in match:
            if not st or st[-1] != match[ch]:
                return False
            st.pop()
        else:
            st.append(ch)
    return not st
''',
        "tests": [
            _tc('is_valid("()[]{}")', True),
            _tc('is_valid("(]")', False),
            _tc('is_valid("{[]}")', True),
            _tc('is_valid("([)]")', False),
            _tc('is_valid("(")', False, hidden=True),
            _tc('is_valid("]")', False, hidden=True),
            _tc('is_valid("")', True, hidden=True),
            _tc("is_valid('(' * 5000 + ')' * 5000)", True, hidden=True),
            _tc("is_valid('(' * 5000 + ')' * 4999)", False, hidden=True),
        ],
        "answer": r"""**Approach.** Push opening brackets on a stack; on a closing bracket, the top must be its matching opener (pop it), otherwise fail. Valid iff the stack is empty at the end.

**Complexity.** $O(n)$ time, $O(n)$ space.

**Pitfalls.** Popping from an empty stack on a leading closer (`"]"`); forgetting the final emptiness check (`"("`); counting each bracket type separately ignores nesting order (`"([)]"`). Repeatedly deleting `"()"`, `"[]"`, `"{}"` substrings is $O(n^2)$.""",
        "hints": ["The most recently opened bracket must be closed first."],
        "links": [{"label": "LeetCode 20", "url": "https://leetcode.com/problems/valid-parentheses/"}],
    },
    {
        "id": "dsa-a-daily-temperatures",
        "timeout": 30,
        "type": "code",
        "track": "dsa",
        "concept": "Stack",
        "title": "Daily temperatures (next greater element)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `daily_temperatures(temps: List[int]) -> List[int]`.

For each day `i`, return how many days you wait until a **strictly** warmer day; 0 if there is none.

**Example**
```
daily_temperatures([73, 74, 75, 71, 69, 72, 76, 73])  ->  [1, 1, 4, 2, 1, 1, 0, 0]
```

**Constraints:** $1 \le n \le 10^5$, $30 \le$ `temps[i]` $\le 100$. Target $O(n)$.""",
        "starter": "def daily_temperatures(temps: List[int]) -> List[int]:\n    pass\n",
        "solution": r'''def daily_temperatures(temps: List[int]) -> List[int]:
    ans = [0] * len(temps)
    st = []                         # indices with non-increasing temperatures
    for i, t in enumerate(temps):
        while st and temps[st[-1]] < t:
            j = st.pop()
            ans[j] = i - j
        st.append(i)
    return ans
''',
        "tests": [
            _tc("daily_temperatures([73, 74, 75, 71, 69, 72, 76, 73])", [1, 1, 4, 2, 1, 1, 0, 0]),
            _tc("daily_temperatures([30, 40, 50, 60])", [1, 1, 1, 0]),
            _tc("daily_temperatures([50, 50, 50])", [0, 0, 0]),
            _tc("daily_temperatures([30, 60, 90])", [1, 1, 0], hidden=True),
            _tc(_c("daily_temperatures", _DAILY_IN), _daily_brute(_DAILY_IN), hidden=True),
            _te("daily_temperatures([50] * 100000 + [51])", "list(range(100000, 0, -1)) + [0]", hidden=True),
        ],
        "answer": r"""**Approach.** Monotonic stack of indices still waiting for a warmer day (temperatures non-increasing from bottom to top). For each day `i`, pop every index whose temperature is strictly lower and set its answer to `i - j`; then push `i`.

**Complexity.** $O(n)$ time (each index pushed/popped once), $O(n)$ space.

**Alternative.** Scan right-to-left and, for each `i`, jump along `j = i+1, j += ans[j]` until warmer: also amortised $O(n)$, $O(1)$ extra. Since temperatures are bounded (71 values), a "next occurrence of each temperature" table gives $O(71 n)$.

**Pitfalls.** Strictly warmer: pop on `<`, not `<=` (equal days do not count). The naive forward scan is $O(n^2)$ on long plateaus.""",
        "hints": ["Keep the days that are still waiting for a warmer day.", "A warmer day resolves every waiting day colder than it: pop them from a stack."],
        "links": [{"label": "LeetCode 739", "url": "https://leetcode.com/problems/daily-temperatures/"}],
    },
    {
        "id": "dsa-a-largest-rectangle",
        "timeout": 30,
        "type": "code",
        "track": "dsa",
        "concept": "Stack",
        "title": "Largest rectangle in a histogram",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Implement `largest_rectangle_area(heights: List[int]) -> int`.

Bars of width 1 have heights `heights[i]`. Return the area of the largest axis-aligned rectangle that fits entirely inside the histogram.

**Example**
```
largest_rectangle_area([2, 1, 5, 6, 2, 3])  ->  10      # bars 5 and 6, height 5, width 2
```

**Constraints:** $1 \le n \le 10^5$, $0 \le$ `heights[i]` $\le 10^4$. Target $O(n)$.""",
        "starter": "def largest_rectangle_area(heights: List[int]) -> int:\n    pass\n",
        "setup": RAND_SETUP,
        "solution": r'''def largest_rectangle_area(heights: List[int]) -> int:
    h = list(heights) + [0]          # sentinel flushes the stack at the end
    st = [-1]                        # indices with increasing heights; -1 is a left sentinel
    best = 0
    for i in range(len(h)):
        while st[-1] != -1 and h[st[-1]] >= h[i]:
            top = st.pop()
            width = i - st[-1] - 1   # bar `top` extends from st[-1]+1 to i-1
            best = max(best, h[top] * width)
        st.append(i)
    return best
''',
        "tests": [
            _tc("largest_rectangle_area([2, 1, 5, 6, 2, 3])", 10),
            _tc("largest_rectangle_area([2, 4])", 4),
            _tc("largest_rectangle_area([2, 2, 2])", 6),
            _tc("largest_rectangle_area([1])", 1, hidden=True),
            _tc("largest_rectangle_area([0, 0])", 0, hidden=True),
            _tc(_c("largest_rectangle_area", _HIST_IN), _hist_brute(_HIST_IN), hidden=True),
            _tc("largest_rectangle_area(list(range(1, 100001)))", 2500050000, hidden=True),
            _tc("largest_rectangle_area(rand_ints(100000, 0, 10000, 3))", _HIST_STRESS, hidden=True),
        ],
        "answer": r"""**Approach.** For each bar, the best rectangle *using its full height* spans from the nearest strictly-lower bar on the left to the nearest strictly-lower bar on the right. A stack of indices with increasing heights finds both: when bar `i` is lower than the top, the top's right boundary is `i` and its left boundary is the new top after popping. Width = `i - st[-1] - 1`. Append a 0-height sentinel to flush the stack; keep `-1` as a left sentinel.

**Complexity.** $O(n)$ time, $O(n)$ space.

**Pitfalls.**
- Forgetting to flush the stack at the end (increasing input like `[1, 2, 3]` never pops).
- Width off by one: use the index *below* the popped element, not the popped index itself.
- Equal heights: popping on `>=` gives an underestimated width for earlier equal bars, but the last one of the run gets the full width, so the max is still right.
- Brute force over all `(i, j)` with a running min is $O(n^2)$. Divide and conquer on the min is $O(n\log n)$ with a segment tree. This routine is the core of "maximal rectangle in a binary matrix".""",
        "hints": ["Fix a bar as the shortest one in the rectangle: how far can it extend?", "A stack of increasing heights gives each bar its nearest smaller neighbours when it is popped."],
        "links": [{"label": "LeetCode 84", "url": "https://leetcode.com/problems/largest-rectangle-in-histogram/"}],
    },
    {
        "id": "dsa-a-min-stack",
        "type": "code",
        "track": "dsa",
        "concept": "Stack",
        "title": "Min stack (simulate operations)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Simulate a stack that also reports its minimum in $O(1)$.

Implement `run_ops(ops: List[str], args: List[list]) -> list`. `ops[k]` is an operation name and `args[k]` its argument list; return one output per operation:
- `"MinStack"`, `[]`: create an empty stack → `None`
- `"push"`, `[x]`: push `x` → `None`
- `"pop"`, `[]`: remove the top → `None`
- `"top"`, `[]`: → the top value
- `"getMin"`, `[]`: → the minimum value in the stack

`pop`, `top` and `getMin` are only called on a non-empty stack. Every operation must be $O(1)$.

**Example**
```
ops  = ["MinStack", "push", "push", "push", "getMin", "pop", "top", "getMin"]
args = [[], [-2], [0], [-3], [], [], [], []]
run_ops(ops, args)  ->  [None, None, None, None, -3, None, 0, -2]
```

**Constraints:** up to $3\cdot 10^4$ operations, values fit in 32-bit ints.""",
        "starter": "def run_ops(ops: List[str], args: List[list]) -> list:\n    pass\n",
        "solution": r'''def run_ops(ops: List[str], args: List[list]) -> list:
    out = []
    st = []                         # (value, min of stack up to and including this value)
    for op, a in zip(ops, args):
        if op == "MinStack":
            st = []
            out.append(None)
        elif op == "push":
            x = a[0]
            st.append((x, x if not st else min(x, st[-1][1])))
            out.append(None)
        elif op == "pop":
            st.pop()
            out.append(None)
        elif op == "top":
            out.append(st[-1][0])
        else:                       # getMin
            out.append(st[-1][1])
    return out
''',
        "tests": [
            _tc(_ops_call(["MinStack", "push", "push", "push", "getMin", "pop", "top", "getMin"], [[], [-2], [0], [-3], [], [], [], []]),
                [None, None, None, None, -3, None, 0, -2]),
            _tc(_ops_call(["MinStack", "push", "push", "push", "pop", "getMin", "top"], [[], [2], [1], [1], [], [], []]),
                [None, None, None, None, None, 1, 1]),
            _tc(_ops_call(["MinStack", "push", "getMin", "push", "getMin", "pop", "getMin"], [[], [5], [], [7], [], [], []]),
                [None, None, 5, None, 5, None, 5], hidden=True),
            _tc(_ops_call(_MINSTACK[0], _MINSTACK[1]), _MINSTACK[2], hidden=True),
        ],
        "answer": r"""**Approach.** Store with each element the minimum of the stack up to it: push `(x, min(x, prev_min))`. `getMin` reads the top's second field; `pop` automatically restores the previous minimum.

**Complexity.** $O(1)$ per operation, $O(n)$ space.

**Variants.** A second stack that only stores new minima saves space; push onto it when `x <= current min` (note the `<=`). The $O(1)$-extra-space trick stores `2x - min` encodings when `x < min`, but needs care with overflow in fixed-width languages.

**Pitfalls.** With a separate min-stack, pushing only on strict `<` breaks with duplicate minima: push 1, push 1, pop → the min-stack lost its 1. A single running `min` variable cannot be restored after popping the minimum.""",
        "hints": ["After a pop, how would you know the previous minimum?", "Remember, for each stack element, the minimum at the moment it was pushed."],
        "links": [{"label": "LeetCode 155", "url": "https://leetcode.com/problems/min-stack/"}],
    },

    # ============================== Binary search ==============================
    {
        "id": "dsa-a-search-rotated",
        "type": "code",
        "track": "dsa",
        "concept": "Binary search",
        "title": "Search in a rotated sorted array",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `search_rotated(nums: List[int], target: int) -> int`.

`nums` is a strictly increasing array of **distinct** integers that has been rotated at an unknown pivot (e.g. `[0,1,2,4,5,6,7]` → `[4,5,6,7,0,1,2]`; rotation by 0 is allowed). Return the index of `target`, or `-1` if absent, in $O(\log n)$.

**Example**
```
search_rotated([4, 5, 6, 7, 0, 1, 2], 0)  ->  4
search_rotated([4, 5, 6, 7, 0, 1, 2], 3)  ->  -1
```

**Constraints:** $1 \le n \le 5000$, values in $[-10^4, 10^4]$.""",
        "starter": "def search_rotated(nums: List[int], target: int) -> int:\n    pass\n",
        "setup": SEARCH_ROT_SETUP,
        "solution": r'''def search_rotated(nums: List[int], target: int) -> int:
    lo, hi = 0, len(nums) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if nums[mid] == target:
            return mid
        if nums[lo] <= nums[mid]:                 # left half [lo, mid] is sorted
            if nums[lo] <= target < nums[mid]:
                hi = mid - 1
            else:
                lo = mid + 1
        else:                                     # right half [mid, hi] is sorted
            if nums[mid] < target <= nums[hi]:
                lo = mid + 1
            else:
                hi = mid - 1
    return -1
''',
        "tests": [
            _tc("search_rotated([4, 5, 6, 7, 0, 1, 2], 0)", 4),
            _tc("search_rotated([4, 5, 6, 7, 0, 1, 2], 3)", -1),
            _tc("search_rotated([3, 1], 1)", 1),
            _tc("search_rotated([1], 0)", -1, hidden=True),
            _tc("search_rotated([5, 1, 3], 5)", 0, hidden=True),
            _te("[search_rotated(r, t) for r in all_rotations(9) for t in range(-1, 2 * len(r) + 1)]",
                "[(r.index(t) if t in r else -1) for r in all_rotations(9) for t in range(-1, 2 * len(r) + 1)]", hidden=True),
        ],
        "answer": r"""**Approach.** Modified binary search. At every step at least one of `[lo, mid]` and `[mid, hi]` is sorted; detect which by comparing `nums[lo] <= nums[mid]`. If the target lies in the sorted half's value range, recurse there; otherwise go to the other half.

**Complexity.** $O(\log n)$ time, $O(1)$ space.

**Alternative.** First binary-search the pivot (index of the minimum: compare `nums[mid]` with `nums[hi]`), then do a normal binary search on the correct side, or search with indices shifted by the pivot.

**Pitfalls.**
- `<=` in `nums[lo] <= nums[mid]`: when `lo == mid` (two elements) the left half is the single element and counts as sorted; using `<` misroutes `[3, 1]`.
- Range checks must be half-open on the `mid` side (`target < nums[mid]`) because `mid` was already tested.
- With duplicates allowed (LeetCode 81) the sorted-half test fails when `nums[lo] == nums[mid] == nums[hi]`; you shrink both ends and the worst case becomes $O(n)$.""",
        "hints": ["After splitting at mid, at least one half is sorted.", "Decide whether the target is inside the sorted half's range."],
        "links": [{"label": "LeetCode 33", "url": "https://leetcode.com/problems/search-in-rotated-sorted-array/"}],
    },
    {
        "id": "dsa-a-koko-bananas",
        "timeout": 30,
        "type": "code",
        "track": "dsa",
        "concept": "Binary search",
        "title": "Koko eating bananas (binary search on the answer)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `min_eating_speed(piles: List[int], h: int) -> int`.

There are `piles[i]` bananas in pile `i`. Each hour Koko picks one pile and eats up to `k` bananas from it (if the pile has fewer, she finishes it and waits for the hour to end). Return the smallest integer speed `k` that lets her finish all piles within `h` hours.

**Example**
```
min_eating_speed([3, 6, 7, 11], 8)  ->  4      # hours at k=4: 1 + 2 + 2 + 3 = 8
```

**Constraints:** $1 \le n \le 10^4$, $n \le h \le 10^9$, $1 \le$ `piles[i]` $\le 10^9$.""",
        "starter": "def min_eating_speed(piles: List[int], h: int) -> int:\n    pass\n",
        "solution": r'''def min_eating_speed(piles: List[int], h: int) -> int:
    lo, hi = 1, max(piles)              # speed max(piles) always works since h >= n
    while lo < hi:
        mid = (lo + hi) // 2
        hours = sum((p + mid - 1) // mid for p in piles)
        if hours <= h:
            hi = mid                    # feasible: try slower
        else:
            lo = mid + 1
    return lo
''',
        "tests": [
            _tc("min_eating_speed([3, 6, 7, 11], 8)", 4),
            _tc("min_eating_speed([30, 11, 23, 4, 20], 5)", 30),
            _tc("min_eating_speed([30, 11, 23, 4, 20], 6)", 23),
            _tc("min_eating_speed([1000000000], 2)", 500000000, hidden=True),
            _tc("min_eating_speed([312884470], 312884469)", 2, hidden=True),
            _te("[min_eating_speed(p, h) for p, h in " + repr(_KOKO_IN) + "]", repr([_koko_brute(p, h) for p, h in _KOKO_IN]), hidden=True),
            _tc("min_eating_speed([10 ** 9] * 10 ** 4, 10 ** 9)", 10000, hidden=True),
        ],
        "answer": r"""**Approach.** Binary search on the answer. `hours(k) = sum(ceil(p / k))` is non-increasing in `k`, so feasibility `hours(k) <= h` is monotone. Search the smallest feasible `k` in `[1, max(piles)]`.

**Complexity.** $O(n \log \max p)$ time, $O(1)$ space (about 30 iterations of an $O(n)$ check).

**Pitfalls.**
- Integer ceiling: `(p + k - 1) // k` or `-(-p // k)`; float `math.ceil(p / k)` can misround for large values in other languages.
- Lower bound is 1, not `min(piles)`; upper bound `max(piles)` suffices because `h >= n`.
- Loop invariant: with `lo < hi`, `hi = mid` on success, `lo = mid + 1` on failure; mixing conventions causes infinite loops or off-by-one.
- A linear scan over `k` is up to $10^9$ checks.""",
        "hints": ["If speed k works, does every speed above k work too?", "Binary search the smallest feasible k; the check is a sum of ceilings."],
        "links": [{"label": "LeetCode 875", "url": "https://leetcode.com/problems/koko-eating-bananas/"}],
    },
    {
        "id": "dsa-a-median-two-sorted",
        "type": "code",
        "track": "dsa",
        "concept": "Binary search",
        "title": "Median of two sorted arrays in O(log(min(m, n)))",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Implement `find_median_sorted_arrays(a: List[int], b: List[int]) -> float`.

`a` and `b` are sorted ascending (either may be empty, not both). Return the median of their union as a float, in $O(\log(\min(m, n)))$ time without merging.

**Example**
```
find_median_sorted_arrays([1, 3], [2])     ->  2.0
find_median_sorted_arrays([1, 2], [3, 4])  ->  2.5
```

**Constraints:** $0 \le m, n \le 1000$, $1 \le m + n$, values in $[-10^6, 10^6]$.""",
        "starter": "def find_median_sorted_arrays(a: List[int], b: List[int]) -> float:\n    pass\n",
        "solution": r'''def find_median_sorted_arrays(a: List[int], b: List[int]) -> float:
    if len(a) > len(b):
        a, b = b, a                      # binary search over the shorter array
    m, n = len(a), len(b)
    half = (m + n + 1) // 2              # size of the left part
    NEG, POS = float("-inf"), float("inf")
    lo, hi = 0, m
    while lo <= hi:
        i = (lo + hi) // 2               # take i from a, half - i from b
        j = half - i
        a_l = a[i - 1] if i > 0 else NEG
        a_r = a[i] if i < m else POS
        b_l = b[j - 1] if j > 0 else NEG
        b_r = b[j] if j < n else POS
        if a_l <= b_r and b_l <= a_r:    # valid partition
            if (m + n) % 2:
                return float(max(a_l, b_l))
            return (max(a_l, b_l) + min(a_r, b_r)) / 2.0
        if a_l > b_r:
            hi = i - 1
        else:
            lo = i + 1
    raise ValueError("inputs must be sorted")
''',
        "tests": [
            _tc("find_median_sorted_arrays([1, 3], [2])", 2.0),
            _tc("find_median_sorted_arrays([1, 2], [3, 4])", 2.5),
            _tc("find_median_sorted_arrays([], [1])", 1.0),
            _tc("find_median_sorted_arrays([2], [])", 2.0, hidden=True),
            _tc("find_median_sorted_arrays([0, 0], [0, 0])", 0.0, hidden=True),
            _tc("find_median_sorted_arrays([1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11])", 6.0, hidden=True),
            _te("[find_median_sorted_arrays(a, b) for a, b in " + repr(_MED_IN) + "]", repr([_median_brute(a, b) for a, b in _MED_IN]), hidden=True),
        ],
        "answer": r"""**Approach.** Partition both arrays so the left parts together hold `half = (m+n+1)//2` elements: take `i` from `a` and `j = half - i` from `b`. The partition is correct iff `a[i-1] <= b[j]` and `b[j-1] <= a[i]` (use $\pm\infty$ past the ends). Binary search `i` over `[0, m]` on the shorter array: if `a[i-1] > b[j]`, `i` is too large; otherwise too small. Median = max of left maxes (odd total) or the average of max-left and min-right (even).

**Complexity.** $O(\log \min(m, n))$ time, $O(1)$ space.

**Pitfalls.**
- Search the shorter array, otherwise `j` can go negative or exceed `n`.
- Sentinels at the boundaries (`i = 0`, `i = m`, `j = 0`, `j = n`); one empty array must work.
- Use `half = (m+n+1)//2` so the odd case's median is the max of the left part.
- The general tool is "k-th smallest of two sorted arrays" by discarding $k/2$ elements per step, $O(\log(m+n))$. Merging is $O(m+n)$ and misses the point.""",
        "hints": ["The median splits the union into a left half and a right half.", "Choose how many elements the left half takes from the shorter array; binary search that count."],
        "links": [{"label": "LeetCode 4", "url": "https://leetcode.com/problems/median-of-two-sorted-arrays/"}],
    },

    # ============================== Linked list ==============================
    {
        "id": "dsa-a-reverse-list",
        "type": "code",
        "track": "dsa",
        "concept": "Linked list",
        "title": "Reverse a singly linked list",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `reverse_list(head: Optional[ListNode]) -> Optional[ListNode]`.

Reverse the list in place and return the new head.

Predefined: `ListNode(val, next)`. Tests build lists with `build_linked([1, 2, 3])` and read them with `linked_to_list(head)`.

**Example**
```
linked_to_list(reverse_list(build_linked([1, 2, 3, 4, 5])))  ->  [5, 4, 3, 2, 1]
```

**Constraints:** $0 \le n \le 5000$. Use $O(1)$ extra space (Python's default recursion limit is 1000 frames).""",
        "starter": "def reverse_list(head: Optional[ListNode]) -> Optional[ListNode]:\n    pass\n",
        "setup": LIST_SETUP,
        "solution": r'''def reverse_list(head: Optional[ListNode]) -> Optional[ListNode]:
    prev = None
    while head is not None:
        nxt = head.next
        head.next = prev
        prev = head
        head = nxt
    return prev
''',
        "tests": [
            _tc("linked_to_list(reverse_list(build_linked([1, 2, 3, 4, 5])))", [5, 4, 3, 2, 1]),
            _tc("linked_to_list(reverse_list(build_linked([1, 2])))", [2, 1]),
            _tc("linked_to_list(reverse_list(build_linked([])))", []),
            _tc("linked_to_list(reverse_list(build_linked([7])))", [7], hidden=True),
            _te("linked_to_list(reverse_list(build_linked(list(range(5000)))))", "list(range(4999, -1, -1))", hidden=True),
        ],
        "answer": r"""**Approach.** Iterate with three references: save `nxt = head.next`, point `head.next` back to `prev`, then advance `prev = head`, `head = nxt`. Return `prev`.

**Complexity.** $O(n)$ time, $O(1)$ space. The recursive version (`reverse(head.next)` then `head.next.next = head; head.next = None`) is $O(n)$ stack and overflows Python's default recursion limit at $n = 5000$.

**Pitfalls.** Losing the rest of the list by overwriting `head.next` before saving it; forgetting to cut the old head's `next` in the recursive version, which creates a 2-cycle. Sub-list variants (reverse between positions, k-group) use the same step plus a dummy head.""",
        "hints": ["Walk the list once, flipping one pointer per node.", "Save next before you overwrite it."],
        "links": [{"label": "LeetCode 206", "url": "https://leetcode.com/problems/reverse-linked-list/"}],
    },
    {
        "id": "dsa-a-merge-k-lists",
        "type": "code",
        "track": "dsa",
        "concept": "Linked list",
        "title": "Merge k sorted linked lists",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Implement `merge_k_lists(lists: List[Optional[ListNode]]) -> Optional[ListNode]`.

Each list is sorted ascending. Merge all of them into one sorted list and return its head (reusing the nodes is fine).

Predefined: `ListNode`, `build_linked(vals)`, `linked_to_list(head)`.

**Example**
```
linked_to_list(merge_k_lists([build_linked(x) for x in [[1, 4, 5], [1, 3, 4], [2, 6]]]))
  ->  [1, 1, 2, 3, 4, 4, 5, 6]
```

**Constraints:** $0 \le k \le 10^4$, total nodes $N \le 10^4$, values in $[-10^4, 10^4]$. Target $O(N \log k)$.""",
        "starter": "def merge_k_lists(lists: List[Optional[ListNode]]) -> Optional[ListNode]:\n    pass\n",
        "setup": LIST_SETUP,
        "solution": r'''def merge_k_lists(lists: List[Optional[ListNode]]) -> Optional[ListNode]:
    heap = [(node.val, i, node) for i, node in enumerate(lists) if node is not None]
    heapq.heapify(heap)               # (value, list index, node): index breaks ties
    dummy = tail = ListNode()
    while heap:
        _, i, node = heapq.heappop(heap)
        tail.next = node
        tail = node
        if node.next is not None:
            heapq.heappush(heap, (node.next.val, i, node.next))
    tail.next = None
    return dummy.next
''',
        "tests": [
            _tc("linked_to_list(merge_k_lists([build_linked(x) for x in [[1, 4, 5], [1, 3, 4], [2, 6]]]))", [1, 1, 2, 3, 4, 4, 5, 6]),
            _tc("linked_to_list(merge_k_lists([]))", []),
            _tc("linked_to_list(merge_k_lists([build_linked([])]))", []),
            _tc("linked_to_list(merge_k_lists([build_linked(x) for x in [[], [1]]]))", [1], hidden=True),
            _tc("linked_to_list(merge_k_lists([build_linked(x) for x in [[1, 1], [1, 1], [1]]]))", [1, 1, 1, 1, 1], hidden=True),
            _tc("linked_to_list(merge_k_lists([build_linked(x) for x in " + repr(_MERGEK_IN) + "]))", sorted(v for x in _MERGEK_IN for v in x), hidden=True),
        ],
        "answer": r"""**Approach.** Min-heap holding the current head of each non-empty list. Pop the smallest, append it to the output, push its successor.

**Complexity.** $O(N \log k)$ time, $O(k)$ heap space. **Divide and conquer** (merge lists pairwise in rounds, like merge sort) is also $O(N\log k)$ with $O(1)$ extra besides recursion. Merging one list at a time into an accumulator is $O(Nk)$.

**Pitfalls.**
- Python compares tuples element-wise: with equal values `heapq` falls through to comparing `ListNode`s and raises `TypeError`. Put a unique tiebreaker (list index or a counter) before the node.
- Skip empty lists (`None`) when seeding the heap.
- Use a dummy head to avoid special-casing the first node.""",
        "hints": ["At each step the next output node is the smallest among the k current heads.", "Keep the heads in a min-heap; add a tiebreaker so nodes are never compared."],
        "links": [{"label": "LeetCode 23", "url": "https://leetcode.com/problems/merge-k-sorted-lists/"}],
    },
    {
        "id": "dsa-a-lru-cache",
        "type": "code",
        "track": "dsa",
        "concept": "Design",
        "title": "LRU cache (simulate operations)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Simulate a least-recently-used cache with $O(1)$ `get` and `put`.

Implement `run_ops(ops: List[str], args: List[list]) -> list`, returning one output per operation:
- `"LRUCache"`, `[capacity]`: create an empty cache → `None`
- `"get"`, `[key]`: → the value if present (this counts as a use), else `-1`
- `"put"`, `[key, value]`: insert or update (counts as a use); if this makes the size exceed `capacity`, evict the least recently used key → `None`

**Example**
```
ops  = ["LRUCache", "put", "put", "get", "put", "get", "put", "get", "get", "get"]
args = [[2], [1, 1], [2, 2], [1], [3, 3], [2], [4, 4], [1], [3], [4]]
run_ops(ops, args)  ->  [None, None, None, 1, None, -1, None, -1, 3, 4]
```

**Constraints:** $1 \le$ capacity $\le 3000$, keys and values in $[0, 10^4]$, up to $2\cdot 10^5$ operations. Implement the structure yourself (interviewers usually rule out `OrderedDict`).""",
        "starter": "def run_ops(ops: List[str], args: List[list]) -> list:\n    pass\n",
        "solution": r'''def run_ops(ops: List[str], args: List[list]) -> list:
    class Node:
        __slots__ = ("key", "val", "prev", "next")

        def __init__(self, key=0, val=0):
            self.key, self.val = key, val
            self.prev = self.next = None

    head, tail = Node(), Node()          # sentinels: head.next is MRU, tail.prev is LRU
    table, cap, out = {}, 0, []

    def unlink(node):
        node.prev.next, node.next.prev = node.next, node.prev

    def push_front(node):
        node.prev, node.next = head, head.next
        head.next.prev = node
        head.next = node

    for op, a in zip(ops, args):
        if op == "LRUCache":
            cap, table = a[0], {}
            head.next, tail.prev = tail, head
            out.append(None)
        elif op == "get":
            node = table.get(a[0])
            if node is None:
                out.append(-1)
            else:
                unlink(node)
                push_front(node)
                out.append(node.val)
        else:                                # put
            key, val = a
            node = table.get(key)
            if node is not None:
                node.val = val
                unlink(node)
            else:
                if len(table) == cap:
                    lru = tail.prev
                    unlink(lru)
                    del table[lru.key]
                node = Node(key, val)
                table[key] = node
            push_front(node)
            out.append(None)
    return out
''',
        "tests": [
            _tc(_ops_call(["LRUCache", "put", "put", "get", "put", "get", "put", "get", "get", "get"],
                          [[2], [1, 1], [2, 2], [1], [3, 3], [2], [4, 4], [1], [3], [4]]),
                [None, None, None, 1, None, -1, None, -1, 3, 4]),
            _tc(_ops_call(["LRUCache", "put", "get", "put", "get", "get"], [[1], [2, 1], [2], [3, 2], [2], [3]]),
                [None, None, 1, None, -1, 2]),
            _tc(_ops_call(["LRUCache", "put", "put", "put", "put", "get", "get"], [[2], [2, 1], [1, 1], [2, 3], [4, 1], [1], [2]]),
                [None, None, None, None, None, -1, 3], hidden=True),
            _tc(_ops_call(*_LRU1[:2]), _LRU1[2], hidden=True),
            _tc(_ops_call(*_LRU2[:2]), _LRU2[2], hidden=True),
        ],
        "answer": r"""**Approach.** Hash map `key -> node` plus a doubly linked list ordered by recency, with head/tail sentinels. `get`: look up, move the node to the front. `put`: update and move to front, or create at the front; if over capacity, unlink `tail.prev` and delete its key from the map (that is why nodes store their key).

**Complexity.** $O(1)$ per operation, $O(\text{capacity})$ space.

**Pitfalls.**
- Updating an existing key must refresh its recency and must not evict anything.
- `get` also refreshes recency.
- Evict *before* or *after* inserting consistently: evicting when `len == cap` before inserting a new key is correct; evicting on update of an existing key is a bug.
- Singly linked list makes unlink $O(n)$. A Python list with `remove` is $O(n)$ per op.
- In Python, `OrderedDict.move_to_end` / `popitem(last=False)` is the one-liner; know the manual version too.""",
        "hints": ["You need O(1) lookup and O(1) reordering.", "Hash map to nodes of a doubly linked list kept in recency order; sentinels remove edge cases."],
        "links": [{"label": "LeetCode 146", "url": "https://leetcode.com/problems/lru-cache/"}],
    },
    {
        "id": "dsa-a-cycle-start",
        "type": "code",
        "track": "dsa",
        "concept": "Linked list",
        "title": "Linked list cycle: find where it starts",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `detect_cycle(head: Optional[ListNode]) -> Optional[ListNode]`.

Return the node where the cycle begins, or `None` if the list has no cycle. Do not modify the list. Use $O(1)$ extra space.

Tests call the predefined helper `cycle_case(vals, pos)`: it builds a list from `vals` whose tail links to index `pos` (`-1`: no cycle), calls your function, and returns the **index** of the node you returned (`-1` for `None`). Node identity matters, not value.

**Example**
```
cycle_case([3, 2, 0, -4], 1)  ->  1      # tail -4 links back to the node holding 2
```

**Constraints:** $0 \le n \le 10^4$.""",
        "starter": "def detect_cycle(head: Optional[ListNode]) -> Optional[ListNode]:\n    pass\n",
        "setup": CYCLE_SETUP,
        "solution": r'''def detect_cycle(head: Optional[ListNode]) -> Optional[ListNode]:
    slow = fast = head
    while fast is not None and fast.next is not None:
        slow = slow.next
        fast = fast.next.next
        if slow is fast:                 # met inside the cycle
            p = head
            while p is not slow:         # distance head->start == distance meet->start (mod cycle)
                p = p.next
                slow = slow.next
            return p
    return None
''',
        "tests": [
            _tc("cycle_case([3, 2, 0, -4], 1)", 1),
            _tc("cycle_case([1, 2], 0)", 0),
            _tc("cycle_case([1], -1)", -1),
            _tc("cycle_case([1], 0)", 0, hidden=True),
            _tc("cycle_case([], -1)", -1, hidden=True),
            _tc("cycle_case([1, 1, 1, 1], 2)", 2, hidden=True),
            _tc("cycle_case(list(range(1, 11)), 9)", 9, hidden=True),
            _tc("cycle_case(list(range(1000)), 337)", 337, hidden=True),
            _tc("cycle_case(list(range(1000)), -1)", -1, hidden=True),
        ],
        "answer": r"""**Approach.** Floyd's tortoise and hare. Slow moves 1, fast moves 2; they meet inside the cycle iff one exists. Then restart one pointer at `head` and move both 1 step at a time; they meet at the cycle start.

**Why.** Let $a$ = distance head→start, $b$ = start→meeting point, $c$ = cycle length. At the meeting, fast has walked twice as far: $2(a+b) = a + b + kc$, so $a = kc - b$. Walking $a$ steps from the meeting point lands exactly on the start, which is also where the pointer from `head` arrives after $a$ steps.

**Complexity.** $O(n)$ time, $O(1)$ space. A visited set is $O(n)$ space.

**Pitfalls.** Compare nodes by identity (`is`), not by value (duplicates). Check `fast and fast.next` before advancing. Marking nodes (e.g. overwriting values) violates "do not modify".""",
        "hints": ["Fast and slow pointers detect the cycle.", "After they meet, the distance from head to the start equals the distance from the meeting point to the start (mod cycle length)."],
        "links": [{"label": "LeetCode 142", "url": "https://leetcode.com/problems/linked-list-cycle-ii/"}],
    },

    # ============================== Trees ==============================
    {
        "id": "dsa-a-level-order",
        "type": "code",
        "track": "dsa",
        "concept": "Trees",
        "title": "Binary tree level-order traversal",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `level_order(root: Optional[TreeNode]) -> List[List[int]]`.

Return the node values level by level, left to right within a level.

Predefined: `TreeNode`, `build_tree(level_order_list)`, `tree_to_list(root)`.

**Example**
```
level_order(build_tree([3, 9, 20, None, None, 15, 7]))  ->  [[3], [9, 20], [15, 7]]
```

**Constraints:** up to 2000 nodes.""",
        "starter": "def level_order(root: Optional[TreeNode]) -> List[List[int]]:\n    pass\n",
        "setup": TREE_SETUP,
        "solution": r'''def level_order(root: Optional[TreeNode]) -> List[List[int]]:
    if root is None:
        return []
    out, q = [], deque([root])
    while q:
        level = []
        for _ in range(len(q)):          # exactly the nodes of the current level
            node = q.popleft()
            level.append(node.val)
            if node.left is not None:
                q.append(node.left)
            if node.right is not None:
                q.append(node.right)
        out.append(level)
    return out
''',
        "tests": [
            _tc(_tree("level_order", [3, 9, 20, None, None, 15, 7]), [[3], [9, 20], [15, 7]]),
            _tc(_tree("level_order", [1]), [[1]]),
            _tc(_tree("level_order", []), []),
            _tc(_tree("level_order", [1, 2, 3, 4, None, None, 5]), [[1], [2, 3], [4, 5]], hidden=True),
            _tc(_tree("level_order", [1, None, 2, None, 3]), [[1], [2], [3]], hidden=True),
            _tc(_tree("level_order", [1, 2, 3, 4, 5, 6, 7, None, None, 8]), [[1], [2, 3], [4, 5, 6, 7], [8]], hidden=True),
        ],
        "answer": r"""**Approach.** BFS with a queue. At the start of each round the queue holds exactly one level; snapshot `len(q)`, pop that many nodes, collect their values, and enqueue their children.

**Complexity.** $O(n)$ time, $O(w)$ space for the queue (up to $n/2$).

**Pitfalls.** Iterating `while q` without the per-level size mixes levels. `list.pop(0)` is $O(n)$ per pop; use `collections.deque`. DFS with a `depth` argument that appends to `out[depth]` also works. Variants: zigzag (reverse every other level), right-side view (last of each level), averages per level.""",
        "hints": ["Breadth-first search with a queue.", "Process the queue one level at a time by recording its length first."],
        "links": [{"label": "LeetCode 102", "url": "https://leetcode.com/problems/binary-tree-level-order-traversal/"}],
    },
    {
        "id": "dsa-a-validate-bst",
        "type": "code",
        "track": "dsa",
        "concept": "Trees",
        "title": "Validate a binary search tree",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `is_valid_bst(root: Optional[TreeNode]) -> bool`.

Return `True` iff the tree is a strict BST: for every node, **all** values in its left subtree are strictly smaller and **all** values in its right subtree are strictly larger. An empty tree is valid.

Predefined: `TreeNode`, `build_tree(level_order_list)`, `tree_to_list(root)`.

**Example**
```
is_valid_bst(build_tree([2, 1, 3]))                     ->  True
is_valid_bst(build_tree([5, 1, 4, None, None, 3, 6]))   ->  False
```

**Constraints:** up to $10^4$ nodes, values in $[-2^{31}, 2^{31}-1]$, height at most 500.""",
        "starter": "def is_valid_bst(root: Optional[TreeNode]) -> bool:\n    pass\n",
        "setup": TREE_SETUP,
        "solution": r'''def is_valid_bst(root: Optional[TreeNode]) -> bool:
    stack = [(root, float("-inf"), float("inf"))]   # node must lie strictly inside (lo, hi)
    while stack:
        node, lo, hi = stack.pop()
        if node is None:
            continue
        if not (lo < node.val < hi):
            return False
        stack.append((node.left, lo, node.val))
        stack.append((node.right, node.val, hi))
    return True
''',
        "tests": [
            _tc(_tree("is_valid_bst", [2, 1, 3]), True),
            _tc(_tree("is_valid_bst", [5, 1, 4, None, None, 3, 6]), False),
            _tc(_tree("is_valid_bst", [5, 4, 6, None, None, 3, 7]), False),
            _tc(_tree("is_valid_bst", [2, 2, 2]), False, hidden=True),
            _tc(_tree("is_valid_bst", [1, 1]), False, hidden=True),
            _tc(_tree("is_valid_bst", [-2147483648, None, 2147483647]), True, hidden=True),
            _tc(_tree("is_valid_bst", []), True, hidden=True),
            _tc(_tree("is_valid_bst", [10, 5, 15, None, None, 6, 20]), False, hidden=True),
            _tc(_tree("is_valid_bst", [8, 4, 12, 2, 6, 10, 14, 1, 3, 5, 7, 9, 11, 13, 15]), True, hidden=True),
        ],
        "answer": r"""**Approach.** Pass down an open interval `(lo, hi)` that every node in the subtree must lie in: the left child gets `(lo, node.val)`, the right child `(node.val, hi)`. Equivalently, an in-order traversal must be strictly increasing (compare each value with the previous one).

**Complexity.** $O(n)$ time, $O(h)$ space.

**Pitfalls.**
- Checking only `left.val < node.val < right.val` locally misses violations deeper down: in `[5, 4, 6, None, None, 3, 7]`, node 3 sits in 5's right subtree.
- Strictness: duplicates make it invalid here.
- Sentinel bounds: using `INT_MIN`/`INT_MAX` as "no bound" fails when a node holds exactly that value; use $\pm\infty$ or `None`.""",
        "hints": ["A node's constraint comes from all of its ancestors, not just its parent.", "Carry a (low, high) interval down the recursion, or check that the in-order sequence is strictly increasing."],
        "links": [{"label": "LeetCode 98", "url": "https://leetcode.com/problems/validate-binary-search-tree/"}],
    },
    {
        "id": "dsa-a-lca",
        "type": "code",
        "track": "dsa",
        "concept": "Trees",
        "title": "Lowest common ancestor in a binary tree",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `lowest_common_ancestor(root: TreeNode, p: TreeNode, q: TreeNode) -> TreeNode`.

The tree is a general binary tree (not a BST) with unique values; `p` and `q` are two distinct nodes of it. Return the lowest node that has both `p` and `q` as descendants (a node is a descendant of itself).

Tests call the predefined helper `lca_case(vals, p_val, q_val)`, which builds the tree, finds the two nodes, calls your function and returns the **value** of the node you returned.

**Example**
```
lca_case([3, 5, 1, 6, 2, 0, 8, None, None, 7, 4], 5, 1)  ->  3
lca_case([3, 5, 1, 6, 2, 0, 8, None, None, 7, 4], 5, 4)  ->  5
```

**Constraints:** $2 \le n \le 10^5$, height at most 500.""",
        "starter": "def lowest_common_ancestor(root: TreeNode, p: TreeNode, q: TreeNode) -> TreeNode:\n    pass\n",
        "setup": LCA_SETUP,
        "solution": r'''def lowest_common_ancestor(root: TreeNode, p: TreeNode, q: TreeNode) -> TreeNode:
    if root is None or root is p or root is q:
        return root
    left = lowest_common_ancestor(root.left, p, q)
    right = lowest_common_ancestor(root.right, p, q)
    if left is not None and right is not None:   # p and q split here
        return root
    return left if left is not None else right
''',
        "tests": [
            _tc("lca_case([3, 5, 1, 6, 2, 0, 8, None, None, 7, 4], 5, 1)", 3),
            _tc("lca_case([3, 5, 1, 6, 2, 0, 8, None, None, 7, 4], 5, 4)", 5),
            _tc("lca_case([1, 2], 1, 2)", 1),
            _tc("lca_case([3, 5, 1, 6, 2, 0, 8, None, None, 7, 4], 7, 8)", 3, hidden=True),
            _tc("lca_case([3, 5, 1, 6, 2, 0, 8, None, None, 7, 4], 6, 4)", 5, hidden=True),
            _tc("lca_case([3, 5, 1, 6, 2, 0, 8, None, None, 7, 4], 7, 4)", 2, hidden=True),
            _tc("lca_case([1, 2, 3, None, 4], 4, 3)", 1, hidden=True),
        ],
        "answer": r"""**Approach.** Post-order recursion returning "the interesting node found in this subtree": return the current node if it is `p` or `q`; otherwise recurse both sides. If both sides return non-null, `p` and `q` are split across this node, so it is the LCA; otherwise propagate whichever side is non-null.

**Complexity.** $O(n)$ time, $O(h)$ space.

**Why returning early at `p` is fine.** If `q` lies under `p`, then `p` is the answer and nothing above will see a second hit; if not, the other hit comes from a different branch.

**Pitfalls.** This relies on both nodes existing; if one may be missing, count hits explicitly. Compare nodes by identity. For a BST use the values: walk down until `p` and `q` fall on different sides ($O(h)$, $O(1)$ space). With parent pointers it becomes "intersection of two linked lists". For many queries use binary lifting or Euler tour + RMQ.""",
        "hints": ["Ask each subtree: did you find p or q (or their LCA)?", "If both the left and right subtree report a hit, the current node is the answer."],
        "links": [{"label": "LeetCode 236", "url": "https://leetcode.com/problems/lowest-common-ancestor-of-a-binary-tree/"}],
    },
    {
        "id": "dsa-a-diameter",
        "type": "code",
        "track": "dsa",
        "concept": "Trees",
        "title": "Diameter of a binary tree",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `diameter_of_binary_tree(root: Optional[TreeNode]) -> int`.

Return the number of **edges** on the longest path between any two nodes. The path need not pass through the root. Return 0 for an empty or single-node tree.

Predefined: `TreeNode`, `build_tree(level_order_list)`, `tree_to_list(root)`.

**Example**
```
diameter_of_binary_tree(build_tree([1, 2, 3, 4, 5]))  ->  3      # 4 -> 2 -> 1 -> 3
```

**Constraints:** up to $10^4$ nodes, height at most 500.""",
        "starter": "def diameter_of_binary_tree(root: Optional[TreeNode]) -> int:\n    pass\n",
        "setup": TREE_SETUP,
        "solution": r'''def diameter_of_binary_tree(root: Optional[TreeNode]) -> int:
    best = 0

    def height(node):                    # number of nodes on the longest downward path
        nonlocal best
        if node is None:
            return 0
        l, r = height(node.left), height(node.right)
        best = max(best, l + r)          # path bending at node has l + r edges
        return 1 + max(l, r)

    height(root)
    return best
''',
        "tests": [
            _tc(_tree("diameter_of_binary_tree", [1, 2, 3, 4, 5]), 3),
            _tc(_tree("diameter_of_binary_tree", [1, 2]), 1),
            _tc(_tree("diameter_of_binary_tree", [1]), 0),
            _tc(_tree("diameter_of_binary_tree", []), 0, hidden=True),
            _tc(_tree("diameter_of_binary_tree", [1, 2, None, 3, 4, 5, None, None, 6, 7, None, None, 8]),
                _diameter_brute([1, 2, None, 3, 4, 5, None, None, 6, 7, None, None, 8]), hidden=True),
            _tc(_tree("diameter_of_binary_tree", _MAXPATH_TREES[1]), _diameter_brute(_MAXPATH_TREES[1]), hidden=True),
            _tc(_tree("diameter_of_binary_tree", _MAXPATH_TREES[2]), _diameter_brute(_MAXPATH_TREES[2]), hidden=True),
        ],
        "answer": r"""**Approach.** One post-order pass computing each node's height (nodes on the longest downward path). The longest path that *bends* at a node has `height(left) + height(right)` edges; track the max over all nodes, return `1 + max(l, r)` upward.

**Complexity.** $O(n)$ time, $O(h)$ space.

**Pitfalls.** Returning `height(left) + height(right)` at the root only, which misses diameters inside one subtree (the hidden test has its diameter entirely in the left subtree). Mixing edges and nodes (off by one). Calling a separate `height()` for every node is $O(n^2)$ on skewed trees. Same pattern as max path sum (replace counts with sums and clamp negatives).""",
        "hints": ["Every path has one highest node where it bends.", "Compute heights bottom-up and update a global best with left + right at each node."],
        "links": [{"label": "LeetCode 543", "url": "https://leetcode.com/problems/diameter-of-binary-tree/"}],
    },
    {
        "id": "dsa-a-max-path-sum",
        "type": "code",
        "track": "dsa",
        "concept": "Trees",
        "title": "Binary tree maximum path sum",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Implement `max_path_sum(root: TreeNode) -> int`.

A path is a sequence of distinct nodes where consecutive nodes are parent and child; it can start and end anywhere and need not pass through the root. It contains at least one node. Return the maximum sum of node values over all paths.

Predefined: `TreeNode`, `build_tree(level_order_list)`, `tree_to_list(root)`.

**Example**
```
max_path_sum(build_tree([-10, 9, 20, None, None, 15, 7]))  ->  42      # 15 -> 20 -> 7
```

**Constraints:** $1 \le n \le 3\cdot 10^4$, values in $[-1000, 1000]$, height at most 500.""",
        "starter": "def max_path_sum(root: TreeNode) -> int:\n    pass\n",
        "setup": TREE_SETUP,
        "solution": r'''def max_path_sum(root: TreeNode) -> int:
    best = float("-inf")

    def gain(node):                      # best downward path sum starting at node (may be negative)
        nonlocal best
        if node is None:
            return 0
        l = max(gain(node.left), 0)      # drop a branch that only hurts
        r = max(gain(node.right), 0)
        best = max(best, node.val + l + r)
        return node.val + max(l, r)

    gain(root)
    return best
''',
        "tests": [
            _tc(_tree("max_path_sum", [1, 2, 3]), 6),
            _tc(_tree("max_path_sum", [-10, 9, 20, None, None, 15, 7]), 42),
            _tc(_tree("max_path_sum", [-3]), -3),
            _tc(_tree("max_path_sum", [2, -1]), 2, hidden=True),
            _tc(_tree("max_path_sum", [-2, -1]), -1, hidden=True),
            _tc(_tree("max_path_sum", [5, 4, 8, 11, None, 13, 4, 7, 2, None, None, None, 1]),
                _max_path_brute([5, 4, 8, 11, None, 13, 4, 7, 2, None, None, None, 1]), hidden=True),
        ] + [_tc(_tree("max_path_sum", t), _max_path_brute(t), hidden=True) for t in _MAXPATH_TREES[3:6]],
        "answer": r"""**Approach.** Post-order DFS. `gain(node)` = best sum of a path that starts at `node` and goes *down* one side: `node.val + max(0, gain(left), gain(right))`. A path that bends at `node` scores `node.val + max(0, gain(left)) + max(0, gain(right))`; update a global best with it. Return only the one-sided gain to the parent (a path cannot fork).

**Complexity.** $O(n)$ time, $O(h)$ space.

**Pitfalls.**
- Initialise the best to $-\infty$ (or the root value), not 0: an all-negative tree's answer is its largest single value.
- Clamp child gains at 0 (drop harmful branches) but never clamp the node's own value.
- Returning `val + l + r` upward double-counts a forked path.""",
        "hints": ["Separate what you return to the parent (one branch) from what you record (both branches through this node).", "A negative branch contributes 0: just do not take it."],
        "links": [{"label": "LeetCode 124", "url": "https://leetcode.com/problems/binary-tree-maximum-path-sum/"}],
    },
    {
        "id": "dsa-a-serialize-tree",
        "type": "code",
        "track": "dsa",
        "concept": "Trees",
        "title": "Serialize and deserialize a binary tree",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Implement two functions:
- `serialize(root: Optional[TreeNode]) -> str`
- `deserialize(data: str) -> Optional[TreeNode]`

so that `deserialize(serialize(t))` rebuilds a tree with exactly the same shape and values as `t`. The string format is up to you. Values may be negative, multi-digit and repeated.

Predefined: `TreeNode`, `build_tree(level_order_list)`, `tree_to_list(root)`.

**Example**
```
tree_to_list(deserialize(serialize(build_tree([1, 2, 3, None, None, 4, 5]))))
  ->  [1, 2, 3, None, None, 4, 5]
```

**Constraints:** up to $10^4$ nodes, values in $[-1000, 1000]$, height at most 500.""",
        "starter": "def serialize(root: Optional[TreeNode]) -> str:\n    pass\n\n\ndef deserialize(data: str) -> Optional[TreeNode]:\n    pass\n",
        "setup": TREE_SETUP,
        "solution": r'''def serialize(root: Optional[TreeNode]) -> str:
    out, stack = [], [root]              # pre-order with "#" for null children
    while stack:
        node = stack.pop()
        if node is None:
            out.append("#")
        else:
            out.append(str(node.val))
            stack.append(node.right)
            stack.append(node.left)
    return ",".join(out)


def deserialize(data: str) -> Optional[TreeNode]:
    tokens = data.split(",")
    root_holder = TreeNode()             # dummy parent; real root becomes its left child
    stack = [(root_holder, "left")]      # slots waiting to be filled, in pre-order
    for tok in tokens:
        parent, side = stack.pop()
        if tok == "#":
            continue
        node = TreeNode(int(tok))
        setattr(parent, side, node)
        stack.append((node, "right"))    # left subtree comes first in pre-order
        stack.append((node, "left"))
    return root_holder.left
''',
        "tests": [
            _tc("tree_to_list(deserialize(serialize(build_tree([1, 2, 3, None, None, 4, 5]))))", [1, 2, 3, None, None, 4, 5]),
            _tc("tree_to_list(deserialize(serialize(build_tree([]))))", []),
            _tc("isinstance(serialize(build_tree([1, 2])), str)", True),
            _tc("tree_to_list(deserialize(serialize(build_tree([-10, 200, None, 3000, -5, None, None, 7]))))", [-10, 200, None, 3000, -5, None, None, 7], hidden=True),
            _tc("tree_to_list(deserialize(serialize(build_tree([1, 1, 1, None, 1, 1]))))", [1, 1, 1, None, 1, 1], hidden=True),
            _te("tree_to_list(deserialize(serialize(build_tree([0] + [x for v in range(1, 500) for x in (None, v)]))))",
                "[0] + [x for v in range(1, 500) for x in (None, v)]", hidden=True),
            _tc("tree_to_list(deserialize(serialize(build_tree(" + repr(_SER_TREE) + "))))", _SER_TREE, hidden=True),
        ],
        "answer": r"""**Approach.** Pre-order traversal writing a null marker (`#`) for every missing child, comma-separated. Pre-order plus explicit nulls determines the tree uniquely, so deserialization reads tokens in the same order: a value creates a node whose left then right subtrees are the next tokens; `#` ends a branch. (Level-order with nulls, like LeetCode's own format, works equally well with a queue.)

**Complexity.** $O(n)$ time and space for both directions.

**Pitfalls.**
- Without null markers, one traversal is ambiguous; you would need two (pre + in-order) and unique values.
- Use a delimiter: concatenating digits makes `1,23` and `12,3` collide, and negatives need the `-` kept.
- Recursive versions are elegant but hit Python's recursion limit on deep skewed trees; the reference uses explicit stacks.
- Consume tokens with an iterator or index; re-slicing the list each call is $O(n^2)$.""",
        "hints": ["A traversal plus explicit markers for missing children pins down the shape.", "Deserialize by consuming tokens in exactly the order serialize produced them."],
        "links": [{"label": "LeetCode 297", "url": "https://leetcode.com/problems/serialize-and-deserialize-binary-tree/"}],
    },

    # ============================== Tries ==============================
    {
        "id": "dsa-a-trie",
        "type": "code",
        "track": "dsa",
        "concept": "Tries",
        "title": "Implement a trie (simulate operations)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Simulate a prefix tree.

Implement `run_ops(ops: List[str], args: List[list]) -> list`, returning one output per operation:
- `"Trie"`, `[]`: create an empty trie → `None`
- `"insert"`, `[word]`: add `word` → `None`
- `"search"`, `[word]`: → `True` iff `word` was inserted (as a whole word)
- `"startsWith"`, `[prefix]`: → `True` iff some inserted word starts with `prefix`

**Example**
```
ops  = ["Trie", "insert", "search", "search", "startsWith", "insert", "search"]
args = [[], ["apple"], ["apple"], ["app"], ["app"], ["app"], ["app"]]
run_ops(ops, args)  ->  [None, None, True, False, True, None, True]
```

**Constraints:** words and prefixes have length $1..2000$, lowercase letters; up to $3\cdot 10^4$ operations. Each operation should cost $O(L)$ for a string of length $L$.""",
        "starter": "def run_ops(ops: List[str], args: List[list]) -> list:\n    pass\n",
        "solution": r'''def run_ops(ops: List[str], args: List[list]) -> list:
    END = "$"                            # end-of-word marker key (not a lowercase letter)
    root, out = {}, []
    for op, a in zip(ops, args):
        if op == "Trie":
            root = {}
            out.append(None)
        elif op == "insert":
            node = root
            for ch in a[0]:
                node = node.setdefault(ch, {})
            node[END] = True
            out.append(None)
        else:
            node = root
            for ch in a[0]:
                node = node.get(ch)
                if node is None:
                    break
            if node is None:
                out.append(False)
            elif op == "search":
                out.append(END in node)
            else:                        # startsWith
                out.append(True)
    return out
''',
        "tests": [
            _tc(_ops_call(["Trie", "insert", "search", "search", "startsWith", "insert", "search"],
                          [[], ["apple"], ["apple"], ["app"], ["app"], ["app"], ["app"]]),
                [None, None, True, False, True, None, True]),
            _tc(_ops_call(["Trie", "insert", "search", "startsWith", "startsWith", "search"],
                          [[], ["app"], ["apple"], ["apple"], ["a"], ["ap"]]),
                [None, None, False, False, True, False]),
            _tc(_ops_call(["Trie", "startsWith", "search", "insert", "insert", "search", "search"],
                          [[], ["a"], ["a"], ["ab"], ["abc"], ["ab"], ["abcd"]]),
                [None, False, False, None, None, True, False], hidden=True),
            _tc(_ops_call(*_TRIE[:2]), _TRIE[2], hidden=True),
        ],
        "answer": r"""**Approach.** Each node is a map `char -> child` plus an end-of-word flag. `insert` walks/creates nodes along the word and sets the flag on the last node. `search` walks and checks the flag; `startsWith` only needs the walk to succeed.

**Complexity.** $O(L)$ per operation; space $O(\text{total inserted characters})$ (times alphabet size with fixed 26-slot arrays).

**Pitfalls.** Forgetting the end flag makes `search("app")` true after inserting only `"apple"`. Using a set of all prefixes works but costs $O(L^2)$ per insert. Dict children vs 26-array: arrays are faster per step but waste memory on sparse tries. Tries pay off for prefix queries, autocomplete, wildcard search and multi-pattern matching (Word Search II, Aho–Corasick).""",
        "hints": ["Nested dicts keyed by character, plus a marker for 'a word ends here'."],
        "links": [{"label": "LeetCode 208", "url": "https://leetcode.com/problems/implement-trie-prefix-tree/"}],
    },
    {
        "id": "dsa-a-word-search-ii",
        "type": "code",
        "track": "dsa",
        "concept": "Tries",
        "title": "Word search II (trie + DFS on a grid)",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Implement `find_words(board: List[List[str]], words: List[str]) -> List[str]`.

Return every word from `words` that can be traced on the letter grid: consecutive letters must be in horizontally or vertically adjacent cells, and a cell may be used at most once per word. Return each found word once, in any order.

**Example**
```
board = [["o","a","a","n"],
         ["e","t","a","e"],
         ["i","h","k","r"],
         ["i","f","l","v"]]
find_words(board, ["oath", "pea", "eat", "rain"])  ->  ["eat", "oath"]   (any order)
```

**Constraints:** board up to $12 \times 12$; up to $3\cdot 10^4$ distinct words of length $1..10$; lowercase letters. Searching for each word separately is too slow at this scale.""",
        "starter": "def find_words(board: List[List[str]], words: List[str]) -> List[str]:\n    pass\n",
        "solution": r'''def find_words(board: List[List[str]], words: List[str]) -> List[str]:
    trie = {}
    for w in words:
        node = trie
        for ch in w:
            node = node.setdefault(ch, {})
        node["$"] = w                    # store the word at its end node
    R, C = len(board), len(board[0])
    found = []

    def dfs(r, c, parent):
        ch = board[r][c]
        node = parent[ch]
        w = node.pop("$", None)          # report each word once
        if w is not None:
            found.append(w)
        board[r][c] = "#"                # mark visited
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C and board[nr][nc] in node:
                dfs(nr, nc, node)
        board[r][c] = ch                 # restore
        if not node:                     # prune exhausted branches
            parent.pop(ch)

    for r in range(R):
        for c in range(C):
            if board[r][c] in trie:
                dfs(r, c, trie)
    return found
''',
        "tests": [
            _tc(_c("find_words", [["o", "a", "a", "n"], ["e", "t", "a", "e"], ["i", "h", "k", "r"], ["i", "f", "l", "v"]], ["oath", "pea", "eat", "rain"]),
                ["eat", "oath"], unordered=True),
            _tc(_c("find_words", [["a", "b"], ["c", "d"]], ["abcb"]), [], unordered=True),
            _tc(_c("find_words", [["a"]], ["a"]), ["a"], unordered=True),
            _tc(_c("find_words", [["a", "a"]], ["aaa"]), [], hidden=True, unordered=True),
            _tc(_c("find_words", [["a", "b"], ["c", "d"]], ["ab", "cb", "ad", "bd", "ac", "ca", "da", "bc", "db", "adcb", "dabc", "abb", "a", "acdb"]),
                _word_search_brute([["a", "b"], ["c", "d"]], ["ab", "cb", "ad", "bd", "ac", "ca", "da", "bc", "db", "adcb", "dabc", "abb", "a", "acdb"]), hidden=True, unordered=True),
            _tc(_c("find_words", [["o", "a", "b", "n"], ["o", "t", "a", "e"], ["a", "h", "k", "r"], ["a", "f", "l", "v"]], ["oa", "oaa"]),
                _word_search_brute([["o", "a", "b", "n"], ["o", "t", "a", "e"], ["a", "h", "k", "r"], ["a", "f", "l", "v"]], ["oa", "oaa"]), hidden=True, unordered=True),
            _tc(_c("find_words", _WS_BOARD, _WS_WORDS), _word_search_brute(_WS_BOARD, _WS_WORDS), hidden=True, unordered=True),
        ],
        "answer": r"""**Approach.** Build a trie of all words, then DFS from every cell, walking the trie in lockstep with the grid: only step to a neighbour whose letter is a child of the current trie node. Store the full word at its end node; when reached, record it and remove the marker (no duplicates). Mark cells in place (`'#'`) during the DFS and restore on return. Prune: when a trie node becomes empty after exploring, delete it from its parent so later searches skip dead branches.

**Complexity.** Worst case $O(RC \cdot 4 \cdot 3^{L-1})$ for max word length $L$, independent of the number of words; trie build $O(\sum |w|)$. Pruning makes it fast in practice.

**Pitfalls.** Running Word Search I per word multiplies by the number of words (TLE). Not restoring the cell after backtracking. Returning duplicates when a word is reachable along several paths. Forgetting that a word can be a prefix of another (`"oa"` and `"oaa"`), so do not stop at the first end marker.""",
        "hints": ["Search all words at once: put them in a trie.", "DFS on the grid while walking the trie; prune trie branches once their words are found."],
        "links": [{"label": "LeetCode 212", "url": "https://leetcode.com/problems/word-search-ii/"}],
    },
    {
        "id": "dsa-a-word-dictionary",
        "type": "code",
        "track": "dsa",
        "concept": "Tries",
        "title": "Add and search words with '.' wildcards",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Simulate a word dictionary that supports wildcard search.

Implement `run_ops(ops: List[str], args: List[list]) -> list`, returning one output per operation:
- `"WordDictionary"`, `[]`: create an empty dictionary → `None`
- `"addWord"`, `[word]`: add a lowercase word → `None`
- `"search"`, `[pattern]`: → `True` iff some added word has the same length as `pattern` and matches it, where `'.'` matches any single letter

**Example**
```
ops  = ["WordDictionary", "addWord", "addWord", "addWord", "search", "search", "search", "search"]
args = [[], ["bad"], ["dad"], ["mad"], ["pad"], ["bad"], [".ad"], ["b.."]]
run_ops(ops, args)  ->  [None, None, None, None, False, True, True, True]
```

**Constraints:** words of length $1..25$; patterns contain at most 2 dots; up to $10^4$ operations.""",
        "starter": "def run_ops(ops: List[str], args: List[list]) -> list:\n    pass\n",
        "solution": r'''def run_ops(ops: List[str], args: List[list]) -> list:
    root, out = {}, []

    def match(node, pat, i):
        if i == len(pat):
            return "$" in node
        ch = pat[i]
        if ch == ".":
            return any(match(child, pat, i + 1) for k, child in node.items() if k != "$")
        child = node.get(ch)
        return child is not None and match(child, pat, i + 1)

    for op, a in zip(ops, args):
        if op == "WordDictionary":
            root = {}
            out.append(None)
        elif op == "addWord":
            node = root
            for ch in a[0]:
                node = node.setdefault(ch, {})
            node["$"] = True
            out.append(None)
        else:
            out.append(match(root, a[0], 0))
    return out
''',
        "tests": [
            _tc(_ops_call(["WordDictionary", "addWord", "addWord", "addWord", "search", "search", "search", "search"],
                          [[], ["bad"], ["dad"], ["mad"], ["pad"], ["bad"], [".ad"], ["b.."]]),
                [None, None, None, None, False, True, True, True]),
            _tc(_ops_call(["WordDictionary", "addWord", "search", "search", "search"], [[], ["a"], ["."], [".."], ["a."]]),
                [None, None, True, False, False]),
            _tc(_ops_call(["WordDictionary", "addWord", "addWord", "search", "search", "search"], [[], ["ab"], ["abc"], ["a."], ["..."], ["...."]]),
                [None, None, None, True, True, False], hidden=True),
            _tc(_ops_call(*_WORDDICT[:2]), _WORDDICT[2], hidden=True),
        ],
        "answer": r"""**Approach.** Trie with an end marker. `addWord` is a normal trie insert. `search` is a DFS over the pattern: a letter follows one edge; `'.'` branches into every child; at the end of the pattern the node must carry the end marker.

**Complexity.** `addWord` $O(L)$. `search` $O(L)$ without dots; with $d$ dots, $O(26^d \cdot L)$ worst case (bounded here by $d \le 2$).

**Pitfalls.** Returning true when the pattern is only a prefix of a stored word (check the end marker, i.e. length must match). Iterating the end-marker key as if it were a child. A flat set with regex/fnmatch per query is $O(\#\text{words} \cdot L)$ per search. Bucketing words by length is a decent alternative when patterns are mostly dots.""",
        "hints": ["Store words in a trie.", "On '.', try every child recursively."],
        "links": [{"label": "LeetCode 211", "url": "https://leetcode.com/problems/design-add-and-search-words-data-structure/"}],
    },

    # ============================== Heaps ==============================
    {
        "id": "dsa-a-kth-largest",
        "timeout": 30,
        "type": "code",
        "track": "dsa",
        "concept": "Heaps",
        "title": "Kth largest element in an array",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `find_kth_largest(nums: List[int], k: int) -> int`.

Return the `k`-th largest element in sorted order (duplicates count separately: in `[3, 3, 1]`, the 2nd largest is 3). Avoid a full sort.

**Example**
```
find_kth_largest([3, 2, 1, 5, 6, 4], 2)  ->  5
```

**Constraints:** $1 \le k \le n \le 10^5$, values in $[-10^4, 10^4]$.""",
        "starter": "def find_kth_largest(nums: List[int], k: int) -> int:\n    pass\n",
        "setup": RAND_SETUP,
        "solution": r'''def find_kth_largest(nums: List[int], k: int) -> int:
    heap = []                            # min-heap of the k largest seen so far
    for x in nums:
        if len(heap) < k:
            heapq.heappush(heap, x)
        elif x > heap[0]:
            heapq.heapreplace(heap, x)
    return heap[0]
''',
        "tests": [
            _tc("find_kth_largest([3, 2, 1, 5, 6, 4], 2)", 5),
            _tc("find_kth_largest([3, 2, 3, 1, 2, 4, 5, 5, 6], 4)", 4),
            _tc("find_kth_largest([1], 1)", 1),
            _tc("find_kth_largest([2, 1], 2)", 1, hidden=True),
            _tc("find_kth_largest([-1, -1], 2)", -1, hidden=True),
            _tc(_c("find_kth_largest", _KTH_IN, 7), sorted(_KTH_IN, reverse=True)[6], hidden=True),
            _tc("find_kth_largest(rand_ints(100000, -10000, 10000, 9), 12345)", _KTH_STRESS, hidden=True),
            _tc("find_kth_largest([5] * 50000 + [7] * 3, 4)", 5, hidden=True),
        ],
        "answer": r"""**Approach options.**
- **Min-heap of size $k$:** push each element, pop when size exceeds $k$; the root is the answer. $O(n\log k)$ time, $O(k)$ space.
- **Quickselect:** partition around a random pivot and recurse into the side containing index $n-k$. $O(n)$ expected, $O(n^2)$ worst; Median-of-medians makes it $O(n)$ worst case (rarely worth it).
- **Counting:** values are bounded ($2\cdot 10^4 + 1$), so a count array gives $O(n + V)$.

**Pitfalls.** Using a max-heap of all $n$ elements and popping $k$ times is $O(n + k\log n)$, fine but not what is asked. Quickselect with a Lomuto two-way partition degrades to $O(n^2)$ on many equal values (e.g. 50 000 copies of 5): use a three-way (Dutch flag) partition or random pivots with Hoare partitioning. Off-by-one between "k-th largest" and index `n - k`.""",
        "hints": ["You only need to remember the k largest values seen so far.", "Keep them in a min-heap; its root is the k-th largest."],
        "links": [{"label": "LeetCode 215", "url": "https://leetcode.com/problems/kth-largest-element-in-an-array/"}],
    },
    {
        "id": "dsa-a-median-stream",
        "type": "code",
        "track": "dsa",
        "concept": "Heaps",
        "title": "Median from a data stream (simulate operations)",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Simulate a structure that receives numbers one by one and reports the running median.

Implement `run_ops(ops: List[str], args: List[list]) -> list`, returning one output per operation:
- `"MedianFinder"`, `[]`: create an empty structure → `None`
- `"addNum"`, `[x]`: add integer `x` → `None`
- `"findMedian"`, `[]`: → the median of all numbers added so far as a float (mean of the two middle values when the count is even)

`findMedian` is only called after at least one `addNum`. `addNum` should be $O(\log n)$ and `findMedian` $O(1)$.

**Example**
```
ops  = ["MedianFinder", "addNum", "addNum", "findMedian", "addNum", "findMedian"]
args = [[], [1], [2], [], [3], []]
run_ops(ops, args)  ->  [None, None, None, 1.5, None, 2.0]
```

**Constraints:** values in $[-10^5, 10^5]$, up to $5\cdot 10^4$ operations.""",
        "starter": "def run_ops(ops: List[str], args: List[list]) -> list:\n    pass\n",
        "solution": r'''def run_ops(ops: List[str], args: List[list]) -> list:
    lo, hi, out = [], [], []     # lo: max-heap (negated) of the smaller half; hi: min-heap of the larger half
    for op, a in zip(ops, args):
        if op == "MedianFinder":
            lo, hi = [], []
            out.append(None)
        elif op == "addNum":
            heapq.heappush(lo, -a[0])
            heapq.heappush(hi, -heapq.heappop(lo))   # move lo's max to hi: keeps max(lo) <= min(hi)
            if len(hi) > len(lo):                     # rebalance so len(lo) is len(hi) or len(hi) + 1
                heapq.heappush(lo, -heapq.heappop(hi))
            out.append(None)
        else:
            if len(lo) > len(hi):
                out.append(float(-lo[0]))
            else:
                out.append((-lo[0] + hi[0]) / 2.0)
    return out
''',
        "tests": [
            _tc(_ops_call(["MedianFinder", "addNum", "addNum", "findMedian", "addNum", "findMedian"], [[], [1], [2], [], [3], []]),
                [None, None, None, 1.5, None, 2.0]),
            _tc(_ops_call(["MedianFinder", "addNum", "findMedian", "addNum", "findMedian", "addNum", "findMedian"], [[], [-1], [], [-2], [], [-3], []]),
                [None, None, -1.0, None, -1.5, None, -2.0]),
            _tc(_ops_call(["MedianFinder", "addNum", "addNum", "addNum", "addNum", "findMedian"], [[], [5], [5], [1], [9], []]),
                [None, None, None, None, None, 5.0], hidden=True),
            _tc(_ops_call(*_MEDSTREAM[:2]), _MEDSTREAM[2], hidden=True),
        ],
        "answer": r"""**Approach.** Two heaps: a max-heap `lo` for the smaller half (store negatives in Python) and a min-heap `hi` for the larger half, with invariants `max(lo) <= min(hi)` and `len(lo) - len(hi)` in $\{0, 1\}$. On insert, push to `lo`, move `lo`'s max to `hi`, and if `hi` became larger move its min back. Median is `-lo[0]` (odd count) or the mean of both tops.

**Complexity.** `addNum` $O(\log n)$, `findMedian` $O(1)$, $O(n)$ space.

**Pitfalls.** Forgetting the ordering invariant (balancing sizes alone is not enough: a large number pushed into `lo` breaks it, hence the push-through step). Integer division for the even case. Python's `heapq` is a min-heap only; negate for the max side. Alternatives: a balanced BST / sorted container ($O(\log n)$), `bisect.insort` ($O(n)$ insert). Follow-ups: bounded value range → counting array; sliding-window median → two heaps with lazy deletion.""",
        "hints": ["Split the numbers into a lower half and an upper half.", "Max-heap for the lower half, min-heap for the upper half; keep their sizes within one."],
        "links": [{"label": "LeetCode 295", "url": "https://leetcode.com/problems/find-median-from-data-stream/"}],
    },
    {
        "id": "dsa-a-task-scheduler",
        "type": "code",
        "track": "dsa",
        "concept": "Heaps",
        "title": "Task scheduler with cooldown",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `least_interval(tasks: List[str], n: int) -> int`.

Each task is an uppercase letter and takes one time unit. In each unit the CPU runs one task or idles. Two runs of the same task must be separated by at least `n` units (other tasks or idle). Tasks can run in any order. Return the minimum number of units to finish all tasks.

**Example**
```
least_interval(["A", "A", "A", "B", "B", "B"], 2)  ->  8      # A B idle A B idle A B
```

**Constraints:** $1 \le$ `len(tasks)` $\le 10^4$, $0 \le n \le 100$.""",
        "starter": "def least_interval(tasks: List[str], n: int) -> int:\n    pass\n",
        "solution": r'''def least_interval(tasks: List[str], n: int) -> int:
    heap = [-c for c in Counter(tasks).values()]    # max-heap of remaining counts
    heapq.heapify(heap)
    cooling = deque()                               # (time it becomes available again, -count)
    time = 0
    while heap or cooling:
        time += 1
        if heap:
            c = heapq.heappop(heap) + 1             # run the task with the most copies left
            if c:
                cooling.append((time + n, c))
        else:
            time = cooling[0][0]                    # idle until the next task is ready
        if cooling and cooling[0][0] == time:
            heapq.heappush(heap, cooling.popleft()[1])
    return time
''',
        "tests": [
            _tc(_c("least_interval", ["A", "A", "A", "B", "B", "B"], 2), 8),
            _tc(_c("least_interval", ["A", "A", "A", "B", "B", "B"], 0), 6),
            _tc(_c("least_interval", ["A", "C", "A", "B", "D", "B"], 1), 6),
            _tc(_c("least_interval", ["A", "A", "A", "A", "A", "A", "B", "C", "D", "E", "F", "G"], 2), 16, hidden=True),
            _tc(_c("least_interval", ["A", "A", "A", "B", "B", "B"], 3), 10, hidden=True),
            _tc(_c("least_interval", ["A", "A", "A", "B", "B", "B", "C", "C", "C", "D", "D", "E"], 2), 12, hidden=True),
            _te("[least_interval(t, n) for t, n in " + repr(_TASKS_IN) + "]", repr([_task_formula(t, n) for t, n in _TASKS_IN]), hidden=True),
        ],
        "answer": r"""**Approach 1 (closed form, $O(N)$).** Let `f` be the max frequency and `m` the number of tasks with that frequency. The most frequent task forces `f - 1` full frames of length `n + 1` plus a final frame of `m` tasks: `(f - 1)(n + 1) + m`. If there are enough other tasks to fill every idle slot, no idling is needed and the answer is `len(tasks)`. Answer: `max(len(tasks), (f - 1)(n + 1) + m)`.

**Approach 2 (greedy simulation).** Max-heap of remaining counts; each unit run the task with the most copies left, then park it in a cooldown queue until `time + n`; when the heap is empty, jump time forward to the next release. Always running the most frequent available task is optimal. $O(N \log 26)$.

**Pitfalls.** Forgetting `m` (several tasks tied at the max). Forgetting the `max(len(tasks), ...)` case where the formula undercounts. A unit-by-unit simulation without the idle jump is $O(\text{answer})$, up to $\sim 10^6$ steps. Cooldown of `n` means a task run at time `t` can run again at `t + n + 1`.""",
        "hints": ["The most frequent task dictates the skeleton of the schedule.", "Count frames of length n + 1; remember ties at the top frequency and the case with no idle time."],
        "links": [{"label": "LeetCode 621", "url": "https://leetcode.com/problems/task-scheduler/"}],
    },

    # ============================== Intervals ==============================
    {
        "id": "dsa-a-merge-intervals",
        "type": "code",
        "track": "dsa",
        "concept": "Intervals",
        "title": "Merge overlapping intervals",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `merge_intervals(intervals: List[List[int]]) -> List[List[int]]`.

Merge all overlapping closed intervals `[start, end]` and return the result **sorted by start**. Intervals that touch (`[1, 4]` and `[4, 5]`) overlap. The input is not necessarily sorted.

**Example**
```
merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]])  ->  [[1, 6], [8, 10], [15, 18]]
```

**Constraints:** $1 \le n \le 10^4$, $0 \le$ start $\le$ end $\le 10^4$.""",
        "starter": "def merge_intervals(intervals: List[List[int]]) -> List[List[int]]:\n    pass\n",
        "solution": r'''def merge_intervals(intervals: List[List[int]]) -> List[List[int]]:
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)      # max: the new one may be contained
        else:
            out.append([s, e])
    return out
''',
        "tests": [
            _tc("merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]])", [[1, 6], [8, 10], [15, 18]]),
            _tc("merge_intervals([[1, 4], [4, 5]])", [[1, 5]]),
            _tc("merge_intervals([[1, 4], [0, 4]])", [[0, 4]]),
            _tc("merge_intervals([[1, 4], [2, 3]])", [[1, 4]], hidden=True),
            _tc("merge_intervals([[5, 5]])", [[5, 5]], hidden=True),
            _tc("merge_intervals([[1, 2], [3, 4]])", [[1, 2], [3, 4]], hidden=True),
            _tc(_c("merge_intervals", _MERGE_IN), _merge_brute(_MERGE_IN), hidden=True),
        ],
        "answer": r"""**Approach.** Sort by start. Sweep: if the next interval starts at or before the current merged end, extend the end to `max(end, e)`; otherwise close the current block and start a new one.

**Complexity.** $O(n\log n)$ time for sorting, $O(n)$ output.

**Pitfalls.**
- `end = e` instead of `max(end, e)` breaks containment (`[[1, 4], [2, 3]]`).
- Touching intervals: the problem decides whether `s <= end` or `s < end`; here touching merges.
- Not sorting first (unsorted input).
- Mutating the caller's lists when extending ends; copy if that matters.""",
        "hints": ["Sort by start time.", "Each interval either extends the last merged block or starts a new one; use max for the end."],
        "links": [{"label": "LeetCode 56", "url": "https://leetcode.com/problems/merge-intervals/"}],
    },
    {
        "id": "dsa-a-insert-interval",
        "type": "code",
        "track": "dsa",
        "concept": "Intervals",
        "title": "Insert an interval into a sorted disjoint list",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `insert_interval(intervals: List[List[int]], new: List[int]) -> List[List[int]]`.

`intervals` is sorted by start and pairwise non-overlapping (closed intervals). Insert `new`, merging wherever needed (touching intervals merge), and return the resulting sorted, non-overlapping list. Target $O(n)$.

**Example**
```
insert_interval([[1, 2], [3, 5], [6, 7], [8, 10], [12, 16]], [4, 8])  ->  [[1, 2], [3, 10], [12, 16]]
```

**Constraints:** $0 \le n \le 10^4$, $0 \le$ start $\le$ end $\le 10^5$.""",
        "starter": "def insert_interval(intervals: List[List[int]], new: List[int]) -> List[List[int]]:\n    pass\n",
        "solution": r'''def insert_interval(intervals: List[List[int]], new: List[int]) -> List[List[int]]:
    s, e = new
    out, i, n = [], 0, len(intervals)
    while i < n and intervals[i][1] < s:          # entirely before
        out.append(list(intervals[i]))
        i += 1
    while i < n and intervals[i][0] <= e:         # overlaps: absorb
        s = min(s, intervals[i][0])
        e = max(e, intervals[i][1])
        i += 1
    out.append([s, e])
    out.extend(list(iv) for iv in intervals[i:])  # entirely after
    return out
''',
        "tests": [
            _tc("insert_interval([[1, 3], [6, 9]], [2, 5])", [[1, 5], [6, 9]]),
            _tc("insert_interval([[1, 2], [3, 5], [6, 7], [8, 10], [12, 16]], [4, 8])", [[1, 2], [3, 10], [12, 16]]),
            _tc("insert_interval([], [5, 7])", [[5, 7]]),
            _tc("insert_interval([[1, 5]], [6, 8])", [[1, 5], [6, 8]], hidden=True),
            _tc("insert_interval([[3, 5]], [1, 2])", [[1, 2], [3, 5]], hidden=True),
            _tc("insert_interval([[1, 5]], [2, 3])", [[1, 5]], hidden=True),
            _tc("insert_interval([[1, 5]], [5, 7])", [[1, 7]], hidden=True),
            _te("[insert_interval(iv, nw) for iv, nw in " + repr(_INSERT_IN) + "]",
                repr([_merge_brute(iv + [nw]) for iv, nw in _INSERT_IN]), hidden=True),
        ],
        "answer": r"""**Approach.** Three phases in one scan: copy intervals that end before `new` starts; absorb every interval that starts at or before `new`'s (growing) end, widening `new` with min/max; append the merged `new`, then copy the rest.

**Complexity.** $O(n)$ time, $O(n)$ output. (Binary search can find the phase boundaries in $O(\log n)$, but building the output is still $O(n)$.)

**Pitfalls.** Boundary comparisons decide whether touching intervals merge: "before" is `end < s` and "overlapping" is `start <= e` here. Forgetting to append `new` when it goes at the very end or into an empty list. Re-sorting and running a general merge works but is $O(n\log n)$.""",
        "hints": ["Split the list into: before new, overlapping new, after new."],
        "links": [{"label": "LeetCode 57", "url": "https://leetcode.com/problems/insert-interval/"}],
    },
    {
        "id": "dsa-a-non-overlapping",
        "type": "code",
        "track": "dsa",
        "concept": "Intervals",
        "title": "Non-overlapping intervals (minimum removals)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `erase_overlap_intervals(intervals: List[List[int]]) -> int`.

Return the minimum number of intervals to delete so that the remaining ones are pairwise non-overlapping. Intervals that only touch at an endpoint (`[1, 2]` and `[2, 3]`) do **not** overlap.

**Example**
```
erase_overlap_intervals([[1, 2], [2, 3], [3, 4], [1, 3]])  ->  1      # drop [1, 3]
```

**Constraints:** $1 \le n \le 10^5$, $-5\cdot 10^4 \le$ start $<$ end $\le 5\cdot 10^4$.""",
        "starter": "def erase_overlap_intervals(intervals: List[List[int]]) -> int:\n    pass\n",
        "solution": r'''def erase_overlap_intervals(intervals: List[List[int]]) -> int:
    kept, end = 0, float("-inf")
    for s, e in sorted(intervals, key=lambda iv: iv[1]):   # earliest end first
        if s >= end:
            kept += 1
            end = e
    return len(intervals) - kept
''',
        "tests": [
            _tc("erase_overlap_intervals([[1, 2], [2, 3], [3, 4], [1, 3]])", 1),
            _tc("erase_overlap_intervals([[1, 2], [1, 2], [1, 2]])", 2),
            _tc("erase_overlap_intervals([[1, 2], [2, 3]])", 0),
            _tc("erase_overlap_intervals([[1, 100], [11, 22], [1, 11], [2, 12]])", 2, hidden=True),
            _tc("erase_overlap_intervals([[0, 10], [1, 2], [3, 4], [5, 6]])", 1, hidden=True),
            _tc(_c("erase_overlap_intervals", _ERASE_IN), _erase_brute(_ERASE_IN), hidden=True),
        ],
        "answer": r"""**Approach.** Minimum removals = $n$ − maximum set of pairwise non-overlapping intervals (activity selection). Sort by **end** and greedily keep every interval whose start is at or after the end of the last kept one.

**Why.** Exchange argument: some optimal solution starts with the interval that ends earliest; replacing its first interval by that one cannot create a conflict, and it leaves the most room for the rest. Induct.

**Complexity.** $O(n\log n)$ time, $O(1)$ extra.

**Pitfalls.** Sorting by start and keeping greedily is wrong (`[[0, 10], [1, 2], [3, 4], [5, 6]]` keeps `[0, 10]`). If you do sort by start, on conflict keep the one with the smaller end. Touching endpoints are compatible here (`s >= end`). Related: minimum arrows to burst balloons uses the same sort-by-end greedy with closed intervals.""",
        "hints": ["Equivalent question: the maximum number of intervals you can keep.", "Greedy by earliest end time."],
        "links": [{"label": "LeetCode 435", "url": "https://leetcode.com/problems/non-overlapping-intervals/"}],
    },
    {
        "id": "dsa-a-meeting-rooms-ii",
        "type": "code",
        "track": "dsa",
        "concept": "Intervals",
        "title": "Meeting rooms II (minimum rooms)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `min_meeting_rooms(intervals: List[List[int]]) -> int`.

Each meeting `[start, end]` occupies a room over the half-open time range $[\text{start}, \text{end})$, so a meeting ending at time $t$ frees its room for one starting at $t$. Return the minimum number of rooms needed to hold all meetings.

**Example**
```
min_meeting_rooms([[0, 30], [5, 10], [15, 20]])  ->  2
```

**Constraints:** $0 \le n \le 10^4$, $0 \le$ start $<$ end $\le 10^6$.""",
        "starter": "def min_meeting_rooms(intervals: List[List[int]]) -> int:\n    pass\n",
        "solution": r'''def min_meeting_rooms(intervals: List[List[int]]) -> int:
    ends = []                                    # min-heap of end times of rooms in use
    for s, e in sorted(intervals):
        if ends and ends[0] <= s:                # earliest-ending room is free: reuse it
            heapq.heapreplace(ends, e)
        else:
            heapq.heappush(ends, e)
    return len(ends)
''',
        "tests": [
            _tc("min_meeting_rooms([[0, 30], [5, 10], [15, 20]])", 2),
            _tc("min_meeting_rooms([[7, 10], [2, 4]])", 1),
            _tc("min_meeting_rooms([])", 0),
            _tc("min_meeting_rooms([[1, 5], [5, 10]])", 1, hidden=True),
            _tc("min_meeting_rooms([[1, 10], [2, 9], [3, 8]])", 3, hidden=True),
            _tc(_c("min_meeting_rooms", _ROOMS_IN), _rooms_brute(_ROOMS_IN), hidden=True),
        ],
        "answer": r"""**Approach.** The answer is the maximum number of meetings in progress at any instant.
- **Heap:** sort by start; keep a min-heap of end times of occupied rooms. If the earliest end `<= start`, reuse that room (replace its end); otherwise open a new room. Heap size at the end is the answer.
- **Sweep / two sorted arrays:** sort starts and ends separately; walk starts, and for each start release all ends `<= start`; track the max concurrency. Equivalent: events `(t, +1)` / `(t, -1)` with ends processed before starts at equal times.

**Complexity.** $O(n\log n)$ time, $O(n)$ space.

**Pitfalls.** Tie at equal times: since intervals are half-open, an end at `t` must be released before a start at `t` (`<=`, or sort `-1` events first). Greedily assigning to "any free room" without a heap is $O(n^2)$. Meeting Rooms I (can one person attend all?) is just sorting and checking adjacent overlaps.""",
        "hints": ["You need the peak number of simultaneous meetings.", "Sort by start; a min-heap of end times tells you whether a room has freed up."],
        "links": [{"label": "LeetCode 253", "url": "https://leetcode.com/problems/meeting-rooms-ii/"}],
    },

    # ============================== Greedy ==============================
    {
        "id": "dsa-a-jump-game",
        "type": "code",
        "track": "dsa",
        "concept": "Greedy",
        "title": "Jump game (can you reach the end?)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `can_jump(nums: List[int]) -> bool`.

You start at index 0. From index `i` you may jump forward by any number of steps from 0 to `nums[i]`. Return `True` iff you can reach the last index.

**Example**
```
can_jump([2, 3, 1, 1, 4])  ->  True
can_jump([3, 2, 1, 0, 4])  ->  False      # every path gets stuck at index 3
```

**Constraints:** $1 \le n \le 10^4$, $0 \le$ `nums[i]` $\le 10^5$. Target $O(n)$.""",
        "starter": "def can_jump(nums: List[int]) -> bool:\n    pass\n",
        "solution": r'''def can_jump(nums: List[int]) -> bool:
    reach = 0                            # farthest index reachable so far
    for i, x in enumerate(nums):
        if i > reach:
            return False
        reach = max(reach, i + x)
    return True
''',
        "tests": [
            _tc("can_jump([2, 3, 1, 1, 4])", True),
            _tc("can_jump([3, 2, 1, 0, 4])", False),
            _tc("can_jump([0])", True),
            _tc("can_jump([2, 0, 0])", True, hidden=True),
            _tc("can_jump([1, 0, 1, 0])", False, hidden=True),
            _te("[can_jump(a) for a in " + repr(_JUMP_IN) + "]", repr([_can_jump_brute(a) for a in _JUMP_IN]), hidden=True),
        ],
        "answer": r"""**Approach.** Track the farthest reachable index `reach`. Scan left to right; if `i > reach` you are stuck; else `reach = max(reach, i + nums[i])`. Equivalent backward greedy: keep the leftmost index known to reach the end ("goal"), and move it to `i` whenever `i + nums[i] >= goal`; answer is `goal == 0`.

**Complexity.** $O(n)$ time, $O(1)$ space.

**Why.** Reachable indices always form a prefix `[0, reach]`: if you can reach `j`, you can reach every index before it (the jump that passes over them could have stopped earlier).

**Pitfalls.** DP over all jump lengths is $O(n \cdot \max)$ and times out; BFS is $O(n^2)$ worst case. Single element is trivially reachable. Early exit when `reach >= n - 1` is a valid optimisation.""",
        "hints": ["The set of reachable indices is always a prefix.", "Maintain the farthest reachable index while scanning."],
        "links": [{"label": "LeetCode 55", "url": "https://leetcode.com/problems/jump-game/"}],
    },
    {
        "id": "dsa-a-jump-game-ii",
        "type": "code",
        "track": "dsa",
        "concept": "Greedy",
        "title": "Jump game II (minimum jumps)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `jump(nums: List[int]) -> int`.

Same moves as Jump Game: from index `i` you may jump forward by 1 to `nums[i]` steps. The last index is guaranteed reachable. Return the minimum number of jumps from index 0 to the last index.

**Example**
```
jump([2, 3, 1, 1, 4])  ->  2      # 0 -> 1 -> 4
```

**Constraints:** $1 \le n \le 10^4$, $0 \le$ `nums[i]` $\le 1000$. Target $O(n)$.""",
        "starter": "def jump(nums: List[int]) -> int:\n    pass\n",
        "solution": r'''def jump(nums: List[int]) -> int:
    jumps = cur_end = far = 0
    for i in range(len(nums) - 1):       # never jump from the last index
        far = max(far, i + nums[i])
        if i == cur_end:                 # finished scanning the current BFS layer
            jumps += 1
            cur_end = far
    return jumps
''',
        "tests": [
            _tc("jump([2, 3, 1, 1, 4])", 2),
            _tc("jump([2, 3, 0, 1, 4])", 2),
            _tc("jump([0])", 0),
            _tc("jump([1, 2])", 1, hidden=True),
            _tc("jump([1, 1, 1, 1])", 3, hidden=True),
            _te("[jump(a) for a in " + repr(_JUMP2_IN) + "]", repr([_jump2_brute(a) for a in _JUMP2_IN]), hidden=True),
        ],
        "answer": r"""**Approach.** Implicit BFS by layers. Indices reachable with `j` jumps form a contiguous range; scan it while tracking `far`, the farthest index reachable with `j + 1` jumps. When `i` hits the end of the current range (`cur_end`), take a jump: `jumps += 1`, `cur_end = far`.

**Complexity.** $O(n)$ time, $O(1)$ space.

**Pitfalls.** Loop only to `n - 2`: at the last index you are done; looping to `n - 1` adds a spurious jump when `cur_end` equals `n - 1`. Greedy "jump to the farthest index right now" is wrong; you must pick the index in the layer that maximises `i + nums[i]`, which the layer scan does implicitly. DP $O(n^2)$ works but is too slow at scale.""",
        "hints": ["Think of BFS: indices reachable in exactly j jumps form a contiguous block.", "Scan each block to find how far the next block extends."],
        "links": [{"label": "LeetCode 45", "url": "https://leetcode.com/problems/jump-game-ii/"}],
    },
    {
        "id": "dsa-a-gas-station",
        "type": "code",
        "track": "dsa",
        "concept": "Greedy",
        "title": "Gas station (circular tour start)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `can_complete_circuit(gas: List[int], cost: List[int]) -> int`.

Stations `0..n-1` sit on a circle. At station `i` you gain `gas[i]` fuel; driving from `i` to `i+1` (mod $n$) costs `cost[i]`. Starting with an empty tank, return the station index from which you can drive around the whole circle once (the tank may never go negative), or `-1` if impossible. If a solution exists it is unique.

**Example**
```
can_complete_circuit([1, 2, 3, 4, 5], [3, 4, 5, 1, 2])  ->  3
```

**Constraints:** $1 \le n \le 10^5$, $0 \le$ `gas[i]`, `cost[i]` $\le 10^4$. Target $O(n)$.""",
        "starter": "def can_complete_circuit(gas: List[int], cost: List[int]) -> int:\n    pass\n",
        "solution": r'''def can_complete_circuit(gas: List[int], cost: List[int]) -> int:
    if sum(gas) < sum(cost):
        return -1
    start = tank = 0
    for i in range(len(gas)):
        tank += gas[i] - cost[i]
        if tank < 0:                     # no station in [start, i] can be the start
            start = i + 1
            tank = 0
    return start
''',
        "tests": [
            _tc("can_complete_circuit([1, 2, 3, 4, 5], [3, 4, 5, 1, 2])", 3),
            _tc("can_complete_circuit([2, 3, 4], [3, 4, 3])", -1),
            _tc("can_complete_circuit([5], [4])", 0),
            _tc("can_complete_circuit([3, 1, 1], [1, 2, 2])", 0, hidden=True),
            _tc("can_complete_circuit([5, 1, 2, 3, 4], [4, 4, 1, 5, 1])", _gas_valid_starts([5, 1, 2, 3, 4], [4, 4, 1, 5, 1])[0], hidden=True),
            _te("[can_complete_circuit(g, c) for g, c, _ in " + repr(_GAS_IN) + "]", repr([ans for _, _, ans in _GAS_IN]), hidden=True),
        ],
        "answer": r"""**Approach.** If total gas < total cost, return -1. Otherwise scan once with a running tank from a candidate `start`; whenever the tank goes negative at `i`, set `start = i + 1` and reset the tank.

**Why.** (1) If you start at `s` and first fail at `i`, then any start `k` in `(s, i]` also fails before `i + 1`: you arrived at `k` from `s` with a non-negative tank, so starting at `k` with 0 can only be worse. (2) If the total is non-negative, the start left after the scan works: the segment from it to the end is non-negative, and the deficit of the prefix before it is covered by the total surplus.

**Complexity.** $O(n)$ time, $O(1)$ space. Brute force (simulate from every start) is $O(n^2)$.

**Pitfalls.** Resetting `start` to `i` instead of `i + 1`. Checking the total only at the end without the reset logic. Equivalent view: the answer is the index right after the minimum of the prefix sums of `gas - cost`.""",
        "hints": ["If the total gas is at least the total cost, some start works.", "If you run dry at i starting from s, no station between s and i can be the start."],
        "links": [{"label": "LeetCode 134", "url": "https://leetcode.com/problems/gas-station/"}],
    },

    # ============================== Bit manipulation ==============================
    {
        "id": "dsa-a-single-number",
        "type": "code",
        "track": "dsa",
        "concept": "Bit manipulation",
        "title": "Single number (every other appears twice)",
        "difficulty": "easy",
        "priority": 1,
        "prompt": r"""Implement `single_number(nums: List[int]) -> int`.

Every value in `nums` appears exactly twice except one, which appears once. Return that value using $O(n)$ time and $O(1)$ extra space.

**Example**
```
single_number([4, 1, 2, 1, 2])  ->  4
```

**Constraints:** $1 \le n \le 3\cdot 10^4$ ($n$ odd), values in $[-3\cdot 10^4, 3\cdot 10^4]$.""",
        "starter": "def single_number(nums: List[int]) -> int:\n    pass\n",
        "solution": r'''def single_number(nums: List[int]) -> int:
    acc = 0
    for x in nums:
        acc ^= x                         # pairs cancel: x ^ x = 0
    return acc
''',
        "tests": [
            _tc("single_number([2, 2, 1])", 1),
            _tc("single_number([4, 1, 2, 1, 2])", 4),
            _tc("single_number([1])", 1),
            _tc("single_number([-3, 7, 7])", -3, hidden=True),
            _tc(_c("single_number", _SN_IN), _SN_BASE[-1], hidden=True),
        ],
        "answer": r"""**Approach.** XOR everything. XOR is associative and commutative, `x ^ x = 0` and `x ^ 0 = x`, so all pairs cancel and the single value remains.

**Complexity.** $O(n)$ time, $O(1)$ space.

**Pitfalls / follow-ups.** A hash set or `2*sum(set) - sum` uses $O(n)$ space. Negative numbers are fine in Python (infinite two's complement). Two singles (LeetCode 260): XOR all to get `a ^ b`, split the numbers by any set bit of it (e.g. `d & -d`), XOR each group. Every other value thrice: count bits mod 3 (Single Number II).""",
        "hints": ["Which binary operation makes a value cancel with itself?"],
        "links": [{"label": "LeetCode 136", "url": "https://leetcode.com/problems/single-number/"}],
    },
    {
        "id": "dsa-a-counting-bits",
        "timeout": 30,
        "type": "code",
        "track": "dsa",
        "concept": "Bit manipulation",
        "title": "Counting bits for 0..n",
        "difficulty": "easy",
        "priority": 1,
        "prompt": r"""Implement `count_bits(n: int) -> List[int]`.

Return a list `ans` of length `n + 1` where `ans[i]` is the number of 1 bits in the binary form of `i`. Do it in $O(n)$ total, without a per-number popcount loop.

**Example**
```
count_bits(5)  ->  [0, 1, 1, 2, 1, 2]
```

**Constraints:** $0 \le n \le 10^5$.""",
        "starter": "def count_bits(n: int) -> List[int]:\n    pass\n",
        "solution": r'''def count_bits(n: int) -> List[int]:
    ans = [0] * (n + 1)
    for i in range(1, n + 1):
        ans[i] = ans[i >> 1] + (i & 1)   # drop the last bit, add it back
    return ans
''',
        "tests": [
            _tc("count_bits(2)", [0, 1, 1]),
            _tc("count_bits(5)", [0, 1, 1, 2, 1, 2]),
            _tc("count_bits(0)", [0]),
            _tc("count_bits(16)", [bin(i).count("1") for i in range(17)], hidden=True),
            _te("count_bits(100000)", "[bin(i).count('1') for i in range(100001)]", hidden=True),
        ],
        "answer": r"""**Approach.** DP on the binary representation: `ans[i] = ans[i >> 1] + (i & 1)` (shift out the lowest bit). Alternatives: `ans[i] = ans[i & (i - 1)] + 1` (clear the lowest set bit), or `ans[i] = ans[i - msb] + 1` with the most significant power of two.

**Complexity.** $O(n)$ time, $O(n)$ output.

**Pitfalls.** Per-number popcount is $O(n \log n)$ (fine in practice, but not what is asked). Know the tricks: `x & (x - 1)` clears the lowest set bit (Kernighan's popcount loops once per set bit); `x & -x` isolates it.""",
        "hints": ["How does the bit count of i relate to that of i // 2?"],
        "links": [{"label": "LeetCode 338", "url": "https://leetcode.com/problems/counting-bits/"}],
    },
    {
        "id": "dsa-a-single-number-ii",
        "type": "code",
        "track": "dsa",
        "concept": "Bit manipulation",
        "title": "Single number II (every other appears three times)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `single_number_ii(nums: List[int]) -> int`.

Every value appears exactly three times except one, which appears once. Return it in $O(n)$ time and $O(1)$ extra space. Values can be negative.

**Example**
```
single_number_ii([0, 1, 0, 1, 0, 1, 99])  ->  99
```

**Constraints:** $1 \le n \le 3\cdot 10^4$, values fit in a signed 32-bit int.""",
        "starter": "def single_number_ii(nums: List[int]) -> int:\n    pass\n",
        "solution": r'''def single_number_ii(nums: List[int]) -> int:
    ones = twos = 0                      # per bit: count mod 3 encoded in (twos, ones)
    for x in nums:
        ones = (ones ^ x) & ~twos
        twos = (twos ^ x) & ~ones
    return ones
''',
        "tests": [
            _tc("single_number_ii([2, 2, 3, 2])", 3),
            _tc("single_number_ii([0, 1, 0, 1, 0, 1, 99])", 99),
            _tc("single_number_ii([7])", 7),
            _tc("single_number_ii([-2, -2, 1, 1, 4, 1, 4, 4, -4, -2])", -4, hidden=True),
            _tc("single_number_ii([-2147483648, 5, 5, 5])", -2147483648, hidden=True),
            _tc(_c("single_number_ii", _SN2_IN), _SN2_BASE[-1], hidden=True),
        ],
        "answer": r"""**Approach 1 (bit counting).** For each of the 32 bit positions, count how many numbers have that bit set; the count mod 3 is the single number's bit. In Python, convert the 32-bit pattern back to signed: if bit 31 is set, subtract $2^{32}$.

**Approach 2 (two-register state machine).** Keep `ones`, `twos` so each bit counts occurrences mod 3 as states 00 → 01 → 10 → 00: `ones = (ones ^ x) & ~twos`, `twos = (twos ^ x) & ~ones`. After all numbers, `ones` holds the answer. Python's unbounded two's-complement ints make this correct for negatives with no conversion.

**Complexity.** $O(n)$ time ($32n$ for approach 1), $O(1)$ space.

**Pitfalls.** Approach 1 in Python returns $2^{32} - 4$ instead of $-4$ without the sign fix. A hash map or `(3*sum(set) - sum) // 2` uses $O(n)$ space. Generalises: every value $k$ times except one → count bits mod $k$.""",
        "hints": ["Look at one bit position at a time: what is the count of set bits modulo 3?", "Track the per-bit count mod 3 with two integers used as bitsets."],
        "links": [{"label": "LeetCode 137", "url": "https://leetcode.com/problems/single-number-ii/"}],
    },

    # ============================== Math & matrix ==============================
    {
        "id": "dsa-a-rotate-image",
        "type": "code",
        "track": "dsa",
        "concept": "Math & matrix",
        "title": "Rotate a square matrix 90° clockwise in place",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `rotate(matrix: List[List[int]]) -> None`.

Rotate the $n \times n$ matrix by 90° clockwise **in place** (modify `matrix`; do not allocate another matrix). Return nothing.

Tests call the predefined helper `rotated(matrix)`, which calls `rotate(matrix)` and returns the same matrix object.

**Example**
```
rotated([[1, 2, 3], [4, 5, 6], [7, 8, 9]])  ->  [[7, 4, 1], [8, 5, 2], [9, 6, 3]]
```

**Constraints:** $1 \le n \le 20$, values in $[-1000, 1000]$.""",
        "starter": "def rotate(matrix: List[List[int]]) -> None:\n    pass\n",
        "setup": ROTATE_SETUP,
        "solution": r'''def rotate(matrix: List[List[int]]) -> None:
    n = len(matrix)
    for i in range(n):                   # transpose
        for j in range(i + 1, n):
            matrix[i][j], matrix[j][i] = matrix[j][i], matrix[i][j]
    for row in matrix:                   # mirror each row
        row.reverse()
''',
        "tests": [
            _tc("rotated([[1, 2, 3], [4, 5, 6], [7, 8, 9]])", [[7, 4, 1], [8, 5, 2], [9, 6, 3]]),
            _tc("rotated([[1]])", [[1]]),
            _tc("rotated([[1, 2], [3, 4]])", [[3, 1], [4, 2]]),
            _tc("rotated([[5, 1, 9, 11], [2, 4, 8, 10], [13, 3, 6, 7], [15, 14, 12, 16]])", [[15, 13, 2, 5], [14, 3, 4, 1], [12, 6, 8, 9], [16, 7, 10, 11]], hidden=True),
            _tc(_c("rotated", _ROT5), [list(r) for r in zip(*_ROT5[::-1])], hidden=True),
        ],
        "answer": r"""**Approach.** Clockwise rotation maps `(i, j) -> (j, n-1-i)`. Decompose it: **transpose** (swap `(i, j)` and `(j, i)` for `j > i`), then **reverse each row**. Alternatively rotate four cells at a time layer by layer: for each ring and offset, cycle top → right → bottom → left.

**Complexity.** $O(n^2)$ time, $O(1)$ extra space.

**Pitfalls.** Transposing over the full square (both `(i, j)` and `(j, i)`) swaps twice and undoes itself; loop `j > i` only. Counter-clockwise is transpose + reverse columns (or reverse rows first, then transpose). `matrix = [list(r) for r in zip(*matrix[::-1])]` rebinds a local name and leaves the caller's matrix unchanged; `matrix[:] = ...` mutates the outer list but still allocates $O(n^2)$.""",
        "hints": ["A rotation is a composition of two reflections.", "Transpose, then reverse each row."],
        "links": [{"label": "LeetCode 48", "url": "https://leetcode.com/problems/rotate-image/"}],
    },
    {
        "id": "dsa-a-spiral-matrix",
        "type": "code",
        "track": "dsa",
        "concept": "Math & matrix",
        "title": "Spiral order of a matrix",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `spiral_order(matrix: List[List[int]]) -> List[int]`.

Return all elements of the $m \times n$ matrix in clockwise spiral order, starting at the top-left corner and moving right first.

**Example**
```
spiral_order([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])  ->  [1, 2, 3, 4, 8, 12, 11, 10, 9, 5, 6, 7]
```

**Constraints:** $1 \le m, n \le 10$.""",
        "starter": "def spiral_order(matrix: List[List[int]]) -> List[int]:\n    pass\n",
        "solution": r'''def spiral_order(matrix: List[List[int]]) -> List[int]:
    out = []
    top, bot, left, right = 0, len(matrix) - 1, 0, len(matrix[0]) - 1
    while top <= bot and left <= right:
        for c in range(left, right + 1):
            out.append(matrix[top][c])
        for r in range(top + 1, bot + 1):
            out.append(matrix[r][right])
        if top < bot:                    # a bottom row distinct from the top row
            for c in range(right - 1, left - 1, -1):
                out.append(matrix[bot][c])
        if left < right:                 # a left column distinct from the right column
            for r in range(bot - 1, top, -1):
                out.append(matrix[r][left])
        top, bot, left, right = top + 1, bot - 1, left + 1, right - 1
    return out
''',
        "tests": [
            _tc("spiral_order([[1, 2, 3], [4, 5, 6], [7, 8, 9]])", [1, 2, 3, 6, 9, 8, 7, 4, 5]),
            _tc("spiral_order([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])", [1, 2, 3, 4, 8, 12, 11, 10, 9, 5, 6, 7]),
            _tc("spiral_order([[1]])", [1]),
            _tc("spiral_order([[1, 2, 3]])", [1, 2, 3], hidden=True),
            _tc("spiral_order([[1], [2], [3]])", [1, 2, 3], hidden=True),
            _tc("spiral_order([[1, 2], [3, 4], [5, 6]])", _spiral_brute([[1, 2], [3, 4], [5, 6]]), hidden=True),
            _tc(_c("spiral_order", _SPIRAL_45), _spiral_brute(_SPIRAL_45), hidden=True),
            _tc(_c("spiral_order", _SPIRAL_RAND), _spiral_brute(_SPIRAL_RAND), hidden=True),
        ],
        "answer": r"""**Approach.** Peel layers with four boundaries `top, bot, left, right`: traverse the top row left→right, the right column downward, then (only if the layer has more than one row) the bottom row right→left, and (only if it has more than one column) the left column upward; shrink all four boundaries.

**Complexity.** $O(mn)$ time, $O(1)$ extra besides the output.

**Pitfalls.** The guards `top < bot` and `left < right` are the whole problem: without them a single remaining row or column is emitted twice (`[[1, 2, 3]]`, `[[1], [2], [3]]`, the middle row of a 3×4). Alternative: simulate with a direction vector and a visited grid (turn right when blocked), $O(mn)$ extra memory.""",
        "hints": ["Maintain four shrinking boundaries.", "Guard the bottom-row and left-column passes when the layer is a single row or column."],
        "links": [{"label": "LeetCode 54", "url": "https://leetcode.com/problems/spiral-matrix/"}],
    },
    {
        "id": "dsa-a-pow",
        "timeout": 30,
        "type": "code",
        "track": "dsa",
        "concept": "Math & matrix",
        "title": "Pow(x, n) by fast exponentiation",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `my_pow(x: float, n: int) -> float` computing $x^n$ in $O(\log |n|)$ multiplications, without using `**`, `pow` or `math.pow`.

**Example**
```
my_pow(2.0, 10)  ->  1024.0
my_pow(2.0, -2)  ->  0.25
```

**Constraints:** $-100 < x < 100$, $-2^{31} \le n \le 2^{31} - 1$, $x \ne 0$ when $n \le 0$, and $|x^n| \le 10^4$. Answers are checked with a relative tolerance.""",
        "starter": "def my_pow(x: float, n: int) -> float:\n    pass\n",
        "solution": r'''def my_pow(x: float, n: int) -> float:
    if n < 0:
        x, n = 1.0 / x, -n
    result = 1.0
    while n:
        if n & 1:                        # this bit of n contributes x^(2^k)
            result *= x
        x *= x
        n >>= 1
    return result
''',
        "tests": [
            _tc("my_pow(2.0, 10)", 1024.0),
            _tc("my_pow(2.1, 3)", 2.1 ** 3),
            _tc("my_pow(2.0, -2)", 0.25),
            _tc("my_pow(5.0, 0)", 1.0, hidden=True),
            _tc("my_pow(-2.0, -3)", -0.125, hidden=True),
            _tc("my_pow(1.0, -2147483648)", 1.0, hidden=True),
            _tc("my_pow(-1.0, 2147483647)", -1.0, hidden=True),
            _tc("my_pow(1.00000001, 100000000)", 1.00000001 ** 100000000, hidden=True, tol=1e-5),
            _tc("my_pow(0.5, 13)", 0.5 ** 13, hidden=True),
        ],
        "answer": r"""**Approach.** Binary exponentiation: $x^n = \prod_{k:\,\text{bit }k\text{ of }n = 1} x^{2^k}$. Square `x` each step and multiply it into the result when the current bit of `n` is set. For negative `n`, compute $(1/x)^{-n}$. Recursive form: $x^n = (x^{n/2})^2$ times $x$ if $n$ is odd.

**Complexity.** $O(\log |n|)$ time, $O(1)$ space iteratively ($O(\log n)$ stack recursively).

**Pitfalls.**
- Negating $n = -2^{31}$ overflows a 32-bit int in C++/Java (use a 64-bit copy); harmless in Python.
- A linear loop is $2^{31}$ multiplications.
- Recursing as `pow(x, n/2) * pow(x, n/2)` recomputes both halves and is $O(n)$.
- Same skeleton gives modular exponentiation and matrix power (Fibonacci in $O(\log n)$, linear recurrences).""",
        "hints": ["x^n = (x^(n/2))^2 when n is even.", "Walk the bits of n, squaring x at each step."],
        "links": [{"label": "LeetCode 50", "url": "https://leetcode.com/problems/powx-n/"}],
    },
]


# ---------------------------------------------------------------------------------------------
# Quality pass 2026-12-02: items added from NeetCode 150 / Grind 169 / company-frequency gaps.
# Expected values come from the independent brute forces below, never from the reference solutions.
# ---------------------------------------------------------------------------------------------
import ast as _ast
import bisect as _bisect
import math as _math
from collections import deque as _deque, defaultdict as _defaultdict
from fractions import Fraction as _Fraction
from itertools import permutations as _permutations

import numpy as _np

_RN = random.Random(20261203)

STR_SETUP = RAND_SETUP + r'''

def rand_str(n, alphabet, seed):
    """Deterministic string of n characters drawn from alphabet."""
    r = _random.Random(seed)
    return "".join(r.choice(alphabet) for _ in range(n))
'''
_SS = {}
exec(STR_SETUP, _SS)
rand_str = _SS["rand_str"]


# ----- prefix sums & range queries
def _subsum_brute(a, k):
    c = 0
    for i in range(len(a)):
        s = 0
        for j in range(i, len(a)):
            s += a[j]
            c += s == k
    return c


def _subsum_zero_pairs(a):
    # k = 0: a subarray sums to 0 iff its two bounding prefix sums are equal; count equal pairs.
    seen, s = Counter([0]), 0
    for x in a:
        s += x
        seen[s] += 1
    return sum(c * (c - 1) // 2 for c in seen.values())


def _shortest_brute(a, k):
    best = -1
    for i in range(len(a)):
        s = 0
        for j in range(i, len(a)):
            s += a[j]
            if s >= k:                       # first hit from i is the shortest from i
                if best == -1 or j - i + 1 < best:
                    best = j - i + 1
                break
    return best


def _shortest_by_length(a, k):
    # Vectorised brute force: try every length L in increasing order.
    P = _np.concatenate([[0], _np.cumsum(_np.asarray(a, dtype=_np.int64))])
    for L in range(1, len(a) + 1):
        if (P[L:] - P[:-L]).max() >= k:
            return L
    return -1


def _count_smaller_brute(a):
    return [sum(1 for y in a[i + 1:] if y < x) for i, x in enumerate(a)]


def _count_smaller_insort(a):
    seen, out = [], []
    for x in reversed(a):
        out.append(_bisect.bisect_left(seen, x))
        _bisect.insort(seen, x)
    return out[::-1]


# ----- stack
def _sum_mins_brute(a):
    tot = 0
    for i in range(len(a)):
        m = a[i]
        for j in range(i, len(a)):
            m = min(m, a[j])
            tot += m
    return tot % (10 ** 9 + 7)


def _sum_mins_numpy(a):
    arr = _np.asarray(a, dtype=_np.int64)
    tot = 0
    for i in range(len(arr)):
        tot += int(_np.minimum.accumulate(arr[i:]).sum())
    return tot % (10 ** 9 + 7)


def _calc_ref(s, bound=None):
    """Reference evaluator: Python's own parser for precedence, exact truncating division.
    With `bound`, raises OverflowError if any intermediate value reaches it in magnitude."""
    def ev(node):
        v = ev_(node)
        if bound is not None and abs(v) >= bound:
            raise OverflowError
        return v

    def ev_(node):
        if isinstance(node, _ast.Expression):
            return ev(node.body)
        if isinstance(node, _ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, _ast.UnaryOp) and isinstance(node.op, _ast.USub):
            return -ev(node.operand)
        if isinstance(node, _ast.BinOp):
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, _ast.Add):
                return a + b
            if isinstance(node.op, _ast.Sub):
                return a - b
            if isinstance(node.op, _ast.Mult):
                return a * b
            if isinstance(node.op, _ast.Div):
                return _math.trunc(_Fraction(a, b))
        raise ValueError(_ast.dump(node))
    return ev(_ast.parse(s.strip(), mode="eval"))


def _rand_expr(r, depth):
    if depth == 0 or r.random() < 0.3:
        return str(r.randint(0, 30))
    kind = r.random()
    if kind < 0.2:
        return "(" + _rand_expr(r, depth - 1) + ")"
    if kind < 0.3:
        return "(-" + _rand_expr(r, depth - 1) + ")"
    op = r.choice(["+", "-", "*", "/", " + ", " - ", "*", " / "])
    return _rand_expr(r, depth - 1) + op + _rand_expr(r, depth - 1)


def _calc_cases(n):
    out = []
    while len(out) < n:
        e = _rand_expr(_RN, 4)
        if _RN.random() < 0.3:
            e = "-" + "(" + e + ")"
        try:
            v = _calc_ref(e, bound=10 ** 12)
        except (ZeroDivisionError, OverflowError):
            continue
        out.append(e)
    return out


# ----- sliding window
def _char_rep_brute(s, k):
    best = 0
    for i in range(len(s)):
        cnt = Counter()
        for j in range(i, len(s)):
            cnt[s[j]] += 1
            if j - i + 1 - max(cnt.values()) <= k:
                best = max(best, j - i + 1)
    return best


def _char_rep_per_letter(s, k):
    # Independent method: for each target letter, longest window with <= k other letters.
    best = 0
    for c in set(s):
        left = bad = 0
        for right, ch in enumerate(s):
            bad += ch != c
            while bad > k:
                bad -= s[left] != c
                left += 1
            best = max(best, right - left + 1)
    return best


def _k_distinct_brute(a, k):
    tot = 0
    for i in range(len(a)):
        seen = set()
        for j in range(i, len(a)):
            seen.add(a[j])
            if len(seen) > k:
                break
            tot += len(seen) == k
    return tot


def _k_distinct_next_occ(a, k):
    # Independent: for each start i, the ends with exactly k distinct values lie between the k-th and
    # (k+1)-th smallest "first occurrence at or after i" over all values (few distinct values only).
    n, vals = len(a), sorted(set(a))
    nxt = {v: n for v in vals}
    tot = 0
    for i in range(n - 1, -1, -1):
        nxt[a[i]] = i
        firsts = sorted(nxt.values())
        if len(firsts) >= k and firsts[k - 1] < n:
            tot += (firsts[k] if len(firsts) > k else n) - firsts[k - 1]
    return tot


# ----- binary search
SEARCH_RANGE_SETUP = RAND_SETUP + r'''

class CountingList:
    """Read-only sequence that counts element reads (slicing is not allowed)."""

    def __init__(self, data):
        self._d = data
        self.reads = 0

    def __len__(self):
        return len(self._d)

    def __getitem__(self, i):
        if isinstance(i, slice):
            raise TypeError("slicing is not allowed in this test")
        self.reads += 1
        return self._d[i]


def sorted_data(n, max_val, seed):
    r = _random.Random(seed)
    return sorted(r.randint(0, max_val) for _ in range(n))


def probe(n, max_val, target, seed):
    """Runs search_range on a large CountingList; returns [answer, few_reads]."""
    nums = CountingList(sorted_data(n, max_val, seed))
    res = search_range(nums, target)
    return [list(res), nums.reads <= 4 * n.bit_length() + 10]
'''
_SRS = {}
exec(SEARCH_RANGE_SETUP, _SRS)


def _range_brute(a, t):
    idx = [i for i, x in enumerate(a) if x == t]
    return [idx[0], idx[-1]] if idx else [-1, -1]


# ----- linked list
RANDOM_LIST_SETUP = r'''
class Node:
    def __init__(self, val=0, next=None, random=None):
        self.val = val
        self.next = next
        self.random = random

    def __repr__(self):
        return f"Node({self.val})"


def build_random_list(pairs):
    """[[val, random_index or None], ...] -> head (None for [])."""
    nodes = [Node(v) for v, _ in pairs]
    for i, (_, r) in enumerate(pairs):
        if i + 1 < len(nodes):
            nodes[i].next = nodes[i + 1]
        nodes[i].random = nodes[r] if r is not None else None
    return nodes[0] if nodes else None


def to_pairs(head, limit=100000):
    nodes, index = [], {}
    while head is not None and len(nodes) < limit:
        index[id(head)] = len(nodes)
        nodes.append(head)
        head = head.next
    return [[n.val, None if n.random is None else index.get(id(n.random), "points outside the copy")]
            for n in nodes]


def copy_case(pairs):
    """Builds the list, calls copy_random_list, checks the original is intact and shares no node
    with the copy, and returns the copy in [[val, random_index], ...] form."""
    head = build_random_list(pairs)
    orig, cur = [], head
    while cur is not None:
        orig.append(cur)
        cur = cur.next
    snap = [(n.val, n.next, n.random) for n in orig]
    res = copy_random_list(head)
    if any(n.val != v or n.next is not nx or n.random is not rd for n, (v, nx, rd) in zip(orig, snap)):
        return "the original list was modified"
    ids = {id(n) for n in orig}
    cur, steps = res, 0
    while cur is not None and steps < 100000:
        if id(cur) in ids:
            return "the copy shares nodes with the original"
        cur, steps = cur.next, steps + 1
    return to_pairs(res)
'''


def _rand_pairs(n, vals=(-50, 50)):
    return [[_RN.randint(*vals), _RN.choice([None, _RN.randrange(n)])] for _ in range(n)]


# ----- design
LFU_SETUP = r'''
import random as _random


def lfu_gen(seed, n_ops, cap, keys):
    r = _random.Random(seed)
    ops, args = ["LFUCache"], [[cap]]
    for _ in range(n_ops):
        k = r.randint(1, keys)
        if r.random() < 0.5:
            ops.append("put")
            args.append([k, r.randint(0, 10 ** 4)])
        else:
            ops.append("get")
            args.append([k])
    return ops, args


def lfu_stress(seed, n_ops, cap, keys):
    """Runs run_ops on a long generated sequence and returns a digest of the outputs."""
    ops, args = lfu_gen(seed, n_ops, cap, keys)
    out = run_ops(ops, args)
    return sum((i % 9973 + 1) * (v + 2) for i, v in enumerate(out) if v is not None)
'''
_LFS = {}
exec(LFU_SETUP, _LFS)


def _lfu_ref(ops, args):
    """Reference LFU: per-key [value, count, last_use_tick]; evict min (count, tick) found with a
    lazily-cleaned heap of snapshots."""
    out, tick, data, heap, cap = [], 0, {}, [], 0
    for op, a in zip(ops, args):
        tick += 1
        if op == "LFUCache":
            cap, data, heap = a[0], {}, []
            out.append(None)
            continue
        key = a[0]
        if key in data:
            data[key][1] += 1
            data[key][2] = tick
            heapq.heappush(heap, (data[key][1], tick, key))
        if op == "get":
            out.append(data[key][0] if key in data else -1)
            continue
        if key in data:
            data[key][0] = a[1]
        else:
            if len(data) == cap:
                while True:
                    c, t, k = heapq.heappop(heap)
                    if k in data and data[k][1] == c and data[k][2] == t:
                        del data[k]
                        break
            data[key] = [a[1], 1, tick]
            heapq.heappush(heap, (1, tick, key))
        out.append(None)
    return out


def _lfu_digest(out):
    return sum((i % 9973 + 1) * (v + 2) for i, v in enumerate(out) if v is not None)


def _lfu_small(n_ops, cap, keys):
    ops, args = _LFS["lfu_gen"](_RN.randrange(10 ** 9), n_ops, cap, keys)
    return ops, args, _lfu_ref(ops, args)


RS_SETUP = r'''
import random as _random
from collections import Counter as _Counter


def rs_run(ops, args):
    """Runs the operations on your RandomizedSet. insert/remove outputs are returned as-is; each
    getRandom output is replaced by True if the value was in the set at that moment, else False."""
    obj, ref, out = None, set(), []
    for op, a in zip(ops, args):
        if op == "RandomizedSet":
            obj, ref = RandomizedSet(), set()
            out.append(None)
        elif op == "insert":
            out.append(obj.insert(a[0]))
            ref.add(a[0])
        elif op == "remove":
            out.append(obj.remove(a[0]))
            ref.discard(a[0])
        else:
            out.append(obj.getRandom() in ref)
    return out


def rs_uniform(draws):
    """After a few inserts and removes, draws getRandom many times; True if every live value
    appears with frequency close to 1/5 and nothing else appears."""
    obj = RandomizedSet()
    for v in (10, 20, 30, 40, 50, 60):
        obj.insert(v)
    obj.remove(30)
    obj.remove(10)
    obj.insert(70)
    cnt = _Counter(obj.getRandom() for _ in range(draws))
    sd = (draws * 0.2 * 0.8) ** 0.5
    return sorted(cnt) == [20, 40, 50, 60, 70] and all(abs(c - draws / 5) < 6 * sd for c in cnt.values())


def rs_gen(seed, n_ops, max_val):
    r = _random.Random(seed)
    ops, args = ["RandomizedSet"], [[]]
    for _ in range(n_ops):
        x = r.random()
        if x < 0.45:
            ops.append("insert")
            args.append([r.randint(0, max_val)])
        elif x < 0.8:
            ops.append("remove")
            args.append([r.randint(0, max_val)])
        else:
            ops.append("getRandom")
            args.append([])
    return ops, args


def rs_stress(seed, n_ops, max_val):
    """Digest of a long random run: [weighted count of True insert/remove results, all getRandom ok]."""
    ops, args = rs_gen(seed, n_ops, max_val)
    out = rs_run(ops, args)
    dig = sum(i % 1000 for i, (op, v) in enumerate(zip(ops, out)) if op in ("insert", "remove") and v is True)
    return [dig, all(v for op, v in zip(ops, out) if op == "getRandom")]
'''
_RSS = {}
exec(RS_SETUP, _RSS)


def _rs_ref(ops, args):
    out, s = [], set()
    for op, a in zip(ops, args):
        if op == "RandomizedSet":
            s = set()
            out.append(None)
        elif op == "insert":
            out.append(a[0] not in s)
            s.add(a[0])
        elif op == "remove":
            out.append(a[0] in s)
            s.discard(a[0])
        else:
            out.append(True)       # any member is acceptable
    return out


def _rs_stress_ref(seed, n_ops, max_val):
    ops, args = _RSS["rs_gen"](seed, n_ops, max_val)
    out = _rs_ref(ops, args)
    dig = sum(i % 1000 for i, (op, v) in enumerate(zip(ops, out)) if op in ("insert", "remove") and v is True)
    return [dig, True]


# ----- trees
BUILD_TREE_SETUP = TREE_SETUP + r'''

def bt_case(preorder, inorder):
    """Calls build_from_traversals and returns the result as a level-order list."""
    return tree_to_list(build_from_traversals(list(preorder), list(inorder)))
'''


def _rand_unique_tree(n, skew=None):
    """Random binary tree with distinct values; returns (level-order list, preorder, inorder)."""
    TreeNode = _TS["TreeNode"]
    vals = _RN.sample(range(-3000, 3001), n)
    if n == 0:
        return [], [], []
    root = TreeNode(vals[0])
    if skew:
        cur = root
        for v in vals[1:]:
            child = TreeNode(v)
            setattr(cur, skew, child)
            cur = child
    else:
        slots = [(root, "left"), (root, "right")]
        for v in vals[1:]:
            node, side = slots.pop(_RN.randrange(len(slots)))
            child = TreeNode(v)
            setattr(node, side, child)
            slots += [(child, "left"), (child, "right")]
    pre, ino, stack, cur = [], [], [], root
    st = [root]
    while st:                         # iterative preorder
        x = st.pop()
        if x is None:
            continue
        pre.append(x.val)
        st.append(x.right)
        st.append(x.left)
    while stack or cur:               # iterative inorder
        while cur:
            stack.append(cur)
            cur = cur.left
        cur = stack.pop()
        ino.append(cur.val)
        cur = cur.right
    return _TS["tree_to_list"](root), pre, ino


# ----- two pointers / arrays
NEXT_PERM_SETUP = r'''

def np_case(nums):
    """Calls next_permutation on a copy and returns that same list (the change must be in place)."""
    a = list(nums)
    next_permutation(a)
    return a


def np_cycle(start, steps):
    """Applies next_permutation `steps` times to one list and records every state."""
    a, seen = list(start), []
    for _ in range(steps):
        next_permutation(a)
        seen.append(list(a))
    return seen
'''


def _next_perm_brute(a):
    perms = sorted(set(_permutations(a)))
    i = perms.index(tuple(a))
    return list(perms[(i + 1) % len(perms)])


def _first_missing_brute(a):
    s, x = set(a), 1
    while x in s:
        x += 1
    return x


def _circ_brute(a):
    n, best = len(a), None
    for i in range(n):
        s = 0
        for L in range(1, n + 1):
            s += a[(i + L - 1) % n]
            best = s if best is None or s > best else best
    return best


def _circ_window_min(a):
    # Independent method: max over j of P[j] - min(P[j-n .. j-1]) on the doubled array.
    n = len(a)
    P = [0]
    for x in a + a:
        P.append(P[-1] + x)
    dq, best = _deque([0]), None
    for j in range(1, 2 * n + 1):
        while dq and dq[0] < j - n:
            dq.popleft()
        v = P[j] - P[dq[0]]
        best = v if best is None or v > best else best
        while dq and P[dq[-1]] >= P[j]:
            dq.pop()
        dq.append(j)
    return best


# ----- string matching
def _occ_brute(t, p):
    return [i for i in range(len(t) - len(p) + 1) if t[i:i + len(p)] == p]


def _pi_brute(s):
    return [max(k for k in range(i + 1) if s[:k] == s[i - k + 1:i + 1]) for i in range(len(s))]


LDS_SETUP = STR_SETUP + r'''

def lds_case(s):
    """Calls longest_dup_substring(s); returns [length, occurs at least twice in s]."""
    out = longest_dup_substring(s)
    if not isinstance(out, str):
        return "expected a string"
    if out == "":
        return [0, True]
    first = s.find(out)
    return [len(out), first >= 0 and s.find(out, first + 1) >= 0]
'''


def _lds_len_exact(s):
    # Independent: binary search on L with an exact set of substrings (no hashing tricks).
    def has(L):
        if L == 0:
            return True
        seen = set()
        for i in range(len(s) - L + 1):
            t = s[i:i + L]
            if t in seen:
                return True
            seen.add(t)
        return False
    lo = 0                       # exponential search for an upper bound, then binary search
    hi = 1
    while hi < len(s) and has(hi):
        lo, hi = hi, hi * 2
    hi = min(hi, len(s) - 1)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if has(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def _lds_len_brute(s):
    best = 0
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            k = 0
            while j + k < len(s) and s[i + k] == s[j + k]:
                k += 1
            best = max(best, k)
    return best


# ----- pre-generated cases (block A)
_SUBSUM_IN = [_RN.randint(-5, 5) for _ in range(80)]
_SUBSUM_BIG = rand_ints(60000, -3, 3, 11)
_SHORT_IN = [([_RN.randint(-10, 20) for _ in range(_RN.randint(1, 40))], _RN.randint(1, 60)) for _ in range(12)]
_SHORT_BIG_ARGS = (60000, -100, 100, 5)
_SHORT_BIG = rand_ints(*_SHORT_BIG_ARGS)
_SHORT_BIG_P = _np.concatenate([[0], _np.cumsum(_SHORT_BIG)])
_SHORT_BIG_K = int((_SHORT_BIG_P - _np.minimum.accumulate(_SHORT_BIG_P)).max()) - 50
_SHORT_BIG_EXP = _shortest_by_length(_SHORT_BIG, _SHORT_BIG_K)
_CS_IN = [_RN.randint(-20, 20) for _ in range(60)]
_CS_BIG = rand_ints(50000, -10 ** 4, 10 ** 4, 17)
_CS_BIG_EXP = _count_smaller_insort(_CS_BIG)
_CS_BIG_W = sum((i % 1000 + 1) * v for i, v in enumerate(_CS_BIG_EXP))
_SM_IN = [_RN.randint(1, 30) for _ in range(80)]
_SM_BIG = rand_ints(30000, 1, 30000, 23)
_SM_BIG_EXP = _sum_mins_numpy(_SM_BIG)
_CALC_RAND = _calc_cases(25)
_CHR_IN = [("".join(_RN.choice("ABC") for _ in range(_RN.randint(1, 120))), _RN.randint(0, 6)) for _ in range(8)]
_CHR_BIG = rand_str(100000, "ABCD", 29)
_CHR_BIG_EXP = _char_rep_per_letter(_CHR_BIG, 30)
_KD_IN = [([_RN.randint(1, 4) for _ in range(_RN.randint(1, 60))], _RN.randint(1, 4)) for _ in range(10)]
_KD_BIG = [6 if x == 1 else x % 5 + 1 for x in rand_ints(150000, 1, 3000, 31)]   # value 6 is rare: long windows
_KD_BIG_EXP = _k_distinct_next_occ(_KD_BIG, 5)
_SR_SMALL = sorted(_RN.randint(0, 9) for _ in range(40))
_SR_PROBES = []
for _seed, _n, _mv, _t in [(41, 200000, 20000, None), (42, 200000, 50, None), (43, 150000, 100000, -1)]:
    _data = _SRS["sorted_data"](_n, _mv, _seed)
    if _t is None:
        _t = _data[len(_data) // 3]
    _SR_PROBES.append((_n, _mv, _t, _seed, _range_brute(_data, _t)))
_CPY_RAND = _rand_pairs(300)
_LFU1 = _lfu_small(150, 3, 6)
_LFU2 = _lfu_small(200, 1, 3)
_LFU_BIG_ARGS = (77, 200000, 5000, 15000)
_LFU_BIG_EXP = _lfu_digest(_lfu_ref(*_LFS["lfu_gen"](*_LFU_BIG_ARGS)))
_RS_SMALL = _RSS["rs_gen"](12345, 120, 8)
_RS_SMALL_EXP = _rs_ref(*_RS_SMALL)
_RS_BIG_ARGS = (99, 600000, 200000)
_RS_BIG_EXP = _rs_stress_ref(*_RS_BIG_ARGS)
_BT_RAND = _rand_unique_tree(60)
_BT_SKEW = _rand_unique_tree(500, skew="right")
_BT_LSKEW = _rand_unique_tree(400, skew="left")
_NP_IN = [[_RN.randint(1, 4) for _ in range(7)] for _ in range(6)]
_FMP_IN = [[_RN.randint(-3, 12) for _ in range(_RN.randint(1, 12))] for _ in range(10)]
_FMP_BIG = _SS["shuffled_range"](1, 100001, 47)
_FMP_BIG_MISSING = _FMP_BIG.pop(12345)
_CIRC_IN = [[_RN.randint(-10, 10) for _ in range(_RN.randint(1, 30))] for _ in range(10)]
_CIRC_BIG = rand_ints(100000, -1000, 1000, 53)
_CIRC_BIG_EXP = _circ_window_min(_CIRC_BIG)
_KMP_IN = [("".join(_RN.choice("ab") for _ in range(60)), "".join(_RN.choice("ab") for _ in range(_RN.randint(1, 4)))) for _ in range(8)]
_PI_IN = ["".join(_RN.choice("ab") for _ in range(25)) for _ in range(4)]
_LDS_SMALL = ["".join(_RN.choice("ab") for _ in range(_RN.randint(2, 80))) for _ in range(6)]
_LDS_3000 = rand_str(3000, "abc", 61)
_LDS_BIG = rand_str(30000, "acgt", 67)
_LDS_BIG_EXP = _lds_len_exact(_LDS_BIG)

_SRC_NEETCODE = "https://neetcode.io/practice"
_SRC_GRIND = "https://www.techinterviewhandbook.org/grind75?mode=all&grouping=topics"
_SRC_FREQ = "https://github.com/liquidslr/leetcode-company-wise-problems"
_LINK_NEETCODE = {"label": "Source: NeetCode 150", "url": _SRC_NEETCODE}
_LINK_GRIND = {"label": "Source: Grind 169", "url": _SRC_GRIND}
_LINK_FREQ = {"label": "Source: company-frequency lists", "url": _SRC_FREQ}

NEW_CORE_ITEMS = [
    # ============================== Prefix sums & range queries (new concept) ==============================
    {
        "id": "dsa-a-subarray-sum-k",
        "timeout": 30,
        "type": "code",
        "track": "dsa",
        "concept": "Prefix sums & range queries",
        "title": "Count subarrays that sum to k (prefix sums + hash map)",
        "difficulty": "medium",
        "priority": 3,
        "source": _SRC_GRIND,
        "prompt": r"""Implement `subarray_sum(nums: List[int], k: int) -> int`.

Count the contiguous, non-empty subarrays `nums[i..j]` whose elements add up to exactly `k`. Values can be negative or zero, so a growing/shrinking window does not work.

**Example**
```
subarray_sum([2, -1, 1, 2], 2)  ->  4    # [2], [2, -1, 1], [-1, 1, 2], [2]
subarray_sum([0, 0], 0)         ->  3    # [0], [0], [0, 0]
```

**Constraints:** $1 \le n \le 10^5$, values in $[-1000, 1000]$, $k \in [-10^7, 10^7]$. Target $O(n)$; a hidden test with $n = 6\cdot 10^4$ is too slow for the $O(n^2)$ double loop.""",
        "starter": "def subarray_sum(nums: List[int], k: int) -> int:\n    pass\n",
        "setup": RAND_SETUP,
        "solution": r'''def subarray_sum(nums: List[int], k: int) -> int:
    seen = {0: 1}             # prefix-sum value -> how many earlier prefixes had it (empty prefix = 0)
    pre = count = 0
    for x in nums:
        pre += x
        count += seen.get(pre - k, 0)     # earlier prefix P[i] with P[j] - P[i] = k
        seen[pre] = seen.get(pre, 0) + 1
    return count
''',
        "tests": [
            _tc("subarray_sum([2, -1, 1, 2], 2)", _subsum_brute([2, -1, 1, 2], 2)),
            _tc("subarray_sum([0, 0], 0)", _subsum_brute([0, 0], 0)),
            _tc("subarray_sum([1, 1, 1], 2)", _subsum_brute([1, 1, 1], 2), hidden=True),
            _tc("subarray_sum([3, -1, 1, 2, -2], 2)", _subsum_brute([3, -1, 1, 2, -2], 2), hidden=True),
            _tc("subarray_sum([0, 0, 0, 0], 0)", _subsum_brute([0, 0, 0, 0], 0), hidden=True),
            _tc("subarray_sum([1, -1, 0], 0)", _subsum_brute([1, -1, 0], 0), hidden=True),
            _tc(_c("subarray_sum", _SUBSUM_IN, 3), _subsum_brute(_SUBSUM_IN, 3), hidden=True),
            _tc("subarray_sum(rand_ints(60000, -3, 3, 11), 0)", _subsum_zero_pairs(_SUBSUM_BIG), hidden=True),
        ],
        "answer": r"""**Approach.** With prefix sums $P_0 = 0$, $P_j = \sum_{t<j} a_t$, the subarray $a[i..j-1]$ sums to $k$ iff $P_j - P_i = k$. Scan once, keeping a hash map from each prefix value to how many times it has occurred so far. At each $j$, add `count[P_j - k]`, then record $P_j$.

**Complexity.** $O(n)$ time and $O(n)$ space.

**Pitfalls.**
- Seed the map with `{0: 1}` (the empty prefix). Without it you miss every subarray that starts at index 0.
- Look up before inserting. If you insert first and $k = 0$, every position also counts the empty subarray.
- A sliding window needs non-negative values: with negatives, growing the window can lower the sum.

**Same pattern.** Longest subarray with sum $k$: store each prefix value's *first* index. Equal 0s and 1s (LC 525): map 0 to -1, then use the same trick. Sums divisible by $m$ (LC 974): count prefixes by $P \bmod m$; Python's `%` is already non-negative. Submatrix sums: fix a pair of rows and run this on column sums, $O(R^2 C)$.""",
        "hints": ["Write the subarray sum as a difference of two prefix sums.",
                  "Walk left to right with a dict counting the prefix sums seen so far; seed it with {0: 1}."],
        "links": [{"label": "LeetCode 560", "url": "https://leetcode.com/problems/subarray-sum-equals-k/"}, _LINK_GRIND],
    },
    {
        "id": "dsa-a-shortest-subarray-at-least-k",
        "timeout": 30,
        "type": "code",
        "track": "dsa",
        "concept": "Prefix sums & range queries",
        "title": "Shortest subarray with sum at least k (monotonic deque on prefix sums)",
        "difficulty": "hard",
        "priority": 2,
        "source": _SRC_FREQ,
        "prompt": r"""Implement `shortest_subarray(nums: List[int], k: int) -> int`.

Return the length of the shortest contiguous, non-empty subarray whose sum is **at least** `k`, or `-1` if no such subarray exists. Values can be negative.

**Example**
```
shortest_subarray([4, -10, 3, 3], 5)  ->  2     # [3, 3]
shortest_subarray([3, -2, 1], 3)      ->  1     # [3]
shortest_subarray([1, -1, 1], 3)      ->  -1
```

**Constraints:** $1 \le n \le 10^5$, values in $[-10^5, 10^5]$, $1 \le k \le 10^9$. Target $O(n)$.""",
        "starter": "def shortest_subarray(nums: List[int], k: int) -> int:\n    pass\n",
        "setup": RAND_SETUP,
        "solution": r'''def shortest_subarray(nums: List[int], k: int) -> int:
    n = len(nums)
    pre = [0] * (n + 1)
    for i, x in enumerate(nums):
        pre[i + 1] = pre[i] + x
    best = n + 1
    dq = deque()                     # candidate start indices, prefix sums strictly increasing
    for j in range(n + 1):
        while dq and pre[j] - pre[dq[0]] >= k:
            best = min(best, j - dq.popleft())   # the front can never do better later
        while dq and pre[dq[-1]] >= pre[j]:
            dq.pop()                 # j is a later and lower start: it dominates
        dq.append(j)
    return best if best <= n else -1
''',
        "tests": [
            _tc("shortest_subarray([4, -10, 3, 3], 5)", _shortest_brute([4, -10, 3, 3], 5)),
            _tc("shortest_subarray([3, -2, 1], 3)", _shortest_brute([3, -2, 1], 3)),
            _tc("shortest_subarray([1, -1, 1], 3)", _shortest_brute([1, -1, 1], 3)),
            _tc("shortest_subarray([2, -1, 2], 3)", _shortest_brute([2, -1, 2], 3), hidden=True),
            _tc("shortest_subarray([1], 1)", _shortest_brute([1], 1), hidden=True),
            _tc("shortest_subarray([84, -37, 32, 40, 95], 167)", _shortest_brute([84, -37, 32, 40, 95], 167), hidden=True),
            _te("[shortest_subarray(a, k) for a, k in " + repr(_SHORT_IN) + "]", repr([_shortest_brute(a, k) for a, k in _SHORT_IN]), hidden=True),
            _tc(f"shortest_subarray(rand_ints{_SHORT_BIG_ARGS!r}, {_SHORT_BIG_K})", _SHORT_BIG_EXP, hidden=True),
        ],
        "answer": r"""**Approach.** Build prefix sums $P_0..P_n$. We want the smallest $j - i$ with $i < j$ and $P_j - P_i \ge k$. Keep a deque of candidate start indices whose prefix sums are strictly increasing.
- **Front pops:** while $P_j - P_{\text{front}} \ge k$, record $j - \text{front}$ and pop it. Any later $j' > j$ would give that start a longer subarray, so it is finished.
- **Back pops:** while $P_{\text{back}} \ge P_j$, pop it. Index $j$ is a later start with a lower or equal prefix sum, so it beats the old one for every future end.

**Complexity.** $O(n)$ time, since each index enters and leaves the deque once; $O(n)$ space.

**Pitfalls.**
- A two-pointer window needs non-negative values. With negatives, shrinking the window from the left can *raise* its sum. That is exactly why this problem is hard.
- Include $P_0 = 0$, or you miss every subarray that starts at index 0.
- An $O(n\log n)$ alternative: binary search over a monotonic stack of prefix minima for each $j$.

**Pattern.** The same as the sliding-window-maximum deque, but run over prefix sums. Constrained subsequence sum (LC 1425) uses the same deque to run a DP.""",
        "hints": ["Rewrite as: for each end j, the latest start i with P[i] <= P[j] - k.",
                  "Keep start indices in a deque with increasing prefix sums: pop the front while it satisfies the condition (record the length), pop the back while it is not lower than P[j]."],
        "links": [{"label": "LeetCode 862", "url": "https://leetcode.com/problems/shortest-subarray-with-sum-at-least-k/"}, _LINK_FREQ],
    },
    {
        "id": "dsa-a-count-smaller-after-self",
        "timeout": 30,
        "type": "code",
        "track": "dsa",
        "concept": "Prefix sums & range queries",
        "title": "Count of smaller numbers after self (Fenwick tree)",
        "difficulty": "hard",
        "priority": 2,
        "source": _SRC_FREQ,
        "prompt": r"""Implement `count_smaller(nums: List[int]) -> List[int]`.

Return `counts` where `counts[i]` is the number of indices `j > i` with `nums[j] < nums[i]` (strictly smaller, to the right).

**Example**
```
count_smaller([3, 1, 2, 1])  ->  [3, 0, 1, 0]
count_smaller([2, 2])        ->  [0, 0]       # equal values are not smaller
```

**Constraints:** $1 \le n \le 10^5$, values in $[-10^4, 10^4]$. Target $O(n \log n)$; the quadratic double loop is too slow.""",
        "starter": "def count_smaller(nums: List[int]) -> List[int]:\n    pass\n",
        "setup": RAND_SETUP,
        "solution": r'''def count_smaller(nums: List[int]) -> List[int]:
    rank = {v: i + 1 for i, v in enumerate(sorted(set(nums)))}   # 1-based ranks
    m = len(rank)
    tree = [0] * (m + 1)                 # Fenwick tree over ranks: how many seen so far
    out = [0] * len(nums)
    for i in range(len(nums) - 1, -1, -1):
        r = rank[nums[i]]
        j, s = r - 1, 0                  # prefix query: seen values with rank < r
        while j > 0:
            s += tree[j]
            j -= j & -j
        out[i] = s
        j = r                            # point update: one more value of rank r
        while j <= m:
            tree[j] += 1
            j += j & -j
    return out
''',
        "tests": [
            _tc("count_smaller([3, 1, 2, 1])", _count_smaller_brute([3, 1, 2, 1])),
            _tc("count_smaller([2, 2])", _count_smaller_brute([2, 2])),
            _tc("count_smaller([5, 2, 6, 1])", _count_smaller_brute([5, 2, 6, 1]), hidden=True),
            _tc("count_smaller([-1])", _count_smaller_brute([-1])),
            _tc("count_smaller([3, 3, 3, 1, 1])", _count_smaller_brute([3, 3, 3, 1, 1]), hidden=True),
            _tc("count_smaller([5, 4, 3, 2, 1])", _count_smaller_brute([5, 4, 3, 2, 1]), hidden=True),
            _tc(_c("count_smaller", _CS_IN), _count_smaller_brute(_CS_IN), hidden=True),
            _te("(lambda c: sum((i % 1000 + 1) * v for i, v in enumerate(c)))(count_smaller(rand_ints(50000, -10000, 10000, 17)))", repr(_CS_BIG_W), hidden=True),
        ],
        "answer": r"""**Approach (Fenwick tree / BIT).** Scan from right to left and keep a frequency table over value ranks for everything already seen (the elements to the right). For `nums[i]` with rank $r$, the answer is the prefix count over ranks $1..r-1$; then add 1 at rank $r$. A Fenwick tree does both operations in $O(\log m)$:
- query: `while j: s += t[j]; j -= j & -j`;
- update: `while j <= m: t[j] += 1; j += j & -j`.

Coordinate-compress the values first (or offset them, since they are bounded).

**Complexity.** $O(n \log n)$ time, $O(n)$ space.

**Alternatives.**
- Merge sort on (value, index) pairs. While merging, each left element gains the number of right-half elements already placed before it. Also $O(n\log n)$, and it also counts inversions and reverse pairs (LC 493).
- A segment tree supports the same queries, plus range updates.
- `bisect.insort` into a sorted list is $O(n^2)$ worst case, though fast in practice.

**Pitfalls.** Querying rank $r$ instead of $r-1$ counts equal values as smaller. Scanning left to right counts smaller elements *before* $i$. Fenwick trees are 1-indexed, and index 0 loops forever.""",
        "hints": ["Process from the right; you need 'how many seen values are below x' plus 'insert x', both fast.",
                  "Compress values to ranks 1..m and keep counts in a Fenwick tree: prefix-sum query, point update."],
        "links": [{"label": "LeetCode 315", "url": "https://leetcode.com/problems/count-of-smaller-numbers-after-self/"}, _LINK_FREQ],
    },
    # ============================== Stack ==============================
    {
        "id": "dsa-a-sum-subarray-minimums",
        "timeout": 20,
        "type": "code",
        "track": "dsa",
        "concept": "Stack",
        "title": "Sum of subarray minimums (monotonic stack contribution counting)",
        "difficulty": "medium",
        "priority": 2,
        "source": _SRC_FREQ,
        "prompt": r"""Implement `sum_subarray_mins(arr: List[int]) -> int`.

Over all contiguous non-empty subarrays of `arr`, add up each subarray's minimum. Return the total modulo $10^9 + 7$.

**Example**
```
sum_subarray_mins([2, 4, 1])  ->  11
# subarrays [2] [4] [1] [2,4] [4,1] [2,4,1] have minima 2, 4, 1, 2, 1, 1
```

**Constraints:** $1 \le n \le 3\cdot 10^4$, $1 \le$ `arr[i]` $\le 3\cdot 10^4$; values may repeat. Target $O(n)$ (the $O(n^2)$ loop times out on the largest hidden test).""",
        "starter": "def sum_subarray_mins(arr: List[int]) -> int:\n    pass\n",
        "setup": RAND_SETUP,
        "solution": r'''def sum_subarray_mins(arr: List[int]) -> int:
    MOD = 10 ** 9 + 7
    n = len(arr)
    left, right, st = [0] * n, [0] * n, []
    for i in range(n):              # left[i]: choices of start (previous strictly smaller bounds it)
        while st and arr[st[-1]] >= arr[i]:
            st.pop()
        left[i] = i - st[-1] if st else i + 1
        st.append(i)
    st = []
    for i in range(n - 1, -1, -1):  # right[i]: choices of end (next smaller-or-equal bounds it)
        while st and arr[st[-1]] > arr[i]:
            st.pop()
        right[i] = st[-1] - i if st else n - i
        st.append(i)
    return sum(a * l * r for a, l, r in zip(arr, left, right)) % MOD
''',
        "tests": [
            _tc("sum_subarray_mins([2, 4, 1])", _sum_mins_brute([2, 4, 1])),
            _tc("sum_subarray_mins([3, 1, 2, 4])", _sum_mins_brute([3, 1, 2, 4])),
            _tc("sum_subarray_mins([11, 81, 94, 43, 3])", _sum_mins_brute([11, 81, 94, 43, 3]), hidden=True),
            _tc("sum_subarray_mins([2, 2, 2])", _sum_mins_brute([2, 2, 2]), hidden=True),
            _tc("sum_subarray_mins([7])", _sum_mins_brute([7]), hidden=True),
            _tc(_c("sum_subarray_mins", _SM_IN), _sum_mins_brute(_SM_IN), hidden=True),
            _tc("sum_subarray_mins(rand_ints(30000, 1, 30000, 23))", _SM_BIG_EXP, hidden=True),
        ],
        "answer": r"""**Approach (contribution technique).** Count, for each $i$, the subarrays in which `arr[i]` is the minimum. Their starts lie between the previous smaller element and $i$, and their ends between $i$ and the next smaller element. So the contribution is `arr[i] * left[i] * right[i]`, and two monotonic-stack passes give every `left` and `right` in $O(n)$.

**Ties.** With equal values, a subarray has several positions holding its minimum, and it must be counted exactly once. Make one side strict and the other non-strict: here the left boundary is the previous *strictly* smaller element and the right boundary is the next *smaller-or-equal* one. Each subarray is then credited to the leftmost occurrence of its minimum.

**Complexity.** $O(n)$ time and space.

**Pitfalls.**
- Strict on both sides double-counts `[2, 2, 2]`, giving 20 instead of 12. Non-strict on both sides under-counts.
- Reduce modulo $10^9+7$ (in fixed-width languages, cast before multiplying).
- The $O(n^2)$ running-minimum loop is the baseline to state first.

**Same template.** Sum of subarray ranges (LC 2104) is the max contribution minus the min contribution. Largest rectangle in a histogram uses the same pair of nearest-smaller boundaries.""",
        "hints": ["Instead of enumerating subarrays, ask: in how many subarrays is arr[i] the minimum?",
                  "That count is (distance to previous smaller) * (distance to next smaller); make exactly one side non-strict so ties are counted once."],
        "links": [{"label": "LeetCode 907", "url": "https://leetcode.com/problems/sum-of-subarray-minimums/"}, _LINK_FREQ],
    },
    {
        "id": "dsa-a-basic-calculator",
        "type": "code",
        "track": "dsa",
        "concept": "Stack",
        "title": "Expression calculator: + - * /, parentheses, unary minus",
        "difficulty": "hard",
        "priority": 3,
        "source": _SRC_GRIND,
        "prompt": r"""Implement `calculate(s: str) -> int` without `eval`/`exec`.

`s` is a valid arithmetic expression containing non-negative integer literals (no leading zeros), the binary operators `+ - * /`, parentheses and spaces. `-` may also be **unary**, but only at the very start of the expression or right after `(`. `*` and `/` bind tighter than `+` and `-`; operators of equal precedence group left to right. Division is integer division that **truncates toward zero** (`-7 / 2 = -3`). No division by zero occurs.

**Example**
```
calculate("1 + 2 * 3")             ->  7
calculate(" 7 / 2 - (3 - 10) ")    ->  10
calculate("-(4 + 6) / 4")          ->  -2      # -10 / 4 = -2.5 truncates to -2
```

**Constraints:** length up to $2\cdot 10^5$, parenthesis nesting depth at most 100, every intermediate value below $10^{12}$ in magnitude. Target $O(n)$.""",
        "starter": "def calculate(s: str) -> int:\n    pass\n",
        "solution": r'''def calculate(s: str) -> int:
    tokens, i, n = [], 0, len(s)
    while i < n:                              # tokenize: ints and single-char symbols
        ch = s[i]
        if ch.isdigit():
            j = i
            while j < n and s[j].isdigit():
                j += 1
            tokens.append(int(s[i:j]))
            i = j
        else:
            if ch != " ":
                tokens.append(ch)
            i += 1
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def expr():                               # term (('+' | '-') term)*
        nonlocal pos
        val = term()
        while peek() in ("+", "-"):
            op = tokens[pos]
            pos += 1
            rhs = term()
            val = val + rhs if op == "+" else val - rhs
        return val

    def term():                               # factor (('*' | '/') factor)*
        nonlocal pos
        val = factor()
        while peek() in ("*", "/"):
            op = tokens[pos]
            pos += 1
            rhs = factor()
            if op == "*":
                val *= rhs
            else:                             # truncate toward zero (// floors)
                q = abs(val) // abs(rhs)
                val = q if (val >= 0) == (rhs > 0) else -q
        return val

    def factor():                             # number | '(' expr ')' | '-' factor
        nonlocal pos
        tok = tokens[pos]
        pos += 1
        if tok == "(":
            val = expr()
            pos += 1                          # skip ')'
            return val
        if tok == "-":
            return -factor()
        return tok

    return expr()
''',
        "tests": [
            _tc('calculate("1 + 2 * 3")', _calc_ref("1 + 2 * 3")),
            _tc('calculate(" 7 / 2 - (3 - 10) ")', _calc_ref(" 7 / 2 - (3 - 10) ")),
            _tc('calculate("-(4 + 6) / 4")', _calc_ref("-(4 + 6) / 4")),
            _tc('calculate("(-9)/2")', _calc_ref("(-9)/2"), hidden=True),
            _tc('calculate("2-3-4")', _calc_ref("2-3-4"), hidden=True),
            _tc('calculate("100 / 7 / 2 * 3")', _calc_ref("100 / 7 / 2 * 3"), hidden=True),
            _tc('calculate("((((7))))")', 7, hidden=True),
            _te("[calculate(e) for e in " + repr(_CALC_RAND) + "]", repr([_calc_ref(e) for e in _CALC_RAND]), hidden=True),
            _tc('calculate("+".join(["3*4/5"] * 20000))', 20000 * (12 // 5), hidden=True),
        ],
        "answer": r"""**Approach (recursive descent).** Tokenize, then use one function per precedence level:
- `expr  := term (('+'|'-') term)*`
- `term  := factor (('*'|'/') factor)*`
- `factor := number | '(' expr ')' | '-' factor`

Each level loops over its operators, which makes them left-associative. Parentheses recurse back into `expr`, so recursion depth tracks nesting depth, not length.

**One-stack alternative (LC 227 style, no parentheses).** Keep the last operator. `+x` pushes `x`, `-x` pushes `-x`, and `*` or `/` pops, combines and pushes. The answer is the stack's sum. Add parentheses by pushing the stack and the pending sign at `(` and folding at `)`. Shunting-yard (operator and operand stacks) is the general form.

**Complexity.** $O(n)$ time; $O(n)$ space for tokens, $O(\text{depth})$ recursion.

**Pitfalls.**
- Python `//` floors: `-9 // 2 = -5`, but truncation gives `-4`. Use `int(a / b)` only when floats are exact, or sign-correct `abs(a) // abs(b)`.
- Evaluating strictly left to right ignores precedence (`1+2*3` would give 9).
- Right-associating `-` turns `2-3-4` into 3.
- Multi-digit numbers must be read whole.
- Unary minus: `-(...)` at the start or after `(`.""",
        "hints": ["Give each precedence level its own function: expressions are sums of terms, terms are products of factors.",
                  "A factor is a number, a parenthesised expression (recurse), or a unary minus applied to a factor. Remember // floors in Python."],
        "links": [{"label": "LeetCode 224", "url": "https://leetcode.com/problems/basic-calculator/"},
                  {"label": "LeetCode 227", "url": "https://leetcode.com/problems/basic-calculator-ii/"}, _LINK_GRIND],
    },
    # ============================== Sliding window ==============================
    {
        "id": "dsa-a-char-replacement",
        "timeout": 30,
        "type": "code",
        "track": "dsa",
        "concept": "Sliding window",
        "title": "Longest repeating character replacement",
        "difficulty": "medium",
        "priority": 3,
        "source": _SRC_NEETCODE,
        "setup": STR_SETUP,
        "prompt": r"""Implement `character_replacement(s: str, k: int) -> int`.

`s` consists of uppercase letters. You may overwrite at most `k` characters with any letters. Return the length of the longest substring that can be made to consist of a single repeated letter.

**Example**
```
character_replacement("BAAAB", 2)     ->  5      # repaint both B's
character_replacement("AABCABBB", 2)  ->  6      # "BCABBB" -> "BBBBBB"
```

**Constraints:** $1 \le |s| \le 10^5$, $0 \le k \le |s|$. Target $O(n)$.""",
        "starter": "def character_replacement(s: str, k: int) -> int:\n    pass\n",
        "solution": r'''def character_replacement(s: str, k: int) -> int:
    count = [0] * 26
    left = maxf = 0                  # maxf: highest single-letter count seen in any window so far
    for right, ch in enumerate(s):
        c = ord(ch) - 65
        count[c] += 1
        maxf = max(maxf, count[c])
        if right - left + 1 - maxf > k:    # too many letters to repaint: slide, never shrink
            count[ord(s[left]) - 65] -= 1
            left += 1
    return len(s) - left
''',
        "tests": [
            _tc('character_replacement("BAAAB", 2)', _char_rep_brute("BAAAB", 2)),
            _tc('character_replacement("AABCABBB", 2)', _char_rep_brute("AABCABBB", 2)),
            _tc('character_replacement("ABAB", 2)', _char_rep_brute("ABAB", 2), hidden=True),
            _tc('character_replacement("AABABBA", 1)', _char_rep_brute("AABABBA", 1), hidden=True),
            _tc('character_replacement("ABCDE", 0)', _char_rep_brute("ABCDE", 0), hidden=True),
            _tc('character_replacement("AAAA", 2)', _char_rep_brute("AAAA", 2), hidden=True),
            _tc('character_replacement("ABBBCCCCDA", 3)', _char_rep_brute("ABBBCCCCDA", 3), hidden=True),
            _te("[character_replacement(s, k) for s, k in " + repr(_CHR_IN) + "]", repr([_char_rep_brute(s, k) for s, k in _CHR_IN]), hidden=True),
            _tc('character_replacement(rand_str(100000, "ABCD", 29), 30)', _CHR_BIG_EXP, hidden=True),
        ],
        "answer": r"""**Approach.** A window is fixable iff `length - (count of its most common letter) <= k`. Slide a window with letter counts, extending `right` each step. When the window becomes unfixable, move `left` forward by **one** step. The window never shrinks, so its size only grows when a strictly better answer appears, and the answer is the final window size.

**The `maxf` trick.** `maxf` is the largest single-letter count ever seen, and it is not decreased when `left` moves. A stale, too-large `maxf` can keep an invalid window alive, but only at a size already achieved. The window grows only when some letter's count beats `maxf`, which is exactly when a longer valid window exists. Recomputing `max(count)` each step is also fine: $O(26n)$.

**Complexity.** $O(n)$ time, $O(1)$ space (26 counters).

**Pitfalls.**
- Shrinking with `while` and recomputing the max is correct but easy to get subtly wrong.
- Off by one in the test: valid means `len - maxf <= k`.
- Per-letter two pointers (for each letter, the longest window with at most $k$ other letters) is a clean $O(26n)$ alternative. Use it when the alphabet is small.

**Family.** Max consecutive ones III (LC 1004) is the same window with a single target symbol.""",
        "hints": ["A window can be made uniform iff its length minus the count of its most frequent letter is at most k.",
                  "Grow right every step; when the window breaks that rule, move left by one. You never need to shrink below the best size found."],
        "links": [{"label": "LeetCode 424", "url": "https://leetcode.com/problems/longest-repeating-character-replacement/"}, _LINK_NEETCODE],
    },
    {
        "id": "dsa-a-k-distinct-subarrays",
        "timeout": 15,
        "type": "code",
        "track": "dsa",
        "concept": "Sliding window",
        "title": "Subarrays with exactly k distinct values (at most k minus at most k-1)",
        "difficulty": "hard",
        "priority": 2,
        "source": _SRC_FREQ,
        "setup": RAND_SETUP,
        "prompt": r"""Implement `subarrays_with_k_distinct(nums: List[int], k: int) -> int`.

Count the contiguous subarrays of `nums` that contain **exactly** `k` distinct values.

**Example**
```
subarrays_with_k_distinct([1, 2, 1, 3], 2)  ->  4
# [1,2] [2,1] [1,3] [1,2,1]
```

**Constraints:** $1 \le n \le 1.5\cdot 10^5$, $1 \le$ `nums[i]`, $k \le n$. Target $O(n)$; a hidden test has windows thousands of elements long, so extending from every start is too slow.""",
        "starter": "def subarrays_with_k_distinct(nums: List[int], k: int) -> int:\n    pass\n",
        "solution": r'''def subarrays_with_k_distinct(nums: List[int], k: int) -> int:
    def at_most(m):                  # number of subarrays with <= m distinct values
        cnt = defaultdict(int)
        left = distinct = total = 0
        for right, x in enumerate(nums):
            if cnt[x] == 0:
                distinct += 1
            cnt[x] += 1
            while distinct > m:
                y = nums[left]
                cnt[y] -= 1
                if cnt[y] == 0:
                    distinct -= 1
                left += 1
            total += right - left + 1    # every start in [left, right] works for this end
        return total

    return at_most(k) - at_most(k - 1)
''',
        "tests": [
            _tc("subarrays_with_k_distinct([1, 2, 1, 3], 2)", _k_distinct_brute([1, 2, 1, 3], 2)),
            _tc("subarrays_with_k_distinct([1, 2, 1, 2, 3], 2)", _k_distinct_brute([1, 2, 1, 2, 3], 2)),
            _tc("subarrays_with_k_distinct([1, 2, 1, 3, 4], 3)", _k_distinct_brute([1, 2, 1, 3, 4], 3), hidden=True),
            _tc("subarrays_with_k_distinct([1, 1, 1], 1)", _k_distinct_brute([1, 1, 1], 1), hidden=True),
            _tc("subarrays_with_k_distinct([1, 2], 3)", _k_distinct_brute([1, 2], 3), hidden=True),
            _te("[subarrays_with_k_distinct(a, k) for a, k in " + repr(_KD_IN) + "]", repr([_k_distinct_brute(a, k) for a, k in _KD_IN]), hidden=True),
            _tc("subarrays_with_k_distinct([6 if x == 1 else x % 5 + 1 for x in rand_ints(150000, 1, 3000, 31)], 5)", _KD_BIG_EXP, hidden=True),
        ],
        "answer": r"""**Approach.** "Exactly $k$" is not monotone in the window: if you shrink a window with $k$ distinct values, it may still have $k$, or drop to $k-1$. "At most $m$" is monotone, so a standard two-pointer window counts it. For each `right`, take the smallest valid `left` and add `right - left + 1` subarrays ending at `right`. Then
$$\#\{=k\} = \#\{\le k\} - \#\{\le k-1\}.$$

**Complexity.** $O(n)$ time (two linear passes), $O(k)$ space for the counts.

**One-pass variant.** Keep two left pointers: the leftmost start that still has $k$ distinct values, and the leftmost start that has fewer. Add their difference at each step.

**Pitfalls.**
- Adding 1 per valid window instead of `right - left + 1` counts windows, not subarrays.
- Trying to count "exactly $k$" directly with one window misses subarrays whose start is inside a run of duplicates.
- $k-1 = 0$ must give 0 (the empty window).

**Where else.** Count subarrays with exactly $k$ odd numbers (LC 1248). Binary subarrays with sum $S$ (LC 930). Anywhere "exactly" breaks monotonicity but "at most" does not.""",
        "hints": ["Counting 'at most m distinct' is easy with a window: each right end contributes right - left + 1.",
                  "exactly(k) = atMost(k) - atMost(k - 1)."],
        "links": [{"label": "LeetCode 992", "url": "https://leetcode.com/problems/subarrays-with-k-different-integers/"}, _LINK_FREQ],
    },
    # ============================== Binary search ==============================
    {
        "id": "dsa-a-search-range",
        "timeout": 30,
        "type": "code",
        "track": "dsa",
        "concept": "Binary search",
        "title": "First and last position of a value (lower and upper bound)",
        "difficulty": "medium",
        "priority": 3,
        "source": _SRC_FREQ,
        "setup": SEARCH_RANGE_SETUP,
        "prompt": r"""Implement `search_range(nums, target: int) -> List[int]`.

`nums` is sorted in non-decreasing order and may contain duplicates. Return `[first, last]`, the indices of the first and last occurrence of `target`, or `[-1, -1]` if it does not occur. Read only $O(\log n)$ elements.

`nums` supports `len(nums)` and `nums[i]` only. Some hidden tests pass a read-counting sequence of $2\cdot 10^5$ elements and fail if you read more than about $4\log_2 n$ of them, so a linear scan, `in`, slicing or iteration will fail.

**Example**
```
search_range([1, 3, 3, 3, 6, 9], 3)  ->  [1, 3]
search_range([1, 3, 3, 3, 6, 9], 4)  ->  [-1, -1]
search_range([], 0)                  ->  [-1, -1]
```

**Constraints:** $0 \le n \le 2\cdot 10^5$, integer values.""",
        "starter": "def search_range(nums, target: int) -> List[int]:\n    pass\n",
        "solution": r'''def search_range(nums, target: int) -> List[int]:
    def lower_bound(x):                   # first index i with nums[i] >= x (len(nums) if none)
        lo, hi = 0, len(nums)
        while lo < hi:
            mid = (lo + hi) // 2
            if nums[mid] < x:
                lo = mid + 1
            else:
                hi = mid
        return lo

    first = lower_bound(target)
    if first == len(nums) or nums[first] != target:
        return [-1, -1]
    return [first, lower_bound(target + 1) - 1]
''',
        "tests": [
            _tc("search_range([1, 3, 3, 3, 6, 9], 3)", _range_brute([1, 3, 3, 3, 6, 9], 3)),
            _tc("search_range([1, 3, 3, 3, 6, 9], 4)", _range_brute([1, 3, 3, 3, 6, 9], 4)),
            _te("[search_range(a, t) for a, t in [([5, 7, 7, 8, 8, 10], 10), ([2, 2, 2, 2], 2), ([1], 1), ([1], 0)]]",
                repr([_range_brute(a, t) for a, t in [([5, 7, 7, 8, 8, 10], 10), ([2, 2, 2, 2], 2), ([1], 1), ([1], 0)]]), hidden=True),
            _tc("search_range([], 0)", [-1, -1]),
            _te("[search_range(" + repr(_SR_SMALL) + ", t) for t in range(-1, 12)]", repr([_range_brute(_SR_SMALL, t) for t in range(-1, 12)]), hidden=True),
        ] + [
            _tc(f"probe({n}, {mv}, {t}, {sd})", [exp, True], hidden=True) for n, mv, t, sd, exp in _SR_PROBES
        ],
        "answer": r"""**Approach.** Both ends are lower bounds. `first = lower_bound(target)` is the first index with `nums[i] >= target`. `last = lower_bound(target + 1) - 1`, or use an upper bound (the first index with `nums[i] > target`) minus one. Check `first < n and nums[first] == target` before trusting either.

**Invariant (half-open).** `lo` starts at 0 and `hi` at `n`, and the answer always lies in `[lo, hi]`. If `nums[mid] < x`, then `lo = mid + 1`, else `hi = mid`. The loop stops when `lo == hi`. There are no `±1` fixes afterwards and no infinite loops, since `mid < hi` always holds.

**Complexity.** $O(\log n)$ time, about $2\log_2 n$ element reads; $O(1)$ space.

**Pitfalls.**
- Finding any match and then walking outward is $O(n)$ on `[2, 2, ..., 2]`.
- With `lo <= hi` / `hi = mid - 1` style code, mixing in `hi = mid` loops forever.
- `target + 1` assumes integers; for floats, write the upper bound with `<=`.
- In Python, `bisect_left` and `bisect_right` are exactly these two bounds.

**Generalizes.** Every "first index where a monotone predicate turns true" search (Koko, ship capacity, first bad version) is this loop with `nums[mid] < x` replaced by `not pred(mid)`.""",
        "hints": ["Write one function: the first index whose value is >= x.",
                  "first = lower_bound(target); last = lower_bound(target + 1) - 1; check that nums[first] == target."],
        "links": [{"label": "LeetCode 34", "url": "https://leetcode.com/problems/find-first-and-last-position-of-element-in-sorted-array/"}, _LINK_FREQ],
    },
    # ============================== Linked list ==============================
    {
        "id": "dsa-a-copy-random-list",
        "type": "code",
        "track": "dsa",
        "concept": "Linked list",
        "title": "Copy a linked list with random pointers",
        "difficulty": "medium",
        "priority": 3,
        "source": _SRC_NEETCODE,
        "setup": RANDOM_LIST_SETUP,
        "prompt": r"""Implement `copy_random_list(head: Optional[Node]) -> Optional[Node]`.

Each `Node` has `val`, `next` and `random`; `random` may point to any node of the list or be `None`. The class is predefined:
```
class Node:
    def __init__(self, val=0, next=None, random=None): ...
```
Return a **deep copy**: brand-new nodes whose `next` and `random` links mirror the original, with no pointer into the original list. Leave the original list unchanged when you return (temporary changes are fine). Values may repeat, so nodes must be matched by identity, not value.

Tests describe a list as `[[val, random_index], ...]` (index of the node `random` points to, or `None`).

**Example**
```
copy_case([[4, 2], [9, None], [4, 0]])  ->  [[4, 2], [9, None], [4, 0]]   # same shape, new nodes
```

**Constraints:** $0 \le n \le 1000$, values in $[-10^4, 10^4]$. Target $O(n)$ time; $O(1)$ extra space is possible.""",
        "starter": "def copy_random_list(head):\n    pass\n",
        "solution": r'''def copy_random_list(head):
    if head is None:
        return None
    cur = head                         # 1) weave copies in: A -> A' -> B -> B' -> ...
    while cur:
        cur.next = Node(cur.val, cur.next)
        cur = cur.next.next
    cur = head                         # 2) A'.random = A.random's copy, which sits right after it
    while cur:
        if cur.random is not None:
            cur.next.random = cur.random.next
        cur = cur.next.next
    new_head, cur = head.next, head    # 3) unweave, restoring the original next pointers
    while cur:
        copy = cur.next
        cur.next = copy.next
        copy.next = copy.next.next if copy.next else None
        cur = cur.next
    return new_head
''',
        "tests": [
            _tc("copy_case([[4, 2], [9, None], [4, 0]])", [[4, 2], [9, None], [4, 0]]),
            _tc("copy_case([[1, 1], [2, 1]])", [[1, 1], [2, 1]]),
            _tc("copy_case([[7, None], [13, 0], [11, 4], [10, 2], [1, 0]])", [[7, None], [13, 0], [11, 4], [10, 2], [1, 0]], hidden=True),
            _tc("copy_case([])", [], hidden=True),
            _tc("copy_case([[3, None], [3, 0], [3, None], [3, 1]])", [[3, None], [3, 0], [3, None], [3, 1]], hidden=True),
            _tc("copy_case([[5, 0]])", [[5, 0]], hidden=True),
            _tc(_c("copy_case", _CPY_RAND), _CPY_RAND, hidden=True),
        ],
        "answer": r"""**Approach 1 (hash map).** In the first pass, map every original node to a fresh copy. In the second pass, set `copy[x].next = copy[x.next]` and `copy[x].random = copy[x.random]`, with `None` mapping to `None`. $O(n)$ time, $O(n)$ extra space.

**Approach 2 (interleave, $O(1)$ extra).**
1. Insert each copy right after its original: `A -> A' -> B -> B'`.
2. Now `A.random.next` *is* the copy of `A.random`, so set `A'.random = A.random.next`.
3. Unweave the two lists, restoring every original `next`.

**Complexity.** $O(n)$ time; $O(n)$ or $O(1)$ extra space.

**Pitfalls.**
- Pointing `copy.random` at the *original* target makes a shallow copy.
- Keying the map by value breaks when values repeat. Key by node (identity).
- In the interleave method, wiring `random` during step 1 is too early, since later copies do not exist yet.
- Forgetting to restore the original list.
- A recursive DFS clone with memo also works, but recursion depth equals $n$.

**Same idea.** Clone graph is approach 1 on a general graph. The map from old to new nodes is the whole trick.""",
        "hints": ["You need a way to go from an original node to its copy in O(1).",
                  "Either a dict old -> new, or splice each copy right after its original so that original.random.next is the copy of the random target."],
        "links": [{"label": "LeetCode 138", "url": "https://leetcode.com/problems/copy-list-with-random-pointer/"}, _LINK_NEETCODE],
    },
    # ============================== Design (new concept; dsa-a-lru-cache relabelled here) ==============================
    {
        "id": "dsa-a-lfu-cache",
        "timeout": 30,
        "type": "code",
        "track": "dsa",
        "concept": "Design",
        "title": "LFU cache (simulate operations)",
        "difficulty": "hard",
        "priority": 3,
        "source": _SRC_FREQ,
        "setup": LFU_SETUP,
        "prompt": r"""Simulate a least-**frequently**-used cache with $O(1)$ average `get` and `put`.

Implement `run_ops(ops: List[str], args: List[list]) -> list`, returning one output per operation:
- `"LFUCache"`, `[capacity]`: create an empty cache → `None`
- `"get"`, `[key]`: the value if present, else `-1`. A successful get is one **use** of the key.
- `"put"`, `[key, value]`: if the key exists, overwrite its value (this is a use). Otherwise, if the cache already holds `capacity` keys, first evict the key with the **fewest uses**; ties go to the key whose last use is **oldest**. Then insert the new key with a use count of 1. → `None`

**Example**
```
ops  = ["LFUCache", "put", "put", "get", "get", "put", "get", "get", "put", "get", "get", "get"]
args = [[2], [5, 50], [6, 60], [5], [5], [7, 70], [6], [7], [8, 80], [7], [5], [8]]
run_ops(ops, args)
  ->  [None, None, None, 50, 50, None, -1, 70, None, -1, 50, 80]
# put 7 evicts key 6 (1 use; key 5 has 3); put 8 then evicts key 7 (2 uses vs key 5's 3)
```

**Constraints:** $1 \le$ capacity $\le 10^4$, keys and values in $[0, 10^5]$, up to $2\cdot 10^5$ operations (a hidden test runs that many with capacity 5000, so scanning the cache to find the victim is too slow).""",
        "starter": "def run_ops(ops: List[str], args: List[list]) -> list:\n    pass\n",
        "solution": r'''def run_ops(ops: List[str], args: List[list]) -> list:
    out = []
    for op, a in zip(ops, args):
        if op == "LFUCache":
            cap = a[0]
            val, uses = {}, {}                 # key -> value, key -> use count
            buckets = defaultdict(dict)        # count -> keys in last-use order (dicts keep insertion order)
            min_uses = 0
            out.append(None)
            continue
        key = a[0]
        if key in val:                         # a use: move key from bucket f to bucket f + 1
            f = uses[key]
            del buckets[f][key]
            if not buckets[f]:
                del buckets[f]
                if min_uses == f:
                    min_uses = f + 1
            uses[key] = f + 1
            buckets[f + 1][key] = None
        if op == "get":
            out.append(val.get(key, -1))
            continue
        if key in val:
            val[key] = a[1]
        else:
            if len(val) == cap:                # evict the oldest key in the least-used bucket
                victim = next(iter(buckets[min_uses]))
                del buckets[min_uses][victim]
                if not buckets[min_uses]:
                    del buckets[min_uses]
                del val[victim], uses[victim]
            val[key], uses[key] = a[1], 1
            buckets[1][key] = None
            min_uses = 1
        out.append(None)
    return out
''',
        "tests": [
            _tc(_ops_call(["LFUCache", "put", "put", "get", "get", "put", "get", "get", "put", "get", "get", "get"], [[2], [5, 50], [6, 60], [5], [5], [7, 70], [6], [7], [8, 80], [7], [5], [8]]), _lfu_ref(["LFUCache", "put", "put", "get", "get", "put", "get", "get", "put", "get", "get", "get"], [[2], [5, 50], [6, 60], [5], [5], [7, 70], [6], [7], [8, 80], [7], [5], [8]])),
            _tc(_ops_call(["LFUCache", "put", "put", "put", "get", "put", "get", "get"],
                          [[2], [1, 10], [1, 11], [2, 20], [2], [3, 30], [1], [2]]),
                _lfu_ref(["LFUCache", "put", "put", "put", "get", "put", "get", "get"],
                         [[2], [1, 10], [1, 11], [2, 20], [2], [3, 30], [1], [2]])),
            _tc(_ops_call(["LFUCache", "put", "put", "get", "put", "get", "get", "put", "get", "get", "get"],
                          [[2], [1, 1], [2, 2], [1], [3, 3], [2], [3], [4, 4], [1], [3], [4]]),
                _lfu_ref(["LFUCache", "put", "put", "get", "put", "get", "get", "put", "get", "get", "get"],
                         [[2], [1, 1], [2, 2], [1], [3, 3], [2], [3], [4, 4], [1], [3], [4]]), hidden=True),
            _tc(_ops_call(["LFUCache", "put", "get", "put", "get", "get"], [[1], [2, 1], [2], [3, 2], [2], [3]]),
                _lfu_ref(["LFUCache", "put", "get", "put", "get", "get"], [[1], [2, 1], [2], [3, 2], [2], [3]]), hidden=True),
            _tc(_ops_call(*_LFU1[:2]), _LFU1[2], hidden=True),
            _tc(_ops_call(*_LFU2[:2]), _LFU2[2], hidden=True),
            _tc(f"lfu_stress{_LFU_BIG_ARGS!r}", _LFU_BIG_EXP, hidden=True),
        ],
        "answer": r"""**Approach.** Three maps and one integer:
- `key -> value` and `key -> use count`;
- `count -> ordered set of keys` with that count, in last-use order. Use a doubly linked list per count, or an insertion-ordered dict or `OrderedDict` in Python;
- `min_uses`, the smallest count that has a non-empty bucket.

A **use** moves a key from bucket $f$ to the back of bucket $f+1$. If bucket $f$ empties and $f$ was `min_uses`, then `min_uses = f + 1`. To evict, pop the *front* (oldest) of bucket `min_uses`. Inserting a new key sets `min_uses = 1`. That reset is always correct, because the new key has count 1.

**Why `min_uses` never needs a search.** It changes in only two ways. A use can raise it by exactly 1, and only when its bucket empties. An insert resets it to 1. Both are $O(1)$.

**Complexity.** $O(1)$ average per operation; $O(\text{capacity})$ space.

**Pitfalls.**
- Overwriting an existing key with `put` is a use and must not evict.
- Ties go to the least *recently* used key, so each bucket must keep order. `set.pop()` is wrong.
- Evict before inserting the new key; otherwise the new key, at count 1, may be the victim.
- A heap keyed by (count, time) with lazy deletion is $O(\log n)$. It is a fine baseline to mention, but not the $O(1)$ design.
- Compare with LRU (`dsa-a-lru-cache`): LFU is LRU applied *inside* each frequency bucket.""",
        "hints": ["Group keys by use count; inside a group, keep them in last-use order.",
                  "Track the minimum non-empty count: a use can only raise it by one (when its bucket empties), and an insert resets it to 1."],
        "links": [{"label": "LeetCode 460", "url": "https://leetcode.com/problems/lfu-cache/"}, _LINK_FREQ],
    },
    {
        "id": "dsa-a-randomized-set",
        "timeout": 30,
        "type": "code",
        "track": "dsa",
        "concept": "Design",
        "title": "Insert, delete, getRandom in O(1)",
        "difficulty": "medium",
        "priority": 3,
        "source": _SRC_GRIND,
        "setup": RS_SETUP,
        "prompt": r"""Implement the class `RandomizedSet` with $O(1)$ average-time methods:
- `insert(val) -> bool`: add `val` if absent; return whether it was added.
- `remove(val) -> bool`: delete `val` if present; return whether it was there.
- `getRandom() -> int`: return a current element, each with **equal** probability. It is only called on a non-empty set. Use the `random` module.

Tests drive the class through `rs_run(ops, args)`, which replaces each `getRandom` output by `True` if the value was in the set at that moment. Other tests check uniformity over 30,000 draws and run $6\cdot 10^5$ random operations with about $10^5$ live elements (an $O(n)$ `remove` is too slow).

**Example**
```
ops  = ["RandomizedSet", "insert", "insert", "remove", "insert", "getRandom", "remove", "getRandom"]
args = [[], [7], [7], [3], [4], [], [7], []]
rs_run(ops, args)  ->  [None, True, False, False, True, True, True, True]
```

**Constraints:** values are integers in $[-2^{31}, 2^{31}-1]$.""",
        "starter": "class RandomizedSet:\n    def __init__(self):\n        pass\n\n    def insert(self, val: int) -> bool:\n        pass\n\n    def remove(self, val: int) -> bool:\n        pass\n\n    def getRandom(self) -> int:\n        pass\n",
        "solution": r'''class RandomizedSet:
    def __init__(self):
        self.vals = []                 # the elements, in arbitrary order
        self.pos = {}                  # value -> its index in self.vals

    def insert(self, val: int) -> bool:
        if val in self.pos:
            return False
        self.pos[val] = len(self.vals)
        self.vals.append(val)
        return True

    def remove(self, val: int) -> bool:
        i = self.pos.pop(val, None)
        if i is None:
            return False
        last = self.vals.pop()
        if i < len(self.vals):         # val was not last: move the last element into its slot
            self.vals[i] = last
            self.pos[last] = i
        return True

    def getRandom(self) -> int:
        return random.choice(self.vals)
''',
        "tests": [
            _tc('rs_run(["RandomizedSet", "insert", "insert", "remove", "insert", "getRandom", "remove", "getRandom"], [[], [7], [7], [3], [4], [], [7], []])',
                _rs_ref(["RandomizedSet", "insert", "insert", "remove", "insert", "getRandom", "remove", "getRandom"], [[], [7], [7], [3], [4], [], [7], []])),
            _tc('rs_run(["RandomizedSet", "insert", "insert", "remove", "remove", "insert", "getRandom"], [[], [5], [5], [5], [5], [-3], []])',
                _rs_ref(["RandomizedSet", "insert", "insert", "remove", "remove", "insert", "getRandom"], [[], [5], [5], [5], [5], [-3], []])),
            _tc("rs_uniform(30000)", True, hidden=True),
            _tc(_c("rs_run", *_RS_SMALL), _RS_SMALL_EXP, hidden=True),
            _tc(f"rs_stress{_RS_BIG_ARGS!r}", _RS_BIG_EXP, hidden=True),
        ],
        "answer": r"""**Approach.** Keep an array of the elements plus a hash map `value -> index in the array`.
- `insert`: append the value and record its index.
- `getRandom`: `random.choice(array)`, which is uniform and $O(1)$ because the array is dense.
- `remove`: removing from the middle of an array is $O(n)$, so **move the last element into the hole**, update that element's index in the map, then pop the end.

**Complexity.** $O(1)$ average per operation; $O(n)$ space.

**Pitfalls.**
- Forgetting to update the moved element's index. The next removal of it then deletes the wrong slot.
- Removing the last element itself: do not write it back into the slot you just freed.
- `list.remove(val)` is $O(n)$.
- `random.choice(list(a_set))` is $O(n)$ per call.
- Marking deleted slots and re-sampling until a live one is hit degrades as deletions pile up.

**Follow-up.** With duplicates allowed (LC 381), map each value to a *set* of indices. Weighted sampling uses prefix sums plus binary search, or the alias method for $O(1)$ draws.""",
        "hints": ["Uniform O(1) sampling needs a dense array; O(1) membership needs a hash map.",
                  "To delete from the middle of the array, overwrite the slot with the last element and pop the end; fix that element's index in the map."],
        "links": [{"label": "LeetCode 380", "url": "https://leetcode.com/problems/insert-delete-getrandom-o1/"}, _LINK_GRIND],
    },
    # ============================== Trees ==============================
    {
        "id": "dsa-a-build-tree-pre-in",
        "type": "code",
        "track": "dsa",
        "concept": "Trees",
        "title": "Build a binary tree from preorder and inorder traversals",
        "difficulty": "medium",
        "priority": 3,
        "source": _SRC_NEETCODE,
        "setup": BUILD_TREE_SETUP,
        "prompt": r"""Implement `build_from_traversals(preorder: List[int], inorder: List[int]) -> Optional[TreeNode]`.

The two lists are the preorder and inorder traversals of a binary tree with **distinct** values. Rebuild the tree and return its root (`TreeNode(val, left, right)` is predefined). Tests compare the result in LeetCode level-order form.

**Example**
```
preorder = [1, 2, 4, 5, 3]
inorder  = [4, 2, 5, 1, 3]
->  [1, 2, 3, 4, 5]          # 1 has children 2 and 3; 2 has children 4 and 5
```

**Constraints:** $0 \le n \le 3000$, tree height at most 600, values distinct in $[-3000, 3000]$. Target $O(n)$.""",
        "starter": "def build_from_traversals(preorder, inorder):\n    pass\n",
        "solution": r'''def build_from_traversals(preorder, inorder):
    where = {v: i for i, v in enumerate(inorder)}   # value -> inorder index
    nxt = iter(preorder)                            # preorder yields roots in recursion order

    def build(lo, hi):                 # build the subtree whose inorder slice is inorder[lo:hi]
        if lo >= hi:
            return None
        v = next(nxt)
        m = where[v]
        node = TreeNode(v)
        node.left = build(lo, m)       # left subtree first: preorder lists it before the right
        node.right = build(m + 1, hi)
        return node

    return build(0, len(inorder))
''',
        "tests": [
            _tc("bt_case([1, 2, 4, 5, 3], [4, 2, 5, 1, 3])", [1, 2, 3, 4, 5]),
            _tc("bt_case([3, 9, 20, 15, 7], [9, 3, 15, 20, 7])", [3, 9, 20, None, None, 15, 7], hidden=True),
            _tc("bt_case([-1], [-1])", [-1]),
            _tc("bt_case([], [])", [], hidden=True),
            _tc("bt_case([1, 2, 3], [3, 2, 1])", [1, 2, None, 3], hidden=True),
            _tc(_c("bt_case", _BT_RAND[1], _BT_RAND[2]), _BT_RAND[0], hidden=True),
            _tc(_c("bt_case", _BT_SKEW[1], _BT_SKEW[2]), _BT_SKEW[0], hidden=True),
            _tc(_c("bt_case", _BT_LSKEW[1], _BT_LSKEW[2]), _BT_LSKEW[0], hidden=True),
        ],
        "answer": r"""**Approach.** `preorder[0]` is the root. Its position `m` in `inorder` splits the inorder list into the left subtree (everything before `m`) and the right subtree (everything after). Recurse on those inorder ranges, consuming `preorder` left to right with a shared pointer. That works because preorder lists the root, then the whole left subtree, then the whole right subtree. A dict `value -> inorder index` makes each split $O(1)$.

**Complexity.** $O(n)$ time and space; recursion depth equals tree height.

**Pitfalls.**
- `inorder.index(v)` inside the recursion and list slicing each cost $O(n)$, so a skewed tree becomes $O(n^2)$.
- With a shared preorder pointer, build the **left** child before the right.
- Values must be distinct, otherwise the split is ambiguous.
- Preorder plus postorder does *not* determine a general binary tree (one child: left or right?), only a full one.

**Iterative $O(n)$ variant.** Keep a stack of nodes and walk preorder. Attach each new value as the left child of the top until the top equals `inorder[j]`. Then pop while they match, advancing `j`, and attach the next value as a right child.""",
        "hints": ["The first preorder value is the root; where it sits in inorder tells you the sizes of the two subtrees.",
                  "Precompute value -> inorder index and recurse on inorder ranges, taking roots from preorder in order (left subtree first)."],
        "links": [{"label": "LeetCode 105", "url": "https://leetcode.com/problems/construct-binary-tree-from-preorder-and-inorder-traversal/"}, _LINK_NEETCODE],
    },
    # ============================== Two pointers ==============================
    {
        "id": "dsa-a-next-permutation",
        "type": "code",
        "track": "dsa",
        "concept": "Two pointers",
        "title": "Next permutation in place",
        "difficulty": "medium",
        "priority": 3,
        "source": _SRC_GRIND,
        "setup": NEXT_PERM_SETUP,
        "prompt": r"""Implement `next_permutation(nums: List[int]) -> None`, rearranging `nums` **in place** into the next permutation in lexicographic order. If `nums` is the last permutation (non-increasing), rearrange it into the first (sorted ascending). Values may repeat; permutations are compared as sequences, so equal arrangements are not distinct. Use $O(1)$ extra space.

**Example**
```
[1, 3, 2]    -> [2, 1, 3]
[4, 3, 2, 1] -> [1, 2, 3, 4]     # last permutation wraps to the first
[2, 2, 7]    -> [2, 7, 2]
```

**Constraints:** $1 \le n \le 100$, values in $[0, 100]$.""",
        "starter": "def next_permutation(nums: List[int]) -> None:\n    pass\n",
        "solution": r'''def next_permutation(nums: List[int]) -> None:
    n = len(nums)
    i = n - 2
    while i >= 0 and nums[i] >= nums[i + 1]:   # longest non-increasing suffix starts at i + 1
        i -= 1
    if i >= 0:                                  # pivot nums[i]: swap with the rightmost larger value
        j = n - 1
        while nums[j] <= nums[i]:
            j -= 1
        nums[i], nums[j] = nums[j], nums[i]
    lo, hi = i + 1, n - 1                       # suffix is still non-increasing: reverse it
    while lo < hi:
        nums[lo], nums[hi] = nums[hi], nums[lo]
        lo, hi = lo + 1, hi - 1
''',
        "tests": [
            _tc("np_case([1, 3, 2])", _next_perm_brute([1, 3, 2])),
            _tc("np_case([4, 3, 2, 1])", _next_perm_brute([4, 3, 2, 1])),
            _tc("np_case([2, 2, 7])", _next_perm_brute([2, 2, 7])),
            _tc("np_case([1, 1, 5])", _next_perm_brute([1, 1, 5]), hidden=True),
            _tc("np_case([1, 5, 1])", _next_perm_brute([1, 5, 1]), hidden=True),
            _tc("np_case([2, 3, 1])", _next_perm_brute([2, 3, 1]), hidden=True),
            _tc("np_case([7])", [7], hidden=True),
            _te("[np_case(a) for a in " + repr(_NP_IN) + "]", repr([_next_perm_brute(a) for a in _NP_IN]), hidden=True),
            _tc("np_cycle([1, 1, 2, 2, 3], 31)",
                [list(p) for p in sorted(set(_permutations([1, 1, 2, 2, 3])))][1:] + [[1, 1, 2, 2, 3], [1, 1, 2, 3, 2]], hidden=True),
        ],
        "answer": r"""**Approach (three steps).**
1. From the right, find the first index `i` with `nums[i] < nums[i+1]`. The suffix after `i` is non-increasing, so it is already the *largest* arrangement of those values, and `i` is the rightmost position that can grow.
2. If such an `i` exists, swap `nums[i]` with the **rightmost** element of the suffix that is strictly greater than it. That is the smallest value larger than the pivot. The suffix stays non-increasing.
3. Reverse the suffix to make it non-decreasing, the smallest arrangement. If there is no pivot, the whole array is reversed, which wraps around to the first permutation.

**Complexity.** $O(n)$ time, $O(1)$ space.

**Pitfalls.**
- Use `>=` when scanning for the pivot and `<=` when scanning for the swap partner; strict comparisons break on duplicates (`[1, 5, 1]`).
- Sorting the suffix also works but costs $O(n\log n)$ and misses that it is already in reverse order.
- Generating all permutations is $O(n!)$.

**Uses.** Enumerating permutations of a multiset in order (`itertools.permutations` does *not* skip duplicates). The previous permutation mirrors every comparison.""",
        "hints": ["Scan from the right for the first position where the sequence increases (the pivot).",
                  "Swap the pivot with the rightmost larger element to its right, then reverse everything after the pivot."],
        "links": [{"label": "LeetCode 31", "url": "https://leetcode.com/problems/next-permutation/"}, _LINK_GRIND],
    },
    # ============================== Arrays & hashing ==============================
    {
        "id": "dsa-a-first-missing-positive",
        "timeout": 30,
        "type": "code",
        "track": "dsa",
        "concept": "Arrays & hashing",
        "title": "First missing positive in O(n) time and O(1) extra space",
        "difficulty": "hard",
        "priority": 2,
        "source": _SRC_GRIND,
        "setup": RAND_SETUP,
        "prompt": r"""Implement `first_missing_positive(nums: List[int]) -> int`.

Return the smallest positive integer that does not occur in `nums`. Use $O(n)$ time and $O(1)$ extra space; you may modify `nums`.

**Example**
```
first_missing_positive([2, 3, 1, 5])  ->  4
first_missing_positive([0, -4, 2])    ->  1
first_missing_positive([1, 1, 2])     ->  3
```

**Constraints:** $1 \le n \le 10^5$, values in $[-2^{31}, 2^{31} - 1]$, duplicates allowed.""",
        "starter": "def first_missing_positive(nums: List[int]) -> int:\n    pass\n",
        "solution": r'''def first_missing_positive(nums: List[int]) -> int:
    n = len(nums)
    for i in range(n):
        # cyclic placement: send value v in 1..n to index v - 1 until slot i holds a useless value
        while 1 <= nums[i] <= n and nums[nums[i] - 1] != nums[i]:
            j = nums[i] - 1
            nums[i], nums[j] = nums[j], nums[i]
    for i in range(n):
        if nums[i] != i + 1:
            return i + 1
    return n + 1
''',
        "tests": [
            _tc("first_missing_positive([2, 3, 1, 5])", _first_missing_brute([2, 3, 1, 5])),
            _tc("first_missing_positive([0, -4, 2])", _first_missing_brute([0, -4, 2])),
            _tc("first_missing_positive([1, 1, 2])", _first_missing_brute([1, 1, 2])),
            _tc("first_missing_positive([7, 8, 9, 11, 12])", _first_missing_brute([7, 8, 9, 11, 12]), hidden=True),
            _tc("first_missing_positive([1, 1])", _first_missing_brute([1, 1]), hidden=True),
            _tc("first_missing_positive([2, 2, 1, 1])", _first_missing_brute([2, 2, 1, 1]), hidden=True),
            _te("[first_missing_positive(a) for a in " + repr(_FMP_IN) + "]", repr([_first_missing_brute(a) for a in _FMP_IN]), hidden=True),
            _tc("(lambda a: first_missing_positive(a[:12345] + a[12346:]))(shuffled_range(1, 100001, 47))", _FMP_BIG_MISSING, hidden=True),
            _tc("first_missing_positive(shuffled_range(1, 100001, 3))", 100001, hidden=True),
        ],
        "answer": r"""**Approach (use the array as its own hash table).** The answer is in $[1, n+1]$, because $n$ values can cover at most $1..n$. Values outside $[1, n]$ are irrelevant.
- **Cyclic placement:** for each `i`, while `nums[i]` holds a value $v$ in $[1, n]$ that is not already at index $v-1$, swap it there. Then the first index with `nums[i] != i + 1` gives the answer `i + 1`, or $n+1$ if there is none.
- **Sign marking (alternative):** replace values outside $[1,n]$ with $n+1$. For each $|v| \le n$, make `nums[|v|-1]` negative. The first positive slot is the answer.

**Complexity.** $O(n)$ time: every swap puts one value in its final place, so there are at most $n$ swaps in total. $O(1)$ extra space.

**Pitfalls.**
- The guard `nums[v-1] != v` (not `nums[i] != i + 1`) is what stops an **infinite loop on duplicates**: `[1, 1]` would otherwise swap forever.
- Use the swap index computed *before* swapping (`j = nums[i] - 1`). Python's tuple assignment evaluates `nums[nums[i]-1]` after `nums[i]` has changed.
- Sorting is $O(n\log n)$; a hash set uses $O(n)$ space.

**Same trick.** Find all duplicates or all missing numbers in $1..n$ (LC 442, 448), and the "set mismatch" problem.""",
        "hints": ["The answer is between 1 and n + 1, so only values 1..n matter.",
                  "Put each value v in 1..n at index v - 1 by swapping (guard against duplicates), then scan for the first slot that is wrong."],
        "links": [{"label": "LeetCode 41", "url": "https://leetcode.com/problems/first-missing-positive/"}, _LINK_GRIND],
    },
    # ============================== Greedy ==============================
    {
        "id": "dsa-a-max-circular-subarray",
        "timeout": 30,
        "type": "code",
        "track": "dsa",
        "concept": "Greedy",
        "title": "Maximum subarray sum, circular (Kadane twice)",
        "difficulty": "medium",
        "priority": 3,
        "source": _SRC_NEETCODE,
        "setup": RAND_SETUP,
        "prompt": r"""Implement `max_subarray_circular(nums: List[int]) -> int`.

Treat `nums` as circular (the element after the last is the first). Return the largest sum of a non-empty contiguous subarray, where a subarray may wrap around the end but may use each element at most once.

**Example**
```
max_subarray_circular([6, -8, 4])    ->  10    # 4 + 6, wrapping around
max_subarray_circular([2, -1, 3])    ->  5     # 3 + 2, wrapping around
max_subarray_circular([-5, -1, -4])  ->  -1    # all negative: best single element
```

**Constraints:** $1 \le n \le 10^5$, values in $[-3\cdot 10^4, 3\cdot 10^4]$. Target $O(n)$ time, $O(1)$ space.""",
        "starter": "def max_subarray_circular(nums: List[int]) -> int:\n    pass\n",
        "solution": r'''def max_subarray_circular(nums: List[int]) -> int:
    total = 0
    cur_max = cur_min = 0
    best_max, best_min = -inf, inf
    for x in nums:
        cur_max = max(cur_max + x, x)      # Kadane: best sum ending here
        best_max = max(best_max, cur_max)
        cur_min = min(cur_min + x, x)      # same for the most negative sum
        best_min = min(best_min, cur_min)
        total += x
    if best_max < 0:                       # all negative: wrapping would mean the empty subarray
        return best_max
    return max(best_max, total - best_min) # a wrapping subarray = total minus a middle block
''',
        "tests": [
            _tc("max_subarray_circular([6, -8, 4])", _circ_brute([6, -8, 4])),
            _tc("max_subarray_circular([2, -1, 3])", _circ_brute([2, -1, 3])),
            _tc("max_subarray_circular([-5, -1, -4])", _circ_brute([-5, -1, -4])),
            _tc("max_subarray_circular([5, -3, 5])", _circ_brute([5, -3, 5]), hidden=True),
            _tc("max_subarray_circular([1, -2, 3, -2])", _circ_brute([1, -2, 3, -2]), hidden=True),
            _tc("max_subarray_circular([3, -1, 2, -1])", _circ_brute([3, -1, 2, -1]), hidden=True),
            _tc("max_subarray_circular([-2])", _circ_brute([-2]), hidden=True),
            _te("[max_subarray_circular(a) for a in " + repr(_CIRC_IN) + "]", repr([_circ_brute(a) for a in _CIRC_IN]), hidden=True),
            _tc("max_subarray_circular(rand_ints(100000, -1000, 1000, 53))", _CIRC_BIG_EXP, hidden=True),
        ],
        "answer": r"""**Kadane (non-circular, LC 53).** Let `cur` be the best sum of a subarray ending at $i$: `cur = max(x, cur + x)`. Extend the previous run, or restart at $x$ when the run so far is negative. The answer is the max over $i$. It is DP with a rolling variable, $O(n)$ time and $O(1)$ space.

**Circular.** A best subarray either does not wrap, which is plain Kadane, or it wraps. A wrapping subarray is everything *except* a contiguous middle block, so its best value is `total - (minimum subarray sum)`. Run Kadane for the max and for the min in the same pass, and return `max(best_max, total - best_min)`.

**Edge case.** If every value is negative, `best_min` is the whole array, and `total - best_min = 0` corresponds to the *empty* subarray, which is not allowed. Return `best_max` when `best_max < 0`.

**Complexity.** $O(n)$ time, $O(1)$ space.

**Pitfalls.**
- Initializing the best to 0 instead of $-\infty$ breaks all-negative inputs.
- Doubling the array and running Kadane allows windows longer than $n$, which use elements twice.
- The doubled array with prefix sums and a sliding-window minimum over windows of length $\le n$ is a correct $O(n)$ alternative.""",
        "hints": ["Either the best subarray does not wrap (plain Kadane) or it does; a wrapping subarray is the total minus some middle block.",
                  "Track both the max and the min subarray sum in one pass; watch the all-negative case."],
        "links": [{"label": "LeetCode 918", "url": "https://leetcode.com/problems/maximum-sum-circular-subarray/"},
                  {"label": "LeetCode 53", "url": "https://leetcode.com/problems/maximum-subarray/"}, _LINK_NEETCODE],
    },
    # ============================== String matching (new concept) ==============================
    {
        "id": "dsa-a-kmp-search",
        "timeout": 30,
        "type": "code",
        "track": "dsa",
        "concept": "String matching",
        "title": "KMP: prefix function and all occurrences of a pattern",
        "difficulty": "medium",
        "priority": 2,
        "source": _SRC_FREQ,
        "prompt": r"""Implement two functions.

1. `prefix_function(s: str) -> List[int]`: `pi[i]` is the length of the longest **proper** prefix of `s[:i+1]` that is also a suffix of it.
2. `kmp_search(text: str, pattern: str) -> List[int]`: every start index where `pattern` occurs in `text`, in increasing order, overlaps included. `pattern` is non-empty.

Run in $O(|text| + |pattern|)$ worst case; an index-by-index comparison is $O(nm)$ and will time out on the hidden tests.

**Example**
```
prefix_function("aabaaab")       ->  [0, 1, 0, 1, 2, 2, 3]
kmp_search("abababa", "aba")     ->  [0, 2, 4]
```

**Constraints:** $|text| \le 2\cdot 10^5$, $|pattern| \le 10^4$, lowercase letters.""",
        "starter": "def prefix_function(s: str) -> List[int]:\n    pass\n\n\ndef kmp_search(text: str, pattern: str) -> List[int]:\n    pass\n",
        "solution": r'''def prefix_function(s: str) -> List[int]:
    pi = [0] * len(s)
    k = 0                                   # length of the current matched border
    for i in range(1, len(s)):
        while k and s[i] != s[k]:
            k = pi[k - 1]                   # fall back to the next shorter border
        if s[i] == s[k]:
            k += 1
        pi[i] = k
    return pi


def kmp_search(text: str, pattern: str) -> List[int]:
    pi = prefix_function(pattern)
    m, j, out = len(pattern), 0, []
    for i, ch in enumerate(text):
        while j and ch != pattern[j]:
            j = pi[j - 1]
        if ch == pattern[j]:
            j += 1
        if j == m:                          # full match ending at i
            out.append(i - m + 1)
            j = pi[j - 1]                   # keep the border so overlapping matches are found
    return out
''',
        "tests": [
            _tc('prefix_function("aabaaab")', _pi_brute("aabaaab")),
            _tc('kmp_search("abababa", "aba")', _occ_brute("abababa", "aba")),
            _tc('kmp_search("hello", "ll")', _occ_brute("hello", "ll")),
            _tc('kmp_search("aaaaa", "aa")', _occ_brute("aaaaa", "aa"), hidden=True),
            _tc('kmp_search("ab", "abc")', [], hidden=True),
            _te("[prefix_function(s) for s in " + repr(_PI_IN) + "]", repr([_pi_brute(s) for s in _PI_IN]), hidden=True),
            _te("[kmp_search(t, p) for t, p in " + repr(_KMP_IN) + "]", repr([_occ_brute(t, p) for t, p in _KMP_IN]), hidden=True),
            _te('kmp_search(("a" * 1999 + "b") * 100, "a" * 1999 + "b")', repr([2000 * i for i in range(100)]), hidden=True),
            _te('len(kmp_search("a" * 200000, "a" * 5000))', repr(200000 - 5000 + 1), hidden=True),
        ],
        "answer": r"""**Prefix function.** `pi[i]` is the longest proper border of `s[:i+1]`, i.e. a prefix that is also a suffix. Extend the current border `k` if `s[i] == s[k]`. On a mismatch, fall back to the next shorter border, `k = pi[k-1]`. Borders of borders are borders, so this tries every candidate in decreasing order.

**Search.** Run the same automaton over the text with `j` = matched pattern length. On a full match, record `i - m + 1` and set `j = pi[m-1]`, not 0, so overlapping occurrences are found. Equivalently, compute `prefix_function(pattern + "#" + text)` and report positions where `pi == m`.

**Complexity.** $O(n + m)$ time. The amortized argument: `j` rises by at most 1 per character, and each fallback lowers it, so total fallbacks $\le$ total rises. $O(m)$ space.

**Pitfalls.**
- Falling back with `pi[k]` instead of `pi[k-1]`.
- Resetting `j = 0` after a match, which misses overlaps (`"aaaaa"` / `"aa"`).
- The naive scan is $O(nm)$ on inputs like `a…ab` inside `a…a`.

**Uses.**
- Shortest palindrome by prepending characters (LC 214): `pi` of `s + "#" + reverse(s)`.
- Smallest period $p = n - \pi[n-1]$; the string is a repetition iff $p$ divides $n$.
- The Z-function and rolling hashes (Rabin-Karp) are the alternatives.""",
        "hints": ["pi[i]: longest proper prefix of s[:i+1] that is also its suffix. On a mismatch, the next candidate border is pi[k - 1].",
                  "Search uses the same loop over the text; after a full match continue from pi[m - 1] so overlaps are found."],
        "links": [{"label": "LeetCode 28", "url": "https://leetcode.com/problems/find-the-index-of-the-first-occurrence-in-a-string/"},
                  {"label": "LeetCode 214 (application)", "url": "https://leetcode.com/problems/shortest-palindrome/"}, _LINK_FREQ],
    },
    {
        "id": "dsa-a-longest-dup-substring",
        "timeout": 40,
        "type": "code",
        "track": "dsa",
        "concept": "String matching",
        "title": "Longest duplicate substring (binary search + rolling hash)",
        "difficulty": "hard",
        "priority": 2,
        "source": _SRC_FREQ,
        "setup": LDS_SETUP,
        "prompt": r"""Implement `longest_dup_substring(s: str) -> str`.

Return a longest substring that occurs **at least twice** in `s` (the occurrences may overlap). If several have the maximum length, return any of them; if no substring repeats, return `""`.

Tests call `lds_case(s)`, which returns `[len(answer), answer really occurs twice]`.

**Example**
```
longest_dup_substring("abcabcx")  ->  "abc"
longest_dup_substring("xyz")      ->  ""
longest_dup_substring("aaaa")     ->  "aaa"      # occurrences at 0 and 1 overlap
```

**Constraints:** $2 \le |s| \le 3\cdot 10^4$, lowercase letters. Target about $O(n \log n)$; comparing all pairs of positions is too slow.""",
        "starter": "def longest_dup_substring(s: str) -> str:\n    pass\n",
        "solution": r'''def longest_dup_substring(s: str) -> str:
    n = len(s)
    MOD, BASE = (1 << 61) - 1, 911382323
    codes = [ord(c) for c in s]

    def find(L):                       # start of some repeated length-L substring, else -1
        h = 0
        for i in range(L):
            h = (h * BASE + codes[i]) % MOD
        top = pow(BASE, L, MOD)        # weight of the character that leaves the window
        seen = {h: [0]}
        for i in range(1, n - L + 1):
            h = (h * BASE - codes[i - 1] * top + codes[i + L - 1]) % MOD
            starts = seen.get(h)
            if starts is None:
                seen[h] = [i]
                continue
            piece = s[i:i + L]
            for j in starts:           # verify: equal hashes may still be a collision
                if s[j:j + L] == piece:
                    return i
            starts.append(i)
        return -1

    lo, hi, start = 0, n - 1, 0        # invariant: length lo repeats; lengths > hi do not
    while lo < hi:
        mid = (lo + hi + 1) // 2
        i = find(mid)
        if i >= 0:
            lo, start = mid, i
        else:
            hi = mid - 1
    return s[start:start + lo]
''',
        "tests": [
            _tc('lds_case("abcabcx")', [_lds_len_brute("abcabcx"), True]),
            _tc('lds_case("xyz")', [_lds_len_brute("xyz"), True]),
            _tc('lds_case("banana")', [_lds_len_brute("banana"), True], hidden=True),
            _tc('lds_case("aaaaa")', [_lds_len_brute("aaaaa"), True], hidden=True),
            _te("[lds_case(s) for s in " + repr(_LDS_SMALL) + "]", repr([[_lds_len_brute(s), True] for s in _LDS_SMALL]), hidden=True),
            _tc('lds_case(rand_str(3000, "abc", 61))', [_lds_len_exact(_LDS_3000), True], hidden=True),
            _tc('lds_case(rand_str(30000, "acgt", 67))', [_LDS_BIG_EXP, True], hidden=True),
            _tc('lds_case("ab" * 15000)', [29998, True], hidden=True),
        ],
        "answer": r"""**Approach.** If a substring of length $L$ repeats, so does one of every shorter length (take its prefix). The predicate "some length-$L$ substring repeats" is therefore monotone, and you can **binary search $L$**. Check one $L$ with a **rolling hash** (Rabin-Karp): hash the first window, then slide in $O(1)$ per step:
$$h' = (h\cdot B - c_{\text{out}} B^{L} + c_{\text{in}}) \bmod M.$$
Store hash $\to$ start positions, and on a hash hit **compare the actual substrings**, so collisions can never produce a wrong answer.

**Complexity.** $O(n \log n)$ expected: $\log n$ checks of $O(n)$ each, plus verification on real matches. $O(n)$ space.

**Pitfalls.**
- Removing the outgoing character with $B^{L-1}$ instead of $B^{L}$ (it depends on whether you multiply before or after removing it).
- Trusting hashes without verification. A single 32-bit modulus collides around $\sqrt{2^{32}}$ windows.
- Binary-search off by one: use `mid = (lo + hi + 1) // 2` with `lo = mid` on success.
- Storing every substring in a set is exact but costs $O(nL)$ memory per check.

**Optimal.** A suffix array with LCP gives the answer as the maximum adjacent LCP, in $O(n\log n)$ or $O(n)$. A suffix automaton also works. Mention them, but the hash version is what fits in an interview.""",
        "hints": ["If length L repeats then every shorter length repeats too: binary search L.",
                  "For a fixed L, slide a polynomial hash over all windows; on equal hashes, compare the substrings to rule out collisions."],
        "links": [{"label": "LeetCode 1044", "url": "https://leetcode.com/problems/longest-duplicate-substring/"},
                  {"label": "Rabin-Karp algorithm", "url": "https://en.wikipedia.org/wiki/Rabin%E2%80%93Karp_algorithm"}, _LINK_FREQ],
    },
]

# Second batch from the same pass: two more gap-fillers (voting algorithms, range-of-states greedy).
from itertools import product as _product

_RN2 = random.Random(20261205)


def _majority_brute(a):
    return sorted(v for v, c in Counter(a).items() if c > len(a) // 3)


def _maj_case(n, heavy):
    """Random array of length n where each value in `heavy` gets just over n/3 copies (or not)."""
    out = []
    for v, c in heavy:
        out += [v] * c
    out += [_RN2.randint(-50, 50) for _ in range(n - len(out))]
    _RN2.shuffle(out)
    return out


def _paren_brute(s):
    # Exhaustive: try every replacement of each '*' by '(', ')' or nothing.
    stars = [i for i, ch in enumerate(s) if ch == "*"]
    for choice in _product(["(", ")", ""], repeat=len(stars)):
        t = list(s)
        for i, ch in zip(stars, choice):
            t[i] = ch
        bal = 0
        for ch in "".join(t):
            bal += 1 if ch == "(" else -1
            if bal < 0:
                break
        else:
            if bal == 0:
                return True
    return False


def _paren_sets(s):
    # Independent DP: the explicit set of reachable open-paren counts after each prefix.
    reach = {0}
    for ch in s:
        nxt = set()
        for b in reach:
            if ch in "(*":
                nxt.add(b + 1)
            if ch in ")*" and b > 0:
                nxt.add(b - 1)
            if ch == "*":
                nxt.add(b)
        reach = nxt
        if not reach:
            return False
    return 0 in reach


_MAJ_RAND = [_maj_case(30, [(7, 11)]), _maj_case(31, [(-3, 11), (9, 11)]), _maj_case(30, [(5, 10), (6, 10)]),
             _maj_case(12, []), _maj_case(9, [(1, 4), (2, 4)])]
_MAJ_BIG = [1] * 33334 + [2] * 33333 + list(range(3, 33336))     # n = 100000: only 1 clears n/3
_MAJ_BIG_EXP = _majority_brute(_MAJ_BIG)
_PAREN_RAND = ["".join(_RN2.choice("((**))") for _ in range(_RN2.randint(1, 12))) for _ in range(12)]
_PAREN_RAND = [s for s in _PAREN_RAND if s.count("*") <= 8]
_PAREN_BIG_T = "(" * 1000 + "*" * 1500 + ")" * 400 + "(*)" * 30
_PAREN_BIG_F = "(" * 1000 + "*" * 500 + ")" * 400 + "(" * 101
_PAREN_BIG_R = "".join(_RN2.choice("(*)") for _ in range(3000))

NEW_CORE_ITEMS += [
    {
        "id": "dsa-a-majority-elements",
        "timeout": 30,
        "type": "code",
        "track": "dsa",
        "concept": "Arrays & hashing",
        "title": "Elements appearing more than n/3 times (Boyer-Moore voting)",
        "difficulty": "medium",
        "priority": 2,
        "source": _SRC_FREQ,
        "prompt": r"""Implement `majority_elements(nums: List[int]) -> List[int]`.

Return every value that occurs **more than** $\lfloor n/3 \rfloor$ times in `nums`, in any order. Use $O(n)$ time and $O(1)$ extra space (no hash map of counts).

**Example**
```
majority_elements([4, 1, 4, 2, 4])     ->  [4]        # n = 5: needs more than 1 copy
majority_elements([5, 6, 5, 6, 7])     ->  [5, 6]
majority_elements([1, 2, 3])           ->  []
```

**Constraints:** $1 \le n \le 10^5$, values in $[-10^9, 10^9]$.""",
        "starter": "def majority_elements(nums: List[int]) -> List[int]:\n    pass\n",
        "solution": r'''def majority_elements(nums: List[int]) -> List[int]:
    c1, c2, n1, n2 = None, None, 0, 0        # two candidate slots with vote counts
    for x in nums:
        if x == c1:
            n1 += 1
        elif x == c2:
            n2 += 1
        elif n1 == 0:
            c1, n1 = x, 1
        elif n2 == 0:
            c2, n2 = x, 1
        else:                                  # x cancels one vote from each candidate
            n1 -= 1
            n2 -= 1
    # candidates are only possibilities: verify with a second pass
    return [c for c in (c1, c2) if c is not None and sum(1 for x in nums if x == c) > len(nums) // 3]
''',
        "tests": [
            _tc("majority_elements([4, 1, 4, 2, 4])", _majority_brute([4, 1, 4, 2, 4]), unordered=True),
            _tc("majority_elements([5, 6, 5, 6, 7])", _majority_brute([5, 6, 5, 6, 7]), unordered=True),
            _tc("majority_elements([1, 2, 3])", _majority_brute([1, 2, 3]), unordered=True),
            _tc("majority_elements([1])", _majority_brute([1]), hidden=True, unordered=True),
            _tc("majority_elements([2, 2])", _majority_brute([2, 2]), hidden=True, unordered=True),
            _tc("majority_elements([0, 3, 3, 0, 3, 0])", _majority_brute([0, 3, 3, 0, 3, 0]), hidden=True, unordered=True),
            _tc("majority_elements([1, 2, 3, 2])", _majority_brute([1, 2, 3, 2]), hidden=True, unordered=True),
            _te("[sorted(majority_elements(a)) for a in " + repr(_MAJ_RAND) + "]", repr([_majority_brute(a) for a in _MAJ_RAND]), hidden=True),
            _tc("majority_elements([1] * 33334 + [2] * 33333 + list(range(3, 33336)))", _MAJ_BIG_EXP, hidden=True, unordered=True),
        ],
        "answer": r"""**Key fact.** At most two values can each occur more than $n/3$ times, since three such values would need more than $n$ elements.

**Approach (Boyer-Moore voting, generalized).** Keep two candidate slots with counters. For each $x$:
- if it matches a candidate, increment that candidate's counter;
- else if a slot's counter is 0, put $x$ in that slot with count 1;
- else decrement **both** counters.

A decrement discards three distinct values at once: $x$ and one copy of each candidate. A value with more than $n/3$ copies cannot be fully cancelled this way, so it survives as a candidate. Survival does not imply majority, though, so a second pass must **verify** the counts.

**Complexity.** $O(n)$ time (two passes), $O(1)$ extra space.

**Pitfalls.**
- Skipping the verification pass, which returns `[1, 2]` for `[1, 2, 3]`.
- Checking "slot empty" before "matches the other candidate" can put the same value in both slots.
- The threshold is strictly greater than $\lfloor n/3 \rfloor$.

**Generalizes (Misra-Gries).** With $k-1$ counters you find every value above $n/k$: a one-pass *heavy hitters* sketch for streams. Each estimated count is low by at most $n/k$. Count-min sketch is the hashing alternative. The $k = 2$ case (single majority, LC 169) uses one counter.""",
        "hints": ["How many values can each appear more than n/3 times?",
                  "Keep two candidates with vote counters; a value matching neither cancels one vote from each. Verify the survivors with a second pass."],
        "links": [{"label": "LeetCode 229", "url": "https://leetcode.com/problems/majority-element-ii/"},
                  {"label": "Misra-Gries summary", "url": "https://en.wikipedia.org/wiki/Misra%E2%80%93Gries_summary"}, _LINK_FREQ],
    },
    {
        "id": "dsa-a-valid-paren-wildcard",
        "type": "code",
        "track": "dsa",
        "concept": "Greedy",
        "title": "Valid parentheses with '*' wildcards (range of open counts)",
        "difficulty": "medium",
        "priority": 2,
        "source": _SRC_NEETCODE,
        "prompt": r"""Implement `check_valid_string(s: str) -> bool`.

`s` contains only `'('`, `')'` and `'*'`. Each `'*'` may be read as `'('`, as `')'`, or as nothing. Return whether some reading makes `s` a balanced parenthesis string: every `')'` matches an earlier `'('`, and nothing is left open. The empty string is balanced.

**Example**
```
check_valid_string("(*")      ->  True     # * = ')'
check_valid_string("*)(")     ->  False    # the final '(' can never close
check_valid_string("((*)")    ->  True     # * = '('
```

**Constraints:** $0 \le |s| \le 10^4$. Target $O(n)$ time, $O(1)$ space.""",
        "starter": "def check_valid_string(s: str) -> bool:\n    pass\n",
        "solution": r'''def check_valid_string(s: str) -> bool:
    lo = hi = 0          # min and max possible number of unmatched '(' so far
    for ch in s:
        if ch == "(":
            lo, hi = lo + 1, hi + 1
        elif ch == ")":
            lo, hi = lo - 1, hi - 1
        else:            # '*' : close one, open one, or do nothing
            lo, hi = lo - 1, hi + 1
        if hi < 0:       # even reading every '*' as '(' leaves too many ')'
            return False
        lo = max(lo, 0)  # a negative count is not a real option: drop it
    return lo == 0
''',
        "tests": [
            _tc('check_valid_string("(*")', _paren_brute("(*")),
            _tc('check_valid_string("*)(")', _paren_brute("*)(")),
            _tc('check_valid_string("((*)")', _paren_brute("((*)")),
            _tc('check_valid_string("")', True, hidden=True),
            _tc('check_valid_string("(((**")', _paren_brute("(((**"), hidden=True),
            _tc('check_valid_string(")(*")', _paren_brute(")(*"), hidden=True),
            _tc('check_valid_string("(*)")', _paren_brute("(*)"), hidden=True),
            _te("[check_valid_string(s) for s in " + repr(_PAREN_RAND) + "]", repr([_paren_brute(s) for s in _PAREN_RAND]), hidden=True),
            _te("[check_valid_string(s) for s in " + repr([_PAREN_BIG_T, _PAREN_BIG_F, _PAREN_BIG_R]) + "]",
                repr([_paren_sets(s) for s in (_PAREN_BIG_T, _PAREN_BIG_F, _PAREN_BIG_R)]), hidden=True),
        ],
        "answer": r"""**Approach (greedy over a range).** Instead of a single balance, track the *set* of balances (unmatched `'('` counts) that some reading could reach. That set is always a contiguous range `[lo, hi]`, so two integers describe it:
- `'('` adds 1 to both ends; `')'` subtracts 1 from both;
- `'*'` widens the range: `lo - 1`, `hi + 1`.

If `hi < 0`, even the most optimistic reading has more `')'` than `'('`, so return False. Clamp `lo` at 0, since negative balances are invalid readings. At the end the string is valid iff `lo == 0` (balance 0 is in the range).

**Why contiguous.** Each step maps every reachable balance to a contiguous set of neighbours. Clamping removes only the illegal negative values, so the range never develops gaps.

**Complexity.** $O(n)$ time, $O(1)$ space.

**Alternatives.**
- DP over (index, balance): $O(n^2)$.
- Two stacks of indices, one for `'('` and one for `'*'`. Match each `')'` with a `'('` first, else a `'*'`. Finally, every leftover `'('` needs a later `'*'`.
- Brute force over all $3^k$ readings is the baseline.

**Pitfalls.**
- Not clamping `lo`, so `"(*)"` returns False.
- Skipping the mid-string `hi < 0` check, so `")(*"` returns True.
- Ending with `hi == 0`, which is too strict.""",
        "hints": ["You do not need to choose what each '*' is; track the minimum and maximum possible open count.",
                  "Fail as soon as the maximum goes negative; clamp the minimum at 0; accept iff the minimum ends at 0."],
        "links": [{"label": "LeetCode 678", "url": "https://leetcode.com/problems/valid-parenthesis-string/"}, _LINK_NEETCODE],
    },
]

ITEMS += NEW_CORE_ITEMS
