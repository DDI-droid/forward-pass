# DSA track: backtracking, graphs, and dynamic programming (id prefix dsa-b-).
# Items appended at the end of the file were added by the 2026-12-02 quality pass (reports/quality/dsa.md).
# All items are function-style Python coding problems. See CONTENT_SPEC.md.

_CLONE_SETUP = '''
class Node:
    def __init__(self, val=0, neighbors=None):
        self.val = val
        self.neighbors = neighbors if neighbors is not None else []

def build_graph(adj):
    """adj[i] lists the neighbour values of node i+1 (values are 1..n). Returns node 1 or None."""
    if not adj:
        return None
    nodes = [Node(i + 1) for i in range(len(adj))]
    for i, nb in enumerate(adj):
        nodes[i].neighbors = [nodes[j - 1] for j in nb]
    return nodes[0]

def _all_nodes(node):
    seen, stack = {id(node): node}, [node]
    while stack:
        cur = stack.pop()
        for nb in cur.neighbors:
            if id(nb) not in seen:
                seen[id(nb)] = nb
                stack.append(nb)
    return list(seen.values())

def graph_to_adj(node):
    if node is None:
        return []
    nodes = _all_nodes(node)
    adj = [None] * max(x.val for x in nodes)
    for x in nodes:
        adj[x.val - 1] = [nb.val for nb in x.neighbors]
    return adj

def _clone_roundtrip(adj):
    """Build the graph, call clone_graph, verify it shares no node with the original, return its adjacency."""
    orig = build_graph(adj)
    copy = clone_graph(orig)
    if orig is None:
        return [] if copy is None else "expected None for an empty graph"
    if copy is None:
        return "returned None"
    if {id(x) for x in _all_nodes(orig)} & {id(x) for x in _all_nodes(copy)}:
        return "clone shares nodes with the original"
    return graph_to_adj(copy)
'''

_TOPO_SETUP = '''
def _valid_order(n, prereqs, order):
    if not isinstance(order, (list, tuple)) or sorted(order) != list(range(n)):
        return False
    pos = {c: i for i, c in enumerate(order)}
    return all(pos[b] < pos[a] for a, b in prereqs)
'''

_ALIEN_SETUP = '''
def _valid_alien(words, out):
    if not isinstance(out, str):
        return False
    letters = set("".join(words))
    if len(out) != len(letters) or set(out) != letters:
        return False
    rank = {c: i for i, c in enumerate(out)}
    keys = [[rank[c] for c in w] for w in words]
    return all(a <= b for a, b in zip(keys, keys[1:]))
'''

ITEMS = [
    # ------------------------------------------------------------------ Backtracking
    {
        "id": "dsa-b-subsets",
        "type": "code",
        "track": "dsa",
        "concept": "Backtracking",
        "title": "All subsets (power set)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `subsets(nums: List[int]) -> List[List[int]]` returning every subset of `nums` (the power set).

The integers in `nums` are distinct. Return the subsets in any order; the elements inside a subset may also be in any order, but no subset may appear twice.

**Example**
```
subsets([1, 2, 3])  ->  [[], [1], [2], [1, 2], [3], [1, 3], [2, 3], [1, 2, 3]]   (any order)
```

**Constraints:** `0 <= len(nums) <= 10`, `-10 <= nums[i] <= 10`, all distinct.""",
        "starter": "def subsets(nums):\n    pass\n",
        "solution": """def subsets(nums):
    res, path = [], []

    def bt(i):
        if i == len(nums):
            res.append(path[:])
            return
        bt(i + 1)                 # skip nums[i]
        path.append(nums[i])      # take nums[i]
        bt(i + 1)
        path.pop()

    bt(0)
    return res
""",
        "tests": [
            {"call": "subsets([1, 2, 3])", "expect": "[[], [1], [2], [1, 2], [3], [1, 3], [2, 3], [1, 2, 3]]", "unordered_deep": True},
            {"call": "subsets([0])", "expect": "[[], [0]]", "unordered_deep": True},
            {"call": "subsets([])", "expect": "[[]]", "unordered_deep": True, "hidden": True},
            {"call": "subsets([4, 1, 7, 2])", "check": "len(out) == 16 and len({tuple(sorted(s)) for s in out}) == 16 and all(set(s) <= {1, 2, 4, 7} and len(set(s)) == len(s) for s in out)", "hidden": True},
            {"call": "subsets([-1, 5])", "expect": "[[], [-1], [5], [-1, 5]]", "unordered_deep": True, "hidden": True},
        ],
        "hints": ["Each element is either in or out: a binary recursion over the index.",
                  "Store a copy of the current path, not the path list itself."],
        "answer": r"""**Approach.** Include/exclude recursion over index $i$; at $i=n$ record a copy of the path. Equivalent iterative forms: start from `[[]]` and for each `x` append `s + [x]` for every existing `s`; or enumerate bitmasks $0..2^n-1$.

**Complexity.** $2^n$ subsets of average length $n/2$: $O(n\,2^n)$ time and output size; $O(n)$ recursion depth.

**Pitfall.** `res.append(path)` stores the same list object every time; after backtracking every entry is `[]`. Append `path[:]`. With duplicates (Subsets II) sort first and skip `nums[i] == nums[i-1]` when `i > start` in the loop-style recursion.""",
        "links": [{"label": "LeetCode 78", "url": "https://leetcode.com/problems/subsets/"}],
    },
    {
        "id": "dsa-b-permutations-unique",
        "type": "code",
        "track": "dsa",
        "concept": "Backtracking",
        "title": "Unique permutations of a multiset",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `permute_unique(nums: List[int]) -> List[List[int]]` returning all **distinct** orderings of `nums`. `nums` may contain repeated values; each distinct permutation must appear exactly once. Any order of the permutations is fine.

**Example**
```
permute_unique([1, 1, 2])  ->  [[1, 1, 2], [1, 2, 1], [2, 1, 1]]
```

**Constraints:** `1 <= len(nums) <= 8`, `-10 <= nums[i] <= 10`.""",
        "starter": "def permute_unique(nums):\n    pass\n",
        "solution": """def permute_unique(nums):
    nums = sorted(nums)
    n = len(nums)
    used = [False] * n
    res, path = [], []

    def bt():
        if len(path) == n:
            res.append(path[:])
            return
        for i in range(n):
            if used[i]:
                continue
            # equal values must be placed in index order
            if i > 0 and nums[i] == nums[i - 1] and not used[i - 1]:
                continue
            used[i] = True
            path.append(nums[i])
            bt()
            path.pop()
            used[i] = False

    bt()
    return res
""",
        "tests": [
            {"call": "permute_unique([1, 1, 2])", "expect": "[[1, 1, 2], [1, 2, 1], [2, 1, 1]]", "unordered": True},
            {"call": "permute_unique([1, 2, 3])", "expect": "[[1,2,3],[1,3,2],[2,1,3],[2,3,1],[3,1,2],[3,2,1]]", "unordered": True},
            {"call": "permute_unique([5])", "expect": "[[5]]", "unordered": True, "hidden": True},
            {"call": "permute_unique([3, 3, 3])", "expect": "[[3, 3, 3]]", "unordered": True, "hidden": True},
            {"call": "permute_unique([2, 2, 1, 1])", "expect": "[[1,1,2,2],[1,2,1,2],[1,2,2,1],[2,1,1,2],[2,1,2,1],[2,2,1,1]]", "unordered": True, "hidden": True},
            {"call": "permute_unique([0, -1, 0, 2, -1])", "check": "len(out) == 30 and len({tuple(p) for p in out}) == 30 and all(sorted(p) == [-1, -1, 0, 0, 2] for p in out)", "hidden": True},
        ],
        "hints": ["Sort first so equal values sit next to each other.",
                  "At a given depth, never try the same value twice: skip nums[i] if it equals nums[i-1] and nums[i-1] is not currently used."],
        "answer": r"""**Approach.** Sort, backtrack with a `used[]` array. Skip index $i$ when `nums[i] == nums[i-1]` and `nums[i-1]` is *not* used: this forces equal values to be placed in index order, so each multiset permutation is generated exactly once. Equivalent: recurse over a `Counter` of remaining values and loop over distinct keys.

**Complexity.** $O(n \cdot n!)$ worst case (all distinct), $O(n)$ extra space beyond the output.

**Pitfall.** Generating all $n!$ and deduplicating with a set of tuples is correct but explores every duplicate branch. The variant with `used[i-1]` (instead of `not used[i-1]`) is also correct but prunes much later in the tree; know why the canonical one works.""",
        "links": [{"label": "LeetCode 47", "url": "https://leetcode.com/problems/permutations-ii/"}],
    },
    {
        "id": "dsa-b-combination-sum",
        "type": "code",
        "track": "dsa",
        "concept": "Backtracking",
        "title": "Combination sum (unlimited reuse)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `combination_sum(candidates: List[int], target: int) -> List[List[int]]`.

`candidates` are distinct positive integers. Return every **multiset** of candidates (each candidate may be used any number of times) whose sum is `target`. Two combinations are the same if they use the same counts of each number; list each once. Order of combinations and of numbers inside a combination does not matter.

**Example**
```
combination_sum([2, 3, 6, 7], 7)  ->  [[2, 2, 3], [7]]
```

**Constraints:** `1 <= len(candidates) <= 30`, `2 <= candidates[i] <= 40`, `1 <= target <= 40`; fewer than 150 combinations.""",
        "starter": "def combination_sum(candidates, target):\n    pass\n",
        "solution": """def combination_sum(candidates, target):
    cands = sorted(candidates)
    res, path = [], []

    def bt(start, rem):
        if rem == 0:
            res.append(path[:])
            return
        for i in range(start, len(cands)):
            c = cands[i]
            if c > rem:
                break
            path.append(c)
            bt(i, rem - c)       # same i: reuse allowed
            path.pop()

    bt(0, target)
    return res
""",
        "tests": [
            {"call": "combination_sum([2, 3, 6, 7], 7)", "expect": "[[2, 2, 3], [7]]", "unordered_deep": True},
            {"call": "combination_sum([2, 3, 5], 8)", "expect": "[[2, 2, 2, 2], [2, 3, 3], [3, 5]]", "unordered_deep": True},
            {"call": "combination_sum([2], 1)", "expect": "[]", "unordered_deep": True, "hidden": True},
            {"call": "combination_sum([2], 2)", "expect": "[[2]]", "unordered_deep": True, "hidden": True},
            {"call": "combination_sum([7, 3, 2], 18)", "expect": "[[2,2,2,2,2,2,2,2,2],[2,2,2,2,2,2,3,3],[2,2,2,2,3,7],[2,2,2,3,3,3,3],[2,2,7,7],[2,3,3,3,7],[3,3,3,3,3,3]]", "unordered_deep": True, "hidden": True},
        ],
        "hints": ["To avoid [2,3,2] and [2,2,3] both appearing, only allow candidates at index >= the last one used.",
                  "Recurse with the same index to allow reuse; sort to break early."],
        "answer": r"""**Approach.** Backtrack with a start index: from index `start`, try each `cands[i]` with `i >= start` and recurse on the **same** `i` (reuse allowed). This generates each combination in non-decreasing index order exactly once. Sorting lets you `break` as soon as a candidate exceeds the remainder.

**Complexity.** Output-sensitive; a loose bound is $O(N^{T/m + 1})$ for target $T$ and smallest candidate $m$, with recursion depth $\le T/m$.

**Pitfall.** Restarting the loop from 0 produces every permutation of each combination; recursing on `i + 1` forbids reuse (that is Combination Sum II, which also needs the sort-and-skip-equal trick for duplicate candidates). Counting combinations without listing them is the coin-change-II DP.""",
        "links": [{"label": "LeetCode 39", "url": "https://leetcode.com/problems/combination-sum/"}],
    },
    {
        "id": "dsa-b-n-queens-count",
        "type": "code",
        "track": "dsa",
        "concept": "Backtracking",
        "title": "Count N-queens placements",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Implement `total_n_queens(n: int) -> int`: the number of ways to place `n` queens on an `n x n` board so that no two share a row, column, or diagonal.

**Example**
```
total_n_queens(4)  ->  2
```

**Constraints:** `1 <= n <= 9`.""",
        "starter": "def total_n_queens(n):\n    pass\n",
        "solution": """def total_n_queens(n):
    full = (1 << n) - 1

    def go(cols, d1, d2):
        if cols == full:
            return 1
        count = 0
        avail = full & ~(cols | d1 | d2)
        while avail:
            bit = avail & -avail          # lowest free column
            avail ^= bit
            count += go(cols | bit, ((d1 | bit) << 1) & full, (d2 | bit) >> 1)
        return count

    return go(0, 0, 0)
""",
        "tests": [
            {"call": "total_n_queens(4)", "expect": "2"},
            {"call": "total_n_queens(1)", "expect": "1"},
            {"call": "total_n_queens(3)", "expect": "0", "hidden": True},
            {"call": "total_n_queens(6)", "expect": "4", "hidden": True},
            {"call": "total_n_queens(8)", "expect": "92", "hidden": True},
            {"call": "total_n_queens(9)", "expect": "352", "hidden": True},
        ],
        "hints": ["One queen per row; recurse row by row.",
                  "Cells on the same diagonal share r - c; on the same anti-diagonal they share r + c."],
        "answer": r"""**Approach.** Place one queen per row. Track attacked columns, diagonals ($r-c$) and anti-diagonals ($r+c$) as sets, or better as bitmasks: `avail = full & ~(cols | d1 | d2)`, take the lowest bit `avail & -avail`, and when moving to the next row shift the diagonal masks by one (left for one direction, right for the other).

**Complexity.** Bounded by $O(n!)$ (far fewer nodes in practice thanks to pruning); $O(n)$ recursion depth and $O(1)$ state per level with bitmasks.

**Pitfall.** Checking safety by scanning all earlier queens costs $O(n)$ per placement. If you index a list by $r-c$, offset it by $n-1$: in Python a negative index silently wraps to the end of the list instead of raising.""",
        "links": [{"label": "LeetCode 52", "url": "https://leetcode.com/problems/n-queens-ii/"}],
    },
    {
        "id": "dsa-b-word-search",
        "type": "code",
        "track": "dsa",
        "concept": "Backtracking",
        "title": "Word search in a letter grid",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `exist(board: List[str], word: str) -> bool`.

`board` is a grid of letters given as a list of equal-length strings. Return `True` if `word` can be spelled by a path of horizontally or vertically adjacent cells, using each cell **at most once**.

**Example**
```
exist(["ABCE", "SFCS", "ADEE"], "ABCCED")  ->  True
exist(["ABCE", "SFCS", "ADEE"], "ABCB")    ->  False   (would reuse the B)
```

**Constraints:** `1 <= rows, cols <= 6`, `1 <= len(word) <= 15`, letters are upper/lower-case English.""",
        "starter": "def exist(board, word):\n    pass\n",
        "solution": """def exist(board, word):
    R, C = len(board), len(board[0])
    if len(word) > R * C:
        return False
    have = Counter(ch for row in board for ch in row)
    if any(have[c] < k for c, k in Counter(word).items()):
        return False
    if have[word[0]] > have[word[-1]]:
        word = word[::-1]                  # start from the rarer end
    seen = [[False] * C for _ in range(R)]

    def dfs(r, c, i):
        if board[r][c] != word[i]:
            return False
        if i == len(word) - 1:
            return True
        seen[r][c] = True
        for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= nr < R and 0 <= nc < C and not seen[nr][nc] and dfs(nr, nc, i + 1):
                seen[r][c] = False
                return True
        seen[r][c] = False
        return False

    return any(dfs(r, c, 0) for r in range(R) for c in range(C))
""",
        "tests": [
            {"call": 'exist(["ABCE", "SFCS", "ADEE"], "ABCCED")', "expect": "True"},
            {"call": 'exist(["ABCE", "SFCS", "ADEE"], "SEE")', "expect": "True"},
            {"call": 'exist(["ABCE", "SFCS", "ADEE"], "ABCB")', "expect": "False"},
            {"call": 'exist(["a"], "a")', "expect": "True", "hidden": True},
            {"call": 'exist(["aa"], "aaa")', "expect": "False", "hidden": True},
            {"call": 'exist(["CAA", "AAA", "BCD"], "AAB")', "expect": "True", "hidden": True},
            {"call": 'exist(["ABCE", "SFES", "ADEE"], "ABCESEEEFS")', "expect": "True", "hidden": True},
        ],
        "hints": ["DFS from every cell that matches word[0].",
                  "Mark a cell as used on the way in and unmark it on the way out."],
        "answer": r"""**Approach.** DFS/backtracking from every cell equal to `word[0]`; mark the cell as in-path on entry, try the 4 neighbours for `word[i+1]`, unmark on exit. Cheap pruning that matters on adversarial inputs: return `False` if the board's letter counts cannot cover the word, and search from the rarer end (reverse the word if its last letter is rarer than its first).

**Complexity.** $O(R\,C\cdot 3^{L})$ time (after the first step each cell has at most 3 unvisited directions), $O(L)$ recursion depth.

**Pitfall.** Forgetting to unmark on backtrack (or using a global visited set without removal) blocks valid paths that pass through the same cell via another route; not marking at all lets a cell be reused (`"ABCB"`). For many words at once (Word Search II) build a trie and prune trie nodes as words are found.""",
        "links": [{"label": "LeetCode 79", "url": "https://leetcode.com/problems/word-search/"}],
    },
    {
        "id": "dsa-b-palindrome-partitioning",
        "type": "code",
        "track": "dsa",
        "concept": "Backtracking",
        "title": "All palindrome partitions",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `partition(s: str) -> List[List[str]]` returning every way to cut `s` into contiguous pieces such that every piece is a palindrome. Each partition lists its pieces left to right; the partitions themselves may be returned in any order.

**Example**
```
partition("aab")  ->  [["a", "a", "b"], ["aa", "b"]]
```

**Constraints:** `1 <= len(s) <= 16`, lowercase letters.""",
        "starter": "def partition(s):\n    pass\n",
        "solution": """def partition(s):
    n = len(s)
    pal = [[False] * n for _ in range(n)]
    for i in range(n - 1, -1, -1):
        for j in range(i, n):
            pal[i][j] = s[i] == s[j] and (j - i < 2 or pal[i + 1][j - 1])
    res, path = [], []

    def bt(i):
        if i == n:
            res.append(path[:])
            return
        for j in range(i, n):
            if pal[i][j]:
                path.append(s[i:j + 1])
                bt(j + 1)
                path.pop()

    bt(0)
    return res
""",
        "tests": [
            {"call": 'partition("aab")', "expect": '[["a", "a", "b"], ["aa", "b"]]', "unordered": True},
            {"call": 'partition("a")', "expect": '[["a"]]', "unordered": True},
            {"call": 'partition("aaa")', "expect": '[["a", "a", "a"], ["a", "aa"], ["aa", "a"], ["aaa"]]', "unordered": True, "hidden": True},
            {"call": 'partition("abba")', "expect": '[["a", "b", "b", "a"], ["a", "bb", "a"], ["abba"]]', "unordered": True, "hidden": True},
            {"call": 'partition("abcd")', "expect": '[["a", "b", "c", "d"]]', "unordered": True, "hidden": True},
            {"call": 'len(partition("a" * 12))', "expect": "2048", "hidden": True},
        ],
        "hints": ["Precompute pal[i][j] for every substring in O(n^2).",
                  "Backtrack: from position i, try every end j where s[i..j] is a palindrome."],
        "answer": r"""**Approach.** Precompute `pal[i][j] = s[i]==s[j] and (j-i<2 or pal[i+1][j-1])`, filling `i` from right to left. Backtrack from position `i`: for each `j >= i` with `pal[i][j]`, push `s[i:j+1]`, recurse at `j+1`, pop.

**Complexity.** Worst case `"aaa…a"` has $2^{n-1}$ partitions: $O(n\,2^n)$ time including copying, $O(n^2)$ for the table.

**Pitfall.** Re-checking each piece with `t == t[::-1]` inside the recursion adds an $O(n)$ factor per check (fine at $n=16$, but the table is the expected answer). The follow-up "minimum cuts" (LC 132) must be a DP, `cuts[j] = min(cuts[i-1] + 1)` over palindromic `s[i..j]`, not enumeration.""",
        "links": [{"label": "LeetCode 131", "url": "https://leetcode.com/problems/palindrome-partitioning/"}],
    },

    # ------------------------------------------------------------------ Graphs: BFS/DFS
    {
        "id": "dsa-b-number-of-islands",
        "type": "code",
        "track": "dsa",
        "concept": "Graphs: BFS/DFS",
        "title": "Number of islands",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `num_islands(grid: List[str]) -> int`.

`grid` is a list of equal-length strings of `'1'` (land) and `'0'` (water). An island is a maximal group of land cells connected horizontally or vertically. Return the number of islands.

**Example**
```
num_islands(["11000",
             "11000",
             "00100",
             "00011"])  ->  3
```

**Constraints:** `1 <= rows, cols <= 300`.""",
        "starter": "def num_islands(grid):\n    pass\n",
        "solution": """def num_islands(grid):
    R, C = len(grid), len(grid[0])
    seen = [[False] * C for _ in range(R)]
    count = 0
    for r in range(R):
        for c in range(C):
            if grid[r][c] == '1' and not seen[r][c]:
                count += 1
                seen[r][c] = True
                stack = [(r, c)]
                while stack:
                    x, y = stack.pop()
                    for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                        if 0 <= nx < R and 0 <= ny < C and grid[nx][ny] == '1' and not seen[nx][ny]:
                            seen[nx][ny] = True
                            stack.append((nx, ny))
    return count
""",
        "tests": [
            {"call": 'num_islands(["11110", "11010", "11000", "00000"])', "expect": "1"},
            {"call": 'num_islands(["11000", "11000", "00100", "00011"])', "expect": "3"},
            {"call": 'num_islands(["0"])', "expect": "0", "hidden": True},
            {"call": 'num_islands(["101", "010", "101"])', "expect": "5", "hidden": True},
            {"call": 'num_islands(["111", "101", "111"])', "expect": "1", "hidden": True},
            {"call": 'num_islands(["1" * 300] * 300)', "expect": "1", "hidden": True},
        ],
        "hints": ["Each unvisited land cell you meet starts a new island; flood-fill it.",
                  "A 300x300 all-land grid will overflow Python's recursion limit with recursive DFS."],
        "answer": r"""**Approach.** Scan all cells; every unvisited `'1'` starts a new island: increment the count and flood-fill its component with BFS or an explicit-stack DFS, marking cells visited **when pushed**. Union-find over land cells works too and extends to the online version (islands added one at a time, LC 305).

**Complexity.** $O(RC)$ time and $O(RC)$ space for the visited marks (or mutate a copy of the grid).

**Pitfall.** Recursive DFS on a $300\times300$ all-land grid recurses ~$9\cdot10^4$ deep and raises `RecursionError` in Python; use a stack/deque. Marking on pop instead of push lets a cell be pushed up to 4 times.""",
        "links": [{"label": "LeetCode 200", "url": "https://leetcode.com/problems/number-of-islands/"}],
    },
    {
        "id": "dsa-b-rotting-oranges",
        "type": "code",
        "track": "dsa",
        "concept": "Graphs: BFS/DFS",
        "title": "Rotting oranges (multi-source BFS)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `oranges_rotting(grid: List[List[int]]) -> int`.

Each cell is `0` (empty), `1` (fresh orange) or `2` (rotten orange). Every minute, each fresh orange 4-adjacent to a rotten one becomes rotten. Return the minimum number of minutes until no fresh orange remains, or `-1` if some fresh orange never rots.

**Example**
```
oranges_rotting([[2, 1, 1],
                 [1, 1, 0],
                 [0, 1, 1]])  ->  4
```

**Constraints:** `1 <= rows, cols <= 10`.""",
        "starter": "def oranges_rotting(grid):\n    pass\n",
        "solution": """def oranges_rotting(grid):
    R, C = len(grid), len(grid[0])
    g = [row[:] for row in grid]
    q = deque()
    fresh = 0
    for r in range(R):
        for c in range(C):
            if g[r][c] == 2:
                q.append((r, c))
            elif g[r][c] == 1:
                fresh += 1
    minutes = 0
    while q and fresh:
        for _ in range(len(q)):
            r, c = q.popleft()
            for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= nr < R and 0 <= nc < C and g[nr][nc] == 1:
                    g[nr][nc] = 2
                    fresh -= 1
                    q.append((nr, nc))
        minutes += 1
    return minutes if fresh == 0 else -1
""",
        "tests": [
            {"call": "oranges_rotting([[2, 1, 1], [1, 1, 0], [0, 1, 1]])", "expect": "4"},
            {"call": "oranges_rotting([[2, 1, 1], [0, 1, 1], [1, 0, 1]])", "expect": "-1"},
            {"call": "oranges_rotting([[0, 2]])", "expect": "0"},
            {"call": "oranges_rotting([[0]])", "expect": "0", "hidden": True},
            {"call": "oranges_rotting([[1]])", "expect": "-1", "hidden": True},
            {"call": "oranges_rotting([[2, 1, 1, 1, 1]])", "expect": "4", "hidden": True},
            {"call": "oranges_rotting([[2, 1, 1, 1, 2]])", "expect": "2", "hidden": True},
        ],
        "hints": ["Start a single BFS from all rotten oranges at once.",
                  "Process the queue level by level; one level = one minute."],
        "answer": r"""**Approach.** Multi-source BFS: enqueue every rotten orange at time 0 and count fresh ones. Process level by level; each level that rots something is one minute. Stop when the queue is empty or nothing fresh remains; return `minutes` if `fresh == 0`, else `-1`.

**Complexity.** $O(RC)$ time and space.

**Pitfalls.** A separate BFS from each rotten orange is $O((RC)^2)$ and needs a per-cell min; counting the final empty level adds a spurious minute (loop on `while q and fresh`); a grid with no fresh oranges must return 0 even when there are no rotten ones.""",
        "links": [{"label": "LeetCode 994", "url": "https://leetcode.com/problems/rotting-oranges/"}],
    },
    {
        "id": "dsa-b-pacific-atlantic",
        "type": "code",
        "track": "dsa",
        "concept": "Graphs: BFS/DFS",
        "title": "Pacific-Atlantic water flow",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `pacific_atlantic(heights: List[List[int]]) -> List[List[int]]`.

The Pacific touches the top and left edges of the height map, the Atlantic the bottom and right edges. Rain on a cell flows to a 4-neighbour whose height is **less than or equal** to the current one, and from border cells into the adjacent ocean. Return all cells `[r, c]` from which water can reach **both** oceans, in any order.

**Example**
```
pacific_atlantic([[1, 2, 2, 3, 5],
                  [3, 2, 3, 4, 4],
                  [2, 4, 5, 3, 1],
                  [6, 7, 1, 4, 5],
                  [5, 1, 1, 2, 4]])
->  [[0, 4], [1, 3], [1, 4], [2, 2], [3, 0], [3, 1], [4, 0]]
```

**Constraints:** `1 <= rows, cols <= 200`, `0 <= heights[r][c] <= 10^5`.""",
        "starter": "def pacific_atlantic(heights):\n    pass\n",
        "solution": """def pacific_atlantic(heights):
    R, C = len(heights), len(heights[0])

    def reach(starts):
        seen = set(starts)
        stack = list(seen)
        while stack:
            r, c = stack.pop()
            for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if (0 <= nr < R and 0 <= nc < C and (nr, nc) not in seen
                        and heights[nr][nc] >= heights[r][c]):
                    seen.add((nr, nc))
                    stack.append((nr, nc))
        return seen

    pac = reach([(0, c) for c in range(C)] + [(r, 0) for r in range(R)])
    atl = reach([(R - 1, c) for c in range(C)] + [(r, C - 1) for r in range(R)])
    return [[r, c] for r, c in sorted(pac & atl)]
""",
        "tests": [
            {"call": "pacific_atlantic([[1,2,2,3,5],[3,2,3,4,4],[2,4,5,3,1],[6,7,1,4,5],[5,1,1,2,4]])", "expect": "[[0,4],[1,3],[1,4],[2,2],[3,0],[3,1],[4,0]]", "unordered": True},
            {"call": "pacific_atlantic([[1]])", "expect": "[[0, 0]]", "unordered": True},
            {"call": "pacific_atlantic([[1, 1], [1, 1]])", "expect": "[[0,0],[0,1],[1,0],[1,1]]", "unordered": True, "hidden": True},
            {"call": "pacific_atlantic([[3, 2, 1]])", "expect": "[[0,0],[0,1],[0,2]]", "unordered": True, "hidden": True},
            {"call": "pacific_atlantic([[(r * 7 + c * 13) % 10 for c in range(6)] for r in range(6)])", "expect": "[[0, 5], [1, 4], [3, 2], [4, 0], [5, 0], [5, 1]]", "unordered": True, "hidden": True},
        ],
        "hints": ["Instead of asking where water from each cell goes, ask which cells each ocean can reach going uphill.",
                  "Two searches (one per ocean) and an intersection."],
        "answer": r"""**Approach.** Reverse the flow. Search (BFS/DFS) from all Pacific border cells, moving to neighbours with height **≥** the current cell; this marks every cell that can drain into the Pacific. Repeat from the Atlantic border. Answer = intersection of the two visited sets.

**Complexity.** $O(RC)$ time and space (each cell visited at most twice).

**Pitfall.** Launching a search from every cell toward the oceans is $O((RC)^2)$. Using `>` instead of `>=` drops plateaus (equal heights let water flow). With a recursive DFS, a $200\times200$ monotone ramp overflows Python's recursion limit.""",
        "links": [{"label": "LeetCode 417", "url": "https://leetcode.com/problems/pacific-atlantic-water-flow/"}],
    },
    {
        "id": "dsa-b-word-ladder",
        "type": "code",
        "track": "dsa",
        "concept": "Graphs: BFS/DFS",
        "title": "Word ladder length",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Implement `ladder_length(begin_word: str, end_word: str, word_list: List[str]) -> int`.

A transformation sequence starts at `begin_word` and ends at `end_word`; consecutive words differ in exactly one letter, and every word after the first must be in `word_list` (`begin_word` need not be). Return the **number of words** in the shortest such sequence, or `0` if none exists.

**Example**
```
ladder_length("hit", "cog", ["hot", "dot", "dog", "lot", "log", "cog"])  ->  5
# hit -> hot -> dot -> dog -> cog
```

**Constraints:** `1 <= len(begin_word) <= 10`, all words have the same length and are lowercase, `1 <= len(word_list) <= 5000`, `begin_word != end_word`, words in `word_list` are distinct.""",
        "starter": "def ladder_length(begin_word, end_word, word_list):\n    pass\n",
        "solution": """def ladder_length(begin_word, end_word, word_list):
    words = set(word_list)
    if end_word not in words:
        return 0
    L = len(begin_word)
    buckets = defaultdict(list)            # pattern like 'h*t' -> words matching it
    for w in words | {begin_word}:
        for i in range(L):
            buckets[w[:i] + '*' + w[i + 1:]].append(w)
    dist = {begin_word: 1}
    q = deque([begin_word])
    while q:
        w = q.popleft()
        if w == end_word:
            return dist[w]
        for i in range(L):
            key = w[:i] + '*' + w[i + 1:]
            for nxt in buckets[key]:
                if nxt not in dist:
                    dist[nxt] = dist[w] + 1
                    q.append(nxt)
            buckets[key] = []              # each bucket only needs expanding once
    return 0
""",
        "tests": [
            {"call": 'ladder_length("hit", "cog", ["hot", "dot", "dog", "lot", "log", "cog"])', "expect": "5"},
            {"call": 'ladder_length("hit", "cog", ["hot", "dot", "dog", "lot", "log"])', "expect": "0"},
            {"call": 'ladder_length("a", "c", ["a", "b", "c"])', "expect": "2", "hidden": True},
            {"call": 'ladder_length("hot", "dog", ["hot", "dog"])', "expect": "0", "hidden": True},
            {"call": 'ladder_length("hot", "dog", ["hot", "dot", "dog"])', "expect": "3", "hidden": True},
            {"call": 'ladder_length("red", "tax", ["ted", "tex", "red", "tax", "tad", "den", "rex", "pee"])', "expect": "4", "hidden": True},
        ],
        "hints": ["Shortest path in an unweighted graph -> BFS.",
                  "Do not compare all pairs: generate neighbours by changing one position (or bucket words by patterns like 'h*t')."],
        "answer": r"""**Approach.** BFS over words; edges join words differing in one position. Generate neighbours either by trying all 26 letters at each position and checking the set, or by bucketing words under wildcard patterns (`h*t`). Return the BFS depth counted in words. Bidirectional BFS (always expand the smaller frontier) cuts the explored set dramatically on large dictionaries.

**Complexity.** $O(N L^2)$ time for $N$ words of length $L$ (each of $L$ patterns costs $O(L)$ to build/hash), $O(N L^2)$ space for buckets.

**Pitfalls.** Comparing every pair of words is $O(N^2 L)$; marking visited on dequeue instead of enqueue blows up the queue; the answer counts **words**, not edges (`a -> c` is 2); `end_word` absent from the list means 0. Listing all shortest ladders (Word Ladder II) needs BFS layers with parent sets, then DFS to reconstruct.""",
        "links": [{"label": "LeetCode 127", "url": "https://leetcode.com/problems/word-ladder/"}],
    },
    {
        "id": "dsa-b-clone-graph",
        "type": "code",
        "track": "dsa",
        "concept": "Graphs: BFS/DFS",
        "title": "Deep-copy an undirected graph",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `clone_graph(node: Optional[Node]) -> Optional[Node]` returning a **deep copy** of the connected undirected graph that contains `node`.

`Node` is predefined:
```python
class Node:
    def __init__(self, val=0, neighbors=None):
        self.val = val
        self.neighbors = neighbors if neighbors is not None else []
```
Values are unique, `1..n`. Return the copy of the given node; no node of the copy may be an object from the original graph. `None` input returns `None`.

The tests build a graph from an adjacency list (`adj[i]` = neighbour values of node `i+1`), call your function on node 1, check that the copy shares no objects with the original, and convert it back to an adjacency list (helper `_clone_roundtrip`).

**Example**
```
adjacency [[2, 4], [1, 3], [2, 4], [1, 3]]   (a 4-cycle)
clone -> same adjacency, all-new Node objects
```

**Constraints:** `0 <= n <= 100`, no self-loops or repeated edges, the graph is connected.""",
        "setup": _CLONE_SETUP,
        "starter": "def clone_graph(node):\n    pass\n",
        "solution": """def clone_graph(node):
    if node is None:
        return None
    copies = {node: Node(node.val)}
    stack = [node]
    while stack:
        cur = stack.pop()
        for nb in cur.neighbors:
            if nb not in copies:
                copies[nb] = Node(nb.val)
                stack.append(nb)
            copies[cur].neighbors.append(copies[nb])
    return copies[node]
""",
        "tests": [
            {"call": "_clone_roundtrip([[2, 4], [1, 3], [2, 4], [1, 3]])", "expect": "[[2, 4], [1, 3], [2, 4], [1, 3]]"},
            {"call": "_clone_roundtrip([[]])", "expect": "[[]]"},
            {"call": "_clone_roundtrip([])", "expect": "[]", "hidden": True},
            {"call": "_clone_roundtrip([[2], [1]])", "expect": "[[2], [1]]", "hidden": True},
            {"call": "_clone_roundtrip([[2, 3, 4], [1, 3], [1, 2, 4], [1, 3, 5], [4]])", "expect": "[[2, 3, 4], [1, 3], [1, 2, 4], [1, 3, 5], [4]]", "hidden": True},
        ],
        "hints": ["Keep a dict from original node to its copy.",
                  "Create a node's copy the first time you see it; that dict doubles as the visited set."],
        "answer": r"""**Approach.** Hash map `original -> copy`. BFS/DFS from the start node: the first time a node is seen, create its copy and enqueue it; for every edge `cur -> nb`, append `copies[nb]` to `copies[cur].neighbors`. The map is also the visited set, which is what stops cycles.

**Complexity.** $O(V + E)$ time, $O(V)$ extra space.

**Pitfalls.** Without the map, cycles recurse forever or a node gets copied more than once; wiring copies to the *original* neighbours produces a shallow copy (the tests catch shared objects). Same pattern: copy a linked list with random pointers.""",
        "links": [{"label": "LeetCode 133", "url": "https://leetcode.com/problems/clone-graph/"}],
    },
    {
        "id": "dsa-b-is-bipartite",
        "type": "code",
        "track": "dsa",
        "concept": "Graphs: BFS/DFS",
        "title": "Is the graph bipartite?",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `is_bipartite(graph: List[List[int]]) -> bool`.

`graph[u]` lists the neighbours of node `u` (nodes `0..n-1`, undirected: `v in graph[u]` iff `u in graph[v]`). The graph may be **disconnected**. Return `True` iff the nodes can be split into two sets with every edge going between the sets.

**Example**
```
is_bipartite([[1, 3], [0, 2], [1, 3], [0, 2]])        ->  True   (4-cycle)
is_bipartite([[1, 2, 3], [0, 2], [0, 1, 3], [0, 2]])  ->  False  (triangle 0-1-2)
```

**Constraints:** `1 <= n <= 100`, no self-loops or parallel edges.""",
        "starter": "def is_bipartite(graph):\n    pass\n",
        "solution": """def is_bipartite(graph):
    n = len(graph)
    color = [-1] * n
    for s in range(n):
        if color[s] != -1:
            continue
        color[s] = 0
        stack = [s]
        while stack:
            u = stack.pop()
            for v in graph[u]:
                if color[v] == -1:
                    color[v] = color[u] ^ 1
                    stack.append(v)
                elif color[v] == color[u]:
                    return False
    return True
""",
        "tests": [
            {"call": "is_bipartite([[1, 3], [0, 2], [1, 3], [0, 2]])", "expect": "True"},
            {"call": "is_bipartite([[1, 2, 3], [0, 2], [0, 1, 3], [0, 2]])", "expect": "False"},
            {"call": "is_bipartite([[]])", "expect": "True", "hidden": True},
            {"call": "is_bipartite([[1], [0], [3, 4], [2, 4], [2, 3]])", "expect": "False", "hidden": True},
            {"call": "is_bipartite([[1, 4], [0, 2], [1, 3], [2, 4], [3, 0]])", "expect": "False", "hidden": True},
            {"call": "is_bipartite([[1], [0], [3], [2], []])", "expect": "True", "hidden": True},
        ],
        "hints": ["Try to 2-colour: a neighbour must get the opposite colour.",
                  "Start a new search from every uncoloured node, not just node 0."],
        "answer": r"""**Approach.** Two-colour each connected component with BFS/DFS: an uncoloured neighbour gets the opposite colour; a neighbour with the *same* colour means an odd cycle, so return `False`. Bipartite $\iff$ no odd cycle. Union-find alternative: for each `u`, union all of `graph[u]` together and fail if `u` ends up in their set.

**Complexity.** $O(V + E)$ time, $O(V)$ space.

**Pitfall.** Starting only from node 0: the graph may be disconnected and the odd cycle may sit in another component (hidden test). Directed-graph or "possible bipartition" variants (LC 886) need the edge list turned into an undirected adjacency first.""",
        "links": [{"label": "LeetCode 785", "url": "https://leetcode.com/problems/is-graph-bipartite/"}],
    },

    # ------------------------------------------------------------------ Graphs: topological sort
    {
        "id": "dsa-b-course-schedule-ii",
        "type": "code",
        "track": "dsa",
        "concept": "Graphs: topological sort",
        "title": "Course schedule II (produce an order)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `find_order(num_courses: int, prerequisites: List[List[int]]) -> List[int]`.

Same input as Course Schedule: `[a, b]` means `b` before `a`. Return **any** ordering of all courses `0..num_courses-1` that respects every prerequisite, or `[]` if impossible. The tests validate your order (`_valid_order`), so any valid topological order passes.

**Example**
```
find_order(4, [[1, 0], [2, 0], [3, 1], [3, 2]])  ->  [0, 1, 2, 3]   (or [0, 2, 1, 3])
find_order(2, [[0, 1], [1, 0]])                  ->  []
```

**Constraints:** `1 <= num_courses <= 2000`, `0 <= len(prerequisites) <= num_courses * (num_courses - 1)`, pairs distinct, `a != b`.""",
        "setup": _TOPO_SETUP,
        "starter": "def find_order(num_courses, prerequisites):\n    pass\n",
        "solution": """def find_order(num_courses, prerequisites):
    adj = [[] for _ in range(num_courses)]
    indeg = [0] * num_courses
    for a, b in prerequisites:
        adj[b].append(a)
        indeg[a] += 1
    q = deque(i for i in range(num_courses) if indeg[i] == 0)
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return order if len(order) == num_courses else []
""",
        "tests": [
            {"call": "find_order(2, [[1, 0]])", "expect": "[0, 1]"},
            {"call": "find_order(4, [[1, 0], [2, 0], [3, 1], [3, 2]])", "check": "_valid_order(4, [[1, 0], [2, 0], [3, 1], [3, 2]], out)"},
            {"call": "find_order(1, [])", "expect": "[0]"},
            {"call": "find_order(3, [[0, 1], [1, 2], [2, 0]])", "expect": "[]", "hidden": True},
            {"call": "find_order(6, [[1, 0], [4, 3], [5, 4], [2, 5]])", "check": "_valid_order(6, [[1, 0], [4, 3], [5, 4], [2, 5]], out)", "hidden": True},
            {"call": "find_order(5, [[1, 0], [2, 1], [3, 2], [4, 3], [2, 4]])", "expect": "[]", "hidden": True},
            {"call": "find_order(2000, [[i, i + 1] for i in range(1999)])", "check": "_valid_order(2000, [[i, i + 1] for i in range(1999)], out)", "hidden": True},
        ],
        "hints": ["Kahn's algorithm: the pop order is a topological order.",
                  "If fewer than n courses are popped there is a cycle.",
                  "Hidden tests include a 2000-course chain: recursive DFS needs an explicit stack or Kahn."],
        "answer": r"""**Approach.** Kahn's algorithm, recording the pop order; if fewer than $n$ courses are popped, a cycle exists, so return `[]`. DFS alternative: append each node at post-order finish, then reverse; detect cycles with the on-stack colour.

**Complexity.** $O(V + E)$ time and space.

**Pitfalls.** Returning a partial order when a cycle exists; dropping isolated courses (they have no edges but must still appear); DFS post-order without the final reverse gives the order backwards. A two-state visited flag in DFS reports a diamond (A→B, A→C, B→D, C→D) as a cycle: use three colours (unvisited / on stack / done). Plain cycle detection (Course Schedule I) is this algorithm with a boolean answer: all $n$ courses popped. For a unique/lexicographically smallest order use a min-heap instead of a FIFO queue; the order is unique iff the queue never holds more than one node.""",
        "links": [{"label": "LeetCode 210", "url": "https://leetcode.com/problems/course-schedule-ii/"}],
    },
    {
        "id": "dsa-b-alien-dictionary",
        "type": "code",
        "track": "dsa",
        "concept": "Graphs: topological sort",
        "title": "Alien dictionary",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Implement `alien_order(words: List[str]) -> str`.

`words` is claimed to be sorted lexicographically under an unknown ordering of the lowercase letters (standard lexicographic rules: compare at the first differing position; a proper prefix comes before the longer word). Return a string containing **every letter that appears in `words` exactly once**, in an order consistent with the list. If no order is consistent (contradiction, or a word followed by its own proper prefix), return `""`. If several orders work, return any (the tests validate your order with `_valid_alien`).

**Example**
```
alien_order(["wrt", "wrf", "er", "ett", "rftt"])  ->  "wertf"
alien_order(["z", "x", "z"])                       ->  ""
```

**Constraints:** `1 <= len(words) <= 100`, `1 <= len(words[i]) <= 100`.""",
        "setup": _ALIEN_SETUP,
        "starter": "def alien_order(words):\n    pass\n",
        "solution": """def alien_order(words):
    letters = sorted(set(''.join(words)))
    adj = {c: set() for c in letters}
    indeg = {c: 0 for c in letters}
    for w1, w2 in zip(words, words[1:]):
        for a, b in zip(w1, w2):
            if a != b:
                if b not in adj[a]:
                    adj[a].add(b)
                    indeg[b] += 1
                break                         # only the first difference matters
        else:
            if len(w1) > len(w2):             # "abc" before "ab"
                return ""
    q = deque(c for c in letters if indeg[c] == 0)
    out = []
    while q:
        c = q.popleft()
        out.append(c)
        for d in sorted(adj[c]):
            indeg[d] -= 1
            if indeg[d] == 0:
                q.append(d)
    return ''.join(out) if len(out) == len(letters) else ""
""",
        "tests": [
            {"call": 'alien_order(["wrt", "wrf", "er", "ett", "rftt"])', "expect": '"wertf"'},
            {"call": 'alien_order(["z", "x"])', "expect": '"zx"'},
            {"call": 'alien_order(["z", "x", "z"])', "expect": '""'},
            {"call": 'alien_order(["abc", "ab"])', "expect": '""', "hidden": True},
            {"call": 'alien_order(["z", "z"])', "expect": '"z"', "hidden": True},
            {"call": 'alien_order(["ab", "adc"])', "check": '_valid_alien(["ab", "adc"], out)', "hidden": True},
            {"call": 'alien_order(["ac", "ab", "zc", "zb"])', "check": '_valid_alien(["ac", "ab", "zc", "zb"], out)', "hidden": True},
            {"call": 'alien_order(["baa", "abcd", "abca", "cab", "cad"])', "check": '_valid_alien(["baa", "abcd", "abca", "cab", "cad"], out)', "hidden": True},
        ],
        "hints": ["Each adjacent pair of words gives at most one constraint: their first differing letters.",
                  "Then topologically sort the letters; remember letters with no constraints."],
        "answer": r"""**Approach.** Build a graph on the letters that appear. For each **adjacent** pair, the first differing position gives an edge `c1 -> c2`; if there is no difference and the first word is longer, the input is invalid. Topologically sort with Kahn's algorithm over all letters; if not every letter is output, there is a cycle, so return `""`.

**Complexity.** $O(C)$ to scan the total number of characters $C$, plus $O(U + E)$ for the sort with $U \le 26$ letters, $E \le 26^2$ edges.

**Pitfalls.** Using letters after the first mismatch (they carry no information); comparing non-adjacent pairs (redundant, by transitivity); forgetting letters that appear in no constraint; missing the prefix case (`["abc", "ab"]`); adding duplicate edges without deduping inflates indegrees so the sort wrongly reports a cycle.""",
        "links": [{"label": "LeetCode 269 (premium)", "url": "https://leetcode.com/problems/alien-dictionary/"}],
    },

    # ------------------------------------------------------------------ Graphs: shortest paths
    {
        "id": "dsa-b-network-delay-time",
        "type": "code",
        "track": "dsa",
        "concept": "Graphs: shortest paths",
        "title": "Network delay time (Dijkstra)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `network_delay_time(times: List[List[int]], n: int, k: int) -> int`.

Nodes are `1..n`. `times[i] = [u, v, w]` is a directed edge `u -> v` taking `w >= 0` time. A signal is sent from node `k`. Return the time until **all** nodes have received it, or `-1` if some node is unreachable.

**Example**
```
network_delay_time([[2, 1, 1], [2, 3, 1], [3, 4, 1]], 4, 2)  ->  2
```

**Constraints:** `1 <= n <= 100`, `0 <= len(times) <= 6000`, `0 <= w <= 100`, no duplicate `(u, v)` pairs.""",
        "starter": "def network_delay_time(times, n, k):\n    pass\n",
        "solution": """def network_delay_time(times, n, k):
    adj = [[] for _ in range(n + 1)]
    for u, v, w in times:
        adj[u].append((v, w))
    dist = {}
    pq = [(0, k)]
    while pq:
        d, u = heapq.heappop(pq)
        if u in dist:                 # stale entry
            continue
        dist[u] = d
        for v, w in adj[u]:
            if v not in dist:
                heapq.heappush(pq, (d + w, v))
    return max(dist.values()) if len(dist) == n else -1
""",
        "tests": [
            {"call": "network_delay_time([[2, 1, 1], [2, 3, 1], [3, 4, 1]], 4, 2)", "expect": "2"},
            {"call": "network_delay_time([[1, 2, 1]], 2, 1)", "expect": "1"},
            {"call": "network_delay_time([[1, 2, 1]], 2, 2)", "expect": "-1"},
            {"call": "network_delay_time([], 1, 1)", "expect": "0", "hidden": True},
            {"call": "network_delay_time([[1, 2, 1], [2, 3, 2], [1, 3, 4]], 3, 1)", "expect": "3", "hidden": True},
            {"call": "network_delay_time([[1, 2, 5], [1, 3, 1], [3, 2, 1], [2, 4, 1]], 4, 1)", "expect": "3", "hidden": True},
            {"call": "network_delay_time([[i, i + 1, 1] for i in range(1, 99)] + [[1, 100, 200], [99, 100, 1]], 100, 1)", "expect": "99", "hidden": True},
        ],
        "hints": ["Single-source shortest paths with non-negative weights.",
                  "The answer is the largest shortest-path distance."],
        "answer": r"""**Approach.** Dijkstra from `k` with a binary heap and lazy deletion (skip a popped node that is already finalized). The answer is the **max** of the shortest distances; if fewer than $n$ nodes are finalized, return `-1`.

**Complexity.** $O(E \log V)$ time, $O(V + E)$ space. With $n \le 100$, Bellman-Ford ($O(VE)$) or Floyd-Warshall ($O(V^3)$) also pass and are worth naming as baselines.

**Pitfalls.** Plain BFS ignores weights; not skipping stale heap entries re-relaxes edges (still correct but slower); returning the sum of distances or the distance to node `n`. Dijkstra is invalid with negative edges (use Bellman-Ford / SPFA).""",
        "links": [{"label": "LeetCode 743", "url": "https://leetcode.com/problems/network-delay-time/"}],
    },
    {
        "id": "dsa-b-cheapest-flights-k-stops",
        "type": "code",
        "track": "dsa",
        "concept": "Graphs: shortest paths",
        "title": "Cheapest flights within K stops",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `find_cheapest_price(n: int, flights: List[List[int]], src: int, dst: int, k: int) -> int`.

Cities are `0..n-1`; `flights[i] = [u, v, price]` is a directed flight. Return the cheapest total price from `src` to `dst` using **at most `k` intermediate stops** (i.e. at most `k + 1` flights), or `-1` if no such route exists.

**Example**
```
find_cheapest_price(4, [[0,1,100],[1,2,100],[2,0,100],[1,3,600],[2,3,200]], 0, 3, 1)  ->  700
# 0 -> 1 -> 3 costs 700; 0 -> 1 -> 2 -> 3 costs 400 but uses 2 stops
```

**Constraints:** `1 <= n <= 100`, `0 <= len(flights) <= n(n-1)/2`, `1 <= price <= 10^4`, no duplicate flights, `src != dst`, `0 <= k < n`.""",
        "starter": "def find_cheapest_price(n, flights, src, dst, k):\n    pass\n",
        "solution": """def find_cheapest_price(n, flights, src, dst, k):
    INF = float('inf')
    dist = [INF] * n
    dist[src] = 0
    for _ in range(k + 1):              # round i: paths with at most i+1 edges
        nd = dist[:]                    # relax from a snapshot
        for u, v, w in flights:
            if dist[u] + w < nd[v]:
                nd[v] = dist[u] + w
        dist = nd
    return -1 if dist[dst] == INF else dist[dst]
""",
        "tests": [
            {"call": "find_cheapest_price(4, [[0,1,100],[1,2,100],[2,0,100],[1,3,600],[2,3,200]], 0, 3, 1)", "expect": "700"},
            {"call": "find_cheapest_price(3, [[0,1,100],[1,2,100],[0,2,500]], 0, 2, 1)", "expect": "200"},
            {"call": "find_cheapest_price(3, [[0,1,100],[1,2,100],[0,2,500]], 0, 2, 0)", "expect": "500", "hidden": True},
            {"call": "find_cheapest_price(4, [[0,1,1],[0,2,5],[1,2,1],[2,3,1]], 0, 3, 1)", "expect": "6", "hidden": True},
            {"call": "find_cheapest_price(3, [[0,1,2],[1,0,3]], 0, 2, 2)", "expect": "-1", "hidden": True},
            {"call": "find_cheapest_price(5, [[0,1,1],[1,2,1],[2,3,1],[3,4,1],[0,4,10]], 0, 4, 2)", "expect": "10", "hidden": True},
        ],
        "hints": ["Bound the number of edges, not just the cost: k stops = k+1 flights.",
                  "Bellman-Ford with exactly k+1 rounds, each relaxing from the previous round's distances."],
        "answer": r"""**Approach.** Bellman-Ford truncated to $k+1$ rounds: after round $i$, `dist[v]` is the cheapest cost using at most $i$ edges. Each round relaxes every flight from a **snapshot** of the previous round. Alternative: Dijkstra/BFS on state `(city, flights_used)` keyed by cost, pruning states beyond $k+1$ edges (or keeping, per city, the fewest stops seen so far).

**Complexity.** $O(k \cdot E)$ time, $O(n)$ space.

**Pitfalls.** Relaxing in place lets one round chain several edges and silently exceed the stop limit (hidden test with `k = 0`). Plain Dijkstra with a per-city visited set is wrong: the cheapest path to an intermediate city may use too many stops and block a pricier path with fewer stops (`0->1->2->3` vs `0->2->3`).""",
        "links": [{"label": "LeetCode 787", "url": "https://leetcode.com/problems/cheapest-flights-within-k-stops/"}],
    },
    {
        "id": "dsa-b-swim-in-rising-water",
        "type": "code",
        "track": "dsa",
        "concept": "Graphs: shortest paths",
        "title": "Swim in rising water",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Implement `swim_in_water(grid: List[List[int]]) -> int`.

`grid` is `n x n` and contains each of `0..n^2-1` exactly once (cell elevations). At time `t` the water level is `t`, and you can swim between 4-adjacent cells if **both** elevations are `<= t` (swimming itself is instant). Starting at the top-left, return the minimum time at which you can reach the bottom-right.

**Example**
```
swim_in_water([[0, 2],
               [1, 3]])  ->  3      # the target itself has elevation 3
```

**Constraints:** `1 <= n <= 50`.""",
        "starter": "def swim_in_water(grid):\n    pass\n",
        "solution": """def swim_in_water(grid):
    n = len(grid)
    seen = [[False] * n for _ in range(n)]
    seen[0][0] = True
    pq = [(grid[0][0], 0, 0)]
    while pq:
        t, r, c = heapq.heappop(pq)
        if r == n - 1 and c == n - 1:
            return t
        for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= nr < n and 0 <= nc < n and not seen[nr][nc]:
                seen[nr][nc] = True
                heapq.heappush(pq, (max(t, grid[nr][nc]), nr, nc))
    return -1
""",
        "tests": [
            {"call": "swim_in_water([[0, 2], [1, 3]])", "expect": "3"},
            {"call": "swim_in_water([[0,1,2,3,4],[24,23,22,21,5],[12,13,14,15,16],[11,17,18,19,20],[10,9,8,7,6]])", "expect": "16"},
            {"call": "swim_in_water([[0]])", "expect": "0", "hidden": True},
            {"call": "swim_in_water([[3, 2], [0, 1]])", "expect": "3", "hidden": True},
            {"call": "swim_in_water([[(r * 6 + c) * 5 % 36 for c in range(6)] for r in range(6)])", "expect": "31", "hidden": True},
        ],
        "hints": ["The answer is the minimum, over all paths, of the maximum elevation on the path.",
                  "Grow a region from (0,0) with a min-heap, always absorbing the lowest bordering cell."],
        "answer": r"""**Approach.** The answer is $\min_{\text{paths}} \max_{\text{cells on path}} \text{elev}$ (a node-weighted bottleneck path). Grow a region from `(0,0)` with a min-heap keyed by `max(t, grid[nr][nc])`; the first time the target is popped, its key is the answer. Because the cost of entering a cell depends only on that cell and pop keys are non-decreasing, marking cells on push is safe. Alternatives: binary search $t$ + BFS ($O(n^2 \log n)$), or union-find adding cells in increasing elevation (elevations are a permutation, so index cells by value) until the corners connect.

**Complexity.** $O(n^2 \log n)$ time, $O(n^2)$ space.

**Pitfalls.** Starting at time 0 instead of `grid[0][0]` (the start cell's own elevation counts); right/down-only DP; treating it as a sum-of-weights shortest path.

**Edge-weighted twin (Path With Minimum Effort, LC 1631).** Same Dijkstra with key `max(e, |Δh|)` on edges. Since the minimax path between two nodes lies in a minimum spanning tree, Kruskal (add edges by increasing $|Δh|$ until the corners connect) also gives the answer.""",
        "links": [{"label": "LeetCode 778", "url": "https://leetcode.com/problems/swim-in-rising-water/"}],
    },

    # ------------------------------------------------------------------ Graphs: union-find & MST
    {
        "id": "dsa-b-redundant-connection",
        "type": "code",
        "track": "dsa",
        "concept": "Graphs: union-find & MST",
        "title": "Redundant connection",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `find_redundant_connection(edges: List[List[int]]) -> List[int]`.

The input is a tree on nodes `1..n` with **one extra undirected edge** added, given as an edge list of length `n`. Return an edge whose removal leaves a tree; if several edges qualify, return the one that appears **last** in `edges`.

**Example**
```
find_redundant_connection([[1, 2], [1, 3], [2, 3]])  ->  [2, 3]
```

**Constraints:** `3 <= n <= 1000`, no repeated edges, the graph is connected.""",
        "starter": "def find_redundant_connection(edges):\n    pass\n",
        "solution": """def find_redundant_connection(edges):
    parent = list(range(len(edges) + 1))
    size = [1] * (len(edges) + 1)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]   # path halving
            x = parent[x]
        return x

    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru == rv:
            return [u, v]
        if size[ru] < size[rv]:
            ru, rv = rv, ru
        parent[rv] = ru
        size[ru] += size[rv]
    return []
""",
        "tests": [
            {"call": "find_redundant_connection([[1, 2], [1, 3], [2, 3]])", "expect": "[2, 3]"},
            {"call": "find_redundant_connection([[1, 2], [2, 3], [3, 4], [1, 4], [1, 5]])", "expect": "[1, 4]"},
            {"call": "find_redundant_connection([[1, 2], [2, 3], [3, 1]])", "expect": "[3, 1]", "hidden": True},
            {"call": "find_redundant_connection([[3, 4], [1, 2], [2, 4], [3, 5], [2, 5]])", "expect": "[2, 5]", "hidden": True},
            {"call": "find_redundant_connection([[1, 4], [3, 4], [1, 3], [1, 2], [4, 5]])", "expect": "[1, 3]", "hidden": True},
            {"call": "find_redundant_connection([[i, i + 1] for i in range(1, 1000)] + [[1, 1000]])", "expect": "[1, 1000]", "hidden": True},
        ],
        "hints": ["Add edges one at a time; which edge is the first to connect two already-connected nodes?",
                  "Union-find answers 'already connected?' in near-constant time."],
        "answer": r"""**Approach.** Process edges in input order with union-find. The first edge whose endpoints already share a root closes the unique cycle. Every cycle edge is a valid removal, and the closing edge is by construction the cycle edge that appears last in the input, which is exactly what is asked.

**Complexity.** $O(n\,\alpha(n))$ time with path compression + union by size/rank, $O(n)$ space.

**Pitfalls.** Finding the cycle by DFS and returning the first cycle edge instead of the last in input order; recursive `find` without compression degenerates to $O(n)$ per call on a path. The directed variant (LC 685) adds the "node with two parents" cases.""",
        "links": [{"label": "LeetCode 684", "url": "https://leetcode.com/problems/redundant-connection/"}],
    },
    {
        "id": "dsa-b-min-cost-connect-points",
        "type": "code",
        "track": "dsa",
        "concept": "Graphs: union-find & MST",
        "title": "Min cost to connect all points (MST)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `min_cost_connect_points(points: List[List[int]]) -> int`.

Connecting points `[x1, y1]` and `[x2, y2]` costs their Manhattan distance `|x1 - x2| + |y1 - y2|`. Return the minimum total cost to connect all points (every pair joined by exactly one simple path).

**Example**
```
min_cost_connect_points([[0, 0], [2, 2], [3, 10], [5, 2], [7, 0]])  ->  20
```

**Constraints:** `1 <= len(points) <= 1000`, coordinates in `[-10^6, 10^6]`, points are distinct.""",
        "starter": "def min_cost_connect_points(points):\n    pass\n",
        "solution": """def min_cost_connect_points(points):
    n = len(points)
    dist = [inf] * n          # cheapest edge from each outside point into the tree
    dist[0] = 0
    used = [False] * n
    total = 0
    for _ in range(n):
        u, best = -1, inf
        for i in range(n):
            if not used[i] and dist[i] < best:
                u, best = i, dist[i]
        used[u] = True
        total += best
        ux, uy = points[u]
        for v in range(n):
            if not used[v]:
                d = abs(points[v][0] - ux) + abs(points[v][1] - uy)
                if d < dist[v]:
                    dist[v] = d
    return total
""",
        "tests": [
            {"call": "min_cost_connect_points([[0, 0], [2, 2], [3, 10], [5, 2], [7, 0]])", "expect": "20"},
            {"call": "min_cost_connect_points([[3, 12], [-2, 5], [-4, 1]])", "expect": "18"},
            {"call": "min_cost_connect_points([[0, 0]])", "expect": "0", "hidden": True},
            {"call": "min_cost_connect_points([[0, 0], [1, 1], [1, 0], [-1, 1]])", "expect": "4", "hidden": True},
            {"call": "min_cost_connect_points([[(i * 37) % 101 - 50, (i * 91) % 103 - 51] for i in range(60)])", "expect": "882", "hidden": True},
        ],
        "hints": ["Minimum spanning tree on the complete graph.",
                  "With ~n^2/2 edges, array-based Prim's in O(n^2) beats sorting all edges."],
        "answer": r"""**Approach.** MST of the complete graph. Dense graph, so use array-based Prim's: keep `dist[v]` = cheapest edge from each outside point into the tree; $n$ times, add the closest outside point and update every other point's `dist` with its distance to the new one.

**Complexity.** $O(n^2)$ time, $O(n)$ space. Kruskal must materialize and sort $n^2/2$ edges: $O(n^2 \log n)$ time and $O(n^2)$ memory, noticeably slower in Python at $n=1000$.

**Pitfalls.** Heap-based Prim's pushes up to $n^2$ entries (worse than the array version on dense graphs); Euclidean instead of Manhattan distance; summing all pairwise edges. (For huge $n$, the Manhattan MST needs only $O(n)$ candidate edges, found by octant sweeps, giving $O(n \log n)$.)""",
        "links": [{"label": "LeetCode 1584", "url": "https://leetcode.com/problems/min-cost-to-connect-all-points/"}],
    },
    {
        "id": "dsa-b-accounts-merge",
        "type": "code",
        "track": "dsa",
        "concept": "Graphs: union-find & MST",
        "title": "Accounts merge",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `accounts_merge(accounts: List[List[str]]) -> List[List[str]]`.

Each account is `[name, email1, email2, ...]`. Two accounts belong to the same person iff they share at least one email (transitively). Accounts with the same name may still be different people; all accounts of one person carry the same name. Return the merged accounts, each as `[name] + sorted(unique emails)`. The accounts may be in any order.

**Example**
```
accounts_merge([["John", "js@mail.com", "jny@mail.com"],
                ["John", "js@mail.com", "j00@mail.com"],
                ["Mary", "mary@mail.com"],
                ["John", "jb@mail.com"]])
->  [["John", "j00@mail.com", "jny@mail.com", "js@mail.com"],
     ["Mary", "mary@mail.com"],
     ["John", "jb@mail.com"]]
```

**Constraints:** `1 <= len(accounts) <= 1000`, `2 <= len(accounts[i]) <= 10`. Emails sort by plain string order.""",
        "starter": "def accounts_merge(accounts):\n    pass\n",
        "solution": """def accounts_merge(accounts):
    parent, owner = {}, {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for acc in accounts:
        name, emails = acc[0], acc[1:]
        for e in emails:
            if e not in parent:
                parent[e] = e
                owner[e] = name
        for e in emails[1:]:
            ra, rb = find(emails[0]), find(e)
            if ra != rb:
                parent[ra] = rb
    groups = defaultdict(list)
    for e in parent:
        groups[find(e)].append(e)
    return [[owner[root]] + sorted(es) for root, es in groups.items()]
""",
        "tests": [
            {"call": 'accounts_merge([["John","js@mail.com","jny@mail.com"],["John","js@mail.com","j00@mail.com"],["Mary","mary@mail.com"],["John","jb@mail.com"]])',
             "expect": '[["John","j00@mail.com","jny@mail.com","js@mail.com"],["Mary","mary@mail.com"],["John","jb@mail.com"]]', "unordered": True},
            {"call": 'accounts_merge([["Bob","b1@x"],["Bob","b2@x"]])', "expect": '[["Bob","b1@x"],["Bob","b2@x"]]', "unordered": True},
            {"call": 'accounts_merge([["A","a@x","b@x"],["A","c@x","d@x"],["A","b@x","c@x"]])', "expect": '[["A","a@x","b@x","c@x","d@x"]]', "unordered": True, "hidden": True},
            {"call": 'accounts_merge([["Al","z@x","a@x","a@x"]])', "expect": '[["Al","a@x","z@x"]]', "unordered": True, "hidden": True},
            {"call": 'accounts_merge([["E","e1@m","e2@m"],["K","k1@m"],["E","e3@m","e4@m"],["E","e2@m","e3@m"],["K","k2@m","k1@m"],["G","g@m"]])',
             "expect": '[["E","e1@m","e2@m","e3@m","e4@m"],["K","k1@m","k2@m"],["G","g@m"]]', "unordered": True, "hidden": True},
        ],
        "hints": ["Make the emails the nodes; an account connects all of its emails.",
                  "Union every email in an account with the account's first email."],
        "answer": r"""**Approach.** Union-find over emails: within each account, union every email with the first one; remember each email's owner name. Then group emails by root, sort each group, and prepend the name. Equivalent: build an email graph (star per account) and run DFS per component.

**Complexity.** $O(E\,\alpha(E) + E \log E)$ for $E$ total emails (the sort dominates), $O(E)$ space.

**Pitfalls.** Merging by name (two Johns may be different people); a single pass that merges an account into the first earlier account it overlaps misses transitive links created later (hidden test: accounts 1 and 2 are joined only by account 3); forgetting to deduplicate repeated emails or to sort.""",
        "links": [{"label": "LeetCode 721", "url": "https://leetcode.com/problems/accounts-merge/"}],
    },

    # ------------------------------------------------------------------ DP: 1-D
    {
        "id": "dsa-b-house-robber",
        "type": "code",
        "track": "dsa",
        "concept": "DP: 1-D",
        "title": "House robber",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `rob(nums: List[int]) -> int`.

Houses in a row hold `nums[i] >= 0` money. You cannot rob two adjacent houses. Return the maximum total you can rob.

**Example**
```
rob([2, 7, 9, 3, 1])  ->  12      # 2 + 9 + 1
```

**Constraints:** `1 <= len(nums) <= 100`, `0 <= nums[i] <= 400`.""",
        "starter": "def rob(nums):\n    pass\n",
        "solution": """def rob(nums):
    prev, cur = 0, 0              # best up to i-2, best up to i-1
    for x in nums:
        prev, cur = cur, max(cur, prev + x)
    return cur
""",
        "tests": [
            {"call": "rob([1, 2, 3, 1])", "expect": "4"},
            {"call": "rob([2, 7, 9, 3, 1])", "expect": "12"},
            {"call": "rob([5])", "expect": "5", "hidden": True},
            {"call": "rob([2, 1, 1, 2])", "expect": "4", "hidden": True},
            {"call": "rob([0, 0, 0])", "expect": "0", "hidden": True},
            {"call": "rob([10, 1, 1, 10, 1, 1, 10])", "expect": "30", "hidden": True},
        ],
        "hints": ["At house i you either skip it or rob it (and then skip i-1)."],
        "answer": r"""**Approach.** $dp[i] = \max(dp[i-1],\ dp[i-2] + nums[i])$: skip house $i$, or rob it and take the best up to $i-2$. Two rolling variables.

**Complexity.** $O(n)$ time, $O(1)$ space.

**Pitfall.** Greedy "all even or all odd indices" fails (`[2, 1, 1, 2]` → 4 by robbing both ends; `[10,1,1,10,1,1,10]` → 30). Variants: circular street (House Robber II), tree (return a pair (rob, skip) per node), and "delete and earn" (bucket values, then this DP).""",
        "links": [{"label": "LeetCode 198", "url": "https://leetcode.com/problems/house-robber/"}],
    },
    {
        "id": "dsa-b-house-robber-ii",
        "type": "code",
        "track": "dsa",
        "concept": "DP: 1-D",
        "title": "House robber on a circle",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `rob_circular(nums: List[int]) -> int`.

Same as House Robber, but the houses stand in a **circle**: the first and last houses are adjacent. Return the maximum you can rob without robbing two adjacent houses.

**Example**
```
rob_circular([2, 3, 2])     ->  3
rob_circular([1, 2, 3, 1])  ->  4
```

**Constraints:** `1 <= len(nums) <= 100`, `0 <= nums[i] <= 1000`.""",
        "starter": "def rob_circular(nums):\n    pass\n",
        "solution": """def rob_circular(nums):
    def line(a):
        prev, cur = 0, 0
        for x in a:
            prev, cur = cur, max(cur, prev + x)
        return cur

    if len(nums) == 1:
        return nums[0]
    return max(line(nums[1:]), line(nums[:-1]))
""",
        "tests": [
            {"call": "rob_circular([2, 3, 2])", "expect": "3"},
            {"call": "rob_circular([1, 2, 3, 1])", "expect": "4"},
            {"call": "rob_circular([1, 2, 3])", "expect": "3", "hidden": True},
            {"call": "rob_circular([7])", "expect": "7", "hidden": True},
            {"call": "rob_circular([1, 1])", "expect": "1", "hidden": True},
            {"call": "rob_circular([200, 3, 140, 20, 10])", "expect": "340", "hidden": True},
        ],
        "hints": ["House 0 and house n-1 cannot both be robbed.",
                  "So solve two linear problems: without the first house, and without the last."],
        "answer": r"""**Approach.** At most one of the first and last houses is robbed, so the answer is $\max(\text{line}(nums[1:]),\ \text{line}(nums[:-1]))$, each solved by the linear house-robber DP.

**Complexity.** $O(n)$ time, $O(1)$ extra space (iterate index ranges instead of slicing to avoid the copies).

**Pitfall.** $n=1$: both slices are empty and would return 0, so return `nums[0]`. Trying to carry a "was the first house robbed" flag inside one pass is error-prone; the two-pass split is the clean argument.""",
        "links": [{"label": "LeetCode 213", "url": "https://leetcode.com/problems/house-robber-ii/"}],
    },
    {
        "id": "dsa-b-coin-change",
        "type": "code",
        "track": "dsa",
        "concept": "DP: knapsack",
        "title": "Coin change (fewest coins)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `coin_change(coins: List[int], amount: int) -> int`: the fewest coins (unlimited supply of each denomination) summing exactly to `amount`, or `-1` if impossible.

**Example**
```
coin_change([1, 2, 5], 11)  ->  3      # 5 + 5 + 1
coin_change([2], 3)         ->  -1
```

**Constraints:** `1 <= len(coins) <= 12`, `1 <= coins[i] <= 2^31 - 1`, `0 <= amount <= 10^4`.""",
        "starter": "def coin_change(coins, amount):\n    pass\n",
        "solution": """def coin_change(coins, amount):
    INF = amount + 1
    dp = [0] + [INF] * amount
    for c in coins:
        for a in range(c, amount + 1):
            if dp[a - c] + 1 < dp[a]:
                dp[a] = dp[a - c] + 1
    return dp[amount] if dp[amount] <= amount else -1
""",
        "tests": [
            {"call": "coin_change([1, 2, 5], 11)", "expect": "3"},
            {"call": "coin_change([2], 3)", "expect": "-1"},
            {"call": "coin_change([1], 0)", "expect": "0"},
            {"call": "coin_change([1, 3, 4], 6)", "expect": "2", "hidden": True},
            {"call": "coin_change([186, 419, 83, 408], 6249)", "expect": "20", "hidden": True},
            {"call": "coin_change([2147483647], 2)", "expect": "-1", "hidden": True},
            {"call": "coin_change([7, 11], 10000)", "expect": "912", "hidden": True},
        ],
        "hints": ["dp[a] = fewest coins for amount a; the last coin used is some c.",
                  "Greedy largest-coin-first fails (try coins [1,3,4], amount 6)."],
        "answer": r"""**Approach.** Unbounded-knapsack minimum: $dp[0]=0$, $dp[a] = 1 + \min_{c \le a} dp[a-c]$, with $\infty$ (or `amount + 1`) for unreachable. The order of loops does not matter for a min. BFS over amounts (each level = one more coin) is equivalent and can stop early.

**Complexity.** $O(\text{amount}\cdot|coins|)$ time, $O(\text{amount})$ space.

**Pitfalls.** Greedy by largest coin is wrong for non-canonical systems (`[1,3,4]`, 6: greedy 3 coins, optimal 2); using 0 as "unreachable" corrupts the min; returning the sentinel instead of `-1`; huge coin values (skip `c > amount`).""",
        "links": [{"label": "LeetCode 322", "url": "https://leetcode.com/problems/coin-change/"}],
    },
    {
        "id": "dsa-b-coin-change-ii",
        "type": "code",
        "track": "dsa",
        "concept": "DP: knapsack",
        "title": "Coin change II (count combinations)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `change(amount: int, coins: List[int]) -> int`: the number of **combinations** (multisets, order does not matter) of coins from `coins` (unlimited supply, distinct denominations) that sum to `amount`.

**Example**
```
change(5, [1, 2, 5])  ->  4      # 5, 2+2+1, 2+1+1+1, 1+1+1+1+1
```

**Constraints:** `0 <= amount <= 5000`, `1 <= len(coins) <= 300`, `1 <= coins[i] <= 5000`.""",
        "starter": "def change(amount, coins):\n    pass\n",
        "solution": """def change(amount, coins):
    dp = [1] + [0] * amount          # one way to make 0
    for c in coins:                  # coins outer -> combinations, not sequences
        for a in range(c, amount + 1):
            dp[a] += dp[a - c]
    return dp[amount]
""",
        "tests": [
            {"call": "change(5, [1, 2, 5])", "expect": "4"},
            {"call": "change(3, [2])", "expect": "0"},
            {"call": "change(10, [10])", "expect": "1", "hidden": True},
            {"call": "change(0, [7])", "expect": "1", "hidden": True},
            {"call": "change(4, [1, 2, 3])", "expect": "4", "hidden": True},
            {"call": "change(500, [3, 5, 7, 8, 9, 10, 11])", "expect": "35502874", "hidden": True},
        ],
        "hints": ["Putting the amount loop outside counts ordered sequences (1+2 and 2+1 separately).",
                  "Introduce coins one at a time in the outer loop."],
        "answer": r"""**Approach.** $dp[a]$ = number of ways to make $a$ using the coins processed so far. For each coin $c$ (outer loop), for $a$ from $c$ upward: $dp[a] \mathrel{+}= dp[a-c]$. Each multiset is counted once, in the canonical order in which coins were introduced. $dp[0] = 1$.

**Complexity.** $O(\text{amount}\cdot|coins|)$ time, $O(\text{amount})$ space.

**Pitfall.** Swapping the loops (amount outer, coins inner) counts **ordered** sequences (that is Combination Sum IV): for `change(4, [1,2,3])` it gives 7 instead of 4. Ascending $a$ allows reuse; descending would turn it into the 0/1 version (each coin at most once).""",
        "links": [{"label": "LeetCode 518", "url": "https://leetcode.com/problems/coin-change-ii/"}],
    },
    {
        "id": "dsa-b-longest-increasing-subsequence",
        "type": "code",
        "track": "dsa",
        "concept": "DP: 1-D",
        "title": "Longest increasing subsequence in O(n log n)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `length_of_lis(nums: List[int]) -> int`: the length of the longest **strictly** increasing subsequence of `nums`.

Target $O(n \log n)$: the hidden tests include $n = 10^5$.

**Example**
```
length_of_lis([10, 9, 2, 5, 3, 7, 101, 18])  ->  4      # e.g. 2, 3, 7, 18
```

**Constraints:** `1 <= len(nums) <= 10^5`, `-10^9 <= nums[i] <= 10^9`.""",
        "starter": "def length_of_lis(nums):\n    pass\n",
        "solution": """def length_of_lis(nums):
    tails = []        # tails[k] = smallest tail of an increasing subsequence of length k+1
    for x in nums:
        i = bisect.bisect_left(tails, x)
        if i == len(tails):
            tails.append(x)
        else:
            tails[i] = x
    return len(tails)
""",
        "tests": [
            {"call": "length_of_lis([10, 9, 2, 5, 3, 7, 101, 18])", "expect": "4"},
            {"call": "length_of_lis([0, 1, 0, 3, 2, 3])", "expect": "4"},
            {"call": "length_of_lis([7, 7, 7, 7, 7])", "expect": "1"},
            {"call": "length_of_lis([5])", "expect": "1", "hidden": True},
            {"call": "length_of_lis([4, 10, 4, 3, 8, 9])", "expect": "3", "hidden": True},
            {"call": "length_of_lis([(i * 7919) % 100003 for i in range(100000)])", "expect": "306", "hidden": True},
            {"call": "length_of_lis(list(range(100000, 0, -1)))", "expect": "1", "hidden": True},
        ],
        "hints": ["O(n^2): dp[i] = 1 + max dp[j] over j < i with nums[j] < nums[i]. Too slow for 10^5.",
                  "Keep, for each length, the smallest possible tail value; that array is sorted, so binary search it."],
        "answer": r"""**Approach (patience sorting).** Maintain `tails`, where `tails[k]` is the smallest possible last value of a strictly increasing subsequence of length $k+1$. `tails` is strictly increasing, so for each $x$ find the first index with `tails[i] >= x` (`bisect_left`) and overwrite it, or append if none. The answer is `len(tails)`. The baseline $O(n^2)$ DP $dp[i] = 1 + \max_{j<i,\,a_j<a_i} dp[j]$ is what to state first.

**Complexity.** $O(n \log n)$ time, $O(n)$ space.

**Pitfalls.** `bisect_right` computes the longest **non-decreasing** subsequence; `tails` is not itself a valid subsequence: to reconstruct one, store the index at each slot plus a parent pointer per element. Related: Russian-doll envelopes (sort by width asc, height desc, then LIS on heights), and the number of LIS needs the $O(n^2)$ DP or a Fenwick tree.""",
        "links": [{"label": "LeetCode 300", "url": "https://leetcode.com/problems/longest-increasing-subsequence/"}],
    },
    {
        "id": "dsa-b-word-break",
        "type": "code",
        "track": "dsa",
        "concept": "DP: 1-D",
        "title": "Word break",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `word_break(s: str, word_dict: List[str]) -> bool`: can `s` be segmented into a sequence of one or more dictionary words (words may be reused)?

**Example**
```
word_break("applepenapple", ["apple", "pen"])                   ->  True
word_break("catsandog", ["cats", "dog", "sand", "and", "cat"])  ->  False
```

**Constraints:** `1 <= len(s) <= 300`, `1 <= len(word_dict) <= 1000`, `1 <= len(word) <= 20`, lowercase letters, dictionary words distinct.""",
        "starter": "def word_break(s, word_dict):\n    pass\n",
        "solution": """def word_break(s, word_dict):
    words = set(word_dict)
    lens = sorted({len(w) for w in words})
    n = len(s)
    dp = [False] * (n + 1)          # dp[i]: s[:i] can be segmented
    dp[0] = True
    for i in range(1, n + 1):
        for L in lens:
            if L > i:
                break
            if dp[i - L] and s[i - L:i] in words:
                dp[i] = True
                break
    return dp[n]
""",
        "tests": [
            {"call": 'word_break("leetcode", ["leet", "code"])', "expect": "True"},
            {"call": 'word_break("applepenapple", ["apple", "pen"])', "expect": "True"},
            {"call": 'word_break("catsandog", ["cats", "dog", "sand", "and", "cat"])', "expect": "False"},
            {"call": 'word_break("cars", ["car", "ca", "rs"])', "expect": "True", "hidden": True},
            {"call": 'word_break("a" * 150 + "b", ["a" * k for k in range(1, 11)])', "expect": "False", "hidden": True},
            {"call": 'word_break("aaaaaaa", ["aaaa", "aaa"])', "expect": "True", "hidden": True},
            {"call": 'word_break("ab", ["a"])', "expect": "False", "hidden": True},
        ],
        "hints": ["dp[i] = whether the prefix of length i can be segmented.",
                  "Plain recursion is exponential on 'aaaa...ab'; memoize or go bottom-up."],
        "answer": r"""**Approach.** $dp[0] = $ True; $dp[i]$ is True iff some word $w$ ends at $i$ with $dp[i-|w|]$ True. Only try lengths that occur in the dictionary (at most 20 distinct here). Alternatives: BFS over start indices, or a trie walk from each reachable index (avoids repeated slicing).

**Complexity.** $O(n \cdot k \cdot L)$ time for $k$ distinct word lengths and slice/hash cost $L$; $O(n)$ space plus the set.

**Pitfall.** Unmemoized recursion is exponential on `"aaaa…ab"` with dictionary `{a, aa, aaa, …}` (hidden test). Word Break II (list all sentences) is output-sensitive: memoize on the suffix and prune with this DP first, or it blows up on the same input.""",
        "links": [{"label": "LeetCode 139", "url": "https://leetcode.com/problems/word-break/"}],
    },
    {
        "id": "dsa-b-decode-ways",
        "type": "code",
        "track": "dsa",
        "concept": "DP: 1-D",
        "title": "Decode ways",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `num_decodings(s: str) -> int`.

Letters are encoded `A -> "1"`, `B -> "2"`, ..., `Z -> "26"`. Given a digit string `s`, return the number of ways to decode it into letters. A code may not have a leading zero (`"06"` is not valid for F), so some strings have 0 decodings.

**Example**
```
num_decodings("226")  ->  3      # "2 26", "22 6", "2 2 6"
num_decodings("06")   ->  0
```

**Constraints:** `1 <= len(s) <= 100`, digits only.""",
        "starter": "def num_decodings(s):\n    pass\n",
        "solution": """def num_decodings(s):
    prev2, prev1 = 1, (1 if s[0] != '0' else 0)    # dp[i-2], dp[i-1]
    for i in range(2, len(s) + 1):
        cur = 0
        if s[i - 1] != '0':
            cur += prev1
        if s[i - 2] == '1' or (s[i - 2] == '2' and s[i - 1] <= '6'):
            cur += prev2
        prev2, prev1 = prev1, cur
    return prev1
""",
        "tests": [
            {"call": 'num_decodings("12")', "expect": "2"},
            {"call": 'num_decodings("226")', "expect": "3"},
            {"call": 'num_decodings("06")', "expect": "0"},
            {"call": 'num_decodings("10")', "expect": "1", "hidden": True},
            {"call": 'num_decodings("2101")', "expect": "1", "hidden": True},
            {"call": 'num_decodings("100")', "expect": "0", "hidden": True},
            {"call": 'num_decodings("11106")', "expect": "2", "hidden": True},
            {"call": 'num_decodings("1" * 40)', "expect": "165580141", "hidden": True},
        ],
        "hints": ["dp[i] = number of decodings of the first i characters.",
                  "Take one digit (if it is not '0') or two digits (if they form 10..26)."],
        "answer": r"""**Approach.** $dp[i]$ = decodings of the first $i$ characters, $dp[0] = 1$. Single digit: if `s[i-1] != '0'`, add $dp[i-1]$. Two digits: if `s[i-2:i]` is in `"10".."26"`, add $dp[i-2]$. Keep two rolling values.

**Complexity.** $O(n)$ time, $O(1)$ space.

**Pitfalls.** A lone `'0'` decodes to nothing (`"100"` → 0, `"06"` → 0); the two-digit check must reject a leading zero and values above 26; plain recursion without memo is exponential (`"111…1"` has Fibonacci-many decodings). Decode Ways II adds `'*'` wildcards: same DP with case counts, modulo $10^9+7$.""",
        "links": [{"label": "LeetCode 91", "url": "https://leetcode.com/problems/decode-ways/"}],
    },
    {
        "id": "dsa-b-partition-equal-subset-sum",
        "type": "code",
        "track": "dsa",
        "concept": "DP: knapsack",
        "title": "Partition into two equal-sum subsets",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `can_partition(nums: List[int]) -> bool`: can `nums` be split into two subsets (every element used exactly once) with equal sums?

**Example**
```
can_partition([1, 5, 11, 5])  ->  True       # [1, 5, 5] and [11]
can_partition([1, 2, 3, 5])   ->  False
```

**Constraints:** `1 <= len(nums) <= 200`, `1 <= nums[i] <= 100`.""",
        "starter": "def can_partition(nums):\n    pass\n",
        "solution": """def can_partition(nums):
    total = sum(nums)
    if total % 2:
        return False
    half = total // 2
    dp = [True] + [False] * half          # dp[s]: some subset sums to s
    for x in nums:
        for s in range(half, x - 1, -1):   # descending: each item used once
            if dp[s - x]:
                dp[s] = True
        if dp[half]:
            return True
    return dp[half]
""",
        "tests": [
            {"call": "can_partition([1, 5, 11, 5])", "expect": "True"},
            {"call": "can_partition([1, 2, 3, 5])", "expect": "False"},
            {"call": "can_partition([1, 1])", "expect": "True", "hidden": True},
            {"call": "can_partition([1])", "expect": "False", "hidden": True},
            {"call": "can_partition([1, 2, 5])", "expect": "False", "hidden": True},
            {"call": "can_partition([2, 2, 3, 5])", "expect": "False", "hidden": True},
            {"call": "can_partition([100] * 199 + [99, 1])", "expect": "True", "hidden": True},
            {"call": "can_partition([(i * 37) % 100 + 1 for i in range(200)])", "expect": "True", "hidden": True},
        ],
        "hints": ["Equivalent: is there a subset summing to total/2?",
                  "0/1 subset-sum DP over sums; iterate sums downward so each number is used at most once."],
        "answer": r"""**Approach.** Odd total → False. Otherwise decide subset-sum to $T = \text{total}/2$: boolean $dp[s]$; for each $x$, for $s$ from $T$ **down** to $x$: $dp[s] \mathrel{|}= dp[s-x]$. Python trick: a bitset as an int, `bits |= bits << x`, then test bit $T$; it runs the same DP with word-level parallelism.

**Complexity.** $O(n \cdot T)$ time (pseudo-polynomial; $T \le 10^4$ here), $O(T)$ space.

**Pitfall.** Iterating $s$ upward reuses the same element (unbounded knapsack): `[1, 2, 5]` would wrongly reach 4 as 1+1+1+1. The general problem is NP-complete; the DP is polynomial only in the numeric value of $T$.""",
        "links": [{"label": "LeetCode 416", "url": "https://leetcode.com/problems/partition-equal-subset-sum/"}],
    },
    {
        "id": "dsa-b-maximum-product-subarray",
        "type": "code",
        "track": "dsa",
        "concept": "DP: 1-D",
        "title": "Maximum product subarray",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `max_product(nums: List[int]) -> int`: the largest product of a non-empty contiguous subarray.

**Example**
```
max_product([2, 3, -2, 4])  ->  6
max_product([-2, 3, -4])    ->  24
```

**Constraints:** `1 <= len(nums) <= 2 * 10^4`, `-10 <= nums[i] <= 10`; the answer fits in a 32-bit integer.""",
        "starter": "def max_product(nums):\n    pass\n",
        "solution": """def max_product(nums):
    best = hi = lo = nums[0]       # max / min product of a subarray ending here
    for x in nums[1:]:
        if x < 0:
            hi, lo = lo, hi
        hi = max(x, hi * x)
        lo = min(x, lo * x)
        best = max(best, hi)
    return best
""",
        "tests": [
            {"call": "max_product([2, 3, -2, 4])", "expect": "6"},
            {"call": "max_product([-2, 0, -1])", "expect": "0"},
            {"call": "max_product([-2])", "expect": "-2", "hidden": True},
            {"call": "max_product([-2, 3, -4])", "expect": "24", "hidden": True},
            {"call": "max_product([0, 2])", "expect": "2", "hidden": True},
            {"call": "max_product([2, -5, -2, -4, 3])", "expect": "24", "hidden": True},
            {"call": "max_product([-1, -2, -3, 0])", "expect": "6", "hidden": True},
        ],
        "hints": ["A negative number turns the smallest product into the largest.",
                  "Track both the max and the min product of a subarray ending at i."],
        "answer": r"""**Approach.** Kadane with two states: the max and min product of a subarray ending at $i$. A negative $x$ swaps their roles: `if x < 0: hi, lo = lo, hi`, then `hi = max(x, hi*x)`, `lo = min(x, lo*x)`, `best = max(best, hi)`. Alternative: the answer is the max over prefix products and suffix products, restarting after zeros.

**Complexity.** $O(n)$ time, $O(1)$ space.

**Pitfalls.** Tracking only the max fails on `[-2, 3, -4]`; initializing `best` to 0 or 1 is wrong for `[-2]`; zeros must reset the run (handled by `max(x, ...)`).""",
        "links": [{"label": "LeetCode 152", "url": "https://leetcode.com/problems/maximum-product-subarray/"}],
    },

    # ------------------------------------------------------------------ DP: 2-D
    {
        "id": "dsa-b-longest-palindromic-substring",
        "type": "code",
        "track": "dsa",
        "concept": "DP: 2-D",
        "title": "Longest palindromic substring",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `longest_palindrome(s: str) -> str`: return a longest contiguous substring of `s` that reads the same backwards. If several have the maximum length, return any of them.

**Example**
```
longest_palindrome("babad")  ->  "bab"     ("aba" is also accepted)
longest_palindrome("cbbd")   ->  "bb"
```

**Constraints:** `1 <= len(s) <= 1000`, letters and digits.""",
        "starter": "def longest_palindrome(s):\n    pass\n",
        "solution": """def longest_palindrome(s):
    n = len(s)
    bl, br = 0, 1
    for center in range(2 * n - 1):      # n odd centers + (n-1) even centers
        l = center // 2
        r = l + center % 2
        while l >= 0 and r < n and s[l] == s[r]:
            l -= 1
            r += 1
        if r - l - 1 > br - bl:
            bl, br = l + 1, r
    return s[bl:br]
""",
        "tests": [
            {"call": 'longest_palindrome("babad")', "check": 'out in ("bab", "aba")'},
            {"call": 'longest_palindrome("cbbd")', "expect": '"bb"'},
            {"call": 'longest_palindrome("a")', "expect": '"a"', "hidden": True},
            {"call": 'longest_palindrome("ac")', "check": 'out in ("a", "c")', "hidden": True},
            {"call": 'longest_palindrome("forgeeksskeegfor")', "expect": '"geeksskeeg"', "hidden": True},
            {"call": 'longest_palindrome("a" * 1000)', "expect": '"a" * 1000', "hidden": True},
            {"call": 'longest_palindrome("abacdfgdcaba")', "check": 'out in ("aba",)', "hidden": True},
        ],
        "hints": ["Every palindrome has a center: a character or a gap between two characters.",
                  "Alternatively pal[i][j] = s[i]==s[j] and pal[i+1][j-1]."],
        "answer": r"""**Approach.** Expand around each of the $2n-1$ centers (characters for odd lengths, gaps for even) while the ends match; keep the longest. DP formulation: `pal[i][j] = s[i]==s[j] and (j-i<2 or pal[i+1][j-1])`, filled by increasing length. Manacher's algorithm reaches $O(n)$ by reusing mirror radii.

**Complexity.** Expansion: $O(n^2)$ time, $O(1)$ space. DP table: $O(n^2)$ time and space.

**Pitfalls.** Forgetting even-length centers (`"cbbd"` → `"bb"`); checking every substring is $O(n^3)$; "longest common substring of `s` and reverse(`s`)" is wrong without an index check (`"abacdfgdcaba"` shares `"abacd"` with its reverse but that is not a palindrome). Do not confuse with the longest palindromic **subsequence** (interval DP).""",
        "links": [{"label": "LeetCode 5", "url": "https://leetcode.com/problems/longest-palindromic-substring/"}],
    },
    {
        "id": "dsa-b-unique-paths",
        "type": "code",
        "track": "dsa",
        "concept": "DP: 2-D",
        "title": "Unique grid paths",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Implement `unique_paths(m: int, n: int) -> int`: the number of monotone paths from the top-left to the bottom-right of an `m x n` grid when each move goes one cell right or one cell down.

**Example**
```
unique_paths(3, 7)  ->  28
unique_paths(3, 2)  ->  3
```

**Constraints:** `1 <= m, n <= 100`; the answer fits in Python's int (no overflow concerns).""",
        "starter": "def unique_paths(m, n):\n    pass\n",
        "solution": """def unique_paths(m, n):
    row = [1] * n
    for _ in range(1, m):
        for c in range(1, n):
            row[c] += row[c - 1]
    return row[-1]
""",
        "tests": [
            {"call": "unique_paths(3, 7)", "expect": "28"},
            {"call": "unique_paths(3, 2)", "expect": "3"},
            {"call": "unique_paths(1, 1)", "expect": "1", "hidden": True},
            {"call": "unique_paths(10, 10)", "expect": "48620", "hidden": True},
            {"call": "unique_paths(23, 12)", "expect": "193536720", "hidden": True},
            {"call": "unique_paths(100, 100)", "expect": "math.comb(198, 99)", "hidden": True},
        ],
        "hints": ["paths(r, c) = paths(r-1, c) + paths(r, c-1).",
                  "Or count arrangements of (m-1) downs and (n-1) rights."],
        "answer": r"""**Approach.** $dp[r][c] = dp[r-1][c] + dp[r][c-1]$, first row and column all 1; one rolling row suffices. Closed form: a path is an arrangement of $m-1$ downs and $n-1$ rights, so the answer is $\binom{m+n-2}{m-1}$ (`math.comb`).

**Complexity.** DP $O(mn)$ time, $O(n)$ space; closed form $O(\min(m,n))$ multiplications.

**Pitfall.** With obstacles (LC 63), a blocked cell forces $dp=0$ and the first row/column are no longer all ones past an obstacle; the closed form no longer applies. In fixed-width languages, $\binom{198}{99}$ overflows, so the interview version usually asks modulo a prime.""",
        "links": [{"label": "LeetCode 62", "url": "https://leetcode.com/problems/unique-paths/"}],
    },
    {
        "id": "dsa-b-longest-common-subsequence",
        "type": "code",
        "track": "dsa",
        "concept": "DP: 2-D",
        "title": "Longest common subsequence",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `longest_common_subsequence(text1: str, text2: str) -> int`: the length of the longest sequence that is a subsequence of both strings (characters in order, not necessarily contiguous).

**Example**
```
longest_common_subsequence("abcde", "ace")  ->  3      # "ace"
```

**Constraints:** `1 <= len(text1), len(text2) <= 1000`, lowercase letters.""",
        "starter": "def longest_common_subsequence(text1, text2):\n    pass\n",
        "solution": """def longest_common_subsequence(text1, text2):
    if len(text2) > len(text1):
        text1, text2 = text2, text1
    m = len(text2)
    prev = [0] * (m + 1)
    for a in text1:
        cur = [0] * (m + 1)
        for j in range(1, m + 1):
            if a == text2[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = cur[j - 1] if cur[j - 1] > prev[j] else prev[j]
        prev = cur
    return prev[m]
""",
        "tests": [
            {"call": 'longest_common_subsequence("abcde", "ace")', "expect": "3"},
            {"call": 'longest_common_subsequence("abc", "abc")', "expect": "3"},
            {"call": 'longest_common_subsequence("abc", "def")', "expect": "0"},
            {"call": 'longest_common_subsequence("bsbininm", "jmjkbkjkv")', "expect": "1", "hidden": True},
            {"call": 'longest_common_subsequence("oxcpqrsvwf", "shmtulqrypy")', "expect": "2", "hidden": True},
            {"call": 'longest_common_subsequence("ab" * 300, "ba" * 300)', "expect": "599", "hidden": True},
        ],
        "hints": ["dp[i][j] = LCS of the first i chars of text1 and first j chars of text2.",
                  "Match: diagonal + 1. Mismatch: drop a char from either string."],
        "answer": r"""**Approach.** $dp[i][j]$ = LCS of `text1[:i]`, `text2[:j]`. If `text1[i-1] == text2[j-1]`: $dp[i-1][j-1] + 1$; else $\max(dp[i-1][j],\ dp[i][j-1])$. Two rolling rows (or one row plus a saved diagonal).

**Complexity.** $O(mn)$ time, $O(\min(m,n))$ space. Recovering the actual subsequence needs the full table (or Hirschberg's divide and conquer for $O(\min(m,n))$ space).

**Pitfalls.** Confusing with longest common **substring** (reset to 0 on mismatch, answer = max cell); in a single-row implementation, overwriting `dp[j-1]` before reading the old diagonal. Edit distance with only insert/delete equals $m + n - 2\,\text{LCS}$.""",
        "links": [{"label": "LeetCode 1143", "url": "https://leetcode.com/problems/longest-common-subsequence/"}],
    },
    {
        "id": "dsa-b-edit-distance",
        "type": "code",
        "track": "dsa",
        "concept": "DP: 2-D",
        "title": "Edit distance (Levenshtein)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `min_distance(word1: str, word2: str) -> int`: the minimum number of single-character insertions, deletions and substitutions that turn `word1` into `word2`.

**Example**
```
min_distance("horse", "ros")  ->  3      # horse -> rorse -> rose -> ros
```

**Constraints:** `0 <= len(word1), len(word2) <= 500`, lowercase letters.""",
        "starter": "def min_distance(word1, word2):\n    pass\n",
        "solution": """def min_distance(word1, word2):
    m, n = len(word1), len(word2)
    prev = list(range(n + 1))                 # dp[0][j] = j
    for i in range(1, m + 1):
        cur = [i] + [0] * n                   # dp[i][0] = i
        a = word1[i - 1]
        for j in range(1, n + 1):
            if a == word2[j - 1]:
                cur[j] = prev[j - 1]
            else:
                cur[j] = 1 + min(prev[j],     # delete a
                                 cur[j - 1],  # insert word2[j-1]
                                 prev[j - 1]) # substitute
        prev = cur
    return prev[n]
""",
        "tests": [
            {"call": 'min_distance("horse", "ros")', "expect": "3"},
            {"call": 'min_distance("intention", "execution")', "expect": "5"},
            {"call": 'min_distance("", "abc")', "expect": "3", "hidden": True},
            {"call": 'min_distance("abc", "abc")', "expect": "0", "hidden": True},
            {"call": 'min_distance("sunday", "saturday")', "expect": "3", "hidden": True},
            {"call": 'min_distance("kitten", "sitting")', "expect": "3", "hidden": True},
            {"call": 'min_distance("", "")', "expect": "0", "hidden": True},
        ],
        "hints": ["dp[i][j] = edits to turn word1[:i] into word2[:j].",
                  "Base cases: dp[i][0] = i, dp[0][j] = j."],
        "answer": r"""**Approach.** $dp[i][j]$ = edits to turn `word1[:i]` into `word2[:j]`; $dp[i][0]=i$, $dp[0][j]=j$. If the last characters match, $dp[i][j] = dp[i-1][j-1]$; otherwise $1 + \min(dp[i-1][j]$ (delete), $dp[i][j-1]$ (insert), $dp[i-1][j-1]$ (substitute)$)$. Roll rows.

**Complexity.** $O(mn)$ time, $O(\min(m,n))$ space.

**Pitfalls.** Wrong base cases (an empty string is not distance 0); adding 1 when characters match; trying to reconstruct the edit script from a rolled array. Variants: weighted costs, Damerau (adjacent transposition, adds a $dp[i-2][j-2]+1$ case), and the $O((m+n)D)$ Myers/Ukkonen diagonal algorithm when the distance $D$ is small.""",
        "links": [{"label": "LeetCode 72", "url": "https://leetcode.com/problems/edit-distance/"}],
    },
    {
        "id": "dsa-b-knapsack-01",
        "type": "code",
        "track": "dsa",
        "concept": "DP: knapsack",
        "title": "0/1 knapsack",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `knapsack(weights: List[int], values: List[int], capacity: int) -> int`.

Item `i` has weight `weights[i]` and value `values[i]`; each item can be taken **at most once**. Return the maximum total value of items whose total weight is at most `capacity`.

**Example**
```
knapsack([1, 3, 4, 5], [1, 4, 5, 7], 7)  ->  9      # items of weight 3 and 4
```

**Constraints:** `0 <= n <= 200`, `1 <= weights[i] <= 10^4`, `0 <= values[i] <= 10^6`, `0 <= capacity <= 10^4`.""",
        "starter": "def knapsack(weights, values, capacity):\n    pass\n",
        "solution": """def knapsack(weights, values, capacity):
    dp = [0] * (capacity + 1)          # dp[c]: best value with weight <= c
    for w, v in zip(weights, values):
        for c in range(capacity, w - 1, -1):   # descending: item used once
            if dp[c - w] + v > dp[c]:
                dp[c] = dp[c - w] + v
    return dp[capacity]
""",
        "tests": [
            {"call": "knapsack([1, 3, 4, 5], [1, 4, 5, 7], 7)", "expect": "9"},
            {"call": "knapsack([10, 20, 30], [60, 100, 120], 50)", "expect": "220"},
            {"call": "knapsack([5], [10], 4)", "expect": "0", "hidden": True},
            {"call": "knapsack([2], [3], 4)", "expect": "3", "hidden": True},
            {"call": "knapsack([], [], 10)", "expect": "0", "hidden": True},
            {"call": "knapsack([1, 1, 1], [10, 20, 30], 0)", "expect": "0", "hidden": True},
            {"call": "knapsack([(i * 13) % 37 + 1 for i in range(60)], [(i * 29) % 53 + 1 for i in range(60)], 300)", "expect": "932", "hidden": True},
        ],
        "hints": ["dp[i][c] = best value using the first i items with capacity c: skip item i or take it.",
                  "With a 1-D array, iterate capacity downward so each item is used at most once."],
        "answer": r"""**Approach.** $dp[i][c] = \max(dp[i-1][c],\ dp[i-1][c-w_i] + v_i)$. Rolled to 1-D: for each item, for $c$ from capacity **down** to $w_i$: $dp[c] = \max(dp[c], dp[c-w_i] + v_i)$. Initializing all $dp[c]=0$ means "weight at most $c$"; initialize $dp[0]=0$, others $-\infty$ for "exactly $c$".

**Complexity.** $O(nW)$ time (pseudo-polynomial: exponential in the bit length of $W$; the problem is NP-hard), $O(W)$ space.

**Pitfalls.** Iterating $c$ upward reuses items (that is the unbounded knapsack; hidden test `[2],[3],4` must be 3, not 6). When $W$ is huge but total value is small, flip the DP: $dp[v]$ = min weight to reach value $v$. Recovering the chosen items needs the 2-D table or per-item decision bits.""",
    },
    {
        "id": "dsa-b-interleaving-string",
        "type": "code",
        "track": "dsa",
        "concept": "DP: 2-D",
        "title": "Interleaving string",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement `is_interleave(s1: str, s2: str, s3: str) -> bool`: can `s3` be formed by merging `s1` and `s2` while keeping the relative order of characters from each?

**Example**
```
is_interleave("aabcc", "dbbca", "aadbbcbcac")  ->  True
is_interleave("aabcc", "dbbca", "aadbbbaccc")  ->  False
```

**Constraints:** `0 <= len(s1), len(s2) <= 100`, `0 <= len(s3) <= 200`, lowercase letters.""",
        "starter": "def is_interleave(s1, s2, s3):\n    pass\n",
        "solution": """def is_interleave(s1, s2, s3):
    m, n = len(s1), len(s2)
    if m + n != len(s3):
        return False
    dp = [False] * (n + 1)       # dp[j] (row i): s3[:i+j] interleaves s1[:i], s2[:j]
    for i in range(m + 1):
        for j in range(n + 1):
            if i == 0 and j == 0:
                dp[j] = True
                continue
            ok = False
            if i > 0 and dp[j] and s1[i - 1] == s3[i + j - 1]:
                ok = True
            if j > 0 and dp[j - 1] and s2[j - 1] == s3[i + j - 1]:
                ok = True
            dp[j] = ok
    return dp[n]
""",
        "tests": [
            {"call": 'is_interleave("aabcc", "dbbca", "aadbbcbcac")', "expect": "True"},
            {"call": 'is_interleave("aabcc", "dbbca", "aadbbbaccc")', "expect": "False"},
            {"call": 'is_interleave("", "", "")', "expect": "True"},
            {"call": 'is_interleave("a", "", "a")', "expect": "True", "hidden": True},
            {"call": 'is_interleave("abc", "d", "abcde")', "expect": "False", "hidden": True},
            {"call": 'is_interleave("ab", "ac", "abca")', "expect": "False", "hidden": True},
            {"call": 'is_interleave("ab", "ac", "acab")', "expect": "True", "hidden": True},
            {"call": 'is_interleave("a" * 100, "a" * 99 + "b", "a" * 199 + "b")', "expect": "True", "hidden": True},
        ],
        "hints": ["Greedy fails when both strings offer the same next character.",
                  "dp[i][j] = can s3[:i+j] be formed from s1[:i] and s2[:j]?"],
        "answer": r"""**Approach.** First require $|s_1| + |s_2| = |s_3|$. $dp[i][j]$ = `s3[:i+j]` is an interleaving of `s1[:i]` and `s2[:j]`: $(dp[i-1][j] \wedge s_1[i-1] = s_3[i+j-1]) \vee (dp[i][j-1] \wedge s_2[j-1] = s_3[i+j-1])$. One row suffices (`dp[j]` holds the row above before being overwritten). Equivalently, BFS/DFS with memo over states $(i, j)$.

**Complexity.** $O(mn)$ time, $O(\min(m,n))$ space.

**Pitfalls.** Greedy two-pointer matching fails when both strings can supply the next character (`"ab"`, `"ac"`, `"acab"`); unmemoized branching is exponential on `"aaa…"` inputs; forgetting the length check.""",
        "links": [{"label": "LeetCode 97", "url": "https://leetcode.com/problems/interleaving-string/"}],
    },
    {
        "id": "dsa-b-distinct-subsequences",
        "type": "code",
        "track": "dsa",
        "concept": "DP: 2-D",
        "title": "Distinct subsequences",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Implement `num_distinct(s: str, t: str) -> int`: the number of distinct ways to pick positions in `s` (in increasing order) whose characters spell `t`. Two ways differ if their sets of positions differ. An empty `t` has exactly one way.

**Example**
```
num_distinct("rabbbit", "rabbit")  ->  3      # choose which of the three b's to drop
```

**Constraints:** `0 <= len(s), len(t) <= 1000`, English letters. (Python ints do not overflow.)""",
        "starter": "def num_distinct(s, t):\n    pass\n",
        "solution": """def num_distinct(s, t):
    n = len(t)
    dp = [1] + [0] * n            # dp[j]: ways to form t[:j] from the prefix of s seen so far
    for ch in s:
        for j in range(n, 0, -1):     # descending: each s char used once per way
            if t[j - 1] == ch:
                dp[j] += dp[j - 1]
    return dp[n]
""",
        "tests": [
            {"call": 'num_distinct("rabbbit", "rabbit")', "expect": "3"},
            {"call": 'num_distinct("babgbag", "bag")', "expect": "5"},
            {"call": 'num_distinct("a", "b")', "expect": "0", "hidden": True},
            {"call": 'num_distinct("abc", "")', "expect": "1", "hidden": True},
            {"call": 'num_distinct("aaaaa", "aa")', "expect": "10", "hidden": True},
            {"call": 'num_distinct("ab", "abc")', "expect": "0", "hidden": True},
            {"call": 'num_distinct("babgbag" * 4, "bag")', "expect": "170", "hidden": True},
        ],
        "hints": ["dp[i][j] = ways s[:i] contains t[:j] as a subsequence.",
                  "If s[i-1] == t[j-1] you may use it or not; otherwise you must skip it."],
        "answer": r"""**Approach.** $dp[i][j]$ = number of ways `s[:i]` contains `t[:j]`: $dp[i][j] = dp[i-1][j] + [s_{i-1} = t_{j-1}]\cdot dp[i-1][j-1]$, with $dp[i][0] = 1$. Roll into a 1-D array over $j$, iterating $j$ **downward** for each character of $s$.

**Complexity.** $O(|s|\,|t|)$ time, $O(|t|)$ space.

**Pitfalls.** Ascending $j$ in the 1-D version lets one character of $s$ fill two positions of $t$ (`num_distinct("a", "aa")` would return 1 instead of 0); base case $dp[\cdot][0] = 1$; in fixed-width languages counts overflow, so the official problem guarantees a 32-bit answer.""",
        "links": [{"label": "LeetCode 115", "url": "https://leetcode.com/problems/distinct-subsequences/"}],
    },
    {
        "id": "dsa-b-regex-matching",
        "type": "code",
        "track": "dsa",
        "concept": "DP: 2-D",
        "title": "Regular expression matching ('.' and '*')",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Implement `is_match(s: str, p: str) -> bool` for patterns over lowercase letters plus `'.'` (matches any single character) and `'*'` (zero or more copies of the **preceding** element). The match must cover the **entire** string.

**Example**
```
is_match("aa", "a")       ->  False
is_match("aa", "a*")      ->  True
is_match("aab", "c*a*b")  ->  True
```

**Constraints:** `0 <= len(s) <= 20`, `1 <= len(p) <= 20`; every `'*'` is preceded by a letter or `'.'`.""",
        "starter": "def is_match(s, p):\n    pass\n",
        "solution": """def is_match(s, p):
    m, n = len(s), len(p)
    dp = [[False] * (n + 1) for _ in range(m + 1)]   # dp[i][j]: s[:i] matches p[:j]
    dp[0][0] = True
    for j in range(2, n + 1):
        if p[j - 1] == '*':
            dp[0][j] = dp[0][j - 2]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if p[j - 1] == '*':
                dp[i][j] = dp[i][j - 2] or (p[j - 2] in (s[i - 1], '.') and dp[i - 1][j])
            else:
                dp[i][j] = dp[i - 1][j - 1] and p[j - 1] in (s[i - 1], '.')
    return dp[m][n]
""",
        "tests": [
            {"call": 'is_match("aa", "a")', "expect": "False"},
            {"call": 'is_match("aa", "a*")', "expect": "True"},
            {"call": 'is_match("ab", ".*")', "expect": "True"},
            {"call": 'is_match("aab", "c*a*b")', "expect": "True", "hidden": True},
            {"call": 'is_match("mississippi", "mis*is*p*.")', "expect": "False", "hidden": True},
            {"call": 'is_match("", "a*b*")', "expect": "True", "hidden": True},
            {"call": 'is_match("ab", ".*c")', "expect": "False", "hidden": True},
            {"call": 'is_match("aaa", "a*a")', "expect": "True", "hidden": True},
            {"call": 'is_match("a" * 20, "a*" * 9 + "b")', "expect": "False", "hidden": True},
        ],
        "hints": ["dp[i][j] = does s[:i] match p[:j]? Treat 'x*' as one unit.",
                  "For 'x*': either use it zero times (dp[i][j-2]) or it absorbs s[i-1] and stays available (dp[i-1][j])."],
        "answer": r"""**Approach.** $dp[i][j]$ = `s[:i]` matches `p[:j]`. If `p[j-1] == '*'` (unit `x*` with `x = p[j-2]`): zero copies $dp[i][j-2]$, or one more copy $dp[i-1][j]$ if `x` matches `s[i-1]`. Otherwise $dp[i-1][j-1]$ and `p[j-1]` matches `s[i-1]` (`'.'` matches anything). Base row: $dp[0][j]$ is True only for prefixes like `a*b*c*`.

**Complexity.** $O(mn)$ time and space (one row possible). Top-down memo on $(i, j)$ is equivalent.

**Pitfalls.** Treating `'*'` as a standalone wildcard (it binds to the previous element); missing the empty-string base row (`""` vs `"a*b*"`); greedy consumption of `x*` fails (`"aaa"` vs `"a*a"`); unmemoized backtracking is exponential on `"aaaa…"` vs `"a*a*a*…b"`. Wildcard matching (LC 44) has `'*'` = any sequence: different recurrence.""",
        "links": [{"label": "LeetCode 10", "url": "https://leetcode.com/problems/regular-expression-matching/"}],
    },

    # ------------------------------------------------------------------ DP: intervals & advanced
    {
        "id": "dsa-b-burst-balloons",
        "type": "code",
        "track": "dsa",
        "concept": "DP: intervals & advanced",
        "title": "Burst balloons",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Implement `max_coins(nums: List[int]) -> int`.

Balloons in a row carry numbers `nums[i] >= 0`. Bursting balloon `i` earns `left * nums[i] * right`, where `left` and `right` are the numbers on its **current** neighbours (treat a missing neighbour as `1`); the balloon then disappears and its neighbours become adjacent. Burst all balloons in the best order and return the maximum total.

**Example**
```
max_coins([3, 1, 5, 8])  ->  167
# burst 1: 3*1*5, then 5: 3*5*8, then 3: 1*3*8, then 8: 1*8*1  ->  15+120+24+8
```

**Constraints:** `1 <= len(nums) <= 300`, `0 <= nums[i] <= 100`.""",
        "starter": "def max_coins(nums):\n    pass\n",
        "solution": """def max_coins(nums):
    a = [1] + list(nums) + [1]
    n = len(a)
    dp = [[0] * n for _ in range(n)]   # dp[l][r]: best for balloons strictly between l and r
    for length in range(2, n):
        for l in range(n - length):
            r = l + length
            best = 0
            for k in range(l + 1, r):  # k = LAST balloon burst in (l, r)
                v = dp[l][k] + dp[k][r] + a[l] * a[k] * a[r]
                if v > best:
                    best = v
            dp[l][r] = best
    return dp[0][n - 1]
""",
        "tests": [
            {"call": "max_coins([3, 1, 5, 8])", "expect": "167"},
            {"call": "max_coins([1, 5])", "expect": "10"},
            {"call": "max_coins([5])", "expect": "5", "hidden": True},
            {"call": "max_coins([0, 0])", "expect": "0", "hidden": True},
            {"call": "max_coins([7, 9, 8, 0, 7, 1, 3, 5, 5, 2, 3])", "expect": "1654", "hidden": True},
            {"call": "max_coins([(i * 7) % 11 for i in range(40)])", "expect": "15446", "hidden": True},
        ],
        "hints": ["Choosing the first balloon to burst makes the two sides interact. What if you choose the last one instead?",
                  "Pad with 1 on both ends; dp[l][r] over open intervals."],
        "answer": r"""**Approach.** Pad: `a = [1] + nums + [1]`. Let $dp[l][r]$ be the best score for bursting every balloon strictly between $l$ and $r$. Choose the **last** balloon $k$ to burst in that open interval: at that moment its neighbours are exactly $a_l$ and $a_r$, and the two sides $(l,k)$, $(k,r)$ are independent. $dp[l][r] = \max_{l<k<r} dp[l][k] + dp[k][r] + a_l a_k a_r$; fill by increasing interval length; answer $dp[0][n+1]$.

**Complexity.** $O(n^3)$ time, $O(n^2)$ space.

**Pitfall.** Recursing on the *first* balloon burst: after it disappears the neighbours of the remaining balloons change, so subproblems are not independent, and the natural recursion is exponential or wrong. This "last action in the interval" trick also solves min cost to merge stones and optimal BST.""",
        "links": [{"label": "LeetCode 312", "url": "https://leetcode.com/problems/burst-balloons/"}],
    },
    {
        "id": "dsa-b-min-cost-cut-stick",
        "type": "code",
        "track": "dsa",
        "concept": "DP: intervals & advanced",
        "title": "Minimum cost to cut a stick",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Implement `min_cost(n: int, cuts: List[int]) -> int`.

A stick spans positions `0..n`. You must cut it at every position in `cuts` (distinct, strictly between 0 and n), in an order of your choosing. Each cut costs the **current length of the piece being cut**. Return the minimum total cost.

**Example**
```
min_cost(7, [1, 3, 4, 5])  ->  16      # order 3, 5, 1, 4: 7 + 4 + 3 + 2
```

**Constraints:** `2 <= n <= 10^6`, `1 <= len(cuts) <= min(n - 1, 100)`.""",
        "starter": "def min_cost(n, cuts):\n    pass\n",
        "solution": """def min_cost(n, cuts):
    c = [0] + sorted(cuts) + [n]
    m = len(c)
    dp = [[0] * m for _ in range(m)]   # dp[i][j]: cost of all cuts strictly between c[i] and c[j]
    for length in range(2, m):
        for i in range(m - length):
            j = i + length
            dp[i][j] = c[j] - c[i] + min(dp[i][k] + dp[k][j] for k in range(i + 1, j))
    return dp[0][m - 1]
""",
        "tests": [
            {"call": "min_cost(7, [1, 3, 4, 5])", "expect": "16"},
            {"call": "min_cost(9, [5, 6, 1, 4, 2])", "expect": "22"},
            {"call": "min_cost(2, [1])", "expect": "2", "hidden": True},
            {"call": "min_cost(10, [9, 1])", "expect": "19", "hidden": True},
            {"call": "min_cost(30, [13, 25, 16, 20, 26, 5, 27, 8, 23, 14, 6, 15, 21, 24, 29, 1, 19, 9, 3])", "expect": "127", "hidden": True},
            {"call": "min_cost(1000000, [(i * 7919) % 999999 + 1 for i in range(1, 101)])", "expect": "6022857", "hidden": True},
        ],
        "hints": ["Sort the cuts and add the endpoints 0 and n.",
                  "dp over pairs of cut indices: pick the first cut made inside the segment."],
        "answer": r"""**Approach.** Sort the cuts and add the endpoints: $c = [0, \text{sorted cuts}, n]$. $dp[i][j]$ = min cost to make every cut strictly between $c_i$ and $c_j$. The first cut $k$ inside the piece costs its length $c_j - c_i$ regardless of choice, then the two sides are independent: $dp[i][j] = (c_j - c_i) + \min_{i<k<j} (dp[i][k] + dp[k][j])$, with $dp[i][i+1] = 0$. Fill by increasing $j-i$.

**Complexity.** $O(m^3)$ time and $O(m^2)$ space for $m$ cuts, independent of $n$.

**Pitfalls.** Indexing the DP by stick positions ($n$ up to $10^6$) instead of cut indices; forgetting to sort; greedy "cut nearest the middle" is not optimal. Same matrix-chain-style template as burst balloons and merging stones (where Knuth's optimization can reduce $O(m^3)$ to $O(m^2)$ when the quadrangle inequality holds).""",
        "links": [{"label": "LeetCode 1547", "url": "https://leetcode.com/problems/minimum-cost-to-cut-a-stick/"}],
    },
    {
        "id": "dsa-b-longest-increasing-path-matrix",
        "type": "code",
        "track": "dsa",
        "concept": "DP: intervals & advanced",
        "title": "Longest increasing path in a matrix",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Implement `longest_increasing_path(matrix: List[List[int]]) -> int`: the length (number of cells) of the longest path that moves up/down/left/right and visits **strictly increasing** values.

**Example**
```
longest_increasing_path([[9, 9, 4],
                         [6, 6, 8],
                         [2, 1, 1]])  ->  4      # 1 -> 2 -> 6 -> 9
```

**Constraints:** `1 <= rows, cols <= 200`, `0 <= matrix[r][c] <= 2^31 - 1`.""",
        "starter": "def longest_increasing_path(matrix):\n    pass\n",
        "solution": """def longest_increasing_path(matrix):
    R, C = len(matrix), len(matrix[0])
    cells = sorted(((matrix[r][c], r, c) for r in range(R) for c in range(C)), reverse=True)
    best = [[1] * C for _ in range(R)]   # longest path starting at (r, c)
    for v, r, c in cells:                 # larger values are finished first
        b = 1
        for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= nr < R and 0 <= nc < C and matrix[nr][nc] > v:
                if best[nr][nc] + 1 > b:
                    b = best[nr][nc] + 1
        best[r][c] = b
    return max(max(row) for row in best)
""",
        "tests": [
            {"call": "longest_increasing_path([[9, 9, 4], [6, 6, 8], [2, 1, 1]])", "expect": "4"},
            {"call": "longest_increasing_path([[3, 4, 5], [3, 2, 6], [2, 2, 1]])", "expect": "4"},
            {"call": "longest_increasing_path([[1]])", "expect": "1", "hidden": True},
            {"call": "longest_increasing_path([[7, 7], [7, 7]])", "expect": "1", "hidden": True},
            {"call": "longest_increasing_path([[r * 50 + c for c in range(50)] for r in range(50)])", "expect": "99", "hidden": True},
            {"call": "longest_increasing_path([[(r * 7 + c * 11) % 13 for c in range(9)] for r in range(9)])", "expect": "7", "hidden": True},
            {"call": "longest_increasing_path([[1, 2, 3, 4], [12, 13, 14, 5], [11, 16, 15, 6], [10, 9, 8, 7]])", "expect": "16", "hidden": True},
        ],
        "hints": ["Strictly increasing moves can never cycle, so the move graph is a DAG.",
                  "Memoize the longest path starting at each cell (or process cells in decreasing value order)."],
        "answer": r"""**Approach.** "Move to a strictly larger neighbour" defines a DAG, so the longest path is a DP over it: $L(r,c) = 1 + \max L(\text{larger neighbour})$. Compute with memoized DFS, by processing cells in decreasing value order (all larger neighbours are already final), or by Kahn-style peeling of sinks and counting layers.

**Complexity.** $O(RC)$ with memo DFS or peeling; $O(RC \log RC)$ with the sort. $O(RC)$ space.

**Pitfalls.** A per-path visited set as in ordinary DFS is unnecessary (strictness already rules out cycles); without memoization the search is exponential; recursive memo DFS on a spiral/snake matrix with a path of ~$4\cdot10^4$ cells exceeds Python's recursion limit, which is why the iterative orderings are safer.""",
        "links": [{"label": "LeetCode 329", "url": "https://leetcode.com/problems/longest-increasing-path-in-a-matrix/"}],
    },
    {
        "id": "dsa-b-stock-cooldown",
        "type": "code",
        "track": "dsa",
        "concept": "DP: intervals & advanced",
        "title": "Stock trading with cooldown (state machine DP)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement `max_profit(prices: List[int]) -> int`.

`prices[i]` is a stock's price on day `i`. You may complete any number of buy/sell transactions, holding at most one share at a time, but after you sell you must wait **one full day** before buying again (cooldown). Return the maximum profit.

**Example**
```
max_profit([1, 2, 3, 0, 2])  ->  3      # buy, sell, cooldown, buy, sell
```

**Constraints:** `1 <= len(prices) <= 5000`, `0 <= prices[i] <= 1000`.""",
        "starter": "def max_profit(prices):\n    pass\n",
        "solution": """def max_profit(prices):
    hold, sold, rest = -inf, 0, 0
    # hold: own a share; sold: sold today; rest: no share and free to buy
    for p in prices:
        hold, sold, rest = max(hold, rest - p), hold + p, max(rest, sold)
    return int(max(sold, rest))
""",
        "tests": [
            {"call": "max_profit([1, 2, 3, 0, 2])", "expect": "3"},
            {"call": "max_profit([1])", "expect": "0"},
            {"call": "max_profit([2, 1])", "expect": "0", "hidden": True},
            {"call": "max_profit([1, 2, 4])", "expect": "3", "hidden": True},
            {"call": "max_profit([6, 1, 6, 4, 3, 0, 2])", "expect": "7", "hidden": True},
            {"call": "max_profit([1, 3, 1, 3, 1, 3])", "expect": "4", "hidden": True},
            {"call": "max_profit([(i * 37) % 101 for i in range(300)])", "expect": "4070", "hidden": True},
        ],
        "hints": ["Model each day's end as one of three states: holding, just sold, or resting.",
                  "You can only buy from the resting state."],
        "answer": r"""**Approach.** State machine over days: `hold` (own a share), `sold` (sold today, so tomorrow is cooldown), `rest` (no share, free to buy). Transitions: $hold' = \max(hold,\ rest - p)$, $sold' = hold + p$, $rest' = \max(rest,\ sold)$; answer $\max(sold, rest)$. Equivalent two-array form: $buy[i] = \max(buy[i-1],\ free[i-2] - p_i)$.

**Complexity.** $O(n)$ time, $O(1)$ space.

**Pitfalls.** Buying from yesterday's `sold` violates the cooldown (use $i-2$ in the two-state form); updating the variables sequentially instead of simultaneously reads today's values. The same state-machine template covers the transaction-fee, at-most-$k$-transactions ($O(nk)$ states) and single-transaction variants.""",
        "links": [{"label": "LeetCode 309", "url": "https://leetcode.com/problems/best-time-to-buy-and-sell-stock-with-cooldown/"}],
    },
    {
        "id": "dsa-b-tsp-bitmask",
        "type": "code",
        "track": "dsa",
        "concept": "DP: intervals & advanced",
        "title": "Travelling salesman via bitmask DP (Held-Karp)",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Implement `tsp(dist: List[List[int]]) -> int`.

`dist` is an `n x n` matrix of non-negative integers; `dist[i][j]` is the cost of going from city `i` to city `j` (it may differ from `dist[j][i]`). Return the minimum cost of a tour that starts at city `0`, visits every other city exactly once, and returns to `0`. For `n == 1` the answer is `0`.

**Example**
```
tsp([[0, 10, 15, 20],
     [10, 0, 35, 25],
     [15, 35, 0, 30],
     [20, 25, 30, 0]])  ->  80      # 0 -> 1 -> 3 -> 2 -> 0
```

**Constraints:** `1 <= n <= 10`, `0 <= dist[i][j] <= 1000`, `dist[i][i] = 0`.""",
        "starter": "def tsp(dist):\n    pass\n",
        "solution": """def tsp(dist):
    n = len(dist)
    if n == 1:
        return 0
    FULL = 1 << n
    dp = [[inf] * n for _ in range(FULL)]   # dp[mask][v]: start 0, visited mask, now at v
    dp[1][0] = 0
    for mask in range(1, FULL, 2):           # masks that contain city 0
        row = dp[mask]
        for u in range(n):
            cu = row[u]
            if cu == inf:
                continue
            for v in range(n):
                if mask >> v & 1:
                    continue
                nm = mask | (1 << v)
                if cu + dist[u][v] < dp[nm][v]:
                    dp[nm][v] = cu + dist[u][v]
    return min(dp[FULL - 1][u] + dist[u][0] for u in range(1, n))
""",
        "tests": [
            {"call": "tsp([[0, 10, 15, 20], [10, 0, 35, 25], [15, 35, 0, 30], [20, 25, 30, 0]])", "expect": "80"},
            {"call": "tsp([[0]])", "expect": "0"},
            {"call": "tsp([[0, 3], [5, 0]])", "expect": "8", "hidden": True},
            {"call": "tsp([[0, 1, 100], [100, 0, 1], [1, 100, 0]])", "expect": "3", "hidden": True},
            {"call": "tsp([[0 if i == j else (i * 31 + j * 17) % 23 + 1 for j in range(10)] for i in range(10)])", "expect": "31", "hidden": True},
            {"call": "tsp([[0 if i == j else (i * 7 + j * 3) % 19 + 2 for j in range(8)] for i in range(8)])", "expect": "49", "hidden": True},
        ],
        "hints": ["Brute force is (n-1)! tours. What do you actually need to know about a partial tour to extend it?",
                  "Only the set of visited cities and the current city: dp[mask][v]."],
        "answer": r"""**Approach (Held-Karp).** A partial tour's future depends only on the set of visited cities and the current city. $dp[\{0\}][0] = 0$; $dp[S \cup \{v\}][v] = \min_{u \in S} dp[S][u] + d(u, v)$; answer $\min_{v\neq 0} dp[\text{all}][v] + d(v, 0)$. Iterating masks in increasing numeric order is a valid topological order (adding a bit increases the mask).

**Complexity.** $O(2^n n^2)$ time, $O(2^n n)$ space. At $n=10$: ~$10^5$ transitions vs $9! \approx 3.6\cdot10^5$ tours; at $n=20$: $4\cdot10^8$ vs $1.2\cdot10^{17}$.

**Pitfalls.** Forgetting the return edge to 0; masks that omit the start city; $n=1$. Related bitmask DPs: shortest path visiting all nodes (BFS over (node, mask), LC 847), shortest superstring (LC 943), assignment problems with $dp[\text{mask}]$ over used workers.""",
        "links": [{"label": "Held-Karp algorithm (Wikipedia)", "url": "https://en.wikipedia.org/wiki/Held%E2%80%93Karp_algorithm"}],
    },
]


# ---------------------------------------------------------------------------------------------
# Quality pass 2026-12-02: items added from NeetCode 150 / Grind 169 / company-frequency gaps.
# Expected values come from the independent brute forces below, never from the reference solutions.
# ---------------------------------------------------------------------------------------------
import random as _rnd_b
import heapq as _hq_b
from collections import defaultdict as _dd_b, deque as _dq_b
from math import comb as _comb_b

_RB = _rnd_b.Random(20261204)


def _bc(fn, *args):
    return f"{fn}(" + ", ".join(repr(a) for a in args) + ")"


def _bt(call, expected, hidden=False, **kw):
    d = {"call": call, "expect": repr(expected)}
    if hidden:
        d["hidden"] = True
    d.update(kw)
    return d


def _bk(call, check, hidden=False):
    d = {"call": call, "check": check}
    if hidden:
        d["hidden"] = True
    return d


_B_SRC_NEETCODE = "https://neetcode.io/practice"
_B_SRC_GRIND = "https://www.techinterviewhandbook.org/grind75?mode=all&grouping=topics"
_B_SRC_FREQ = "https://github.com/liquidslr/leetcode-company-wise-problems"
_B_LINK_NEETCODE = {"label": "Source: NeetCode 150", "url": _B_SRC_NEETCODE}
_B_LINK_GRIND = {"label": "Source: Grind 169", "url": _B_SRC_GRIND}
_B_LINK_FREQ = {"label": "Source: company-frequency lists", "url": _B_SRC_FREQ}


# ----- topological sort
def _pc3_relax(n, rel, time):
    # Independent: repeated edge relaxation (Bellman-Ford style) until finish times stop changing.
    fin = list(time)
    changed = True
    while changed:
        changed = False
        for u, v in rel:
            if fin[u - 1] + time[v - 1] > fin[v - 1]:
                fin[v - 1] = fin[u - 1] + time[v - 1]
                changed = True
    return max(fin)


def _rand_dag(n, m):
    order = list(range(1, n + 1))
    _RB.shuffle(order)
    edges = set()
    while len(edges) < m:
        a, b = sorted(_RB.sample(range(n), 2))
        edges.add((order[a], order[b]))
    return [list(e) for e in edges]


def _safe_brute(graph):
    n = len(graph)

    def reach(src):                 # nodes reachable from src via >= 1 edge
        seen, st = set(), list(graph[src])
        while st:
            v = st.pop()
            if v not in seen:
                seen.add(v)
                st.extend(graph[v])
        return seen
    R = [reach(v) for v in range(n)]
    on_cycle = {v for v in range(n) if v in R[v]}
    return [v for v in range(n) if v not in on_cycle and not (R[v] & on_cycle)]


def _rand_digraph(n, p):
    return [sorted(v for v in range(n) if _RB.random() < p) for _ in range(n)]


# ----- shortest paths
def _ways_enum(n, roads):
    # Tiny graphs: enumerate every simple path from 0 to n-1.
    adj = _dd_b(list)
    for u, v, w in roads:
        adj[u].append((v, w))
        adj[v].append((u, w))
    best, cnt = [None], [0]

    def dfs(u, d, seen):
        if u == n - 1:
            if best[0] is None or d < best[0]:
                best[0], cnt[0] = d, 1
            elif d == best[0]:
                cnt[0] += 1
            return
        for v, w in adj[u]:
            if v not in seen:
                seen.add(v)
                dfs(v, d + w, seen)
                seen.discard(v)
    dfs(0, 0, {0})
    return cnt[0] % (10 ** 9 + 7)


def _ways_bf(n, roads):
    # Bellman-Ford distances, then count along the shortest-path DAG in distance order.
    INF = float("inf")
    dist = [INF] * n
    dist[0] = 0
    for _ in range(n):
        for u, v, w in roads:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
            if dist[v] + w < dist[u]:
                dist[u] = dist[v] + w
    ways = [0] * n
    ways[0] = 1
    for u in sorted(range(n), key=lambda x: dist[x]):
        for a, b, w in roads:
            for x, y in ((a, b), (b, a)):
                if x == u and dist[x] + w == dist[y]:
                    ways[y] += ways[u]
    return ways[n - 1] % (10 ** 9 + 7)


def _rand_conn_weighted(n, extra, wmax):
    roads, seen = [], set()
    for v in range(1, n):
        u = _RB.randrange(v)
        roads.append([u, v, _RB.randint(1, wmax)])
        seen.add((u, v))
    while len(roads) < n - 1 + extra:
        u, v = sorted(_RB.sample(range(n), 2))
        if (u, v) not in seen:
            seen.add((u, v))
            roads.append([u, v, _RB.randint(1, wmax)])
    _RB.shuffle(roads)
    return roads


def _lattice(k):
    roads = []
    for r in range(k):
        for c in range(k):
            if c + 1 < k:
                roads.append([r * k + c, r * k + c + 1, 1])
            if r + 1 < k:
                roads.append([r * k + c, (r + 1) * k + c, 1])
    return roads


_ARROWS = {1: (0, 1), 2: (0, -1), 3: (1, 0), 4: (-1, 0)}


def _arrow_bf(grid):
    # Bellman-Ford style relaxation over all cells until nothing improves.
    R, C = len(grid), len(grid[0])
    INF = float("inf")
    d = [[INF] * C for _ in range(R)]
    d[0][0] = 0
    changed = True
    while changed:
        changed = False
        for r in range(R):
            for c in range(C):
                if d[r][c] == INF:
                    continue
                for sign, (dr, dc) in _ARROWS.items():
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < R and 0 <= nc < C:
                        nd = d[r][c] + (grid[r][c] != sign)
                        if nd < d[nr][nc]:
                            d[nr][nc] = nd
                            changed = True
    return d[R - 1][C - 1]


def _arrow_dijkstra(grid):
    R, C = len(grid), len(grid[0])
    INF = float("inf")
    d = [[INF] * C for _ in range(R)]
    d[0][0] = 0
    pq = [(0, 0, 0)]
    while pq:
        x, r, c = _hq_b.heappop(pq)
        if x > d[r][c]:
            continue
        for sign, (dr, dc) in _ARROWS.items():
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C:
                nd = x + (grid[r][c] != sign)
                if nd < d[nr][nc]:
                    d[nr][nc] = nd
                    _hq_b.heappush(pq, (nd, nr, nc))
    return d[R - 1][C - 1]


def _rand_arrows(R, C):
    return [[_RB.randint(1, 4) for _ in range(C)] for _ in range(R)]


# ----- BFS on states
def _obst_dp(grid, k):
    # f[cell] = fewest obstacles entered on a walk of <= s steps; first s with f[target] <= k.
    R, C = len(grid), len(grid[0])
    INF = float("inf")
    f = [[INF] * C for _ in range(R)]
    f[0][0] = 0
    if R == 1 and C == 1:
        return 0
    for s in range(1, R * C + 1):
        g = [row[:] for row in f]
        for r in range(R):
            for c in range(C):
                for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                    if 0 <= nr < R and 0 <= nc < C and f[nr][nc] + grid[r][c] < g[r][c]:
                        g[r][c] = f[nr][nc] + grid[r][c]
        f = g
        if f[R - 1][C - 1] <= k:
            return s
    return -1


def _rand_obst(R, C, p):
    g = [[1 if _RB.random() < p else 0 for _ in range(C)] for _ in range(R)]
    g[0][0] = g[R - 1][C - 1] = 0
    return g


# ----- bridges and Euler paths
def _bridges_brute(n, edges):
    def connected(skip):
        adj = _dd_b(list)
        for i, (u, v) in enumerate(edges):
            if i != skip:
                adj[u].append(v)
                adj[v].append(u)
        seen, st = {0}, [0]
        while st:
            x = st.pop()
            for y in adj[x]:
                if y not in seen:
                    seen.add(y)
                    st.append(y)
        return len(seen) == n
    return sorted(sorted(e) for i, e in enumerate(edges) if not connected(i))


def _rand_conn_graph(n, extra):
    edges, seen = [], set()
    for v in range(1, n):
        u = _RB.randrange(v)
        edges.append([u, v])
        seen.add((u, v))
    while len(edges) < n - 1 + extra:
        u, v = sorted(_RB.sample(range(n), 2))
        if (u, v) not in seen:
            seen.add((u, v))
            edges.append([u, v])
    _RB.shuffle(edges)
    return [e if _RB.random() < 0.5 else e[::-1] for e in edges]


def _itin_brute(tickets):
    adj = _dd_b(list)
    for a, b in tickets:
        adj[a].append(b)
    for a in adj:
        adj[a].sort()
    used = {a: [False] * len(adj[a]) for a in adj}
    path, total = ["JFK"], len(tickets)

    def dfs(u):
        if len(path) == total + 1:
            return True
        prev = None
        for i, v in enumerate(adj.get(u, [])):
            if used[u][i] or v == prev:
                continue
            prev = v
            used[u][i] = True
            path.append(v)
            if dfs(v):
                return True
            path.pop()
            used[u][i] = False
        return False

    dfs("JFK")
    return path


def _rand_itin(m, airports):
    walk = ["JFK"] + [_RB.choice(airports) for _ in range(m)]
    tickets = [[a, b] for a, b in zip(walk, walk[1:]) if a != b]
    _RB.shuffle(tickets)
    return tickets


# ----- union-find
def _div_bfs(equations, values, queries):
    adj = _dd_b(list)
    for (a, b), v in zip(equations, values):
        adj[a].append((b, v))
        adj[b].append((a, 1.0 / v))
    out = []
    for c, d in queries:
        if c not in adj or d not in adj:
            out.append(-1.0)
            continue
        seen, q, ans = {c}, _dq_b([(c, 1.0)]), -1.0
        while q:
            x, prod = q.popleft()
            if x == d:
                ans = prod
                break
            for y, w in adj[x]:
                if y not in seen:
                    seen.add(y)
                    q.append((y, prod * w))
        out.append(ans)
    return out


def _rand_division(nv, ne, nq):
    names = ["v%d" % i for i in range(nv)]
    val = {x: _RB.choice([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]) * _RB.choice([1, 1, 10]) for x in names}
    eqs, vals = [], []
    for _ in range(ne):
        a, b = _RB.sample(names, 2)
        eqs.append([a, b])
        vals.append(val[a] / val[b])
    qs = [[_RB.choice(names + ["zz"]), _RB.choice(names + ["zz"])] for _ in range(nq)]
    return eqs, vals, qs


# ----- DP
def _pk_assign(nums, k):
    # Tiny n: try every assignment of elements to k buckets.
    total = sum(nums)
    if total % k:
        return False
    t = total // k
    sums = [0] * k

    def go(i):
        if i == len(nums):
            return all(s == t for s in sums)
        for b in range(k):
            if sums[b] + nums[i] <= t:
                sums[b] += nums[i]
                if go(i + 1):
                    return True
                sums[b] -= nums[i]
        return False
    return go(0)


def _pk_cover(nums, k):
    # Independent: list every subset with the target sum, then DP over unions of disjoint ones.
    total, n = sum(nums), len(nums)
    if total % k:
        return False
    t = total // k
    good = [m for m in range(1, 1 << n) if sum(nums[i] for i in range(n) if m >> i & 1) == t]
    reach = bytearray(1 << n)
    reach[0] = 1
    for m in range(1 << n):
        if not reach[m] or m == (1 << n) - 1:
            continue
        low = next(i for i in range(n) if not m >> i & 1)
        for g in good:
            if g >> low & 1 and not g & m:
                reach[m | g] = 1
    return bool(reach[(1 << n) - 1])


def _job_brute(s, e, p):
    n, best = len(s), 0
    for m in range(1 << n):
        idx = [i for i in range(n) if m >> i & 1]
        idx.sort(key=lambda i: s[i])
        if all(e[a] <= s[b] for a, b in zip(idx, idx[1:])):
            best = max(best, sum(p[i] for i in idx))
    return best


def _job_by_start(s, e, p):
    # Mirror formulation: sort by start, dp from the right, next compatible job by bisect on starts.
    import bisect as _bs
    jobs = sorted(zip(s, e, p))
    starts = [x for x, _, _ in jobs]
    n = len(jobs)
    dp = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        j = _bs.bisect_left(starts, jobs[i][1])
        dp[i] = max(dp[i + 1], jobs[i][2] + dp[j])
    return dp[0]


def _rand_jobs(n, horizon, maxlen, maxp):
    s = [_RB.randint(1, horizon) for _ in range(n)]
    e = [x + _RB.randint(1, maxlen) for x in s]
    p = [_RB.randint(1, maxp) for _ in range(n)]
    return s, e, p


# ----- pre-generated cases (block B)
_PC3_SMALL = []
for _n in (6, 9, 12, 40):
    _rel = _rand_dag(_n, _n + _n // 2)
    _tm = [_RB.randint(1, 9) for _ in range(_n)]
    _PC3_SMALL.append((_n, _rel, _tm))
_PC3_CHAIN_N = 3000
_SAFE_RAND = [_rand_digraph(_RB.randint(5, 30), _RB.choice([0.05, 0.1, 0.15])) for _ in range(6)]
_WAYS_TINY = [(_n, _rand_conn_weighted(_n, _RB.randint(2, 6), 3)) for _n in (4, 6, 7, 8)]
_WAYS_MED = (60, _rand_conn_weighted(60, 120, 4))
_ARROW_SMALL = [_rand_arrows(_RB.randint(1, 8), _RB.randint(1, 8)) for _ in range(6)]
_ARROW_BIG = _rand_arrows(100, 100)
_ARROW_BIG_EXP = _arrow_dijkstra(_ARROW_BIG)
_OBST_SMALL = [(_rand_obst(_RB.randint(2, 7), _RB.randint(2, 7), 0.4), _RB.randint(0, 3)) for _ in range(8)]
_OBST_BIG = _rand_obst(40, 40, 0.45)
_OBST_BIG_EXP = _obst_dp(_OBST_BIG, 5)
_BR_RAND = [(_n, _rand_conn_graph(_n, _RB.randint(0, _n // 2))) for _n in (8, 15, 30)]
_BR_PATH = [[i, i + 1] for i in range(599)]
_ITIN_RAND = [_rand_itin(_RB.randint(4, 12), ["JFK", "ATL", "SFO", "LHR"]) for _ in range(5)]
_ITIN_MED = _rand_itin(150, ["JFK", "AAA", "BBB", "CCC", "DDD", "EEE"])
_DIV_RAND = _rand_division(12, 9, 30)
_PK_SMALL = [([_RB.randint(1, 9) for _ in range(_RB.randint(2, 9))], _RB.randint(2, 4)) for _ in range(10)]
_PK_BIG_YES = [3, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 7, 8, 9, 9]        # sum 84, k = 4 -> 21
_PK_BIG_NO = [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 5]        # sum 36, k = 4 -> 9
_PK_BIG_NO2 = [10, 10, 10, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 4, 4, 4]    # sum 108, k = 6 -> 18
_JOB_SMALL = [_rand_jobs(_RB.randint(1, 11), 20, 8, 30) for _ in range(6)]
_JOB_BIG = _rand_jobs(30000, 10 ** 6, 5000, 10 ** 4)
_JOB_BIG_EXP = _job_by_start(*_JOB_BIG)

NEW_GRAPH_ITEMS = [
    # ------------------------------------------------------------------ Graphs: topological sort
    {
        "id": "dsa-b-parallel-courses-iii",
        "type": "code",
        "track": "dsa",
        "concept": "Graphs: topological sort",
        "title": "Parallel courses III (critical path in a DAG)",
        "difficulty": "hard",
        "priority": 2,
        "source": _B_SRC_FREQ,
        "prompt": r"""Implement `minimum_time(n: int, relations: List[List[int]], time: List[int]) -> int`.

Courses are numbered `1..n`; course `i` takes `time[i-1]` months. A relation `[a, b]` means `a` must be **finished** before `b` can start. Any number of courses can run at the same time. The relations form a DAG. Return the minimum number of months needed to finish every course.

**Example**
```
minimum_time(4, [[1, 2], [1, 3], [2, 4], [3, 4]], [2, 3, 1, 4])  ->  9
# course 1 ends at 2, course 2 at 5, course 3 at 3, course 4 starts at 5 and ends at 9
```

**Constraints:** $1 \le n \le 5\cdot 10^4$, $0 \le$ `len(relations)` $\le 5\cdot 10^4$, `time[i]` in $[1, 10^4]$. Chains can be thousands of courses long (mind Python's recursion limit).""",
        "starter": "def minimum_time(n, relations, time):\n    pass\n",
        "solution": r'''def minimum_time(n, relations, time):
    adj = [[] for _ in range(n)]
    indeg = [0] * n
    for a, b in relations:
        adj[a - 1].append(b - 1)
        indeg[b - 1] += 1
    start = [0] * n                     # earliest start = latest finish among prerequisites
    q = deque(i for i in range(n) if indeg[i] == 0)
    best = 0
    while q:
        u = q.popleft()
        fin = start[u] + time[u]
        best = max(best, fin)
        for v in adj[u]:
            start[v] = max(start[v], fin)
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return best
''',
        "tests": [
            _bt("minimum_time(4, [[1, 2], [1, 3], [2, 4], [3, 4]], [2, 3, 1, 4])", _pc3_relax(4, [[1, 2], [1, 3], [2, 4], [3, 4]], [2, 3, 1, 4])),
            _bt("minimum_time(3, [], [4, 7, 2])", _pc3_relax(3, [], [4, 7, 2])),
            _bt("minimum_time(5, [[1, 5], [2, 5], [3, 5], [3, 4], [4, 5]], [1, 2, 3, 4, 5])", _pc3_relax(5, [[1, 5], [2, 5], [3, 5], [3, 4], [4, 5]], [1, 2, 3, 4, 5]), hidden=True),
        ] + [
            _bt(_bc("minimum_time", n_, rel_, tm_), _pc3_relax(n_, rel_, tm_), hidden=True) for n_, rel_, tm_ in _PC3_SMALL
        ] + [
            _bt(f"minimum_time({_PC3_CHAIN_N}, [[i, i + 1] for i in range(1, {_PC3_CHAIN_N})], [i % 7 + 1 for i in range({_PC3_CHAIN_N})])",
                sum(i % 7 + 1 for i in range(_PC3_CHAIN_N)), hidden=True),
        ],
        "answer": r"""**Approach.** With unlimited parallelism, a course starts as soon as its last prerequisite finishes:
$$\text{finish}(v) = \text{time}(v) + \max_{u \to v} \text{finish}(u).$$
The answer is the largest finish time, i.e. the **longest (critical) path** in the DAG weighted by node times. Evaluate the recurrence in topological order with Kahn's algorithm, pushing each finished course's time into its successors' start times.

**Complexity.** $O(n + E)$ time and space.

**Pitfalls.**
- Adding the *predecessor's* time instead of the course's own.
- Returning the finish time of the last course popped instead of the maximum over all courses.
- Recursive memoised DFS is correct but recurses once per course on a long chain (3000-deep test).
- Longest path is NP-hard in general graphs; it is linear here only because the graph is acyclic.

**Variants.**
- With at most $k$ courses per semester (Parallel Courses II), the problem becomes NP-hard. Small $n$ needs bitmask DP, and the greedy "take the most urgent" is wrong.
- Counting semesters with unit times is BFS by levels.
- Project scheduling (CPM/PERT) and the critical path of a compute graph are the same computation.""",
        "hints": ["finish(v) = time(v) + max finish over v's prerequisites.",
                  "Evaluate that in topological order (Kahn's queue); the answer is the max finish, not the last one popped."],
        "links": [{"label": "LeetCode 2050", "url": "https://leetcode.com/problems/parallel-courses-iii/"}, _B_LINK_FREQ],
    },
    {
        "id": "dsa-b-eventual-safe-states",
        "type": "code",
        "track": "dsa",
        "concept": "Graphs: topological sort",
        "title": "Find eventual safe states (reverse-graph Kahn)",
        "difficulty": "medium",
        "priority": 2,
        "source": _B_SRC_FREQ,
        "prompt": r"""Implement `eventual_safe_nodes(graph: List[List[int]]) -> List[int]`.

`graph[i]` lists the nodes that node `i` has a directed edge to. A node is **terminal** if it has no outgoing edges, and **safe** if every path starting from it ends at a terminal node (equivalently, no path from it reaches a cycle). Return all safe nodes in increasing order.

**Example**
```
eventual_safe_nodes([[1], [2], [0], [4], [], [3, 4]])  ->  [3, 4, 5]
# 0 -> 1 -> 2 -> 0 is a cycle; 4 is terminal; 3 and 5 only lead to 4
```

**Constraints:** $1 \le n \le 10^4$, up to $4\cdot 10^4$ edges, self-loops possible, each `graph[i]` sorted without duplicates. Paths can be thousands of nodes long (mind recursion depth).""",
        "starter": "def eventual_safe_nodes(graph):\n    pass\n",
        "solution": r'''def eventual_safe_nodes(graph):
    n = len(graph)
    rev = [[] for _ in range(n)]
    out_deg = [len(nb) for nb in graph]
    for u, nbrs in enumerate(graph):
        for v in nbrs:
            rev[v].append(u)
    q = deque(i for i in range(n) if out_deg[i] == 0)     # terminals are safe
    safe = [False] * n
    while q:
        v = q.popleft()
        safe[v] = True
        for u in rev[v]:                 # u loses one edge into the safe set
            out_deg[u] -= 1
            if out_deg[u] == 0:          # all of u's edges lead to safe nodes
                q.append(u)
    return [i for i in range(n) if safe[i]]
''',
        "tests": [
            _bt("eventual_safe_nodes([[1], [2], [0], [4], [], [3, 4]])", _safe_brute([[1], [2], [0], [4], [], [3, 4]])),
            _bt("eventual_safe_nodes([[1, 2], [2, 3], [5], [0], [5], [], []])", _safe_brute([[1, 2], [2, 3], [5], [0], [5], [], []]), hidden=True),
            _bt("eventual_safe_nodes([[1, 2, 3, 4], [1, 2], [3, 4], [0, 4], []])", _safe_brute([[1, 2, 3, 4], [1, 2], [3, 4], [0, 4], []])),
            _bt("eventual_safe_nodes([[0]])", _safe_brute([[0]]), hidden=True),
            _bt("eventual_safe_nodes([[]])", _safe_brute([[]]), hidden=True),
            _bt("eventual_safe_nodes([[1], [2], [], [1, 4], [3]])", _safe_brute([[1], [2], [], [1, 4], [3]]), hidden=True),
            _bt("[eventual_safe_nodes(g) for g in " + repr(_SAFE_RAND) + "]", [_safe_brute(g) for g in _SAFE_RAND], hidden=True),
            _bt("len(eventual_safe_nodes([[i + 1] for i in range(9999)] + [[]]))", 10000, hidden=True),
            _bt("eventual_safe_nodes([[i + 1] for i in range(4999)] + [[0]])", [], hidden=True),
        ],
        "answer": r"""**Approach (reverse Kahn).** Unsafe nodes are exactly those that can reach a cycle. Work backwards from the terminals:
1. Reverse every edge and set each node's counter to its *out*-degree.
2. Start a queue with the terminal nodes.
3. When a node is confirmed safe, decrement the counter of each of its predecessors.
4. A predecessor whose edges all lead into the safe set becomes safe.

Nodes on or leading into a cycle never reach 0.

**DFS alternative.** Three colours: white = unvisited, grey = on the current path, black = proven safe. A node is unsafe if DFS from it hits a grey node or an unsafe node. Grey nodes left on an aborted path stay unsafe. Write the DFS iteratively in Python for long paths.

**Complexity.** $O(V + E)$ time and space.

**Pitfalls.**
- Running Kahn on the forward graph (in-degrees) finds nodes not *reachable from* a cycle, which is the wrong set (`[[1],[2],[],[1,4],[3]]` separates them).
- Two-state DFS marks nodes on a cycle as "visited = safe".
- Self-loops are cycles.
- Return the nodes sorted.

**Pattern.** "Is every path from $v$ good?" is a fixpoint computed backwards from the sinks. Game-state retrograde analysis (cat and mouse) works the same way.""",
        "hints": ["A node is safe iff all of its out-edges lead to safe nodes; terminals are safe.",
                  "Reverse the edges and run Kahn's algorithm using out-degrees as the counters."],
        "links": [{"label": "LeetCode 802", "url": "https://leetcode.com/problems/find-eventual-safe-states/"}, _B_LINK_FREQ],
    },
    # ------------------------------------------------------------------ Graphs: shortest paths
    {
        "id": "dsa-b-count-shortest-paths",
        "type": "code",
        "track": "dsa",
        "concept": "Graphs: shortest paths",
        "title": "Count shortest paths (Dijkstra with path counts)",
        "difficulty": "medium",
        "priority": 2,
        "source": _B_SRC_FREQ,
        "prompt": r"""Implement `count_paths(n: int, roads: List[List[int]]) -> int`.

The undirected graph has nodes `0..n-1`; each road `[u, v, t]` connects `u` and `v` with travel time `t >= 1`. Return the number of different shortest-time routes from node `0` to node `n-1`, modulo $10^9 + 7$. Node `n-1` is reachable from `0`; there is at most one road between two nodes.

**Example**
```
count_paths(4, [[0, 1, 1], [0, 2, 1], [1, 3, 1], [2, 3, 1], [0, 3, 3]])  ->  2
# 0-1-3 and 0-2-3 take 2; the direct road takes 3
```

**Constraints:** $1 \le n \le 200$, up to $n(n-1)/2$ roads, $t \le 10^9$. Counts can be astronomically large (reduce modulo $10^9+7$).""",
        "starter": "def count_paths(n, roads):\n    pass\n",
        "solution": r'''def count_paths(n, roads):
    MOD = 10 ** 9 + 7
    adj = [[] for _ in range(n)]
    for u, v, w in roads:
        adj[u].append((v, w))
        adj[v].append((u, w))
    dist = [inf] * n
    ways = [0] * n
    dist[0], ways[0] = 0, 1
    pq = [(0, 0)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue                     # stale entry: u was finalised with a smaller distance
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:             # strictly better: forget the old count
                dist[v], ways[v] = nd, ways[u]
                heapq.heappush(pq, (nd, v))
            elif nd == dist[v]:          # another shortest way in
                ways[v] = (ways[v] + ways[u]) % MOD
    return ways[n - 1] % MOD
''',
        "tests": [
            _bt("count_paths(4, [[0, 1, 1], [0, 2, 1], [1, 3, 1], [2, 3, 1], [0, 3, 3]])", _ways_enum(4, [[0, 1, 1], [0, 2, 1], [1, 3, 1], [2, 3, 1], [0, 3, 3]])),
            _bt("count_paths(2, [[1, 0, 10]])", _ways_enum(2, [[1, 0, 10]])),
            _bt("count_paths(1, [])", 1, hidden=True),
            _bt("[count_paths(n, r) for n, r in " + repr(_WAYS_TINY) + "]", [_ways_enum(n_, r_) for n_, r_ in _WAYS_TINY], hidden=True),
            _bt(_bc("count_paths", *_WAYS_MED), _ways_bf(*_WAYS_MED), hidden=True),
            _bt("count_paths(144, " + repr(_lattice(12)) + ")", _comb_b(22, 11) % (10 ** 9 + 7), hidden=True),
            _bt("count_paths(1600, " + repr(_lattice(40)) + ")", _comb_b(78, 39) % (10 ** 9 + 7), hidden=True),
        ],
        "answer": r"""**Approach.** Dijkstra from node 0, carrying `ways[v]`, the number of shortest routes found so far, next to `dist[v]`. When relaxing `u -> v`:
- `d + w < dist[v]`: a strictly shorter route. Set `dist[v] = d + w` and **reset** `ways[v] = ways[u]`.
- `d + w == dist[v]`: one more set of shortest routes. Add `ways[v] += ways[u]`.

**Why it is correct.** Weights are positive, so every predecessor of $v$ on a shortest path has a strictly smaller distance and is popped (finalised) before $v$. Its count is therefore complete when it relaxes $v$.

**Complexity.** $O(E \log V)$ time, $O(V + E)$ space.

**Pitfalls.**
- Processing stale heap entries (`d > dist[u]`) adds the same `ways[u]` again and double-counts.
- Forgetting to reset the count on a strict improvement.
- Missing the modulo (a 40×40 unit grid has $\binom{78}{39} \approx 2.6\cdot 10^{22}$ shortest routes).
- Zero-weight edges break the "predecessors finish first" argument. Zero-weight cycles even make the count infinite.

**Generalises.** Any "count optimal solutions" question becomes DP over the shortest-path DAG, the edges with `dist[u] + w == dist[v]`, processed in distance order. The same layering with plain BFS counts shortest paths in unweighted graphs.""",
        "hints": ["Run Dijkstra and keep a count beside each distance.",
                  "Strict improvement: copy the count; tie: add the count. Skip stale heap entries so nothing is added twice."],
        "links": [{"label": "LeetCode 1976", "url": "https://leetcode.com/problems/number-of-ways-to-arrive-at-destination/"}, _B_LINK_FREQ],
    },
    {
        "id": "dsa-b-zero-one-bfs-grid",
        "type": "code",
        "track": "dsa",
        "concept": "Graphs: shortest paths",
        "title": "0-1 BFS: fewest arrow changes for a path through a grid",
        "difficulty": "hard",
        "priority": 2,
        "source": _B_SRC_FREQ,
        "prompt": r"""Implement `min_cost_valid_path(grid: List[List[int]]) -> int`.

Each cell holds an arrow: `1` right, `2` left, `3` down, `4` up. From a cell you may step to the neighbour its arrow points to for free; stepping to any other in-bounds neighbour costs 1 (you are repainting that cell's arrow). Return the minimum total cost to get from the top-left to the bottom-right cell.

**Example**
```
min_cost_valid_path([[1, 1, 3],
                     [2, 2, 2],
                     [3, 1, 1]])  ->  1
# (0,0) -> (0,1) -> (0,2) -> (1,2) all free; one paid step (1,2) -> (2,2)
```

**Constraints:** $1 \le$ rows, cols $\le 100$. Target $O(RC)$.""",
        "starter": "def min_cost_valid_path(grid):\n    pass\n",
        "solution": r'''def min_cost_valid_path(grid):
    R, C = len(grid), len(grid[0])
    moves = ((1, 0, 1), (2, 0, -1), (3, 1, 0), (4, -1, 0))   # (arrow, dr, dc)
    dist = [[inf] * C for _ in range(R)]
    dist[0][0] = 0
    dq = deque([(0, 0, 0)])
    while dq:
        d, r, c = dq.popleft()
        if d > dist[r][c]:
            continue                       # a cheaper copy was already processed
        if r == R - 1 and c == C - 1:
            return d
        for arrow, dr, dc in moves:
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C:
                w = 0 if grid[r][c] == arrow else 1
                if d + w < dist[nr][nc]:
                    dist[nr][nc] = d + w
                    if w == 0:
                        dq.appendleft((d, nr, nc))      # same distance: front
                    else:
                        dq.append((d + 1, nr, nc))      # one more: back
    return dist[R - 1][C - 1]
''',
        "tests": [
            _bt("min_cost_valid_path([[1, 1, 3], [2, 2, 2], [3, 1, 1]])", _arrow_bf([[1, 1, 3], [2, 2, 2], [3, 1, 1]])),
            _bt("min_cost_valid_path([[2, 2], [4, 4]])", _arrow_bf([[2, 2], [4, 4]])),
            _bt("min_cost_valid_path([[4]])", 0, hidden=True),
            _bt("min_cost_valid_path([[1, 1, 1, 1], [2, 2, 2, 2], [1, 1, 1, 1], [2, 2, 2, 2]])", _arrow_bf([[1, 1, 1, 1], [2, 2, 2, 2], [1, 1, 1, 1], [2, 2, 2, 2]]), hidden=True),
            _bt("[min_cost_valid_path(g) for g in " + repr(_ARROW_SMALL) + "]", [_arrow_bf(g) for g in _ARROW_SMALL], hidden=True),
            _bt(_bc("min_cost_valid_path", _ARROW_BIG), _ARROW_BIG_EXP, hidden=True),
        ],
        "answer": r"""**Approach.** Model it as a shortest path problem where every edge costs 0 (follow the arrow) or 1 (any other direction). Each cell is entered with some cost, and repainting a cell is counted on the step that leaves it.

With weights in $\{0, 1\}$, **0-1 BFS** replaces Dijkstra's heap with a deque. Push 0-edges to the front and 1-edges to the back. The deque then always holds at most two distinct distances, $d$ at the front and $d+1$ at the back, so pops come out in non-decreasing order, as in Dijkstra.

**Complexity.** $O(RC)$ time: each cell is improved at most twice, and each improvement costs $O(1)$. $O(RC)$ space.

**Pitfalls.**
- Plain BFS counting *steps* ignores the costs.
- Pushing 1-edges to the front breaks the ordering.
- Marking cells visited when *pushed* (as in plain BFS) is wrong here: a later 0-edge can still improve a cell that was pushed with cost $d+1$. Relax by comparing distances, and skip stale pops.
- Dijkstra with a heap is also correct ($O(RC\log RC)$), and it is the baseline to name first.

**Where 0-1 BFS appears.** Minimum obstacles to remove (LC 2290), and "minimum reversals to make a path" (reverse edges cost 1). In general, any state graph whose moves are either free or unit-cost.""",
        "hints": ["Edges cost 0 (follow the arrow) or 1 (any other direction): a shortest path with 0/1 weights.",
                  "Use a deque: push 0-cost moves to the front, 1-cost moves to the back, and relax by comparing distances."],
        "links": [{"label": "LeetCode 1368", "url": "https://leetcode.com/problems/minimum-cost-to-make-at-least-one-valid-path-in-a-grid/"}, _B_LINK_FREQ],
    },
    # ------------------------------------------------------------------ Graphs: BFS/DFS
    {
        "id": "dsa-b-grid-obstacle-elimination",
        "type": "code",
        "track": "dsa",
        "concept": "Graphs: BFS/DFS",
        "title": "Shortest grid path with k obstacle removals (BFS over states)",
        "difficulty": "hard",
        "priority": 3,
        "source": _B_SRC_FREQ,
        "prompt": r"""Implement `shortest_path_obstacles(grid: List[List[int]], k: int) -> int`.

`grid` holds `0` (empty) and `1` (obstacle). You move up, down, left or right, one step at a time, and may walk through at most `k` obstacle cells in total. Return the minimum number of steps from the top-left to the bottom-right cell, or `-1` if impossible. Both corner cells are `0`.

**Example**
```
grid = [[0, 1, 0, 0],
        [0, 1, 1, 0],
        [0, 0, 1, 0]]
shortest_path_obstacles(grid, 0)  ->  -1    # the free cells near the start are walled in
shortest_path_obstacles(grid, 1)  ->  5     # down, down, right, right (through (2,2)), right
```

**Constraints:** $1 \le$ rows, cols $\le 40$, $0 \le k \le$ rows·cols.""",
        "starter": "def shortest_path_obstacles(grid, k):\n    pass\n",
        "solution": r'''def shortest_path_obstacles(grid, k):
    R, C = len(grid), len(grid[0])
    if k >= R + C - 2:                       # enough removals to walk the Manhattan path
        return R + C - 2
    best = [[-1] * C for _ in range(R)]      # most removals left on any arrival so far
    best[0][0] = k
    q = deque([(0, 0, k)])
    steps = 0
    while q:
        for _ in range(len(q)):              # one BFS layer = one more step
            r, c, left = q.popleft()
            if r == R - 1 and c == C - 1:
                return steps
            for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= nr < R and 0 <= nc < C:
                    nl = left - grid[nr][nc]
                    if nl > best[nr][nc]:    # only useful if it arrives with more removals left
                        best[nr][nc] = nl
                        q.append((nr, nc, nl))
        steps += 1
    return -1
''',
        "tests": [
            _bt("shortest_path_obstacles([[0, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 0]], 0)", _obst_dp([[0, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 0]], 0)),
            _bt("shortest_path_obstacles([[0, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 0]], 1)", _obst_dp([[0, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 0]], 1)),
            _bt("shortest_path_obstacles([[0, 1, 1], [1, 1, 0], [1, 0, 0]], 1)", _obst_dp([[0, 1, 1], [1, 1, 0], [1, 0, 0]], 1), hidden=True),
            _bt("shortest_path_obstacles([[0, 0, 0], [1, 1, 0], [0, 0, 0], [0, 1, 1], [0, 0, 0]], 1)", _obst_dp([[0, 0, 0], [1, 1, 0], [0, 0, 0], [0, 1, 1], [0, 0, 0]], 1), hidden=True),
            _bt("shortest_path_obstacles([[0]], 0)", 0, hidden=True),
            _bt("shortest_path_obstacles([[0, 1, 0, 0, 0], [0, 1, 0, 1, 0], [0, 0, 0, 1, 0]], 0)", _obst_dp([[0, 1, 0, 0, 0], [0, 1, 0, 1, 0], [0, 0, 0, 1, 0]], 0), hidden=True),
            _bt("[shortest_path_obstacles(g, k) for g, k in " + repr(_OBST_SMALL) + "]", [_obst_dp(g, k_) for g, k_ in _OBST_SMALL], hidden=True),
            _bt(_bc("shortest_path_obstacles", _OBST_BIG, 5), _OBST_BIG_EXP, hidden=True),
            _bt(_bc("shortest_path_obstacles", _OBST_BIG, 1600), 78, hidden=True),
        ],
        "answer": r"""**Approach.** A cell alone is not a state: arriving with more removals left is strictly more useful. BFS over states `(r, c, removals_left)`. Every move costs one step, so BFS layers are step counts, and the first time the target is dequeued gives the answer.

**Pruning.** Keep `best[r][c]`, the most removals left on any arrival so far. A later arrival (more steps) with fewer or equal removals left is dominated, so enqueue only if it beats `best`. That caps the work at $O(RCk)$ states but is usually far fewer.

**Shortcut.** If $k \ge R + C - 2$, the Manhattan path is always feasible, so return $R + C - 2$.

**Complexity.** $O(R\,C\,k)$ time and space in the worst case.

**Pitfalls.**
- Marking cells visited by `(r, c)` only. A cheap-but-long arrival then blocks a better one: an earlier arrival that spent its removals hides a later one that saved them.
- Charging a removal when stepping onto an empty cell, or not charging when stepping onto an obstacle.
- Dijkstra on "obstacles used" minimises the wrong objective. The objective is steps, subject to removals $\le k$.

**Pattern.** "Shortest path with a resource budget" (keys collected, fuel, stops) means augmenting the state with the resource. Cheapest flights within $k$ stops is the weighted version of the same idea.""",
        "hints": ["Position alone is not enough state: track how many removals you have left.",
                  "BFS over (row, col, left); for each cell remember the most removals left on arrival and skip arrivals that do not beat it."],
        "links": [{"label": "LeetCode 1293", "url": "https://leetcode.com/problems/shortest-path-in-a-grid-with-obstacles-elimination/"}, _B_LINK_FREQ],
    },
    # ------------------------------------------------------------------ Graphs: advanced DFS (new concept)
    {
        "id": "dsa-b-critical-connections",
        "type": "code",
        "track": "dsa",
        "concept": "Graphs: advanced DFS",
        "title": "Critical connections: bridges via Tarjan low-link",
        "difficulty": "hard",
        "priority": 2,
        "source": _B_SRC_FREQ,
        "prompt": r"""Implement `critical_connections(n: int, connections: List[List[int]]) -> List[List[int]]`.

The undirected, connected graph has servers `0..n-1` and the given links (no duplicates, no self-loops). A link is **critical** if removing it disconnects the graph. Return every critical link, in any order and with either endpoint first.

**Example**
```
critical_connections(5, [[0, 1], [1, 2], [2, 0], [1, 3], [3, 4]])  ->  [[1, 3], [3, 4]]
# 0-1-2 is a cycle; 1-3 and 3-4 are bridges
```

**Constraints:** $2 \le n \le 600$, $n - 1 \le$ `len(connections)` $\le 3000$. Target $O(V + E)$.""",
        "starter": "def critical_connections(n, connections):\n    pass\n",
        "solution": r'''def critical_connections(n, connections):
    adj = [[] for _ in range(n)]
    for i, (u, v) in enumerate(connections):
        adj[u].append((v, i))
        adj[v].append((u, i))
    disc = [-1] * n            # discovery time
    low = [0] * n              # lowest discovery time reachable via tree edges + one back edge
    bridges, timer = [], 0
    for root in range(n):
        if disc[root] != -1:
            continue
        disc[root] = low[root] = timer
        timer += 1
        stack = [(root, -1, iter(adj[root]))]      # iterative DFS: (node, edge used to enter, iterator)
        while stack:
            u, in_edge, it = stack[-1]
            for v, ei in it:
                if ei == in_edge:
                    continue                       # do not go back along the same edge
                if disc[v] == -1:
                    disc[v] = low[v] = timer
                    timer += 1
                    stack.append((v, ei, iter(adj[v])))
                    break
                low[u] = min(low[u], disc[v])      # back edge
            else:                                  # u is finished
                stack.pop()
                if stack:
                    p = stack[-1][0]
                    low[p] = min(low[p], low[u])
                    if low[u] > disc[p]:           # u's subtree cannot climb above p
                        bridges.append([p, u])
    return bridges
''',
        "tests": [
            _bk("critical_connections(5, [[0, 1], [1, 2], [2, 0], [1, 3], [3, 4]])",
                "sorted(sorted(e) for e in out) == " + repr(_bridges_brute(5, [[0, 1], [1, 2], [2, 0], [1, 3], [3, 4]]))),
            _bk("critical_connections(2, [[1, 0]])", "sorted(sorted(e) for e in out) == [[0, 1]]"),
            _bk("critical_connections(4, [[0, 1], [1, 2], [2, 3], [3, 0]])", "out == [] or list(out) == []", hidden=True),
            _bk("critical_connections(6, [[0, 1], [1, 2], [2, 0], [2, 3], [3, 4], [4, 5], [5, 3]])",
                "sorted(sorted(e) for e in out) == " + repr(_bridges_brute(6, [[0, 1], [1, 2], [2, 0], [2, 3], [3, 4], [4, 5], [5, 3]])), hidden=True),
        ] + [
            _bk(_bc("critical_connections", n_, e_), "sorted(sorted(e) for e in out) == " + repr(_bridges_brute(n_, e_)), hidden=True)
            for n_, e_ in _BR_RAND
        ] + [
            _bk(_bc("critical_connections", 600, _BR_PATH), "len(out) == 599 and sorted(sorted(e) for e in out) == " + repr(sorted(sorted(e) for e in _BR_PATH)), hidden=True),
        ],
        "answer": r"""**Approach (Tarjan's low-link).** Run a DFS that records `disc[u]`, the discovery time. Define `low[u]` as the smallest discovery time reachable from $u$'s DFS subtree using tree edges plus **one** back edge:
$$\text{low}[u] = \min\big(\text{disc}[u],\ \text{disc}[w] \text{ for back edges } u\!-\!w,\ \text{low}[c] \text{ for tree children } c\big).$$
Tree edge $p - u$ is a **bridge** iff $\text{low}[u] > \text{disc}[p]$: nothing in $u$'s subtree reaches $p$ or anything above it except through that edge.

**Details.**
- Skip only the edge you entered by. Skipping by edge id instead of by parent node also handles parallel edges.
- An articulation point uses $\ge$ instead: non-root $p$ is a cut vertex iff some child has $\text{low}[c] \ge \text{disc}[p]$; the root is one iff it has $\ge 2$ children.

**Complexity.** $O(V + E)$ time and space.

**Pitfalls.**
- Using $\ge$ for bridges reports every tree edge on a cycle.
- Treating the parent edge as a back edge sets `low[u] <= disc[p]` and hides every bridge.
- Recursive DFS overflows Python's stack on long paths (LeetCode allows $n = 10^5$), so write it iteratively, as in the reference.
- The brute force (delete each edge, test connectivity) is $O(E(V+E))$.

**Related.** Biconnected components, 2-edge-connected components (contract them and the bridges form a tree), and Tarjan's SCC algorithm, which uses the same `low` idea on directed graphs.""",
        "hints": ["DFS with discovery times; low[u] = earliest discovery time reachable from u's subtree using one back edge.",
                  "Tree edge (p, u) is a bridge iff low[u] > disc[p]. Do not count the edge back to the parent as a back edge."],
        "links": [{"label": "LeetCode 1192", "url": "https://leetcode.com/problems/critical-connections-in-a-network/"},
                  {"label": "Bridge (graph theory)", "url": "https://en.wikipedia.org/wiki/Bridge_(graph_theory)"}, _B_LINK_FREQ],
    },
    {
        "id": "dsa-b-reconstruct-itinerary",
        "type": "code",
        "track": "dsa",
        "concept": "Graphs: advanced DFS",
        "title": "Reconstruct itinerary (Hierholzer's Euler path)",
        "difficulty": "hard",
        "priority": 2,
        "source": _B_SRC_NEETCODE,
        "prompt": r"""Implement `find_itinerary(tickets: List[List[str]]) -> List[str]`.

Each ticket `[from, to]` is one directed flight. Build a route that starts at `"JFK"` and uses **every ticket exactly once** (duplicate tickets are separate flights). At least one such route exists. If several exist, return the lexicographically smallest one when compared as a list of airport codes.

**Example**
```
find_itinerary([["JFK", "ZZZ"], ["JFK", "BBB"], ["BBB", "JFK"]])
  ->  ["JFK", "BBB", "JFK", "ZZZ"]
find_itinerary([["JFK", "AAA"], ["JFK", "BBB"], ["BBB", "JFK"]])
  ->  ["JFK", "BBB", "JFK", "AAA"]
# "AAA" < "BBB", but flying to AAA first strands you with two tickets unused
```

**Constraints:** $1 \le$ tickets $\le 300$, airport codes are 3 uppercase letters.""",
        "starter": "def find_itinerary(tickets):\n    pass\n",
        "solution": r'''def find_itinerary(tickets):
    adj = defaultdict(list)
    for a, b in sorted(tickets, reverse=True):
        adj[a].append(b)                  # reverse-sorted, so pop() gives the smallest destination
    stack, route = ["JFK"], []
    while stack:
        while adj[stack[-1]]:             # keep flying greedily until stuck
            stack.append(adj[stack[-1]].pop())
        route.append(stack.pop())         # stuck: this airport is final among what remains
    return route[::-1]
''',
        "tests": [
            _bt('find_itinerary([["JFK", "ZZZ"], ["JFK", "BBB"], ["BBB", "JFK"]])', _itin_brute([["JFK", "ZZZ"], ["JFK", "BBB"], ["BBB", "JFK"]])),
            _bt('find_itinerary([["JFK", "AAA"], ["JFK", "BBB"], ["BBB", "JFK"]])', _itin_brute([["JFK", "AAA"], ["JFK", "BBB"], ["BBB", "JFK"]])),
            _bt('find_itinerary([["JFK", "KUL"], ["JFK", "NRT"], ["NRT", "JFK"]])', _itin_brute([["JFK", "KUL"], ["JFK", "NRT"], ["NRT", "JFK"]]), hidden=True),
            _bt('find_itinerary([["MUC", "LHR"], ["JFK", "MUC"], ["SFO", "SJC"], ["LHR", "SFO"]])', _itin_brute([["MUC", "LHR"], ["JFK", "MUC"], ["SFO", "SJC"], ["LHR", "SFO"]]), hidden=True),
            _bt('find_itinerary([["JFK", "ATL"], ["ATL", "JFK"], ["JFK", "ATL"], ["ATL", "JFK"]])', _itin_brute([["JFK", "ATL"], ["ATL", "JFK"], ["JFK", "ATL"], ["ATL", "JFK"]]), hidden=True),
            _bt('find_itinerary([["JFK", "AAA"], ["AAA", "JFK"], ["JFK", "BBB"], ["BBB", "CCC"], ["CCC", "BBB"], ["BBB", "AAA"], ["AAA", "DDD"]])',
                _itin_brute([["JFK", "AAA"], ["AAA", "JFK"], ["JFK", "BBB"], ["BBB", "CCC"], ["CCC", "BBB"], ["BBB", "AAA"], ["AAA", "DDD"]]), hidden=True),
            _bt("[find_itinerary(t) for t in " + repr(_ITIN_RAND) + "]", [_itin_brute(t) for t in _ITIN_RAND], hidden=True),
            _bt(_bc("find_itinerary", _ITIN_MED), _itin_brute(_ITIN_MED), hidden=True),
        ],
        "answer": r"""**Approach (Hierholzer).** Using every edge exactly once is an **Euler path**. Walk greedily from `JFK`, always taking the smallest unused ticket. When you get stuck at an airport, append it to the route and backtrack, so airports are emitted in **post-order**. Reverse the route at the end.

**Why the post-order fixes the greedy.** An airport is emitted only when it has no unused tickets left, so it is correct to place it after everything still pending. If the smallest choice led into a dead end (`KUL`), that dead end is emitted first, and the reversal moves it to the end of the route.

**Complexity.** $O(E \log E)$ for sorting, then $O(E)$ for the walk.

**Pitfalls.**
- Pure greedy without post-order fails on dead ends.
- Recording airports in pre-order gives a sequence that is not a valid route.
- Duplicate tickets must stay as separate edges.
- Plain backtracking DFS in lexicographic order is correct but exponential in the worst case.
- Python recursion depth equals the number of tickets; the stack version avoids that.

**Existence (directed).** An Euler path exists iff every node has in-degree = out-degree, except possibly a start with out − in = 1 and an end with in − out = 1, and all edges are in one connected component. The undirected version uses odd-degree counts (0 or 2). Related: de Bruijn sequences (Cracking the Safe, LC 753) and genome assembly.""",
        "hints": ["You must use every edge exactly once: this is an Euler path problem.",
                  "Walk greedily to the smallest destination; when an airport has no tickets left, emit it (post-order) and backtrack; reverse at the end."],
        "links": [{"label": "LeetCode 332", "url": "https://leetcode.com/problems/reconstruct-itinerary/"},
                  {"label": "Eulerian path", "url": "https://en.wikipedia.org/wiki/Eulerian_path"}, _B_LINK_NEETCODE],
    },
    # ------------------------------------------------------------------ Graphs: union-find & MST
    {
        "id": "dsa-b-evaluate-division",
        "type": "code",
        "track": "dsa",
        "concept": "Graphs: union-find & MST",
        "title": "Evaluate division (weighted union-find)",
        "difficulty": "medium",
        "priority": 3,
        "source": _B_SRC_FREQ,
        "prompt": r"""Implement `calc_equation(equations: List[List[str]], values: List[float], queries: List[List[str]]) -> List[float]`.

`equations[i] = [a, b]` with `values[i] = v` states that $a / b = v$ (all values positive, no contradictions). For each query `[c, d]`, return $c / d$ if it follows from the equations, otherwise `-1.0`. A variable that never appears in any equation is unknown (`x / x` is `-1.0` for unknown `x`, `1.0` for known `x`).

**Example**
```
calc_equation([["p", "q"], ["q", "r"]], [4.0, 0.5],
              [["p", "r"], ["r", "q"], ["p", "s"], ["q", "q"], ["s", "s"]])
  ->  [2.0, 2.0, -1.0, 1.0, -1.0]      # p/r = 4 * 0.5; s never appears
```

**Constraints:** up to 500 equations and queries, values in $(0, 20]$. Answers are checked to $10^{-5}$.""",
        "starter": "def calc_equation(equations, values, queries):\n    pass\n",
        "solution": r'''def calc_equation(equations, values, queries):
    parent, ratio = {}, {}                 # ratio[x] = x / parent[x]

    def find(x):                           # returns root; afterwards ratio[x] = x / root
        path = []
        while parent[x] != x:
            path.append(x)
            x = parent[x]
        root = x
        for node in reversed(path):        # nodes nearest the root first
            p = parent[node]
            if p != root:
                ratio[node] *= ratio[p]    # ratio[p] is already relative to root
            parent[node] = root
        return root

    for (a, b), v in zip(equations, values):
        for x in (a, b):
            if x not in parent:
                parent[x], ratio[x] = x, 1.0
        ra, rb = find(a), find(b)
        if ra != rb:                       # a = ratio[a]*ra, b = ratio[b]*rb, a/b = v
            parent[ra] = rb
            ratio[ra] = v * ratio[b] / ratio[a]

    out = []
    for c, d in queries:
        if c not in parent or d not in parent or find(c) != find(d):
            out.append(-1.0)
        else:
            out.append(ratio[c] / ratio[d])
    return out
''',
        "tests": [
            _bt('calc_equation([["p", "q"], ["q", "r"]], [4.0, 0.5], [["p", "r"], ["r", "q"], ["p", "s"], ["q", "q"], ["s", "s"]])',
                _div_bfs([["p", "q"], ["q", "r"]], [4.0, 0.5], [["p", "r"], ["r", "q"], ["p", "s"], ["q", "q"], ["s", "s"]]), tol=1e-5),
            _bt('calc_equation([["a", "b"], ["b", "c"]], [2.0, 3.0], [["a", "c"], ["c", "b"], ["a", "e"], ["a", "a"], ["x", "x"]])',
                _div_bfs([["a", "b"], ["b", "c"]], [2.0, 3.0], [["a", "c"], ["c", "b"], ["a", "e"], ["a", "a"], ["x", "x"]]), hidden=True, tol=1e-5),
            _bt('calc_equation([["x", "y"], ["z", "w"]], [4.0, 0.5], [["y", "x"], ["x", "w"], ["w", "z"]])',
                _div_bfs([["x", "y"], ["z", "w"]], [4.0, 0.5], [["y", "x"], ["x", "w"], ["w", "z"]]), tol=1e-5),
            _bt('calc_equation([["a", "b"], ["c", "d"], ["b", "c"]], [1.5, 2.5, 4.0], [["a", "d"], ["d", "a"], ["c", "a"]])',
                _div_bfs([["a", "b"], ["c", "d"], ["b", "c"]], [1.5, 2.5, 4.0], [["a", "d"], ["d", "a"], ["c", "a"]]), hidden=True, tol=1e-5),
            _bt(_bc("calc_equation", *_DIV_RAND), _div_bfs(*_DIV_RAND), hidden=True, tol=1e-5),
            _bt('calc_equation([["v%d" % i, "v%d" % (i + 1)] for i in range(400)], [1.01] * 400, [["v0", "v400"], ["v400", "v0"], ["v123", "v123"]])',
                [1.01 ** 400, 1.01 ** -400, 1.0], hidden=True, tol=1e-5),
        ],
        "answer": r"""**Approach 1 (weighted union-find).** Each variable keeps `parent` and `ratio = x / parent`. `find(x)` compresses the path, multiplying ratios along it, so that afterwards `ratio[x] = x / root`. To add $a/b = v$, find the roots $r_a, r_b$. With $a = \rho_a r_a$ and $b = \rho_b r_b$, attach $r_a$ under $r_b$ with
$$\frac{r_a}{r_b} = v\,\frac{\rho_b}{\rho_a}.$$
A query $c/d$ is $\rho_c/\rho_d$ if both share a root, else $-1$.

**Approach 2 (graph search).** Add edges $a \to b$ with weight $v$ and $b \to a$ with $1/v$. Answer each query with BFS/DFS, multiplying weights along the path. That costs $O(Q(V+E))$ total, fine at these sizes, and it is the version to state first.

**Complexity.** Union-find: about $O((E + Q)\,\alpha)$. BFS per query: $O(V + E)$ each.

**Pitfalls.**
- Path compression without multiplying the ratios.
- Inverting the attach formula ($v$ vs $1/v$).
- Unknown variables (including `x / x`) must return $-1$, not 1.
- Deep chains with a recursive `find` hit the recursion limit (the 400-link test).
- Float drift on long chains is harmless at $10^{-5}$ relative tolerance.

**Generalises.** Union-find over a group: here the multiplicative group of positive reals; parity (XOR) union-find for bipartiteness and "same/different" constraints works the same way. Equations with inconsistencies are detected when the roots already match but the ratio disagrees.""",
        "hints": ["Variables connected by equations form components; inside a component every ratio is determined.",
                  "Union-find where each node stores its ratio to its parent; multiply ratios during path compression."],
        "links": [{"label": "LeetCode 399", "url": "https://leetcode.com/problems/evaluate-division/"}, _B_LINK_FREQ],
    },
    # ------------------------------------------------------------------ DP: intervals & advanced
    {
        "id": "dsa-b-partition-k-subsets",
        "timeout": 40,
        "type": "code",
        "track": "dsa",
        "concept": "DP: intervals & advanced",
        "title": "Partition into k equal-sum subsets (bitmask DP)",
        "difficulty": "hard",
        "priority": 2,
        "source": _B_SRC_FREQ,
        "prompt": r"""Implement `can_partition_k_subsets(nums: List[int], k: int) -> bool`.

Return whether `nums` can be split into `k` non-empty groups (every element in exactly one group) whose sums are all equal.

**Example**
```
can_partition_k_subsets([2, 1, 4, 5, 6], 3)  ->  True     # (6), (2, 4), (1, 5)
can_partition_k_subsets([2, 2, 2, 3], 3)     ->  False    # target 3, but no 2 can be completed
```

**Constraints:** $1 \le k \le n \le 16$, $1 \le$ `nums[i]` $\le 10^4$. Target $O(n\,2^n)$.""",
        "starter": "def can_partition_k_subsets(nums, k):\n    pass\n",
        "solution": r'''def can_partition_k_subsets(nums, k):
    total = sum(nums)
    if total % k:
        return False
    target = total // k
    nums = sorted(nums)
    if nums[-1] > target:
        return False
    n = len(nums)
    fill = [-1] * (1 << n)      # fill[mask]: sum of used numbers mod target (-1: unreachable)
    fill[0] = 0
    for mask in range(1 << n):
        if fill[mask] < 0:
            continue
        for i in range(n):
            if mask >> i & 1:
                continue
            if fill[mask] + nums[i] > target:
                break           # sorted: every later number overflows the open group too
            nxt = mask | 1 << i
            if fill[nxt] < 0:
                fill[nxt] = (fill[mask] + nums[i]) % target
    return fill[(1 << n) - 1] == 0
''',
        "tests": [
            _bt("can_partition_k_subsets([2, 1, 4, 5, 6], 3)", _pk_assign([2, 1, 4, 5, 6], 3)),
            _bt("can_partition_k_subsets([2, 2, 2, 3], 3)", _pk_assign([2, 2, 2, 3], 3)),
            _bt("[can_partition_k_subsets(a, k) for a, k in [([4, 3, 2, 3, 5, 2, 1], 4), ([1, 2, 3, 4], 3), ([5], 1), ([2, 2, 2, 2], 3)]]",
                [_pk_assign(a, k_) for a, k_ in [([4, 3, 2, 3, 5, 2, 1], 4), ([1, 2, 3, 4], 3), ([5], 1), ([2, 2, 2, 2], 3)]], hidden=True),
            _bt("can_partition_k_subsets([2, 2, 2, 2, 3, 3], 3)", _pk_assign([2, 2, 2, 2, 3, 3], 3), hidden=True),
            _bt("[can_partition_k_subsets(a, k) for a, k in " + repr(_PK_SMALL) + "]", [_pk_assign(a, k_) for a, k_ in _PK_SMALL], hidden=True),
            _bt(_bc("can_partition_k_subsets", _PK_BIG_YES, 4), _pk_cover(_PK_BIG_YES, 4), hidden=True),
            _bt(_bc("can_partition_k_subsets", _PK_BIG_NO, 4), _pk_cover(_PK_BIG_NO, 4), hidden=True),
            _bt(_bc("can_partition_k_subsets", _PK_BIG_NO2, 6), _pk_cover(_PK_BIG_NO2, 6), hidden=True),
        ],
        "answer": r"""**Approach (bitmask DP).** Fill the groups one after another. Given the set of used elements `mask`, the state of the *open* group is determined: its sum is `sum(mask) mod target`, because every earlier group is exactly full. So `fill[mask]` is a single number. An element may be added only if it fits in the open group, and the answer is whether the full mask is reachable with `fill == 0`. Sorting lets the inner loop `break` at the first element that does not fit.

**Complexity.** $O(n\,2^n)$ time and $O(2^n)$ space. For $n = 16$ that is about $10^6$ transitions.

**Quick rejections.** Reject if `total % k != 0` or if `max(nums) > total / k`.

**Backtracking alternative.** Fill buckets with the largest numbers first, and break symmetry by never trying the same value twice at one level and never placing the first item of a group in more than one empty bucket. It is fast in practice but exponential worst case. Memoising it on the used-mask gives the DP above.

**Pitfalls.**
- Checking `fill + x <= target` against the *total* used sum instead of the open-group remainder.
- Forgetting that a group closes exactly at `target` and the next one starts at 0, which is what the modulo does.
- $k^n$ bucket enumeration is far too slow at $n = 16$.

**Family.** Matchsticks to square ($k = 4$), fair cookie distribution, and TSP (`dsa-b-tsp-bitmask`), which also keeps "which items are used" as the state.""",
        "hints": ["Check total % k and max(nums) first; target = total // k.",
                  "State = set of used elements (a bitmask); the open group's sum is then sum(used) mod target, so one number per mask suffices."],
        "links": [{"label": "LeetCode 698", "url": "https://leetcode.com/problems/partition-to-k-equal-sum-subsets/"}, _B_LINK_FREQ],
    },
    {
        "id": "dsa-b-job-scheduling",
        "timeout": 30,
        "type": "code",
        "track": "dsa",
        "concept": "DP: intervals & advanced",
        "title": "Weighted interval scheduling (max profit job scheduling)",
        "difficulty": "hard",
        "priority": 3,
        "source": _B_SRC_GRIND,
        "prompt": r"""Implement `job_scheduling(start_time: List[int], end_time: List[int], profit: List[int]) -> int`.

Job `i` runs from `start_time[i]` to `end_time[i]` and pays `profit[i]`. Choose jobs that do not overlap to maximise the total profit. A job that ends at time `t` is compatible with one that starts at `t`.

**Example**
```
job_scheduling([1, 2, 4, 6], [3, 5, 6, 8], [20, 30, 25, 10])  ->  55
# jobs 0, 2, 3 (1-3, 4-6, 6-8); job 1 alone overlaps both 0 and 2
```

**Constraints:** $1 \le n \le 5\cdot 10^4$, $1 \le$ start $<$ end $\le 10^9$, profit in $[1, 10^4]$. Target $O(n \log n)$.""",
        "starter": "def job_scheduling(start_time, end_time, profit):\n    pass\n",
        "solution": r'''def job_scheduling(start_time, end_time, profit):
    jobs = sorted(zip(end_time, start_time, profit))
    ends = [e for e, _, _ in jobs]
    best = [0] * (len(jobs) + 1)          # best[i]: max profit using only the first i jobs by end time
    for i, (e, s, p) in enumerate(jobs):
        j = bisect.bisect_right(ends, s, 0, i)     # jobs ending at or before s
        best[i + 1] = max(best[i], best[j] + p)    # skip job i, or take it after a compatible prefix
    return best[-1]
''',
        "tests": [
            _bt("job_scheduling([1, 2, 4, 6], [3, 5, 6, 8], [20, 30, 25, 10])", _job_brute([1, 2, 4, 6], [3, 5, 6, 8], [20, 30, 25, 10])),
            _bt("job_scheduling([1, 1, 1], [2, 3, 4], [5, 6, 4])", _job_brute([1, 1, 1], [2, 3, 4], [5, 6, 4])),
            _bt("job_scheduling([1, 2, 3, 3], [3, 4, 5, 6], [50, 10, 40, 70])", _job_brute([1, 2, 3, 3], [3, 4, 5, 6], [50, 10, 40, 70]), hidden=True),
            _bt("job_scheduling([1, 2, 3, 4, 6], [3, 5, 10, 6, 9], [20, 20, 100, 70, 60])", _job_brute([1, 2, 3, 4, 6], [3, 5, 10, 6, 9], [20, 20, 100, 70, 60]), hidden=True),
            _bt("job_scheduling([1, 3, 3], [3, 4, 5], [5, 5, 1])", _job_brute([1, 3, 3], [3, 4, 5], [5, 5, 1]), hidden=True),
            _bt("[job_scheduling(s, e, p) for s, e, p in " + repr(_JOB_SMALL) + "]", [_job_brute(*j) for j in _JOB_SMALL], hidden=True),
            _bt(_bc("job_scheduling", *_JOB_BIG), _JOB_BIG_EXP, hidden=True),
        ],
        "answer": r"""**Approach.** Sort the jobs by end time. Let `best[i]` be the best profit using only the first $i$ jobs. For job $i$, either skip it (`best[i]`) or take it and add the best over jobs that end by its start. Those jobs form a *prefix* of the sorted order, located by binary search:
$$\text{best}[i+1] = \max\big(\text{best}[i],\ \text{best}[j] + p_i\big),\quad j = \#\{\text{jobs with end} \le s_i\}.$$

**Complexity.** $O(n \log n)$ time (sort plus one binary search per job), $O(n)$ space.

**Pitfalls.**
- `bisect_left` vs `bisect_right`. Touching jobs (end = start) are compatible here, so count ends $\le s$ with `bisect_right`.
- Searching over all ends instead of the first $i$: since each end exceeds its own start it gives the same result, but passing `hi = i` makes the intent explicit.
- Greedy by end time (the unweighted activity-selection rule) or by profit density is wrong once profits differ.
- The $O(n^2)$ DP over all earlier compatible jobs is the baseline, but too slow at $5\cdot 10^4$.

**Variants.**
- Mirror form: sort by start and run `dp[i] = max(dp[i+1], p_i + dp[next compatible])` from the right.
- Maximum non-overlapping intervals with unit profits reduces to the greedy (`dsa-a-non-overlapping`).
- With $k$ machines the problem becomes min-cost flow.
- Same shape: "max events attended with value", and LIS-style DP with binary search.""",
        "hints": ["Sort by end time; the jobs compatible with job i (ending by its start) form a prefix of that order.",
                  "best[i+1] = max(best[i], best[j] + profit_i) with j found by bisect_right on the end times."],
        "links": [{"label": "LeetCode 1235", "url": "https://leetcode.com/problems/maximum-profit-in-job-scheduling/"}, _B_LINK_GRIND],
    },
]

ITEMS += NEW_GRAPH_ITEMS
