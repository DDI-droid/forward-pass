# Vision, Multimodal & SSL track (vision). See CONTENT_SPEC.md.
# Code items use numpy only. Shared test helpers live in setup strings below.

_RNG = '''
def _rng(s):
    return np.random.default_rng(s)
'''

_VIT_REF = _RNG + '''
def _vit_ref(x, P, W_e, b_e, cls, pos):
    H, W, C = x.shape
    rows = [cls]
    for r in range(H // P):
        for c in range(W // P):
            rows.append(x[r * P:(r + 1) * P, c * P:(c + 1) * P, :].reshape(-1) @ W_e + b_e)
    return np.stack(rows) + pos

def _vit_case(seed, H, W, C, P, D):
    g = _rng(seed)
    N = (H // P) * (W // P)
    return (g.standard_normal((H, W, C)), P, g.standard_normal((P * P * C, D)), g.standard_normal(D),
            g.standard_normal(D), g.standard_normal((N + 1, D)))

def _patch_conv(x, P, W_e, b_e):
    # the same embedding written as a stride-P convolution with kernel w[d, c, i, j]
    H, W, C = x.shape
    D = W_e.shape[1]
    w = W_e.reshape(P, P, C, D).transpose(3, 2, 0, 1)
    out = []
    for r in range(H // P):
        for c in range(W // P):
            patch = x[r * P:(r + 1) * P, c * P:(c + 1) * P, :].transpose(2, 0, 1)
            out.append(np.einsum('dcij,cij->d', w, patch) + b_e)
    return np.stack(out)
'''

_BLOCK_REF = _RNG + '''
def _bn_id(C):
    return (np.ones(C), np.zeros(C), np.zeros(C), np.ones(C))

def _conv_ref(x, w, s, p):
    from numpy.lib.stride_tricks import sliding_window_view
    xp = np.pad(x, ((0, 0), (p, p), (p, p)))
    win = sliding_window_view(xp, w.shape[2:], axis=(1, 2))[:, ::s, ::s]
    return np.einsum('chwij,fcij->fhw', win, w)

def _bn_ref(y, prm, eps):
    g, b, m, v = prm
    return (y - m[:, None, None]) / np.sqrt(v[:, None, None] + eps) * g[:, None, None] + b[:, None, None]

def _block_ref(x, w1, bn1, w2, bn2, stride=1, w_proj=None, bn_proj=None, eps=1e-5):
    h = np.maximum(_bn_ref(_conv_ref(x, w1, stride, 1), bn1, eps), 0)
    h = _bn_ref(_conv_ref(h, w2, 1, 1), bn2, eps)
    sc = x if w_proj is None else _bn_ref(_conv_ref(x, w_proj, stride, 0), bn_proj, eps)
    return np.maximum(h + sc, 0)

def _rand_bn(g, C):
    return (g.uniform(0.5, 1.5, C), g.standard_normal(C), g.standard_normal(C), g.uniform(0.5, 2.0, C))

def _block_case(seed, Cin, Cout, H, W, stride, proj):
    g = _rng(seed)
    d = dict(x=g.standard_normal((Cin, H, W)), w1=g.standard_normal((Cout, Cin, 3, 3)) * 0.3, bn1=_rand_bn(g, Cout),
             w2=g.standard_normal((Cout, Cout, 3, 3)) * 0.3, bn2=_rand_bn(g, Cout), stride=stride)
    if proj:
        d["w_proj"] = g.standard_normal((Cout, Cin, 1, 1))
        d["bn_proj"] = _rand_bn(g, Cout)
    return d

_CENTER = np.zeros((1, 1, 3, 3)); _CENTER[0, 0, 1, 1] = 1.0
'''

_IOU_REF = _RNG + '''
def _iou1(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua

def _giou1(a, b):
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u -= iw * ih
    c = (max(a[2], b[2]) - min(a[0], b[0])) * (max(a[3], b[3]) - min(a[1], b[1]))
    return _iou1(a, b) - (c - u) / c

def _rand_boxes(seed, n, size=20.0):
    g = _rng(seed)
    xy = g.uniform(0, size, (n, 2))
    wh = g.uniform(1, size / 2, (n, 2))
    return np.concatenate([xy, xy + wh], axis=1)

def _nms_ref(boxes, scores, thr):
    order = list(np.argsort(-np.asarray(scores), kind="stable"))
    keep = []
    while order:
        i = order.pop(0)
        keep.append(int(i))
        order = [j for j in order if _iou1(boxes[i], boxes[j]) <= thr]
    return keep
'''

_AP_REF = _IOU_REF + '''
_GTS = {0: [[0, 0, 10, 10], [20, 20, 30, 30]], 1: [[0, 0, 10, 10]]}
_DETS = [(0, 0.9, [0, 0, 10, 10]), (0, 0.8, [1, 1, 10, 10]), (1, 0.7, [50, 50, 60, 60]),
         (1, 0.6, [0, 0, 9, 10]), (0, 0.5, [20, 20, 30, 30])]

def _ap_ref(dets, gts, thr=0.5, method="all"):
    n_gt = sum(len(v) for v in gts.values())
    if n_gt == 0:
        return 0.0
    idx = sorted(range(len(dets)), key=lambda i: -dets[i][1])
    used = {k: set() for k in gts}
    flags = []
    for i in idx:
        img, s, box = dets[i]
        g = gts.get(img, [])
        ious = [_iou1(box, gb) for gb in g]
        if ious and max(ious) >= thr and int(np.argmax(ious)) not in used[img]:
            used[img].add(int(np.argmax(ious)))
            flags.append(1)
        else:
            flags.append(0)
    tp = np.cumsum(flags); fp = np.cumsum([1 - f for f in flags])
    rec = tp / n_gt; prec = tp / np.maximum(tp + fp, 1)
    if method == "11pt":
        return float(np.mean([max([p for p, r in zip(prec, rec) if r >= t / 10] or [0.0]) for t in range(11)]))
    ap, prev_r = 0.0, 0.0
    for k in range(len(rec)):
        if rec[k] > prev_r:
            ap += (rec[k] - prev_r) * max(prec[k:])
            prev_r = rec[k]
    return float(ap)

def _rand_det_set(seed, n_img=4, n_det=25):
    g = _rng(seed)
    gts = {}
    for i in range(n_img):
        k = int(g.integers(0, 4))
        gts[i] = [list(b) for b in _rand_boxes(seed * 10 + i, k, 30.0)]
    dets = []
    for _ in range(n_det):
        i = int(g.integers(0, n_img))
        if gts[i] and g.random() < 0.7:
            b = np.array(gts[i][int(g.integers(0, len(gts[i])))]) + g.normal(0, 1.5, 4)
            b[2:] = np.maximum(b[2:], b[:2] + 0.5)
        else:
            b = _rand_boxes(int(g.integers(0, 10**6)), 1, 30.0)[0]
        dets.append((i, float(g.random()), list(b)))
    return dets, gts
'''

_BILIN_REF = _RNG + '''
def _bilin_ref(img, xs, ys):
    img = np.asarray(img, dtype=float)
    H, W = img.shape[:2]
    out = []
    for x, y in zip(xs, ys):
        acc = np.zeros(img.shape[2:])
        for yy in range(H):
            for xx in range(W):
                wgt = max(0.0, 1 - abs(x - xx)) * max(0.0, 1 - abs(y - yy))
                acc = acc + wgt * img[yy, xx]
        out.append(acc)
    return np.array(out)
'''

_ZS_REF = _RNG + '''
def _zs_ref(img, txt, scale):
    K, T, D = txt.shape
    W = np.zeros((K, D))
    for k in range(K):
        acc = np.zeros(D)
        for t in range(T):
            acc += txt[k, t] / np.linalg.norm(txt[k, t])
        W[k] = acc / np.linalg.norm(acc)
    v = img / np.linalg.norm(img, axis=1, keepdims=True)
    L = scale * v @ W.T
    P = np.exp(L - L.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    return P.argmax(1), P
'''

_NTX_REF = _RNG + '''
def _ntx_ref(z, tau):
    z = z / np.sqrt((z ** 2).sum(1, keepdims=True))
    n2 = len(z); N = n2 // 2
    tot = 0.0
    for i in range(n2):
        p = (i + N) % n2
        den = sum(np.exp(z[i] @ z[j] / tau) for j in range(n2) if j != i)
        tot += -np.log(np.exp(z[i] @ z[p] / tau) / den)
    return tot / n2
'''

_DINO_REF = _RNG + '''
def _dino_ref(t, s, c, tt, ts, m):
    K = t.shape[-1]
    def sm(v):
        e = np.exp(v - v.max())
        return e / e.sum()
    losses = []
    for i in range(t.shape[0]):
        for v in range(s.shape[0]):
            if v == i:
                continue
            l = 0.0
            for b in range(t.shape[1]):
                pt = sm((t[i, b] - c) / tt)
                ps = sm(s[v, b] / ts)
                l += -np.sum(pt * np.log(ps))
            losses.append(l / t.shape[1])
    return float(np.mean(losses)), m * c + (1 - m) * t.reshape(-1, K).mean(0)
'''

_GEOM_REF = _RNG + '''
def _rot(ax, ay, az):
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx

_K = np.array([[500., 0., 320.], [0., 500., 240.], [0., 0., 1.]])

def _proj_ref(K, R, t, X):
    Xc = X @ R.T + t
    uvw = Xc @ K.T
    return uvw[:, :2] / uvw[:, 2:3], Xc[:, 2] > 0

def _Pmat(K, R, t):
    return K @ np.hstack([R, np.reshape(t, (3, 1))])

def _pix(P, X):
    h = np.c_[X, np.ones(len(X))] @ P.T
    return h[:, :2] / h[:, 2:3]

def _stereo(seed, n):
    g = _rng(seed)
    X = np.c_[g.uniform(-1, 1, (n, 2)), g.uniform(4, 8, n)]
    P1 = _Pmat(_K, np.eye(3), np.zeros(3))
    R2 = _rot(0.02, -0.15, 0.01)
    P2 = _Pmat(_K, R2, np.array([-1.0, 0.05, 0.1]))
    return P1, P2, X

def _rand_H(seed):
    g = _rng(seed)
    H = np.eye(3) + np.array([[0.2, 0.1, 0], [-0.1, 0.15, 0], [0, 0, 0]]) * g.standard_normal((3, 3))
    H[0, 2], H[1, 2] = g.uniform(-5, 5, 2)
    H[2, :2] = g.uniform(-1e-3, 1e-3, 2)
    return H / H[2, 2]

def _apply_H(H, p):
    h = np.c_[p, np.ones(len(p))] @ H.T
    return h[:, :2] / h[:, 2:3]
'''

_CONVT_REF = _RNG + '''
def _conv2d_ref(z, w, s, p):
    # plain cross-correlation, w: (C_out_conv, C_in_conv, k, k), z: (C_in_conv, H, W)
    C, H, W = z.shape
    O, _, k, _ = w.shape
    zp = np.pad(z, ((0, 0), (p, p), (p, p)))
    Ho = (H + 2 * p - k) // s + 1
    Wo = (W + 2 * p - k) // s + 1
    out = np.zeros((O, Ho, Wo))
    for o in range(O):
        for i in range(Ho):
            for j in range(Wo):
                out[o, i, j] = np.sum(w[o] * zp[:, i * s:i * s + k, j * s:j * s + k])
    return out

def _convT_gather(x, w, s, p, op):
    # gather form: out[o, y, x] = sum over (c, i, j, a, b) with i*s + a - p == y and j*s + b - p == x
    C, H, W = x.shape
    _, O, k, _ = w.shape
    Ho = (H - 1) * s - 2 * p + k + op
    Wo = (W - 1) * s - 2 * p + k + op
    out = np.zeros((O, Ho, Wo))
    for yy in range(Ho):
        for xx in range(Wo):
            acc = np.zeros(O)
            for a in range(k):
                for b in range(k):
                    i, ri = divmod(yy + p - a, s)
                    j, rj = divmod(xx + p - b, s)
                    if ri == 0 and rj == 0 and 0 <= i < H and 0 <= j < W:
                        acc += x[:, i, j] @ w[:, :, a, b]
            out[:, yy, xx] = acc
    return out

def _adjoint_gap(seed, Cin, Cout, H, W, k, s, p, op, f):
    g = _rng(seed)
    x = g.standard_normal((Cin, H, W))
    w = g.standard_normal((Cin, Cout, k, k))
    y = f(x, w, s, p, op)
    z = g.standard_normal(y.shape)
    return float(np.sum(_conv2d_ref(z, w, s, p) * x) - np.sum(z * y)), _conv2d_ref(z, w, s, p).shape == x.shape
'''

_SEG_REF = _RNG + '''
def _seg_ref(preds, targets, n, ignore=255):
    cm = [[0] * n for _ in range(n)]
    for P, T in zip(preds, targets):
        for p, t in zip(np.ravel(P), np.ravel(T)):
            if t == ignore:
                continue
            cm[int(t)][int(p)] += 1
    ious = []
    for c in range(n):
        tp = cm[c][c]
        fn = sum(cm[c]) - tp
        fp = sum(cm[r][c] for r in range(n)) - tp
        ious.append(float('nan') if tp + fn + fp == 0 else tp / (tp + fn + fp))
    tot = sum(sum(r) for r in cm)
    valid = [v for v in ious if v == v]
    return {"pixel_acc": sum(cm[c][c] for c in range(n)) / tot, "iou": np.array(ious),
            "miou": sum(valid) / len(valid)}

def _seg_case(seed, n, shapes, ignore_frac=0.1):
    g = _rng(seed)
    P, T = [], []
    for sh in shapes:
        t = g.integers(0, n, sh)
        p = np.where(g.random(sh) < 0.6, t, g.integers(0, n, sh))
        t = np.where(g.random(sh) < ignore_frac, 255, t)
        P.append(p); T.append(t)
    return P, T
'''

_FOCAL_REF = _RNG + '''
def _focal_ref(x, y, alpha, gamma):
    tot, npos = 0.0, 0.0
    for xi, yi in zip(np.ravel(x), np.ravel(y)):
        p = 1.0 / (1.0 + math.exp(-xi))
        pt = p if yi == 1 else 1 - p
        at = 1.0 if alpha is None else (alpha if yi == 1 else 1 - alpha)
        tot += -at * (1 - pt) ** gamma * math.log(pt)
        npos += yi
    return tot / max(1.0, npos)
'''

_LK_REF = _RNG + '''
def _quad(N, u=0.0, v=0.0, c=5):
    X, Y = np.meshgrid(np.arange(N, dtype=float) - c, np.arange(N, dtype=float) - c)
    return (X - u) ** 2 + (Y - v) ** 2

def _blobs(N, u=0.0, v=0.0):
    X, Y = np.meshgrid(np.arange(N, dtype=float), np.arange(N, dtype=float))
    f = 0.0
    for cx, cy, s, a in [(8., 9., 3.0, 1.0), (13., 11., 2.5, -0.7), (10., 15., 3.5, 0.8)]:
        f = f + a * np.exp(-((X - u - cx) ** 2 + (Y - v - cy) ** 2) / (2 * s * s))
    return f

def _lk_ref(I0, I1, x, y, r):
    rows, rhs = [], []
    for yy in range(y - r, y + r + 1):
        for xx in range(x - r, x + r + 1):
            ix = (I0[yy, xx + 1] - I0[yy, xx - 1]) / 2
            iy = (I0[yy + 1, xx] - I0[yy - 1, xx]) / 2
            rows.append([ix, iy]); rhs.append(-(I1[yy, xx] - I0[yy, xx]))
    A = np.array(rows)
    sol = np.linalg.lstsq(A, np.array(rhs), rcond=None)[0]
    return sol, float(np.linalg.eigvalsh(A.T @ A)[0])
'''

_DEPTH_REF = _RNG + '''
def _ssi_ref(pred, target, mask):
    p = pred[mask]; g = target[mask]
    A = np.stack([p, np.ones_like(p)], axis=1)
    (s, t), *_ = np.linalg.lstsq(A, g, rcond=None)
    return float(s), float(t), float(np.mean((s * p + t - g) ** 2))

def _depth_case(seed, H, W):
    g = _rng(seed)
    target = g.uniform(0.5, 5.0, (H, W))
    pred = 0.3 * target - 0.2 + 0.05 * g.standard_normal((H, W))
    mask = g.random((H, W)) < 0.7
    return pred, target, mask
'''

ITEMS = [
    # ================================================================== CNNs & ResNets (code)
    {
        "id": "vis-conv-layer-stats",
        "type": "code",
        "track": "vision",
        "concept": "CNNs & ResNets",
        "title": "Conv layer: output size, params, MACs (stride, dilation, groups)",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Write `conv_stats(H, W, C_in, C_out, k, stride=1, pad=0, dilation=1, groups=1, bias=True) -> dict` for a 2-D convolution with a square $k\times k$ kernel and symmetric zero padding.

Return `{"H_out": int, "W_out": int, "params": int, "macs": int}` where
- effective kernel $k_{\text{eff}} = d(k-1)+1$, and $H_{out} = \lfloor (H + 2p - k_{\text{eff}})/s \rfloor + 1$ (same for $W$),
- `params` $= C_{out}\cdot\frac{C_{in}}{g}\cdot k^2$ plus $C_{out}$ if `bias`,
- `macs` = multiply-accumulates of the weights only (bias adds are not counted): $H_{out}W_{out}\,C_{out}\frac{C_{in}}{g}k^2$.

`groups` divides both `C_in` and `C_out`; `groups == C_in == C_out` is a depthwise conv.

**Example** (ResNet stem)
```
conv_stats(224, 224, 3, 64, 7, stride=2, pad=3, bias=False)
-> {"H_out": 112, "W_out": 112, "params": 9408, "macs": 118013952}
```""",
        "starter": "def conv_stats(H, W, C_in, C_out, k, stride=1, pad=0, dilation=1, groups=1, bias=True):\n    pass\n",
        "solution": '''def conv_stats(H, W, C_in, C_out, k, stride=1, pad=0, dilation=1, groups=1, bias=True):
    ke = dilation * (k - 1) + 1
    Ho = (H + 2 * pad - ke) // stride + 1
    Wo = (W + 2 * pad - ke) // stride + 1
    per_out = (C_in // groups) * k * k
    params = C_out * per_out + (C_out if bias else 0)
    return {"H_out": Ho, "W_out": Wo, "params": params, "macs": Ho * Wo * C_out * per_out}
''',
        "tests": [
            {"call": "conv_stats(224, 224, 3, 64, 7, stride=2, pad=3, bias=False)",
             "expect": "{'H_out': 112, 'W_out': 112, 'params': 9408, 'macs': 118013952}"},
            {"call": "conv_stats(56, 56, 256, 256, 3, pad=1, groups=256, bias=False)",
             "expect": "{'H_out': 56, 'W_out': 56, 'params': 2304, 'macs': 7225344}"},
            {"call": "conv_stats(64, 64, 32, 32, 3, pad=2, dilation=2)",
             "expect": "{'H_out': 64, 'W_out': 64, 'params': 9248, 'macs': 37748736}", "hidden": True},
            {"call": "conv_stats(7, 10, 8, 16, 3, stride=2)",
             "expect": "{'H_out': 3, 'W_out': 4, 'params': 1168, 'macs': 13824}", "hidden": True},
            {"call": "conv_stats(14, 14, 64, 128, 1, stride=2, groups=4, bias=True)",
             "expect": "{'H_out': 7, 'W_out': 7, 'params': 2176, 'macs': 100352}", "hidden": True},
        ],
        "answer": r"""Direct formulas, $O(1)$. Each output channel in a group sees only $C_{in}/g$ input channels, so grouping divides both params and MACs by $g$; depthwise ($g = C_{in}$) leaves $k^2 C_{in}$ weights.

Pitfalls: dilation changes the *footprint* $d(k-1)+1$, not the parameter count; floor division in the size formula (PyTorch semantics); FLOPs are usually quoted as $2\times$ MACs, so state which you report. Activation memory, not MACs, often dominates in early high-resolution layers (stem output $64\times112\times112$ floats per image), and depthwise convs are bandwidth-bound, so latency tracks MACs poorly for them.""",
    },
    {
        "id": "vis-receptive-field-calc",
        "type": "code",
        "track": "vision",
        "concept": "CNNs & ResNets",
        "title": "Receptive field, jump and center of a conv stack (with dilation)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Write `receptive_field(layers) -> (rf, jump, start)` for a 1-D slice of a stack of convolution / pooling layers applied in order.

- `layers`: list of tuples `(k, s, p, d)` = kernel, stride, padding, dilation (pooling is just a layer with its own `k, s, p` and `d = 1`).
- Input pixel `i` sits at coordinate `i`, so the input has `rf = 1`, `jump = 1`, `start = 0.0`.
- Return the receptive field size (int, in input pixels), the jump (int: input-pixel distance between adjacent output units), and `start` (float: input coordinate of the center of the receptive field of the **first** output unit; padding can make it negative).

Recurrences with $k_{\text{eff}} = d(k-1)+1$: $\;rf \leftarrow rf + (k_{\text{eff}}-1)\,j$, $\;start \leftarrow start + \big(\tfrac{k_{\text{eff}}-1}{2} - p\big)\,j$, then $j \leftarrow j\cdot s$.

**Example** (ResNet stem conv, max-pool, two 3×3 convs)
```
receptive_field([(7, 2, 3, 1), (3, 2, 1, 1), (3, 1, 1, 1), (3, 1, 1, 1)]) -> (27, 4, 0.0)
receptive_field([(3, 1, 0, 1), (3, 1, 0, 1)])                            -> (5, 1, 2.0)
```""",
        "starter": "def receptive_field(layers):\n    pass\n",
        "solution": '''def receptive_field(layers):
    rf, j, start = 1, 1, 0.0
    for k, s, p, d in layers:
        ke = d * (k - 1) + 1
        rf += (ke - 1) * j
        start += ((ke - 1) / 2 - p) * j
        j *= s
    return rf, j, start
''',
        "tests": [
            {"call": "receptive_field([(7, 2, 3, 1), (3, 2, 1, 1), (3, 1, 1, 1), (3, 1, 1, 1)])", "expect": "(27, 4, 0.0)"},
            {"call": "receptive_field([(3, 1, 0, 1), (3, 1, 0, 1)])", "expect": "(5, 1, 2.0)"},
            {"call": "receptive_field([(3, 1, 1, 1), (3, 1, 2, 2), (3, 1, 4, 4)])", "expect": "(15, 1, 0.0)", "hidden": True},
            {"call": "receptive_field([(2, 2, 0, 1), (2, 2, 0, 1), (2, 2, 0, 1)])", "expect": "(8, 8, 3.5)", "hidden": True},
            {"call": "receptive_field([(3, 2, 0, 1), (3, 1, 3, 3)])", "expect": "(15, 2, 1.0)", "hidden": True},
            {"call": "receptive_field([])", "expect": "(1, 1, 0.0)", "hidden": True},
        ],
        "answer": r"""One pass, $O(L)$. Each layer widens the field by $(k_{\text{eff}}-1)$ units of the *current* jump, so a stride early in the network multiplies the growth of every later layer; dilation grows the field exponentially at constant resolution and parameter count (WaveNet, DeepLab), at the cost of gridding artifacts when all rates share a factor.

The `start` term tells you where unit $(0,0)$ looks; with "same" padding ($p = (k_{\text{eff}}-1)/2$) it stays at 0, and unit $i$ is centered at $start + i\cdot jump$. This mapping is exactly how anchor centers and RoI coordinates are placed on feature maps. Caveat for interviews: the *effective* receptive field is roughly Gaussian and much smaller than the theoretical one (Luo et al. 2016).""",
        "links": [{"label": "Effective receptive field (arXiv 1701.04128)", "url": "https://arxiv.org/abs/1701.04128"}],
    },
    {
        "id": "vis-resnet-basic-block",
        "type": "code",
        "track": "vision",
        "concept": "CNNs & ResNets",
        "title": "ResNet basic block forward (eval BN, projection shortcut)",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement the forward pass of a ResNet **basic block** for one image (no batch axis), with BatchNorm in eval mode.

`basic_block(x, w1, bn1, w2, bn2, stride=1, w_proj=None, bn_proj=None, eps=1e-5) -> out`

- `x`: `(C_in, H, W)`; `w1`: `(C_out, C_in, 3, 3)`; `w2`: `(C_out, C_out, 3, 3)`; convs have no bias and are cross-correlations (no kernel flip).
- each `bn*` is a tuple `(gamma, beta, mean, var)` of `(C_out,)` arrays: $\mathrm{BN}(y)_c = \gamma_c\,(y_c - \mu_c)/\sqrt{\sigma^2_c + \epsilon} + \beta_c$.
- main path: conv3×3(`w1`, stride=`stride`, pad 1) → BN1 → ReLU → conv3×3(`w2`, stride 1, pad 1) → BN2.
- shortcut: identity if `w_proj is None` (then `C_in == C_out`, `stride == 1`), else conv1×1(`w_proj` of shape `(C_out, C_in, 1, 1)`, stride=`stride`, pad 0) → BN with `bn_proj`.
- `out = ReLU(main + shortcut)`, shape `(C_out, H_out, W_out)` with $H_{out} = \lfloor (H - 1)/s \rfloor + 1$.

**Example** (1 channel, both kernels are a centered 1, identity BN, `eps=0`)
```
x = [[[-1, 2], [3, -4]]]  ->  ReLU(ReLU(x) + x) = [[[0, 4], [6, 0]]]
```""",
        "starter": "def basic_block(x, w1, bn1, w2, bn2, stride=1, w_proj=None, bn_proj=None, eps=1e-5):\n    import numpy as np\n    pass\n",
        "solution": '''def basic_block(x, w1, bn1, w2, bn2, stride=1, w_proj=None, bn_proj=None, eps=1e-5):
    import numpy as np
    def conv(x, w, s, p):
        C, H, W = x.shape
        k = w.shape[2]
        xp = np.pad(x, ((0, 0), (p, p), (p, p)))
        Ho = (H + 2 * p - k) // s + 1
        Wo = (W + 2 * p - k) // s + 1
        out = np.zeros((w.shape[0], Ho, Wo))
        for i in range(k):
            for j in range(k):
                patch = xp[:, i:i + s * (Ho - 1) + 1:s, j:j + s * (Wo - 1) + 1:s]
                out += np.einsum("fc,chw->fhw", w[:, :, i, j], patch)
        return out
    def bn(y, prm):
        g, b, m, v = (np.asarray(a, dtype=float)[:, None, None] for a in prm)
        return g * (y - m) / np.sqrt(v + eps) + b
    x = np.asarray(x, dtype=float)
    h = np.maximum(bn(conv(x, w1, stride, 1), bn1), 0)
    h = bn(conv(h, w2, 1, 1), bn2)
    sc = x if w_proj is None else bn(conv(x, w_proj, stride, 0), bn_proj)
    return np.maximum(h + sc, 0)
''',
        "setup": _BLOCK_REF,
        "tests": [
            {"call": "basic_block(np.array([[[-1., 2.], [3., -4.]]]), _CENTER, _bn_id(1), _CENTER, _bn_id(1), eps=0.0)",
             "expect": "np.array([[[0., 4.], [6., 0.]]])"},
            {"call": "basic_block(np.array([[[-1., 2.], [3., -4.]]]), _rng(0).standard_normal((1, 1, 3, 3)), _bn_id(1), np.zeros((1, 1, 3, 3)), _bn_id(1))",
             "expect": "np.array([[[0., 2.], [3., 0.]]])"},
            {"call": "basic_block(**_block_case(1, 3, 4, 7, 7, 2, True))", "expect": "_block_ref(**_block_case(1, 3, 4, 7, 7, 2, True))", "hidden": True},
            {"call": "basic_block(**_block_case(2, 2, 2, 5, 6, 1, False))", "expect": "_block_ref(**_block_case(2, 2, 2, 5, 6, 1, False))", "hidden": True},
            {"call": "basic_block(**_block_case(3, 2, 4, 8, 7, 2, True)).shape", "expect": "(4, 4, 4)", "hidden": True},
        ],
        "answer": r"""Implement one strided, padded conv helper (loop over the $3\times3$ taps, each a channel matmul over a strided view) and an eval-mode BN that broadcasts per-channel stats over $H, W$. Cost $\approx 9HWC_{in}C_{out}/s^2 + 9HWC_{out}^2/s^2$ MACs.

Pitfalls: the stride goes on the **first** 3×3 conv and on the 1×1 projection (the two must produce the same spatial size); the final ReLU comes **after** the addition (post-activation ResNet v1); in eval BN uses running stats, so it is an affine map that can be folded into the preceding conv ($w' = w\gamma/\sqrt{\sigma^2+\epsilon}$, $b' = \beta - \gamma\mu/\sqrt{\sigma^2+\epsilon}$), which is what deployment does. Setting BN2's $\gamma = 0$ makes the block exactly ReLU(shortcut), the zero-init-residual trick.""",
        "links": [{"label": "ResNet (arXiv 1512.03385)", "url": "https://arxiv.org/abs/1512.03385"}],
    },
    {
        "id": "vis-shift-equivariance",
        "type": "code",
        "track": "vision",
        "concept": "CNNs & ResNets",
        "title": "Check shift equivariance of a strided conv",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Test numerically whether a strided 1-D circular convolution commutes with a shift of its input.

`shift_equivariant(x, w, stride, shift) -> bool`

- $f(x)[n] = \sum_{k=0}^{K-1} w[k]\, x[(n + k) \bmod L]$ for $n = 0..L-1$ (circular cross-correlation), then keep every `stride`-th output: `f(x)[::stride]`. `L` is divisible by `stride`.
- Return `True` iff there is an integer `m` such that `f(np.roll(x, shift))` equals `np.roll(f(x), m)` (use `np.allclose` with `atol=1e-9`).

**Example**
```
x = [1, 0, 0, 0, 0, 0, 0, 0]; w = [1, 2]
shift_equivariant(x, w, 2, 2)  -> True     (output just shifts by 1)
shift_equivariant(x, w, 2, 1)  -> False    (output becomes [2,0,0,0], not a shift of [1,0,0,0])
```""",
        "starter": "def shift_equivariant(x, w, stride, shift):\n    import numpy as np\n    pass\n",
        "solution": '''def shift_equivariant(x, w, stride, shift):
    import numpy as np
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    L = len(x)
    def f(v):
        y = sum(w[k] * np.roll(v, -k) for k in range(len(w)))
        return y[::stride]
    a = f(np.roll(x, shift))
    b = f(x)
    return any(np.allclose(a, np.roll(b, m), atol=1e-9) for m in range(len(b)))
''',
        "setup": _RNG,
        "tests": [
            {"call": "shift_equivariant(np.array([1., 0, 0, 0, 0, 0, 0, 0]), np.array([1., 2.]), 2, 2)", "expect": "True"},
            {"call": "shift_equivariant(np.array([1., 0, 0, 0, 0, 0, 0, 0]), np.array([1., 2.]), 2, 1)", "expect": "False"},
            {"call": "shift_equivariant(_rng(0).standard_normal(12), np.array([1., -2., 0.5]), 1, 5)", "expect": "True", "hidden": True},
            {"call": "shift_equivariant(np.array([1., 0, 1, 0, 1, 0, 1, 0]), np.array([1.]), 2, 1)", "expect": "False", "hidden": True},
            {"call": "shift_equivariant(np.full(8, 3.), np.array([1., 2., 3.]), 2, 1)", "expect": "True", "hidden": True},
            {"call": "shift_equivariant(_rng(1).standard_normal(16), np.array([0.25, 0.5, 0.25]), 4, 8)", "expect": "True", "hidden": True},
            {"call": "shift_equivariant(_rng(2).standard_normal(16), np.array([0.25, 0.5, 0.25]), 2, 3)", "expect": "False", "hidden": True},
            {"call": "shift_equivariant(np.array([0., 1, 0, 0, 0, 0, 0, 0]), np.array([1., 1.]), 2, 1)", "expect": "True", "hidden": True},
        ],
        "answer": r"""Compute both outputs and try every circular output shift: $O(L^2/s)$ for the check, fine for a test harness.

What it shows: $f(\mathrm{roll}(x, s\,q))[n] = f(x)[n - q]$, so shifts that are multiples of the stride commute (shift the output by $q$); any other shift samples a different **polyphase component** of the dense output, which is not a shift of the one you kept. That is aliasing: subsampling below the signal's Nyquist rate. The alternating signal `[1,0,1,0,...]` with `w=[1]` maps to all-ones or all-zeros depending on a one-sample shift. Fixes: low-pass (blur) before subsampling (BlurPool, Zhang 2019) gives approximate equivariance; adaptive polyphase sampling picks the phase by a shift-invariant rule and restores exact circular equivariance. The same check with flips/rotations is how you verify augmentation consistency of a pipeline.""",
        "links": [{"label": "Making CNNs shift-invariant again (arXiv 1904.11486)", "url": "https://arxiv.org/abs/1904.11486"}],
    },
    # ================================================================== CNNs & ResNets (recall)
    {
        "id": "vis-cnn-equivariance-invariance",
        "type": "recall",
        "track": "vision",
        "concept": "CNNs & ResNets",
        "title": "Are CNNs translation invariant? Equivariance, aliasing, padding",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r""""CNNs are translation invariant." Make this precise: which operations are equivariant, where invariance comes from, what breaks both, and how a CNN can still know absolute position.""",
        "answer": r"""**Equivariance**: a stride-1 convolution satisfies $f(T_\delta x) = T_\delta f(x)$ (exactly with circular padding, up to border effects otherwise) because the same weights are applied at every location. Pointwise nonlinearities and per-channel normalization preserve it. Weight sharing is also why CNNs are sample-efficient: a pattern learned at one location is detected everywhere.

**Invariance** comes only at the end, from global average/max pooling (local max-pooling gives a little tolerance to small shifts).

**What breaks it**: striding and pooling subsample. Only shifts that are multiples of the cumulative stride commute; other shifts change which polyphase component is kept, i.e. aliasing. Classifier outputs can flip under 1-pixel shifts. Fixes: blur before subsampling (BlurPool), adaptive polyphase sampling, or augmentation.

**Absolute position** leaks through zero padding (the border is detectable and the signal propagates inward with depth; CNNs can regress absolute position) and through flatten + FC heads.

Not built in: rotation and scale equivariance. You get them from augmentation, image pyramids/FPN, or group-equivariant convolutions.""",
        "key_points": [
            "stride-1 convolution and pointwise ops are translation-equivariant (shift in, shift out), from weight sharing",
            "invariance comes from global pooling at the end, not from convolution itself",
            "striding/pooling subsample and alias: only shifts that are multiples of the total stride commute; blur-before-subsample (BlurPool) helps",
            "zero padding at the borders (and flatten + FC heads) lets CNNs encode absolute position",
            "no built-in rotation/scale equivariance: augmentation, pyramids, or group-equivariant convs",
        ],
        "links": [{"label": "Making CNNs shift-invariant again (arXiv 1904.11486)", "url": "https://arxiv.org/abs/1904.11486"}],
    },
    {
        "id": "vis-resnet-design",
        "type": "recall",
        "track": "vision",
        "concept": "CNNs & ResNets",
        "title": "What made depth work: ResNet design details",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Briefly: what problem did ResNet solve, and which design details of ResNet-50 matter (bottleneck, shortcuts, downsampling, initialization)? What did pre-activation ResNets change?""",
        "answer": r"""**Problem**: the *degradation* problem. With BN and He init, deep plain nets no longer had vanishing activations at init, yet a 56-layer plain net had higher **training** error than a 20-layer one: an optimization failure, not overfitting. Residual blocks $y = x + F(x)$ make the identity the default and give gradients a direct path.

**ResNet-50 details**:
- Bottleneck block: 1×1 reduce (256→64), 3×3 at 64, 1×1 expand (64→256): $256\cdot64 + 9\cdot64^2 + 64\cdot256 = 69{,}632$ weights vs $1{,}179{,}648$ for two 3×3 convs at 256 channels, so depth is cheap.
- Shortcuts: identity when shapes match; 1×1 strided projection + BN when channels/resolution change.
- Stem: 7×7 stride-2 conv + 3×3 stride-2 max-pool (/4); stages downsample in their first block; global average pool + one FC head instead of large FC layers.
- Init: He init, and zero-init the last BN $\gamma$ of each residual branch so every block starts as the identity (used for large-batch training).

**Pre-activation ResNet** (He et al. 2016b): BN→ReLU→conv inside the branch and nothing after the addition, so the skip path is a pure identity from input to output: $x_L = x_l + \sum_i F(x_i)$. Trains 1000-layer nets; the direct analog of pre-LN transformers.""",
        "key_points": [
            "degradation: deeper plain nets had higher training error, an optimization problem rather than overfitting",
            "bottleneck 1x1 reduce -> 3x3 -> 1x1 expand: ~70K weights vs ~1.18M for two 3x3 convs at 256 channels",
            "identity shortcuts when shapes match, 1x1 strided projection when they change",
            "zero-init the last BN gamma per residual branch so each block starts as identity",
            "pre-activation (BN-ReLU-conv inside the branch, clean identity path) eases very deep training, like pre-LN",
        ],
        "links": [{"label": "ResNet (arXiv 1512.03385)", "url": "https://arxiv.org/abs/1512.03385"},
                  {"label": "Identity mappings (arXiv 1603.05027)", "url": "https://arxiv.org/abs/1603.05027"}],
    },
    {
        "id": "vis-efficient-cnns",
        "type": "recall",
        "track": "vision",
        "concept": "CNNs & ResNets",
        "title": "Modern CNN design: inverted residuals, SE, compound scaling, ConvNeXt",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Explain the design ideas behind efficient and modern CNNs: MobileNetV2's inverted residual with a linear bottleneck, squeeze-and-excitation, EfficientNet's compound scaling, and ConvNeXt's modernization of ResNet. What does each change, and why does it help?""",
        "answer": r"""**MobileNetV2 inverted residual**: 1×1 conv **expands** a narrow tensor (factor $t = 6$), a 3×3 **depthwise** conv filters it, and a 1×1 conv **projects** back to narrow. The skip connects the narrow bottlenecks (the reverse of ResNet's wide-narrow-wide). The projection is **linear** (no ReLU): ReLU in a low-dimensional space destroys information, while in the expanded space it is cheap to keep. Depthwise convs cost $k^2C$ per pixel instead of $k^2C^2$, and only narrow tensors need to persist between blocks.

**Squeeze-and-excitation**: global average pool each channel (squeeze), a bottleneck MLP (reduction $r = 16$) with a sigmoid output (excitation), then rescale the channels. Cheap, input-dependent channel attention; it won ILSVRC 2017 and became standard in mobile blocks (MBConv).

**EfficientNet compound scaling**: scaling only depth, width or resolution saturates. Scale all three with one coefficient $\phi$: depth $\alpha^\phi$, width $\beta^\phi$, resolution $\gamma^\phi$, with $\alpha\beta^2\gamma^2\approx 2$ so FLOPs (∝ $d\,w^2r^2$) roughly double per unit of $\phi$; $\alpha = 1.2, \beta = 1.1, \gamma = 1.15$ were found by a small grid search on the NAS-designed B0.

**ConvNeXt**: start from ResNet-50 and apply a modern training recipe (AdamW, long schedule, Mixup/CutMix/RandAugment, stochastic depth, label smoothing: about +2.7 points alone), then transformer-inspired design changes: stage ratio (3,3,9,3), a 4×4 stride-4 "patchify" stem, depthwise convs with wider stages, inverted bottlenecks, 7×7 kernels, GELU, fewer activations and norms, LayerNorm instead of BN, separate downsampling layers. The result matches Swin at equal FLOPs: much of the ViT-vs-CNN gap was recipe and macro design.

**Caveat**: FLOPs and parameter counts are poor latency proxies; depthwise and SE operations are memory-bound on GPUs.""",
        "key_points": [
            "MobileNetV2: 1x1 expand -> 3x3 depthwise -> linear 1x1 projection, residual between narrow bottlenecks; no ReLU after the projection to avoid losing information",
            "SE block: global average pool -> bottleneck MLP -> sigmoid channel weights that rescale the feature maps",
            "EfficientNet: scale depth, width and resolution together (alpha^phi, beta^phi, gamma^phi with alpha*beta^2*gamma^2 ~ 2, FLOPs roughly double per phi)",
            "ConvNeXt: modern training recipe plus patchify stem, stage ratios, large depthwise kernels, inverted bottleneck, GELU, LayerNorm lets a pure CNN match Swin",
            "FLOPs/params are poor latency proxies: depthwise convs and SE are memory-bound",
        ],
        "links": [{"label": "MobileNetV2 (arXiv 1801.04381)", "url": "https://arxiv.org/abs/1801.04381"},
                  {"label": "EfficientNet (arXiv 1905.11946)", "url": "https://arxiv.org/abs/1905.11946"},
                  {"label": "ConvNeXt (arXiv 2201.03545)", "url": "https://arxiv.org/abs/2201.03545"}],
        "source": "https://arxiv.org/abs/2201.03545",
    },
    # ================================================================== Vision Transformers
    {
        "id": "vis-vit-patch-embed",
        "type": "code",
        "track": "vision",
        "concept": "Vision Transformers",
        "title": "ViT patchify + linear embed + [CLS] + positions",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement the ViT input stem.

`vit_embed(x, P, W_e, b_e, cls, pos) -> tokens`

- `x`: image `(H, W, C)` with `H` and `W` divisible by `P`.
- Split into non-overlapping `P×P` patches in **row-major** order over the patch grid (patch `(r, c)` has index `r * (W // P) + c`). Flatten each patch in `(row, col, channel)` order, i.e. `x[rP:(r+1)P, cP:(c+1)P, :].reshape(-1)`, a vector of length `P*P*C`.
- Embed: `patches @ W_e + b_e` with `W_e`: `(P*P*C, D)`, `b_e`: `(D,)`.
- Prepend the learned `cls` vector `(D,)` and add `pos` `(N+1, D)` (row 0 belongs to `cls`).
- Return `(N+1, D)`, $N = HW/P^2$.

**Example**
```
x = np.arange(16.).reshape(4, 4, 1); P = 2; W_e = I_4; b_e = 0; cls = [-1]*4; pos = 0
-> [[-1,-1,-1,-1], [0,1,4,5], [2,3,6,7], [8,9,12,13], [10,11,14,15]]
```""",
        "starter": "def vit_embed(x, P, W_e, b_e, cls, pos):\n    import numpy as np\n    pass\n",
        "solution": '''def vit_embed(x, P, W_e, b_e, cls, pos):
    import numpy as np
    H, W, C = x.shape
    gh, gw = H // P, W // P
    patches = x.reshape(gh, P, gw, P, C).transpose(0, 2, 1, 3, 4).reshape(gh * gw, P * P * C)
    tokens = patches @ W_e + b_e
    return np.concatenate([cls[None, :], tokens], axis=0) + pos
''',
        "setup": _VIT_REF,
        "tests": [
            {"call": "vit_embed(np.arange(16.).reshape(4, 4, 1), 2, np.eye(4), np.zeros(4), np.full(4, -1.), np.zeros((5, 4)))",
             "expect": "np.array([[-1., -1, -1, -1], [0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]])"},
            {"call": "vit_embed(*_vit_case(0, 32, 48, 3, 16, 8)).shape", "expect": "(7, 8)"},
            {"call": "vit_embed(*_vit_case(1, 12, 8, 3, 4, 5))", "expect": "_vit_ref(*_vit_case(1, 12, 8, 3, 4, 5))", "hidden": True},
            {"call": "vit_embed(*_vit_case(2, 6, 9, 2, 3, 4))",
             "check": "np.allclose(out[1:] - _vit_case(2, 6, 9, 2, 3, 4)[5][1:], _patch_conv(*_vit_case(2, 6, 9, 2, 3, 4)[:4]))", "hidden": True},
            {"call": "vit_embed(*_vit_case(3, 4, 4, 1, 4, 3))",
             "check": "out.shape == (2, 3) and np.allclose(out[0], _vit_case(3, 4, 4, 1, 4, 3)[4] + _vit_case(3, 4, 4, 1, 4, 3)[5][0])", "hidden": True},
        ],
        "answer": r"""One reshape/transpose: `(gh, P, gw, P, C) -> (gh, gw, P, P, C) -> (N, P*P*C)`, then a single GEMM. The whole stem is identical to a conv with kernel = stride = $P$ and $D$ output channels (that is how it is implemented in practice), followed by flatten.

Pitfalls: reshaping `(H, W, C)` straight to `(N, P*P*C)` without the transpose mixes rows of different patches; the flatten order must match how `W_e` was trained (PyTorch's conv weight is `(D, C, P, P)`, i.e. channel-major, so loading pretrained weights needs a permute); `pos` includes the CLS slot. Cost: $N \cdot P^2 C \cdot D$ MACs, negligible next to the transformer. Token count $N = HW/P^2$ is what drives attention cost: ViT-B/16 at 224 has 196 + 1 tokens, at 384 has 576 + 1, so fine-tuning at higher resolution interpolates `pos` (2-D bicubic) to the new grid.""",
        "links": [{"label": "ViT (arXiv 2010.11929)", "url": "https://arxiv.org/abs/2010.11929"}],
    },
    {
        "id": "vis-vit-deit-swin",
        "type": "recall",
        "track": "vision",
        "concept": "Vision Transformers",
        "title": "ViT design, DeiT's data-efficient recipe, Swin",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Walk through ViT's design choices that matter in practice (tokens, CLS vs pooling, positions at higher resolution). Then: what did DeiT change to train ViTs on ImageNet-1k only, and what do hierarchical models like Swin add?""",
        "answer": r"""**ViT**: $P\times P$ patches (a conv with kernel = stride = $P$) → linear embed → prepend learnable [CLS] → add learned 1-D position embeddings → pre-LN transformer → head on CLS (global average pooling of patch tokens works as well). ViT-B/16 at 224²: 196 patches + CLS. Fine-tuning at higher resolution keeps $P$, so the sequence grows and the position embeddings are 2-D interpolated to the new grid. Smaller patches = more tokens = quadratically more attention, better accuracy. From scratch on ImageNet-1k ViT trails ResNets; with ImageNet-21k/JFT pretraining it overtakes them.

**DeiT** (ImageNet-1k only, no extra data): heavy augmentation and regularization (RandAugment, Mixup, CutMix, random erasing, repeated augmentation, stochastic depth, AdamW, long schedules) plus **distillation**: an extra *distillation token*, alongside CLS, whose output is trained against a CNN teacher (RegNet); hard-label distillation (teacher argmax) beat soft. The CNN teacher transfers its inductive bias.

**Swin**: hierarchical stages with patch merging (strides 4/8/16/32, like a CNN, so it plugs into FPN and dense heads), attention within local $M\times M$ windows (cost linear in image size), **shifted windows** in alternate layers for cross-window mixing, relative position bias. ConvNeXt later showed a modernized CNN matches Swin, so much of the gap was training recipe and macro design.""",
        "key_points": [
            "patchify = conv with kernel = stride = P; prepend CLS, add learned position embeddings; 224/16 gives 196 patches + CLS",
            "higher-resolution fine-tuning keeps P so the sequence grows; position embeddings are 2-D interpolated",
            "DeiT: ImageNet-1k only via heavy augmentation/regularization plus a distillation token trained against a CNN teacher (hard distillation best)",
            "Swin: hierarchical patch merging, windowed attention (linear in image size), shifted windows for cross-window mixing",
            "ConvNeXt: a modernized CNN matches Swin, so training recipe matters as much as architecture",
        ],
        "links": [{"label": "DeiT (arXiv 2012.12877)", "url": "https://arxiv.org/abs/2012.12877"},
                  {"label": "Swin (arXiv 2103.14030)", "url": "https://arxiv.org/abs/2103.14030"}],
    },
    {
        "id": "vis-vit-resolution-flops",
        "type": "puzzle",
        "track": "vision",
        "concept": "Vision Transformers",
        "title": "ViT-B/16 compute at 224 vs 448",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""ViT-B/16 ($d = 768$, MLP width $4d$) is fine-tuned at 448×448 instead of 224×224, keeping the patch size 16. Count per-layer MACs as $12Nd^2$ (QKV + output projection + MLP) $+\;2N^2d$ ($QK^\top$ and attention-times-$V$), with $N$ the number of patch tokens (ignore CLS, norms, softmax).

By what factor does per-layer compute grow? Give 2 decimals.""",
        "final_answer": "4.49",
        "accept": ["4.49", "4.4896"],
        "answer_tol": 0.01,
        "answer": r"""Tokens: $224/16 = 14 \Rightarrow N = 196$; $448/16 = 28 \Rightarrow N = 784$ (4× more).

Per layer, factor out $Nd$: MACs $= Nd\,(12d + 2N)$.
- 224: $196\cdot768\cdot(9216 + 392) = 196\cdot768\cdot9608$
- 448: $784\cdot768\cdot(9216 + 1568) = 784\cdot768\cdot10784$

Ratio $= 4\cdot\frac{10784}{9608} \approx \mathbf{4.49}$.

So it is close to linear (4×), not quadratic (16×): at $N = 784$ the $N^2$ attention term is still only $2N/(12d) = 1568/9216 \approx 17\%$ of the linear-layer term. Attention dominates only once $N > 6d = 4608$ tokens (e.g. 1088² at patch 16). This is why "ViTs are quadratic" matters mainly for high-resolution dense tasks and video, and why windowed attention (Swin) or token merging pays off there.""",
    },
    # ================================================================== Self-supervised learning (code)
    {
        "id": "vis-simclr-nt-xent",
        "type": "code",
        "track": "vision",
        "concept": "Self-supervised learning",
        "title": "SimCLR NT-Xent loss over 2N views",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement SimCLR's NT-Xent loss.

`nt_xent(z, tau=0.5) -> float`

- `z`: `(2N, D)` projections; row `k` and row `k + N` are the two augmented views of image `k` (so the positive of row `i` is row `(i + N) mod 2N`).
- Cosine similarity $s_{ij} = \hat z_i^\top \hat z_j$ after L2-normalizing rows.
- For anchor $i$: $\ell_i = -\log \dfrac{\exp(s_{i,p(i)}/\tau)}{\sum_{j \ne i} \exp(s_{ij}/\tau)}$: the denominator runs over **all other $2N-1$ views**, including the other image's same-side views, and excludes $i$ itself.
- Return the mean of $\ell_i$ over all $2N$ anchors. Must be stable for $\tau = 0.01$.

**Example**
```
z = [e1, e2, e1, e2] (N=2), tau=0.5  ->  log(1 + 2 e^{-2}) ≈ 0.23954
z = np.ones((6, 3))                   ->  log 5
```""",
        "starter": "def nt_xent(z, tau=0.5):\n    import numpy as np\n    pass\n",
        "solution": '''def nt_xent(z, tau=0.5):
    import numpy as np
    z = z / np.linalg.norm(z, axis=1, keepdims=True)
    n2 = z.shape[0]
    N = n2 // 2
    S = z @ z.T / tau
    np.fill_diagonal(S, -np.inf)
    pos = np.concatenate([np.arange(N, n2), np.arange(0, N)])
    m = S.max(axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(S - m).sum(axis=1))
    return float(np.mean(lse - S[np.arange(n2), pos]))
''',
        "setup": _NTX_REF,
        "tests": [
            {"call": "nt_xent(np.array([[1., 0, 0, 0], [0, 1., 0, 0], [1., 0, 0, 0], [0, 1., 0, 0]]), 0.5)", "expect": "np.log(1 + 2 * np.exp(-2.))"},
            {"call": "nt_xent(np.ones((6, 3)), 0.5)", "expect": "np.log(5.)"},
            {"call": "nt_xent(_rng(0).standard_normal((8, 5)), 0.2)", "expect": "_ntx_ref(_rng(0).standard_normal((8, 5)), 0.2)", "tol": 1e-9, "hidden": True},
            {"call": "nt_xent(5 * _rng(1).standard_normal((4, 3)), 1.0)", "expect": "_ntx_ref(_rng(1).standard_normal((4, 3)), 1.0)", "tol": 1e-9, "hidden": True},
            {"call": "nt_xent(np.array([[1., 0, 0], [0, 1., 0], [1., 0, 0], [0, 1., 0]]), 0.01)", "check": "np.isfinite(out) and 0 <= out < 1e-30", "hidden": True},
        ],
        "answer": r"""Normalize, build the $2N\times2N$ similarity matrix, mask the diagonal with $-\infty$ (never let an anchor be its own positive or negative), then a row-wise log-sum-exp CE whose target column is $i \pm N$. Cost $O(N^2D)$.

How it differs from CLIP-style symmetric InfoNCE: there the logits are only cross-view ($N\times N$, $N-1$ negatives per row); here both views of every other image are negatives ($2N-2$ negatives), and each of the $2N$ anchors contributes. Pitfalls: forgetting to remove self-similarity (it is the largest entry, $1/\tau$, and swamps the softmax); wrong positive index; no max-subtraction (logits of 100 at $\tau = 0.01$). SimCLR's findings that make this work: large batches/long training (more negatives), crop + color-distortion augmentation, an MLP projection head whose input (not output) is the representation used downstream, and global (cross-device) BN.""",
        "links": [{"label": "SimCLR (arXiv 2002.05709)", "url": "https://arxiv.org/abs/2002.05709"}],
    },
    {
        "id": "vis-mae-masking-loss",
        "type": "code",
        "track": "vision",
        "concept": "Self-supervised learning",
        "title": "MAE random masking + masked-only reconstruction loss",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement the two MAE pieces (following the official implementation's conventions).

**1.** `random_masking(num_patches, mask_ratio, seed) -> (ids_keep, mask, ids_restore)`
- `rng = np.random.default_rng(seed)`; `noise = rng.random(num_patches)`; `ids_shuffle = np.argsort(noise, kind="stable")` (ascending: small noise is kept); `ids_restore = np.argsort(ids_shuffle, kind="stable")`.
- `len_keep = int(num_patches * (1 - mask_ratio))`; `ids_keep = ids_shuffle[:len_keep]` (in shuffled order, not sorted).
- `mask`: float array `(num_patches,)` in the **original** patch order, 1 = masked, 0 = visible.

**2.** `mae_loss(pred, target, mask, norm_pix=True, eps=1e-6) -> float`
- `pred`, `target`: `(num_patches, P)` patch pixels in original order.
- If `norm_pix`: normalize each target patch by its own mean and **unbiased** variance: $(t - \mu)/\sqrt{\sigma^2_{\text{unbiased}} + \epsilon}$.
- Per-patch MSE (mean over the `P` values), then average over **masked patches only**.

**Example**
```
random_masking(8, 0.75, 0)  -> ids_keep = [3, 2], mask = [1,1,0,0,1,1,1,1]
mae_loss(np.zeros((3, 2)), [[1,3],[2,2],[0,4]], [1,0,1], norm_pix=False) -> (5 + 8) / 2 = 6.5
```""",
        "starter": "def random_masking(num_patches, mask_ratio, seed):\n    import numpy as np\n    pass\n\n\ndef mae_loss(pred, target, mask, norm_pix=True, eps=1e-6):\n    import numpy as np\n    pass\n",
        "solution": '''def random_masking(num_patches, mask_ratio, seed):
    import numpy as np
    rng = np.random.default_rng(seed)
    noise = rng.random(num_patches)
    ids_shuffle = np.argsort(noise, kind="stable")
    ids_restore = np.argsort(ids_shuffle, kind="stable")
    len_keep = int(num_patches * (1 - mask_ratio))
    ids_keep = ids_shuffle[:len_keep]
    mask = np.ones(num_patches)
    mask[:len_keep] = 0
    mask = mask[ids_restore]
    return ids_keep, mask, ids_restore


def mae_loss(pred, target, mask, norm_pix=True, eps=1e-6):
    import numpy as np
    pred = np.asarray(pred, dtype=float)
    target = np.asarray(target, dtype=float)
    mask = np.asarray(mask, dtype=float)
    if norm_pix:
        mu = target.mean(axis=-1, keepdims=True)
        var = target.var(axis=-1, ddof=1, keepdims=True)
        target = (target - mu) / np.sqrt(var + eps)
    per_patch = ((pred - target) ** 2).mean(axis=-1)
    return float((per_patch * mask).sum() / mask.sum())
''',
        "setup": _RNG,
        "tests": [
            {"call": "random_masking(8, 0.75, 0)[0]", "expect": "np.array([3, 2])"},
            {"call": "random_masking(8, 0.75, 0)[1]", "expect": "np.array([1., 1, 0, 0, 1, 1, 1, 1])"},
            {"call": "mae_loss(np.zeros((3, 2)), np.array([[1., 3.], [2., 2.], [0., 4.]]), np.array([1., 0., 1.]), norm_pix=False)", "expect": "6.5"},
            {"call": "random_masking(196, 0.75, 3)",
             "check": "len(out[0]) == 49 and out[1].sum() == 147 and np.all(out[1][out[0]] == 0) and np.array_equal(np.sort(out[0]), np.where(out[1] == 0)[0]) and np.array_equal(np.argsort(out[2])[:49], out[0])", "hidden": True},
            {"call": "random_masking(8, 0.75, 0)[2]", "expect": "np.array([4, 2, 1, 0, 6, 7, 3, 5])", "hidden": True},
            {"call": "mae_loss(np.zeros((3, 2)), np.array([[1., 3.], [2., 2.], [0., 4.]]), np.array([1., 0., 1.]))",
             "expect": "0.5 * (1 / (2 + 1e-6) + 4 / (8 + 1e-6))", "tol": 1e-9, "hidden": True},
            {"call": "mae_loss(_rng(0).standard_normal((6, 4)), _rng(1).standard_normal((6, 4)), np.ones(6), norm_pix=False)",
             "expect": "np.mean((_rng(0).standard_normal((6, 4)) - _rng(1).standard_normal((6, 4))) ** 2)", "tol": 1e-9, "hidden": True},
        ],
        "answer": r"""Masking is "shuffle by random noise, keep a prefix": `ids_keep` gathers visible tokens for the encoder; `ids_restore` unshuffles after the decoder appends mask tokens (`concat(encoded, mask_tokens)[ids_restore]`), so every token returns to its original position before adding decoder position embeddings. $O(N\log N)$.

Pitfalls: `mask` must be in original order (build it in shuffled order, then gather with `ids_restore`); the loss averages over **masked** patches only (loss on visible patches hurts: they are trivially copied); `norm_pix` uses per-patch statistics with torch's default unbiased variance, and a constant patch normalizes to 0 thanks to $\epsilon$. Float gotcha: `int(10 * (1 - 0.9)) == 0` because `1 - 0.9 = 0.0999...`. Per-sample noise (one row per image in a batch) gives each image its own mask with the same `len_keep`, so visible tokens stay a dense tensor.""",
        "links": [{"label": "MAE (arXiv 2111.06377)", "url": "https://arxiv.org/abs/2111.06377"}],
    },
    {
        "id": "vis-dino-loss-centering",
        "type": "code",
        "track": "vision",
        "concept": "Self-supervised learning",
        "title": "DINO loss: centered + sharpened teacher, multi-crop pairs",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Implement DINO's loss and center update for one step.

`dino_loss(t_out, s_out, center, tau_t=0.04, tau_s=0.1, m=0.9) -> (loss, new_center)`

- `t_out`: `(2, B, K)` teacher logits for the 2 global crops. `s_out`: `(V, B, K)` student logits for `V >= 2` crops, where student views 0 and 1 are the same two global crops (the rest are local crops). `center`: `(K,)`.
- Teacher: $P_t = \mathrm{softmax}\big((t - c)/\tau_t\big)$ (centered, sharpened). Student: $\log P_s = \mathrm{log\_softmax}(s/\tau_s)$.
- Loss: for every pair (teacher view $i \in \{0,1\}$, student view $v$) with $v \ne i$, compute the batch mean of $-\sum_k P_t[i]_k \log P_s[v]_k$; return the average over all $2V - 2$ pairs (a Python float).
- `new_center = m * center + (1 - m) * mean of t_out over all 2B teacher rows`.

**Example**
```
dino_loss(np.zeros((2, 3, 4)), np.zeros((4, 3, 4)), np.zeros(4))  -> (log 4, zeros(4))
```""",
        "starter": "def dino_loss(t_out, s_out, center, tau_t=0.04, tau_s=0.1, m=0.9):\n    import numpy as np\n    pass\n",
        "solution": '''def dino_loss(t_out, s_out, center, tau_t=0.04, tau_s=0.1, m=0.9):
    import numpy as np
    def softmax(z):
        z = z - z.max(axis=-1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=-1, keepdims=True)
    def log_softmax(z):
        z = z - z.max(axis=-1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    pt = softmax((t_out - center) / tau_t)
    ls = log_softmax(s_out / tau_s)
    total, n = 0.0, 0
    for i in range(pt.shape[0]):
        for v in range(ls.shape[0]):
            if v == i:
                continue
            total += np.mean(-(pt[i] * ls[v]).sum(axis=-1))
            n += 1
    new_center = m * center + (1 - m) * t_out.reshape(-1, t_out.shape[-1]).mean(axis=0)
    return float(total / n), new_center
''',
        "setup": _DINO_REF,
        "tests": [
            {"call": "dino_loss(np.zeros((2, 3, 4)), np.zeros((4, 3, 4)), np.zeros(4))", "expect": "(np.log(4.), np.zeros(4))"},
            {"call": "dino_loss(np.full((2, 2, 3), 2.), np.zeros((2, 2, 3)), np.ones(3), m=0.5)[1]", "expect": "np.full(3, 1.5)"},
            {"call": "dino_loss(_rng(0).standard_normal((2, 4, 6)), _rng(1).standard_normal((5, 4, 6)), _rng(2).standard_normal(6) * 0.1)",
             "expect": "_dino_ref(_rng(0).standard_normal((2, 4, 6)), _rng(1).standard_normal((5, 4, 6)), _rng(2).standard_normal(6) * 0.1, 0.04, 0.1, 0.9)", "tol": 1e-8, "hidden": True},
            {"call": "dino_loss(_rng(3).standard_normal((2, 3, 5)), _rng(4).standard_normal((2, 3, 5)), np.zeros(5), 0.07, 0.2, 0.99)",
             "expect": "_dino_ref(_rng(3).standard_normal((2, 3, 5)), _rng(4).standard_normal((2, 3, 5)), np.zeros(5), 0.07, 0.2, 0.99)", "tol": 1e-8, "hidden": True},
            {"call": "dino_loss(_rng(5).standard_normal((2, 3, 5)), _rng(6).standard_normal((3, 3, 5)) + 7.0, np.zeros(5))[0]",
             "expect": "dino_loss(_rng(5).standard_normal((2, 3, 5)), _rng(6).standard_normal((3, 3, 5)), np.zeros(5))[0]", "tol": 1e-9, "hidden": True},
            {"call": "dino_loss(30 * _rng(7).standard_normal((2, 2, 4)), 30 * _rng(8).standard_normal((3, 2, 4)), np.zeros(4), 0.01, 0.05)[0]",
             "check": "np.isfinite(out)", "hidden": True},
        ],
        "answer": r"""Stable softmax for the teacher, stable log-softmax for the student, then loop over the $2(V-1)$ (teacher view, student view) pairs that are *different* crops; the teacher never sees local crops, which forces local-to-global correspondence. The center update uses the **pre-centering** teacher logits of the whole batch (an EMA of the batch mean), and no gradient flows into the teacher (its weights are an EMA of the student's).

Why both operations: centering subtracts a running mean so no single dimension can win for every input (prevents one-hot collapse) but by itself pushes toward a uniform output; sharpening ($\tau_t = 0.04 \ll \tau_s = 0.1$) pushes away from uniform. The balance is the only collapse-prevention mechanism (no negatives, no predictor). Monitoring: the teacher's entropy and the KL between teacher and student; both going to 0 signals collapse. Pitfalls: averaging the student over pairs where $v = i$ (same crop, trivially solvable), and updating the center with centered logits.""",
        "links": [{"label": "DINO (arXiv 2104.14294)", "url": "https://arxiv.org/abs/2104.14294"}],
    },
    # ================================================================== Self-supervised learning (recall)
    {
        "id": "vis-simclr-findings",
        "type": "recall",
        "track": "vision",
        "concept": "Self-supervised learning",
        "title": "SimCLR's findings and the projection head",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""What were SimCLR's key empirical findings, and why is the downstream representation taken *before* the projection head?""",
        "answer": r"""Setup: two random augmentations per image; encoder $f$ (ResNet-50) gives $h$, an MLP projection head $g$ gives $z$; NT-Xent over the $2N$ views with cosine similarity and temperature; positives are the two views of the same image, the other $2N-2$ views are negatives.

Findings:
1. **Augmentation composition matters most.** Random resized crop + strong color distortion is the key pair. With crops alone the task is solvable from color histograms (two crops of one image share color statistics), a shortcut.
2. **Nonlinear projection head.** Linear-probe accuracy on $h$ is over 10 points higher than on $z$. The contrastive loss makes $z$ invariant to the augmentations, so $z$ discards information (color, orientation) that is useful downstream; the head absorbs that invariance and $h$ keeps it.
3. **Scale**: larger batches (4096-8192, LARS) and longer training help much more than in supervised learning, because more negatives give a better contrastive estimate; a well-chosen temperature with normalized embeddings matters.
4. **Bigger models gain more** from unsupervised pretraining than supervised ones.
5. **Global BN**: with per-device BN, positives on the same device can be matched through batch statistics (an information leak), so BN statistics are aggregated across devices.""",
        "key_points": [
            "two augmented views per image are positives; the other 2N-2 views are negatives; NT-Xent with cosine similarity and temperature",
            "augmentation composition is critical: random crop + strong color distortion (crops alone are solvable via color histograms)",
            "nonlinear projection head; use pre-head features h because the head's output discards augmentation-related information",
            "large batches / long training (more negatives) help a lot",
            "global (cross-device) BN to prevent batch-statistics information leakage",
        ],
        "links": [{"label": "SimCLR (arXiv 2002.05709)", "url": "https://arxiv.org/abs/2002.05709"}],
    },
    {
        "id": "vis-invent-moco",
        "type": "intuition",
        "track": "vision",
        "concept": "Self-supervised learning",
        "title": "Invent MoCo: many negatives on a small batch",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Contrastive learning improves with the number of negatives, but your GPUs fit batch 256. Propose a way to contrast each query against ~65K negatives per step. What goes wrong with the naive version, and how do you fix it?""",
        "answer": r"""**Idea**: keep a FIFO **queue** of key embeddings from previous minibatches as the negative dictionary; each step enqueue the current keys and dequeue the oldest. The number of negatives (65,536) is decoupled from the batch size, and old keys need no gradient.

**Naive failure**: if keys come from the same rapidly changing encoder (or from a per-sample memory bank refreshed once per epoch), keys from different steps live in **different embedding spaces**. The comparison becomes inconsistent: the query can be discriminated by staleness rather than content, and training degrades.

**Fix**: compute keys with a separate **momentum encoder**, $\theta_k \leftarrow m\,\theta_k + (1-m)\,\theta_q$ with $m = 0.999$, updated without gradients. It changes slowly, so all keys in the queue are approximately from the same encoder. MoCo's ablation: $m = 0.999$ works best, and $m = 0$ (copying the query encoder) fails to converge.

Loss: InfoNCE with query $q$, positive $k_+$ (the other view through the key encoder), negatives from the queue, $\tau = 0.07$.

**Shuffle BN**: within-device BN lets query and its positive key "communicate" through batch statistics; MoCo shuffles samples across GPUs before the key encoder.

Lineage: MoCo v2 adds SimCLR's MLP head and augmentations; MoCo v3 (ViT) drops the queue for large batches and stabilizes training by freezing the random patch projection. The momentum encoder idea reappears in BYOL and DINO.""",
        "key_points": [
            "a FIFO queue of keys from past minibatches serves as negatives, decoupling dictionary size from batch size",
            "keys from a fast-changing encoder are inconsistent across steps (different embedding spaces)",
            "momentum (EMA) key encoder theta_k <- m theta_k + (1-m) theta_q, m ~ 0.999, no gradients to keys",
            "InfoNCE over the positive key and queued negatives with temperature ~0.07",
            "shuffling BN across GPUs prevents intra-batch statistics leakage between query and key",
        ],
        "links": [{"label": "MoCo (arXiv 1911.05722)", "url": "https://arxiv.org/abs/1911.05722"},
                  {"label": "MoCo v3 (arXiv 2104.02057)", "url": "https://arxiv.org/abs/2104.02057"}],
    },
    {
        "id": "vis-byol-collapse",
        "type": "intuition",
        "track": "vision",
        "concept": "Self-supervised learning",
        "title": "No negatives: why BYOL/SimSiam don't collapse",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Drop negatives entirely: two views of an image, an online network predicts the target network's embedding of the other view, and the loss is MSE between L2-normalized vectors. A constant output gives zero loss. Why doesn't training collapse, which components are necessary, and how would you detect partial collapse?""",
        "answer": r"""Collapse is a **global minimum** of this objective, so avoiding it is a property of the architecture and optimization dynamics, not of the loss.

**BYOL**: online = encoder + projector + **predictor** $q$; target = EMA of online encoder + projector; loss $\|\bar q(z_{\text{online}}) - \overline{\mathrm{sg}(z_{\text{target}})}\|^2$ (bars = normalization), symmetrized over the two views.

**What is necessary** (SimSiam ablations): the **stop-gradient** on the target branch (remove it and the model collapses immediately) and a **trained predictor** (removing it collapses; fixing it at random init also fails, though by non-convergence rather than collapse). The **EMA target is not necessary**: a weight-shared target works, the EMA helps. BN in the heads helps, but the early hypothesis that BN leaks implicit negatives was refuted: BYOL also works with GroupNorm + weight standardization.

**Intuition**: with stop-gradient the problem behaves like alternating optimization (SimSiam's EM / k-means view: the target is a per-step fixed estimate), and analyses of the linear dynamics show the predictor aligning with the representation correlation matrix, leaving non-collapsed fixed points stable.

**Detection**: the per-dimension std of the normalized embeddings (about $1/\sqrt d$ when healthy, toward 0 when collapsed), and the eigenvalue spectrum / effective rank of the embedding covariance to catch **dimensional collapse**. Methods that regularize this explicitly: VICReg (variance + covariance terms), Barlow Twins (cross-correlation toward identity).""",
        "key_points": [
            "a constant representation is a global minimum, so avoiding collapse depends on architecture/optimization dynamics",
            "stop-gradient on the target branch is essential (SimSiam)",
            "the predictor is essential; the EMA target helps but is not strictly necessary",
            "BN is not the essential mechanism: BYOL works with GroupNorm + weight standardization",
            "detect collapse via per-dimension std of normalized embeddings / effective rank of the covariance; VICReg/Barlow Twins regularize it explicitly",
        ],
        "links": [{"label": "BYOL (arXiv 2006.07733)", "url": "https://arxiv.org/abs/2006.07733"},
                  {"label": "SimSiam (arXiv 2011.10566)", "url": "https://arxiv.org/abs/2011.10566"}],
    },
    {
        "id": "vis-alignment-uniformity",
        "type": "math",
        "track": "vision",
        "concept": "Self-supervised learning",
        "title": "Contrastive learning as alignment + uniformity on the hypersphere",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Wang & Isola (2020) argue that contrastive learning optimizes two properties of L2-normalized embeddings $f(x)\in S^{d-1}$. Define the alignment and uniformity losses, show how the InfoNCE loss with $M$ negatives behaves as $M\to\infty$ and how it splits into these two terms, and explain what each property prevents and what the temperature $\tau$ controls.""",
        "answer": r"""**Definitions** (with positive pairs $(x, y)\sim p_\text{pos}$ and independent $x, x'\sim p_\text{data}$):
$$\mathcal L_\text{align} = \mathbb E_{(x,y)}\lVert f(x) - f(y)\rVert_2^2,\qquad \mathcal L_\text{uniform} = \log\mathbb E_{x,x'}\,e^{-t\lVert f(x) - f(x')\rVert_2^2}\ (t = 2).$$
Uniformity is the log of the average pairwise Gaussian potential; it is minimized by spreading the features uniformly over the sphere.

**InfoNCE decomposition**: $\mathcal L = \mathbb E\Big[-\log\frac{e^{f(x)^\top f(y)/\tau}}{e^{f(x)^\top f(y)/\tau} + \sum_{i=1}^{M} e^{f(x)^\top f(x_i^-)/\tau}}\Big]$. Split the log of the ratio and subtract $\log M$; as $M\to\infty$,
$$\mathcal L - \log M \;\to\; -\frac1\tau\,\mathbb E\big[f(x)^\top f(y)\big] + \mathbb E_x\Big[\log\mathbb E_{x^-}e^{f(x)^\top f(x^-)/\tau}\Big].$$
On the sphere $\lVert f(x) - f(y)\rVert^2 = 2 - 2f(x)^\top f(y)$, so the first term is alignment (up to constants) and the second pushes every embedding away from the whole data distribution: a uniformity term (same idea, with the log inside the outer expectation).

**What each prevents**: alignment alone is minimized by a constant map (complete collapse); uniformity alone spreads points without regard to semantics. Together, positives cluster while the dataset fills the sphere, preserving information. Both metrics correlate with downstream linear-probe accuracy, and optimizing them directly works about as well as InfoNCE.

**Temperature**: small $\tau$ makes the softmax over negatives peaky, so the gradient concentrates on the hardest (most similar) negatives and uniformity is enforced locally; large $\tau$ treats negatives evenly. Too small a $\tau$ can push apart semantically similar images (false negatives). The number of negatives matters because the finite-$M$ loss is a noisy estimate of the uniformity term, which is why SimCLR needs large batches and MoCo a queue.""",
        "key_points": [
            "alignment = E over positive pairs of ||f(x) - f(y)||^2 on the unit sphere",
            "uniformity = log E over independent pairs of exp(-t ||f(x) - f(x')||^2), minimized by spreading features uniformly on the sphere",
            "as M -> infinity, InfoNCE - log M -> -(1/tau) E[f(x).f(y)] + E_x log E_{x-} exp(f(x).f(x-)/tau): alignment term + uniformity term",
            "||f(x) - f(y)||^2 = 2 - 2 f(x).f(y) on the sphere links the dot-product and distance forms",
            "alignment alone collapses, uniformity alone ignores semantics; small tau focuses the gradient on the hardest negatives",
        ],
        "links": [{"label": "Alignment and uniformity (arXiv 2005.10242)", "url": "https://arxiv.org/abs/2005.10242"},
                  {"label": "Lilian Weng: contrastive representation learning", "url": "https://lilianweng.github.io/posts/2021-05-31-contrastive/"}],
        "source": "https://lilianweng.github.io/posts/2021-05-31-contrastive/",
    },
    {
        "id": "vis-dino-dinov2",
        "type": "recall",
        "track": "vision",
        "concept": "Self-supervised learning",
        "title": "DINO self-distillation and what DINOv2 added",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Explain DINO's self-distillation: what the teacher is, why both centering and sharpening are needed, and the role of multi-crop. What did DINOv2 add, and why are its frozen features popular for dense and 3-D tasks?""",
        "answer": r"""**DINO**: student and teacher share the architecture (ViT + MLP head to $K = 65{,}536$ dims). The teacher is an **EMA of the student** (momentum 0.996 → 1 on a cosine schedule); no labels, no negatives. Loss: cross-entropy $H(P_t, P_s)$ between the teacher's softmax at temperature $\tau_t \approx 0.04$-$0.07$ and the student's at $\tau_s = 0.1$; gradients flow only into the student.

**Two collapse modes**: one dimension dominates for every input, or the output is uniform. **Centering** subtracts an EMA $c$ of the teacher's batch-mean logits, preventing any dimension from dominating but pushing toward uniform; **sharpening** (low $\tau_t$) pushes away from uniform. Together they balance.

**Multi-crop**: the teacher sees only 2 global crops (224², >50% of the image); the student sees those plus several local crops (96²). Matching local student views to global teacher views enforces local-to-global correspondence. Emergent property: the CLS token's self-attention maps segment objects; k-NN classification works well.

**DINOv2**: a curated 142M-image dataset (LVD-142M, built by retrieval against curated sources plus deduplication), adds the iBOT **masked patch-token** loss (dense features), untied heads, Sinkhorn-Knopp centering (from SwAV), a KoLeo regularizer spreading features uniformly, a short high-resolution phase, and distillation of smaller models from ViT-g.

Frozen DINOv2 patch features are semantically and geometrically consistent across views, so they work with linear heads for depth and segmentation and as features for correspondence and 3-D.""",
        "key_points": [
            "teacher is an EMA of the student; loss is cross-entropy between teacher and student softmaxes, gradient only through the student",
            "centering (subtract EMA mean of teacher logits) stops one dimension dominating but favors uniform outputs",
            "sharpening (low teacher temperature) prevents uniform collapse; centering and sharpening balance",
            "multi-crop: teacher sees only global crops, student sees global + local crops (local-to-global correspondence)",
            "DINOv2: curated LVD-142M data, iBOT masked patch loss, Sinkhorn-Knopp centering, KoLeo regularizer; strong frozen dense features",
        ],
        "links": [{"label": "DINO (arXiv 2104.14294)", "url": "https://arxiv.org/abs/2104.14294"},
                  {"label": "DINOv2 (arXiv 2304.07193)", "url": "https://arxiv.org/abs/2304.07193"}],
    },
    {
        "id": "vis-mae-beit",
        "type": "recall",
        "track": "vision",
        "concept": "Self-supervised learning",
        "title": "Masked image modeling: MAE vs BEiT, and why 75%",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Compare MAE and BEiT. Why does MAE mask 75% of patches when BERT masks 15%? Why is MAE's encoder/decoder asymmetric? How do masked-modeling features differ from contrastive ones under linear probing vs fine-tuning?""",
        "answer": r"""**MAE**: mask 75% of patches uniformly at random. The ViT **encoder sees only the visible 25%** (no mask tokens), so pretraining is ~3× faster or more and scales to huge models. A lightweight decoder (8 blocks, width 512) takes encoded visible tokens + a shared learned mask token at every masked position (with position embeddings) and predicts pixels. Loss: MSE on **masked patches only**, with per-patch normalized pixel targets (better representations). The decoder is discarded after pretraining.

**Why 75%**: images are spatially redundant; at low ratios a missing patch can be inpainted from its neighbors by low-level interpolation. A high ratio forces holistic reasoning. Language tokens are semantically dense, so 15% is already hard.

**Why asymmetric**: mask tokens in the encoder waste compute and create a train/test mismatch (no masks at test time); the decoder can be small because reconstruction detail is not what we want the encoder to specialize in.

**BEiT**: predicts the **discrete visual tokens** (from a pretrained dVAE tokenizer, DALL-E's) of masked patches, with blockwise masking of ~40%; the encoder processes mask tokens. Successors swap the target: BEiT v2 (tokens distilled from CLIP), iBOT (online tokenizer = EMA teacher), data2vec and EVA (feature targets).

**Linear probe vs fine-tune**: MIM features are less linearly separable than contrastive/DINO features (weaker linear probe), but fine-tune extremely well and keep improving with scale (ViT-H MAE fine-tuned reaches 87.8% on ImageNet-1k with no extra data). Contrastive learning bakes in augmentation invariances aligned with class semantics; MIM keeps local, dense information.""",
        "key_points": [
            "MAE masks ~75% at random; images are spatially redundant so low ratios are solvable by interpolation (BERT's 15% suits dense language tokens)",
            "asymmetric: encoder processes only visible patches (no mask tokens, ~3x faster), lightweight decoder adds mask tokens and reconstructs",
            "loss is MSE on masked patches only with per-patch normalized pixel targets",
            "BEiT predicts discrete dVAE visual tokens of masked patches (blockwise ~40% masking), with mask tokens in the encoder",
            "MIM: weaker linear probe but strong fine-tuning and scaling; contrastive features are more linearly separable/invariant",
        ],
        "links": [{"label": "MAE (arXiv 2111.06377)", "url": "https://arxiv.org/abs/2111.06377"},
                  {"label": "BEiT (arXiv 2106.08254)", "url": "https://arxiv.org/abs/2106.08254"}],
    },
    # ================================================================== CLIP & VLMs
    {
        "id": "vis-clip-zero-shot",
        "type": "code",
        "track": "vision",
        "concept": "CLIP & VLMs",
        "title": "CLIP zero-shot classification with prompt ensembling",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Implement CLIP-style zero-shot classification from precomputed embeddings.

`zero_shot(img_emb, text_emb, logit_scale=100.0) -> (pred, probs)`

- `img_emb`: `(B, D)` image embeddings. `text_emb`: `(K, T, D)`: class `k` has `T` prompt templates ("a photo of a {}.", "a sketch of a {}.", ...).
- Class weight: L2-normalize **each template** embedding, average over the `T` templates, then L2-normalize the average again.
- Normalize images; logits = `logit_scale * img_hat @ W.T` (`(B, K)`); `probs` = row softmax (stable); `pred` = argmax (int array `(B,)`).

**Example**
```
text_emb = [[[10, 0], [0, 1]],    # class 0: templates point along x and y
            [[0, 1], [0, 1]]]     # class 1: along y
zero_shot([[0.45, 1.0]], text_emb)[0] -> [0]   (class 0 weight is [0.707, 0.707])
```
Skipping the per-template normalization (class 0 ≈ x-axis) or the final renormalization would give class 1.""",
        "starter": "def zero_shot(img_emb, text_emb, logit_scale=100.0):\n    import numpy as np\n    pass\n",
        "solution": '''def zero_shot(img_emb, text_emb, logit_scale=100.0):
    import numpy as np
    img = np.asarray(img_emb, dtype=float)
    txt = np.asarray(text_emb, dtype=float)
    txt = txt / np.linalg.norm(txt, axis=-1, keepdims=True)
    W = txt.mean(axis=1)
    W = W / np.linalg.norm(W, axis=-1, keepdims=True)
    v = img / np.linalg.norm(img, axis=-1, keepdims=True)
    L = logit_scale * v @ W.T
    L = L - L.max(axis=1, keepdims=True)
    P = np.exp(L)
    P = P / P.sum(axis=1, keepdims=True)
    return P.argmax(axis=1), P
''',
        "setup": _ZS_REF,
        "tests": [
            {"call": "zero_shot(np.array([[0.45, 1.0]]), np.array([[[10., 0.], [0., 1.]], [[0., 1.], [0., 1.]]]))[0]", "expect": "np.array([0])"},
            {"call": "zero_shot(np.array([[2., 1., 0.], [0.1, 3., 0.]]), np.eye(3)[:, None, :])[0]", "expect": "np.array([0, 1])"},
            {"call": "zero_shot(np.array([[1., 1.]]), np.array([[[1., 0.]], [[0., 1.]]]), 1.0)[1]", "expect": "np.array([[0.5, 0.5]])", "hidden": True},
            {"call": "zero_shot(_rng(0).standard_normal((5, 8)), _rng(1).standard_normal((4, 3, 8)), 50.0)[1]",
             "expect": "_zs_ref(_rng(0).standard_normal((5, 8)), _rng(1).standard_normal((4, 3, 8)), 50.0)[1]", "hidden": True},
            {"call": "zero_shot(_rng(2).standard_normal((6, 5)), _rng(3).standard_normal((3, 4, 5)) * _rng(4).uniform(0.1, 10, (3, 4, 1)))[0]",
             "expect": "_zs_ref(_rng(2).standard_normal((6, 5)), _rng(3).standard_normal((3, 4, 5)) * _rng(4).uniform(0.1, 10, (3, 4, 1)), 100.0)[0]", "hidden": True},
        ],
        "answer": r"""Normalize templates, mean, renormalize, then a cosine-similarity linear classifier: the text encoder *generates the weights* of a $K$-way linear head, which is why CLIP transfers zero-shot. $O(KTD + BKD)$; the class weights are computed once and cached.

Why ensembling helps: single prompts are noisy (polysemy: "crane", "boxer"; distribution: "a photo of a" vs. "a sketch of a"); averaging normalized template embeddings averages directions on the sphere, so one long-norm template cannot dominate. CLIP reports prompt engineering plus an ensemble of ~80 templates adds several points on ImageNet. The logit scale only sharpens `probs`; it never changes the argmax. Pitfalls: averaging unnormalized embeddings, forgetting the renormalization (classes with more spread-out templates get shorter weights and lose), and comparing unnormalized image vectors.""",
        "links": [{"label": "CLIP (arXiv 2103.00020)", "url": "https://arxiv.org/abs/2103.00020"}],
    },
    {
        "id": "vis-clip-training-failures",
        "type": "recall",
        "track": "vision",
        "concept": "CLIP & VLMs",
        "title": "CLIP: training, zero-shot transfer, failure modes",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""How is CLIP trained, why contrastive rather than captioning, how does zero-shot classification work, and where does CLIP fail? Give concrete failure modes and their causes.""",
        "answer": r"""**Training**: 400M web (image, text) pairs; image encoder (ResNet or ViT) and text transformer, each with a linear projection to a shared space, L2-normalized; symmetric InfoNCE over a batch of 32,768 with a learned temperature (logit scale initialized at $1/0.07$, clipped at 100). The paper found the contrastive objective several times more compute-efficient for zero-shot transfer than predicting the caption's words (exact text is a much harder target than "which text matches").

**Zero-shot**: embed prompted class names ("a photo of a {label}.") to get the weights of a linear classifier, take the argmax cosine; prompt engineering and ensembling add several points. ViT-L/14@336 reaches 76.2% zero-shot on ImageNet and is far more robust to natural distribution shifts (ImageNet-R, Sketch) than ImageNet-trained models with the same in-distribution accuracy.

**Failure modes**:
- **Bag-of-words behavior**: insensitive to word order, attribute binding and relations ("the horse is eating the grass" vs. the reverse), because web-batch contrastive retrieval rarely needs it.
- **Counting and spatial relations**: weak for the same reason.
- **Fine-grained / out-of-distribution domains**: satellite, medical, even MNIST digits (~88% zero-shot); limited by what the web data covers.
- **Typographic attacks**: text written in the image overrides the content (an apple labeled "iPod").
- **Prompt sensitivity and polysemy** of class names.
- **Social biases** inherited from web data.
- **Modality gap**: image and text embeddings occupy separate regions of the sphere.""",
        "key_points": [
            "400M web image-text pairs, dual encoders, symmetric InfoNCE over a large batch (32K) with learned temperature",
            "contrastive chosen over caption prediction for compute efficiency of zero-shot transfer",
            "zero-shot: prompted class-name text embeddings act as linear-classifier weights; argmax cosine; prompt ensembling helps; robust to natural distribution shift",
            "failures: bag-of-words behavior (word order, attribute binding, relations), counting, spatial relations",
            "failures: typographic attacks, fine-grained/out-of-distribution domains, prompt/polysemy sensitivity, social bias",
        ],
        "links": [{"label": "CLIP (arXiv 2103.00020)", "url": "https://arxiv.org/abs/2103.00020"}],
    },
    {
        "id": "vis-siglip-loss",
        "type": "math",
        "track": "vision",
        "concept": "CLIP & VLMs",
        "title": "SigLIP's sigmoid loss vs CLIP's softmax loss",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Write the SigLIP loss and contrast it with CLIP's softmax loss: normalization, what each pair contributes, memory/communication at large batch, and why the bias is initialized very negative.""",
        "answer": r"""With normalized embeddings $x_i, y_j$, $z_{ij} = +1$ if $i = j$ else $-1$, learnable $t = e^{t'}$ and bias $b$:
$$\mathcal L = -\frac{1}{|B|}\sum_{i=1}^{|B|}\sum_{j=1}^{|B|}\log\sigma\big(z_{ij}\,(t\,x_i^\top y_j + b)\big).$$
Each (image, text) pair is an **independent binary classification**: matched or not.

**vs softmax (CLIP)**: CLIP's loss for image $i$ depends on all texts through the partition function $\log\sum_j e^{t x_i^\top y_j}$, and it needs two normalizations (image→text and text→image), so the full $B\times B$ similarity matrix and an all-gather of embeddings are required. SigLIP has no global normalization: devices can compute their local block, then pass text embeddings around a ring and accumulate, never materializing the full matrix. That makes very large batches cheap; the paper finds gains saturate around 32K, and sigmoid beats softmax clearly at small batch sizes.

**Bias init**: there are $|B|$ positives and $|B|^2 - |B|$ negatives. With $b = 0$ at init, the huge number of negatives dominates and produces large initial corrections. Initializing $b = -10$ (and $t' = \log 10$) makes every pair start near $\sigma \approx 0$, matching the prior that almost all pairs are negatives, so training starts stable.

SigLIP encoders are the vision towers of many current VLMs (e.g. PaliGemma).""",
        "key_points": [
            "L = -(1/|B|) sum_i sum_j log sigmoid(z_ij (t x_i.y_j + b)) with z_ij = +1 for matched pairs, -1 otherwise",
            "each pair is an independent binary term; no batch-wide softmax normalization (no logsumexp over rows or columns)",
            "allows chunked/ring computation without materializing the full B x B matrix or all-gathering, so large batches are cheap",
            "bias initialized very negative (b = -10, t' = log 10) to match the B vs B^2 positive/negative imbalance at init",
            "sigmoid beats softmax at small batch; benefits of batch size saturate around 32K",
        ],
        "links": [{"label": "SigLIP (arXiv 2303.15343)", "url": "https://arxiv.org/abs/2303.15343"}],
    },
    {
        "id": "vis-vlm-architectures",
        "type": "recall",
        "track": "vision",
        "concept": "CLIP & VLMs",
        "title": "VLM connectors: LLaVA vs BLIP-2 Q-Former vs Flamingo",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Compare how LLaVA, BLIP-2 and Flamingo connect a vision encoder to an LLM: the connector, what is trained in each stage, and the visual-token / context trade-offs.""",
        "answer": r"""**LLaVA**: frozen CLIP ViT-L/14 patch features (penultimate layer) → **projector** (linear in v1, 2-layer MLP in v1.5) → visual tokens placed in the LLM's input sequence like word embeddings. Stage 1: train only the projector on image-caption pairs (feature alignment). Stage 2: train projector + LLM on visual instruction data (GPT-4-generated in v1); the vision encoder stays frozen. LLaVA-1.5 at 336² with patch 14 gives **576 visual tokens** per image, all of which consume LLM context and compute; high-resolution tiling multiplies this.

**BLIP-2**: the **Q-Former**, a small BERT-initialized transformer with **32 learned query embeddings** that cross-attend to the frozen image encoder's features. Stage 1 (frozen image encoder): train the Q-Former with image-text contrastive, image-text matching and image-grounded text generation losses. Stage 2: project its 32 outputs into a **frozen LLM** as a soft visual prompt, train with the language-modeling loss. A fixed, small token budget; cheap, but the bottleneck can lose fine detail (OCR, small objects).

**Flamingo**: frozen vision encoder (NFNet) → **Perceiver Resampler** (learned latents cross-attend to a variable number of image/video features → 64 visual tokens) → **gated cross-attention dense layers** inserted between the frozen LM's blocks, with a $\tanh$ gate initialized at 0 so the model starts exactly as the original LM. Trained on interleaved image-text web data; each text token attends to the most recent preceding image. Visual tokens do not occupy the LM's context, and interleaving gives few-shot in-context learning, at the cost of new layers.

Trade-off: token concatenation (simple, detail-preserving, context-expensive) vs. fixed-query bottleneck vs. cross-attention (no context cost, more architecture).""",
        "key_points": [
            "LLaVA: frozen CLIP ViT patch features -> linear/MLP projector -> tokens in the LLM input; stage 1 trains the projector only, stage 2 projector + LLM on instruction data",
            "LLaVA-1.5 at 336px with patch 14 gives 576 visual tokens per image, costing LLM context and compute",
            "BLIP-2 Q-Former: 32 learned queries cross-attend to frozen image features; stage 1 contrastive/matching/generation losses, stage 2 soft prompt into a frozen LLM",
            "Flamingo: Perceiver Resampler to 64 tokens + tanh-gated cross-attention layers (gate init 0) interleaved into a frozen LM, trained on interleaved data",
            "trade-off: token concatenation vs fixed-query bottleneck (loses detail) vs cross-attention (no context cost)",
        ],
        "links": [{"label": "LLaVA (arXiv 2304.08485)", "url": "https://arxiv.org/abs/2304.08485"},
                  {"label": "BLIP-2 (arXiv 2301.12597)", "url": "https://arxiv.org/abs/2301.12597"},
                  {"label": "Flamingo (arXiv 2204.14198)", "url": "https://arxiv.org/abs/2204.14198"}],
    },
    {
        "id": "vis-visual-tokenization",
        "type": "recall",
        "track": "vision",
        "concept": "CLIP & VLMs",
        "title": "Patch embeddings vs VQ tokens for multimodal models",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Continuous patch embeddings vs discrete VQ tokens as the image representation inside a multimodal model: how each is produced, which tasks each suits, and the main failure modes of VQ tokenizers.""",
        "answer": r"""**Continuous patches**: a linear projection of $P\times P$ patches or (more often) features from a pretrained encoder (CLIP/SigLIP ViT) projected into the LM's embedding space. No quantization loss, semantically rich: the default for **understanding** (LLaVA-style). But an LM cannot natively *generate* them with a softmax over a vocabulary; generation needs a regression or diffusion head.

**VQ tokens**: VQ-VAE/VQGAN encoder → latent grid at downsampling $f = 8$ or 16 → replace each vector with its nearest codebook entry (codebooks of ~1K-16K) → integer ids; a decoder reconstructs pixels. Training: reconstruction + codebook loss $\|\mathrm{sg}[z_e] - e\|^2$ + commitment $\beta\|z_e - \mathrm{sg}[e]\|^2$ ($\beta = 0.25$), straight-through gradient through the argmin; VQGAN adds perceptual and patch-adversarial losses. Discrete ids allow **unified next-token prediction** over text and image (DALL-E 1: a 32×32 grid of tokens from an 8192-entry codebook for a 256² image; Parti; Chameleon's early fusion).

**VQ failure modes**:
- Lossy: fine detail and rendered text degrade; reconstruction quality caps generation quality.
- **Codebook collapse**: few codes used. Fixes: k-means init, EMA codebook updates, restarting dead codes, low-dimensional L2-normalized lookup, implicit codebooks (FSQ, LFQ).
- Reconstruction-trained codes are not very semantic, so understanding lags behind CLIP features (hybrid tokenizers add semantic losses).
- Many tokens per image (1024 for 32×32) and slow raster-order decoding, vs. diffusion on continuous latents.""",
        "key_points": [
            "continuous patches/encoder features: no quantization loss, suit understanding, but cannot be generated directly by a softmax over a vocabulary",
            "VQ: encoder + nearest-codebook lookup gives discrete ids; codebook + commitment loss with straight-through gradient; VQGAN adds perceptual/adversarial losses",
            "discrete tokens allow unified next-token generation over text and images (DALL-E, Parti, Chameleon)",
            "VQ failures: lossy (text, fine detail), codebook collapse (fix with k-means init, EMA, dead-code restarts, FSQ/LFQ), weak semantics, many tokens",
        ],
        "links": [{"label": "VQ-VAE (arXiv 1711.00937)", "url": "https://arxiv.org/abs/1711.00937"},
                  {"label": "VQGAN (arXiv 2012.09841)", "url": "https://arxiv.org/abs/2012.09841"}],
    },
    # ================================================================== Detection (code)
    {
        "id": "vis-box-iou-giou",
        "type": "code",
        "track": "vision",
        "concept": "Detection",
        "title": "Pairwise IoU and GIoU of boxes",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Compute pairwise IoU (or GIoU) between two sets of axis-aligned boxes.

`box_iou(a, b, kind="iou") -> (N, M) array`

- `a`: `(N, 4)`, `b`: `(M, 4)`, boxes as `(x1, y1, x2, y2)` in continuous coordinates with `x2 > x1`, `y2 > y1` (area = `(x2-x1)*(y2-y1)`, no `+1`).
- `kind="iou"`: $|A\cap B| / |A\cup B|$. Touching boxes have IoU 0.
- `kind="giou"`: $\mathrm{IoU} - \frac{|C| - |A\cup B|}{|C|}$, $C$ = smallest box enclosing both. Range $(-1, 1]$.
- Vectorize (no Python loop over pairs).

**Example**
```
box_iou([[0,0,2,2]], [[1,1,3,3]])          -> [[1/7]]
box_iou([[0,0,2,2]], [[1,1,3,3]], "giou")  -> [[1/7 - 2/9]]
```""",
        "starter": "def box_iou(a, b, kind=\"iou\"):\n    import numpy as np\n    pass\n",
        "solution": '''def box_iou(a, b, kind="iou"):
    import numpy as np
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    union = area_a[:, None] + area_b[None, :] - inter
    iou = inter / union
    if kind == "iou":
        return iou
    clt = np.minimum(a[:, None, :2], b[None, :, :2])
    crb = np.maximum(a[:, None, 2:], b[None, :, 2:])
    area_c = (crb[..., 0] - clt[..., 0]) * (crb[..., 1] - clt[..., 1])
    return iou - (area_c - union) / area_c
''',
        "setup": _IOU_REF,
        "tests": [
            {"call": "box_iou(np.array([[0., 0, 2, 2]]), np.array([[1., 1, 3, 3]]))", "expect": "np.array([[1 / 7]])"},
            {"call": "box_iou(np.array([[0., 0, 2, 2]]), np.array([[1., 1, 3, 3]]), 'giou')", "expect": "np.array([[1 / 7 - 2 / 9]])"},
            {"call": "box_iou(np.array([[0., 0, 1, 1]]), np.array([[1., 0, 2, 1], [2., 0, 3, 1], [0.25, 0.25, 0.75, 0.75]]))", "expect": "np.array([[0., 0., 0.25]])", "hidden": True},
            {"call": "box_iou(np.array([[0., 0, 1, 1]]), np.array([[2., 0, 3, 1], [0., 0, 1, 1]]), 'giou')", "expect": "np.array([[-1 / 3, 1.]])", "hidden": True},
            {"call": "box_iou(_rand_boxes(0, 5), _rand_boxes(1, 4))",
             "expect": "np.array([[_iou1(p, q) for q in _rand_boxes(1, 4)] for p in _rand_boxes(0, 5)])", "hidden": True},
            {"call": "box_iou(_rand_boxes(2, 3), _rand_boxes(3, 6), 'giou')",
             "expect": "np.array([[_giou1(p, q) for q in _rand_boxes(3, 6)] for p in _rand_boxes(2, 3)])", "hidden": True},
        ],
        "answer": r"""Broadcast `(N,1,2)` against `(1,M,2)`: intersection corners are max of top-lefts and min of bottom-rights, clipped at 0 width/height; union by inclusion-exclusion. $O(NM)$ time and memory.

GIoU (Rezatofighi et al. 2019) fixes IoU's zero gradient for non-overlapping boxes: the enclosing-box penalty still pulls disjoint boxes together, so $1 - \mathrm{GIoU}$ is a usable regression loss (DETR uses it with L1). DIoU/CIoU add center-distance and aspect-ratio terms for faster convergence.

Pitfalls: forgetting the clip (negative widths make `inter` positive when both are negative); the old VOC `+1` pixel convention (integer pixel boxes) silently changes small-box IoUs; `(cx, cy, w, h)` vs `(x1, y1, x2, y2)` format mismatches are the most common real bug.""",
        "links": [{"label": "GIoU (arXiv 1902.09630)", "url": "https://arxiv.org/abs/1902.09630"}],
    },
    {
        "id": "vis-nms",
        "type": "code",
        "track": "vision",
        "concept": "Detection",
        "title": "Greedy non-maximum suppression (exact tie rules)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement greedy class-agnostic NMS.

`nms(boxes, scores, iou_thr) -> list[int]`

- `boxes`: `(N, 4)` as `(x1, y1, x2, y2)`, continuous coordinates, positive area. `scores`: `(N,)`.
- Visit boxes in descending score; **equal scores are visited in increasing original index**.
- Keep a box unless its IoU with an **already kept** box is **strictly greater** than `iou_thr` (IoU exactly equal to the threshold is kept). Suppressed boxes never suppress anything.
- Return kept indices (Python ints) in the order they were kept. `N = 0` returns `[]`.

**Example**
```
boxes  = [[0,0,10,10], [1,1,11,11], [20,20,30,30]]; scores = [0.9, 0.8, 0.7]
nms(boxes, scores, 0.5) -> [0, 2]      (IoU(0,1) = 81/119 > 0.5)
```""",
        "starter": "def nms(boxes, scores, iou_thr):\n    import numpy as np\n    pass\n",
        "solution": '''def nms(boxes, scores, iou_thr):
    import numpy as np
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float)
    order = list(np.argsort(-scores, kind="stable"))
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = []
    while order:
        i = order.pop(0)
        keep.append(int(i))
        if not order:
            break
        rest = np.array(order)
        w = np.clip(np.minimum(boxes[i, 2], boxes[rest, 2]) - np.maximum(boxes[i, 0], boxes[rest, 0]), 0, None)
        h = np.clip(np.minimum(boxes[i, 3], boxes[rest, 3]) - np.maximum(boxes[i, 1], boxes[rest, 1]), 0, None)
        inter = w * h
        iou = inter / (area[i] + area[rest] - inter)
        order = [int(j) for j, v in zip(rest, iou) if v <= iou_thr]
    return keep
''',
        "setup": _IOU_REF,
        "tests": [
            {"call": "nms(np.array([[0., 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]]), np.array([0.9, 0.8, 0.7]), 0.5)", "expect": "[0, 2]"},
            {"call": "nms(np.array([[0., 0, 10, 1], [3, 0, 13, 1], [6, 0, 16, 1]]), np.array([0.9, 0.8, 0.7]), 0.5)", "expect": "[0, 2]"},
            {"call": "nms(np.array([[0., 0, 4, 1], [0, 0, 2, 1]]), np.array([0.9, 0.8]), 0.5)", "expect": "[0, 1]", "hidden": True},
            {"call": "nms(np.array([[0., 0, 1, 1]] * 3), np.array([0.5, 0.7, 0.7]), 0.5)", "expect": "[1]", "hidden": True},
            {"call": "nms(np.zeros((0, 4)), np.zeros(0), 0.5)", "expect": "[]", "hidden": True},
            {"call": "nms(np.array([[0., 0, 1, 1], [5, 5, 6, 6], [10, 10, 11, 11]]), np.array([0.1, 0.9, 0.5]), 0.3)", "expect": "[1, 2, 0]", "hidden": True},
            {"call": "nms(_rand_boxes(7, 40), _rng(8).random(40), 0.3)", "expect": "_nms_ref(_rand_boxes(7, 40), _rng(8).random(40), 0.3)", "hidden": True},
        ],
        "answer": r"""Stable argsort by $-$score, then repeatedly take the head, keep it, and filter the remaining list with one vectorized IoU against it. Worst case $O(N^2)$; in practice the candidate list shrinks fast, and frameworks run it per class (or offset boxes by class id so one call handles all classes) after a top-k pre-filter.

The chain example shows why "suppressed boxes never suppress": B overlaps both A and C, but once A removes B, C (IoU 0.25 with A) survives. Pitfalls: `>=` vs `>` at the threshold, unstable sorts making ties nondeterministic, comparing against all boxes instead of kept ones.

Interview follow-ups: NMS is not differentiable and hurts crowded scenes (two people overlapping above threshold, one is deleted); **Soft-NMS** decays scores by $e^{-\mathrm{IoU}^2/\sigma}$ instead of deleting; **DETR**-style one-to-one matching removes NMS altogether; the threshold is a precision/recall knob (0.5-0.7 typical).""",
    },
    {
        "id": "vis-average-precision",
        "type": "code",
        "track": "vision",
        "concept": "Detection",
        "title": "Average precision at IoU 0.5 (VOC matching, all-point and 11-point)",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Compute single-class average precision for a set of detections.

`average_precision(dets, gts, iou_thr=0.5, method="all") -> float`

- `dets`: list of `(img_id, score, [x1, y1, x2, y2])`. `gts`: dict `img_id -> list of boxes` (an image may be missing or have no boxes). Boxes use continuous coordinates (IoU without `+1`).
- Sort detections by descending score; ties keep their original list order (stable).
- **VOC matching rule**: for each detection, find the ground-truth box in the same image with the highest IoU (first one on ties). If that IoU $\ge$ `iou_thr` and that box is not yet matched → TP and mark it matched; otherwise FP (even if some *other* unmatched box also overlaps $\ge$ `iou_thr`).
- precision$_k$ = TP$_k$/k, recall$_k$ = TP$_k$/(total number of GT boxes), cumulative over the sorted list.
- `method="all"` (VOC2010+): make precision monotone (each precision := max precision at any equal-or-higher recall), then sum $\Delta\text{recall}\times$ precision over the points where recall increases (starting from recall 0).
- `method="11pt"` (VOC2007): mean over $t = i/10$, $i = 0..10$, of the max precision among points with recall $\ge t$ (0 if none).
- If there are no GT boxes return `0.0`; no detections gives `0.0`.

**Example**
```
gts  = {0: [[0,0,10,10], [20,20,30,30]], 1: [[0,0,10,10]]}
dets = [(0,.9,[0,0,10,10]), (0,.8,[1,1,10,10]), (1,.7,[50,50,60,60]), (1,.6,[0,0,9,10]), (0,.5,[20,20,30,30])]
TP/FP = T F F T T; precision = 1, 1/2, 1/3, 1/2, 3/5; recall = 1/3, 1/3, 1/3, 2/3, 1
"all"  -> 1/3*1 + 1/3*0.6 + 1/3*0.6 = 0.7333...      "11pt" -> (4*1 + 7*0.6)/11 = 0.74545...
```""",
        "starter": "def average_precision(dets, gts, iou_thr=0.5, method=\"all\"):\n    import numpy as np\n    pass\n",
        "solution": '''def average_precision(dets, gts, iou_thr=0.5, method="all"):
    import numpy as np
    def iou(a, b):
        iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = iw * ih
        return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    n_gt = sum(len(v) for v in gts.values())
    if n_gt == 0:
        return 0.0
    order = sorted(range(len(dets)), key=lambda i: -dets[i][1])
    used = {k: [False] * len(v) for k, v in gts.items()}
    tp = []
    for i in order:
        img, _, box = dets[i]
        best, best_j = -1.0, -1
        for j, g in enumerate(gts.get(img, [])):
            v = iou(box, g)
            if v > best:
                best, best_j = v, j
        if best_j >= 0 and best >= iou_thr and not used[img][best_j]:
            used[img][best_j] = True
            tp.append(1.0)
        else:
            tp.append(0.0)
    tp = np.array(tp)
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1.0 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1.0)
    if method == "11pt":
        total = 0.0
        for k in range(11):
            p = prec[rec >= k / 10]
            total += p.max() if p.size else 0.0
        return float(total / 11)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for k in range(len(mpre) - 2, -1, -1):
        mpre[k] = max(mpre[k], mpre[k + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
''',
        "setup": _AP_REF,
        "tests": [
            {"call": "average_precision(_DETS, _GTS)", "expect": "1 / 3 + 0.4"},
            {"call": "average_precision(_DETS, _GTS, method='11pt')", "expect": "8.2 / 11"},
            {"call": "average_precision([(0, 0.9, [0, 0, 10, 10]), (0, 0.8, [0.5, 0, 10.5, 10])], {0: [[0, 0, 10, 10], [2, 0, 12, 10]]})", "expect": "0.5", "hidden": True},
            {"call": "average_precision([], _GTS)", "expect": "0.0", "hidden": True},
            {"call": "average_precision([(1, 0.3, [0, 0, 10, 10]), (0, 0.3, [20, 20, 30, 30]), (0, 0.3, [0, 0, 10, 10])], _GTS)", "expect": "1.0", "hidden": True},
            {"call": "average_precision([(5, 0.9, [0, 0, 1, 1]), (0, 0.8, [0, 0, 10, 10])], {0: [[0, 0, 10, 10]], 5: []})", "expect": "0.5", "hidden": True},
            {"call": "average_precision(*_rand_det_set(3), iou_thr=0.5)", "expect": "_ap_ref(*_rand_det_set(3))", "hidden": True},
            {"call": "average_precision(*_rand_det_set(4), iou_thr=0.7, method='11pt')", "expect": "_ap_ref(*_rand_det_set(4), 0.7, '11pt')", "hidden": True},
        ],
        "answer": r"""Greedy matching in score order, cumulative TP/FP, then area under the interpolated PR curve. $O(D\log D + D\,G)$ for $D$ detections and $G$ boxes per image.

Details that change numbers: (1) the VOC rule matches each detection to its **max-IoU** GT and calls it FP if that GT is taken; COCO instead matches to the best *unmatched* GT above threshold (the hidden two-box test gives 0.5 under VOC, 1.0 under COCO). (2) Interpolation: VOC2007 11-point, VOC2010+ all-point, COCO 101-point. (3) Duplicates of a matched object are FPs, which is why NMS quality affects AP. (4) Monotone envelope: AP integrates the max precision achievable at recall $\ge r$, so a late burst of TPs lifts earlier precision. (5) mAP = mean over classes; COCO AP averages over IoU thresholds 0.50:0.05:0.95 (rewarding localization), with up to 100 detections per image and size breakdowns AP$_S$/AP$_M$/AP$_L$. VOC "difficult" boxes (ignored, neither TP nor FP) are omitted here.""",
    },
    {
        "id": "vis-focal-loss",
        "type": "code",
        "track": "vision",
        "concept": "Detection",
        "title": "Sigmoid focal loss (RetinaNet), stable and normalized by positives",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Implement RetinaNet's sigmoid focal loss for dense classification.

`focal_loss(logits, targets, alpha=0.25, gamma=2.0) -> float`

- `logits`, `targets`: same shape (any), targets in $\{0, 1\}$ (one binary problem per anchor and class).
- With $p = \sigma(x)$: $p_t = p$ if $y = 1$ else $1 - p$; $\alpha_t = \alpha$ if $y = 1$ else $1-\alpha$ (if `alpha is None`, $\alpha_t = 1$).
- $\mathrm{FL} = -\alpha_t\,(1-p_t)^{\gamma}\log p_t$ per element; return the **sum** over all elements divided by $\max(1, \#\{y = 1\})$.
- Must be stable for $|x| = 1000$ (no `log(sigmoid(x))`).

**Example**
```
focal_loss([0.], [1.])  ->  0.25 * 0.5**2 * log 2 = 0.0433217...
```""",
        "starter": "def focal_loss(logits, targets, alpha=0.25, gamma=2.0):\n    import numpy as np\n    pass\n",
        "solution": '''def focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    import numpy as np
    x = np.asarray(logits, dtype=float)
    y = np.asarray(targets, dtype=float)
    ce = np.logaddexp(0.0, x) - y * x        # -log p_t, computed stably
    p_t = np.exp(-ce)
    loss = ce * (1.0 - p_t) ** gamma
    if alpha is not None:
        loss = loss * (y * alpha + (1.0 - y) * (1.0 - alpha))
    return float(loss.sum() / max(1.0, y.sum()))
''',
        "setup": _FOCAL_REF,
        "tests": [
            {"call": "focal_loss(np.array([0.]), np.array([1.]))", "expect": "0.0625 * np.log(2.)"},
            {"call": "focal_loss(np.array([2., -1., 0.5]), np.array([1., 0., 0.]), alpha=None, gamma=0.0)",
             "expect": "np.log1p(np.exp(-2.)) + np.log1p(np.exp(-1.)) + np.log1p(np.exp(0.5))"},
            {"call": "focal_loss(np.array([-1000., -1000., 1000.]), np.array([1., 0., 0.]))", "expect": "1000.0", "tol": 1e-9, "hidden": True},
            {"call": "focal_loss(_rng(0).uniform(-5, 5, (4, 6)), (_rng(1).random((4, 6)) < 0.3).astype(float))",
             "expect": "_focal_ref(_rng(0).uniform(-5, 5, (4, 6)), (_rng(1).random((4, 6)) < 0.3).astype(float), 0.25, 2.0)", "tol": 1e-9, "hidden": True},
            {"call": "focal_loss(np.array([1.5, -0.3, 2.0]), np.zeros(3), alpha=0.5, gamma=1.0)",
             "expect": "_focal_ref(np.array([1.5, -0.3, 2.0]), np.zeros(3), 0.5, 1.0)", "tol": 1e-9, "hidden": True},
            {"call": "focal_loss(_rng(2).uniform(-4, 4, 50), (_rng(3).random(50) < 0.5).astype(float), alpha=None, gamma=3.0)",
             "expect": "_focal_ref(_rng(2).uniform(-4, 4, 50), (_rng(3).random(50) < 0.5).astype(float), None, 3.0)", "tol": 1e-9, "hidden": True},
        ],
        "answer": r"""Compute the per-element BCE from logits stably, $\mathrm{ce} = \mathrm{softplus}(x) - yx = -\log p_t$, recover $p_t = e^{-\mathrm{ce}}$, multiply by the modulating factor $(1-p_t)^\gamma$ and $\alpha_t$, sum, divide by the number of positives. $O(n)$.

Why it works: a dense detector scores ~100K anchors per image, almost all easy background. With plain CE their many small losses swamp the few positives. $(1-p_t)^\gamma$ shrinks the loss of well-classified examples (with $\gamma = 2$, an example at $p_t = 0.9$ gets $100\times$ less loss, at $0.968$ about $1000\times$), so training focuses on hard examples without sampling heuristics (OHEM, 1:3 sampling).

RetinaNet details interviewers ask about:
- **Normalize by the number of positive anchors**, not all anchors: the easy negatives contribute almost nothing, so dividing by 100K would shrink the gradient.
- $\alpha = 0.25$ *down*-weights positives. That looks backwards, but it interacts with $\gamma$, which already removes most of the negatives' loss; the pair ($\gamma=2, \alpha=0.25$) was tuned jointly.
- **Prior init**: set the final classification bias to $b = -\log\frac{1-\pi}{\pi}$ with $\pi = 0.01$, so every anchor starts predicting foreground with probability 0.01. Otherwise the background loss explodes in the first iterations.

Pitfalls: using $(1-p)^\gamma$ instead of $(1-p_t)^\gamma$ for negatives, applying $\alpha$ to both classes, `log(sigmoid(x))` at $|x| = 1000$.""",
        "links": [{"label": "Focal loss / RetinaNet (arXiv 1708.02002)", "url": "https://arxiv.org/abs/1708.02002"}],
        "source": "https://arxiv.org/abs/1708.02002",
    },
    # ================================================================== Detection (recall)
    {
        "id": "vis-detection-families",
        "type": "recall",
        "track": "vision",
        "concept": "Detection",
        "title": "Two-stage vs one-stage vs DETR detectors",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Compare two-stage (Faster R-CNN), dense one-stage (YOLO / RetinaNet / FCOS) and set-prediction (DETR) detectors: how candidates are produced, how training targets are assigned, and what post-processing is needed.""",
        "answer": r"""**Two-stage (Faster R-CNN)**: backbone (+FPN) → **RPN** slides over the feature map with $k$ anchors per location (scales × aspect ratios), predicting objectness and box deltas; top proposals (after NMS) → **RoIAlign** (RoIPool originally) crops fixed-size features → a second head classifies and refines each region. Targets by IoU thresholds (RPN: >0.7 positive, <0.3 negative; head: ≥0.5 foreground) with sampled minibatches to balance foreground and background. Strong localization and small objects, slower.

**Dense one-stage**: predict class + box at every location (and anchor) in one pass. The problem is extreme foreground/background imbalance (~100K candidates, few objects): RetinaNet's **focal loss** down-weights easy negatives. Anchor-free variants: FCOS (per-pixel distances to the four box sides + centerness), CenterNet (center heatmap + size). YOLO started with grid cells responsible for objects whose center falls in them; modern YOLOs are anchor-free, multi-scale, with learned assignment. Fast, the standard for real time.

Both dense families assign **many predictions per object**, so they need **NMS**.

**DETR**: CNN backbone + transformer encoder-decoder with $N$ (=100) learned **object queries** → $N$ (class, box) predictions; one-to-one **Hungarian matching** to ground truth (+ "no object") defines the targets. No anchors, no NMS. Costs: slow convergence (500 epochs) and weaker small objects; Deformable DETR (sparse multi-scale deformable attention) and denoising-query training (DN-/DINO-DETR) fixed most of this. General principle: one-to-many assignment gives denser supervision but needs NMS; one-to-one removes NMS.""",
        "key_points": [
            "two-stage: RPN with anchors proposes regions, RoIAlign crops features, second head classifies/refines; IoU-threshold target assignment",
            "one-stage: dense per-location predictions (anchor-based or anchor-free like FCOS) in one pass; fg/bg imbalance handled by focal loss",
            "dense detectors make several predictions per object and need NMS",
            "DETR: learned object queries + one-to-one Hungarian matching; no anchors, no NMS",
            "DETR drawbacks: slow convergence and small objects; fixed by Deformable DETR / denoising queries",
        ],
        "links": [{"label": "Faster R-CNN (arXiv 1506.01497)", "url": "https://arxiv.org/abs/1506.01497"},
                  {"label": "RetinaNet / focal loss (arXiv 1708.02002)", "url": "https://arxiv.org/abs/1708.02002"},
                  {"label": "DETR (arXiv 2005.12872)", "url": "https://arxiv.org/abs/2005.12872"}],
    },
    {
        "id": "vis-detr-hungarian-loss",
        "type": "math",
        "track": "vision",
        "concept": "Detection",
        "title": "DETR matching cost and set loss",
        "difficulty": "hard",
        "priority": 2,
        "prompt": r"""Write DETR's matching cost and training loss. Why does one-to-one matching remove the need for NMS, and what are the auxiliary losses?""",
        "answer": r"""Predictions $\hat y_i = (\hat p_i(\cdot), \hat b_i)$, $i = 1..N$; ground truth padded with $\varnothing$ (no object) to size $N$.

**Matching**: $\hat\sigma = \arg\min_{\sigma \in S_N}\sum_i \mathcal L_{\text{match}}(y_i, \hat y_{\sigma(i)})$, solved by the Hungarian algorithm ($O(N^3)$), where for $c_i \ne \varnothing$
$$\mathcal L_{\text{match}} = -\hat p_{\sigma(i)}(c_i) + \mathcal L_{\text{box}}(b_i, \hat b_{\sigma(i)}),\quad \mathcal L_{\text{box}} = \lambda_{L1}\|b_i - \hat b\|_1 + \lambda_{\text{iou}}\,\mathcal L_{\text{GIoU}}(b_i, \hat b)$$
($\lambda_{L1} = 5$, $\lambda_{\text{iou}} = 2$, boxes normalized $(c_x, c_y, w, h)$), and matching to $\varnothing$ costs 0. The class term uses the **probability**, not the log-probability, so it is commensurate with the box terms.

**Loss** with the optimal $\hat\sigma$:
$$\mathcal L = \sum_i\Big[-\log\hat p_{\hat\sigma(i)}(c_i) + \mathbb 1[c_i \ne \varnothing]\,\mathcal L_{\text{box}}(b_i, \hat b_{\hat\sigma(i)})\Big],$$
with the $\varnothing$ class term down-weighted by 10 to offset class imbalance. GIoU is added because L1 alone is not scale-invariant.

**Why no NMS**: each object is the positive target of exactly one query. A second query predicting the same object is matched to $\varnothing$ and penalized as a false positive, so the network learns to suppress duplicates itself; decoder self-attention among queries lets them coordinate.

**Auxiliary losses**: shared prediction heads after **every decoder layer**, each with its own Hungarian matching and loss; this markedly helps optimization.""",
        "key_points": [
            "Hungarian (bipartite, O(N^3)) matching between N predictions and ground truth padded with no-object",
            "matching cost: -p_hat(class) (probability) + lambda_L1 * L1 box + lambda_giou * GIoU loss for non-empty targets",
            "loss: class NLL for all queries (no-object term down-weighted by 10) + L1 + GIoU box loss on matched pairs",
            "one-to-one matching penalizes duplicates as no-object, so the model learns to suppress them and NMS is unnecessary",
            "auxiliary losses with shared heads after every decoder layer",
        ],
        "links": [{"label": "DETR (arXiv 2005.12872)", "url": "https://arxiv.org/abs/2005.12872"}],
    },
    {
        "id": "vis-invent-fpn",
        "type": "intuition",
        "track": "vision",
        "concept": "Detection",
        "title": "Invent the feature pyramid network",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Objects range from 20 to 500 pixels. Image pyramids are too slow; predicting only from the last backbone stage (stride 32) misses small objects; predicting from early stages gives semantically weak features. Propose an architecture that gives strong features at every scale for roughly single-scale cost.""",
        "answer": r"""**FPN**: add a **top-down pathway with lateral connections** to the backbone. Take the coarsest stage $C_5$, 1×1 conv to 256 channels → $P_5$; upsample 2× (nearest) and **add** the 1×1 lateral projection of $C_4$, then a 3×3 conv (reduces upsampling aliasing) → $P_4$; repeat down to $P_2$ (stride 4). Each level now has deep semantics (flowing from the top) and fine localization (from the lateral). All levels share the channel count, so one **shared detection head** runs on every level.

**Scale assignment**: anchors of one size per level (32² on $P_2$ up to 512² on $P_6$); in two-stage detectors an RoI of size $w\times h$ is pooled from level $k = \lfloor k_0 + \log_2(\sqrt{wh}/224)\rfloor$ with $k_0 = 4$, so a 224² RoI uses $P_4$ and a 112² RoI uses $P_3$.

Cost: a few extra convs on top of one backbone pass, versus a full forward per scale for image pyramids. Gains are largest on small objects. Variants: PANet adds a bottom-up path, BiFPN uses learned weighted fusion. Same principle as U-Net's skip connections for dense prediction: fuse coarse "what" with fine "where".""",
        "key_points": [
            "top-down pathway: upsample coarse semantic features and add 1x1 lateral projections of finer backbone stages",
            "3x3 conv after each merge; all levels share channel count and one detection head",
            "objects/RoIs assigned to levels by size (k = floor(4 + log2(sqrt(wh)/224)))",
            "multi-scale semantic features at near single-scale cost; analogous to U-Net skips",
        ],
        "links": [{"label": "FPN (arXiv 1612.03144)", "url": "https://arxiv.org/abs/1612.03144"}],
    },
    # ================================================================== Segmentation
    {
        "id": "vis-bilinear-sample",
        "type": "code",
        "track": "vision",
        "concept": "Segmentation",
        "title": "Bilinear sampling with zero padding (RoIAlign / grid_sample core)",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""Sample an image at real-valued coordinates with bilinear interpolation, the core of RoIAlign, `grid_sample`, flow warping and deformable attention.

`bilinear_sample(img, xs, ys) -> values`

- `img`: `(H, W)` or `(H, W, C)`. Pixel `(row i, col j)` has its center at `(x = j, y = i)`.
- `xs`, `ys`: `(M,)` float coordinates. Interpolate between the 4 neighbors $(\lfloor x\rfloor, \lfloor x\rfloor + 1) \times (\lfloor y\rfloor, \lfloor y\rfloor + 1)$ with weights $(1 - w_x)/w_x$ and $(1 - w_y)/w_y$, $w_x = x - \lfloor x\rfloor$.
- Neighbors outside the image contribute 0 (zero padding).
- Return `(M,)` or `(M, C)`. Vectorize over points.

**Example**
```
img = [[0, 1], [2, 3]]
bilinear_sample(img, [0.5, 0, 1, 1], [0.5, 0, 1, 0.5]) -> [1.5, 0, 3, 2]
bilinear_sample([[4, 8]], [-0.5, 1.5], [0, 0])          -> [2, 4]     (half weight falls outside)
```""",
        "starter": "def bilinear_sample(img, xs, ys):\n    import numpy as np\n    pass\n",
        "solution": '''def bilinear_sample(img, xs, ys):
    import numpy as np
    img = np.asarray(img, dtype=float)
    H, W = img.shape[:2]
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    wx = xs - x0
    wy = ys - y0
    out = 0.0
    for dy, wgt_y in ((0, 1 - wy), (1, wy)):
        for dx, wgt_x in ((0, 1 - wx), (1, wx)):
            yy = y0 + dy
            xx = x0 + dx
            valid = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
            v = img[np.clip(yy, 0, H - 1), np.clip(xx, 0, W - 1)]
            w = wgt_y * wgt_x * valid
            if img.ndim == 3:
                w = w[:, None]
            out = out + w * v
    return out
''',
        "setup": _BILIN_REF,
        "tests": [
            {"call": "bilinear_sample(np.array([[0., 1.], [2., 3.]]), np.array([0.5, 0, 1, 1]), np.array([0.5, 0, 1, 0.5]))", "expect": "np.array([1.5, 0., 3., 2.])"},
            {"call": "bilinear_sample(np.array([[4., 8.]]), np.array([-0.5, 1.5, 0.5, 10.]), np.array([0., 0., 0., 0.]))", "expect": "np.array([2., 4., 6., 0.])"},
            {"call": "bilinear_sample(np.array([[4., 8.]]), np.array([0.]), np.array([0.5]))", "expect": "np.array([2.])", "hidden": True},
            {"call": "bilinear_sample(np.add.outer(2 * np.arange(5.), 3 * np.arange(6.)), np.array([0.3, 4.9, 2.25]), np.array([3.7, 0.1, 2.5]))",
             "expect": "2 * np.array([3.7, 0.1, 2.5]) + 3 * np.array([0.3, 4.9, 2.25])", "hidden": True},
            {"call": "bilinear_sample(_rng(0).standard_normal((4, 5, 3)), _rng(1).uniform(-1.5, 5.5, 9), _rng(2).uniform(-1.5, 4.5, 9))",
             "expect": "_bilin_ref(_rng(0).standard_normal((4, 5, 3)), _rng(1).uniform(-1.5, 5.5, 9), _rng(2).uniform(-1.5, 4.5, 9))", "hidden": True},
            {"call": "bilinear_sample(np.arange(12.).reshape(3, 4), np.array([3.]), np.array([2.]))", "expect": "np.array([11.])", "hidden": True},
        ],
        "answer": r"""Gather the four neighbors with clipped indices, multiply each by its weight times an in-bounds mask, and sum. $O(MC)$. Bilinear interpolation reproduces any function linear in $x$ and $y$ exactly, a good unit test; it is differentiable in both the image values and the coordinates (piecewise linear), which is what makes spatial transformers, deformable conv/attention and learned warps trainable.

Conventions that bite: PyTorch `grid_sample` takes normalized coordinates in $[-1, 1]$; with `align_corners=True`, $x_{pix} = (x+1)(W-1)/2$ (the convention here), with `False`, $x_{pix} = ((x+1)W - 1)/2$ (pixel edges at $\pm1$). Padding modes: zeros (here), border (clamp coordinates), reflection. RoIAlign samples a few regular points per bin with exactly this function and averages them, with no rounding of RoI coordinates; RoIPool's two quantizations caused the misalignment that hurt masks.""",
    },
    {
        "id": "vis-transposed-conv",
        "type": "code",
        "track": "vision",
        "concept": "Segmentation",
        "title": "Transposed convolution (stride, padding, output_padding) and checkerboard overlap",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Implement a 2-D transposed convolution ("deconvolution"), the learned upsampling layer of FCN/U-Net decoders, with PyTorch's `ConvTranspose2d` semantics (no bias, no dilation, one image).

`conv_transpose2d(x, w, stride=1, padding=0, output_padding=0) -> out`

- `x`: `(C_in, H, W)`; `w`: `(C_in, C_out, k, k)` (PyTorch's layout for transposed convs: input channels first).
- Scatter view: every input pixel $(i, j)$ adds `x[:, i, j]`-weighted copies of the kernel into a buffer at rows $is..is+k-1$, columns $js..js+k-1$: $\text{buf}[o, is+a, js+b] \mathrel{+}= \sum_c x[c,i,j]\,w[c,o,a,b]$.
- Output size $H_{out} = (H-1)s - 2p + k + \text{output\_padding}$ (same for $W$); the output is the buffer with $p$ rows/columns removed at the top/left, then the first $H_{out}\times W_{out}$ entries (zeros beyond the buffer count as part of `output_padding`). `0 <= output_padding < stride`.
- Return `(C_out, H_out, W_out)`.

**Examples**
```
x = [[[1, 2], [3, 4]]], w = ones((1, 1, 2, 2)), stride 2
-> [[[1,1,2,2], [1,1,2,2], [3,3,4,4], [3,3,4,4]]]
x = [[[1, 2]]], w = [[[[1, 10], [100, 1000]]]], stride 1
-> [[[1, 12, 20], [100, 1200, 2000]]]
```""",
        "starter": "def conv_transpose2d(x, w, stride=1, padding=0, output_padding=0):\n    import numpy as np\n    pass\n",
        "solution": '''def conv_transpose2d(x, w, stride=1, padding=0, output_padding=0):
    import numpy as np
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    C, H, W = x.shape
    _, O, k, _ = w.shape
    s, p, op = stride, padding, output_padding
    Hb = (H - 1) * s + k + op
    Wb = (W - 1) * s + k + op
    buf = np.zeros((O, Hb, Wb))
    for i in range(H):
        for j in range(W):
            buf[:, i * s:i * s + k, j * s:j * s + k] += np.einsum("c,cokl->okl", x[:, i, j], w)
    Ho = (H - 1) * s - 2 * p + k + op
    Wo = (W - 1) * s - 2 * p + k + op
    return buf[:, p:p + Ho, p:p + Wo]
''',
        "setup": _CONVT_REF,
        "tests": [
            {"call": "conv_transpose2d(np.array([[[1., 2.], [3., 4.]]]), np.ones((1, 1, 2, 2)), stride=2)",
             "expect": "np.array([[[1., 1, 2, 2], [1, 1, 2, 2], [3, 3, 4, 4], [3, 3, 4, 4]]])"},
            {"call": "conv_transpose2d(np.array([[[1., 2.]]]), np.array([[[[1., 10.], [100., 1000.]]]]))",
             "expect": "np.array([[[1., 12., 20.], [100., 1200., 2000.]]])"},
            {"call": "conv_transpose2d(np.array([[[1., 2.], [3., 4.]]]), np.ones((1, 1, 2, 2)), stride=2, padding=1)",
             "expect": "np.array([[[1., 2.], [3., 4.]]])", "hidden": True},
            {"call": "conv_transpose2d(np.ones((1, 3, 3)), np.ones((1, 1, 3, 3)), stride=2)",
             "expect": "np.outer([1., 1, 2, 1, 2, 1, 1], [1., 1, 2, 1, 2, 1, 1])[None]", "hidden": True},
            {"call": "(lambda g: conv_transpose2d(g.standard_normal((3, 4, 5)), g.standard_normal((3, 2, 3, 3)), 2, 1, 1))(_rng(0))",
             "expect": "(lambda g: _convT_gather(g.standard_normal((3, 4, 5)), g.standard_normal((3, 2, 3, 3)), 2, 1, 1))(_rng(0))", "hidden": True},
            {"call": "_adjoint_gap(1, 2, 3, 4, 3, 4, 2, 1, 1, conv_transpose2d)",
             "check": "abs(out[0]) < 1e-9 and out[1]", "hidden": True},
            {"call": "_adjoint_gap(2, 3, 2, 5, 5, 3, 3, 2, 2, conv_transpose2d)",
             "check": "abs(out[0]) < 1e-9 and out[1]", "hidden": True},
            {"call": "conv_transpose2d(_rng(3).standard_normal((2, 3, 3)), _rng(4).standard_normal((2, 4, 3, 3)), 2, 1, 1).shape",
             "expect": "(4, 6, 6)", "hidden": True},
        ],
        "answer": r"""Scatter-add one weighted kernel per input pixel into a buffer of size $(H-1)s + k + \text{op}$, then crop $p$ from the top/left. Cost $O(C_{in}C_{out}HWk^2)$, the same as the matching convolution. Equivalently: insert $s-1$ zeros between input pixels, pad by $k-1-p$, and run an ordinary convolution with the spatially flipped, channel-transposed kernel.

**What it is**: the adjoint (transpose) of a strided convolution: $\langle \mathrm{conv}(z), x\rangle = \langle z, \mathrm{conv}^\top(x)\rangle$. So it is exactly the gradient of `conv2d` with respect to its input, which is how frameworks implement it. `output_padding` exists because several input sizes map to the same strided-conv output size; it picks the larger one (e.g. $k=3, s=2, p=1, \text{op}=1$ gives exact 2× upsampling).

**Checkerboard artifacts**: when $k$ is not divisible by $s$, output pixels receive unequal numbers of kernel contributions (the `[1,1,2,1,2,1,1]` pattern above), so even a constant input produces a periodic pattern that the network must learn to cancel. Fixes: $k$ divisible by $s$, resize (nearest/bilinear) then conv, or sub-pixel convolution (pixel shuffle) with ICNR init. FCN initializes its upsampling deconvs to bilinear interpolation.

Pitfalls: the weight layout is `(C_in, C_out, k, k)`, the reverse of `Conv2d`; padding *removes* border rows (it is the padding of the forward conv being transposed); overlapping windows must be accumulated, not assigned.""",
        "links": [{"label": "Convolution arithmetic (arXiv 1603.07285)", "url": "https://arxiv.org/abs/1603.07285"},
                  {"label": "Distill: deconvolution and checkerboard artifacts", "url": "https://distill.pub/2016/deconv-checkerboard/"}],
        "source": "https://arxiv.org/abs/1603.07285",
    },
    {
        "id": "vis-segmentation-miou",
        "type": "code",
        "track": "vision",
        "concept": "Segmentation",
        "title": "Semantic segmentation metrics: confusion matrix, per-class IoU, mIoU",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Compute dataset-level semantic segmentation metrics.

`seg_metrics(preds, targets, num_classes, ignore_index=255) -> dict`

- `preds`, `targets`: lists of integer arrays (one pair per image; shapes may differ between images). Target pixels equal to `ignore_index` are excluded everywhere; all other values are in `[0, num_classes)`.
- Accumulate **one** confusion matrix over the whole dataset (rows = ground truth, columns = prediction), then:
  - `"iou"`: array `(num_classes,)`, $\mathrm{IoU}_c = \frac{TP_c}{TP_c + FP_c + FN_c}$; `nan` for a class that appears in neither predictions nor ground truth.
  - `"miou"`: mean of the non-`nan` IoUs (float).
  - `"pixel_acc"`: correct / counted pixels (float).
- Vectorize per image (no Python loop over pixels).

**Example**
```
target = [[0, 0, 1], [1, 2, 255]]; pred = [[0, 1, 1], [1, 0, 2]]; num_classes = 3
-> pixel_acc = 3/5, iou = [1/3, 2/3, 0], miou = 1/3
```""",
        "starter": "def seg_metrics(preds, targets, num_classes, ignore_index=255):\n    import numpy as np\n    pass\n",
        "solution": '''def seg_metrics(preds, targets, num_classes, ignore_index=255):
    import numpy as np
    n = num_classes
    cm = np.zeros((n, n), dtype=np.int64)
    for p, t in zip(preds, targets):
        p = np.asarray(p).ravel().astype(np.int64)
        t = np.asarray(t).ravel().astype(np.int64)
        keep = t != ignore_index
        cm += np.bincount(n * t[keep] + p[keep], minlength=n * n).reshape(n, n)
    tp = np.diag(cm).astype(float)
    union = cm.sum(axis=0) + cm.sum(axis=1) - tp
    iou = np.full(n, np.nan)
    ok = union > 0
    iou[ok] = tp[ok] / union[ok]
    return {"pixel_acc": float(tp.sum() / max(cm.sum(), 1)), "iou": iou, "miou": float(np.nanmean(iou))}
''',
        "setup": _SEG_REF,
        "tests": [
            {"call": "seg_metrics([np.array([[0, 1, 1], [1, 0, 2]])], [np.array([[0, 0, 1], [1, 2, 255]])], 3)",
             "expect": "{'pixel_acc': 0.6, 'iou': np.array([1/3, 2/3, 0.]), 'miou': 1/3}"},
            {"call": "seg_metrics([np.array([[0, 1, 1], [1, 0, 2]])], [np.array([[0, 0, 1], [1, 2, 255]])], 4)",
             "expect": "{'pixel_acc': 0.6, 'iou': np.array([1/3, 2/3, 0., np.nan]), 'miou': 1/3}"},
            {"call": "seg_metrics([np.array([0, 0, 0, 1]), np.array([1, 1])], [np.array([0, 0, 0, 0]), np.array([1, 1])], 2)",
             "expect": "{'pixel_acc': 5/6, 'iou': np.array([0.75, 2/3]), 'miou': (0.75 + 2/3) / 2}", "hidden": True},
            {"call": "seg_metrics(*_seg_case(0, 5, [(6, 7), (4, 9), (3, 3)]), 5)",
             "expect": "_seg_ref(*_seg_case(0, 5, [(6, 7), (4, 9), (3, 3)]), 5)", "hidden": True},
            {"call": "seg_metrics([np.array([[2, 2], [1, 1]])], [np.array([[2, 2], [1, 1]])], 3)",
             "expect": "{'pixel_acc': 1.0, 'iou': np.array([np.nan, 1., 1.]), 'miou': 1.0}", "hidden": True},
            {"call": "seg_metrics([np.array([3, 3, 1])], [np.array([1, 255, 1])], 4)",
             "expect": "{'pixel_acc': 0.5, 'iou': np.array([np.nan, 0.5, np.nan, 0.]), 'miou': 0.25}", "hidden": True},
        ],
        "answer": r"""Encode each (target, prediction) pair as one integer `n*t + p` and `bincount` it into an $n\times n$ confusion matrix, after dropping ignored pixels. Then $TP$ is the diagonal, $TP+FN$ the row sums and $TP+FP$ the column sums. $O(\text{pixels} + n^2)$.

Details that change reported numbers:
- **Accumulate over the dataset**, then compute IoU (Cityscapes, VOC, ADE20K protocol). Averaging per-image mIoU weights images and rare classes differently. Example: image A has 4 class-0 pixels with one predicted as class 1; image B has 2 correct class-1 pixels. Dataset-level mIoU is (3/4 + 2/3)/2 = 0.708; the mean of per-image mIoUs is (0.375 + 1)/2 = 0.6875.
- **Absent classes**: a class with empty union is `nan` and excluded; a class that is only *predicted* (never in ground truth) has IoU 0 and counts.
- **Ignore label** (255 for boundaries/void) must be removed before `bincount`, or the index overflows the matrix.
- **mIoU vs pixel accuracy**: pixel accuracy is dominated by large "stuff" classes (road, sky); mIoU weights every class equally, so small classes matter. Frequency-weighted IoU sits in between.

Related: per-class Dice $= 2\,\mathrm{IoU}/(1+\mathrm{IoU})$ (F1 on pixels). Training losses that target these metrics (soft Dice, Lovász-softmax) help with heavy class imbalance, usually combined with cross-entropy.""",
        "links": [{"label": "FCN (arXiv 1411.4038)", "url": "https://arxiv.org/abs/1411.4038"}],
        "source": "https://arxiv.org/abs/1411.4038",
    },
    {
        "id": "vis-segmentation-unet-maskrcnn-sam",
        "type": "recall",
        "track": "vision",
        "concept": "Segmentation",
        "title": "Segmentation: U-Net, Mask R-CNN, SAM",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Distinguish semantic, instance and panoptic segmentation, and explain how U-Net, Mask R-CNN and SAM work. Why did Mask R-CNN need RoIAlign, and what does SAM output for an ambiguous click?""",
        "answer": r"""**Tasks**: semantic = a class per pixel, no instance identity; instance = a mask per object ("things"); panoptic = every pixel gets a class, and thing pixels also an instance id ("stuff" + "things").

**U-Net**: encoder-decoder; at every resolution the decoder **concatenates** the encoder's features (skip connections) with its upsampled features, combining deep context with fine boundary information. Designed for biomedical images with little data; the same backbone later carried diffusion models.

**Mask R-CNN**: Faster R-CNN + a parallel **mask branch**, a small FCN per RoI predicting $K$ binary masks (28×28) with per-pixel sigmoid; the loss is applied only to the ground-truth class's mask, decoupling mask shape from classification (no competition between classes). **RoIAlign**: RoIPool rounds RoI coordinates and bin boundaries to the feature grid, misaligning features by up to a feature cell (many pixels at stride 16), harmless for classification but bad for pixel-accurate masks. RoIAlign keeps real-valued coordinates and bilinearly samples regular points in each bin, giving large mask-AP gains.

**SAM** (promptable segmentation): a heavy image encoder (MAE-pretrained ViT-H) runs **once per image**; a prompt encoder embeds points/boxes (positional encodings) and masks (convs); a lightweight two-way transformer **mask decoder** runs in milliseconds per prompt, so interaction is real time. For an ambiguous click it outputs **3 masks** (e.g. subpart, part, whole) with predicted IoU scores, trained by back-propagating only the lowest-loss mask. Trained via a model-in-the-loop data engine producing SA-1B (11M images, 1.1B masks). Masks carry no semantic labels. SAM 2 extends it to video with a memory.""",
        "key_points": [
            "semantic = class per pixel; instance = separate masks per object; panoptic = stuff + things with instance ids",
            "U-Net: encoder-decoder with skip concatenations at each resolution for precise boundaries",
            "Mask R-CNN: per-RoI FCN mask branch, K per-class sigmoid masks, loss only on the ground-truth class mask",
            "RoIPool quantization misaligns features; RoIAlign uses bilinear sampling with no rounding",
            "SAM: heavy image encoder once + prompt encoder + light mask decoder; 3 masks with IoU scores for ambiguity; SA-1B 1.1B masks",
        ],
        "links": [{"label": "U-Net (arXiv 1505.04597)", "url": "https://arxiv.org/abs/1505.04597"},
                  {"label": "Mask R-CNN (arXiv 1703.06870)", "url": "https://arxiv.org/abs/1703.06870"},
                  {"label": "SAM (arXiv 2304.02643)", "url": "https://arxiv.org/abs/2304.02643"}],
    },
    # ================================================================== Multi-view geometry (code)
    {
        "id": "vis-pinhole-projection",
        "type": "code",
        "track": "vision",
        "concept": "Multi-view geometry",
        "title": "Pinhole camera projection (world to pixel)",
        "difficulty": "easy",
        "priority": 3,
        "prompt": r"""Project 3-D world points to pixels with a pinhole camera.

`project_points(K, R, t, X) -> (uv, in_front)`

- `K`: `(3, 3)` intrinsics; `R`: `(3, 3)`, `t`: `(3,)` world-to-camera extrinsics: $X_c = R X_w + t$.
- `X`: `(N, 3)` world points. Pixel: $(u, v) = \big((K X_c)_0, (K X_c)_1\big) / (K X_c)_2$.
- Return `uv`: `(N, 2)` float and `in_front`: `(N,)` bool, true where camera-frame depth $Z_c > 0$ (compute `uv` for all points anyway).

**Example**
```
K = [[100, 0, 50], [0, 100, 60], [0, 0, 1]], R = I, t = 0, X = [[1, 2, 4]]
-> uv = [[75, 110]], in_front = [True]
```""",
        "starter": "def project_points(K, R, t, X):\n    import numpy as np\n    pass\n",
        "solution": '''def project_points(K, R, t, X):
    import numpy as np
    Xc = np.asarray(X, dtype=float) @ np.asarray(R, dtype=float).T + np.asarray(t, dtype=float)
    uvw = Xc @ np.asarray(K, dtype=float).T
    return uvw[:, :2] / uvw[:, 2:3], Xc[:, 2] > 0
''',
        "setup": _GEOM_REF,
        "tests": [
            {"call": "project_points(np.array([[100., 0, 50], [0, 100, 60], [0, 0, 1]]), np.eye(3), np.zeros(3), np.array([[1., 2., 4.]]))",
             "check": "np.allclose(out[0], [[75., 110.]]) and out[1].tolist() == [True]"},
            {"call": "project_points(np.array([[100., 0, 50], [0, 100, 60], [0, 0, 1]]), np.diag([-1., 1., -1.]), np.zeros(3), np.array([[0., 0., 2.], [0., 0., -3.]]))",
             "check": "np.allclose(out[0], [[50., 60.], [50., 60.]]) and out[1].tolist() == [False, True]"},
            {"call": "project_points(_K, _rot(0.1, -0.3, 0.2), np.array([0.5, -0.2, 3.]), _rng(0).uniform(-2, 2, (6, 3)))",
             "check": "np.allclose(out[0], _proj_ref(_K, _rot(0.1, -0.3, 0.2), np.array([0.5, -0.2, 3.]), _rng(0).uniform(-2, 2, (6, 3)))[0]) and np.array_equal(out[1], _proj_ref(_K, _rot(0.1, -0.3, 0.2), np.array([0.5, -0.2, 3.]), _rng(0).uniform(-2, 2, (6, 3)))[1])", "hidden": True},
            {"call": "project_points(_K, _rot(0.4, 0.2, -0.1), np.array([1., 2., 3.]), (-_rot(0.4, 0.2, -0.1).T @ np.array([1., 2., 3.]) + 5 * _rot(0.4, 0.2, -0.1).T @ np.array([0., 0., 1.]))[None])",
             "check": "np.allclose(out[0], [[320., 240.]]) and out[1].tolist() == [True]", "hidden": True},
        ],
        "answer": r"""Two matrix products and a perspective divide, $O(N)$. The camera center in world coordinates is $C = -R^\top t$, and the optical axis is the third row of $R$; a point $C + d\,R^\top e_z$ projects to the principal point $(c_x, c_y)$ for any $d > 0$.

Pitfalls interviewers probe: world-to-camera vs camera-to-world (`[R|t]` vs its inverse: $R_{c2w} = R^\top$, $C = -R^\top t$); OpenCV (x right, y down, z forward) vs OpenGL/NeRF/Blender (y up, z backward) conventions, which flip the sign of two axes; points behind the camera still produce finite pixels after the divide, so mask by $Z_c > 0$; lens distortion (radial $k_1, k_2$, tangential) is applied to normalized coordinates *before* $K$. Full projection matrix $P = K[R\,|\,t]$ has 11 DOF (5 intrinsic + 6 extrinsic).""",
    },
    {
        "id": "vis-triangulation-dlt",
        "type": "code",
        "track": "vision",
        "concept": "Multi-view geometry",
        "title": "Triangulate points from two views (linear DLT)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Triangulate 3-D points from two calibrated views by the linear (DLT) method.

`triangulate(P1, P2, x1, x2) -> X`

- `P1`, `P2`: `(3, 4)` projection matrices ($x \sim P X$ in homogeneous coordinates). `x1`, `x2`: `(N, 2)` pixel observations of the same points.
- For each point, each view gives two linear equations in homogeneous $X$: $u\,p_3^\top X - p_1^\top X = 0$ and $v\,p_3^\top X - p_2^\top X = 0$ ($p_k^\top$ = rows of $P$). Stack the 4 equations into $A$ (`(4, 4)`), take the right singular vector of the smallest singular value, and dehomogenize.
- Return `(N, 3)`.

**Example**
```
P1 = [I | 0], P2 = [I | (-1, 0, 0)]       (baseline 1 along x)
triangulate(P1, P2, [[0, 0]], [[-0.2, 0]]) -> [[0, 0, 5]]
```""",
        "starter": "def triangulate(P1, P2, x1, x2):\n    import numpy as np\n    pass\n",
        "solution": '''def triangulate(P1, P2, x1, x2):
    import numpy as np
    P1 = np.asarray(P1, dtype=float)
    P2 = np.asarray(P2, dtype=float)
    out = []
    for (u1, v1), (u2, v2) in zip(np.asarray(x1, dtype=float), np.asarray(x2, dtype=float)):
        A = np.stack([u1 * P1[2] - P1[0], v1 * P1[2] - P1[1],
                      u2 * P2[2] - P2[0], v2 * P2[2] - P2[1]])
        _, _, Vt = np.linalg.svd(A)
        h = Vt[-1]
        out.append(h[:3] / h[3])
    return np.array(out)
''',
        "setup": _GEOM_REF,
        "tests": [
            {"call": "triangulate(np.hstack([np.eye(3), np.zeros((3, 1))]), np.hstack([np.eye(3), [[-1.], [0.], [0.]]]), np.array([[0., 0.]]), np.array([[-0.2, 0.]]))",
             "expect": "np.array([[0., 0., 5.]])", "tol": 1e-9},
            {"call": "triangulate(_stereo(0, 5)[0], _stereo(0, 5)[1], _pix(_stereo(0, 5)[0], _stereo(0, 5)[2]), _pix(_stereo(0, 5)[1], _stereo(0, 5)[2]))",
             "expect": "_stereo(0, 5)[2]", "tol": 1e-7},
            {"call": "triangulate(3 * _stereo(1, 8)[0], -2 * _stereo(1, 8)[1], _pix(_stereo(1, 8)[0], _stereo(1, 8)[2]), _pix(_stereo(1, 8)[1], _stereo(1, 8)[2]))",
             "expect": "_stereo(1, 8)[2]", "tol": 1e-7, "hidden": True},
            {"call": "triangulate(_stereo(2, 30)[0], _stereo(2, 30)[1], _pix(_stereo(2, 30)[0], _stereo(2, 30)[2]) + _rng(5).normal(0, 0.5, (30, 2)), _pix(_stereo(2, 30)[1], _stereo(2, 30)[2]) + _rng(6).normal(0, 0.5, (30, 2)))",
             "check": "out.shape == (30, 3) and np.median(np.linalg.norm(out - _stereo(2, 30)[2], axis=1)) < 0.08", "hidden": True},
            {"call": "triangulate(_stereo(3, 1)[0], _stereo(3, 1)[1], _pix(_stereo(3, 1)[0], _stereo(3, 1)[2]), _pix(_stereo(3, 1)[1], _stereo(3, 1)[2])).shape",
             "expect": "(1, 3)", "hidden": True},
        ],
        "answer": r"""Each observation says $x \times (PX) = 0$; two of its three rows are independent, so two views give a $4\times4$ homogeneous system, solved in least squares by the last right singular vector (the SVD minimizes $\|AX\|$ subject to $\|X\| = 1$). $O(N)$ small SVDs. Invariant to rescaling either $P$ (the null space does not change).

What the DLT minimizes is an **algebraic** error, not reprojection error, and it is not projectively invariant. Gold standard: initialize with DLT, then minimize the reprojection error $\sum_k \|x_k - \pi(P_k X)\|^2$ with Gauss-Newton (or the closed-form optimal two-view method of Hartley-Sturm). Conditioning: normalize pixel coordinates (Hartley) for large image coordinates. Accuracy depends on the **triangulation angle**: depth uncertainty grows like $Z^2/(f\,b)\,\sigma_{px}$ for baseline $b$, so SfM drops points with tiny angles. A homogeneous solution with $h_4 \approx 0$ is a point at infinity (parallel rays); check cheirality (positive depth in both cameras).""",
    },
    {
        "id": "vis-homography-dlt",
        "type": "code",
        "track": "vision",
        "concept": "Multi-view geometry",
        "title": "Homography from point correspondences (normalized DLT)",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Estimate the homography mapping `src` to `dst` from $N \ge 4$ correspondences (no 3 of the minimal 4 collinear), with Hartley normalization.

`homography_dlt(src, dst) -> H`

- $\tilde x' \sim H \tilde x$ in homogeneous coordinates. Each pair $(x, y) \to (u, v)$ gives two rows:
  $[-x, -y, -1, 0, 0, 0, ux, uy, u]$ and $[0, 0, 0, -x, -y, -1, vx, vy, v]$ acting on $h = \mathrm{vec}(H)$ (row-major).
- Normalize each point set first: translate its centroid to the origin and scale so the mean distance to the origin is $\sqrt2$ (similarity $T$). Solve on normalized points (SVD null vector), then denormalize $H = T_{dst}^{-1}\,\hat H\,T_{src}$.
- Return `(3, 3)` scaled so `H[2, 2] == 1`.

**Example**
```
src = [[0,0],[1,0],[1,1],[0,1]]; dst = [[0,0],[2,0],[2,1],[0,1]]
homography_dlt(src, dst) -> diag(2, 1, 1)
```""",
        "starter": "def homography_dlt(src, dst):\n    import numpy as np\n    pass\n",
        "solution": '''def homography_dlt(src, dst):
    import numpy as np
    def normalize(p):
        c = p.mean(axis=0)
        d = np.sqrt(((p - c) ** 2).sum(axis=1)).mean()
        s = np.sqrt(2) / d
        T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
        return np.c_[p, np.ones(len(p))] @ T.T, T
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    a, Ta = normalize(src)
    b, Tb = normalize(dst)
    rows = []
    for (x, y, _), (u, v, _) in zip(a, b):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.array(rows))
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Tb) @ Hn @ Ta
    return H / H[2, 2]
''',
        "setup": _GEOM_REF,
        "tests": [
            {"call": "homography_dlt(np.array([[0., 0], [1, 0], [1, 1], [0, 1]]), np.array([[0., 0], [2, 0], [2, 1], [0, 1]]))", "expect": "np.diag([2., 1., 1.])", "tol": 1e-9},
            {"call": "homography_dlt(np.array([[0., 0], [4, 0], [4, 3], [0, 3]]), np.array([[5., -2], [9, -2], [9, 1], [5, 1]]))", "expect": "np.array([[1., 0, 5], [0, 1, -2], [0, 0, 1]])", "tol": 1e-9},
            {"call": "homography_dlt(np.array([[10., 20], [300, 15], [280, 220], [30, 250]]), _apply_H(_rand_H(0), np.array([[10., 20], [300, 15], [280, 220], [30, 250]])))",
             "expect": "_rand_H(0)", "tol": 1e-6, "hidden": True},
            {"call": "homography_dlt(_rng(1).uniform(0, 640, (12, 2)), _apply_H(_rand_H(2), _rng(1).uniform(0, 640, (12, 2))))",
             "expect": "_rand_H(2)", "tol": 1e-6, "hidden": True},
            {"call": "homography_dlt(_rng(3).uniform(0, 500, (6, 2)), _apply_H(_rand_H(4), _rng(3).uniform(0, 500, (6, 2))))",
             "check": "abs(out[2, 2] - 1) < 1e-12 and np.allclose(_apply_H(out, np.array([[123., 456.]])), _apply_H(_rand_H(4), np.array([[123., 456.]])), atol=1e-6)", "hidden": True},
        ],
        "answer": r"""Build the $2N\times9$ matrix, take the right singular vector of the smallest singular value (exact null vector for $N = 4$ noise-free, total least squares otherwise), reshape, denormalize, fix scale. $O(N)$.

Why normalize: raw pixel coordinates make the entries of $A$ range over $1$ to $\sim10^5$ ($ux$ terms), so $A$ is badly conditioned and noise is amplified unevenly; Hartley's similarity normalization makes the DLT much more accurate and invariant to the choice of image coordinate frame. In practice: RANSAC over 4-point samples (for 50% inliers and 99% confidence, $\lceil\log 0.01/\log(1 - 0.5^4)\rceil = 72$ iterations), DLT on all inliers, then refine by nonlinear least squares on symmetric transfer or reprojection error. Degenerate: three collinear points among the 4. Setting `H[2,2] = 1` fails if the true $H_{22} = 0$ (maps the origin to infinity); normalizing by $\|H\|_F$ is the safe alternative.""",
    },
    # ================================================================== Multi-view geometry (recall/math)
    {
        "id": "vis-epipolar-geometry",
        "type": "math",
        "track": "vision",
        "concept": "Multi-view geometry",
        "title": "Epipolar constraint, essential and fundamental matrices",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Derive the epipolar constraint for two calibrated cameras. Give $E$ and $F$, their rank and degrees of freedom, how many correspondences the minimal solvers need, and the degenerate configurations.""",
        "answer": r"""Camera 1 at the origin, $X_2 = R X_1 + t$. The vectors $X_2$, $t$ and $R X_1$ are coplanar ($X_2 - t = R X_1$), so $X_2^\top (t \times R X_1) = 0$. With normalized coordinates $\hat x_k = K_k^{-1}x_k \propto X_k$:
$$\hat x_2^\top [t]_\times R\, \hat x_1 = 0,\qquad E = [t]_\times R.$$
**E**: 5 DOF (3 rotation + 2 for the direction of $t$; the scale of $t$ is unobservable), rank 2 with two **equal** nonzero singular values.

**F** $= K_2^{-\top} E K_1^{-1}$, so $x_2^\top F x_1 = 0$ in pixels: 7 DOF (9 entries − scale − $\det F = 0$), rank 2. Epipolar line of $x_1$ in image 2: $l_2 = F x_1$; epipoles are the null vectors $F e_1 = 0$, $F^\top e_2 = 0$.

**Solvers**: 8-point linear (Hartley-normalize the coordinates, solve, then project to rank 2 by zeroing the smallest singular value; for $E$ also set the two others equal); 7-point (the $\det = 0$ cubic, up to 3 solutions); 5-point for $E$ (Nistér, up to 10 solutions), preferred inside RANSAC because fewer points per sample need fewer iterations.

**Decomposition**: $E$ gives 4 $(R, t)$ candidates ($\pm t$, two rotations); **cheirality** (triangulated points in front of both cameras) picks one.

**Degenerate**: pure rotation ($t = 0 \Rightarrow E = 0$) and all points on a plane; there a homography explains the matches, so robust pipelines fit both $H$ and $F$/$E$ and choose by a model-selection score.""",
        "key_points": [
            "coplanarity of t, X2 and R X1 gives x2_hat^T [t]x R x1_hat = 0 with E = [t]x R",
            "E: 5 DOF, rank 2, two equal singular values; F = K2^-T E K1^-1: 7 DOF, rank 2",
            "8-point with Hartley normalization + rank-2 projection; 7-point for F; 5-point for E",
            "E decomposes into 4 (R, t) candidates and cheirality selects one; t only up to scale",
            "degenerate for pure rotation or planar scenes, where a homography explains the matches",
        ],
    },
    {
        "id": "vis-homography-panorama",
        "type": "math",
        "track": "vision",
        "concept": "Multi-view geometry",
        "title": "When is a homography exact? Rotation, planes, panoramas",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""When are two images exactly related by a homography? Derive $H$ for (a) a camera rotating about its center and (b) a scene plane. Why does panorama stitching work, and what breaks it?""",
        "answer": r"""**(a) Pure rotation**: $x_1 \sim K_1 X$, $x_2 \sim K_2 R X$, so $x_2 \sim K_2 R K_1^{-1} x_1$. Depth cancels: $H_\infty = K_2 R K_1^{-1}$ holds for **any** scene.

**(b) Plane** $n^\top X = d$ (camera-1 frame): $X_2 = R X_1 + t = R X_1 + t\,\frac{n^\top X_1}{d} = \big(R + \tfrac{t n^\top}{d}\big)X_1$, so
$$H = K_2\Big(R + \frac{t\,n^\top}{d}\Big)K_1^{-1}.$$
As $d \to \infty$ (distant plane) it tends to the rotation homography.

$H$ has 8 DOF (3×3 up to scale), 2 equations per correspondence → 4 points minimal; normalized DLT inside RANSAC, then nonlinear refinement.

**Panoramas**: a camera rotating about its optical center (entrance pupil) relates all views by homographies regardless of depth, so images are warped into one frame (or onto a cylinder/sphere: equirectangular for 360°), followed by bundle adjustment of rotations and focal lengths, seam finding, gain compensation and multi-band blending.

**What breaks it**: translation of the camera center (handheld) causes **parallax**, a depth-dependent displacement that no single homography fixes → ghosting and seams near foreground objects. Remedies: rotate about the nodal point, seam cutting that avoids conflicts, spatially varying local warps, or real 3-D reconstruction. Lens distortion must be removed first, since radial distortion is not projective.""",
        "key_points": [
            "pure rotation: H = K2 R K1^-1, valid for any scene depth",
            "plane n^T X = d: H = K2 (R + t n^T / d) K1^-1",
            "H has 8 DOF; 4 correspondences minimal; normalized DLT + RANSAC + refinement",
            "panoramas work for rotation about the optical center; camera translation causes depth-dependent parallax no homography can fix",
            "lens distortion must be corrected first since it is not projective",
        ],
    },
    {
        "id": "vis-sfm-pipeline",
        "type": "recall",
        "track": "vision",
        "concept": "Multi-view geometry",
        "title": "Structure-from-motion pipeline and bundle adjustment",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""Walk through an incremental structure-from-motion pipeline (COLMAP-style) from unordered images to a sparse reconstruction. Where does RANSAC come in, what does bundle adjustment minimize, and what is fundamentally unobservable?""",
        "answer": r"""1. **Features**: detect and describe keypoints (SIFT; learned SuperPoint, DISK).
2. **Matching**: nearest neighbors in descriptor space with Lowe's ratio test and mutual checks, or learned matchers (SuperGlue, LightGlue); for large collections choose candidate pairs by image retrieval (vocabulary tree).
3. **Geometric verification**: RANSAC fits $F$ (7/8-point), $E$ (5-point, known $K$) or $H$ per pair; pairs with enough inliers form the **view graph**.
4. **Initialization**: a pair with many inliers and a wide baseline (poorly explained by a homography); decompose $E$ into $R, t$ (cheirality), triangulate.
5. **Incremental registration**: add the image seeing the most existing 3-D points via **PnP inside RANSAC** (P3P samples), triangulate new points, filter by reprojection error and triangulation angle.
6. **Bundle adjustment**: jointly optimize all camera parameters (poses, intrinsics, distortion) and points:
$$\min_{\{P_i\},\{X_j\}}\sum_{(i,j)\text{ observed}} \rho\big(\|\pi(P_i, X_j) - x_{ij}\|^2\big)$$
with a robust loss $\rho$ (Huber/Cauchy), solved by Levenberg-Marquardt; the Jacobian is sparse (each residual touches one camera and one point), so the **Schur complement** eliminates the many points and solves a small camera system. Local BA after each addition, global BA periodically.

**Unobservable (gauge freedom)**: with monocular images the reconstruction is only defined up to a global **similarity** (rotation, translation, **scale**); fix it by anchoring a camera and a distance, or from GPS/IMU.

Output: poses + sparse points → dense MVS, or the initialization for NeRF/3DGS. Failure modes: repetitive structures (wrong verified matches), low texture, pure rotation (no baseline), drift without loop closure.""",
        "key_points": [
            "detect/describe keypoints (SIFT/SuperPoint) and match with ratio test / mutual NN or learned matchers",
            "geometric verification with RANSAC on F/E/H per pair; inliers form the view graph",
            "initialize from a wide-baseline pair (E -> R, t with cheirality), then register images by PnP + RANSAC and triangulate new points",
            "bundle adjustment: robust reprojection error over all cameras and points, Levenberg-Marquardt with Schur complement on the sparse structure",
            "monocular reconstruction is defined only up to a global similarity (scale ambiguity)",
        ],
    },
    {
        "id": "vis-ransac-iterations",
        "type": "puzzle",
        "track": "vision",
        "concept": "Multi-view geometry",
        "title": "RANSAC iterations for the 8-point algorithm",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""You estimate a fundamental matrix with RANSAC using the 8-point algorithm as the minimal solver. Half of the putative matches are outliers. How many iterations do you need to draw at least one all-inlier sample with probability 0.99? (Integer, rounded up.)""",
        "final_answer": "1177",
        "accept": ["1177"],
        "answer": r"""A sample of $s$ matches is all-inlier with probability $w^s$, so $N$ independent samples all fail with probability $(1 - w^s)^N$. Require $(1 - w^s)^N \le 1 - p$:
$$N = \left\lceil\frac{\log(1-p)}{\log(1 - w^s)}\right\rceil = \left\lceil\frac{\log 0.01}{\log(1 - 0.5^8)}\right\rceil = \lceil 4.605/0.003914\rceil = \lceil 1176.6\rceil = \mathbf{1177}.$$

Compare: the 5-point essential-matrix solver needs $\lceil 145.05\rceil = 146$, the 4-point homography 72. The count is exponential in $s$, which is why minimal solvers matter (and why the 7-point algorithm beats 8-point inside RANSAC even though it returns up to 3 solutions). In practice $w$ is unknown, so the bound is updated adaptively from the best inlier ratio found so far; LO-RANSAC, PROSAC (sample high-quality matches first) and MAGSAC++ are the modern variants.""",
    },
    # ================================================================== Depth estimation
    {
        "id": "vis-depth-ssi-loss",
        "type": "code",
        "track": "vision",
        "concept": "Depth estimation",
        "title": "Monocular depth losses: scale-and-shift alignment (MiDaS) and scale-invariant log loss",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Monocular depth is only defined up to scale (and, across datasets, up to scale and shift of inverse depth). Implement the two standard invariant losses.

**1.** `ssi_align(pred, target, mask) -> (s, t, mse)`: over pixels where the boolean `mask` is true, find $(s, t) = \arg\min\sum (s\,\hat d + t - d)^2$ in closed form (2×2 normal equations), and return `mse` = mean of $(s\hat d + t - d)^2$ over the masked pixels. If `pred` is constant on the mask, return $s = 0$, $t = \text{mean}(d)$.

**2.** `si_log_loss(pred_log, target_log, mask, lam=0.5) -> float` (Eigen et al.): with $g = (\log\hat d - \log d)$ on the masked pixels and $n$ their count, $\;\frac1n\sum g^2 - \frac{\lambda}{n^2}\big(\sum g\big)^2$.

All inputs are float arrays of the same shape `(H, W)`.

**Example**
```
pred = 2 * target + 3 (all pixels)       -> ssi_align = (0.5, -1.5, 0.0)
si_log_loss(target + 0.7, target, m, 1.0) -> 0.0     (lam = 0 gives 0.49)
```""",
        "starter": "def ssi_align(pred, target, mask):\n    import numpy as np\n    pass\n\n\ndef si_log_loss(pred_log, target_log, mask, lam=0.5):\n    import numpy as np\n    pass\n",
        "solution": '''def ssi_align(pred, target, mask):
    import numpy as np
    p = np.asarray(pred, dtype=float)[mask]
    g = np.asarray(target, dtype=float)[mask]
    n = p.size
    spp, sp, spg, sg = (p * p).sum(), p.sum(), (p * g).sum(), g.sum()
    det = n * spp - sp * sp
    if det <= 1e-12 * max(1.0, n * spp):
        s, t = 0.0, sg / n
    else:
        s = (n * spg - sp * sg) / det
        t = (spp * sg - sp * spg) / det
    return float(s), float(t), float(np.mean((s * p + t - g) ** 2))


def si_log_loss(pred_log, target_log, mask, lam=0.5):
    import numpy as np
    g = (np.asarray(pred_log, dtype=float) - np.asarray(target_log, dtype=float))[mask]
    n = g.size
    return float((g ** 2).sum() / n - lam * g.sum() ** 2 / n ** 2)
''',
        "setup": _DEPTH_REF,
        "tests": [
            {"call": "(lambda T: ssi_align(2 * T + 3, T, np.ones_like(T, dtype=bool)))(_rng(0).uniform(1, 4, (5, 6)))",
             "expect": "(0.5, -1.5, 0.0)", "tol": 1e-9},
            {"call": "(lambda T: (si_log_loss(T + 0.7, T, np.ones_like(T, dtype=bool), 1.0), si_log_loss(T + 0.7, T, np.ones_like(T, dtype=bool), 0.0)))(_rng(1).standard_normal((4, 4)))",
             "expect": "(0.0, 0.49)", "tol": 1e-9},
            {"call": "ssi_align(*_depth_case(2, 8, 9))", "expect": "_ssi_ref(*_depth_case(2, 8, 9))", "tol": 1e-9, "hidden": True},
            {"call": "(lambda P, T, M: ssi_align(np.where(M, P, 1e6), np.where(M, T, -1e6), M))(*_depth_case(3, 6, 6))",
             "expect": "_ssi_ref(*_depth_case(3, 6, 6))", "tol": 1e-9, "hidden": True},
            {"call": "ssi_align(np.full((3, 3), 2.0), np.arange(9.).reshape(3, 3), np.ones((3, 3), dtype=bool))",
             "expect": "(0.0, 4.0, np.var(np.arange(9.)))", "tol": 1e-9, "hidden": True},
            {"call": "si_log_loss(np.array([[1., -1.], [2., 9.]]), np.zeros((2, 2)), np.array([[True, True], [True, False]]))",
             "expect": "16 / 9", "tol": 1e-12, "hidden": True},
        ],
        "answer": r"""**Alignment**: least squares for an affine fit of the prediction to the target, $\begin{bmatrix}\sum\hat d^2 & \sum\hat d\\ \sum\hat d & n\end{bmatrix}\begin{bmatrix}s\\t\end{bmatrix} = \begin{bmatrix}\sum\hat d d\\ \sum d\end{bmatrix}$, solved by Cramer's rule on the masked pixels only, then the residual is the loss. $O(n)$. Because the optimal $(s,t)$ is recomputed per image, the network is free to predict relative depth in any affine frame; gradients flow through the residual (the alignment can be treated as a function of the prediction or detached, both are used).

**Why**: one image cannot fix absolute scale (a toy car vs a real car), and mixed datasets (stereo films with unknown baseline, SfM with arbitrary scale, laser scans) only agree up to an affine map of **inverse depth**. MiDaS aligns in disparity space with this loss (plus a robust median/MAD variant and a gradient-matching term), which is what made training on many datasets possible; Depth Anything scaled the same affine-invariant objective with pseudo-labeled data.

**Eigen's scale-invariant log loss**: in log space a global scale is an additive constant $c$; with $\lambda = 1$ the loss is the variance of $g$, exactly invariant to $c$; $\lambda = 0$ is plain log-MSE; Eigen used $\lambda = 0.5$ to keep some absolute-scale signal.

**Metric depth** needs extra information: known intrinsics (focal length sets scale), camera-conditioned models, or metric fine-tuning. Evaluation aligns first, then reports AbsRel and $\delta < 1.25$. Pitfalls: fitting scale only (misses the shift), including invalid pixels (sky, missing LiDAR) in the fit, dividing the second term by $n$ instead of $n^2$.""",
        "links": [{"label": "MiDaS (arXiv 1907.01341)", "url": "https://arxiv.org/abs/1907.01341"},
                  {"label": "Eigen et al. 2014 (arXiv 1406.2283)", "url": "https://arxiv.org/abs/1406.2283"}],
        "source": "https://arxiv.org/abs/1907.01341",
    },
    {
        "id": "vis-stereo-depth-error",
        "type": "puzzle",
        "track": "vision",
        "concept": "Depth estimation",
        "title": "Stereo depth from disparity and its error at range",
        "difficulty": "easy",
        "priority": 2,
        "prompt": r"""A rectified stereo rig has focal length $f = 700$ px and baseline $B = 12$ cm. A point is matched with disparity $d = 14$ px, and the matcher's disparity error is $\pm 0.25$ px. To first order, what is the depth uncertainty of this point, in **centimeters** (one decimal)?""",
        "final_answer": "10.7",
        "accept": ["10.7", "10.71", "10.714"],
        "answer_tol": 0.06,
        "answer": r"""Rectified stereo: similar triangles give $Z = \frac{fB}{d} = \frac{700\cdot 0.12}{14} = 6$ m.

Differentiate: $\left|\frac{\partial Z}{\partial d}\right| = \frac{fB}{d^2} = \frac{Z^2}{fB}$, so
$$\delta Z = \frac{Z^2}{fB}\,\delta d = \frac{36}{84}\cdot 0.25 \approx 0.107\ \text{m} = \mathbf{10.7}\ \text{cm}.$$

Depth error grows **quadratically** with distance (and the relative error $\delta Z/Z = \delta d/d$ grows linearly), so a rig that is accurate to millimeters at 1 m is off by decimeters at 6 m and by meters at 20 m. Levers: longer baseline (but more occlusion and a harder matching search), longer focal length (narrower field of view), sub-pixel disparity estimation. The same $Z^2$ law governs triangulation accuracy in SfM (small triangulation angles) and is why monocular depth networks are evaluated with relative metrics (AbsRel).""",
        "source": "https://www.cs.ubc.ca/~lsigal/425_2025W2/Assignment5.html",
    },
    # ================================================================== Neural rendering
    {
        "id": "vis-nerf-volume-rendering",
        "type": "math",
        "track": "vision",
        "concept": "Neural rendering",
        "title": "NeRF: derive the discrete volume rendering weights",
        "difficulty": "hard",
        "priority": 3,
        "prompt": r"""Derive NeRF's discrete volume rendering formula from the continuous one. Then explain why NeRF needs positional encoding, why density depends only on position, and how hierarchical sampling works.""",
        "answer": r"""**Continuous**: along ray $r(t) = o + t d$,
$$C(r) = \int_{t_n}^{t_f} T(t)\,\sigma(r(t))\,c(r(t), d)\,dt,\qquad T(t) = \exp\Big(-\int_{t_n}^{t}\sigma(r(s))\,ds\Big).$$
**Discretize** into intervals $\delta_i = t_{i+1} - t_i$ with constant $\sigma_i, c_i$. Light crosses interval $i$ unabsorbed with probability $e^{-\sigma_i\delta_i}$, so it is absorbed/emitted there with $\alpha_i = 1 - e^{-\sigma_i\delta_i}$ (the exact integral of $T\sigma$ over the interval divided by $T_i$), and
$$T_i = \prod_{j<i}(1-\alpha_j) = \exp\Big(-\sum_{j<i}\sigma_j\delta_j\Big),\qquad \hat C = \sum_i T_i\,\alpha_i\,c_i.$$
This is front-to-back **alpha compositing**; weights $w_i = T_i\alpha_i$ sum to $1 - T_{N+1} \le 1$ (the rest is background). Differentiable in $\sigma$ and $c$; expected depth $\sum_i w_i t_i$.

**Density from position only, color from position and view direction**: geometry must be the same from every view (multi-view consistency); only appearance (specularities) varies with direction. Restricting $\sigma$ prevents explaining views with view-dependent "fake" geometry.

**Positional encoding** $\gamma(p) = (\sin 2^k\pi p, \cos 2^k\pi p)_{k=0}^{L-1}$ ($L = 10$ for position, 4 for direction): coordinate MLPs have a **spectral bias** toward low frequencies (NTK view), so raw $(x, y, z)$ gives blurry results; Fourier features let them fit high-frequency detail.

**Hierarchical sampling**: a coarse network on 64 stratified samples gives weights $w_i$; normalize them into a piecewise-constant PDF and **inverse-transform sample** 128 more points where the surface is; the fine network evaluates all 192. Both are trained with MSE to pixel colors.""",
        "key_points": [
            "C = sum_i T_i (1 - exp(-sigma_i delta_i)) c_i with T_i = exp(-sum_{j<i} sigma_j delta_j)",
            "derived from piecewise-constant density: alpha_i = 1 - exp(-sigma_i delta_i), T_i = prod_{j<i}(1 - alpha_j); i.e. front-to-back alpha compositing",
            "density depends only on position (multi-view consistent geometry), color on position and view direction",
            "positional (Fourier) encoding counters the MLP spectral bias toward low frequencies",
            "hierarchical sampling: coarse weights form a PDF and inverse-transform sampling places fine samples near surfaces",
        ],
        "links": [{"label": "NeRF (arXiv 2003.08934)", "url": "https://arxiv.org/abs/2003.08934"}],
    },
    {
        "id": "vis-gaussian-splatting",
        "type": "recall",
        "track": "vision",
        "concept": "Neural rendering",
        "title": "3D Gaussian Splatting: representation, rasterization, densification",
        "difficulty": "medium",
        "priority": 3,
        "prompt": r"""How does 3D Gaussian Splatting represent and render a scene, how is it optimized, and how does it compare with NeRF?""",
        "answer": r"""**Representation**: an explicit set of anisotropic 3-D Gaussians, each with mean $\mu$, covariance $\Sigma = R S S^\top R^\top$ (rotation as a quaternion, per-axis scale, so $\Sigma$ stays PSD during gradient descent), opacity $\alpha$ (sigmoid), and view-dependent color as spherical-harmonics coefficients (degree 3). Initialized from the sparse SfM (COLMAP) point cloud.

**Rendering**: project each Gaussian to a 2-D Gaussian with $\Sigma' = J W \Sigma W^\top J^\top$ ($W$ the viewing transform, $J$ the Jacobian of the local affine approximation of the projection: EWA splatting). A tile-based rasterizer (16×16 tiles) culls, duplicates each Gaussian into the tiles it touches, does one GPU radix sort by (tile, depth), then each pixel alpha-composites front to back:
$$C = \sum_i c_i\,\alpha_i'\prod_{j<i}(1-\alpha_j'),\qquad \alpha_i' = \alpha_i\,e^{-\frac12(x-\mu_i')^\top\Sigma_i'^{-1}(x-\mu_i')},$$
stopping when accumulated opacity saturates. The same compositing equation as NeRF's discrete rendering, but over sorted primitives instead of ray samples.

**Optimization**: $\mathcal L = (1-\lambda)\mathcal L_1 + \lambda\,\mathcal L_{\text{D-SSIM}}$, $\lambda = 0.2$, Adam. **Adaptive density control**: Gaussians with large view-space positional gradients are **cloned** (if small: under-reconstruction) or **split** (if large: over-reconstruction); low-opacity ones are pruned; opacities are periodically reset to remove floaters.

**vs NeRF**: real-time rendering (≥30 fps at 1080p, often far more) and fast training, no network evaluation per sample. Costs: memory (millions of Gaussians), floaters and overfitting with sparse views, popping from per-Gaussian depth sorting, and poor surfaces/meshes (motivating 2DGS, SuGaR), plus aliasing when zooming.""",
        "key_points": [
            "explicit anisotropic Gaussians: mean, covariance R S S^T R^T (quaternion + scale), opacity, SH color; initialized from SfM points",
            "projected covariance Sigma' = J W Sigma W^T J^T (EWA); tile-based rasterization with a global depth sort",
            "front-to-back alpha compositing, the same equation as NeRF's discrete volume rendering",
            "adaptive density control: clone/split by view-space gradient and size, prune low opacity; L1 + D-SSIM loss",
            "vs NeRF: real-time rendering without per-sample MLPs; costs memory, floaters, popping, weaker surfaces",
        ],
        "links": [{"label": "3D Gaussian Splatting (arXiv 2308.04079)", "url": "https://arxiv.org/abs/2308.04079"}],
    },
    # ================================================================== Pose & video
    {
        "id": "vis-pose-heatmaps-smpl",
        "type": "recall",
        "track": "vision",
        "concept": "Pose & video",
        "title": "Human pose: heatmaps vs regression, SMPL, HMR",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Compare heatmap and regression approaches to 2-D keypoint estimation, and top-down vs bottom-up multi-person pipelines. Then explain the SMPL body model and how single-image 3-D body recovery (SMPLify, HMR) works.""",
        "answer": r"""**Heatmaps**: predict one map per joint with a Gaussian target (at output stride 4); decode by argmax plus sub-pixel refinement (quarter-pixel shift toward the higher neighbor, or DARK's Taylor expansion). Fully convolutional and spatially structured, so accurate and data-efficient; costs: quantization error at low output resolution, memory for high-resolution maps, and a non-differentiable argmax (soft-argmax / integral regression fix it, with a bias). **Direct regression**: an FC head outputs coordinates; simpler and end-to-end with no resolution cost, historically less accurate; residual log-likelihood estimation (RLE, a flow-based likelihood) closed much of the gap.

**Top-down**: detect people, crop, run single-person pose (HRNet, ViTPose); most accurate, cost grows with the number of people, inherits detector errors. **Bottom-up**: detect all joints, then group them (OpenPose's part affinity fields, associative embedding); cost nearly independent of crowd size, weaker for small people.

**SMPL**: a parametric mesh with 6890 vertices and 24 joints. Shape $\beta \in \mathbb R^{10}$ (PCA of registered scans); pose $\theta \in \mathbb R^{72}$ (axis-angle for 23 joints + global orientation). $M(\beta,\theta) = W\big(\bar T + B_S(\beta) + B_P(\theta),\, J(\beta),\, \theta,\, \mathcal W\big)$: shape blend shapes, pose-corrective blend shapes (linear in rotation-matrix elements), joints regressed from the shaped vertices, then linear blend skinning.

**Recovery**: optimization (SMPLify: fit $\theta, \beta$ to detected 2-D keypoints with pose/shape priors and interpenetration terms) or regression (HMR: CNN → $\theta, \beta$ and a weak-perspective camera, iterative error feedback, 2-D reprojection loss plus an adversarial prior on plausible bodies). SPIN puts the optimizer in the training loop. Remaining issues: depth/scale ambiguity and, for video, jitter, foot skating and ground penetration, which motivate temporal motion priors and physics-based losses.""",
        "key_points": [
            "heatmaps: Gaussian per-joint targets, argmax + sub-pixel refinement; accurate and structured but quantized and memory-heavy",
            "regression: direct coordinates, simpler/end-to-end, historically less accurate (RLE narrowed the gap)",
            "top-down (detect then per-person pose) vs bottom-up (all joints then grouping, e.g. part affinity fields)",
            "SMPL: 6890 vertices, beta in R^10 shape PCA, theta in R^72 axis-angle (23 joints + root), shape + pose-corrective blend shapes + linear blend skinning",
            "SMPLify optimizes SMPL to 2-D keypoints with priors; HMR regresses SMPL + camera with reprojection loss and an adversarial prior",
        ],
        "links": [{"label": "HMR (arXiv 1712.06584)", "url": "https://arxiv.org/abs/1712.06584"}],
    },
    {
        "id": "vis-video-models",
        "type": "recall",
        "track": "vision",
        "concept": "Pose & video",
        "title": "Video models: 3-D conv, factorized space-time attention, VideoMAE",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""How do video models handle time? Compare 3-D convolutions, (2+1)-D factorization, and the space-time attention variants in TimeSformer and ViViT; and say how VideoMAE's masking differs from image MAE and why.""",
        "answer": r"""**Convolutional**: 3-D convs (C3D) over $T\times H\times W$; **I3D** inflates ImageNet-pretrained 2-D filters to 3-D (repeat along time and divide by $T$) so pretrained weights initialize the video model; two-stream nets add an optical-flow stream. **(2+1)-D** (R(2+1)D) factorizes a $t\times k\times k$ kernel into a $1\times k\times k$ spatial conv and a $t\times1\times1$ temporal conv: an extra nonlinearity and easier optimization.

**Transformers**: tokens are frame patches, or **tubelets** ($t\times p\times p$ 3-D patches, ViViT) which also cut token count. With $T$ frames of $N$ patches:
- Joint space-time attention: every token attends to all $TN$, cost $O((TN)^2)$.
- **Divided attention** (TimeSformer): each block does temporal attention (a patch attends to the same location in the other frames, $T$ keys) then spatial attention (within the frame, $N$ keys): $O(TN(T+N))$; it was the best accuracy/cost trade-off in their comparison.
- **ViViT factorized encoder**: a spatial transformer per frame, then a temporal transformer over per-frame tokens (late fusion); also factorized self-attention and factorized dot-product variants. Initialize from image ViTs.

**VideoMAE**: **tube masking** (the same spatial mask across all frames) at a very high ratio (90-95%). With independent per-frame random masks, a masked patch is usually visible in a neighboring frame, so reconstruction becomes copying (temporal redundancy, information leakage); tubes and higher ratios force real spatiotemporal reasoning, and the encoder sees few tokens, so it is cheap and data-efficient.""",
        "key_points": [
            "3-D convs; I3D inflates 2-D ImageNet filters for initialization; (2+1)-D splits spatial and temporal convolution",
            "joint space-time attention costs O((TN)^2); divided attention = temporal then spatial per block, O(TN(T+N))",
            "ViViT: tubelet embedding; factorized encoder (per-frame spatial transformer, then temporal transformer)",
            "VideoMAE: tube masking at 90-95% because temporal redundancy makes per-frame random masking leak (copying from neighbors)",
        ],
        "links": [{"label": "TimeSformer (arXiv 2102.05095)", "url": "https://arxiv.org/abs/2102.05095"},
                  {"label": "ViViT (arXiv 2103.15691)", "url": "https://arxiv.org/abs/2103.15691"},
                  {"label": "VideoMAE (arXiv 2203.12602)", "url": "https://arxiv.org/abs/2203.12602"}],
    },
    # ================================================================== Motion & optical flow
    {
        "id": "vis-lucas-kanade",
        "type": "code",
        "track": "vision",
        "concept": "Motion & optical flow",
        "title": "Lucas-Kanade flow for one window, with the aperture check",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Estimate the optical flow of one window with Lucas-Kanade.

`lucas_kanade(I0, I1, x, y, r) -> (flow, lam_min)`

- `I0`, `I1`: float images `(H, W)`; content moves by $(u, v)$ from `I0` to `I1` ($u$ along columns/x, $v$ along rows/y).
- Window: rows `y-r..y+r`, columns `x-r..x+r` (it never touches the border, so central differences are defined).
- Gradients from `I0` by **central differences**: $I_x[i,j] = (I_0[i,j+1] - I_0[i,j-1])/2$, $I_y[i,j] = (I_0[i+1,j] - I_0[i-1,j])/2$; temporal $I_t = I_1 - I_0$.
- Solve the 2×2 least-squares system from $I_x u + I_y v + I_t = 0$ over the window.
- `lam_min`: smaller eigenvalue of $M = \sum \begin{bmatrix} I_x^2 & I_xI_y\\ I_xI_y & I_y^2\end{bmatrix}$ (float). If $\lambda_{\max} \le 0$ or $\lambda_{\min} < 10^{-8}\lambda_{\max}$, return `flow = [nan, nan]` (the aperture problem); otherwise `flow = np.array([u, v])`.

**Example**
```
X, Y = coordinates centered at pixel (5, 5) of an 11x11 grid
I0 = X**2 + Y**2;  I1 = (X - 0.3)**2 + (Y + 0.2)**2
lucas_kanade(I0, I1, 5, 5, 2) -> (array([0.3, -0.2]), 200.0)     # exact for a quadratic and a symmetric window
```""",
        "starter": "def lucas_kanade(I0, I1, x, y, r):\n    import numpy as np\n    pass\n",
        "solution": '''def lucas_kanade(I0, I1, x, y, r):
    import numpy as np
    I0 = np.asarray(I0, dtype=float)
    I1 = np.asarray(I1, dtype=float)
    ys, xs = slice(y - r, y + r + 1), slice(x - r, x + r + 1)
    Ix = (I0[ys, x - r + 1:x + r + 2] - I0[ys, x - r - 1:x + r]) / 2
    Iy = (I0[y - r + 1:y + r + 2, xs] - I0[y - r - 1:y + r, xs]) / 2
    It = I1[ys, xs] - I0[ys, xs]
    M = np.array([[np.sum(Ix * Ix), np.sum(Ix * Iy)], [np.sum(Ix * Iy), np.sum(Iy * Iy)]])
    b = -np.array([np.sum(Ix * It), np.sum(Iy * It)])
    lam = np.linalg.eigvalsh(M)
    if lam[1] <= 0 or lam[0] < 1e-8 * lam[1]:
        return np.array([np.nan, np.nan]), float(lam[0])
    return np.linalg.solve(M, b), float(lam[0])
''',
        "setup": _LK_REF,
        "tests": [
            {"call": "lucas_kanade(_quad(11), _quad(11, 0.3, -0.2), 5, 5, 2)", "expect": "(np.array([0.3, -0.2]), 200.0)", "tol": 1e-9},
            {"call": "(lambda X, Y: lucas_kanade(3 * X + 2 * Y, 3 * X + 2 * Y - 0.5, 5, 5, 2))(*np.meshgrid(np.arange(11.), np.arange(11.)))",
             "check": "bool(np.all(np.isnan(out[0]))) and abs(out[1]) < 1e-6"},
            {"call": "lucas_kanade(_quad(11), _quad(11, 0.3, -0.2), 3, 6, 1)",
             "expect": "_lk_ref(_quad(11), _quad(11, 0.3, -0.2), 3, 6, 1)", "tol": 1e-9, "hidden": True},
            {"call": "lucas_kanade(_blobs(24), _blobs(24, 0.4, -0.25), 10, 11, 3)[0]",
             "check": "np.all(np.abs(out - np.array([0.4, -0.25])) < 0.05)", "hidden": True},
            {"call": "(lambda A, B: lucas_kanade(A, B, 6, 7, 3))(_rng(0).standard_normal((15, 15)), _rng(1).standard_normal((15, 15)))",
             "expect": "(lambda A, B: _lk_ref(A, B, 6, 7, 3))(_rng(0).standard_normal((15, 15)), _rng(1).standard_normal((15, 15)))", "tol": 1e-9, "hidden": True},
            {"call": "lucas_kanade(np.ones((9, 9)), np.ones((9, 9)), 4, 4, 2)",
             "check": "bool(np.all(np.isnan(out[0]))) and out[1] == 0.0", "hidden": True},
        ],
        "answer": r"""Slice the window, form $I_x, I_y, I_t$, build the 2×2 normal equations $M\,[u, v]^\top = -[\sum I_xI_t, \sum I_yI_t]^\top$ and solve. $O(r^2)$ per window.

The eigenvalue check *is* the aperture problem: on a straight edge or a linear ramp every gradient points the same way, $M$ is rank 1, and only the normal flow is determined; on flat regions both eigenvalues are ~0. Requiring a large $\lambda_{\min}$ is exactly the Shi-Tomasi "good features to track" criterion (Harris uses a related corner score on the same matrix), which is why KLT tracks corners.

Limits: the linearization assumes motion of about a pixel or less, so real implementations run **coarse-to-fine** on an image pyramid, warp `I1` by the current estimate and iterate (iterative LK); Gaussian-weighted windows reduce the influence of far pixels. The quadratic example is exact because central differences differentiate quadratics exactly and the symmetric window cancels the $u^2 + v^2$ term; off-center windows or real images give small biases. Pitfalls: the sign of $I_t$, swapping rows/columns ($u$ is along x), forward differences (biased by half a pixel), and solving a singular $M$.""",
        "links": [{"label": "CS231A notes: optical and scene flow", "url": "https://stanford.edu/class/cs231a/course_notes/09-optical-flow.pdf"}],
        "source": "https://stanford.edu/class/cs231a/course_notes/09-optical-flow.pdf",
    },
    {
        "id": "vis-optical-flow",
        "type": "math",
        "track": "vision",
        "concept": "Motion & optical flow",
        "title": "Optical flow: brightness constancy, aperture problem, Lucas-Kanade, RAFT",
        "difficulty": "medium",
        "priority": 2,
        "prompt": r"""Derive the optical-flow constraint from brightness constancy and explain why a single pixel cannot determine its flow. Derive the Lucas-Kanade least-squares solution, state when it is well-posed, and say how large motions are handled. How do learned methods such as RAFT differ?""",
        "answer": r"""**Constraint**: brightness constancy $I(x+u, y+v, t+1) = I(x, y, t)$; a first-order Taylor expansion (small motion) gives
$$I_x u + I_y v + I_t = 0.$$
One equation, two unknowns: only the **normal flow**, the component along $\nabla I$, equals $-I_t/\lVert\nabla I\rVert$. Motion along an edge is invisible locally: the **aperture problem**.

**Lucas-Kanade**: assume the flow is constant over a small window (spatial coherence). Stack the constraints, $A\,[u, v]^\top = -b$, and solve the normal equations
$$\underbrace{\sum\begin{bmatrix} I_x^2 & I_xI_y\\ I_xI_y & I_y^2\end{bmatrix}}_{M}\begin{bmatrix}u\\v\end{bmatrix} = -\begin{bmatrix}\sum I_xI_t\\ \sum I_yI_t\end{bmatrix}.$$
$M$ is the structure tensor. Well-posed when **both eigenvalues are large** (corners, texture); one large eigenvalue = edge (aperture), both small = flat region. This is the same matrix and criterion as Harris / Shi-Tomasi corners, which is why sparse trackers (KLT) track corners.

**Large motions** break the linearization (roughly 1 px): coarse-to-fine **image pyramids**, warping by the current estimate, and iterating. Dense global methods (Horn-Schunck) add a smoothness prior instead of a window. Failure modes: occlusions, illumination change, motion boundaries.

**Learned flow**: FlowNet regresses flow with a correlation layer; PWC-Net uses a pyramid, warping and a local cost volume. **RAFT** extracts per-pixel features, builds an **all-pairs 4-D correlation volume** (pooled into a pyramid), and keeps one high-resolution flow field that a recurrent (GRU) update operator refines iteratively by looking up correlations around the current estimate. Trained on synthetic data (FlyingChairs/Things, Sintel) and evaluated by end-point error; unsupervised variants use a photometric loss with occlusion masks, i.e. brightness constancy again.""",
        "key_points": [
            "brightness constancy plus a first-order Taylor expansion gives I_x u + I_y v + I_t = 0",
            "one equation per pixel: only the normal flow along the gradient is determined (aperture problem)",
            "Lucas-Kanade: constant flow over a window, least squares with the structure tensor M = sum [[Ix^2, IxIy], [IxIy, Iy^2]]; solution -M^-1 [sum IxIt, sum IyIt]",
            "well-posed only if both eigenvalues of M are large (corners/texture), the Harris / Shi-Tomasi criterion",
            "large motion: coarse-to-fine pyramids with warping and iteration; RAFT uses an all-pairs correlation volume and iterative recurrent (GRU) flow updates",
        ],
        "links": [{"label": "CS231A notes: optical and scene flow", "url": "https://stanford.edu/class/cs231a/course_notes/09-optical-flow.pdf"},
                  {"label": "RAFT (arXiv 2003.12039)", "url": "https://arxiv.org/abs/2003.12039"}],
        "source": "https://stanford.edu/class/cs231a/course_notes/09-optical-flow.pdf",
    },
]
