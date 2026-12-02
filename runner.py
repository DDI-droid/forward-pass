"""Forward Pass code runner.

Reads one JSON job from stdin:
  {"code": str, "setup": str|None, "tests": [test, ...]}
A test is either
  {"call": "f(1, 2)", "expect": "3"}                 # compared with compare()
  {"call": "f(x)", "check": "abs(out - 1) < 1e-6"}  # boolean expression over `out`
Optional per-test keys: "tol" (abs+rel tolerance, default 1e-6), "unordered" (sort outer list),
"unordered_deep" (sort inner lists too), "hidden" (ignored here; the server filters).

Writes one JSON result line to the real stdout, after the marker line.
The server enforces the wall-clock timeout by killing this process.
"""
import sys, json, io, math, contextlib, traceback, random

MARK = "@@FORWARD_PASS_RESULT@@"


def short(x, n=600):
    try:
        r = repr(x)
    except Exception:
        r = "<unprintable>"
    return r if len(r) <= n else r[:n] + " ..."


def _is_num(x, np):
    return isinstance(x, (int, float, np.number)) and not isinstance(x, (bool, np.bool_))


def compare(a, b, tol, np):
    rtol = atol = tol
    if isinstance(a, tuple):
        a = list(a)
    if isinstance(b, tuple):
        b = list(b)
    if isinstance(a, (np.ndarray, list)) or isinstance(b, (np.ndarray, list)):
        if not isinstance(a, (np.ndarray, list)) or not isinstance(b, (np.ndarray, list)):
            # allow 0-d array vs scalar
            if isinstance(a, np.ndarray) and a.ndim == 0:
                return compare(a.item(), b, tol, np)
            if isinstance(b, np.ndarray) and b.ndim == 0:
                return compare(a, b.item(), tol, np)
            return False
        try:
            A = np.asarray(a, dtype=float)
            B = np.asarray(b, dtype=float)
            if A.shape != B.shape:
                return False
            return bool(np.allclose(A, B, rtol=rtol, atol=atol, equal_nan=True))
        except (ValueError, TypeError):
            pass
        la = a.tolist() if isinstance(a, np.ndarray) else a
        lb = b.tolist() if isinstance(b, np.ndarray) else b
        if len(la) != len(lb):
            return False
        return all(compare(x, y, tol, np) for x, y in zip(la, lb))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(compare(a[k], b[k], tol, np) for k in a)
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        ints = (bool, np.bool_, int, np.integer)
        return isinstance(a, ints) and isinstance(b, ints) and int(a) == int(b)
    if _is_num(a, np) and _is_num(b, np):
        fa, fb = float(a), float(b)
        if math.isnan(fa) or math.isnan(fb):
            return math.isnan(fa) and math.isnan(fb)
        if math.isinf(fa) or math.isinf(fb):
            return fa == fb
        return math.isclose(fa, fb, rel_tol=rtol, abs_tol=atol)
    if isinstance(a, np.generic):
        a = a.item()
    if isinstance(b, np.generic):
        b = b.item()
    return a == b


def canon(x, deep, np):
    if isinstance(x, np.ndarray):
        x = x.tolist()
    if isinstance(x, tuple):
        x = list(x)
    if not isinstance(x, list):
        return x
    if deep:
        x = [sorted(e, key=repr) if isinstance(e, (list, tuple)) else e for e in x]
    return sorted(x, key=repr)


def base_namespace():
    import numpy as np
    import collections, heapq, itertools, functools, bisect, typing, string, re
    ns = {"__name__": "__main__", "np": np, "numpy": np, "math": math, "random": random,
          "collections": collections, "heapq": heapq, "itertools": itertools, "functools": functools,
          "bisect": bisect, "re": re, "string": string,
          "defaultdict": collections.defaultdict, "deque": collections.deque, "Counter": collections.Counter,
          "OrderedDict": collections.OrderedDict, "lru_cache": functools.lru_cache, "cache": functools.cache,
          "inf": math.inf}
    for name in ("List", "Optional", "Dict", "Tuple", "Set", "Any", "Callable", "Union"):
        ns[name] = getattr(typing, name)
    return ns


def run(job):
    import numpy as np
    out_buf = io.StringIO()
    res = {"compile_error": None, "results": [], "stdout": ""}
    ns = base_namespace()
    with contextlib.redirect_stdout(out_buf):
        try:
            if job.get("setup"):
                exec(compile(job["setup"], "<setup>", "exec"), ns)
            exec(compile(job["code"], "<your code>", "exec"), ns)
        except Exception:
            res["compile_error"] = _tb("<your code>")
    if res["compile_error"]:
        res["stdout"] = out_buf.getvalue()[-8000:]
        return res
    for i, t in enumerate(job.get("tests", [])):
        r = {"i": i, "call": t.get("call", ""), "ok": False}
        np.random.seed(0)
        random.seed(0)
        try:
            with contextlib.redirect_stdout(out_buf):
                out = eval(t["call"], ns)
            r["got"] = short(out)
            tol = float(t.get("tol", 1e-6))
            if "check" in t:
                env = dict(ns)
                env["out"] = out
                r["ok"] = bool(eval(t["check"], env))
                r["expected"] = "check: " + t["check"]
            else:
                exp = eval(t["expect"], ns)
                r["expected"] = short(exp)
                if t.get("unordered") or t.get("unordered_deep"):
                    deep = bool(t.get("unordered_deep"))
                    r["ok"] = compare(canon(out, deep, np), canon(exp, deep, np), tol, np)
                else:
                    r["ok"] = compare(out, exp, tol, np)
        except Exception:
            r["error"] = _tb("<your code>")
        res["results"].append(r)
    res["stdout"] = out_buf.getvalue()[-8000:]
    return res


def _tb(keep):
    """Traceback trimmed to the user's frames."""
    et, ev, tb = sys.exc_info()
    frames = [f for f in traceback.extract_tb(tb) if f.filename in (keep, "<string>", "<setup>")]
    lines = traceback.format_list(frames) + traceback.format_exception_only(et, ev)
    return "".join(lines)[-3000:]


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    job = json.loads(sys.stdin.read())
    result = run(job)
    sys.__stdout__.write("\n" + MARK + "\n" + json.dumps(result) + "\n")
    sys.__stdout__.flush()
