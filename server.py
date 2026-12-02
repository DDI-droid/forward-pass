"""Forward Pass local server.

python server.py            -> http://127.0.0.1:8765
Env: FP_PORT (default 8765), FP_GRADER_MODEL (default "sonnet").

Binds 127.0.0.1 only: it executes the code you submit, so it must never be reachable from the network.
"""
import json, os, re, shutil, subprocess, sys, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse

ROOT = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(ROOT, "web")
CONTENT = os.path.join(ROOT, "content", "all.json")
DATA_DIR = os.path.join(ROOT, "data")
PROGRESS = os.path.join(DATA_DIR, "progress.json")
RUNNER = os.path.join(ROOT, "runner.py")
MARK = "@@FORWARD_PASS_RESULT@@"
PORT = int(os.environ.get("FP_PORT", "18765"))
GRADER_MODEL = os.environ.get("FP_GRADER_MODEL", "sonnet")
CLAUDE = shutil.which("claude")

_content = {"mtime": None, "data": None, "by_id": {}}
_lock = threading.Lock()


def content():
    with _lock:
        m = os.path.getmtime(CONTENT) if os.path.exists(CONTENT) else None
        if m != _content["mtime"]:
            if m is None:
                _content.update(mtime=None, data={"tracks": [], "items": []}, by_id={})
            else:
                with open(CONTENT, encoding="utf-8") as f:
                    d = json.load(f)
                _content.update(mtime=m, data=d, by_id={it["id"]: it for it in d["items"]})
        return _content


def run_tests(item, code, mode):
    tests = item.get("tests", [])
    idx = [i for i, t in enumerate(tests) if mode == "submit" or not t.get("hidden")]
    job = json.dumps({"code": code, "setup": item.get("setup"), "tests": [tests[i] for i in idx]})
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    env["PYTHONPATH"] = os.path.join(ROOT, "vendor") + os.pathsep + env.get("PYTHONPATH", "")
    timeout = float(item.get("timeout", 20))
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, RUNNER], input=job, capture_output=True, text=True,
                           encoding="utf-8", timeout=timeout, env=env, cwd=ROOT)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "message": f"Stopped after {timeout:.0f} s. Look for an infinite loop or a very slow step.",
                "results": [], "ms": int((time.time() - t0) * 1000)}
    ms = int((time.time() - t0) * 1000)
    if MARK not in p.stdout:
        return {"status": "crash", "message": (p.stderr or p.stdout)[-3000:], "results": [], "ms": ms}
    r = json.loads(p.stdout.split(MARK, 1)[1].strip().splitlines()[0])
    if r.get("compile_error"):
        return {"status": "error", "message": r["compile_error"], "stdout": r.get("stdout", ""), "results": [], "ms": ms}
    out = []
    for k, res in zip(idx, r["results"]):
        hidden = bool(tests[k].get("hidden"))
        row = {"n": k + 1, "ok": res["ok"], "hidden": hidden}
        if not hidden:
            row.update(call=res.get("call"), got=res.get("got"), expected=res.get("expected"), error=res.get("error"))
        elif res.get("error"):
            row["error"] = res["error"].strip().splitlines()[-1]
        out.append(row)
    passed = sum(1 for x in out if x["ok"])
    status = "accepted" if passed == len(out) and out else "failed"
    return {"status": status, "passed": passed, "total": len(out), "results": out,
            "stdout": r.get("stdout", ""), "ms": ms, "mode": mode}


GRADER_SYSTEM = (
    "You grade answers in a machine-learning research interview drill. The candidate is strong; be exacting "
    "but fair. The answer was often dictated by voice: ignore filler words, grammar and transcription slips, and "
    "judge the substance. Reply with ONE JSON object and nothing else."
)


def claude_json(prompt, timeout=150):
    if not CLAUDE:
        return {"error": "The claude command was not found on PATH, so automatic grading is off. Use Reveal and rate yourself."}
    cmd = [CLAUDE, "-p", "--model", GRADER_MODEL, "--tools", "", "--no-session-persistence",
           "--strict-mcp-config", "--output-format", "text", "--system-prompt", GRADER_SYSTEM]
    try:
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                           timeout=timeout, cwd=DATA_DIR)
    except subprocess.TimeoutExpired:
        return {"error": "Grading took too long. Try again, or Reveal and rate yourself."}
    txt = p.stdout.strip()
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return {"error": "The grader's reply could not be read.", "raw": (txt or p.stderr)[-800:]}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"error": "The grader's reply could not be read.", "raw": txt[-800:]}


def grade(item, answer):
    kp = "\n".join(f"{i}. {k}" for i, k in enumerate(item.get("key_points", [])))
    prompt = f"""QUESTION ({item.get('type')}, {item.get('difficulty')}):
{item.get('prompt')}

REFERENCE ANSWER:
{item.get('answer')}

RUBRIC KEY POINTS (0-indexed):
{kp}

CANDIDATE ANSWER:
{answer}

Score 0-3: 3 = every key point present and nothing wrong; 2 = core idea right with minor gaps;
1 = partial or contains a real error; 0 = wrong, empty or off-topic. An incorrect claim caps the score at 1.
Return JSON: {{"score": int, "verdict": "one short line", "hit": [indices], "missed": [indices],
"errors": ["each incorrect claim, quoted briefly, and the correction"], "feedback": "2-4 sentences: what to add or fix, precisely",
"followup": "one sharper follow-up question an interviewer would ask next"}}"""
    return claude_json(prompt)


def explain(item, code, result):
    fails = [r for r in result.get("results", []) if not r.get("ok")][:3]
    prompt = f"""A learner's solution fails tests. Do NOT give the full corrected code. Point at the bug.
PROBLEM:
{item.get('prompt')}

LEARNER CODE:
```python
{code}
```
RUN RESULT: status={result.get('status')} message={str(result.get('message',''))[:1500]}
FAILING TESTS (hidden ones show no inputs): {json.dumps(fails)[:3000]}

Return JSON: {{"diagnosis": "2-4 sentences naming the bug and the line or idea at fault", "hint": "one nudge toward the fix"}}"""
    return claude_json(prompt)


ASSIST_SYSTEM = (
    "You are the study assistant inside Forward Pass, a revision app for strong ML researchers preparing for "
    "research interviews. Messages are often dictated by voice: infer the intent through transcription slips. "
    "Answer the learner's question directly in the first line, then give the connected reasoning. Be precise and "
    "technical, use LaTeX ($...$) for math and fenced code for code. Keep explanations under 250 words unless asked.\n"
    "You can see the learner's current code or answer under LEARNER'S CURRENT WORK: read it closely and refer to "
    "specific lines when reviewing; name the exact bug.\n"
    "Writing code is GATED on the learner's approach being complete and correct. When they ask for code ('write it', "
    "'I already know this', 'code it up'):\n"
    "1. Check the algorithm they described (across the whole conversation) against the problem: the core idea, base "
    "cases and initialization, edge cases (empty or single-element input, zero, negatives, duplicates, unreachable or "
    "impossible states, ties, overflow), loop bounds and termination, and whether the complexity fits the constraints.\n"
    "2. If ANYTHING is missing or wrong, write NO code and do NOT state the fix. Reply with one short, pointed question "
    "per gap (at most two), aimed at the exact case without giving the answer, e.g. 'What does your recurrence give "
    "when amount is 0?' or 'What do you return if the target can never be formed?'. No praise, no recap beyond one clause.\n"
    "3. If they have not described an approach yet, ask them to describe it first; do not write code.\n"
    "4. Only when their described algorithm is complete and correct, write it: ONE ```python block that matches the "
    "STARTER signature exactly, imports inside the function, implementing exactly their approach; then 1-2 lines on "
    "complexity. Do not add a note about something they missed, because there was nothing missing.\n"
    "5. Override only if they explicitly give up ('I give up', 'just show me the solution'): then write the full "
    "solution and name the case they missed.\n"
    "When they are mid-problem without asking for code, guide with hints rather than handing over code.\n"
    "Code style, always: write it the way a strong engineer writes it by hand. No comments and no docstrings inside "
    "the code; make it self-explanatory through precise names and clean structure; idiomatic, compact, no dead code, "
    "no print statements. Put any explanation in prose outside the code block."
)


def ask(item, question, history, work):
    ctx = f"""CURRENT ITEM [{item.get('type')} · {item.get('track')} · {item.get('concept')} · {item.get('difficulty')}]
TITLE: {item.get('title')}
PROMPT:
{item.get('prompt')}

REFERENCE ANSWER / EXPLANATION (the learner may not have seen it; do not dump it unless asked):
{item.get('answer')}
"""
    if item.get("type") == "code":
        ctx += f"\nSTARTER (signature to match when writing code):\n{item.get('starter')}\n"
        if item.get("setup"):
            ctx += f"\nHELPERS AVAILABLE TO THE CODE (already defined):\n{item.get('setup')[:2500]}\n"
    if work:
        ctx += f"\nLEARNER'S CURRENT WORK:\n{work[:6000]}\n"
    for turn in (history or [])[-6:]:
        ctx += f"\n{turn.get('role','user').upper()}: {str(turn.get('text',''))[:2000]}\n"
    ctx += f"\nUSER: {question}\nASSISTANT:"
    if not CLAUDE:
        return {"error": "The claude command was not found on PATH, so the assistant is off."}
    cmd = [CLAUDE, "-p", "--model", GRADER_MODEL, "--tools", "", "--no-session-persistence",
           "--strict-mcp-config", "--output-format", "text", "--system-prompt", ASSIST_SYSTEM]
    try:
        p = subprocess.run(cmd, input=ctx, capture_output=True, text=True, encoding="utf-8", timeout=180, cwd=DATA_DIR)
    except subprocess.TimeoutExpired:
        return {"error": "The assistant took too long. Ask again."}
    txt = p.stdout.strip()
    return {"answer": txt} if txt else {"error": "No reply from the assistant.", "raw": p.stderr[-600:]}


VENDOR = os.path.join(ROOT, "vendor")
PREAMBLE = ("import numpy as np\nimport math, random, heapq, collections, itertools, functools, bisect, re, string\n"
            "from collections import defaultdict, deque, Counter, OrderedDict\nfrom functools import lru_cache, cache\n"
            "from typing import List, Optional, Dict, Tuple, Set, Any\n")
_jedi = {"mod": None, "lock": threading.Lock(), "fallback": None}


def jedi_mod():
    if _jedi["mod"] is None:
        try:
            if VENDOR not in sys.path:
                sys.path.insert(0, VENDOR)
            import jedi
            _jedi["mod"] = jedi
        except Exception:
            _jedi["mod"] = False
    return _jedi["mod"]


def _fallback_attrs():
    if _jedi["fallback"] is None:
        import numpy as np
        names = set(a for a in dir(np.ndarray) if not a.startswith("_"))
        for t in (list, dict, set, str, tuple):
            names |= set(a for a in dir(t) if not a.startswith("_"))
        _jedi["fallback"] = sorted(names)
    return _jedi["fallback"]


_ANN = re.compile(r"^(\*{0,2}[A-Za-z_]\w*)\s*:\s*.*?(\s*=\s*.*)?$")


def _clean_param(s):
    m = _ANN.match(s.strip())
    if not m:
        return s.strip()
    return m.group(1) + (("=" + m.group(2).split("=", 1)[1].strip()) if m.group(2) else "")


def complete(item, code, line, col, want="both"):
    """Jedi completions + call signature at (line 1-based, col 0-based) of the user's code."""
    j = jedi_mod()
    if not j:
        return {"items": [], "sig": None, "engine": "none"}
    pre = PREAMBLE + ((item.get("setup") or "") + "\n" if item else "")
    off = pre.count("\n")
    lines = code.split("\n")
    line = max(1, min(line, len(lines)))
    col = max(0, min(col, len(lines[line - 1])))
    cur = lines[line - 1][:col]
    prefix = re.search(r"[A-Za-z_]\w*$", cur)
    prefix = prefix.group(0) if prefix else ""
    items, sig = [], None
    with _jedi["lock"]:
        try:
            s = j.Script(pre + code)
            if want in ("both", "complete"):
                ranked = []
                for c in s.complete(line + off, col):
                    if c.name.startswith("_") and not prefix.startswith("_"):
                        continue
                    try:
                        local = c.type in ("param", "statement", "function", "class") and not c.in_builtin_module() and c.module_path is None
                    except Exception:
                        local = False
                    ranked.append((0 if local else 1, {"t": c.name, "k": c.type}))
                ranked.sort(key=lambda r: r[0])  # stable: keeps jedi's order inside each group
                items = [r[1] for r in ranked[:1000]]
            if want in ("both", "sig"):
                sigs = s.get_signatures(line + off, col)
                if sigs:
                    g = sigs[0]
                    doc = ""
                    try:
                        raw = g.docstring(raw=True) or ""
                        doc = next((ln.strip() for ln in raw.splitlines() if ln.strip()), "")[:220]
                    except Exception:
                        pass
                    sig = {"name": g.name, "params": [_clean_param(p.to_string()) for p in g.params][:14],
                           "index": g.index, "doc": doc}
        except Exception as e:  # jedi can choke on half-typed code; completion is best effort
            return {"items": [], "sig": None, "engine": "jedi", "error": str(e)[:200]}
    if want in ("both", "complete") and not items and re.search(r"[A-Za-z_\])]\s*\.\s*\w*$", cur):
        items = [{"t": n, "k": "attr"} for n in _fallback_attrs() if n.lower().startswith(prefix.lower())]
    return {"items": items, "sig": sig, "engine": "jedi"}


def warm_jedi():
    try:
        j = jedi_mod()
        if j:
            with _jedi["lock"]:
                j.Script(PREAMBLE + "np.").complete(PREAMBLE.count("\n") + 1, 3)
                j.Script(PREAMBLE + "np.linalg.norm(").get_signatures(PREAMBLE.count("\n") + 1, 15)
    except Exception:
        pass


def read_progress():
    try:
        with open(PROGRESS, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def write_progress(obj):
    os.makedirs(DATA_DIR, exist_ok=True)
    tmp = PROGRESS + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, PROGRESS)


TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".json": "application/json", ".svg": "image/svg+xml",
         ".png": "image/png", ".ico": "image/x-icon"}


class H(BaseHTTPRequestHandler):
    server_version = "ForwardPass/1"

    def log_message(self, fmt, *args):
        if "/api/" in (args[0] if args else ""):
            sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n).decode("utf-8") or "{}") if n else {}

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/content":
            c = content()
            if not c["data"]["items"]:
                return self._send(200, {"tracks": c["data"].get("tracks", []), "items": [],
                                        "warning": "content/all.json is missing. Run: python tools/build.py --all --write"})
            return self._send(200, c["data"])
        if path == "/api/progress":
            return self._send(200, read_progress())
        if path == "/api/health":
            return self._send(200, {"ok": True, "grader": bool(CLAUDE), "model": GRADER_MODEL, "complete": bool(jedi_mod())})
        if path in ("/", ""):
            path = "/index.html"
        f = os.path.normpath(os.path.join(WEB, path.lstrip("/")))
        if not f.startswith(WEB) or not os.path.isfile(f):
            return self._send(404, {"error": "not found"})
        with open(f, "rb") as fh:
            return self._send(200, fh.read(), TYPES.get(os.path.splitext(f)[1], "application/octet-stream"))

    def do_PUT(self):
        if urlparse(self.path).path == "/api/progress":
            write_progress(self._body())
            return self._send(200, {"ok": True})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        b = self._body()
        item = content()["by_id"].get(b.get("id"))
        if path == "/api/complete":
            return self._send(200, complete(item, b.get("code", ""), int(b.get("line", 1)), int(b.get("col", 0)), b.get("want", "both")))
        if path == "/api/ask":
            if not item:
                return self._send(404, {"error": f"unknown item {b.get('id')}"})
            q = (b.get("question") or "").strip()
            if not q:
                return self._send(400, {"error": "Type or say a question first."})
            return self._send(200, ask(item, q, b.get("history"), b.get("work")))
        if path in ("/api/run", "/api/grade", "/api/explain") and not item:
            return self._send(404, {"error": f"unknown item {b.get('id')}"})
        if path == "/api/run":
            if item.get("type") != "code":
                return self._send(400, {"error": "not a code item"})
            return self._send(200, run_tests(item, b.get("code", ""), "submit" if b.get("mode") == "submit" else "run"))
        if path == "/api/grade":
            ans = (b.get("answer") or "").strip()
            if not ans:
                return self._send(400, {"error": "Say or type an answer first."})
            return self._send(200, grade(item, ans))
        if path == "/api/explain":
            return self._send(200, explain(item, b.get("code", ""), b.get("result", {})))
        self._send(404, {"error": "not found"})


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    threading.Thread(target=warm_jedi, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    print(f"Forward Pass on http://127.0.0.1:{PORT}  (grader: {'claude ' + GRADER_MODEL if CLAUDE else 'off'})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
