"""Validate content source files and build content/all.json.

Usage:
  python tools/build.py content_src/transformers.py      # validate one or more files, no write
  python tools/build.py --all --write                    # validate everything and write content/all.json

Each content_src/*.py file defines ITEMS = [dict, ...] (see CONTENT_SPEC.md).
Every code item's `solution` must pass all of its tests in the real runner.
Exit code 1 if any error.
"""
import sys, os, json, runpy, subprocess, glob, re
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from tracks import TRACKS, TRACK_IDS, TYPES, DIFFICULTIES  # noqa: E402

RUNNER = os.path.join(ROOT, "runner.py")
MARK = "@@FORWARD_PASS_RESULT@@"
ID_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


def run_code(code, setup, tests, timeout=60):
    job = json.dumps({"code": code, "setup": setup, "tests": tests})
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    vendor = os.path.join(ROOT, "vendor")
    env["PYTHONPATH"] = vendor + os.pathsep + env.get("PYTHONPATH", "")
    try:
        p = subprocess.run([sys.executable, RUNNER], input=job, capture_output=True, text=True,
                           timeout=timeout, encoding="utf-8", env=env)
    except subprocess.TimeoutExpired:
        return {"timeout": True}
    out = p.stdout
    if MARK not in out:
        return {"crash": (p.stderr or out)[-2000:]}
    return json.loads(out.split(MARK, 1)[1].strip().splitlines()[0])


def check_item(it, where):
    errs, warns = [], []
    def need(k, typ=str):
        if k not in it or it[k] in (None, "", []):
            errs.append(f"{where}: missing '{k}'")
            return False
        if typ and not isinstance(it[k], typ):
            errs.append(f"{where}: '{k}' should be {typ.__name__}")
            return False
        return True
    for k in ("id", "type", "track", "concept", "title", "difficulty", "prompt", "answer"):
        need(k)
    if errs:
        return errs, warns
    if not ID_RE.match(it["id"]):
        errs.append(f"{where}: id must be kebab-case: {it['id']}")
    if it["type"] not in TYPES:
        errs.append(f"{where}: bad type {it['type']}")
    if it["track"] not in TRACK_IDS:
        errs.append(f"{where}: bad track {it['track']}")
    if it["difficulty"] not in DIFFICULTIES:
        errs.append(f"{where}: bad difficulty {it['difficulty']}")
    if "priority" in it and it["priority"] not in (1, 2, 3):
        errs.append(f"{where}: priority must be 1, 2 or 3")
    for l in it.get("links", []) or []:
        if not (isinstance(l, dict) and l.get("label") and str(l.get("url", "")).startswith("https://")):
            errs.append(f"{where}: links need {{label, url(https)}}")
    t = it["type"]
    if t in ("recall", "math", "intuition"):
        if need("key_points", list) and not (2 <= len(it["key_points"]) <= 8):
            warns.append(f"{where}: key_points should have 3-6 entries")
    if t == "puzzle":
        if "final_answer" not in it:
            errs.append(f"{where}: puzzle needs final_answer")
    if t == "code":
        for k in ("starter", "solution"):
            need(k)
        if need("tests", list):
            for j, tc in enumerate(it["tests"]):
                if "call" not in tc or not ("expect" in tc or "check" in tc):
                    errs.append(f"{where}: test {j} needs call + expect|check")
            vis = [tc for tc in it["tests"] if not tc.get("hidden")]
            if not vis:
                errs.append(f"{where}: needs at least one visible test")
            if len(it["tests"]) < 3:
                warns.append(f"{where}: fewer than 3 tests")
    return errs, warns


def run_item(it, where):
    errs, warns = [], []
    r = run_code(it["solution"], it.get("setup"), it["tests"], timeout=it.get("timeout", 60))
    if r.get("timeout"):
        return [f"{where}: solution TIMED OUT"], warns
    if r.get("crash"):
        return [f"{where}: runner crashed: {r['crash']}"], warns
    if r.get("compile_error"):
        return [f"{where}: solution failed to load:\n{r['compile_error']}"], warns
    for res in r["results"]:
        if not res["ok"]:
            errs.append(f"{where}: solution FAILS test {res['i']} `{res['call']}`\n   got={res.get('got')} expected={res.get('expected')} {res.get('error','')}")
    s = run_code(it["starter"], it.get("setup"), it["tests"], timeout=20)
    if not s.get("timeout") and not s.get("crash") and not s.get("compile_error"):
        if s["results"] and all(x["ok"] for x in s["results"]):
            warns.append(f"{where}: starter already passes every test")
    return errs, warns


def load(path):
    ns = runpy.run_path(path)
    items = ns.get("ITEMS")
    if not isinstance(items, list):
        raise SystemExit(f"{path}: must define ITEMS = [...]")
    return items


def main(argv):
    write = "--write" in argv
    files = [a for a in argv if a.endswith(".py")]
    if "--all" in argv or not files:
        files = sorted(f for f in glob.glob(os.path.join(ROOT, "content_src", "*.py"))
                       if not os.path.basename(f).startswith("_"))
    all_items, errs, warns = [], [], []
    for f in files:
        try:
            items = load(f)
        except SystemExit:
            raise
        except Exception as e:
            errs.append(f"{os.path.basename(f)}: failed to import: {e!r}")
            continue
        for k, it in enumerate(items):
            where = f"{os.path.basename(f)}#{k} {it.get('id', '?')}"
            e, w = check_item(it, where)
            errs += e
            warns += w
            it["_where"] = where
        all_items += items
    seen = {}
    for it in all_items:
        if it.get("id") in seen:
            errs.append(f"duplicate id {it['id']} ({seen[it['id']]} and {it['_where']})")
        seen[it.get("id")] = it["_where"]
    code_items = [it for it in all_items if it.get("type") == "code" and "solution" in it and "tests" in it]
    with ThreadPoolExecutor(max_workers=8) as ex:
        for e, w in ex.map(lambda it: run_item(it, it["_where"]), code_items):
            errs += e
            warns += w
    by_track = {}
    for it in all_items:
        by_track.setdefault(it.get("track"), {}).setdefault(it.get("type"), 0)
        by_track[it.get("track")][it.get("type")] += 1
    for w in warns:
        print("WARN ", w)
    for e in errs:
        print("ERROR", e)
    print(f"\n{len(all_items)} items, {len(code_items)} code items checked, {len(errs)} errors, {len(warns)} warnings")
    for tr, d in sorted(by_track.items(), key=lambda kv: str(kv[0])):
        print(f"  {tr}: " + ", ".join(f"{k} {v}" for k, v in sorted(d.items())))
    if write:
        if errs:
            print("Not writing: fix errors first (or drop failing items).")
            return 1
        for it in all_items:
            it.pop("_where", None)
        os.makedirs(os.path.join(ROOT, "content"), exist_ok=True)
        with open(os.path.join(ROOT, "content", "all.json"), "w", encoding="utf-8") as fh:
            json.dump({"tracks": TRACKS, "items": all_items}, fh, ensure_ascii=False)
        print("wrote content/all.json")
    return 1 if errs else 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    sys.exit(main(sys.argv[1:]))
