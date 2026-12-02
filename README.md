# Forward Pass

Local, DeepML-style revision app: ML, DL, transformers, LLM pre/post-training, inference, reasoning and agents,
RL, generative models, GNNs, causal inference, time series, probability puzzles, and LeetCode-style DSA.

## Setup
Python 3.10+ with numpy. Optional: the `claude` CLI on PATH (enables grading and the study assistant).
Editor autocomplete and signature help (recommended): `python -m pip install --target vendor jedi==0.19.2`.
Optional, for tinygrad exercises: `python -m pip install --target vendor tinygrad==0.11.0`.

## Run
```
powershell -ExecutionPolicy Bypass -File start.ps1     # rebuilds content if needed, opens the browser
# or
python server.py                                       # http://127.0.0.1:18765  (FP_PORT to change)
```
Use Chrome or Edge (voice dictation uses the Web Speech API). The server binds 127.0.0.1 only because it runs
the code you submit.

## What runs where
- **Code problems**: `runner.py` executes your function against visible tests (Run) or all tests (Submit) in a
  subprocess with real Python + numpy (`vendor/` is added to the path for optional packages). 20 s default limit per run.
- **Recall / math / intuition**: answer by typing or dictation; "Grade with Claude" calls the local `claude` CLI
  (`claude -p`, no tools, no saved session) to score 0-3 against the item's rubric. Model: `FP_GRADER_MODEL`
  (default `sonnet`).
- **Study assistant**: per-item chat with Claude that sees the problem and your current work.
- **Autocomplete**: Jedi on the server completes numpy, builtins and your locals as you type (Ctrl+Space to force)
  and shows the call signature with the current argument highlighted.
- **Progress**: `data/progress.json` (XP, levels, streak, spaced-repetition schedule, drafts, starred playlist).

## Content
- Sources: `content_src/*.py` (each defines `ITEMS`). Spec: `CONTENT_SPEC.md`. Example of every type: `content_src/_example.py`.
- Validate one file: `python tools/build.py content_src/ml.py` (runs every reference solution against its tests).
- Build everything: `python tools/build.py --all --write` -> `content/all.json` (the server reloads it automatically).

## Logging solves on DeepML / LeetCode
There is no public submit API, so nothing is auto-submitted. After an accepted submit, use **copy** and the
problem's link chips to paste the same solution on the original site.
