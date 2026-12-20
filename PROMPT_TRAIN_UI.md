# Prompt: Add in-app "Train Model" UI with background generation + training

Copy everything below into a coding agent working in this repository.

---

Implement an in-app **Train Model** screen for the Retinal Intelligence Streamlit app. Keep it SIMPLE: in-memory background thread, two progress callbacks, live progress fragments. No subprocesses, no status JSON files, no lock files, no heartbeats, no cancel button, no dataset upload, no new dependencies.

## Context

- Project root: `/home/naviax/Work/RetinalIntelligence`
- Environment: `uv` with Python 3.11 (`.venv`, `uv.lock`, `pyproject.toml`). Run everything with `uv run ...`. Do not use system Python or pip.
- Stack: Streamlit 1.51.0, torch 2.8.0+cpu, torchvision, numpy, pandas, pillow, matplotlib.
- Existing files:
  - `app.py` — Streamlit UI. `VIEWS = ["Dashboard", "Retinal Analysis", "Explainable AI", "Model Evaluation"]`; dispatch at the bottom via `[dashboard, analysis, explain, evaluation][VIEWS.index(view)]()`. `go()` navigates to `VIEWS[1]`. `st.cache_resource` model cache keyed on checkpoint bytes; `assets()` reads `models/retina.pt` + `reports/metrics.json` each rerun. `train_hint()` currently shows a `python train.py` code block.
  - `train.py` — `run(epochs, dataset)` reads `data/labels.csv` + images, splits 70/15/15 by patient, trains frozen MobileNetV2 head, writes `models/retina.pt` and `reports/metrics.json` atomically at the end. CLI: `uv run python train.py --dataset "..." --epochs 80`.
  - `model.py` — `ROOT`, `LABELS`, `CHECKPOINT`, `REPORT`, `load_model`, `predict`, `gradcam`, `digest`, `read_report`.
  - `samples/make_demo_data.py` — CLI generator (120 synthetic images, 60 patients) with `main()` and argparse; writes `data/images/*.jpg`, `data/labels.csv`, `data/DEMO_DATA.txt`; refuses overwrite without `--force`.
  - `tests/test_demo.py` — unittest suite using `AppTest`, temp dirs and patched `ROOT`/`CHECKPOINT`/`REPORT`.
- Current state: `data/` has the synthetic demo dataset; `models/retina.pt` + `reports/metrics.json` exist (88.89% exact match). **Back these two files up before any manual retraining test and restore them or retrain to the same state afterward.**
- `.streamlit/config.toml` sets `fileWatcherType = "none"`; restart Streamlit after editing `app.py`.

## User experience

Sidebar gains a 5th view, `"Train Model"`, last in `VIEWS` (existing `VIEWS[1]` must stay `"Retinal Analysis"`). Switch the bottom dispatch to a name-keyed dict.

Train page, top to bottom:

1. **Dataset panel**
   - If `data/labels.csv` missing: info message "No dataset yet. Generate the synthetic demo dataset to begin."
   - Else read CSV with `csv.DictReader` and show: image count, unique patient count, per-label counts (`cataract`, `diabetic_retinopathy`, `glaucoma`, `normal`), and whether it is synthetic demo data (`data/DEMO_DATA.txt` exists) or local data.
   - Show up to 8 sample images in a 4-column grid with caption = filename + active labels. Open files from `data/` with PIL, thumbnail to ~220 px.
   - Keep this lightweight: do NOT call `train.read_data` on every rerun (it decodes every image). Validation happens in the training worker.

2. **Controls**
   - No data: primary button **Generate demo data & train** (runs generate then train), secondary button **Generate demo data only**.
   - Data exists: text input **Dataset name** (default `"Synthetic demo (software test only)"` if demo marker exists, else `"Local retinal dataset"`), number input **Epochs** (1–200, default 80 if demo else 4), primary button **Start training**.
   - Data exists: secondary button **Regenerate demo data**, enabled only when a checkbox "Replace existing data" is ticked. If existing data is NOT synthetic demo, make the checkbox label explicit that it deletes the current dataset.
   - Disable all start/generate buttons while a job is running.
   - Caption: a successful run replaces `models/retina.pt` and `reports/metrics.json`; the current model stays active until then.

3. **Live progress card** — `@st.fragment(run_every="1s")`
   - idle: caption "No job running."
   - running: `st.progress(min(1.0, current / max(1, total)), text=message)`, elapsed time from `started_at`, and an expander with the last ~10 log lines.
   - done: `st.success(message)`, buttons **Open Dashboard** and **Analyze an image** (both `on_click=navigate`), log expander.
   - error: `st.error(error)` plus log expander.

4. **Sidebar live status** — a `@st.fragment(run_every="1s")` rendered inside `with st.sidebar:` on every view.
   - Hide when idle.
   - While running: one-line caption, e.g. `Generating data… 48 / 120` or `Training… epoch 34 / 80`.
   - When a job transitions to `done` or `error`, trigger exactly one full `st.rerun()` so the current page (Dashboard, Analysis, etc.) refreshes and picks up the new model/report. Guard with `st.session_state` storing the last handled `(job_id, phase)` so it never loops. This sidebar block is the only place that does the completion rerun.

5. **Dashboard**
   - Update `train_hint()` to replace the bare `python train.py` code block with a short sentence and an **Open Train Model** button (`on_click=navigate, args=("Train Model",)`), keeping the CLI hint as secondary text if desired. Do not change existing button order in the Retinal Analysis view (tests rely on it).

## Implementation

### 1. `samples/make_demo_data.py`
- Extract the body of `main()` into `def generate(force=False, progress=None, data_dir=DATA)`:
  - Raises `ValueError`/`RuntimeError` instead of `SystemExit( ... )` for the overwrite guard.
  - Calls `progress(done, total)` after each saved image.
  - Returns `(image_count, patient_count)`.
- `main()` parses args and calls `generate(force=args.force)`. CLI behavior unchanged.
- Add `samples/__init__.py` only if `from samples.make_demo_data import generate` fails without it.

### 2. `train.py`
- Add optional `progress=None` to `run(epochs, dataset, progress=None)`.
- After computing validation loss each epoch, call `progress(epoch + 1, epochs, val)` when provided.
- No other behavior change; CLI unchanged; existing tests must pass.

### 3. New `job.py` (~70 lines)
- Module-level singleton `job = Job()`.
- `Job` holds `threading.Lock`, one daemon `threading.Thread`, and a state dict:
  `running` (bool), `phase` (`idle|generating|training|done|error`), `current` (int), `total` (int), `message` (str), `log` (list[str], cap ~200), `error` (str|None), `job_id` (incrementing int), `started_at` (float|None), `finished_at` (float|None).
- `start(kind, *, epochs=80, dataset="", force=False)` where `kind` is `"generate"`, `"train"`, or `"generate+train"`:
  - Under the lock: if already running, return `False`. Set running True, phase, job_id, timestamps, reset log/error/current/total, then start the thread. Return `True`.
- Worker function inside the thread (never calls `st.*`):
  - `generate` phase: update phase/total=120/message, call `generate(force=force, progress=cb)`; cb updates `current`, `total`, `message=f"Generating image {done} / {total}"`, appends a log line every ~10 images.
  - `train` phase: update phase/total=epochs/current=0/`message="Loading data and starting…"`; call `train.run(epochs, dataset, progress=cb)`; cb sets `current=epoch`, `total=epochs`, `message=f"Epoch {epoch} / {epochs} — validation loss {val:.5f}"`, appends to log.
  - `"generate+train"` runs generate then train.
  - On success: phase `"done"`, current=total, message summary (e.g. `"Training complete — model and report saved."`), append log, finished_at, running=False.
  - On any exception: phase `"error"`, error=str(exc), message `"Failed"`, append log, finished_at, running=False.
  - Use `try/finally` so running is always cleared.
- `snapshot()` returns a copy (including copied log list) under the lock.
- `reset()` clears state to idle (for tests).

### 4. `app.py`
- Import `job` and `generate` (or call via job only).
- Add `"Train Model"` to `VIEWS`; dispatch with a dict `{name: fn}`.
- Add `train_model()` function implementing the page described above.
- Start buttons call `job.start(...)`; on `False`, show `st.warning("A job is already running.")`.
- Defaults: combined/regenerate use `force=True` only after the UI guard/checkbox; `generate+train` on empty data uses `force=True`.
- Sidebar fragment defined once and called inside `with st.sidebar:`.
- When training completes, do not manually reload the model: the next full rerun calls `assets()`, which already detects the new checkpoint hash, reloads, clears stale scores, and validates the new report.

## Guardrails

- One job at a time; buttons disabled while `snapshot()["running"]`.
- No overwrite without explicit UI confirmation when `data/` exists.
- Errors are shown in the card and sidebar; existing model/report remain untouched on failure because `train.run` writes artifacts only at the end.
- Navigation and browser refresh must not stop the job (module-level singleton in the single local Streamlit process).
- Do not add dependencies. Do not switch to subprocess/status files. Do not touch existing analysis/explain/evaluation logic.

## Tests

Add to `tests/test_demo.py` (call `job.reset()` in setUp/tearDown):

1. `test_job_lifecycle`: start a fake target that updates progress; wait for completion; assert snapshot goes running → done, progress values/log updated, `start()` returns False while running.
2. `test_job_error`: fake target raises; assert phase `error`, message captured, running False, a subsequent `start()` works.
3. Extend the isolated training test (or add one) to pass a `progress` callback to `train.run` and assert it was called with `(1, 1, float)`.
4. AppTest: navigate to `"Train Model"`; page renders without exception; with fake running job state the start buttons are disabled; after forcing a done state the success message/buttons appear; existing views still render while a fake job is "running".
5. Generator: run `generate(force=True, progress=cb, data_dir=temp_dir)` in a temp directory (small or normal size) and assert progress reaches `(total, total)` and files/CSV exist; assert overwrite raises without `force`.

## Verification (do all)

1. `uv run python -m unittest discover -s tests` — all tests pass.
2. Start the app with `uv run streamlit run app.py` (restart if already running because file watching is off).
3. Back up `models/retina.pt` and `reports/metrics.json` first. Run the real UI flow: Train Model → Generate demo data & train (80 epochs, ~5–10 min) → navigate to Dashboard and Retinal Analysis mid-run → confirm sidebar shows live epoch progress and the old model still analyzes → return to Train Model → completion banner → Dashboard shows new run/model ready → Model Evaluation shows the matching report → Analysis + Grad-CAM work on a sample image (e.g. `data/images/P008_left.jpg` → Cataract + Glaucoma).
4. Refresh the browser mid-run and confirm progress resumes in the sidebar.
5. Confirm the final artifacts are the 80-epoch run (88.89% exact match) or restore the backups.

## Definition of done

- Train page can generate the synthetic dataset, preview it, start generation/training in the background, show live progress in the page and sidebar, and let the user navigate freely while it runs.
- On completion the new model and report load automatically with no restart.
- Failures show a clear error and leave the old model intact.
- Only files changed: `job.py` (new), `app.py`, `train.py`, `samples/make_demo_data.py`, `tests/test_demo.py` (plus optional `samples/__init__.py`). No dependency changes.
