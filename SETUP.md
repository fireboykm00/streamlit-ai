# New machine setup — uv end to end

The app is CPU-only. The first sync needs internet (uv downloads Python 3.11 if
the machine has no suitable Python, plus the locked packages) and about 2 GB of
disk. No system Python, GPU, database, admin rights or account is required.

## 0. Copy the project

Copy the whole `RetinalIntelligence` folder, **except** `.venv` and
`__pycache__` (never copy a venv between machines).

If `models/retina.pt` and `reports/metrics.json` came along, skip step 3 — the
app is already unlocked. Otherwise continue.

## 1. Install uv (once)

**Linux / macOS**

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows PowerShell**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

If `uv` is not found afterwards, open a new terminal or run:

```sh
export PATH="$HOME/.local/bin:$PATH"
```

Or skip this step entirely: `./bootstrap.sh` (Linux/macOS) or
`.\bootstrap.ps1` (Windows) installs uv, runs `uv sync` and starts the app in
one command. Add `--setup-only` / `-SetupOnly` to stop after setup.

## 2. Sync the locked environment

```sh
cd path/to/RetinalIntelligence
uv sync
```

What `uv sync` does:

- Reads `.python-version` (3.11) and downloads CPython 3.11 into uv's own cache
  if needed. The machine's system Python is ignored.
- Creates `.venv` from `uv.lock`, so every machine gets identical versions.
- Installs `torch 2.8.0+cpu` from the PyTorch CPU index on Linux/Windows, and
  plain `torch 2.8.0` on macOS.

Verify:

```sh
uv run python -c "import torch, streamlit; print(torch.__version__, streamlit.__version__)"
```

Expected: `2.8.0+cpu 1.51.0` (no `+cpu` suffix on macOS).

Do not activate `.venv` manually. Prefix commands with `uv run` (step 6).

## 3. Prepare the synthetic demo

For the simplest setup, go to step 4 and select **Train Model** in the sidebar.
Choose **Generate demo data & train** if you have no dataset, or **Start training**
if the synthetic images are already there. Skip training if Dashboard says **Ready**.
See the [step-by-step user guide](README.md) for the complete workflow.

If you prefer the command line, run these commands on a fresh checkout.

```sh
uv run python samples/make_demo_data.py
uv run python train.py --dataset "Synthetic demo (software test only)" --epochs 80
```

This draws 120 synthetic fundus images for 60 patients, then trains the
classifier head on CPU. The duration depends on CPU speed and system load. The first run downloads
the MobileNetV2 backbone (~14 MB).

Expected output ends with:

```
Images: {'train': 84, 'validation': 18, 'test': 18}
...
Saved models/retina.pt and reports/metrics.json for run <id>
```

Check the artifacts exist:

```sh
ls -lh models/retina.pt reports/metrics.json
```

With real, permitted, de-identified data, skip the generator and build
`data/labels.csv` plus `data/images/` instead (see README).

## 4. Start the app

```sh
uv run streamlit run app.py
```

Open **http://127.0.0.1:8501**. Keep the terminal open; `Ctrl+C` stops it.
`sh run.sh` (Linux/macOS) and `run.bat` (Windows) run the same
`uv run streamlit run app.py`.

## 5. See everything in the UI

### Dashboard
Should show **Model: Ready**, **Evaluation report: Matching report**, the
dataset name, and split counts **84 / 18 / 18**. If it says
"Missing models/retina.pt", step 3 did not finish or you are in the wrong
folder.

### Retinal Analysis
1. Click **Start analysis** (or the sidebar item).
2. Click **Use test pattern** — the geometric pattern appears, but **Analyze
   stays disabled** on purpose. Click **Reset**.
3. Drag `data/images/P004_left.jpg` into the uploader and click **Analyze**.
   Expected: **Normal 54%**, Glaucoma 40%, selected **Normal**.
4. Click **Reset**, then try these one at a time:

   | Image | Expected selection |
   |---|---|
   | `data/images/P002_left.jpg` | Cataract (98%) |
   | `data/images/P005_left.jpg` | Diabetic Retinopathy (98%) |
   | `data/images/P001_left.jpg` | Glaucoma (86%) |
   | `data/images/P008_left.jpg` | Cataract + Glaucoma (multi-label; Normal suppressed) |

5. Scores are uncalibrated and can total over 100%. Any disease at or above
   50% suppresses Normal. If nothing passes, the result is **Inconclusive**.

### Explainable AI
Click **Explain scores** after an analysis. Pick a target class in the
dropdown. Left is the 224×224 model input, right is the Grad-CAM heatmap.
Warmer areas influenced that class score; a flat map means no usable signal.
Try Cataract on `P002_left.jpg` and Glaucoma on `P001_left.jpg`.

### Model Evaluation
Sidebar → **Model Evaluation**. Expect **18 test images**, **88.89% exact
match**, the per-label precision/recall/F1/support table, and a confusion
matrix dropdown. Exact match means all four decisions were correct.

### Reset / new session
**Reset** clears the current photo and scores. Refreshing the browser starts a
new session. Uploaded photos stay in memory. Training data is stored on disk.

## 6. Day-to-day uv commands

| Task | Command |
|---|---|
| Run the app | `uv run streamlit run app.py` |
| Run any Python script | `uv run python <script.py>` |
| Generate demo data | `uv run python samples/make_demo_data.py` |
| Train | `uv run python train.py --dataset "..." --epochs 80` |
| Run tests | `uv run python -m unittest discover -s tests` |
| Check Python version | `uv run python --version` |
| List installed packages | `uv pip list` |
| Refresh the environment | `uv sync` |
| Add / remove a dependency | `uv add <pkg>` / `uv remove <pkg>` (or edit `pyproject.toml`, then `uv lock`) |
| Upgrade locked versions | `uv lock --upgrade` (review the diff; pins are deliberate) |

`pyproject.toml` and `uv.lock` are the source of truth. `requirements.txt` is
kept only as a legacy pip fallback for machines without uv; the documented
workflow never needs it.

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `uv: command not found` | Open a new terminal or `export PATH="$HOME/.local/bin:$PATH"` |
| `bootstrap.ps1` blocked by policy | `powershell -ExecutionPolicy Bypass -File .\bootstrap.ps1` |
| `uv sync` cannot download Python | Check internet, then `uv python install 3.11` and retry |
| Wrong Python in `.venv` | `uv python pin 3.11`, then `uv sync --reinstall` |
| `Missing models/retina.pt` | Open **Train Model** and follow the prompts |
| `Invalid models/retina.pt` | File is corrupt or from another project; retrain |
| Report rejected | `metrics.json` and `retina.pt` must come from the same run |
| Port 8501 busy | Use the URL Streamlit prints (usually 8502) or `uv run streamlit run app.py --server.port 8502` |
| Image refused | JPEG/PNG, ≤ 10 MiB, ≤ 20 megapixels, not animated |
| CSV row error | Exact header, 0/1 labels, relative paths inside `data/` |
| Page shows old model | Refresh; the app keys its cache on the checkpoint hash |
| `run.sh` exits | Install uv or use `./bootstrap.sh` |

## 8. Two-minute demo script

1. Dashboard: "Ready, matching report, 88.89% exact match."
2. Analyze `P004_left.jpg`: Normal.
3. Analyze `P002_left.jpg`: Cataract.
4. Explain scores: heatmap over the hazy lens region.
5. Analyze `P008_left.jpg`: Cataract + Glaucoma, Normal suppressed.
6. Model Evaluation: per-label metrics and confusion matrices.
7. Close with the caveat: synthetic data, software demonstration only, not a
   clinical device.
