# Retinal Intelligence

**Academic demonstration only. Not for clinical diagnosis.**

This student project takes inspiration from *Beyond One Dataset: Evaluating Explainable AI for Multi-Disease Retinal Diagnosis*. It uses one MobileNetV2 and standard Grad-CAM. The XDR-Net ensemble, Grad-CAM++, Patch-MIL, external validation and expert review are outside its scope. No paper results are claimed.

## Start on your computer

Extract the ZIP first. In the folder containing app.py, install uv once, then sync and run. No system Python is required: uv provisions Python 3.11 from `.python-version` and installs the exact versions in `uv.lock`. Installation needs internet access or a prepared package cache.

```sh
# Linux / macOS
curl -LsSf https://astral.sh/uv/install.sh | sh
# Windows PowerShell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

uv sync
uv run streamlit run app.py
```

Or run `./bootstrap.sh` (Linux/macOS) or `.\bootstrap.ps1` (Windows) to install uv, sync and launch in one command. See SETUP.md for the full walkthrough.

Open the local address printed in the terminal, usually http://127.0.0.1:8501. Keep the terminal open. Press Ctrl+C to stop. Later `sh run.sh` on Linux or run.bat on Windows runs the same `uv run streamlit run app.py`. Keep the hidden .streamlit folder with the code for local binding, disabled telemetry and the light theme.

## One-minute demo

1. Check Dashboard for the model, sample and test report status.
2. Click **Start analysis**, then **Use test pattern**. The geometric sample is generated locally for preview only. See samples/README.md. Click **Reset**.
3. Upload a de-identified, permitted JPEG or PNG. The app keeps it in session memory. It checks readability, size and format but cannot verify image content.
4. Without weights, show the disabled Analyze button and the guidance on both remaining views. With a trained model, click **Analyze**, then **Explain scores**. Switch classes and compare the heatmap with the resized original. A flat map has no usable signal.
5. With a matching report, open **Model Evaluation** and change the confusion matrix label. Return to Retinal Analysis and reset.

## Add real results

Copy a trusted **models/retina.pt** produced by this project's train.py into the project, creating the directory if needed. Refresh the page. No dataset is needed for inference. Add the same run's **reports/metrics.json** for evaluation. A run ID and checkpoint hash guard against stale reports. Only use artifacts from a trusted source. File validation cannot establish that training labels or reported results are genuine.

Each image is converted to RGB, resized to 224 × 224 and ImageNet-normalized. Each sigmoid score has an independent 0.50 cutoff. Disease selections suppress Normal. With no selected disease, Normal must still pass its own cutoff or the result is Inconclusive. Scores are uncalibrated and may total over 100%. Exact match requires all four decisions to be correct. Undefined ratios display as unavailable.

## Synthetic demo data (no download)

For a software-only demo, `samples/make_demo_data.py` draws 120 fundus-like images for 60 patients and writes `data/labels.csv`. Every image is procedural: no photograph or patient data is used. Training on it exercises every screen, but the scores and heatmaps are not medically meaningful.

```sh
uv run python samples/make_demo_data.py
uv run python train.py --dataset "Synthetic demo (software test only)" --epochs 80
```

The generator refuses to overwrite existing data unless `--force` is passed. Replace it with real, permitted, de-identified data before drawing any conclusions.

## Optional training

Use only permitted, de-identified photographs with verified image-level labels. Copy data/labels.example.csv to data/labels.csv and replace the illustrative rows. Paths are relative to data/. For example, images/left.jpg means data/images/left.jpg.

```csv
image,patient_id,cataract,diabetic_retinopathy,glaucoma,normal
images/left.jpg,P001,1,0,1,0
images/right.png,P001,0,0,0,1
```

Keep the same pseudonym for both eyes. Verify each eye separately. Never copy patient-level diagnoses to both eyes by default. Enter 0 or 1 for every field. Use Normal only for a verified normal image. Exclude uncertain, all-zero or out-of-scope cases. Check for re-encoded duplicates manually. The script rejects repeated decoded pixels.

Run `uv run python train.py` separately. The first training run downloads the ImageNet backbone through torchvision. For offline training, pre-cache it on a connected machine with the same versions using `uv run python -c "from torchvision.models import MobileNet_V2_Weights as W; W.DEFAULT.get_state_dict(progress=True, check_hash=True)"`. Copy the torch hub checkpoints folder to the same cache location on the training machine. Locate the hub with `uv run python -c "import torch; print(torch.hub.get_dir())"`. The app never requests these weights.

The default is four epochs. To name the dataset and adjust duration, use `uv run python train.py --dataset "Course subset" --epochs 6`. A seeded split aims for 70/15/15 by patient. Image counts can differ. Seven distinct patients are the minimum for this script, and training needs both positive and negative examples for every label. Small samples cannot establish reliability. Review printed counts and test support.

Only training images get random flips. The backbone stays frozen while the head learns with BCEWithLogitsLoss. The lowest validation loss selects the checkpoint. One held-out test pass produces the report. A successful run replaces both output files, so back up earlier runs first.

## Tests and troubleshooting

Run `uv run python -m unittest discover -s tests`. Temporary synthetic fixtures exercise the software offline, including a one-epoch test with a random frozen backbone. These fixtures never become app assets.

- **Import failure** — Run `uv sync`, confirm `uv run python --version` reports 3.11, and prefix every command with `uv run`.
- **Page unavailable** — Use the URL printed in the terminal. Streamlit tries another port if the default is busy.
- **Image refused** — Use a still JPEG or PNG up to 10 MiB and 20 megapixels. For CSV errors check the indicated row.
- **Missing scores or report** — Check names and paths, refresh, then confirm both files came from the same run. A preview pattern never enables Analyze.
