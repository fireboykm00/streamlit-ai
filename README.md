# Retinal Intelligence

Explore a retinal image, inspect four model scores, and compare a Grad-CAM heatmap with the original. This local CPU app is an **academic demonstration only. Do not use it for diagnosis.**

**For the fastest demo**, use the demo ZIP. It includes synthetic images, a trained demo model and its matching report. A fresh Git checkout contains the code and the data generator. Both use the same setup command.

## Run the notebook or open the report

1. Open [Retinal_Intelligence.ipynb](Retinal_Intelligence.ipynb) in Jupyter or [open it in Colab](https://colab.research.google.com/github/fireboykm00/streamlit-ai/blob/main/Retinal_Intelligence.ipynb). If Colab cannot access the repository, upload the notebook file directly.
2. Choose **Run All** in Jupyter or **Runtime → Run all** in Colab. No Streamlit server is needed. Use the default 80 epochs for the experiment. The notebook uses cached ImageNet weights when available. A new runtime needs internet to fetch the MobileNetV2 weights. You can read the saved outputs without running any code.
3. Inspect the sample labels, patient split, loss curves, confusion matrices and Grad-CAM. Each run creates its own folder in `retinal_runs/`. Save `model.zip` and `overleaf.zip` before closing a temporary session. The model ZIP contains the Streamlit checkpoint and matching report.
4. For the completed report, use [overleaf.zip](overleaf.zip) directly. In Overleaf choose **New Project → Upload Project**, select the ZIP and compile `main.tex` with pdfLaTeX. To edit locally, open [overleaf/main.tex](overleaf/main.tex) alongside its figures.

The saved notebook run matched all four labels on **16 of 18 synthetic test images**. It caches the frozen backbone outputs for the original and mirrored views. The app trains directly from images, so scores can vary between runs.

## 1. Install and open the app

1. Extract the ZIP or copy the project to your computer. Keep the hidden `.streamlit` folder.
2. Open the folder containing `app.py`. On Windows, right-click inside the folder and choose **Open in Terminal**. On Linux or macOS, open a terminal in that folder.
3. Connect to the internet and run the command for your system. The setup script installs uv if needed, prepares Python 3.11, installs the locked packages and starts Streamlit. Allow around 2 GB of free space. A CPU is enough.

| System | First launch | Later launches |
| --- | --- | --- |
| Windows PowerShell | `.\bootstrap.ps1` | Double-click `run.bat` |
| Linux or macOS | `sh bootstrap.sh` | `sh run.sh` |

4. Open the address printed in the terminal, usually [http://127.0.0.1:8501](http://127.0.0.1:8501). Keep the terminal open while using the app.
5. Look at **Dashboard**. If **Model** says **Ready**, skip to [step 3](#3-analyze-a-sample-image). If it says **Missing**, follow step 2.

If PowerShell blocks the script, see [setup and troubleshooting](SETUP.md). If you already have uv, you can also run `uv sync` followed by `uv run streamlit run app.py`.

## 2. Prepare a model if needed

Choose **Train Model** in the sidebar. The page shows the available actions for your data.

| What you see | What to do |
| --- | --- |
| No dataset yet | Click **Generate demo data & train** to draw 120 images and train for 80 epochs. |
| You want a quick software check | Click **Generate demo data only**. After generation, set **Epochs** to **1** and click **Start training**. Expect different scores from the trained demo. |
| A dataset is already present | Review the counts and **Preview images**. Check **Dataset name**, choose **Epochs** and click **Start training**. An epoch is one pass through the training images. |
| A ready model but no sample images | Click **Generate demo data only**. This keeps the current model. |

The first training run needs internet to download MobileNetV2 weights unless cached. CPU training can take many minutes. Watch the sidebar or open **Recent activity** for details. You can change views and refresh the browser. **Stopping the server ends the job.**

The previous model remains available during training. A successful run replaces `models/retina.pt` and `reports/metrics.json`. Back up both if you need them. When the completion message appears, click **Open Dashboard** and check for **Ready** and **Matching report**.

**Replace dataset** deletes the current `data/images/` folder and `data/labels.csv` when you confirm and click **Regenerate demo data**. To train again on the same images, use **Start training**.

## 3. Analyze a sample image

1. Click **Start analysis** on Dashboard or select **Retinal Analysis** in the sidebar.
2. Under **Open a local photograph**, browse to the project folder, open `data/images` and select `P008_left.jpg`. If this folder is missing, generate demo data in step 2.
3. Click **Analyze**. Review the selected labels and four scores. The bundled model selects **Cataract** and **Glaucoma** for this synthetic example. A new training run may give different scores.
4. To try another image, click **Reset** and choose another JPEG or PNG. Only use permitted, de-identified images.

**Use test pattern** checks the preview without a model. The pattern deliberately leaves **Analyze** disabled. Upload an image to enable it.

## 4. Explore explanations and results

1. After analyzing an image, click **Explain scores**. In **Explainable AI**, choose **Cataract** or another target class. Compare the model input with the Grad-CAM heatmap. Warmer areas influenced the score. A flat map may have no usable signal.
2. Select **Model Evaluation**. Check the test image count and exact-match accuracy. An image counts as correct only when all four decisions match. Choose a class to inspect its confusion matrix.
3. Return to **Retinal Analysis** and click **Reset** to clear the current photograph and scores. When finished, press **Ctrl+C** in the terminal. Use the later-launch command in step 1 next time.

The synthetic demo tests software behavior. Its images, scores and heatmaps cannot establish medical performance. Each class uses a 50% threshold. A selected disease suppresses Normal. If no class qualifies, the result is Inconclusive. Scores are uncalibrated and can sum to more than 100%.

## Use a local dataset

Back up any existing data first. Move the synthetic dataset, including `data/DEMO_DATA.txt`, out of the project before switching to local images. The marker tells the app which defaults to show.

Use only permitted, de-identified photographs with verified image-level labels. Copy data/labels.example.csv to data/labels.csv and replace the illustrative rows. Paths are relative to data/. For example, images/left.jpg means data/images/left.jpg.

```csv
image,patient_id,cataract,diabetic_retinopathy,glaucoma,normal
images/left.jpg,P001,1,0,1,0
images/right.png,P001,0,0,0,1
```

Keep the same pseudonym for both eyes. Verify each eye separately. Never copy patient-level diagnoses to both eyes by default. Enter 0 or 1 for every field. Use Normal only for a verified normal image. Exclude uncertain, all-zero or out-of-scope cases. Check for re-encoded duplicates manually. The script rejects repeated decoded pixels.

Open **Train Model**, check the preview, and click **Start training**. For command-line use, run `uv run python train.py` instead. Run only one training job at a time. The first training run downloads the ImageNet backbone through torchvision. For offline training, pre-cache it on a connected machine with the same versions using `uv run python -c "from torchvision.models import MobileNet_V2_Weights as W; W.DEFAULT.get_state_dict(progress=True, check_hash=True)"`. Copy the torch hub checkpoints folder to the same cache location on the training machine. Locate the hub with `uv run python -c "import torch; print(torch.hub.get_dir())"`. Inference uses the saved checkpoint.

Local training defaults to four epochs. To name the dataset and adjust duration, use `uv run python train.py --dataset "Course subset" --epochs 6`. A seeded split aims for 70/15/15 by patient. Image counts can differ. Seven distinct patients are the minimum for this script, and training needs both positive and negative examples for every label. Small samples cannot establish reliability. Review printed counts and test support.

Only training images get random flips. The backbone stays frozen while the head learns with BCEWithLogitsLoss. The lowest validation loss selects the checkpoint. One held-out test pass produces the report. A successful run replaces both output files, so back up earlier runs first.

## Use an existing model

Copy a trusted checkpoint from this project to `models/retina.pt` and the same run's report to `reports/metrics.json`. Refresh Dashboard. The app checks the run ID and checkpoint hash. Analysis works without the training dataset. Evaluation requires a matching report.

## Project scope

This student project takes inspiration from *Beyond One Dataset: Evaluating Explainable AI for Multi-Disease Retinal Diagnosis*. It uses one MobileNetV2 and standard Grad-CAM. The XDR-Net ensemble, Grad-CAM++, Patch-MIL, external validation and expert review are outside its scope. No paper results are claimed.

## Tests and troubleshooting

Run `uv run python -m unittest discover -s tests`. Temporary synthetic fixtures exercise the software offline, including a one-epoch test with a random frozen backbone. These fixtures never become app assets.

- **Import failure** — Run `uv sync`, confirm `uv run python --version` reports 3.11, and prefix every command with `uv run`.
- **Page unavailable** — Use the URL printed in the terminal. Streamlit tries another port if the default is busy.
- **Image refused** — Use a still JPEG or PNG up to 10 MiB and 20 megapixels. For CSV errors check the indicated row.
- **Missing scores or report** — Check names and paths, refresh, then confirm both files came from the same run. A preview pattern never enables Analyze.
