# Train a retinal demo model in Streamlit

Let a local user prepare synthetic data, train a model and check the results without leaving the app. Preserve the existing theme, patient split, training algorithm, CLI defaults and academic-use warning. Keep the current model available throughout training.

## User flow

- Add **Train Model** last in the sidebar. Route views by name. Link missing-model and missing-report hints to this page. Keep the analysis buttons in their existing order.
- Without `data/labels.csv`, offer **Generate demo data & train** (80 epochs) and **Generate demo data only**. Never force an overwrite on an empty start. Protect a nonempty images folder even when the CSV is missing.
- With labels, identify synthetic data by `data/DEMO_DATA.txt`. Show image, unique patient and per-class counts. Use a streaming CSV read and preview at most eight thumbnails in four columns with filenames and active labels. Keep full validation in the worker.
- Offer **Dataset name**, **Epochs** (1–200) and **Start training**. Default to “Synthetic demo (software test only)” and 80 epochs for demo data, “Local retinal dataset” and 4 epochs otherwise.
- Separate **Regenerate demo data** from training. Identify what will be deleted and require explicit confirmation each time. Disable all launch actions during a job. Explain that successful training replaces `models/retina.pt` and `reports/metrics.json`.
- Show progress, elapsed time and the latest ten log entries. On success, offer **Open Dashboard** and **Analyze an image**. On failure, show the error and allow retry. Display current progress or errors in the sidebar on every view.

## Architecture

Use one process-local Job in `job.py` with a lock, a daemon thread and copied snapshots. Reject overlapping starts. Support generate, train and generate+train. Track job ID, phase, counts, message, timestamps, error and at most 200 log entries. Clear the running flag on every exit. Browser navigation and reloads must leave work running. A server restart ends the job.

Expose `generate(force=False, progress=None, data_dir=DATA)` returning image and patient counts. Report each saved image as `progress(done, total)`. Extend `train.run(epochs, dataset, progress=None)` to report `progress(epoch, epochs, validation_loss)` after each epoch. Keep Streamlit calls out of the worker.

Use one-second Streamlit fragments for page and sidebar updates. Only the sidebar triggers a completion rerun, once per session and terminal job ID/phase. Reuse checkpoint hashing, score invalidation and report matching. No extra dependencies, services, status files, cancellation or dataset upload.

## Verify

1. Run `uv run python -m unittest discover -s tests`. Cover callbacks, overwrite protection, concurrency, failure recovery, disabled controls, completion and existing views.
2. Start or restart with `uv run streamlit run app.py` because file watching is off. Use a temporary project copy with the current model and report backed up and an empty data folder.
3. Generate and train for 80 epochs. Navigate to Dashboard and Retinal Analysis, analyze a sample and refresh mid-run. Confirm live progress resumes.
4. Check automatic completion, Dashboard readiness, matching evaluation and Grad-CAM on P008_left.jpg. Compare against the bundled demo reference of 88.89% exact match. Preserve the original data and artifacts.
