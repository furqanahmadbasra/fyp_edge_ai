# Audio Pipeline Errors, Reasoning, and Fixes

**Updated:** 2026-10-14  
**Scope:** Findings from the audio pipeline review and the application-code corrections made afterward.  
**Important:** The existing logs, processed metadata, and checkpoint were produced before these code changes. Neither `run_pipeline` nor `train_audio.py` was rerun to avoid repeating the user's long-running jobs. The new code therefore needs a future training/evaluation run before any improvement in model performance can be claimed.

## Main result that prompted the review

The existing test report has 19 patients, and the model predicted **COPD for all 19**. Its Macro-F1 was **0.1724**, with zero sensitivity for Healthy, Pneumonia, and Others. Accuracy was 52.63%, which is the COPD-majority baseline for this small test set—not evidence of useful four-class diagnosis.

The recorded result is from the old run. The corrections below address concrete implementation and data-flow defects, but cannot establish that the revised model performs better without a new, properly controlled evaluation.

## Findings and corrections

| # | Problem | Why it matters | Correction and current status |
|---|---|---|---|
| 1 | **Training counted chunks, but the target metric counted patients.** COPD made up 2,689 of 3,064 training chunks (87.8%), while it represented 45 of 88 training patients (51.1%). | A long recording creates many correlated chunks. If every chunk contributes equally, a patient with more chunks can dominate gradient updates, even when the reported score gives each patient one vote. Patient-based class weights alone do not undo that chunk-count bias. | **Fixed in code:** training weights balance total class contribution and divide each patient's contribution across that patient's chunks. A test checks that patients' total weights do not grow merely because their chunk count grows. |
| 2 | **The old model collapsed to one predicted class.** | The test Macro-F1 of 0.1724 and all-COPD argmax predictions show poor class decisions. AUROC can still look higher because it measures probability ranking, not whether the final predicted class is correct. Nineteen patients—and only one Pneumonia patient—also make test/validation estimates unstable. | **Evidence identified; outcome not yet verified:** use patient-grouped validation/cross-validation during development, report each class's support, recall, confusion matrix, Macro-F1 and a majority baseline. Keep the held-out test set for one final evaluation instead of tuning against it. A fresh run is needed to see whether the code fixes help. |
| 3 | **Evaluation could combine distinct recordings under one recording ID.** | Grouping by patient plus a partial recording identifier can pool separate source WAVs. Their chunk counts can then unintentionally determine how much they affect the patient result. The current metadata review found 173 patient/recording-ID groups with multiple source signatures. | **Fixed in code:** preprocessing records a source WAV identity. Evaluation now averages chunks within channel, channels within source recording, then source recordings within patient. Legacy metadata can derive the source identity from generated chunk filenames. |
| 4 | **Circular audio shifts broke the meaning of `valid_samples`; noise also reached padding.** | A circular shift moves samples from one end to the other. For a partial chunk, the mask still says that the first `valid_samples` are real audio, even though the shift moved samples across that boundary. Noise in padded silence can likewise make padding appear to contain signal. | **Fixed in code:** shift is non-wrapping and limited to the valid prefix; noise is applied only to valid samples; the padded suffix is zeroed after augmentation. Tests cover non-wrapping behavior and preserved padding. |
| 5 | **Temporal BatchNorm mixed padded and valid positions.** | BatchNorm over a time dimension lets padded positions affect statistics used for valid positions. The final masked average cannot undo features already changed by those statistics in earlier layers. | **Mitigated in code:** temporal BatchNorm in the Sinc/CNN path was replaced with per-timestep LayerNorm. This removes cross-time normalization-statistic mixing. It does not prove every convolution-boundary/padding effect is harmless; validate partial chunks through the complete CUDA model before treating masking as fully verified. |
| 6 | **YAML and implementation could disagree.** | If training uses hard-coded constructor or optimizer values, a saved YAML may describe settings that were not actually used. Rank 1 in training but rank 4 in defaults/tests was a concrete example. | **Fixed in code:** the YAML now supplies model, loader, optimizer, scheduler, epoch, and augmentation settings; incompatible unsupported settings are rejected. Defaults/tests align with rank 1. A small runtime check successfully constructed the model using `baseline.yaml`. |
| 7 | **The Mamba wrapper passed an argument the installed implementation does not accept.** | The installed `mamba3_ssm.layer.Mamba3` constructor has no `chunk_size` parameter. Passing it raised `TypeError` before the model could run. A vendored/example implementation having that argument does not prove the active installed package has it. | **Fixed for the installed API:** removed `chunk_size` from the production wrapper after inspecting the runtime constructor signature. Model construction now succeeds. CUDA kernel execution and forward/backward are still unverified; the CUDA smoke test is opt-in and was skipped. |
| 8 | **Tests targeted outdated interfaces and did not reliably exercise current code.** | Old names/attributes no longer matched the model, and some tests were not discoverable or depended on missing fixtures. A test suite that fails to import or never runs can falsely suggest the current model is covered. | **Fixed in code:** replaced stale tests with `unittest` coverage for weighting, metadata identity/loading, shifts, frontend shapes/gradients, and aggregation. Focused run: 7 passed; CUDA integration test skipped by design unless explicitly enabled. |
| 9 | **Patient splitting could silently fall back to unstratified splitting.** | Catching a broad `ValueError` and silently retrying can hide the real failure and yield splits without rare classes. That makes comparisons misleading and may prevent fixed-class metrics from being meaningful. | **Fixed in preprocessing code:** removed the silent unstratified fallback and fail explicitly if the required stratified split cannot be produced. |
| 10 | **Preprocessing could silently skip unusable inputs yet report completion.** | Missing annotations, malformed filenames, unknown patient diagnoses, or invalid intervals can drop recordings/chunks without a clear failure. A “processed” count based on discovered files is not a count of successful processing. Overlapping annotation intervals can also inflate coverage if counted more than once. | **Fixed in code:** missing/empty annotations and missing diagnoses now fail explicitly; interval bounds are checked and overlaps merged; NaN/Inf and output counts are checked/reported. |
| 11 | **“Overlap” wording could be mistaken for overlapping audio windows.** | The configured threshold refers to the proportion of a chunk covered by respiratory annotations; chunk starts themselves advance without audio-window overlap. Confusing the two leads to incorrect assumptions about how many examples or temporal context the dataset contains. | **Current behavior clarified in the implementation/review:** annotation intervals are merged before coverage is measured. The audio windows remain non-overlapping; change this only if overlapping windows are an intentional, separately evaluated data-design decision. |
| 12 | **The previous code did not actually pause between training batches, despite an old log message claiming a 0.5-second pause.** | GPU work could remain continuously queued. A CPU-side sleep alone also would not necessarily let the GPU cool if queued work had not completed. A fixed delay cannot guarantee a safe temperature. | **Added in code:** `training.thermal_pause_seconds` is set to 0.25 in the baseline YAML. The training loop synchronizes CUDA work before sleeping after each batch. This may reduce sustained duty cycle but is not temperature-aware; monitor temperatures and stop training if they remain excessive. |
| 13 | **The CPU benchmark hid failures behind a broad exception handler.** | Printing an error and returning normally can make a failed benchmark look successful to scripts or users. | **Fixed in code:** benchmark failures now propagate rather than being converted into success-shaped completion. |
| 14 | **Old documentation and artifacts made claims inconsistent with current evidence.** | An earlier performance document described duplicate cleanup as a lasting cure and cited counts that do not match the reviewed metadata. The current metadata has 3,957 unique filenames; the old test report still shows single-class collapse. Appending some outputs while overwriting others can also mix results from different runs. | **Correction made here:** this report distinguishes historical measurements from code changes and does not claim improved accuracy. **Still recommended:** use a unique run ID for each future run and update the older performance document with reproducible evidence rather than treating prior claims as confirmed. |

## Architecture and parameter choices: defects versus experiments

The reviewed tensor-size path is consistent for the configured 5-second input:

```text
[B, 1, 80000] -> [B, 80, 7975] -> [B, 96, 3988]
              -> [B, 128, 1994] -> [B, 192, 997]
              -> [B, 997, 256] -> [B, 256] -> [B, 4]
```

No production tensor-shape mismatch or Python syntax error was found in the reviewed application files. The architecture's parameter values are not automatically bugs: 80 Sinc filters, three CNN stages, four Mamba blocks, dropout 0.3, AdamW learning rate `1e-4`, weight decay `0.01`, and 50 epochs are experiment choices. However, there are only 88 training patients, so model capacity and correlated chunks create overfitting risk. The existing poor result does not by itself prove which architecture or hyperparameter caused it.

**Recommended experiment sequence:** first verify the corrected data/loss/evaluation path on a short, controlled run; then compare against a smaller Sinc/CNN baseline using patient-grouped validation. Change one architecture or hyperparameter factor at a time and report per-class recall, Macro-F1, confusion matrix, and variation across folds. Do not use the old checkpoint as a checkpoint for the corrected architecture: the normalization layers changed, so its state is not equivalent.

## Verification and remaining limits

- Focused CPU tests: **7 passed**; CUDA integration test: **skipped** unless `RUN_CUDA_SMOKE=1` is set.
- `baseline.yaml` model construction: **passed** with the installed Mamba3 API; constructed model parameter count was 1,960,324.
- Changed-file diagnostics and Python syntax checks: **no errors reported**. Whitespace check: **passed**.
- `run_pipeline`, `train_audio.py`, and CUDA forward/backward were **not run**.
- Existing logs/checkpoints/results remain historical. Only a new, carefully controlled evaluation can show whether corrected code improves generalization. The new pause adds time to the run but has not been evaluated as a thermal safeguard.

## Relevant code

- [Training and patient-level validation](../code/audio/train_audio.py)
- [Patient weighting and prediction aggregation](../code/audio/metrics.py)
- [Dataset validation and augmentation](../code/audio/dataset.py)
- [Audio encoder and temporal mask handling](../code/audio/audio_encoder.py)
- [Residual CNN normalization](../code/audio/cnn_blocks.py)
- [Mamba3 integration](../code/audio/mamba3.py)
- [Preprocessing and metadata validation](../code/preprocessing/run_pipeline.py)
- [Stratified patient splits](../code/preprocessing/metadata_processor.py)
- [Focused tests](../code/tests/)
- [Detailed original codebase review](./codebase_review_2026-10-14.md)
