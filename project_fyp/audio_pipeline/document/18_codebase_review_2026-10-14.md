# Audio Pipeline Codebase Review

**Review date:** 2026-10-14  
**Scope:** Project-authored audio preprocessing, model, training, evaluation, configuration, task tests, the Mamba integration example, and the available generated data/results. The vendored upstream `audio_pipeline/mamba/mamba` implementation was not audited line-by-line; the application integration and its local example were reviewed.  
**Execution constraint:** `run_pipeline` and `train_audio.py` were not run again. Findings below use the existing logs and processed data.

## Executive summary

The tensor-size path in the production encoder is internally consistent:

```text
[B, 1, 80000] -> [B, 80, 7975] -> [B, 96, 3988]
              -> [B, 128, 1994] -> [B, 192, 997]
              -> [B, 997, 256] -> [B, 256] -> [B, 4]
```

No Python syntax errors were found in the project-authored audio, preprocessing, test, or Mamba example files checked. The current poor result is instead consistent with an objective/data-granularity mismatch, a highly imbalanced chunk distribution, and a small patient-level validation/test set:

* The current metadata has **3,957 rows and 3,957 unique filenames**; there are no duplicate filename rows. It contains 3,064 train chunks, 340 validation chunks, and 553 test chunks, from 88/19/19 patients respectively.
* The training set contains 2,689 COPD chunks out of 3,064 (**87.8%**) but only 45 COPD patients out of 88 (**51.1%**). The training loss is computed per chunk, while class weights are calculated per patient and evaluation is per patient.
* The recorded best validation patient Macro-F1 is **0.2564 at epoch 26**. On the unseen test set the report records **Macro-F1 0.1724, accuracy 52.63%, and all 19 predictions as COPD**. The accuracy is exactly the test-set COPD majority baseline (10/19); healthy, pneumonia, and “Others” sensitivities are all zero.
* The checked train/validation/test patient IDs do not cross splits. The problem is not an obvious patient split leak in the current metadata.
* A pre-existing “cured” performance document says duplicate cleanup left 1,125 unique chunks. That statement does not describe the current metadata snapshot and should not be treated as a verified current fix.

## Implementation follow-up

The following corrections have since been made in the application code. This does not change the historical logs, checkpoint, processed metadata, or the measurements above; they were produced before these fixes and must not be presented as validation of the updated model.

* Training chunk weights now balance both class totals and each patient's total contribution, so patients with many chunks no longer dominate solely because they have more chunks.
* Preprocessing writes a source-recording identity, while evaluation averages chunks within channel, channels within source recording, and source recordings within patient. Older metadata can derive the identity from the generated chunk filename.
* Augmentation shifts do not wrap audio, noise is added only to valid samples, and padded suffixes remain zero. The Sinc/CNN temporal normalization no longer pools statistics across padded time positions.
* YAML values now configure the model, loaders, optimizer, scheduler, and training loop; unsupported incompatible settings fail explicitly. Mamba rank defaults and test configuration match the baseline rank of 1.
* The runtime `Mamba3` imported from `mamba3_ssm.layer` does not accept `chunk_size`; the unsupported argument has been removed from the application wrapper. Do not copy the vendored/example `chunk_size` setting into this runtime without first changing and validating the dependency.
* Preprocessing now rejects missing/invalid annotations and diagnosis mappings, checks annotation intervals, merges overlaps, and reports actual processed counts. Split creation no longer silently retries without stratification.
* Stale task tests were replaced with tests for current interfaces and core data/shape/aggregation behavior. The CUDA Mamba integration test is explicitly opt-in because it may compile kernels and was not run during this review.
* Training now has a configurable 0.25-second pause after each training batch. CUDA work is synchronized before the pause so queued GPU work can finish; this reduces duty cycle but is not temperature-aware and cannot guarantee a safe laptop temperature. The benchmark's success-shaped exception handling has been removed.

The focused CPU tests pass (7 passed; the CUDA integration test was skipped), and the model can be constructed from `baseline.yaml` with the installed Mamba3 implementation. No training, preprocessing pipeline, or CUDA forward/backward run was performed. A future training run is still required to determine whether these corrections improve patient-level performance; the old checkpoint is not valid evidence for the revised model. Consistent run-ID-based artifact naming and correction of older performance-document claims remain operational/documentation follow-ups.

## Findings and recommended corrections

### 1. High — Training optimizes chunks, but weights and evaluation are patient-level

`compute_class_weights` deduplicates by patient and computes inverse class frequency from patient counts. `train_one_epoch`, however, applies weighted cross-entropy separately to every chunk. In the current metadata, COPD accounts for 2,689/3,064 train chunks, while the other classes account for 103 healthy, 124 pneumonia, and 148 “Others” chunks. The corresponding configured class weights are `[1.2222, 0.4889, 5.5, 1.0476]`; even before per-batch normalization, COPD therefore still contributes about 58% of the aggregate class-weighted chunk mass. Patients with many chunks contribute repeatedly to gradient updates.

This makes the optimizer’s effective training objective different from the reported patient-level objective. It is a strong and directly measured explanation for why patient-level validation remains poor and the test argmax collapses to COPD. It is not sufficient to say that patient-based class weights solve chunk imbalance.

**Recommended correction**

Choose one consistent unit of training and evaluation:

1. Prefer patient/recording-aware batches or aggregate chunk logits/embeddings to one loss per patient; or
2. If retaining chunk-level training, weight each chunk by both class frequency and the inverse number of chunks for its patient, with normalization documented, and consider a patient-balanced sampler.

Before another long run, report per-patient and per-class chunk counts, effective total loss weight by class, and a majority-class baseline. Add a small test proving that every patient contributes the intended total weight independent of their recording length.

**Evidence:** [`train_audio.py`](../code/audio/train_audio.py#L100), [`train_audio.py`](../code/audio/train_audio.py#L184), [`train_audio.py`](../code/audio/train_audio.py#L196), [`metrics.py`](../code/audio/metrics.py#L87), [`metrics.py`](../code/audio/metrics.py#L100), current [`metadata.csv`](../../data_processed/metadata.csv).

### 2. High — Recorded test output is a single-class prediction collapse

The run log selects epoch 26 by patient Macro-F1 of 0.2564, yet its validation sensitivities are 0.0 for Healthy and Pneumonia and 0.2 for Others. The held-out test report shows Macro-F1 0.1724 and all 19 patients predicted as COPD (10 COPD, 4 Healthy, 1 Pneumonia, 4 Others). AUROC 0.8014 can coexist with this result because it uses probability ranking, not the argmax class decisions; it does not mean the classifier is making useful four-class diagnoses.

The validation and test sets each contain only 19 patients and just one Pneumonia patient. Per-class sensitivity therefore changes in large increments, and model selection is noisy. Do not use the test results to tune thresholds or hyperparameters after seeing them; repeated tuning against this test set turns it into validation data.

**Recommended correction**

Keep the test set sealed for one final evaluation. For development, use patient-grouped repeated stratified folds (or a clearly documented grouped cross-validation protocol) and report mean/dispersion of Macro-F1, per-class recall, confusion matrices, and class support. Compare to a majority-class baseline and a simple CNN/SincNet baseline before attributing value to Mamba. Inspect per-class probabilities and confusion matrices on validation data, not only AUROC.

**Evidence:** [`complete_audio_model_train_run_1.txt`](../code/audio/output_of_runnings/complete_audio_model_train_run_1.txt#L997), [`complete_audio_model_train_run_1.txt`](../code/audio/output_of_runnings/complete_audio_model_train_run_1.txt#L1018), [`final_unseen_test_results.txt`](../code/audio/output_of_runnings/final_unseen_test_results.txt#L1), [`train_audio.py`](../code/audio/train_audio.py#L301), [`train_audio.py`](../code/audio/train_audio.py#L348).

### 3. High — Recording aggregation key collapses distinct source recordings

Preprocessing stores `patient_id`, `recording_id`, and `channel_id`, but not the chest location, acquisition mode, or equipment as separate metadata fields. The original source filename does contain these fields. `aggregate_predictions` groups chunks only by `(patient_id, recording_id)`, thereby combining all channels and all source WAVs sharing that pair before patient aggregation. Inspection of the current metadata found **173 patient/recording-ID groups with more than one chest-location/acquisition/equipment signature**. Those WAVs are not necessarily interchangeable recordings; their chunks can be pooled with unintended weights before the patient mean is calculated.

**Recommended correction**

Write a stable `source_recording_id` (for example, the source WAV stem without the channel/chunk suffix) into metadata. Aggregate chunks within that source recording first. Then decide explicitly whether channels should be averaged within a WAV, treated as separate views, or combined at a later patient stage. Preserve patient-level split isolation.

**Evidence:** [`run_pipeline.py`](../code/preprocessing/run_pipeline.py#L44), [`run_pipeline.py`](../code/preprocessing/run_pipeline.py#L91), [`dataset.py`](../code/audio/dataset.py#L98), [`metrics.py`](../code/audio/metrics.py#L14).

### 4. High — Random circular shifts invalidate the stored padding mask

Training augmentation uses `torch.roll` by up to 4,000 samples, which wraps audio from one end of the waveform to the other. For partial chunks, `valid_samples` is not updated after the shift, while the encoder assumes the first `valid_samples` positions are valid. The rolled waveform can therefore put real audio in the region marked as padding and zeros/padding in the region marked valid; the wrap also creates an artificial discontinuity for full chunks.

Noise is added across the entire padded tensor, including the nominally invalid suffix. The encoder propagates a mask for final pooling, but the unmasked waveform still passes through Sinc convolution, BatchNorm, CNN blocks, and Mamba blocks. In particular, BatchNorm statistics include padded positions. Thus the final masked mean alone does not make the intermediate computation padding-invariant.

**Recommended correction**

Replace circular rolling with a non-wrapping shift/crop that updates the valid region, or disable shifts for partial chunks. Apply noise only to valid samples and re-zero padding afterward. Add tests that compare valid-region outputs for the same audio with different amounts of trailing padding. For the encoder, use a padding-aware normalization/sequence strategy or process/crop valid lengths so padded samples do not silently affect learned statistics and features.

**Evidence:** [`dataset.py`](../code/audio/dataset.py#L78), [`dataset.py`](../code/audio/dataset.py#L84), [`dataset.py`](../code/audio/dataset.py#L92), [`audio_encoder.py`](../code/audio/audio_encoder.py#L47), [`audio_encoder.py`](../code/audio/audio_encoder.py#L51), [`audio_encoder.py`](../code/audio/audio_encoder.py#L76).

### 5. Medium — The YAML is logged but does not configure the model or optimizer

`baseline.yaml` is loaded and saved in the checkpoint, but `train_audio.py` constructs the model, optimizer, loss, scheduler, batch sizes, and epoch count with literals. Consequently, a changed YAML value can be recorded as the experiment configuration without changing the experiment. Several architecture values (including input length, channel sizes, and embedding width) are fixed inside the model modules as well. YAML settings such as `rope_fraction` and `use_short_conv` are not passed by the training path.

There is also configuration drift across entry points: training uses `mimo_rank=1`, while `AudioEncoder`/`Mamba3ResidualBlock` defaults and the Task 3 smoke test use rank 4. The Mamba integration example sets `chunk_size=32 // mimo_rank`, but the production wrapper does not set `chunk_size`; confirm the intended FP32 kernel setting against the exact installed Mamba3 version.

**Recommended correction**

Make one validated configuration object the source of every constructor and training parameter, reject unsupported/unused keys, and save the fully resolved configuration (including dependency/kernel version) in checkpoints. Align defaults, tests, benchmark, and training on the same rank. Explicitly set `chunk_size` only after confirming the installed implementation’s documented requirement.

**Evidence:** [`baseline.yaml`](../code/configs/baseline.yaml#L1), [`train_audio.py`](../code/audio/train_audio.py#L171), [`train_audio.py`](../code/audio/train_audio.py#L190), [`train_audio.py`](../code/audio/train_audio.py#L196), [`audio_encoder.py`](../code/audio/audio_encoder.py#L12), [`mamba3.py`](../code/audio/mamba3.py#L8), [`audio_mamba3_mimo_boilerplate.py`](../using_mamba/audio_mamba3_mimo_boilerplate.py#L129).

### 6. Medium — Task tests are stale or not discoverable as tests

* `test_task2.py` imports `SincNetFrontEnd` and `ResidualCNNEncoder`; the current modules define `SincConv1d` and `ResidualConvBlock` instead. The test also refers to removed internal attributes such as `p_low`, `sinc_conv`, `main_path`, and `cnn_blocks`. It will fail during import before exercising the current model.
* `test_task1.py` gives test functions parameters named `metadata_path` and `data_dir`, which pytest interprets as fixtures; no such fixtures are defined. Its direct CSV read omits `header=0`, unlike the production dataset reader, and the dataloader test stops after the first batch.
* `test_task3.py` defines `cuda_smoke_test`, not a normal `test_*` function, and has no test-runner invocation except its `__main__` block. With no CUDA it prints “Skipping” and returns successfully. It uses rank 4, unlike training’s rank 1.
* `benchmark_cpu.py` catches every exception and only prints it, so a failed CPU run can still exit successfully and is not suitable as a pass/fail benchmark.

**Recommended correction**

Rewrite tests against the current public model API, use fixtures or explicit test configuration, assert complete dataset/aggregation behavior, and add model-output shape and mask tests at both full and partial lengths. Register the CUDA smoke test explicitly and mark it skipped when unavailable; do not count a skip as a kernel pass. Make benchmark failures propagate or return a non-zero status.

**Evidence:** [`test_task1.py`](../code/tests/test_task1.py#L11), [`test_task1.py`](../code/tests/test_task1.py#L16), [`test_task2.py`](../code/tests/test_task2.py#L10), [`test_task2.py`](../code/tests/test_task2.py#L69), [`test_task3.py`](../code/tests/test_task3.py#L11), [`test_task3.py`](../code/tests/test_task3.py#L31), [`benchmark_cpu.py`](../code/audio/benchmark_cpu.py#L43), [`sincnet.py`](../code/audio/sincnet.py#L6), [`cnn_blocks.py`](../code/audio/cnn_blocks.py#L5).

### 7. Medium — Patient-level split fallback can silently become unstratified

The split code catches any `ValueError` from either stratified split and silently retries both splits without stratification. This can mask the actual reason for the error and produce validation/test sets missing rare classes. The current metadata does contain all four labels in each split, but each holdout has only one Pneumonia patient, so this fallback remains a material future risk.

**Recommended correction**

Catch only the known small-class/stratification condition, report why stratification could not be honored, and fail or use a deterministic grouped strategy that guarantees/document class support. Assert patient-level disjointness and class counts after the split.

**Evidence:** [`metadata_processor.py`](../code/preprocessing/metadata_processor.py#L16), [`metadata_processor.py`](../code/preprocessing/metadata_processor.py#L19), [`metadata_processor.py`](../code/preprocessing/metadata_processor.py#L21).

### 8. Medium — Preprocessing success messages do not prove every raw file was processed

`parse_annotations` returns an empty interval list when a `.txt` file is absent, which causes that WAV to produce no chunks without an explicit error. `run_pipeline` also skips filenames with too few fields and patient IDs absent from the diagnosis index, yet the final message calls `len(wav_files)` “processed” and claims completion. The current raw folder has 920 WAVs and 920 matching annotation files, so there is no observed missing-annotation case in this snapshot; the behavior is still unsafe for future inputs. The current metadata has 97 partial chunks, making valid-length handling relevant.

**Recommended correction**

Track counts for discovered, parsed, skipped, failed, and emitted recordings/chunks; warn or fail when a source WAV lacks annotations or a patient diagnosis; validate annotation interval bounds/order and check output finiteness (NaN and Inf). Report “discovered” separately from “processed.” Preserve the current useful properties: resampling to 16 kHz, 80,000-sample chunks, recording labels by patient, and patient-disjoint splitting.

**Evidence:** [`audio_processor.py`](../code/preprocessing/audio_processor.py#L14), [`audio_processor.py`](../code/preprocessing/audio_processor.py#L17), [`audio_processor.py`](../code/preprocessing/audio_processor.py#L35), [`run_pipeline.py`](../code/preprocessing/run_pipeline.py#L41), [`run_pipeline.py`](../code/preprocessing/run_pipeline.py#L65), [`run_pipeline.py`](../code/preprocessing/run_pipeline.py#L88), [`run_pipeline.py`](../code/preprocessing/run_pipeline.py#L112).

### 9. Medium — Chunk selection and “overlap” semantics should be made explicit

`chunk_audio` advances by exactly `CHUNK_SAMPLES`; its windows do not overlap. `OVERLAP_THRESHOLD=0.30` instead compares the sum of respiratory annotation interval intersections against 30% of the current chunk length. The implementation is reasonable if the requirement is “retain a 5-second window with at least 30% annotated-cycle coverage,” but it is not a 30% sliding-window overlap. Overlapping annotation intervals can also be counted more than once.

**Recommended correction**

Rename/document the threshold to describe annotation coverage, merge or validate intervals before summing, and add boundary tests for a short final chunk, no intervals, overlapping intervals, and exact threshold equality. If overlapping audio windows are desired, implement an explicit hop length separately.

**Evidence:** [`config.py`](../code/preprocessing/config.py#L11), [`config.py`](../code/preprocessing/config.py#L12), [`audio_processor.py`](../code/preprocessing/audio_processor.py#L26), [`audio_processor.py`](../code/preprocessing/audio_processor.py#L35), [`audio_processor.py`](../code/preprocessing/audio_processor.py#L39), [`audio_processor.py`](../code/preprocessing/audio_processor.py#L42).

### 10. Medium — Thermal pause trades throughput for reduced sustained duty cycle

The training loop now pauses for the configurable `training.thermal_pause_seconds` after each training batch (currently 0.25 seconds). When using CUDA, it calls `torch.cuda.synchronize(device)` first so previously queued GPU operations complete before the CPU waits. This can reduce sustained GPU duty cycle, but it is not temperature-aware, does not ensure temperatures fall between batches, and cannot guarantee thermal safety. The historical log's 0.5-second claim is not treated as evidence of what the current source code did.

**Recommendation**

Keep the pause configurable and monitor actual CPU/GPU temperatures during training. Stop training if temperatures remain excessive; do not treat a fixed delay as a substitute for monitoring or the laptop's thermal protections. The pause increases training time and should be included when comparing throughput.

**Evidence:** [`train_audio.py`](../code/audio/train_audio.py#L123), [`complete_audio_model_train_run_1.txt`](../code/audio/output_of_runnings/complete_audio_model_train_run_1.txt#L58).

### 11. Medium — Experiment artifacts are inconsistently overwritten and appended

The main terminal log and experiment log use fixed names and write/truncate behavior, while unseen-test and parameter logs append. Re-running can erase a previous training trace but append test results from a different checkpoint to an old file. The saved parameter size is an estimate of FP32 parameter storage (7.48 MB), not a measured `.pth` checkpoint size and does not include optimizer state.

**Recommended correction**

Use one run ID/timestamp for the console log, experiment metrics, checkpoint, resolved config, and test report. Keep append/overwrite behavior consistent and record the checkpoint hash/path in the final test report. Label parameter-only storage estimates explicitly.

**Evidence:** [`train_audio.py`](../code/audio/train_audio.py#L28), [`train_audio.py`](../code/audio/train_audio.py#L167), [`train_audio.py`](../code/audio/train_audio.py#L211), [`train_audio.py`](../code/audio/train_audio.py#L377), [`train_audio.py`](../code/audio/train_audio.py#L62).

### 12. Medium — Previous performance documentation overstates fixes and conflicts with current evidence

[`suggestions_to_improve_model_performance.md`](./suggestions_to_improve_model_performance.md) describes duplicate cleanup as permanently cured, says it left 1,125 unique chunks, and cites 2,073,988 model parameters. The current processed metadata instead has 3,957 unique filenames and the current parameter report has 1,960,324 parameters. Its claims that the changes “cured” the issues are also inconsistent with the measured 0.1724 test Macro-F1 and single-class test predictions.

This does **not** prove the earlier dataset snapshot was duplicated; it means the earlier explanation is not evidence about the current snapshot. Do not run `drop_duplicates` against the current metadata based on that document: its rows currently have distinct filenames. Update the old document to mark historical assumptions and replace “cured” claims with results from a reproducible experiment.

**Evidence:** [`suggestions_to_improve_model_performance.md`](./suggestions_to_improve_model_performance.md#L10), [`suggestions_to_improve_model_performance.md`](./suggestions_to_improve_model_performance.md#L16), [`suggestions_to_improve_model_performance.md`](./suggestions_to_improve_model_performance.md#L62), current [`metadata.csv`](../../data_processed/metadata.csv), [`model_parameters_size.txt`](../code/audio/output_of_runnings/model_parameters_size.txt#L10), [`final_unseen_test_results.txt`](../code/audio/output_of_runnings/final_unseen_test_results.txt#L2).

## Architecture, metrics, and hyperparameter review

* **Dimensions:** The documented and implemented sequence lengths agree for the current odd kernels and strides. The model’s shape path is not an obvious cause of the low scores.
* **Sinc frontend:** The 80 learned Mel-initialized filters at 16 kHz and 251-sample kernel are internally consistent. The absolute-value frontend and RMS normalization are design choices, not proven defects. Validate them with controlled ablations; RMS normalization removes absolute loudness information and may discard a useful cue.
* **CNN/Mamba capacity:** The checkpoint reports 1,960,324 trainable parameters for 88 training patients. This ratio alone does not prove overfitting because chunks are correlated, but the model is large relative to the number of independent patients. Compare smaller baselines and use patient-grouped validation before increasing depth/rank. Dropout 0.3 only at the final embedding and weight decay 0.01 are choices to measure, not guaranteed cures.
* **Optimizer/schedule:** AdamW at `1e-4`, weight decay `1e-2`, gradient clipping at 1, 50 epochs, and cosine decay to `1e-6` are syntactically coherent, but the code has no warmup/early-stop policy and does not use validation loss for scheduling. Treat these as experiment parameters, not validated choices. The log’s chunk loss falls from around 64 to around 1.6 while patient Macro-F1 remains poor; loss alone is not evidence of useful patient-level learning.
* **Metric details:** The code uses patient-level argmax predictions and softmax probabilities for AUROC. For robust fixed-four-class Macro-F1 reporting when a class is absent in a fold, pass all four labels explicitly to `f1_score`; keep per-class support alongside sensitivity/specificity. The current held-out set includes all four labels.
* **Reproducibility:** A seed is set for Python, NumPy, and Torch, but deterministic CUDA behavior and explicit per-worker generators are not configured. More importantly, there is no project-wide pinned dependency manifest. The run log identifies PyTorch 2.11.0+cu128, CUDA 12.8, and an RTX 4060 Laptop GPU; record compatible Mamba3/kernel versions and the complete environment for reproducible runs.
* **Data/output status:** The current raw folder contains 920 WAVs and 920 matching TXT annotation files; the current processed metadata has no missing referenced WAVs, no duplicate filenames, no patient split/label conflicts, and 97 partial chunks. The split support is 88/19/19 unique patients. A pipeline log was not present among the reviewed outputs; the metadata and training artifacts were inspected instead.

## Recommended correction order

1. Fix the training unit/weighting so patients, not recordings with many chunks, control the objective; add an effective-weight report and a patient-balanced test.
2. Fix recording identity and aggregation; then validate the aggregation with synthetic logits whose chunk counts and channel counts differ.
3. Fix augmentation and padding-mask semantics; add full/partial-window tests through the complete encoder.
4. Repair tests to match the current model and make the CUDA smoke test discoverable; run short tests only.
5. Resolve configuration drift and record the actual Mamba3/kernel/dependency settings.
6. Use patient-grouped cross-validation and simple baselines for development. Preserve the current test set for one final, pre-registered evaluation only.
7. Only then reconsider model width/depth, rank, dropout, normalization, learning rate, batch size, or epochs; change one measured factor at a time.

## Verification performed

* Read existing `complete_audio_model_train_run_1.txt`, `experiment_log_fp32_baseline.txt`, `final_unseen_test_results.txt`, and `model_parameters_size.txt`.
* Read the existing processed metadata and checked patient splits, chunk class counts, duplicate filename count, partial-chunk count, missing referenced WAVs, and source recording signatures. No preprocessing or training task was rerun.
* Checked raw WAV/TXT counts and filename conventions without processing audio.
* Checked Python syntax for the project-authored audio, preprocessing, test, benchmark, and Mamba example files; no syntax errors were reported.
* Did not execute training, preprocessing, CUDA kernel smoke tests, or a full test suite. The test issues above are source/API findings, not claimed test-run failures.
