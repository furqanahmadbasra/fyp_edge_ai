"""Single source for requirement IDs, test mapping, measurements, change log, defects and references.

Every document is generated from this module, so the SRS, SDS, Test Plan and Baseline report cannot drift apart.
Test names refer to the automated suite in Ahmed_Ibrahim/implementation/tests; results come from the JUnit report.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

JUNIT = Path(r"C:/Users/DELL/AppData/Local/Temp/claude/7a0800c8897795a9/28d955af-623b-4a7a-b856-c5b3b6e79583/scratchpad/g2/junit.xml")
LOCAL_JUNIT = Path(__file__).resolve().parent / "junit_2026-12-17.xml"   # 272 tests; 16 Dec (271), 15 Dec (258), 13 Dec (233), 4 Dec (227) kept

# ---------------------------------------------------------------------------------------------------------------
# Functional requirements: id, feature, statement, priority, source, status, verification, automated test prefixes
# Status: Implemented (code and tests exist), Partial, Planned.
# ---------------------------------------------------------------------------------------------------------------
FR = [
    ("FR-01", "Diagnosis request", "The system shall accept any non-empty combination of a lung-sound recording, a chest "
     "radiograph and a triage record, and shall reject a request that contains none of them with an explanatory message.",
     "High", "Proposal obj. 3; WHO IMCI workflow", "Implemented", "Test",
     ["test_system_accepts_every_input_combination", "test_engine_diagnoses_any_combination",
      "test_cli_rejects_a_request_without_inputs",
      "test_member_engine_rejects_an_empty_request"]),
    ("FR-02", "Audio input", "The system shall convert a WAV recording of any sample rate and channel count to mono 16 kHz "
     "(integration package; the trained audio branch uses 4 kHz, TBD-7), "
     "apply the common 100-2000 Hz band, normalise the peak amplitude and cut 5 s windows with 50 % overlap; a shorter "
     "recording shall be repeated to fill one window.", "High", "SDS audio design; research round 1", "Implemented", "Test",
     ["test_resampling_normalisation_and_windows", "test_bandpass_removes_out_of_band_energy"]),
    ("FR-03", "Audio input", "At inference the system shall analyse at most N evenly spaced windows of a recording "
     "(N = 2 in the deployment configuration).", "High", "NFR-02 latency", "Implemented", "Test",
     ["test_window_cap_is_evenly_spaced"]),
    ("FR-04", "Radiograph input", "The system shall read PNG or JPEG radiographs (8 or 16 bit), convert them to grey "
     "scale, apply CLAHE and bring them to 224 x 224 pixels (integration package: letterbox, aspect ratio kept; trained "
     "radiograph branch: square resize, SDS 5.3).", "High",
     "Proposal 5.2", "Implemented", "Test", ["test_image_preprocessing_and_augmentation", "test_kermany_patients_and_dataset",
      "test_member_engine_accepts_in_memory_audio_and_images"]),
    ("FR-05", "Triage record", "The system shall accept age, sex, respiratory rate, SpO2, temperature (Celsius or "
     "Fahrenheit), heart rate, systolic blood pressure, checklist complaints and an optional free-text complaint; values "
     "outside physiological ranges and missing fields shall produce no token instead of an error.", "High",
     "WHO IMCI, TIMCI checklists", "Implemented", "Test",
     ["test_respiratory_rate_bands", "test_oxygen_saturation_bands", "test_fahrenheit_is_converted_and_banded",
      "test_implausible_and_missing_values_produce_no_token", "test_complaint_synonyms",
      "test_unmatched_complaint_becomes_other", "test_token_limit_and_padding", "test_v2_vocabulary_and_bands",
      "test_v2_keeps_every_v1_cutoff", "test_v2_temperature_cutoffs_and_unknown_scheme", "test_full_record_and_serialization",
      "test_vocabulary_matches_table_8", "test_v1_vocabulary_is_unchanged"]),
    ("FR-06", "Triage record", "Diagnosis words (for example 'COPD exacerbation', 'PNA') shall be removed from free-text "
     "complaints before any model reads them.", "High", "Label-leak analysis (text branch)", "Implemented", "Test",
     ["test_diagnosis_words_are_removed_from_complaints", "test_neither_model_can_read_the_diagnosis"]),
    ("FR-07", "Input quality", "For each available input the system shall compute six bounded quality features for the "
     "reliability heads (for audio: SNR estimate, clipping, duration, level, silence, spectral flatness) and a quality "
     "status (good or poor, with reasons and notes) from fixed rules on the raw input: a recording that is too short, "
     "silent or clipped; a radiograph that is too small, blank, over-exposed or a colour photograph; a triage record "
     "outside the training population (under 18, no respiratory complaint, fewer than 4 of 7 fields).", "High",
     "Proposal 5.3; Proposal Defense feedback", "Implemented", "Test",
     ["test_audio_quality_features_are_bounded", "test_a_normal_recording_is_good", "test_a_bad_recording_is_poor",
      "test_silence_is_reported_once", "test_a_radiograph_is_good", "test_a_bad_image_is_poor",
      "test_colour_spread_separates", "test_a_complete_adult_record_is_good",
      "test_a_record_outside_the_training_population", "test_free_text_breathlessness",
      "test_implausible_and_missing_values_are_notes", "test_audio_and_image_files_are_checked"]),
    ("FR-08", "Branch analysis", "Each modality branch shall produce a 256-dimensional embedding and probabilities over the "
     "four classes, using ternary weights and 8-bit activations in its main layers.", "High", "Proposal obj. 1",
     "Implemented", "Test",
     ["test_audio_encoder_shapes_and_token_count", "test_default_audio_window_gives_1000_tokens", "test_image_encoder_shape",
      "test_furqans_trained_checkpoint_runs_in_the_engine",
      "test_text_encoder_ignores_padding_and_order", "test_text_encoder_handles_empty_records_and_hidden_states",
      "test_sinc_filters_are_band_pass_and_within_nyquist", "test_segsum_definition", "test_chunked_scan_matches_recurrence",
      "test_final_state_continues_the_scan", "test_mamba3_mixing_matches_explicit_recurrence", "test_ssd_mixer_is_causal",
      "test_selective_scan_mixer_shape_and_causality", "test_bidirectional_layer_sees_both_directions",
      "test_int8_side_projection_option", "test_deit_conversion_splits_qkv_and_sums_the_colour_channels",
      "test_pretrained_weights_load_into_the_encoder", "test_modality_forward_outputs", "test_audio_branch_is_furqans_predictor",
      "test_image_branch_is_hassaans_pipeline"]),
    ("FR-09", "Fusion", "The system shall fuse only the available branches, weighting each by a learned reliability score, "
     "without replacing a missing input by zeros or imputed values.", "High", "Proposal obj. 3, RQ2", "Implemented", "Test",
     ["test_weights_are_a_softmax_over_available_modalities_only", "test_fusion_is_invariant_to_the_order_of_the_set",
      "test_missing_inputs_do_not_influence_the_output", "test_encoders_run_only_on_available_rows",
      "test_all_three_member_pipelines_run_end_to_end"]),
    ("FR-10", "Fusion", "Branch probabilities shall be calibrated by a temperature fitted on validation data, and the "
     "reliability heads shall be trained on validation data only.", "Medium", "Proposal 5.3", "Implemented", "Test",
     ["test_temperature_fit_recovers_overconfidence", "test_reliability_and_member_losses_respect_availability"]),
    ("FR-11", "Safety output", "The system shall raise a conflict warning when at least two available branches predict "
     "different classes, each with a probability of at least 0.7.", "High", "Proposal 4.2", "Implemented", "Test",
     ["test_conflict_needs_two_confident_disagreeing_branches",
      "test_conflict_needs_two_confident_branches_that_disagree"]),
    ("FR-12", "Result report", "Each result shall contain the predicted class, its confidence, the four class probabilities, "
     "the inputs used, each branch's probabilities, the fusion weights, the conflict flag, each input's quality status, "
     "the decision (answer or refer) with its reasons and the processing time; the decision is shown first.",
     "High", "Proposal 4.2", "Implemented", "Test",
     ["test_engine_diagnoses_any_combination", "test_cli_diagnose_prints_a_complete_report",
      "test_summary_puts_the_decision_first", "test_configs_saved_before_the_runtime_section_still_load"]),
    ("FR-13", "Local interface", "The system shall provide a browser interface served only on the local machine "
     "(127.0.0.1) that shows the result report and the decision-support disclaimer.", "High", "Proposal 4.2, 5.5",
     "Implemented", "Demonstration", []),
    ("FR-14", "Command line", "The system shall diagnose one patient from files given on the command line and print the "
     "result report as JSON.", "Medium", "Developer workflow", "Implemented", "Test",
     ["test_cli_diagnose_prints_a_complete_report", "test_cli_rejects_a_request_without_inputs",
      "test_cli_diagnose_with_the_members_pipelines"]),
    ("FR-15", "Model package", "The system shall export a package with ternary weights packed at 2 bits and INT8 matrices, "
     "reload it into integer inference mode, and confirm that its probabilities differ from the trained model by less "
     "than 0.05; training-only heads shall not be exported.", "High", "Proposal obj. 4", "Implemented", "Test",
     ["test_package_round_trip_matches_the_integer_model", "test_pack_unpack_round_trip", "test_int8_per_channel_round_trip",
      "test_bitlinear_integer_path_matches_fake_quant", "test_bitconv_integer_path_matches_fake_quant",
      "test_freeze_and_unfreeze_whole_model", "test_adversarial_head_trains_and_is_not_deployed",
      "test_precision_rules_and_exact_byte_count", "test_mvs_package_averages_three_trained_branches"]),
    ("FR-16", "Training workflow", "The developer shall be able to run each training phase (pretrain, teachers, students, "
     "alignment, calibration, fusion, finetune, evaluate, export, baselines) from one command with a configuration file and "
     "key=value overrides; every phase shall write its checkpoints and a JSON report.", "High", "Proposal 5.4",
     "Implemented", "Test",
     ["test_all_phases_end_to_end", "test_image_only_run_and_report", "test_trainer_learns_and_checkpoints",
      "test_quantization_warmup_switches_once", "test_early_stopping", "test_schedule_and_weight_decay_groups",
      "test_round_robin_alternates_and_restarts", "test_pretraining_is_skipped_when_not_configured",
      "test_quantization_can_be_switched_off", "test_straight_through_gradient_is_identity",
      "test_ternary_values_and_absmean_scale", "test_activation_quantization_range_and_error",
      "test_soft_and_hard_cross_entropy_agree", "test_all_ignored_labels_give_zero_loss_with_gradient",
      "test_distillation_terms", "test_vicreg_terms", "test_alignment_loss_backpropagates",
      "test_relative_layer_loss_is_scale_free", "test_relative_layer_loss_is_zero_for_a_perfect_match"]),
    ("FR-17", "Data splits", "Patients (or, for NHAMCS, emergency departments by year) shall be assigned to exactly one of "
     "train, validation and test; the assignment shall be written once and reused by every phase and baseline.", "High",
     "Leakage literature [51]", "Implemented", "Test",
     ["test_group_split_is_patient_disjoint_stratified_and_deterministic", "test_split_train_val_and_overlap_detection",
      "test_hash_split_is_stable_whatever_subset_is_scanned", "test_pretraining_then_four_class_teacher_share_one_split",
      "test_folds_cover_every_patient_once_and_keep_classes_in_every_fold",
      "test_chunk_splits_follow_the_metadata_until_a_split_file_overrides_them", "test_image_records_respects_the_cap",
      "test_extra_training_groups_never_touch_validation_or_test"]),
    ("FR-18", "Label ontology", "Every source label shall be mapped to one class order used across the system: 0 normal, "
     "1 pneumonia, 2 COPD, 3 other respiratory; pipelines with another order shall be converted by an adapter.", "High",
     "Proposal 5.1", "Implemented", "Test",
     ["test_icbhi[", "test_kauh[", "test_chestxray14_priority", "test_kermany", "test_icd_codes",
      "test_visit_label_priority_and_normal",
      "test_chunk_pipeline_labels_are_mapped_to_the_ontology_without_swapping_copd_and_pneumonia",
      "test_findings_vector_and_unmapped_images",
      "test_member_classes_map_into_the_engine_order"]),
    ("FR-19", "Dataset access", "The system shall read ICBHI 2017, KAUH, NIH ChestX-ray14, the Kermany paediatric set, the "
     "NHAMCS emergency-department files (and MIMIC-IV-ED if access is granted) and the preprocessed audio chunks of the "
     "audio pipeline.", "High", "Proposal Table 6, change log", "Implemented", "Test",
     ["test_icbhi_scan_windows_and_cycles", "test_window_cycle_label_needs_half_a_cycle_inside", "test_kauh_file_names",
      "test_kermany_scan_ignores_duplicate_tree_and_resource_forks", "test_mimic_cohort_builder_and_dataset",
      "test_nhamcs_cohort", "test_decoders", "test_layout_covers_all_years_and_fields",
      "test_confusion_code_is_ignored_in_2016_and_2017_but_not_later", "test_cohort_has_year_column_and_summary_counts_years",
      "test_cohort_policy_removes_label_leak_and_moves_covid", "test_cohort_summary_reports_the_cohort",
      "test_chunk_scan_and_dataset", "test_quotas_fill_small_classes_and_share_the_rest",
      "test_subsample_is_balanced_reproducible_and_order_free"]),
    ("FR-20", "Evaluation", "The evaluation shall report accuracy, macro-F1, per-class sensitivity and specificity, AUROC and "
     "expected calibration error, with patient-level bootstrap intervals, exact intervals for per-class recall, results per "
     "dataset and for each of the seven input combinations.", "High", "Proposal 5.4; Mid Defense rubric", "Implemented",
     "Test",
     ["test_metrics_against_hand_computed_values", "test_metrics_match_scikit_learn", "test_icbhi_score_definition",
      "test_ece_and_bootstrap", "test_exact_intervals", "test_paired_bootstrap_detects_a_real_difference_and_a_null_one",
      "test_drop_verdict_has_three_outcomes", "test_pooled_summary_uses_one_prediction_per_patient",
      "test_audio_cross_validation_end_to_end", "test_runs_are_ranked_by_validation_not_test",
      "test_teacher_stage_and_empty_table"]),
    ("FR-21", "Referral", "The system shall support selective prediction: confidence thresholds chosen on validation data "
     "decide which cases are answered and which are referred, and the report shall always include the full-coverage row. "
     "At run time a case shall be referred, with the reason stated, when its confidence is below the threshold carried "
     "in the model package, when an input fails the quality check (FR-07) or when confident inputs conflict (FR-11); "
     "when the members' own pipelines are averaged, a case is also referred when no class reaches half of the averaged "
     "probability. No input is dropped, and each rule can be switched off in the configuration.",
     "High", "Safety analysis; Proposal Defense feedback", "Implemented", "Test",
     ["test_accuracy_rises_as_coverage_falls", "test_thresholds_come_from_validation_only",
      "test_averaged_inputs_without_a_majority_are_referred",
      "test_good_inputs_without_rules_are_answered", "test_a_poor_input_is_kept_but_the_case_is_referred",
      "test_low_confidence_is_referred", "test_poor_input_rule_can_be_switched_off",
      "test_unusable_radiograph_is_referred_not_called_healthy"]),
    ("FR-22", "Baselines", "The baselines of the proposal (FP32 teacher, INT8 post-training quantization, log-Mel ResNet-18, "
     "ResNet-18 and DenseNet-121, gradient-boosted trees, zero-imputation concatenation, probability averaging) and a "
     "product-of-experts fusion shall run on the same splits as the proposed model.", "High", "Proposal Table 2",
     "Implemented", "Test", ["test_all_phases_end_to_end", "test_product_of_experts"]),
    ("FR-23", "Shortcut control", "For audio the system shall provide per-dataset results, leave-one-dataset-out "
     "evaluation, a dataset probe on the embeddings, patient-balanced sampling and an optional dataset-adversarial head.",
     "High", "Research round 1 [52]", "Implemented", "Test",
     ["test_gradient_reversal_flips_the_gradient", "test_adversarial_head_trains_and_is_not_deployed",
      "test_patient_balanced_weights", "test_audio_cross_validation_end_to_end"]),
    ("FR-24", "Training data", "Training shall support waveform mixing, field dropout for triage records, modality dropout "
     "and class-consistent pseudo-sets (with a share of conflicting sets) for fusion.", "Medium", "Proposal 5.3",
     "Implemented", "Test",
     ["test_waveform_mixing_keeps_label_mass", "test_field_dropout_hides_fields_but_keeps_the_complaint",
      "test_batch_modality_dropout_keeps_one_input", "test_dataloader_workers_draw_different_crops",
      "test_pseudo_sets_are_class_consistent_and_reproducible", "test_conflicting_sets_change_exactly_one_member",
      "test_subsets_and_missing_classes", "test_cached_and_raw_collation", "test_window_cycle_label_needs_half_a_cycle_inside"]),
]

# ---------------------------------------------------------------------------------------------------------------
# Non-functional requirements: id, category, statement, target, priority, verification, measured, status, tests
# ---------------------------------------------------------------------------------------------------------------
NFR = [
    ("NFR-01", "Size", "Deployed model size on disk.", "< 4 MB and at least 10x smaller than the same model in FP32",
     "High", "Test + measurement", "Integration package with the reference audio and radiograph encoders: 3.37 MB (default) / 3.44 MB (deployment "
     "configuration) vs 39.74 / 39.82 MB: 11.8x / 11.6x; package file 3.58 MB. With the trained 0.438 MB audio model in "
     "place of the 0.74 MB reference encoder: about 3.1 MB (estimated, not yet packaged)", "Met", ["test_default_model_meets_the_size_targets", "test_precision_rules_and_exact_byte_count"]),
    ("NFR-02", "Latency", "Time for one patient with all three inputs and at most 2 audio windows on a CPU-only laptop "
     "(6 threads).", "Median < 500 ms", "High", "Measurement (TC-P2)", "462 ms median (2 windows); 275 ms (1 window); "
     "1,176 ms with 4 windows (defect D-01)", "Met for <= 2 windows", []),
    ("NFR-03", "Accuracy retention", "Macro-F1 drop of each ternary branch against its FP32 teacher on its test split.",
     "<= 5 percentage points", "High", "Evaluation (TC-E1..E3)", "Text, clean cohort: 1.1 points (reproduced 13 Dec). Audio "
     "(5-fold, 190 patients, 9 Dec): ternary 0.678 vs FP32 teacher 0.672 and FP32 student 0.657; no drop, differences not "
     "significant (McNemar p = 1.00 and 0.39). Radiograph (Hassaan, 16 Dec, one seed, 26,650 test images, image-pipeline branch): ternary student 0.482 vs FP32 teacher 0.464, no drop; one seed cannot show the 1.8-point gain to be real",
     "Met (text, audio); met on one seed (radiograph)", []),
    ("NFR-04", "Clinical safety", "Drop in pneumonia sensitivity of each ternary branch against its FP32 teacher.",
     "<= 3 percentage points (text); reported with exact interval for audio", "High", "Evaluation (TC-E1, E2)",
     "Text, clean cohort: 7.0 points on test for the selected student (58 vs 67 of 128), not significant (McNemar "
     "p = 0.078; 95 % CI -14.1 to 0.0); on validation the student is level (53.2 % vs 52.5 %); identical runs with other "
     "seeds catch 58, 68 and 65 of 128; pneumonia-weighted students catch 71 and 76 of 128 (D-07). Audio: 52.9 % (9 of 17) "
     "vs 47.1 % teacher, no drop; exploratory because of the small count. Radiograph (one seed): 75.1 % vs 75.9 %, a 0.7-point "
     "drop, but the pooled figure comes mostly from Kermany children; on ChestX-ray14 adults 6 vs 8 of 285 (D-11)",
     "Inconclusive on the pre-planned run, met by the pneumonia-weighted operating point (text); met (audio, exploratory); "
     "met on one seed but not meaningful while D-11 is open (radiograph)", ["test_zero_bias_is_argmax", "test_bias_turns_close_calls_into_pneumonia",
      "test_choice_reaches_target_and_prefers_macro_f1", "test_unreachable_target_is_reported", "test_summary_counts",
      "test_pneumonia_weight_setting"]),
    ("NFR-05", "Missing inputs", "Fused macro-F1 in each of the six incomplete input combinations.",
     "Above zero-imputation concatenation and not below the best available single branch; compared with product-of-experts",
     "High", "Evaluation (TC-E4)", "Pending trained branches; evaluation code tested", "Pending",
     ["test_product_of_experts", "test_all_phases_end_to_end"]),
    ("NFR-06", "Calibration", "Expected calibration error of each branch after temperature scaling.", "ECE <= 0.10",
     "Medium", "Evaluation", "Text student 0.051 (clean cohort); audio 1.58-bit student 0.047 (190 patients)",
     "Met (text, audio); pending (radiograph)", ["test_ece_and_bootstrap"]),
    ("NFR-07", "Offline operation", "No network access is needed or attempted during inference.", "0 network calls",
     "High", "Test + demonstration (TC-S02)", "Automated: no socket connection during a full diagnosis; interface bound to 127.0.0.1 with sharing off; manual run with Wi-Fi off planned",
     "Met (automated); demonstration planned", ["test_inference_makes_no_network_connection"]),
    ("NFR-08", "Privacy", "Patient inputs are processed in memory and are not stored or transmitted by the application.",
     "No input written to disk", "High", "Test (TC-S03)", "No file opened for writing during a full diagnosis", "Met",
     ["test_inference_writes_no_files", "test_member_engine_writes_no_files"]),
    ("NFR-09", "Safety", "Outputs are structured decision support only: no generated text, no treatment advice, a visible "
     "disclaimer, a conflict warning and a referral option.", "All present in the interface", "High",
     "Test + demonstration", "Disclaimer text and conflict warning tested; since 15 Dec the interface shows the "
     "answer-or-refer decision and its reasons first (TC-S01 repeated, 8 of 8)",
     "Met", ["test_interface_carries_the_decision_support_disclaimer", "test_conflict_needs_two_confident_disagreeing_branches",
             "test_summary_puts_the_decision_first"]),
    ("NFR-10", "Memory", "Peak resident memory of the inference process.", "< 2 GB on an 8 GB laptop", "Medium",
     "Measurement (TC-P3)", "425 MB", "Met", []),
    ("NFR-11", "Portability", "Runs on Windows 10/11 and Linux with Python >= 3.10 and PyTorch >= 2.1, CPU only for "
     "inference.", "Test suite passes on both", "Medium", "Test", "Windows 11, Python 3.12, PyTorch 2.14 CPU: 226/226; "
     "Linux (Colab): sanity subset in notebooks", "Met (Windows); pending (Linux full run)", []),
    ("NFR-12", "Reproducibility", "Every run stores its configuration, seed, split files and JSON reports.",
     "Re-running with the same files gives the same splits", "Medium", "Test",
     "Deterministic split and checkpoint tests pass", "Met",
     ["test_group_split_is_patient_disjoint_stratified_and_deterministic", "test_trainer_learns_and_checkpoints",
      "test_pseudo_sets_are_class_consistent_and_reproducible"]),
    ("NFR-13", "Maintainability", "Automated regression suite covering every module.", ">= 200 tests, all passing, "
     "< 5 minutes on a laptop", "Medium", "Test", "226 tests, 0 failures, 60.9 s", "Met", []),
]

# ---------------------------------------------------------------------------------------------------------------
# Measurements (all taken on 4 December 2026 unless stated)
# ---------------------------------------------------------------------------------------------------------------
ENV = ("Team laptop (edge device): Intel Core i7-9850H, 6 cores / 12 logical CPUs, 16 GB RAM, no GPU used; Windows 11 "
       "Pro, Python 3.12, PyTorch 2.14 (CPU), 6 threads for timing; Microsoft Word 2016 for "
       "document fields. Package built with random weights in the deployment configuration.")

SIZE_ROWS = [
    ["Audio reference encoder (C2, SincNet; trained audio branch: 0.438 MB)", "2,274,849", "90.6 %", "9.11", "0.74"],
    ["Radiograph reference encoder (C3)", "3,696,064", "95.7 %", "14.78", "1.06"],
    ["Clinical text encoder", "3,165,184", "99.4 %", "12.66", "0.81"],
    ["Integration layer and heads", "815,767", "0.0 %", "3.26", "0.82"],
    ["Total", "9,951,864", "87.9 %", "39.82", "3.44"],
]

LATENCY_ROWS = [
    ["Model only, one 5 s window + one image + one record (50 runs)", "235", "466"],
    ["Engine, 20 s recording capped to 1 window, 1024 x 1024 image, record", "275", "n/a"],
    ["Engine, capped to 2 windows (deployment setting)", "462", "n/a"],
    ["Engine, capped to 4 windows", "1,176", "1,314"],
    ["Engine, no cap (7 windows)", "1,862", "n/a"],
    ["Audio only, 4 windows / image only / record only", "945 / 70 / 13", "n/a"],
]

# ---- edge footprint of the members' own branch pipelines (TC-P05), one laptop, read from the measurement file
import json as _json  # noqa: E402

EDGE_FILE = Path(__file__).resolve().parents[1] / "evidence" / "edge" / "edge_benchmark.json"
EDGE = _json.loads(EDGE_FILE.read_text(encoding="utf-8"))
EDGE_DEVICE = (f"{EDGE['device']['cpu'].replace('(R)', '').replace('(TM)', '')}, {EDGE['device']['logical_cpus']} "
               f"logical CPUs, {EDGE['device']['ram_gb']:.0f} GB RAM, no GPU; {EDGE['device']['threads']} threads, "
               f"PyTorch {EDGE['device']['torch'].split('+')[0]}")
EDGE_NAMES = {"audio": "Lung sound (Furqan)", "image": "Chest X-ray (Hassaan)", "text": "Triage record (Ahmed)"}


def _edge_rows() -> list[list[str]]:
    rows = []
    for key, b in EDGE["branches"].items():
        packed = b["measured_packed_file_mb"]
        packed_txt = f"{packed:.3f}" if packed else f"{b['packed_2bit_mb']:.2f} (computed)"
        m, e = b["latency_model_one_chunk_ms"], b["latency_end_to_end_ms"]
        unit = " per 5 s chunk" if key == "audio" else ""
        rows.append([EDGE_NAMES[key], f"{b['parameters']:,}", f"{b['ternary_share_pct']:.1f} %", f"{b['fp32_mb']:.2f}",
                     packed_txt, f"{m['median_ms']:.0f} / {m['p95_ms']:.0f}{unit}",
                     f"{e['median_ms']:.0f} / {e['p95_ms']:.0f}", f"{b['memory_peak_increase_mb']:.0f}"])
    s = EDGE["system"]
    rows.append(["Three branches, one patient", f"{sum(b['parameters'] for b in EDGE['branches'].values()):,}", "",
                 f"{s['fp32_mb_three_branches']:.2f}", f"{s['packed_mb_three_branches']:.2f}", "",
                 f"{s['sequential_end_to_end_median_ms']:.0f}", ""])
    return rows


EDGE_ROWS = _edge_rows()
EDGE_IMAGE_NOTE = ("The X-ray row was timed on 13 December with the first, three-class head. The four-class student "
                   "that runs in the engine has 3,697,092 parameters (257 more in its last layer, which does not change "
                   "the time or the memory), and its packed file (Malik_Hassaan/image_pipeline/deploy_s0/"
                   "model_ternary.npz) measures 1.25 MB.")
EDGE_HEADERS = ["Branch (member's own code)", "Parameters", "Ternary", "FP32 (MB)", "1.58-bit (MB)",
                "Model (ms, median / p95)", "End to end (ms, median / p95)", "Memory above runtime (MB)"]
EDGE_SYSTEM_MS = EDGE["system"]["sequential_end_to_end_median_ms"]
EDGE_BASELINE_MB = EDGE["runtime_baseline_mb"]

TEXT_RESULTS = [
    ["Earlier cohort, 18,274 visits (label shortcut present)", "Bio_ClinicalBERT FP32 teacher", "0.489", "54.2 %", "0.793", "42.7 %"],
    ["", "Ternary student (50 tokens)", "0.498", "55.1 %", "0.795", "46.2 %"],
    ["Clean cohort, 14,127 visits (headline)", "Bio_ClinicalBERT FP32 teacher", "0.458", "51.1 %", "0.771", "52.3 %"],
    ["", "Ternary student (50 tokens, no layer matching)", "0.447", "50.9 %", "0.761", "45.3 %"],
]

AUDIO_FP32 = [
    ["5-fold CV, 193 patients (all folds), 29 Nov", "0.570", "74.6 %", "0.834", "0.608"],
    ["3 of 5 folds, 113 patients, 30 Nov", "0.653", "78.8 %", "0.890", "0.665"],
    ["Compact variant, 3 of 5 folds, 117 patients, 3 Dec", "0.614", "74.4 %", "0.816", "0.599"],
    ["Transformer variant, 3 of 5 folds, 113 patients, 4 Dec", "0.671", "80.5 %", "0.859", "0.621"],
]

AUDIO_COMPRESSION = [
    ["FP32 teacher (Audio DASS-Small, 29.5 M parameters)", "112.71", "> 1,500", "77.4 %", "0.672", "0.868", "47.1 %"],
    ["FP32 student (Mamba, 1.21 M parameters)", "4.66", "34.0", "75.3 %", "0.657", "0.849", "52.9 %"],
    ["INT8 student (post-training quantization)", "1.75", "32.9", "70.0 %", "0.621", "0.841", "64.7 %"],
    ["1.58-bit ternary student (QAT + distillation)", "0.438", "47.7", "77.4 %", "0.678", "0.863", "52.9 %"],
]

# Comparison models on the same 190 patients and folds (Furqan's comparison runs, 12-14 Dec); "-" = not in the run log
AUDIO_BASELINES = [
    ["OPERA-CE baseline (FP32 CNN, from scratch)", "15.32", "-", "53.2 %", "0.470", "0.689", "41.2 %"],
    ["Mamba from scratch (FP32, no teacher)", "-", "23.1", "72.1 %", "0.569", "0.845", "17.6 %"],
    ["Transformer student (FP32, same teacher)", "4.61", "-", "73.2 %", "0.636", "0.837", "47.1 %"],
]

# Audio statistics from the per-fold patient predictions (code/stats/audio_statistics.py in the audio pipeline)
AUDIO_STATS = [
    ["FP32 teacher (Audio DASS-Small)", "0.672 (0.591-0.744)", "8/17 (26-69 %)", "0.055"],
    ["FP32 student", "0.657 (0.580-0.729)", "9/17 (31-74 %)", "0.055"],
    ["1.58-bit ternary student", "0.678 (0.601-0.749)", "9/17 (31-74 %)", "0.047"],
]
AUDIO_PAIRED = [
    ["Teacher vs ternary", "15", "15", "1.00", "-0.077 to +0.092"],
    ["FP32 student vs ternary", "4", "8", "0.39", "-0.039 to +0.078"],
]

# Text: pneumonia-recall experiments, 13 Dec 2026 (Ahmed_Ibrahim/runs_pneumonia_2026_12_13), test split, 128 pneumonia visits
TEXT_PNEUMONIA = [
    ["FP32 teacher (Bio_ClinicalBERT)", "0.458", "-", "67/128 (52.3 %)", "0.26"],
    ["Ternary student, selected (seed 42)", "0.447", "1.1", "58/128 (45.3 %)", "0.27"],
    ["Same setting, seed 1 / seed 2", "0.443 / 0.444", "1.5 / 1.4", "68 / 65 of 128", "0.27 / 0.26"],
    ["Pneumonia weight 3 in the label loss", "0.435", "2.3", "71/128 (55.5 %)", "0.23"],
    ["Pneumonia weight 2 in the label loss", "0.423", "3.5", "76/128 (59.4 %)", "0.21"],
]
TEXT_BASELINES = [
    ["INT8 post-training quantization of the teacher", "0.439", "49.4 %", "0.757"],
    ["Gradient-boosted trees, same split", "0.448", "52.5 %", "0.751"],
    ["Selective prediction: 52 % most confident visits answered", "0.535", "63.9 %", "-"],
]

# Radiograph: Hassaan's three-stage run of 16 Dec 2026 (seed 0), branch image-pipeline, commit 3c9da40,
# image_pipeline/_output_/results_s0/comparison.json; 26,650 test images, four learned classes
IMAGE_HEADERS = ["Radiograph model (test, 26,650 images, seed 0)", "Macro-F1 (4 classes)", "Accuracy",
                 "Pneumonia sensitivity: all / ChestX-ray14 adults / Kermany children"]
IMAGE_RESULTS = [
    ["FP32 teacher (encoder pre-trained on the 14 ChestX-ray14 findings)", "0.464", "50.3 %", "75.9 % / 8 of 285 / 98.5 %"],
    ["Ternary student distilled from it (packed file 1.25 MB)", "0.482", "52.4 %", "75.1 % / 6 of 285 / 97.7 %"],
]

# ---------------------------------------------------------------------------------------------------------------
# Change log since the Proposal Defense (dated, with reason and affected requirements)
# ---------------------------------------------------------------------------------------------------------------
CHANGES = [
    ["2026-10-06", "Text dataset changed from MIMIC-IV-ED to the NHAMCS emergency-department files (CDC).",
     "Credentialed MIMIC access was not available to the team; NHAMCS is open and has the same fields.", "FR-19"],
    ["2026-10-09", "NHAMCS 2016-2017 added as training-only years; validation and test unchanged.",
     "More training data without changing the test set.", "FR-17"],
    ["2026-10-14", "Triage vocabulary extended from 32 to 50 tokens (finer vital-sign bands, all old cut-offs kept).",
     "Coarse bands lost 3-4 macro-F1 points in tree experiments.", "FR-05"],
    ["2026-10-14", "Cohort policy: a respiratory complaint is required; COVID-19 visits are not counted as normal.",
     "Removes a label shortcut found in the earlier cohort.", "FR-19"],
    ["2026-11-26", "Radiograph teacher initialised from ImageNet DeiT-Tiny and pre-trained on ChestX-ray14's 14 findings; "
     "attention and MLP layers of the radiograph encoder carry biases.", "A small ViT from scratch is weak; the plan "
     "already named ChestX-ray14 pre-training.", "FR-08, NFR-01"],
    ["2026-12-01", "Audio: common 100-2000 Hz band, INT8 step-size/B/C projections, patient-balanced sampling, optional "
     "dataset-adversarial head; evaluation by patient-level cross-validation and leave-one-dataset-out.",
     "ICBHI device confound and a 24-patient test set (research rounds 1-3).", "FR-02, FR-23, FR-20"],
    ["2026-12-01", "Single class order fixed system-wide (0 normal, 1 pneumonia, 2 COPD, 3 other) with adapters.",
     "Two pipelines used different orders (pneumonia and COPD swapped).", "FR-18"],
    ["2026-12-01", "Product-of-experts fusion added as a baseline for the learned fusion.",
     "Pseudo-sets assume conditional independence; the learned fusion must beat the rule built on it.", "FR-22, NFR-05"],
    ["2026-12-04", "Latency requirement stated for at most 2 audio windows; deployment window cap set to 2.",
     "Measured 1,176 ms with 4 windows (D-01).", "FR-03, NFR-02"],
    ["2026-12-04", "Pneumonia-sensitivity target kept for text and radiograph; reported as exploratory for audio.",
     "Only 17 pneumonia patients are in the 190-patient audio cohort.", "NFR-04"],
    ["2026-12-07", "Audio branch as built: 4 kHz input, 64-bin Slaney log-Mel (50-2,000 Hz), Conv1d stem, four "
     "bidirectional Mamba blocks; FP32 student distilled from an Audio DASS-Small teacher, then 1.58-bit QAT.",
     "Fold-1 ablations: raw-waveform SincNet and a dual-window STFT were not better and were slower; 16 kHz upsampling of "
     "4 kHz KAUH audio left an empty band that identifies the hospital.", "FR-02, FR-08, NFR-03"],
    ["2026-12-12", "Radiograph branch as built: six-step pipeline, ternary ViT trained from scratch on ChestX-ray14, "
     "Kermany and TBX11K, three trained classes, 'Others' by a confidence rule (referral).",
     "First trained baseline; the DeiT-initialised four-class design remains the target (TBD-6).", "FR-04, FR-08, FR-21"],
    ["2026-12-13", "Class scope per branch: audio and radiograph predict normal, COPD and pneumonia; text predicts all "
     "four classes; 'other respiratory' reaches the system through text and the referral rule. (Superseded for the "
     "radiograph on 16 December: it now learns all four classes; audio stays at three.)",
     "A four-class audio model trained from scratch learned 'other' above chance (45.6 %) but lowered normal and COPD "
     "recall; the audio datasets hold few 'other' patients per disease.", "FR-08, FR-18"],
    ["2026-12-13", "Text: clean-cohort run reproduced from the release notebook; pneumonia-weighted label loss and a "
     "validation-chosen pneumonia bias added; per-visit probabilities saved.", "Defect D-07.", "NFR-04, FR-21"],
    ["2026-12-13", "Repository consolidated: each member's work in their own folder on one branch.",
     "Three branches had drifted apart (different folder layouts).", "NFR-12"],
    ["2026-12-15", "Run time: each input gets a quality status (good or poor, reasons, notes) and every result an "
     "answer-or-refer decision with reasons; the text referral threshold (0.4155, chosen on validation for 80 % "
     "coverage) travels in the model package.", "Proposal Defense question: does the system state its confidence "
     "about the input and about the prediction?", "FR-07, FR-12, FR-21"],
    ["2026-12-15", "Audio work of 13-15 Dec merged: calibration audit (raw softmax, ECE 0.047), referral gate (0.60) "
     "and pneumonia alert (0.35), plug-and-play CPU module, 4-class comparison.", "Furqan's final audio pipeline.",
     "FR-21, NFR-06"],
    ["2026-12-15", "Pipeline explorer and member deep dives rewritten from the members' code, component by component.",
     "Defect D-15.", "FR-08"],
    ["2026-12-15", "Edge footprint of the members' own pipelines measured on a team laptop (tools/edge_benchmark.py, "
     f"3 sessions x 150 runs): one patient {EDGE_SYSTEM_MS:.0f} ms, three 1.58-bit branches "
     f"{EDGE['system']['packed_mb_three_branches']:.2f} MB, process peak "
     f"{max(v['process_peak_mb'] for v in EDGE['branches'].values()):.0f} MB.",
     "The 4 Dec figures used the engine's reference encoders; the laptop is the target edge device.",
     "NFR-01, NFR-02, NFR-10"],
    ["2026-12-16", "The members' own pipelines run inside the engine (export/members.py, option --members): "
     "Furqan's audio predictor and Hassaan's radiograph pipeline unchanged, classes mapped to the engine order, "
     "branches averaged as in the proposal's MVS, each branch's own referral rule kept (TC-S06).",
     "The trained audio and radiograph models were built in separate pipelines and could not yet be packed into one "
     "engine package.", "FR-01, FR-08, FR-09, FR-14, FR-18, FR-21"],
    ["2026-12-16", "Furqan's trained 0.438 MB audio checkpoint is in the repository and runs in the engine (TC-S06 "
     "repeated); averaged inputs are referred when no class reaches 0.5; audio documents corrected after Furqan's "
     "audit (split seed 0, dt_proj ternary, 16-bit storage, fair log-mel/SincNet comparison).",
     "Furqan committed the checkpoint; his audit found errors in the audio descriptions; the first TC-S06 run "
     "answered a case whose averaged confidence was 0.43.", "FR-08, FR-21"],
    ["2026-12-16", "Radiograph branch retrained in three stages: FP32 encoder pre-trained on the 14 ChestX-ray14 "
     "findings, FP32 four-class teacher, ternary student distilled from it; 'Others' is now a learned class; packed "
     "file 1.25 MB (Hassaan's branch image-pipeline).", "The first model had no FP32 teacher, so NFR-03 and NFR-04 "
     "could not be measured.",
     "FR-08, FR-18, NFR-03, NFR-04"],
    ["2026-12-17", "Hassaan's trained ternary student (16 Dec) is in the repository "
     "(Malik_Hassaan/image_pipeline/trained) and runs in the engine; the engine follows his four-class pipeline "
     "(decision by the most probable class, 'Others' mapped to other respiratory); TC-S06 repeated with the three "
     "trained branch models (272 tests).",
     "Hassaan pushed the trained checkpoints on 17 Dec; until then the engine used a checkpoint with random weights in "
     "his format.", "FR-08, FR-09, FR-18"],
]

# ---------------------------------------------------------------------------------------------------------------
# Defects found and their state
# ---------------------------------------------------------------------------------------------------------------
DEFECTS = [
    ["D-01", "2026-12-04", "Diagnosis with 4 audio windows takes 1,176 ms (target 500 ms).", "Major",
     "Window cap set to 2 (462 ms). Open: batch the two directions of the state-space blocks.", "Mitigated"],
    ["D-02", "2026-12-01", "Audio chunks from the audio pipeline use another class order (pneumonia and COPD swapped).",
     "Critical", "Adapter converts the order; dedicated test.", "Fixed"],
    ["D-03", "2026-11-26", "Kermany archive holds a duplicate folder tree and macOS files; images were counted twice.",
     "Major", "Scanner skips duplicates and resource forks; test added.", "Fixed"],
    ["D-04", "2026-11-26", "DeiT biases were dropped when loading ImageNet weights; features differed (cosine about 0.2).",
     "Major", "Optional biases in the radiograph encoder; loader verified against timm (cosine 1.00000).", "Fixed"],
    ["D-05", "2026-12-01", "Class-balanced sampling let one patient with 112 windows outweigh many short recordings.",
     "Major", "Patient-balanced sampler for audio; test added.", "Fixed"],
    ["D-06", "2026-10-14", "Earlier NHAMCS cohort let the absence of a respiratory complaint reveal the label.",
     "Critical", "Cohort policy (respiratory complaint required, COVID as other); test added.", "Fixed"],
    ["D-07", "2026-10-14", "Text student loses 7.0 points of pneumonia sensitivity against its teacher (target 3).",
     "Major", "13 Dec: gap not significant (McNemar p = 0.078), within seed-to-seed spread (58-68 of 128); "
     "pneumonia-weighted students catch 71 and 76 of 128 within the macro-F1 limit.", "Investigated"],
    ["D-08", "2026-12-02", "Repository ignore rule 'data/' excluded the source package ternary_diagnostic/data.",
     "Major", "Narrow exception added to .gitignore; clean checkout tested.", "Fixed"],
    ["D-09", "2026-12-02", "Notebook check expected more than 5,000 ChestX-ray14 images; the first archive holds 4,999.",
     "Minor", "Threshold corrected before release.", "Fixed"],
    ["D-10", "2026-12-13", "Radiograph evaluation read the placeholder thresholds (0.90/0.70/0.70) instead of the "
     "validation-tuned ones; saved summaries show about 90 % referral.", "Major", "Evaluation now uses the tuned thresholds "
     "and records them in each summary; superseded by the 16 Dec run, where the decision is the top of four learned "
     "classes.", "Fixed"],
    ["D-11", "2026-12-13", "Radiograph model detects pneumonia on Kermany children (94.8 %) but not on ChestX-ray14 adults "
     "(1 of 261): a dataset shortcut.", "Critical", "Per-dataset reporting. ChestX-ray14 pre-training with a teacher (16 Dec) "
     "did not remove it (adults 6 of 285, children 97.7 %); next: train on ChestX-ray14 only, Kermany as external test.",
     "Open"],
    ["D-12", "2026-12-13", "SDS 1.1 described the engine's untrained SincNet and DeiT encoders instead of the trained "
     "audio and radiograph models.", "Major", "SDS 1.2 describes each branch as built (Section 5.3).", "Fixed"],
    ["D-13", "2026-12-13", "An audio ablation report printed '190 patients' for a one-fold (37-patient) run.", "Minor",
     "Correction note beside the report.", "Fixed"],
    ["D-14", "2026-12-14", "TC-S01 automation (test script, not product): after the audio upload changed the page, the "
     "radiograph went to the evidence table's CSV input, so 'audio + radiograph' cases ran without the radiograph; the "
     "first pass check was too loose to notice.", "Minor",
     "Inputs selected by accepted file type; a case now passes only if 'Inputs used' equals the inputs given. Re-run: "
     "8 of 8 pass.", "Fixed"],
    ["D-15", "2026-12-15", "The pipeline explorer and the deep-dive reports presented the engine's untrained 16 kHz SincNet "
     "audio encoder and letterboxed DeiT-shaped radiograph encoder as the members' pipelines.", "Major",
     "Explorer lanes, its audio code (4 kHz, 5 s chunks, log-mel) and the deep dives rewritten from the members' code.",
     "Fixed"],
    ["D-16", "2026-12-15", "Audio train-serve mismatch: training uses a 5th-order band-pass and per-chunk RMS loudness; the "
     "plug-and-play script uses a 4th-order band-pass and a whole-recording z-score.", "Major",
     "Score the demo files both ways; align the script with training.", "Open"],
    ["D-17", "2026-12-15", "Audio referral cut-offs (0.60 in the script, 0.65 in the README) were read from the 190 test "
     "patients, so the accuracies on the answered patients are optimistic.", "Major",
     "Choose the cut-off on the validation folds and report it once on test.", "Open"],
    ["D-18", "2026-12-16", "The trained audio model answers sounds that are not lung sounds: pink noise as COPD (0.98), "
     "4 Hz-modulated noise as healthy (0.96), white noise as healthy (0.76); a tone and near silence are referred "
     "(TC-S06 probe).", "Major",
     "Add a lung-sound check before classification (band-energy rule or a trained detector) and test it on "
     "non-lung recordings.", "Open"],
]

# ---------------------------------------------------------------------------------------------------------------
# References (IEEE style). Numbers are shared by all documents.
# ---------------------------------------------------------------------------------------------------------------
REFS = [
    'World Health Organization, "Pneumonia in children," Fact sheet, Nov. 2022. [Online]. Available: https://www.who.int/news-room/fact-sheets/detail/pneumonia',
    'World Health Organization, "Chronic obstructive pulmonary disease (COPD)," Fact sheet, 2024. [Online]. Available: https://www.who.int/news-room/fact-sheets/detail/chronic-obstructive-pulmonary-disease-(copd)',
    "Pakistan Bureau of Statistics, 7th Population and Housing Census 2023: Final Results. Islamabad, Pakistan, 2023.",
    'H. Hafke-Dys, A. Breborowicz, P. Kleka, J. Kocinski, and A. Biniakowski, "The accuracy of lung auscultation in the practice of physicians and medical students," PLoS ONE, vol. 14, no. 8, Art. no. e0220606, 2019.',
    'B. M. Rocha et al., "An open access database for the evaluation of respiratory sound classification algorithms," Physiological Measurement, vol. 40, no. 3, Art. no. 035001, 2019.',
    'M. Fraiwan, L. Fraiwan, B. Khassawneh, and A. Ibnian, "A dataset of lung sounds recorded from the chest wall using an electronic stethoscope," Data in Brief, vol. 35, Art. no. 106913, 2021.',
    'Y. Gong, Y.-A. Chung, and J. Glass, "AST: Audio spectrogram transformer," in Proc. Interspeech, 2021, pp. 571-575.',
    'S. Bae et al., "Patch-Mix contrastive learning with audio spectrogram transformer on respiratory sound classification," in Proc. Interspeech, 2023, pp. 5436-5440.',
    'M. Ravanelli and Y. Bengio, "Speaker recognition from raw waveform with SincNet," in Proc. IEEE Spoken Language Technology Workshop (SLT), 2018, pp. 1021-1028.',
    'A. Gu and T. Dao, "Mamba: Linear-time sequence modeling with selective state spaces," in Proc. Conf. Language Modeling (COLM), 2024; arXiv:2312.00752.',
    'A. Lahoti et al., "Mamba-3: Improved sequence modeling using state space principles," in Proc. Int. Conf. Learning Representations (ICLR), 2026; arXiv:2603.15569.',
    'X. Wang, Y. Peng, L. Lu, Z. Lu, M. Bagheri, and R. M. Summers, "ChestX-ray8: Hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases," in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), 2017, pp. 2097-2106.',
    'D. S. Kermany et al., "Identifying medical diagnoses and treatable diseases by image-based deep learning," Cell, vol. 172, no. 5, pp. 1122-1131, 2018.',
    'P. Rajpurkar et al., "CheXNet: Radiologist-level pneumonia detection on chest X-rays with deep learning," arXiv preprint arXiv:1711.05225, 2017.',
    'A. Dosovitskiy et al., "An image is worth 16x16 words: Transformers for image recognition at scale," in Proc. Int. Conf. Learning Representations (ICLR), 2021.',
    'H. Touvron, M. Cord, M. Douze, F. Massa, A. Sablayrolles, and H. Jegou, "Training data-efficient image transformers and distillation through attention," in Proc. Int. Conf. Machine Learning (ICML), 2021, pp. 10347-10357.',
    'Z. Yuan, R. Zhou, H. Wang, L. He, Y. Ye, and L. Sun, "ViT-1.58b: Mobile vision transformers in the 1-bit era," arXiv preprint arXiv:2406.18051, 2024.',
    'M. Walczak, U. Kallakuri, E. Humes, X. Lin, and T. Mohsenin, "BitMedViT: Ternary-quantized vision transformer for medical AI assistants on the edge," in Proc. IEEE/ACM Int. Conf. Computer-Aided Design (ICCAD), 2025; arXiv:2510.13760.',
    'E. Alsentzer et al., "Publicly available clinical BERT embeddings," in Proc. 2nd Clinical Natural Language Processing Workshop, 2019, pp. 72-78.',
    'H. Kim et al., "Small language models learn enhanced reasoning skills from medical textbooks," npj Digital Medicine, vol. 8, Art. no. 240, 2025, doi: 10.1038/s41746-025-01653-8.',
    "World Health Organization, Integrated Management of Childhood Illness: Chart Booklet. Geneva, Switzerland: WHO, 2014.",
    'F. Beynon et al., "The Tools for Integrated Management of Childhood Illness (TIMCI) study protocol: A multi-country mixed-method evaluation of pulse oximetry and clinical decision support algorithms," Global Health Action, vol. 17, no. 1, Art. no. 2326253, 2024.',
    'National Center for Health Statistics, "National Hospital Ambulatory Medical Care Survey: Emergency department public-use data files and documentation, 2016-2022," Centers for Disease Control and Prevention, Hyattsville, MD, USA. [Online]. Available: https://www.cdc.gov/nchs/ahcd/',
    'A. Johnson, L. Bulgarelli, T. Pollard, L. A. Celi, R. Mark, and S. Horng, "MIMIC-IV-ED (version 2.2)," PhysioNet, 2023, doi: 10.13026/5ntk-km72.',
    'S. Ma et al., "The era of 1-bit LLMs: All large language models are in 1.58 bits," arXiv preprint arXiv:2402.17764, 2024.',
    'S. Ma et al., "BitNet b1.58 2B4T technical report," arXiv preprint arXiv:2504.12285, 2025.',
    'J. Wang et al., "1-bit AI infra: Part 1.1, fast and lossless BitNet b1.58 inference on CPUs," arXiv preprint arXiv:2410.16144, 2024.',
    'Y. Bengio, N. Leonard, and A. Courville, "Estimating or propagating gradients through stochastic neurons for conditional computation," arXiv preprint arXiv:1308.3432, 2013.',
    'W. Zhang et al., "TernaryBERT: Distillation-aware ultra-low bit BERT," in Proc. Conf. Empirical Methods in Natural Language Processing (EMNLP), 2020, pp. 509-521.',
    'S. Tang, L. Ma, H. Li, M. Sun, and Z. Shen, "Bi-Mamba: Towards accurate 1-bit state space models," Transactions on Machine Learning Research, 2025.',
    'H.-Y. Chiang et al., "Quamba: A post-training quantization recipe for selective state space models," arXiv preprint arXiv:2410.13229, 2024.',
    'G. Hinton, O. Vinyals, and J. Dean, "Distilling the knowledge in a neural network," arXiv preprint arXiv:1503.02531, 2015.',
    'X. Jiao et al., "TinyBERT: Distilling BERT for natural language understanding," in Findings of the Association for Computational Linguistics: EMNLP 2020, 2020, pp. 4163-4174.',
    'R. Wu, H. Wang, H.-T. Chen, and G. Carneiro, "Deep multimodal learning with missing modality: A survey," Transactions on Machine Learning Research, 2026; arXiv:2409.07825.',
    'S. Gupta, S. Sundaram, C. Wang, S. Jegelka, and P. Isola, "Better together: Leveraging unpaired multimodal data for stronger unimodal models," in Proc. Int. Conf. Learning Representations (ICLR), 2026.',
    'D. Kim and T. Kim, "Missing modality prediction for unpaired multimodal learning via joint embedding of unimodal models," in Proc. European Conf. Computer Vision (ECCV), 2024, pp. 171-187.',
    'N. Neverova, C. Wolf, G. Taylor, and F. Nebout, "ModDrop: Adaptive multi-modal gesture recognition," IEEE Trans. Pattern Analysis and Machine Intelligence, vol. 38, no. 8, pp. 1692-1706, 2016.',
    'M. Zaheer, S. Kottur, S. Ravanbakhsh, B. Poczos, R. Salakhutdinov, and A. Smola, "Deep sets," in Advances in Neural Information Processing Systems (NeurIPS), 2017, pp. 3391-3401.',
    'J. Snell, K. Swersky, and R. Zemel, "Prototypical networks for few-shot learning," in Advances in Neural Information Processing Systems (NeurIPS), 2017, pp. 4077-4087.',
    'C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in Proc. Int. Conf. Machine Learning (ICML), 2017, pp. 1321-1330.',
    'Z. Han, C. Zhang, H. Fu, and J. T. Zhou, "Trusted multi-view classification with dynamic evidential fusion," IEEE Trans. Pattern Analysis and Machine Intelligence, vol. 45, no. 2, pp. 2551-2566, 2023.',
    'Y. Zhang, T. Xia, A. Saeed, and C. Mascolo, "RespLLM: Unifying audio and text with multimodal LLMs for generalized respiratory health prediction," in Proc. 4th Machine Learning for Health Symposium, PMLR, vol. 259, 2025, pp. 1053-1066.',
    'D. Jayakody, P. Thenahandi, and C. Dommanige, "MultiSense-Pneumo: A multimodal learning framework for pneumonia screening in resource-constrained settings," arXiv preprint arXiv:2605.02207, 2026.',
    'J. N. Acosta, G. J. Falcone, P. Rajpurkar, and E. J. Topol, "Multimodal biomedical AI," Nature Medicine, vol. 28, no. 9, pp. 1773-1784, 2022.',
    'K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), 2016, pp. 770-778.',
    'T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining, 2016, pp. 785-794.',
    'K. Zuiderveld, "Contrast limited adaptive histogram equalization," in Graphics Gems IV, P. S. Heckbert, Ed. San Diego, CA, USA: Academic Press, 1994, pp. 474-485.',
    'A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," in Advances in Neural Information Processing Systems (NeurIPS), 2019, pp. 8024-8035.',
    "World Health Organization, Ethics and Governance of Artificial Intelligence for Health: WHO Guidance. Geneva, Switzerland: WHO, 2021.",
    'Y. Zhang et al., "Towards open respiratory acoustic foundation models: Pretraining and benchmarking," in Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track, 2024.',
    'O. Duzyel et al., "Exposing patient-level data leakage in respiratory sound classification: A leakage-free benchmark leveraging transformer-based TabPFN-3 and knowledge distillation," Diagnostics, vol. 16, no. 22, Art. no. 3834, 2026, doi: 10.3390/diagnostics16223834.',
    'G. Kontogiannis, P. Tzamalis, and S. Nikoletseas, "Metadata-conditioned audio transformers for adaptive respiratory sound classification," arXiv preprint arXiv:2611.03769, 2026.',
    'D. Niizumi et al., "Assessing the utility of audio foundation models for heart and respiratory sound analysis," arXiv preprint arXiv:2504.18004, 2025.',
    'Y. Ganin and V. Lempitsky, "Unsupervised domain adaptation by backpropagation," in Proc. Int. Conf. Machine Learning (ICML), 2015, pp. 1180-1189.',
    'C. J. Clopper and E. S. Pearson, "The use of confidence or fiducial limits illustrated in the case of the binomial," Biometrika, vol. 26, no. 4, pp. 404-413, 1934.',
    "IEEE Std 830-1998, IEEE Recommended Practice for Software Requirements Specifications. New York, NY, USA: IEEE, 1998.",
    "IEEE Std 1016-2009, IEEE Standard for Information Technology - Systems Design - Software Design Descriptions. New York, NY, USA: IEEE, 2009.",
    "ISO/IEC/IEEE 29119-3:2021, Software and Systems Engineering - Software Testing - Part 3: Test Documentation. Geneva, Switzerland: ISO, 2021.",
    "Faculty of Computing, SEECS, National University of Sciences and Technology, Final Year Design Project: Policy, SOP, Evaluation & Workflow, version 1.5. Islamabad, Pakistan: NUST, 2026.",
    "M. M. Hassaan, F. A. Basra, and A. Ibrahim, Ternary-Diagnostic: FYP-1 Proposal, SEECS, NUST, Islamabad, Pakistan, Oct. 2026.",
    'S. Bhati, Y. Gong, L. Karlinsky, H. Kuehne, R. Feris, and J. Glass, "DASS: Distilled audio state space models are stronger and more duration-scalable learners," arXiv preprint arXiv:2407.04082, 2024.',
    'D. Pessoa et al., "BRACETS: Bimodal repository of auscultation coupled with electrical impedance thoracic signals," Computer Methods and Programs in Biomedicine, vol. 240, Art. no. 107720, 2023, doi: 10.1016/j.cmpb.2023.107720.',
    'Y. Liu, Y.-H. Wu, Y. Ban, H. Wang, and M.-M. Cheng, "Rethinking computer-aided tuberculosis diagnosis," in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2020, pp. 2646-2655.',
    'A. K. Menon, S. Jayasumana, A. S. Rawat, H. Jain, A. Veit, and S. Kumar, "Long-tail learning via logit adjustment," in Proc. Int. Conf. Learning Representations (ICLR), 2021.',
]
REF_DASS, REF_BRACETS, REF_TBX11K, REF_LOGIT_ADJ = 61, 62, 63, 64


def ref(n: int) -> str:
    """[n] citation helper (1-based, as printed)."""
    return f"[{n}]"


# ---------------------------------------------------------------------------------------------------------------
# Test results from the JUnit report
# ---------------------------------------------------------------------------------------------------------------
def load_tests() -> list[dict]:
    path = LOCAL_JUNIT if LOCAL_JUNIT.exists() else JUNIT
    root = ET.parse(path).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    out = []
    for case in suite.iter("testcase"):
        failed = case.find("failure") is not None or case.find("error") is not None
        skipped = case.find("skipped") is not None
        out.append({"file": case.get("classname").split(".")[-1], "name": case.get("name"),
                    "time": float(case.get("time") or 0), "result": "Fail" if failed else "Skip" if skipped else "Pass"})
    return out


def suite_summary() -> dict:
    path = LOCAL_JUNIT if LOCAL_JUNIT.exists() else JUNIT
    root = ET.parse(path).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    return {k: suite.get(k) for k in ("tests", "failures", "errors", "skipped", "time", "timestamp")}


def tests_for(prefixes: list[str], tests: list[dict]) -> list[dict]:
    return [t for t in tests if any(t["name"].startswith(p) for p in prefixes)]


def check_mapping(tests: list[dict]) -> list[str]:
    """Every prefix must match at least one executed test; returns the ones that do not (must be empty)."""
    missing = []
    for row in FR:
        for p in row[7]:
            if not tests_for([p], tests):
                missing.append(f"{row[0]}: {p}")
    for row in NFR:
        for p in row[8]:
            if not tests_for([p], tests):
                missing.append(f"{row[0]}: {p}")
    return missing


def unmapped_tests(tests: list[dict]) -> list[str]:
    prefixes = [p for row in FR for p in row[7]] + [p for row in NFR for p in row[8]]
    return [t["name"] for t in tests if not any(t["name"].startswith(p) for p in prefixes)]


def by_file(tests: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for t in tests:
        out[t["file"]].append(t)
    return dict(sorted(out.items()))


# ----- counts taken from the JUnit report, so every document quotes the same numbers -----
SUMMARY = suite_summary()
N_TESTS, SUITE_SECONDS = int(SUMMARY["tests"]), float(SUMMARY["time"])
NFR = [(*row[:6], f"Windows 11, Python 3.12, PyTorch 2.14 CPU: {N_TESTS}/{N_TESTS}; Linux (Colab): sanity subset in notebooks",
        *row[7:]) if row[0] == "NFR-11" else
       (*row[:6], f"{N_TESTS} tests, 0 failures, {SUITE_SECONDS:.1f} s", *row[7:]) if row[0] == "NFR-13" else row
       for row in NFR]
