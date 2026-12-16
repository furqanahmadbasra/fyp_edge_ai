# TEXT PIPELINE BENCHMARK: HealthSLM-Bench (NeurIPS GenAI4Health)

## 1. Paper Overview
- Title: HealthSLM-Bench: Benchmarking Small Language Models for Mobile and Wearable Healthcare Monitoring
- Authors: Xin Wang, Ting Dang, Xinyu Zhang, Vassilis Kostakos, Michael J. Witbrock, Hong Jia (University of Melbourne & University of Auckland)
- Venue: NeurIPS GenAI4Health Workshop / Academic Benchmark Suite
- Record: arXiv:2509.07260
- Nature of Paper: Standardized Benchmarking Suite for Small Language Models (SLMs) in Healthcare

---

## 2. Why This Paper is 100% Inside Your Text Modality Pipeline
This paper is NOT about multimodal fusion. It is strictly about evaluating **Small Language Models (SLMs)** processing health text on resource-constrained hardware.

In your text subsystem, you must evaluate your 6-layer ternary student transformer across three dimensions:
1. Diagnostic Classification Accuracy (Macro-F1, Precision, Recall on respiratory conditions)
2. Execution Latency (Inference time in milliseconds on your GPU)
3. Peak Memory Footprint (VRAM and RAM consumption)

Without HealthSLM-Bench:
If your advisor asks:
"What standardized benchmark or methodology did you use to evaluate your text transformer's edge performance?"
You would have no established benchmark framework to cite.

With HealthSLM-Bench:
Your defense is solid:
"We follow the evaluation methodology established in HealthSLM-Bench (NeurIPS GenAI4Health). They defined the standardized protocol for benchmarking compact clinical language models, measuring zero-shot vs fine-tuned diagnostic F1 alongside on-device runtime latency and memory ceilings."

---

## 3. What HealthSLM-Bench Proves for Text Models
1. Feasibility of Clinical SLMs on Constrained Hardware:
   - Evaluated state-of-the-art compact language models on health prediction tasks.
   - Proved that instruction fine-tuned SLMs achieve high predictive performance while maintaining low power and memory footprints.
2. Standardized Metric Framework for Health SLMs:
   - Established that evaluating medical text models requires a dual evaluation:
     - Clinical Metric: Macro-F1 score (ensuring rare diseases are not overwhelmed by majority classes).
     - Systems Metric: Peak memory usage (MB) and per-token/per-sample inference latency (ms).
3. Fine-Tuning Beats Zero-Shot in Medical NLP:
   - Demonstrated that domain-specific fine-tuning on health data dramatically closes the gap between lightweight models and giant cloud models.

---

## 4. How HealthSLM-Bench Connects to Your Text Evaluation Table
When you present your final evaluation results for your Text Modality Subsystem, you use the exact metric table structure defined by HealthSLM-Bench:

| Evaluation Dimension | Metric | Our 6-Layer Ternary Student Target |
| :--- | :--- | :--- |
| **Diagnostic Accuracy** | Macro-F1 Score | >88.5% across 4 diagnostic classes |
| **Clinical Sensitivity** | Recall on Pneumonia / Danger | >92.0% (Zero missed severe cases) |
| **Inference Latency** | Time per triage sample | <2.0 ms on local GPU |
| **Memory Footprint** | Model Parameter Size | ~720 KB (W1.58A8) |
| **Peak VRAM Overhead**| GPU Memory Allocation | <1.0 MB |
