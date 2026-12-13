# Ravanelli & Bengio (2018) — SincNet & Alternative Frontend Comparisons (Why We Tested Raw Audio & Why `4 kHz` Slaney Log-Mel Won)

## 1. Paper Info
- **Primary Paper:** *Speaker Recognition from Raw Waveform with SincNet* — Mirco Ravanelli & Yoshua Bengio (*IEEE SLT 2018*, [arXiv:1808.00158](https://arxiv.org/abs/1808.00158))
- **Respiratory Raw-Audio Adaptation:** *Multi-task learning neural networks for breath sound detection and classification in pervasive healthcare* — Dat Tran-Anh et al. (*Pervasive and Mobile Computing*, 2022, [DOI: 10.1016/j.pmcj.2022.101685](https://doi.org/10.1016/j.pmcj.2022.101685) | [PMC9419997](https://pmc.ncbi.nlm.nih.gov/articles/PMC9419997/))
- **Time-Frequency Comparison Study:** *A comparative study of the spectrogram, scalogram, melspectrogram and gammatonegram...* — Z. Neili & K. Sundaraj (*Biomedical Engineering*, 2022, [DOI: 10.1515/bmt-2022-0180](https://doi.org/10.1515/bmt-2022-0180) | [PubMed: 35926850](https://pubmed.ncbi.nlm.nih.gov/35926850/))
- **Local PDF:** [Ravanelli_2018_SincNet_Raw_Waveform.pdf](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/02_spectrogram_and_cnn_stem_choices/Ravanelli_2018_SincNet_Raw_Waveform.pdf)

---

## 2. What These Papers Argued (In Simple English)
- **SincNet (Ravanelli & Bengio, 2018):** Instead of using fixed hand-crafted spectrograms (like Mel), feed raw 1D audio straight into parameterized `sinc` bandpass filters whose low/high cutoff frequencies (`f1, f2`) are learned by backpropagation. Originally designed for **`16 kHz` human speech (`0–8 kHz`)**.
- **Tran-Anh et al. (2022) & Neili & Sundaraj (2022):** Explored raw-waveform `SincNet`, Wavelet Scalograms, and Gammatonegrams on ICBHI to avoid default speech-Mel bias.

---

## 3. Why We Read Them & What Our Controlled `4 kHz` Experiments Proved
1. **Why We Initially Tried `SincNet`:** Based on Ravanelli (2018) and Tran-Anh (2022), we tested `SincNet` early in our FYP, and later even built a **properly fixed `4 kHz` `SincNet`** (`k=251`, $\Delta f = 15.94\text{ Hz}$, smooth `sqrt` envelope, `GroupNorm` CNN) where cutoffs genuinely adapted by `24–27 Hz`!
2. **Hard Proof Why `4 kHz` Slaney Log-Mel Still Won:** On our exact same `37` unseen Fold 1 patients (`0` leakage):
   - **Fixed `4 kHz` `SincNet` + Mamba:** `78.38%` Acc | `0.6518` F1 | `0.8884` AUROC | **`110.3 ms` CPU** (and `aten::sinc` breaks ONNX export!).
   - **Fixed `4 kHz` `SincNet` + `Transformer v3`:** `72.97%` Acc | `0.6601` F1 | **`55.0%` COPD recall** (missed 9 of 20 COPD patients!).
   - **OUR `4 kHz` Slaney Log-Mel (`50–2,000 Hz`, strictly linear `< 1 kHz`) + Distilled Mamba (`Stage 5A` / `Stage 5B-2`):** **`86.49%` Acc | `0.8322` F1 | `0.9443` AUROC | `100%` Pneumonia | `34.0–47.7 ms` CPU!**
3. **Scientific Takeaway:** On `190` noisy multi-hospital patients, raw waveform phase is mostly hospital/stethoscope noise — smart denoising via **`50–2,000 Hz` Slaney Log-Mel** beats raw `SincNet` on accuracy, speed (`3×` faster), and edge exportability!
