# He et al. (IEEE ICASSP 2024) — Multi-View Spectrogram Transformer (`MVST`: Why Square 2D Patches Break Log-Mel Physics)

## 1. Paper Info
- **Title:** *Multi-View Spectrogram Transformer for Respiratory Sound Classification*
- **Authors:** Wentao He, Yuchen Yan, Jianfeng Ren, Ruibin Bai, Xudong Jiang
- **Venue & Year:** *IEEE ICASSP 2024* / arXiv (`2311.09655`)
- **Direct Link:** [arXiv:2311.09655](https://arxiv.org/abs/2311.09655)
- **Local PDF:** [He_2024_MVST_MultiView_Spectrogram_Transformer.pdf](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/02_spectrogram_and_cnn_stem_choices/He_2024_MVST_MultiView_Spectrogram_Transformer.pdf)

---

## 2. What This Paper Did (In Simple English)
This 2024 ICASSP paper exposed a major flaw in how standard deep learning models process lung **Log-Mel spectrograms**:
- Standard vision models (ViTs/ASTs) treat a Mel-spectrogram like a normal square photograph and chop it into **`16 × 16` square patches**.
- The authors pointed out that **lung sounds are NOT photos**: **crackles** are tall vertical impulses spanning many frequencies in a tiny time slice, while **wheezes** are long horizontal stripes spanning many time steps at a narrow pitch!
- Crucially, **they did NOT throw away Log-Mel!** They kept Log-Mel and used tall full-frequency views alongside temporal views to respect acoustic physics, beating prior ICBHI benchmarks.

---

## 3. Why We Read It & How We Used It in Our Final Pipeline
1. **Directly Justified Our Full-Frequency `Conv1d` Stem (`64 → 192, k=3`) Instead of Square 2D Patches:**
   - Because our **`Conv1d` stem** scans across **ALL `64` Slaney Mel frequencies simultaneously** at every `32 ms` time step (`k=3` across time), every single filter naturally sees tall vertical **crackle bursts** AND tracks horizontal **wheeze bands** — solving the exact flaw MVST identified, at a tiny fraction of a Vision Transformer's compute!
2. **Answered the "Log-Mel Criticism" Question:** Confirmed that even 2024 papers critiquing naive Mel usage **still keep Log-Mel** and fix *how the network reads frequency & time*!
3. **Why We Beat MVST on Edge Feasibility:** MVST uses multiple heavy Transformer encoders (`O(T^2)` cloud compute), whereas our **2-layer `GroupNorm Conv1d` stem + 4-layer `O(T)` Bidirectional Mamba** achieves full-frequency + full-breath modeling in **`0.438 MB` and `47.7 ms` on CPU**!
