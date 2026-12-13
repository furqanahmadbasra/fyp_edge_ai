# Plug-and-Play Clinical Audio Inference (`1.58-Bit` Ternary Mamba · `0.438 MB`)

This folder contains the **standalone, offline, CPU-ready** audio encoder for your real clinic app and multimodal fusion (Chest X-Ray + Clinical Text + Audio).

## 1. Quick 5-Line Integration for Teammates
```python
from audio_inference import predict_audio_patient

result = predict_audio_patient("patient_lung_sound.wav", confidence_threshold=0.60)

print(result["diagnosis"])        # "Healthy", "COPD", "Pneumonia", or "UNCERTAIN_REFER_TO_DOCTOR"
print(result["confidence_pct"])   # e.g. 86.2 (%)
print(result["refer_to_doctor"])  # True / False
print(result["probabilities"])    # {"Healthy": 0.075, "COPD": 0.862, "Pneumonia": 0.063}
print(len(result["embedding_256"]))  # 256 (ready for multimodal fusion!)
```

## 2. How to Run From Terminal (or Double-Click)
- **1-Click Demo:** Double-click `run_plug_and_play_demo.bat` (runs on 6 real test `.wav` files on CPU and saves JSON + TXT into `./results/`).
- **Custom Patient `.wav` File(s):**
  ```powershell
  python audio_inference.py --wav path\to\recording1.wav path\to\recording2.wav --threshold 0.60
  ```

## 3. Built-In Clinical Safety Features
1. **Any Sample Rate Accepted:** Automatically resamples (`44.1 / 16 / 8 / 4 kHz → 4,000 Hz`), applies `100–1,950 Hz` zero-phase Butterworth denoising, and zero-pads `5.0s` chunks.
2. **Temperature-Scaled Confidence:** Auto-loads optimal `T*` from `../stage5b_part2_calibration_and_ece_audit/results/calibration_ece_summary.json` (or defaults cleanly to `T = 1.0`, verified `ECE = 0.047`).
3. **"Not Sure → Refer to Doctor" Safety Gate:** If `confidence < 60%`, refuses to guess and outputs `"UNCERTAIN_REFER_TO_DOCTOR"` with a clear referral reason.
4. **Pneumonia Safety Flag:** Even when predicting Healthy/COPD, flags `refer_to_doctor = True` if `P(Pneumonia) >= 35%`.
5. **Multimodal Ready:** Always outputs the exact **`256`-dim audio embedding** alongside the clinical prediction in **`< 50 ms` on a laptop CPU**.
