# Final Classification Goals for the Audio Pipeline

Based on the requirements for our FYP (Ternary-Diagnostic system), the final objective of the audio processing pipeline is to classify the processed lung sounds into one of **four distinct categories**. 

This simplified 4-class approach allows the AI to provide a highly focused and clinically actionable output.

## The 4 Target Classes

1. **Normal**
   * **Meaning:** Healthy lungs.
   * **Description:** No respiratory abnormalities or problems were detected in the audio recording.

2. **COPD (Chronic Obstructive Pulmonary Disease)**
   * **Meaning:** Positive for COPD.
   * **Description:** The system detected specific acoustic patterns (such as wheezes or crackles) that strongly match the profile for COPD.

3. **Pneumonia**
   * **Meaning:** Positive for Pneumonia.
   * **Description:** The system detected acoustic patterns strongly matching the profile for Pneumonia.

4. **Others**
   * **Meaning:** Unspecified respiratory anomaly.
   * **Description:** The lungs are *not* healthy (anomalies were detected), but the patterns do not match the specific profiles of COPD or Pneumonia. This acts as an out-of-scope catch-all to alert the user that there is a problem requiring further medical investigation, even if it is not one of our primary target diseases.
