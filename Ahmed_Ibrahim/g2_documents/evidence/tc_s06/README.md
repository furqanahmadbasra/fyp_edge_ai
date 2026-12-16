# TC-S06: the members' pipelines in the engine (16 Dec 2026)

`run_tc_s06.py` runs one diagnosis through `MemberPipelineEngine`
(`implementation/ternary_diagnostic/export/members.py`), started from the command line with `--members`:

| Input | Runs through | Weights |
|---|---|---|
| Recording (synthetic, 20 s, 8 kHz) | Furqan's `TernaryAudioPredictor`, unchanged | **trained**: his 0.438 MB packed 1.58-bit checkpoint, committed on 16 Dec |
| Radiograph (synthetic, 1024 x 1024) | Hassaan's `ImagePipeline`, unchanged, with his tuned thresholds | random, in his checkpoint format (trained file not yet handed over) |
| Triage record (typed) | text branch of the package | trained student (`runs_clean_2026_12_13/.../s_v2_nolayer`) |

- `result.json` is the engine's report. The audio branch says "normal" at 0.78, the radiograph branch "normal" at 0.46
  (random weights) and the text branch "pneumonia" at 0.66. After averaging, the top class is "normal" at only 0.43,
  so the case is **referred** ("after averaging the inputs no class reaches 0.50"). The run took 220 ms.
- `ood_probe.json` feeds five sounds that are not lung sounds to the trained audio model alone:

| Input (10 s, 4 kHz) | Decision | Top class |
|---|---|---|
| White noise | answer | normal, 0.76 |
| Pink noise | answer | COPD, 0.98 |
| 440 Hz tone | refer | pneumonia, 0.52 |
| Noise modulated at 4 Hz | answer | normal, 0.96 |
| Near silence | refer | normal, 0.56 |

  Three of the five non-lung sounds get a confident answer. This is defect **D-18** (open): nothing checks that a
  recording is a lung sound before it is classified.
- `run.json` records what was run.

The recording and radiograph are synthetic, so the run shows the integration (loading, preprocessing, class mapping,
averaging, referral), not accuracy. The radiograph probabilities have no clinical meaning until Hassaan's `image_best.pt`
is handed over; the command is then the same:

```
python -m ternary_diagnostic app --members --audio-checkpoint <audio file> --image-checkpoint <image file> --package text.pt
```

The automated version of this check is `implementation/tests/test_member_pipelines.py` (13 tests, two of them on
Furqan's trained checkpoint, including the D-18 pink-noise case).
