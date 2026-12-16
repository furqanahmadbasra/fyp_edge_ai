# TC-S06: the members' pipelines in the engine (16 Dec 2026)

`run_tc_s06.py` runs one diagnosis through `MemberPipelineEngine`
(`implementation/ternary_diagnostic/export/members.py`), started from the command line with `--members`:

| Input | Runs through | Weights |
|---|---|---|
| Recording (synthetic, 20 s, 8 kHz) | Furqan's `TernaryAudioPredictor`, unchanged | random, in his packed 2-bit format |
| Radiograph (synthetic, 1024 x 1024) | Hassaan's `ImagePipeline`, unchanged, with his tuned thresholds | random, in his checkpoint format |
| Triage record (typed) | text branch of the package | trained student (`runs_clean_2026_12_13/.../s_v2_nolayer`) |

- `result.json` is the engine's report.
- `run.json` records what was run.

The audio and radiograph probabilities have no clinical meaning, because their trained files have not yet been
handed over for integration. The run shows that the members' code loads, preprocesses, maps classes, averages and refers inside the
engine. It shows nothing about accuracy.

To use the trained models, the commands are the same with the real checkpoint files. The run needs Furqan's
`best_ternary_1_58bit_audio_encoder_packed.pt` and Hassaan's `image_best.pt`:

```
python -m ternary_diagnostic app --members --audio-checkpoint <audio file> --image-checkpoint <image file> --package text.pt
```

The automated version of this check is `implementation/tests/test_member_pipelines.py` (10 tests).
