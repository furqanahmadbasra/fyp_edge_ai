"""TC-S06 evidence: one diagnosis through the members' own pipelines in the engine (MemberPipelineEngine).

    python g2_documents/evidence/tc_s06/run_tc_s06.py

What runs: Furqan's TernaryAudioPredictor with his trained 0.438 MB checkpoint (committed by him on 16 Dec), Hassaan's
ImagePipeline, unchanged, and the trained text student (runs_clean_2026_12_13/.../s_v2_nolayer). Hassaan's trained
radiograph file is not in the repository yet, so this run writes a radiograph checkpoint with random weights in
exactly his file format: the radiograph probabilities carry no clinical meaning. The recording and radiograph are
synthetic test files, so the run shows the integration (loading, preprocessing, class mapping, averaging, referral),
not accuracy.

A second part feeds five sounds that are not lung sounds (noise, a tone, near silence) to the trained audio model
alone and records whether it answers or refers (defect D-18).

Writes result.json (the engine's report), ood_probe.json (the second part) and run.json (what was run).
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
IMPL = HERE.parents[2] / "implementation"
TEXT_CKPT = HERE.parents[2] / "runs_clean_2026_12_13/results/s_v2_nolayer/checkpoints/students/text.pt"
sys.path.insert(0, str(IMPL))

from ternary_diagnostic.export.members import (AUDIO_DIR, IMAGE_DIR, REPO_ROOT,  # noqa: E402
                                               MemberPipelineEngine, add_member_paths,
                                               install_torchaudio_stand_in)

AUDIO_CKPT = (REPO_ROOT / "Furqan_Basra/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/"
              "outputs_of_those_ipynb_files/outputs_our_fyp_pipline/stage5b_part2_ternary_1_58bit_5fold_results_"
              "2026_12_09_09_59/best_ternary_1_58bit_audio_encoder_packed.pt")


def ood_probe() -> list[dict]:
    """Five non-lung sounds through the trained audio model alone (10 s at 4 kHz, peak 0.3)."""
    engine = MemberPipelineEngine.from_checkpoints(audio_checkpoint=str(AUDIO_CKPT), image_checkpoint=None,
                                                   text_package=None)
    sr, n = 4000, 40000
    rng = np.random.default_rng(1)
    t = np.arange(n) / sr
    f = np.fft.rfftfreq(n)
    spec = np.fft.rfft(rng.standard_normal(n))
    spec[1:] /= np.sqrt(f[1:])
    spec[0] = 0
    cases = {"white noise": rng.standard_normal(n), "pink noise": np.fft.irfft(spec, n),
             "440 Hz tone": np.sin(2 * np.pi * 440 * t),
             "noise modulated at 4 Hz": rng.standard_normal(n) * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)),
             "near silence": rng.standard_normal(n) * 1e-4}
    rows = []
    for name, x in cases.items():
        r = engine.diagnose(audio=((0.3 * x / np.max(np.abs(x))).astype(np.float32), sr))
        p = r.branch_probabilities["audio"]
        top = max(p, key=p.get)
        rows.append({"input": name, "decision": r.decision, "top_class": top, "top_probability": round(p[top], 3),
                     "referral_reasons": r.referral_reasons})
    return rows


def main() -> None:
    add_member_paths()
    install_torchaudio_stand_in()
    from step4_encoder.model import ImageBranch

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        audio_ckpt = AUDIO_CKPT
        image_ckpt = tmp / "image_best.pt"
        torch.save({"num_classes": 3, "emb_dim": 256, "encoder_kwargs": {},
                    "state_dict": ImageBranch(num_classes=3, emb_dim=256).state_dict()}, image_ckpt)
        text_pkg = tmp / "text.pt"
        subprocess.run([sys.executable, str(IMPL / "tools/build_demo_package.py"), str(TEXT_CKPT), str(text_pkg)],
                       check=True, cwd=IMPL, capture_output=True)

        wav = tmp / "recording.wav"
        t = np.arange(20 * 8000) / 8000
        sf.write(wav, (0.3 * np.sin(2 * np.pi * 0.3 * t) * rng.standard_normal(len(t)) * 0.5).astype(np.float32), 8000)
        png = tmp / "radiograph.png"
        yy, xx = np.mgrid[0:1024, 0:1024]
        img = 120 + 60 * np.sin(xx / 80.0) * np.cos(yy / 110.0) + rng.normal(0, 12, (1024, 1024))
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(png)

        argv = ["diagnose", "--members", "--audio-checkpoint", str(audio_ckpt), "--image-checkpoint", str(image_ckpt),
                "--package", str(text_pkg), "--audio", str(wav), "--image", str(png), "--age", "67", "--sex", "male",
                "--resp-rate", "26", "--spo2", "91", "--temperature", "38.4", "--heart-rate", "108", "--sbp", "132",
                "--complaint", "cough and shortness of breath"]
        out = subprocess.run([sys.executable, "-m", "ternary_diagnostic", *argv], cwd=IMPL, capture_output=True,
                             text=True, check=True).stdout
    result = json.loads(out)
    (HERE / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    probe = ood_probe()
    (HERE / "ood_probe.json").write_text(json.dumps(probe, indent=2), encoding="utf-8")
    (HERE / "run.json").write_text(json.dumps({
        "date": "2026-12-16",
        "command": "python -m ternary_diagnostic " + " ".join(a if not a.endswith((".pt", ".wav", ".png")) else
                                                              "<" + Path(a).name + ">" for a in argv),
        "audio_branch": f"Furqan's TernaryAudioPredictor ({AUDIO_DIR.relative_to(HERE.parents[3]).as_posix()}), "
                        "his trained 0.438 MB packed checkpoint (stage5b_part2 ... 2026_12_09_09_59)",
        "image_branch": f"Hassaan's ImagePipeline ({IMAGE_DIR.relative_to(HERE.parents[3]).as_posix()}), random "
                        "weights in his checkpoint format, his tuned thresholds",
        "text_branch": "trained text student, runs_clean_2026_12_13/results/s_v2_nolayer",
        "inputs": "synthetic 20 s recording at 8 kHz; synthetic 1024 x 1024 radiograph; typed triage record",
        "ood_probe": "five non-lung sounds, 10 s at 4 kHz, through the trained audio model alone (ood_probe.json)",
    }, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(json.dumps(probe, indent=2))


if __name__ == "__main__":
    main()
