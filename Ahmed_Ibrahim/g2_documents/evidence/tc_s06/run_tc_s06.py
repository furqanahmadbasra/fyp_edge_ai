"""TC-S06 evidence: one diagnosis through the members' own pipelines in the engine (MemberPipelineEngine).

    python g2_documents/evidence/tc_s06/run_tc_s06.py

What runs: Furqan's TernaryAudioPredictor and Hassaan's ImagePipeline, unchanged, and the trained text student
(runs_clean_2026_12_13/.../s_v2_nolayer). The trained audio and radiograph files are not in the repository yet, so
this run writes checkpoints with random weights in exactly their file formats: the audio and radiograph
probabilities below carry no clinical meaning; the run shows the integration (loading, preprocessing, class mapping,
averaging, referral), not accuracy. The recording and radiograph are synthetic test files.

Writes result.json (the engine's report) and run.json (what was run) next to this script.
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

from ternary_diagnostic.export.members import (AUDIO_DIR, IMAGE_DIR, add_member_paths,  # noqa: E402
                                               install_torchaudio_stand_in)


def pack_2bit(q: torch.Tensor) -> torch.Tensor:
    codes = (q.reshape(-1) + 1).to(torch.uint8)
    codes = torch.cat([codes, torch.ones((-len(codes)) % 4, dtype=torch.uint8)]).reshape(-1, 4)
    return codes[:, 0] | (codes[:, 1] << 2) | (codes[:, 2] << 4) | (codes[:, 3] << 6)


def main() -> None:
    add_member_paths()
    install_torchaudio_stand_in()
    from step4_encoder.model import ImageBranch
    from ternary_mamba_model import BitConv1d, BitLinear, TernaryStudentMamba

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        audio = TernaryStudentMamba(num_classes=3, d_model=192, d_state=16, n_layers=4, emb_dim=256)
        tern = {f"{n}.weight" for n, m in audio.named_modules() if isinstance(m, (BitLinear, BitConv1d))}
        packed, fp16 = {}, {}
        for name, v in audio.state_dict().items():
            if name in tern:
                g = v.abs().mean().clamp(min=1e-5)
                packed[name] = {"packed": pack_2bit((v / g).round().clamp(-1, 1)), "shape": list(v.shape),
                                "gamma": g.half()}
            else:
                fp16[name] = v.half() if v.is_floating_point() else v
        audio_ckpt = tmp / "best_ternary_1_58bit_audio_encoder_packed.pt"
        torch.save({"packed_ternary": packed, "fp16_tensors": fp16}, audio_ckpt)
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
    (HERE / "run.json").write_text(json.dumps({
        "date": "2026-12-16",
        "command": "python -m ternary_diagnostic " + " ".join(a if not a.endswith((".pt", ".wav", ".png")) else
                                                              "<" + Path(a).name + ">" for a in argv),
        "audio_branch": f"Furqan's TernaryAudioPredictor ({AUDIO_DIR.relative_to(HERE.parents[3]).as_posix()}), "
                        "random weights in his packed format",
        "image_branch": f"Hassaan's ImagePipeline ({IMAGE_DIR.relative_to(HERE.parents[3]).as_posix()}), random "
                        "weights in his checkpoint format, his tuned thresholds",
        "text_branch": "trained text student, runs_clean_2026_12_13/results/s_v2_nolayer",
        "inputs": "synthetic 20 s recording at 8 kHz; synthetic 1024 x 1024 radiograph; typed triage record",
    }, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
