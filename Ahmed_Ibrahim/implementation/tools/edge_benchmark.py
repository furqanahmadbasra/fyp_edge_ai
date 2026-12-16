"""Edge footprint of the three members' branch pipelines, measured on one team laptop under identical conditions.

    python tools/edge_benchmark.py [out.json]

What is measured, per branch, with the member's own code (not the engine's reference encoders):
  * parameters, ternary share, FP32 size, and the 2-bit packed size by the rule of Furqan's packer
    (ternary weights 2 bits + one FP32 scale per tensor, every other tensor FP16);
  * end-to-end latency for one input: the member's preprocessing + model forward pass (median and 95th
    percentile of RUNS runs after WARMUP warm-up runs), and the model forward pass alone;
  * memory: resident memory of the process after imports (Python + PyTorch + libraries), the increase when the
    model is built, and the highest increase seen while it runs.

Weights: latency and memory do not depend on weight values, only on the architecture and the input size, so the
audio and radiograph models are built with random weights (their trained checkpoints are on Google Drive, not on
this laptop). The text branch loads the trained student. Furqan's packed file (0.438 MB) is cross-checked against
the packing rule below.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[3]          # repository root (d:/Downloads/fyp)
IMPL = ROOT / "Ahmed_Ibrahim" / "implementation"
FURQAN = (ROOT / "Furqan_Basra/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/"
          "outputs_of_those_ipynb_files/actual_usage_plug_and_play")
HASSAAN = ROOT / "Malik_Hassaan" / "image_pipeline"
TEXT_CKPT = ROOT / "Ahmed_Ibrahim/runs_clean_2026_12_13/results/s_v2_nolayer/checkpoints/students/text.pt"
for p in (IMPL, FURQAN, HASSAAN):
    sys.path.insert(0, str(p))

from ternary_diagnostic.evaluation.benchmark import measure_latency, process_memory_mb  # noqa: E402


def _install_torchaudio_stand_in() -> bool:
    """Furqan's front end uses torchaudio.transforms.MelSpectrogram only. torchaudio stopped at 2.11 and cannot be
    installed next to PyTorch 2.14, so this stand-in performs the same operations (Hann-window STFT with reflect
    padding, power 2, Slaney mel filter bank with Slaney normalisation) at the same cost. Returns True if used."""
    try:
        import torchaudio  # noqa: F401
        return False
    except ImportError:
        pass
    import types

    def hz_to_mel(f):
        f = np.asarray(f, dtype=np.float64)
        mel = f / (200.0 / 3)
        log = f >= 1000.0
        return np.where(log, 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / (np.log(6.4) / 27.0), mel)

    def mel_to_hz(m):
        m = np.asarray(m, dtype=np.float64)
        f = m * (200.0 / 3)
        return np.where(m >= 15.0, 1000.0 * np.exp((np.log(6.4) / 27.0) * (m - 15.0)), f)

    class MelSpectrogram(torch.nn.Module):
        def __init__(self, sample_rate, n_fft, win_length, hop_length, f_min, f_max, n_mels, power=2.0,
                     norm="slaney", mel_scale="slaney", center=True, pad_mode="reflect"):
            super().__init__()
            self.n_fft, self.hop, self.center, self.pad_mode, self.power = n_fft, hop_length, center, pad_mode, power
            self.register_buffer("window", torch.hann_window(win_length))
            fft_hz = np.linspace(0, sample_rate / 2, n_fft // 2 + 1)
            hz = mel_to_hz(np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2))
            fb = np.zeros((n_fft // 2 + 1, n_mels))
            for i in range(n_mels):
                lo, c, hi = hz[i], hz[i + 1], hz[i + 2]
                fb[:, i] = np.maximum(0, np.minimum((fft_hz - lo) / (c - lo), (hi - fft_hz) / (hi - c)))
                fb[:, i] *= 2.0 / (hi - lo)
            self.register_buffer("fb", torch.tensor(fb, dtype=torch.float32))

        def forward(self, wav):
            spec = torch.stft(wav, self.n_fft, self.hop, window=self.window, center=self.center,
                              pad_mode=self.pad_mode, return_complex=True).abs() ** self.power
            return torch.matmul(spec.transpose(-1, -2), self.fb).transpose(-1, -2)

    module = types.ModuleType("torchaudio")
    module.transforms = types.SimpleNamespace(MelSpectrogram=MelSpectrogram)
    sys.modules["torchaudio"] = module
    return True


TORCHAUDIO_STAND_IN = _install_torchaudio_stand_in()

THREADS = 6        # as in the 4 Dec engine measurement (TC-P02)
RUNS, WARMUP = 150, 10
AUDIO_SECONDS = 20.0   # a typical ICBHI recording: 4 chunks of 5 s
AUDIO_RATE = 44_100    # a common stethoscope export rate; resampled to 4 kHz by the pipeline
IMAGE_SIDE = 1024      # ChestX-ray14 images are 1024 x 1024


def cpu_name() -> str:
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return out or platform.processor()
    except Exception:  # noqa: BLE001
        return platform.processor()


def ram_gb() -> float:
    import psutil
    return round(psutil.virtual_memory().total / 2**30, 1)


def footprint(model: torch.nn.Module, ternary_names: set[str]) -> dict:
    """Learned parameters only (buffers such as the fixed mel filter bank are recomputed, not stored)."""
    total = ternary = 0
    packed_bytes = 0
    for name, p in model.named_parameters():
        n = p.numel()
        total += n
        if name in ternary_names:
            ternary += n
            packed_bytes += (n + 3) // 4 + 4        # 2 bits per weight + one FP32 scale
        else:
            packed_bytes += n * 2                    # FP16
    return {"parameters": total, "ternary_parameters": ternary, "ternary_share_pct": round(100 * ternary / total, 1),
            "fp32_mb": round(total * 4 / 1e6, 3), "packed_2bit_mb": round(packed_bytes / 1e6, 3)}


def timed(fn) -> dict:
    s = measure_latency(fn, runs=RUNS, warmup=WARMUP).as_dict()
    return {k: round(v, 2) for k, v in s.items()}


def peak_while(fn, base: float, runs: int = 10) -> float:
    peak = 0.0
    for _ in range(runs):
        fn()
        peak = max(peak, process_memory_mb() - base)
    return round(peak, 1)


@torch.no_grad()
def audio_branch(work: Path) -> dict:
    from audio_inference import preprocess_raw_wav_to_chunks
    from ternary_mamba_model import BitConv1d, BitLinear, TernaryStudentMamba

    wav = work / "recording.wav"
    rng = np.random.default_rng(0)
    sf.write(wav, (0.1 * rng.standard_normal(int(AUDIO_SECONDS * AUDIO_RATE))).astype(np.float32), AUDIO_RATE)
    before = process_memory_mb()
    torch.manual_seed(0)
    model = TernaryStudentMamba().eval()
    built = process_memory_mb()
    tern = {f"{n}.weight" for n, m in model.named_modules() if isinstance(m, (BitLinear, BitConv1d))}
    for m in model.modules():   # deployment form, exactly as Furqan's load_unpacked_ternary_student leaves it
        if isinstance(m, (BitLinear, BitConv1d)):
            gamma = m.weight.abs().mean().clamp(min=1e-5)
            m.weight.copy_((m.weight / gamma).round().clamp(-1, 1) * gamma)
            m.q_lambda, m.is_unpacked_ternary = 1.0, True
    chunk, valid = preprocess_raw_wav_to_chunks(wav)
    one = chunk[:1], valid[:1]

    def end_to_end():
        w, v = preprocess_raw_wav_to_chunks(wav)
        return model(w, v)

    return {"input": f"{AUDIO_SECONDS:.0f} s WAV at {AUDIO_RATE} Hz -> {chunk.shape[0]} chunks of 5 s at 4 kHz",
            "chunks": int(chunk.shape[0]), **footprint(model, tern),
            "measured_packed_file_mb": 0.438,
            "measured_packed_file_source": "Furqan: stage5b_part2_ternary_1_58bit_5fold_results_2026_12_09_09_59/"
                                           "model_parameters_size.txt",
            "latency_model_one_chunk_ms": timed(lambda: model(*one)),
            "latency_end_to_end_ms": timed(end_to_end),
            "memory_model_mb": round(built - before, 1), "memory_peak_increase_mb": peak_while(end_to_end, before),
            "code": "audio_inference.py: preprocess_raw_wav_to_chunks; ternary_mamba_model.py: TernaryStudentMamba",
            "torchaudio": "stand-in MelSpectrogram (same operations; torchaudio not installable with PyTorch 2.14)"
                          if TORCHAUDIO_STAND_IN else "torchaudio",
            "mel_shape": list(model.frontend(one[0]).shape),
            "weights": "random (latency and memory do not depend on weight values)",
            "form": "deployment: ternary weights fixed once (is_unpacked_ternary), INT8 activations"}


@torch.no_grad()
def image_branch(work: Path) -> dict:
    import cv2
    from step1_input.input import load_gray
    from step2_quality.quality import quality_flags
    from step3_preprocess.preprocess import preprocess
    from step4_encoder.model import BitLinear, ImageBranch

    png = work / "radiograph.png"
    rng = np.random.default_rng(0)
    cv2.imwrite(str(png), rng.integers(0, 256, (IMAGE_SIDE, IMAGE_SIDE), dtype=np.uint8))
    before = process_memory_mb()
    torch.manual_seed(0)
    model = ImageBranch(num_classes=3).eval()
    built = process_memory_mb()
    tern = {f"{n}.weight" for n, m in model.named_modules() if isinstance(m, BitLinear)}
    x = torch.from_numpy(preprocess(load_gray(str(png))))[None]

    def end_to_end():
        img = load_gray(str(png))
        quality_flags(img)
        return model(torch.from_numpy(preprocess(img))[None])

    as_written = {"model_ms": timed(lambda: model(x)), "end_to_end_ms": timed(end_to_end)}
    reference = model(x)[1]
    for m in model.modules():   # deployment form: quantize the weights once; identical outputs, less work per call
        if isinstance(m, BitLinear):
            m.weight.copy_(m._quant_weight(m.weight))
            m._quant_weight = lambda w: w
    same = float((model(x)[1] - reference).abs().max())

    return {"input": f"{IMAGE_SIDE} x {IMAGE_SIDE} PNG -> quality flags, CLAHE, 224 x 224",
            **footprint(model, tern), "measured_packed_file_mb": None,
            "measured_packed_file_source": "no packed file exported yet; the packed size is computed by the rule",
            "latency_model_one_chunk_ms": timed(lambda: model(x)),
            "latency_end_to_end_ms": timed(end_to_end),
            "memory_model_mb": round(built - before, 1), "memory_peak_increase_mb": peak_while(end_to_end, before),
            "code": "step1_input, step2_quality, step3_preprocess, step4_encoder/model.py: ImageBranch",
            "weights": "random (latency and memory do not depend on weight values)",
            "form": "deployment: ternary weights quantized once (Hassaan has no deployment loader yet; his BitLinear "
                    "re-quantizes the weights on every call, measured separately below)",
            "as_written_latency": as_written, "deployment_vs_as_written_max_logit_diff": same}


@torch.no_grad()
def text_branch() -> dict:
    from ternary_diagnostic.config import config_from_dict
    from ternary_diagnostic.models.text.tokenizer import ClinicalTokenizer, TriageRecord
    from ternary_diagnostic.models.unimodal import build_unimodal
    from ternary_diagnostic.quantization import TERNARY_LAYER_TYPES, ternary_quantize
    from ternary_diagnostic.utils import load_checkpoint

    ckpt = load_checkpoint(str(TEXT_CKPT))
    cfg = config_from_dict(ckpt["config"])
    before = process_memory_mb()
    model = build_unimodal("text", cfg).eval()
    model.load_state_dict({k: v for k, v in ckpt["model"].items() if not k.startswith("source_head.")})
    built = process_memory_mb()
    tern = {f"{n}.weight" for n, m in model.named_modules() if isinstance(m, TERNARY_LAYER_TYPES)}
    for m in model.modules():   # deployment form, as export/runtime.py load_package does
        if isinstance(m, TERNARY_LAYER_TYPES):
            m.load_ternary(*ternary_quantize(m.weight))
    tok = ClinicalTokenizer(cfg.text.max_tokens, cfg.text.token_scheme)
    record = TriageRecord(age=67, sex="male", resp_rate=26, spo2=91, temperature_c=38.4, heart_rate=108, sbp=132,
                          chief_complaint="cough and shortness of breath for three days")

    def inputs():
        ids = tok.encode(record)
        ids = ids + [tok.pad_id] * (cfg.text.max_tokens - len(ids))
        t = torch.tensor([ids])
        return {"ids": t, "mask": t != tok.pad_id}

    x = inputs()
    return {"input": "one triage record (age, sex, five vital signs, complaint)", **footprint(model, tern),
            "measured_packed_file_mb": 0.81,
            "measured_packed_file_source": "engine package, clinical text encoder (SDS Table 'Model size', 4 Dec 2026)",
            "latency_model_one_chunk_ms": timed(lambda: model(x)),
            "latency_end_to_end_ms": timed(lambda: model(inputs())),
            "memory_model_mb": round(built - before, 1),
            "memory_peak_increase_mb": peak_while(lambda: model(inputs()), before),
            "code": "ternary_diagnostic/models/text: ClinicalTokenizer, TextEncoder",
            "weights": f"trained student ({TEXT_CKPT.relative_to(ROOT).as_posix()})",
            "form": "deployment: integer path (load_ternary), as in export/runtime.py",
            "parameters_note": "encoder + classification head; the SDS size table lists the encoder alone"}


def warm_cpu(seconds: float = 3.0) -> None:
    """Brings the CPU to its sustained clock and starts PyTorch's thread pool before anything is timed."""
    a = torch.randn(512, 512)
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        a @ a


def memory_in_fresh_process(branch: str) -> dict:
    """Runs one branch alone in a new Python process, so no memory freed by another branch is reused."""
    out = subprocess.run([sys.executable, __file__, "--only", branch], capture_output=True, text=True, timeout=900)
    if out.returncode != 0:
        raise RuntimeError(out.stderr[-2000:])
    return json.loads(out.stdout.strip().splitlines()[-1])


def only(branch: str) -> None:
    """Child process: imports, baseline, one branch (few timing runs), then the process's peak working set."""
    import psutil
    global RUNS, WARMUP
    RUNS, WARMUP = 5, 1
    torch.set_num_threads(THREADS)
    import cv2  # noqa: F401
    import scipy.signal  # noqa: F401
    baseline = process_memory_mb()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        r = {"audio": lambda: audio_branch(work), "image": lambda: image_branch(work), "text": text_branch}[branch]()
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", info.rss) / 1e6
    print(json.dumps({"runtime_baseline_mb": round(baseline, 1), "memory_model_mb": r["memory_model_mb"],
                      "process_peak_mb": round(peak, 1), "memory_peak_increase_mb": round(peak - baseline, 1)}))


SESSIONS = 3


def session(out: Path) -> None:
    """One timing session in this process: warm the CPU, then time the three branches."""
    torch.set_num_threads(THREADS)
    import cv2  # noqa: F401  (import every library first, so the baseline includes them)
    import scipy.signal  # noqa: F401
    warm_cpu()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        branches = {"audio": audio_branch(work), "image": image_branch(work), "text": text_branch()}
    out.write_text(json.dumps({"date": time.strftime("%Y-%m-%d %H:%M"), "branches": branches}), encoding="utf-8")


def main() -> None:
    if len(sys.argv) > 2 and sys.argv[1] == "--only":
        only(sys.argv[2])
        return
    if len(sys.argv) > 2 and sys.argv[1] == "--session":
        session(Path(sys.argv[2]))
        return
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "Ahmed_Ibrahim/g2_documents/evidence/edge/edge_benchmark.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    runs = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(SESSIONS):   # independent processes: the laptop's clock and load differ between sessions
            path = Path(tmp) / f"session_{i}.json"
            done = subprocess.run([sys.executable, __file__, "--session", str(path)], capture_output=True, text=True,
                                  timeout=1800)
            if done.returncode != 0:
                raise RuntimeError(done.stderr[-2000:])
            runs.append(json.loads(path.read_text(encoding="utf-8")))
    med = lambda xs: round(float(np.median(xs)), 2)  # noqa: E731
    branches = runs[0]["branches"]
    for name, b in branches.items():
        for field in ("latency_model_one_chunk_ms", "latency_end_to_end_ms"):
            per = [r["branches"][name][field] for r in runs]
            b[field] = {"median_ms": med([p["median_ms"] for p in per]), "p95_ms": med([p["p95_ms"] for p in per]),
                        "session_medians_ms": [p["median_ms"] for p in per], "runs_per_session": RUNS}
        if "as_written_latency" in b:
            for field in ("model_ms", "end_to_end_ms"):
                b["as_written_latency"][field] = {"median_ms": med([r["branches"][name]["as_written_latency"][field]
                                                                     ["median_ms"] for r in runs])}
    baselines = []
    for name, b in branches.items():
        mem = memory_in_fresh_process(name)
        baselines.append(mem.pop("runtime_baseline_mb"))
        b.update(mem)
    patient = [round(sum(r["branches"][k]["latency_end_to_end_ms"]["median_ms"] for k in r["branches"]), 1) for r in runs]
    result = {
        "date": runs[-1]["date"],
        "device": {"cpu": cpu_name(), "logical_cpus": __import__("os").cpu_count(),
                   "ram_gb": ram_gb(), "os": platform.platform(), "python": platform.python_version(),
                   "torch": torch.__version__, "threads": THREADS, "gpu": "none used"},
        "method": {"sessions": SESSIONS, "runs_per_session": RUNS, "warmup_runs": WARMUP,
                   "statistic": "per session: median and 95th percentile of the runs; reported: median over sessions",
                   "warm_up": "each session is a fresh process with 3 s of matrix products before the first timing",
                   "memory": "each branch alone in a fresh process: resident memory after imports (runtime "
                             "baseline) and the process's peak working set (psutil peak_wset)"},
        "runtime_baseline_mb": round(sum(baselines) / len(baselines), 1),
        "branches": branches,
        "system": {
            "sequential_end_to_end_median_ms": med(patient), "session_values_ms": patient,
            "packed_mb_three_branches": round(sum((v["measured_packed_file_mb"] or v["packed_2bit_mb"])
                                                  for v in branches.values()), 3),
            "fp32_mb_three_branches": round(sum(v["fp32_mb"] for v in branches.values()), 3),
            "note": "Three branches run one after another on one patient; fusion layers excluded (0.82 MB, small "
                    "linear layers). The engine measurement of TC-P02 (462 ms) used the reference encoders.",
        },
    }
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
