r"""
Download and archive both HuggingFace pretrained models locally for offline backup
and thesis reproducibility.

Saves cleanly into:
  D:\0_fyp\project_fyp\pretrained_models_backup\
    ├── audio_dass_small_audioset\   (saurabhati/DASS_small_AudioSet_50.1)
    └── opera_ce_respiratory\        (evelyn0414/OPERA -> encoder-operaCE.ckpt)
"""
import os
import sys
import time
import subprocess
from pathlib import Path

# Ensure huggingface_hub is installed
try:
    from huggingface_hub import snapshot_download, hf_hub_download
except ImportError:
    print("[INSTALL] Installing huggingface_hub...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"])
    from huggingface_hub import snapshot_download, hf_hub_download

ROOT_DIR = Path(__file__).resolve().parent / "pretrained_models_backup"
DASS_DIR = ROOT_DIR / "audio_dass_small_audioset"
OPERA_DIR = ROOT_DIR / "opera_ce_respiratory"

DASS_DIR.mkdir(parents=True, exist_ok=True)
OPERA_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 76)
print("DOWNLOADING PRETRAINED MODELS LOCALLY (OFFLINE ARCHIVE)".center(76))
print("=" * 76)

# 1. Download Audio DASS-Small (saurabhati/DASS_small_AudioSet_50.1)
t0 = time.time()
print(f"\n[1/2] Downloading saurabhati/DASS_small_AudioSet_50.1 -> {DASS_DIR}")
snapshot_download(
    repo_id="saurabhati/DASS_small_AudioSet_50.1",
    local_dir=str(DASS_DIR),
)
print(f"      Done in {time.time() - t0:.1f}s")

# 2. Download OPERA-CE (evelyn0414/OPERA -> encoder-operaCE.ckpt)
t1 = time.time()
print(f"\n[2/2] Downloading evelyn0414/OPERA (encoder-operaCE.ckpt) -> {OPERA_DIR}")
hf_hub_download(
    repo_id="evelyn0414/OPERA",
    filename="encoder-operaCE.ckpt",
    local_dir=str(OPERA_DIR),
)
print(f"      Done in {time.time() - t1:.1f}s")

# 3. Verify files & write README summary
readme_lines = [
    "=" * 76,
    "LOCAL ARCHIVE OF PRETRAINED HUGGINGFACE MODELS",
    "=" * 76,
    f"Downloaded At : {time.strftime('%Y-%m-%d %H:%M:%S')}",
    "",
    "1. Audio DASS-Small (AudioSet Pretrained Mamba Teacher)",
    "   HuggingFace : https://huggingface.co/saurabhati/DASS_small_AudioSet_50.1",
    f"   Local Folder: {DASS_DIR}",
]
dass_total = 0
for p in sorted(DASS_DIR.rglob("*")):
    if p.is_file() and ".cache" not in p.parts:
        sz = p.stat().st_size
        dass_total += sz
        readme_lines.append(f"     - {p.relative_to(DASS_DIR)} ({sz / (1024 ** 2):.2f} MB)")

readme_lines.extend([
    "",
    "2. OPERA-CE (Respiratory-Pretrained EfficientNet-B0 Baseline)",
    "   HuggingFace : https://huggingface.co/evelyn0414/OPERA",
    f"   Local Folder: {OPERA_DIR}",
])
opera_total = 0
for p in sorted(OPERA_DIR.rglob("*")):
    if p.is_file() and ".cache" not in p.parts:
        sz = p.stat().st_size
        opera_total += sz
        readme_lines.append(f"     - {p.relative_to(OPERA_DIR)} ({sz / (1024 ** 2):.2f} MB)")

readme_lines.extend([
    "",
    f"Total Archive Size : {(dass_total + opera_total) / (1024 ** 2):.2f} MB",
    "=" * 76,
])

readme_path = ROOT_DIR / "README_downloaded_models.txt"
readme_path.write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

print("\n" + "\n".join(readme_lines))
print(f"Saved manifest -> {readme_path}")
