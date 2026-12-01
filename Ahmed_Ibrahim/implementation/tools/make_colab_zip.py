"""Packs the code needed on Colab (no data, no checkpoints) into one zip.

    python tools/make_colab_zip.py            # writes colab_image_code.zip next to the implementation folder
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ("ternary_diagnostic", "configs", "tools", "tests", "colab")
SKIP_PARTS = {"__pycache__", ".pytest_cache", "runs"}
SKIP_SUFFIXES = {".pyc", ".zip", ".pt"}


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "colab_image_code.zip"
    count = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("requirements.txt", "pyproject.toml", "README.md"):
            if (ROOT / name).exists():
                archive.write(ROOT / name, f"implementation/{name}")
        for folder in INCLUDE:
            for path in sorted((ROOT / folder).rglob("*")):
                if path.is_file() and not (SKIP_PARTS & set(path.parts)) and path.suffix not in SKIP_SUFFIXES:
                    archive.write(path, f"implementation/{path.relative_to(ROOT).as_posix()}")
                    count += 1
    print(f"{out} ({count + 3} files, {out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
