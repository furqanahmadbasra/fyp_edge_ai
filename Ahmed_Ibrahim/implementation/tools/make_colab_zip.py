"""Packs the code needed on Colab (no checkpoints) into one zip.

    python tools/make_colab_zip.py                    # code only: colab_image_code.zip next to the implementation folder
    python tools/make_colab_zip.py --text-bundle      # code + NHAMCS cohort CSV: colab_text_bundle.zip (one upload for
                                                      # colab/text_branch.ipynb)
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ("ternary_diagnostic", "configs", "tools", "tests", "colab")
SKIP_PARTS = {"__pycache__", ".pytest_cache", "runs"}
SKIP_SUFFIXES = {".pyc", ".zip", ".pt"}
COHORT = ROOT.parent / "data" / "nhamcs" / "nhamcs_cohort_2016_2022.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", nargs="?", default=None, help="output zip (default depends on --text-bundle)")
    parser.add_argument("--text-bundle", action="store_true", help=f"also pack the cohort CSV ({COHORT.name}) as data/")
    args = parser.parse_args()
    default_name = "colab_text_bundle.zip" if args.text_bundle else "colab_image_code.zip"
    out = Path(args.out) if args.out else ROOT.parent / default_name
    if args.text_bundle and not COHORT.exists():
        raise SystemExit(f"cohort CSV not found: {COHORT}")

    count = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("requirements.txt", "pyproject.toml", "README.md"):
            if (ROOT / name).exists():
                archive.write(ROOT / name, f"implementation/{name}")
                count += 1
        for folder in INCLUDE:
            for path in sorted((ROOT / folder).rglob("*")):
                if path.is_file() and not (SKIP_PARTS & set(path.parts)) and path.suffix not in SKIP_SUFFIXES:
                    archive.write(path, f"implementation/{path.relative_to(ROOT).as_posix()}")
                    count += 1
        if args.text_bundle:
            archive.write(COHORT, f"data/{COHORT.name}")
            count += 1
    print(f"{out} ({count} files, {out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
