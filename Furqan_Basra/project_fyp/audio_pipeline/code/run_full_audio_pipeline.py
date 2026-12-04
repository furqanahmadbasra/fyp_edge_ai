import argparse
import pathlib
import subprocess
import sys
import time
import zipfile

CODE_DIR = pathlib.Path(__file__).resolve().parent
PIPELINE_DIR = CODE_DIR.parent


def _run_step(label: str, script_path: pathlib.Path) -> None:
    print(f"\n>>> {label}: {script_path}")
    subprocess.run([sys.executable, str(script_path)], check=True, cwd=str(PIPELINE_DIR.parent))


def build_combined_zip(src_dir: pathlib.Path, zip_path: pathlib.Path) -> None:
    print(f"\n>>> Packaging {src_dir} -> {zip_path} ...")
    t0 = time.time()
    files = sorted(p for p in src_dir.rglob("*") if p.is_file())
    tmp_zip = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        for i, p in enumerate(files, 1):
            arcname = f"data_processed_combined/{p.relative_to(src_dir).as_posix()}"
            zf.write(p, arcname=arcname)
            if i % 2000 == 0 or i == len(files):
                print(f"  Zipped {i}/{len(files)} files...", flush=True)
    tmp_zip.replace(zip_path)
    size_mb = zip_path.stat().st_size / (1024 ** 2)
    print(f"  [OK] Created {zip_path} ({size_mb:.1f} MB) in {time.time() - t0:.1f}s")


def run_master_pipeline(skip_preprocess: bool = False, skip_zip: bool = False) -> None:
    """
    Runs the full unified respiratory audio pipeline (Datasets 1 + 2 + 4 -> Combined -> ZIP):
      1. ICBHI (Dataset 1)
      2. KAUH (Dataset 2)
      3. BRACETS (Dataset 4; TR Dataset 3 excluded)
      4. Unified Combined Dataset (data_processed_combined)
      5. Colab-compatible Archive (data_processed_combined_1_2_4.zip)
    """
    t_start = time.time()
    print("=" * 75)
    print("STARTING FULL 1+2+4 RESPIRATORY AUDIO PIPELINE".center(75))
    print("=" * 75)

    if not skip_preprocess:
        _run_step("[1/5] ICBHI Preprocessing", CODE_DIR / "preprocessing" / "complete_audio_data_processing.py")
        _run_step("[2/5] KAUH Preprocessing", CODE_DIR / "preprocessing_kauh" / "complete_kauh_data_processing.py")
        _run_step("[3/5] BRACETS Preprocessing", CODE_DIR / "preprocessing_bracets" / "complete_bracets_data_processing.py")

    _run_step("[4/5] Building Combined 1+2+4 Dataset", CODE_DIR / "preprocessing_combined" / "build_combined_dataset.py")

    if not skip_zip:
        combined_dir = PIPELINE_DIR / "data_processed_combined"
        zip_path = PIPELINE_DIR / "data_processed_combined_1_2_4.zip"
        build_combined_zip(combined_dir, zip_path)

    print("\n" + "=" * 75)
    print("ALL 1+2+4 PIPELINES & ZIP COMPLETED SUCCESSFULLY".center(75))
    print(f"Total Elapsed Time: {time.time() - t_start:.2f} seconds")
    print("=" * 75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Datasets 1+2+4 preprocessing, combination, and zip export.")
    parser.add_argument("--skip-preprocess", action="store_true", help="Skip steps 1-3 and only combine + zip existing processed folders.")
    parser.add_argument("--skip-zip", action="store_true", help="Skip creating data_processed_combined_1_2_4.zip.")
    args = parser.parse_args()
    run_master_pipeline(skip_preprocess=args.skip_preprocess, skip_zip=args.skip_zip)
