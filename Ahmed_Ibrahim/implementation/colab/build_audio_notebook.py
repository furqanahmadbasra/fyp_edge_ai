"""Builds audio_branch.ipynb. Run: python colab/build_audio_notebook.py"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


cells = [
    md("""
# Audio branch: ternary model on ICBHI 2017 + KAUH, evaluated by patient-level cross-validation

* **Patient-level cross-validation** (5 folds): every patient is tested once by models that never saw them. Per-class recall comes with
  an exact confidence interval and its patient count.
* **Leave-one-dataset-out** and a **dataset probe**: the checks against the model recognising the dataset instead of the disease.
* The same 100 to 2000 Hz band for both datasets, patient-balanced sampling, INT8 step-size/B/C projections, an optional
  dataset-adversarial head.
* Classes: 0 normal, 1 pneumonia, 2 COPD, 3 other respiratory.

Data: raw ICBHI (downloaded here from Kaggle) and KAUH (you upload it). BRACETS is not included, so there are **about 13 pneumonia
patients** (ICBHI 8 with LRTI, KAUH 5) and pneumonia recall will have a very wide interval whatever the model does.
Results go to Google Drive, so a dropped session can be run again: finished folds are reused.
"""),
    code("""
import torch
print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU: Runtime > Change runtime type')
!pip -q install scikit-learn pyyaml soundfile kaggle pytest
from google.colab import drive
drive.mount('/content/drive')
"""),
    md("""
## Run mode. Do the TRIAL first.
`TRIAL = True` runs one fold with one epoch, only to prove it works and to time it. Then set `TRIAL = False` and run from this cell again.
"""),
    code("""
TRIAL = True
OUT = '/content/drive/MyDrive/fyp_runs/' + ('audio_trial' if TRIAL else 'audio')
EXTRA = '--only-folds 1 --set train.epochs_teacher=1 --set train.epochs_student=1' if TRIAL else ''
"""),
    md("## 1. Upload the code zip (`colab_image_code.zip`; it holds all branches)"),
    code("""
from google.colab import files
files.upload()                           # choose colab_image_code.zip
!unzip -q -o colab_image_code.zip -d /content
%cd /content/implementation
"""),
    md("## 2. ICBHI 2017 from Kaggle. Upload `kaggle.json` when asked (Kaggle > Settings > Create New Token)."),
    code("""
import glob, os
files.upload()                           # choose kaggle.json
os.makedirs('/root/.kaggle', exist_ok=True)
!mv kaggle.json /root/.kaggle/ && chmod 600 /root/.kaggle/kaggle.json
!kaggle datasets download -d vbookshelf/respiratory-sound-database -p /content/data/icbhi_download --unzip
found = sorted(glob.glob('/content/data/icbhi_download/**/patient_diagnosis.csv', recursive=True))
folders = sorted(glob.glob('/content/data/icbhi_download/**/audio_and_txt_files', recursive=True))
assert found and folders, 'ICBHI files not found: check the download output above'
ICBHI_ROOT = folders[0]
# The Kaggle copy lists diagnoses in a CSV; the loader reads the original challenge's text file, so write that.
rows = [line.strip().split(',')[:2] for line in open(found[0], encoding='utf-8-sig') if line.strip()]
with open(os.path.join(ICBHI_ROOT, 'ICBHI_Challenge_diagnosis.txt'), 'w') as f:
    f.writelines(f'{patient}\\t{diagnosis}\\n' for patient, diagnosis in rows)
print(ICBHI_ROOT, len(rows), 'patients listed')
"""),
    md("""
## 3. KAUH lung sounds
Download the zip in your browser from https://data.mendeley.com/datasets/jwyy9np4gv/3 and upload it here (or copy it to Drive first and set `KAUH_ZIP`).
"""),
    code("""
up = files.upload()                      # choose the KAUH zip
KAUH_ZIP = list(up)[0]
KAUH_ROOT = '/content/data/kauh'
!unzip -q -o "{KAUH_ZIP}" -d {KAUH_ROOT}
for inner in glob.glob(KAUH_ROOT + '/**/*.zip', recursive=True):     # the archive may hold zips of its own
    !unzip -q -o "{inner}" -d "{os.path.dirname(inner)}"
print(len(glob.glob(KAUH_ROOT + '/**/*.wav', recursive=True)), 'wav files')
"""),
    code("""
from collections import Counter
from ternary_diagnostic.data import scan_icbhi, scan_kauh
records = scan_icbhi(ICBHI_ROOT) + scan_kauh(KAUH_ROOT)
per_patient = {r.patient_id: (r.source, ['normal','pneumonia','copd','other'][r.label]) for r in records}
print(len(records), 'recordings,', len(per_patient), 'patients')
for key, n in sorted(Counter(per_patient.values()).items()): print(f'{key[0]:6s} {key[1]:10s} {n:3d} patients')
assert {s for s, _ in per_patient.values()} == {'icbhi', 'kauh'}, 'one of the two datasets was not found'
"""),
    md("## 4. Sanity tests (a few minutes)"),
    code("!python -m pytest tests/test_audio_branch.py tests/test_ssm.py tests/test_quantization.py -q -p no:cacheprovider"),
    md("""
## 5. Cross-validation, main result (teacher and ternary student)
The trial's time tells you what to expect: the full run is at most about 100 times longer (5 folds x up to 20 epochs; early stopping
usually ends sooner). If that is too long, add `--set train.epochs_teacher=10 --set train.epochs_student=10` to `EXTRA`.
"""),
    code("""
SETS = f"--set paths.icbhi_root={ICBHI_ROOT} --set paths.kauh_root={KAUH_ROOT} --set paths.output_dir={OUT}"
"""),
    code("""
%%time
!python tools/audio_cv.py --config configs/audio_colab.yaml {SETS} --mode kfold --folds 5 {EXTRA}
"""),
    md("""
## 6. Leave one dataset out (the shortcut check). Only after the full run (`TRIAL = False`).
A model that learned disease should stay well above chance on a dataset it never saw.
"""),
    code("!python tools/audio_cv.py --config configs/audio_colab.yaml {SETS} --mode loso {EXTRA.replace('--only-folds 1', '')}"),
    md("## 7. Optional ablations (each is another full cross-validation)"),
    code("!python tools/audio_cv.py --config configs/audio_colab.yaml {SETS} --set paths.output_dir={OUT}_noadv --set audio.adversarial_source_weight=0 --mode kfold --folds 5 {EXTRA}"),
    code("!python tools/audio_cv.py --config configs/audio_colab.yaml {SETS} --set paths.output_dir={OUT}_nobandpass --set audio.bandpass_high_hz=0 --mode kfold --folds 5 {EXTRA}"),
    md("""
## 8. Final audio model for the MVS demonstration
Cross-validation gives one model per fold. The demonstration needs one audio student trained on the standard split; it is
written to `<OUT>_final/checkpoints/students/audio.pt` on Drive. Download that file for `tools/build_mvs_package.py`.
"""),
    code("!python -m ternary_diagnostic train --config configs/audio_colab.yaml --phase teachers students --modality audio {SETS} --set paths.output_dir={OUT}_final {EXTRA.replace('--only-folds 1', '')}"),
    md("## 9. Download the reports (checkpoints stay on Drive)"),
    code("""
!cd /content/drive/MyDrive/fyp_runs && zip -qr /content/audio_reports.zip audio* -x '*/checkpoints/*' -x '*.pt' -x '*.npz'
files.download('/content/audio_reports.zip')
"""),
]

notebook = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(HERE / "audio_branch.ipynb").write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print("written", HERE / "audio_branch.ipynb", len(cells), "cells")
