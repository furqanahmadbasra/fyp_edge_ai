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
# Audio branch (Furqan's part) on the ternary pipeline, evaluated by patient-level cross-validation

What is different from the earlier single-split runs:
* **Patient-level cross-validation** (5 folds): every patient is tested once by models that never saw it, so ~150 patients
  are scored instead of 24. Per-class recall comes with an exact confidence interval and its patient count.
* **Leave-one-dataset-out**: train on two datasets, test on the third. This is the check against the model recognising the
  dataset (device) instead of the disease.
* **Dataset probe**: can a linear classifier tell the dataset from the embedding? High accuracy = shortcut risk.
* The same **100 to 2000 Hz band** for every dataset, **patient-balanced** sampling, INT8 step-size/B/C projections in the
  state-space blocks, an optional **dataset-adversarial head**, and a cap of 4 windows per recording at inference.
* Class order is converted to the project's ontology (0 normal, 1 pneumonia, 2 COPD, 3 other); the chunk pipeline uses
  0 healthy, 1 COPD, 2 pneumonia, 3 other.

You need `data_processed_combined` from the audio pipeline (metadata.csv and the train / validation / test folders of 5 s chunks).
"""),
    code("""
import torch, shutil
print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU: Runtime > Change runtime type')
!pip -q install scikit-learn pyyaml soundfile pytest
"""),
    md("## 2. Code (build `colab_image_code.zip` on the laptop with `python tools/make_colab_zip.py`; it contains the audio code too)"),
    code("""
from google.colab import files
files.upload()                           # choose colab_image_code.zip
!unzip -q -o colab_image_code.zip -d /content
%cd /content/implementation
"""),
    md("""
## 3. The chunks
On the laptop zip the folder `data_processed_combined` (it contains `metadata.csv`, `train/`, `validation/`, `test/`) and upload the zip,
or put it on Google Drive and mount it. Set `CHUNKS` to the folder that holds `metadata.csv`.
"""),
    code("""
from google.colab import files
up = files.upload()                      # choose data_processed_combined.zip   (or skip and mount Drive)
for name in up:
    !unzip -q -o "{name}" -d /content/data
import os
CHUNKS = '/content/data/data_processed_combined'
assert os.path.exists(CHUNKS + '/metadata.csv'), 'metadata.csv not found: set CHUNKS to the folder that contains it'
"""),
    code("""
from collections import Counter
from ternary_diagnostic.data import scan_audio_chunks
rec = scan_audio_chunks(CHUNKS + '/metadata.csv', CHUNKS)
print(len(rec), 'chunks;', len({r.patient_id for r in rec}), 'patients')
per_patient = {r.patient_id: (r.label, r.source) for r in rec}
table = Counter((src, ['normal','pneumonia','copd','other'][lab]) for lab, src in per_patient.values())
for (src, cls), n in sorted(table.items()): print(f'{src:8s} {cls:10s} {n:3d} patients')
print('\\nPatients per class:', Counter(['normal','pneumonia','copd','other'][l] for l, _ in per_patient.values()))
"""),
    md("""
Read the table: **pneumonia has very few patients** (ICBHI and KAUH together are about a dozen). With so few, a patient-level pneumonia
recall has a very wide interval whatever the model does; the report shows it. More pneumonia data (PERCH, Bangladesh, Malawi) needs
the data-access requests that are still open.
"""),
    md("## 4. Sanity tests (a few minutes)"),
    code("!python -m pytest tests/test_audio_branch.py tests/test_ssm.py tests/test_quantization.py -q -p no:cacheprovider"),
    md("""
## 5. Cross-validation, main result (5 folds, teacher and ternary student)
One run trains 5 teachers and 5 students. Each fold is stored separately, so if the session stops you can run the cell again and the finished folds are reused.
Do a quick trial first with `--only-folds 1`. For the final numbers add `--repeats 3` (the leakage-free benchmark paper uses 3 repeats of 5 folds); it triples the time.
"""),
    code("""
OUT = '/content/runs/audio'
SETS = f"--set paths.audio_chunks_csv={CHUNKS}/metadata.csv --set paths.audio_chunks_dir={CHUNKS} --set paths.output_dir={OUT}"
!python tools/audio_cv.py --config configs/audio_colab.yaml {SETS} --mode kfold --folds 5 --only-folds 1
"""),
    code("!python tools/audio_cv.py --config configs/audio_colab.yaml {SETS} --mode kfold --folds 5"),
    md("""
## 6. Leave one dataset out (the shortcut check)
A model that learned disease should stay well above chance on a dataset it never saw. If it collapses here but is good in section 5, it was using the dataset.
"""),
    code("!python tools/audio_cv.py --config configs/audio_colab.yaml {SETS} --mode loso --stages teacher student"),
    md("""
## 7. Ablations (each is a full cross-validation; run the ones you need)
Compare with section 5 using the macro-F1 intervals; differences inside the intervals are not real differences.
"""),
    code("!python tools/audio_cv.py --config configs/audio_colab.yaml {SETS} --set paths.output_dir=/content/runs/audio_noadv --set audio.adversarial_source_weight=0 --mode kfold --folds 5"),
    code("!python tools/audio_cv.py --config configs/audio_colab.yaml {SETS} --set paths.output_dir=/content/runs/audio_ternary_dtbc --set audio.dt_bc_precision=ternary --mode kfold --folds 5"),
    code("!python tools/audio_cv.py --config configs/audio_colab.yaml {SETS} --set paths.output_dir=/content/runs/audio_nobandpass --set audio.bandpass_high_hz=0 --mode kfold --folds 5"),
    md("## 8. Download"),
    code("""
!cd /content/runs && zip -qr audio_run.zip audio audio_noadv audio_ternary_dtbc audio_nobandpass -x '*/checkpoints/*' 2>/dev/null; ls -la /content/runs/audio_run.zip
files.download('/content/runs/audio_run.zip')
"""),
]

notebook = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(HERE / "audio_branch.ipynb").write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print("written", HERE / "audio_branch.ipynb", len(cells), "cells")
