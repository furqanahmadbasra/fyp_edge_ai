"""Builds text_branch.ipynb. Run: python colab/build_text_notebook.py"""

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
# Text branch: clean-cohort run (NHAMCS triage records)

Trains two Bio_ClinicalBERT teachers and three ternary students on the **cleaned** cohort (a respiratory complaint is required and
COVID visits are not counted as normal), chooses by validation macro-F1 only, then reports selective prediction and the tabular and
INT8 baselines. Results are written to Google Drive, so a disconnected session can simply be run again: finished runs are skipped.
Needs a GPU runtime and about 3 GB of free Drive space. An earlier quick sweep took roughly 40 minutes.
"""),
    code("""
import torch
print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU: Runtime > Change runtime type')
!pip -q install pyyaml scikit-learn xgboost pytest
from google.colab import drive
drive.mount('/content/drive')
OUT = '/content/drive/MyDrive/fyp_runs/text_clean'
"""),
    md("## 1. Upload the code zip (`colab_image_code.zip`; it holds all branches)"),
    code("""
from google.colab import files
files.upload()                           # choose colab_image_code.zip
!unzip -q -o colab_image_code.zip -d /content
%cd /content/implementation
"""),
    md("## 2. Upload the cohort file `nhamcs_cohort_2016_2022.csv` (folder `Ahmed_Ibrahim/data/nhamcs/` on the laptop)"),
    code("""
up = files.upload()                      # choose nhamcs_cohort_2016_2022.csv
COHORT = '/content/implementation/' + list(up)[0]
import pandas as pd
from ternary_diagnostic.data import apply_cohort_policy, load_cohort
frame = load_cohort(COHORT)
clean = apply_cohort_policy(frame)
print('visits:', len(frame), '-> after the cleaning policy:', len(clean), '(expected 18,274 -> 14,127)')
"""),
    md("## 3. Sanity tests (a couple of minutes)"),
    code("!python -m pytest tests/test_tokenizer.py tests/test_nhamcs.py tests/test_quantization.py -q -p no:cacheprovider"),
    md("## 4. Teachers and ternary students (the main run). Run the cell again if the session drops."),
    code("!python tools/text_sweep.py --cohort {COHORT} --out {OUT} --quick"),
    md("## 5. Selective prediction for the selected student (answer when confident, refer the rest)"),
    code("""
import json
summary = json.load(open(OUT + '/summary.json'))
BEST = summary['students'][0]['name']
TEACHER = summary['selected_teacher']
print('selected teacher:', TEACHER, '| selected student:', BEST)
!python tools/selective_report.py --checkpoint {OUT}/best_student_text.pt --run-dir {OUT}/{BEST} --cohort {COHORT}
"""),
    md("## 6. Baselines on the same split: INT8 post-training quantization of the teacher, and gradient-boosted trees"),
    code("""
!python -m ternary_diagnostic train --phase baselines --modality text --set paths.cohort_csv={COHORT} --set paths.output_dir={OUT}/{TEACHER}
b = json.load(open(f'{OUT}/{TEACHER}/reports/baselines.json'))
print('trees  macro-F1 %.3f' % b['tabular']['test']['macro_f1'])
print('INT8   macro-F1 %.3f' % b['ptq_int8']['text']['all']['macro_f1'])
"""),
    md("For the MVS demonstration download `best_student_text.pt` from the Drive folder `fyp_runs/text_clean`."),
    md("## 7. Download the reports (no checkpoints; those stay on Drive)"),
    code("""
!cat {OUT}/summary.txt
!cd /content/drive/MyDrive/fyp_runs && zip -qr /content/text_reports.zip text_clean -x '*/checkpoints/*' -x '*.pt'
files.download('/content/text_reports.zip')
"""),
]

notebook = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(HERE / "text_branch.ipynb").write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print("written", HERE / "text_branch.ipynb", len(cells), "cells")
