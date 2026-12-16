"""Builds text_pneumonia.ipynb. Run: python colab/build_text_pneumonia_notebook.py

Needs the finished clean-cohort run on Google Drive (MyDrive/fyp_runs/text_clean, made by text_branch.ipynb) and ONE
upload (colab_text_bundle.zip). Produces ONE zip with every result.
"""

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
# Text branch: raising pneumonia recall (clean cohort)

The proposal allows the 1.58-bit student to lose **at most 3 points** of pneumonia recall against its FP32 teacher.
The clean run lost 7 (teacher 67/128, student 58/128 on test). This notebook tries three things, and **chooses only on
the validation split**:

1. **Pneumonia bias (no retraining):** move the decision a little towards pneumonia; the size is chosen on validation.
2. **Pneumonia-weighted students:** retrain the selected student with pneumonia weighted 2x and 3x in the label loss.
3. **Two more seeds** of the selected student: how much pneumonia recall moves between identical runs.

Run all cells (Runtime > Run all). Needs a GPU, the Drive folder `MyDrive/fyp_runs/text_clean` from `text_branch.ipynb`,
and one upload: `colab_text_bundle.zip` (rebuild it on the laptop with `python tools/make_colab_zip.py --text-bundle`).
About 45 minutes. At the end one zip is saved to Drive and downloaded.
"""),
    md("## 1. GPU, packages, Drive, and the finished clean run"),
    code("""
import os, sys, json, glob, re, time, zipfile, subprocess
from pathlib import Path
import numpy as np
import torch
assert torch.cuda.is_available(), 'NO GPU: Runtime > Change runtime type > T4 GPU, then run all cells again'
print('torch', torch.__version__, '|', torch.cuda.get_device_name(0))
!pip -q install pyyaml scikit-learn xgboost pytest transformers
from google.colab import drive, files
drive.mount('/content/drive')
CLEAN = '/content/drive/MyDrive/fyp_runs/text_clean'
OUT = '/content/drive/MyDrive/fyp_runs/text_pneumonia'
assert os.path.exists(f'{CLEAN}/summary.json'), 'finished clean run not found: run text_branch.ipynb first'
clean = json.load(open(f'{CLEAN}/summary.json'))
TEACHER, BEST = clean['selected_teacher'], clean['students'][0]['name']
assert os.path.exists(f'{CLEAN}/{TEACHER}/checkpoints/teachers/text.pt'), 'teacher checkpoint missing on Drive'
os.makedirs(OUT, exist_ok=True)
print('clean run: teacher', TEACHER, '| selected student', BEST)
"""),
    md("## 2. Upload `colab_text_bundle.zip` (code + cohort; the only upload)"),
    code("""
if not os.path.exists('/content/implementation/tools/pneumonia_bias.py'):
    up = files.upload()                                  # choose colab_text_bundle.zip (rebuilt on 13 Dec or later)
    zipfile.ZipFile(list(up)[0]).extractall('/content')
COHORT = '/content/data/nhamcs_cohort_2016_2022.csv'
assert os.path.exists('/content/implementation/tools/pneumonia_bias.py'), 'old bundle: rebuild colab_text_bundle.zip'
assert os.path.exists(COHORT), 'cohort CSV missing from the bundle'
os.chdir('/content/implementation'); sys.path.insert(0, '/content/implementation')
from ternary_diagnostic.data import apply_cohort_policy, load_cohort
clean_rows = apply_cohort_policy(load_cohort(COHORT))
assert len(clean_rows) == 14127, 'UNEXPECTED cohort size'
r = subprocess.run([sys.executable, '-m', 'pytest', 'tests/test_pneumonia_bias.py', 'tests/test_tokenizer.py',
                    '-q', '-p', 'no:cacheprovider'], capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
open(f'{OUT}/sanity_tests.txt', 'w').write(r.stdout + r.stderr)
assert r.returncode == 0, 'tests FAILED'
print('code, cohort and tests OK')
"""),
    md("## 3. Fix 1: pneumonia bias on the selected student (no retraining, a few minutes)"),
    code("""
!python tools/pneumonia_bias.py --run-dir {CLEAN}/{BEST} --cohort {COHORT}
assert os.path.exists(f'{CLEAN}/{BEST}/reports/pneumonia_bias.json')
"""),
    md("## 4. Fixes 2 and 3: pneumonia-weighted students and two more seeds (same teacher, about 35 minutes)"),
    code("""
NEW = ['s_v2_nolayer_pw2', 's_v2_nolayer_pw3', 's_v2_nolayer_seed1', 's_v2_nolayer_seed2']
NEW_STR = ' '.join(NEW)
!python tools/text_sweep.py --cohort {COHORT} --out {OUT} --skip-teachers {CLEAN}/{TEACHER} --students {NEW_STR}
for run in NEW:
    log = open(f'{OUT}/{run}/train.log', encoding='utf-8').read()
    train, val, test = map(int, re.findall(r'text rows: train (\\d+), val (\\d+), test (\\d+)', log)[-1])
    assert train + val + test == 14127, f'{run} did NOT use the cleaned cohort'
    assert os.path.exists(f'{OUT}/{run}/checkpoints/students/text.pt'), f'{run} did not finish: run this cell again'
print('all new students finished on the cleaned cohort')
"""),
    md("## 5. Pneumonia bias and saved probabilities for every new student"),
    code("""
for run in NEW:
    !python tools/pneumonia_bias.py --run-dir {OUT}/{run} --cohort {COHORT}
"""),
    md("""
## 6. Choose on VALIDATION only, then read the test numbers

Candidates: the selected clean student and the two pneumonia-weighted students, each with plain argmax and with its
validation-chosen bias. Rule: among candidates whose validation pneumonia recall is at least the teacher's validation
recall minus 3 points, take the highest validation macro-F1. The seed runs are not candidates; they show the noise.
"""),
    code("""
from ternary_diagnostic.evaluation.pneumonia_bias import biased_predictions, summary
dirs = {BEST: f'{CLEAN}/{BEST}', **{r: f'{OUT}/{r}' for r in NEW}}
rows = []
for run, d in dirs.items():
    rep = json.load(open(f'{d}/reports/pneumonia_bias.json'))
    pr = np.load(f'{d}/reports/probabilities.npz')
    for rule, b in (('argmax', 0.0), ('val-bias', rep['choice']['bias'])):
        v = summary(pr['val_y'], biased_predictions(pr['val_student'], b), 4)
        t = summary(pr['test_y'], biased_predictions(pr['test_student'], b), 4)
        rows.append(dict(run=run, rule=rule, bias=b, target=rep['choice']['target_recall'],
                         val_f1=v['macro_f1'], val_pneu=v['recall_1'], test_f1=t['macro_f1'], test_acc=t['accuracy'],
                         test_pneu=f"{t['pneumonia_caught']}/{t['pneumonia_total']}", test_pneu_r=t['recall_1'],
                         test_pneu_prec=t['pneumonia_precision']))
teach = json.load(open(f'{dirs[BEST]}/reports/pneumonia_bias.json'))['test']['teacher']
print(f"FP32 teacher on test: macro-F1 {teach['macro_f1']:.4f}, pneumonia {teach['pneumonia_caught']}/{teach['pneumonia_total']} "
      f"({teach['recall_1']:.3f}); proposal limit for the student: {teach['recall_1'] - 0.03:.3f}")
print(f"{'run':<22}{'rule':<10}{'bias':>5}{'val F1':>8}{'val pneu':>9}{'test F1':>9}{'test acc':>9}{'test pneu':>11}{'prec':>6}")
for r in rows:
    print(f"{r['run']:<22}{r['rule']:<10}{r['bias']:>5.2f}{r['val_f1']:>8.4f}{r['val_pneu']:>9.3f}{r['test_f1']:>9.4f}"
          f"{r['test_acc']:>9.4f}{r['test_pneu']:>11}{r['test_pneu_prec']:>6.2f}")
cands = [r for r in rows if 'seed' not in r['run'] and r['val_pneu'] >= r['target'] - 1e-12]
pick = max(cands, key=lambda r: r['val_f1']) if cands else max([r for r in rows if 'seed' not in r['run']], key=lambda r: r['val_pneu'])
print('\\nSELECTED (by validation only):', pick['run'], pick['rule'], f"bias {pick['bias']:.2f}",
      '| target reached on validation' if cands else '| NO candidate reached the target on validation')
print(f"  test: macro-F1 {pick['test_f1']:.4f}, accuracy {pick['test_acc']:.4f}, pneumonia {pick['test_pneu']} "
      f"({pick['test_pneu_r']:.3f}); drop vs teacher {100 * (teach['recall_1'] - pick['test_pneu_r']):.1f} points")
seeds = [r for r in rows if r['rule'] == 'argmax' and r['run'] in (BEST, 's_v2_nolayer_seed1', 's_v2_nolayer_seed2')]
print('\\nnoise between identical runs (selected setting, argmax): test macro-F1',
      [round(r['test_f1'], 4) for r in seeds], '| test pneumonia', [r['test_pneu'] for r in seeds])
json.dump({'rows': rows, 'selected': pick, 'teacher_test': teach}, open(f'{OUT}/selection.json', 'w'), indent=2)
"""),
    md("## 7. ONE zip with everything (reports, probabilities, logs, configs, student checkpoints), saved to Drive and downloaded"),
    code("""
stamp = time.strftime('%Y%m%d_%H%M')
ZIP = f'/content/text_pneumonia_everything_{stamp}.zip'
with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(Path(OUT).rglob('*')):
        if p.is_file() and p.suffix != '.zip' and not ('teachers' in p.parts and p.suffix == '.pt'):
            z.write(p, f'pneumonia_runs/{p.relative_to(OUT).as_posix()}',
                    compress_type=zipfile.ZIP_STORED if p.suffix == '.pt' else zipfile.ZIP_DEFLATED)
    for p in sorted(Path(f'{CLEAN}/{BEST}/reports').glob('*')):
        z.write(p, f'clean_selected_student_reports/{p.name}')
!cp {ZIP} /content/drive/MyDrive/fyp_runs/
print(f'zip: {ZIP} ({os.path.getsize(ZIP) / 1e6:.0f} MB), also saved to MyDrive/fyp_runs/')
files.download(ZIP)
"""),
]

notebook = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(HERE / "text_pneumonia.ipynb").write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print("written", HERE / "text_pneumonia.ipynb", len(cells), "cells")
