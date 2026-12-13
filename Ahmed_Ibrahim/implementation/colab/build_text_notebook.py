"""Builds text_branch.ipynb. Run: python colab/build_text_notebook.py

The notebook needs ONE upload (colab_text_bundle.zip = code + NHAMCS cohort CSV, made with
`python tools/make_colab_zip.py --text-bundle`) and produces ONE zip with every result.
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
# Text branch: clean-cohort run (NHAMCS triage records)

**One upload in, one zip out.** Run every cell from top to bottom (Runtime > Run all).

* Upload: `colab_text_bundle.zip` (code + `nhamcs_cohort_2016_2022.csv`). Make it on the laptop with
  `python tools/make_colab_zip.py --text-bundle` (from `Ahmed_Ibrahim/implementation`).
* Everything else is downloaded automatically (Python packages, Bio_ClinicalBERT from Hugging Face).
* The run trains two Bio_ClinicalBERT teachers and three ternary students on the **clean** cohort (a respiratory complaint is
  required and COVID visits are not counted as normal), chooses by validation macro-F1 only, then runs selective prediction
  and the INT8 and gradient-boosted-tree baselines.
* Every cell checks its own result and stops with a clear message if something is wrong.
* Results are written to Google Drive (`MyDrive/fyp_runs/text_clean`), so after a disconnect just run all cells again:
  finished runs are skipped.
* At the end **one zip** with every report, log, split, configuration, checkpoint, the code and the cohort used is saved to
  Drive and downloaded.

Needs a GPU runtime (Runtime > Change runtime type > T4 GPU) and about 3.5 GB of free Drive space (the sweep keeps a copy
of the 430 MB teacher in every student folder; the final zip skips those copies). About 40 to 60 minutes.
"""),
    md("## 1. GPU, packages and Google Drive"),
    code("""
import os, sys, json, glob, re, time, zipfile, subprocess
from pathlib import Path
import torch
assert torch.cuda.is_available(), 'NO GPU: Runtime > Change runtime type > T4 GPU, then run all cells again'
print('torch', torch.__version__, '|', torch.cuda.get_device_name(0))
!pip -q install pyyaml scikit-learn xgboost pytest transformers
from google.colab import drive, files
drive.mount('/content/drive')
OUT = '/content/drive/MyDrive/fyp_runs/text_clean'
os.makedirs(OUT, exist_ok=True)
print('results folder:', OUT)
"""),
    md("## 2. Upload `colab_text_bundle.zip` (the only upload)"),
    code("""
if not os.path.isdir('/content/implementation/ternary_diagnostic'):
    up = files.upload()                                  # choose colab_text_bundle.zip
    zipfile.ZipFile(list(up)[0]).extractall('/content')
COHORT = '/content/data/nhamcs_cohort_2016_2022.csv'
assert os.path.isdir('/content/implementation/ternary_diagnostic'), 'code missing: upload colab_text_bundle.zip'
assert os.path.exists(COHORT), 'cohort CSV missing: rebuild the zip with  python tools/make_colab_zip.py --text-bundle'
os.chdir('/content/implementation')
sys.path.insert(0, '/content/implementation')
print('code and cohort ready')
"""),
    md("## 3. Check the cohort (must be 18,274 visits -> 14,127 after the cleaning policy)"),
    code("""
from ternary_diagnostic.data import apply_cohort_policy, load_cohort
frame = load_cohort(COHORT)
clean = apply_cohort_policy(frame)
counts = clean['label'].value_counts().sort_index().to_dict()
print('visits:', len(frame), '-> after the cleaning policy:', len(clean))
print('class counts (0 normal, 1 pneumonia, 2 COPD, 3 other):', counts)
assert len(frame) == 18274 and len(clean) == 14127, 'UNEXPECTED cohort size: stop here and check the CSV'
assert counts == {0: 6281, 1: 1295, 2: 1062, 3: 5489}, 'UNEXPECTED class counts: stop here and check the policy'
COHORT_CHECK = {'visits': len(frame), 'after_policy': len(clean), 'class_counts': {int(k): int(v) for k, v in counts.items()}}
print('cohort OK')
"""),
    md("## 4. Sanity tests (a couple of minutes)"),
    code("""
r = subprocess.run([sys.executable, '-m', 'pytest', 'tests/test_tokenizer.py', 'tests/test_nhamcs.py',
                    'tests/test_quantization.py', '-q', '-p', 'no:cacheprovider'], capture_output=True, text=True)
print(r.stdout[-3000:], r.stderr[-2000:])
open(f'{OUT}/sanity_tests.txt', 'w').write(r.stdout + r.stderr)
assert r.returncode == 0, 'sanity tests FAILED: see the output above'
print('tests OK')
"""),
    md("## 5. Teachers and ternary students (the main run). If the session drops, run all cells again."),
    code("""
!python tools/text_sweep.py --cohort {COHORT} --out {OUT} --quick
summary = json.load(open(f'{OUT}/summary.json'))
assert len(summary['students']) == 3, f"only {len(summary['students'])} of 3 students finished: run this cell again"
BEST, TEACHER = summary['students'][0]['name'], summary['selected_teacher']
print('selected teacher:', TEACHER, '| selected student:', BEST)
"""),
    md("## 6. Proof that every run used the cleaned cohort (train + val + test must add up to 14,127)"),
    code("""
ROWS = {}
for log in sorted(glob.glob(f'{OUT}/*/train.log')):
    found = re.findall(r'text rows: train (\\d+), val (\\d+), test (\\d+)', open(log, encoding='utf-8').read())
    assert found, f'no split line in {log}'
    train, val, test = map(int, found[-1])
    run = Path(log).parent.name
    ROWS[run] = {'train': train, 'val': val, 'test': test}
    print(f'{run:<18} train {train:>6}  val {val:>5}  test {test:>5}  total {train + val + test}')
    assert train + val + test == 14127, f'{run} did NOT use the cleaned cohort'
print('all runs used the cleaned cohort')
"""),
    md("## 7. Selective prediction for the selected student (answer when confident, refer the rest)"),
    code("""
!python tools/selective_report.py --checkpoint {OUT}/best_student_text.pt --run-dir {OUT}/{BEST} --cohort {COHORT}
assert os.path.exists(f'{OUT}/{BEST}/reports/selective_text.json'), 'selective report missing'
"""),
    md("## 8. Baselines on the same split: INT8 post-training quantization of the teacher, and gradient-boosted trees"),
    code("""
!python -m ternary_diagnostic train --phase baselines --modality text --set paths.cohort_csv={COHORT} --set paths.output_dir={OUT}/{TEACHER} > {OUT}/baselines_stdout.log 2>&1
try:
    b = json.load(open(f'{OUT}/{TEACHER}/reports/baselines.json'))
    print('trees  macro-F1 %.3f' % b['tabular']['test']['macro_f1'])
    print('INT8   macro-F1 %.3f' % b['ptq_int8']['text']['all']['macro_f1'])
except Exception as error:   # the baselines are extra: a failure here must not lose the main results
    print('BASELINES FAILED (main results are safe; see baselines_stdout.log in the zip):', error)
"""),
    md("## 9. Run information (versions, GPU, checks) saved with the results"),
    code("""
import transformers
info = {'finished': time.strftime('%Y-%m-%d %H:%M:%S'), 'gpu': torch.cuda.get_device_name(0),
        'torch': torch.__version__, 'transformers': transformers.__version__, 'python': sys.version,
        'cohort_check': COHORT_CHECK, 'split_rows_per_run': ROWS,
        'selected_teacher': TEACHER, 'selected_student': BEST, 'students': summary['students']}
json.dump(info, open(f'{OUT}/run_info.json', 'w'), indent=2)
!pip freeze > {OUT}/pip_freeze.txt
!cat {OUT}/summary.txt
"""),
    md("""
## 10. ONE zip with everything, saved to Drive and downloaded

Contains: every run folder (configs, logs, splits, reports), all student checkpoints, `best_student_text.pt`, the selected
teacher's checkpoint (about 430 MB; set the switch below to False for a small zip), summaries, run information, sanity-test
output, the code and the cohort CSV used. Teacher copies inside the student folders are skipped (exact duplicates).
"""),
    code("""
INCLUDE_SELECTED_TEACHER_WEIGHTS = True    # about 430 MB; needed to re-distil or re-run the INT8 baseline later
INCLUDE_OTHER_TEACHER_WEIGHTS = False      # the teacher that lost on validation (about 430 MB more)

stamp = time.strftime('%Y%m%d_%H%M')
ZIP = f'/content/text_clean_everything_{stamp}.zip'
lines = []
with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(Path(OUT).rglob('*')):
        if not p.is_file() or p.suffix == '.zip':
            continue
        rel = p.relative_to(OUT)
        if p.suffix == '.pt' and 'teachers' in rel.parts:
            is_selected = rel.parts[0] == TEACHER
            if not ((is_selected and INCLUDE_SELECTED_TEACHER_WEIGHTS) or
                    (rel.parts[0].startswith('t_') and not is_selected and INCLUDE_OTHER_TEACHER_WEIGHTS)):
                continue                            # duplicates inside student folders, or switched off
        z.write(p, f'results/{rel.as_posix()}', compress_type=zipfile.ZIP_STORED if p.suffix == '.pt' else zipfile.ZIP_DEFLATED)
        lines.append(f'{p.stat().st_size:>12,}  results/{rel.as_posix()}')
    for p in sorted(Path('/content/implementation').rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and p.suffix not in ('.pyc', '.pt', '.zip'):
            z.write(p, f'inputs/code/{p.relative_to("/content/implementation").as_posix()}')
    z.write(COHORT, f'inputs/{Path(COHORT).name}')
    lines.append(f'{Path(COHORT).stat().st_size:>12,}  inputs/{Path(COHORT).name}')
    z.writestr('MANIFEST.txt', 'Text branch, clean cohort run\\n'
               f'finished {info["finished"]} on {info["gpu"]}\\n'
               f'selected teacher {TEACHER}, selected student {BEST}\\n\\n' + '\\n'.join(lines) + '\\n')
size_mb = os.path.getsize(ZIP) / 1e6
!cp {ZIP} /content/drive/MyDrive/fyp_runs/
print(f'zip: {ZIP} ({size_mb:.0f} MB), also saved to MyDrive/fyp_runs/{Path(ZIP).name}')
files.download(ZIP)   # if the browser download fails, take the copy from Google Drive
"""),
]

notebook = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(HERE / "text_branch.ipynb").write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print("written", HERE / "text_branch.ipynb", len(cells), "cells")
