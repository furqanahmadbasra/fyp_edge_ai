"""Builds image_branch.ipynb. Run: python colab/build_notebook.py   (kept as a script so the notebook is reproducible)."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Links and checksums as used by PyHealth's loader (pyhealth.datasets.chestxray14), copied verbatim.
ARCHIVES = [
    ("vfk49d74nhbxq3nqjg0900w5nvkorp5c", "fe8ed0a6961412fddcbb3603c11b3698"),
    ("i28rlmbvmfjbl8p2n3ril0pptcmcu9d1", "ab07a2d7cbe6f65ddd97b4ed7bde10bf"),
    ("f1t00wrtdk94satdfb9olcolqx20z2jp", "2301d03bde4c246388bad3876965d574"),
    ("0aowwzs5lhjrceb3qp67ahp0rd1l1etg", "9f1b7f5aae01b13f4bc8e2c44a4b8ef6"),
    ("v5e3goj22zr6h8tzualxfsqlqaygfbsn", "1861f3cd0ef7734df8104f2b0309023b"),
    ("asi7ikud9jwnkrnkj99jnpfkjdes7l6l", "456b53a8b351afd92a35bc41444c58c8"),
    ("jn1b4mw4n6lnh74ovmcjb8y48h8xj07n", "1075121ea20a137b87f290d6a4a5965e"),
    ("tvpxmn7qyrgl0w8wfh9kqfjskv6nmm1j", "b61f34cec3aa69f295fbb593cbd9d443"),
    ("upyy3ml7qdumlgk2rfcvlb9k6gvqq2pj", "442a3caa61ae9b64e61c561294d1e183"),
    ("l6nilvfa9cg3s28tqv1qc1olm3gnz54p", "09ec81c4c31e32858ad8cf965c494b74"),
    ("hhq8fkdgvcari67vfhs7ppg2w6ni4jze", "499aefc67207a5a97692424cf5dbeed5"),
    ("ioqwiy20ihqwyr8pf4c24eazhh281pbu", "dc9fda1757c2de0032b63347a7d2895c"),
]
LABELS_URL = ("https://nihcc.app.box.com/index.php?rm=box_download_shared_file&vanity_name=ChestXray-NIHCC"
              "&file_id=f_219760887468")


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


DOWNLOAD = '''
import hashlib, os, shutil, subprocess
CXR14_ROOT = '/content/data/cxr14'
N_ARCHIVES = 1 if TRIAL else 12      # 12 = the whole dataset (112,120 images)
ARCHIVES = %s
os.makedirs(CXR14_ROOT, exist_ok=True)

def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()

for i, (key, want) in enumerate(ARCHIVES[:N_ARCHIVES], 1):
    folder = f'{CXR14_ROOT}/images_{i:02d}'
    if os.path.isdir(folder) and os.listdir(folder):
        print('have', folder)
        continue
    tar = f'/content/images_{i:02d}.tar.gz'
    for attempt in range(3):
        subprocess.run(['wget', '-q', '-c', '-O', tar, f'https://nihcc.box.com/shared/static/{key}.gz'])
        if os.path.exists(tar) and md5(tar) == want:
            break
        print('checksum mismatch, retrying archive', i)
    else:
        raise RuntimeError(f'archive {i} failed the checksum')
    os.makedirs(folder, exist_ok=True)
    subprocess.run(['tar', '-xzf', tar, '-C', folder], check=True)
    os.remove(tar)
    print(f'archive {i}/{N_ARCHIVES} done, free disk %%.0f GB' %% (shutil.disk_usage('/content').free / 1e9))
''' % ("[\n" + "".join(f"    ({k!r}, {m!r}),\n" for k, m in ARCHIVES) + "]")

LABELS = '''
!wget -q -O {CXR14_ROOT}/Data_Entry_2017_v2020.csv "%s"
up = files.upload()                      # choose train_val_list.txt and test_list.txt (or cancel to skip)
for name in up:
    shutil.move(name, f'{CXR14_ROOT}/{name}')
from ternary_diagnostic.data import scan_chestxray14
rec = scan_chestxray14(CXR14_ROOT, keep_unmapped=True)
print(len(rec), 'images found (full dataset: 112,120), patients', len({x.patient_id for x in rec}))
print('official split present:', Counter(x.official_split for x in rec))
mapped = [x for x in rec if x.label >= 0]
print('with a 4-class label (0 normal, 1 pneumonia, 2 copd, 3 other):', len(mapped), Counter(x.label for x in mapped))
assert len(rec) > 4000, "too few ChestX-ray14 images: check the download cell"
''' % LABELS_URL

cells = [
    md("""
# Chest-radiograph branch (Hassan's part), as planned in the proposal
1. **pretrain**: FP32 teacher encoder pre-trained on NIH ChestX-ray14's 14 findings (starts from ImageNet DeiT-Tiny).
2. **teachers**: fine-tune on the 4 classes (normal, pneumonia, COPD, other) with ChestX-ray14 + Kermany.
3. **students**: ternary (1.58-bit) ViT by QAT + distillation from that teacher.
4. report, then baselines (INT8 post-training quantization, ResNet-18, DenseNet-121).

Data: Kermany 5,856 images (about 2.4 GB) + ChestX-ray14 112,120 images from 30,805 patients (about 42 GB in 12 archives).
Runtime: GPU. Disk: about 50 GB free is needed for all of ChestX-ray14 plus the cache.
"""),
    code("""
import torch, shutil
print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU: Runtime > Change runtime type')
print('free disk: %.0f GB' % (shutil.disk_usage('/content').free / 1e9))
!pip -q install timm opencv-python-headless scikit-learn pyyaml kaggle pytest
"""),
    md("""
## Run mode. Do the TRIAL first.
`TRIAL = True` uses 1 archive and 1 epoch per phase: it only proves that downloads, training and reports work (its scores mean nothing).
When it finishes, set `TRIAL = False` and run the notebook again from this cell. Checkpoints and reports are copied to Google Drive after
every phase; the image cache stays on the Colab disk and is rebuilt in a new session.
"""),
    code("""
TRIAL = True
from google.colab import drive
drive.mount('/content/drive')
import os, shutil
OUT = '/content/runs/image_trial' if TRIAL else '/content/runs/image'
SAVE = '/content/drive/MyDrive/fyp_runs/' + os.path.basename(OUT)

def save_to_drive():
    os.makedirs(SAVE, exist_ok=True)
    for name in ('checkpoints', 'reports', 'splits'):
        if os.path.isdir(f'{OUT}/{name}'):
            shutil.copytree(f'{OUT}/{name}', f'{SAVE}/{name}', dirs_exist_ok=True)
    print('saved to', SAVE)

if os.path.isdir(SAVE) and not os.path.isdir(OUT + '/checkpoints'):
    shutil.copytree(SAVE, OUT, dirs_exist_ok=True)
    print('restored an earlier run from Drive; skip the phases whose checkpoints already exist')
"""),
    md("## 2. Code (build `colab_image_code.zip` on the laptop with `python tools/make_colab_zip.py`)"),
    code("""
from google.colab import files
files.upload()                           # choose colab_image_code.zip
!unzip -q -o colab_image_code.zip -d /content
%cd /content/implementation
"""),
    md("## 3. Kermany paediatric chest X-rays (Kaggle, about 2.4 GB). Upload `kaggle.json` first."),
    code("""
import os
files.upload()                           # choose kaggle.json
os.makedirs('/root/.kaggle', exist_ok=True)
!mv kaggle.json /root/.kaggle/ && chmod 600 /root/.kaggle/kaggle.json
!kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p /content/data --unzip
KERMANY_ROOT = '/content/data'
from ternary_diagnostic.data import scan_kermany
from collections import Counter
r = scan_kermany(KERMANY_ROOT)
print(len(r), 'images (expected 5,856)', Counter(x.label for x in r), 'patients', len({x.patient_id for x in r}))
"""),
    md("""
## 4. NIH ChestX-ray14: 12 archives, each downloaded, checked against its MD5, extracted and deleted
Links and checksums are the ones used by the PyHealth loader (`pyhealth.datasets.chestxray14`). `N_ARCHIVES = 12` is the
whole dataset; the first archive holds 4,999 images and most others 10,000, so 6 gives about half if time is short.
"""),
    code(DOWNLOAD),
    md("""
Label file and the official train/test lists. The label CSV link is the one PyHealth uses. I could not verify a direct link
for `train_val_list.txt` and `test_list.txt`: get them from the NIH Box folder (https://nihcc.app.box.com/v/ChestXray-NIHCC)
and upload them below. **Without them the split is a patient-level hash split (70/15/15), not NIH's official one.** That is
fine for the project but must be stated.
"""),
    code(LABELS),
    md("## 5. Sanity tests on this machine (a few minutes)"),
    code("!python -m pytest tests/test_image_branch.py tests/test_quantization.py tests/test_encoders.py -q -p no:cacheprovider"),
    md("""
## 6. Train: pre-train the teacher on ChestX-ray14, fine-tune it on 4 classes, then the ternary student
The first epoch also decodes, applies CLAHE to and caches every image (an estimate of 30 to 60 minutes for all 112,120);
later epochs read the cache. Total time has not been measured: plan on a few hours on a T4, split into the three phases
below so each can be re-run. Copy `/content/runs` to Drive after each phase.
"""),
    code("""
SETS = f"--set paths.kermany_root={KERMANY_ROOT} --set paths.cxr14_root={CXR14_ROOT} --set paths.output_dir={OUT}"
if TRIAL:
    SETS += " --set image.pretrain_epochs=1 --set train.epochs_teacher=1 --set train.epochs_student=1 --set quant.fp_warmup_steps=20"
print(SETS)
"""),
    code("""
%%time
!python -m ternary_diagnostic train --config configs/image_colab.yaml --phase pretrain --modality image {SETS}
save_to_drive()
"""),
    code("""
%%time
!python -m ternary_diagnostic train --config configs/image_colab.yaml --phase teachers --modality image {SETS}
save_to_drive()
"""),
    code("""
%%time
!python -m ternary_diagnostic train --config configs/image_colab.yaml --phase students --modality image {SETS}
save_to_drive()
"""),
    md("## 7. Report: metrics with intervals, Table 3 targets, integer-model check, dataset-shortcut check, size, latency"),
    code("""
!python tools/image_report.py --config configs/image_colab.yaml {SETS}
save_to_drive()
"""),
    md("## 8. Baselines (INT8 post-training quantization, ResNet-18, DenseNet-121 from ImageNet). Slow: two extra networks."),
    code("""
!python -m ternary_diagnostic train --config configs/image_colab.yaml --phase baselines --modality image {SETS}
import json
b = json.load(open(OUT + '/reports/baselines.json'))
print('INT8 post-training quantization of the FP32 ViT teacher: macro-F1 %.3f' % b['ptq_int8']['image']['all']['macro_f1'])
for arch, r in b['cnn'].items():
    print('%-12s macro-F1 %.3f' % (arch, r['test']['all']['macro_f1']))
save_to_drive()
pre = json.load(open(OUT + '/reports/pretrain_image.json'))
print('ChestX-ray14 pre-training, mean AUROC over 14 findings: val %.3f, test %.3f' % (pre['val']['mean_auroc'], pre['test']['mean_auroc']))
"""),
    md("For the MVS demonstration download `checkpoints/students/image.pt` from the Drive folder (see `SAVE`)."),
    md("## 9. Download everything"),
    code("""
import os
!cd {OUT} && zip -qr /content/image_reports.zip reports splits config.yaml train.log
files.download('/content/image_reports.zip')
"""),
]

notebook = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(HERE / "image_branch.ipynb").write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print("written", HERE / "image_branch.ipynb", len(cells), "cells")
