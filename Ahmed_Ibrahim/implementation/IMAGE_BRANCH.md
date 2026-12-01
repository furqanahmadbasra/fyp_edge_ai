# Chest-radiograph branch (Hassan's part)

Scope in the proposal (Table 10): radiograph preprocessing and CLAHE, FP32 teacher and ternary vision transformer,
radiograph baselines, image quality features. All of it exists in this code base; this note says what was added to make
the branch trainable on Colab, how to run it, and what can and cannot be claimed.

## What was already there
CLAHE and letterbox preprocessing, six image-quality features, augmentation without flips, `ImageEncoder` (ternary ViT:
16x16 patches, 8 blocks, 192 dimensions, 3 heads, 256-D output), dataset scanners for ChestX-ray14 and Kermany with
patient-level splits, teacher and student phases with distillation, INT8 post-training quantization and the ResNet-18 and
DenseNet-121 baselines.

## What was added
| Item | File | Why |
|---|---|---|
| **Teacher pre-trained on ChestX-ray14** (as in the proposal) | `pipelines/pretrain.py` (phase `pretrain`), `image.pretrain_epochs` | The FP32 encoder learns all 14 findings of every ChestX-ray14 image (multi-label), then phase `teachers` fine-tunes it on the 4 classes with Kermany, then the ternary student is distilled from it. Reports per-finding AUROC (CheXNet-style) on the official test patients. |
| One patient split for both stages | `pipelines/data.py: cxr14_assignment`, `data/splits.py: hash_split` | A hash of the patient id decides train or validation; NIH's official test patients stay in test. Both stages therefore agree on every patient, and no pre-training patient is in a test set (tested). |
| Optional class-balanced caps | `data/image_sampling.py`, `image.*_max_images` | Off by default now (all images are used); for quick trials. |
| ImageNet start from DeiT-Tiny | `models/image/pretrained.py`, `image.pretrained`, `image.bias` | A ViT from scratch on ~17k images is weak. The encoder has DeiT-Tiny's shape; its first 8 blocks, patch projection, class token and position embedding are loaded. Verified against real `timm` DeiT-Tiny: the encoder reproduces its features exactly (cosine 1.00000 after blocks 1, 4 and 8). The block biases are needed: without them, features after one block differ from DeiT by a cosine of about 0.2. |
| Fair CNN baselines | `pipelines/baselines.py` | ResNet-18 and DenseNet-121 also start from ImageNet when `image.pretrained` is set. |
| Kermany duplicates | `scan_kermany` | The Kaggle archive contains a second copy of the tree and macOS files; they are ignored. |
| Paired comparison | `evaluation/paired.py` | Table 3 targets are judged with a patient-level paired bootstrap: "met", "not met" or "inconclusive". |
| Image report | `tools/image_report.py` | Metrics with intervals per dataset, target verdicts, frozen integer model vs trained model, dataset-shortcut check, size, CPU latency. |
| Colab run | `colab/image_branch.ipynb`, `configs/image_colab.yaml`, `tools/make_colab_zip.py` | One notebook from data to report. |
| Tests | `tests/test_image_branch.py` | Sampling, DeiT conversion, paired bootstrap, an image-only run and the report. |

## Data
| | Images | Patients | Download |
|---|---|---|---|
| Kermany et al., Cell 2018 | 5,856 (1,583 normal, 4,273 pneumonia; children) | not stated in the archive; derived from file names | about 2.4 GB |
| NIH ChestX-ray14, CVPR 2017 | 112,120 (adults, 14 findings) | 30,805 | 12 archives, about 42 GB; about 5.6 GB as 224x224 cache |

## Size (computed from the code, full-size model, random weights)
Image branch with biases: 3,729,988 parameters, 94.9% ternary, **1.10 MB deployed vs 14.92 MB FP32 (13.6x)**. Biases add
about 30 KB. The system total in the proposal (3.37 MB) was computed without biases; with `image.bias: true` it rises by
that amount, so say "about 3.4 MB" if the biased model is the one reported.

## How to run
1. `python tools/make_colab_zip.py` on the laptop, then open `colab/image_branch.ipynb` in Colab with a GPU.
2. Kermany: Kaggle `paultimothymooney/chest-xray-pneumonia`, all 5,856 images.
3. ChestX-ray14: the notebook downloads the 12 official archives (links and MD5 checksums from PyHealth's loader), extracts
   and deletes each. `N_ARCHIVES` can be lowered; missing images are skipped. The label CSV link is also from PyHealth. The
   official `train_val_list.txt` and `test_list.txt` must be uploaded by hand (no verified direct link); without them the
   split is a patient-level hash split, not NIH's official one.
4. The notebook runs `pretrain`, `teachers`, `students`, the report, and the baselines.

## Limits to state when reporting results
* **Prevalences are natural in the test split** (normal and other dominate). Headline: macro-F1 and per-class sensitivity, not accuracy.
* **Two populations in one set.** Kermany is paediatric (1 to 5 years), ChestX-ray14 is adult. Pneumonia and normal come
  from both; COPD (emphysema) and "other" only from ChestX-ray14. Read the per-dataset table, and the dataset-shortcut
  check in the report: if a linear probe recovers the dataset from the embedding, part of the score may be dataset style.
* **Labels.** ChestX-ray14 labels are mined from radiology reports by NLP; "Consolidation" is mapped to pneumonia and
  "Infiltration" to other. Kermany pneumonia is bacterial or viral by the original authors' labelling.
* **Splits.** Patient-level in both sets. Kermany is re-split by patient (the distributed folders are not guaranteed to be
  patient-disjoint); ChestX-ray14 keeps its official patient-wise test list when the list file is present.
* **Not run here.** No dataset was available on this laptop, so no accuracy number exists yet. Everything above was tested
  on synthetic images; the weight conversion was verified against the real pretrained model.
* The teacher is pre-trained on ChestX-ray14 as the proposal says, but it starts from ImageNet DeiT-Tiny weights first. Add
  "initialised from ImageNet" to the wording.
