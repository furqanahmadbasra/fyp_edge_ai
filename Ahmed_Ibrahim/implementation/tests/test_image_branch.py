"""Radiograph branch: capped sampling, ImageNet initialisation, paired comparison and the image report."""

import importlib.util
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from conftest import make_kermany, tiny_config
from ternary_diagnostic.data import class_quotas, scan_kermany, subsample_records
from ternary_diagnostic.evaluation import drop_verdict, macro_f1_metric, paired_bootstrap, recall_metric
from ternary_diagnostic.models.image import ImageEncoder, convert_deit_state, load_pretrained_encoder
from ternary_diagnostic.pipelines import RunContext, run_pipeline
from ternary_diagnostic.pipelines.data import image_records

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def records(counts: dict[int, int]):
    return [SimpleNamespace(label=label, path=f"{label}_{i}.png") for label, n in counts.items() for i in range(n)]


# ----- capped sampling -----

def test_quotas_fill_small_classes_and_share_the_rest():
    assert class_quotas({0: 1583, 1: 4273}, 5000) == {0: 1583, 1: 3417}
    assert class_quotas({0: 100, 1: 100, 2: 100, 3: 100}, 200) == {0: 50, 1: 50, 2: 50, 3: 50}
    assert class_quotas({0: 10, 1: 5}, 100) == {0: 10, 1: 5}  # fewer records than the cap


def test_subsample_is_balanced_reproducible_and_order_free():
    data = records({0: 600, 1: 80, 2: 50, 3: 300})
    picked = subsample_records(data, 400, seed=1)
    counts = Counter(r.label for r in picked)
    assert len(picked) == 400 and counts[1] == 80 and counts[2] == 50  # rare classes kept whole
    assert counts[0] == counts[3] == 135
    assert [r.path for r in picked] == [r.path for r in subsample_records(data, 400, seed=1)]
    assert {r.path for r in picked} == {r.path for r in subsample_records(list(reversed(data)), 400, seed=1)}
    assert subsample_records(data, 0) == data and len(subsample_records(data, 5000)) == len(data)


def test_image_records_respects_the_cap(tmp_path):
    cfg = tiny_config(str(tmp_path / "run"))
    cfg.paths.kermany_root = str(make_kermany(tmp_path / "kermany", per_class=8))
    cfg.image.kermany_max_images = 12
    ctx = RunContext.create(cfg)
    parts = image_records(ctx)
    assert sum(len(v) for v in parts.values()) == 12
    patients = [{r.patient_id for r in v} for v in parts.values()]
    assert not (patients[0] & patients[1]) and not (patients[0] & patients[2]) and not (patients[1] & patients[2])


def test_kermany_scan_ignores_duplicate_tree_and_resource_forks(tmp_path):
    import shutil

    root = make_kermany(tmp_path / "chest_xray", per_class=4)
    once = len(scan_kermany(root))
    shutil.copytree(root, root / "chest_xray")            # the nested duplicate of the Kaggle archive
    shutil.copytree(root, tmp_path / "__MACOSX" / "x")    # resource-fork copies
    (root / "train" / "NORMAL" / "._junk.jpeg").write_bytes(b"x")
    assert len(scan_kermany(tmp_path)) == once


# ----- ImageNet initialisation -----

def fake_deit_state(dim: int, blocks: int, tokens: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    r = lambda *shape: rng.standard_normal(shape).astype(np.float32)  # noqa: E731
    state = {"cls_token": r(1, 1, dim), "pos_embed": r(1, tokens, dim), "patch_embed.proj.weight": r(dim, 3, 16, 16),
             "patch_embed.proj.bias": r(dim), "norm.weight": r(dim), "norm.bias": r(dim)}
    for i in range(blocks):
        state.update({f"blocks.{i}.attn.qkv.weight": r(3 * dim, dim), f"blocks.{i}.attn.qkv.bias": r(3 * dim),
                      f"blocks.{i}.attn.proj.weight": r(dim, dim), f"blocks.{i}.attn.proj.bias": r(dim),
                      f"blocks.{i}.mlp.fc1.weight": r(4 * dim, dim), f"blocks.{i}.mlp.fc1.bias": r(4 * dim),
                      f"blocks.{i}.mlp.fc2.weight": r(dim, 4 * dim), f"blocks.{i}.mlp.fc2.bias": r(dim)})
        for norm in ("norm1", "norm2"):
            state[f"blocks.{i}.{norm}.weight"], state[f"blocks.{i}.{norm}.bias"] = r(dim), r(dim)
    return state


def test_deit_conversion_splits_qkv_and_sums_the_colour_channels():
    state = fake_deit_state(dim=8, blocks=3, tokens=5)
    out = convert_deit_state(state, depth=2, in_channels=1)
    qkv = state["blocks.1.attn.qkv.weight"]
    for index, name in enumerate("qkv"):
        assert np.array_equal(out[f"blocks.1.attn.{name}.weight"], qkv[index * 8:(index + 1) * 8])
    assert np.allclose(out["patch_embed.proj.weight"], state["patch_embed.proj.weight"].sum(axis=1, keepdims=True))
    assert out["patch_embed.proj.weight"].shape == (8, 1, 16, 16)
    assert "blocks.2.attn.q.weight" not in out and not any(k.endswith(".bias") and "attn" in k for k in out)
    with_bias = convert_deit_state(state, depth=2, in_channels=1, with_bias=True)
    assert np.array_equal(with_bias["blocks.0.attn.v.bias"], state["blocks.0.attn.qkv.bias"][16:24])
    assert np.array_equal(with_bias["blocks.1.mlp.fc2.bias"], state["blocks.1.mlp.fc2.bias"])
    with pytest.raises(ValueError):
        convert_deit_state(state, depth=4)


def test_pretrained_weights_load_into_the_encoder(cfg):
    cfg.image.depth = 2
    cfg.image.bias = True
    encoder = ImageEncoder(cfg.image, cfg.quant)
    numpy_state = fake_deit_state(cfg.image.dim, blocks=3,
                                  tokens=(cfg.image.image_size // cfg.image.patch_size) ** 2 + 1)
    state = {k: torch.from_numpy(v) for k, v in numpy_state.items()}  # timm returns tensors
    info = load_pretrained_encoder(encoder, "deit_tiny", state=state)
    assert set(info["random_init"]) == {"out.weight", "out.bias"}
    q = encoder.blocks[1].attn.q.weight.detach().numpy()
    assert np.array_equal(q, numpy_state["blocks.1.attn.qkv.weight"][:cfg.image.dim])
    assert np.array_equal(encoder.blocks[1].attn.v.bias.detach().numpy(),
                          numpy_state["blocks.1.attn.qkv.bias"][2 * cfg.image.dim:])
    assert torch.isfinite(encoder(torch.randn(2, 1, cfg.image.image_size, cfg.image.image_size))).all()
    with pytest.raises(ValueError):
        load_pretrained_encoder(encoder, "unknown", state=state)


# ----- paired comparison -----

def test_paired_bootstrap_detects_a_real_difference_and_a_null_one():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 4, 600)
    groups = [f"p{i // 3}" for i in range(600)]

    def model(accuracy):
        probs = rng.dirichlet(np.ones(4), 600)
        right = rng.random(600) < accuracy
        probs[np.arange(600), np.where(right, labels, (labels + 1) % 4)] += 3.0
        return probs / probs.sum(1, keepdims=True)

    strong, weak, strong2 = model(0.9), model(0.5), model(0.9)
    f1 = macro_f1_metric(4)
    big = paired_bootstrap(f1, strong, weak, labels, groups, 300)
    assert big["low"] > 0.2
    null = paired_bootstrap(f1, strong, strong2, labels, groups, 300)
    assert null["low"] < 0 < null["high"]
    assert 0.0 <= paired_bootstrap(recall_metric(1), strong, weak, labels, None, 100)["high"] <= 1.0
    with pytest.raises(ValueError):
        paired_bootstrap(f1, strong, weak[:10], labels)


def test_drop_verdict_has_three_outcomes():
    assert drop_verdict({"low": -0.02, "high": 0.02}, 0.03) == "met"
    assert drop_verdict({"low": 0.04, "high": 0.09}, 0.03) == "not met"
    assert drop_verdict({"low": 0.00, "high": 0.07}, 0.03) == "inconclusive"
    assert drop_verdict({"low": float("nan"), "high": float("nan")}, 0.03) == "undefined"


# ----- image-only run and report -----

def test_image_only_run_and_report(tmp_path, monkeypatch, capsys):
    cfg = tiny_config(str(tmp_path / "run"))
    cfg.paths.kermany_root = str(make_kermany(tmp_path / "kermany", per_class=10))
    ctx = RunContext.create(cfg)
    run_pipeline(ctx, ["teachers", "students"], ["image"])
    assert ctx.checkpoint("teachers", "image").exists() and ctx.checkpoint("students", "image").exists()

    spec = importlib.util.spec_from_file_location("image_report", TOOLS / "image_report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, "argv", ["image_report", "--config", str(ctx.root / "config.yaml"), "--resamples", "20",
                                      "--latency-runs", "2"])
    module.main()
    report = __import__("json").loads(ctx.report("image_report").read_text(encoding="utf-8"))
    assert report["targets"]["macro_f1_drop"]["verdict"] in {"met", "not met", "inconclusive", "undefined"}
    assert 0.0 <= report["frozen_integer_model"]["agreement_with_trained_student"] <= 1.0
    assert report["size"]["compression"] > 1.0 and report["dataset_shortcut_check"]["source_probe"] is None
    assert "image branch" in capsys.readouterr().out


# ----- ChestX-ray14 pre-training (the planned teacher) -----

def make_cxr14(root, patients: int = 40, size: int = 40):
    """Miniature ChestX-ray14: images_001/images/*.png, Data_Entry_2017.csv and the two official lists."""
    import pandas as pd
    from PIL import Image

    rng = np.random.default_rng(1)
    findings = ["No Finding", "Pneumonia", "Emphysema", "Effusion", "Nodule", "Cardiomegaly|Effusion", "Consolidation"]
    folder = root / "images_001" / "images"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in range(1, patients + 1):
        for k in range(2):
            name = f"{p:08d}_{k:03d}.png"
            Image.fromarray(rng.integers(0, 255, (size, size + 4), dtype=np.uint8)).save(folder / name)
            rows.append({"Image Index": name, "Finding Labels": findings[(p + k) % len(findings)],
                         "Patient ID": p, "Patient Age": 40, "Patient Gender": "M", "View Position": "PA"})
    table = pd.DataFrame(rows)
    table.to_csv(root / "Data_Entry_2017.csv", index=False)
    test_patients = set(range(patients - 7, patients + 1))
    names = table["Image Index"]
    (root / "test_list.txt").write_text("\n".join(n for n in names if int(n[:8]) in test_patients), encoding="utf-8")
    (root / "train_val_list.txt").write_text("\n".join(n for n in names if int(n[:8]) not in test_patients),
                                             encoding="utf-8")
    return root


def test_hash_split_is_stable_whatever_subset_is_scanned():
    from ternary_diagnostic.data import hash_split

    everyone = [f"p{i}" for i in range(500)]
    full = hash_split(everyone, (0.7, 0.15, 0.15))
    subset = hash_split(everyone[::3], (0.7, 0.15, 0.15))
    where = {p: s for s, ps in full.items() for p in ps}
    assert all(where[p] == s for s, ps in subset.items() for p in ps)
    assert 0.6 < len(full["train"]) / 500 < 0.8 and full["val"] and full["test"]


def test_findings_vector_and_unmapped_images(tmp_path):
    from ternary_diagnostic.data import CXR14_FINDINGS, findings_vector, scan_chestxray14

    v = findings_vector("Cardiomegaly|Effusion")
    assert v.sum() == 2 and v[CXR14_FINDINGS.index("Effusion")] == 1 and findings_vector("No Finding").sum() == 0
    root = make_cxr14(tmp_path / "cxr")
    assert len(scan_chestxray14(root, keep_unmapped=True)) > len(scan_chestxray14(root))
    assert {r.label for r in scan_chestxray14(root, keep_unmapped=True)} >= {-100, 0, 1, 2, 3}


def test_pretraining_then_four_class_teacher_share_one_split(tmp_path):
    from ternary_diagnostic.data import scan_chestxray14
    from ternary_diagnostic.pipelines.data import cxr14_assignment
    from ternary_diagnostic.pipelines.pretrain import pretrain_image

    cfg = tiny_config(str(tmp_path / "run"))
    root = make_cxr14(tmp_path / "cxr")
    cfg.paths.cxr14_root = str(root)
    cfg.paths.kermany_root = str(make_kermany(tmp_path / "kermany", per_class=8))
    cfg.image.pretrain_epochs = 1
    ctx = RunContext.create(cfg)

    with pytest.raises(FileNotFoundError):                      # the teacher refuses to run before the pre-training
        run_pipeline(ctx, ["teachers"], ["image"])

    report = pretrain_image(ctx)
    assert ctx.checkpoint("teachers", "image_pretrain").exists() and ctx.report("pretrain_image").exists()
    assert set(report["test"]["per_finding"]) >= {"Pneumonia", "Effusion"} and report["images"]["test"] > 0

    run_pipeline(ctx, ["teachers", "students"], ["image"])
    four_class = image_records(ctx)
    pretraining = cxr14_assignment(scan_chestxray14(root, keep_unmapped=True), cfg.train.seed)
    where = {p: s for s, ps in pretraining.items() for p in ps}
    for split, recs in four_class.items():
        assert all(where[r.patient_id] == split for r in recs if r.source == "chestxray14")
    assert not any(r.patient_id in set(pretraining["train"]) | set(pretraining["val"]) for r in four_class["test"]
                   if r.source == "chestxray14")


def test_pretraining_is_skipped_when_not_configured(tmp_path):
    from ternary_diagnostic.pipelines.pretrain import pretrain_image

    ctx = RunContext.create(tiny_config(str(tmp_path / "run")))
    assert pretrain_image(ctx) == {}
