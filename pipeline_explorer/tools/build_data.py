"""Builds the data files of the Pipeline Explorer from the project's real result files.

Writes
  assets/data/results.js       every number shown on the Results and Evidence pages
  assets/data/text_student.js  the trained ternary text student (2-bit packed weights) for in-browser inference
  tools/reference_cases.json   outputs for test records, used by tools/verify_model.js

Run from anywhere:  python pipeline_explorer/tools/build_data.py
With PyTorch, the reference outputs come from PyTorch. Without it (Windows Smart App Control blocks it on the team
laptop), the checkpoint is read by tools/pt_reader.py (bit-exact: it reproduces the earlier export tensor for
tensor) and the reference probabilities come from the browser port, which matched PyTorch on the earlier weights
(tools/reference_cases_torch_earlier_weights.json, worst difference 3.4e-4).
"""

from __future__ import annotations

import base64
import collections
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SITE = HERE.parent
ROOT = SITE.parent
AI = ROOT / "Ahmed_Ibrahim"
IMPL = AI / "implementation"
BUILD = AI / "g2_documents" / "build"
SWEEP = AI / "runs_clean_2026_12_13" / "results"   # clean cohort (14,127 visits), 13 Dec 2026
# Furqan reorganised his folders on 13-15 Dec: development runs and the final run now live in different places.
AUDIO_ROOT = ROOT / "Furqan_Basra/project_fyp/audio_pipeline"


def audio_run(folder: str) -> Path:
    """A run folder by name, wherever Furqan's reorganisation put it (exactly one match required)."""
    hits = [p for p in AUDIO_ROOT.rglob(folder) if p.is_dir() and (p / "run_config_and_summary.json").exists()]
    if len(hits) != 1:
        raise SystemExit(f"audio run {folder}: expected one folder, found {len(hits)}")
    return hits[0]

AUDIO_MAIN = AUDIO_ROOT / "final_organized_ipynb_pipelines/outputs_of_those_ipynb_files/outputs_our_fyp_pipline" / "stage5b_part2_ternary_1_58bit_5fold_results_2026_12_09_09_59"   # final 1.58-bit student, 190 patients
OUT = SITE / "assets" / "data"

sys.path.insert(0, str(IMPL))
sys.path.insert(0, str(BUILD))


def b64(array: np.ndarray, dtype) -> str:
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode("ascii")


# ------------------------------------------------------------------------------------------------ audio
def roc_points(y: np.ndarray, s: np.ndarray, n: int = 60) -> list[list[float]]:
    order = np.argsort(-s)
    y, s = y[order], s[order]
    pos, neg = y.sum(), (1 - y).sum()
    tpr, fpr, tp, fp = [0.0], [0.0], 0, 0
    for i in range(len(y)):
        tp += y[i]
        fp += 1 - y[i]
        if i == len(y) - 1 or s[i] != s[i + 1]:
            tpr.append(tp / pos)
            fpr.append(fp / neg)
    pts = list(zip(fpr, tpr))
    if len(pts) > n:
        idx = np.linspace(0, len(pts) - 1, n).round().astype(int)
        pts = [pts[i] for i in idx]
    return [[round(a, 4), round(b, 4)] for a, b in pts]


def auc(y: np.ndarray, s: np.ndarray) -> float:
    pos, neg = s[y == 1], s[y == 0]
    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (len(pos) * len(neg)))


def audio_block() -> dict:
    classes = ["Healthy", "COPD", "Pneumonia"]  # class order of the audio pipeline
    folds, ys, ps = [], [], []
    for f in range(1, 6):
        d = json.loads((AUDIO_MAIN / f"fold_{f}_ternary_oof.json").read_text())
        y = np.array(d["y_true"])
        p = np.array(d["y_probs"])
        ys.append(y)
        ps.append(p)
        folds.append({
            "fold": f, "patients": int(len(y)), "best_epoch": d["best_epoch"],
            "macro_f1": round(d["test_macro_f1"], 4), "auroc": round(d["test_auroc"], 4),
            "accuracy": round(d["test_accuracy"], 4), "runtime_min": round(d["runtime_sec"] / 60, 1),
            "train_loss": [round(v, 4) for v in d["hist_tr_loss"]],
            "val_loss": [round(v, 4) for v in d["hist_va_loss"]],
            "val_f1": [round(v, 4) for v in d["hist_va_f1"]],
        })
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    pred = p.argmax(1)
    cm = np.zeros((3, 3), int)
    for t, q in zip(y, pred):
        cm[t, q] += 1
    roc = {}
    for k, name in enumerate(classes):
        yk = (y == k).astype(int)
        roc[name] = {"auc": round(auc(yk, p[:, k]), 4), "points": roc_points(yk, p[:, k])}
    summary = json.loads((AUDIO_MAIN / "run_config_and_summary_ternary.json").read_text())
    runs = []
    for folder, label in [("fyp_audio_mamba3_complete_results_11_29_10_15_pm", "Earlier 16 kHz SincNet-CNN-Mamba, 5 folds, 29 Nov"),
                          ("fyp_audio_mamba3_complete_results_11_30_10_27_am", "Earlier 16 kHz SincNet-CNN-Mamba, 3 folds, 30 Nov"),
                          ("compact_v2_fyp_audio_mamba3_complete_results_12_3_10_5_pm", "Earlier compact variant, 3 folds, 3 Dec"),
                          ("transformer_v1_fyp_audio_complete_results", "Earlier transformer variant, 3 folds, 4 Dec")]:
        s = json.loads((audio_run(folder) / "run_config_and_summary.json").read_text())
        a = s["pooled_argmax"]
        runs.append({"label": label, "patients": s["total_unseen_patients"], "macro_f1": round(a["macro_f1"], 3),
                     "accuracy": round(a["accuracy"], 3), "auroc": round(a["auroc"], 3)})
    # per-hospital breakdown, copied from the run's own report (dataset_and_hospital_breakdown.txt)
    hospitals = []
    text = (AUDIO_MAIN / "dataset_and_hospital_breakdown_ternary.txt").read_text()
    current = None
    for line in text.splitlines():
        s = line.strip()
        if s and ":" in s and "/" in s and "(" in s and not s.startswith("-") and not s.startswith("["):
            name, rest = s.split(":", 1)
            got, tot = rest.split("(")[0].strip().split("/")
            current = {"dataset": name.strip(), "correct": int(got), "total": int(tot), "classes": []}
            hospitals.append(current)
        elif s.startswith("- ") and current is not None and "/" in s:
            name, rest = s[2:].split(":", 1)
            got, tot = rest.split("(")[0].strip().split("/")
            current["classes"].append({"name": name.strip(), "correct": int(got), "total": int(tot)})
    arch = summary.get("model_arch", {})
    rename = {"acc": "accuracy"}
    pooled = {rename.get(k, k): round(v, 4) for k, v in summary["ternary_pooled_argmax"].items()}
    pooled_calib = {rename.get(k, k): round(v, 4) for k, v in summary["ternary_pooled_calib"].items()}
    assert abs(pooled["macro_f1"] - 0.6784) < 1e-3 and int(np.trace(cm)) == 147, "audio summary does not match the final run"
    return {"classes": classes, "folds": folds, "confusion": cm.tolist(), "roc": roc,
            "pooled": pooled, "pooled_calib": pooled_calib,
            "patients": int(len(y)), "class_counts": [int((y == k).sum()) for k in range(3)],
            "runs": runs, "hospitals": hospitals,
            "arch": {"params": arch.get("ternary_params", 0) + arch.get("fp16_small_params", 0),
                     "packed_mb": arch.get("real_packed_2bit_disk_mb")}}


# ------------------------------------------------------------------------------------------------ text
def text_block() -> dict:
    summary = json.loads((SWEEP / "summary.json").read_text())
    student_name = summary["students"][0]["name"]          # selected by validation macro-F1
    rep = json.loads((SWEEP / student_name / "reports" / "student_text.json").read_text())
    teacher_name = summary["selected_teacher"]
    trep = json.loads((SWEEP / teacher_name / "reports" / "teacher_text.json").read_text())
    cohort = json.loads((SWEEP / student_name / "reports" / "text_cohort.json").read_text())
    hist = [{"epoch": h["epoch"], "ce": round(h["train"]["ce"], 4), "kd": round(h["train"]["kd"], 4),
             "layers": round(h["train"]["layers"], 2) if "layers" in h["train"] else None,
             "val_f1": round(h["val"]["macro_f1"], 4),
             "val_auroc": round(h["val"]["macro_auroc"], 4)} for h in rep["fit"]["history"]]
    t = rep["test"]["all"]
    tt = trep["test"]["all"] if "test" in trep else None
    return {
        "student": {"run": student_name, "n_test": t["n"], "accuracy": round(t["accuracy"], 4),
                    "macro_f1": round(t["macro_f1"], 4), "auroc": round(t["macro_auroc"], 4), "ece": round(t["ece"], 4),
                    "per_class": {k: {m: round(v, 4) for m, v in d.items()} for k, d in t["per_class"].items()},
                    "confusion": t["confusion_matrix"], "history": hist},
        "teacher": ({"run": teacher_name, "accuracy": round(tt["accuracy"], 4), "macro_f1": round(tt["macro_f1"], 4),
                     "auroc": round(tt["macro_auroc"], 4), "confusion": tt.get("confusion_matrix")} if tt else None),
        "sweep": [{"name": s["name"], "epochs": s["epochs"], "val_f1": round(s["val_macro_f1"], 4),
                   "test_f1": round(s["test_macro_f1"], 4), "acc": round(s["test_accuracy"], 4),
                   "auroc": round(s["test_auroc"], 4), "pneumonia": round(s["recall"]["pneumonia"], 3)}
                  for s in summary["students"]],
        "cohort": cohort,
    }


# ------------------------------------------------------------------------------------------------ project
def project_block() -> dict:
    import spec
    root = ET.parse(BUILD / "junit_2026-12-15.xml").getroot()
    by_file = collections.Counter(tc.get("classname").split(".")[-1] for tc in root.iter("testcase"))
    suite_time = sum(float(tc.get("time", 0)) for tc in root.iter("testcase"))
    return {
        "size": spec.SIZE_ROWS, "latency": spec.LATENCY_ROWS, "edge": spec.EDGE, "edge_rows": spec.EDGE_ROWS, "edge_image_note": spec.EDGE_IMAGE_NOTE, "edge_headers": spec.EDGE_HEADERS, "edge_device": spec.EDGE_DEVICE, "text_results": spec.TEXT_RESULTS,
        "audio_fp32": spec.AUDIO_FP32, "audio_compression": spec.AUDIO_COMPRESSION, "defects": spec.DEFECTS, "changes": spec.CHANGES,
        "n_fr": len(spec.FR), "n_nfr": len(spec.NFR), "n_refs": len(spec.REFS),
        "tests": {"total": sum(by_file.values()), "seconds": round(suite_time, 1),
                  "by_file": dict(sorted(by_file.items(), key=lambda kv: -kv[1]))},
    }


# ------------------------------------------------------------------------------------------------ model
LINEARS = ("attn.q", "attn.k", "attn.v", "attn.o", "mlp.fc1", "mlp.fc2")


def _cases(TriageRecord) -> list:
    """The test records whose outputs the browser port must reproduce."""
    return [
        TriageRecord(age=67, sex="male", resp_rate=26, spo2=91, temperature_c=38.4, heart_rate=108, sbp=132,
                     chief_complaint="cough and fever for 3 days"),
        TriageRecord(age=58, sex="female", resp_rate=24, spo2=89, temperature_c=36.8, heart_rate=96, sbp=150,
                     chief_complaint="SOB, wheezing, COPD exacerbation"),
        TriageRecord(age=25, sex="female", resp_rate=16, spo2=99, temperature_c=36.9, heart_rate=78, sbp=118,
                     chief_complaint="sore throat"),
        TriageRecord(age=44, sex="male", resp_rate=18, spo2=97, temperature_c=37.2, heart_rate=88, sbp=126,
                     chief_complaint="chest pain"),
        TriageRecord(age=81, sex="female", resp_rate=32, spo2=86, temperature_c=39.1, heart_rate=121, sbp=88,
                     chief_complaint="confusion, productive cough with sputum"),
        TriageRecord(age=35, sex=None, resp_rate=None, spo2=None, temperature_c=None, heart_rate=None, sbp=None,
                     chief_complaint=""),
        TriageRecord(age=52, sex="male", resp_rate=20, spo2=95, temperature_c=100.9, heart_rate=101, sbp=139,
                     chief_complaint="coughing up blood, difficulty breathing"),
    ]


def model_block() -> tuple[dict, dict]:
    import torch
    from ternary_diagnostic.config import config_from_dict
    from ternary_diagnostic.data.text_datasets import row_to_record  # noqa: F401  (import check)
    from ternary_diagnostic.models.text.tokenizer import ClinicalTokenizer, TriageRecord
    from ternary_diagnostic.models.unimodal import build_unimodal
    from ternary_diagnostic.quantization.functional import ternary_quantize
    from ternary_diagnostic.quantization.packing import pack_ternary

    ck = torch.load(SWEEP / "best_student_text.pt", map_location="cpu", weights_only=False)
    cfg = config_from_dict(ck["config"])
    model = build_unimodal("text", cfg)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    sd = ck["model"]

    tensors, layer_stats = {}, []
    for i in range(cfg.text.depth):
        for name in LINEARS:
            key = f"encoder.blocks.{i}.{name}.weight"
            w = sd[key].float()
            q, scale = ternary_quantize(w, cfg.quant.eps)
            tensors[key] = {"kind": "ternary", "shape": list(w.shape), "scale": float(scale),
                            "data": base64.b64encode(pack_ternary(q).numpy().tobytes()).decode("ascii")}
            qn = q.numpy()
            layer_stats.append({"layer": f"block {i + 1} · {name}", "shape": list(w.shape), "scale": round(float(scale), 5),
                                "neg": round(float((qn == -1).mean()), 4), "zero": round(float((qn == 0).mean()), 4),
                                "pos": round(float((qn == 1).mean()), 4)})
    for key, v in sd.items():
        if key in tensors or not key.startswith(("encoder.", "head.")):
            continue
        tensors[key] = {"kind": "f32", "shape": list(v.shape), "data": b64(v.float().numpy(), np.float32)}

    # A real latent (full-precision) weight crop for the 1.58-bit page, with its own scale.
    w = sd["encoder.blocks.0.attn.q.weight"].float()
    crop = w[:24, :24].numpy()
    hist_vals = (w / w.abs().mean()).flatten().numpy()
    counts, edges = np.histogram(np.clip(hist_vals, -3, 3), bins=60, range=(-3, 3))
    quant_demo = {"layer": "block 1 · attn.q (first 24 × 24 of 256 × 256)", "latent": np.round(crop, 5).tolist(),
                  "layer_mean_abs": round(float(w.abs().mean()), 6),
                  "hist": {"counts": counts.tolist(), "lo": -3, "hi": 3}}

    tok = ClinicalTokenizer(cfg.text.max_tokens, cfg.text.token_scheme)
    cases = _cases(TriageRecord)
    ref = []
    with torch.no_grad():
        for r in cases:
            ids = tok.encode(r)
            ids_t = torch.tensor([ids or [0]])
            mask = torch.tensor([[True] * len(ids)] if ids else [[False]])
            logits = model({"ids": ids_t, "mask": mask})["logits"][0]
            ref.append({"record": {k: getattr(r, k) for k in ("age", "sex", "resp_rate", "spo2", "temperature_c",
                                                              "heart_rate", "sbp", "chief_complaint")},
                        "tokens": tok.tokens(r), "ids": ids, "serialized": tok.serialize(r),
                        "quality": tok.quality_features(r),
                        "logits": [round(float(v), 5) for v in logits],
                        "probs": [round(float(v), 5) for v in torch.softmax(logits, -1)]})

    model_js = {"vocab": list(tok.vocab), "dim": cfg.text.dim, "depth": cfg.text.depth, "heads": cfg.text.heads,
                "ffn": cfg.text.ffn_dim, "max_tokens": cfg.text.max_tokens, "eps": cfg.quant.eps,
                "activation_bits": cfg.quant.activation_bits, "classes": ["normal", "pneumonia", "COPD", "other respiratory"],
                "source": f"{SWEEP.relative_to(ROOT).as_posix()}/best_student_text.pt (run {_selected_student()})", "tensors": tensors}
    extra = {"layer_stats": layer_stats, "quant_demo": quant_demo,
             "n_params": int(sum(v.numel() for k, v in sd.items() if k.startswith(("encoder.", "head."))))}
    return model_js, {"extra": extra, "ref": ref}


def _selected_student() -> str:
    return json.loads((SWEEP / "summary.json").read_text())["students"][0]["name"]


def _tokenizer_module():
    """models/text/tokenizer.py uses only the standard library; load it without the package (which imports torch)."""
    import importlib.util
    path = IMPL / "ternary_diagnostic" / "models" / "text" / "tokenizer.py"
    spec = importlib.util.spec_from_file_location("td_tokenizer", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["td_tokenizer"] = module
    spec.loader.exec_module(module)
    return module


def _pack_ternary(q: np.ndarray) -> np.ndarray:
    """NumPy copy of quantization.packing.pack_ternary (codes 0, 1, 2 in 2-bit fields)."""
    codes = (q.reshape(-1).astype(np.int16) + 1).astype(np.uint8)
    codes = np.concatenate([codes, np.ones((-codes.size) % 4, np.uint8)]).reshape(-1, 4)
    return (codes[:, 0] | (codes[:, 1] << 2) | (codes[:, 2] << 4) | (codes[:, 3] << 6)).astype(np.uint8)


def model_block_numpy() -> tuple[dict, dict]:
    """Same output as model_block() without PyTorch; reference probabilities are filled in by the browser port."""
    import pt_reader
    ck = pt_reader.load(SWEEP / "best_student_text.pt")
    cfg, sd = ck["config"], ck["model"]
    text, eps = cfg["text"], cfg["quant"]["eps"]
    tensors, layer_stats = {}, []
    for i in range(text["depth"]):
        for name in LINEARS:
            key = f"encoder.blocks.{i}.{name}.weight"
            w = sd[key].astype(np.float32)
            scale = np.float32(max(np.abs(w).mean(dtype=np.float32), eps))
            q = np.clip(np.round(w / scale), -1, 1)
            tensors[key] = {"kind": "ternary", "shape": list(w.shape), "scale": float(scale),
                            "data": base64.b64encode(_pack_ternary(q).tobytes()).decode("ascii")}
            layer_stats.append({"layer": f"block {i + 1} · {name}", "shape": list(w.shape), "scale": round(float(scale), 5),
                                "neg": round(float((q == -1).mean()), 4), "zero": round(float((q == 0).mean()), 4),
                                "pos": round(float((q == 1).mean()), 4)})
    for key, v in sd.items():
        if key in tensors or not key.startswith(("encoder.", "head.")):
            continue
        tensors[key] = {"kind": "f32", "shape": list(v.shape), "data": b64(v.astype(np.float32), np.float32)}
    w = sd["encoder.blocks.0.attn.q.weight"].astype(np.float32)
    counts, _ = np.histogram(np.clip((w / np.abs(w).mean()).ravel(), -3, 3), bins=60, range=(-3, 3))
    quant_demo = {"layer": "block 1 · attn.q (first 24 × 24 of 256 × 256)", "latent": np.round(w[:24, :24], 5).tolist(),
                  "layer_mean_abs": round(float(np.abs(w).mean()), 6), "hist": {"counts": counts.tolist(), "lo": -3, "hi": 3}}
    tk = _tokenizer_module()
    tok = tk.ClinicalTokenizer(text["max_tokens"], text["token_scheme"])
    ref = []
    for r in _cases(tk.TriageRecord):
        ref.append({"record": {k: getattr(r, k) for k in ("age", "sex", "resp_rate", "spo2", "temperature_c",
                                                          "heart_rate", "sbp", "chief_complaint")},
                    "tokens": tok.tokens(r), "ids": tok.encode(r), "serialized": tok.serialize(r),
                    "quality": tok.quality_features(r), "probs_source": "browser port (see tools/build_data.py)"})
    model_js = {"vocab": list(tok.vocab), "dim": text["dim"], "depth": text["depth"], "heads": text["heads"],
                "ffn": text["ffn_dim"], "max_tokens": text["max_tokens"], "eps": eps,
                "activation_bits": cfg["quant"]["activation_bits"], "classes": ["normal", "pneumonia", "COPD", "other respiratory"],
                "source": f"{SWEEP.relative_to(ROOT).as_posix()}/best_student_text.pt (run {_selected_student()})",
                "tensors": tensors}
    extra = {"layer_stats": layer_stats, "quant_demo": quant_demo,
             "n_params": int(sum(v.size for k, v in sd.items() if k.startswith(("encoder.", "head."))))}
    return model_js, {"extra": extra, "ref": ref}


def _fill_reference_probs(ref: list) -> list:
    """Probabilities of the exported model from the browser port (node), for the PyTorch-free path."""
    import subprocess
    js = ("globalThis.window=globalThis;require(process.argv[1]);require(process.argv[2]);"
          "const m=TD.loadModel(window.TEXT_STUDENT);const v=window.TEXT_STUDENT.vocab;"
          "const ref=JSON.parse(require('fs').readFileSync(0,'utf8'));"
          "console.log(JSON.stringify(ref.map(c=>{const o=TD.forward(m,c.tokens.map(t=>v.indexOf(t)));"
          "return {logits:Array.from(o.logits),probs:Array.from(o.probs)};})));")
    out = subprocess.run(["node", "-e", js, str(OUT / "text_student.js"), str(SITE / "assets" / "js" / "model.js")],
                         input=json.dumps(ref), capture_output=True, text=True, check=True)
    for c, o in zip(ref, json.loads(out.stdout)):
        c["logits"] = [round(float(x), 5) for x in o["logits"]]
        c["probs"] = [round(float(x), 5) for x in o["probs"]]
    return ref


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        model_js, mdl = model_block()
        need_probs = False
    except (ImportError, OSError) as error:            # no usable PyTorch on this machine
        print("PyTorch not available (", type(error).__name__, "): exporting with tools/pt_reader.py")
        model_js, mdl = model_block_numpy()
        need_probs = True
    data = {"generated": "from result files; see tools/build_data.py", "audio": audio_block(), "text": text_block(),
            "project": project_block(), "student_model": mdl["extra"]}
    (OUT / "results.js").write_text("window.RESULTS = " + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")
    (OUT / "text_student.js").write_text("window.TEXT_STUDENT = " + json.dumps(model_js, separators=(",", ":")) + ";\n",
                                         encoding="utf-8")
    if need_probs:
        mdl["ref"] = _fill_reference_probs(mdl["ref"])
    (HERE / "reference_cases.json").write_text(json.dumps(mdl["ref"], indent=1), encoding="utf-8")
    for f in ("results.js", "text_student.js"):
        print(f, round((OUT / f).stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
