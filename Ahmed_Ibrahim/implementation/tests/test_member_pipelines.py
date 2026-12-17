"""The minimum viable system on the members' own pipelines (export/members.py, TC-I06).

Furqan's audio predictor and Hassaan's radiograph pipeline run unchanged. Most tests write checkpoints with random
weights in exactly the members' file formats, so the loading code, preprocessing, class mapping, averaging and referral
rules are tested independently of accuracy; the last tests load the members' trained files from the repository."""

import json

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import synthetic_breath, write_wav
from ternary_diagnostic.cli import main as cli_main
from ternary_diagnostic.constants import CLASS_NAMES
from ternary_diagnostic.export import export_package
from ternary_diagnostic.export.members import (AUDIO_DIR, IMAGE_CLASSES, IMAGE_DIR, TRAINED_AUDIO, TRAINED_IMAGE,
                                               MemberPipelineEngine, add_member_paths, conflict, no_majority,
                                               install_torchaudio_stand_in, to_engine_order)
from ternary_diagnostic.models import TernaryDiagnostic
from ternary_diagnostic.models.text.tokenizer import TriageRecord

pytestmark = pytest.mark.skipif(not (AUDIO_DIR.exists() and IMAGE_DIR.exists()),
                                reason="the members' pipeline folders are not in this checkout")


def pack_2bit(ternary: torch.Tensor) -> torch.Tensor:
    """Inverse of Furqan's _unpack_ternary_2bit: four values in {-1, 0, 1} per byte, lowest bits first."""
    codes = (ternary.reshape(-1) + 1).to(torch.uint8)
    codes = torch.cat([codes, torch.ones((-len(codes)) % 4, dtype=torch.uint8)]).reshape(-1, 4)
    return codes[:, 0] | (codes[:, 1] << 2) | (codes[:, 2] << 4) | (codes[:, 3] << 6)


@pytest.fixture(scope="module")
def audio_checkpoint(tmp_path_factory):
    """Random weights in Furqan's packed format (payload['packed_ternary'], payload['fp16_tensors'])."""
    add_member_paths()
    install_torchaudio_stand_in()
    from ternary_mamba_model import BitConv1d, BitLinear, TernaryStudentMamba

    torch.manual_seed(0)
    model = TernaryStudentMamba(num_classes=3, d_model=192, d_state=16, n_layers=4, emb_dim=256)
    ternary = {f"{n}.weight" for n, m in model.named_modules() if isinstance(m, (BitLinear, BitConv1d))}
    packed, fp16 = {}, {}
    for name, value in model.state_dict().items():
        if name in ternary:
            gamma = value.abs().mean().clamp(min=1e-5)
            q = (value / gamma).round().clamp(-1, 1)
            packed[name] = {"packed": pack_2bit(q), "shape": list(value.shape), "gamma": gamma.half()}
        else:
            fp16[name] = value.half() if value.is_floating_point() else value
    path = tmp_path_factory.mktemp("furqan") / "best_ternary_1_58bit_audio_encoder_packed.pt"
    torch.save({"packed_ternary": packed, "fp16_tensors": fp16}, path)
    return path


@pytest.fixture(scope="module")
def image_checkpoint(tmp_path_factory):
    """Random weights in Hassaan's checkpoint format (num_classes, emb_dim, encoder_kwargs, state_dict)."""
    add_member_paths()
    from step4_encoder.model import ImageBranch

    torch.manual_seed(0)
    model = ImageBranch(num_classes=4, emb_dim=256)
    path = tmp_path_factory.mktemp("hassaan") / "image_best.pt"
    torch.save({"num_classes": 4, "emb_dim": 256, "encoder_kwargs": {}, "state_dict": model.state_dict()}, path)
    return path


@pytest.fixture
def text_package(cfg, tmp_path):
    path = tmp_path / "text.pt"
    export_package(TernaryDiagnostic(cfg), cfg, path)
    return path


@pytest.fixture
def patient(tmp_path):
    wav = tmp_path / "patient.wav"
    write_wav(wav, synthetic_breath(12.0, 8000, seed=3, crackles=True), 8000)
    png = tmp_path / "cxr.png"
    yy, xx = np.mgrid[0:512, 0:512]
    chest = 120 + 60 * np.sin(xx / 40.0) * np.cos(yy / 55.0) + np.random.default_rng(2).normal(0, 12, (512, 512))
    Image.fromarray(np.clip(chest, 0, 255).astype(np.uint8)).save(png)
    record = TriageRecord(age=67, sex="male", resp_rate=26, spo2=91, temperature_c=38.4, heart_rate=108, sbp=132,
                          chief_complaint="cough and shortness of breath")
    return wav, png, record


def test_member_classes_map_into_the_engine_order():
    mapped = to_engine_order({"Healthy": 0.5, "COPD": 0.3, "Pneumonia": 0.2})
    assert list(mapped) == list(CLASS_NAMES)
    assert mapped == {"normal": 0.5, "pneumonia": 0.2, "copd": 0.3, "other_respiratory": 0.0}


def test_conflict_needs_two_confident_branches_that_disagree():
    normal = {"normal": 0.9, "pneumonia": 0.1, "copd": 0.0, "other_respiratory": 0.0}
    pneumonia = {"normal": 0.1, "pneumonia": 0.8, "copd": 0.1, "other_respiratory": 0.0}
    unsure = {"normal": 0.4, "pneumonia": 0.3, "copd": 0.3, "other_respiratory": 0.0}
    assert conflict({"audio": normal, "image": pneumonia})
    assert not conflict({"audio": normal, "image": unsure})
    assert not conflict({"audio": normal, "image": dict(normal)})


def test_averaged_inputs_without_a_majority_are_referred():
    weak = {"normal": 0.43, "pneumonia": 0.34, "copd": 0.20, "other_respiratory": 0.03}
    clear = {"normal": 0.62, "pneumonia": 0.20, "copd": 0.18, "other_respiratory": 0.0}
    assert no_majority(weak, 3)
    assert not no_majority(clear, 3)
    assert not no_majority(weak, 1)    # one input: its owner's gate decides


def test_all_three_member_pipelines_run_end_to_end(audio_checkpoint, image_checkpoint, text_package, patient):
    engine = MemberPipelineEngine.from_checkpoints(audio_checkpoint, image_checkpoint, text_package)
    wav, png, record = patient
    result = engine.diagnose(audio=wav, image=png, record=record)
    assert result.modalities_used == ["audio", "image", "text"]
    assert list(result.probabilities) == list(CLASS_NAMES)
    assert sum(result.probabilities.values()) == pytest.approx(1.0, abs=1e-4)
    for m in result.modalities_used:   # every branch output is a distribution in the engine order
        assert sum(result.branch_probabilities[m].values()) == pytest.approx(1.0, abs=1e-4)
    assert result.branch_probabilities["audio"]["other_respiratory"] == 0.0   # audio predicts three classes
    for c in CLASS_NAMES:              # MVS rule: the average of the branch probabilities
        expected = np.mean([result.branch_probabilities[m][c] for m in result.modalities_used])
        assert result.probabilities[c] == pytest.approx(expected, abs=1e-6)
    assert result.fusion_weights == pytest.approx({"audio": 1 / 3, "image": 1 / 3, "text": 1 / 3})
    assert result.decision in {"answer", "refer"}
    assert (result.decision == "refer") == bool(result.referral_reasons)
    if result.confidence < 0.5:
        assert any("no class reaches" in r for r in result.referral_reasons)


def test_audio_branch_is_furqans_predictor(audio_checkpoint, patient):
    """The audio probabilities are exactly those of Furqan's predict_patient on the same file."""
    engine = MemberPipelineEngine.from_checkpoints(audio_checkpoint=audio_checkpoint, audio_temperature=1.0)
    wav, _, _ = patient
    own = engine.audio.predict_patient(wav, return_embedding=False)
    result = engine.diagnose(audio=wav)
    assert result.branch_probabilities["audio"] == to_engine_order(own["probabilities"])
    assert (any(r.startswith("audio pipeline:") for r in result.referral_reasons)) == own["refer_to_doctor"]


def test_image_branch_is_hassaans_four_class_pipeline(image_checkpoint, patient):
    engine = MemberPipelineEngine.from_checkpoints(image_checkpoint=image_checkpoint)
    _, png, _ = patient
    own = engine.image.run(str(png))
    result = engine.diagnose(image=png)
    assert len(own["probs"]) == 4 and own["reason"] == "argmax"
    assert result.branch_probabilities["image"] == pytest.approx(to_engine_order(dict(zip(IMAGE_CLASSES, own["probs"]))))
    assert not any(r.startswith("radiograph pipeline:") for r in result.referral_reasons)   # usable image


def test_unusable_radiograph_is_referred_not_called_healthy(image_checkpoint, tmp_path):
    engine = MemberPipelineEngine.from_checkpoints(image_checkpoint=image_checkpoint)
    blank = tmp_path / "blank.png"
    Image.fromarray(np.full((300, 300), 128, dtype=np.uint8)).save(blank)
    result = engine.diagnose(image=blank)
    assert result.decision == "refer"
    assert any("quality" in r for r in result.referral_reasons)


def test_member_engine_accepts_in_memory_audio_and_images(audio_checkpoint, image_checkpoint, patient):
    engine = MemberPipelineEngine.from_checkpoints(audio_checkpoint, image_checkpoint)
    wav, png, _ = patient
    import soundfile as sf
    signal, rate = sf.read(str(wav))
    result = engine.diagnose(audio=(signal, rate), image=np.asarray(Image.open(png)))
    from_files = engine.diagnose(audio=wav, image=png)
    assert result.modalities_used == ["audio", "image"]
    for m in ("audio", "image"):   # an array gives the same branch output as the file it came from
        assert result.branch_probabilities[m] == pytest.approx(from_files.branch_probabilities[m], abs=1e-6)


def test_member_engine_writes_no_files(audio_checkpoint, image_checkpoint, text_package, patient, tmp_path,
                                       monkeypatch):
    """NFR-08 for the member engine: a diagnosis from files, or from an in-memory radiograph, writes nothing."""
    import builtins
    import io

    engine = MemberPipelineEngine.from_checkpoints(audio_checkpoint, image_checkpoint, text_package)
    wav, png, record = patient
    array = np.asarray(Image.open(png))
    before = sorted(p.name for p in tmp_path.rglob("*"))
    writes = []
    real_open, real_io_open = builtins.open, io.open

    def watch(open_fn):
        def opener(file, mode="r", *args, **kwargs):
            if any(flag in str(mode) for flag in "wax+"):
                writes.append(str(file))
            return open_fn(file, mode, *args, **kwargs)
        return opener
    monkeypatch.setattr(builtins, "open", watch(real_open))
    monkeypatch.setattr(io, "open", watch(real_io_open))
    engine.diagnose(audio=str(wav), image=str(png), record=record)
    engine.diagnose(image=array)
    assert writes == [] and sorted(p.name for p in tmp_path.rglob("*")) == before


def test_member_engine_rejects_an_empty_request(audio_checkpoint):
    engine = MemberPipelineEngine.from_checkpoints(audio_checkpoint=audio_checkpoint)
    with pytest.raises(ValueError, match="at least one input"):
        engine.diagnose()


def test_cli_diagnose_with_the_members_pipelines(audio_checkpoint, image_checkpoint, text_package, patient, capsys):
    wav, png, _ = patient
    cli_main(["diagnose", "--members", "--audio-checkpoint", str(audio_checkpoint), "--image-checkpoint",
              str(image_checkpoint), "--package", str(text_package), "--audio", str(wav), "--image", str(png),
              "--age", "67", "--sex", "male", "--spo2", "91", "--complaint", "cough, SOB"])
    report = json.loads(capsys.readouterr().out)
    assert report["modalities_used"] == ["audio", "image", "text"]
    assert list(report["probabilities"]) == list(CLASS_NAMES)


@pytest.mark.skipif(not TRAINED_AUDIO.exists(), reason="Furqan's trained checkpoint is not in this checkout")
def test_furqans_trained_checkpoint_runs_in_the_engine(patient):
    engine = MemberPipelineEngine.from_checkpoints(audio_checkpoint=TRAINED_AUDIO)
    result = engine.diagnose(audio=patient[0])
    assert result.modalities_used == ["audio"]
    assert sum(result.probabilities.values()) == pytest.approx(1.0, abs=1e-4)
    assert result.probabilities["other_respiratory"] == 0.0


@pytest.mark.skipif(not TRAINED_AUDIO.exists(), reason="Furqan's trained checkpoint is not in this checkout")
def test_d18_trained_audio_model_answers_pink_noise():
    """Defect D-18 (open): pink noise is answered as COPD with high confidence instead of being referred.
    When an input check for non-lung sounds is added, this test must be inverted."""
    rng = np.random.default_rng(1)
    n = 40000
    f = np.fft.rfftfreq(n)
    spec = np.fft.rfft(rng.standard_normal(n))
    spec[1:] /= np.sqrt(f[1:])
    spec[0] = 0
    x = np.fft.irfft(spec, n)
    engine = MemberPipelineEngine.from_checkpoints(audio_checkpoint=TRAINED_AUDIO)
    result = engine.diagnose(audio=((0.3 * x / np.abs(x).max()).astype(np.float32), 4000))
    assert result.prediction == "copd" and result.confidence > 0.9
    assert result.decision == "answer"


@pytest.mark.skipif(not TRAINED_IMAGE.exists(), reason="Hassaan's trained checkpoint is not in this checkout")
def test_hassaans_trained_checkpoint_runs_in_the_engine(patient):
    """The 16 Dec ternary student (four classes) loads and runs; its output equals his own pipeline's."""
    engine = MemberPipelineEngine.from_checkpoints(image_checkpoint=TRAINED_IMAGE)
    png = patient[1]
    own = engine.image.run(str(png))
    result = engine.diagnose(image=png)
    assert result.modalities_used == ["image"]
    assert sum(result.probabilities.values()) == pytest.approx(1.0, abs=1e-4)
    assert result.branch_probabilities["image"] == pytest.approx(to_engine_order(dict(zip(IMAGE_CLASSES, own["probs"]))))
