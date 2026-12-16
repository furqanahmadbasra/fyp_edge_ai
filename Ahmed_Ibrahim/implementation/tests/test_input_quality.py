"""Input-quality checks and the referral decision of the offline engine (export/input_quality.py, export/runtime.py)."""

import json

import numpy as np
import pytest
from PIL import Image

from conftest import synthetic_breath, write_wav
from ternary_diagnostic.app.gradio_app import summary_text
from ternary_diagnostic.config import config_from_dict, config_to_dict
from ternary_diagnostic.export import DiagnosisEngine, export_package
from ternary_diagnostic.export.input_quality import check_audio, check_image, check_record, colour_spread
from ternary_diagnostic.models import TernaryDiagnostic
from ternary_diagnostic.models.text.tokenizer import ClinicalTokenizer, TriageRecord

SR = 4000
TOKENIZER = ClinicalTokenizer(16, "v2")
ADULT = TriageRecord(age=60, sex="male", resp_rate=24, spo2=93, temperature_c=38.1, heart_rate=104, sbp=128,
                     complaints=("cough", "fever"))


def radiograph(size: int = 320) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    return (60 + 120 * np.exp(-((xx - size / 2) ** 2 + (yy - size / 2) ** 2) / (size * 80))).astype(np.uint8)


# ----- audio -----

def test_a_normal_recording_is_good():
    q = check_audio(synthetic_breath(8.0, SR, seed=1), SR, min_seconds=5.0)
    assert q.status == "good" and q.issues == []
    assert q.measures["duration_s"] == pytest.approx(8.0)


@pytest.mark.parametrize("signal, words", [
    (synthetic_breath(3.0, SR, seed=1), "at least 5 s"),
    (np.zeros(8 * SR, dtype=np.float32), "silent"),
    (np.clip(synthetic_breath(8.0, SR, seed=1) * 50, -1, 1), "clipped"),
    (np.concatenate([synthetic_breath(3.0, SR, seed=1), np.zeros(5 * SR, dtype=np.float32)]), "is silent"),
])
def test_a_bad_recording_is_poor_with_a_reason(signal, words):
    q = check_audio(signal, SR, min_seconds=5.0)
    assert q.status == "poor"
    assert any(words in issue for issue in q.issues), q.issues


def test_silence_is_reported_once_not_as_clipping_too():
    q = check_audio(np.zeros(8 * SR, dtype=np.float32), SR, min_seconds=5.0)
    assert len(q.issues) == 1


# ----- radiograph -----

def test_a_radiograph_is_good():
    q = check_image(radiograph())
    assert q.status == "good" and q.issues == []


@pytest.mark.parametrize("image, spread, words", [
    (radiograph(120), 0.0, "at least 256"),
    (np.full((400, 400), 128, dtype=np.uint8), 0.0, "blank"),
    (np.where(np.arange(400 * 400).reshape(400, 400) % 7 == 0, 128, 0).astype(np.uint8), 0.0, "black or white"),
    (radiograph(), 40.0, "colour"),
])
def test_a_bad_image_is_poor_with_a_reason(image, spread, words):
    q = check_image(image, spread)
    assert q.status == "poor"
    assert any(words in issue for issue in q.issues), q.issues


def test_colour_spread_separates_photographs_from_greyscale_saved_as_rgb():
    grey = np.repeat(radiograph()[..., None], 3, axis=2)
    photo = grey.copy()
    photo[..., 0] = 255
    assert colour_spread(grey) == 0.0
    assert colour_spread(photo) > 10.0
    assert colour_spread(radiograph()) == 0.0


# ----- triage record -----

def test_a_complete_adult_record_is_good():
    q = check_record(ADULT, TOKENIZER)
    assert q.status == "good" and q.issues == [] and q.notes == []
    assert q.measures["fields_present"] == 7.0


@pytest.mark.parametrize("record, words", [
    (TriageRecord(age=4, sex="female", resp_rate=48, spo2=91, temperature_c=38.9, heart_rate=140, sbp=95,
                  complaints=("cough",)), "adults"),
    (TriageRecord(age=60, sex="male", resp_rate=18, spo2=98, temperature_c=36.8, heart_rate=80, sbp=120,
                  complaints=("chest_pain",)), "respiratory complaint"),
    (TriageRecord(age=60, sex="male", complaints=("cough",)), "only 2 of 7"),
])
def test_a_record_outside_the_training_population_is_poor(record, words):
    q = check_record(record, TOKENIZER)
    assert q.status == "poor"
    assert any(words in issue for issue in q.issues), q.issues


def test_free_text_breathlessness_counts_as_a_respiratory_complaint():
    record = TriageRecord(age=70, sex="female", resp_rate=26, spo2=90, temperature_c=37.0, heart_rate=96, sbp=140,
                          chief_complaint="short of breath since yesterday")
    assert check_record(record, TOKENIZER).status == "good"


def test_implausible_and_missing_values_are_notes_not_failures():
    record = TriageRecord(age=60, sex="male", resp_rate=24, spo2=300, temperature_c=38.1, heart_rate=104, sbp=128,
                          complaints=("cough",))
    q = check_record(record, TOKENIZER)
    assert q.status == "good"
    assert any("SpO2 value 300" in n for n in q.notes)
    missing = TriageRecord(age=60, sex="male", heart_rate=104, sbp=128, resp_rate=22, complaints=("cough",))
    assert any("not entered: SpO2, temperature" in n for n in check_record(missing, TOKENIZER).notes)


# ----- engine -----

def engine_for(cfg, tmp_path, **runtime) -> DiagnosisEngine:
    for key, value in runtime.items():
        setattr(cfg.runtime, key, value)
    export_package(TernaryDiagnostic(cfg), cfg, tmp_path / "model.pt")
    return DiagnosisEngine.from_package(tmp_path / "model.pt")


def test_good_inputs_without_rules_are_answered(cfg, tmp_path):
    engine = engine_for(cfg, tmp_path, refer_on_conflict=False)  # tiny window: 1 s
    result = engine.diagnose(audio=(synthetic_breath(3.0, SR, seed=2), SR), image=radiograph(), record=ADULT)
    assert result.decision == "answer" and result.referral_reasons == []
    assert {m: q["status"] for m, q in result.input_quality.items()} == {"audio": "good", "image": "good",
                                                                       "text": "good"}
    json.dumps(result.as_dict())  # the CLI prints this


def test_a_poor_input_is_kept_but_the_case_is_referred(cfg, tmp_path):
    engine = engine_for(cfg, tmp_path, refer_on_conflict=False)
    result = engine.diagnose(audio=(np.zeros(3 * SR, dtype=np.float32), SR), record=ADULT)
    assert result.modalities_used == ["audio", "text"]  # quality never removes an input silently
    assert result.decision == "refer"
    assert any(r.startswith("audio input failed the quality check: recording is silent") for r in
               result.referral_reasons)
    assert result.input_quality["text"]["status"] == "good"


def test_low_confidence_is_referred_and_the_threshold_travels_with_the_package(cfg, tmp_path):
    engine = engine_for(cfg, tmp_path, refer_below=0.99, refer_below_source="unit test", refer_on_conflict=False)
    assert engine.cfg.runtime.refer_below == pytest.approx(0.99)
    result = engine.diagnose(record=ADULT)
    assert result.decision == "refer"
    assert result.referral_reasons == [f"confidence {result.confidence:.2f} is below the referral threshold 0.99 "
                                       "(unit test)"]


def test_poor_input_rule_can_be_switched_off(cfg, tmp_path):
    engine = engine_for(cfg, tmp_path, refer_on_poor_input=False, refer_on_conflict=False)
    result = engine.diagnose(record=TriageRecord(age=4, sex="female", complaints=("cough",)))
    assert result.input_quality["text"]["status"] == "poor"
    assert result.decision == "answer"


def test_audio_and_image_files_are_checked_like_arrays(cfg, tmp_path):
    engine = engine_for(cfg, tmp_path, refer_on_conflict=False)
    wav, png, photo = tmp_path / "a.wav", tmp_path / "x.png", tmp_path / "photo.png"
    write_wav(wav, synthetic_breath(3.0, SR, seed=3), SR)
    Image.fromarray(radiograph()).save(png)
    colour = np.repeat(radiograph()[..., None], 3, axis=2)
    colour[..., 2] = 250
    Image.fromarray(colour).save(photo)
    good = engine.diagnose(audio=wav, image=png)
    assert good.decision == "answer", good.referral_reasons
    bad = engine.diagnose(image=photo)
    assert bad.input_quality["image"]["status"] == "poor" and "colour" in bad.referral_reasons[0]


def test_summary_puts_the_decision_first(cfg, tmp_path):
    engine = engine_for(cfg, tmp_path, refer_on_conflict=False)
    text = summary_text(engine.diagnose(audio=(np.zeros(3 * SR, dtype=np.float32), SR), record=ADULT))
    lines = text.splitlines()
    assert lines[0] == "Decision: REFER for clinical review."
    assert lines[1].startswith("- Reason: audio input failed the quality check")
    assert "Input quality, text: good." in lines
    assert any(line.startswith("Inputs used: audio, text.") for line in lines)


def test_configs_saved_before_the_runtime_section_still_load():
    data = config_to_dict(config_from_dict({}))
    data.pop("runtime")
    assert config_from_dict(data).runtime.refer_below == 0.0
