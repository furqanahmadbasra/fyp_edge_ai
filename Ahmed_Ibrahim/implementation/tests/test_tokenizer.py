import pytest

from ternary_diagnostic.models.text.tokenizer import (
    VOCAB,
    ClinicalTokenizer,
    TriageRecord,
    detect_complaints,
    normalize_temperature,
)


@pytest.fixture
def tok():
    return ClinicalTokenizer()


def test_vocabulary_matches_table_8():
    assert len(VOCAB) == 32 and VOCAB[0] == "[PAD]" and len(set(VOCAB)) == 32


@pytest.mark.parametrize("rr,token", [(11, "rr_below_12"), (12, "rr_12_20"), (20, "rr_12_20"), (21, "rr_21_29"),
                                      (29, "rr_21_29"), (30, "rr_30_plus")])
def test_respiratory_rate_bands(tok, rr, token):
    assert tok.tokens(TriageRecord(resp_rate=rr)) == [token]


@pytest.mark.parametrize("spo2,token", [(99, "spo2_94_plus"), (94, "spo2_94_plus"), (93, "spo2_90_93"),
                                        (90, "spo2_90_93"), (89, "spo2_below_90")])
def test_oxygen_saturation_bands(tok, spo2, token):
    assert tok.tokens(TriageRecord(spo2=spo2)) == [token]


def test_fahrenheit_is_converted_and_banded(tok):
    assert normalize_temperature(100.4) == pytest.approx(38.0)
    assert tok.tokens(TriageRecord(temperature_c=100.4)) == ["temp_38_plus"]
    assert tok.tokens(TriageRecord(temperature_c=37.9)) == ["temp_36_37_9"]
    assert tok.tokens(TriageRecord(temperature_c=95.0)) == ["temp_below_36"]


def test_implausible_and_missing_values_produce_no_token(tok):
    assert tok.tokens(TriageRecord(spo2=150, heart_rate=float("nan"), sbp=None, age=10)) == []


@pytest.mark.parametrize("text,expected", [
    ("SOB", {"shortness_of_breath"}),
    ("Dyspnea on exertion", {"shortness_of_breath"}),
    ("cough, fever, SOB", {"cough", "fever", "shortness_of_breath"}),
    ("coughing up blood", {"cough", "haemoptysis"}),
    ("Hemoptysis", {"haemoptysis"}),
    ("wheezing", {"wheeze"}),
    ("altered mental status", {"confusion"}),
    ("abd pain", set()),
])
def test_complaint_synonyms(text, expected):
    assert detect_complaints(text) == expected


def test_unmatched_complaint_becomes_other(tok):
    assert tok.tokens(TriageRecord(chief_complaint="abd pain")) == ["other_complaint"]
    with pytest.raises(ValueError):
        tok.tokens(TriageRecord(complaints=("sneezing",)))


def test_full_record_and_serialization(tok):
    record = TriageRecord(age=67, sex="M", resp_rate=26, spo2=91, temperature_c=38.4, heart_rate=108, sbp=132,
                          chief_complaint="cough, fever, SOB")
    assert tok.tokens(record) == ["age_65_plus", "sex_male", "rr_21_29", "spo2_90_93", "temp_38_plus",
                                  "hr_above_100", "sbp_90_139", "cough", "shortness_of_breath", "fever"]
    assert tok.decode(tok.encode(record)) == tok.tokens(record)
    assert tok.serialize(record) == ("Age 67, male. Respiratory rate 26, SpO2 91%, temperature 38.4 C, "
                                     "heart rate 108, systolic BP 132. Chief complaint: cough, fever, SOB.")
    quality = tok.quality_features(record)
    assert len(quality) == 6 and all(0.0 <= q <= 1.0 for q in quality) and quality[0] == 1.0


def test_token_limit_and_padding():
    tok = ClinicalTokenizer(max_tokens=4)
    record = TriageRecord(age=30, sex="f", resp_rate=18, spo2=97, temperature_c=37, heart_rate=70, sbp=120)
    assert len(tok.encode(record)) == 4
    ids, mask = tok.pad([[1, 2], [3]])
    assert ids == [[1, 2], [3, 0]] and mask == [[True, True], [True, False]]


@pytest.mark.parametrize("text,expected", [
    ("COPD EXACERBATION, SOB", "SOB"),
    ("PNA", ""),
    ("Cough/fever/flu", "Cough, fever"),
    ("Asthma, wheezing", "wheezing"),
    ("fluid overload, urinary sx", "fluid overload, urinary sx"),
])
def test_diagnosis_words_are_removed_from_complaints(text, expected):
    from ternary_diagnostic.models.text.tokenizer import sanitize_complaint

    assert sanitize_complaint(text) == expected


def test_neither_model_can_read_the_diagnosis(tok):
    record = TriageRecord(age=67, sex="M", resp_rate=26, chief_complaint="PNA, cough, SOB")
    assert tok.tokens(record)[-2:] == ["cough", "shortness_of_breath"]
    assert "PNA" not in tok.serialize(record)
    assert tok.tokens(TriageRecord(chief_complaint="pharyngitis")) == []
    assert tok.tokens(TriageRecord(chief_complaint="difficulty in breathing")) == ["shortness_of_breath"]


def test_v1_vocabulary_is_unchanged():
    from ternary_diagnostic.models.text.tokenizer import build_vocab

    assert build_vocab("v1") == VOCAB and ClinicalTokenizer().vocab_size == 32


def test_v2_vocabulary_and_bands():
    from ternary_diagnostic.models.text.tokenizer import build_vocab

    vocab = build_vocab("v2")
    assert len(vocab) == 50 and len(set(vocab)) == 50 and vocab[0] == "[PAD]"
    tok = ClinicalTokenizer(scheme="v2")
    assert tok.vocab_size == 50
    record = TriageRecord(age=67, sex="M", resp_rate=26, spo2=91, temperature_c=38.4, heart_rate=108, sbp=132,
                          chief_complaint="cough")
    assert tok.tokens(record) == ["age_65_75", "sex_male", "rr_25_30", "spo2_90_92", "temp_38_39", "hr_101_115",
                                  "sbp_130_140", "cough"]
    assert tok.decode(tok.encode(record)) == tok.tokens(record)


@pytest.mark.parametrize("field,below,at", [
    ("resp_rate", 20, 21), ("resp_rate", 29, 30), ("spo2", 89, 90), ("spo2", 93, 94), ("heart_rate", 100, 101),
    ("sbp", 139, 140), ("sbp", 89, 90), ("age", 64, 65)])
def test_v2_keeps_every_v1_cutoff(field, below, at):
    v1, v2 = ClinicalTokenizer(), ClinicalTokenizer(scheme="v2")
    a, b = TriageRecord(**{field: below}), TriageRecord(**{field: at})
    assert v1.tokens(a) != v1.tokens(b) and v2.tokens(a) != v2.tokens(b)


def test_v2_temperature_cutoffs_and_unknown_scheme():
    v1, v2 = ClinicalTokenizer(), ClinicalTokenizer(scheme="v2")
    cold, warm = TriageRecord(temperature_c=35.9), TriageRecord(temperature_c=36.0)
    assert v1.tokens(cold) != v1.tokens(warm) and v2.tokens(cold) != v2.tokens(warm)
    assert v2.tokens(TriageRecord(temperature_c=37.9)) != v2.tokens(TriageRecord(temperature_c=38.0))
    with pytest.raises(ValueError):
        ClinicalTokenizer(scheme="v3")
