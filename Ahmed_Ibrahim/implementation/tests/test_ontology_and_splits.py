import pytest

from ternary_diagnostic.data.ontology import (
    COPD,
    NORMAL,
    OTHER,
    PNEUMONIA,
    chestxray14_label,
    has_respiratory_code,
    icbhi_label,
    icd_label,
    kauh_label,
    kermany_label,
    visit_label,
)
from ternary_diagnostic.data.splits import assert_disjoint, group_split, split_train_val


@pytest.mark.parametrize("diagnosis,label", [("Healthy", NORMAL), ("Pneumonia", PNEUMONIA), ("LRTI", PNEUMONIA),
                                             ("COPD", COPD), ("URTI", OTHER), ("Bronchiectasis", OTHER),
                                             ("Bronchiolitis", OTHER), ("Asthma", OTHER), ("Unknown", None)])
def test_icbhi(diagnosis, label):
    assert icbhi_label(diagnosis) == label


@pytest.mark.parametrize("diagnosis,label", [("N", NORMAL), ("pneumonia", PNEUMONIA), ("COPD", COPD),
                                             ("Asthma", OTHER), ("BRON", OTHER), ("Plueral Effusion", OTHER),
                                             ("Lung Fibrosis", OTHER), ("heart failure", None),
                                             ("Heart Failure + COPD", None), ("Asthma and lung fibrosis", OTHER)])
def test_kauh(diagnosis, label):
    assert kauh_label(diagnosis) == label


@pytest.mark.parametrize("findings,label", [("No Finding", NORMAL), ("Pneumonia", PNEUMONIA),
                                            ("Effusion|Consolidation", PNEUMONIA), ("Emphysema|Infiltration", COPD),
                                            ("Atelectasis", OTHER), ("Cardiomegaly", None),
                                            ("Cardiomegaly|Effusion", OTHER)])
def test_chestxray14_priority(findings, label):
    assert chestxray14_label(findings) == label


def test_kermany():
    assert kermany_label("NORMAL") == NORMAL and kermany_label("PNEUMONIA") == PNEUMONIA


@pytest.mark.parametrize("code,version,label", [("J189", 10, PNEUMONIA), ("J18.9", 10, PNEUMONIA),
                                                ("J22", 10, PNEUMONIA), ("J441", 10, COPD), ("J439", 10, COPD),
                                                ("J45909", 10, OTHER), ("J069", 10, OTHER), ("J90", 10, OTHER),
                                                ("I509", 10, None), ("486", 9, PNEUMONIA), ("4870", 9, PNEUMONIA),
                                                ("49121", 9, COPD), ("496", 9, COPD), ("49390", 9, OTHER),
                                                ("4280", 9, None), ("V1582", 9, None)])
def test_icd_codes(code, version, label):
    assert icd_label(code, version) == label


def test_visit_label_priority_and_normal():
    assert visit_label([("J441", 10), ("J189", 10)]) == PNEUMONIA
    assert visit_label([("J45909", 10), ("J441", 10)]) == COPD
    assert visit_label([("R0602", 10)]) == NORMAL
    assert visit_label([]) == NORMAL
    assert not has_respiratory_code([("R0602", 10)]) and has_respiratory_code([("486", 9)])


def test_group_split_is_patient_disjoint_stratified_and_deterministic():
    groups = [f"p{i // 3}" for i in range(300)]
    labels = [(i // 3) % 4 for i in range(300)]
    splits = group_split(groups, labels, seed=1)
    assert_disjoint(splits)
    assert sorted(sum(splits.values(), [])) == sorted(set(groups))
    assert splits == group_split(groups, labels, seed=1)
    label_of = {g: l for g, l in zip(groups, labels)}
    for ids in splits.values():
        assert {label_of[g] for g in ids} == {0, 1, 2, 3}
    assert 60 <= len(splits["train"]) <= 80


def test_split_train_val_and_overlap_detection():
    parts = split_train_val([f"p{i}" for i in range(40)], [i % 2 for i in range(40)])
    assert set(parts) == {"train", "val"} and len(parts["train"]) + len(parts["val"]) == 40
    with pytest.raises(ValueError):
        assert_disjoint({"train": ["a", "b"], "test": ["b"]})
