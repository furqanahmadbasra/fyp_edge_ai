import zipfile

from ternary_diagnostic.data import TriageDataset, build_nhamcs_cohort
from ternary_diagnostic.data.nhamcs import complaints_from_rfv, icd10_code, load_layouts, rfv_code


def _record(layout: dict, values: dict) -> str:
    """One fixed-width line in the official column layout of a given year."""
    width = max(end for _, end in layout.values())
    line = [" "] * width
    for name, (start, end) in layout.items():
        text = str(values.get(name, "-9")).rjust(end - start + 1)
        line[start - 1:end] = list(text)
    return "".join(line)


def make_nhamcs(root, year: int = 2022) -> None:
    layout = load_layouts()[year]
    base = {"SEX": 1, "TEMPF": "0986", "PULSE": 96, "RESPR": 24, "BPSYS": 130, "POPCT": 92, "HOSPCODE": 1}
    rows = [
        {**base, "AGE": 67, "PATCODE": 1, "RFV1": 14400, "RFV2": 10100, "DIAG1": "J189", "PRDIAG1": 0},  # pneumonia
        {**base, "AGE": 70, "PATCODE": 2, "RFV1": 14150, "DIAG1": "J441", "PRDIAG1": 0},                # COPD
        {**base, "AGE": 40, "PATCODE": 3, "RFV1": 14400, "DIAG1": "R05-", "PRDIAG1": 0},                # normal
        {**base, "AGE": 40, "PATCODE": 4, "RFV1": 14501, "DIAG1": "J189", "PRDIAG1": 1},  # only a rule-out dx
        {**base, "AGE": 10, "PATCODE": 5, "RFV1": 14400, "DIAG1": "J189", "PRDIAG1": 0},  # child: excluded
        {**base, "AGE": 50, "PATCODE": 6, "RFV1": 10500, "DIAG1": "I10-", "PRDIAG1": 0},  # not respiratory
    ]
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(root / f"ed{year}.zip", "w") as archive:
        archive.writestr(f"ed{year}", "\n".join(_record(layout, r) for r in rows) + "\n")


def test_decoders():
    assert rfv_code("14400") == "1440.0" and rfv_code("-9") is None
    assert icd10_code("J18-") == "J18" and icd10_code("-9") is None
    assert complaints_from_rfv(["1440.0", "1450.1", "2010.0", "1900.0"]) == (("cough",), True)


def test_layout_covers_all_years_and_fields():
    layouts = load_layouts()
    assert set(layouts) == set(range(2016, 2023))
    for year, fields in layouts.items():
        assert {"AGE", "TEMPF", "POPCT", "RFV1", "DIAG3", "DIAG5", "HOSPCODE"} <= set(fields), year


def test_nhamcs_cohort(tmp_path):
    make_nhamcs(tmp_path / "nhamcs")
    frame = build_nhamcs_cohort(tmp_path / "nhamcs", years=(2022,))
    # Excluded: the child, the non-respiratory visit, and the visit whose only reason is flu (a diagnosis,
    # ignored) and whose only diagnosis is a rule-out.
    assert frame["label"].tolist() == [1, 2, 0]
    first = frame.iloc[0]
    assert abs(first["temperature"] - 98.6) < 1e-9 and first["complaints"] == "cough;fever"
    item = TriageDataset(frame)[0]
    assert "Chief complaint: cough, fever." in item["text"] and item["source"] == "nhamcs"


def test_confusion_code_is_ignored_in_2016_and_2017_but_not_later():
    from ternary_diagnostic.data.nhamcs import UNVERIFIED_RFV

    assert complaints_from_rfv(["5842.0", "1440.0"]) == (("confusion", "cough"), False)
    assert complaints_from_rfv(["5842.0", "1440.0"], UNVERIFIED_RFV[2016]) == (("cough",), False)
    assert 2018 not in UNVERIFIED_RFV


def test_cohort_has_year_column_and_summary_counts_years(tmp_path):
    from ternary_diagnostic.data import cohort_summary

    make_nhamcs(tmp_path / "nhamcs")
    frame = build_nhamcs_cohort(tmp_path / "nhamcs", years=(2022,))
    assert set(frame["year"]) == {2022}
    assert cohort_summary(frame)["years"] == {2022: 3}
