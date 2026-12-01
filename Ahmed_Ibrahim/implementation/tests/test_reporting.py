import json

from ternary_diagnostic.data.splits import with_extra_train
from ternary_diagnostic.reporting import compare_runs, format_table


def _write_run(root, name, val, test, stage="student"):
    per_class = {c: {"sensitivity": 0.5, "specificity": 0.9, "f1": 0.5, "auroc": 0.8, "support": 10}
                 for c in ("normal", "pneumonia", "copd", "other_respiratory")}
    report = {"fit": {"history": [{"epoch": 1}, {"epoch": 2}], "best": val},
              "test": {"all": {"macro_f1": test, "accuracy": 0.55, "macro_auroc": 0.79, "ece": 0.04, "n": 100,
                               "per_class": per_class}}}
    path = root / name / "reports"
    path.mkdir(parents=True)
    (path / f"{stage}_text.json").write_text(json.dumps(report), encoding="utf-8")
    return root / name


def test_runs_are_ranked_by_validation_not_test(tmp_path):
    good_val = _write_run(tmp_path, "chosen_by_validation", val=0.49, test=0.47)
    good_test = _write_run(tmp_path, "better_on_test", val=0.46, test=0.52)
    rows = compare_runs([good_test, good_val, tmp_path / "unfinished"])
    assert [r["name"] for r in rows] == ["chosen_by_validation", "better_on_test"]
    assert format_table(rows).splitlines()[2].startswith("*chosen_by_validation")


def test_teacher_stage_and_empty_table(tmp_path):
    run = _write_run(tmp_path, "t", val=0.5, test=0.5, stage="teacher")
    assert compare_runs([run], stage="teacher")[0]["epochs"] == 2
    assert format_table([]) == "no finished runs found"


def test_extra_training_groups_never_touch_validation_or_test():
    assignment = {"train": ["a", "b"], "val": ["c"], "test": ["d"]}
    merged = with_extra_train(assignment, ["x", "y"])
    assert merged == {"train": {"a", "b", "x", "y"}, "val": {"c"}, "test": {"d"}}
    try:
        with_extra_train(assignment, ["d"])
    except ValueError:
        pass
    else:
        raise AssertionError("a test group must not be accepted as train-only")
