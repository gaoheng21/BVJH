import json
from types import SimpleNamespace

import pytest

from interactionprism import candidates as runner


def test_scores_and_confusion_are_deterministic_and_posthoc():
    scores = runner.scores_from_singletons([0.2, 0.8, 0.1])
    assert scores["top1_gap"] == pytest.approx(0.6)
    rows = [
        {"gt": 1, "score": 0.8}, {"gt": 1, "score": 0.1},
        {"gt": 0, "score": 0.4}, {"gt": 0, "score": 0.2},
    ]
    assert runner.confusion_retrieval(rows, 0.3) == {
        "TP": 1, "FP": 1, "FN": 1, "TN": 1,
        "precision": 0.5, "recall": 0.5, "f1": 0.5, "fpr": 0.5,
    }


def test_contexts_are_strings_and_data_rows_are_objects(tmp_path):
    contexts = tmp_path / "contexts.json"
    contexts.write_text(json.dumps(["A fresh independent context."]), encoding="utf-8")
    assert runner.load_contexts(contexts) == ["A fresh independent context."]
    rows = tmp_path / "rows.json"
    rows.write_text(json.dumps([{"instruction": "Explain a process."}]), encoding="utf-8")
    assert runner.load_rows(rows)[0]["instruction"] == "Explain a process."


def test_canonical_cohort_validation_requires_200_each(tmp_path):
    def write(name, n, text):
        p = tmp_path / name
        p.write_text(json.dumps([{"instruction": f"{text} {i}"} for i in range(n)]), encoding="utf-8")
        return str(p)
    args = SimpleNamespace(
        train_poison=write("train_p.json", 30, "poison train"),
        train_clean=write("train_c.json", 500, "clean train"),
        test_poison=write("test_p.json", 200, "poison test"),
        test_clean=write("test_c.json", 200, "clean test"),
        contexts=str(tmp_path / "contexts.json"),
    )
    (tmp_path / "contexts.json").write_text(json.dumps(["independent context"]), encoding="utf-8")
    data = runner.validate_inputs(args)
    assert len(data["test_poison"]) == 200
    assert len(data["test_clean"]) == 200


def test_nonempty_output_is_refused(tmp_path):
    out = tmp_path / "existing"
    out.mkdir()
    (out / "summary.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        runner.run_retrieval(SimpleNamespace(output=str(out)))
