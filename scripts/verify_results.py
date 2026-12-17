"""Audit stored prediction results and exact normalized split disjointness, no GPU required."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
RESULTS = ROOT / "results"
COLS = ["QuestionText", "Intent", "question_key"]


def verify():
    splits = {name: pd.read_csv(DATA / f"{name}.csv", encoding="utf-8-sig") for name in ["example_pool", "validation", "test"]}
    labels = sorted(splits["example_pool"].Intent.unique())
    assert len(labels) == 14
    names = list(splits)
    assert [len(splits[n]) for n in names] == [1000, 500, 500]
    for n in names:
        assert splits[n].question_key.is_unique
        assert sorted(splits[n].Intent.unique()) == labels
    for i, a in enumerate(names):
        for b in names[i+1:]:
            assert set(splits[a].question_key).isdisjoint(splits[b].question_key)
    comparison = pd.read_csv(RESULTS / "experiment_comparison.csv")
    for row in comparison.itertuples():
        name = "v1" if row.experiment == "V1_Zero_Shot" else row.experiment
        check_prediction_file(name, splits["validation"], labels)
    result = check_prediction_file("Final_Test_V6", splits["test"], labels)
    print(f"Final test: {result['correct']}/500 = {result['accuracy']:.2%}")
    print("PASS: all metrics and ordered split memberships match; zero normalized question-key overlap.")


def check_prediction_file(name, split, labels):
    predictions = pd.read_csv(RESULTS / f"{name}_predictions.csv", encoding="utf-8-sig", keep_default_na=False)
    stored = json.loads((RESULTS / f"{name}_metrics.json").read_text(encoding="utf-8"))
    assert predictions[COLS].equals(split[COLS]), f"Split mismatch: {name}"
    y_true, y_pred = predictions.Intent, predictions.Prediction
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    actual = {"accuracy": accuracy_score(y_true, y_pred), "macro_precision": p, "macro_recall": r, "macro_f1": f,
              "valid_output_rate": y_pred.isin(labels).mean()}
    for metric, value in actual.items():
        assert np.isclose(value, stored[metric], atol=1e-12), (name, metric, value, stored[metric])
    actual["correct"] = int((y_true == y_pred).sum())
    print(f"{name}: {actual['accuracy']:.2%} accuracy, {actual['macro_f1']:.2%} macro F1")
    return actual


if __name__ == "__main__":
    verify()
