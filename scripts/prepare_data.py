"""Rebuild the exact original AAFAQ split (notebook 02) from the included source CSV."""
import argparse
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
TEXT = "QuestionText"
TARGET = "Intent"


def clean_text(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(text))).strip()


def question_key(text):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\u0640\u064b-\u065f\u0670]", "", text)
    return re.sub(r"\s+", " ", text).strip().rstrip("؟?!.،,:؛; ").strip()


def prepare(source: Path, destination: Path):
    data = pd.read_csv(source, encoding="utf-8-sig")[[TEXT, TARGET]].copy()
    cleaned = data.dropna(subset=[TEXT, TARGET]).copy()
    for col in [TEXT, TARGET]:
        cleaned[col] = cleaned[col].apply(clean_text)
    cleaned = cleaned[cleaned[TEXT].ne("") & cleaned[TARGET].ne("")].copy()
    cleaned["question_key"] = cleaned[TEXT].apply(question_key)
    counts = cleaned.groupby("question_key")[TARGET].nunique()
    conflicts = counts[counts > 1].index
    conflict_data = cleaned[cleaned.question_key.isin(conflicts)].copy()
    prepared = cleaned[~cleaned.question_key.isin(conflicts)].drop_duplicates("question_key").reset_index(drop=True)
    assert prepared.question_key.is_unique and prepared[TARGET].nunique() == 14
    counts = prepared[TARGET].value_counts()
    quotas = (counts / len(prepared) * 2000).round().astype(int).clip(lower=8).clip(upper=counts)
    quotas.loc[counts.idxmax()] += 2000 - quotas.sum()
    assert quotas.sum() == 2000 and (quotas <= counts).all()
    sampled = pd.concat([
        group.sample(n=int(quotas.loc[label]), random_state=SEED)
        for label, group in prepared.groupby(TARGET)
    ], ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
    pool, evaluation = train_test_split(sampled, test_size=.5, stratify=sampled[TARGET], random_state=SEED)
    validation, test = train_test_split(evaluation, test_size=.5, stratify=evaluation[TARGET], random_state=SEED)
    a, b, c = (set(df.question_key) for df in (pool, validation, test))
    assert not (a & b or a & c or b & c)
    assert all(df[TARGET].nunique() == 14 for df in (pool, validation, test))
    destination.mkdir(parents=True, exist_ok=True)
    for name, df in {"cleaned_dataset": prepared, "sampled_dataset": sampled, "example_pool": pool,
                     "validation": validation, "test": test, "conflicting_records": conflict_data}.items():
        df.to_csv(destination / f"{name}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"Example Pool": pool[TARGET].value_counts(), "Validation": validation[TARGET].value_counts(),
                  "Test": test[TARGET].value_counts()}).fillna(0).astype(int).to_csv(destination / "class_distribution.csv", encoding="utf-8-sig")
    summary = {"dataset": "AAFAQ", "seed": SEED, "original_samples": len(data), "cleaned_samples": len(prepared),
               "removed_samples": len(data)-len(prepared), "conflicting_groups": len(conflicts), "sampled_samples": len(sampled),
               "number_of_classes": int(prepared[TARGET].nunique()), "classes": sorted(prepared[TARGET].unique().tolist()),
               "example_pool": len(pool), "validation_samples": len(validation), "test_samples": len(test), "data_leakage": False}
    (destination / "preparation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=4), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/raw/AAFAQ_Dataset_utf_formatted.csv")
    parser.add_argument("--output", type=Path, required=True, help="Use a new directory to avoid altering the frozen evaluation split.")
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output), ensure_ascii=False, indent=2))
