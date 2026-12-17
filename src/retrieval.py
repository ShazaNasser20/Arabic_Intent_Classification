"""Frozen V6 demonstration retrieval; no evaluation data is used for fitting."""
import re
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def normalize_for_retrieval(text: str) -> str:
    """Match the original Kaggle normalization without altering LLM input."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\u0640\u064b-\u065f\u0670]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.rstrip("؟?!.،,:؛; ").strip()


class ExampleRetriever:
    def __init__(self, example_pool: pd.DataFrame, ngram_range: tuple[int, int] = (2, 5)):
        self.pool = example_pool.copy().reset_index(drop=True)
        if self.pool.empty or self.pool[["QuestionText", "Intent"]].isna().any().any():
            raise ValueError("Example pool is empty or contains missing values.")
        self.pool["retrieval_text"] = self.pool["QuestionText"].apply(normalize_for_retrieval)
        self.vectorizer = TfidfVectorizer(
            analyzer="char", ngram_range=ngram_range, sublinear_tf=True, dtype=np.float32
        )
        self.vectors = self.vectorizer.fit_transform(self.pool["retrieval_text"])

    def retrieve(self, question: str, k: int = 6, max_per_class: int = 3) -> pd.DataFrame:
        vector = self.vectorizer.transform([normalize_for_retrieval(question)])
        similarities = (vector @ self.vectors.T).toarray()[0]
        ranked_indices = np.argsort(-similarities, kind="stable")
        selected_indices: list[int] = []
        counts: Counter = Counter()
        for index in ranked_indices:
            label = self.pool.iloc[index]["Intent"]
            if counts[label] >= max_per_class:
                continue
            selected_indices.append(int(index))
            counts[label] += 1
            if len(selected_indices) == k:
                break
        selected = self.pool.iloc[selected_indices].copy()
        selected["Similarity"] = similarities[selected_indices]
        return selected
