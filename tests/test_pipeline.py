"""Lightweight tests for retrieval and prompt logic (no model download)."""
import json
import unittest
from pathlib import Path

import pandas as pd

from src.prompting import build_messages, choice_mapping
from src.retrieval import ExampleRetriever, normalize_for_retrieval

ROOT = Path(__file__).resolve().parents[1]


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "results/final_configuration.json").read_text(encoding="utf-8"))
        cls.pool = pd.read_csv(ROOT / "data/processed/example_pool.csv", encoding="utf-8-sig")
        cls.retriever = ExampleRetriever(cls.pool)

    def test_normalization(self):
        self.assertEqual(normalize_for_retrieval("  مَا  السُّؤال؟ "), "ما السؤال")

    def test_retrieval_dimension(self):
        self.assertEqual(self.retriever.vectors.shape, (1000, 28089))

    def test_retrieval_example_matches_notebook(self):
        matches = self.retriever.retrieve("ما الفرق بين الطاقة الشمسية وطاقة الرياح؟")
        self.assertEqual(matches.index.tolist(), [617, 264, 298, 628, 835, 926])
        self.assertEqual(len(matches), 6)
        self.assertLessEqual(matches.Intent.value_counts().max(), 3)
        self.assertTrue(set(matches.question_key).issubset(set(self.pool.question_key)))

    def test_prompt_shape(self):
        question = "كيف تعمل الطاقة الشمسية؟"
        messages = build_messages(question, self.retriever.retrieve(question), self.config)
        self.assertEqual(messages[1], {"role": "user", "content": f"السؤال: {question}"})
        self.assertEqual(len(choice_mapping(self.config)), 14)
        self.assertIn("أمثلة مرتبطة بالسؤال الجديد:", messages[0]["content"])


if __name__ == "__main__":
    unittest.main()
