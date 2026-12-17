"""Build the exact, frozen V6 prompt from the stored final configuration."""
import string
from typing import Any

import pandas as pd


def choice_mapping(config: dict[str, Any]) -> dict[str, str]:
    return dict(zip(string.ascii_uppercase, config["labels"]))


def build_messages(question: str, examples: pd.DataFrame, config: dict[str, Any]) -> list[dict[str, str]]:
    mapping = choice_mapping(config)
    label_to_letter = {label: letter for letter, label in mapping.items()}
    options_text = "\n".join(
        f"{letter}: {label} - {config['intent_definitions'][label]}" for letter, label in mapping.items()
    )
    examples_text = "\n\n".join(
        f"السؤال: {row.QuestionText}\nالتصنيف: {label_to_letter[row.Intent]}"
        for row in examples.itertuples()
    )
    return [
        {
            "role": "system",
            "content": (
                "أنت متخصص في تصنيف نوايا الأسئلة العربية.\n"
                f"{options_text}\n\n"
                f"{config['classification_guidelines']}\n\n"
                "أمثلة مرتبطة بالسؤال الجديد:\n"
                f"{examples_text}\n\n"
                "اختر التصنيف الأنسب وأعد حرف الاختيار فقط."
            ),
        },
        {"role": "user", "content": f"السؤال: {question}"},
    ]
