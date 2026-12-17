"""Qwen V6 inference and separate Arabic explanation generation."""
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .prompting import build_messages, choice_mapping
from .retrieval import ExampleRetriever


class IntentClassifier:
    """Loads the validated FP16 pipeline; optional NF4 is an unvalidated demo mode."""

    def __init__(self, root: Path, precision: str = "fp16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.config: dict[str, Any] = json.loads(
            (root / "results/final_configuration.json").read_text(encoding="utf-8")
        )
        self.options = choice_mapping(self.config)
        self.retriever = ExampleRetriever(
            pd.read_csv(root / "data/processed/example_pool.csv", encoding="utf-8-sig"),
            tuple(self.config["ngram_range"]),
        )
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required for this deployment. The 7B model is too large for an ordinary CPU-only laptop.")
        memory_gib = [torch.cuda.get_device_properties(i).total_memory / 1024**3 for i in range(torch.cuda.device_count())]
        kwargs: dict[str, Any] = {"dtype": torch.float16, "device_map": "auto"}
        if precision == "fp16":
            if sum(memory_gib) < 20:
                raise RuntimeError("FP16 requires at least about 20 GB total GPU memory. Use two T4s, a larger GPU, or the experimental NF4 deployment option.")
            if len(memory_gib) >= 2 and min(memory_gib[:2]) >= 14:
                kwargs["max_memory"] = {0: "12GiB", 1: "12GiB"} if max(memory_gib[:2]) < 20 else {i: f"{max(1, int(v)-2)}GiB" for i, v in enumerate(memory_gib)}
        elif precision == "nf4":
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
            )
        else:
            raise ValueError(f"Unsupported precision: {precision}")
        model_id = self.config["model"]
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        self.model.eval()
        encoded = [self.tokenizer.encode(letter, add_special_tokens=False) for letter in self.options]
        if not all(len(ids) == 1 for ids in encoded):
            raise RuntimeError("Each answer choice must encode to exactly one token.")
        self.choice_ids = [ids[0] for ids in encoded]
        if len(set(self.choice_ids)) != len(self.options):
            raise RuntimeError("Choice token IDs are not unique.")

    def _encode(self, messages: list[dict[str, str]]):
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tokenizer([prompt], return_tensors="pt", padding=True, add_special_tokens=False).to(
            self.model.get_input_embeddings().weight.device
        )

    def classify(self, question: str) -> dict[str, Any]:
        question = question.strip()
        if not question:
            raise ValueError("Enter a non-empty Arabic question.")
        examples = self.retriever.retrieve(
            question, k=self.config["few_shot_examples"], max_per_class=self.config["max_examples_per_class"]
        )
        inputs = self._encode(build_messages(question, examples, self.config))
        with self.torch.inference_mode():
            logits = self.model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :]
            restricted = logits[:, self.choice_ids]
            if not self.torch.isfinite(restricted).all():
                raise RuntimeError("Non-finite model scores; no intent prediction returned.")
            index = restricted.argmax(dim=-1).item()
        label = list(self.options.values())[index]
        return {"intent": label, "definition": self.config["intent_definitions"][label], "examples": examples}

    def explain(self, question: str, label: str) -> str:
        """Explain a fixed prediction. This cannot change the predicted label."""
        messages = [
            {"role": "system", "content": "فسر في جملة عربية قصيرة لماذا يتوافق السؤال مع التصنيف المحدد. لا تجب عن السؤال ولا تغير التصنيف. لا تقدم معلومات غير موجودة في السؤال."},
            {"role": "user", "content": f"السؤال: {question}\nالتصنيف المحدد: {label}\nتعريف التصنيف: {self.config['intent_definitions'][label]}"},
        ]
        inputs = self._encode(messages)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=80, do_sample=False, pad_token_id=self.tokenizer.pad_token_id)
        explanation = self.tokenizer.decode(output[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
        if not explanation:
            raise RuntimeError("The explanation was empty.")
        return explanation
