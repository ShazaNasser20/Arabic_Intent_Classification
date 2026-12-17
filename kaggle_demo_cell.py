"""Copy the code below into the evaluated Kaggle notebook after V6 is loaded.
No test data is read. The result of V6 is fixed before generating an explanation.
"""
import json


def murad_remote_status():
    return {
        "pipeline": "V6_Dynamic_Few_Shot",
        "ready": all(name in globals() for name in (
            "model", "tokenizer", "predict_v6", "retrieve_examples", "intent_definitions"
        )),
    }


def murad_remote_predict(question, include_explanation=True):
    question = question.strip()
    if not question or len(question) > 1500:
        raise ValueError("Question must contain 1–1500 characters.")
    intent = predict_v6([question])[0]
    examples = retrieve_examples(question, k=6)
    result = {
        "pipeline": "V6_Dynamic_Few_Shot",
        "intent": intent,
        "definition": intent_definitions[intent],
        "examples": json.loads(examples[["QuestionText", "Intent", "Similarity"]].to_json(orient="records", force_ascii=False)),
        "explanation": None,
    }
    if include_explanation:
        messages = [
            {"role": "system", "content": "فسر في جملة عربية قصيرة لماذا يتوافق السؤال مع التصنيف المحدد. لا تجب عن السؤال ولا تغير التصنيف. لا تقدم معلومات غير موجودة في السؤال."},
            {"role": "user", "content": f"السؤال: {question}\nالتصنيف المحدد: {intent}\nتعريف التصنيف: {intent_definitions[intent]}"},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([prompt], return_tensors="pt", padding=True, add_special_tokens=False).to(model.get_input_embeddings().weight.device)
        try:
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=80, do_sample=False, pad_token_id=tokenizer.pad_token_id)
            result["explanation"] = tokenizer.decode(output[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip() or None
        except Exception:
            result["explanation_warning"] = "تعذر توليد تفسير منفصل؛ التصنيف الناتج لم يتغير."
    return result


print("Murad remote status:", murad_remote_status())
