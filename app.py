"""Arabic Streamlit interface for the frozen V6 intent classifier."""
import json
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
METRICS = json.loads((ROOT / "results/Final_Test_V6_metrics.json").read_text(encoding="utf-8"))
LABELS = json.loads((ROOT / "results/final_configuration.json").read_text(encoding="utf-8"))["labels"]

st.set_page_config(
    page_title="Arabic Question Intent Classification",
    page_icon="🔎",
    layout="centered"
)

st.markdown("""
<style>
.stApp { background: #f5f7fa; }
.block-container { max-width: 820px; padding-top: 2.5rem; }
.stMarkdown, div[data-testid="stMetric"], label, textarea { direction: rtl; text-align: right; }
h1, h2, h3 { color: #12374b; }
div[data-testid="stForm"] { background: #fff; border: 1px solid #d8e2e8; border-radius: 14px; padding: 1.3rem; }
.stButton button, .stFormSubmitButton button { background: #146b67; color: white; border: 0; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_classifier(precision: str):
    from src.classifier import IntentClassifier
    return IntentClassifier(ROOT, precision=precision)


st.title("تصنيف نوايا الأسئلة العربية")
st.caption("Qwen2.5-7B-Instruct · AAFAQ · Dynamic Few-shot")
st.write("اكتب سؤالاً باللغة العربية لتحديد الغرض منه، من دون الإجابة عن السؤال نفسه.")

a, b, c = st.columns(3)
a.metric("دقة الاختبار", f"{METRICS['accuracy']:.1%}")
b.metric("Macro F1", f"{METRICS['macro_f1']:.2%}")
c.metric("التصنيفات", 14)

with st.sidebar:
    st.header("إعدادات التشغيل")
    backend = st.radio("مكان تشغيل الموديل", ["Kaggle GPU", "Local GPU"])

    if backend == "Kaggle GPU":
        connection_url = st.text_input(
            "رابط Kaggle Jupyter الخاص",
            type="password",
            help="VSCode-compatible URL. لا تشاركه مع أحد أو ترفعه على GitHub."
        )

        if st.button("اختبار الاتصال"):
            if not connection_url.strip():
                st.warning("أدخل رابط الاتصال الخاص أولاً.")
            else:
                try:
                    from src.kaggle_client import check_remote

                    status = check_remote(connection_url)

                    if status.get("ready") and status.get("pipeline") == "V6_Dynamic_Few_Shot":
                        st.success("Kaggle متصل — نسخة V6 جاهزة")
                    else:
                        st.warning("الاتصال ناجح ولكن دوال V6 ليست جاهزة.")

                except Exception as exc:
                    st.error(str(exc))

        st.caption(
            "شغّل Notebook العرض على Kaggle وأبقِ الجلسة نشطة. "
            "لا يحتاج اللاب GPU أو تنزيل أوزان الموديل."
        )

    else:
        mode = st.radio(
            "دقة الأوزان",
            ["fp16", "nf4"],
            format_func=lambda x: {
                "fp16": "FP16 — النسخة المقيّمة",
                "nf4": "NF4 — تجريبي للأجهزة الأقل ذاكرة"
            }[x]
        )

        if mode == "nf4":
            st.warning(
                "لم تُقيّم هذه النسخة المضغوطة. النتائج أعلاه تخص FP16 فقط."
            )

        st.caption(
            "يحتاج التشغيل المحلي CUDA GPU وذاكرة كافية وإنترنت لتنزيل الأوزان."
        )

with st.form("classify"):
    question = st.text_area(
        "السؤال",
        placeholder="ما الفرق بين الذكاء الاصطناعي والتعلم الآلي؟",
        height=120,
        max_chars=1500
    )

    include_explanation = st.checkbox(
        "توليد تفسير مختصر",
        value=True
    )

    submitted = st.form_submit_button(
        "تصنيف السؤال",
        use_container_width=True
    )

if submitted:
    if not question.strip():
        st.warning("اكتب سؤالاً أولاً.")

    elif backend == "Kaggle GPU" and not connection_url.strip():
        st.warning("أدخل رابط اتصال Kaggle الخاص في الشريط الجانبي.")

    else:
        try:
            with st.spinner("جاري تحليل السؤال..."):
                started = time.perf_counter()

                if backend == "Kaggle GPU":
                    from src.kaggle_client import classify_remote

                    prediction = classify_remote(
                        connection_url,
                        question.strip(),
                        include_explanation
                    )

                else:
                    engine = load_classifier(mode)
                    prediction = engine.classify(question)

                    if include_explanation:
                        try:
                            prediction["explanation"] = engine.explain(
                                question,
                                prediction["intent"]
                            )
                        except Exception:
                            prediction["explanation_warning"] = (
                                "تعذر توليد تفسير منفصل؛ التصنيف الناتج لم يتغير."
                            )

                elapsed = time.perf_counter() - started

            if prediction["intent"] not in LABELS:
                raise RuntimeError(
                    "The classifier did not return a valid intent."
                )

            st.success(f"التصنيف المتوقع: {prediction['intent']}")
            st.write(prediction.get("definition", ""))

            st.caption(
                f"زمن الطلب: {elapsed:.2f} ثانية "
                "(شامل الاتصال أو التفسير عند استخدامهما)"
            )

            if prediction.get("explanation"):
                st.subheader("التفسير")
                st.write(prediction["explanation"])

                st.caption(
                    "تفسير آلي لم يخضع لتقييم مستقل؛ "
                    "التصنيف ثابت ولا يتغير بالتفسير."
                )

            elif prediction.get("explanation_warning"):
                st.warning(prediction["explanation_warning"])

            with st.expander("الأمثلة المسترجعة من Example Pool"):
                import pandas as pd

                examples = pd.DataFrame(prediction["examples"])

                st.dataframe(
                    examples[["QuestionText", "Intent", "Similarity"]],
                    hide_index=True,
                    use_container_width=True
                )

        except Exception as error:
            st.error(f"تعذر تشغيل التصنيف: {error}")

with st.expander("حول نتائج التقييم"):
    st.write(
        "النتائج المحفوظة تخص 500 سؤال اختبار مستقل من AAFAQ "
        "بعد تثبيت نسخة V6، ولا تمثل دقة مضمونة لأي سؤال جديد أو لهجة مختلفة."
    )

    st.caption(
        "لم تُستخدم أي أسئلة من Validation أو Test لبناء فهرس الأمثلة."
    )