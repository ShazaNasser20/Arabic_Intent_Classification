# Arabic Question Intent Classification Using LLMs

An original academic Arabic NLP project for **Project 6**, using AAFAQ and a pretrained Qwen2.5-7B-Instruct LLM. The system identifies the purpose of an Arabic question rather than answering it. The final method is **V6: dynamic few-shot prompting, character TF-IDF example retrieval, and restricted next-token logits**. No model training or fine-tuning was performed.

## Team Members

- Shaza Abdelnasser Sayed
- Shaimaa Shaaban Khalifa
- Samuel Nasser Adwar

## Results

The final pipeline was selected using validation accuracy only, frozen, and then evaluated on a separate test set of 500 questions. The final test predictions and corresponding split were independently checked during packaging.

| Metric | Validation | Final test |
|---|---:|---:|
| Accuracy | 87.80% | **90.60%** |
| Macro precision | 82.57% | 84.12% |
| Macro recall | 86.23% | 89.61% |
| Macro F1 | 82.69% | 85.31% |
| Valid label outputs | 100% | 100% |

**453 / 500** test predictions were correct. The increase from V1 to V6 on validation was **33.2 percentage points**. Test accuracy is 2.8 percentage points higher than validation; this is encouraging for within-dataset generalization but not proof of universal generalization. The 95% Wilson interval for test accuracy is approximately 87.7–92.9%.

![Confusion matrix on the final test set](results/final_confusion_matrix.png)

## Dataset and preparation

AAFAQ is a Modern Standard Arabic question classification benchmark. The supplied source CSV actually has 5,009 rows and 16 columns. Only `QuestionText` and `Intent` are used as model input and target. Other annotation fields, question answers, and source texts are not supplied to the classifier.

- Basic Unicode and whitespace cleaning; original Arabic wording and punctuation retained for model input.
- A comparison key ignores tatweel, diacritics, and trailing punctuation to check normalized duplicates. Nine conflicting groups (20 records) were excluded and saved separately rather than relabeled speculatively. Other duplicates were removed.
- 4,608 unique, label-consistent questions remained; all 14 labels were preserved.
- 2,000 questions selected through proportional sampling with a minimum of eight samples per class, using seed 42.
- Example pool: 1,000; validation: 500; test: 500. All three subsets retain all 14 classes and have no normalized question-key overlap. Near paraphrases are not guaranteed absent.
- `data/processed` was rebuilt from the original dataset and the submitted preparation notebook. Both validation and test rows are exactly aligned, in order, with all stored predictions.

The 14 intent classes (English translations of the original Arabic labels) are: Grammatical Parsing, Choice, Inference, Suggestion, Planning, Ordering, Definition, Reasoning, Prediction, Calculation, Opinion, Explanation, Informational, and Comparison.

## Experiments (same 500-question validation set)

| Version | Method | Accuracy | Macro F1 |
|---|---|---:|---:|
| V1 | Basic zero-shot generation | 54.60% | 41.99% |
| V2 | Intent definitions | 71.40% | 63.26% |
| V3 | Multiple choice, restricted logits | 73.00% | 62.90% |
| V4 | 28 fixed balanced examples | 66.60% | 62.26% |
| V5 | Intent disambiguation guidance | 74.80% | 63.96% |
| **V6** | **Dynamic six-example retrieval** | **87.80%** | **82.69%** |
| V7 | Prefix-aware retrieval | 86.80% | **83.95%** |
| V8 | Contrastive retrieval | 85.40% | 80.66% |

V6 was selected by the project's primary metric, validation accuracy; V7 achieved slightly better validation macro F1. V4 and V8 demonstrate that increasing the number of demonstrations can decrease performance. The final test set was not used for retrieval, prompt tuning, or method selection.

## System architecture

```text
Arabic question
    → normalize a copy for example retrieval
    → character-level TF-IDF (2–5 grams), fitted on example pool only
    → 6 nearest demonstrations (max 3 from any class)
    → Arabic definitions + guidelines + demonstrations + original question
    → Qwen2.5-7B-Instruct FP16
    → next-token logits restricted to letters A–N
    → argmax → Arabic intent
    → optional separate, short generated explanation
```

The original evaluated model is distributed in FP16 across two Tesla T4 GPUs on Kaggle. The app reproduces the frozen retrieval and prompt logic. The optional NF4 deployment is a convenience mode, not the evaluated configuration. The explanation is generated **after** classification and cannot change the predicted intent; its quality was not separately measured.

## Project structure

```text
Arabic_Intent_Classification/
├── app.py                    # Arabic Streamlit interface (Kaggle or local GPU)
├── demo/screenshots/         # Real screenshots from the live Kaggle demo
├── KAGGLE_DEMO.md            # Remote demo instructions
├── kaggle_demo_cell.py       # Add to active V6 notebook
├── notebooks/                # Original Kaggle notebooks with saved outputs
│   ├── 01_data_analysis.ipynb
│   ├── 02_data_preparation.ipynb
│   └── 03_llm_experiments_and_final_test.ipynb
├── data/
│   ├── raw/                   # Source CSV
│   └── processed/             # Frozen data, split distribution, preparation metadata
├── src/
│   ├── retrieval.py           # Example retrieval
│   ├── prompting.py           # Frozen V6 prompt
│   └── classifier.py          # Qwen inference and explanation
├── scripts/
│   ├── prepare_data.py        # Rebuild the split in a new output directory
│   └── verify_results.py      # Verify all stored metrics and split membership
├── tests/test_pipeline.py     # CPU-only retrieval/prompt checks
├── results/                  # Real predictions, metrics, reports, frozen config, plot
├── requirements-interface.txt
├── requirements-data.txt
├── requirements.txt
└── README.md
```

## Reproduce the data audit (CPU only)

Install Python 3.12+ (the Kaggle run used Python 3.13). From the project root:

```bash
python -m pip install -r requirements-data.txt
python scripts/verify_results.py
python -m unittest discover -s tests -v
```

To regenerate the data into a **new** directory:

```bash
python scripts/prepare_data.py --output rebuilt_data
```

The original notebooks are retained unchanged to preserve real execution evidence and output cells. They use the original Kaggle input paths. When running them in another account, attach the source CSV to notebooks 01/02 and attach notebook 02's processed output to notebook 03, or update `DATA_PATH` / `DATA_DIR` accordingly. Notebook 03 requires a suitable accelerator and internet, and regenerates all experiments, which can take considerable time.

## Run the Streamlit interface

**No CUDA on your laptop?** Use the recommended remote Kaggle demo: see [KAGGLE_DEMO.md](KAGGLE_DEMO.md). The local app requires only `requirements-interface.txt`; the GPU model runs inside your own active Kaggle notebook. The private Jupyter URL must never be shared or committed.

### Local GPU alternative

Requires a CUDA-capable PyTorch installation compatible with your GPU. The evaluated FP16 setup used **two Tesla T4 GPUs (14.56 GiB each)**; one GPU with at least ~20 GiB of VRAM is another practical deployment option. A normal laptop with 4 GB of VRAM cannot run the evaluated FP16 model locally. The weights are downloaded from Hugging Face on first use and are not part of this archive.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, enter an Arabic question and click the Classify Question button. The optional explanation and retrieved examples are shown below the fixed classification. If running on a GPU host other than your laptop, use that host's authorized port forwarding or supported application hosting; no public tunnel is configured automatically. For experimental 4-bit deployment, install `bitsandbytes` and select NF4 in the sidebar. NF4 is not the configuration that achieved 90.6%.

## Live demo screenshots

The Streamlit application was successfully connected to the active Kaggle V6 notebook and used for remote inference. For an Arabic question meaning “What is the difference between artificial intelligence and machine learning?”, V6 returned the **Comparison** intent with an optional explanation. The captured request took 7.95 seconds, including connection and explanation. This is a functional demonstration, not a new accuracy or latency benchmark.

### Interface and connection

![Application homepage, evaluation metrics, and ready Kaggle connection](demo/screenshots/01_homepage.png)

### Prediction and explanation

![Live comparison prediction with its explanation and measured request time](demo/screenshots/02_prediction.png)

### Retrieved examples

![Six examples retrieved from the example pool with labels and similarity scores](demo/screenshots/03_retrieved_examples.png)

### Evaluation notes

![The interface explains that the independent test metrics do not guarantee accuracy on every new question](demo/screenshots/04_evaluation.png)

The private connection URL is masked in all screenshots. 

## Evaluation limitations

- The result is on a selected AAFAQ split, not an external dataset or an independent benchmark of dialects; rare labels (e.g. prediction) have very few test questions.
- Eight validation experiments were run, which creates model-selection uncertainty. The test split was evaluated only after freezing V6. Do not tune V6 on these test predictions.
- Normalized duplicate checks do not detect every semantic paraphrase. Pretraining exposure to public datasets cannot be ruled out.
- Classification accuracy and macro F1 do not evaluate the correctness of generated explanations.
- Stored prediction metrics, data membership, retrieval behavior and prompt composition were checked without GPU. A live screenshot demonstrates a successful end-to-end Kaggle inference for one question; the application wrapper has not undergone a separate full benchmark.

## Sources and attribution

1. Essam, M., Deif, M., Ali Algamdi, S., & Elgohary, R. (2025). *A benchmark Arabic dataset for question classification with AAFAQ taxonomy*. Dryad. https://doi.org/10.5061/dryad.9w0vt4brx
2. *A Benchmark Arabic Dataset for Arabic Question Classification using AAFAQ Framework*. Scientific Data, 12, 1444 (2025). https://doi.org/10.1038/s41597-025-05688-0
3. Qwen team, Qwen2.5-7B-Instruct model card: https://huggingface.co/Qwen/Qwen2.5-7B-Instruct

The included source dataset is the original AAFAQ file supplied for the assignment. The model and dataset retain their original licenses; no weights are redistributed. Review the dataset/model license terms before public redistribution.

## Demo Video

[Watch the project demo](demo/Demo_Project.mp4)
