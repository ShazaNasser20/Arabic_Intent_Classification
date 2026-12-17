# Run on a laptop without CUDA (recommended demo mode)

The Streamlit application runs on your laptop; Qwen runs on your active Kaggle notebook GPU. The private Jupyter connection is used only between your local application and the notebook. Do not share or commit the connection URL or its token. This is a private academic demo, not a public deployment.

## Kaggle (GPU)

**If notebook 03 is still running and V6 is loaded:** copy the contents of `kaggle_demo_cell.py` into a new cell in that notebook and run it. It should print a ready status for V6.

**If the session has ended:** import `notebooks/04_kaggle_demo.ipynb` as a new Kaggle notebook. Enable **GPU T4 x2** and **Internet**, add the output of `02-data-preparation` (including `example_pool.csv`), then run all cells. This loads the frozen model for the demo only, without rerunning the eight evaluations or reading the test set.

In Kaggle, open the Jupyter server connection option and copy the **VSCode-compatible URL**. The exact location depends on the Kaggle interface. Treat it like a password. Keep the notebook running while demonstrating the interface.

## Windows (local laptop)

Open the project directory in a terminal. Install only the interface dependencies (no PyTorch, model weights or CUDA required locally):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-interface.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Select **Kaggle GPU** in the sidebar. Paste the private URL directly into the local password field, click **اختبار الاتصال**, and wait for the ready status. Type an Arabic question and classify it. The predicted intent comes from the evaluated V6 pipeline; the optional explanation is generated after the classification and does not change the chosen intent.

If the session disconnects, open Kaggle again and rerun the demo setup, obtain a fresh connection URL, and paste it into the application. Do not expose the connection URL in screenshots, public GitHub files or messages. The interface code has been compiled and tested for URL routing, kernel selection, and safe construction of the inference request; a live connection and classification were successfully demonstrated with the active Kaggle session (see [screenshots](demo/screenshots/)). Each fresh session still requires a connection check. If Windows reports an Application Control block while importing a dependency, inspect the blocked dependency and Windows policy rather than disabling protection.
