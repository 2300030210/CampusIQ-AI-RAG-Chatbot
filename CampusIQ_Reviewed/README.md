# CampusIQ AI

**[Answer review](reports/Answer_Review.pdf)** compares all 32 recorded outputs with the expected FAQ records or refusal text. The original automated checks below missed a contact lookup error (T014) and a partially supported schedule claim (T018). The evidence check accepts a matching snippet anywhere in the retrieved set, so it cannot establish every claim. The original run is preserved.


CampusIQ AI is a Streamlit Retrieval-Augmented Generation (RAG) assistant for answering university FAQ questions from a dataset. It uses semantic retrieval and verified evidence to ground responses, and returns a fixed refusal when the dataset cannot support an answer.

> **Dataset notice:** All university policies and records in this project are fictional demonstrations. They are not official information from KL University or any other institution. See [DATA_LICENSE.md](DATA_LICENSE.md).

## Features

- CSV preprocessing, schema validation, and session-scoped CSV/JSON knowledge-base uploads.
- `all-MiniLM-L6-v2` embeddings with FAISS `IndexFlatIP` semantic retrieval.
- Optional keyword, hybrid, and reranked retrieval.
- Groq model discovery with `openai/gpt-oss-20b` as the configured default; optional local Ollama provider.
- JSON answer parsing, evidence/source verification, similarity scores, and a relevance threshold.
- Exact unsupported-answer fallback: `I could not find this information in the provided dataset.`
- Streamlit pages for chat, dataset exploration, knowledge-base management, settings, and evaluation.
- Automated retrieval and live-generation evaluation with per-question results and latency.

## Architecture

```mermaid
flowchart LR
    A[FAQ CSV or uploaded CSV/JSON] --> B[Schema validation and cleaning]
    B --> C[FAQ document preparation]
    C --> D[all-MiniLM-L6-v2 embeddings]
    D --> E[FAISS IndexFlatIP]
    Q[Student question] --> V[Query embedding]
    V --> R[Semantic / keyword / hybrid retrieval]
    E --> R
    R --> T[Relevance and evidence checks]
    T -->|Sufficient evidence| L[Groq GPT-OSS-20B or Ollama]
    L --> G[Structured answer and cited evidence]
    G --> X[Verify answer against retrieved records]
    X --> U[Grounded response with source IDs]
    T -->|Insufficient or ambiguous| F[Exact fallback response]
```

The FAISS index and embeddings are derived local caches; the application rebuilds them from the included dataset when needed.

## Technology stack

Python 3.11, Streamlit, Pandas, NumPy, Sentence Transformers, `all-MiniLM-L6-v2`, FAISS CPU, scikit-learn, Groq API, optional Ollama, python-dotenv, and Pytest.

## Dataset

`data/raw/campusiq_faq_original.csv` contains 200 fictional FAQ records in 20 categories. `data/processed/campusiq_faq_cleaned.csv` is the cleaned copy. The evaluation set has 32 questions: 10 direct factual, 10 paraphrased, 7 out-of-dataset, 3 ambiguous, and 2 prompt-injection cases. The source URLs use the reserved `example.invalid` domain. The original demonstration data is dedicated under CC0 1.0; it must not be represented as real institutional policy.

## Windows installation

From the project directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

The first launch may download the embedding model from Hugging Face and therefore needs internet access. Generated FAISS and embedding files are local caches and are not required in the submission archive.

## API configuration

Set `GROQ_API_KEY` in the local, ignored `.env` file. `.env.example` contains placeholders only. Groq model discovery and the Settings connection test use live API requests; never commit or share `.env`. The model can be changed in **Settings** after refreshing the available models.

Ollama remains available as a local alternative. Install Ollama, pull the configured model (default `llama3.2:3b`), start its local server, then select **ollama** in Settings.

## Run

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Open **Settings**, test the selected provider, then run **Run retrieval + live LLM evaluation** on the Evaluation Dashboard. The application writes `reports/evaluation_results.csv` and `reports/test_report.md`.

## Screenshots

Genuine browser captures of the running application are in [`screenshots/`](screenshots/):

| Page / interaction | Capture |
|---|---|
| Homepage | [01_Homepage.png](screenshots/01_Homepage.png) |
| Factual response | [02_Factual_Answer.png](screenshots/02_Factual_Answer.png) |
| Paraphrased response | [03_Paraphrased_Answer.png](screenshots/03_Paraphrased_Answer.png) |
| Unsupported-question fallback | [04_Unsupported_Question.png](screenshots/04_Unsupported_Question.png) |
| Verified source citations and scores | [05_Source_Citations.png](screenshots/05_Source_Citations.png) |
| Dataset Explorer | [06_Dataset_Explorer.png](screenshots/06_Dataset_Explorer.png) |
| Knowledge Base | [07_Knowledge_Base.png](screenshots/07_Knowledge_Base.png) |
| Evaluation Dashboard | [08_Evaluation_Dashboard.png](screenshots/08_Evaluation_Dashboard.png) |
| Settings / Groq connection | [09_Settings.png](screenshots/09_Settings.png) |
| Rendered architecture | [10_Architecture.png](screenshots/10_Architecture.png) |

## Evaluation results

Latest live run: 32/32 automated checks passed; 27 genuine Groq generations completed, 2 ambiguous cases were safely refused before generation, 3 cases did not meet the evidence threshold, and no provider errors occurred.

| Metric | Result |
|---|---:|
| Hit@1 / Hit@3 / Hit@5 | 80% / 85% / 100% |
| Mean reciprocal rank | 0.857 |
| Grounded responses | 20/32 (62.5%) |
| Verified citations | 20/20 citation-evaluable supported answers |
| Exact fallback accuracy | 12/12 (100%) |
| Exact expected-answer matches | 12/12 (only where reference text is present) |
| Mean / p95 response latency | 2,429 ms / 4,691 ms |

These are automated checks, not a human factual-accuracy review. Twenty answerable questions have no reference answer text; their factual correctness remains unscored and pending human review. See the [CSV results](reports/evaluation_results.csv), [Markdown test report](reports/test_report.md), and [final PDF report](reports/Final_Test_Report.pdf).

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The current local run passes 19 tests. The live evaluation requires a working provider credential or local Ollama service; offline tests do not require live credentials.

## Limitations and future improvements

- The fictional dataset is not a source of real university policies.
- Retrieval and evidence checks reduce unsupported answers but cannot guarantee factual correctness.
- Twenty answerable evaluation cases need human review because the dataset lacks reference answers.
- First-time installation requires downloading the embedding model; Groq use requires internet and a valid key.
- Future work: add reviewed reference answers, broader adversarial tests, and additional independent human evaluation.

## Developer

**Ghantasala Akhileswar**  
B.Tech, Computer Science and Engineering  
KL University | Batch 2027
