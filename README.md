<div align="center">

# CFPB Complaint Triage Engine

**Reads a consumer's financial complaint, sends it to the right team, and asks a person when it isn't sure.**

[![CI](https://github.com/pranshupardeshi0626/cfpb-triage-engine/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pranshupardeshi0626/cfpb-triage-engine/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-FFF000?logo=duckdb&logoColor=black)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

[Results](#results) · [Demo](#see-it-in-action) · [How It Works](#how-it-works) · [Run It](#run-it-locally) · [Limitations](#limitations)

</div>

---

## The Problem

US consumers filed **3.8 million** financial complaints with the Consumer Financial Protection Bureau (CFPB) between March and August 2026. Each one has to reach the right specialist team. Sorting them by hand is slow, while a model that guesses on every complaint sends too many to the wrong place.

This project takes the middle path: **automate the clear cases and hand the uncertain ones to people.**

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/routing-dark.svg">
  <img alt="Of 100 complaints, 45 go to the right team automatically, 50 go to a person, and 5 go to the wrong team." src="docs/images/routing-light.svg" width="100%">
</picture>

| Accuracy when routed automatically | Complaints routed automatically | Accuracy with no human review | Product categories |
| :---: | :---: | :---: | :---: |
| **90.7%** | **49%** | 81.6% | 11 |

A complaint goes to a person for one of two reasons:

- **The model is unsure (27%).** Setting these aside raises accuracy on the rest from 81.6% to 90.3%.
- **The model is confident, but the text mentions a risk such as fraud or a lawyer (24%).** These are held back for safety, not because the model is likely to be wrong.

Every figure here is measured on 9,210 complaints from July 2026 and saved in [`reports/test_metrics.json`](reports/test_metrics.json). A test fails if this section stops matching that file.

## See It in Action

### Understand it in seconds

The start page sorts three example complaints live, one for each possible outcome: a clear case, an unsure one, and a risky one.

![Start page showing three complaints sorted live](docs/images/home.png)

### Check a complaint and see why

The app shows where the complaint goes, how confident the model is, and the words that drove the decision. Here the model is 99% sure, but the mention of identity theft still sends the complaint to a person.

![Checking a complaint about identity theft](docs/images/classify.png)

### Explore 3.8 million complaints

Filter by product to compare trends, issues, companies, states, and late responses.

![Complaints dashboard](docs/images/overview.png)

### Ask questions in plain English (optional)

> *"Which 5 companies had the most complaints in July 2026?"*

A Claude-powered agent writes the SQL, runs it, and explains the answer. It works from totals and averages, and **cannot retrieve individual complaint records**.

## How It Works

```mermaid
flowchart LR
    C["New complaint"] --> M["Classifier"]
    M --> Q{"At least 70%<br/>confident?"}
    Q -- "Yes" --> K{"High-risk<br/>words?"}
    Q -- "No" --> H["Human review"]
    K -- "No" --> A["Right team,<br/>automatically"]
    K -- "Yes" --> H
```

<details>
<summary><b>Full system architecture</b></summary>

```mermaid
flowchart LR
    CSV["CFPB exports<br/>3.8M complaints"] --> PIPE["Clean, deduplicate,<br/>split by date"]
    PIPE --> MODEL["TF-IDF + logistic regression<br/>+ calibration"]
    CSV --> DB[("DuckDB<br/>read-only")]
    UI["Streamlit app"] -- "REST" --> API["FastAPI"]
    API --> MODEL
    API --> DB
    API --> AGENT["Claude agent<br/>(optional)"]
    AGENT <--> GUARD["SQL guard<br/>aggregates only"]
    GUARD --> DB
```

</details>

## Engineering Highlights

| Challenge | Solution | Code |
| :--- | :--- | :--- |
| **Test results that hold up in real use** | Train on March–May, tune on June, test on July. A random split would let the model learn from the future. | [`src/data.py`](src/data.py) |
| **Confidence scores you can act on** | Temperature scaling cut calibration error on validation data from 0.098 to 0.032, so the 70% threshold is meaningful. | [`src/calibrate.py`](src/calibrate.py) |
| **Explainable predictions** | TF-IDF with logistic regression shows how much each word contributed, and trains on a CPU. | [`src/model.py`](src/model.py) |
| **Keeping records away from the AI** | A guard checks DuckDB's parsed query and execution plan, and blocks row-level results even when columns are renamed or hidden in subqueries. | [`agent/sql_guard.py`](agent/sql_guard.py) |
| **Controlled AI costs** | Repeated questions come from a cache. When the data changes, saved SQL is rerun where that is safe. | [`agent/answer_cache.py`](agent/answer_cache.py) |
| **Frontend and backend kept apart** | The Streamlit app gets everything through the REST API, and a test fails if it ever loads the model or the database itself. | [`app/api_client.py`](app/api_client.py) |
| **Reliable changes** | More than 80 automated tests plus lint checks run on every update to `main`, with no API key needed. | [`tests/`](tests) |

## Run It Locally

**No data download or API key needed.** The trained model and a 25 MB demo database are included. You only need Python 3.13.

```bash
git clone https://github.com/pranshupardeshi0626/cfpb-triage-engine.git
cd cfpb-triage-engine
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The app opens at `http://localhost:8501` and starts its FastAPI backend automatically. To use a backend you run yourself, set `API_BASE_URL`. The demo database covers all 3.8 million complaints without complaint text or IDs.

### API

The same features are available as a REST API:

```bash
uvicorn app.api:app --port 8000
```

Open `http://localhost:8000` for interactive documentation, where you can send a test complaint from the browser.

![Interactive API documentation](docs/images/api.png)

| Endpoint | Purpose |
| :--- | :--- |
| `POST /predict` | Classify a complaint |
| `POST /escalate` | Add historical context to an escalated complaint |
| `GET /analytics/overview` | Dashboard figures, optionally for one product |
| `GET /analytics/questions` | List the prepared questions |
| `POST /analytics/query` | Run a prepared question |
| `GET /analytics/products` | List the financial products |
| `POST /ask` | Ask the AI assistant a question |
| `POST /ask/explain` | Describe the last result in words |
| `GET /model/metrics` | Measured test results |
| `GET /health` | Service status |

<details>
<summary>Example <code>/predict</code> request and response</summary>

```json
{"text": "Someone opened a credit card in my name using identity theft and the bank ignored my dispute."}
```

```json
{
  "predicted_product": "Credit card",
  "confidence": 0.9896,
  "needs_review": false,
  "confidence_threshold": 0.7,
  "top_predictions": [
    {"product": "Credit card", "probability": 0.9896},
    {"product": "Checking or savings account", "probability": 0.0068},
    {"product": "Debt collection", "probability": 0.0016}
  ],
  "top_words": [
    {"term": "credit card", "contribution": 1.6098},
    {"term": "card", "contribution": 1.329},
    {"term": "credit", "contribution": 0.6158},
    {"term": "opened credit", "contribution": 0.3448},
    {"term": "card in", "contribution": 0.3265}
  ],
  "regulatory_triggers": ["identity theft"],
  "escalation_eligible": true
}
```

`needs_review` reflects confidence only. `escalation_eligible` is also true when a high-risk term is found.

</details>

### AI Assistant (Optional)

Copy `.env.example` to `.env`, set `LLM_BACKEND=claude`, and add an `ANTHROPIC_API_KEY`. An **Ask AI** page then appears in the app, or run `python -m agent.cli` in a terminal. API usage is billed to your account.

### Tests

```bash
pytest
ruff check . && ruff format --check .
```

Tests use a fake AI client, so they need no API key and cost nothing.

<details>
<summary>Rebuild everything from the original data</summary>

Download monthly CSV exports from the [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/) into `data/raw/`, then run:

```bash
python scripts/run_pipeline.py    # clean, split, train, calibrate, evaluate on validation data
python scripts/build_db.py        # full analytics database
python scripts/build_demo_db.py   # small demo database without complaint text or IDs
```

</details>

## Data

The source is the public CFPB Consumer Complaint Database, March–August 2026: 3,813,148 complaints. Only 2.3% include a published narrative, which leaves 78,250 usable texts after removing duplicates and very short entries.

| Split | Period | Complaints |
| :--- | :--- | ---: |
| Training | March–May 2026 | 53,939 |
| Validation | June 2026 | 15,100 |
| Test | July 2026 | 9,210 |

Fields that would leak the outcome, such as the company's response, are excluded from the model. On the validation set the model scores 81.3%, against 25.2% for always guessing the most common product. Macro-F1 on the test set is 0.750.

## Limitations

- **Rare products are harder.** On validation data, F1 is 0.47 for both prepaid cards and debt or credit management.
- **Some products overlap.** The most common confusion is between bank accounts and money transfers.
- **Narratives are opt-in,** so the training texts may not represent all complaints.
- **AI answer quality has not been benchmarked.** The guardrails and tool loop are tested with a fake client, not scored on live answers.
- **The API has no authentication** and is meant for local use.

## Roadmap

- Fine-tune a transformer on the full training set and compare it fairly on a GPU ([notes](experiments/transformer.md))
- Build an evaluation set for the AI assistant
- Route by issue within each product, not only by product

## Project Structure

```text
src/        Data preparation, training, calibration, prediction
agent/      Claude agent, SQL guard, answer cache
app/        FastAPI backend and Streamlit frontend
scripts/    Training pipeline, database builds, final evaluation
tests/      Automated tests
reports/    Metrics, confusion matrices, calibration plots
archive/    Earlier exploratory work, not used by the app
```

More detail: [test confusion matrix](reports/test_confusion_matrix.png) · [calibration curve](reports/reliability_curve.png) · [coverage vs. accuracy](reports/coverage_vs_accuracy.png) · [test evaluation log](reports/test_eval_audit.log)

## License

Released under the [MIT License](LICENSE). Complaint data is published by the [CFPB](https://www.consumerfinance.gov/data-research/consumer-complaints/); this project is not affiliated with it.
