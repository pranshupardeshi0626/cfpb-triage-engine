# CFPB Complaint Triage Engine

[![CI](https://github.com/pranshupardeshi0626/cfpb-triage-engine/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pranshupardeshi0626/cfpb-triage-engine/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Financial companies receive large volumes of written complaints, and each one has to reach the right team. This project reads a complaint, predicts which of 11 financial products it concerns, and **sends it to a person when the model is not confident enough**. It also includes an analytics dashboard over 3.8 million public complaints and an optional AI assistant that answers questions about them.

![Analytics dashboard](docs/images/overview.png)

## Results

Measured on 9,210 complaints from July 2026, a later month than any used for training or tuning:

| | |
| :--- | ---: |
| Complaints routed automatically | **73%** |
| Accuracy on those complaints | **90.3%** |
| Accuracy if every complaint were routed automatically | 81.6% |
| Macro-F1 across 11 products | 0.750 |
| Calibration error (ECE) | 0.034 |

The other 27% go to human review. For comparison, always guessing the most common product scores 25.2% on the June validation set, where the model scores 81.3%.

## What It Does

- **Classifies** complaint text and shows its confidence, the closest alternatives, and the words that drove the prediction.
- **Escalates** low-confidence predictions, and flags high-risk terms such as "identity theft" or "attorney" even when confidence is high.
- **Analyzes** volumes, trends, companies, states, and late responses in an interactive dashboard.
- **Answers plain-English questions** through an optional Claude-powered agent that writes SQL but can never retrieve individual complaint records.

![Complaint classification](docs/images/classify.png)

## Architecture

```mermaid
flowchart LR
    CSV["CFPB exports<br/>3.8M complaints"] --> PIPE["Clean, deduplicate,<br/>split by date"]
    PIPE --> MODEL["TF-IDF + logistic regression<br/>+ calibration"]
    CSV --> DB[("DuckDB<br/>read-only")]
    MODEL --> SVC["Shared service layer"]
    DB --> SVC
    SVC --> UI["Streamlit app"]
    SVC --> API["FastAPI"]
    DB --> GUARD["SQL guard<br/>aggregates only"]
    GUARD <--> AGENT["Claude agent<br/>(optional)"]
    AGENT --> UI
    AGENT --> API
```

| Area | Tools |
| :--- | :--- |
| Machine learning | scikit-learn, pandas, NumPy |
| Data | DuckDB, Parquet, SQLite (answer cache) |
| Application | FastAPI, Streamlit, Altair |
| AI agent | Claude API with tool use |
| Quality | pytest (84 tests), Ruff, GitHub Actions, Docker |

## Engineering Decisions

**Split by date, not at random.** The model trains on March–May, is tuned on June, and is tested on July. A random split would let it learn from wording that only appears later, which overstates real-world accuracy.

**Calibrated confidence.** A 0.70 routing threshold only means something if the confidence score is trustworthy. Temperature scaling cut calibration error on validation data from 0.098 to 0.032.

**A simple model, on purpose.** TF-IDF with logistic regression trains on all 53,939 complaints on a CPU and explains each prediction word by word. A transformer is the natural next comparison, but needs a GPU to be tested fairly ([notes](experiments/transformer.md)).

**The AI never sees raw records.** Prompt instructions alone are not a security control, so [`agent/sql_guard.py`](agent/sql_guard.py) inspects DuckDB's parsed query and execution plan. It rejects row-level results and any query that returns complaint text, even when a column is renamed or hidden in a subquery. The database is also read-only, with external file access disabled.

**AI cost is controlled.** Repeated questions are answered from a local cache at no cost. When the data changes, saved SQL is rerun where that is safe instead of calling the AI again. Session and hourly limits cap usage, and the AI is off by default.

## Run It Locally

The trained model and a 25 MB demo database are included, so no data download or API key is needed. Use Python 3.13.

```bash
git clone https://github.com/pranshupardeshi0626/cfpb-triage-engine.git
cd cfpb-triage-engine
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The app opens at `http://localhost:8501`. The demo database covers all 3.8 million complaints without complaint text or IDs.

### API

```bash
uvicorn app.api:app --port 8000
```

Interactive documentation is at `http://localhost:8000/docs`.

| Endpoint | Purpose |
| :--- | :--- |
| `POST /predict` | Classify a complaint |
| `POST /escalate` | Add historical context to an escalated complaint |
| `GET /analytics/overview` | Dashboard figures, optionally for one product |
| `GET /analytics/questions` | List the prepared questions |
| `POST /analytics/query` | Run a prepared question |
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

Fields that would leak the outcome, such as the company's response, are excluded from the model.

## Limitations

- **Rare products are harder.** On validation data, F1 is 0.47 for both prepaid cards and debt or credit management.
- **Some products overlap.** The most common confusion is between bank accounts and money transfers.
- **Narratives are opt-in,** so the training texts may not represent all complaints.
- **AI answer quality has not been benchmarked.** The guardrails and tool loop are tested with a fake client, not scored on live answers.
- **The API has no authentication** and is meant for local use.

**Next steps:** fine-tune a transformer on the full training set, build an evaluation set for the AI assistant, and add issue-level routing within each product.

## Project Structure

```text
src/        Data preparation, training, calibration, prediction
agent/      Claude agent, SQL guard, answer cache
app/        FastAPI service, Streamlit app, shared services
scripts/    Training pipeline, database builds, final evaluation
tests/      Automated tests
reports/    Metrics, confusion matrices, calibration plots
archive/    Earlier exploratory work, not used by the app
```

More detail: [test confusion matrix](reports/test_confusion_matrix.png) · [calibration curve](reports/reliability_curve.png) · [coverage vs. accuracy](reports/coverage_vs_accuracy.png) · [test evaluation log](reports/test_eval_audit.log)

## License

[MIT](LICENSE)
