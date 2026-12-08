# CFPB Triage Engine (`cfpb-triage-engine`)

A leakage-free NLP complaint classification, calibration, and human-review routing engine that reads a consumer's complaint narrative, predicts which of **11 CFPB financial product categories** it belongs to, calibrates prediction confidence, and routes low-confidence complaints to a **human-review queue**.

---

## 1. Problem & Users
Financial institutions and consumer operations teams receive thousands of written complaints across credit cards, debt collection, checking accounts, mortgages, student loans, and money transfers. Manual triage is slow and error-prone.
- **Primary users**: Complaint intake operations, product specialist queues, and ML/data teams monitoring complaint mix shifts.
- **Goal**: Fast, calibrated first-pass routing (`< 25 ms` API p95 latency) that automates clear cases at `> 90%` accuracy while escalating ambiguous or sensitive cases (`confidence < 0.70`) to human reviewers.

---

## 2. System Architecture

```mermaid
flowchart LR
    A["CFPB Exports (.csv / .zip)"] --> B["load.py & clean.py<br/>Strip leakage cols, normalize<br/>redactions, chronological dedup"]
    B --> C["split.py & validate.py<br/>Time split: Mar-May / Jun / Jul<br/>Zero cross-split duplicates"]
    C --> D["train_baseline.py<br/>TF-IDF (1-2g) + Balanced LogReg<br/>MLflow Tracking"]
    C --> E["train_transformer.py<br/>Configurable HF Transformer<br/>(Optional CPU/GPU)"]
    D --> F["analyze_val_phase4.py<br/>Temperature Scaling (T=0.7226)<br/>Review Threshold (0.70)"]
    F --> G["evaluate_test.py<br/>Guarded 1-time Test Eval<br/>(--confirm-final-test)"]
    F --> H["FastAPI Service (app.py)<br/>POST /predict + GET /health<br/>PII-safe metadata logging"]
    H -->|"confidence >= 0.70"| I["Auto-Route (~90.3% Test Acc)"]
    H -->|"confidence < 0.70"| J["Human Review Queue (~26.7%)"]
    H --> K["monitoring/drift.py<br/>PSI & OOV Token Monitor"]
    K -->|"PSI >= 0.25 or<br/>Review Rate Delta >= 5%"| L["Trigger Retraining Review"]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full module map and retraining thresholds, and [docs/DECISIONS.md](docs/DECISIONS.md) for engineering rationale.

---

## 3. Data & Limits
- **Source**: CFPB Consumer Complaint Database (`CCDB_Export_16_March_2026.csv` through `CCDB_Export_21_August_2026.csv`, **3,813,148** raw rows). See [docs/DATA_CARD.md](docs/DATA_CARD.md).
- **Narrative availability & publication lag**: Only **87,043** rows (`2.28%`) contain a consumer narrative. August 2026 had **1** published narrative due to CFPB opt-in/redaction lag, so time-based splits were anchored to **March–July 2026** (processed hash `073e4509dd1b`):
  - **Train (`2026-03-01` to `2026-05-31`)**: **53,984** deduplicated narratives
  - **Validation (`2026-06-01` to `2026-06-30`)**: **15,114** deduplicated narratives
  - **Test (`2026-07-01` to `2026-07-31`, latest `07-29`)**: **9,213** deduplicated narratives
- **Anti-leakage & deduplication**: Strips `Company`, `Company public response`, `Company response to consumer`, `Timely response?`, and `Date sent to company`; chronologically deduplicates IDs and normalized cleaned narratives (`-8,727` template duplicates removed).
- **Dataset limits**: U.S.-only, English-only, and not a statistical sample of all consumers (~1.5%–3.5% opt-in narrative rate). Never use predictions to judge complaint validity or whether fraud occurred ([docs/MODEL_CARD.md](docs/MODEL_CARD.md)).

---

## 4. How to Run

```bash
# 1. Configure environment (point RAW_DATA_DIR to your CFPB CSV/ZIP folder)
cp .env.example .env
make setup

# 2. Prepare & strictly validate time-based splits
make data

# 3. Train baselines (Majority + TF-IDF & Balanced LogReg) & random-split ablation
make train-baseline

# 4. Run Phase 4 calibration, review-queue threshold tuning, & 50-mistake export
PYTHONPATH=src python scripts/analyze_val_phase4.py --config configs/config.yaml

# 5. Evaluate ONCE on the locked test split (requires explicit guard flag)
make eval-test

# 6. Run drift check, latency benchmark, FastAPI server, lint, and tests
PYTHONPATH=src python scripts/check_drift.py --config configs/config.yaml
PYTHONPATH=src python scripts/benchmark_latency.py --config configs/config.yaml --n-samples 500
make serve
make ui
make lint
make test
```

*(Optional GPU/CPU transformer comparison: `make train-transformer`.)*

---

## 5. Results (All Numbers Traced to Logged Runs)

### Model Comparison on Validation (`June 2026`, `n = 15,114`)
*(Produced by `scripts/train_baseline.py` [run `1ad83ac568194d4a821148d18adf55ba`] and `scripts/train_transformer.py` [run `b2e289359fb14c82baf3c9af040dad4b`])*

| Model | Accuracy | Macro-F1 | Weighted-F1 | Train Time | Latency (p50 / p95) | Est. Cost / 1k |
|---|---:|---:|---:|---:|---:|---:|
| Majority Class (`DummyClassifier`) | 0.2523 | 0.0366 | 0.1016 | 0.88 s | — | \$0.00 |
| **TF-IDF (1–2g) + LogReg (`balanced`)** | **0.8136** | **0.7377** | **0.8174** | **394.14 s** | **1.26 ms / 2.82 ms** | **~\$0.00002** |
| Transformer (`TinyBERT_General_4L_312D`, CPU subset `2,558` rows) | 0.4052 | 0.1554 | 0.3175 | 611.89 s | 30.29 ms / 42.98 ms | ~\$0.00042 |

### Final Locked Test Evaluation (`July 2026`, `n = 9,213`)
*(Produced once by `scripts/evaluate_test.py --confirm-final-test`, logged in `reports/test_eval_audit.log`)*

| Metric | Validation (Jun 2026) | Locked Test (Jul 2026) | Delta |
|---|---:|---:|---:|
| **Accuracy** | 0.8136 | **0.8149** | +0.0014 |
| **Macro-F1** | 0.7377 | **0.7496** | +0.0119 |
| **Weighted-F1** | 0.8174 | **0.8176** | +0.0002 |
| **Calibrated ECE** ($T=0.7226$) | 0.0336 | **0.0320** | -0.0016 |
| **Auto-Routed Coverage** ($\ge 0.70$) | 72.96% | **73.32%** (6,755 / 9,213) | +0.36 pp |
| **Human Review Share** ($< 0.70$) | 27.04% | **26.68%** (2,458 / 9,213) | -0.36 pp |
| **Auto-Routed Accuracy** | 90.57% | **90.33%** | -0.24 pp |
| **Auto-Routed Macro-F1** | 0.8459 | **0.8538** | +0.0079 |

### End-to-End Serving Latency (`n = 500` Validation Complaints)
*(Produced by `scripts/benchmark_latency.py`)*
- **`ComplaintPredictor.predict()`**: **2.02 ms** median, **4.32 ms** p95 (**448.5 req/s**)
- **FastAPI `POST /predict` (`TestClient`)**: **12.60 ms** median, **20.89 ms** p95 (**75.1 req/s**)

---

## 6. Key Ablations
1. **Time-Based Split vs. Random Split** (`scripts/train_baseline.py`): Evaluating TF-IDF + LogReg on a random split of the March–June pool inflated Macro-F1 from **0.7377** to **0.7532** (**+1.55 points**) and Accuracy from **0.8136** to **0.8224**, proving random splits leak temporal product-mix and wording trends.
2. **Temperature Scaling Calibration** (`scripts/analyze_val_phase4.py`): 5-fold OOF Temperature Scaling ($T=0.7226$) reduced Validation ECE by **66%** (`0.0998 -> 0.0336`) and NLL (`0.6586 -> 0.6112`) without changing argmax accuracy.
3. **Confidence Threshold Trade-Off** (`reports/phase4_coverage_vs_accuracy.csv`): Raising the auto-route threshold from `0.50` (`88.23%` coverage / `86.16%` accuracy) to **`0.70`** (`72.96%` coverage / **`90.57%` accuracy**) suppresses low-confidence mistakes cleanly.
4. **Drift Monitoring (`scripts/check_drift.py`)**: Comparing June Validation vs. July Test shows low drift (`predicted_class_psi = 0.0042`, `text_length_psi = 0.0019`, `OOV = 0.79%`, `review_rate = 26.68% vs 27.07%`, `retrain_alert = False`).

---

## 7. Error Analysis Summary
From 50 sampled June validation mistakes in [reports/error_analysis.md](reports/error_analysis.md):
- **29 / 50 (58%)** had calibrated confidence `< 0.70` and were **caught by the human-review queue**.
- **Overlapping categories (~60%)**: Fintech super-apps (`Checking` <-> `Money transfer...` on Cash App/PayPal/Chime), FCRA collection disputes (`Debt collection` -> `Credit reporting`), and collections on underlying loans.
- **Consumer label noise (~14%)**, **ambiguous short narratives (~12%)**, **heavy `<REDACTED>` masking (~8%)**, and **rare-class boundaries (`Prepaid card`, `Debt or credit management`, ~6%)**.

---

## 8. Limitations & Next Steps
- **Limitations**: Bag-of-words TF-IDF cannot disambiguate multi-product narratives (e.g., Cash App debit vs P2P transfer) as well as a full-context transformer trained on GPU; rare classes (`Prepaid card` `0.50`, `Debt or credit management` `0.50` Test F1) remain harder; fraud/scam-issue complaints see `33.42%` human-review escalation on Test.
- **Next Steps**:
  1. Fine-tune `distilbert-base-uncased` (or `roberta-base`) at `max_length=512` on all 53,984 training rows when a CUDA GPU is available (`make train-transformer`).
  2. Add hierarchical secondary prediction (`Product` -> `Issue`) using the `issue` column already preserved in processed Parquet splits.
  3. Build an analyst feedback loop from the `< 0.70` human-review queue for quarterly retraining.
