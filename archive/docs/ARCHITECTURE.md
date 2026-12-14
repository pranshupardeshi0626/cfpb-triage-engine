# System Architecture (`ARCHITECTURE.md`)

## End-to-End Pipeline & Serving Loop

```mermaid
flowchart LR
    A["CFPB Exports (.csv / .zip)"] --> B["load.py & clean.py<br/>Strip leakage cols, normalize<br/>redactions, chronological dedup"]
    B --> C["split.py & validate.py<br/>Time split: Mar-May / Jun / Jul<br/>Zero cross-split duplicates"]
    C --> D["train_baseline.py<br/>TF-IDF (1-2g) + Balanced LogReg<br/>MLflow Tracking"]
    C --> E["train_transformer.py<br/>Configurable HF Transformer<br/>(Optional CPU/GPU)"]
    D --> F["analyze_val_phase4.py<br/>Temperature Scaling (T=0.7226)<br/>Review Threshold (0.70)"]
    F --> G["evaluate_test.py<br/>Guarded 1-time Test Eval<br/>(--confirm-final-test)"]
    F --> H["FastAPI Service (app.py)<br/>POST /predict + GET /health<br/>PII-safe metadata logging"]
    H -->|"confidence >= 0.70"| I["Auto-Route to Product Team<br/>(~90.3% Test Accuracy)"]
    H -->|"confidence < 0.70"| J["Human Review Queue<br/>(~26.7% of Traffic)"]
    H --> K["monitoring/drift.py<br/>PSI & OOV Token Monitor"]
    K -->|"PSI >= 0.25 or<br/>Review Rate Delta >= 5%"| L["Trigger Retraining Review"]
```

## Module Map
- **`src/complaints/config.py`**: Loads `configs/config.yaml` and `.env` overrides (`RAW_DATA_DIR`, `MLFLOW_TRACKING_URI`).
- **`src/complaints/features/text.py`**: Shared text normalization (`clean_narrative`) and PII scrubbing (`mask_pii`) used identically in offline training and online serving.
- **`src/complaints/data/`**: Ingestion (`load.py`), anti-leakage cleaning & dedup (`clean.py`), time-based splitting (`split.py`), and schema/leakage validation (`validate.py`).
- **`src/complaints/models/`**: Majority & TF-IDF+LogReg baselines (`baseline.py`), configurable PyTorch/HuggingFace fine-tuner (`transformer.py`), and production predictor (`predict.py`).
- **`src/complaints/evaluation/`**: Metrics & confusion matrices (`metrics.py`), 1-parameter Temperature Scaling (`calibration.py`), coverage-vs-accuracy & fraud precision-recall (`review_queue.py`), and 50-mistake sampler (`error_analysis.py`).
- **`src/complaints/serving/`**: FastAPI endpoints (`app.py`) and Pydantic v2 validation (`schemas.py`).
- **`src/complaints/monitoring/drift.py`**: Computes Population Stability Index (PSI) on predicted classes & narrative lengths, plus TF-IDF vocabulary OOV rate and review-queue rate drift.

## Retraining Trigger Policy in Production
| Signal | Green (Healthy) | Amber (Watch) | Red (Trigger Retraining Review) |
|---|---|---|---|
| **Predicted-Class PSI** | `< 0.10` | `0.10` – `0.25` | `>= 0.25` |
| **Text-Length PSI** | `< 0.10` | `0.10` – `0.25` | `>= 0.25` |
| **Human-Review Rate Shift** | `< 2 pp` vs baseline | `2–5 pp` | `>= 5 pp` |
| **OOV Token Rate Jump** | `< +2 pp` vs baseline | `+2–5 pp` | `>= +5 pp` (new product/slang emergence) |

When any Red trigger fires (or quarterly on schedule), an analyst audits a stratified sample from the human-review queue, confirms whether label taxonomy or product mix shifted, and re-runs `make data && make train-baseline` with updated labeled months.
