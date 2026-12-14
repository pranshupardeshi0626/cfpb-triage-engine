# Architecture & Modeling Decisions (`DECISIONS.md`)

This document explains *why* key engineering and modeling choices were made so every design choice can be defended clearly in technical interviews.

---

## Phase 1: Data Understanding & Leakage-Free Pipeline

### 1. Time-Based Train / Validation / Test Split (Not Random Split)
- **Decision**: Split strictly by `Date received` rather than random shuffling.
- **Why**: In production, a complaint router trains on historical complaints and predicts on *future* incoming complaints. Financial products, regulatory events, and complaint wording shift over time (for example, `Debt collection` drops from **31.81%** of cleaned narratives in March 2026 to **23.41%** in July 2026). A random split leaks future phrasing and seasonal mix into training and overstates real-world accuracy.

### 2. Chronological Deduplication Across ID and Normalized Text
- **Decision**: Sort chronologically (`date_received`, `complaint_id`), drop duplicate `Complaint ID`s, and drop duplicate whitespace/case-normalized narratives keeping only the earliest row.
- **Why**: Out of 87,043 rows with narratives, **8,727 (~10.0%)** are exact or whitespace/case duplicates (e.g., template dispute letters submitted repeatedly). If the same template appears in March (train) and July (val/test), a model memorizes the template instead of generalizing. Keeping only the earliest occurrence prevents cross-split duplicate leakage.

### 3. Strict Intake-Time Feature Boundary (Zero Leakage Columns)
- **Decision**: Explicitly strip `Company`, `Company public response`, `Company response to consumer`, `Timely response?`, and `Date sent to company` during cleaning, and enforce an automated test (`validate_splits` + `pytest`) that fails if any forbidden column reappears.
- **Why**: At the moment a consumer submits a complaint, the company's future response and timeliness are unknown, and using `Company` would let the model cheat (e.g., predicting `Debt collection` simply from a collection agency's name rather than the consumer's text).

### 4. Consistent CFPB Redaction Normalization (Shared Training/Serving Module)
- **Decision**: Normalize CFPB redaction artifacts (`XX/XX/year>` / `XX/XX/2025` -> `<DATE>`, runs of `XXXX` -> `<REDACTED>`, `{$10000.00}` -> `$10000.00`) in `src/complaints/features/text.py`, reused by both `clean.py` and FastAPI inference.
- **Why**: 87.1% of narratives contain `X{2,}` tokens and 27.8% contain the `year>` redaction artifact. Collapsing repeated `XXXX XXXX XXXX` runs into a single `<REDACTED>` preserves sentence grammar without letting redaction length dominate TF-IDF n-grams or waste transformer context tokens. Sharing one function prevents train-serving skew.

### 5. Sampling Policy: Stratified Train vs. Unstratified Val/Test
- **Decision**: Configure optional stratified sampling for Train (`train_max_rows`), while Validation and Test are NEVER stratified.
- **Why**: Stratifying Validation or Test would distort real-world class priors and invalidate accuracy, weighted-F1, and calibrated confidence thresholds. (Note: In the March–August 2026 dataset, total cleaned deduplicated rows after the 5-word filter are **78,312**—**78,311** across the March–July splits plus **1** August row—so all available rows fit easily on a laptop CPU without downsampling.)

### 6. Persisted Parquet Splits + Data Hash
- **Decision**: Save `train.parquet`, `val.parquet`, and `test.parquet` once and hash them (`compute_splits_hash`) for experiment tracking.
- **Why**: Guarantees identical splits across baseline, transformer, and calibration runs so model comparisons are apples-to-apples.

---

## Phase 2: Baselines & Evaluation Framework

### 7. Majority-Class & TF-IDF (1–2 grams) + Balanced Logistic Regression
- **Decision**: Start with two interpretable baselines: a `DummyClassifier(most_frequent)` floor and a `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` + `LogisticRegression(class_weight="balanced")` model.
- **Why**: In fintech NLP, linear TF-IDF + Logistic Regression is deterministic, easy to debug via top n-gram weights, trains in **~394 s** (`394.14 s` on laptop CPU across 53,984 rows and 100,000 1–2g features), and achieves **~0.74 macro-F1** (`0.7377` on June validation, `0.7496` on July test) with **>81% accuracy**. Using `class_weight="balanced"` prevents minority products (`Debt or credit management`, `Prepaid card`) from being ignored in favor of `Debt collection`.

### 8. Macro-F1 as Primary Model-Selection Metric (Alongside Accuracy & Weighted-F1)
- **Decision**: Track accuracy, macro-F1, weighted-F1, per-class P/R/F1, and row-normalized confusion matrices; prioritize macro-F1 for comparing models.
- **Why**: Accuracy and weighted-F1 are dominated by the top 3 classes (`Debt collection`, `Checking or savings account`, `Credit card` make up ~67% of rows). Macro-F1 treats every financial product team equally so routing quality on smaller queues (`Student loan`, `Prepaid card`, `Mortgage`) cannot silently collapse.

### 9. Time-Based vs. Random-Split Ablation
- **Decision**: Run the identical TF-IDF + Logistic Regression model on a random split of the March–June pool alongside the time-based March–May / June split.
- **Why**: Quantifies how much easier (and overly optimistic) a random split is when monthly product mix and phrasing shift over time.

### 10. Local MLflow Tracking (Git Commit + Data Hash)
- **Decision**: Log parameters, validation metrics, confusion matrix artifacts, git commit SHA, and processed split hash (`compute_splits_hash`) to local `mlruns/`.
- **Why**: Every reported metric can be traced back to an exact code revision, config, and dataset snapshot without external cloud dependencies.

### 10b. Pre-Registered Model Selection Criteria (Rule 3)
Written **before** running Phase 2 tuning and alternative-model experiments:
- **Test-Set Discipline**: All tuning, hyperparameter searches, and model comparisons use **Train (`Mar–May 2026`)** and **Validation (`Jun 2026`, `n=15,114`)** only. The July 2026 test set stays locked.
- **Switching to Another Classical Model**: Replace the baseline `TF-IDF + LogReg` only if a classical candidate achieves at least **+0.0050 (+0.50 pp) higher validation Macro-F1** AND keeps single-complaint **p95 latency <= 10 ms** (`<= 25 ms` API p95) AND provides calibrated probabilities suitable for the human-review queue.
- **Switching to a Transformer Model**: Promote a fine-tuned transformer (`DistilBERT` / `RoBERTa`) over the best classical model only if **all three** hold on full Validation (`n=15,114`):
  1. Validation **Macro-F1 beats the best classical model by at least +0.0200 (+2.0 pp)**,
  2. **1,000-resample bootstrap 95% CIs for Macro-F1 do not overlap**, and
  3. Single-complaint **p95 inference latency stays <= 25 ms** on the target serving hardware (so end-to-end API latency remains interactive and cost-effective).

---

## Phase 3: Transformer Fine-Tuning & Model Comparison

### 11. Configurable Small Transformer (`TinyBERT_General_4L_312D` on CPU, `distilbert-base-uncased` on GPU)
- **Decision**: Keep `transformer.model_name` configurable in `configs/config.yaml`, defaulting to `huawei-noah/TinyBERT_General_4L_312D` (14.5M params) with a stratified CPU training cap (**`2,560`** rows—`2,558` after integer rounding—`3` epochs, `max_length=128`) while automatically unlocking full-dataset training when CUDA GPU is detected.
- **Why**: Direct CPU benchmarking on this laptop showed `distilbert-base-uncased` (67M params) takes `10.49s` per 16-example training step (~4.4 hours for 12k rows × 2 epochs), whereas `TinyBERT_General_4L_312D` takes `1.61s` per training step (~6.5x faster) and `1.30s` per 64-example eval batch (~9.3x faster). Evaluating the best checkpoint on the full 15,114-row June validation split ensures an exact apples-to-apples comparison against TF-IDF + Logistic Regression.

### 12. Final Model Selection: TF-IDF (1–2g) + Balanced Logistic Regression
- **Decision**: Select `TF-IDF (1–2 grams) + LogisticRegression(class_weight="balanced")` as our production candidate over the CPU-constrained `TinyBERT_General_4L_312D` fine-tune.
- **Why**: Evaluated on the full 15,114-row June validation split:
  - **Accuracy / Macro-F1**: TF-IDF + LogReg achieved **0.8135 / 0.7377**, vs **0.4052 / 0.1554** for TinyBERT fine-tuned under the laptop CPU budget (`2,558` rows, `max_length=128`, `3` epochs, `240` gradient steps). TF-IDF leverages all **53,984** training rows and full-document n-grams in 394s, whereas the transformer severely underfit on 2,558 rows in 612s.
  - **Latency & Cost**: TF-IDF + LogReg runs at **1.26 ms** median / **2.82 ms** p95 (~**$0.00002 / 1k** predictions on a small CPU instance), which is **24x faster** than TinyBERT (**30.29 ms** median / **42.98 ms** p95, ~$0.00042 / 1k) without external API latency or per-token inference costs.
  - **Future GPU Upgrade Path**: The configurable transformer pipeline (`src/complaints/models/transformer.py`) automatically trains on all 53,984 rows with `distilbert-base-uncased` unfrozen whenever a CUDA GPU is provisioned.

---

## Phase 4: Calibration, Review Queue & Error Analysis

### 13. Temperature Scaling via 5-Fold OOF Validation
- **Decision**: Calibrate `LogisticRegression` logits using single-parameter Temperature Scaling (`src/complaints/evaluation/calibration.py`), evaluated via 5-fold stratified cross-fitting on validation before fitting the final scalar $T=0.7226$.
- **Why**: `class_weight="balanced"` plus L2 regularization made raw confidence scores slightly under-confident (uncalibrated ECE = **0.0998**, NLL = **0.6586**). Temperature scaling cut ECE by **66%** to **0.0336** (NLL = **0.6112**) without changing argmax accuracy or adding inference latency.

### 14. Confidence Threshold `0.70` for Human-Review Queue
- **Decision**: Route predictions with calibrated confidence `< 0.70` to a human-review queue (`configs/config.yaml`: `review_queue.confidence_threshold: 0.70`).
- **Why**: On June validation, `0.70` achieves **90.57% accuracy** (**0.8459 macro-F1**) on the **72.96%** auto-handled complaints while sending **27.04%** to human reviewers—and intercepts **29/50 (58%)** of sampled errors.

### 15. Cost-Sensitive Precision-Recall View for Fraud/Scam Categories
- **Decision**: Track recall at fixed precision (`0.80`, `0.85`, `0.90`) for fraud-prone products (`Money transfer...`, `Checking or savings account`, `Credit card`) and monitor routing quality on complaints tagged with fraud/scam/unauthorized `Issue` labels (`677` rows in June validation).
- **Why**: Misrouting a live scam or unauthorized-transfer complaint delays fraud intervention. Notably, `Money transfer...` achieves **0.85 precision** only at **0.2733 recall** due to heavy overlap with bank-account transfers, and **36.63%** of fraud/scam-issue complaints automatically fall below `0.70` confidence for human escalation.

---

## Phase 5: Locked Test Evaluation & Audit Governance

### 16. Guarded One-Time Test Evaluation (`--confirm-final-test` + Audit Log)
- **Decision**: Lock the July 2026 test set behind `--confirm-final-test` in `scripts/evaluate_test.py`, log every run to `reports/test_eval_audit.log` (`timestamp`, `git_sha`, `data_hash`, `status`, metrics), and prohibit any hyperparameter, calibration, or threshold tuning on test results.
- **Why**: In regulated fintech/banking ML, touching the holdout test split repeatedly leaks test performance into model selection and invalidates generalization claims. Freezing `temperature=0.7226` and `confidence_threshold=0.70` strictly from June validation yielded unbiased July test generalization (`0.8149` accuracy, `0.7496` macro-F1, `90.33%` auto-routed accuracy).

### 17. Weekly Temporal Stability Checks on Locked Test
- **Decision**: Break down July test accuracy, macro-F1, and human-review share by week (`reports/test_by_week.csv`) instead of reporting only a single monthly aggregate.
- **Why**: Monthly averages can hide sudden late-month degradation or publication-lag shifts. Weekly reporting confirmed steady accuracy (`0.8107`–`0.8416`) across all 5 July periods while transparently flagging small-sample Macro-F1 variance (`0.6442` on `n=442`) in the partial final week (`2026-07-27/2026-08-02`, ending `2026-07-29`).

---

## Phase 6: Serving, Privacy & Engineering

### 18. Training-Serving Parity via `ComplaintPredictor`
- **Decision**: Route `POST /predict` through `src/complaints/models/predict.py`, which calls the exact `clean_narrative()` function used during training and applies the saved `TemperatureScaler` ($T=0.7226$).
- **Why**: Prevents silent accuracy degradation from training-serving skew (e.g., forgetting to normalize `XXXX` or `XX/XX/year>` tokens at inference time).

### 19. Privacy-by-Default Logging & Input Bounds
- **Decision**: Enforce Pydantic validation (`1 <= len(text.strip()) <= 10000`), default `LOG_RAW_TEXT=false` (logging only `request_id`, `chars`, `predicted_product`, `confidence`, `needs_review`, `latency_ms`), and apply `mask_pii()` if preview logging is ever turned on.
- **Why**: Consumer narratives frequently contain account numbers, emails, and phone numbers; production logs must never leak raw customer PII.

### 20. Slim Non-Root Docker Container & Automated CI
- **Decision**: Package inference in a `python:3.12-slim` image running as non-root `appuser` (`Dockerfile`), without PyTorch/Transformers bloat (~150 MB runtime vs >2 GB), and enforce `ruff check`, `ruff format --check`, and `pytest` in `.github/workflows/ci.yml`.
- **Why**: Keeps container startup fast, reduces attack surface, and ensures every push is automatically verified.

---

## Phase 7: Monitoring & Retraining Governance

### 21. Predicted-Class PSI, Word-Length PSI, OOV Rate & Out-of-Sample Review-Rate Baseline
- **Decision**: Monitor four signals via `src/complaints/monitoring/drift.py`: (1) predicted-class Population Stability Index (PSI), (2) narrative word-count PSI, (3) TF-IDF vocabulary out-of-vocabulary (OOV) token rate, and (4) human-review rate (`confidence < 0.70`), baselining the review-rate against held-out Validation (`27.07%`) rather than in-sample Train (`18.39%`).
- **Why**: Predicted-class PSI and OOV rate work immediately in production *without waiting for ground-truth labels*. Crucially, our check revealed that using in-sample Train review rate (`18.39%`) would fire a spurious `+8.68 pp` alert on day 1 of deployment; baselining on held-out Validation (`27.07%`) keeps July Test (`26.68%`) cleanly green (`predicted_class_psi=0.0042` Val->Test, `OOV=0.79%`, `retrain_alert=False`). Any PSI `>= 0.25` or review-rate jump `>= 5 pp` over Validation triggers a retraining audit.
