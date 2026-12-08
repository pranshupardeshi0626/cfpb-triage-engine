# Model Card: CFPB Triage Engine (`cfpb-triage-engine`)

## 1. Model Overview
- **Model Type**: TF-IDF (1–2 grams, `max_features=100,000`, `min_df=3`, `sublinear_tf=True`) + Multinomial Logistic Regression (`C=2.0`, `class_weight="balanced"`) + 1-parameter Temperature Scaling ($T = 0.7226$).
- **Task**: Multi-class text classification predicting CFPB `Product` (11 classes) solely from the consumer's complaint narrative (`text`), paired with a confidence-gated human-review queue (`confidence < 0.70`).
- **Artifacts**: `models/baseline_tfidf_logreg.joblib` + `models/temperature_scaler.json`.
- **Dataset Hash**: `073e4509dd1b` (Train: Mar–May 2026, `53,984` rows; Val: Jun 2026, `15,114` rows; Test: Jul 2026, `9,213` rows).

## 2. Intended Use & Users
- **Intended Use**: First-pass intake triage and queue routing inside a financial institution or consumer support operations center—directing incoming written complaints to the right product specialist team faster, while escalating low-confidence complaints (`< 0.70`) to human triage.
- **Intended Users**: Customer operations teams, complaint-handling workflows, and ML/data teams monitoring intake volume shifts.

## 3. Out-of-Scope & Prohibited Uses
- **NEVER use to decide whether a complaint is valid, truthful, or legally actionable.**
- **NEVER use to determine whether fraud, identity theft, or a regulatory violation actually occurred.**
- **NEVER use for credit underwriting, pricing, account closure, or automated adverse decisions against consumers.**
- **Not suitable for non-English narratives or non-U.S. financial products** without retraining on representative local data.

## 4. Data & Preprocessing Limitations
- **Selection bias**: Only ~1.5%–3.5% of CFPB complaints have published narratives (requires consumer consent and CFPB redaction processing). The dataset is not a statistically representative sample of all consumers.
- **Publication lag**: Later months exhibit lower narrative publication rates (July ends at `2026-07-29`, and August 2026 had only 1 narrative row, causing us to anchor Test to July 2026).
- **Redaction artifacts**: 87.1% of narratives contain `XXXX`/`XX` redactions normalized to `<REDACTED>` and `<DATE>`, which occasionally mask the financial product name.
- **Zero-leakage constraint**: Post-intake fields (`Company`, `Company response to consumer`, `Timely response?`, `Date sent to company`) are strictly excluded.

## 5. Quantitative Performance (Validation vs. Locked Test)
| Split | Rows | Accuracy | Macro-F1 | Weighted-F1 | Calibrated ECE | Auto-Coverage ($\ge 0.70$) | Auto-Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation (Jun 2026) | 15,114 | 0.8136 | 0.7377 | 0.8174 | 0.0336 | 72.96% | 90.57% |
| **Test (Jul 2026)** | **9,213** | **0.8149** | **0.7496** | **0.8176** | **0.0320** | **73.32%** | **90.33%** |

- **Latency**: `1.26 ms` median / `2.82 ms` p95 per single complaint on laptop CPU.
- **Weekly stability in July Test**: Accuracy held steady across weeks (`0.8107`–`0.8416`), with Week 5 (`2026-07-27/2026-08-02`, n=442 through `07-29`) dropping in Macro-F1 (`0.6442`) due to small-sample variance in rare classes.
- **Fraud/Scam-issue subset on Test** (`398` rows): `0.7312` accuracy, with `33.42%` automatically routed to human review.

## 6. Failure Modes & Known Biases
1. **Multi-product fintech overlap**: Apps offering both checking/debit and P2P transfers (Cash App, PayPal, Chime, Current) blur `Checking or savings account` (`F1=0.7913`) and `Money transfer, virtual currency, or money service` (`F1=0.6869`).
2. **FCRA collection disputes**: Debt collection complaints disputing credit-bureau reporting frequently trigger `Credit reporting or other personal consumer reports` (`precision=0.5604`, `recall=0.8689` on Test).
3. **Minority-class boundary error**: `Prepaid card` (`F1=0.5000`, support=134) and `Debt or credit management` (`F1=0.5000`, support=91) have fewer training examples and overlap lexically with checking accounts and debt collection.
4. **Consumer self-labeling noise**: Consumers sometimes mis-select the CFPB `Product` dropdown when submitting complaints.

## 7. Ethical & Governance Safeguards
- **Human-in-the-loop**: Predictions below `0.70` calibrated confidence (~26.7% of Test volume) are never auto-routed; they go to human analysts.
- **PII protection in serving**: API endpoints mask emails, phone numbers, and long digit strings before any logging, and raw complaint text is not logged by default (`LOG_RAW_TEXT=false`).
- **Auditability**: Final test evaluation requires `--confirm-final-test` and appends every run to `reports/test_eval_audit.log`.
