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
<!-- BEGIN AUTO-GENERATED: MODEL_CARD_PERF -->
| Split | Rows | Accuracy | Macro-F1 | Weighted-F1 | Calibrated ECE | Auto-Coverage ($\ge 0.70$) | Auto-Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation (Jun 2026) | 15,100 | 0.8128 | 0.7369 | 0.8167 | 0.0336 | 72.96% | 90.57% |
| **Test (Jul 2026)** | **9,213** | **0.8149** | **0.7496** | **0.8176** | **0.0320** | **73.32%** | **90.33%** |

- **Latency (`ComplaintPredictor.predict()`)**: `2.02 ms` median / `4.32 ms` p95 (`448.5 req/s`); FastAPI `TestClient` `12.60 ms` median / `20.89 ms` p95.
- **Fraud/Scam-issue subset on Test** (`398` rows): `0.7312` accuracy, with `33.42%` routed to human review.
<!-- END AUTO-GENERATED: MODEL_CARD_PERF -->

- **Weekly stability in July Test**: Accuracy held steady across weeks (`0.8107`–`0.8416`), with Week 5 (`2026-07-27/2026-08-02`, n=442 through `07-29`) dropping in Macro-F1 (`0.6442`) due to small-sample variance in rare classes.

### Per-Class Locked Test Metrics (`July 2026`)
<!-- BEGIN AUTO-GENERATED: MODEL_CARD_PER_CLASS -->
| Product | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Debt collection | 0.9301 | 0.8456 | 0.8859 | 2,157 |
| Checking or savings account | 0.8044 | 0.7785 | 0.7913 | 2,023 |
| Credit card | 0.8481 | 0.8397 | 0.8439 | 1,809 |
| Money transfer, virtual currency, or money service | 0.6404 | 0.7407 | 0.6869 | 779 |
| Mortgage | 0.9303 | 0.9354 | 0.9329 | 728 |
| Vehicle loan or lease | 0.8496 | 0.8546 | 0.8521 | 509 |
| Payday loan, title loan, personal loan, or advance loan | 0.6448 | 0.7020 | 0.6722 | 406 |
| Student loan | 0.9220 | 0.8774 | 0.8992 | 310 |
| Credit reporting or other personal consumer reports | 0.5604 | 0.8689 | 0.6814 | 267 |
| Prepaid card | 0.5077 | 0.4925 | 0.5000 | 134 |
| Debt or credit management | 0.5455 | 0.4615 | 0.5000 | 91 |
<!-- END AUTO-GENERATED: MODEL_CARD_PER_CLASS -->

## 6. Failure Modes, Slice Disparities & Fairness-Style Limitations
1. **Multi-product fintech overlap**: Apps offering both checking/debit and P2P transfers (Cash App, PayPal, Chime, Current) blur `Checking or savings account` (`F1=0.7913`) and `Money transfer, virtual currency, or money service` (`F1=0.6869`).
2. **FCRA collection disputes**: Debt collection complaints disputing credit-bureau reporting frequently trigger `Credit reporting or other personal consumer reports` (`precision=0.5604`, `recall=0.8689` on Test).
3. **Minority-class boundary & volume disparity**: Rare categories receive substantially lower F1 than high-volume queues—`Prepaid card` (`F1=0.4764` Val / `0.5000` Test, support `134`) and `Debt or credit management` (`F1=0.4603` Val / `0.5000` Test, support `91`) vs. `Mortgage` (`0.9382` Val / `0.9329` Test)—and trigger nearly 3–4× higher human-review escalation (`45.70%` / `38.46%` vs. `11.99%` on Val).
4. **Narrative-length disparity**: Consumers writing concise narratives (`<100` words, `23.1%` of Val) see lower accuracy (`0.7496`) and Macro-F1 (`0.6834`) with `39.14%` sent to human review, compared with long narratives (`>250` words: `0.8477` accuracy, `0.7531` Macro-F1, `20.87%` review). Automated routing therefore disproportionately favors verbose writers; the review queue mitigates misrouting by escalating short complaints more often.
5. **Fraud / scam-issue subset**: Complaints whose `Issue` mentions fraud, scam, unauthorized activity, or identity theft (`4.48%` of Val) have lower accuracy (`0.7371` Val / `0.7312` Test) and higher escalation (`36.93%` Val / `33.42%` Test).
6. **Redaction-density & publication-lag sensitivity**: Unredacted narratives (`0` `<REDACTED>`/`<DATE>` tokens) score lower (`0.7733` acc / `0.6882` Macro-F1) than heavily redacted ones (`>5` tokens: `0.8320` acc / `0.7561` Macro-F1). Separately, July 2026 shows a publication-lag shift between early and late month (`TVD = 0.1529` vs. `0.022–0.035` in Mar–Jun), over-representing large-bank card/checking complaints late in the month.
7. **Consumer self-labeling noise**: Consumers sometimes mis-select the CFPB `Product` dropdown when submitting complaints.

## 7. Ethical & Governance Safeguards
- **Human-in-the-loop**: Predictions below `0.70` calibrated confidence (~26.7% of Test volume) are never auto-routed; they go to human analysts.
- **PII protection in serving**: API endpoints mask emails, phone numbers, and long digit strings before any logging, and raw complaint text is not logged by default (`LOG_RAW_TEXT=false`).
- **Auditability**: Final test evaluation requires `--confirm-final-test` and appends every run to `reports/test_eval_audit.log`.
