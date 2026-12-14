# CFPB Consumer Complaint Triage Engine

Compliance & ops analysts receive thousands of consumer complaint narratives per month across 11 financial product lines and must route each case to the right specialist team quickly without silently misrouting ambiguous cases. This service predicts the CFPB **Product** category from cleaned complaint text, calibrates confidence with temperature scaling, auto-routes complaints at or above `0.70` confidence, and sends low-confidence cases (`< 0.70`) to a human-review queue alongside top contributing terms.

## Pipeline

```mermaid
flowchart LR
    A["Raw CFPB CSVs<br/>(3,813,148 rows)"] --> B["Clean Text & Dedup<br/>(78,250 rows)"]
    B --> C["Time Split<br/>Mar-May / Jun / Jul"]
    C --> D["TF-IDF (1-2g) + LogReg<br/>Fit on Train Only"]
    D --> E["Temp Scaling (T=0.7269)<br/>Fit on Val Only"]
    E --> F["Router >= 0.70 Auto<br/>< 0.70 Human Review"]
```

## Data & Chronological Split

- **Source:** U.S. Consumer Financial Protection Bureau (CFPB) Consumer Complaint Database monthly CSV exports (`March–August 2026`). Public government data; raw CSVs live locally in `data/raw/` and are not committed to Git.
- **Narrative availability:** Only **87,043** of **3,813,148** raw rows (**2.28%**) contain an opt-in consumer narrative and product label (`87,043` after ID dedup, `78,258` after exact cleaned-narrative dedup keeping earliest, `78,250` with `>= 5` words; 1 narrative in August lies outside the Mar–Jul window).
- **Text cleaning:** Lowercase, remove privacy redaction runs via `re.sub(r"x{2,}", " ", text)`, collapse whitespace, keep `>= 5` words, and drop 5 post-intake leakage columns (`Company`, `Company public response`, `Company response to consumer`, `Timely response?`, `Date sent to company`).

| Split | Date Window | Rows | Purpose |
| :--- | :--- | ---: | :--- |
| Train | `2026-03-01` to `2026-05-31` | 53,939 | Fit TF-IDF + balanced Logistic Regression |
| Validation | `2026-06-01` to `2026-06-30` | 15,100 | 5-fold cross-fit temperature scaling, threshold (`0.70`), error analysis |
| Test | `2026-07-01` to `2026-07-31` | 9,210 | Held-out final check (`scripts/eval_test.py --confirm-final-test`) |

## Results

| Model & Split | Accuracy | Macro-F1 | Calibrated ECE | Auto Coverage (`>= 0.70`) | Auto Accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Majority Baseline (`val`, n=15,100) | 0.2516 | 0.0365 | — | — | — |
| TF-IDF + LogReg (`val`, n=15,100) | 0.8128 | 0.7369 | 0.0320 (uncal 0.0976) | 73.05% | 90.41% |
| TF-IDF + LogReg (`test`, n=9,210) | 0.8156 | 0.7502 | 0.0341 | 73.02% | 90.33% |

> Generated plots: [Validation Confusion Matrix](reports/val_confusion_matrix.png), [Test Confusion Matrix](reports/test_confusion_matrix.png), [Reliability Curve](reports/reliability_curve.png), and [Coverage vs Accuracy](reports/coverage_vs_accuracy.png). Test run audit log: [reports/test_eval_audit.log](reports/test_eval_audit.log). Predicted-class PSI between June validation and July test inputs is **0.0038** (`stable`, labels untouched).

## Key Design Decisions

1. **Chronological split over random split:** Prevents future phrasing and duplicate campaign wording from leaking into training and mirrors real deployment where today's model scores tomorrow's complaints.
2. **TF-IDF (1–2 grams) + balanced Logistic Regression over CPU transformer:** Trains on all `53,939` rows in seconds on CPU with transparent n-gram weights (`top_words` per prediction), whereas CPU-constrained transformer subsets (`experiments/transformer.md`) underfit and add serving latency.
3. **Temperature scaling (`T=0.7269`) + `0.70` confidence threshold:** Cross-fitted on June validation logits to cut ECE from `0.0976` to `0.0320`, enabling a reliable operating point (`73.05%` auto-routed at `90.41%` accuracy vs `81.28%` unthresholded accuracy).

## Error Analysis (June Validation, `n=15,100`)

The largest off-diagonal confusions reflect real overlap in consumer banking products:
- `Checking or savings account` -> `Money transfer, virtual currency, or money service`: **417** rows (reverse direction: **247** rows; fintech/P2P app transfers linked to bank accounts).
- `Debt collection` -> `Credit reporting or other personal consumer reports`: **224** rows (collections appearing on credit reports).
- `Credit card` -> `Checking or savings account`: **180** rows (reverse direction: **144** rows; debit/credit autopay disputes).

Rare classes have the lowest F1 on validation: `Prepaid card` (**0.4717**, support `221`) and `Debt or credit management` (**0.4739**, support `143`).

## Limitations & Next Steps

- **Limitations:** Trained only on U.S. English CFPB narratives (`2.28%` opt-in rate); weak recall/F1 on minority classes (`Prepaid card`, `Debt or credit management`); cleaning strips `x{2,}` tokens only so leftover punctuation like `/ /2026` or `{$350.00}` remains in cleaned text.
- **Next steps:** Fine-tune a transformer (`distilbert-base-uncased` / `roberta-base`) on all `53,939` rows when GPU hardware is available, and add secondary `Issue`-level sub-routing per predicted product.

## Quickstart (5 Commands)

Trained model artifacts (`models/*.joblib`, `models/temperature_scaler.json`, `models/model_manifest.json`) are not committed to Git—either run the training command below locally (with CFPB exports in `data/raw/`) or download a packaged model artifact if published under GitHub Releases.

```bash
pip install -r requirements.txt
python scripts/run_pipeline.py
pytest -q && ruff check src app scripts tests experiments
uvicorn app.api:app --host 127.0.0.1 --port 8000
streamlit run app/streamlit_app.py
```

Legacy exploratory scripts from the initial repository remain untouched in `archive/` and are not imported anywhere in the active package. See [docs/INTERVIEW_NOTES.md](docs/INTERVIEW_NOTES.md) for concise interview Q&A.
