# Data Card: CFPB Consumer Complaint Database (March–August 2026 Exports)

## 1. Source & Provenance
- **Source**: Consumer Financial Protection Bureau (CFPB) Consumer Complaint Database (`CCDB_Export_16_March_2026.csv` through `CCDB_Export_21_August_2026.csv`).
- **Format Observed**: 6 CSV files (total ~1.28 GB uncompressed, 3,813,148 total rows across 16 columns). Note: the loader (`src/complaints/data/load.py`) supports both `.zip` archives and extracted `.csv` files.
- **License / Terms**: U.S. Government public domain data published by the CFPB (`https://www.consumerfinance.gov/data-research/consumer-complaints/`). Free to use for research and portfolio projects; narratives are published only with consumer consent and after CFPB privacy scrubbing. **Not redistributed in this repository** — fetch directly via `scripts/download_data.py`.

## 2. Raw File Summary & Publication Lag Finding
| File | Total Rows | Date Received Range | Rows With Narrative | Narrative % |
|---|---:|---|---:|---:|
| `CCDB_Export_16_March_2026.csv` | 614,945 | 2026-03-01 to 2026-03-31 | 21,640 | 3.52% |
| `CCDB_Export_17_April_2026.csv` | 618,293 | 2026-04-01 to 2026-04-30 | 21,052 | 3.40% |
| `CCDB_Export_18_May_2026.csv` | 619,940 | 2026-05-01 to 2026-05-31 | 17,528 | 2.83% |
| `CCDB_Export_19_June_2026.csv` | 620,794 | 2026-06-01 to 2026-06-30 | 16,820 | 2.71% |
| `CCDB_Export_20_July_2026.csv` | 672,036 | 2026-07-01 to 2026-07-31 | 10,002 | 1.49% |
| `CCDB_Export_21_August_2026.csv` | 667,140 | 2026-08-01 to 2026-08-31 | 1 | 0.0001% |
| **Total** | **3,813,148** | **2026-03-01 to 2026-08-31** | **87,043** | **2.28%** |

**Important Finding (August 2026 Publication Lag)**:
Although `CCDB_Export_21_August_2026.csv` covers the full calendar month (`2026-08-01` to `2026-08-31`, 667,140 rows), **only 1 row** contains a published `Consumer complaint narrative` (received `2026-08-11`, `Credit reporting or other personal consumer reports`). CFPB only publishes narratives after consumer opt-in and company review/redaction processing, creating a multi-week publication lag (visible even in July's lower 1.49% rate vs 3.52% in March).

## 3. Schema & Intake-Time Feature Boundary
Raw columns (16): `Date received`, `Product`, `Sub-product`, `Issue`, `Sub-issue`, `Consumer complaint narrative`, `Company public response`, `Company`, `State`, `ZIP code`, `Tags`, `Submitted via`, `Date sent to company`, `Company response to consumer`, `Timely response?`, `Complaint ID`.

To prevent **data leakage**, the model uses **only** `Consumer complaint narrative` (cleaned to `text`) to predict `Product`. The following post-intake or identity-leaking columns are strictly stripped during `clean.py` and verified absent by `validate.py`:
- `Company`
- `Company public response`
- `Company response to consumer`
- `Timely response?`
- `Date sent to company`

## 4. Cleaning & Deduplication Funnel
1. Raw rows across all 6 files: **3,813,148**
2. Non-empty `Consumer complaint narrative` & `Product`: **87,043**
3. Valid `Date received`: **87,043**
4. Unique `Complaint ID`s: **87,043** (0 duplicate IDs)
5. Deduplicated on normalized cleaned text (chronologically sorted, keeping earliest): **78,316** (-8,727 template/repeat narratives removed, ~10.0%)
6. Minimum length filter (`>= 5` words): **78,312**

## 5. Redaction & Text Characteristics
- **CFPB redaction tokens** appear in **87.1%** of narratives (`XXXX` / `XX`), alongside redacted dates (`XX/XX/year>`, `XX/XX/2025` in **30.2%**; stray `year>` in **27.8%**) and braced currency amounts (`{$10000.00}` in **46.4%**).
- `src/complaints/features/text.py` normalizes these deterministically (`<DATE>`, `<REDACTED>`, `$10000.00`) in both training and serving.
- **Narrative word counts** (pre-cleaning): median = 191 words, mean = 242.3 words, 5th percentile = 32, 95th percentile = 616, max = 5,347.

## 6. Monthly Product Mix (Cleaned Deduplicated Counts & Share)
- `Debt collection` is the largest class overall (21,621 rows), but its share shifts monotonically downward from **31.81%** in March 2026 to **23.41%** in July 2026.
- Meanwhile `Checking or savings account` grows from **18.04%** (March) to **21.96%** (July), and `Credit card` grows from **17.54%** to **19.64%**.
- See `reports/phase1_monthly_product_counts.csv` and `reports/phase1_monthly_product_share_pct.csv` for full tables.

## 7. Known Limitations & Ethical Notes
- **Not a random sample of all consumers**: Only consumers who know about the CFPB, submit a complaint, *and* opt in to narrative publication appear here (~1.5%–3.5% of raw complaints).
- **Geography & language**: U.S. consumers and U.S.-regulated financial products; English-language narratives only.
- **No ground-truth validity judgment**: A CFPB complaint reflects the consumer's allegation, not a legal determination that fraud or a violation occurred. The classifier routes complaints by product category—it must never be used to adjudicate complaint validity.
- **Label overlap & noise**: Consumers sometimes mis-select `Product` (e.g., filing a credit-card debt collection dispute under `Credit card` vs `Debt collection` vs `Credit reporting...`).

## 8. Approved Time-Based Splits (Processed Hash `073e4509dd1b`)
Because August 2026 contains only 1 published narrative, splits were anchored to March–July 2026 across all 11 product classes:
- **Train (`2026-03-01` to `2026-05-31`)**: **53,984** rows
- **Validation (`2026-06-01` to `2026-06-30`)**: **15,114** rows
- **Test (`2026-07-01` to `2026-07-31`)**: **9,213** rows (locked until Phase 5 final evaluation)
