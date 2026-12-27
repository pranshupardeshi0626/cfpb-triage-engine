# Interview Notes (Plain-English Answers)

## 1. Why a time split instead of a random split?
In production, we train on past complaints to classify future incoming complaints. A random split leaks future language patterns, seasonal disputes, and recurring copy-pasted complaint templates into training. Splitting chronologically (March–May train, June validation, July test) measures true out-of-time generalization.

## 2. Why TF-IDF + Logistic Regression instead of a deep transformer?
Consumer complaints are legal/financial narratives where product-specific terms ("escrow", "overdraft", "debt collector", "student loan") carry strong signal. With 53,939 training rows, 1–2 gram TF-IDF + balanced Logistic Regression hits **0.8128 accuracy** and **0.7369 macro-F1** on validation while training cleanly on a laptop CPU and serving with fast per-word explanations. A small CPU-only transformer subset (`archive/`) was unfair to train, so TF-IDF + LogReg won the CPU accuracy-to-latency tradeoff.

## 3. What is calibration and temperature scaling?
Raw classifier confidence often does not match true accuracy (our validation ECE started at **0.0976**). Temperature scaling divides the raw logits by one learned scalar parameter `T` (`T = 0.7269`, fit via 5-fold out-of-fold cross-fitting on June validation logits) before softmax, which preserves predicted rankings and accuracy while cutting ECE down to **0.0320** so `0.70` confidence meaningfully corresponds to true correctness.

## 4. How was the 0.70 threshold chosen and what does it cost?
We swept thresholds from `0.30` to `0.95` on calibrated validation probabilities (`reports/threshold_sweep.csv`). At `0.70`, **73.05%** of complaints are auto-routed at **90.41% accuracy**, while the remaining **26.95%** are sent to the human review queue. Raising the threshold improves auto-accuracy (e.g., `91.45%` at `0.75`) but increases analyst workload to `31.40%`.

## 5. What is data leakage and how did you avoid it?
Leakage happens when test-time unavailable columns or future split statistics enter training:
- We drop 5 post-routing company response columns (`Company`, `Company public response`, `Company response to consumer`, `Timely response?`, `Date sent to company`).
- We fit TF-IDF strictly on March–May training rows, fit temperature and choose the threshold strictly on June validation rows, deduplicate exact narratives chronologically (`first` occurrence kept), and never use July test rows for training or tuning. The July set was evaluated twice, on 7 December and again on 14 December 2026 after the pipeline was rebuilt; both runs are recorded in `reports/test_eval_audit.log`.

## 6. What would you do next if given a GPU and more time?
I would fine-tune `distilbert-base-uncased` or `roberta-base` on **all 53,939 training narratives** (`max_length >= 256`, mixed precision, class-weighted loss) and promote it only if it beats TF-IDF + LogReg on June validation macro-F1 and auto-routed coverage within latency limits. Next after that is two-stage hierarchical routing: predicting both `Product` (11 classes) and fine-grained `Issue` sub-queues.

## 7. Where might the model fail in production?
1. **Rare products:** Classes with small support struggle more on validation (`Prepaid card` F1 `0.4717` on 221 rows; `Debt or credit management` F1 `0.4739` on 143 rows).
2. **Overlapping financial flows:** Neobank/P2P app disputes blur `Checking or savings account` vs `Money transfer, virtual currency, or money service` (664 combined mutual confusions on validation).
3. **Opt-in selection bias & formatting drift:** Only ~2.28% of raw CFPB rows have public narratives, non-English or non-US consumer text is unsupported, and partial mask punctuation (`/ /2026`, `{$...}`) remains because cleaning intentionally strips `x{2,}` runs only.
