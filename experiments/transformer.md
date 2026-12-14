# Transformer Experiment Note (Why TF-IDF + LogReg Was Kept)

In the earlier exploratory work (kept in `archive/`), we tested a lightweight transformer baseline (`TinyBERT` / `DistilBERT` on a small CPU-sized sample and truncated sequence length of 128 tokens) because this environment has no GPU.

## Why It Was Not Used Here

1. **Unfair comparison on CPU:** Training a transformer on only a few thousand sampled complaints with 128-token truncation cannot fairly beat a TF-IDF + Logistic Regression model trained on all **53,939** training narratives without truncation.
2. **Latency and operational footprint:** Linear TF-IDF + Logistic Regression runs fast inference on CPU with a single compact joblib artifact, whereas transformer inference on CPU adds substantial latency and memory overhead.
3. **Production path:** Full fine-tuning of `roberta-base` or `distilbert-base-uncased` on all 53,939 rows with GPU hardware (and evaluating against the same validation split and 0.70 routing objective) is documented as a realistic next step once GPU training is available.
