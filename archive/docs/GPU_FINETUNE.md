# GPU Transformer Fine-Tuning Guide (Kaggle / Google Colab)

Because this repository targets a laptop CPU environment by default, `scripts/train_transformer.py` automatically scales up when a CUDA GPU is available:
- **Training rows**: Uses **all 53,984** March–May training rows (no CPU cap)
- **Model**: `distilbert-base-uncased` (or `--model-name roberta-base`)
- **Sequence length**: `max_length = 256`
- **Mixed precision**: `torch.amp.autocast("cuda")` + `GradScaler`
- **Class weights**: `--class-weight-mode sqrt_balanced` (or `balanced` / `none`)
- **Early stopping**: Stops if full validation `macro_f1` does not improve for `2` epochs
- **Outputs**: Saves validation logits (`data/interim/transformer_val_outputs.npz`), optional un-evaluated test logits (`data/interim/transformer_test_outputs.npz`), per-class CSV (`reports/transformer_val_per_class.csv`), and summary JSON (`reports/phase3_summary.json`).

---

## Step-by-Step Instructions (Google Colab / Kaggle T4 GPU)

1. **Enable GPU runtime**:
   - **Colab**: `Runtime -> Change runtime type -> T4 GPU`
   - **Kaggle**: `Settings -> Accelerator -> GPU T4 x2` (or `P100`)

2. **Clone the repository and install dependencies**:
   ```bash
   git clone https://github.com/pranshupardeshi0626/cfpb-triage-engine.git
   cd cfpb-triage-engine
   pip install -e ".[dev]"
   ```

3. **Prepare the exact chronological splits** (or upload `data/processed/{train,val,test}.parquet` directly):
   ```bash
   PYTHONPATH=src python scripts/download_data.py --config configs/config.yaml
   PYTHONPATH=src python scripts/prepare_data.py --config configs/config.yaml
   ```
   Confirm the data hash matches `073e4509dd1b` in the script output.

4. **Run GPU fine-tuning on all 53,984 training complaints**:
   ```bash
   PYTHONPATH=src python scripts/train_transformer.py \
     --config configs/config.yaml \
     --model-name distilbert-base-uncased \
     --max-length 256 \
     --epochs 4 \
     --class-weight-mode sqrt_balanced \
     --export-test-logits
   ```
   *(Optional `roberta-base` run: replace `--model-name distilbert-base-uncased` with `--model-name roberta-base`.)*

5. **Download these output files back to your local repo** (do **not** evaluate `transformer_test_outputs.npz` until final approval under Rule 2):
   - `reports/phase3_summary.json`
   - `reports/transformer_val_per_class.csv`
   - `reports/transformer_val_confusion_matrix.csv`
   - `reports/transformer_val_confusion_matrix.png`
   - `data/interim/transformer_val_outputs.npz`
   - `data/interim/transformer_test_outputs.npz` *(kept locked until final test evaluation)*

---

## Expected `reports/phase3_summary.json` Schema
```json
{
  "data_hash": "073e4509dd1b",
  "mlflow_run_id": "<mlflow_run_id>",
  "transformer": {
    "model_name": "distilbert-base-uncased",
    "device": "cuda",
    "max_length": 256,
    "epochs_run": 4,
    "used_amp": true,
    "train_rows_used": 53984,
    "val_rows_evaluated": 15114,
    "train_time_sec": 0.0,
    "latency_median_ms": 0.0,
    "latency_p95_ms": 0.0,
    "accuracy": 0.0,
    "macro_f1": 0.0,
    "weighted_f1": 0.0
  }
}
```

## Promotion Criteria (Rule 3)
Per `docs/DECISIONS.md`, the GPU-trained transformer replaces the best classical model only if **all three** hold on full Validation (`n = 15,114`):
1. Validation `macro_f1` beats the best classical model by at least **+0.0200 (+2.0 pp)**.
2. 1,000-resample bootstrap 95% confidence intervals for `macro_f1` **do not overlap**.
3. Single-complaint **p95 inference latency <= 25 ms** on the target serving hardware.
