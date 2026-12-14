# Latency & Cost Trade-Off Note (Phase 6)

Measured on 500 real June 2026 validation complaints via [benchmark_latency.py](../scripts/benchmark_latency.py):

| Layer | Median (p50) | p95 | p99 | Throughput |
|---|---:|---:|---:|---:|
| `ComplaintPredictor.predict()` (clean + TF-IDF + LogReg + Temp Scaling) | **2.02 ms** | **4.32 ms** | **5.76 ms** | **448.5 req/s** |
| FastAPI HTTP (`TestClient` `POST /predict` end-to-end) | **12.60 ms** | **20.89 ms** | **24.78 ms** | **75.1 req/s** |

## Cost / Latency Trade-Offs
- **TF-IDF + LogReg + Temperature Scaling (Recommended)**: Fits in ~150 MB RAM on a single small CPU container (~$\$0.05/\text{hr}$), handles **~75–448 req/s** with sub-25 ms p95 API latency, and costs **~\$0.00002 per 1,000 predictions**.
- **Local Small Transformer (`TinyBERT` / `DistilBERT` on CPU)**: `TinyBERT` was **30.29 ms** p50 / **42.98 ms** p95 on CPU (15× slower than `ComplaintPredictor.predict()`), and `DistilBERT` requires ~4–8× more compute or GPU acceleration for high throughput.
- **External LLM API**: Adds network round-trip latency (~500–1,500 ms), external PII egress risk, and ~\$0.15–\$1.50+ per 1,000 predictions—unjustified when TF-IDF + human review achieves **90.33%** accuracy on **73.32%** of test traffic.
