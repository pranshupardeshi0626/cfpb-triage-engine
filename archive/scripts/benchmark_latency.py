"""Phase 6 CLI: Benchmark end-to-end single-complaint prediction & FastAPI latency."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
from fastapi.testclient import TestClient

from complaints.config import load_config, resolve_paths
from complaints.data.split import load_splits
from complaints.models.predict import ComplaintPredictor
from complaints.serving.app import app
from complaints.utils.logging import get_logger

logger = get_logger("benchmark_latency")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark predictor & FastAPI endpoint latency.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--n-samples", type=int, default=500)
    return parser.parse_args()


def _summarize(latencies_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(latencies_ms)
    med = float(np.median(arr))
    return {
        "median_ms": round(med, 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "throughput_rps": round(1000.0 / float(np.mean(arr)), 1),
    }


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    paths = resolve_paths(cfg)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)

    splits = load_splits(paths.processed_dir)
    texts = splits.val["text"].tolist()[: args.n_samples]

    predictor = ComplaintPredictor.from_config(args.config)
    app.state.predictor = predictor
    client = TestClient(app)

    # Warmup
    predictor.predict(texts[0])
    client.post("/predict", json={"text": texts[0]})

    # 1. Direct predictor latency
    pred_lat: list[float] = []
    for txt in texts:
        t0 = time.perf_counter()
        predictor.predict(txt)
        pred_lat.append((time.perf_counter() - t0) * 1000.0)

    # 2. FastAPI HTTP TestClient end-to-end latency
    api_lat: list[float] = []
    for txt in texts:
        t0 = time.perf_counter()
        resp = client.post("/predict", json={"text": txt[:10000]})
        assert resp.status_code == 200
        api_lat.append((time.perf_counter() - t0) * 1000.0)

    pred_stats = _summarize(pred_lat)
    api_stats = _summarize(api_lat)

    payload = {
        "n_samples": len(texts),
        "predictor": pred_stats,
        "fastapi_http": api_stats,
    }
    out_path = paths.reports_dir / "phase6_latency_benchmark.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    logger.info("Predictor latency (%d reqs): %s", len(texts), pred_stats)
    logger.info("FastAPI HTTP latency (%d reqs): %s", len(texts), api_stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
