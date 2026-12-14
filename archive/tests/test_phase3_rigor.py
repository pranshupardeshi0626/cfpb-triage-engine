"""Phase 3 tests: bootstrap CIs, slice metrics, and exact errors-caught computation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from complaints.evaluation.rigor import (
    compute_bootstrap_cis,
    compute_exact_errors_caught,
    compute_paired_bootstrap_diff,
    evaluate_slice_table,
    redaction_density_bucket,
    word_length_bucket,
)


def test_bootstrap_cis_and_paired_diff() -> None:
    labels = ["A", "B", "C"]
    yt = ["A"] * 20 + ["B"] * 20 + ["C"] * 20
    yp_a = ["A"] * 15 + ["B"] * 5 + ["B"] * 16 + ["C"] * 4 + ["C"] * 18 + ["A"] * 2
    yp_b = ["A"] * 19 + ["B"] * 1 + ["B"] * 19 + ["C"] * 1 + ["C"] * 19 + ["A"] * 1

    res = compute_bootstrap_cis(yt, yp_a, labels=labels, n_resamples=200, seed=42)
    acc = res["accuracy"]
    mf1 = res["macro_f1"]
    assert acc.ci_low <= acc.point <= acc.ci_high
    assert mf1.ci_low <= mf1.point <= mf1.ci_high
    assert set(res["per_class_f1"].keys()) == set(labels)

    diff = compute_paired_bootstrap_diff(yt, yp_a, yp_b, labels=labels, n_resamples=200, seed=42)
    assert diff["macro_f1_diff"].point > 0
    assert diff["macro_f1_diff"].ci_low > 0


def test_exact_errors_caught_and_buckets() -> None:
    yt = ["A", "A", "B", "B"]
    yp = ["A", "B", "B", "A"]  # 2 errors at idx 1 and 3
    confs = np.array([0.90, 0.55, 0.85, 0.80])
    out = compute_exact_errors_caught(yt, yp, confs, threshold=0.70)
    assert out["total_errors"] == 2
    assert out["errors_caught"] == 1
    assert out["errors_auto_routed"] == 1
    assert out["share_of_errors_caught"] == 0.5

    assert word_length_bucket(50) == "short (<100w)"
    assert word_length_bucket(150) == "medium (100-250w)"
    assert word_length_bucket(300) == "long (>250w)"
    assert redaction_density_bucket("no placeholders here") == "none (0 tokens)"
    assert redaction_density_bucket("on <DATE> <REDACTED> happened") == "low (1-5 tokens)"
    assert redaction_density_bucket("<REDACTED> " * 6) == "high (>5 tokens)"


def test_evaluate_slice_table_covers_all_slice_types() -> None:
    df = pd.DataFrame(
        {
            "date_received": ["2026-06-02", "2026-06-10", "2026-06-18", "2026-06-25"],
            "product": ["Credit card", "Mortgage", "Credit card", "Mortgage"],
            "issue": ["Billing dispute", "Fraud or scam", "Fees", "Escrow"],
            "text": [
                "short text one two",
                " ".join(["word"] * 120) + " <REDACTED>",
                " ".join(["word"] * 260) + " <REDACTED> " * 6,
                "mortgage escrow <DATE>",
            ],
        }
    )
    preds = np.array(["Credit card", "Mortgage", "Mortgage", "Mortgage"])
    confs = np.array([0.85, 0.60, 0.50, 0.90])
    tbl = evaluate_slice_table(df, preds, confs, labels=["Credit card", "Mortgage"], threshold=0.70)
    assert set(tbl["slice_type"].unique()) == {
        "week",
        "length_bucket",
        "redaction_bucket",
        "fraud_subset",
        "product",
    }
