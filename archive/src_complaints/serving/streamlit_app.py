"""Streamlit dashboard for live complaint triage, calibration analysis, and drift monitoring."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from complaints.config import load_config, resolve_paths
from complaints.features.text import clean_narrative, mask_pii
from complaints.models.predict import ComplaintPredictor

SAMPLE_COMPLAINTS: dict[str, str] = {
    "Credit card — Unauthorized fee": (
        "I noticed an unauthorized $95 annual fee and $42 interest charge on my credit card "
        "statement on XX/XX/2026. Customer service refused to reverse the billing error."
    ),
    "Debt collection — Unknown medical bill": (
        "A collection agency XXXX XXXX keeps calling me daily demanding {$650.00} for an old "
        "medical debt I do not owe and never received validation for."
    ),
    "Mortgage — Escrow miscalculation": (
        "My mortgage servicer misapplied my monthly escrow payment and raised my monthly "
        "house payment by $320 without any escrow analysis notice."
    ),
    "Ambiguous Fintech (Cash App / Checking)": (
        "My Cash App account was locked with $480 in my balance after a debit card purchase "
        "failed and a P2P transfer to my friend was reversed."
    ),
    "PII & Redaction Heavy Narrative": (
        "On XX/XX/year> XXXX XXXX charged {$120.50} to user@example.com phone 415-555-1234 "
        "for account 987654321 and closed my checking account without warning."
    ),
}


@st.cache_resource(show_spinner="Loading triage model...")
def load_predictor_cached() -> tuple[ComplaintPredictor | None, str | None]:
    """Load the trained production predictor once per Streamlit session."""
    try:
        return ComplaintPredictor.from_config(), None
    except Exception as exc:  # pragma: no cover - defensive UI fallback
        return None, str(exc)


def load_json_report(path: Path) -> dict[str, Any] | None:
    """Load a JSON report file if present."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv_report(path: Path) -> pd.DataFrame | None:
    """Load a CSV report file if present."""
    if not path.exists():
        return None
    return pd.read_csv(path)


def evaluate_routing_decision(confidence: float, threshold: float) -> tuple[bool, str]:
    """Return (needs_review, human_readable_route) for a given threshold."""
    needs_review = confidence < threshold
    label = "Human Review Queue" if needs_review else "Auto-Route to Product Team"
    return needs_review, label


def _render_live_triage(
    predictor: ComplaintPredictor | None,
    load_error: str | None,
    threshold: float,
    max_chars: int,
) -> None:
    st.subheader("Live Consumer Complaint Triage")
    if predictor is None:
        st.error(f"Model artifacts could not be loaded: {load_error}")
        st.info("Run `make data && make train-baseline` and Phase 4 calibration first.")
        return

    preset = st.selectbox(
        "Load a sample complaint (or type your own below)",
        options=["Custom input"] + list(SAMPLE_COMPLAINTS.keys()),
    )
    default_text = SAMPLE_COMPLAINTS.get(preset, "")
    narrative = st.text_area(
        "Consumer Complaint Narrative",
        value=default_text,
        height=170,
        max_chars=max_chars,
        placeholder="Paste or type a consumer complaint narrative...",
    )

    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        run_clicked = st.button("Classify & Route", type="primary", use_container_width=True)
    with col_info:
        st.caption(
            f"Active threshold: `{threshold:.2f}` | Max length: `{max_chars:,}` chars | "
            "Preprocessing: `clean_narrative()` (train-serving parity)"
        )

    if not run_clicked and not default_text:
        return

    stripped = narrative.strip()
    if not stripped:
        st.warning("Please enter a non-empty complaint narrative.")
        return

    t0 = time.perf_counter()
    result = predictor.predict(stripped, top_k=5)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    needs_review, route_label = evaluate_routing_decision(result.confidence, threshold)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted Product", result.predicted_product)
    m2.metric("Calibrated Confidence", f"{result.confidence:.2%}")
    m3.metric("Routing Decision", "Human Review" if needs_review else "Auto-Route")
    m4.metric("Inference Latency", f"{latency_ms:.2f} ms")

    if needs_review:
        st.warning(
            f"**{route_label}** — Confidence `{result.confidence:.4f}` is below threshold `{threshold:.2f}`."
        )
    else:
        st.success(
            f"**{route_label}** — Confidence `{result.confidence:.4f}` meets threshold `{threshold:.2f}`."
        )

    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### Top Candidate Products")
        probs_df = pd.DataFrame(result.top_predictions)
        probs_df = probs_df.rename(columns={"product": "Product", "probability": "Probability"})
        st.bar_chart(probs_df.set_index("Product")["Probability"])
        st.dataframe(
            probs_df.assign(Probability=probs_df["Probability"].map(lambda p: f"{p:.2%}")),
            use_container_width=True,
            hide_index=True,
        )

    with right:
        st.markdown("#### Preprocessing & PII Check")
        cleaned = clean_narrative(
            stripped,
            normalize_redactions=predictor.normalize_redactions,
            lowercase=predictor.lowercase,
        )
        masked = mask_pii(cleaned)
        st.caption("Normalized text fed to TF-IDF (`clean_narrative`):")
        st.code(cleaned, language="text")
        st.caption("PII-masked preview (`mask_pii`):")
        st.code(masked, language="text")


def _render_performance_and_calibration(reports_dir: Path, threshold: float) -> None:
    st.subheader("Validation vs. Locked Test Performance")
    test_summary = load_json_report(reports_dir / "phase5_test_summary.json")
    phase4_summary = load_json_report(reports_dir / "phase4_summary.json")
    phase2_summary = load_json_report(reports_dir / "phase2_summary.json")
    comp_df = load_csv_report(reports_dir / "phase3_model_comparison.csv")
    cov_df = load_csv_report(reports_dir / "phase4_coverage_vs_accuracy.csv")
    per_class_df = load_csv_report(reports_dir / "test_per_class.csv")

    if test_summary:
        overall = test_summary["overall"]
        rq = test_summary["review_queue"]
        cal = test_summary["calibration"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Test Accuracy",
            f"{overall['accuracy']:.2%}",
            f"{test_summary['val_vs_test_delta']['accuracy_delta']:+.4f} vs Val",
        )
        c2.metric(
            "Test Macro-F1",
            f"{overall['macro_f1']:.4f}",
            f"{test_summary['val_vs_test_delta']['macro_f1_delta']:+.4f} vs Val",
        )
        c3.metric(
            "Auto-Routed Accuracy (>=0.70)",
            f"{rq['auto_accuracy']:.2%}",
            f"{rq['auto_coverage']:.1%} coverage",
        )
        c4.metric("Calibrated ECE", f"{cal['ece']:.4f}", f"T = {cal['temperature']:.4f}")

    if comp_df is not None:
        st.markdown("#### Validation Model Comparison (June 2026)")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    if phase2_summary and "time_vs_random_gap" in phase2_summary:
        gap = phase2_summary["time_vs_random_gap"]
        st.info(
            f"**Time-Split vs. Random-Split Ablation**: Random splitting inflated Accuracy by "
            f"`+{gap['accuracy_diff']:.4f}` and Macro-F1 by `+{gap['macro_f1_diff']:.4f}`, "
            "confirming temporal product-mix leakage without chronological splits."
        )

    col_l, col_r = st.columns(2)
    with col_l:
        if cov_df is not None:
            st.markdown("#### Threshold Trade-Off (Coverage vs. Auto-Accuracy)")
            closest_idx = (cov_df["threshold"] - threshold).abs().idxmin()
            closest = cov_df.loc[closest_idx]
            st.caption(
                f"Nearest logged threshold `{closest['threshold']:.2f}` -> "
                f"Auto-coverage **{closest['auto_coverage']:.2%}**, "
                f"Auto-accuracy **{closest['auto_accuracy']:.2%}**, "
                f"Human review **{closest['human_review_share']:.2%}**"
            )
            st.line_chart(
                cov_df.set_index("threshold")[["auto_coverage", "auto_accuracy", "auto_macro_f1"]]
            )
        cov_img = reports_dir / "phase4_coverage_vs_accuracy.png"
        if cov_img.exists():
            st.image(
                str(cov_img),
                caption="Validation Coverage vs. Accuracy Curve",
                use_container_width=True,
            )

    with col_r:
        if phase4_summary:
            uncal = phase4_summary["uncalibrated"]
            cal_oof = phase4_summary["calibrated_oof"]
            st.markdown("#### Temperature Scaling Calibration (5-Fold OOF)")
            cal_table = pd.DataFrame(
                [
                    {
                        "Stage": "Uncalibrated",
                        "ECE": uncal["ece"],
                        "NLL": uncal["nll"],
                        "Brier": uncal["brier"],
                    },
                    {
                        "Stage": f"Calibrated (T={phase4_summary['temperature']:.4f})",
                        "ECE": cal_oof["ece"],
                        "NLL": cal_oof["nll"],
                        "Brier": cal_oof["brier"],
                    },
                ]
            )
            st.dataframe(cal_table, use_container_width=True, hide_index=True)
        rel_img = reports_dir / "phase4_reliability_curve.png"
        if rel_img.exists():
            st.image(
                str(rel_img), caption="Validation Reliability Diagram", use_container_width=True
            )

    c_left, c_right = st.columns(2)
    with c_left:
        if per_class_df is not None:
            st.markdown("#### Locked Test Per-Class Metrics (July 2026)")
            st.dataframe(per_class_df, use_container_width=True, hide_index=True)
    with c_right:
        cm_img = reports_dir / "test_confusion_matrix.png"
        if cm_img.exists():
            st.markdown("#### Locked Test Confusion Matrix")
            st.image(str(cm_img), use_container_width=True)


def _render_error_analysis(reports_dir: Path, threshold: float) -> None:
    st.subheader("Error Analysis & Human-Review Queue Inspection")
    mistakes_df = load_csv_report(reports_dir / "phase4_50_mistakes.csv")
    fraud_df = load_csv_report(reports_dir / "phase4_fraud_recall_at_precision.csv")

    if mistakes_df is not None:
        caught_mask = mistakes_df["confidence"] < threshold
        c1, c2, c3 = st.columns(3)
        c1.metric("Sampled Validation Mistakes", len(mistakes_df))
        c2.metric(
            f"Caught by Review Queue (< {threshold:.2f})",
            f"{int(caught_mask.sum())} / {len(mistakes_df)}",
        )
        c3.metric("Catch Rate", f"{caught_mask.mean():.1%}")

        f1, f2, f3 = st.columns(3)
        with f1:
            true_filter = st.multiselect(
                "Filter by True Product",
                options=sorted(mistakes_df["product"].unique().tolist()),
            )
        with f2:
            pred_filter = st.multiselect(
                "Filter by Predicted Product",
                options=sorted(mistakes_df["pred_product"].unique().tolist()),
            )
        with f3:
            queue_filter = st.selectbox(
                "Queue Status",
                options=["All", "Caught by Review Queue", "Auto-Routed Errors"],
            )

        filtered = mistakes_df.copy()
        if true_filter:
            filtered = filtered[filtered["product"].isin(true_filter)]
        if pred_filter:
            filtered = filtered[filtered["pred_product"].isin(pred_filter)]
        if queue_filter == "Caught by Review Queue":
            filtered = filtered[filtered["confidence"] < threshold]
        elif queue_filter == "Auto-Routed Errors":
            filtered = filtered[filtered["confidence"] >= threshold]

        st.dataframe(filtered, use_container_width=True, hide_index=True)

    if fraud_df is not None:
        st.markdown("#### Fraud-Prone Products: Recall at Fixed Precision")
        st.dataframe(fraud_df, use_container_width=True, hide_index=True)

    ea_path = reports_dir / "error_analysis.md"
    if ea_path.exists():
        with st.expander("Read Full Error Analysis Notes (`reports/error_analysis.md`)"):
            st.markdown(ea_path.read_text(encoding="utf-8"))


def _render_drift_and_latency(reports_dir: Path) -> None:
    st.subheader("Production Drift Monitoring & Serving Latency")
    drift_json = load_json_report(reports_dir / "phase7_drift_report.json")
    drift_df = load_csv_report(reports_dir / "phase7_drift_class_psi.csv")
    weekly_df = load_csv_report(reports_dir / "test_by_week.csv")
    latency_json = load_json_report(reports_dir / "phase6_latency_benchmark.json")

    if drift_json and "val_vs_test" in drift_json:
        vt = drift_json["val_vs_test"]
        st.markdown("#### Drift Report: June Validation vs. July Test")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Predicted-Class PSI", f"{vt['predicted_class_psi']:.4f}", "Threshold: 0.25")
        d2.metric("Text-Length PSI", f"{vt['text_length_psi']:.4f}", "Threshold: 0.25")
        d3.metric("OOV Token Rate", f"{vt['oov_token_rate']:.2%}")
        d4.metric("Retrain Alert", "ALERT" if vt["retrain_alert"] else "Healthy (No Alert)")

    if drift_df is not None:
        st.markdown("#### Per-Product Predicted Share Shift & PSI Contribution")
        st.dataframe(drift_df, use_container_width=True, hide_index=True)

    if weekly_df is not None:
        st.markdown("#### Weekly Test Split Stability (July 2026)")
        st.dataframe(weekly_df, use_container_width=True, hide_index=True)

    if latency_json:
        st.markdown(
            f"#### Serving Latency Benchmark (`n = {latency_json['n_samples']}` complaints)"
        )
        lat_df = pd.DataFrame(
            [
                {"Layer": "ComplaintPredictor.predict()", **latency_json["predictor"]},
                {"Layer": "FastAPI POST /predict (TestClient)", **latency_json["fastapi_http"]},
            ]
        )
        st.dataframe(lat_df, use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="CFPB Triage Engine",
        page_icon="⚖️",
        layout="wide",
    )

    cfg = load_config()
    paths = resolve_paths(cfg)
    predictor, load_error = load_predictor_cached()

    st.title("CFPB Consumer Complaint Triage Engine")
    st.caption(
        "Calibrated TF-IDF + Balanced Logistic Regression classifier with confidence-gated "
        "human review routing and production drift monitoring."
    )

    with st.sidebar:
        st.header("Configuration")
        if predictor is not None:
            st.success(f"Model loaded (`TF-IDF + LogReg`, T={predictor.scaler.temperature:.4f})")
            default_thresh = predictor.confidence_threshold
        else:
            st.warning("Model not loaded")
            default_thresh = float(cfg["review_queue"]["confidence_threshold"])

        threshold = st.slider(
            "Human-Review Confidence Threshold",
            min_value=0.30,
            max_value=0.95,
            value=float(default_thresh),
            step=0.05,
            help="Complaints with calibrated confidence below this threshold route to human reviewers.",
        )
        st.markdown("---")
        st.markdown(
            "**Pipeline Highlights**\n"
            "- 11 CFPB Product classes\n"
            "- Strict chronological splits (Mar–May / Jun / Jul 2026)\n"
            "- Zero-leakage preprocessing (`clean_narrative`)\n"
            "- PII-masked logging (`mask_pii`)"
        )

    tab_triage, tab_perf, tab_errors, tab_drift = st.tabs(
        [
            "Live Complaint Triage",
            "Performance & Calibration",
            "Error Analysis & Review Queue",
            "Drift & Latency",
        ]
    )

    max_chars = int(cfg.get("serving", {}).get("max_text_length", 10000))
    with tab_triage:
        _render_live_triage(predictor, load_error, threshold, max_chars)
    with tab_perf:
        _render_performance_and_calibration(paths.reports_dir, threshold)
    with tab_errors:
        _render_error_analysis(paths.reports_dir, threshold)
    with tab_drift:
        _render_drift_and_latency(paths.reports_dir)


if __name__ == "__main__":
    main()
