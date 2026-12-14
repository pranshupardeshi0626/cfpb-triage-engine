"""Streamlit demo app for interactive CFPB complaint triage."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.predict import load_serving_bundle, predict

SAMPLES = {
    "Custom text": "",
    "Debt collection harassment": (
        "A debt collector called my phone repeatedly about a XXXX medical bill I already paid "
        "in XX/XX/2026 and refused to send written debt validation."
    ),
    "Credit card billing dispute": (
        "My credit card issuer charged {$350.00} in unauthorized annual fees and refused to open "
        "a billing dispute after I submitted my statement."
    ),
    "Mortgage escrow error": (
        "My mortgage servicer misapplied my monthly escrow payment and reported a late fee to "
        "the credit bureaus despite my on-time bank transfer."
    ),
}


@st.cache_resource
def get_cached_bundle() -> dict:
    """Load the serving model bundle once across Streamlit reruns."""
    return load_serving_bundle("configs/config.yaml")


def main() -> None:
    """Render the complaint triage interface and display prediction explanations."""
    st.set_page_config(page_title="CFPB Complaint Triage", layout="centered")
    st.title("CFPB Consumer Complaint Triage")
    st.info(
        "Routing support only — predicts Product category and confidence, not complaint validity."
    )

    try:
        bundle = get_cached_bundle()
    except FileNotFoundError as exc:
        st.error(f"Model artifacts missing. Run `python scripts/run_pipeline.py` first.\n\n{exc}")
        return

    choice = st.selectbox("Sample complaint (masked public-style text)", list(SAMPLES))
    narrative = st.text_area("Consumer complaint narrative", value=SAMPLES[choice], height=160)
    if not st.button("Classify Complaint", type="primary") or len(narrative.strip().split()) < 5:
        st.caption("Enter at least 5 words and click Classify Complaint.")
        return

    result = predict(narrative, bundle=bundle)
    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted Product", result["predicted_product"])
    col2.metric("Calibrated Confidence", f"{result['confidence']:.1%}")
    col3.metric("Review Threshold", f"{result['confidence_threshold']:.2f}")

    if result["needs_review"]:
        st.warning("Queue: **Human Review** (confidence below threshold).")
    else:
        st.success("Queue: **Auto-Route** (high calibrated confidence).")

    st.subheader("Top 3 Class Probabilities")
    top_df = pd.DataFrame(result["top_predictions"])
    top_df["probability"] = top_df["probability"].map(lambda value: f"{value:.1%}")
    st.dataframe(top_df, use_container_width=True, hide_index=True)

    st.subheader("Top Contributing Terms")
    if result["top_words"]:
        st.dataframe(pd.DataFrame(result["top_words"]), use_container_width=True, hide_index=True)
    else:
        st.caption("No vocabulary terms matched with positive weight for the predicted class.")


if __name__ == "__main__":
    main()
