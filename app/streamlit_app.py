"""Streamlit demo app for CFPB complaint triage and bounded Bedrock + DuckDB escalation."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from botocore.exceptions import BotoCoreError, ClientError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.bedrock_agent import run_triage_agent, should_escalate
from agent.schemas import TriageEscalationInput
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
    "High-risk fraud / CFPB escalation": (
        "Someone opened an unauthorized credit account using identity theft and fraud. "
        "My attorney advised me to file with the CFPB after the bank ignored our dispute."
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


def _render_agent_panel(narrative: str, result: dict) -> None:
    """Render the escalation controls with Bedrock + DuckDB investigation and verified evidence."""
    question = st.text_input(
        "Analytical / historical question (optional)",
        placeholder="e.g., What are top issues or historical shares for this product?",
    )
    if st.button("Investigate with Bedrock + DuckDB Agent"):
        payload = TriageEscalationInput(
            narrative=narrative,
            predicted_product=result["predicted_product"],
            confidence=result["confidence"],
            top_words=[item["term"] for item in result.get("top_words", [])],
            question=question.strip() or None,
        )
        with st.spinner("Running bounded Bedrock + DuckDB investigation..."):
            try:
                agent_out = run_triage_agent(payload)
                st.session_state["last_agent_result"] = agent_out.model_dump()
            except (BotoCoreError, ClientError, FileNotFoundError, ValueError) as exc:
                st.error(f"Agent unavailable (check AWS credentials / DuckDB paths): {exc}")
                return

    agent_data = st.session_state.get("last_agent_result")
    if not agent_data:
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Recommended Product", agent_data["recommended_product"])
    c2.metric("Risk Level", agent_data["risk_level"].upper())
    c3.metric("Quote Grounding", "Verified" if agent_data["grounding_verified"] else "Failed")
    if agent_data["escalation_required"]:
        st.warning(f"Escalation Required: {agent_data['escalation_reason']}")
    st.write(agent_data["summary"])
    st.subheader("Verified Verbatim Evidence")
    for quote in agent_data["verbatim_evidence"]:
        st.markdown(f'- `"{quote}"`')
    st.subheader("DuckDB Historical Context")
    st.json(agent_data["historical_context"])


def main() -> None:
    """Render the complaint triage interface, predictions, and escalation workflow."""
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
    if st.button("Classify Complaint", type="primary"):
        if len(narrative.strip().split()) < 5:
            st.warning("Enter at least 5 words to classify.")
            return
        st.session_state["last_narrative"] = narrative
        st.session_state["last_result"] = predict(narrative, bundle=bundle)
        st.session_state.pop("last_agent_result", None)

    result = st.session_state.get("last_result")
    if not result or st.session_state.get("last_narrative") != narrative:
        st.caption("Enter at least 5 words and click Classify Complaint.")
        return

    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted Product", result["predicted_product"])
    col2.metric("Calibrated Confidence", f"{result['confidence']:.1%}")
    col3.metric("Review Threshold", f"{result['confidence_threshold']:.2f}")

    eligible, triggers, reason = should_escalate(narrative, result["confidence"])
    if result["needs_review"] or triggers:
        st.warning(f"Queue: **Human Review** ({reason or 'low confidence'}).")
    else:
        st.success("Queue: **Auto-Route** (high calibrated confidence, fast deterministic path).")

    st.subheader("Top 3 Class Probabilities")
    top_df = pd.DataFrame(result["top_predictions"])
    top_df["probability"] = top_df["probability"].map(lambda value: f"{value:.1%}")
    st.dataframe(top_df, use_container_width=True, hide_index=True)

    st.subheader("Top Contributing Terms")
    if result["top_words"]:
        st.dataframe(pd.DataFrame(result["top_words"]), use_container_width=True, hide_index=True)
    else:
        st.caption("No vocabulary terms matched with positive weight for the predicted class.")

    if eligible:
        with st.expander(
            f"Bedrock + DuckDB Agent Investigation ({reason})", expanded=bool(triggers)
        ):
            _render_agent_panel(narrative, result)
    else:
        with st.expander("Ask Historical / Analytical Question (Optional Agent)"):
            _render_agent_panel(narrative, result)


if __name__ == "__main__":
    main()
