"""Streamlit entry point: page setup and navigation."""

import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.views import about, ask, classify, explore, overview

load_dotenv()


def main() -> None:
    """Configure the page and run the selected view."""
    st.set_page_config(
        page_title="Complaint Triage", page_icon=":material/support_agent:", layout="wide"
    )
    pages = [
        st.Page(
            overview.render,
            title="Overview",
            url_path="overview",
            icon=":material/monitoring:",
            default=True,
        ),
        st.Page(classify.render, title="Classify", url_path="classify", icon=":material/label:"),
        st.Page(explore.render, title="Explore", url_path="explore", icon=":material/query_stats:"),
    ]
    if ask.ai_enabled():
        pages.append(st.Page(ask.render, title="Ask AI", url_path="ask", icon=":material/forum:"))
    pages.append(st.Page(about.render, title="About", url_path="about", icon=":material/info:"))
    st.navigation(pages, position="top").run()


main()
