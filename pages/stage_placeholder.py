"""Placeholder renderer for pages scheduled in upcoming development stages."""

import streamlit as st


def render_placeholder(page_name: str, stage_label: str, description: str) -> None:
    """Display a clean scientific placeholder for upcoming stage pages."""
    st.header(page_name)
    st.info(f"**{stage_label}** — {description}")
