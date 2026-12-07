"""Reusable UI cards and components for CrystalMind AI."""

import streamlit as st
from typing import Optional


def render_metric_card(
    label: str,
    value: str,
    subtext: Optional[str] = None,
    badge: Optional[str] = None,
) -> None:
    """Render a premium minimal metric card."""
    badge_html = f'<span class="cm-badge">{badge}</span>' if badge else ""
    sub_html = f'<div class="cm-metric-sub">{subtext}</div>' if subtext else ""

    html = f"""
    <div class="cm-card">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <span class="cm-metric-label">{label}</span>
            {badge_html}
        </div>
        <div class="cm-metric-value">{value}</div>
        {sub_html}
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_empty_state(
    title: str,
    description: str,
    action_text: Optional[str] = None,
) -> None:
    """Render a clean, transparent empty state without fabricated data."""
    action_html = (
        f'<div style="margin-top: 1rem;"><span class="cm-badge cm-badge-dark">{action_text}</span></div>'
        if action_text
        else ""
    )
    html = f"""
    <div class="cm-empty-state">
        <div class="cm-empty-title">{title}</div>
        <div class="cm-empty-desc">{description}</div>
        {action_html}
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_section_header(title: str, subtitle: Optional[str] = None) -> None:
    """Render a clean section header."""
    st.markdown(f"### {title}")
    if subtitle:
        st.markdown(
            f'<p style="color: #6B7280; font-size: 0.9rem; margin-top: -0.4rem; margin-bottom: 1.2rem;">{subtitle}</p>',
            unsafe_allow_html=True,
        )
