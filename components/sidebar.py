"""Sidebar navigation and branding component for CrystalMind AI."""

import streamlit as st
from typing import List

NAV_OPTIONS: List[str] = [
    "Overview",
    "Material Explorer",
    "Upload Crystal Structure",
    "AI Predictions",
    "Model Comparison",
    "Crystal Visualisation",
    "Dataset Explorer",
    "Prediction History",
    "Research Analytics",
    "Reports",
    "Settings",
]


def render_sidebar() -> str:
    """Render the dark sidebar and return the selected navigation view."""
    with st.sidebar:
        # Brand Header
        st.markdown(
            """
            <div style="padding: 1.2rem 0.2rem 1.6rem 0.2rem; border-bottom: 1px solid #1F1F23; margin-bottom: 1.2rem;">
                <div style="display: flex; align-items: center; gap: 8px;">
                    <div style="width: 10px; height: 10px; background-color: #FFFFFF; border-radius: 2px;"></div>
                    <span style="font-size: 1.15rem; font-weight: 700; letter-spacing: -0.03em; color: #FFFFFF;">
                        CrystalMind<span style="color: #9CA3AF; font-weight: 400;"> AI</span>
                    </span>
                </div>
                <div style="font-size: 0.72rem; color: #71717A; text-transform: uppercase; letter-spacing: 0.08em; margin-top: 0.35rem; font-weight: 500;">
                    Materials Intelligence Platform
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            '<p style="font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; color: #71717A; margin-bottom: 0.4rem; padding-left: 0.2rem;">Navigation</p>',
            unsafe_allow_html=True,
        )

        # If a redirect was requested, update _sidebar_nav_key directly before st.radio reads it
        if "redirect_page" in st.session_state:
            st.session_state["_sidebar_nav_key"] = st.session_state.pop("redirect_page")
        elif "current_nav" in st.session_state and "_sidebar_nav_key" not in st.session_state:
            st.session_state["_sidebar_nav_key"] = st.session_state["current_nav"]
        elif "_sidebar_nav_key" not in st.session_state:
            st.session_state["_sidebar_nav_key"] = "Overview"

        selected_page = st.radio(
            "Navigation Menu",
            options=NAV_OPTIONS,
            label_visibility="collapsed",
            key="_sidebar_nav_key",
        )

        st.session_state["current_nav"] = selected_page

        # System Status Footer
        st.markdown(
            """
            <div style="margin-top: 3.5rem; padding-top: 1.2rem; border-top: 1px solid #1F1F23;">
                <div style="font-size: 0.75rem; color: #9CA3AF; margin-bottom: 0.3rem;">System Engine</div>
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span style="font-size: 0.8rem; font-weight: 500; color: #E4E4E7;">PyTorch & GNN</span>
                    <span style="font-size: 0.7rem; background: #222226; color: #E4E4E7; padding: 2px 6px; border-radius: 4px; border: 1px solid #333338;">v1.0.0</span>
                </div>
                <div style="font-size: 0.7rem; color: #52525B; margin-top: 0.6rem;">
                    Research Core &bull; CrystalMind
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected_page
