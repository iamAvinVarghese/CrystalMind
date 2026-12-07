"""Prediction History and Audit Log Page for CrystalMind AI.

Displays the persistent SQLite repository of all neural network and machine learning inferences,
including timestamps, confidence/uncertainty intervals, material IDs, and export capabilities.
"""

import streamlit as st
import pandas as pd
from database import db_manager
from components.cards import render_metric_card, render_empty_state, render_section_header


def render_prediction_history_page():
    """Render the full prediction audit history ledger."""
    render_section_header(
        "Prediction History & Audit Ledger",
        "Chronological database of all model inferences with uncertainty estimates and provenance tracking",
    )

    conn = db_manager.get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT 
            prediction_id AS "Query ID",
            material_id AS "Material ID",
            formula AS "Formula",
            property_name AS "Target Property",
            predicted_value AS "Predicted Value",
            unit AS "Unit",
            confidence_score AS "Uncertainty (1σ)",
            model_id AS "Model Used",
            timestamp AS "Date & Time"
        FROM predictions
        ORDER BY id DESC
        """
    )
    rows = cur.fetchall()
    conn.close()

    if not rows:
        render_empty_state(
            title="Prediction History Empty",
            description="Run AI property inference on chemical formulas or uploaded crystal structures to automatically catalog predictions here.",
            action_text="Go to AI Predictions",
        )
        if st.button("Navigate to Predictions"):
            st.session_state["current_nav"] = "AI Predictions"
            st.rerun()
        return

    df = pd.DataFrame([dict(r) for r in rows])

    # Stats Summary
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_metric_card("Total Forecasts", f"{len(df):,}", "Executed Inferences", "Audit")
    with m2:
        render_metric_card("Distinct Materials", f"{df['Formula'].nunique():,}", "Chemical Systems", "Coverage")
    with m3:
        render_metric_card("Target Properties", f"{df['Target Property'].nunique():,}", "Unique Targets", "Physical")
    with m4:
        render_metric_card("Models Engaged", f"{df['Model Used'].nunique():,}", "Architectures", "Engines")

    st.markdown("<hr/>", unsafe_allow_html=True)

    # Search & Filter
    f_col1, f_col2 = st.columns([2, 1])
    with f_col1:
        search_f = st.text_input("Filter by Formula or Material ID:", placeholder="e.g. JVASP, VSe2, TiO2")
    with f_col2:
        prop_filter = st.selectbox("Filter Property:", ["All"] + sorted(list(df["Target Property"].unique())))

    filtered_df = df.copy()
    if search_f and search_f.strip():
        q = search_f.strip().lower()
        filtered_df = filtered_df[
            filtered_df["Formula"].str.lower().str.contains(q, na=False)
            | filtered_df["Material ID"].str.lower().str.contains(q, na=False)
            | filtered_df["Query ID"].str.lower().str.contains(q, na=False)
        ]

    if prop_filter != "All":
        filtered_df = filtered_df[filtered_df["Target Property"] == prop_filter]

    st.dataframe(filtered_df, use_container_width=True, hide_index=True)

    # Export History to CSV
    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Export Audit History (CSV)",
        data=csv_bytes,
        file_name="crystalmind_prediction_audit.csv",
        mime="text/csv",
    )
