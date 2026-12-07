"""Research Analytics Page for CrystalMind AI.

Displays comprehensive scientific analytics:
- Property-property correlation matrices
- Element frequency distributions across the periodic table
- Model benchmark summary analytics
- Prediction volume and property forecasting trends
- Error residual distributions
- Dataset completeness and physical bounds
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from components.cards import render_metric_card, render_empty_state, render_section_header
from services.data_service import PROCESSED_DATA_DIR
from models.registry import load_registry
from database import db_manager


def render_research_analytics_page():
    """Render the advanced Research Analytics and Material Science Statistics page."""
    render_section_header(
        "Research Analytics",
        "High-dimensional correlation matrices, elemental prevalence, and error distributions",
    )

    processed_csv = os.path.join(PROCESSED_DATA_DIR, "jarvis_3d_processed.csv")
    if not os.path.exists(processed_csv):
        render_empty_state(
            title="Analytics Suite Requires Processed Data",
            description="Process the JARVIS-DFT dataset in Dataset Explorer to populate correlation matrices and physical distribution analytics.",
            action_text="Open Dataset Explorer",
        )
        return

    df = pd.read_csv(processed_csv)

    # 1. High-Level Dataset Analytics
    render_section_header("Correlations & Physical Interactions", "Multivariate relationship between thermodynamic, electronic, and structural properties")

    numeric_cols = [
        "volume", "density", "num_atoms", "band_gap_ev",
        "formation_energy_ev_atom", "energy_above_hull_ev_atom",
        "bulk_modulus_gpa", "shear_modulus_gpa"
    ]
    avail_cols = [c for c in numeric_cols if c in df.columns and df[c].dropna().count() > 5]

    c_corr1, c_corr2 = st.columns([1.3, 1.0])

    with c_corr1:
        if len(avail_cols) >= 3:
            corr_matrix = df[avail_cols].corr()
            fig_heatmap = px.imshow(
                corr_matrix,
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale=[[0.0, "#0D0D0D"], [0.5, "#EEEEEE"], [1.0, "#0D0D0D"]],
                labels=dict(color="Pearson r"),
            )
            fig_heatmap.update_layout(
                paper_bgcolor="#FFFFFF",
                font=dict(family="Inter", size=10, color="#111111"),
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig_heatmap, use_container_width=True)
        else:
            st.info("Insufficient numeric properties for correlation matrix.")

    with c_corr2:
        st.markdown("##### Pairwise Property Scatter")
        prop_x = st.selectbox("X-Axis Property:", avail_cols, index=avail_cols.index("volume") if "volume" in avail_cols else 0)
        prop_y = st.selectbox("Y-Axis Property:", avail_cols, index=avail_cols.index("formation_energy_ev_atom") if "formation_energy_ev_atom" in avail_cols else 1)

        scatter_df = df[[prop_x, prop_y]].dropna().head(400)
        fig_scatter = px.scatter(
            scatter_df,
            x=prop_x,
            y=prop_y,
            color_discrete_sequence=["#18181B"],
            opacity=0.75,
        )
        fig_scatter.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            font=dict(family="Inter", color="#111111"),
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis=dict(showgrid=True, gridcolor="#F3F4F6"),
            yaxis=dict(showgrid=True, gridcolor="#F3F4F6"),
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown("<hr/>", unsafe_allow_html=True)

    # 2. Elemental Constituent Frequencies
    render_section_header("Elemental Occurrence Frequency", "Prevalence of chemical elements across the cataloged compounds")

    if "elements" in df.columns:
        elem_list = []
        for el_str in df["elements"].dropna():
            for e in str(el_str).split(","):
                e_clean = e.strip()
                if e_clean:
                    elem_list.append(e_clean)

        elem_counts = pd.Series(elem_list).value_counts().head(25).reset_index()
        elem_counts.columns = ["Element", "Count"]

        fig_elem = px.bar(
            elem_counts,
            x="Element",
            y="Count",
            color_discrete_sequence=["#18181B"],
        )
        fig_elem.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            font=dict(family="Inter", color="#111111"),
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor="#F3F4F6"),
        )
        st.plotly_chart(fig_elem, use_container_width=True)

    st.markdown("<hr/>", unsafe_allow_html=True)

    # 3. Model Error Residual Profiles
    render_section_header("Benchmarked Model Generalization Audit", "Comparative overview of all cataloged regression checkpoints")

    reg = load_registry()
    trained_models = [v for v in reg.values() if v.get("status") == "trained" and v.get("metrics")]

    if trained_models:
        summary_m = []
        for tm in trained_models:
            m = tm["metrics"]
            summary_m.append({
                "Architecture": tm["base_name"],
                "Target": tm["target_name"],
                "Test R²": m.get("test_r2"),
                "Test MAE": m.get("test_mae"),
                "Val MAE": m.get("val_mae"),
            })

        df_m = pd.DataFrame(summary_m)
        st.dataframe(df_m, use_container_width=True, hide_index=True)
    else:
        st.info("No trained model metrics recorded yet.")
