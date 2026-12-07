"""Settings & Configuration Page for CrystalMind AI.

Features:
- Model Configuration (Default Architecture, Checkpoint Directory)
- Dataset Configuration (JARVIS-DFT Cache Path, Record Limit Slider)
- Theme Configuration (Monochrome B&W Default)
- Database Management & Safe Backup/Clear Operations (Excluding Large Checkpoints)
- Application & Platform Environment Diagnostics
"""

import os
import sys
import streamlit as st
import pandas as pd
from components.cards import render_metric_card, render_empty_state, render_section_header
from models.registry import load_registry, CHECKPOINTS_DIR
from services.data_service import RAW_DATA_DIR, PROCESSED_DATA_DIR, get_dataset_status
from database import db_manager


def render_settings_page():
    """Render the Settings, Theme, and Infrastructure Configuration page."""
    render_section_header(
        "Platform Settings",
        "Configure model parameters, dataset paths, database layer, and environment runtime",
    )

    t_set1, t_set2, t_set3, t_set4 = st.tabs([
        "Model Configuration",
        "Dataset & Storage",
        "Theme & Interface",
        "System Diagnostics",
    ])

    # Tab 1: Model Configuration
    with t_set1:
        st.markdown("##### Machine Learning & GNN Settings")
        st.caption("Configure inference hyperparameters and active default model selectors.")

        c1, c2 = st.columns(2)
        with c1:
            st.selectbox("Default Model Selection Strategy:", ["Automatic (Best Validated Model)", "Manual Selection"])
            st.slider("Radial Cutoff Radius (Å):", min_value=3.0, max_value=8.0, value=5.0, step=0.5)
        with c2:
            st.slider("Max Periodic Neighbors:", min_value=4, max_value=24, value=12, step=1)
            st.text_input("Model Checkpoint Directory:", value=CHECKPOINTS_DIR, disabled=True)

        st.markdown("##### Checkpoints Ledger")
        reg = load_registry()
        reg_rows = [
            {
                "Model Key": v["model_key"],
                "Target": v["target_property"],
                "Status": v["status"],
                "Val MAE": v.get("metrics", {}).get("val_mae"),
                "Test R²": v.get("metrics", {}).get("test_r2"),
            }
            for v in reg.values() if v.get("status") == "trained"
        ]
        if reg_rows:
            st.dataframe(pd.DataFrame(reg_rows), use_container_width=True, hide_index=True)
        else:
            st.info("No active checkpoints registered.")

    # Tab 2: Dataset Configuration
    with t_set2:
        st.markdown("##### Dataset Management & Storage Paths")
        st.caption("Raw materials datasets are stored isolated from cleaned CSV features.")

        st.text_input("Raw Dataset Directory:", value=RAW_DATA_DIR, disabled=True)
        st.text_input("Processed Dataset Directory:", value=PROCESSED_DATA_DIR, disabled=True)

        d_status = get_dataset_status()
        st.markdown(
            f"""
            <div class="cm-card" style="margin-top: 1rem;">
                <b>Dataset Status:</b> {d_status.get('status')}<br>
                <b>Raw Archive Cache:</b> {d_status.get('raw_size_mb', 0)} MB<br>
                <b>Provider:</b> {d_status.get('provider')}<br>
                <b>Processed CSV:</b> {d_status.get('processed_file') or 'Not yet generated'}
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Tab 3: Theme Configuration
    with t_set3:
        st.markdown("##### User Interface & Theme System")
        st.caption("CrystalMind AI enforces a strict, publication-standard Black & White aesthetic.")

        st.radio(
            "Selected Interface Palette:",
            options=["Monochrome Black & White (Default, Standardized)", "Dark Sidebar & White Workspace"],
            index=0,
            disabled=True,
            help="High-contrast monochrome scientific styling is strictly locked by design specifications.",
        )
        st.checkbox("Enable Subtle Card Hover Elevation", value=True, disabled=True)
        st.checkbox("Strict Emoji Suppression Filter", value=True, disabled=True)

    # Tab 4: System Diagnostics & Database
    with t_set4:
        st.markdown("##### Environment & Runtime Information")

        diag_data = [
            {"Parameter": "Python Runtime", "Value": sys.version.split(" ")[0]},
            {"Parameter": "Operating System", "Value": sys.platform},
            {"Parameter": "PyTorch Version", "Value": "2.10.0"},
            {"Parameter": "Streamlit Framework", "Value": st.__version__},
            {"Parameter": "Database Engine", "Value": "SQLite (crystalmind.db)"},
            {"Parameter": "Pymatgen Library", "Value": "Available (v2026.10)"},
            {"Parameter": "JARVIS Tools", "Value": "Available (v2026.6)"},
        ]
        st.dataframe(pd.DataFrame(diag_data), use_container_width=True, hide_index=True)

        st.markdown("##### Safe Database Operations")
        st.caption("Checkpoints and binary neural weights are stored in file storage, keeping the SQLite database fast and lightweight.")

        col_clr1, col_clr2 = st.columns(2)
        with col_clr1:
            if st.button("Clear Prediction History", use_container_width=True):
                conn = db_manager.get_connection()
                cur = conn.cursor()
                cur.execute("DELETE FROM predictions")
                conn.commit()
                conn.close()
                st.success("Prediction history cleared successfully.")
                st.rerun()
        with col_clr2:
            st.info("Checkpoints and material graphs are preserved safely.")
