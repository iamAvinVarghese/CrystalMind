"""Dataset Explorer Page for CrystalMind AI.

Displays comprehensive dataset diagnostics, missing-value analytics, property distributions,
elemental distributions, search & filtering, and processed CSV export in strict minimal B&W style.
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from preprocessing.constants import PROPERTY_METADATA, DATASET_NAME, DATASET_DOI, DATASET_SOURCE_URL
from services.data_service import (
    get_dataset_status,
    load_raw_dataset,
    load_from_custom_file,
    sync_raw_cache_to_local,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
)
from preprocessing.pipeline import (
    process_raw_records,
    save_processed_dataset,
    sync_processed_to_database,
)
from components.cards import render_metric_card, render_empty_state, render_section_header


def render_dataset_status_panel(status_info: dict):
    """Render the dataset state indicator panel."""
    status = status_info.get("status", "Not downloaded")
    raw_mb = status_info.get("raw_size_mb", 0.0)

    status_badge_class = "cm-badge-dark" if status in ("Processed", "Available") else "cm-badge"

    html = f"""
    <div class="cm-card" style="margin-bottom: 1.5rem;">
        <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 10px;">
            <div>
                <div style="display: flex; align-items: center; gap: 8px;">
                    <span style="font-size: 1rem; font-weight: 600; color: #111111;">Primary Dataset: {DATASET_NAME}</span>
                    <span class="{status_badge_class}">Status: {status}</span>
                </div>
                <div style="font-size: 0.82rem; color: #6B7280; margin-top: 0.3rem;">
                    Source: <a href="{DATASET_SOURCE_URL}" target="_blank" style="color: #111111; text-decoration: underline;">NIST JARVIS-DFT Repository</a> &bull; DOI: <a href="{DATASET_DOI}" target="_blank" style="color: #6B7280;">10.1016/j.commatsci.2025.114063</a>
                </div>
            </div>
            <div style="text-align: right;">
                <span style="font-size: 0.78rem; color: #6B7280; text-transform: uppercase; font-weight: 600;">Raw Cache</span>
                <div style="font-size: 1.1rem; font-weight: 700; color: #111111;">{raw_mb:.1f} MB</div>
            </div>
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_dataset_explorer_page():
    """Render the full interactive Dataset Explorer page."""
    render_section_header("Dataset Explorer", "Examine tabular properties, correlation metrics, and materials distributions")

    status_info = get_dataset_status()
    render_dataset_status_panel(status_info)

    # Ingestion & Preprocessing Controls
    with st.expander("Dataset Acquisition & Pipeline Management", expanded=False):
        col_ctrl1, col_ctrl2 = st.columns([1.2, 1.0])

        with col_ctrl1:
            st.markdown("##### Ingest JARVIS-DFT 3D Dataset")
            st.caption("Retrieve official 3D dataset from NIST/Figshare repository or load cached raw data.")
            max_limit = st.select_slider(
                "Processing Record Limit (for responsive exploration)",
                options=[500, 1000, 2500, 5000, 10000, 25000, 50000, 93902],
                value=2500,
            )
            c1, c2 = st.columns(2)
            with c1:
                if st.button("Process & Clean Records", use_container_width=True):
                    prog_bar = st.progress(0, text="Initializing dataset loader...")
                    status_text = st.empty()

                    def update_prog(fraction, text):
                        prog_bar.progress(int(fraction * 100), text=text)

                    # Ensure local raw exists
                    sync_raw_cache_to_local()
                    raw_data, err = load_raw_dataset(max_records=max_limit, progress_callback=update_prog)

                    if err:
                        st.error(f"Error loading raw data: {err}")
                    else:
                        status_text.info(f"Preprocessing {len(raw_data):,} structures...")
                        df_clean, stats = process_raw_records(
                            raw_data, generate_cif=False, progress_callback=update_prog
                        )
                        csv_path = save_processed_dataset(df_clean, stats)
                        synced = sync_processed_to_database(df_clean, limit=1000)
                        prog_bar.progress(100, text="Processing completed.")
                        st.success(f"Successfully processed {len(df_clean):,} records and synced {synced} to database.")
                        st.rerun()

            with c2:
                if st.button("Sync Raw Cache", use_container_width=True):
                    copied = sync_raw_cache_to_local()
                    if copied:
                        st.success(f"Raw cache synced to: {copied}")
                    else:
                        st.info("No raw cache found to copy.")
                    st.rerun()

        with col_ctrl2:
            st.markdown("##### Custom Local Dataset")
            st.caption("Provide an absolute path to a local .json or .zip JARVIS dataset archive.")
            custom_path = st.text_input("File path:", placeholder="D:/path/to/dataset.json")
            if st.button("Load Custom Dataset", use_container_width=True):
                if custom_path and os.path.exists(custom_path):
                    custom_records, c_err = load_from_custom_file(custom_path)
                    if c_err:
                        st.error(c_err)
                    else:
                        st.success(f"Loaded {len(custom_records):,} records from custom file.")
                        st.rerun()
                else:
                    st.warning("Please provide a valid, existing file path.")

    # Check for processed CSV data
    processed_csv = os.path.join(PROCESSED_DATA_DIR, "jarvis_3d_processed.csv")
    if not os.path.exists(processed_csv) or os.path.getsize(processed_csv) == 0:
        render_empty_state(
            title="No Processed Dataset Available",
            description="Run the 'Process & Clean Records' pipeline above to extract crystal parameters, space groups, and target properties from the official JARVIS-DFT repository.",
            action_text="Use Preprocessing Controls",
        )
        return

    # Load cleaned dataset
    df = pd.read_csv(processed_csv)

    # 1. High-Level Dataset Metrics
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_metric_card(
            label="Total Clean Records",
            value=f"{len(df):,}",
            subtext="Validated 3D crystals",
            badge="Dataset",
        )
    with m2:
        render_metric_card(
            label="Distinct Formulas",
            value=f"{df['formula'].nunique():,}",
            subtext="Including polymorphs",
            badge="Chemistry",
        )
    with m3:
        render_metric_card(
            label="Band Gap Coverage",
            value=f"{df['band_gap_ev'].notnull().sum():,}",
            subtext=f"{df['band_gap_ev'].notnull().mean()*100:.1f}% valid non-null",
            badge="OptB88vdW",
        )
    with m4:
        render_metric_card(
            label="Elasticity Coverage",
            value=f"{df['bulk_modulus_gpa'].notnull().sum():,}",
            subtext=f"{df['bulk_modulus_gpa'].notnull().mean()*100:.1f}% valid non-null",
            badge="Bulk/Shear",
        )

    st.markdown("<hr/>", unsafe_allow_html=True)

    # 2. Missing-Value Statistics & Property Coverage
    col_stat1, col_stat2 = st.columns([1.1, 1.3])

    with col_stat1:
        render_section_header("Missing Value & Null Analysis", "Completeness auditing across target physical properties")

        prop_cols = [
            ("band_gap_ev", "Band Gap (OptB88vdW)", "eV"),
            ("mbj_band_gap_ev", "MBJ Band Gap", "eV"),
            ("formation_energy_ev_atom", "Formation Energy", "eV/atom"),
            ("energy_above_hull_ev_atom", "Energy Above Hull", "eV/atom"),
            ("bulk_modulus_gpa", "Bulk Modulus", "GPa"),
            ("shear_modulus_gpa", "Shear Modulus", "GPa"),
        ]

        missing_data = []
        for col_name, disp_name, unit in prop_cols:
            if col_name in df.columns:
                valid_count = int(df[col_name].notnull().sum())
                null_count = int(df[col_name].isnull().sum())
                pct = (valid_count / len(df)) * 100
                missing_data.append({
                    "Property": disp_name,
                    "Unit": unit,
                    "Available": valid_count,
                    "Missing": null_count,
                    "Completeness": f"{pct:.1f}%",
                })

        df_missing = pd.DataFrame(missing_data)
        st.dataframe(df_missing, use_container_width=True, hide_index=True)

    with col_stat2:
        render_section_header("Property Completeness Comparison", "Empirical availability across records")
        fig_comp = go.Figure()
        fig_comp.add_trace(
            go.Bar(
                x=[m["Property"] for m in missing_data],
                y=[float(m["Completeness"].replace("%", "")) for m in missing_data],
                marker_color="#18181B",
                name="Completeness %",
            )
        )
        fig_comp.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            font=dict(color="#111111", family="Inter"),
            margin=dict(l=20, r=20, t=30, b=30),
            yaxis=dict(title="Completeness (%)", range=[0, 105], showgrid=True, gridcolor="#F3F4F6"),
            xaxis=dict(tickangle=-25),
        )
        st.plotly_chart(fig_comp, use_container_width=True)

    st.markdown("<hr/>", unsafe_allow_html=True)

    # 3. Chemical & Structural Distributions
    c_dist1, c_dist2 = st.columns(2)

    with c_dist1:
        render_section_header("Crystal System Distribution", "Bravais lattice classification")
        crys_counts = df["crystal_system"].value_counts().reset_index()
        crys_counts.columns = ["Crystal System", "Count"]
        fig_crys = px.bar(
            crys_counts,
            x="Crystal System",
            y="Count",
            color_discrete_sequence=["#18181B"],
        )
        fig_crys.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            font=dict(color="#111111", family="Inter"),
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor="#F3F4F6"),
        )
        st.plotly_chart(fig_crys, use_container_width=True)

    with c_dist2:
        render_section_header("Target Property Distribution", "Empirical distributions for valid physical values")
        selected_prop = st.selectbox(
            "Select Property to Inspect:",
            options=[
                ("band_gap_ev", "Band Gap (eV)"),
                ("formation_energy_ev_atom", "Formation Energy (eV/atom)"),
                ("energy_above_hull_ev_atom", "Energy Above Hull (eV/atom)"),
                ("bulk_modulus_gpa", "Bulk Modulus (GPa)"),
                ("shear_modulus_gpa", "Shear Modulus (GPa)"),
                ("volume", "Unit Cell Volume (Å³)"),
            ],
            format_func=lambda x: x[1],
        )

        col_key, col_title = selected_prop
        sub_series = df[col_key].dropna()

        if not sub_series.empty:
            fig_prop = px.histogram(
                df,
                x=col_key,
                nbins=30,
                color_discrete_sequence=["#27272A"],
            )
            fig_prop.update_layout(
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                font=dict(color="#111111", family="Inter"),
                margin=dict(l=20, r=20, t=20, b=20),
                xaxis=dict(title=col_title, showgrid=True, gridcolor="#F3F4F6"),
                yaxis=dict(title="Record Count", showgrid=True, gridcolor="#F3F4F6"),
            )
            st.plotly_chart(fig_prop, use_container_width=True)
        else:
            render_empty_state(
                title=f"No Values for {col_title}",
                description="Selected property contains no non-null measurements in the current slice.",
            )

    st.markdown("<hr/>", unsafe_allow_html=True)

    # 4. Material Search, Filtering & Dataset Preview
    render_section_header("Material Search & Filter Console", "Query records by formula, space group, element, or property ranges")

    fcol1, fcol2, fcol3 = st.columns(3)
    with fcol1:
        search_query = st.text_input("Formula or Material ID Search:", placeholder="e.g. JVASP-10, TiO2, Si")
    with fcol2:
        selected_systems = st.multiselect(
            "Filter by Crystal System:",
            options=sorted([s for s in df["crystal_system"].unique() if s]),
        )
    with fcol3:
        filter_metal_semicond = st.selectbox(
            "Electronic Character:",
            options=["All", "Metals (E_g = 0 eV)", "Semiconductors & Insulators (E_g > 0 eV)"],
        )

    # Apply Filters
    filtered_df = df.copy()

    if search_query and search_query.strip():
        q = search_query.strip().lower()
        filtered_df = filtered_df[
            filtered_df["formula"].str.lower().str.contains(q, na=False)
            | filtered_df["material_id"].str.lower().str.contains(q, na=False)
            | filtered_df["elements"].str.lower().str.contains(q, na=False)
        ]

    if selected_systems:
        filtered_df = filtered_df[filtered_df["crystal_system"].isin(selected_systems)]

    if filter_metal_semicond == "Metals (E_g = 0 eV)":
        filtered_df = filtered_df[filtered_df["band_gap_ev"] == 0.0]
    elif filter_metal_semicond == "Semiconductors & Insulators (E_g > 0 eV)":
        filtered_df = filtered_df[filtered_df["band_gap_ev"] > 0.0]

    st.markdown(
        f"<p style='font-size: 0.85rem; color: #6B7280;'>Displaying <b>{len(filtered_df):,}</b> matching records of <b>{len(df):,}</b> total.</p>",
        unsafe_allow_html=True,
    )

    # Display Table
    preview_cols = [
        "material_id",
        "formula",
        "crystal_system",
        "space_group_symbol",
        "volume",
        "density",
        "band_gap_ev",
        "formation_energy_ev_atom",
        "energy_above_hull_ev_atom",
        "bulk_modulus_gpa",
        "shear_modulus_gpa",
    ]
    preview_cols = [c for c in preview_cols if c in filtered_df.columns]

    st.dataframe(
        filtered_df[preview_cols],
        use_container_width=True,
        hide_index=True,
        height=380,
    )

    # Download Button
    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Processed Dataset (CSV)",
        data=csv_bytes,
        file_name="crystalmind_jarvis_processed.csv",
        mime="text/csv",
    )
