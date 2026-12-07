"""Material Explorer Page for CrystalMind AI.

Allows:
- Querying by Material ID (e.g. JVASP-10, JVASP-90856)
- Querying by Formula (e.g. VSe2, TiO2, Si)
- Filtering by crystal system, space group, element constituents, density range
- Inspecting lattice vectors, unit cell volume, and atomic site coordinates
- Quick-action buttons to directly push inspected material to 3D Visualizer or AI Predictions
"""

import streamlit as st
import pandas as pd
import json
from database import db_manager
from components.cards import render_metric_card, render_empty_state, render_section_header
from pymatgen.core import Structure
from pymatgen.io.cif import CifParser
from preprocessing.graph_generator import CrystalGraphGenerator


def render_material_explorer_page():
    """Render the Material Explorer catalog and detail inspector."""
    render_section_header(
        "Material Explorer",
        "Browse, filter, and inspect crystallographic parameters and properties of cataloged compounds",
    )

    conn = db_manager.get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM materials ORDER BY id DESC")
    rows = cur.fetchall()
    conn.close()

    if not rows:
        render_empty_state(
            title="Material Catalog Empty",
            description="Process dataset records from the Dataset Explorer or upload a CIF to populate the catalog.",
            action_text="Go to Dataset Explorer",
        )
        if st.button("Open Dataset Explorer"):
            st.session_state["current_nav"] = "Dataset Explorer"
            st.rerun()
        return

    df = pd.DataFrame([dict(r) for r in rows])

    # Search & Filter Controls
    col_s1, col_s2, col_s3 = st.columns([1.5, 1.2, 1.2])

    with col_s1:
        search_query = st.text_input("Search Formula or Material ID:", placeholder="e.g. JVASP-10, VSe2, Si, Cu")
    with col_s2:
        crys_systems = ["All"] + sorted([s for s in df["crystal_system"].dropna().unique() if s])
        selected_crys = st.selectbox("Crystal System Filter:", crys_systems)
    with col_s3:
        max_density = float(df["density"].max()) if "density" in df.columns and df["density"].notnull().any() else 20.0
        density_range = st.slider("Max Density (g/cm³):", min_value=1.0, max_value=max(5.0, max_density), value=max_density)

    # Apply Filters
    filtered_df = df.copy()
    if search_query and search_query.strip():
        q = search_query.strip().lower()
        filtered_df = filtered_df[
            filtered_df["formula"].str.lower().str.contains(q, na=False)
            | filtered_df["material_id"].str.lower().str.contains(q, na=False)
        ]

    if selected_crys != "All":
        filtered_df = filtered_df[filtered_df["crystal_system"] == selected_crys]

    if "density" in filtered_df.columns:
        filtered_df = filtered_df[
            filtered_df["density"].isnull() | (filtered_df["density"] <= density_range)
        ]

    st.markdown(
        f"<p style='font-size: 0.85rem; color: #6B7280;'>Displaying <b>{len(filtered_df):,}</b> of <b>{len(df):,}</b> indexed materials.</p>",
        unsafe_allow_html=True,
    )

    col_list, col_inspect = st.columns([1.2, 1.4])

    with col_list:
        st.markdown("##### Catalog Records")
        display_cols = ["material_id", "formula", "crystal_system", "volume", "density"]
        display_cols = [c for c in display_cols if c in filtered_df.columns]

        selected_material_id = st.selectbox(
            "Select Material to Inspect:",
            options=filtered_df["material_id"].tolist(),
            format_func=lambda mid: f"{mid} - {filtered_df.loc[filtered_df['material_id'] == mid, 'formula'].values[0]} ({filtered_df.loc[filtered_df['material_id'] == mid, 'crystal_system'].values[0]})",
        )

        st.dataframe(
            filtered_df[display_cols],
            use_container_width=True,
            hide_index=True,
            height=420,
        )

    with col_inspect:
        if selected_material_id:
            mat_row = filtered_df[filtered_df["material_id"] == selected_material_id].iloc[0]

            render_section_header(f"{mat_row['material_id']} &bull; {mat_row['formula']}", "Crystallographic Parameters")

            # Metric row
            ic1, ic2, ic3 = st.columns(3)
            with ic1:
                render_metric_card("System", str(mat_row["crystal_system"] or "Unknown"), f"Spg: {mat_row.get('space_group_symbol') or 'P1'}", "Symmetry")
            with ic2:
                render_metric_card("Volume", f"{float(mat_row['volume']):.2f} Å³" if pd.notnull(mat_row['volume']) else "N/A", "Unit Cell Volume", "Metric")
            with ic3:
                render_metric_card("Density", f"{float(mat_row['density']):.2f} g/cm³" if pd.notnull(mat_row.get('density')) else "N/A", "Mass Density", "Physical")

            # Lattice parameters table
            lp_data = [
                {"Axis": "a", "Length (Å)": f"{float(mat_row['lattice_a']):.4f}" if pd.notnull(mat_row.get('lattice_a')) else "N/A", "Angle": f"α = {float(mat_row['lattice_alpha']):.2f}°" if pd.notnull(mat_row.get('lattice_alpha')) else "N/A"},
                {"Axis": "b", "Length (Å)": f"{float(mat_row['lattice_b']):.4f}" if pd.notnull(mat_row.get('lattice_b')) else "N/A", "Angle": f"β = {float(mat_row['lattice_beta']):.2f}°" if pd.notnull(mat_row.get('lattice_beta')) else "N/A"},
                {"Axis": "c", "Length (Å)": f"{float(mat_row['lattice_c']):.4f}" if pd.notnull(mat_row.get('lattice_c')) else "N/A", "Angle": f"γ = {float(mat_row['lattice_gamma']):.2f}°" if pd.notnull(mat_row.get('lattice_gamma')) else "N/A"},
            ]
            st.dataframe(pd.DataFrame(lp_data), use_container_width=True, hide_index=True)

            # Quick Action Buttons
            btn_act1, btn_act2, btn_act3 = st.columns(3)
            with btn_act1:
                if st.button("Render 3D Crystal", use_container_width=True):
                    if mat_row.get("cif_data"):
                        parser = CifParser.from_str(mat_row["cif_data"])
                        st.session_state["active_structure"] = parser.parse_structures(primitive=False)[0]
                        st.session_state["active_source_label"] = mat_row["material_id"]
                        st.session_state["current_nav"] = "Crystal Visualisation"
                        st.rerun()

            with btn_act2:
                if st.button("Predict Properties", use_container_width=True):
                    if mat_row.get("cif_data"):
                        parser = CifParser.from_str(mat_row["cif_data"])
                        st.session_state["active_structure"] = parser.parse_structures(primitive=False)[0]
                        st.session_state["active_source_label"] = mat_row["material_id"]
                        st.session_state["current_nav"] = "AI Predictions"
                        st.rerun()

            with btn_act3:
                if mat_row.get("cif_data"):
                    st.download_button(
                        label="Download CIF",
                        data=mat_row["cif_data"],
                        file_name=f"{mat_row['material_id']}.cif",
                        mime="chemical/x-cif",
                        use_container_width=True,
                    )
