"""Crystal Visualisation dedicated page for CrystalMind AI.

Provides deep structural exploration, atomic coordination spheres, lattice planes, and 3D crystal inspection.
"""

import streamlit as st
import pandas as pd
from pymatgen.core import Structure
from pymatgen.io.cif import CifParser

from visualization.viewer_3d import create_3d_crystal_figure
from preprocessing.graph_generator import CrystalGraphGenerator
from components.cards import render_metric_card, render_empty_state, render_section_header
from database import db_manager


def render_visualization_page():
    """Render the full 3D Crystal Visualisation page."""
    render_section_header(
        "Crystal Visualisation",
        "Interactive 3D unit cell rendering, lattice vectors, and coordination spheres",
    )

    structure: Optional[Structure] = st.session_state.get("active_structure")
    graph_data = st.session_state.get("active_graph_data")

    # If no active structure in memory, let user select from indexed materials in SQLite
    if structure is None:
        conn = db_manager.get_connection()
        cur = conn.cursor()
        cur.execute("SELECT material_id, formula, crystal_system, space_group_symbol, volume, cif_data FROM materials WHERE cif_data IS NOT NULL LIMIT 50")
        rows = cur.fetchall()
        conn.close()

        if not rows:
            render_empty_state(
                title="3D Visualizer Awaiting Structure",
                description="Upload a CIF file or select a structure from Material Explorer to render an interactive 3D crystal lattice.",
                action_text="Go to Upload Crystal Structure",
            )
            if st.button("Navigate to Upload Page"):
                st.session_state["current_nav"] = "Upload Crystal Structure"
                st.rerun()
            return

        st.markdown("##### Select an Indexed Material to Inspect in 3D:")
        mat_opts = {f"{r['material_id']} - {r['formula']} ({r['crystal_system']}, {r['space_group_symbol'] or 'P1'})": r for r in rows}
        chosen_opt = st.selectbox("Choose Crystal Structure:", list(mat_opts.keys()))

        if chosen_opt:
            row = mat_opts[chosen_opt]
            try:
                parser = CifParser.from_str(row["cif_data"])
                structure = parser.parse_structures(primitive=False)[0]
                generator = CrystalGraphGenerator(cutoff_radius=5.0, max_neighbors=12)
                graph_data = generator.build_graph(structure)
                st.session_data = structure
            except Exception as e:
                st.error(f"Failed to parse structure: {e}")
                return

    # Visualizer Controls Toolbar
    st.markdown(
        f"""
        <div class="cm-card" style="padding: 0.9rem 1.2rem; margin-bottom: 1.2rem;">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
                <div>
                    <span style="font-size: 1.15rem; font-weight: 700; color: #111111;">{structure.composition.reduced_formula}</span>
                    <span style="font-size: 0.85rem; color: #6B7280; margin-left: 12px;">{len(structure)} atoms &bull; Volume: {structure.volume:.2f} Å³</span>
                </div>
                <div style="font-size: 0.8rem; color: #71717A;">
                    Interactive Mode: Rotate, Pan, Zoom with mouse
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tcol1, tcol2, tcol3 = st.columns(3)
    with tcol1:
        show_bonds = st.checkbox("Render Periodic Bonds", value=True)
    with tcol2:
        show_uc = st.checkbox("Render Unit Cell Box", value=True)
    with tcol3:
        atom_scale = st.slider("Atom Radius Scale", min_value=0.5, max_value=2.0, value=1.0, step=0.1)

    fig = create_3d_crystal_figure(
        structure=structure,
        graph_data=graph_data,
        show_bonds=show_bonds,
        show_unit_cell=show_uc,
        atom_scale=atom_scale,
    )
    st.plotly_chart(fig, use_container_width=True, height=620)

    # Detailed Atomic Sites Table
    render_section_header("Atomic Sites & Fractional Coordinates", "Complete basis atom positions within the crystallographic unit cell")

    sites_data = []
    for idx, site in enumerate(structure):
        sites_data.append({
            "Site #": idx + 1,
            "Element": site.specie.symbol,
            "Z": site.specie.Z,
            "Fract X": f"{site.frac_coords[0]:.4f}",
            "Fract Y": f"{site.frac_coords[1]:.4f}",
            "Fract Z": f"{site.frac_coords[2]:.4f}",
            "Cart X (Å)": f"{site.coords[0]:.3f}",
            "Cart Y (Å)": f"{site.coords[1]:.3f}",
            "Cart Z (Å)": f"{site.coords[2]:.3f}",
        })

    st.dataframe(pd.DataFrame(sites_data), use_container_width=True, hide_index=True)
