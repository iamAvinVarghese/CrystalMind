"""Upload Crystal Structure Page for CrystalMind AI.

Supports 3 input workflows:
1. Upload CIF file (.cif) via drag-and-drop or file browser with strict Pymatgen validation.
2. Direct Material ID retrieval from local/JARVIS repository (e.g. JVASP-10, JVASP-90856).
3. Formula Search to resolve and select specific crystalline polymorphs.

Extracts lattice vectors, space group, coordination polyhedra, and compiles GNN graph representations.
"""

import json
import streamlit as st
import pandas as pd
from pymatgen.core import Structure
from pymatgen.io.cif import CifParser

from preprocessing.cif_parser import parse_cif_text_to_atoms, atoms_to_cif_string
from preprocessing.graph_generator import CrystalGraphGenerator
from preprocessing.adapters import GNNGraphAdapters
from visualization.viewer_3d import create_3d_crystal_figure
from components.cards import render_metric_card, render_empty_state, render_section_header
from database import db_manager


def render_upload_page():
    """Render the complete structure input and graph synthesis studio."""
    render_section_header(
        "Upload Crystal Structure",
        "Ingest, validate, and convert crystallography files into multi-architecture GNN graphs",
    )

    # Input Method Selection Tabs
    tab_upload, tab_id, tab_formula = st.tabs([
        "Upload CIF File",
        "Enter JARVIS Material ID",
        "Search by Formula",
    ])

    structure: Optional[Structure] = None
    source_label = ""
    raw_cif_text = ""

    # Tab 1: Upload CIF File
    with tab_upload:
        st.markdown("##### Drag-and-Drop Crystallographic Information File (.cif)")
        uploaded_file = st.file_uploader(
            "Choose a CIF file",
            type=["cif"],
            help="Standard CIF format containing lattice dimensions and atomic fractional coordinates.",
            label_visibility="collapsed",
        )
        if uploaded_file is not None:
            cif_bytes = uploaded_file.read()
            raw_cif_text = cif_bytes.decode("utf-8", errors="replace")
            try:
                parser = CifParser.from_str(raw_cif_text)
                structs = parser.parse_structures(primitive=False)
                if len(structs) > 0:
                    structure = structs[0]
                    source_label = f"Uploaded File: {uploaded_file.name}"
                    st.success(f"Validated structure: {structure.composition.reduced_formula} ({len(structure)} atoms)")
                else:
                    st.error("Invalid CIF: No valid atomic coordinates or crystal symmetry found in file.")
            except Exception as e:
                st.error(f"CIF Parsing Error: {str(e)}")

    # Tab 2: Material ID Lookup
    with tab_id:
        st.markdown("##### Query Material by Canonical Identifier")
        col_id_in, col_id_btn = st.columns([3, 1])
        with col_id_in:
            search_jid = st.text_input("Enter Material ID:", placeholder="e.g. JVASP-10, JVASP-90856, JVASP-86097")
        with col_id_btn:
            st.markdown("<div style='height: 1.85rem;'></div>", unsafe_allow_html=True)
            fetch_btn = st.button("Fetch Structure", use_container_width=True)

        if fetch_btn and search_jid.strip():
            target_jid = search_jid.strip().upper()
            # 1. Search database
            conn = db_manager.get_connection()
            cur = conn.cursor()
            cur.execute("SELECT * FROM materials WHERE material_id = ?", (target_jid,))
            row = cur.fetchone()
            conn.close()

            if row and row["cif_data"]:
                try:
                    parser = CifParser.from_str(row["cif_data"])
                    structure = parser.parse_structures(primitive=False)[0]
                    source_label = f"Local Repository: {target_jid}"
                    raw_cif_text = row["cif_data"]
                    st.success(f"Retrieved {target_jid} from local database: {structure.composition.reduced_formula}")
                except Exception as e:
                    st.error(f"Could not parse stored CIF: {e}")
            else:
                # 2. Query JARVIS dataset
                from services.data_service import load_raw_dataset
                raw_data, _ = load_raw_dataset(max_records=5000)
                matched = next((x for x in raw_data if x.get("jid") == target_jid), None)
                if matched:
                    from jarvis.core.atoms import Atoms
                    atoms = Atoms.from_dict(matched["atoms"])
                    raw_cif_text = atoms_to_cif_string(atoms, with_spg_info=False)
                    structure = Structure(
                        lattice=atoms.lattice.matrix,
                        species=atoms.elements,
                        coords=atoms.frac_coords,
                    )
                    source_label = f"JARVIS-DFT 3D: {target_jid}"
                    st.success(f"Retrieved {target_jid} from JARVIS-DFT: {structure.composition.reduced_formula}")
                else:
                    st.warning(f"Material ID '{target_jid}' not found. Please verify the ID or check the Dataset Explorer.")

    # Tab 3: Formula Search & Polymorph Resolution
    with tab_formula:
        st.markdown("##### Search by Chemical Formula (Polymorph Resolution)")
        col_f_in, col_f_btn = st.columns([3, 1])
        with col_f_in:
            search_formula = st.text_input("Enter Formula:", placeholder="e.g. TiO2, VSe2, Si, GaAs")
        with col_f_btn:
            st.markdown("<div style='height: 1.85rem;'></div>", unsafe_allow_html=True)
            search_f_btn = st.button("Search Polymorphs", use_container_width=True)

        if (search_f_btn or search_formula) and search_formula.strip():
            clean_f = search_formula.strip().lower()
            conn = db_manager.get_connection()
            cur = conn.cursor()
            cur.execute("SELECT material_id, formula, crystal_system, space_group_symbol, volume, cif_data FROM materials WHERE LOWER(formula) = ?", (clean_f,))
            rows = cur.fetchall()
            conn.close()

            if rows:
                st.markdown(f"<p style='font-size:0.85rem; color:#6B7280;'>Found {len(rows)} matching crystalline forms:</p>", unsafe_allow_html=True)
                options = {f"{r['material_id']} - {r['formula']} ({r['crystal_system']}, {r['space_group_symbol'] or 'P1'}, Vol: {r['volume']:.1f} Å³)": r for r in rows}
                selected_opt = st.selectbox("Select Structure:", options=list(options.keys()))
                if selected_opt:
                    chosen_row = options[selected_opt]
                    if chosen_row["cif_data"]:
                        parser = CifParser.from_str(chosen_row["cif_data"])
                        structure = parser.parse_structures(primitive=False)[0]
                        source_label = f"Selected Polymorph: {chosen_row['material_id']}"
                        raw_cif_text = chosen_row["cif_data"]
            else:
                st.info(f"No records found for formula '{search_formula}'. Try querying by Material ID or uploading a CIF.")

    st.markdown("<hr/>", unsafe_allow_html=True)

    # If no structure is loaded yet, show clear empty state
    if structure is None:
        render_empty_state(
            title="Awaiting Crystal Structure Input",
            description="Upload a .cif file, query a JARVIS ID (e.g. JVASP-10), or search a formula above to compute unit cell geometry, coordinate polyhedra, and build GNN graph representations.",
            action_text="Awaiting Structure Input",
        )
        return

    # Store active structure in session state for cross-page persistence
    st.session_state["active_structure"] = structure
    st.session_state["active_cif_text"] = raw_cif_text
    st.session_state["active_source_label"] = source_label

    # Graph Hyperparameters
    with st.expander("GNN Graph Hyperparameters", expanded=False):
        pcol1, pcol2 = st.columns(2)
        with pcol1:
            cutoff = st.slider("Radial Neighbor Cutoff (Å)", min_value=3.0, max_value=8.0, value=5.0, step=0.5)
        with pcol2:
            max_nbr = st.slider("Max Neighbors per Site", min_value=4, max_value=24, value=12, step=1)

    # 1. Compile Graph
    generator = CrystalGraphGenerator(cutoff_radius=cutoff, max_neighbors=max_nbr)
    graph_data = generator.build_graph(structure)
    st.session_state["active_graph_data"] = graph_data
    struct_info = graph_data["structure_info"]

    # 2. Structure Summary Cards
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_metric_card(
            label="Formula",
            value=struct_info["formula"],
            subtext=f"{struct_info['crystal_system']} System",
            badge="Composition",
        )
    with m2:
        render_metric_card(
            label="Atoms / Unit Cell",
            value=str(struct_info["num_atoms"]),
            subtext=f"{len(struct_info['elements'])} Element species",
            badge="Sites",
        )
    with m3:
        render_metric_card(
            label="Space Group",
            value=struct_info["space_group_symbol"],
            subtext=f"No. {struct_info['space_group_number']}",
            badge="Symmetry",
        )
    with m4:
        render_metric_card(
            label="Graph Edges",
            value=f"{graph_data['num_edges']:,}",
            subtext=f"Cutoff: {cutoff} Å (PBC)",
            badge="Topology",
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # 3. Two-Column Layout: 3D Visualization & Crystallographic Parameters
    col_3d, col_details = st.columns([1.3, 1.0])

    with col_3d:
        render_section_header("3D Crystal Lattice Visualizer", "Interactive unit cell, atomic sites, and periodic bonds")
        c_ctrl1, c_ctrl2 = st.columns(2)
        with c_ctrl1:
            show_bonds = st.checkbox("Show Periodic Bonds", value=True)
        with c_ctrl2:
            show_unit_cell = st.checkbox("Show Unit Cell Box", value=True)

        fig_3d = create_3d_crystal_figure(
            structure=structure,
            graph_data=graph_data,
            show_bonds=show_bonds,
            show_unit_cell=show_unit_cell,
        )
        st.plotly_chart(fig_3d, use_container_width=True)

    with col_details:
        render_section_header("Lattice Parameters & Geometry", "Exact unit cell vectors and angles")
        lp = struct_info["lattice_parameters"]
        df_lattice = pd.DataFrame([
            {"Parameter": "Length a", "Value": f"{lp['a']:.4f} Å"},
            {"Parameter": "Length b", "Value": f"{lp['b']:.4f} Å"},
            {"Parameter": "Length c", "Value": f"{lp['c']:.4f} Å"},
            {"Parameter": "Angle α", "Value": f"{lp['alpha']:.2f}°"},
            {"Parameter": "Angle β", "Value": f"{lp['beta']:.2f}°"},
            {"Parameter": "Angle γ", "Value": f"{lp['gamma']:.2f}°"},
            {"Parameter": "Unit Cell Volume", "Value": f"{struct_info['volume']:.3f} Å³"},
            {"Parameter": "Crystal Density", "Value": f"{struct_info['density']:.3f} g/cm³"},
        ])
        st.dataframe(df_lattice, use_container_width=True, hide_index=True)

        # Download Processed Structure Info & CIF
        st.markdown("##### Export Structure & Graph Data")
        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            if raw_cif_text:
                st.download_button(
                    label="Download CIF",
                    data=raw_cif_text,
                    file_name=f"{struct_info['formula']}_structure.cif",
                    mime="chemical/x-cif",
                    use_container_width=True,
                )
        with dl_col2:
            meta_json = json.dumps(struct_info, indent=2)
            st.download_button(
                label="Download JSON Metadata",
                data=meta_json,
                file_name=f"{struct_info['formula']}_metadata.json",
                mime="application/json",
                use_container_width=True,
            )

    st.markdown("<hr/>", unsafe_allow_html=True)

    # 4. Multi-Architecture GNN Preprocessing Adapters
    render_section_header("Multi-Architecture GNN Preprocessing Adapters", "Compatibility matrix for crystal graph neural architectures")

    selected_arch = st.selectbox(
        "Select Target GNN Architecture:",
        options=["CGCNN", "ALIGNN", "MEGNet", "SchNet", "M3GNet", "GAT"],
        help="Select a model architecture to inspect the adapted tensor representations.",
    )

    if selected_arch == "CGCNN":
        cgcnn_graph = GNNGraphAdapters.to_cgcnn(graph_data)
        st.markdown(
            f"""
            <div class="cm-card">
                <b>CGCNN Graph Format (Xie & Grossman, 2018)</b><br>
                <span style="color:#6B7280; font-size:0.85rem;">
                &bull; Atom Feature Tensor: <span class="cm-mono">{tuple(cgcnn_graph['atom_fea'].shape)}</span> (Atomic number & physical embeddings)<br>
                &bull; Neighbor Feature Tensor: <span class="cm-mono">{tuple(cgcnn_graph['nbr_fea'].shape)}</span> (Expanded Gaussian RBF distances)<br>
                &bull; Neighbor Index Tensor: <span class="cm-mono">{tuple(cgcnn_graph['nbr_fea_idx'].shape)}</span> (Target atomic site indices)
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    elif selected_arch == "ALIGNN":
        alignn_graph = GNNGraphAdapters.to_alignn(graph_data)
        st.markdown(
            f"""
            <div class="cm-card">
                <b>ALIGNN Graph Format (Choudhary & DeCost, 2021)</b><br>
                <span style="color:#6B7280; font-size:0.85rem;">
                &bull; Atom Graph: <span class="cm-mono">{tuple(alignn_graph['atom_graph']['x'].shape)}</span> nodes, <span class="cm-mono">{alignn_graph['atom_graph']['edge_index'].shape[1]}</span> bond edges<br>
                &bull; Line Graph: <span class="cm-mono">{alignn_graph['line_graph']['num_bonds']}</span> bond nodes, <span class="cm-mono">{alignn_graph['line_graph']['line_edge_index'].shape[1]}</span> triplet angle edges<br>
                &bull; Bond Angles Tensor: <span class="cm-mono">{tuple(alignn_graph['line_graph']['bond_angles'].shape)}</span> (Cosine angles in radians)
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    elif selected_arch == "MEGNet":
        megnet_graph = GNNGraphAdapters.to_megnet(graph_data)
        st.markdown(
            f"""
            <div class="cm-card">
                <b>MEGNet Graph Format (Chen et al., 2019)</b><br>
                <span style="color:#6B7280; font-size:0.85rem;">
                &bull; Node Attributes: <span class="cm-mono">{tuple(megnet_graph['node_features'].shape)}</span><br>
                &bull; Edge Attributes: <span class="cm-mono">{tuple(megnet_graph['edge_features'].shape)}</span><br>
                &bull; Global State Vector (Volume, Density, Size): <span class="cm-mono">{megnet_graph['state_features'].tolist()}</span>
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    elif selected_arch == "SchNet":
        schnet_graph = GNNGraphAdapters.to_schnet(graph_data)
        st.markdown(
            f"""
            <div class="cm-card">
                <b>SchNet Graph Format (Schütt et al., 2018)</b><br>
                <span style="color:#6B7280; font-size:0.85rem;">
                &bull; Continuous Cartesian Coordinates `pos`: <span class="cm-mono">{tuple(schnet_graph['pos'].shape)}</span><br>
                &bull; Nuclear Charges `z`: <span class="cm-mono">{tuple(schnet_graph['z'].shape)}</span><br>
                &bull; Interatomic Euclidean Distances: <span class="cm-mono">{tuple(schnet_graph['edge_distances'].shape)}</span>
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    elif selected_arch == "M3GNet":
        m3gnet_graph = GNNGraphAdapters.to_m3gnet(graph_data)
        st.markdown(
            f"""
            <div class="cm-card">
                <b>M3GNet Graph Format (Chen & Ong, 2022)</b><br>
                <span style="color:#6B7280; font-size:0.85rem;">
                &bull; Cutoff Envelope Vector: <span class="cm-mono">{tuple(m3gnet_graph['cutoff_envelope'].shape)}</span> (Polynomial 5th-order envelope)<br>
                &bull; 3x3 Lattice Matrix: <span class="cm-mono">{tuple(m3gnet_graph['lattice_matrix'].shape)}</span>
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    elif selected_arch == "GAT":
        gat_graph = GNNGraphAdapters.to_gat(graph_data)
        st.markdown(
            f"""
            <div class="cm-card">
                <b>GAT / PyTorch Geometric Data Format</b><br>
                <span style="color:#6B7280; font-size:0.85rem;">
                &bull; Node Feature Matrix `x`: <span class="cm-mono">{tuple(gat_graph['x'].shape)}</span><br>
                &bull; Graph Adjacency `edge_index`: <span class="cm-mono">{tuple(gat_graph['edge_index'].shape)}</span><br>
                &bull; Edge Attribute Matrix `edge_attr`: <span class="cm-mono">{tuple(gat_graph['edge_attr'].shape)}</span>
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("##### Next Research Step:")
    col_nav1, col_nav2 = st.columns([1, 1])
    with col_nav1:
        if st.button("Proceed to AI Predictions ->", use_container_width=True):
            st.session_state["redirect_page"] = "AI Predictions"
            st.rerun()
    with col_nav2:
        if st.button("Inspect in Dedicated 3D Viewer ->", use_container_width=True):
            st.session_state["redirect_page"] = "Crystal Visualisation"
            st.rerun()

