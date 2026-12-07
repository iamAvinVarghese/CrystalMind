"""Interactive 3D Crystal Lattice Visualizer using Plotly.

Renders:
- Atoms as 3D spheres positioned at exact Cartesian coordinates.
- Atomic labels and chemical composition.
- Periodic bonds between neighboring atoms.
- Unit cell boundaries (parallelepiped bounding edges).
- Strict minimalist Black, White, and high-contrast grayscale palette.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import plotly.graph_objects as go
from pymatgen.core import Structure


# Element grayscale mapping to ensure high contrast in a minimalist B&W theme
ELEMENT_SHADES = {
    "H": "#EEEEEE", "C": "#222222", "N": "#666666", "O": "#999999",
    "F": "#BBBBBB", "Si": "#444444", "P": "#555555", "S": "#777777",
    "Ti": "#333333", "V": "#3B3B3B", "Fe": "#2E2E2E", "Cu": "#4A4A4A",
    "Zn": "#525252", "As": "#606060", "Se": "#6E6E6E", "Ag": "#808080",
    "Au": "#111111", "Pt": "#262626", "Bi": "#595959",
}


def get_unit_cell_lines(lattice_matrix: np.ndarray) -> Tuple[List[float], List[float], List[float]]:
    """Compute 12 line segments defining unit cell wireframe box."""
    origin = np.array([0.0, 0.0, 0.0])
    a, b, c = lattice_matrix[0], lattice_matrix[1], lattice_matrix[2]

    vertices = [
        origin,                     # 0
        a,                          # 1
        b,                          # 2
        a + b,                      # 3
        c,                          # 4
        a + c,                      # 5
        b + c,                      # 6
        a + b + c                   # 7
    ]

    edges = [
        (0, 1), (1, 3), (3, 2), (2, 0),  # bottom face
        (4, 5), (5, 7), (7, 6), (6, 4),  # top face
        (0, 4), (1, 5), (2, 6), (3, 7)   # vertical edges
    ]

    x_lines, y_lines, z_lines = [], [], []
    for u, v in edges:
        x_lines.extend([vertices[u][0], vertices[v][0], None])
        y_lines.extend([vertices[u][1], vertices[v][1], None])
        z_lines.extend([vertices[u][2], vertices[v][2], None])

    return x_lines, y_lines, z_lines


def create_3d_crystal_figure(
    structure: Structure,
    graph_data: Optional[Dict[str, Any]] = None,
    show_bonds: bool = True,
    show_unit_cell: bool = True,
    atom_scale: float = 1.0,
) -> go.Figure:
    """Generate high-contrast, interactive 3D crystal visualization figure."""
    fig = go.Figure()

    cart_coords = structure.cart_coords
    species = [str(site.specie.symbol) for site in structure]
    unique_elements = sorted(list(set(species)))

    # 1. Render Atoms by Element group
    for elem in unique_elements:
        indices = [i for i, s in enumerate(species) if s == elem]
        pts = cart_coords[indices]

        color = ELEMENT_SHADES.get(elem, "#3F3F46")
        radius = float(structure[indices[0]].specie.atomic_radius or 1.2) * 12.0 * atom_scale

        hover_texts = [
            f"<b>Atom:</b> {elem} (#{idx+1})<br>"
            f"<b>Position (Å):</b> ({pts[k][0]:.3f}, {pts[k][1]:.3f}, {pts[k][2]:.3f})<br>"
            f"<b>Fractional:</b> ({structure[idx].frac_coords[0]:.3f}, {structure[idx].frac_coords[1]:.3f}, {structure[idx].frac_coords[2]:.3f})"
            for k, idx in enumerate(indices)
        ]

        fig.add_trace(
            go.Scatter3d(
                x=pts[:, 0],
                y=pts[:, 1],
                z=pts[:, 2],
                mode="markers+text",
                name=elem,
                text=[elem for _ in indices],
                textposition="top center",
                textfont=dict(size=9, color="#111111", family="Inter"),
                hovertext=hover_texts,
                hoverinfo="text",
                marker=dict(
                    size=max(8, min(28, radius)),
                    color=color,
                    line=dict(color="#111111", width=1.5),
                    opacity=0.92,
                ),
            )
        )

    # 2. Render Periodic Bonds from Graph Edges
    if show_bonds and graph_data and graph_data.get("edge_index") is not None:
        edge_index = graph_data["edge_index"].numpy()
        edge_vectors = graph_data["edge_vectors"].numpy()
        num_edges = edge_index.shape[1]

        bond_x, bond_y, bond_z = [], [], []

        # Filter duplicates for undirected appearance
        for k in range(num_edges):
            i = edge_index[0, k]
            j = edge_index[1, k]
            if i <= j:
                p_i = cart_coords[i]
                # Neighbor position in PBC coordinate system
                p_j = p_i + edge_vectors[k]
                bond_x.extend([p_i[0], p_j[0], None])
                bond_y.extend([p_i[1], p_j[1], None])
                bond_z.extend([p_i[2], p_j[2], None])

        if len(bond_x) > 0:
            fig.add_trace(
                go.Scatter3d(
                    x=bond_x,
                    y=bond_y,
                    z=bond_z,
                    mode="lines",
                    name="Bonds",
                    line=dict(color="#A1A1AA", width=3.5),
                    hoverinfo="none",
                )
            )

    # 3. Render Unit Cell Bounding Wireframe
    if show_unit_cell:
        uc_x, uc_y, uc_z = get_unit_cell_lines(structure.lattice.matrix)
        fig.add_trace(
            go.Scatter3d(
                x=uc_x,
                y=uc_y,
                z=uc_z,
                mode="lines",
                name="Unit Cell",
                line=dict(color="#18181B", width=2, dash="solid"),
                hoverinfo="none",
            )
        )

    # Camera & Layout styling
    fig.update_layout(
        scene=dict(
            xaxis=dict(
                title="X (Å)",
                backgroundcolor="#FFFFFF",
                gridcolor="#E5E7EB",
                showbackground=True,
                zerolinecolor="#9CA3AF",
            ),
            yaxis=dict(
                title="Y (Å)",
                backgroundcolor="#FFFFFF",
                gridcolor="#E5E7EB",
                showbackground=True,
                zerolinecolor="#9CA3AF",
            ),
            zaxis=dict(
                title="Z (Å)",
                backgroundcolor="#FFFFFF",
                gridcolor="#E5E7EB",
                showbackground=True,
                zerolinecolor="#9CA3AF",
            ),
            aspectmode="data",
        ),
        paper_bgcolor="#FFFFFF",
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(
            yanchor="top",
            y=0.95,
            xanchor="left",
            x=0.02,
            bgcolor="rgba(255, 255, 255, 0.8)",
            bordercolor="#E5E7EB",
            borderwidth=1,
            font=dict(family="Inter", size=10, color="#111111"),
        ),
    )

    return fig
