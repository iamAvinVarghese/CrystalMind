"""Crystallographic Information File (CIF) and Structure Conversion Utilities.

Uses pymatgen and jarvis-tools for bidirectional CIF parsing, validation, and serialization.
"""

import io
from typing import Optional, Tuple
from jarvis.core.atoms import Atoms
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter, CifParser


def atoms_to_cif_string(atoms: Atoms, with_spg_info: bool = True) -> str:
    """Generate standardized CIF string using pymatgen structure serialization for maximum compatibility."""
    try:
        lattice = atoms.lattice.matrix
        species = atoms.elements
        coords = atoms.frac_coords
        struct = Structure(lattice, species, coords)
        writer = CifWriter(struct, symprec=0.1 if with_spg_info else None)
        return str(writer)
    except Exception:
        # Fallback manual clean formatting
        output = io.StringIO()
        comp = atoms.composition
        output.write(f"data_{comp.reduced_formula}\n")
        output.write("_symmetry_space_group_name_H-M  'P 1'\n")
        output.write("_symmetry_Int_Tables_number  1\n")

        a, b, c, alpha, beta, gamma = atoms.lattice.parameters
        output.write(f"_cell_length_a       {a:.6f}\n")
        output.write(f"_cell_length_b       {b:.6f}\n")
        output.write(f"_cell_length_c       {c:.6f}\n")
        output.write(f"_cell_angle_alpha    {alpha:.6f}\n")
        output.write(f"_cell_angle_beta     {beta:.6f}\n")
        output.write(f"_cell_angle_gamma    {gamma:.6f}\n\n")

        output.write("loop_\n")
        output.write(" _atom_site_type_symbol\n")
        output.write(" _atom_site_label\n")
        output.write(" _atom_site_fract_x\n")
        output.write(" _atom_site_fract_y\n")
        output.write(" _atom_site_fract_z\n")

        for idx, (elem, coord) in enumerate(zip(atoms.elements, atoms.frac_coords)):
            output.write(f" {elem} {elem}{idx+1} {coord[0]:.6f} {coord[1]:.6f} {coord[2]:.6f}\n")

        return output.getvalue()


def parse_cif_text_to_atoms(cif_text: str) -> Tuple[Optional[Atoms], Optional[str]]:
    """Parse raw CIF string into JARVIS Atoms object using robust pymatgen CifParser."""
    if not cif_text or not cif_text.strip():
        return None, "Empty CIF content provided."
    try:
        parser = CifParser.from_str(cif_text)
        structures = parser.parse_structures(primitive=False)
        if not structures:
            return None, "No valid crystal structure found in CIF."
        struct = structures[0]

        # Convert pymatgen Structure to jarvis Atoms
        lattice_mat = struct.lattice.matrix.tolist()
        elements = [str(sp.symbol) for sp in struct.species]
        frac_coords = struct.frac_coords.tolist()

        atoms = Atoms(lattice_mat=lattice_mat, coords=frac_coords, elements=elements, cartesian=False)
        if atoms.num_atoms == 0:
            return None, "Zero atoms parsed from CIF file."
        return atoms, None
    except Exception as e:
        return None, f"CIF parsing failed: {str(e)}"
