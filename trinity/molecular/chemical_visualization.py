"""
Professional chemical structure visualization.

Draws molecular structures with proper chemical notation including
rings, stereochemistry, functional groups, and side chains.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, FancyArrowPatch
import numpy as np
from typing import Optional, List, Dict, Tuple
import jax.numpy as jnp
from jax import Array
import io
from PIL import Image
import math

from trinity.molecular.molecule_tensors import MoleculeTensor
from trinity.molecular.structure_generation import SMILESGenerator


class ChemicalStructureDrawer:
    """
    Professional chemical structure drawing with proper notation.
    """
    
    def __init__(self):
        """Initialize chemical structure drawer."""
        self.smiles_generator = SMILESGenerator()
        
        # Atom colors (CPK colors)
        self.atom_colors = {
            "C": "#909090",  # Gray
            "N": "#3050F8",  # Blue
            "O": "#FF0D0D",  # Red
            "F": "#90E050",  # Green
            "P": "#FF8000",  # Orange
            "S": "#FFFF30",  # Yellow
            "H": "#FFFFFF",  # White
        }
        
        # Atom radii
        self.atom_radii = {
            "C": 0.7,
            "N": 0.65,
            "O": 0.6,
            "F": 0.5,
            "P": 0.9,
            "S": 1.0,
            "H": 0.3,
        }
        
        # Functional group symbols
        self.functional_groups = {
            "OH": "OH",
            "C=O": "C=O",
            "NH": "NH",
            "NH2": "NH₂",
            "COOH": "COOH",
            "COO": "COO",
        }
    
    def draw_complex_structure(
        self,
        molecule: MoleculeTensor,
        skeletal_type: str = "scaffold",
        size: Tuple[int, int] = (800, 600),
        show_stereochemistry: bool = True,
        save_path: Optional[str] = None,
    ) -> Image.Image:
        """
        Draw complex molecular structure with proper chemical notation.
        
        Args:
            molecule: Molecule tensor
            skeletal_type: Type of structure
            size: Image size (width, height)
            show_stereochemistry: Whether to show stereochemistry
            save_path: Optional path to save image
            
        Returns:
            PIL Image of structure
        """
        # Get structure information
        structure = self.smiles_generator.generate_structure_dict(molecule, skeletal_type)
        atoms = structure["atoms"]
        bonds = structure["bonds"]
        
        # Detect rings and functional groups
        # First check if molecule has structure metadata (from OTR generation)
        if hasattr(molecule, 'structure_metadata') and molecule.structure_metadata.get("has_rings", False):
            # Use stored ring information
            ring_atoms_list = molecule.structure_metadata.get("ring_atoms", [])
            rings = []
            for ring_atoms in ring_atoms_list:
                if len(ring_atoms) >= 3:
                    ring_bonds = []
                    for i in range(len(ring_atoms)):
                        atom1 = ring_atoms[i]
                        atom2 = ring_atoms[(i + 1) % len(ring_atoms)]
                        if atom1 < len(atoms) and atom2 < len(atoms):
                            ring_bonds.append((atom1, atom2))
                    if ring_bonds:
                        rings.append(ring_bonds)
        else:
            # Fallback: detect rings from bonds
            rings = self._detect_rings(atoms, bonds)
        
        functional_groups = self._detect_functional_groups(molecule, atoms)
        
        # Generate coordinates with proper geometry
        coords_2d = self._generate_chemical_coordinates(atoms, bonds, rings, skeletal_type)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(size[0]/100, size[1]/100), dpi=150)
        
        # Calculate bounds
        if coords_2d:
            xs = [c[0] for c in coords_2d]
            ys = [c[1] for c in coords_2d]
            x_min, x_max = min(xs) - 2, max(xs) + 2
            y_min, y_max = min(ys) - 2, max(ys) + 2
            
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
        else:
            ax.set_xlim(-5, 5)
            ax.set_ylim(-5, 5)
        
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_facecolor('#f8f8f8')
        
        # Draw rings first (so bonds appear on top)
        for ring in rings:
            self._draw_ring(ax, ring, coords_2d, atoms)
        
        # Draw bonds
        for bond in bonds:
            i, j = bond
            if i < len(coords_2d) and j < len(coords_2d):
                # Check if this is part of a ring (draw differently)
                is_ring_bond = any((i, j) in ring or (j, i) in ring for ring in rings)
                
                if show_stereochemistry and not is_ring_bond:
                    # Draw with stereochemistry (wedge/dash)
                    self._draw_bond_with_stereochemistry(ax, coords_2d[i], coords_2d[j], i, j, atoms)
                else:
                    # Draw regular bond
                    self._draw_bond(ax, coords_2d[i], coords_2d[j], is_ring_bond)
        
        # Draw atoms
        for i, atom in enumerate(atoms):
            if i < len(coords_2d):
                x, y = coords_2d[i]
                atom_clean = atom.replace("1", "")
                
                # Check if atom has functional group
                func_group = functional_groups.get(i)
                
                self._draw_atom(ax, x, y, atom_clean, func_group)
        
        plt.tight_layout()
        
        # Convert to PIL Image
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight',
                   facecolor='white', edgecolor='none', pad_inches=0.1)
        buf.seek(0)
        img = Image.open(buf)
        img = img.resize(size, Image.Resampling.LANCZOS)
        
        if save_path:
            img.save(save_path)
        
        plt.close(fig)
        
        return img
    
    def _detect_rings(self, atoms: List[str], bonds: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        """Detect ring systems in molecule."""
        rings = []
        
        # Build adjacency list
        adj = {i: [] for i in range(len(atoms))}
        for i, j in bonds:
            adj[i].append(j)
            adj[j].append(i)
        
        # Simple ring detection: find cycles
        visited = set()
        
        def find_cycle(start, current, path, visited_edges):
            if current == start and len(path) > 2:
                return path
            if current in visited:
                return None
            
            visited.add(current)
            for neighbor in adj.get(current, []):
                edge = tuple(sorted([current, neighbor]))
                if edge not in visited_edges:
                    cycle = find_cycle(start, neighbor, path + [neighbor], visited_edges | {edge})
                    if cycle:
                        return cycle
            visited.remove(current)
            return None
        
        # Try to find rings starting from each atom
        for start in range(min(10, len(atoms))):
            cycle = find_cycle(start, start, [start], set())
            if cycle and len(cycle) >= 3:
                ring_bonds = [(cycle[i], cycle[(i+1)%len(cycle)]) for i in range(len(cycle))]
                if ring_bonds not in rings:
                    rings.append(ring_bonds)
        
        return rings
    
    def _detect_functional_groups(self, molecule: MoleculeTensor, atoms: List[str]) -> Dict[int, str]:
        """Detect functional groups in molecule."""
        functional_groups = {}
        features = jnp.mean(molecule.tensor, axis=2)  # (N_atoms, F)
        
        for i in range(min(len(atoms), features.shape[0])):
            hbond_donor = float(features[i, molecule.feature_map["hbond_donor"]])
            hbond_acceptor = float(features[i, molecule.feature_map["hbond_acceptor"]])
            charge = float(features[i, molecule.feature_map["charge"]])
            
            # Detect hydroxyl
            if hbond_donor > 0.8 and hbond_acceptor < 0.3:
                functional_groups[i] = "OH"
            # Detect ketone/carbonyl
            elif hbond_acceptor > 0.7 and charge < -0.1:
                functional_groups[i] = "C=O"
            # Detect amide
            elif hbond_donor > 0.6 and hbond_acceptor > 0.5:
                functional_groups[i] = "NH"
        
        return functional_groups
    
    def _generate_chemical_coordinates(
        self,
        atoms: List[str],
        bonds: List[Tuple[int, int]],
        rings: List[List[Tuple[int, int]]],
        skeletal_type: str,
    ) -> List[Tuple[float, float]]:
        """Generate coordinates with proper chemical geometry."""
        num_atoms = len(atoms)
        coords = [None] * num_atoms
        
        # Place ring atoms first
        ring_atoms = set()
        for ring in rings:
            for bond in ring:
                ring_atoms.add(bond[0])
                ring_atoms.add(bond[1])
        
        # Place rings
        ring_idx = 0
        for ring in rings:
            ring_size = len(set([a for bond in ring for a in bond]))
            center_x = ring_idx * 4.0
            center_y = 0.0
            
            ring_atom_list = sorted(list(set([a for bond in ring for a in bond])))
            for idx, atom_idx in enumerate(ring_atom_list):
                angle = 2 * np.pi * idx / ring_size - np.pi / 2
                radius = 1.5 if ring_size == 6 else (1.8 if ring_size == 8 else 1.2)
                x = center_x + radius * np.cos(angle)
                y = center_y + radius * np.sin(angle)
                coords[atom_idx] = (x, y)
            
            ring_idx += 1
        
        # Place non-ring atoms using force-directed layout
        non_ring_atoms = [i for i in range(num_atoms) if i not in ring_atoms]
        if non_ring_atoms:
            # Use simple layout for non-ring atoms
            for idx, atom_idx in enumerate(non_ring_atoms):
                # Find connected atoms
                connected = [j for i, j in bonds if i == atom_idx or j == atom_idx]
                if connected and coords[connected[0]] is not None:
                    # Place near connected atom
                    base_x, base_y = coords[connected[0]]
                    angle = 2 * np.pi * idx / len(non_ring_atoms)
                    x = base_x + 1.5 * np.cos(angle)
                    y = base_y + 1.5 * np.sin(angle)
                    coords[atom_idx] = (x, y)
                else:
                    # Place at default position
                    x = 5.0 + idx * 1.5
                    y = 0.0
                    coords[atom_idx] = (x, y)
        
        # Fill any remaining None values
        for i in range(num_atoms):
            if coords[i] is None:
                x = i * 1.5
                y = 0.0
                coords[i] = (x, y)
        
        return coords
    
    def _draw_ring(self, ax, ring_bonds: List[Tuple[int, int]], coords: List[Tuple[float, float]], atoms: List[str]):
        """Draw ring structure."""
        ring_atoms = sorted(list(set([a for bond in ring_bonds for a in bond])))
        if len(ring_atoms) < 3:
            return
        
        # Get ring coordinates
        ring_coords = [coords[i] for i in ring_atoms if i < len(coords)]
        
        if len(ring_coords) >= 3:
            # Draw ring as polygon
            polygon = Polygon(ring_coords, fill=False, edgecolor='black', 
                            linewidth=2, linestyle='-', alpha=0.3)
            ax.add_patch(polygon)
    
    def _draw_bond(self, ax, coord1: Tuple[float, float], coord2: Tuple[float, float], is_ring: bool = False):
        """Draw chemical bond."""
        x1, y1 = coord1
        x2, y2 = coord2
        
        if is_ring:
            # Ring bonds are drawn as part of ring polygon
            pass
        else:
            # Regular bond
            ax.plot([x1, x2], [y1, y2], 'k-', linewidth=2.5, zorder=1, alpha=0.8)
    
    def _draw_bond_with_stereochemistry(self, ax, coord1: Tuple[float, float], coord2: Tuple[float, float], 
                                        atom1_idx: int, atom2_idx: int, atoms: List[str]):
        """Draw bond with stereochemistry (wedge/dash)."""
        x1, y1 = coord1
        x2, y2 = coord2
        
        # Determine if wedge or dash based on atom types
        atom1 = atoms[atom1_idx] if atom1_idx < len(atoms) else "C"
        atom2 = atoms[atom2_idx] if atom2_idx < len(atoms) else "C"
        
        # Simple heuristic: use wedge for heteroatoms
        use_wedge = atom1 != "C" or atom2 != "C"
        
        if use_wedge:
            # Draw wedge bond (thick triangle)
            dx = x2 - x1
            dy = y2 - y1
            perp_x = -dy * 0.15
            perp_y = dx * 0.15
            
            triangle = Polygon([
                (x1, y1),
                (x2 + perp_x, y2 + perp_y),
                (x2 - perp_x, y2 - perp_y)
            ], facecolor='black', edgecolor='black', zorder=1, alpha=0.8)
            ax.add_patch(triangle)
        else:
            # Draw dash bond
            mid_x = (x1 + x2) / 2
            mid_y = (y1 + y2) / 2
            dx = x2 - x1
            dy = y2 - y1
            perp_x = -dy * 0.1
            perp_y = dx * 0.1
            
            ax.plot([mid_x + perp_x, mid_x - perp_x], 
                   [mid_y + perp_y, mid_y - perp_y], 
                   'k--', linewidth=2, zorder=1, alpha=0.6)
    
    def _draw_atom(self, ax, x: float, y: float, atom: str, functional_group: Optional[str] = None):
        """Draw atom with optional functional group."""
        color = self.atom_colors.get(atom, "gray")
        radius = self.atom_radii.get(atom, 0.6)
        
        # Draw atom circle
        circle = Circle((x, y), radius, facecolor=color, 
                       edgecolor='black', linewidth=1.5, zorder=2)
        ax.add_patch(circle)
        
        # Draw atom label (only for non-carbon or small molecules)
        if atom != "C" or radius < 0.65:
            ax.text(x, y, atom, ha='center', va='center',
                   fontsize=9, fontweight='bold', color='white', zorder=3)
        
        # Draw functional group label
        if functional_group:
            ax.text(x, y + radius + 0.3, functional_group, ha='center', va='bottom',
                   fontsize=8, color='black', zorder=4, 
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

