"""
Molecular structure visualization.

Draws 2D and generates 3D molecular structures from tensor representations.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Circle, FancyBboxPatch
import numpy as np
from typing import Optional, List, Dict, Tuple
import jax.numpy as jnp
from jax import Array
import io
from PIL import Image

from trinity.molecular.molecule_tensors import MoleculeTensor
from trinity.molecular.structure_generation import SMILESGenerator, StructureBuilder

# Import chemical visualization for complex structures
try:
    from trinity.molecular.chemical_visualization import ChemicalStructureDrawer
    CHEMICAL_VISUALIZATION_AVAILABLE = True
except ImportError:
    CHEMICAL_VISUALIZATION_AVAILABLE = False


# Try to import RDKit for advanced visualization
try:
    from rdkit import Chem
    from rdkit.Chem import Draw, AllChem
    from rdkit.Chem.Draw import rdMolDraw2D
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False


class CoordinateGenerator:
    """
    Generates 3D coordinates for molecular structures.
    """
    
    def __init__(self):
        """Initialize coordinate generator."""
        pass
    
    def generate_coordinates(
        self,
        atoms: List[str],
        bonds: List[Tuple[int, int]],
        method: str = "linear",
    ) -> np.ndarray:
        """
        Generate 3D coordinates for atoms.
        
        Args:
            atoms: List of atom symbols
            bonds: List of bond pairs
            method: Coordinate generation method
            
        Returns:
            Array of coordinates (N_atoms, 3)
        """
        num_atoms = len(atoms)
        coords = np.zeros((num_atoms, 3))
        
        if method == "linear":
            # Linear arrangement along x-axis
            for i in range(num_atoms):
                coords[i] = [i * 1.5, 0.0, 0.0]
        
        elif method == "ring":
            # Circular arrangement
            radius = num_atoms * 0.5
            for i in range(num_atoms):
                angle = 2 * np.pi * i / num_atoms
                coords[i] = [
                    radius * np.cos(angle),
                    radius * np.sin(angle),
                    0.0
                ]
        
        elif method == "3d":
            # 3D arrangement
            for i in range(num_atoms):
                angle_xy = 2 * np.pi * i / num_atoms
                angle_z = np.pi * i / num_atoms
                radius = 2.0 + 0.5 * np.sin(angle_z)
                coords[i] = [
                    radius * np.cos(angle_xy) * np.sin(angle_z),
                    radius * np.sin(angle_xy) * np.sin(angle_z),
                    radius * np.cos(angle_z)
                ]
        
        return coords


class MolecularDrawer:
    """
    Draws 2D molecular structures.
    """
    
    def __init__(self):
        """Initialize molecular drawer."""
        self.smiles_generator = SMILESGenerator()
        self.coord_generator = CoordinateGenerator()
        
        # Atom colors (for matplotlib drawing)
        self.atom_colors = {
            "C": "black",
            "N": "blue",
            "O": "red",
            "F": "green",
            "P": "orange",
            "S": "yellow",
        }
        
        # Atom radii
        self.atom_radii = {
            "C": 0.7,
            "N": 0.65,
            "O": 0.6,
            "F": 0.5,
            "P": 0.9,
            "S": 1.0,
        }
    
    def draw_molecule(
        self,
        molecule: MoleculeTensor,
        skeletal_type: str = "scaffold",
        method: str = "matplotlib",
        size: Tuple[int, int] = (400, 400),
        save_path: Optional[str] = None,
        use_chemical_notation: bool = True,
    ) -> Image.Image:
        """
        Draw molecular structure.
        
        Args:
            molecule: Molecule tensor
            skeletal_type: Type of structure
            method: Drawing method ("matplotlib" or "rdkit" or "chemical")
            size: Image size (width, height)
            save_path: Optional path to save image
            use_chemical_notation: Use professional chemical notation if available
            
        Returns:
            PIL Image of structure
        """
        # Try chemical visualization first if available and requested
        if use_chemical_notation and CHEMICAL_VISUALIZATION_AVAILABLE:
            try:
                chem_drawer = ChemicalStructureDrawer()
                return chem_drawer.draw_complex_structure(molecule, skeletal_type, size, save_path)
            except Exception:
                pass  # Fall back to regular visualization
        
        if method == "rdkit" and RDKIT_AVAILABLE:
            return self._draw_with_rdkit(molecule, skeletal_type, size, save_path)
        else:
            return self._draw_with_matplotlib(molecule, skeletal_type, size, save_path)
    
    def _draw_with_rdkit(
        self,
        molecule: MoleculeTensor,
        skeletal_type: str,
        size: Tuple[int, int],
        save_path: Optional[str],
    ) -> Image.Image:
        """Draw using RDKit."""
        try:
            # Generate SMILES
            smiles = self.smiles_generator.generate_smiles(molecule, skeletal_type)
            
            # Create molecule from SMILES
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                # Fallback to matplotlib
                return self._draw_with_matplotlib(molecule, skeletal_type, size, save_path)
            
            # Generate 2D coordinates
            AllChem.Compute2DCoords(mol)
            
            # Draw molecule
            img = Draw.MolToImage(mol, size=size)
            
            if save_path:
                img.save(save_path)
            
            return img
            
        except Exception:
            # Fallback to matplotlib
            return self._draw_with_matplotlib(molecule, skeletal_type, size, save_path)
    
    def _draw_with_matplotlib(
        self,
        molecule: MoleculeTensor,
        skeletal_type: str,
        size: Tuple[int, int],
        save_path: Optional[str],
    ) -> Image.Image:
        """Draw using matplotlib."""
        # Get structure information
        structure = self.smiles_generator.generate_structure_dict(molecule, skeletal_type)
        atoms = structure["atoms"]
        bonds = structure["bonds"]
        
        # Generate 2D coordinates
        coords_2d = self._generate_2d_coordinates(atoms, bonds, skeletal_type)
        
        # Create figure with better bounds
        fig, ax = plt.subplots(figsize=(size[0]/100, size[1]/100), dpi=100)
        
        # Calculate bounds from coordinates
        if coords_2d:
            xs = [c[0] for c in coords_2d]
            ys = [c[1] for c in coords_2d]
            x_min, x_max = min(xs) - 1.5, max(xs) + 1.5
            y_min, y_max = min(ys) - 1.5, max(ys) + 1.5
            
            # Ensure minimum size
            width = max(x_max - x_min, 5)
            height = max(y_max - y_min, 5)
            
            ax.set_xlim(x_min - 0.5, x_max + 0.5)
            ax.set_ylim(y_min - 0.5, y_max + 0.5)
        else:
            ax.set_xlim(-2, len(atoms) * 1.5 + 2)
            ax.set_ylim(-2, 2)
        
        ax.set_aspect('equal')
        ax.axis('off')
        
        # Draw bonds with proper styling
        for bond in bonds:
            i, j = bond
            if i < len(coords_2d) and j < len(coords_2d):
                x1, y1 = coords_2d[i]
                x2, y2 = coords_2d[j]
                # Draw bond line
                ax.plot([x1, x2], [y1, y2], 'k-', linewidth=2.5, zorder=1, alpha=0.7)
                # Add subtle shadow for depth
                ax.plot([x1, x2], [y1, y2], 'gray', linewidth=1, zorder=0, alpha=0.3)
        
        # Draw atoms
        for i, atom in enumerate(atoms):
            if i < len(coords_2d):
                x, y = coords_2d[i]
                atom_clean = atom.replace("1", "")
                
                # Get color and radius
                color = self.atom_colors.get(atom_clean, "gray")
                radius = self.atom_radii.get(atom_clean, 0.6)
                
                # Draw atom with 3D effect (shadow + highlight)
                # Shadow circle
                shadow = Circle((x + 0.1, y - 0.1), radius, 
                               color='gray', alpha=0.3, zorder=1)
                ax.add_patch(shadow)
                
                # Main atom circle
                circle = Circle((x, y), radius, facecolor=color, 
                               edgecolor='black', linewidth=1.5, zorder=2)
                ax.add_patch(circle)
                
                # Highlight for 3D effect
                highlight = Circle((x - radius*0.3, y + radius*0.3), radius*0.4,
                                  color='white', alpha=0.4, zorder=3)
                ax.add_patch(highlight)
                
                # Draw atom label (only for non-carbon or important atoms)
                if atom_clean != 'C' or len(atoms) <= 10:
                    ax.text(x, y, atom_clean, ha='center', va='center', 
                           fontsize=9, fontweight='bold', color='white', zorder=4)
        
        # Add subtle background gradient for depth
        ax.set_facecolor('#f8f8f8')
        
        plt.tight_layout()
        
        # Convert to PIL Image with higher resolution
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
    
    def _generate_2d_coordinates(
        self,
        atoms: List[str],
        bonds: List[Tuple[int, int]],
        skeletal_type: str,
    ) -> List[Tuple[float, float]]:
        """Generate 2D coordinates with proper molecular geometry."""
        num_atoms = len(atoms)
        coords = [None] * num_atoms
        
        if skeletal_type == "ring" and num_atoms >= 3:
            # Circular arrangement
            radius = max(2.0, num_atoms * 0.5)
            center_x, center_y = num_atoms * 0.75, 0.0
            
            for i in range(num_atoms):
                angle = 2 * np.pi * i / num_atoms - np.pi / 2  # Start at top
                x = center_x + radius * np.cos(angle)
                y = center_y + radius * np.sin(angle)
                coords[i] = (x, y)
        
        else:
            # Use force-directed layout for better molecular representation
            coords = self._force_directed_layout(atoms, bonds, skeletal_type)
        
        return coords
    
    def _force_directed_layout(
        self,
        atoms: List[str],
        bonds: List[Tuple[int, int]],
        skeletal_type: str,
    ) -> List[Tuple[float, float]]:
        """
        Generate coordinates using a simple force-directed algorithm.
        Creates more natural-looking molecular structures.
        """
        num_atoms = len(atoms)
        coords = np.random.rand(num_atoms, 2) * 2.0  # Initialize randomly
        
        # Find main chain (longest path)
        main_chain = self._find_main_chain(bonds, num_atoms)
        
        # Place main chain in a zigzag pattern
        if len(main_chain) > 0:
            for idx, atom_idx in enumerate(main_chain):
                x = idx * 1.8
                y = np.sin(idx * 0.5) * 0.8  # Zigzag pattern
                coords[atom_idx] = [x, y]
        
        # Iterative refinement with spring forces
        for iteration in range(50):
            forces = np.zeros((num_atoms, 2))
            
            # Attractive forces along bonds
            for i, j in bonds:
                if i < num_atoms and j < num_atoms:
                    vec = coords[j] - coords[i]
                    dist = np.linalg.norm(vec) + 1e-6
                    ideal_dist = 1.5  # Ideal bond length
                    force = (dist - ideal_dist) * 0.1
                    direction = vec / dist
                    forces[i] += direction * force
                    forces[j] -= direction * force
            
            # Repulsive forces between all atoms
            for i in range(num_atoms):
                for j in range(i + 1, num_atoms):
                    vec = coords[j] - coords[i]
                    dist = np.linalg.norm(vec) + 1e-6
                    if dist < 1.0:  # Repulsion radius
                        force = 0.05 / (dist ** 2)
                        direction = vec / dist
                        forces[i] -= direction * force
                        forces[j] += direction * force
            
            # Update coordinates
            coords += forces * 0.1
            
            # Damping
            coords *= 0.99
        
        # Center the molecule
        center = np.mean(coords, axis=0)
        coords -= center
        
        return [(float(x), float(y)) for x, y in coords]
    
    def _find_main_chain(self, bonds: List[Tuple[int, int]], num_atoms: int) -> List[int]:
        """Find the longest chain path in the molecule."""
        if not bonds:
            return list(range(min(3, num_atoms)))
        
        # Build adjacency list
        adj = {i: [] for i in range(num_atoms)}
        for i, j in bonds:
            if i < num_atoms and j < num_atoms:
                adj[i].append(j)
                adj[j].append(i)
        
        # Find longest path using BFS from each node
        best_path = []
        for start in range(min(10, num_atoms)):  # Try first 10 atoms as starting points
            queue = [(start, [start])]
            visited = {start}
            
            while queue:
                node, path = queue.pop(0)
                
                if len(path) > len(best_path):
                    best_path = path
                
                for neighbor in adj.get(node, []):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append((neighbor, path + [neighbor]))
        
        return best_path if best_path else list(range(min(num_atoms, 5)))
    
    def draw_3d_structure(
        self,
        molecule: MoleculeTensor,
        skeletal_type: str = "scaffold",
        save_path: Optional[str] = None,
    ) -> Image.Image:
        """
        Draw 3D molecular structure.
        
        Args:
            molecule: Molecule tensor
            skeletal_type: Type of structure
            save_path: Optional path to save
            
        Returns:
            PIL Image of 3D structure
        """
        # Get structure information
        structure = self.smiles_generator.generate_structure_dict(molecule, skeletal_type)
        atoms = structure["atoms"]
        bonds = structure["bonds"]
        
        # Generate 3D coordinates
        coords_3d = self.coord_generator.generate_coordinates(atoms, bonds, method="3d")
        
        # Create 3D plot
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Draw bonds
        for bond in bonds:
            i, j = bond
            if i < len(coords_3d) and j < len(coords_3d):
                x_coords = [coords_3d[i, 0], coords_3d[j, 0]]
                y_coords = [coords_3d[i, 1], coords_3d[j, 1]]
                z_coords = [coords_3d[i, 2], coords_3d[j, 2]]
                ax.plot(x_coords, y_coords, z_coords, 'k-', linewidth=2)
        
        # Draw atoms
        for i, atom in enumerate(atoms):
            if i < len(coords_3d):
                atom_clean = atom.replace("1", "")
                color = self.atom_colors.get(atom_clean, "gray")
                radius = self.atom_radii.get(atom_clean, 0.6)
                
                ax.scatter(coords_3d[i, 0], coords_3d[i, 1], coords_3d[i, 2],
                          c=color, s=radius*100, edgecolors='black', linewidths=1)
                
                # Add label
                ax.text(coords_3d[i, 0], coords_3d[i, 1], coords_3d[i, 2],
                       atom_clean, fontsize=8)
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('3D Molecular Structure')
        
        plt.tight_layout()
        
        # Convert to PIL Image
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        img = Image.open(buf)
        
        if save_path:
            img.save(save_path)
        
        plt.close(fig)
        
        return img


class StructureRenderer:
    """
    Renders molecular images for display.
    """
    
    def __init__(self):
        """Initialize structure renderer."""
        self.drawer = MolecularDrawer()
    
    def render_molecule(
        self,
        molecule: MoleculeTensor,
        skeletal_type: str = "scaffold",
        view: str = "2d",
        size: Tuple[int, int] = (400, 400),
    ) -> Image.Image:
        """
        Render molecule as image.
        
        Args:
            molecule: Molecule tensor
            skeletal_type: Type of structure
            view: "2d" or "3d"
            size: Image size
            
        Returns:
            PIL Image
        """
        if view == "3d":
            return self.drawer.draw_3d_structure(molecule, skeletal_type)
        else:
            return self.drawer.draw_molecule(molecule, skeletal_type, size=size)
    
    def render_multiple(
        self,
        molecules: List[MoleculeTensor],
        labels: Optional[List[str]] = None,
        skeletal_types: Optional[List[str]] = None,
    ) -> Image.Image:
        """
        Render multiple molecules in a grid.
        
        Args:
            molecules: List of molecule tensors
            labels: Optional labels
            skeletal_types: Optional skeletal types
            
        Returns:
            Combined image
        """
        if labels is None:
            labels = [f"Molecule {i+1}" for i in range(len(molecules))]
        if skeletal_types is None:
            skeletal_types = ["scaffold"] * len(molecules)
        
        # Render each molecule
        images = []
        for mol, stype in zip(molecules, skeletal_types):
            img = self.drawer.draw_molecule(mol, stype, size=(200, 200))
            images.append(img)
        
        # Combine into grid
        cols = min(3, len(images))
        rows = (len(images) + cols - 1) // cols
        
        total_width = cols * 200
        total_height = rows * 250  # Extra space for labels
        
        combined = Image.new('RGB', (total_width, total_height), 'white')
        
        for i, (img, label) in enumerate(zip(images, labels)):
            row = i // cols
            col = i % cols
            x = col * 200
            y = row * 250
            
            combined.paste(img, (x, y))
            
            # Add label (would need PIL ImageDraw)
        
        return combined

