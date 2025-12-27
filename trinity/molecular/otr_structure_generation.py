"""
OTR-based molecular structure generation.

Uses OTR rotations and projections to generate complex ring systems
and molecular scaffolds.
"""

import jax.numpy as jnp
from jax import Array
from typing import Optional, List, Dict, Tuple
import numpy as np
import math

from trinity.molecular.molecule_tensors import MoleculeTensor, SmallMoleculeTensor
from trinity.operators.otr_rotations import OTRRotation
from trinity.core.projections import FoldingProjection


class RingProjection:
    """
    Projection operator for ring formation.
    
    P_ring = |v_ring⟩⟨v_ring|
    Projects linear chains into ring conformations.
    """
    
    def __init__(self, ring_size: int, ring_type: str = "cycloalkane"):
        """
        Initialize ring projection.
        
        Args:
            ring_size: Number of atoms in ring
            ring_type: Type of ring (cycloalkane, aromatic, heterocyclic)
        """
        self.ring_size = ring_size
        self.ring_type = ring_type
        
        # Create projection vector for ring formation
        # This vector encodes the "ringness" of the structure
        self.projection_vector = self._create_projection_vector()
    
    def _create_projection_vector(self) -> Array:
        """Create projection vector for ring formation."""
        # For a ring, we want atoms to be equidistant from center
        # The projection vector encodes this constraint
        angles = np.linspace(0, 2 * np.pi, self.ring_size, endpoint=False)
        vector = np.zeros(self.ring_size * 2)  # x, y for each atom
        
        radius = 1.5  # Ring radius
        for i, angle in enumerate(angles):
            vector[i * 2] = radius * np.cos(angle)
            vector[i * 2 + 1] = radius * np.sin(angle)
        
        # Normalize
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        
        return jnp.array(vector)
    
    def project(self, molecule_tensor: MoleculeTensor) -> MoleculeTensor:
        """
        Project molecule into ring conformation.
        
        Args:
            molecule_tensor: Input molecule tensor
            
        Returns:
            Molecule tensor in ring conformation
        """
        # Get features
        features = jnp.mean(molecule_tensor.tensor, axis=2)  # (N_atoms, F)
        
        # Reshape to match projection vector
        num_atoms = min(molecule_tensor.num_atoms, self.ring_size)
        
        # Create ring structure
        ring_molecule = SmallMoleculeTensor(num_atoms=num_atoms)
        
        # Map features to ring positions
        for i in range(num_atoms):
            if i < features.shape[0]:
                ring_molecule.tensor = ring_molecule.tensor.at[i, :, 0].set(
                    features[i, :]
                )
        
        return ring_molecule


class OTRRingGenerator:
    """
    Uses OTR rotations to generate ring systems.
    
    M_ring = P_ring · (Ω_rotation · M_linear)
    """
    
    def __init__(self):
        """Initialize OTR ring generator."""
        pass
    
    def generate_6_membered_ring(
        self,
        base_features: Optional[Array] = None,
    ) -> MoleculeTensor:
        """
        Generate 6-membered ring using OTR.
        
        Args:
            base_features: Optional base feature tensor
            
        Returns:
            6-membered ring molecule tensor
        """
        # Create linear chain
        M_linear = self._create_linear_chain(6, base_features)
        
        # Apply OTR rotation for ring formation
        # Angle = 2π/6 = π/3 for 6-membered ring
        angle = 2 * math.pi / 6
        omega_rotation = OTRRotation(dimension=6)
        omega_rotation.set_angle(angle)
        
        # Rotate linear chain
        M_rotated = self._apply_rotation(M_linear, omega_rotation)
        
        # Project into ring conformation
        P_ring = RingProjection(ring_size=6, ring_type="cycloalkane")
        M_ring = P_ring.project(M_rotated)
        
        # Store ring structure metadata
        M_ring.structure_metadata["ring_sizes"] = [6]
        M_ring.structure_metadata["ring_atoms"] = [list(range(6))]
        M_ring.structure_metadata["has_rings"] = True
        M_ring.structure_metadata["skeletal_type"] = "ring"
        # Generate bonds for ring
        M_ring.structure_metadata["bonds"] = [(i, (i+1) % 6) for i in range(6)]
        
        return M_ring
    
    def generate_8_membered_ring(
        self,
        base_features: Optional[Array] = None,
    ) -> MoleculeTensor:
        """
        Generate 8-membered ring using OTR.
        
        Args:
            base_features: Optional base feature tensor
            
        Returns:
            8-membered ring molecule tensor
        """
        # Create linear chain
        M_linear = self._create_linear_chain(8, base_features)
        
        # Apply OTR rotation for ring formation
        # Angle = 2π/8 = π/4 for 8-membered ring
        angle = 2 * math.pi / 8
        omega_rotation = OTRRotation(dimension=8)
        omega_rotation.set_angle(angle)
        
        # Rotate linear chain
        M_rotated = self._apply_rotation(M_linear, omega_rotation)
        
        # Project into ring conformation
        P_ring = RingProjection(ring_size=8, ring_type="cycloalkane")
        M_ring = P_ring.project(M_rotated)
        
        # Store ring structure metadata
        M_ring.structure_metadata["ring_sizes"] = [8]
        M_ring.structure_metadata["ring_atoms"] = [list(range(8))]
        M_ring.structure_metadata["has_rings"] = True
        M_ring.structure_metadata["skeletal_type"] = "ring"
        # Generate bonds for ring
        M_ring.structure_metadata["bonds"] = [(i, (i+1) % 8) for i in range(8)]
        
        return M_ring
    
    def generate_oxetane_ring(
        self,
        base_features: Optional[Array] = None,
    ) -> MoleculeTensor:
        """
        Generate 4-membered oxetane ring using OTR.
        
        Args:
            base_features: Optional base feature tensor
            
        Returns:
            4-membered oxetane ring molecule tensor
        """
        # Create linear chain with oxygen
        M_linear = SmallMoleculeTensor(num_atoms=4)
        
        # Set up oxetane: C-O-C-C
        # Oxygen has high H-bond acceptor capability
        if base_features is None:
            # Default features
            for i in range(4):
                if i == 1:  # Oxygen position
                    M_linear.tensor = M_linear.tensor.at[i, 1, 0].set(0.9)  # H-bond acceptor
                else:  # Carbon positions
                    M_linear.tensor = M_linear.tensor.at[i, 0, 0].set(0.5)  # Some H-bond donor
        
        # Apply OTR rotation for ring formation
        # Angle = 2π/4 = π/2 for 4-membered ring
        angle = 2 * math.pi / 4
        omega_rotation = OTRRotation(dimension=4)
        omega_rotation.set_angle(angle)
        
        # Rotate linear chain
        M_rotated = self._apply_rotation(M_linear, omega_rotation)
        
        # Project into ring conformation
        P_ring = RingProjection(ring_size=4, ring_type="heterocyclic")
        M_ring = P_ring.project(M_rotated)
        
        # Store ring structure metadata
        M_ring.structure_metadata["ring_sizes"] = [4]
        M_ring.structure_metadata["ring_atoms"] = [list(range(4))]
        M_ring.structure_metadata["has_rings"] = True
        M_ring.structure_metadata["skeletal_type"] = "ring"
        # Generate bonds for oxetane ring
        M_ring.structure_metadata["bonds"] = [(i, (i+1) % 4) for i in range(4)]
        
        return M_ring
    
    def fuse_rings(
        self,
        ring1: MoleculeTensor,
        ring2: MoleculeTensor,
        fusion_points: Tuple[int, int],
    ) -> MoleculeTensor:
        """
        Fuse two rings together using OTR composition.
        
        Args:
            ring1: First ring molecule tensor
            ring2: Second ring molecule tensor
            fusion_points: (atom_idx_ring1, atom_idx_ring2) fusion points
            
        Returns:
            Fused ring system molecule tensor
        """
        # Combine rings
        total_atoms = ring1.num_atoms + ring2.num_atoms - 2  # Subtract 2 for fusion
        
        fused = SmallMoleculeTensor(num_atoms=total_atoms)
        
        # Copy ring1
        for i in range(ring1.num_atoms):
            if i < total_atoms:
                fused.tensor = fused.tensor.at[i, :, 0].set(
                    ring1.tensor[i, :, 0]
                )
        
        # Copy ring2 (excluding fusion atoms)
        ring2_start = ring1.num_atoms - 1
        for i in range(ring2.num_atoms):
            if i != fusion_points[1] and ring2_start + i - 1 < total_atoms:
                idx = ring2_start + i - (1 if i > fusion_points[1] else 0)
                if idx < total_atoms:
                    fused.tensor = fused.tensor.at[idx, :, 0].set(
                        ring2.tensor[i, :, 0]
                    )
        
        return fused
    
    def generate_fused_ring_system(
        self,
        ring_sizes: List[int],
        base_features: Optional[Array] = None,
    ) -> MoleculeTensor:
        """
        Generate fused ring system using OTR.
        
        Args:
            ring_sizes: List of ring sizes (e.g., [6, 8, 4] for taxane-like)
            base_features: Optional base feature tensor
            
        Returns:
            Fused ring system molecule tensor
        """
        if not ring_sizes:
            return SmallMoleculeTensor(num_atoms=6)
        
        # Generate first ring
        if ring_sizes[0] == 6:
            core = self.generate_6_membered_ring(base_features)
        elif ring_sizes[0] == 8:
            core = self.generate_8_membered_ring(base_features)
        elif ring_sizes[0] == 4:
            core = self.generate_oxetane_ring(base_features)
        else:
            core = self.generate_6_membered_ring(base_features)
        
        # Fuse additional rings
        all_ring_sizes = [ring_sizes[0]]
        all_ring_atoms = [list(range(core.num_atoms))]
        all_bonds = list(core.structure_metadata.get("bonds", []))
        
        for ring_size in ring_sizes[1:]:
            if ring_size == 6:
                new_ring = self.generate_6_membered_ring(base_features)
            elif ring_size == 8:
                new_ring = self.generate_8_membered_ring(base_features)
            elif ring_size == 4:
                new_ring = self.generate_oxetane_ring(base_features)
            else:
                new_ring = self.generate_6_membered_ring(base_features)
            
            # Fuse at appropriate points
            fusion_point_1 = core.num_atoms // 2
            fusion_point_2 = new_ring.num_atoms // 2
            core = self.fuse_rings(core, new_ring, (fusion_point_1, fusion_point_2))
            
            # Update metadata
            all_ring_sizes.append(ring_size)
            start_idx = core.num_atoms - new_ring.num_atoms
            all_ring_atoms.append(list(range(start_idx, core.num_atoms)))
            all_bonds.extend([(b[0] + start_idx, b[1] + start_idx) 
                            for b in new_ring.structure_metadata.get("bonds", [])])
        
        # Store fused ring metadata
        core.structure_metadata["ring_sizes"] = all_ring_sizes
        core.structure_metadata["ring_atoms"] = all_ring_atoms
        core.structure_metadata["has_rings"] = True
        core.structure_metadata["skeletal_type"] = "fused_ring"
        core.structure_metadata["bonds"] = all_bonds
        
        return core
    
    def _create_linear_chain(
        self,
        num_atoms: int,
        base_features: Optional[Array] = None,
    ) -> MoleculeTensor:
        """Create linear chain molecule."""
        molecule = SmallMoleculeTensor(num_atoms=num_atoms)
        
        if base_features is not None:
            # Use provided features
            for i in range(min(num_atoms, base_features.shape[0])):
                molecule.tensor = molecule.tensor.at[i, :, 0].set(
                    base_features[i, :]
                )
        else:
            # Default: carbon chain
            for i in range(num_atoms):
                molecule.tensor = molecule.tensor.at[i, 0, 0].set(0.5)
        
        return molecule
    
    def _apply_rotation(
        self,
        molecule: MoleculeTensor,
        rotation: OTRRotation,
    ) -> MoleculeTensor:
        """Apply OTR rotation to molecule."""
        # Get rotation matrix
        rotation_matrix = rotation.get_matrix()
        
        # Reshape molecule tensor for rotation
        # M shape: (N_atoms, F, C)
        M_reshaped = molecule.tensor.reshape(-1, molecule.num_features)
        
        # Apply rotation along feature dimension
        rot_dim = min(rotation_matrix.shape[0], M_reshaped.shape[1])
        M_rotated_reshaped = M_reshaped[:, :rot_dim] @ rotation_matrix[:rot_dim, :rot_dim].T
        
        # Pad or truncate
        if M_rotated_reshaped.shape[1] < molecule.num_features:
            padding = jnp.zeros((M_rotated_reshaped.shape[0], 
                               molecule.num_features - M_rotated_reshaped.shape[1]))
            M_rotated_reshaped = jnp.concatenate([M_rotated_reshaped, padding], axis=1)
        
        # Reshape back
        M_rotated = M_rotated_reshaped.reshape(molecule.tensor.shape)
        
        # Create rotated molecule
        rotated_molecule = SmallMoleculeTensor(num_atoms=molecule.num_atoms)
        rotated_molecule.tensor = M_rotated
        
        return rotated_molecule

