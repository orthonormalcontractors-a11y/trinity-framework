"""
OTR-based molecular design.

Implements molecule-DNA alignment and effectiveness evaluation.
"""

from typing import Optional, List, Dict, Any
import jax.numpy as jnp
from jax import Array
import numpy as np

from trinity.genetics.gene_tensors import GeneTensor
from trinity.genetics.molecule_tensors import MoleculeTensor
from trinity.genetics.otr_rotations import GenerationalOTRRotation
from trinity.genetics.interaction_tensors import DNAInteractionTensor
from trinity.genetics.binding_projections import BindingProjection


class MolecularDesigner:
    """
    OTR-based molecular designer.
    
    Aligns molecules with DNA hotspots and computes effectiveness scores.
    """
    
    def __init__(
        self,
        rotation_operator: Optional[GenerationalOTRRotation] = None,
        interaction_tensor: Optional[DNAInteractionTensor] = None,
        binding_projection: Optional[BindingProjection] = None,
    ):
        """
        Initialize molecular designer.
        
        Args:
            rotation_operator: OTR rotation operator Ω_f (None = create default)
            interaction_tensor: DNA interaction tensor T_DNA (None = create default)
            binding_projection: Binding projection P_bind (None = create default)
        """
        self.rotation_operator = rotation_operator
        self.interaction_tensor = interaction_tensor or DNAInteractionTensor()
        self.binding_projection = binding_projection
    
    def align_molecule(
        self,
        molecule: MoleculeTensor,
        delta_g: Array,
        rotation_operator: Optional[GenerationalOTRRotation] = None,
    ) -> MoleculeTensor:
        """
        Align molecule with DNA hotspot using OTR rotation.
        
        Computes M' = Ω_M · M where Ω_M is optimized for binding.
        
        Args:
            molecule: Molecule tensor M
            delta_g: Mutation tensor ΔG
            rotation_operator: OTR rotation operator (None = use instance default)
            
        Returns:
            Aligned molecule tensor M'
        """
        omega_f = rotation_operator or self.rotation_operator
        
        # If no rotation operator provided, create a simple alignment
        if omega_f is None:
            # Create rotation based on molecule feature dimension
            omega_f = GenerationalOTRRotation(
                dimension=molecule.feature_dim,
                generation=0,
            )
        
        # Get rotation matrix
        rotation_matrix = omega_f.get_matrix()
        
        # Adjust rotation matrix size if needed
        if rotation_matrix.shape[0] != molecule.feature_dim:
            # Use identity if dimensions don't match
            rotation_matrix = jnp.eye(molecule.feature_dim, dtype=rotation_matrix.dtype)
        
        # Apply rotation: M' = Ω_M · M
        aligned_molecule = molecule.rotate(rotation_matrix)
        
        return aligned_molecule
    
    def compute_effectiveness(
        self,
        molecule: MoleculeTensor,
        gene_tensor: GeneTensor,
        rotation_operator: Optional[GenerationalOTRRotation] = None,
        hotspots: Optional[List[int]] = None,
        weights: Optional[Array] = None,
    ) -> float:
        """
        Compute therapeutic effectiveness score.
        
        E(M) = Σ_i ||P_bind · (Ω_M · M) · (Ω_f · G_i)||² · w_i
        
        Args:
            molecule: Molecule tensor M
            gene_tensor: Gene tensor G
            rotation_operator: OTR rotation operator Ω_f (None = use instance default)
            hotspots: List of hotspot positions (None = use all positions)
            weights: Weights for each hotspot (None = uniform)
            
        Returns:
            Effectiveness score
        """
        omega_f = rotation_operator or self.rotation_operator
        
        # Initialize rotation operator if needed
        if omega_f is None:
            omega_f = GenerationalOTRRotation(
                dimension=gene_tensor.context_dim,
                generation=0,
            )
        
        # Get hotspots
        if hotspots is None:
            hotspots = list(range(gene_tensor.length))
        
        # Initialize weights
        if weights is None:
            weights = jnp.ones(len(hotspots)) / len(hotspots)
        
        # Initialize binding projection if needed
        if self.binding_projection is None:
            mol_dim = int(np.prod(molecule.tensor.shape))
            self.binding_projection = BindingProjection(dimension=mol_dim)
        
        # Align molecule
        # For effectiveness, we need to compute rotated gene tensor at hotspots
        # G_rotated = Ω_f · G
        G_flat = gene_tensor.flatten()
        rotation_matrix = omega_f.get_matrix()
        
        # Handle dimension mismatch
        if rotation_matrix.shape[0] != len(G_flat):
            if rotation_matrix.shape[0] < len(G_flat):
                # Pad
                pad_size = len(G_flat) - rotation_matrix.shape[0]
                identity_pad = jnp.eye(pad_size, dtype=rotation_matrix.dtype)
                rotation_matrix = jnp.block([
                    [rotation_matrix, jnp.zeros((rotation_matrix.shape[0], pad_size))],
                    [jnp.zeros((pad_size, rotation_matrix.shape[1])), identity_pad]
                ])
            else:
                rotation_matrix = rotation_matrix[:len(G_flat), :len(G_flat)]
        
        G_rotated_flat = jnp.dot(rotation_matrix, G_flat)
        G_rotated = G_rotated_flat.reshape(gene_tensor.tensor.shape)
        
        # Compute effectiveness for each hotspot
        effectiveness = 0.0
        
        for i, hotspot_pos in enumerate(hotspots):
            if hotspot_pos < 0 or hotspot_pos >= gene_tensor.length:
                continue
            
            # Extract hotspot region from rotated gene tensor
            if G_rotated.ndim == 4:
                G_i = G_rotated[:, hotspot_pos, :, :]  # (4, D, E)
            else:
                G_i = G_rotated[:, hotspot_pos, :]  # (4, D)
            
            # Project molecule onto binding space
            M_projected = self.binding_projection.project(molecule, delta_g=G_i.flatten())
            
            # Create temporary molecule with projected tensor
            temp_molecule = MoleculeTensor(
                num_atoms=molecule.num_atoms,
                feature_dim=molecule.feature_dim,
                conformation_dim=molecule.conformation_dim,
            )
            temp_molecule.tensor = M_projected
            
            # Compute binding score: ⟨M_projected | T_DNA | G_i⟩
            binding_score = self.interaction_tensor.compute_binding_score(
                temp_molecule,
                G_i
            )
            
            # Add weighted contribution: ||...||² · w_i
            weight = float(weights[i] if i < len(weights) else 1.0 / len(hotspots))
            effectiveness += weight * (binding_score ** 2)
        
        return float(effectiveness)
    
    def optimize_alignment(
        self,
        molecule: MoleculeTensor,
        delta_g: Array,
        num_iterations: int = 20,
    ) -> Dict[str, Any]:
        """
        Optimize molecule alignment with hotspot.
        
        Args:
            molecule: Initial molecule tensor
            delta_g: Mutation tensor ΔG
            num_iterations: Number of optimization iterations
            
        Returns:
            Dictionary with optimized molecule and metrics
        """
        best_molecule = molecule
        best_score = self.interaction_tensor.compute_binding_score(molecule, delta_g)
        
        # Simple optimization: try different rotation angles
        for i in range(num_iterations):
            # Create rotation with different angle
            angle = 2 * np.pi * i / num_iterations
            rotation = GenerationalOTRRotation(
                dimension=molecule.feature_dim,
                generation=0,
            )
            rotation.set_angle(angle)
            
            # Rotate molecule
            rotated = molecule.rotate(rotation.get_matrix())
            
            # Calculate binding score
            score = self.interaction_tensor.compute_binding_score(rotated, delta_g)
            
            # Update if better
            if score > best_score:
                best_score = score
                best_molecule = rotated
        
        return {
            'molecule': best_molecule,
            'binding_score': best_score,
        }

