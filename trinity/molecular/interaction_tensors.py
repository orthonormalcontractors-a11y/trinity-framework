"""
DNA-molecule interaction tensors.

Defines interaction tensor T_DNA for calculating binding scores.
"""

import jax.numpy as jnp
from jax import Array
from typing import Optional, Tuple, List
import numpy as np

from trinity.molecular.molecule_tensors import MoleculeTensor


class InteractionTensor:
    """
    DNA-molecule interaction tensor.
    
    T_DNA encodes electrostatic, Van der Waals, and hydrogen bonding interactions.
    """
    
    def __init__(
        self,
        interaction_dim: int = 64,
        dtype: type = jnp.float32,
    ):
        """
        Initialize interaction tensor.
        
        Args:
            interaction_dim: Dimension of interaction space
            dtype: Data type
        """
        self.interaction_dim = interaction_dim
        self.dtype = dtype
        
        # Initialize interaction tensor
        # T_DNA shape depends on molecule and DNA tensor shapes
        # For now, create a learnable parameter tensor
        self.tensor = jnp.eye(interaction_dim, dtype=dtype)
    
    def compute_interaction(
        self,
        molecule_features: Array,
        dna_features: Array,
    ) -> Array:
        """
        Compute interaction between molecule and DNA features.
        
        Args:
            molecule_features: Molecule feature vector (F,) or flattened
            dna_features: DNA feature vector (4, D) or flattened
        
        Returns:
            Interaction score
        """
        # Flatten both features if needed
        if molecule_features.ndim > 1:
            mol_flat = molecule_features.flatten()
        else:
            mol_flat = molecule_features
        
        if dna_features.ndim > 1:
            dna_flat = dna_features.flatten()
        else:
            dna_flat = dna_features
        
        # Compute interaction: ⟨M | T_DNA | DNA⟩
        # Use element-wise product and sum for dimension flexibility
        min_dim = min(len(mol_flat), len(dna_flat), self.tensor.shape[0], self.tensor.shape[1])
        
        if min_dim > 0:
            # Extract relevant parts
            mol_subset = mol_flat[:min_dim]
            dna_subset = dna_flat[:min_dim]
            tensor_subset = self.tensor[:min_dim, :min_dim]
            
            # Compute: mol^T @ T_DNA @ dna
            interaction = jnp.dot(mol_subset, tensor_subset)
            interaction = jnp.dot(interaction, dna_subset)
        else:
            # Fallback: simple dot product
            interaction = jnp.dot(mol_flat[:min(len(mol_flat), len(dna_flat))], 
                                 dna_flat[:min(len(mol_flat), len(dna_flat))])
        
        return interaction
    
    def get_matrix(self) -> Array:
        """Get interaction matrix."""
        return self.tensor


class BindingProjection:
    """
    Projects onto binding-prone conformational space.
    
    P_bind projects molecules onto conformations that favor DNA binding.
    """
    
    def __init__(
        self,
        dimension: int,
        binding_subspace_dim: Optional[int] = None,
    ):
        """
        Initialize binding projection.
        
        Args:
            dimension: Full dimension
            binding_subspace_dim: Dimension of binding subspace (None = auto)
        """
        self.dimension = dimension
        self.binding_subspace_dim = binding_subspace_dim or (dimension // 2)
        
        # Create projection matrix: P_bind = |v_bind⟩⟨v_bind|
        # For now, use random orthogonal projection
        np.random.seed(42)
        basis = np.random.randn(self.dimension, self.binding_subspace_dim)
        basis, _ = np.linalg.qr(basis)  # Orthonormalize
        
        self.projection_matrix = jnp.array(basis @ basis.T)
    
    def project(self, tensor: Array) -> Array:
        """
        Project tensor onto binding space.
        
        Args:
            tensor: Input tensor
            
        Returns:
            Projected tensor
        """
        # Reshape to 2D for projection
        original_shape = tensor.shape
        tensor_flat = tensor.reshape(-1, original_shape[-1])
        
        # Handle dimension mismatch
        proj_dim = min(self.projection_matrix.shape[0], tensor_flat.shape[1])
        tensor_dim = min(self.projection_matrix.shape[1], tensor_flat.shape[1])
        
        if proj_dim > 0 and tensor_dim > 0:
            # Extract matching dimensions
            proj_mat = self.projection_matrix[:proj_dim, :tensor_dim]
            tensor_subset = tensor_flat[:, :tensor_dim]
            
            # Project
            projected_flat = tensor_subset @ proj_mat.T
            
            # Pad or reshape to match original
            if projected_flat.shape[1] < tensor_flat.shape[1]:
                padding = jnp.zeros((projected_flat.shape[0], tensor_flat.shape[1] - projected_flat.shape[1]))
                projected_flat = jnp.concatenate([projected_flat, padding], axis=1)
            elif projected_flat.shape[1] > tensor_flat.shape[1]:
                projected_flat = projected_flat[:, :tensor_flat.shape[1]]
        else:
            # No projection if dimensions don't match
            projected_flat = tensor_flat
        
        # Reshape back
        projected = projected_flat.reshape(original_shape)
        
        return projected
    
    def get_matrix(self) -> Array:
        """Get projection matrix."""
        return self.projection_matrix


class BindingScoreCalculator:
    """
    Calculates binding scores between molecules and DNA.
    
    BindingScore(M, ΔG) = ⟨M | T_DNA | ΔG⟩
    """
    
    def __init__(
        self,
        interaction_tensor: Optional[InteractionTensor] = None,
        binding_projection: Optional[BindingProjection] = None,
    ):
        """
        Initialize binding score calculator.
        
        Args:
            interaction_tensor: Interaction tensor T_DNA (None = create default)
            binding_projection: Binding projection P_bind (None = create default)
        """
        if interaction_tensor is None:
            interaction_tensor = InteractionTensor()
        
        if binding_projection is None:
            binding_projection = BindingProjection(dimension=64)
        
        self.interaction_tensor = interaction_tensor
        self.binding_projection = binding_projection
    
    def calculate_score(
        self,
        molecule: MoleculeTensor,
        delta_g: Array,
        use_projection: bool = True,
    ) -> float:
        """
        Calculate binding score.
        
        Args:
            molecule: Molecule tensor M
            delta_g: Mutation tensor ΔG
            use_projection: Whether to use binding projection
            
        Returns:
            Binding score
        """
        # Get molecule features (average over conformations)
        M_features = jnp.mean(molecule.tensor, axis=2)  # (N_atoms, F)
        M_features_flat = M_features.flatten()
        
        # Flatten delta_g
        delta_g_flat = delta_g.flatten()
        
        # Compute interaction: ⟨M | T_DNA | ΔG⟩
        interaction = self.interaction_tensor.compute_interaction(
            M_features_flat,
            delta_g_flat
        )
        
        # Apply binding projection if requested
        if use_projection:
            # Project molecule onto binding space
            M_projected = self.binding_projection.project(molecule.tensor)
            M_projected_features = jnp.mean(M_projected, axis=2).flatten()
            
            # Recompute with projected molecule
            interaction = self.interaction_tensor.compute_interaction(
                M_projected_features,
                delta_g_flat
            )
        
        return float(interaction)
    
    def calculate_effectiveness(
        self,
        molecule: MoleculeTensor,
        delta_g_list: List[Array],
        weights: Optional[Array] = None,
    ) -> float:
        """
        Calculate effectiveness score across multiple hotspots.
        
        E(M) = Σ_i ||P_bind · (Ω_M · M) · (Ω_f · G_i)||² · w_i
        
        Args:
            molecule: Molecule tensor
            delta_g_list: List of mutation tensors for different hotspots
            weights: Weights for each hotspot (None = uniform)
            
        Returns:
            Effectiveness score
        """
        if weights is None:
            weights = jnp.ones(len(delta_g_list)) / len(delta_g_list)
        
        effectiveness = 0.0
        
        for delta_g, weight in zip(delta_g_list, weights):
            # Project molecule
            M_projected = self.binding_projection.project(molecule.tensor)
            
            # Create temporary molecule with projected tensor
            temp_molecule = MoleculeTensor(
                num_atoms=molecule.num_atoms,
                num_features=molecule.num_features,
                num_conformations=molecule.num_conformations
            )
            temp_molecule.tensor = M_projected
            
            # Compute binding
            score = self.calculate_score(
                temp_molecule,
                delta_g,
                use_projection=False
            )
            
            # Add weighted contribution
            effectiveness += float(weight) * (score ** 2)
        
        return effectiveness

