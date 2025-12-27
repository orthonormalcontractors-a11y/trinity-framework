"""
DNA-molecule interaction tensors.

Defines T_DNA for calculating binding scores: BindingScore(M, ΔG) = ⟨M | T_DNA | ΔG⟩
"""

from typing import List, Optional
import jax.numpy as jnp
from jax import Array
import numpy as np

from trinity.genetics.molecule_tensors import MoleculeTensor


class DNAInteractionTensor:
    """
    DNA-molecule interaction tensor.
    
    T_DNA encodes electrostatic, Van der Waals, and hydrogen bonding interactions.
    """
    
    def __init__(
        self,
        interaction_types: Optional[List[str]] = None,
        interaction_dim: int = 64,
        dtype: type = jnp.float32,
    ):
        """
        Initialize interaction tensor.
        
        Args:
            interaction_types: List of interaction types (default: ["electrostatic", "vdw", "hbond"])
            interaction_dim: Dimension of interaction space
            dtype: Data type
        """
        if interaction_types is None:
            interaction_types = ["electrostatic", "vdw", "hbond"]
        
        self.interaction_types = interaction_types
        self.interaction_dim = interaction_dim
        self.dtype = dtype
        
        # Initialize interaction tensor
        # T_DNA is a learnable parameter tensor
        # For now, use identity with some structure
        np.random.seed(42)
        self.tensor = jnp.array(
            np.random.randn(interaction_dim, interaction_dim).astype(np.float32) * 0.1,
            dtype=dtype
        )
        # Add identity component for stability
        self.tensor = self.tensor + jnp.eye(interaction_dim, dtype=dtype) * 0.5
    
    def compute_binding_score(
        self,
        molecule: MoleculeTensor,
        delta_g: Array,
    ) -> float:
        """
        Compute binding score.
        
        BindingScore(M, ΔG) = ⟨M | T_DNA | ΔG⟩
        
        Args:
            molecule: Molecule tensor M
            delta_g: Mutation tensor ΔG
            
        Returns:
            Binding score
        """
        # Flatten molecule features
        M_flat = molecule.tensor.flatten()
        
        # Flatten delta_g
        delta_g_flat = delta_g.flatten()
        
        # Handle dimension mismatches
        min_dim = min(len(M_flat), len(delta_g_flat), self.interaction_dim)
        
        if min_dim == 0:
            return 0.0
        
        # Extract matching dimensions
        M_subset = M_flat[:min_dim]
        delta_g_subset = delta_g_flat[:min_dim]
        T_subset = self.tensor[:min_dim, :min_dim]
        
        # Compute: ⟨M | T_DNA | ΔG⟩ = M^T @ T_DNA @ ΔG
        intermediate = jnp.dot(T_subset, delta_g_subset)
        binding_score = jnp.dot(M_subset, intermediate)
        
        return float(binding_score)
    
    def get_matrix(self) -> Array:
        """Get interaction matrix."""
        return self.tensor

