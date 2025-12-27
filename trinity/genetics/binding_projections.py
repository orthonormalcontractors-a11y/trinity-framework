"""
Binding projection operators.

Projects onto binding-prone conformational space: P_bind
"""

from typing import Optional
import jax.numpy as jnp
from jax import Array
import numpy as np

from trinity.genetics.molecule_tensors import MoleculeTensor


class BindingProjection:
    """
    Binding projection operator.
    
    P_bind projects molecules onto binding-prone conformational space.
    """
    
    def __init__(
        self,
        dimension: int,
        binding_subspace_dim: Optional[int] = None,
        dtype: type = jnp.float32,
    ):
        """
        Initialize binding projection.
        
        Args:
            dimension: Full dimension
            binding_subspace_dim: Dimension of binding subspace (None = dimension // 2)
            dtype: Data type
        """
        self.dimension = dimension
        self.binding_subspace_dim = binding_subspace_dim or (dimension // 2)
        self.dtype = dtype
        
        # Create projection matrix: P_bind = |v_bind⟩⟨v_bind|
        # Use random orthogonal projection
        np.random.seed(42)
        basis = np.random.randn(self.dimension, self.binding_subspace_dim)
        Q, R = np.linalg.qr(basis)
        self.projection_matrix = jnp.array(Q @ Q.T, dtype=dtype)
    
    def project(
        self,
        molecule: MoleculeTensor,
        delta_g: Optional[Array] = None,
    ) -> Array:
        """
        Project molecule onto binding subspace.
        
        Args:
            molecule: Molecule tensor M
            delta_g: Optional mutation tensor ΔG for context-dependent projection
            
        Returns:
            Projected molecule tensor
        """
        # Flatten molecule tensor
        M_flat = molecule.tensor.flatten()
        
        # Handle dimension mismatch
        proj_dim = min(self.projection_matrix.shape[0], len(M_flat))
        mol_dim = min(self.projection_matrix.shape[1], len(M_flat))
        
        if proj_dim > 0 and mol_dim > 0:
            # Extract matching dimensions
            proj_mat = self.projection_matrix[:proj_dim, :mol_dim]
            M_subset = M_flat[:mol_dim]
            
            # Project: P_bind · M
            projected_flat = jnp.dot(proj_mat, M_subset)
            
            # Pad or truncate to original size
            if len(projected_flat) < len(M_flat):
                padding = jnp.zeros(len(M_flat) - len(projected_flat), dtype=self.dtype)
                projected_flat = jnp.concatenate([projected_flat, padding])
            elif len(projected_flat) > len(M_flat):
                projected_flat = projected_flat[:len(M_flat)]
        else:
            projected_flat = M_flat
        
        # Reshape back to original shape
        projected = projected_flat.reshape(molecule.tensor.shape)
        
        return projected
    
    def get_matrix(self) -> Array:
        """Get projection matrix."""
        return self.projection_matrix

