"""
Generational OTR rotation operators.

Implements Ω_f = R(n · θ₀) with generational cycles.
"""

from typing import Optional
import jax.numpy as jnp
from jax import Array
import numpy as np
from trinity.core.operators import RotationOperator, OrthogonalRotation


class FundamentalRotation:
    """
    Fundamental rotation operator with stabilized moduli.
    
    Implements R(θ₀) where θ₀ ≈ 42° (fundamental rotation angle).
    """
    
    def __init__(
        self,
        dimension: int,
        theta_0: float = 42.0 * np.pi / 180.0,  # ≈42° in radians
        dtype: type = jnp.float32,
    ):
        """
        Initialize fundamental rotation.
        
        Args:
            dimension: Dimension of rotation space
            theta_0: Fundamental rotation angle (radians)
            dtype: Data type
        """
        self.dimension = dimension
        self.theta_0 = theta_0
        self.dtype = dtype
        
        # Generate fundamental rotation matrix
        # Using Givens rotation in 2D subspaces
        self.matrix = self._generate_fundamental_rotation()
    
    def _generate_fundamental_rotation(self) -> Array:
        """Generate fundamental rotation matrix."""
        # Create rotation in 2D subspaces
        cos_theta = jnp.cos(self.theta_0)
        sin_theta = jnp.sin(self.theta_0)
        
        # Build block-diagonal rotation
        matrix = jnp.eye(self.dimension, dtype=self.dtype)
        
        # Apply rotations in pairs
        for i in range(0, self.dimension - 1, 2):
            rot_2d = jnp.array(
                [[cos_theta, -sin_theta], [sin_theta, cos_theta]],
                dtype=self.dtype,
            )
            matrix = matrix.at[i : i + 2, i : i + 2].set(rot_2d)
        
        return matrix
    
    def get_matrix(self) -> Array:
        """Get fundamental rotation matrix."""
        return self.matrix


class GenerationalOTRRotation(RotationOperator):
    """
    Generational OTR rotation operator.
    
    Ω_f = R(n · θ₀)
    where n indexes the generational/homology cycle.
    """
    
    def __init__(
        self,
        dimension: int,
        generation: int = 0,
        theta_0: float = 42.0 * np.pi / 180.0,
        dtype: type = jnp.float32,
    ):
        """
        Initialize generational OTR rotation.
        
        Args:
            dimension: Dimension of rotation space
            generation: Generational cycle index (n)
            theta_0: Fundamental rotation angle (radians)
            dtype: Data type
        """
        super().__init__(dimension, dtype)
        self.generation = generation
        self.theta_0 = theta_0
        
        # Create fundamental rotation
        self.fundamental = FundamentalRotation(
            dimension=dimension, theta_0=theta_0, dtype=dtype
        )
        
        # Compute generational rotation: R(n · θ₀)
        self._matrix = self._compute_generational_rotation()
    
    def _compute_generational_rotation(self) -> Array:
        """Compute rotation for generation n."""
        # R(n · θ₀) = R(θ₀)^n
        base_matrix = self.fundamental.get_matrix()
        
        # Compute matrix power
        result = jnp.eye(self.dimension, dtype=self.dtype)
        for _ in range(abs(self.generation)):
            if self.generation >= 0:
                result = jnp.dot(result, base_matrix)
            else:
                result = jnp.dot(result, jnp.linalg.inv(base_matrix))
        
        return result
    
    def apply(self, vector: Array) -> Array:
        """Apply generational rotation."""
        vector = jnp.array(vector, dtype=self.dtype)
        if vector.ndim == 1:
            return jnp.dot(self._matrix, vector)
        else:
            return jnp.dot(vector, self._matrix.T)
    
    def get_matrix(self) -> Array:
        """Get rotation matrix."""
        return self._matrix
    
    def advance_generation(self, steps: int = 1) -> "GenerationalOTRRotation":
        """
        Advance to next generation.
        
        Args:
            steps: Number of generations to advance
            
        Returns:
            New rotation for advanced generation
        """
        return GenerationalOTRRotation(
            dimension=self.dimension,
            generation=self.generation + steps,
            theta_0=self.theta_0,
            dtype=self.dtype,
        )
    
    def set_generation(self, generation: int):
        """Set generation and recompute rotation."""
        self.generation = generation
        self._matrix = self._compute_generational_rotation()
    
    def set_angle(self, angle: float):
        """Set rotation angle (updates theta_0)."""
        self.theta_0 = angle
        self.fundamental = FundamentalRotation(
            dimension=self.dimension, theta_0=angle, dtype=self.dtype
        )
        self._matrix = self._compute_generational_rotation()
    
    def get_angle(self) -> float:
        """Get current rotation angle."""
        return self.generation * self.theta_0
    
    def get_rotation_angle(self) -> float:
        """
        Get effective rotation angle.
        
        Returns:
            Rotation angle: n · θ₀
        """
        return float(self.generation * self.theta_0)


class TensorRotationOperator:
    """
    High-dimensional tensor rotation operator.
    
    Acts on rank-3+ gene tensors: G' = Ω_f · G
    """
    
    def __init__(
        self,
        nucleotide_dim: int = 4,
        length: int = 100,
        context_dim: int = 8,
        generation: int = 0,
        theta_0: float = 42.0 * np.pi / 180.0,
    ):
        """
        Initialize tensor rotation operator.
        
        Args:
            nucleotide_dim: Nucleotide dimension (4)
            length: Gene length (L)
            context_dim: Context dimension (D)
            generation: Generational cycle (n)
            theta_0: Fundamental rotation angle
        """
        self.nucleotide_dim = nucleotide_dim
        self.length = length
        self.context_dim = context_dim
        self.generation = generation
        self.theta_0 = theta_0
        
        # Create rotations for each dimension
        self.nucleotide_rotation = GenerationalOTRRotation(
            dimension=nucleotide_dim, generation=generation, theta_0=theta_0
        )
        self.context_rotation = GenerationalOTRRotation(
            dimension=context_dim, generation=generation, theta_0=theta_0
        )
    
    def apply(self, gene_tensor: Array) -> Array:
        """
        Apply tensor rotation to gene tensor.
        
        G' = Ω_f · G
        where G ∈ R^{4 × L × D}
        
        Args:
            gene_tensor: Gene tensor (4, L, D)
            
        Returns:
            Rotated gene tensor
        """
        gene_tensor = jnp.array(gene_tensor)
        
        # Rotate nucleotide dimension
        # Reshape: (4, L, D) -> (L, D, 4) -> rotate -> (4, L, D)
        rotated = jnp.einsum(
            "ij,jkl->ikl",
            self.nucleotide_rotation.get_matrix(),
            gene_tensor,
        )
        
        # Rotate context dimension
        rotated = jnp.einsum(
            "ijk,kl->ijl",
            rotated,
            self.context_rotation.get_matrix(),
        )
        
        return rotated

