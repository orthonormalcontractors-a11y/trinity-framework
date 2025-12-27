"""
Projection operators for folding.

Implements neural network-based and analytic folding operators.
"""

from typing import Optional
import jax.numpy as jnp
from jax import Array
from trinity.core.projections import (
    FoldingProjection,
    LinearFoldingProjection,
    NonlinearFoldingProjection,
)


class FoldingOperator(FoldingProjection):
    """
    Neural network-based folding operator: Π_f.
    
    Trainable projection from sequence space to structure space.
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        geometric_dim: int = 3,
        hidden_dims: tuple = (128, 64),
        activation: str = "relu",
        linear: bool = False,
        dtype: type = jnp.float32,
    ):
        """
        Initialize folding operator.
        
        Args:
            input_dim: Dimension of input sequence space
            output_dim: First dimension of output structure space
            geometric_dim: Geometric dimension of structure space
            hidden_dims: Hidden layer dimensions (for nonlinear)
            activation: Activation function (for nonlinear)
            linear: Whether to use linear projection (faster, less expressive)
            dtype: Data type for computations
        """
        super().__init__(input_dim, output_dim, geometric_dim, dtype)
        self.linear = linear
        
        if linear:
            self._projection = LinearFoldingProjection(
                input_dim=input_dim,
                output_dim=output_dim,
                geometric_dim=geometric_dim,
                dtype=dtype,
            )
        else:
            self._projection = NonlinearFoldingProjection(
                input_dim=input_dim,
                output_dim=output_dim,
                geometric_dim=geometric_dim,
                hidden_dims=hidden_dims,
                activation=activation,
                dtype=dtype,
            )
    
    def project(self, sequence: Array) -> Array:
        """Project sequence to structure."""
        return self._projection.project(sequence)
    
    def kernel_dimension(self) -> int:
        """Get kernel dimension."""
        return self._projection.kernel_dimension()
    
    def projection_fidelity(self, sequence1: Array, sequence2: Array) -> float:
        """Compute projection fidelity."""
        return self._projection.projection_fidelity(sequence1, sequence2)


class AnalyticProjection(FoldingProjection):
    """
    Rule-based analytic projection (optional, for testing).
    
    Uses simple geometric rules rather than learned mappings.
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        geometric_dim: int = 3,
        rule: str = "linear",
        dtype: type = jnp.float32,
    ):
        """
        Initialize analytic projection.
        
        Args:
            input_dim: Dimension of input sequence space
            output_dim: First dimension of output structure space
            geometric_dim: Geometric dimension of structure space
            rule: Projection rule ('linear', 'spiral', 'helix')
            dtype: Data type for computations
        """
        super().__init__(input_dim, output_dim, geometric_dim, dtype)
        self.rule = rule
    
    def project(self, sequence: Array) -> Array:
        """Project sequence to structure using analytic rule."""
        sequence = jnp.array(sequence, dtype=self.dtype)
        
        if sequence.ndim == 1:
            seq_flat = sequence
        else:
            seq_flat = jnp.ravel(sequence)
        
        # Ensure correct dimension
        if seq_flat.shape[0] != self.input_dim:
            # Pad or truncate
            if seq_flat.shape[0] < self.input_dim:
                padding = jnp.zeros(
                    self.input_dim - seq_flat.shape[0], dtype=self.dtype
                )
                seq_flat = jnp.concatenate([seq_flat, padding])
            else:
                seq_flat = seq_flat[: self.input_dim]
        
        if self.rule == "linear":
            # Simple linear mapping
            structure = self._linear_projection(seq_flat)
        elif self.rule == "spiral":
            # Spiral structure
            structure = self._spiral_projection(seq_flat)
        elif self.rule == "helix":
            # Helical structure
            structure = self._helix_projection(seq_flat)
        else:
            raise ValueError(f"Unknown rule: {self.rule}")
        
        return structure.reshape(self.output_dim, self.geometric_dim)
    
    def _linear_projection(self, sequence: Array) -> Array:
        """Linear projection rule."""
        # Map sequence to coordinates along a line
        n = self.output_dim
        coords = jnp.zeros((n, self.geometric_dim), dtype=self.dtype)
        
        for i in range(n):
            idx = (i * self.input_dim) // n
            if idx < self.input_dim:
                value = sequence[idx]
                coords = coords.at[i, 0].set(value)
                coords = coords.at[i, 1].set(value * 0.5)
                coords = coords.at[i, 2].set(value * 0.25)
        
        return coords
    
    def _spiral_projection(self, sequence: Array) -> Array:
        """Spiral projection rule."""
        n = self.output_dim
        coords = jnp.zeros((n, self.geometric_dim), dtype=self.dtype)
        
        for i in range(n):
            idx = (i * self.input_dim) // n
            if idx < self.input_dim:
                value = sequence[idx]
                angle = 2 * jnp.pi * i / n
                radius = 1.0 + value
                coords = coords.at[i, 0].set(radius * jnp.cos(angle))
                coords = coords.at[i, 1].set(radius * jnp.sin(angle))
                coords = coords.at[i, 2].set(i * 0.1)
        
        return coords
    
    def _helix_projection(self, sequence: Array) -> Array:
        """Helical projection rule."""
        n = self.output_dim
        coords = jnp.zeros((n, self.geometric_dim), dtype=self.dtype)
        
        for i in range(n):
            idx = (i * self.input_dim) // n
            if idx < self.input_dim:
                value = sequence[idx]
                angle = 2 * jnp.pi * i / n
                radius = 1.0
                height = i * 0.2 + value
                coords = coords.at[i, 0].set(radius * jnp.cos(angle))
                coords = coords.at[i, 1].set(radius * jnp.sin(angle))
                coords = coords.at[i, 2].set(height)
        
        return coords
    
    def kernel_dimension(self) -> int:
        """Estimate kernel dimension."""
        # For analytic projections, kernel dimension is approximate
        return max(0, self.input_dim - self.output_dim * self.geometric_dim)

