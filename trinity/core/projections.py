"""
Projection operators for mapping sequence space to structure space.

Defines folding projection: Π_f : H_S → H_P
This is a nonlinear, many-to-one mapping with degenerate kernels.
"""

from abc import ABC, abstractmethod
from typing import Optional, Tuple
import jax.numpy as jnp
from jax import Array
import numpy as np


class FoldingProjection(ABC):
    """
    Abstract base class for folding projection operators.
    
    Maps from sequence space H_S to structure space H_P:
    P = Π_f(S)
    
    This is generally nonlinear and many-to-one (information loss).
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        geometric_dim: int = 3,
        dtype: type = jnp.float32,
    ):
        """
        Initialize folding projection.
        
        Args:
            input_dim: Dimension of input sequence space (n)
            output_dim: First dimension of output structure space (m)
            geometric_dim: Geometric dimension of structure space (d)
            dtype: Data type for computations
        """
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.geometric_dim = geometric_dim
        self.dtype = dtype
    
    @abstractmethod
    def project(self, sequence: Array) -> Array:
        """
        Project sequence to structure.
        
        Args:
            sequence: Sequence vector in H_S (n,) or (batch, n)
            
        Returns:
            Structure tensor in H_P (m, d) or (batch, m, d)
        """
        pass
    
    def __call__(self, sequence: Array) -> Array:
        """Alias for project."""
        return self.project(sequence)
    
    @abstractmethod
    def kernel_dimension(self) -> int:
        """
        Get dimension of degenerate kernel (null space).
        
        Returns:
            Dimension of kernel (information loss)
        """
        pass
    
    def projection_fidelity(
        self, sequence1: Array, sequence2: Array
    ) -> float:
        """
        Compute projection fidelity between two sequences.
        
        Measures how well the projection preserves differences:
        fidelity = ||Π_f(S1) - Π_f(S2)|| / ||S1 - S2||
        
        Args:
            sequence1: First sequence
            sequence2: Second sequence
            
        Returns:
            Fidelity score (higher = better preservation)
        """
        struct1 = self.project(sequence1)
        struct2 = self.project(sequence2)
        
        seq_diff = jnp.linalg.norm(sequence1 - sequence2)
        struct_diff = jnp.linalg.norm(struct1 - struct2)
        
        if seq_diff < 1e-10:
            return 1.0  # Sequences are identical
        
        return float(struct_diff / seq_diff)


class LinearFoldingProjection(FoldingProjection):
    """
    Linear folding projection (simplified model).
    
    Uses a linear transformation matrix: P = W S
    where W is (m×d, n) matrix.
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        geometric_dim: int = 3,
        weight_matrix: Optional[Array] = None,
        dtype: type = jnp.float32,
    ):
        """
        Initialize linear folding projection.
        
        Args:
            input_dim: Dimension of input sequence space
            output_dim: First dimension of output structure space
            geometric_dim: Geometric dimension of structure space
            weight_matrix: Optional weight matrix. If None, generates random matrix.
            dtype: Data type for computations
        """
        super().__init__(input_dim, output_dim, geometric_dim, dtype)
        
        total_output_dim = output_dim * geometric_dim
        
        if weight_matrix is None:
            # Initialize with random weights
            self.weight_matrix = jnp.array(
                np.random.randn(total_output_dim, input_dim).astype(np.float32),
                dtype=dtype,
            )
        else:
            self.weight_matrix = jnp.array(weight_matrix, dtype=dtype)
            if self.weight_matrix.shape != (total_output_dim, input_dim):
                raise ValueError(
                    f"Weight matrix must be ({total_output_dim}, {input_dim}), "
                    f"got {self.weight_matrix.shape}"
                )
    
    def project(self, sequence: Array) -> Array:
        """Project sequence to structure using linear transformation."""
        sequence = jnp.array(sequence, dtype=self.dtype)
        
        if sequence.ndim == 1:
            # Single sequence
            flat_structure = jnp.dot(self.weight_matrix, sequence)
            return flat_structure.reshape(self.output_dim, self.geometric_dim)
        else:
            # Batch processing
            batch_size = sequence.shape[0]
            flat_structures = jnp.dot(sequence, self.weight_matrix.T)
            return flat_structures.reshape(
                batch_size, self.output_dim, self.geometric_dim
            )
    
    def kernel_dimension(self) -> int:
        """Compute kernel dimension (null space of weight matrix)."""
        # Kernel dimension = input_dim - rank(weight_matrix)
        rank = jnp.linalg.matrix_rank(self.weight_matrix)
        return int(self.input_dim - rank)


class NonlinearFoldingProjection(FoldingProjection):
    """
    Nonlinear folding projection using a neural network.
    
    Uses JAX/Flax for trainable nonlinear mappings.
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        geometric_dim: int = 3,
        hidden_dims: Tuple[int, ...] = (128, 64),
        activation: str = "relu",
        dtype: type = jnp.float32,
    ):
        """
        Initialize nonlinear folding projection.
        
        Args:
            input_dim: Dimension of input sequence space
            output_dim: First dimension of output structure space
            geometric_dim: Geometric dimension of structure space
            hidden_dims: Hidden layer dimensions
            activation: Activation function name
            dtype: Data type for computations
        """
        super().__init__(input_dim, output_dim, geometric_dim, dtype)
        self.hidden_dims = hidden_dims
        self.activation = activation
        
        # Initialize network parameters
        self.params = self._initialize_params()
    
    def _initialize_params(self) -> dict:
        """Initialize neural network parameters."""
        params = {}
        total_output_dim = self.output_dim * self.geometric_dim
        
        # Input layer
        import jax.random as jrandom
        key = jrandom.PRNGKey(0)
        prev_dim = self.input_dim

        for i, hidden_dim in enumerate(self.hidden_dims):
            key, subkey = jrandom.split(key)
            w = jnp.array(
                np.random.randn(prev_dim, hidden_dim).astype(np.float32)
                * np.sqrt(2.0 / prev_dim),
                dtype=self.dtype,
            )
            b = jnp.zeros(hidden_dim, dtype=self.dtype)
            params[f"layer_{i}"] = {"w": w, "b": b}
            prev_dim = hidden_dim
        
        # Output layer
        key, subkey = jrandom.split(key)
        w = jnp.array(
            np.random.randn(prev_dim, total_output_dim).astype(np.float32)
            * np.sqrt(2.0 / prev_dim),
            dtype=self.dtype,
        )
        b = jnp.zeros(total_output_dim, dtype=self.dtype)
        params["output"] = {"w": w, "b": b}
        
        return params
    
    def _apply_activation(self, x: Array) -> Array:
        """Apply activation function."""
        if self.activation == "relu":
            return jnp.maximum(x, 0)
        elif self.activation == "tanh":
            return jnp.tanh(x)
        elif self.activation == "sigmoid":
            return 1 / (1 + jnp.exp(-x))
        else:
            raise ValueError(f"Unknown activation: {self.activation}")
    
    def _forward(self, sequence: Array, params: dict) -> Array:
        """Forward pass through network."""
        x = sequence
        
        # Hidden layers
        for i in range(len(self.hidden_dims)):
            layer_params = params[f"layer_{i}"]
            x = jnp.dot(x, layer_params["w"]) + layer_params["b"]
            x = self._apply_activation(x)
        
        # Output layer
        output_params = params["output"]
        x = jnp.dot(x, output_params["w"]) + output_params["b"]
        
        return x
    
    def project(self, sequence: Array) -> Array:
        """Project sequence to structure using nonlinear transformation."""
        sequence = jnp.array(sequence, dtype=self.dtype)
        
        if sequence.ndim == 1:
            # Single sequence
            flat_structure = self._forward(sequence, self.params)
            return flat_structure.reshape(self.output_dim, self.geometric_dim)
        else:
            # Batch processing
            batch_size = sequence.shape[0]
            flat_structures = jnp.array(
                [self._forward(seq, self.params) for seq in sequence]
            )
            return flat_structures.reshape(
                batch_size, self.output_dim, self.geometric_dim
            )
    
    def kernel_dimension(self) -> int:
        """
        Estimate kernel dimension for nonlinear projection.
        
        For nonlinear projections, this is approximate.
        """
        # For nonlinear mappings, kernel dimension is harder to compute exactly
        # Return approximate value based on information-theoretic bounds
        return max(0, self.input_dim - self.output_dim * self.geometric_dim)

