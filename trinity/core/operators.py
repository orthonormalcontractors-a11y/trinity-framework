"""
Base operator classes for rotations and transformations.

Defines rotation operators including:
- Orthogonal rotations (unitary, Ω^T Ω = I)
- Near-orthogonal rotations
- Non-unitary rotations (dissipative, symmetry-breaking)
"""

from abc import ABC, abstractmethod
from typing import Optional, Union
import jax.numpy as jnp
from jax import Array
import numpy as np


class RotationOperator(ABC):
    """
    Abstract base class for rotation operators.
    
    Rotation operators transform vectors in sequence space:
    S' = Ω S
    """
    
    def __init__(self, dimension: int, dtype: type = jnp.float32):
        """
        Initialize rotation operator.
        
        Args:
            dimension: Dimension of the space on which this operator acts
            dtype: Data type for computations
        """
        self.dimension = dimension
        self.dtype = dtype
    
    @abstractmethod
    def apply(self, vector: Array) -> Array:
        """
        Apply rotation operator to a vector.
        
        Args:
            vector: Input vector (n,) or (batch, n)
            
        Returns:
            Rotated vector
        """
        pass
    
    @abstractmethod
    def get_matrix(self) -> Array:
        """
        Get the matrix representation of the operator.
        
        Returns:
            Rotation matrix (n×n)
        """
        pass
    
    def __matmul__(self, other: Union["RotationOperator", Array]) -> Union["RotationOperator", Array]:
        """
        Compose operators or apply to vector.
        
        Args:
            other: Another RotationOperator or a vector
            
        Returns:
            Composed operator or rotated vector
        """
        if isinstance(other, RotationOperator):
            return ComposedRotation([self, other])
        else:
            return self.apply(other)
    
    def __mul__(self, other: Union["RotationOperator", Array]) -> Union["RotationOperator", Array]:
        """Alias for __matmul__."""
        return self.__matmul__(other)
    
    def norm(self, ord: Union[int, str] = "fro") -> float:
        """
        Compute operator norm.
        
        Args:
            ord: Norm order ('fro' for Frobenius, 2 for spectral, etc.)
            
        Returns:
            Operator norm
        """
        matrix = self.get_matrix()
        if ord == "fro":
            return float(jnp.sqrt(jnp.sum(matrix ** 2)))
        elif ord == 2:
            return float(jnp.linalg.norm(matrix, ord=2))
        else:
            return float(jnp.linalg.norm(matrix, ord=ord))
    
    def is_orthogonal(self, tol: float = 1e-6) -> bool:
        """
        Check if operator is orthogonal (unitary).
        
        Args:
            tol: Tolerance for checking orthogonality
            
        Returns:
            True if Ω^T Ω ≈ I
        """
        matrix = self.get_matrix()
        product = jnp.dot(matrix.T, matrix)
        identity = jnp.eye(self.dimension, dtype=self.dtype)
        return bool(jnp.allclose(product, identity, atol=tol))


class OrthogonalRotation(RotationOperator):
    """
    Unitary rotation operator: Ω^T Ω = I.
    
    Preserves norms and angles (isometry).
    """
    
    def __init__(
        self,
        dimension: int,
        matrix: Optional[Array] = None,
        dtype: type = jnp.float32,
    ):
        """
        Initialize orthogonal rotation.
        
        Args:
            dimension: Dimension of the space
            matrix: Optional rotation matrix. If None, generates random orthogonal matrix.
            dtype: Data type for computations
        """
        super().__init__(dimension, dtype)
        
        if matrix is None:
            # Generate random orthogonal matrix using QR decomposition
            random_matrix = np.random.randn(dimension, dimension).astype(
                np.float32
            )
            Q, R = np.linalg.qr(random_matrix)
            self._matrix = jnp.array(Q, dtype=dtype)
        else:
            matrix = jnp.array(matrix, dtype=dtype)
            if matrix.shape != (dimension, dimension):
                raise ValueError(
                    f"Matrix must be {dimension}×{dimension}, got {matrix.shape}"
                )
            # Ensure orthogonality
            Q, R = jnp.linalg.qr(matrix)
            self._matrix = Q
    
    def apply(self, vector: Array) -> Array:
        """Apply orthogonal rotation."""
        vector = jnp.array(vector, dtype=self.dtype)
        if vector.ndim == 1:
            return jnp.dot(self._matrix, vector)
        else:
            # Batch processing
            return jnp.dot(vector, self._matrix.T)
    
    def get_matrix(self) -> Array:
        """Get rotation matrix."""
        return self._matrix
    
    def inverse(self) -> "OrthogonalRotation":
        """
        Get inverse rotation (transpose for orthogonal matrices).
        
        Returns:
            Inverse rotation operator
        """
        return OrthogonalRotation(
            dimension=self.dimension,
            matrix=self._matrix.T,
            dtype=self.dtype,
        )


class NearOrthogonalRotation(RotationOperator):
    """
    Near-orthogonal rotation operator.
    
    Approximately preserves norms and angles, with small deviations.
    """
    
    def __init__(
        self,
        dimension: int,
        matrix: Optional[Array] = None,
        deviation: float = 0.1,
        dtype: type = jnp.float32,
    ):
        """
        Initialize near-orthogonal rotation.
        
        Args:
            dimension: Dimension of the space
            matrix: Optional base matrix. If None, starts from orthogonal matrix.
            deviation: Amount of deviation from orthogonality (0-1)
            dtype: Data type for computations
        """
        super().__init__(dimension, dtype)
        self.deviation = deviation
        
        if matrix is None:
            # Start with orthogonal matrix
            random_matrix = np.random.randn(dimension, dimension).astype(
                np.float32
            )
            Q, R = np.linalg.qr(random_matrix)
            base_matrix = jnp.array(Q, dtype=dtype)
        else:
            base_matrix = jnp.array(matrix, dtype=dtype)
            if base_matrix.shape != (dimension, dimension):
                raise ValueError(
                    f"Matrix must be {dimension}×{dimension}, got {base_matrix.shape}"
                )
        
        # Add deviation from orthogonality
        noise = deviation * np.random.randn(dimension, dimension).astype(
            np.float32
        )
        self._matrix = base_matrix + jnp.array(noise, dtype=dtype)
    
    def apply(self, vector: Array) -> Array:
        """Apply near-orthogonal rotation."""
        vector = jnp.array(vector, dtype=self.dtype)
        if vector.ndim == 1:
            return jnp.dot(self._matrix, vector)
        else:
            return jnp.dot(vector, self._matrix.T)
    
    def get_matrix(self) -> Array:
        """Get rotation matrix."""
        return self._matrix


class NonUnitaryRotation(RotationOperator):
    """
    General (non-unitary) rotation operator.
    
    Can be dissipative, symmetry-breaking, or lossy.
    Represents pathological transformations.
    """
    
    def __init__(
        self,
        dimension: int,
        matrix: Optional[Array] = None,
        dtype: type = jnp.float32,
    ):
        """
        Initialize non-unitary rotation.
        
        Args:
            dimension: Dimension of the space
            matrix: Optional rotation matrix. If None, generates random matrix.
            dtype: Data type for computations
        """
        super().__init__(dimension, dtype)
        
        if matrix is None:
            # Generate random matrix (not necessarily orthogonal)
            self._matrix = jnp.array(
                np.random.randn(dimension, dimension).astype(np.float32),
                dtype=dtype,
            )
        else:
            self._matrix = jnp.array(matrix, dtype=dtype)
            if self._matrix.shape != (dimension, dimension):
                raise ValueError(
                    f"Matrix must be {dimension}×{dimension}, got {self._matrix.shape}"
                )
    
    def apply(self, vector: Array) -> Array:
        """Apply non-unitary rotation."""
        vector = jnp.array(vector, dtype=self.dtype)
        if vector.ndim == 1:
            return jnp.dot(self._matrix, vector)
        else:
            return jnp.dot(vector, self._matrix.T)
    
    def get_matrix(self) -> Array:
        """Get rotation matrix."""
        return self._matrix
    
    def singular_values(self) -> Array:
        """
        Get singular values of the operator.
        
        Returns:
            Singular values (n,)
        """
        return jnp.linalg.svd(self._matrix, compute_uv=False)
    
    def condition_number(self) -> float:
        """
        Compute condition number (measure of numerical stability).
        
        Returns:
            Condition number (ratio of largest to smallest singular value)
        """
        svals = self.singular_values()
        return float(jnp.max(svals) / jnp.min(svals))


class ComposedRotation(RotationOperator):
    """
    Non-commutative composition of rotation operators.
    
    Represents ordered composition: Ω_total = Ω_n ... Ω_2 Ω_1
    """
    
    def __init__(self, operators: list[RotationOperator]):
        """
        Initialize composed rotation.
        
        Args:
            operators: List of rotation operators to compose (applied right-to-left)
        """
        if not operators:
            raise ValueError("Must provide at least one operator")
        
        # Check dimensions match
        dim = operators[0].dimension
        for op in operators[1:]:
            if op.dimension != dim:
                raise ValueError(
                    f"All operators must have same dimension, got {dim} and {op.dimension}"
                )
        
        super().__init__(dim, operators[0].dtype)
        self.operators = operators
    
    def apply(self, vector: Array) -> Array:
        """Apply composed rotation (right-to-left order)."""
        result = vector
        for op in reversed(self.operators):  # Apply right-to-left
            result = op.apply(result)
        return result
    
    def get_matrix(self) -> Array:
        """Get composed rotation matrix."""
        result = self.operators[0].get_matrix()
        for op in self.operators[1:]:
            result = jnp.dot(op.get_matrix(), result)
        return result

