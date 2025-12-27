"""
OTR rotation implementations.

Defines rotation operators for pathology (Ω_d) and intervention (Ω_c).
"""

from typing import Optional
import jax.numpy as jnp
from jax import Array
import numpy as np
from trinity.core.operators import (
    RotationOperator,
    OrthogonalRotation,
    NearOrthogonalRotation,
    NonUnitaryRotation,
)


class OTRRotation(RotationOperator):
    """
    Main OTR rotation class with configurable orthogonality.
    
    Can represent healthy (orthogonal), near-healthy (near-orthogonal),
    or pathological (non-unitary) rotations.
    """
    
    def __init__(
        self,
        dimension: int,
        orthogonal: bool = True,
        deviation: float = 0.0,
        matrix: Optional[Array] = None,
        dtype: type = jnp.float32,
    ):
        """
        Initialize OTR rotation.
        
        Args:
            dimension: Dimension of the space
            orthogonal: Whether rotation should be orthogonal
            deviation: Deviation from orthogonality (0-1, only used if orthogonal=False)
            matrix: Optional rotation matrix
            dtype: Data type for computations
        """
        super().__init__(dimension, dtype)
        self.orthogonal = orthogonal
        self.deviation = deviation
        
        # Create underlying rotation operator
        if orthogonal:
            if deviation == 0.0:
                self._rotation = OrthogonalRotation(
                    dimension=dimension, matrix=matrix, dtype=dtype
                )
            else:
                self._rotation = NearOrthogonalRotation(
                    dimension=dimension,
                    matrix=matrix,
                    deviation=deviation,
                    dtype=dtype,
                )
        else:
            self._rotation = NonUnitaryRotation(
                dimension=dimension, matrix=matrix, dtype=dtype
            )
    
    def apply(self, vector: Array) -> Array:
        """Apply OTR rotation."""
        return self._rotation.apply(vector)
    
    def get_matrix(self) -> Array:
        """Get rotation matrix."""
        return self._rotation.get_matrix()
    
    def set_angle(self, angle: float):
        """Set rotation angle."""
        # Update rotation matrix with new angle
        cos_theta = jnp.cos(angle)
        sin_theta = jnp.sin(angle)
        
        # Create 2D rotation and embed in higher dimension
        matrix = jnp.eye(self.dimension, dtype=self.dtype)
        if self.dimension >= 2:
            rot_2d = jnp.array(
                [[cos_theta, -sin_theta], [sin_theta, cos_theta]],
                dtype=self.dtype,
            )
            matrix = matrix.at[0:2, 0:2].set(rot_2d)
        
        # Update underlying rotation
        if self.orthogonal:
            if self.deviation == 0.0:
                self._rotation = OrthogonalRotation(
                    dimension=self.dimension, matrix=matrix, dtype=self.dtype
                )
            else:
                self._rotation = NearOrthogonalRotation(
                    dimension=self.dimension,
                    matrix=matrix,
                    deviation=self.deviation,
                    dtype=self.dtype,
                )
        else:
            self._rotation = NonUnitaryRotation(
                dimension=self.dimension, matrix=matrix, dtype=self.dtype
            )
    
    def get_angle(self) -> float:
        """Get rotation angle from matrix."""
        matrix = self.get_matrix()
        if self.dimension >= 2:
            # Extract angle from 2D rotation block
            return float(jnp.arctan2(matrix[1, 0], matrix[0, 0]))
        return 0.0
    
    def inverse(self) -> "OTRRotation":
        """
        Get inverse rotation.
        
        Returns:
            Inverse rotation operator
        """
        if self.orthogonal:
            # For orthogonal rotations, inverse is transpose
            return OTRRotation(
                dimension=self.dimension,
                orthogonal=True,
                matrix=self.get_matrix().T,
                dtype=self.dtype,
            )
        else:
            # For non-unitary rotations, use pseudo-inverse
            matrix = self.get_matrix()
            try:
                inv_matrix = jnp.linalg.pinv(matrix)
            except:
                # Fallback to transpose if pinv fails
                inv_matrix = matrix.T
            return OTRRotation(
                dimension=self.dimension,
                orthogonal=False,
                matrix=inv_matrix,
                dtype=self.dtype,
            )


class PathologyRotation(OTRRotation):
    """
    Pathology rotation operator: Ω_d for disease states.
    
    Represents non-orthogonal (dissipative, symmetry-breaking) transformations
    that lead to misaligned states.
    """
    
    def __init__(
        self,
        dimension: int,
        matrix: Optional[Array] = None,
        severity: float = 0.5,
        dtype: type = jnp.float32,
    ):
        """
        Initialize pathology rotation.
        
        Args:
            dimension: Dimension of the space
            matrix: Optional rotation matrix. If None, generates pathological matrix.
            severity: Severity of pathology (0-1, affects deviation from orthogonality)
            dtype: Data type for computations
        """
        # Generate pathological matrix if not provided
        if matrix is None:
            # Start with orthogonal matrix
            base_orthogonal = OrthogonalRotation(dimension=dimension, dtype=dtype)
            base_matrix = base_orthogonal.get_matrix()
            
            # Add pathological perturbation
            perturbation = severity * np.random.randn(dimension, dimension).astype(
                np.float32
            )
            matrix = base_matrix + jnp.array(perturbation, dtype=dtype)
        
        super().__init__(
            dimension=dimension,
            orthogonal=False,
            matrix=matrix,
            dtype=dtype,
        )
        self.severity = severity
    
    def condition_number(self) -> float:
        """
        Get condition number (measure of pathology severity).
        
        Returns:
            Condition number (higher = more severe pathology)
        """
        if isinstance(self._rotation, NonUnitaryRotation):
            return self._rotation.condition_number()
        else:
            return 1.0  # Orthogonal rotations have condition number 1


class InterventionRotation(OTRRotation):
    """
    Intervention rotation operator: Ω_c for corrective operators.
    
    Represents operators that attempt to restore alignment:
    Ω_c ≈ Ω_d^{-1}
    """
    
    def __init__(
        self,
        dimension: int,
        target_pathology: Optional[PathologyRotation] = None,
        matrix: Optional[Array] = None,
        dtype: type = jnp.float32,
    ):
        """
        Initialize intervention rotation.
        
        Args:
            dimension: Dimension of the space
            target_pathology: Optional pathology rotation to correct
            matrix: Optional rotation matrix. If None, generates from pathology.
            dtype: Data type for computations
        """
        if matrix is None:
            if target_pathology is not None:
                # Try to approximate inverse of pathology
                pathology_matrix = target_pathology.get_matrix()
                try:
                    matrix = jnp.linalg.pinv(pathology_matrix)
                except:
                    # Fallback to transpose
                    matrix = pathology_matrix.T
            else:
                # Generate orthogonal rotation (healthy intervention)
                base_orthogonal = OrthogonalRotation(dimension=dimension, dtype=dtype)
                matrix = base_orthogonal.get_matrix()
        
        super().__init__(
            dimension=dimension,
            orthogonal=True,  # Interventions should be orthogonal (restore health)
            matrix=matrix,
            dtype=dtype,
        )
        self.target_pathology = target_pathology
    
    def effectiveness(
        self, pathology: PathologyRotation
    ) -> float:
        """
        Measure effectiveness against a pathology.
        
        Computes how well this intervention compensates for the pathology:
        effectiveness = ||Ω_c Ω_d - I||
        
        Args:
            pathology: Pathology rotation to test against
            
        Returns:
            Effectiveness score (lower = more effective)
        """
        intervention_matrix = self.get_matrix()
        pathology_matrix = pathology.get_matrix()
        
        # Compose operators
        composed = jnp.dot(intervention_matrix, pathology_matrix)
        
        # Compare to identity
        identity = jnp.eye(self.dimension, dtype=self.dtype)
        deviation = jnp.linalg.norm(composed - identity, ord="fro")
        
        return float(deviation)

