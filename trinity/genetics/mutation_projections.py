"""
Mutation projection operators and likelihood calculations.

Implements P_H = |v_H⟩⟨v_H| for mutation prediction.
"""

from typing import Optional
import jax.numpy as jnp
from jax import Array
from jax import random as jrandom
import numpy as np


class HiggsProjection:
    """
    Higgs-like projection operator.
    
    P_H = |v_H⟩⟨v_H|
    where v_H encodes mutation attractors in high-dimensional gene space.
    """
    
    def __init__(
        self,
        dimension: int,
        num_attractors: int = 3,
        dtype: type = jnp.float32,
    ):
        """
        Initialize Higgs projection.
        
        Args:
            dimension: Dimension of gene space
            num_attractors: Number of mutation attractors
            dtype: Data type
        """
        self.dimension = dimension
        self.num_attractors = num_attractors
        self.dtype = dtype
        
        # Initialize attractor directions
        # v_H are eigenvectors corresponding to mutation-prone directions
        key = jrandom.PRNGKey(42)
        attractors = jrandom.normal(key, (num_attractors, dimension)).astype(
            dtype
        )
        
        # Orthonormalize attractors
        Q, R = np.linalg.qr(attractors.T)
        self.attractors = jnp.array(Q[:, :num_attractors], dtype=dtype)
    
    def get_projection_matrix(self) -> Array:
        """
        Get projection matrix P_H = |v_H⟩⟨v_H|.
        
        Returns:
            Projection matrix (dimension, dimension)
        """
        # Sum over all attractors
        projection = jnp.zeros(
            (self.dimension, self.dimension), dtype=self.dtype
        )
        
        for i in range(self.num_attractors):
            v = self.attractors[:, i]
            projection = projection + jnp.outer(v, v)
        
        return projection
    
    def project(self, vector: Array) -> Array:
        """
        Project vector onto mutation-prone subspace.
        
        Args:
            vector: Input vector
            
        Returns:
            Projected vector
        """
        P_H = self.get_projection_matrix()
        return jnp.dot(P_H, vector)


class MutationProjection:
    """
    General mutation projection operator.
    
    P_mutation = Σ_k |e_k⟩⟨e_k|
    where e_k are eigenvectors for mutation-prone directions.
    """
    
    def __init__(
        self,
        mutation_eigenvectors: Array,
        dtype: type = jnp.float32,
    ):
        """
        Initialize mutation projection.
        
        Args:
            mutation_eigenvectors: Eigenvectors (k, dimension) for mutation-prone directions
            dtype: Data type
        """
        self.eigenvectors = jnp.array(mutation_eigenvectors, dtype=dtype)
        self.dtype = dtype
    
    def get_projection_matrix(self) -> Array:
        """Get projection matrix."""
        # P = Σ_k |e_k⟩⟨e_k|
        projection = jnp.zeros(
            (self.eigenvectors.shape[1], self.eigenvectors.shape[1]),
            dtype=self.dtype,
        )
        
        for k in range(self.eigenvectors.shape[0]):
            e_k = self.eigenvectors[k, :]
            projection = projection + jnp.outer(e_k, e_k)
        
        return projection
    
    def project(self, vector: Array) -> Array:
        """Project vector onto mutation subspace."""
        P = self.get_projection_matrix()
        return jnp.dot(P, vector)
    
    def compute_mutation_difference(
        self, gene_tensor: Array
    ) -> Array:
        """
        Compute mutation difference: ΔG = P_mutation · G.
        
        Args:
            gene_tensor: Gene tensor (flattened or original shape)
            
        Returns:
            Mutation difference tensor
        """
        gene_flat = jnp.ravel(gene_tensor)
        projected = self.project(gene_flat)
        return projected.reshape(gene_tensor.shape)


class MutationLikelihood:
    """
    Mutation likelihood calculator.
    
    Computes mutation probability using:
    m_f = (v/√2) ||∫ d²θ P_H Ω_f V||
    or simplified:
    MutationProbability(G) ≈ ||P_H · Ω_f · G||² / ||G||²
    """
    
    def __init__(
        self,
        higgs_projection: Optional[HiggsProjection] = None,
        mutation_projection: Optional[MutationProjection] = None,
    ):
        """
        Initialize mutation likelihood calculator.
        
        Args:
            higgs_projection: Optional Higgs projection
            mutation_projection: Optional mutation projection
        """
        self.higgs_projection = higgs_projection
        self.mutation_projection = mutation_projection
    
    def compute(
        self,
        gene_tensor: Array,
        rotation_operator: Optional[Array] = None,
        use_higgs: bool = True,
    ) -> float:
        """
        Compute mutation likelihood.
        
        Args:
            gene_tensor: Gene tensor (flattened or original)
            rotation_operator: Optional rotation operator Ω_f
            use_higgs: Whether to use Higgs projection
            
        Returns:
            Mutation probability (0-1)
        """
        gene_flat = jnp.ravel(gene_tensor)
        gene_norm = jnp.linalg.norm(gene_flat)
        
        if gene_norm < 1e-10:
            return 0.0
        
        # Apply rotation if provided
        if rotation_operator is not None:
            rotated = jnp.dot(rotation_operator, gene_flat)
        else:
            rotated = gene_flat
        
        # Project onto mutation-prone subspace
        if use_higgs and self.higgs_projection is not None:
            projected = self.higgs_projection.project(rotated)
        elif self.mutation_projection is not None:
            projected = self.mutation_projection.project(rotated)
        else:
            # Default: use identity (no projection)
            projected = rotated
        
        # Compute probability: ||P_H · Ω_f · G||² / ||G||²
        projected_norm_sq = jnp.sum(projected ** 2)
        gene_norm_sq = gene_norm ** 2
        
        probability = projected_norm_sq / (gene_norm_sq + 1e-10)
        
        return float(jnp.clip(probability, 0.0, 1.0))
    
    def compute_with_integral(
        self,
        gene_tensor: Array,
        rotation_func,
        theta_range: tuple = (0, 2 * np.pi),
        num_samples: int = 100,
    ) -> float:
        """
        Compute mutation likelihood with integral over rotation angles.
        
        m_f = (v/√2) ||∫ d²θ P_H Ω_f(θ) V||
        
        Args:
            gene_tensor: Gene tensor
            rotation_func: Function Ω_f(θ) returning rotation matrix
            theta_range: Range of angles to integrate over
            num_samples: Number of samples for integration
            
        Returns:
            Mutation probability
        """
        gene_flat = jnp.ravel(gene_tensor)
        
        # Sample angles
        theta_samples = jnp.linspace(
            theta_range[0], theta_range[1], num_samples
        )
        
        # Integrate
        integral = jnp.zeros_like(gene_flat)
        
        for theta in theta_samples:
            omega_f = rotation_func(float(theta))
            rotated = jnp.dot(omega_f, gene_flat)
            
            if self.higgs_projection is not None:
                projected = self.higgs_projection.project(rotated)
            else:
                projected = rotated
            
            integral = integral + projected
        
        # Average and compute norm
        integral = integral / num_samples
        integral_norm = jnp.linalg.norm(integral)
        gene_norm = jnp.linalg.norm(gene_flat)
        
        if gene_norm < 1e-10:
            return 0.0
        
        # Scale by v/√2 (v ≈ 1 for normalization)
        v_over_sqrt2 = 1.0 / jnp.sqrt(2.0)
        probability = v_over_sqrt2 * integral_norm / gene_norm
        
        return float(jnp.clip(probability, 0.0, 1.0))

