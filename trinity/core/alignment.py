"""
Alignment metrics for comparing sequences, structures, and operators.

Defines various metrics for measuring:
- Operator norm distances
- Subspace overlap
- Structural distortion
- Projection fidelity
"""

from abc import ABC, abstractmethod
from typing import Optional
import jax.numpy as jnp
from jax import Array
import numpy as np


class AlignmentMetric(ABC):
    """Abstract base class for alignment metrics."""
    
    @abstractmethod
    def compute(self, x: Array, y: Array) -> float:
        """
        Compute alignment metric between x and y.
        
        Args:
            x: First object (vector, matrix, etc.)
            y: Second object (same type as x)
            
        Returns:
            Alignment score (higher = better alignment)
        """
        pass


class OperatorNormDistance(AlignmentMetric):
    """
    Compute distance using operator norm.
    
    Distance = ||Ω₁ - Ω₂||_op
    """
    
    def __init__(self, ord: str = "fro"):
        """
        Initialize operator norm distance.
        
        Args:
            ord: Norm order ('fro' for Frobenius, '2' for spectral)
        """
        self.ord = ord
    
    def compute(self, x: Array, y: Array) -> float:
        """Compute operator norm distance."""
        diff = jnp.array(x) - jnp.array(y)
        
        if self.ord == "fro":
            return float(jnp.sqrt(jnp.sum(diff ** 2)))
        elif self.ord == "2":
            return float(jnp.linalg.norm(diff, ord=2))
        else:
            return float(jnp.linalg.norm(diff, ord=self.ord))


class SubspaceOverlap(AlignmentMetric):
    """
    Compute overlap between subspaces.
    
    Measures how well two subspaces align using principal angles.
    """
    
    def __init__(self, method: str = "cosine"):
        """
        Initialize subspace overlap metric.
        
        Args:
            method: Method for computing overlap ('cosine' or 'principal_angles')
        """
        self.method = method
    
    def compute(self, x: Array, y: Array) -> float:
        """
        Compute subspace overlap.
        
        Args:
            x: First subspace basis (n×k₁)
            y: Second subspace basis (n×k₂)
            
        Returns:
            Overlap score (0-1, higher = better overlap)
        """
        x = jnp.array(x)
        y = jnp.array(y)
        
        if self.method == "cosine":
            # Normalize columns
            x_norm = x / (jnp.linalg.norm(x, axis=0, keepdims=True) + 1e-10)
            y_norm = y / (jnp.linalg.norm(y, axis=0, keepdims=True) + 1e-10)
            
            # Compute cosine similarity matrix
            similarity = jnp.abs(jnp.dot(x_norm.T, y_norm))
            
            # Average maximum similarity for each direction
            max_similarities = jnp.max(similarity, axis=1)
            return float(jnp.mean(max_similarities))
        
        elif self.method == "principal_angles":
            # Compute principal angles between subspaces
            # Using SVD of X^T Y
            x_norm = x / (jnp.linalg.norm(x, axis=0, keepdims=True) + 1e-10)
            y_norm = y / (jnp.linalg.norm(y, axis=0, keepdims=True) + 1e-10)
            
            # Compute principal angles
            U, S, Vt = jnp.linalg.svd(jnp.dot(x_norm.T, y_norm))
            
            # Principal angles are arccos of singular values
            angles = jnp.arccos(jnp.clip(S, -1.0, 1.0))
            
            # Overlap is related to how small the angles are
            # Return average cosine of angles (1 = perfect alignment)
            return float(jnp.mean(jnp.cos(angles)))
        
        else:
            raise ValueError(f"Unknown method: {self.method}")


class StructuralDistortion(AlignmentMetric):
    """
    Compute structural distortion (RMSD-like metric).
    
    Measures geometric deviation between structures.
    """
    
    def __init__(self, method: str = "rmsd"):
        """
        Initialize structural distortion metric.
        
        Args:
            method: Method ('rmsd' for root mean square deviation)
        """
        self.method = method
    
    def compute(self, x: Array, y: Array) -> float:
        """
        Compute structural distortion.
        
        Args:
            x: First structure (n×d)
            y: Second structure (n×d)
            
        Returns:
            Distortion score (lower = better alignment)
        """
        x = jnp.array(x)
        y = jnp.array(y)
        
        if self.method == "rmsd":
            # Root mean square deviation
            diff = x - y
            rmsd = jnp.sqrt(jnp.mean(jnp.sum(diff ** 2, axis=-1)))
            return rmsd
        else:
            raise ValueError(f"Unknown method: {self.method}")


class ProjectionFidelity(AlignmentMetric):
    """
    Compute projection fidelity.
    
    Measures how well a projection preserves differences:
    fidelity = ||Π(S₁) - Π(S₂)|| / ||S₁ - S₂||
    """
    
    def compute(self, x: Array, y: Array) -> float:
        """
        Compute projection fidelity.
        
        Args:
            x: First projected structure
            y: Second projected structure
            
        Returns:
            Fidelity score (higher = better preservation)
        """
        x = jnp.array(x)
        y = jnp.array(y)
        
        # Flatten structures
        x_flat = jnp.ravel(x)
        y_flat = jnp.ravel(y)
        
        diff = x_flat - y_flat
        norm_diff = jnp.linalg.norm(diff)
        
        # Normalize by individual norms
        norm_x = jnp.linalg.norm(x_flat)
        norm_y = jnp.linalg.norm(y_flat)
        
        if norm_x < 1e-10 and norm_y < 1e-10:
            return 1.0  # Both are zero
        
        # Fidelity as preservation of relative differences
        avg_norm = (norm_x + norm_y) / 2.0
        if avg_norm < 1e-10:
            return 1.0
        
        fidelity = 1.0 - (norm_diff / (avg_norm + 1e-10))
        return float(jnp.clip(fidelity, 0.0, 1.0))


def compute_alignment_score(
    sequence1: Array,
    sequence2: Array,
    structure1: Array,
    structure2: Array,
    metric: Optional[AlignmentMetric] = None,
) -> float:
    """
    Compute overall alignment score between two sequence-structure pairs.
    
    Args:
        sequence1: First sequence
        sequence2: Second sequence
        structure1: First structure
        structure2: Second structure
        metric: Optional custom metric. If None, uses combined metric.
        
    Returns:
        Alignment score (higher = better alignment)
    """
    if metric is None:
        # Use combined metric
        seq_diff = jnp.linalg.norm(sequence1 - sequence2)
        struct_diff = jnp.linalg.norm(structure1 - structure2)
        
        # Normalize
        seq_norm = jnp.linalg.norm(sequence1) + jnp.linalg.norm(sequence2)
        struct_norm = jnp.linalg.norm(structure1) + jnp.linalg.norm(structure2)
        
        if seq_norm < 1e-10:
            seq_score = 1.0
        else:
            seq_score = 1.0 - (seq_diff / (seq_norm + 1e-10))
        
        if struct_norm < 1e-10:
            struct_score = 1.0
        else:
            struct_score = 1.0 - (struct_diff / (struct_norm + 1e-10))
        
        # Combined score (weighted average)
        return float((seq_score + struct_score) / 2.0)
    else:
        # Use custom metric for structures
        return metric.compute(structure1, structure2)

