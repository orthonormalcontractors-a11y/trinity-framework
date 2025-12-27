"""
Evaluation metrics for assessing model performance.
"""

from typing import Optional
import jax.numpy as jnp
from jax import Array
from trinity.core.alignment import (
    AlignmentMetric,
    StructuralDistortion,
    ProjectionFidelity,
)


class AlignmentScore:
    """
    Overall alignment score metric.
    
    Measures how well sequences and structures align.
    """
    
    def __init__(self, metric: str = "combined"):
        """
        Initialize alignment score.
        
        Args:
            metric: Score metric ('combined', 'sequence', 'structure')
        """
        self.metric = metric
    
    def compute(
        self,
        sequence1: Array,
        sequence2: Array,
        structure1: Array,
        structure2: Array,
    ) -> float:
        """
        Compute alignment score.
        
        Args:
            sequence1: First sequence
            sequence2: Second sequence
            structure1: First structure
            structure2: Second structure
            
        Returns:
            Alignment score (higher = better alignment, 0-1)
        """
        if self.metric == "combined":
            # Combined sequence and structure alignment
            seq_sim = self._sequence_similarity(sequence1, sequence2)
            struct_sim = self._structure_similarity(structure1, structure2)
            return (seq_sim + struct_sim) / 2.0
        
        elif self.metric == "sequence":
            return self._sequence_similarity(sequence1, sequence2)
        
        elif self.metric == "structure":
            return self._structure_similarity(structure1, structure2)
        
        else:
            raise ValueError(f"Unknown metric: {self.metric}")
    
    def _sequence_similarity(self, seq1: Array, seq2: Array) -> float:
        """Compute sequence similarity."""
        seq1 = jnp.array(seq1)
        seq2 = jnp.array(seq2)
        
        seq1_flat = jnp.ravel(seq1)
        seq2_flat = jnp.ravel(seq2)
        
        # Cosine similarity
        norm1 = jnp.linalg.norm(seq1_flat)
        norm2 = jnp.linalg.norm(seq2_flat)
        
        if norm1 < 1e-10 or norm2 < 1e-10:
            return 1.0 if norm1 < 1e-10 and norm2 < 1e-10 else 0.0
        
        cosine = jnp.dot(seq1_flat, seq2_flat) / (norm1 * norm2)
        return float(jnp.clip(cosine, 0.0, 1.0))
    
    def _structure_similarity(self, struct1: Array, struct2: Array) -> float:
        """Compute structure similarity."""
        struct1 = jnp.array(struct1)
        struct2 = jnp.array(struct2)
        
        # Normalized RMSD (inverse similarity)
        distortion = StructuralDistortion()
        rmsd = distortion.compute(struct1, struct2)
        
        # Convert RMSD to similarity (0-1 scale)
        # Assuming RMSD is in reasonable range (0-10 Angstroms)
        similarity = jnp.exp(-rmsd / 5.0)  # Exponential decay
        return float(jnp.clip(similarity, 0.0, 1.0))


class StructuralSimilarity:
    """
    Structural similarity metrics.
    
    Various measures of structural similarity.
    """
    
    def __init__(self, method: str = "rmsd"):
        """
        Initialize structural similarity.
        
        Args:
            method: Similarity method ('rmsd', 'gdt', 'tm_score')
        """
        self.method = method
        self.distortion = StructuralDistortion(method=method)
    
    def compute(self, structure1: Array, structure2: Array) -> float:
        """
        Compute structural similarity.
        
        Args:
            structure1: First structure
            structure2: Second structure
            
        Returns:
            Similarity score (higher = more similar, 0-1)
        """
        rmsd = self.distortion.compute(structure1, structure2)
        
        # Convert to similarity score
        if self.method == "rmsd":
            # Exponential decay: similarity = exp(-RMSD/scale)
            similarity = jnp.exp(-rmsd / 5.0)
            return float(jnp.clip(similarity, 0.0, 1.0))
        else:
            # Placeholder for other methods
            return float(jnp.clip(1.0 - rmsd / 10.0, 0.0, 1.0))


class OperatorFidelity:
    """
    Operator fidelity metrics.
    
    Measures how well operators preserve desired properties.
    """
    
    def compute(
        self,
        operator_matrix: Array,
        target_property: str = "orthogonality",
    ) -> float:
        """
        Compute operator fidelity.
        
        Args:
            operator_matrix: Operator matrix
            target_property: Property to measure ('orthogonality', 'unitarity', 'norm')
            
        Returns:
            Fidelity score (higher = better, 0-1)
        """
        matrix = jnp.array(operator_matrix)
        
        if target_property == "orthogonality":
            # Check Ω^T Ω ≈ I
            product = jnp.dot(matrix.T, matrix)
            identity = jnp.eye(matrix.shape[0], dtype=matrix.dtype)
            deviation = jnp.linalg.norm(product - identity, ord="fro")
            fidelity = jnp.exp(-deviation)
            return float(jnp.clip(fidelity, 0.0, 1.0))
        
        elif target_property == "unitarity":
            # Check Ω^T Ω = I and det(Ω) = 1
            product = jnp.dot(matrix.T, matrix)
            identity = jnp.eye(matrix.shape[0], dtype=matrix.dtype)
            deviation = jnp.linalg.norm(product - identity, ord="fro")
            
            det_deviation = jnp.abs(jnp.linalg.det(matrix) - 1.0)
            fidelity = jnp.exp(-(deviation + det_deviation))
            return float(jnp.clip(fidelity, 0.0, 1.0))
        
        elif target_property == "norm":
            # Check if norm is within expected range
            norm = jnp.linalg.norm(matrix, ord="fro")
            expected_norm = jnp.sqrt(matrix.shape[0])  # For orthogonal matrices
            deviation = jnp.abs(norm - expected_norm) / expected_norm
            fidelity = jnp.exp(-deviation)
            return float(jnp.clip(fidelity, 0.0, 1.0))
        
        else:
            raise ValueError(f"Unknown property: {target_property}")


class StabilityMetric:
    """
    Stability metrics under perturbation.
    
    Measures robustness of operators and structures.
    """
    
    def __init__(self, perturbation_scale: float = 0.01):
        """
        Initialize stability metric.
        
        Args:
            perturbation_scale: Scale of perturbations to test
        """
        self.perturbation_scale = perturbation_scale
    
    def compute(
        self,
        operator_matrix: Array,
        test_vector: Optional[Array] = None,
    ) -> float:
        """
        Compute stability metric.
        
        Args:
            operator_matrix: Operator to test
            test_vector: Optional test vector. If None, uses random vector.
            
        Returns:
            Stability score (higher = more stable)
        """
        import numpy as np
        
        matrix = jnp.array(operator_matrix)
        
        if test_vector is None:
            key = np.random.PRNGKey(0)
            test_vector = jnp.array(
                np.random.randn(matrix.shape[1]).astype(np.float32)
            )
            test_vector = test_vector / jnp.linalg.norm(test_vector)
        else:
            test_vector = jnp.array(test_vector)
            test_vector = test_vector / (
                jnp.linalg.norm(test_vector) + 1e-10
            )
        
        # Apply operator
        result = jnp.dot(matrix, test_vector)
        result_norm = jnp.linalg.norm(result)
        
        # Add perturbation and test sensitivity
        perturbation = self.perturbation_scale * jnp.array(
            np.random.randn(matrix.shape[0]).astype(np.float32)
        )
        perturbed_result = jnp.dot(matrix, test_vector + perturbation)
        perturbed_norm = jnp.linalg.norm(perturbed_result)
        
        # Stability = inverse of relative change
        relative_change = jnp.abs(perturbed_norm - result_norm) / (
            result_norm + 1e-10
        )
        stability = jnp.exp(-relative_change / self.perturbation_scale)
        
        return float(jnp.clip(stability, 0.0, 1.0))

