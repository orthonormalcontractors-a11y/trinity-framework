"""
Loss functions for optimization.

Defines alignment loss, structure deviation loss, and regularization terms.
"""

from typing import Optional
import jax.numpy as jnp
from jax import Array
from trinity.core.alignment import StructuralDistortion, ProjectionFidelity
from trinity.optimization.manifold_optimization import HealthyManifoldLearner


class AlignmentLoss:
    """
    Alignment loss: L(Π_f(Ω_c Ω_d S_0), Π_f(S_0))
    
    Measures how well the intervention restores alignment.
    """
    
    def __init__(self, metric: str = "mse"):
        """
        Initialize alignment loss.
        
        Args:
            metric: Loss metric ('mse', 'mae', 'cosine')
        """
        self.metric = metric
    
    def compute(
        self,
        intervened_structure: Array,
        target_structure: Array,
    ) -> float:
        """
        Compute alignment loss.
        
        Args:
            intervened_structure: Structure after intervention: Π_f(Ω_c Ω_d S_0)
            target_structure: Target structure: Π_f(S_0)
            
        Returns:
            Loss value (lower = better alignment)
        """
        intervened = jnp.array(intervened_structure)
        target = jnp.array(target_structure)
        
        # Flatten structures
        intervened_flat = jnp.ravel(intervened)
        target_flat = jnp.ravel(target)
        
        if self.metric == "mse":
            # Mean squared error
            diff = intervened_flat - target_flat
            return jnp.mean(diff ** 2)
        
        elif self.metric == "mae":
            # Mean absolute error
            diff = intervened_flat - target_flat
            return jnp.mean(jnp.abs(diff))
        
        elif self.metric == "cosine":
            # Cosine distance
            norm_intervened = jnp.linalg.norm(intervened_flat)
            norm_target = jnp.linalg.norm(target_flat)
            
            # Use jnp.where instead of if statement for JAX compatibility
            cosine_sim = jnp.where(
                (norm_intervened < 1e-10) | (norm_target < 1e-10),
                0.0,
                jnp.dot(intervened_flat, target_flat) / (norm_intervened * norm_target)
            )
            return 1.0 - cosine_sim
        
        else:
            raise ValueError(f"Unknown metric: {self.metric}")


class StructureDeviationLoss:
    """
    Structural deviation loss.
    
    Measures geometric deviation between structures.
    """
    
    def __init__(self, method: str = "rmsd"):
        """
        Initialize structure deviation loss.
        
        Args:
            method: Deviation method ('rmsd', 'hausdorff', 'gdt')
        """
        self.method = method
        self.distortion_metric = StructuralDistortion(method=method)
    
    def compute(self, structure1: Array, structure2: Array) -> Array:
        """
        Compute structural deviation loss.
        
        Args:
            structure1: First structure
            structure2: Second structure
            
        Returns:
            Deviation loss (lower = more similar)
        """
        return self.distortion_metric.compute(structure1, structure2)


class StructureNormRegularizationLoss:
    """
    Regularizes structure norm to prevent energy explosion.

    L_norm = λ ||Ψ||² where Ψ is the intervened structure.
    Penalizes deviation from healthy structure norm.
    """

    def __init__(self, lambda_norm: float = 0.1, target_norm: Optional[float] = None):
        """
        Initialize structure norm regularization.

        Args:
            lambda_norm: Strength of norm regularization
            target_norm: Target norm value (if None, uses healthy structure norm)
        """
        self.lambda_norm = lambda_norm
        self.target_norm = target_norm

    def compute(self, structure: Array, healthy_structure: Optional[Array] = None) -> Array:
        """
        Compute structure norm regularization loss.

        Args:
            structure: Structure to regularize
            healthy_structure: Healthy reference structure for norm target

        Returns:
            Regularization loss
        """
        structure_norm_sq = jnp.sum(structure ** 2)

        if self.target_norm is not None:
            # Use fixed target norm
            target_norm_sq = self.target_norm ** 2
            return self.lambda_norm * (structure_norm_sq - target_norm_sq) ** 2
        elif healthy_structure is not None:
            # Use healthy structure norm as target
            healthy_norm_sq = jnp.sum(healthy_structure ** 2)
            return self.lambda_norm * (structure_norm_sq - healthy_norm_sq) ** 2
        else:
            # Minimize norm (default behavior)
            return self.lambda_norm * structure_norm_sq


class OperatorRegularizationLoss:
    """
    Regularization loss for operators.

    Enforces operator norm bounds, sparsity, and stability constraints.
    """
    
    def __init__(
        self,
        norm_bound: Optional[float] = None,
        sparsity_weight: float = 0.0,
        stability_weight: float = 0.0,
    ):
        """
        Initialize regularization loss.
        
        Args:
            norm_bound: Maximum operator norm (None = no bound)
            sparsity_weight: Weight for L1 sparsity penalty
            stability_weight: Weight for stability penalty (condition number)
        """
        self.norm_bound = norm_bound
        self.sparsity_weight = sparsity_weight
        self.stability_weight = stability_weight
    
    def compute(self, operator_matrix: Array) -> Array:
        """
        Compute regularization loss.
        
        Args:
            operator_matrix: Operator matrix (n×n)
            
        Returns:
            Regularization loss
        """
        matrix = jnp.array(operator_matrix)
        loss = jnp.array(0.0, dtype=matrix.dtype)
        
        # Norm bound penalty
        if self.norm_bound is not None:
            norm = jnp.linalg.norm(matrix, ord="fro")
            penalty = jnp.where(
                norm > self.norm_bound,
                (norm - self.norm_bound) ** 2,
                0.0
            )
            loss = loss + penalty
        
        # Sparsity penalty (L1)
        if self.sparsity_weight > 0:
            l1_norm = jnp.sum(jnp.abs(matrix))
            loss = loss + self.sparsity_weight * l1_norm
        
        # Stability penalty (condition number)
        if self.stability_weight > 0:
            svals = jnp.linalg.svd(matrix, compute_uv=False)
            condition_num = jnp.max(svals) / (jnp.min(svals) + 1e-10)
            loss = loss + self.stability_weight * condition_num
        
        return loss


class ManifoldAlignmentLoss:
    """
    Measures alignment loss within healthy manifold.

    L_manifold = ||P_manifold(Ψ_intervened) - P_manifold(Ψ_healthy)||²
    + λ_orthogonal ||Ψ_intervened - P_manifold(Ψ_intervened)||²
    """

    def __init__(
        self,
        manifold_learner: Optional[HealthyManifoldLearner] = None,
        orthogonal_weight: float = 0.5
    ):
        """
        Initialize manifold alignment loss.

        Args:
            manifold_learner: Trained healthy manifold learner
            orthogonal_weight: Weight for orthogonal drift penalty
        """
        self.manifold_learner = manifold_learner
        self.orthogonal_weight = orthogonal_weight

    def compute(self, intervened_structure: Array, healthy_structure: Array) -> Array:
        """
        Compute manifold alignment loss.

        Args:
            intervened_structure: Structure after intervention
            healthy_structure: Healthy reference structure

        Returns:
            Manifold alignment loss
        """
        if self.manifold_learner is None:
            # Fallback to regular distance if no manifold learner
            return jnp.linalg.norm(intervened_structure - healthy_structure) ** 2

        # Distance within manifold
        manifold_dist = self.manifold_learner.distance_in_manifold(
            intervened_structure, healthy_structure
        )

        # Orthogonal drift penalty
        orthogonal_penalty = self.manifold_learner.orthogonal_drift_penalty(intervened_structure)

        return manifold_dist + self.orthogonal_weight * orthogonal_penalty


class CombinedLoss:
    """
    Combined loss function for inverse design optimization.
    
    Combines alignment loss, structure deviation, and regularization.
    """
    
    def __init__(
        self,
        alignment_weight: float = 1.0,
        structure_weight: float = 0.5,
        regularization_weight: float = 0.1,
        structure_norm_weight: float = 0.1,
        manifold_weight: float = 0.0,
        alignment_loss: Optional[AlignmentLoss] = None,
        structure_loss: Optional[StructureDeviationLoss] = None,
        regularization_loss: Optional[OperatorRegularizationLoss] = None,
        structure_norm_loss: Optional[StructureNormRegularizationLoss] = None,
        manifold_loss: Optional[ManifoldAlignmentLoss] = None,
    ):
        """
        Initialize combined loss.

        Args:
            alignment_weight: Weight for alignment loss
            structure_weight: Weight for structure deviation loss
            regularization_weight: Weight for regularization loss
            structure_norm_weight: Weight for structure norm regularization
            manifold_weight: Weight for manifold alignment loss
            alignment_loss: Optional custom alignment loss
            structure_loss: Optional custom structure loss
            regularization_loss: Optional custom regularization loss
            structure_norm_loss: Optional custom structure norm loss
            manifold_loss: Optional custom manifold loss
        """
        self.alignment_weight = alignment_weight
        self.structure_weight = structure_weight
        self.regularization_weight = regularization_weight
        self.structure_norm_weight = structure_norm_weight
        self.manifold_weight = manifold_weight

        self.alignment_loss = alignment_loss or AlignmentLoss()
        self.structure_loss = structure_loss or StructureDeviationLoss()
        self.regularization_loss = (
            regularization_loss or OperatorRegularizationLoss()
        )
        self.structure_norm_loss = (
            structure_norm_loss or StructureNormRegularizationLoss()
        )
        self.manifold_loss = manifold_loss
    
    def compute(
        self,
        intervened_structure: Array,
        target_structure: Array,
        operator_matrix: Optional[Array] = None,
        healthy_structure: Optional[Array] = None,
    ) -> Array:
        """
        Compute combined loss.

        Args:
            intervened_structure: Structure after intervention
            target_structure: Target structure
            operator_matrix: Optional operator matrix for regularization
            healthy_structure: Optional healthy reference structure for norm regularization

        Returns:
            Combined loss value
        """
        total_loss = 0.0

        # Alignment loss
        alignment = self.alignment_loss.compute(
            intervened_structure, target_structure
        )
        total_loss += self.alignment_weight * alignment

        # Structure deviation loss
        structure_dev = self.structure_loss.compute(
            intervened_structure, target_structure
        )
        total_loss += self.structure_weight * structure_dev

        # Operator regularization loss
        if operator_matrix is not None:
            reg_loss = self.regularization_loss.compute(operator_matrix)
            total_loss = total_loss + self.regularization_weight * reg_loss

        # Structure norm regularization loss
        if self.structure_norm_weight > 0.0:
            # Use healthy_structure if provided, otherwise use target_structure
            reference_structure = healthy_structure if healthy_structure is not None else target_structure
            norm_reg_loss = self.structure_norm_loss.compute(
                intervened_structure, reference_structure
            )
            total_loss = total_loss + self.structure_norm_weight * norm_reg_loss

        # Manifold alignment loss
        if self.manifold_weight > 0.0 and self.manifold_loss is not None:
            manifold_loss_val = self.manifold_loss.compute(
                intervened_structure, target_structure
            )
            total_loss = total_loss + self.manifold_weight * manifold_loss_val

        return total_loss

