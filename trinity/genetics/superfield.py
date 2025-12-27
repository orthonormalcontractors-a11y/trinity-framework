"""
Superfield representation for epigenetic and regulatory context.

Implements Ψ_f = Ω_f · (G + η H) for combined gene-histone representation.
"""

from typing import Optional
import jax.numpy as jnp
from jax import Array
from trinity.genetics.gene_tensors import GeneTensor
from trinity.genetics.otr_rotations import GenerationalOTRRotation


class SuperfieldRepresentation:
    """
    Superfield representation combining gene and histone modifications.
    
    Ψ_f = Ω_f · (G + η H)
    where:
    - G: Gene tensor
    - H: Histone modification patterns
    - η: Scaling factor for epigenetic contribution
    - Ω_f: OTR rotation operator
    """
    
    def __init__(
        self,
        gene_tensor: GeneTensor,
        histone_patterns: Optional[Array] = None,
        eta: float = 0.5,
        rotation_operator: Optional[GenerationalOTRRotation] = None,
    ):
        """
        Initialize superfield representation.
        
        Args:
            gene_tensor: Gene tensor G
            histone_patterns: Histone modification patterns H (same shape as gene tensor)
            eta: Scaling factor for epigenetic contribution
            rotation_operator: Optional OTR rotation operator
        """
        self.gene_tensor = gene_tensor
        self.eta = eta
        
        # Initialize histone patterns if not provided
        if histone_patterns is None:
            self.histone_patterns = jnp.zeros_like(gene_tensor.tensor)
        else:
            self.histone_patterns = jnp.array(histone_patterns)
            if self.histone_patterns.shape != gene_tensor.tensor.shape:
                raise ValueError(
                    f"Histone patterns shape {self.histone_patterns.shape} "
                    f"!= gene tensor shape {gene_tensor.tensor.shape}"
                )
        
        # Create rotation operator if not provided
        if rotation_operator is None:
            # Determine dimension from flattened gene tensor
            flat_dim = gene_tensor.tensor.size
            self.rotation_operator = GenerationalOTRRotation(
                dimension=flat_dim, generation=0
            )
        else:
            self.rotation_operator = rotation_operator
    
    def compute_superfield(self) -> Array:
        """
        Compute superfield representation.
        
        Ψ_f = Ω_f · (G + η H)
        
        Returns:
            Superfield tensor
        """
        # Combine gene and histone: G + η H
        combined = self.gene_tensor.tensor + self.eta * self.histone_patterns
        
        # Flatten for rotation
        combined_flat = jnp.ravel(combined)
        
        # Apply rotation: Ω_f · (G + η H)
        rotated_flat = self.rotation_operator.apply(combined_flat)
        
        # Reshape back to original tensor shape
        rotated = rotated_flat.reshape(self.gene_tensor.tensor.shape)
        
        return rotated
    
    def update_histone_patterns(self, new_patterns: Array):
        """
        Update histone modification patterns.
        
        Args:
            new_patterns: New histone patterns
        """
        if new_patterns.shape != self.gene_tensor.tensor.shape:
            raise ValueError(
                f"Histone patterns shape {new_patterns.shape} "
                f"!= gene tensor shape {self.gene_tensor.tensor.shape}"
            )
        self.histone_patterns = jnp.array(new_patterns)
    
    def set_eta(self, eta: float):
        """
        Set epigenetic scaling factor.
        
        Args:
            eta: New scaling factor
        """
        self.eta = eta
    
    def advance_generation(self, steps: int = 1):
        """
        Advance rotation operator to next generation.
        
        Args:
            steps: Number of generations to advance
        """
        self.rotation_operator = self.rotation_operator.advance_generation(
            steps
        )
    
    def get_epigenetic_contribution(self) -> Array:
        """
        Get epigenetic contribution: η H.
        
        Returns:
            Scaled histone patterns
        """
        return self.eta * self.histone_patterns
    
    def get_combined_state(self) -> Array:
        """
        Get combined state before rotation: G + η H.
        
        Returns:
            Combined tensor
        """
        return self.gene_tensor.tensor + self.eta * self.histone_patterns

