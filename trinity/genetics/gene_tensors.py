"""
High-dimensional tensor representation of genes.

Implements rank-3+ tensors for nucleotide sequences with epigenetic context.
"""

from typing import Optional, Tuple
import jax.numpy as jnp  # type: ignore
from jax import Array  # type: ignore
import numpy as np


class GeneTensor:
    """
    High-dimensional tensor representation of a gene.
    
    G ∈ R^{4 × L × D × E} or C^{4 × L × D × E} (rank-4)
    or G ∈ R^{4 × L × D} or C^{4 × L × D} (rank-3, backward compatible)
    where:
    - 4: nucleotides (A, C, G, T)
    - L: gene length (base pairs)
    - D: context dimensions (protein folding, methylation, expression, etc.)
    - E: environment dimensions (environmental/expression context)
    """
    
    def __init__(
        self,
        length: int,
        context_dim: int = 8,
        environment_dim: int = 1,
        dtype: type = jnp.float32,
        complex_valued: bool = False,
    ):
        """
        Initialize gene tensor.
        
        Args:
            length: Gene length (L) in base pairs
            context_dim: Context dimension (D) for epigenetic/regulatory info
            environment_dim: Environment dimension (E) for environmental/expression context
            dtype: Data type
            complex_valued: Whether to use complex-valued tensors
        """
        self.length = length
        self.context_dim = context_dim
        self.environment_dim = environment_dim
        self.dtype = dtype
        self.complex_valued = complex_valued
        
        # Initialize tensor: (4, L, D, E) if environment_dim > 1, else (4, L, D) for backward compatibility
        if complex_valued:
            if environment_dim > 1:
                self.tensor = jnp.zeros(
                    (4, length, context_dim, environment_dim), dtype=jnp.complex64
                )
            else:
                self.tensor = jnp.zeros(
                    (4, length, context_dim), dtype=jnp.complex64
                )
        else:
            if environment_dim > 1:
                self.tensor = jnp.zeros((4, length, context_dim, environment_dim), dtype=dtype)
            else:
                self.tensor = jnp.zeros((4, length, context_dim), dtype=dtype)
    
    def from_sequence(
        self,
        sequence: str,
        context_data: Optional[Array] = None,
        environment_data: Optional[Array] = None,
    ) -> "GeneTensor":
        """
        Create gene tensor from nucleotide sequence.
        
        Args:
            sequence: DNA sequence string (A, C, G, T)
            context_data: Optional context data (L, D) for epigenetic info
            environment_data: Optional environment data (L, E) for environmental context
            
        Returns:
            GeneTensor instance
        """
        nucleotide_map = {"A": 0, "C": 1, "G": 2, "T": 3}
        
        if len(sequence) > self.length:
            sequence = sequence[: self.length]
        
        # Initialize tensor based on rank
        
        if self.environment_dim > 1:
            tensor = jnp.zeros(
                (4, self.length, self.context_dim, self.environment_dim), dtype=self.dtype
            )
        else:
            tensor = jnp.zeros(
                (4, self.length, self.context_dim), dtype=self.dtype
            )
        
        # Encode sequence
        for i, nucleotide in enumerate(sequence.upper()):
            if nucleotide in nucleotide_map:
                idx = nucleotide_map[nucleotide]
                if self.environment_dim > 1:
                    tensor = tensor.at[idx, i, :, :].set(1.0)
                else:
                    tensor = tensor.at[idx, i, :].set(1.0)
        
        # Add context data if provided
        if context_data is not None:
            context_data = jnp.array(context_data)
            if context_data.shape == (self.length, self.context_dim):
                # Broadcast context to all nucleotides
                for nuc_idx in range(4):
                    if self.environment_dim > 1:
                        # Broadcast to (L, D, E)
                        context_broadcast = context_data[:, :, None] * jnp.ones((self.length, self.context_dim, self.environment_dim))
                        tensor = tensor.at[nuc_idx, :, :, :].add(
                            context_broadcast * 0.25
                        )
                    else:
                        tensor = tensor.at[nuc_idx, :, :].add(
                            context_data * 0.25
                        )
        
        # Add environment data if provided
        if environment_data is not None and self.environment_dim > 1:
            environment_data = jnp.array(environment_data)
            if environment_data.shape == (self.length, self.environment_dim):
                # Broadcast environment to all nucleotides and contexts
                for nuc_idx in range(4):
                    env_broadcast = environment_data[:, None, :] * jnp.ones((self.length, self.context_dim, self.environment_dim))
                    tensor = tensor.at[nuc_idx, :, :, :].add(
                        env_broadcast * 0.25
                    )
        
        # Assign tensor and sequence (must be outside the if block!)
        self.tensor = tensor
        self.sequence = sequence  # Store sequence for later retrieval
        
        return self
    
    def get_nucleotide_tensor(self, position: int) -> Array:
        """
        Get tensor slice for specific nucleotide position.
        
        Args:
            position: Position in sequence
            
        Returns:
            Tensor slice (4, D)
        """
        return self.tensor[:, position, :]
    
    def get_context_tensor(self, nucleotide: int) -> Array:
        """
        Get context tensor for specific nucleotide type.
        
        Args:
            nucleotide: Nucleotide index (0=A, 1=C, 2=G, 3=T)
            
        Returns:
            Context tensor (L, D) or (L, D, E) depending on rank
        """
        return self.tensor[nucleotide, :, :]
    
    def get_environment_tensor(self, position: Optional[int] = None) -> Array:
        """
        Get environment tensor.
        
        Args:
            position: Optional position index. If None, returns all positions.
            
        Returns:
            Environment tensor (E,) or (L, E) or (4, L, E) depending on rank and position
        """
        if self.environment_dim > 1:
            if self.tensor.ndim == 4:
                if position is not None:
                    return self.tensor[:, position, :, :]  # (4, D, E)
                else:
                    return self.tensor[:, :, :, :]  # (4, L, D, E)
            else:
                # Rank-3 tensor, no environment dimension
                return jnp.zeros((1,), dtype=self.dtype)
        else:
            return jnp.zeros((1,), dtype=self.dtype)
    
    def get_hotspot_regions(self, threshold: float = 0.5) -> list:
        """
        Get regions with high activity (potential hotspots).
        
        Args:
            threshold: Threshold for hotspot identification
            
        Returns:
            List of position indices with high activity
        """
        # Compute activity per position
        if self.tensor.ndim == 4:
            # Sum over nucleotide, context, and environment dimensions
            activity = jnp.sum(jnp.abs(self.tensor), axis=(0, 2, 3))  # (L,)
        else:
            # Sum over nucleotide and context dimensions
            activity = jnp.sum(jnp.abs(self.tensor), axis=(0, 2))  # (L,)
        
        # Find positions above threshold
        max_activity = float(jnp.max(activity))
        if max_activity > 0:
            normalized_activity = activity / max_activity
            hotspot_positions = jnp.where(normalized_activity >= threshold)[0]
            return [int(pos) for pos in hotspot_positions]
        return []
    
    def compute_hotspot_score(self, position: int) -> float:
        """
        Compute hotspot score for a specific position.
        
        Computes ||ΔG|| for hotspot identification.
        
        Args:
            position: Position in sequence
            
        Returns:
            Hotspot score
        """
        if position < 0 or position >= self.length:
            return 0.0
        
        # Extract tensor slice for this position
        if self.tensor.ndim == 4:
            position_tensor = self.tensor[:, position, :, :]  # (4, D, E)
        else:
            position_tensor = self.tensor[:, position, :]  # (4, D)
        
        # Compute norm as hotspot score
        return float(jnp.linalg.norm(position_tensor))
    
    def mutate(
        self,
        position: int,
        new_nucleotide: int,
        mutation_strength: float = 1.0,
    ) -> "GeneTensor":
        """
        Apply mutation at specific position.
        
        Args:
            position: Position to mutate
            new_nucleotide: New nucleotide index (0-3)
            mutation_strength: Strength of mutation
            
        Returns:
            New GeneTensor with mutation
        """
        new_tensor = self.tensor.copy()
        
        # Clear current nucleotide
        new_tensor = new_tensor.at[:, position, :].multiply(0.0)
        
        # Set new nucleotide
        new_tensor = new_tensor.at[new_nucleotide, position, :].set(
            mutation_strength
        )
        
        mutated = GeneTensor(
            length=self.length,
            context_dim=self.context_dim,
            dtype=self.dtype,
            complex_valued=self.complex_valued,
        )
        mutated.tensor = new_tensor
        return mutated
    
    def compute_mutation_difference(
        self, other: "GeneTensor"
    ) -> Array:
        """
        Compute mutation difference tensor.
        
        ΔG = P_mutation · G
        
        Args:
            other: Other gene tensor to compare
            
        Returns:
            Difference tensor
        """
        return self.tensor - other.tensor
    
    def flatten(self) -> Array:
        """
        Flatten tensor to vector representation.
        
        Returns:
            Flattened vector (4 * L * D,)
        """
        return jnp.ravel(self.tensor)
    
    def norm(self, ord: str = "fro") -> float:
        """Compute tensor norm."""
        # For 3D tensors, flatten first for Frobenius norm
        if ord == "fro":
            return float(jnp.linalg.norm(jnp.ravel(self.tensor)))
        else:
            return float(jnp.linalg.norm(jnp.ravel(self.tensor), ord=ord))


class NucleotideTensor:
    """
    Simplified nucleotide tensor for single positions.
    
    Represents nucleotide state at a specific position.
    """
    
    def __init__(self, context_dim: int = 8, dtype: type = jnp.float32):
        """
        Initialize nucleotide tensor.
        
        Args:
            context_dim: Context dimension
            dtype: Data type
        """
        self.context_dim = context_dim
        self.dtype = dtype
        self.tensor = jnp.zeros((4, context_dim), dtype=dtype)
    
    def set_nucleotide(self, nucleotide: int, context: Optional[Array] = None):
        """
        Set nucleotide state.
        
        Args:
            nucleotide: Nucleotide index (0-3)
            context: Optional context vector (D,)
        """
        self.tensor = self.tensor.at[:].multiply(0.0)
        if context is None:
            context = jnp.ones(self.context_dim, dtype=self.dtype)
        self.tensor = self.tensor.at[nucleotide, :].set(context)

