"""
Space mapping utilities for transforming between sequence and structure spaces.
"""

from typing import Optional
import jax.numpy as jnp
from jax import Array


class SpaceMapper:
    """
    Utility class for mapping between sequence and structure spaces.
    
    Handles dimensionality alignment and batch processing.
    """
    
    def __init__(
        self,
        sequence_dim: int,
        structure_dim: int,
        geometric_dim: int = 3,
    ):
        """
        Initialize space mapper.
        
        Args:
            sequence_dim: Dimension of sequence space
            structure_dim: First dimension of structure space (number of residues)
            geometric_dim: Geometric dimension of structure space
        """
        self.sequence_dim = sequence_dim
        self.structure_dim = structure_dim
        self.geometric_dim = geometric_dim
    
    def align_sequence_dimension(
        self, sequence: Array, target_dim: Optional[int] = None
    ) -> Array:
        """
        Align sequence dimension to target.
        
        Args:
            sequence: Input sequence vector
            target_dim: Target dimension. If None, uses self.sequence_dim.
            
        Returns:
            Aligned sequence vector
        """
        if target_dim is None:
            target_dim = self.sequence_dim
        
        seq = jnp.array(sequence)
        seq_flat = jnp.ravel(seq)
        current_dim = seq_flat.shape[0]
        
        if current_dim == target_dim:
            return seq_flat
        
        if current_dim < target_dim:
            # Pad with zeros
            padding = jnp.zeros(target_dim - current_dim, dtype=seq.dtype)
            return jnp.concatenate([seq_flat, padding])
        else:
            # Truncate
            return seq_flat[:target_dim]
    
    def align_structure_dimension(
        self, structure: Array, target_dim: Optional[int] = None
    ) -> Array:
        """
        Align structure dimension to target.
        
        Args:
            structure: Input structure tensor
            target_dim: Target first dimension. If None, uses self.structure_dim.
            
        Returns:
            Aligned structure tensor
        """
        if target_dim is None:
            target_dim = self.structure_dim
        
        struct = jnp.array(structure)
        
        # Reshape to (n, d)
        if struct.ndim == 1:
            # Assume flattened structure
            n_elements = struct.shape[0] // self.geometric_dim
            struct = struct.reshape(n_elements, self.geometric_dim)
        elif struct.ndim == 2:
            pass  # Already correct shape
        else:
            raise ValueError(f"Structure must be 1D or 2D, got {struct.ndim}D")
        
        current_dim = struct.shape[0]
        
        if current_dim == target_dim:
            return struct
        
        if current_dim < target_dim:
            # Pad with zeros
            padding = jnp.zeros(
                (target_dim - current_dim, self.geometric_dim), dtype=struct.dtype
            )
            return jnp.concatenate([struct, padding], axis=0)
        else:
            # Truncate
            return struct[:target_dim]
    
    def batch_process(
        self, sequences: Array, structures: Optional[Array] = None
    ) -> tuple[Array, Optional[Array]]:
        """
        Process batch of sequences and optionally structures.
        
        Args:
            sequences: Batch of sequences (batch_size, ...)
            structures: Optional batch of structures (batch_size, ...)
            
        Returns:
            Tuple of (aligned_sequences, aligned_structures)
        """
        sequences = jnp.array(sequences)
        
        # Align sequences
        if sequences.ndim == 1:
            sequences = sequences[None, :]  # Add batch dimension
        
        aligned_sequences = jnp.array(
            [
                self.align_sequence_dimension(seq)
                for seq in sequences
            ]
        )
        
        aligned_structures = None
        if structures is not None:
            structures = jnp.array(structures)
            if structures.ndim == 2:
                structures = structures[None, :, :]  # Add batch dimension
            
            aligned_structures = jnp.array(
                [
                    self.align_structure_dimension(struct)
                    for struct in structures
                ]
            )
        
        return aligned_sequences, aligned_structures

