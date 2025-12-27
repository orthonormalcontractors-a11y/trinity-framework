"""
Sparse tensor operations for efficient computation.

Implements sparse tensors and block-diagonal operators for genome-scale analysis.
"""

import jax.numpy as jnp
from jax import Array
from typing import List, Tuple, Optional, Dict
import numpy as np
from scipy import sparse


class SparseGeneTensor:
    """
    Sparse representation of gene tensor.
    
    Only stores active/mutation-prone nucleotides.
    """
    
    def __init__(
        self,
        length: int,
        context_dim: int,
        env_dim: int = 1,
        sparsity_threshold: float = 0.01,
    ):
        """
        Initialize sparse gene tensor.
        
        Args:
            length: Gene length
            context_dim: Context dimension
            env_dim: Environmental dimension
            sparsity_threshold: Threshold below which values are considered zero
        """
        self.length = length
        self.context_dim = context_dim
        self.env_dim = env_dim
        self.sparsity_threshold = sparsity_threshold
        
        # Store as dictionary of non-zero entries
        self.data: Dict[Tuple[int, int, int, int], float] = {}
    
    def from_dense(self, dense_tensor: Array):
        """
        Convert from dense tensor.
        
        Args:
            dense_tensor: Dense tensor (4, L, D, E)
        """
        # Find non-zero entries
        nonzero_indices = jnp.nonzero(jnp.abs(dense_tensor) > self.sparsity_threshold)
        
        for idx in zip(*nonzero_indices):
            self.data[idx] = float(dense_tensor[idx])
    
    def to_dense(self) -> Array:
        """Convert to dense tensor."""
        dense = jnp.zeros((4, self.length, self.context_dim, self.env_dim))
        
        for idx, value in self.data.items():
            dense = dense.at[idx].set(value)
        
        return dense
    
    def get_active_loci(self) -> List[int]:
        """Get list of active (non-zero) loci."""
        active = set()
        for (nuc, locus, d, e) in self.data.keys():
            active.add(locus)
        return sorted(list(active))


class BlockDiagonalRotation:
    """
    Block-diagonal OTR operator for independent locus rotations.
    
    Allows per-locus independent rotation for efficient computation.
    """
    
    def __init__(
        self,
        num_blocks: int,
        block_dimension: int,
    ):
        """
        Initialize block-diagonal rotation.
        
        Args:
            num_blocks: Number of blocks (loci)
            block_dimension: Dimension of each block
        """
        self.num_blocks = num_blocks
        self.block_dimension = block_dimension
        
        # Create rotation for each block
        from trinity.operators.otr_rotations import OTRRotation
        self.block_rotations = [
            OTRRotation(dimension=block_dimension)
            for _ in range(num_blocks)
        ]
    
    def apply(self, tensor: Array, block_indices: Optional[List[int]] = None) -> Array:
        """
        Apply block-diagonal rotation.
        
        Args:
            tensor: Input tensor (4, L, D, ...)
            block_indices: Which blocks to rotate (None = all)
            
        Returns:
            Rotated tensor
        """
        if block_indices is None:
            block_indices = list(range(self.num_blocks))
        
        rotated = tensor.copy()
        
        # Apply rotation to each block independently
        for block_idx in block_indices:
            if block_idx < tensor.shape[1]:  # Check if block exists
                # Extract block
                block = tensor[:, block_idx, :, ...]
                
                # Rotate block
                rotation_matrix = self.block_rotations[block_idx].get_matrix()
                
                # Apply rotation
                if block.ndim == 2:
                    rotated_block = rotation_matrix @ block
                else:
                    block_flat = block.reshape(block.shape[0], -1)
                    rotated_flat = rotation_matrix[:block_flat.shape[1], :block_flat.shape[1]] @ block_flat.T
                    rotated_block = rotated_flat.T.reshape(block.shape)
                
                # Store rotated block
                rotated = rotated.at[:, block_idx, :, ...].set(rotated_block)
        
        return rotated
    
    def set_block_angle(self, block_idx: int, angle: float):
        """Set rotation angle for specific block."""
        if 0 <= block_idx < len(self.block_rotations):
            self.block_rotations[block_idx].set_angle(angle)


class SparseOperator:
    """
    Sparse operator for efficient tensor operations.
    """
    
    @staticmethod
    def sparse_contract(
        tensor1: Array,
        tensor2: Array,
        axes: Tuple[int, int],
        sparsity_threshold: float = 1e-6,
    ) -> Array:
        """
        Sparse tensor contraction.
        
        Args:
            tensor1: First tensor
            tensor2: Second tensor
            axes: Axes to contract
            sparsity_threshold: Threshold for sparsity
            
        Returns:
            Contracted tensor
        """
        # Use standard contraction for now
        # Could be optimized with sparse matrices
        return jnp.tensordot(tensor1, tensor2, axes=axes)
    
    @staticmethod
    def sparse_norm(
        tensor: Array,
        sparsity_threshold: float = 1e-6,
    ) -> float:
        """
        Calculate norm of sparse tensor efficiently.
        
        Args:
            tensor: Input tensor
            sparsity_threshold: Threshold for sparsity
            
        Returns:
            Tensor norm
        """
        # Mask small values
        masked = jnp.where(jnp.abs(tensor) > sparsity_threshold, tensor, 0.0)
        
        # Calculate norm
        return float(jnp.linalg.norm(masked.flatten()))

