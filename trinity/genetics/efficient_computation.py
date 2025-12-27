"""
Efficient computation methods for large-scale genetic OTR.

Implements block-diagonal rotations, sparse tensors, and Kronecker products.
"""

from typing import List, Optional, Tuple
import jax.numpy as jnp
from jax import Array
import numpy as np
from trinity.genetics.otr_rotations import GenerationalOTRRotation


class BlockDiagonalRotation:
    """
    Block-diagonal rotation for independent gene loci.
    
    Splits gene tensors into independent blocks for efficient computation.
    """
    
    def __init__(
        self,
        block_sizes: List[int],
        generation: int = 0,
        theta_0: float = 42.0 * np.pi / 180.0,
    ):
        """
        Initialize block-diagonal rotation.
        
        Args:
            block_sizes: List of sizes for each block
            generation: Generational cycle
            theta_0: Fundamental rotation angle
        """
        self.block_sizes = block_sizes
        self.generation = generation
        self.theta_0 = theta_0
        
        # Create rotation for each block
        self.block_rotations = [
            GenerationalOTRRotation(
                dimension=size, generation=generation, theta_0=theta_0
            )
            for size in block_sizes
        ]
    
    def get_block_diagonal_matrix(self) -> Array:
        """
        Get block-diagonal rotation matrix.
        
        Returns:
            Block-diagonal matrix
        """
        total_dim = sum(self.block_sizes)
        matrix = jnp.zeros((total_dim, total_dim), dtype=jnp.float32)
        
        start_idx = 0
        for i, rotation in enumerate(self.block_rotations):
            block_size = self.block_sizes[i]
            end_idx = start_idx + block_size
            
            matrix = matrix.at[
                start_idx:end_idx, start_idx:end_idx
            ].set(rotation.get_matrix())
            
            start_idx = end_idx
        
        return matrix
    
    def apply(self, vector: Array) -> Array:
        """
        Apply block-diagonal rotation.
        
        Args:
            vector: Input vector (total_dim,)
            
        Returns:
            Rotated vector
        """
        vector = jnp.array(vector)
        result = []
        
        start_idx = 0
        for i, rotation in enumerate(self.block_rotations):
            block_size = self.block_sizes[i]
            end_idx = start_idx + block_size
            
            block_vector = vector[start_idx:end_idx]
            rotated_block = rotation.apply(block_vector)
            result.append(rotated_block)
            
            start_idx = end_idx
        
        return jnp.concatenate(result)


class SparseGeneTensor:
    """
    Sparse tensor representation for large gene sequences.
    
    Most entries are zero except regulatory hotspots.
    """
    
    def __init__(
        self,
        length: int,
        context_dim: int = 8,
        hotspot_positions: Optional[List[int]] = None,
        dtype: type = jnp.float32,
    ):
        """
        Initialize sparse gene tensor.
        
        Args:
            length: Gene length
            context_dim: Context dimension
            hotspot_positions: Positions of regulatory hotspots
            dtype: Data type
        """
        self.length = length
        self.context_dim = context_dim
        self.dtype = dtype
        
        # Identify hotspots (regulatory regions)
        if hotspot_positions is None:
            # Default: every 10th position is a hotspot
            self.hotspot_positions = list(range(0, length, 10))
        else:
            self.hotspot_positions = hotspot_positions
        
        # Initialize sparse tensor (only store non-zero entries)
        self.sparse_data = {}  # {(nucleotide, position, context): value}
    
    def set_hotspot(
        self,
        position: int,
        nucleotide: int,
        context_values: Array,
    ):
        """
        Set values at hotspot position.
        
        Args:
            position: Position in sequence
            nucleotide: Nucleotide index (0-3)
            context_values: Context values (D,)
        """
        if position not in self.hotspot_positions:
            self.hotspot_positions.append(position)
            self.hotspot_positions.sort()
        
        for ctx_idx, value in enumerate(context_values):
            key = (nucleotide, position, ctx_idx)
            self.sparse_data[key] = float(value)
    
    def to_dense(self) -> Array:
        """
        Convert sparse tensor to dense representation.
        
        Returns:
            Dense tensor (4, L, D)
        """
        dense = jnp.zeros(
            (4, self.length, self.context_dim), dtype=self.dtype
        )
        
        for (nuc, pos, ctx), value in self.sparse_data.items():
            if 0 <= nuc < 4 and 0 <= pos < self.length and 0 <= ctx < self.context_dim:
                dense = dense.at[nuc, pos, ctx].set(value)
        
        return dense
    
    def get_density(self) -> float:
        """
        Get sparsity density (fraction of non-zero entries).
        
        Returns:
            Density (0-1)
        """
        total_entries = 4 * self.length * self.context_dim
        non_zero_entries = len(self.sparse_data)
        return non_zero_entries / total_entries if total_entries > 0 else 0.0


class KroneckerRotation:
    """
    Kronecker product rotation for combining multiple gene loci.
    
    Ω_total = ⨂_{i=1}^N Ω_f^{(i)}
    Reduces computation from O(L³) to O(L · D³).
    """
    
    def __init__(
        self,
        rotations: List[GenerationalOTRRotation],
    ):
        """
        Initialize Kronecker rotation.
        
        Args:
            rotations: List of rotation operators for each locus
        """
        self.rotations = rotations
    
    def get_kronecker_matrix(self) -> Array:
        """
        Compute Kronecker product of rotations.
        
        Ω_total = ⨂_{i=1}^N Ω_f^{(i)}
        
        Returns:
            Kronecker product matrix
        """
        if not self.rotations:
            raise ValueError("Must provide at least one rotation")
        
        result = self.rotations[0].get_matrix()
        
        for rotation in self.rotations[1:]:
            result = jnp.kron(result, rotation.get_matrix())
        
        return result
    
    def apply(self, tensor: Array) -> Array:
        """
        Apply Kronecker rotation.
        
        Args:
            tensor: Input tensor (can be flattened)
            
        Returns:
            Rotated tensor
        """
        tensor_flat = jnp.ravel(tensor)
        kronecker_matrix = self.get_kronecker_matrix()
        
        # Check dimensions match
        if tensor_flat.shape[0] != kronecker_matrix.shape[0]:
            raise ValueError(
                f"Tensor dimension {tensor_flat.shape[0]} "
                f"!= rotation dimension {kronecker_matrix.shape[0]}"
            )
        
        rotated_flat = jnp.dot(kronecker_matrix, tensor_flat)
        
        # Reshape to original shape if possible
        try:
            return rotated_flat.reshape(tensor.shape)
        except:
            return rotated_flat
    
    def compute_complexity_reduction(self) -> Tuple[int, int]:
        """
        Compute complexity reduction factor.
        
        Returns:
            Tuple of (original_complexity, reduced_complexity)
        """
        # Original: O(L³) where L is total dimension
        total_dim = 1
        for rotation in self.rotations:
            total_dim *= rotation.dimension
        
        original_complexity = total_dim ** 3
        
        # Reduced: O(L · D³) where D is average block dimension
        avg_dim = sum(r.dimension for r in self.rotations) / len(
            self.rotations
        )
        reduced_complexity = int(total_dim * avg_dim ** 2)
        
        return original_complexity, reduced_complexity

