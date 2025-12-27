"""
Tensor space definitions for sequence and structure spaces.

This module defines the mathematical spaces:
- Sequence space: H_S ⊂ R^n
- Structure space: H_P ⊂ R^{n×d}
"""

from typing import Optional, Tuple
import jax.numpy as jnp
from jax import Array
import numpy as np


class SequenceSpace:
    """
    High-dimensional sequence embedding space H_S ⊂ R^n.
    
    Represents genetic or symbolic sequences as vectors/tensors in a
    high-dimensional space.
    
    Attributes:
        dimension: Dimension of the sequence space (n)
        basis: Optional orthonormal basis vectors
    """
    
    def __init__(
        self,
        dimension: int,
        basis: Optional[Array] = None,
        dtype: type = jnp.float32,
    ):
        """
        Initialize sequence space.
        
        Args:
            dimension: Dimension of the space (n)
            basis: Optional orthonormal basis (n×n matrix). If None, uses identity.
            dtype: Data type for computations
        """
        self.dimension = dimension
        self.dtype = dtype
        
        if basis is None:
            self.basis = jnp.eye(dimension, dtype=dtype)
        else:
            if basis.shape != (dimension, dimension):
                raise ValueError(
                    f"Basis must be {dimension}×{dimension}, got {basis.shape}"
                )
            self.basis = jnp.array(basis, dtype=dtype)
            # Normalize basis
            self.basis = self._orthonormalize(self.basis)
    
    def _orthonormalize(self, basis: Array) -> Array:
        """Orthonormalize basis using QR decomposition."""
        Q, R = jnp.linalg.qr(basis)
        return Q
    
    def embed(self, sequence: Array) -> Array:
        """
        Embed a sequence into the space.
        
        Args:
            sequence: Input sequence vector (can be any shape, will be flattened)
            
        Returns:
            Embedded vector in sequence space
        """
        flat_seq = jnp.ravel(sequence)
        if flat_seq.shape[0] != self.dimension:
            raise ValueError(
                f"Sequence dimension {flat_seq.shape[0]} != space dimension {self.dimension}"
            )
        return jnp.dot(self.basis, flat_seq)
    
    def project(self, vector: Array, subspace: Optional[Array] = None) -> Array:
        """
        Project a vector onto a subspace.
        
        Args:
            vector: Vector in sequence space
            subspace: Optional subspace basis (n×k matrix). If None, projects onto full space.
            
        Returns:
            Projected vector
        """
        if subspace is None:
            return vector
        
        # Project onto subspace: P = U(U^T U)^{-1} U^T
        U = jnp.array(subspace, dtype=self.dtype)
        proj_matrix = jnp.dot(U, jnp.linalg.solve(jnp.dot(U.T, U), U.T))
        return jnp.dot(proj_matrix, vector)
    
    def transform_basis(self, new_basis: Array) -> "SequenceSpace":
        """
        Transform to a new basis.
        
        Args:
            new_basis: New orthonormal basis (n×n matrix)
            
        Returns:
            New SequenceSpace with transformed basis
        """
        return SequenceSpace(
            dimension=self.dimension,
            basis=new_basis,
            dtype=self.dtype,
        )


class StructureSpace:
    """
    Geometric tensor space H_P ⊂ R^{n×d} for protein structures.
    
    Represents protein or macromolecular structures as geometric tensors
    or manifolds.
    
    Attributes:
        dimension: First dimension (n) - number of residues/atoms
        geometric_dim: Second dimension (d) - geometric dimension (typically 3)
        basis: Optional basis for structure space
    """
    
    def __init__(
        self,
        dimension: int,
        geometric_dim: int = 3,
        basis: Optional[Array] = None,
        dtype: type = jnp.float32,
    ):
        """
        Initialize structure space.
        
        Args:
            dimension: First dimension (n) - number of structural elements
            geometric_dim: Second dimension (d) - geometric dimension
            basis: Optional basis tensor. If None, uses identity-like structure.
            dtype: Data type for computations
        """
        self.dimension = dimension
        self.geometric_dim = geometric_dim
        self.dtype = dtype
        
        if basis is None:
            # Initialize with identity-like structure
            self.basis = jnp.eye(dimension, dtype=dtype)[:, :, None] * jnp.ones(
                (1, 1, geometric_dim), dtype=dtype
            )
        else:
            if basis.shape != (dimension, dimension, geometric_dim):
                raise ValueError(
                    f"Basis must be {dimension}×{dimension}×{geometric_dim}, "
                    f"got {basis.shape}"
                )
            self.basis = jnp.array(basis, dtype=dtype)
    
    def embed(self, structure: Array) -> Array:
        """
        Embed a structure into the space.
        
        Args:
            structure: Input structure tensor (n×d or compatible shape)
            
        Returns:
            Embedded structure tensor
        """
        struct = jnp.array(structure, dtype=self.dtype)
        
        # Reshape to (n, d)
        if struct.ndim == 1:
            # Flatten and reshape
            n_elements = struct.shape[0] // self.geometric_dim
            struct = struct.reshape(n_elements, self.geometric_dim)
        elif struct.ndim == 2:
            pass  # Already correct shape
        else:
            raise ValueError(f"Structure must be 1D or 2D, got {struct.ndim}D")
        
        if struct.shape[0] != self.dimension:
            raise ValueError(
                f"Structure dimension {struct.shape[0]} != space dimension {self.dimension}"
            )
        if struct.shape[1] != self.geometric_dim:
            raise ValueError(
                f"Structure geometric dim {struct.shape[1]} != space geometric dim {self.geometric_dim}"
            )
        
        return struct
    
    def compute_distance_matrix(self, structure: Array) -> Array:
        """
        Compute pairwise distance matrix for a structure.
        
        Args:
            structure: Structure tensor (n×d)
            
        Returns:
            Distance matrix (n×n)
        """
        struct = self.embed(structure)
        # Compute pairwise distances
        diff = struct[:, None, :] - struct[None, :, :]  # (n, n, d)
        distances = jnp.sqrt(jnp.sum(diff ** 2, axis=-1))  # (n, n)
        return distances
    
    def compute_contact_map(
        self, structure: Array, threshold: float = 8.0
    ) -> Array:
        """
        Compute contact map (binary adjacency matrix) for a structure.
        
        Args:
            structure: Structure tensor (n×d)
            threshold: Distance threshold for contacts (Angstroms)
            
        Returns:
            Contact map (n×n) binary matrix
        """
        distances = self.compute_distance_matrix(structure)
        return (distances < threshold).astype(self.dtype)
    
    def align_structures(
        self, structure1: Array, structure2: Array
    ) -> Tuple[Array, Array, float]:
        """
        Align two structures using optimal rotation (Kabsch algorithm).
        
        Args:
            structure1: First structure (n×d)
            structure2: Second structure (n×d)
            
        Returns:
            Tuple of (aligned_structure1, aligned_structure2, RMSD)
        """
        struct1 = self.embed(structure1)
        struct2 = self.embed(structure2)
        
        # Center structures
        center1 = jnp.mean(struct1, axis=0)
        center2 = jnp.mean(struct2, axis=0)
        struct1_centered = struct1 - center1
        struct2_centered = struct2 - center2
        
        # Compute covariance matrix
        H = jnp.dot(struct1_centered.T, struct2_centered)
        
        # SVD
        U, S, Vt = jnp.linalg.svd(H)
        
        # Optimal rotation matrix
        R = jnp.dot(Vt.T, U.T)
        
        # Ensure proper rotation (det(R) = 1)
        if jnp.linalg.det(R) < 0:
            Vt = Vt.at[-1, :].multiply(-1)
            R = jnp.dot(Vt.T, U.T)
        
        # Apply rotation
        struct1_aligned = jnp.dot(struct1_centered, R) + center2
        
        # Compute RMSD
        rmsd = jnp.sqrt(
            jnp.mean(jnp.sum((struct1_aligned - struct2_centered) ** 2, axis=1))
        )
        
        return struct1_aligned, struct2_centered, float(rmsd)

