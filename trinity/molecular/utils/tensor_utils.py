"""
Tensor utilities for molecular design.

Helper functions for tensor operations.
"""

import jax.numpy as jnp
from jax import Array
from typing import Tuple, Optional
import numpy as np


class TensorUtils:
    """Utility functions for tensor operations."""
    
    @staticmethod
    def reshape_for_rotation(tensor: Array, target_shape: Tuple) -> Array:
        """
        Reshape tensor for rotation operation.
        
        Args:
            tensor: Input tensor
            target_shape: Target shape
            
        Returns:
            Reshaped tensor
        """
        return tensor.reshape(target_shape)
    
    @staticmethod
    def contract_tensors(
        tensor1: Array,
        tensor2: Array,
        axes: Tuple[int, int],
    ) -> Array:
        """
        Contract two tensors.
        
        Args:
            tensor1: First tensor
            tensor2: Second tensor
            axes: Axes to contract
            
        Returns:
            Contracted tensor
        """
        return jnp.tensordot(tensor1, tensor2, axes=axes)
    
    @staticmethod
    def compute_norm(tensor: Array, ord: int = 2) -> float:
        """
        Compute tensor norm.
        
        Args:
            tensor: Input tensor
            ord: Norm order
            
        Returns:
            Norm value
        """
        return float(jnp.linalg.norm(tensor.flatten(), ord=ord))
    
    @staticmethod
    def normalize_tensor(tensor: Array, ord: int = 2) -> Array:
        """
        Normalize tensor.
        
        Args:
            tensor: Input tensor
            ord: Norm order
            
        Returns:
            Normalized tensor
        """
        norm = TensorUtils.compute_norm(tensor, ord=ord)
        if norm > 0:
            return tensor / norm
        return tensor
    
    @staticmethod
    def extract_hotspot_region(
        tensor: Array,
        locus_index: int,
        window_size: int = 10,
    ) -> Array:
        """
        Extract region around hotspot.
        
        Args:
            tensor: Input tensor (4, L, ...)
            locus_index: Hotspot locus index
            window_size: Window size
            
        Returns:
            Extracted region
        """
        start = max(0, locus_index - window_size // 2)
        end = min(tensor.shape[1], locus_index + window_size // 2)
        
        return tensor[:, start:end, ...]

