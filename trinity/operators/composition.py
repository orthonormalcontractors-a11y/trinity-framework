"""
Operator composition for non-commutative operator chains.
"""

from typing import List, Optional
import jax.numpy as jnp
from jax import Array
from trinity.core.operators import RotationOperator, ComposedRotation


class ComposedOperator:
    """
    Non-commutative composition of operators.
    
    Represents ordered composition: Ω_total = Ω_n ... Ω_2 Ω_1
    """
    
    def __init__(self, operators: List[RotationOperator]):
        """
        Initialize composed operator.
        
        Args:
            operators: List of operators to compose (applied right-to-left)
        """
        if not operators:
            raise ValueError("Must provide at least one operator")
        
        # Check dimensions match
        dim = operators[0].dimension
        for op in operators[1:]:
            if op.dimension != dim:
                raise ValueError(
                    f"All operators must have same dimension, got {dim} and {op.dimension}"
                )
        
        self.operators = operators
        self.dimension = dim
        self.dtype = operators[0].dtype
    
    def apply(self, vector: Array) -> Array:
        """
        Apply composed operator (right-to-left order).
        
        Args:
            vector: Input vector
            
        Returns:
            Transformed vector
        """
        result = vector
        for op in reversed(self.operators):  # Apply right-to-left
            result = op.apply(result)
        return result
    
    def get_matrix(self) -> Array:
        """
        Get matrix representation of composed operator.
        
        Returns:
            Composed matrix
        """
        result = self.operators[0].get_matrix()
        for op in self.operators[1:]:
            result = jnp.dot(op.get_matrix(), result)
        return result
    
    def __matmul__(self, other):
        """Compose with another operator or apply to vector."""
        if isinstance(other, (RotationOperator, ComposedOperator)):
            # Compose operators
            if isinstance(other, ComposedOperator):
                new_operators = self.operators + other.operators
            else:
                new_operators = self.operators + [other]
            return ComposedOperator(new_operators)
        else:
            # Apply to vector
            return self.apply(other)
    
    def __len__(self) -> int:
        """Get number of operators in composition."""
        return len(self.operators)
    
    def __getitem__(self, index: int) -> RotationOperator:
        """Get operator at index."""
        return self.operators[index]
    
    def insert(self, index: int, operator: RotationOperator):
        """
        Insert operator at given index.
        
        Args:
            index: Index to insert at
            operator: Operator to insert
        """
        if operator.dimension != self.dimension:
            raise ValueError(
                f"Operator dimension {operator.dimension} != composition dimension {self.dimension}"
            )
        self.operators.insert(index, operator)
    
    def remove(self, index: int):
        """
        Remove operator at given index.
        
        Args:
            index: Index to remove
        """
        if len(self.operators) <= 1:
            raise ValueError("Cannot remove last operator")
        del self.operators[index]
    
    def optimize_order(self) -> "ComposedOperator":
        """
        Optimize operator order for computational efficiency.
        
        Currently returns self (no optimization implemented).
        Could reorder based on sparsity, computational cost, etc.
        
        Returns:
            Optimized composition
        """
        # Placeholder for future optimization
        return self

