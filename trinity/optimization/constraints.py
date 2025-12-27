"""
Constraint management for optimization.

Handles operator norm bounds, sparsity, and stability constraints.
"""

from typing import Optional
import jax.numpy as jnp
from jax import Array


class ConstraintManager:
    """
    Manager for multiple constraints.
    
    Applies constraints during optimization.
    """
    
    def __init__(self, constraints: Optional[list] = None):
        """
        Initialize constraint manager.
        
        Args:
            constraints: List of constraint objects
        """
        self.constraints = constraints or []
    
    def add_constraint(self, constraint):
        """Add a constraint."""
        self.constraints.append(constraint)
    
    def apply(self, params: Array, grads: Array) -> tuple[Array, Array]:
        """
        Apply constraints to parameters and gradients.
        
        Args:
            params: Parameter values
            grads: Gradients
            
        Returns:
            Tuple of (constrained_params, constrained_grads)
        """
        constrained_params = params
        constrained_grads = grads
        
        for constraint in self.constraints:
            constrained_params, constrained_grads = constraint.apply(
                constrained_params, constrained_grads
            )
        
        return constrained_params, constrained_grads
    
    def check_feasibility(self, params: Array) -> bool:
        """
        Check if parameters satisfy all constraints.
        
        Args:
            params: Parameter values
            
        Returns:
            True if feasible
        """
        for constraint in self.constraints:
            if not constraint.is_feasible(params):
                return False
        return True


class NormBoundConstraint:
    """
    Constraint on operator norm.
    
    Enforces ||Ω|| ≤ bound
    """
    
    def __init__(self, bound: float, ord: str = "fro"):
        """
        Initialize norm bound constraint.
        
        Args:
            bound: Maximum norm value
            ord: Norm order ('fro', '2', etc.)
        """
        self.bound = bound
        self.ord = ord
    
    def apply(self, params: Array, grads: Array) -> tuple[Array, Array]:
        """Apply norm bound constraint."""
        params = jnp.array(params)
        norm = jnp.linalg.norm(params, ord=self.ord)
        
        if norm > self.bound:
            # Project to boundary
            params = params * (self.bound / (norm + 1e-10))
        
        return params, grads
    
    def is_feasible(self, params: Array) -> bool:
        """Check if parameters satisfy constraint."""
        norm = jnp.linalg.norm(params, ord=self.ord)
        return float(norm) <= self.bound


class SparsityConstraint:
    """
    Sparsity constraint (L1/L0 regularization).
    
    Encourages sparse operators.
    """
    
    def __init__(self, sparsity_target: float, method: str = "l1"):
        """
        Initialize sparsity constraint.
        
        Args:
            sparsity_target: Target sparsity (fraction of zeros)
            method: Sparsity method ('l1', 'l0', 'threshold')
        """
        self.sparsity_target = sparsity_target
        self.method = method
    
    def apply(self, params: Array, grads: Array) -> tuple[Array, Array]:
        """Apply sparsity constraint."""
        params = jnp.array(params)
        
        if self.method == "threshold":
            # Threshold small values to zero
            threshold = jnp.percentile(jnp.abs(params), self.sparsity_target * 100)
            params = jnp.where(jnp.abs(params) < threshold, 0.0, params)
        
        # Add L1 penalty to gradients
        if self.method == "l1":
            grads = grads + 0.01 * jnp.sign(params)
        
        return params, grads
    
    def is_feasible(self, params: Array) -> bool:
        """Check sparsity level."""
        sparsity = float(jnp.mean(jnp.abs(params) < 1e-6))
        return sparsity >= self.sparsity_target


class StabilityConstraint:
    """
    Stability constraint.
    
    Ensures operator has reasonable condition number.
    """
    
    def __init__(self, max_condition: float = 100.0):
        """
        Initialize stability constraint.
        
        Args:
            max_condition: Maximum condition number
        """
        self.max_condition = max_condition
    
    def apply(self, params: Array, grads: Array) -> tuple[Array, Array]:
        """Apply stability constraint."""
        params = jnp.array(params)
        
        # Check condition number
        try:
            svals = jnp.linalg.svd(params, compute_uv=False)
            condition = jnp.max(svals) / (jnp.min(svals) + 1e-10)
            
            if condition > self.max_condition:
                # Regularize towards better condition
                # Add penalty to gradient
                grads = grads + 0.001 * params
        except:
            pass
        
        return params, grads
    
    def is_feasible(self, params: Array) -> bool:
        """Check stability."""
        try:
            svals = jnp.linalg.svd(params, compute_uv=False)
            condition = float(
                jnp.max(svals) / (jnp.min(svals) + 1e-10)
            )
            return condition <= self.max_condition
        except:
            return False

