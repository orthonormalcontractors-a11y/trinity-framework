"""
Optimization solvers for inverse design.

Implements gradient-based and variational optimization methods.
"""

from typing import Optional, Dict, Any, Callable
import jax.numpy as jnp
from jax import Array, grad, jit, value_and_grad
import numpy as np
from trinity.optimization.constraints import ConstraintManager


class GradientSolver:
    """
    Gradient-based optimization solver using JAX autodiff.
    """
    
    def __init__(
        self,
        learning_rate: float = 0.01,
        optimizer: str = "adam",
        use_jit: bool = True,
    ):
        """
        Initialize gradient solver.
        
        Args:
            learning_rate: Learning rate
            optimizer: Optimizer type ('adam', 'sgd', 'rmsprop')
            use_jit: Whether to use JIT compilation
        """
        self.learning_rate = learning_rate
        self.optimizer = optimizer
        self.use_jit = use_jit
        
        # Initialize optimizer state
        if optimizer == "adam":
            self._init_adam()
        elif optimizer == "rmsprop":
            self._init_rmsprop()
    
    def _init_adam(self):
        """Initialize Adam optimizer state."""
        self.adam_m = None
        self.adam_v = None
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8
    
    def _init_rmsprop(self):
        """Initialize RMSprop optimizer state."""
        self.rmsprop_v = None
        self.rho = 0.9
        self.epsilon = 1e-8
    
    def minimize(
        self,
        objective: Callable[[Array], float],
        initial_params: Array,
        constraints: Optional[ConstraintManager] = None,
        max_iterations: int = 1000,
        tolerance: float = 1e-6,
        track_physical_deviation: bool = False,
        target_structure: Optional[Array] = None,
        folding_operator: Optional[Callable] = None,
        pathology_rotation: Optional[Callable] = None,
        sequence: Optional[Array] = None,
    ) -> Dict[str, Any]:
        """
        Minimize objective function.

        Args:
            objective: Objective function to minimize
            initial_params: Initial parameter values
            constraints: Optional constraint manager
            max_iterations: Maximum iterations
            tolerance: Convergence tolerance
            track_physical_deviation: Whether to track physical deviation from target
            target_structure: Target structure for deviation tracking
            folding_operator: Folding operator for structure computation
            pathology_rotation: Pathology rotation for deviation tracking
            sequence: Original sequence for deviation tracking

        Returns:
            Dictionary with optimization result
        """
        params = jnp.array(initial_params)
        
        # JIT compile if requested
        if self.use_jit:
            objective_jit = jit(objective)
            grad_fn = jit(grad(objective))
        else:
            objective_jit = objective
            grad_fn = grad(objective)
        
        # Initialize optimizer state
        if self.optimizer == "adam":
            self.adam_m = jnp.zeros_like(params)
            self.adam_v = jnp.zeros_like(params)
        elif self.optimizer == "rmsprop":
            self.rmsprop_v = jnp.zeros_like(params)
        
        prev_loss = float("inf")
        prev_deviation = float("inf") if track_physical_deviation else None
        converged = False
        iteration = 0

        for iteration in range(max_iterations):
            # Compute loss and gradient
            loss = objective_jit(params)
            grads = grad_fn(params)

            # Apply constraints
            if constraints is not None:
                params, grads = constraints.apply(params, grads)

            # Update parameters
            params = self._update_params(params, grads, iteration)

            # Check convergence on both loss and physical deviation
            loss_change = abs(loss - prev_loss)

            # Track physical deviation if requested
            deviation_change = None
            if track_physical_deviation and all([
                target_structure is not None,
                folding_operator is not None,
                pathology_rotation is not None,
                sequence is not None
            ]):
                # Compute current physical deviation
                current_deviation = self._compute_physical_deviation(
                    params, sequence, pathology_rotation, folding_operator, target_structure
                )
                deviation_change = abs(current_deviation - prev_deviation) if prev_deviation is not None else float("inf")
                prev_deviation = current_deviation

            # Converged if loss stabilizes AND deviation stabilizes (if tracking)
            loss_converged = loss_change < tolerance
            deviation_converged = deviation_change is None or deviation_change < tolerance

            if loss_converged and deviation_converged:
                converged = True
                break

            prev_loss = loss
        
        final_loss = objective_jit(params) if not converged else prev_loss
        
        # Convert to Python float for return value
        if isinstance(final_loss, jnp.ndarray):
            final_loss_val = float(final_loss)
        else:
            final_loss_val = float(final_loss)
        
        return {
            "params": params,
            "loss": final_loss_val,
            "iterations": iteration + 1,
            "converged": converged,
        }
    
    def _update_params(self, params: Array, grads: Array, iteration: int) -> Array:
        """Update parameters using selected optimizer."""
        if self.optimizer == "adam":
            return self._adam_update(params, grads, iteration)
        elif self.optimizer == "rmsprop":
            return self._rmsprop_update(params, grads)
        else:  # sgd
            return params - self.learning_rate * grads
    
    def _adam_update(self, params: Array, grads: Array, iteration: int) -> Array:
        """Adam update step."""
        self.adam_m = self.beta1 * self.adam_m + (1 - self.beta1) * grads
        self.adam_v = (
            self.beta2 * self.adam_v + (1 - self.beta2) * (grads ** 2)
        )
        
        # Bias correction
        m_hat = self.adam_m / (1 - self.beta1 ** (iteration + 1))
        v_hat = self.adam_v / (1 - self.beta2 ** (iteration + 1))
        
        # Update
        step = self.learning_rate * m_hat / (jnp.sqrt(v_hat) + self.epsilon)
        return params - step

    def _compute_physical_deviation(
        self,
        intervention_matrix: Array,
        sequence: Array,
        pathology_rotation: Callable,
        folding_operator: Callable,
        target_structure: Array,
    ) -> float:
        """
        Compute physical deviation from target structure.

        Args:
            intervention_matrix: Current intervention matrix
            sequence: Original sequence
            pathology_rotation: Pathology rotation operator
            folding_operator: Folding operator
            target_structure: Target structure

        Returns:
            Physical deviation (norm of difference)
        """
        # Apply pathology and intervention
        diseased_sequence = pathology_rotation.apply(sequence)
        intervened_sequence = jnp.dot(intervention_matrix, diseased_sequence)

        # Project to structure
        intervened_structure = folding_operator.project(intervened_sequence)

        # Compute deviation
        deviation = jnp.linalg.norm(intervened_structure - target_structure)
        return float(deviation)

    def _rmsprop_update(self, params: Array, grads: Array) -> Array:
        """RMSprop update step."""
        self.rmsprop_v = (
            self.rho * self.rmsprop_v + (1 - self.rho) * (grads ** 2)
        )
        step = self.learning_rate * grads / (
            jnp.sqrt(self.rmsprop_v) + self.epsilon
        )
        return params - step


class VariationalSolver:
    """
    Variational optimization solver.
    
    Uses variational methods for constrained optimization.
    """
    
    def __init__(self, method: str = "lagrangian"):
        """
        Initialize variational solver.
        
        Args:
            method: Variational method ('lagrangian', 'penalty')
        """
        self.method = method
    
    def minimize(
        self,
        objective: Callable[[Array], float],
        initial_params: Array,
        constraints: Optional[ConstraintManager] = None,
        max_iterations: int = 1000,
        tolerance: float = 1e-6,
    ) -> Dict[str, Any]:
        """
        Minimize using variational method.
        
        Args:
            objective: Objective function
            initial_params: Initial parameters
            constraints: Optional constraints
            max_iterations: Maximum iterations
            tolerance: Convergence tolerance
            
        Returns:
            Optimization result dictionary
        """
        # Placeholder implementation
        # Would implement proper variational methods here
        params = jnp.array(initial_params)
        
        for iteration in range(max_iterations):
            loss = objective(params)
            # Variational update would go here
            # For now, use simple gradient descent
            grads = grad(objective)(params)
            params = params - 0.01 * grads
        
        return {
            "params": params,
            "loss": float(objective(params)),
            "iterations": max_iterations,
            "converged": False,
        }


class SensitivityAnalyzer:
    """
    Sensitivity analysis for optimization problems.
    
    Analyzes how sensitive solutions are to parameter changes.
    """
    
    def analyze(
        self,
        objective: Callable[[Array], float],
        solution: Array,
        perturbations: Optional[Array] = None,
    ) -> Dict[str, Any]:
        """
        Analyze sensitivity of solution.
        
        Args:
            objective: Objective function
            solution: Solution to analyze
            perturbations: Optional perturbation directions
            
        Returns:
            Sensitivity analysis results
        """
        solution = jnp.array(solution)
        
        # Compute Hessian (second derivatives)
        hessian_fn = jit(grad(grad(objective)))
        hessian = hessian_fn(solution)
        
        # Eigenvalues of Hessian indicate sensitivity
        eigenvals = jnp.linalg.eigvals(hessian)
        
        # Condition number
        condition_num = float(
            jnp.max(jnp.abs(eigenvals)) / (jnp.min(jnp.abs(eigenvals)) + 1e-10)
        )
        
        return {
            "hessian": hessian,
            "eigenvalues": eigenvals,
            "condition_number": condition_num,
            "sensitivity": float(jnp.max(jnp.abs(eigenvals))),
        }

