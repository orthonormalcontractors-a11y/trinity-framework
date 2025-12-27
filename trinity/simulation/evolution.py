"""
Time-ordered evolution simulation.

Implements S(t) = T-exp(∫Ω(t)dt) S(0)
"""

from typing import Callable, Optional
import jax.numpy as jnp
from jax import Array
from trinity.core.time_evolution import EvolutionOperator


class EvolutionSimulator:
    """
    Evolution simulator for time-ordered evolution.
    
    Simulates S(t) = T-exp(∫Ω(t)dt) S(0)
    """
    
    def __init__(
        self,
        operator_func: Callable[[float], Array],
        initial_state: Array,
        t_start: float = 0.0,
        t_end: float = 1.0,
        num_steps: int = 100,
        method: str = "trotter",
    ):
        """
        Initialize evolution simulator.
        
        Args:
            operator_func: Function Ω(t) returning operator matrix at time t
            initial_state: Initial state S(0)
            t_start: Start time
            t_end: End time
            num_steps: Number of integration steps
            method: Integration method
        """
        self.evolution_op = EvolutionOperator(
            operator_func=operator_func,
            initial_state=initial_state,
            t_start=t_start,
            t_end=t_end,
            num_steps=num_steps,
            method=method,
        )
    
    def evolve(self, t: Optional[float] = None) -> Array:
        """
        Evolve state to time t.
        
        Args:
            t: Target time. If None, uses t_end.
            
        Returns:
            Evolved state S(t)
        """
        return self.evolution_op.evolve(t)
    
    def evolve_trajectory(
        self, time_points: Optional[Array] = None
    ) -> tuple[Array, Array]:
        """
        Evolve state over multiple time points.
        
        Args:
            time_points: Optional time points. If None, uses uniform grid.
            
        Returns:
            Tuple of (time_points, states)
        """
        return self.evolution_op.evolve_trajectory(time_points)
    
    def simulate_pathology(
        self,
        pathology_operator: Array,
        transition_time: float = 0.5,
    ) -> tuple[Array, Array]:
        """
        Simulate pathology development.
        
        Transitions from healthy (identity) to pathological operator.
        
        Args:
            pathology_operator: Pathological operator matrix
            transition_time: Time at which pathology fully develops
            
        Returns:
            Tuple of (time_points, states)
        """
        def operator_func(t: float) -> Array:
            # Interpolate between identity and pathology
            alpha = jnp.clip(t / transition_time, 0.0, 1.0)
            identity = jnp.eye(pathology_operator.shape[0], dtype=pathology_operator.dtype)
            return (1 - alpha) * identity + alpha * pathology_operator
        
        # Update evolution operator
        self.evolution_op.operator_func = operator_func
        
        return self.evolve_trajectory()

