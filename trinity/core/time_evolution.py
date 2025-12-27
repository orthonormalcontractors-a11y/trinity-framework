"""
Time-ordered evolution operators.

Implements time-ordered exponential:
S(t) = T-exp(∫Ω(t)dt) S(0)

where T-exp is the time-ordered (path-ordered) exponential.
"""

from typing import Callable, Optional
import jax.numpy as jnp
from jax import Array
import numpy as np

# Try to import scipy.linalg.expm for JAX compatibility
try:
    from jax.scipy.linalg import expm as jax_expm
    HAS_JAX_EXPM = True
except ImportError:
    HAS_JAX_EXPM = False
    # Fallback: use scipy and convert to JAX array
    try:
        from scipy.linalg import expm as scipy_expm
        HAS_SCIPY_EXPM = True
    except ImportError:
        HAS_SCIPY_EXPM = False


def matrix_exp(A: Array, max_iter: int = 20) -> Array:
    """
    Compute matrix exponential exp(A) using Taylor series.
    
    JAX-compatible implementation: exp(A) = Σ(k=0 to ∞) A^k / k!
    
    Args:
        A: Input matrix
        max_iter: Maximum number of Taylor series terms
        
    Returns:
        Matrix exponential exp(A)
    """
    if HAS_JAX_EXPM:
        return jax_expm(A)
    elif HAS_SCIPY_EXPM:
        # Convert to numpy, compute, convert back
        A_np = np.array(A)
        exp_np = scipy_expm(A_np)
        return jnp.array(exp_np)
    else:
        # Taylor series approximation
        n = A.shape[0]
        result = jnp.eye(n, dtype=A.dtype)
        term = jnp.eye(n, dtype=A.dtype)
        
        for k in range(1, max_iter + 1):
            term = jnp.dot(term, A) / k
            result = result + term
            
            # Check convergence (if term is very small, we can stop early)
            if jnp.max(jnp.abs(term)) < 1e-10:
                break
        
        return result


class TimeOrderedExponential:
    """
    Time-ordered exponential implementation.
    
    Computes T-exp(∫Ω(t)dt) for time-dependent operators Ω(t).
    """
    
    def __init__(
        self,
        operator_func: Callable[[float], Array],
        t_start: float = 0.0,
        t_end: float = 1.0,
        num_steps: int = 100,
        method: str = "trotter",
    ):
        """
        Initialize time-ordered exponential.
        
        Args:
            operator_func: Function Ω(t) returning operator matrix at time t
            t_start: Start time
            t_end: End time
            num_steps: Number of integration steps
            method: Integration method ('trotter' or 'magnus')
        """
        self.operator_func = operator_func
        self.t_start = t_start
        self.t_end = t_end
        self.num_steps = num_steps
        self.method = method
    
    def compute(self) -> Array:
        """
        Compute time-ordered exponential.
        
        Returns:
            Time-ordered exponential matrix
        """
        if self.method == "trotter":
            return self._trotter_decomposition()
        elif self.method == "magnus":
            return self._magnus_expansion()
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def _trotter_decomposition(self) -> Array:
        """
        Compute using Trotter decomposition.
        
        T-exp(∫Ω(t)dt) ≈ ∏ᵢ exp(Ω(tᵢ) Δt)
        """
        dt = (self.t_end - self.t_start) / self.num_steps
        result = None
        
        for i in range(self.num_steps):
            t = self.t_start + i * dt
            omega_t = self.operator_func(t)
            
            # Compute exp(Ω(t) Δt)
            exp_delta = matrix_exp(omega_t * dt)
            
            if result is None:
                result = exp_delta
            else:
                # Multiply from right (time-ordered)
                result = jnp.dot(exp_delta, result)
        
        return result
    
    def _magnus_expansion(self) -> Array:
        """
        Compute using Magnus expansion (first order).
        
        T-exp(∫Ω(t)dt) ≈ exp(∫Ω(t)dt) for commuting case
        """
        dt = (self.t_end - self.t_start) / self.num_steps
        
        # Integrate operator
        integral = None
        for i in range(self.num_steps):
            t = self.t_start + i * dt
            omega_t = self.operator_func(t)
            
            if integral is None:
                integral = omega_t * dt
            else:
                integral = integral + omega_t * dt
        
        # Compute exponential
        return matrix_exp(integral)


class EvolutionOperator:
    """
    Evolution operator for time-ordered evolution.
    
    Computes S(t) = T-exp(∫Ω(t)dt) S(0)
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
        Initialize evolution operator.
        
        Args:
            operator_func: Function Ω(t) returning operator matrix at time t
            initial_state: Initial state S(0)
            t_start: Start time
            t_end: End time
            num_steps: Number of integration steps
            method: Integration method
        """
        self.operator_func = operator_func
        self.initial_state = jnp.array(initial_state)
        self.t_start = t_start
        self.t_end = t_end
        self.num_steps = num_steps
        self.method = method
    
    def evolve(self, t: Optional[float] = None) -> Array:
        """
        Evolve state to time t (or t_end if None).
        
        Args:
            t: Target time. If None, uses t_end.
            
        Returns:
            Evolved state S(t)
        """
        if t is None:
            t = self.t_end
        
        if t <= self.t_start:
            return self.initial_state
        
        # Create time-ordered exponential for interval [t_start, t]
        time_exp = TimeOrderedExponential(
            operator_func=self.operator_func,
            t_start=self.t_start,
            t_end=t,
            num_steps=self.num_steps,
            method=self.method,
        )
        
        # Compute evolution operator
        evolution_matrix = time_exp.compute()
        
        # Apply to initial state
        return jnp.dot(evolution_matrix, self.initial_state)
    
    def evolve_trajectory(
        self, time_points: Optional[Array] = None
    ) -> tuple[Array, Array]:
        """
        Evolve state over multiple time points.
        
        Args:
            time_points: Array of time points. If None, uses uniform grid.
            
        Returns:
            Tuple of (time_points, states) where states[i] = S(time_points[i])
        """
        if time_points is None:
            time_points = jnp.linspace(
                self.t_start, self.t_end, self.num_steps + 1
            )
        
        states = []
        current_state = self.initial_state
        current_time = self.t_start
        
        for t in time_points:
            if t <= current_time:
                states.append(current_state)
                continue
            
            # Evolve from current_time to t
            time_exp = TimeOrderedExponential(
                operator_func=self.operator_func,
                t_start=current_time,
                t_end=t,
                num_steps=max(10, int((t - current_time) * self.num_steps / (self.t_end - self.t_start))),
                method=self.method,
            )
            
            evolution_matrix = time_exp.compute()
            current_state = jnp.dot(evolution_matrix, current_state)
            states.append(current_state)
            current_time = t
        
        return time_points, jnp.array(states)

