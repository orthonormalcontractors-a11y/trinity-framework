"""
Simulation scenarios for common use cases.

Predefined scenarios for healthy→disease transitions and interventions.
"""

from typing import Optional, Dict, Any
import jax.numpy as jnp
from jax import Array
from trinity.operators import PathologyRotation, InterventionRotation
from trinity.operators.projection_operators import FoldingOperator
from trinity.simulation.evolution import EvolutionSimulator
from trinity.simulation.intervention_simulation import InterventionSimulator


class HealthyToDiseaseScenario:
    """
    Scenario: Healthy → Disease transition.
    
    Simulates development of pathology over time.
    """
    
    def __init__(
        self,
        initial_sequence: Array,
        pathology_rotation: PathologyRotation,
        folding_operator: FoldingOperator,
    ):
        """
        Initialize scenario.
        
        Args:
            initial_sequence: Healthy sequence S_0
            pathology_rotation: Pathology rotation Ω_d
            folding_operator: Folding operator
        """
        self.initial_sequence = jnp.array(initial_sequence)
        self.pathology_rotation = pathology_rotation
        self.folding_operator = folding_operator
    
    def simulate(
        self,
        time_points: Optional[Array] = None,
        transition_time: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Simulate disease development.
        
        Args:
            time_points: Optional time points
            transition_time: Time for full pathology development
            
        Returns:
            Simulation results
        """
        # Create evolution operator function
        pathology_matrix = self.pathology_rotation.get_matrix()
        
        def operator_func(t: float) -> Array:
            alpha = jnp.clip(t / transition_time, 0.0, 1.0)
            identity = jnp.eye(
                pathology_matrix.shape[0], dtype=pathology_matrix.dtype
            )
            return (1 - alpha) * identity + alpha * pathology_matrix
        
        # Simulate evolution
        simulator = EvolutionSimulator(
            operator_func=operator_func,
            initial_state=self.initial_sequence,
            t_start=0.0,
            t_end=1.0,
        )
        
        time_points, states = simulator.evolve_trajectory(time_points)
        
        # Project to structures
        structures = jnp.array(
            [
                self.folding_operator.project(state) for state in states
            ]
        )
        
        return {
            "time_points": time_points,
            "sequences": states,
            "structures": structures,
            "initial_structure": structures[0],
            "final_structure": structures[-1],
        }


class InterventionScenario:
    """
    Scenario: Intervention application.
    
    Simulates intervention to restore health.
    """
    
    def __init__(
        self,
        sequence: Array,
        pathology: PathologyRotation,
        intervention: InterventionRotation,
        folding_operator: FoldingOperator,
    ):
        """
        Initialize scenario.
        
        Args:
            sequence: Initial sequence
            pathology: Pathology rotation
            intervention: Intervention rotation
            folding_operator: Folding operator
        """
        self.sequence = jnp.array(sequence)
        self.pathology = pathology
        self.intervention = intervention
        self.folding_operator = folding_operator
    
    def simulate(self) -> Dict[str, Any]:
        """
        Simulate intervention.
        
        Returns:
            Simulation results
        """
        simulator = InterventionSimulator(self.folding_operator)
        
        return simulator.simulate(
            sequence=self.sequence,
            pathology=self.pathology,
            intervention=self.intervention,
        )


class MultiStepEvolutionScenario:
    """
    Scenario: Multi-step evolution chain.
    
    Simulates complex evolution with multiple operators.
    """
    
    def __init__(
        self,
        initial_sequence: Array,
        operator_sequence: list[Array],
        folding_operator: FoldingOperator,
    ):
        """
        Initialize scenario.
        
        Args:
            initial_sequence: Initial sequence
            operator_sequence: List of operators to apply sequentially
            folding_operator: Folding operator
        """
        self.initial_sequence = jnp.array(initial_sequence)
        self.operator_sequence = operator_sequence
        self.folding_operator = folding_operator
    
    def simulate(self) -> Dict[str, Any]:
        """
        Simulate multi-step evolution.
        
        Returns:
            Simulation results
        """
        states = [self.initial_sequence]
        structures = [self.folding_operator.project(self.initial_sequence)]
        
        current_state = self.initial_sequence
        
        for operator in self.operator_sequence:
            current_state = jnp.dot(operator, current_state)
            states.append(current_state)
            structures.append(self.folding_operator.project(current_state))
        
        return {
            "states": jnp.array(states),
            "structures": jnp.array(structures),
            "num_steps": len(self.operator_sequence),
        }

