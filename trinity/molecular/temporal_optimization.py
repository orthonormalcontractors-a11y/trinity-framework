"""
Temporal optimization for therapeutic strategies.

Predicts optimal timing for cross-linking and isotope decay.
"""

import jax.numpy as jnp
from jax import Array
from typing import Optional, Dict
import numpy as np

from trinity.genetics.gene_tensors import GeneTensor
from trinity.molecular.molecule_tensors import MoleculeTensor, IsotopeCarrierTensor
from trinity.operators.otr_rotations import OTRRotation


class TemporalPredictor:
    """
    Predicts optimal timing for therapeutic action.
    
    τ = f_OTR(G, ΔG, M)
    """
    
    def __init__(self):
        """Initialize temporal predictor."""
        pass
    
    def predict_timing(
        self,
        gene_tensor: GeneTensor,
        delta_g: Array,
        molecule: MoleculeTensor,
    ) -> float:
        """
        Predict optimal timing τ.
        
        Args:
            gene_tensor: Gene tensor G
            delta_g: Mutation tensor ΔG
            molecule: Molecule tensor M
            
        Returns:
            Optimal timing τ (in hours)
        """
        # Simplified prediction based on tensor contractions
        # τ ∝ ||G|| / ||ΔG|| · ||M||
        
        gene_norm = jnp.linalg.norm(gene_tensor.tensor.flatten())
        delta_norm = jnp.linalg.norm(delta_g.flatten())
        molecule_norm = jnp.linalg.norm(molecule.tensor.flatten())
        
        # Base timing (hours)
        base_time = 24.0  # 24 hours
        
        # Scale by tensor norms
        if delta_norm > 0:
            timing_ratio = gene_norm / delta_norm
        else:
            timing_ratio = 1.0
        
        # Include molecule size factor
        molecule_factor = molecule_norm / (gene_norm + 1e-8)
        
        # Predicted timing
        tau = base_time * timing_ratio * (1.0 + molecule_factor)
        
        return float(tau)
    
    def predict_decay_timing(
        self,
        isotope_carrier: IsotopeCarrierTensor,
        delta_g: Array,
    ) -> float:
        """
        Predict optimal timing for isotope decay.
        
        Args:
            isotope_carrier: Isotope carrier molecule
            delta_g: Mutation tensor
            
        Returns:
            Optimal timing considering half-life
        """
        # Base timing from OTR prediction
        base_timing = self.predict_timing(
            GeneTensor(length=delta_g.shape[1] if len(delta_g.shape) > 1 else 100),
            delta_g,
            isotope_carrier
        )
        
        # Adjust for isotope half-life
        half_life = isotope_carrier.half_life
        decay_rate = isotope_carrier.get_decay_rate()
        
        # Optimal timing: maximize activity when hotspot is exposed
        # Target: timing ≈ half_life for maximum activity
        optimal_timing = min(base_timing, half_life * 0.693)  # ln(2) ≈ 0.693
        
        return optimal_timing


class ReactivityRotator:
    """
    Rotates reactivity tensors for temporal alignment.
    
    R'_M = Ω_τ · R_M
    """
    
    def __init__(
        self,
        rotation: Optional[OTRRotation] = None,
    ):
        """
        Initialize reactivity rotator.
        
        Args:
            rotation: OTR rotation operator (None = create default)
        """
        if rotation is None:
            rotation = OTRRotation(dimension=64)
        
        self.rotation = rotation
    
    def rotate_reactivity(
        self,
        reactivity: Array,
        timing: float,
    ) -> Array:
        """
        Rotate reactivity tensor based on timing.
        
        Args:
            reactivity: Reactivity tensor R_M
            timing: Optimal timing τ
            
        Returns:
            Rotated reactivity tensor R'_M
        """
        # Set rotation angle based on timing
        # Angle ∝ timing (normalized)
        angle = (timing / 24.0) * 2 * np.pi  # Normalize to 24 hours
        
        self.rotation.set_angle(angle)
        rotation_matrix = self.rotation.get_matrix()
        
        # Rotate reactivity
        if reactivity.ndim == 1:
            reactivity_rotated = rotation_matrix[:len(reactivity), :len(reactivity)] @ reactivity
        else:
            reactivity_flat = reactivity.flatten()
            reactivity_rotated_flat = rotation_matrix[:len(reactivity_flat), :len(reactivity_flat)] @ reactivity_flat
            reactivity_rotated = reactivity_rotated_flat.reshape(reactivity.shape)
        
        return reactivity_rotated


class TimingOptimizer:
    """
    Optimizes temporal alignment for therapeutic strategies.
    """
    
    def __init__(
        self,
        predictor: Optional[TemporalPredictor] = None,
        rotator: Optional[ReactivityRotator] = None,
    ):
        """
        Initialize timing optimizer.
        
        Args:
            predictor: Temporal predictor (None = create default)
            rotator: Reactivity rotator (None = create default)
        """
        if predictor is None:
            predictor = TemporalPredictor()
        
        if rotator is None:
            rotator = ReactivityRotator()
        
        self.predictor = predictor
        self.rotator = rotator
    
    def optimize_timing(
        self,
        gene_tensor: GeneTensor,
        delta_g: Array,
        molecule: MoleculeTensor,
        reactivity: Optional[Array] = None,
    ) -> Dict:
        """
        Optimize timing for therapeutic action.
        
        Args:
            gene_tensor: Gene tensor
            delta_g: Mutation tensor
            molecule: Molecule tensor
            reactivity: Optional reactivity tensor
            
        Returns:
            Timing optimization results
        """
        # Predict optimal timing
        tau = self.predictor.predict_timing(gene_tensor, delta_g, molecule)
        
        # Rotate reactivity if provided
        reactivity_rotated = None
        if reactivity is not None:
            reactivity_rotated = self.rotator.rotate_reactivity(reactivity, tau)
        
        # For isotope carriers, predict decay timing
        decay_timing = None
        if isinstance(molecule, IsotopeCarrierTensor):
            decay_timing = self.predictor.predict_decay_timing(molecule, delta_g)
        
        return {
            "optimal_timing": tau,
            "decay_timing": decay_timing,
            "reactivity_original": reactivity,
            "reactivity_rotated": reactivity_rotated,
        }
    
    def synchronize_with_hotspot(
        self,
        hotspot_timing: Array,
        molecule_reactivity: Array,
    ) -> Array:
        """
        Synchronize molecule reactivity with hotspot temporal exposure.
        
        Args:
            hotspot_timing: Hotspot exposure timing (L,)
            molecule_reactivity: Molecule reactivity tensor
            
        Returns:
            Synchronized reactivity tensor
        """
        # Find peak hotspot exposure time
        peak_time = float(jnp.argmax(hotspot_timing))
        
        # Rotate reactivity to align with peak
        synchronized = self.rotator.rotate_reactivity(
            molecule_reactivity,
            peak_time
        )
        
        return synchronized

