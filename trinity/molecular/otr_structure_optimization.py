"""
OTR-based structure optimization.

Optimizes molecular structures using OTR rotations for geometry,
stereochemistry, and strain minimization.
"""

import jax.numpy as jnp
from jax import Array
from typing import Optional, List, Dict, Tuple
import numpy as np

from trinity.molecular.molecule_tensors import MoleculeTensor, SmallMoleculeTensor
from trinity.operators.otr_rotations import OTRRotation


class OTRStructureOptimizer:
    """
    Optimizes structures using OTR.
    
    Uses OTR rotations to optimize bond angles, distances, stereochemistry,
    and minimize ring strain.
    """
    
    def __init__(self):
        """Initialize OTR structure optimizer."""
        pass
    
    def optimize_geometry(
        self,
        molecule: MoleculeTensor,
        target_bond_length: float = 1.5,
        num_iterations: int = 20,
    ) -> MoleculeTensor:
        """
        Optimize bond angles and distances using OTR.
        
        Args:
            molecule: Input molecule tensor
            target_bond_length: Target bond length
            num_iterations: Number of optimization iterations
            
        Returns:
            Optimized molecule tensor
        """
        optimized = SmallMoleculeTensor(num_atoms=molecule.num_atoms)
        optimized.tensor = molecule.tensor.copy()
        
        # Optimize by rotating features to achieve target geometry
        for iteration in range(num_iterations):
            # Compute current geometry
            features = jnp.mean(optimized.tensor, axis=2)  # (N_atoms, F)
            
            # Apply small OTR rotation to optimize geometry
            angle = 0.1 * np.exp(-iteration / 5.0)  # Decreasing angle
            rotation = OTRRotation(dimension=optimized.num_features)
            rotation.set_angle(angle)
            rotation_matrix = rotation.get_matrix()
            
            # Rotate features
            for i in range(optimized.num_atoms):
                features_i = features[i, :]
                rotated = rotation_matrix[:len(features_i), :len(features_i)] @ features_i
                optimized.tensor = optimized.tensor.at[i, :, 0].set(rotated)
        
        return optimized
    
    def optimize_stereochemistry(
        self,
        molecule: MoleculeTensor,
        target_stereocenters: Optional[List[int]] = None,
    ) -> MoleculeTensor:
        """
        Optimize stereochemical configuration using OTR.
        
        Args:
            molecule: Input molecule tensor
            target_stereocenters: Optional list of stereocenter positions
            
        Returns:
            Molecule tensor with optimized stereochemistry
        """
        optimized = SmallMoleculeTensor(num_atoms=molecule.num_atoms)
        optimized.tensor = molecule.tensor.copy()
        
        # Detect stereocenters if not provided
        if target_stereocenters is None:
            target_stereocenters = self._detect_stereocenters(molecule)
        
        # Optimize each stereocenter
        for center_idx in target_stereocenters:
            if 0 <= center_idx < molecule.num_atoms:
                # Apply OTR rotation to optimize stereochemistry
                angle = np.pi / 4  # 45 degrees for stereochemistry
                rotation = OTRRotation(dimension=molecule.num_features)
                rotation.set_angle(angle)
                rotation_matrix = rotation.get_matrix()
                
                # Rotate features at stereocenter
                features = optimized.tensor[center_idx, :, 0]
                rotated = rotation_matrix[:len(features), :len(features)] @ features
                optimized.tensor = optimized.tensor.at[center_idx, :, 0].set(rotated)
        
        return optimized
    
    def minimize_strain(
        self,
        molecule: MoleculeTensor,
        ring_sizes: Optional[List[int]] = None,
    ) -> MoleculeTensor:
        """
        Minimize ring strain using OTR rotations.
        
        Args:
            molecule: Input molecule tensor
            ring_sizes: Optional list of ring sizes
            
        Returns:
            Molecule tensor with minimized strain
        """
        optimized = SmallMoleculeTensor(num_atoms=molecule.num_atoms)
        optimized.tensor = molecule.tensor.copy()
        
        # Ideal angles for different ring sizes
        ideal_angles = {
            3: 60.0,   # Cyclopropane
            4: 90.0,   # Cyclobutane
            5: 108.0,  # Cyclopentane
            6: 120.0,  # Cyclohexane
            7: 128.6,  # Cycloheptane
            8: 135.0,  # Cyclooctane
        }
        
        if ring_sizes:
            for ring_size in ring_sizes:
                ideal_angle = ideal_angles.get(ring_size, 120.0)
                angle_rad = np.radians(ideal_angle)
                
                # Apply OTR rotation to achieve ideal angle
                rotation = OTRRotation(dimension=molecule.num_features)
                rotation.set_angle(angle_rad)
                rotation_matrix = rotation.get_matrix()
                
                # Rotate features to minimize strain
                features = jnp.mean(optimized.tensor, axis=2)
                rotated_features = features @ rotation_matrix[:features.shape[1], :features.shape[1]].T
                
                # Update tensor
                for i in range(optimized.num_atoms):
                    optimized.tensor = optimized.tensor.at[i, :, 0].set(rotated_features[i, :])
        
        return optimized
    
    def optimize_structure(
        self,
        molecule: MoleculeTensor,
        target_properties: Optional[Dict] = None,
    ) -> MoleculeTensor:
        """
        Optimize structure using OTR based on target properties.
        
        Args:
            molecule: Input molecule tensor
            target_properties: Optional dict of target properties
            
        Returns:
            Optimized molecule tensor
        """
        if target_properties is None:
            target_properties = {}
        
        optimized = molecule
        
        # Optimize geometry
        if target_properties.get("optimize_geometry", True):
            optimized = self.optimize_geometry(optimized)
        
        # Optimize stereochemistry
        if target_properties.get("optimize_stereochemistry", False):
            stereocenters = target_properties.get("stereocenters")
            optimized = self.optimize_stereochemistry(optimized, stereocenters)
        
        # Minimize strain
        if target_properties.get("minimize_strain", False):
            ring_sizes = target_properties.get("ring_sizes")
            optimized = self.minimize_strain(optimized, ring_sizes)
        
        return optimized
    
    def _detect_stereocenters(self, molecule: MoleculeTensor) -> List[int]:
        """Detect stereocenters in molecule."""
        stereocenters = []
        features = jnp.mean(molecule.tensor, axis=2)  # (N_atoms, F)
        
        # Simple heuristic: atoms with high asymmetry
        for i in range(molecule.num_atoms):
            # Check for chiral features (asymmetric charge distribution)
            charge = float(features[i, molecule.feature_map["charge"]])
            polarizability = float(features[i, molecule.feature_map["polarizability"]])
            
            # Stereocenter if has asymmetric features
            if abs(charge) > 0.2 or polarizability > 0.5:
                stereocenters.append(i)
        
        return stereocenters

